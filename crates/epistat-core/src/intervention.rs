//! One column of a table set to one value for every row, by the column's
//! name: a treatment set to `true`, an exposure set to a level. The
//! counterfactual table it makes is what g-computation and standardisation
//! predict from.

use crate::{BoolCol, Col, Column, ColumnKind, FactorCol, InputError, Table, TextCol};

/// The value an [`Intervention`] gives its column.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Setting {
    /// A bool, for a bool column, or 1 and 0 for a numeric one.
    Bool(bool),
    /// A number, for a numeric column.
    Number(f64),
    /// A level, for a factor or text column.
    Level(String),
}

impl From<bool> for Setting {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<f64> for Setting {
    fn from(value: f64) -> Self {
        Self::Number(value)
    }
}

impl From<&str> for Setting {
    fn from(value: &str) -> Self {
        Self::Level(value.to_owned())
    }
}

impl From<String> for Setting {
    fn from(value: String) -> Self {
        Self::Level(value)
    }
}

/// One column of a table set to one value for every row.
///
/// ```
/// use epistat_core::{Intervention, Table};
///
/// let statin = [true, false, false];
/// let cohort = Table::builder().col("statin", &statin).build()?;
/// let everyone = Intervention::set("statin", true).apply(&cohort)?;
/// assert_eq!(everyone.n_rows(), 3);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Intervention {
    column: String,
    value: Setting,
}

impl Intervention {
    /// The intervention that sets `column` to `value`.
    #[must_use]
    pub fn set(column: impl Into<String>, value: impl Into<Setting>) -> Self {
        Self {
            column: column.into(),
            value: value.into(),
        }
    }

    /// The column the intervention sets.
    #[must_use]
    pub fn column(&self) -> &str {
        &self.column
    }

    /// The value the column is set to.
    #[must_use]
    pub const fn value(&self) -> &Setting {
        &self.value
    }

    /// `data` with the column set to the value for every row, the other
    /// columns shared. A bool column takes a bool; a numeric column a
    /// number, or a bool as 1 and 0, and an integer column only a whole
    /// number; a factor column one of its levels; a text column any text.
    ///
    /// # Errors
    ///
    /// [`InputError::NoColumn`] when `data` has no such column;
    /// [`InputError::ColumnKind`] for a value its column cannot hold; and
    /// [`InputError::Domain`] for a number that is not finite, not whole for
    /// an integer column, or a level the factor does not have.
    pub fn apply<'t>(&self, data: &Table<'t>) -> Result<Table<'t>, InputError> {
        let column = data.column("intervention", &self.column)?;
        let n = data.n_rows();
        let refuse = |expected: &'static str| InputError::ColumnKind {
            role: "intervention",
            name: self.column.clone(),
            found: column.kind(),
            expected,
        };
        let number = match self.value {
            Setting::Bool(value) => Some(f64::from(u8::from(value))),
            Setting::Number(value) => Some(value),
            Setting::Level(_) => None,
        };
        if let Some(value) = number
            && !value.is_finite()
        {
            return Err(domain("intervention", value, "a finite number"));
        }
        let whole = |value: f64| {
            if value.fract() == 0.0 {
                Ok(value)
            } else {
                Err(domain("intervention", value, "a whole number"))
            }
        };
        let replaced: Column<'t> = match (column.kind(), &self.value) {
            (ColumnKind::Bool, Setting::Bool(value)) => BoolCol::from(vec![*value; n]).into(),
            (ColumnKind::F64, Setting::Bool(_) | Setting::Number(_)) => {
                Col::from_vec(vec![number.unwrap_or_default(); n]).into()
            }
            (ColumnKind::I32, Setting::Bool(_) | Setting::Number(_)) => {
                let value = whole(number.unwrap_or_default())?;
                let value = i32::try_from(to_i64(value)?)
                    .map_err(|_| domain("intervention", value, "a 32-bit integer"))?;
                Col::from_vec(vec![value; n]).into()
            }
            (ColumnKind::I64, Setting::Bool(_) | Setting::Number(_)) => {
                let value = to_i64(whole(number.unwrap_or_default())?)?;
                Col::from_vec(vec![value; n]).into()
            }
            (ColumnKind::Factor, Setting::Level(level)) => {
                let Column::Factor(factor) = column else {
                    return Err(refuse("a level"));
                };
                let levels = factor.levels();
                let code = (0..levels.len())
                    .find(|&k| levels.get(k) == Some(level.as_str()))
                    .ok_or_else(|| domain("intervention", f64::NAN, "a level of the factor"))?;
                let code = u32::try_from(code)
                    .map_err(|_| domain("intervention", f64::NAN, "a level of the factor"))?;
                FactorCol::new(Col::from_vec(vec![code; n]), levels.clone())?.into()
            }
            (ColumnKind::Text, Setting::Level(level)) => {
                TextCol::from_vec(vec![level.clone(); n]).into()
            }
            (ColumnKind::Bool, _) => return Err(refuse("a bool")),
            (ColumnKind::F64 | ColumnKind::I32 | ColumnKind::I64, _) => {
                return Err(refuse("a number or a bool"));
            }
            (ColumnKind::Factor | ColumnKind::Text, _) => return Err(refuse("a level")),
            _ => return Err(refuse("a bool, a number or a level")),
        };
        data.with_replaced(&self.column, replaced)
    }
}

/// A whole, finite `value` as an `i64`, refused outside its range.
fn to_i64(value: f64) -> Result<i64, InputError> {
    // 2^63, exactly representable; i64 holds -2^63 up to but not 2^63.
    const LIMIT: f64 = 9_223_372_036_854_775_808.0;
    if (-LIMIT..LIMIT).contains(&value) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a whole number inside i64's range converts exactly"
        )]
        let whole = value as i64;
        Ok(whole)
    } else {
        Err(domain("intervention", value, "a 64-bit integer"))
    }
}

fn domain(what: &'static str, value: f64, domain: &'static str) -> InputError {
    InputError::Domain {
        what,
        value,
        domain,
        row: None,
    }
}
