//! Counterfactual tables and standardisation over any fit that predicts.
//!
//! An [`Intervention`] sets one column of a table to one value for every
//! row, by the column's name: a treatment set to `true`, an exposure set to
//! a level. [`standardise`] predicts from a fit for every row of the table
//! under an intervention and averages the predictions, the plug-in estimate
//! of g-computation (Robins 1986; Snowden, Rose and Mortimer 2011):
//!
//! $$\hat\theta_a = \frac{\sum_i w_i\, \hat\mu(x_i^{(a)})}{\sum_i w_i},$$
//!
//! with $x_i^{(a)}$ row $i$ with the intervened column set to $a$ and $w_i$
//! the case weights, 1 when there are none. The fit rebuilds its design
//! from the counterfactual table with its own coding, so a product of the
//! treatment and a covariate moves with it. The standard error of a
//! standardised mean comes from resampling the specification that made the
//! fit, as `epistat_inference`'s bootstrap does over any estimator.
//!
//! # References
//!
//! 1. Robins J. A new approach to causal inference in mortality studies with
//!    a sustained exposure period. Math Model. 1986;7(9-12):1393-512.
//! 2. Snowden JM, Rose S, Mortimer KM. Implementation of G-computation on a
//!    simulated data set: demonstration of a causal inference technique. Am
//!    J Epidemiol. 2011;173(7):731-8.

use epistat_core::{
    BoolCol, Col, Column, ColumnKind, FactorCol, InputError, Predict, Prediction, Table, TextCol,
};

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
/// use epistat_causal::counterfactual::Intervention;
/// use epistat_core::Table;
///
/// let statin = [true, false, false];
/// let cohort = Table::builder().bool("statin", &statin).build()?;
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
                let value = i32::try_from(value as i64)
                    .map_err(|_| domain("intervention", value, "a 32-bit integer"))?;
                Col::from_vec(vec![value; n]).into()
            }
            (ColumnKind::I64, Setting::Bool(_) | Setting::Number(_)) => {
                let value = whole(number.unwrap_or_default())?;
                Col::from_vec(vec![value as i64; n]).into()
            }
            (ColumnKind::Factor, Setting::Level(level)) => {
                let Column::Factor(factor) = column else {
                    return Err(refuse("a level"));
                };
                let levels = factor.levels();
                let code = (0..levels.len())
                    .find(|&k| levels.get(k) == Some(level.as_str()))
                    .ok_or_else(|| domain("intervention", f64::NAN, "a level of the factor"))?;
                let code = u32::try_from(code).expect("a factor has fewer than 2^32 levels");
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

fn domain(what: &'static str, value: f64, domain: &'static str) -> InputError {
    InputError::Domain {
        what,
        value,
        domain,
        row: None,
    }
}

/// The weighted mean of the predictions of `fit` for every row of `data`
/// under `intervention`, the predictions of kind `what` read from the
/// `estimate` column of [`Predict::predict`]. `weights`, one per row, are
/// the case weights; every row counts once when `None`.
///
/// ```
/// use epistat_causal::counterfactual::{Intervention, standardise};
/// use epistat_core::{Prediction, Table};
/// use epistat_glm::{Family, Glm, Link};
/// use epistat_linalg::design::Terms;
///
/// let n = 100;
/// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64).collect();
/// let statin: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
/// let mace: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + usize::from(statin[i])).collect();
/// let cohort = Table::builder()
///     .f64("age", &age)
///     .bool("statin", &statin)
///     .bool("mace", &mace)
///     .build()?;
/// let fit = Glm::new(Family::Binomial, Link::Logit)
///     .outcome("mace")
///     .terms(Terms::new().add("statin").numeric("age"))
///     .fit(&cohort)?;
/// let risk = |treated: bool| {
///     standardise(&fit, &cohort, &Intervention::set("statin", treated), Prediction::Response, None)
/// };
/// let difference = risk(true)? - risk(false)?;
/// assert!(difference.is_finite());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// The errors of [`Intervention::apply`] and of the fit's prediction, a
/// prediction table without an `estimate` column of numbers, `weights`
/// without one per row, and a row whose prediction is null, which is
/// [`InputError::Missing`].
pub fn standardise<F>(
    fit: &F,
    data: &Table<'_>,
    intervention: &Intervention,
    what: Prediction,
    weights: Option<&[f64]>,
) -> Result<f64, F::Error>
where
    F: Predict,
    F::Error: From<InputError>,
{
    if let Some(weights) = weights {
        epistat_core::check::same_length("weights", data.n_rows(), weights.len())?;
    }
    let counterfactual = intervention.apply(data)?;
    let predicted = fit.predict(&counterfactual, what)?;
    let estimate = epistat_core::role::Role::new("prediction", "estimate")
        .keep_nulls()
        .numeric(&predicted)?;
    if let Some(row) = estimate.first_null() {
        return Err(InputError::Missing {
            role: "prediction",
            name: "estimate".to_owned(),
            row,
        }
        .into());
    }
    let values = estimate.values();
    let (total, weight) = match weights {
        Some(w) => (
            crate::shared::compensated(values.iter().zip(w).map(|(&v, &w)| v * w)),
            crate::shared::compensated(w.iter().copied()),
        ),
        None => (
            crate::shared::compensated(values.iter().copied()),
            values.len() as f64,
        ),
    };
    Ok(total / weight)
}
