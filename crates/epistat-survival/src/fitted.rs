//! What every fit of the crate shares: the printed form, the names of the
//! coefficients of a fit made from a table, and what such a fit keeps to
//! predict for new rows.

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{CodeOrder, Coded, Coefficients, Col, Table, TermGroup, Tidy, TimeUnit};
use epistat_linalg::Mat;
use epistat_linalg::design::{Coding, Design};

use crate::error::Result;

/// What a fit keeps of the design it was made from: the coefficient names
/// and the term each column belongs to. Empty for a fit of a design built by the caller,
/// whose coefficients are named `x0, x1, ..` by position.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Naming {
    names: Option<Vec<String>>,
    groups: Option<Vec<TermGroup>>,
}

impl Naming {
    /// The naming of the columns of `design`.
    pub(crate) fn of(design: &Design) -> Self {
        Self {
            names: Some(design.names().to_vec()),
            groups: Some(design.coding().groups()),
        }
    }

    /// The same naming with `names` for the coefficients, for a fit that
    /// adds columns of its own before those of the design.
    pub(crate) fn with_names(mut self, names: Vec<String>) -> Self {
        self.names = Some(names);
        self
    }

    /// The names of `p` coefficients: the design's, or `x0, x1, ..`.
    pub(crate) fn names(&self, p: usize) -> Vec<String> {
        match &self.names {
            Some(names) if names.len() == p => names.clone(),
            _ => Coefficients::positional_names(p),
        }
    }

    /// `table` with the term groups of the design, so its terms are found
    /// by name.
    pub(crate) fn group(&self, table: Coefficients) -> Result<Coefficients> {
        Ok(match &self.groups {
            Some(groups) => table.with_groups(groups.clone())?,
            None => table,
        })
    }
}

/// The printed form of a fit: its title, its default coefficient table, and
/// a line for each concern its diagnostics hold.
pub(crate) fn display<T: Tidy>(fit: &T, title: &str, f: &mut fmt::Formatter<'_>) -> fmt::Result
where
    T::Error: fmt::Display,
{
    writeln!(f, "{title}")?;
    match fit.tidy() {
        Ok(table) => write!(f, "{table}")?,
        Err(error) => write!(f, "No coefficient table: {error}.")?,
    }
    let lines = fit.diagnostics().to_string();
    if !lines.is_empty() {
        write!(f, "\n{lines}")?;
    }
    Ok(())
}

/// Implements [`Fitted`](epistat_core::Fitted) and `Display` for fits that
/// keep their diagnostics in a field `diagnostics`, from a title and a
/// `summary` method of the fit.
macro_rules! fitted_with_diagnostics {
    ($($fit:ty => $title:literal),* $(,)?) => {
        $(
            impl epistat_core::Fitted for $fit {
                type Error = crate::error::Error;

                fn diagnostics(&self) -> &epistat_core::Diagnostics {
                    &self.diagnostics
                }

                fn glance(&self) -> epistat_core::Glance {
                    self.summary()
                }

                fn to_table(&self) -> epistat_core::Table<'static> {
                    epistat_core::Tidy::tidy_table(self)
                }
            }

            impl core::fmt::Display for $fit {
                fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                    crate::fitted::display(self, $title, f)
                }
            }
        )*
    };
}
pub(crate) use fitted_with_diagnostics;

/// The labels of a strata role in the order of the fit's codes, so that the
/// rows of new data are given the code of their stratum in the fit.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StrataLabels {
    name: String,
    order: CodeOrder,
    labels: Vec<String>,
}

impl StrataLabels {
    /// The labels of the strata column `name`, coded in `order` as `coded`.
    pub(crate) fn of(name: &str, order: CodeOrder, coded: &Coded<'_>) -> Self {
        Self {
            name: name.to_owned(),
            order,
            labels: (0..coded.n_codes())
                .map(|k| {
                    coded
                        .label(u32::try_from(k).unwrap_or(u32::MAX))
                        .map_or_else(String::new, |l| l.to_string())
                })
                .collect(),
        }
    }

    /// The fit's code of the stratum of each row of `new`, `None` for a null.
    ///
    /// # Errors
    ///
    /// An input error when the column is missing or of another kind, and
    /// [`Error::Value`](crate::Error::Value) for a stratum the fit did not
    /// have.
    pub(crate) fn codes(&self, new: &Table<'_>) -> Result<Vec<Option<u32>>> {
        let coded = Role::new("strata", &self.name)
            .keep_nulls()
            .code(new, self.order)?;
        let mut fit_code = Vec::with_capacity(coded.n_codes());
        for k in 0..coded.n_codes() {
            let label = coded
                .label(u32::try_from(k).unwrap_or(u32::MAX))
                .map_or_else(String::new, |l| l.to_string());
            let found = self
                .labels
                .iter()
                .position(|l| *l == label)
                .ok_or_else(|| {
                    crate::Error::value(format!(
                        "strata: the level {label} is not a stratum of the fit"
                    ))
                })?;
            fit_code.push(u32::try_from(found).unwrap_or(u32::MAX));
        }
        let new_code = coded.codes();
        Ok((0..new.n_rows())
            .map(|i| new_code.get(i).map(|c| fit_code[c as usize]))
            .collect())
    }
}

/// What a fit made from a table keeps to predict for new rows: the coding
/// of its design, the offset column, the strata of a model whose scale
/// depends on them, and the unit of its time.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TableBasis {
    pub(crate) coding: Coding,
    pub(crate) offset: Option<String>,
    pub(crate) strata: Option<StrataLabels>,
    pub(crate) unit: Option<TimeUnit>,
}

impl TableBasis {
    /// The design of `new` with the fit's coding and the offset of each row,
    /// 0 without an offset column, with whether each row has every value the
    /// prediction reads.
    ///
    /// # Errors
    ///
    /// The errors of the coding on `new`, and an input error for an offset
    /// column that is missing or not numeric.
    pub(crate) fn rows(&self, new: &Table<'_>) -> Result<(Mat<f64>, Vec<f64>, Vec<bool>)> {
        let (x, mut complete) = self.coding.apply_with_nulls(new)?;
        let n = new.n_rows();
        let offset = match &self.offset {
            Some(name) => {
                let column = Role::new("offset", name).keep_nulls().numeric(new)?;
                (0..n)
                    .map(|i| {
                        complete[i] &= column.is_valid(i);
                        if complete[i] { column.values()[i] } else { 0.0 }
                    })
                    .collect()
            }
            None => vec![0.0; n],
        };
        Ok((x, offset, complete))
    }
}

/// The long table of a prediction: `estimate`, `se`, `lower` and `upper`,
/// null where undefined.
pub(crate) fn prediction_table(
    estimate: &[Option<f64>],
    se: &[Option<f64>],
    lower: &[Option<f64>],
    upper: &[Option<f64>],
) -> Result<Table<'static>> {
    Ok(Table::builder()
        .col("estimate", Col::from_options(estimate))
        .col("se", Col::from_options(se))
        .col("lower", Col::from_options(lower))
        .col("upper", Col::from_options(upper))
        .build()?)
}
