//! What every fit of the crate shares: the long table the bindings export,
//! the printed form, and the names of the coefficients of a fit made from a
//! table.

use core::fmt;

use epistat_core::{Acceptances, Coefficients, Col, Diagnostics, Table, TermGroup, Tidy};
use epistat_linalg::design::{Coding, Design};

use crate::error::Result;

/// The diagnostics of a fit that records no concern and accepts nothing.
pub(crate) static NO_DIAGNOSTICS: Diagnostics = Diagnostics::new(Acceptances::none());

/// What a fit keeps of the design it was made from: the coefficient names,
/// the term each column belongs to, and the coding that rebuilds the
/// columns from new data. Empty for a fit of a design built by the caller,
/// whose coefficients are named `x0, x1, ..` by position.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Naming {
    names: Option<Vec<String>>,
    groups: Option<Vec<TermGroup>>,
    coding: Option<Coding>,
}

impl Naming {
    /// The naming of the columns of `design`.
    pub(crate) fn of(design: &Design) -> Self {
        Self {
            names: Some(design.names().to_vec()),
            groups: Some(design.coding().groups()),
            coding: Some(design.coding().clone()),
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

    /// The coding of the design, for a fit made from a table.
    pub(crate) const fn coding(&self) -> Option<&Coding> {
        self.coding.as_ref()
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

/// The coefficient table as one long, owned table: one row per term, with
/// the columns `term`, `estimate`, `se`, `statistic`, `p_value`, `lower` and
/// `upper`. An undefined number is a null.
pub(crate) fn coefficient_table(table: &Coefficients) -> Table<'static> {
    let rows = table.rows();
    let column = |f: fn(&epistat_core::TidyRow) -> Option<f64>| -> Col<'static, f64> {
        let values: Vec<Option<f64>> = rows.iter().map(f).collect();
        Col::from_options(&values)
    };
    Table::builder()
        .text(
            "term",
            rows.iter().map(|r| r.term.clone()).collect::<Vec<String>>(),
        )
        .f64("estimate", column(|r| r.estimate))
        .f64("se", column(|r| r.std_error))
        .f64("statistic", column(|r| r.statistic))
        .f64("p_value", column(|r| r.p_value))
        .f64("lower", column(|r| r.conf_low))
        .f64("upper", column(|r| r.conf_high))
        .build()
        .expect("the columns of a coefficient table have one length and distinct names")
}

/// The long table of `fit`'s default coefficient table, with no rows when
/// the fit has none.
pub(crate) fn tidy_table<T: Tidy>(fit: &T) -> Table<'static> {
    fit.tidy().map_or_else(
        |_| {
            Table::builder()
                .text("term", Vec::<String>::new())
                .f64("estimate", Col::from_vec(Vec::new()))
                .build()
                .expect("two empty columns")
        },
        |table| coefficient_table(&table),
    )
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
                    crate::fitted::tidy_table(self)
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

/// Implements [`Fitted`](epistat_core::Fitted) and `Display` for fits that
/// keep no diagnostics of their own, from a title and a `summary` method of
/// the fit.
macro_rules! fitted_without_diagnostics {
    ($($fit:ty => $title:literal),* $(,)?) => {
        $(
            impl epistat_core::Fitted for $fit {
                type Error = crate::error::Error;

                fn diagnostics(&self) -> &epistat_core::Diagnostics {
                    &crate::fitted::NO_DIAGNOSTICS
                }

                fn glance(&self) -> epistat_core::Glance {
                    self.summary()
                }

                fn to_table(&self) -> epistat_core::Table<'static> {
                    crate::fitted::tidy_table(self)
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
pub(crate) use fitted_without_diagnostics;
