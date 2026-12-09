//! What every fit of the crate shares: the printed form, and the names of
//! the coefficients of a fit made from a table.

use core::fmt;

use epistat_core::{Coefficients, TermGroup, Tidy};
use epistat_linalg::design::Design;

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
