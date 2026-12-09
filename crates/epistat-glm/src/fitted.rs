//! What every fit of the crate shares: the printed form and the
//! diagnostics of an iterative fit.

use core::fmt;

use epistat_core::{Acceptances, Diagnostics, Tidy};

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

/// The diagnostics of an iterative fit that records its convergence and
/// accepts nothing.
pub(crate) fn iterative(converged: bool, iterations: usize) -> Diagnostics {
    Diagnostics::new(Acceptances::none()).with_convergence(converged, iterations)
}
