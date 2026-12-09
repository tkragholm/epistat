//! The printed form every fit of the crate shares.

use core::fmt;

use epistat_core::Tidy;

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
