//! The coefficient tables of the fits, their diagnostics and their printed
//! form, built in one place.

use core::fmt;

use epistat_core::{
    Acceptances, Coefficients, Covariance, Diagnostics, EffectScale, Level, Tidy, VarianceKind,
};

use crate::Error;
use crate::fit::FitMetadata;

/// What a fit hands to [`table`]: its coefficients, the covariance it
/// computed and of which kind, the scale of its coefficients and, for a
/// model-based covariance whose dispersion is estimated, the residual degrees
/// of freedom of the t reference R's `summary` uses.
pub(crate) struct TableParts<'a> {
    pub coefficients: &'a [f64],
    /// The names of the coefficients, positional when `None`.
    pub names: Option<&'a [String]>,
    pub covariance: Option<&'a Covariance>,
    pub computed: Option<VarianceKind>,
    pub effect: EffectScale,
    pub t_df: Option<f64>,
}

/// The coefficient table of `parts` at `level`, by the data's column names,
/// positional when it had none.
///
/// # Errors
///
/// [`Error::NoCovariance`] when `asked` is not the covariance the fit
/// computed.
pub(crate) fn table(
    parts: &TableParts<'_>,
    level: Level,
    asked: VarianceKind,
) -> Result<Coefficients, Error> {
    let covariance = match (parts.covariance, parts.computed) {
        (Some(covariance), Some(computed)) if computed == asked => covariance.clone(),
        _ => return Err(Error::NoCovariance { asked }),
    };
    let estimates: Vec<Option<f64>> = parts.coefficients.iter().copied().map(Some).collect();
    Ok(epistat_stats::coefficients(
        parts.names.map_or_else(
            || Coefficients::positional_names(estimates.len()),
            <[String]>::to_vec,
        ),
        &estimates,
        covariance,
        level,
        asked,
        parts.effect,
        parts.t_df,
    )?)
}

/// The diagnostics of a fit with the metadata `meta`, under the acceptances
/// `accepted`.
pub(crate) fn diagnostics(meta: &FitMetadata, accepted: Acceptances) -> Diagnostics {
    Diagnostics::new(accepted).with_convergence(meta.converged, meta.iterations)
}

/// The printed form of a fit: its title, its default coefficient table, and
/// a line for each concern its diagnostics hold.
pub(crate) fn display<T>(fit: &T, title: &str, f: &mut fmt::Formatter<'_>) -> fmt::Result
where
    T: Tidy<Error = Error>,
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
