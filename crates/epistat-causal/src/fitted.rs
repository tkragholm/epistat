//! What every result of the crate shares: the long table the bindings
//! export, the printed form, and the diagnostics of a result that records
//! no concern.

use core::fmt;

use epistat_core::{Acceptances, Coefficients, Col, Diagnostics, Table, Tidy};

/// The diagnostics of a result with no concern recorded and nothing
/// accepted.
pub(crate) static CLEAN: Diagnostics = Diagnostics::new(Acceptances::none());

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

/// The printed form of a result: its title, its default coefficient table,
/// and a line for each concern its diagnostics hold.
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

/// The printed form of a two-arm result: its title, the two means with their
/// difference and ratio, and a line for each concern its diagnostics hold.
pub(crate) fn display_contrast(
    f: &mut fmt::Formatter<'_>,
    title: &str,
    contrast: &epistat_core::Contrast,
    diagnostics: &Diagnostics,
) -> fmt::Result {
    writeln!(f, "{title}")?;
    match f.precision() {
        Some(d) => write!(f, "{contrast:.d$}")?,
        None => write!(f, "{contrast}")?,
    }
    let lines = diagnostics.to_string();
    if !lines.is_empty() {
        write!(f, "\n{lines}")?;
    }
    Ok(())
}

/// Implements [`Fitted`](epistat_core::Fitted) and `Display` for a result
/// that implements [`Tidy`]: the diagnostics from the expression after
/// `diagnostics` ([`CLEAN`] for a result that records no concern), the
/// glance from the expression after `glance`, both of `$s`, and the title
/// its printed form starts with.
macro_rules! fitted {
    ($ty:ty, $title:expr, |$s:ident| diagnostics $diagnostics:expr, glance $glance:expr) => {
        impl epistat_core::Fitted for $ty {
            type Error = crate::Error;

            fn diagnostics(&self) -> &epistat_core::Diagnostics {
                let $s = self;
                let _ = $s;
                $diagnostics
            }

            fn glance(&self) -> epistat_core::Glance {
                let $s = self;
                $glance
            }

            fn to_table(&self) -> epistat_core::Table<'static> {
                crate::fitted::tidy_table(self)
            }
        }

        impl core::fmt::Display for $ty {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                crate::fitted::display(self, $title, f)
            }
        }
    };
}

pub(crate) use fitted;

/// The weights of a weighting method as one long, owned table: one row per
/// row of the data, with the columns `weight`, `sample_weight` and, where
/// the method fits one, `propensity`.
pub(crate) fn weights_table(
    weights: &[f64],
    sample_weight: &[f64],
    propensity: Option<&[f64]>,
) -> Table<'static> {
    let mut table = Table::builder()
        .f64("weight", Col::from_vec(weights.to_vec()))
        .f64("sample_weight", Col::from_vec(sample_weight.to_vec()));
    if let Some(propensity) = propensity {
        table = table.f64("propensity", Col::from_vec(propensity.to_vec()));
    }
    table
        .build()
        .expect("the weight columns have one length and distinct names")
}

/// The printed form of a weighting result: its title, the population, the
/// summary of each group's weights, and a line for each concern its
/// diagnostics hold.
pub(crate) fn display_weights(
    f: &mut fmt::Formatter<'_>,
    title: &str,
    estimand: &dyn fmt::Display,
    groups: &[(&str, crate::balance::GroupSummary)],
    diagnostics: &Diagnostics,
) -> fmt::Result {
    writeln!(f, "{title} for the {estimand}")?;
    for (name, group) in groups {
        write!(
            f,
            "{name}: n = {}, weights {:.4} to {:.4}",
            group.n, group.min, group.max
        )?;
        match group.effective_sample_size {
            Some(ess) => writeln!(f, ", effective sample size {ess:.1}")?,
            None => writeln!(f)?,
        }
    }
    let lines = diagnostics.to_string();
    if !lines.is_empty() {
        write!(f, "{lines}")?;
    }
    Ok(())
}

/// Named estimates as one long, owned table: one row per estimate, with the
/// columns `term`, `estimate`, `se`, `p_value`, `lower` and `upper`. An
/// estimate that is `None`, or an undefined number, is a null.
pub(crate) fn estimates_table(rows: &[(&str, Option<&epistat_core::Estimate>)]) -> Table<'static> {
    let column = |f: fn(&epistat_core::Estimate) -> Option<f64>| -> Col<'static, f64> {
        let values: Vec<Option<f64>> = rows.iter().map(|(_, e)| e.and_then(f)).collect();
        Col::from_options(&values)
    };
    Table::builder()
        .text(
            "term",
            rows.iter().map(|(name, _)| (*name).to_owned()).collect::<Vec<String>>(),
        )
        .f64("estimate", column(|e| Some(e.estimate)))
        .f64("se", column(|e| e.se))
        .f64("p_value", column(|e| e.p_value))
        .f64("lower", column(|e| e.interval.and_then(|i| i.lower)))
        .f64("upper", column(|e| e.interval.and_then(|i| i.upper)))
        .build()
        .expect("the columns of an estimates table have one length and distinct names")
}

/// The printed form of named estimates: the title, a line per estimate, and
/// a line for each concern the diagnostics hold.
pub(crate) fn display_estimates(
    f: &mut fmt::Formatter<'_>,
    title: &str,
    rows: &[(&str, Option<&epistat_core::Estimate>)],
    diagnostics: &Diagnostics,
) -> fmt::Result {
    writeln!(f, "{title}")?;
    for (name, estimate) in rows {
        match estimate {
            Some(estimate) => writeln!(f, "{name}: {estimate}")?,
            None => writeln!(f, "{name}: undefined")?,
        }
    }
    let lines = diagnostics.to_string();
    if !lines.is_empty() {
        write!(f, "{lines}")?;
    }
    Ok(())
}
