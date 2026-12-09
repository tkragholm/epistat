//! The engine forms of [`clogit`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[allow(unused_imports)]
use super::*;

/// The rows of matched sets: whether each row is a case, its set, and the
/// optional columns of an offset, case weights and clusters, one value per
/// row. [`fit`] checks them.
#[derive(Debug, Clone, Copy)]
pub struct MatchedSets<'a> {
    /// Whether the row is a case.
    pub case: &'a [bool],
    /// The matched set of the row. The codes may be any `u32` values.
    pub set: &'a [u32],
    /// A term added to the linear predictor of every row.
    pub offset: Option<&'a [f64]>,
    /// Case weights. An error with [`ClogitMethod::Exact`], which has no
    /// weights.
    pub weight: Option<&'a [f64]>,
    /// Cluster codes for a robust variance. An error with
    /// [`ClogitMethod::Exact`].
    pub cluster: Option<&'a [u32]>,
}

/// What [`fit`] takes besides the data.
#[derive(Debug, Clone, PartialEq)]
pub struct ClogitOptions {
    /// The treatment of sets with more than one case. `Exact`, as in `clogit`.
    pub method: ClogitMethod,
    /// Starting coefficients, as `init` of `coxph`.
    pub start: Option<Vec<f64>>,
    /// The largest number of trial points, `iter.max` of `coxph.control`.
    pub max_iterations: usize,
    /// The relative change of the log likelihood at convergence, `eps` of
    /// `coxph.control`.
    pub tolerance: f64,
}

/// Conditional logistic regression of the cases of `sets` on the columns of
/// `x` within their matched sets, as `survival::clogit`.
///
/// The columns of `sets` and the rows of `x` have one entry per row of the
/// data. Rows with a weight of 0 are left
/// out of the fit, and counted in `n_rows`. See the module documentation for
/// the likelihood and for what the result holds.
///
/// # Errors
///
/// An input error when the columns differ in length,
/// when `x` has no column or a value that is not finite, for the invalid
/// weights, offset, starting values and `tolerance` that [`cox::fit`](crate::cox::fit)
/// refuses, and with the exact method when case weights or clusters are given.
pub fn fit(
    sets: &MatchedSets<'_>,
    x: MatRef<'_, f64>,
    opts: &ClogitOptions,
) -> Result<CoxModelFit> {
    let (case, set) = (sets.case, sets.set);
    check_lengths(&[("case", case.len()), ("set", set.len()), ("x", x.nrows())])?;
    let time = vec![1.0f64; case.len()];
    let status: Vec<i32> = case.iter().map(|&c| i32::from(c)).collect();
    let mut builder = SurvData::builder(&time, &status).stratum(set);
    if let Some(weight) = sets.weight {
        builder = builder.prior_weight(weight);
    }
    if let Some(cluster) = sets.cluster {
        builder = builder.cluster(cluster);
    }
    if let Some(offset) = sets.offset {
        builder = builder.offset(offset);
    }
    let data = builder.build()?;
    let cox = Cox::engine()
        .ties(match opts.method {
            ClogitMethod::Exact => CoxTies::Exact,
            ClogitMethod::Approximate | ClogitMethod::Breslow => CoxTies::Breslow,
            ClogitMethod::Efron => CoxTies::Efron,
        })
        .with_start(opts.start.clone())
        .max_iterations(opts.max_iterations)
        .tolerance(opts.tolerance);
    let mut fit = cox_fit(&data, x, &cox)?;
    fit.record.model = CoxModel::ConditionalLogit;
    Ok(fit)
}
