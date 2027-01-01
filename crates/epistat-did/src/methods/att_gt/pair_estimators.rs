//! Repeated cross-section $\mathrm{ATT}(g,t)$ with covariate adjustment,
//! `did::att_gt(panel = FALSE)`.
//!
//! Each cell takes the rows of its two periods, the cohort's as treated and
//! the comparison group's as controls, and fits a two-period repeated
//! cross-section estimator. The input is first pre-processed as `did` does it
//! (see [`AttGtSample`](super::AttGtSample)). Influence vectors have one entry
//! per kept row, indexed by [`AttGtSample::units`](super::AttGtSample::units),
//! and a cell fitted on $n_{\text{cell}}$ of the $n$ rows has its vector
//! scaled by $n / n_{\text{cell}}$, so that $\sqrt{\sum_i \psi_i^2} / n$ is
//! its standard error.

use crate::error::Error;
use crate::methods::drdid::ipw_or::{
    estimate_ipw_did_repeated_cross_section, estimate_or_did_repeated_cross_section,
};
use crate::methods::drdid::repeated::estimate_drdid_repeated_cross_section;
use crate::methods::drdid::repeated_efficient::estimate_drdid_repeated_efficient;
use crate::types::{DrDidConfig, DrDidError, DrDidEstimate, DrDidRepeatedObservation};
use crate::util::usize_to_f64;
use epistat_linalg::serial;
use rayon::prelude::*;

use super::panel_pairs::{OverlapRows, check_overlap};
use super::preprocess::{Prepared, Route, cell_grid, preprocess};
use super::rows::Rows;
use super::{Attempt, CellFit, Comparison, Config, FitFailure, Output, Overlap, SkipReason};

/// A two-period repeated cross-section estimator.
type PairEstimator =
    fn(&[DrDidRepeatedObservation], DrDidConfig) -> Result<DrDidEstimate, DrDidError>;

/// The estimator of each cell on a repeated cross-section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Estimator {
    /// The locally efficient doubly robust estimator, `DRDID::drdid_rc`, as
    /// `did::att_gt(est_method = "dr", panel = FALSE)`.
    DoublyRobust,
    /// The traditional doubly robust estimator, `DRDID::drdid_rc1`.
    TraditionalDoublyRobust,
    /// `DRDID::std_ipw_did_rc`.
    InverseProbabilityWeighting,
    /// `DRDID::reg_did_rc`.
    OutcomeRegression,
}

impl Estimator {
    fn pair_estimator(self) -> PairEstimator {
        match self {
            Self::DoublyRobust => estimate_drdid_repeated_efficient,
            Self::TraditionalDoublyRobust => estimate_drdid_repeated_cross_section,
            Self::InverseProbabilityWeighting => estimate_ipw_did_repeated_cross_section,
            Self::OutcomeRegression => estimate_or_did_repeated_cross_section,
        }
    }
}

/// [`check_overlap`] on the rows of a repeated cross-section cell. `pooled`
/// when the fit identifies its columns on all rows together.
pub(super) fn check_pair_overlap(
    rows: &[DrDidRepeatedObservation],
    config: Config,
    uses_propensity: bool,
    pooled: bool,
    overlap: &mut Option<Overlap>,
) -> Result<(), SkipReason> {
    let feature_count = rows.first().map_or(1, |row| row.covariates.len() + 1);
    let mut design = Vec::with_capacity(rows.len() * feature_count);
    for row in rows {
        design.push(1.0);
        design.extend_from_slice(&row.covariates);
    }
    let treated: Vec<f64> = rows
        .iter()
        .map(|row| f64::from(u8::from(row.treated)))
        .collect();
    let group: Vec<usize> = rows
        .iter()
        .map(|row| {
            if pooled {
                0
            } else {
                2 * usize::from(row.treated) + usize::from(row.post_period)
            }
        })
        .collect();
    let weights: Vec<f64> = rows.iter().map(|row| row.weight).collect();
    check_overlap(
        &OverlapRows {
            design: &design,
            feature_count,
            treated: &treated,
            group: &group,
            weights: &weights,
        },
        config,
        uses_propensity,
        overlap,
    )
}

/// Whether row `i` of cohort `cohort` is in cell `(group, time)` against
/// `baseline_time`, and as treated (`Some(true)`) or comparison.
///
/// Not-yet-treated eligibility is judged at the LATER of the two periods, not
/// at `time`. Under a universal base period a pre-treatment cell has
/// `baseline > time`, and a unit treated in between is already treated when
/// the baseline is read, as in `did` 2.5.1.
fn pair_role(
    rows: &Rows<'_>,
    i: usize,
    cohort: Option<i64>,
    (group, time, baseline_time): (i64, i64, i64),
    comparison_group: Comparison,
    anticipation: i64,
) -> Option<bool> {
    let period = rows.period[i];
    if period != baseline_time && period != time {
        return None;
    }
    if cohort == Some(group) {
        return Some(true);
    }
    super::is_control_for_pair(
        cohort,
        rows.comparison_cohort(i),
        group,
        time.max(baseline_time),
        comparison_group,
        anticipation,
    )
    .then_some(false)
}

/// The rows of cell `(group, time)` against `baseline_time`, with their
/// influence positions.
fn build_prepared_pair_rows(
    rows: &Rows<'_>,
    prepared: &Prepared,
    cell: (i64, i64, i64),
    config: Config,
) -> (Vec<DrDidRepeatedObservation>, Vec<usize>) {
    let (own, positions): (Vec<(usize, bool)>, Vec<usize>) = prepared
        .rows
        .iter()
        .enumerate()
        .filter_map(|(k, &i)| {
            let treated = pair_role(
                rows,
                i,
                prepared.cohort[k],
                cell,
                config.comparison_group,
                config.anticipation,
            )?;
            Some(((i, treated), prepared.position[k]))
        })
        .unzip();
    (rows.pair_rows(&own, cell.1), positions)
}

/// The rows of cell `(group, time)` against `baseline_time` among all rows,
/// without pre-processing, with their row numbers.
pub(super) fn build_pair_rows(
    rows: &Rows<'_>,
    cell: (i64, i64, i64),
    config: Config,
) -> (Vec<DrDidRepeatedObservation>, Vec<usize>) {
    let own: Vec<(usize, bool)> = (0..rows.len())
        .filter_map(|i| {
            let treated = pair_role(
                rows,
                i,
                rows.cohort[i],
                cell,
                config.comparison_group,
                config.anticipation,
            )?;
            Some((i, treated))
        })
        .collect();
    let indices = own.iter().map(|&(i, _)| i).collect();
    (rows.pair_rows(&own, cell.1), indices)
}

/// The cell fit of one repeated cross-section cell, with its influence
/// function written to `aligned`, zeros with one entry per position.
fn estimate_rc_cell(
    pair_rows: &[DrDidRepeatedObservation],
    pair_positions: &[usize],
    config: Config,
    estimator: Estimator,
    overlap: &mut Option<Overlap>,
    aligned: &mut [f64],
) -> Result<CellFit, SkipReason> {
    if let Some(reason) = missing_pair_cell(pair_rows) {
        return Err(reason);
    }
    // `did` checks overlap for its doubly robust and weighting estimators.
    let uses_propensity = estimator != Estimator::OutcomeRegression;
    let pooled = estimator == Estimator::InverseProbabilityWeighting;
    check_pair_overlap(pair_rows, config, uses_propensity, pooled, overlap)?;
    let fit = (estimator.pair_estimator())(pair_rows, config.drdid)
        .map_err(|error| SkipReason::FitFailed(super::panel_pairs::fit_failure(&error)))?;
    if fit.influence_function.len() != pair_rows.len() {
        return Err(SkipReason::FitFailed(FitFailure::Other));
    }
    let scale = usize_to_f64(aligned.len()) / usize_to_f64(pair_rows.len());
    for (local, &position) in pair_positions.iter().enumerate() {
        aligned[position] = fit.influence_function[local] * scale;
    }
    if !fit.att.is_finite() || aligned.iter().any(|value| !value.is_finite()) {
        return Err(SkipReason::NotFinite);
    }
    Ok(CellFit {
        att: fit.att,
        se: fit.se,
        ci_low: fit.ci_low,
        ci_high: fit.ci_high,
        treated_n: fit.treated_n,
        control_n: fit.control_n,
        total_weight: fit.total_weight,
        columns_dropped: fit.design_columns_dropped,
    })
}

/// Repeated cross-section $\mathrm{ATT}(g,t)$, `did::att_gt(..., panel = FALSE)`,
/// with the influence vectors indexed by the kept rows.
///
/// # Errors
/// The errors of [`preprocess`], and [`Error::NoEstimableCells`] if no cell
/// is fitted. A cell that cannot be fitted is returned with its reason.
pub(super) fn estimate(
    rows: &Rows<'_>,
    config: Config,
    estimator: Estimator,
) -> Result<Output, Error> {
    let prepared = preprocess(rows, config, Route::RepeatedCrossSection)?;
    let (attempts, influence) = fit_cells(&prepared, config, |cell, overlap, influence| {
        let (pair_rows, pair_positions) = build_prepared_pair_rows(rows, &prepared, cell, config);
        estimate_rc_cell(
            &pair_rows,
            &pair_positions,
            config,
            estimator,
            overlap,
            influence,
        )
    });
    super::finish(attempts, influence, prepared.sample, Vec::new())
}

/// `fit` on every cell of the sample, in parallel, with the influence
/// functions of the fitted cells column after column. `fit` is given the cell
/// `(group, time, base)`, a place for its overlap check and its column of
/// zeros, one entry per position.
pub(super) fn fit_cells(
    prepared: &Prepared,
    config: Config,
    fit: impl Fn((i64, i64, i64), &mut Option<Overlap>, &mut [f64]) -> Result<CellFit, SkipReason>
    + Sync,
) -> (Vec<Attempt>, Vec<f64>) {
    let cells: Vec<(i64, i64, i64)> = prepared
        .sample
        .cohorts
        .iter()
        .flat_map(|&group| {
            cell_grid(&prepared.sample.periods, group, config)
                .into_iter()
                .map(move |(time, base)| (group, time, base))
        })
        .collect();
    // With a cell for every thread, each runs on one: a thread that waited
    // within a cell would take up another and hold the rows of both.
    let alone = serial::active() || cells.len() >= rayon::current_num_threads();
    let n = prepared.position_count();
    let fitted: Vec<(Attempt, Vec<f64>)> = cells
        .par_iter()
        .map(|&(group, time, base)| {
            let mut overlap = None;
            let mut column = vec![0.0; n];
            let mut run = || fit((group, time, base), &mut overlap, &mut column);
            let result = if alone { serial::run(run) } else { run() };
            if result.is_err() {
                column = Vec::new();
            }
            let attempt = Attempt {
                group,
                time,
                base,
                result,
                overlap,
                efficient: None,
            };
            (attempt, column)
        })
        .collect();
    let mut influence = Vec::with_capacity(fitted.iter().map(|(_, column)| column.len()).sum());
    let attempts = fitted
        .into_iter()
        .map(|(attempt, column)| {
            influence.extend_from_slice(&column);
            attempt
        })
        .collect();
    (attempts, influence)
}

/// The first of the four arms of a repeated cross-section cell that has no
/// row.
pub(super) fn missing_pair_cell(rows: &[DrDidRepeatedObservation]) -> Option<SkipReason> {
    let (treated_pre, treated_post, control_pre, control_post) = cell_counts(rows);
    [
        (treated_pre == 0, SkipReason::NoTreatedBase),
        (treated_post == 0, SkipReason::NoTreatedLater),
        (control_pre == 0, SkipReason::NoComparisonBase),
        (control_post == 0, SkipReason::NoComparisonLater),
    ]
    .into_iter()
    .find_map(|(is_missing, reason)| is_missing.then_some(reason))
}

fn cell_counts(rows: &[DrDidRepeatedObservation]) -> (usize, usize, usize, usize) {
    let mut treated_pre = 0_usize;
    let mut treated_post = 0_usize;
    let mut control_pre = 0_usize;
    let mut control_post = 0_usize;

    for row in rows {
        match (row.treated, row.post_period) {
            (true, false) => treated_pre += 1,
            (true, true) => treated_post += 1,
            (false, false) => control_pre += 1,
            (false, true) => control_post += 1,
        }
    }

    (treated_pre, treated_post, control_pre, control_post)
}
