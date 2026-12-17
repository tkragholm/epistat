//! Panel $\mathrm{ATT}(g,t)$ with covariate adjustment,
//! `did::att_gt(panel = TRUE)`.
//!
//! [`super::pair_estimators`] treats the two periods of a cell as independent
//! samples, which is right for repeated cross-sections. On a panel they are
//! the same units observed twice, and each cell here is a two-period panel
//! estimator on the outcome changes of the units observed in both periods:
//! `DRDID::drdid_panel`, `std_ipw_did_panel` or `reg_did_panel`, as `did`
//! calls them for `est_method = "dr"`, `"ipw"` and `"reg"`.
//!
//! # Influence vectors
//!
//! One unit is one observation, so every cell's influence vector has one
//! entry per unit, indexed by position in the sorted codes of the units the
//! pre-processing kept ([`AttGtSample::units`](super::AttGtSample::units));
//! units absent from a cell carry zero. A cell fitted on $n_{\text{cell}}$
//! of the $n$ units has its vector scaled by $n / n_{\text{cell}}$, so that,
//! as in `did`,
//!
//! $$
//! \mathrm{se} = \frac{1}{n} \sqrt{\sum_{i=1}^{n} \psi_i^2}
//! $$
//!
//! for every cell, and the vectors of different cells are on one scale for the
//! aggregations, the bands and the `HonestDiD` covariance. A row-indexed
//! vector would be wrong by a factor of the number of periods.
//!
//! # Cells with the same nuisance models
//!
//! The propensity score, its overlap check and the choice of design columns
//! depend on a cell's units, with their arms, weights and covariates, and not
//! on the outcome. Two cells of one cohort therefore share them when the same
//! units are observed in both and each unit's covariates have the same values
//! at the cells' earlier periods, which is every cell of a cohort on a
//! balanced panel whose covariates do not change over time. [`estimate`]
//! finds such cells by comparing their units and covariate values, fits the
//! nuisance models once for them, and does the same for several outcomes.
//! Cells run in parallel, and no result depends on which were shared or on
//! the number of threads.
//!
//! An unbalanced panel under
//! [`UnbalancedPanel::RepeatedCrossSection`](super::UnbalancedPanel) is fitted
//! by the repeated cross-section estimators on each cell's rows, and each
//! unit's rows are summed in its entry.

use crate::error::Error;
use crate::inference::standard_error_from_influence;
use crate::methods::drdid::ipw_or::{
    estimate_ipw_did_panel_flat, estimate_ipw_did_repeated_cross_section,
    estimate_or_did_panel_flat, estimate_or_did_repeated_cross_section,
};
use crate::methods::drdid::panel::{PanelDesign, PanelFlatInput, PanelScore, estimate_on};
use crate::methods::drdid::repeated_efficient::estimate_drdid_repeated_efficient;
use crate::methods::drdid::{DEPENDENCE_TOLERANCE, prune_design};
use crate::types::{
    DidCell, DrDidError, DrDidEstimate, DrDidRepeatedObservation, TimePeriod, TreatmentGroup,
};

use epistat_linalg::serial;
use rayon::prelude::*;

use super::preprocess::{Prepared, Route, cell_grid, preprocess};
use super::rows::Rows;
use super::{Attempt, CellFit, Config, FitFailure, Output, Overlap, OverlapDesign, SkipReason};

/// A fitted cell and its influence vector, or the reason it could not be
/// fitted. The vector of a panel cell has one entry per unit of the cell, that
/// of a cell fitted as repeated cross-sections one per unit of the sample.
type Fitted = Result<(CellFit, Vec<f64>), SkipReason>;

/// The estimator of each cell, as `did::att_gt`'s `est_method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Estimator {
    /// `"dr"`: `DRDID::drdid_panel`, or `drdid_rc` on an unbalanced panel.
    DoublyRobust,
    /// `"ipw"`: `DRDID::std_ipw_did_panel`, or `std_ipw_did_rc`.
    InverseProbabilityWeighting,
    /// `"reg"`: `DRDID::reg_did_panel`, or `reg_did_rc`.
    OutcomeRegression,
}

impl Estimator {
    /// Whether the estimator fits a propensity score, which is when `did`
    /// checks overlap.
    pub(super) fn uses_propensity(self) -> bool {
        self != Self::OutcomeRegression
    }
}

/// No row, in the tables of [`PanelIndex`].
const ABSENT: u32 = u32::MAX;

/// The rows of a panel by period and unit.
struct PanelIndex {
    /// Per period of the sample, the row of each unit, [`ABSENT`] for a unit
    /// not observed in it.
    row: Vec<Vec<u32>>,
    /// Per period, a row of the same unit with the same covariates and
    /// weight as the unit's own: the first of the run of such rows it is in.
    /// Equal entries are therefore equal rows of a design.
    design_row: Vec<Vec<u32>>,
    /// The cohort each unit was matched to as a comparator.
    comparison: Vec<Option<i64>>,
}

impl PanelIndex {
    fn new(rows: &Rows<'_>, prepared: &Prepared) -> Self {
        let periods = &prepared.sample.periods;
        let units = prepared.position_count();
        let mut row = vec![vec![ABSENT; units]; periods.len()];
        let mut comparison = vec![None; units];
        for (&i, &unit) in prepared.rows.iter().zip(&prepared.position) {
            // Every kept row is in a period of the sample, and a panel has no
            // more rows than `u32` numbers.
            if let (Ok(period), Ok(code)) =
                (periods.binary_search(&rows.period[i]), u32::try_from(i))
            {
                row[period][unit] = code;
                comparison[unit] = rows.comparison_cohort(i);
            }
        }
        let mut design_row = row.clone();
        for unit in 0..units {
            let mut last = ABSENT;
            for period in &mut design_row {
                let own = period[unit];
                if own == ABSENT {
                    continue;
                }
                if last == ABSENT || !rows.same_design(last as usize, own as usize) {
                    last = own;
                }
                period[unit] = last;
            }
        }
        Self {
            row,
            design_row,
            comparison,
        }
    }
}

/// The units of one `(g, t)` cell: those observed at both its periods, in
/// ascending position.
struct CellUnits {
    /// Position in the sorted distinct units, which the influence vectors are
    /// aligned on.
    position: Vec<u32>,
    baseline_row: Vec<u32>,
    follow_up_row: Vec<u32>,
    /// The row whose covariates and weight the cell takes, as
    /// [`PanelIndex::design_row`]: that of the earlier of the cell's two
    /// periods, as `did` takes it. That is the base period except in a
    /// pre-treatment cell under a universal base, whose base is later.
    design_row: Vec<u32>,
    treated: Vec<bool>,
}

impl CellUnits {
    /// The units of the cell `(group, time)` against `baseline_time`.
    ///
    /// Not-yet-treated eligibility is judged at the later of the two periods,
    /// as in `did`: under a universal base a pre-treatment cell has its base
    /// after `time`, and a unit treated between the two is treated at the
    /// base.
    fn of(
        index: &PanelIndex,
        prepared: &Prepared,
        (group, time, baseline_time): (i64, i64, i64),
        config: Config,
    ) -> Self {
        let mut units = Self {
            position: Vec::new(),
            baseline_row: Vec::new(),
            follow_up_row: Vec::new(),
            design_row: Vec::new(),
            treated: Vec::new(),
        };
        let periods = &prepared.sample.periods;
        let (Ok(base), Ok(follow_up)) = (
            periods.binary_search(&baseline_time),
            periods.binary_search(&time),
        ) else {
            return units;
        };
        let design_row = &index.design_row[base.min(follow_up)];
        let observed = index.row[base].iter().zip(&index.row[follow_up]);
        for (position, ((&before, &after), unit)) in observed.zip(0_u32..).enumerate() {
            if before == ABSENT || after == ABSENT {
                continue;
            }
            let cohort = prepared.sample.groups[position];
            let treated = cohort == Some(group);
            if treated
                || super::is_control_for_pair(
                    cohort,
                    index.comparison[position],
                    group,
                    time.max(baseline_time),
                    config.comparison_group,
                    config.anticipation,
                )
            {
                units.position.push(unit);
                units.baseline_row.push(before);
                units.follow_up_row.push(after);
                units.design_row.push(design_row[position]);
                units.treated.push(treated);
            }
        }
        units
    }
}

/// Whether row `i`, of cohort `cohort` after the pre-processing, is in the
/// cell `(group, time)` against `baseline_time`, and as treated (`Some(true)`)
/// or comparison (`Some(false)`).
///
/// Not-yet-treated eligibility is judged at the later of the two periods, as
/// in `did`: under a universal base a pre-treatment cell has its base after
/// `time`, and a unit treated between the two is treated at the base.
fn cell_role(
    rows: &Rows<'_>,
    i: usize,
    cohort: Option<i64>,
    (group, time, baseline_time): (i64, i64, i64),
    config: Config,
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
        config.comparison_group,
        config.anticipation,
    )
    .then_some(false)
}

/// Why a two-period fit failed, one kind per error, so a caller counting
/// skipped cells can tell a non-finite outcome from a singular design.
pub(super) fn fit_failure(error: &DrDidError) -> FitFailure {
    use DrDidError as E;
    match error {
        E::EmptyInput => FitFailure::Empty,
        E::NoTreated => FitFailure::NoTreated,
        E::NoControl => FitFailure::NoComparison,
        E::InvalidWeight { .. } => FitFailure::InvalidWeight,
        E::InvalidOutcome { .. } => FitFailure::InvalidOutcome,
        E::InvalidCovariate { .. } => FitFailure::InvalidCovariate,
        E::PropensityFit => FitFailure::Propensity,
        E::Separation => FitFailure::Separation,
        E::SingularSystem => FitFailure::Singular,
        _ => FitFailure::Other,
    }
}

/// The cell's numbers from a two-period fit.
const fn cell_fit(fit: &DrDidEstimate, se: f64, ci: (f64, f64)) -> CellFit {
    CellFit {
        att: fit.att,
        se,
        ci_low: ci.0,
        ci_high: ci.1,
        treated_n: fit.treated_n,
        control_n: fit.control_n,
        total_weight: fit.total_weight,
        columns_dropped: fit.design_columns_dropped,
    }
}

/// The rows of a cell that its overlap check reads.
pub(super) struct OverlapRows<'a> {
    /// Row-major, intercept first, `feature_count` columns.
    pub design: &'a [f64],
    pub feature_count: usize,
    pub treated: &'a [f64],
    /// The group of each row within which the cell's fit has to identify a
    /// column. Doubly robust: the arm in a panel, the arm and period in a
    /// cross-section. Weighting: one group, as it fits the score alone.
    pub group: &'a [usize],
    pub weights: &'a [f64],
}

/// The overlap diagnostic of a cell, and whether the cell is refused: under
/// [`PoorOverlap`](super::PoorOverlap), for the doubly
/// robust and weighting estimators, when the largest score is at least 0.999
/// or the check's logistic fit fails. `did` sets such a cell to NA.
pub(super) fn check_overlap(
    rows: &OverlapRows<'_>,
    config: Config,
    uses_propensity: bool,
    overlap: &mut Option<Overlap>,
) -> Result<(), SkipReason> {
    let max_propensity = match config.overlap_design {
        OverlapDesign::Full => {
            super::overlap::max_propensity(rows.design, rows.feature_count, rows.treated)
        }
        OverlapDesign::Fitted => {
            let fitted = prune_design(
                rows.design,
                rows.feature_count,
                rows.group,
                rows.weights,
                DEPENDENCE_TOLERANCE,
            )
            .map_err(|error| SkipReason::FitFailed(fit_failure(&error)))?;
            super::overlap::max_propensity(&fitted.design_flat, fitted.feature_count, rows.treated)
        }
    };
    refuse_poor_overlap(max_propensity, config, uses_propensity, overlap)
}

/// Records the largest score of the overlap check in `overlap`, and refuses
/// the cell by the rule of [`check_overlap`].
fn refuse_poor_overlap(
    max_propensity: Option<f64>,
    config: Config,
    uses_propensity: bool,
    overlap: &mut Option<Overlap>,
) -> Result<(), SkipReason> {
    *overlap = Some(Overlap { max_propensity });
    if !config.refuse_poor_overlap || !uses_propensity {
        return Ok(());
    }
    match max_propensity {
        None => Err(SkipReason::OverlapFitFailed),
        Some(score) if score >= super::overlap::OVERLAP_THRESHOLD => Err(SkipReason::PoorOverlap),
        Some(_) => Ok(()),
    }
}

/// What the cells with the units of one design share, whatever their
/// outcome.
struct CellDesign {
    weights: Vec<f64>,
    /// Row-major, intercept first.
    design: Vec<f64>,
    feature_count: usize,
    overlap: Option<Overlap>,
    nuisance: Result<CellNuisance, SkipReason>,
}

/// The nuisance models of a [`CellDesign`].
enum CellNuisance {
    /// The doubly robust estimator's design and propensity score.
    DoublyRobust(Box<(PanelDesign, PanelScore)>),
    /// The weighting and regression estimators fit their model with the cell.
    WithTheCell,
}

impl CellDesign {
    /// The design of `units` and the nuisance models of `estimator` on it.
    /// Cells with the same `treated` and `design_row` have the same.
    fn of(rows: &Rows<'_>, units: &CellUnits, config: Config, estimator: Estimator) -> Self {
        // The intercept is prepended here: `xformla = ~ x` means intercept
        // plus x, and the panel estimators take a finished design.
        let feature_count = rows.n_covariates() + 1;
        let mut weights = Vec::with_capacity(units.treated.len());
        let mut design = Vec::with_capacity(units.treated.len() * feature_count);
        for &row in &units.design_row {
            weights.push(rows.weight(row as usize));
            design.push(1.0);
            rows.extend_covariates(row as usize, &mut design);
        }
        let mut shared = Self {
            weights,
            design,
            feature_count,
            overlap: None,
            nuisance: Ok(CellNuisance::WithTheCell),
        };
        shared.nuisance = shared.fit_nuisance(&units.treated, config, estimator);
        shared
    }

    fn fit_nuisance(
        &mut self,
        treated: &[bool],
        config: Config,
        estimator: Estimator,
    ) -> Result<CellNuisance, SkipReason> {
        let treated_count = treated.iter().filter(|&&d| d).count();
        if treated_count == 0 {
            return Err(SkipReason::NoTreated);
        }
        if treated_count == treated.len() {
            return Err(SkipReason::NoComparison);
        }
        let failed = |error| SkipReason::FitFailed(fit_failure(&error));
        if estimator == Estimator::DoublyRobust {
            let fitted = PanelDesign::new(treated, &self.weights, &self.design, self.feature_count);
            let max_propensity = match (config.overlap_design, &fitted) {
                (OverlapDesign::Fitted, Err(error)) => return Err(failed(error.clone())),
                (OverlapDesign::Fitted, Ok(fitted)) => super::overlap::max_propensity(
                    fitted.columns(),
                    fitted.feature_count(),
                    fitted.treated_indicator(),
                ),
                (OverlapDesign::Full, _) => super::overlap::max_propensity(
                    &self.design,
                    self.feature_count,
                    &indicator(treated),
                ),
            };
            refuse_poor_overlap(max_propensity, config, true, &mut self.overlap)?;
            let fitted = fitted.map_err(failed)?;
            let score = PanelScore::new(&fitted, config.drdid).map_err(failed)?;
            return Ok(CellNuisance::DoublyRobust(Box::new((fitted, score))));
        }
        let pooled = estimator == Estimator::InverseProbabilityWeighting;
        let group: Vec<usize> = treated.iter().map(|&d| usize::from(d && !pooled)).collect();
        check_overlap(
            &OverlapRows {
                design: &self.design,
                feature_count: self.feature_count,
                treated: &indicator(treated),
                group: &group,
                weights: &self.weights,
            },
            config,
            estimator.uses_propensity(),
            &mut self.overlap,
        )?;
        Ok(CellNuisance::WithTheCell)
    }

    /// The cell of `units`, whose design this is, for one outcome.
    fn estimate(
        &self,
        units: &CellUnits,
        outcome: &[f64],
        config: Config,
        estimator: Estimator,
    ) -> Fitted {
        let nuisance = self.nuisance.as_ref().map_err(|reason| *reason)?;
        let delta: Vec<f64> = units
            .follow_up_row
            .iter()
            .zip(&units.baseline_row)
            .map(|(&after, &before)| outcome[after as usize] - outcome[before as usize])
            .collect();
        let input = PanelFlatInput {
            treated: &units.treated,
            delta_outcome: &delta,
            weight: &self.weights,
            design_matrix_flat: &self.design,
            feature_count: self.feature_count,
        };
        let fit = match nuisance {
            CellNuisance::DoublyRobust(fitted) => {
                estimate_on(&fitted.0, &fitted.1, &delta, config.drdid)
            }
            CellNuisance::WithTheCell if estimator == Estimator::OutcomeRegression => {
                estimate_or_did_panel_flat(input, config.drdid)
            }
            CellNuisance::WithTheCell => estimate_ipw_did_panel_flat(input, config.drdid),
        }
        .map_err(|error| SkipReason::FitFailed(fit_failure(&error)))?;
        if fit.influence_function.len() != units.treated.len() {
            return Err(SkipReason::FitFailed(FitFailure::Other));
        }
        // A solve that ran to a non-finite number is a failed cell, not a row.
        if !fit.att.is_finite() || !fit.se.is_finite() {
            return Err(SkipReason::NotFinite);
        }
        Ok((
            cell_fit(&fit, fit.se, (fit.ci_low, fit.ci_high)),
            fit.influence_function,
        ))
    }
}

/// 1 for a treated unit and 0 for a comparator.
fn indicator(treated: &[bool]) -> Vec<f64> {
    treated.iter().map(|&d| f64::from(u8::from(d))).collect()
}

/// Buffers of the unbalanced-panel route.
struct RepeatedScratch {
    rows: Vec<DrDidRepeatedObservation>,
    positions: Vec<usize>,
}

/// Estimate one cell of an unbalanced panel by the repeated cross-section
/// estimator on the rows of its two periods, with each unit's rows summed in
/// the influence function.
///
/// This is `did`'s `allow_unbalanced_panel = TRUE`: each row's influence is
/// scaled by $n / n_{\text{rows}}$ and summed by unit, and the standard error is that
/// of the summed vector, which accounts for a unit observed in both periods.
fn estimate_repeated_cell(
    rows: &Rows<'_>,
    prepared: &Prepared,
    cell: (i64, i64, i64),
    config: Config,
    estimator: Estimator,
    scratch: &mut RepeatedScratch,
    overlap: &mut Option<Overlap>,
) -> Fitted {
    scratch.rows.clear();
    scratch.positions.clear();
    let (_, time, _) = cell;
    for (k, &i) in prepared.rows.iter().enumerate() {
        let Some(treated) = cell_role(rows, i, prepared.cohort[k], cell, config) else {
            continue;
        };
        scratch.rows.push(DrDidRepeatedObservation {
            weight: rows.weight(i),
            covariates: rows.covariates_of(i),
            ..DrDidRepeatedObservation::new(
                DidCell::from_parts(
                    if treated {
                        TreatmentGroup::Treated
                    } else {
                        TreatmentGroup::Control
                    },
                    TimePeriod::from_bool(rows.period[i] == time),
                ),
                rows.outcome[i],
            )
        });
        scratch.positions.push(prepared.position[k]);
    }
    if let Some(reason) = super::pair_estimators::missing_pair_cell(&scratch.rows) {
        return Err(reason);
    }
    super::pair_estimators::check_pair_overlap(
        &scratch.rows,
        config,
        estimator.uses_propensity(),
        estimator == Estimator::InverseProbabilityWeighting,
        overlap,
    )?;
    let fit = match estimator {
        Estimator::DoublyRobust => estimate_drdid_repeated_efficient(&scratch.rows, config.drdid),
        Estimator::InverseProbabilityWeighting => {
            estimate_ipw_did_repeated_cross_section(&scratch.rows, config.drdid)
        }
        Estimator::OutcomeRegression => {
            estimate_or_did_repeated_cross_section(&scratch.rows, config.drdid)
        }
    }
    .map_err(|error| SkipReason::FitFailed(fit_failure(&error)))?;
    if !fit.att.is_finite() || !fit.se.is_finite() {
        return Err(SkipReason::NotFinite);
    }
    let unit_count = prepared.position_count();
    let scale =
        crate::util::usize_to_f64(unit_count) / crate::util::usize_to_f64(scratch.rows.len());
    let mut folded = vec![0.0; unit_count];
    for (&unit, value) in scratch.positions.iter().zip(&fit.influence_function) {
        folded[unit] += value * scale;
    }
    let se = standard_error_from_influence(&folded);
    let ci = crate::methods::drdid::confidence_interval(fit.att, se, &folded, config.drdid);
    Ok((cell_fit(&fit, se, ci), folded))
}

/// Panel $\mathrm{ATT}(g,t)$ of each of `outcomes`, `did::att_gt(..., panel =
/// TRUE)`, with the influence vectors indexed by the sorted unit codes of the
/// sample. The outcome of `rows` is not read.
///
/// The input is first pre-processed as `did` does it, and each cell is fitted
/// by the two-period panel estimator on the units observed at both its
/// periods, with the covariates and the weight of the earlier period's row.
/// Under [`UnbalancedPanel::RepeatedCrossSection`](super::UnbalancedPanel) an
/// unbalanced panel is fitted cell by cell with the repeated cross-section
/// estimators, as `did` fits it.
///
/// # Errors
/// The errors of [`preprocess`], which concern every outcome, and for one
/// outcome [`Error::NoEstimableCells`] if no cell is fitted. A cell that
/// cannot be fitted is returned with its reason.
pub(super) fn estimate(
    rows: &Rows<'_>,
    outcomes: &[&[f64]],
    config: Config,
    estimator: Estimator,
) -> Result<Vec<Result<Output, Error>>, Error> {
    let prepared = preprocess(rows, config, Route::Panel)?;
    if prepared.as_repeated {
        return Ok(outcomes
            .iter()
            .map(|outcome| {
                estimate_as_repeated(&rows.with_outcome(outcome), &prepared, config, estimator)
            })
            .collect());
    }

    let index = PanelIndex::new(rows, &prepared);
    let cohorts: Vec<(i64, Vec<(i64, i64)>)> = prepared
        .sample
        .cohorts
        .iter()
        .map(|&group| (group, cell_grid(&prepared.sample.periods, group, config)))
        .collect();
    let fits = outcomes.len() * cohorts.iter().map(|(_, grid)| grid.len()).sum::<usize>();
    // With a fit for every thread, each runs on one.
    let alone = serial::active() || fits >= rayon::current_num_threads();
    let fitted: Vec<Vec<FittedCell>> = cohorts
        .par_iter()
        .map(|(group, grid)| {
            let cells: Vec<(i64, i64, i64)> = grid
                .iter()
                .map(|&(time, baseline_time)| (*group, time, baseline_time))
                .collect();
            let cohort = Cohort {
                rows,
                prepared: &prepared,
                index: &index,
                config,
                estimator,
                alone,
            };
            cohort.fit(&cells, outcomes)
        })
        .collect();

    let unit_count = prepared.position_count();
    Ok((0..outcomes.len())
        .map(|outcome| {
            let cells = || fitted.iter().flatten();
            let estimated = cells().filter(|cell| cell.fitted[outcome].is_ok()).count();
            let mut influence = vec![0.0; estimated * unit_count];
            let mut columns = influence.chunks_exact_mut(unit_count.max(1));
            let attempts = cells()
                .map(|cell| {
                    let result = cell.fitted[outcome].as_ref().map(|(fit, psi)| {
                        if let Some(column) = columns.next() {
                            cell.align(psi, column);
                        }
                        *fit
                    });
                    cell.attempt(result.map_err(|reason| *reason))
                })
                .collect();
            super::finish(attempts, influence, prepared.sample.clone(), Vec::new())
        })
        .collect())
}

/// A cell of one cohort, fitted for each outcome.
struct FittedCell {
    cell: (i64, i64, i64),
    position: Vec<u32>,
    overlap: Option<Overlap>,
    fitted: Vec<Fitted>,
}

impl FittedCell {
    /// Writes the cell's influence vector `psi` into the zeros of `column`,
    /// one entry per unit of the sample.
    ///
    /// The cell's $\psi$ is normalised so that
    /// $\sqrt{\sum_i \psi_i^2} / n_{\text{cell}}$ is its standard error.
    /// Embedded in the whole sample it is scaled by $n / n_{\text{cell}}$, as
    /// `did` does (`if_x <- (n/n1) * att.inf.func`), so that every cell's
    /// vector is on the scale of the full sample.
    fn align(&self, psi: &[f64], column: &mut [f64]) {
        let scale = crate::util::usize_to_f64(column.len()) / crate::util::usize_to_f64(psi.len());
        for (&position, value) in self.position.iter().zip(psi) {
            column[position as usize] = value * scale;
        }
    }

    fn attempt(&self, result: Result<CellFit, SkipReason>) -> Attempt {
        let (group, time, base) = self.cell;
        Attempt {
            group,
            time,
            base,
            result,
            overlap: self.overlap,
            efficient: None,
        }
    }
}

/// What fits the cells of one cohort.
struct Cohort<'a> {
    rows: &'a Rows<'a>,
    prepared: &'a Prepared,
    index: &'a PanelIndex,
    config: Config,
    estimator: Estimator,
    /// Whether the row loops of a fit stay on its thread.
    alone: bool,
}

impl Cohort<'_> {
    fn run<R>(&self, f: impl FnOnce() -> R) -> R {
        if self.alone { serial::run(f) } else { f() }
    }

    /// The fit of each of `cells` for each of `outcomes`, in order.
    fn fit(&self, cells: &[(i64, i64, i64)], outcomes: &[&[f64]]) -> Vec<FittedCell> {
        let units: Vec<CellUnits> = cells
            .par_iter()
            .map(|&cell| CellUnits::of(self.index, self.prepared, cell, self.config))
            .collect();
        // The cells of each distinct design. A unit's arm follows from its
        // cohort, so the design rows say it all.
        let mut designs: Vec<Vec<usize>> = Vec::new();
        for (cell, own) in units.iter().enumerate() {
            match designs
                .iter_mut()
                .find(|shared| units[shared[0]].design_row == own.design_row)
            {
                Some(shared) => shared.push(cell),
                None => designs.push(vec![cell]),
            }
        }
        let mut fitted: Vec<(usize, Option<Overlap>, Vec<Fitted>)> = designs
            .par_iter()
            .flat_map(|shared| {
                let design = self.run(|| {
                    CellDesign::of(self.rows, &units[shared[0]], self.config, self.estimator)
                });
                shared
                    .par_iter()
                    .map(|&cell| {
                        let fits = outcomes
                            .par_iter()
                            .map(|outcome| {
                                self.run(|| {
                                    design.estimate(
                                        &units[cell],
                                        outcome,
                                        self.config,
                                        self.estimator,
                                    )
                                })
                            })
                            .collect();
                        (cell, design.overlap, fits)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        fitted.sort_unstable_by_key(|(cell, _, _)| *cell);
        fitted
            .into_iter()
            .zip(units)
            .map(|((cell, overlap, fitted), units)| FittedCell {
                cell: cells[cell],
                position: units.position,
                overlap,
                fitted,
            })
            .collect()
    }
}

/// The cells of an unbalanced panel fitted as repeated cross-sections.
fn estimate_as_repeated(
    rows: &Rows<'_>,
    prepared: &Prepared,
    config: Config,
    estimator: Estimator,
) -> Result<Output, Error> {
    let mut attempts = Vec::new();
    let mut influence = Vec::new();
    let mut scratch = RepeatedScratch {
        rows: Vec::new(),
        positions: Vec::new(),
    };
    for &group in &prepared.sample.cohorts {
        for (time, baseline_time) in cell_grid(&prepared.sample.periods, group, config) {
            let cell = (group, time, baseline_time);
            let mut overlap = None;
            let fitted = estimate_repeated_cell(
                rows,
                prepared,
                cell,
                config,
                estimator,
                &mut scratch,
                &mut overlap,
            );
            attempts.push(super::record(cell, fitted, overlap, &mut influence));
        }
    }
    super::finish(attempts, influence, prepared.sample.clone(), Vec::new())
}
