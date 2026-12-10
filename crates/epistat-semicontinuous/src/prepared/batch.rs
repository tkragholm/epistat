//! Compact fits of several weight columns side by side.
//!
//! # Algorithm
//!
//! A fit under one weight column spends its time in sums over the rows, each adding its
//! terms in row order, so every addition waits for the one before it. Fits under
//! [`BATCH`] weight columns make the same sums over the same rows with other weights and
//! coefficients. Lane `k` of every accumulator here belongs to weight column `k`, so one
//! vector addition advances all the fits, and the covariates of a row are read once.
//!
//! A pass takes the rows in blocks of [`BLOCK`]. For the coefficients of each lane it
//! forms the linear predictor, the mean, the deviance and, when asked, the sums the next
//! step needs, so no column of the length of the sample is stored:
//!
//! - gamma with log link: $X^\top v$ with $v_i = w_i \left( \eta_i + (y_i - \mu_i) / \mu_i \right)$
//! - logit: $X^\top A X$ with $A = \operatorname{diag}(a_i)$, $a_i = w_i \mu_i (1 - \mu_i)$, and
//!   $X^\top v$ with $v_i = a_i \left( \eta_i + (y_i - \mu_i) / (\mu_i (1 - \mu_i)) \right)$
//!
//! A pass near convergence leaves the sums out, since the last iterate does not use them.
//! When the fit goes on after all, the sums are made by another pass at the same iterate.
//! This choice changes the time and no value.
//!
//! # Same bits as the fit of one column
//!
//! Every lane makes the operations of the one-column fit in the same order: the sums over
//! rows are sequential, the deviance is added over eight positions as in
//! `epistat_stats::sum::lanes`, and $\exp$ and $\log$ do not depend on the position of a
//! value in a slice. A lane whose deviance or mean is not finite, or whose deviance falls too
//! little, needs a halved step, and the one-column fit makes that fit from the start.

use super::{
    CompactGammaControl, CompactRows, PreparedTwoPartDesign, Products, centred_information,
    column_vector, factor_checked, penalty, rises, solve_checked, uncentred_information,
};
use crate::Error;
use crate::glm_part::SUFFICIENT_DECREASE;
use crate::two_part::TwoPartOptions;
use crate::utils::add_ridge_to_diagonal;
use epistat_glm::fit::{coefficient_change, falls_short, promised_decrease};
use epistat_glm::{Family, Link};
use epistat_kernels::math;
use epistat_linalg::{Factor, Mat};
use epistat_stats::sum::lanes;

/// The weight columns that are fitted side by side.
pub const BATCH: usize = 8;

/// Rows of a block: a multiple of the eight positions of the deviance sum.
const BLOCK: usize = 32;

/// Positions of the deviance sum.
const POSITIONS: usize = 8;

/// One value for each weight column.
type Lane = [f64; BATCH];

const ZERO: Lane = [0.0; BATCH];

#[inline]
fn add(acc: &mut Lane, term: &Lane) {
    for (a, t) in acc.iter_mut().zip(term) {
        *a += t;
    }
}

#[inline]
fn add_scaled(acc: &mut Lane, term: &Lane, scale: f64) {
    for (a, t) in acc.iter_mut().zip(term) {
        *a += t * scale;
    }
}

/// The weight columns of a batch, read at the rows of a design.
#[derive(Clone, Copy)]
pub(super) struct BatchWeights<'a> {
    pub(super) columns: [&'a [f64]; BATCH],
    /// The place in the columns of each row of the design, or every row in order.
    pub(super) rows: Option<&'a [usize]>,
}

impl BatchWeights<'_> {
    #[inline]
    fn read(&self, start: usize, out: &mut [Lane]) {
        for (k, column) in self.columns.iter().enumerate() {
            match self.rows {
                None => {
                    for (slot, &w) in out.iter_mut().zip(&column[start..]) {
                        slot[k] = w;
                    }
                }
                Some(rows) => {
                    for (slot, &row) in out.iter_mut().zip(&rows[start..]) {
                        slot[k] = column[row];
                    }
                }
            }
        }
    }
}

/// [`Products`] for every lane.
#[derive(Debug, Default)]
struct BatchProducts {
    lower: Vec<Lane>,
    sums: Vec<Lane>,
    dense_dense: Vec<Lane>,
    binary_dense: Vec<Lane>,
    dense_sums: Vec<Lane>,
}

impl BatchProducts {
    fn clear(&mut self, p: usize, d: usize) {
        for (buffer, len) in [
            (&mut self.lower, p * p),
            (&mut self.sums, p),
            (&mut self.dense_dense, d * d),
            (&mut self.binary_dense, p * d),
            (&mut self.dense_sums, d),
        ] {
            buffer.clear();
            buffer.resize(len, ZERO);
        }
    }

    /// Add row `i` of `design` under the weights `w`.
    #[inline]
    fn add_row(&mut self, design: &CompactRows, i: usize, w: &Lane) {
        let (p, d) = (design.p, design.dense_cols.len());
        let row = design.row_ones(i);
        add(&mut self.sums[0], w);
        for (position, &a) in row.iter().enumerate() {
            let a = a as usize;
            add(&mut self.sums[a], w);
            let line = &mut self.lower[a * p..a * p + p];
            for &b in &row[..=position] {
                add(&mut line[b as usize], w);
            }
        }
        let values = &design.dense[i * d..(i + 1) * d];
        for (k, &value) in values.iter().enumerate() {
            let weighted = w.map(|w| w * value);
            add(&mut self.dense_sums[k], &weighted);
            let line = &mut self.dense_dense[k * d..k * d + d];
            for (cell, &other) in line[..=k].iter_mut().zip(values) {
                add_scaled(cell, &weighted, other);
            }
            for &a in row {
                add(&mut self.binary_dense[a as usize * d + k], &weighted);
            }
        }
    }

    /// The products of lane `k`, in the layout of the one-column fit.
    fn lane(&self, design: &CompactRows, k: usize, out: &mut Products) {
        let (p, d) = (design.p, design.dense_cols.len());
        out.lower.clear();
        out.lower.extend(self.lower.iter().map(|cell| cell[k]));
        out.sums.clear();
        out.sums.extend(self.sums.iter().map(|cell| cell[k]));
        for (a, &j) in design.dense_cols.iter().enumerate() {
            out.sums[j] = self.dense_sums[a][k];
            for (b, &m) in design.dense_cols.iter().enumerate().take(a + 1) {
                out.lower[j.max(m) * p + j.min(m)] = self.dense_dense[a * d + b][k];
            }
            for &b in &design.binary_cols {
                out.lower[b.max(j) * p + b.min(j)] = self.binary_dense[b * d + a][k];
            }
        }
    }
}

/// The sums $X^\top v$ for every lane.
#[derive(Debug, Default)]
struct BatchSums {
    columns: Vec<Lane>,
    dense: Vec<Lane>,
}

impl BatchSums {
    fn clear(&mut self, p: usize, d: usize) {
        for (buffer, len) in [(&mut self.columns, p), (&mut self.dense, d)] {
            buffer.clear();
            buffer.resize(len, ZERO);
        }
    }

    #[inline]
    fn add_row(&mut self, design: &CompactRows, i: usize, v: &Lane) {
        let d = design.dense_cols.len();
        add(&mut self.columns[0], v);
        for &column in design.row_ones(i) {
            add(&mut self.columns[column as usize], v);
        }
        for (acc, &value) in self.dense.iter_mut().zip(&design.dense[i * d..(i + 1) * d]) {
            add_scaled(acc, v, value);
        }
    }

    fn lane(&self, design: &CompactRows, k: usize, out: &mut Vec<f64>) {
        out.clear();
        out.extend(self.columns.iter().map(|cell| cell[k]));
        for (&j, acc) in design.dense_cols.iter().zip(&self.dense) {
            out[j] = acc[k];
        }
    }
}

/// Coefficients on the shifted design for every lane, the intercept in position 0.
#[derive(Debug, Default)]
struct BatchCoefficients {
    all: Vec<Lane>,
    dense: Vec<Lane>,
}

impl BatchCoefficients {
    fn set_lane(&mut self, k: usize, intercept: f64, slopes: &[f64]) {
        self.all.resize(slopes.len(), ZERO);
        self.all[0][k] = intercept;
        for (cell, &slope) in self.all[1..].iter_mut().zip(&slopes[1..]) {
            cell[k] = slope;
        }
    }

    fn gather_dense(&mut self, design: &CompactRows) {
        self.dense.clear();
        self.dense
            .extend(design.dense_cols.iter().map(|&j| self.all[j]));
    }

    /// The linear predictors of the rows from `start`.
    #[inline]
    fn predict(&self, design: &CompactRows, start: usize, eta: &mut [Lane]) {
        let d = self.dense.len();
        for (i, slot) in (start..).zip(eta) {
            let mut acc = self.all[0];
            for &column in design.row_ones(i) {
                add(&mut acc, &self.all[column as usize]);
            }
            for (slope, &value) in self.dense.iter().zip(&design.dense[i * d..(i + 1) * d]) {
                add_scaled(&mut acc, slope, value);
            }
            *slot = acc;
        }
    }
}

/// A sum over the rows in the order of `epistat_stats::sum::lanes`, for every lane.
struct PositionSum {
    body: usize,
    positions: [Lane; POSITIONS],
    tail: Lane,
}

impl PositionSum {
    fn new(n: usize) -> Self {
        Self {
            body: n - n % POSITIONS,
            positions: [ZERO; POSITIONS],
            tail: ZERO,
        }
    }

    #[inline]
    fn add_row(&mut self, i: usize, term: &Lane) {
        if i < self.body {
            add(&mut self.positions[i % POSITIONS], term);
        } else {
            add(&mut self.tail, term);
        }
    }

    fn total(&self) -> Lane {
        std::array::from_fn(|k| {
            let at = |j: usize| self.positions[j][k];
            ((at(0) + at(4)) + (at(2) + at(6))) + ((at(1) + at(5)) + (at(3) + at(7))) + self.tail[k]
        })
    }
}

/// Working memory of a batch.
#[derive(Debug, Default)]
pub(super) struct BatchScratch {
    products: BatchProducts,
    sums: BatchSums,
    coefficients: BatchCoefficients,
    lane: Products,
    cross: Vec<f64>,
}

/// What a pass finds at the iterate of every lane.
struct Pass {
    deviance: Lane,
    max_eta: Lane,
    max_mean: Lane,
}

fn gamma_pass(
    design: &CompactRows,
    y: &[f64],
    weights: BatchWeights<'_>,
    coefficients: &BatchCoefficients,
    mut sums: Option<&mut BatchSums>,
) -> Pass {
    let mut w = [ZERO; BLOCK];
    let (mut eta, mut mu, mut logs) = ([ZERO; BLOCK], [ZERO; BLOCK], [ZERO; BLOCK]);
    let mut deviance = PositionSum::new(design.n);
    let (mut max_eta, mut max_mean) = (ZERO, ZERO);
    if let Some(sums) = sums.as_deref_mut() {
        sums.clear(design.p, design.dense_cols.len());
    }
    for start in (0..design.n).step_by(BLOCK) {
        let len = BLOCK.min(design.n - start);
        let (w, eta, mu, logs) = (
            &mut w[..len],
            &mut eta[..len],
            &mut mu[..len],
            &mut logs[..len],
        );
        weights.read(start, w);
        coefficients.predict(design, start, eta);
        Link::Log.inverse_into(eta.as_flattened(), mu.as_flattened_mut());
        let y = &y[start..start + len];
        for ((log, mu), &yi) in logs.iter_mut().zip(&*mu).zip(y) {
            for (slot, &m) in log.iter_mut().zip(mu) {
                *slot = yi / m;
            }
        }
        math::ln_in_place(logs.as_flattened_mut());
        for r in 0..len {
            let (w, eta, mu, log) = (&w[r], &eta[r], &mu[r], &logs[r]);
            let residual: Lane = std::array::from_fn(|k| (y[r] - mu[k]) / mu[k]);
            let term: Lane = std::array::from_fn(|k| -2.0 * w[k] * (log[k] - residual[k]));
            deviance.add_row(start + r, &term);
            for k in 0..BATCH {
                max_eta[k] = max_eta[k].max(eta[k].abs());
                max_mean[k] = max_mean[k].max(mu[k]);
            }
            if let Some(sums) = sums.as_deref_mut() {
                let response: Lane = std::array::from_fn(|k| w[k] * (eta[k] + residual[k]));
                sums.add_row(design, start + r, &response);
            }
        }
    }
    Pass {
        deviance: deviance.total(),
        max_eta,
        max_mean,
    }
}

fn logit_pass(
    design: &CompactRows,
    y: &[f64],
    weights: BatchWeights<'_>,
    coefficients: &BatchCoefficients,
    mut step: Option<(&mut BatchProducts, &mut BatchSums)>,
) -> Lane {
    let mut w = [ZERO; BLOCK];
    let (mut eta, mut prob) = ([ZERO; BLOCK], [ZERO; BLOCK]);
    let (mut slope, mut logs) = ([ZERO; BLOCK], [ZERO; BLOCK]);
    let mut deviance = PositionSum::new(design.n);
    if let Some((products, sums)) = step.as_mut() {
        products.clear(design.p, design.dense_cols.len());
        sums.clear(design.p, design.dense_cols.len());
    }
    for start in (0..design.n).step_by(BLOCK) {
        let len = BLOCK.min(design.n - start);
        let (w, eta, prob) = (&mut w[..len], &mut eta[..len], &mut prob[..len]);
        let (slope, logs) = (&mut slope[..len], &mut logs[..len]);
        weights.read(start, w);
        coefficients.predict(design, start, eta);
        Link::Logit.inverse_and_derivative_into(
            eta.as_flattened(),
            prob.as_flattened_mut(),
            slope.as_flattened_mut(),
        );
        let y = &y[start..start + len];
        for ((log, prob), &yi) in logs.iter_mut().zip(&*prob).zip(y) {
            *log = if yi > 0.0 {
                *prob
            } else {
                prob.map(|p| 1.0 - p)
            };
        }
        math::ln_in_place(logs.as_flattened_mut());
        for r in 0..len {
            let (w, eta, prob, slope) = (&w[r], &eta[r], &prob[r], &slope[r]);
            let term: Lane = std::array::from_fn(|k| logs[r][k] * (-2.0 * w[k]));
            deviance.add_row(start + r, &term);
            if let Some((products, sums)) = step.as_mut() {
                let kept: [bool; BATCH] = std::array::from_fn(|k| w[k] > 0.0 && slope[k] != 0.0);
                let working: Lane = std::array::from_fn(|k| {
                    let value = w[k] * slope[k] * slope[k] / (prob[k] * (1.0 - prob[k]));
                    if kept[k] { value } else { 0.0 }
                });
                let response: Lane = std::array::from_fn(|k| {
                    let value = working[k] * (eta[k] + (y[r] - prob[k]) / slope[k]);
                    if kept[k] { value } else { 0.0 }
                });
                products.add_row(design, start + r, &working);
                sums.add_row(design, start + r, &response);
            }
        }
    }
    deviance.total()
}

/// The coefficients and iterations of one lane, or `None` when the one-column fit has to
/// make it.
pub(super) type LaneFit = Option<Result<(Vec<f64>, usize), Error>>;

/// One lane of a fit in progress.
struct LaneState {
    beta: Vec<f64>,
    deviance: f64,
}

/// One lane of a logit in progress, with its deviance and the deviance with the penalty.
struct LogitLane {
    beta: Vec<f64>,
    deviance: f64,
    criterion: f64,
}

/// [`super::fit_compact_gamma`] for every lane.
pub(super) fn fit_gamma(
    design: &CompactRows,
    y: &[f64],
    weights: BatchWeights<'_>,
    warm: &[f64],
    control: CompactGammaControl,
    scratch: &mut BatchScratch,
) -> [LaneFit; BATCH] {
    struct Centred {
        /// The coefficients of the iterate before.
        previous: Vec<f64>,
        means: Vec<f64>,
        scales: Vec<f64>,
        information: Mat<f64>,
        factor: Factor,
    }
    let p = design.p;
    let BatchScratch {
        products,
        sums,
        coefficients,
        lane,
        cross,
    } = scratch;
    let mut out: [LaneFit; BATCH] = [const { None }; BATCH];

    products.clear(p, design.dense_cols.len());
    let mut w = [ZERO; BLOCK];
    for start in (0..design.n).step_by(BLOCK) {
        let w = &mut w[..BLOCK.min(design.n - start)];
        weights.read(start, w);
        for (i, w) in (start..).zip(&*w) {
            products.add_row(design, i, w);
        }
    }
    let centre = |lane: &Products| -> Result<Centred, Error> {
        let mut means = Vec::new();
        let mut information = centred_information(lane, p, &mut means)?;
        let total = information[(0, 0)];
        let scales = std::iter::once(1.0)
            .chain((1..p).map(|j| (information[(j, j)] / total).sqrt()))
            .collect();
        if control.ridge > 0.0 {
            add_ridge_to_diagonal(&mut information, control.ridge, true);
        }
        let factor = factor_checked(&information)?;
        Ok(Centred {
            previous: Vec::new(),
            means,
            scales,
            information,
            factor,
        })
    };
    let coefficient_tolerance =
        crate::glm_part::coefficient_tolerance(Family::Gamma, control.tolerance);
    let mut running: [Option<(Centred, LaneState)>; BATCH] = [const { None }; BATCH];
    coefficients.all.clear();
    coefficients.all.resize(p, ZERO);
    let shifted =
        |centred: &Centred, beta: &[f64]| beta[0] - lanes::dot(&beta[1..p], &centred.means[1..p]);
    for k in 0..BATCH {
        products.lane(design, k, lane);
        match centre(lane) {
            Ok(mut centred) => {
                let mut beta = warm.to_vec();
                beta[0] =
                    design.shifted_from_raw(&beta) + lanes::dot(&beta[1..p], &centred.means[1..p]);
                coefficients.set_lane(k, shifted(&centred, &beta), &beta);
                centred.previous.clone_from(&beta);
                let state = LaneState {
                    beta,
                    deviance: f64::NAN,
                };
                running[k] = Some((centred, state));
            }
            Err(error) => out[k] = Some(Err(error)),
        }
    }
    if running.iter().all(Option::is_none) {
        return out;
    }
    coefficients.gather_dense(design);
    let first = gamma_pass(design, y, weights, coefficients, Some(&mut *sums));
    for (k, slot) in running.iter_mut().enumerate() {
        if let Some((_, state)) = slot {
            state.deviance = first.deviance[k];
        }
    }

    let mut have_sums = true;
    for iteration in 1..=control.max_iterations {
        if !have_sums {
            gamma_pass(design, y, weights, coefficients, Some(&mut *sums));
        }
        for (k, slot) in running.iter_mut().enumerate() {
            let Some((centred, state)) = slot else {
                continue;
            };
            sums.lane(design, k, cross);
            let total = cross[0];
            let rhs = Mat::from_fn(p, 1, |j, _| {
                if j == 0 {
                    total
                } else {
                    cross[j] - centred.means[j] * total
                }
            });
            match solve_checked(&centred.factor, &rhs) {
                Ok(solved) => {
                    state.beta.copy_from_slice(solved.col_as_slice(0));
                    coefficients.set_lane(k, shifted(centred, &state.beta), &state.beta);
                }
                Err(error) => {
                    out[k] = Some(Err(error));
                    *slot = None;
                }
            }
        }
        coefficients.gather_dense(design);
        // A lane whose coefficients still move goes on, whatever the deviance.
        have_sums = running.iter().flatten().any(|(centred, state)| {
            coefficient_tolerance.is_some_and(|tolerance| {
                let change = coefficient_change(&state.beta, &centred.previous, &centred.scales);
                change >= tolerance
            })
        });
        let pass = gamma_pass(
            design,
            y,
            weights,
            coefficients,
            have_sums.then_some(&mut *sums),
        );
        for (k, slot) in running.iter_mut().enumerate() {
            let Some((centred, state)) = slot else {
                continue;
            };
            let deviance = pass.deviance[k];
            let criterion = deviance + penalty(control.ridge, &state.beta);
            let old_criterion = state.deviance + penalty(control.ridge, &centred.previous);
            let required = SUFFICIENT_DECREASE
                * promised_decrease(centred.information.as_ref(), &state.beta, &centred.previous);
            // The fit on its own halves such a step.
            if !deviance.is_finite()
                || !pass.max_mean[k].is_finite()
                || falls_short(criterion, old_criterion, required, control.tolerance)
            {
                *slot = None;
                continue;
            }
            let deviance_settled =
                (deviance - state.deviance).abs() / (0.1 + deviance.abs()) < control.tolerance;
            let coefficients_settled = coefficient_tolerance.is_none_or(|tolerance| {
                coefficient_change(&state.beta, &centred.previous, &centred.scales) < tolerance
            });
            if deviance_settled && coefficients_settled {
                out[k] = Some(if pass.max_eta[k] >= control.eta_bound {
                    Err(Error::Saturated)
                } else {
                    let intercept = shifted(centred, &state.beta);
                    state.beta[0] = design.raw_from_shifted(intercept, &state.beta);
                    Ok((std::mem::take(&mut state.beta), iteration))
                });
                *slot = None;
                continue;
            }
            state.deviance = deviance;
            centred.previous.copy_from_slice(&state.beta);
        }
        if running.iter().all(Option::is_none) {
            return out;
        }
    }
    // The fit on its own goes on with Newton's method.
    out
}

/// [`PreparedTwoPartDesign::fit_logit`] for every lane, for weights that are positive in
/// every row and a design without separation.
pub(super) fn fit_logit(
    two_part: &PreparedTwoPartDesign,
    weights: BatchWeights<'_>,
    warm: &[f64],
    ridge: f64,
    options: TwoPartOptions,
    scratch: &mut BatchScratch,
) -> [LaneFit; BATCH] {
    let (design, y) = (&two_part.all, &two_part.is_positive);
    let p = design.p;
    let BatchScratch {
        products,
        sums,
        coefficients,
        lane,
        cross,
    } = scratch;
    let mut out: [LaneFit; BATCH] = [const { None }; BATCH];

    let mut start = warm.to_vec();
    start[0] = design.shifted_from_raw(&start);
    coefficients.all.clear();
    coefficients
        .all
        .extend(start.iter().map(|&value| [value; BATCH]));
    coefficients.gather_dense(design);
    let first = logit_pass(
        design,
        y,
        weights,
        coefficients,
        Some((&mut *products, &mut *sums)),
    );
    let mut running: [Option<LogitLane>; BATCH] = std::array::from_fn(|k| {
        Some(LogitLane {
            beta: start.clone(),
            deviance: first[k],
            criterion: first[k] + penalty(ridge, &start),
        })
    });

    // Newton's method squares the relative change of the deviance near the solution.
    let near = options.tolerance.sqrt();
    let mut largest_change = f64::INFINITY;
    let mut have_step = true;
    for iteration in 1..=options.max_iterations {
        if !have_step {
            logit_pass(
                design,
                y,
                weights,
                coefficients,
                Some((&mut *products, &mut *sums)),
            );
        }
        for (k, slot) in running.iter_mut().enumerate() {
            let Some(state) = slot else { continue };
            products.lane(design, k, lane);
            let mut information = uncentred_information(lane, p);
            add_ridge_to_diagonal(&mut information, ridge, true);
            sums.lane(design, k, cross);
            match factor_checked(&information)
                .and_then(|factor| solve_checked(&factor, &column_vector(cross)))
            {
                Ok(solved) => {
                    state.beta.copy_from_slice(solved.col_as_slice(0));
                    coefficients.set_lane(k, state.beta[0], &state.beta);
                }
                Err(error) => {
                    out[k] = Some(Err(error));
                    *slot = None;
                }
            }
        }
        coefficients.gather_dense(design);
        have_step = largest_change >= near;
        let deviances = logit_pass(
            design,
            y,
            weights,
            coefficients,
            have_step.then_some((&mut *products, &mut *sums)),
        );
        largest_change = 0.0;
        for (k, slot) in running.iter_mut().enumerate() {
            let Some(state) = slot else { continue };
            let deviance = deviances[k];
            let criterion = deviance + penalty(ridge, &state.beta);
            // The fit on its own halves such a step.
            if !deviance.is_finite() || rises(criterion, state.criterion, options.tolerance) {
                *slot = None;
                continue;
            }
            let change = (deviance - state.deviance).abs() / (0.1 + deviance.abs());
            if change < options.tolerance {
                out[k] = Some(if state.beta.iter().all(|value| value.is_finite()) {
                    state.beta[0] = design.raw_from_shifted(state.beta[0], &state.beta);
                    Ok((std::mem::take(&mut state.beta), iteration))
                } else {
                    Err(Error::NotFinite)
                });
                *slot = None;
                continue;
            }
            largest_change = largest_change.max(change);
            state.deviance = deviance;
            state.criterion = criterion;
        }
        if running.iter().all(Option::is_none) {
            return out;
        }
    }
    for (k, slot) in running.iter().enumerate() {
        if slot.is_some() {
            out[k] = Some(Err(Error::NotConverged {
                iterations: options.max_iterations,
            }));
        }
    }
    out
}

/// The weighted means over the rows of `design` for every lane, $\sum_i w_i m_i / \sum_i w_i$
/// added in row order, where `means` turns the linear predictors of a block under
/// `coefficients`, one buffer for each, into the rows' means in the first.
pub(super) fn weighted_means<const K: usize>(
    design: &CompactRows,
    coefficients: [[&[f64]; BATCH]; K],
    weights: BatchWeights<'_>,
    means: impl Fn([&mut [f64]; K]),
) -> Lane {
    let coefficients = coefficients.map(|columns| {
        let mut batch = BatchCoefficients::default();
        for (k, column) in columns.iter().enumerate() {
            let intercept = design.shifted_from_raw(column);
            batch.set_lane(k, intercept, &column[..design.p]);
        }
        batch.gather_dense(design);
        batch
    });
    let mut w = [ZERO; BLOCK];
    let mut buffers = [[ZERO; BLOCK]; K];
    let (mut sum, mut total) = (ZERO, ZERO);
    for start in (0..design.n).step_by(BLOCK) {
        let len = BLOCK.min(design.n - start);
        weights.read(start, &mut w[..len]);
        for (buffer, coefficients) in buffers.iter_mut().zip(&coefficients) {
            coefficients.predict(design, start, &mut buffer[..len]);
        }
        means(
            buffers
                .each_mut()
                .map(|buffer| buffer[..len].as_flattened_mut()),
        );
        for (w, mean) in w[..len].iter().zip(&buffers[0]) {
            let term: Lane = std::array::from_fn(|k| w[k] * mean[k]);
            add(&mut sum, &term);
            add(&mut total, w);
        }
    }
    std::array::from_fn(|k| sum[k] / total[k])
}
