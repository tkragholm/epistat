//! Pseudo-observations of the state occupation probabilities, the time spent
//! in each state and the cumulative transition hazards of a multi-state
//! process, as `survival::pseudo` makes them on a multi-state `survfit`.
//!
//! # Algorithm
//!
//! The process is that of [`multistate`](crate::multistate): intervals
//! $(\text{start}, \text{stop}]$ in a state, ending in a state or in censoring, with an id for
//! each subject. For the occupation probability $p_j(t)$ of state $j$, the time
//! in state $j$ up to $t$, $A_j(t)$, the integral of $p_j$ from the origin, and
//! the cumulative hazard $\Lambda_{jk}(t)$ of the transition from $j$ to $k$, which
//! are the estimands, with
//! $\hat\theta$ the estimate and $U_g$ the influence of cluster $g$, the
//! derivative of the estimate with respect to the case weights of the cluster's
//! rows times the weights, the pseudo-observation is
//!
//! $$
//! \hat\theta + n U_g, \qquad n \text{ the number of clusters,}
//! $$
//!
//! as in [`pseudo`](crate::pseudo) \[1\]\[2\]. The cluster is the cluster column, else
//! the id column. A stratum column gives one curve for each stratum, a cluster
//! being in one stratum, and $n$ is the number of clusters of the stratum.
//!
//! The influence of the probabilities and of the integrals comes from
//! [`multistate::variance`](crate::multistate::variance), whose recursion keeps
//! the influence of the initial distribution when it is estimated from the
//! opening rows, as `survfit` does without `p0`. The integral is formed from the
//! influence at every event time, a chunk of times at a time as in
//! [`PseudoOptions::max_influence_values`](super::PseudoOptions); the influence
//! before the first event time is that of the initial distribution, so the
//! integral starts at the origin of the curves, which the caller gives, since
//! `survfit` takes it from the data in ways that depend on the initial states.
//!
//! The hazard of a transition has the closed form of [`hazard`](super::hazard)
//! with the weight at risk taken in the state the transition leaves: a row
//! in state $j$ over $(s, u]$ that ends in $k$ has
//!
//! $$
//! \frac{\partial \Lambda_{jk}(t)}{\partial w} = \frac{\mathbf{1}(\text{ends in } k \text{ at } u \le t)}{Y_j(u)}
//!   \thinspace {-} \sum_{l \in (s, \min(u, t)]} \frac{n_{jk}(l)}{Y_j(l)^2},
//! $$
//!
//! and a row in another state has no influence on it. A move to the state the
//! row is in counts as a transition, as in [`multistate::variance`](crate::multistate::variance).
//!
//! # References
//!
//! 1. Andersen P. K., Klein J. P., Rosthoj S. (2003) Generalised linear models
//!    for correlated pseudo-observations, with applications to multi-state
//!    models, Biometrika 90: 15-27.
//! 2. Therneau T. M. (2024) Methods of the survfit function, vignette `methods`
//!    of the survival package, on residuals of multi-state curves.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "state, row and cluster counts are checked to fit in u32 by the data type"
)]

use epistat_core::InputError;
use rayon::prelude::*;

use crate::check::check_ascending;
use crate::error::{Error, Result};
use crate::multistate::{self, MultistateOptions, OccupationVarianceOptions};
use crate::order::{dense_index, dense_of_present};
use crate::surv::{SurvBuf, SurvData};
use crate::survcheck::Policy;
use crate::timefix::TimeFix;

use super::steps::{Steps, read};

pub(crate) mod engine;
pub(crate) use engine::*;

/// What is estimated for each state or transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StateTarget {
    /// The probability of being in each state, `pstate` of `survival::pseudo`.
    Occupation,
    /// The expected time in each state from the origin to the time, `auc` of
    /// `survival::pseudo`.
    TimeInState,
    /// The cumulative hazard of each transition that occurs, `cumhaz` of
    /// `survival::pseudo`.
    CumulativeHazard,
}

impl StateOptions {
    /// Options for a target and the starting time, with the initial
    /// distribution from the data, `survival`'s tie rule and no bound.
    #[must_use]
    pub fn new(target: StateTarget, origin: f64) -> Self {
        Self {
            target,
            origin,
            initial: None,
            timefix: TimeFix::default(),
            max_influence_values: None,
        }
    }
}

/// The estimate of one stratum at the times.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StateEstimate {
    pub(crate) group: u32,
    pub(crate) n_subjects: usize,
    pub(crate) estimate: Vec<f64>,
    pub(crate) beyond: Vec<bool>,
}

impl StateEstimate {
    /// The caller's stratum code, 0 without a stratum column.
    #[must_use]
    pub const fn group(&self) -> u32 {
        self.group
    }

    /// The number of clusters.
    #[must_use]
    pub const fn n_subjects(&self) -> usize {
        self.n_subjects
    }

    /// The estimate, row-major by time and then by state or transition.
    #[must_use]
    pub fn estimate(&self) -> &[f64] {
        &self.estimate
    }

    /// Whether the time is after the last exit time of the stratum.
    #[must_use]
    pub fn beyond(&self) -> &[bool] {
        &self.beyond
    }
}

/// Pseudo-observations of a multi-state process.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StatePseudo {
    pub(crate) times: Vec<f64>,
    pub(crate) width: usize,
    pub(crate) transitions: Vec<(u32, u32)>,
    pub(crate) group: Vec<u32>,
    pub(crate) subject: Vec<u32>,
    pub(crate) values: Vec<f64>,
    pub(crate) groups: Vec<StateEstimate>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl StatePseudo {
    /// The times, ascending.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The number of values for each subject and time: the states, or the
    /// transitions for the cumulative hazard.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// The transitions as `(from, to)` state ranks, which are the status codes
    /// less 1, ordered by `to` and then `from`, for the cumulative hazard and
    /// empty otherwise. The columns are in this order. With a stratum column
    /// they are those that occur in any stratum, and a transition that does not
    /// occur in a stratum has the value 0 there.
    #[must_use]
    pub fn transitions(&self) -> &[(u32, u32)] {
        &self.transitions
    }

    /// The stratum of each subject, as in [`StateEstimate::group`].
    #[must_use]
    pub fn group(&self) -> &[u32] {
        &self.group
    }

    /// The caller's label of each subject, the cluster column or else the id
    /// column, in order of stratum and then label.
    #[must_use]
    pub fn subject(&self) -> &[u32] {
        &self.subject
    }

    /// The pseudo-observations, row-major by subject, time and then state or
    /// transition.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The estimate of each stratum.
    #[must_use]
    pub fn groups(&self) -> &[StateEstimate] {
        &self.groups
    }

    /// The number of rows given.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows of positive weight, which are the rows used.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

/// The rows of `rows` as a data set of their own, with the times already fixed
/// and the grouping columns given by the caller's codes.
fn subset(data: &SurvData<'_>, rows: &[u32]) -> Result<SurvBuf> {
    let surv = data.followup();
    let pick = |v: &[f64]| rows.iter().map(|&r| v[r as usize]).collect::<Vec<f64>>();
    let codes = |dense: Option<&[u32]>, levels: Option<crate::surv::Levels<'_>>| {
        dense.map(|d| {
            rows.iter()
                .map(|&r| {
                    let c = d[r as usize];
                    levels.map_or(c, |l| l.code(c as usize).unwrap_or(c))
                })
                .collect::<Vec<u32>>()
        })
    };
    let mut builder = SurvBuf::builder(
        pick(surv.stop()),
        rows.iter().map(|&r| surv.status()[r as usize]).collect(),
    )
    .n_codes(surv.n_codes());
    if let Some(start) = surv.start() {
        builder = builder.entry(pick(start));
    }
    if let Some(w) = data.weight() {
        builder = builder.weights(pick(w));
    }
    if let Some(c) = codes(data.cluster(), data.cluster_levels()) {
        builder = builder.cluster(c);
    }
    if let Some(c) = codes(data.id(), data.id_levels()) {
        builder = builder.id(c);
    }
    if let Some(s) = data.istate() {
        builder = builder.istate(rows.iter().map(|&r| s[r as usize]).collect());
    }
    builder.build()
}

/// What one stratum gives.
struct Stratum {
    labels: Vec<u32>,
    transitions: Vec<(u32, u32)>,
    estimate: Vec<f64>,
    values: Vec<f64>,
    beyond: Vec<bool>,
}

/// The distinct stop times of the rows used, ascending.
fn exit_times(data: &SurvData<'_>) -> Vec<f64> {
    let stop = data.followup().stop();
    let mut times: Vec<f64> = data.used_rows().map(|r| stop[r as usize]).collect();
    times.sort_by(f64::total_cmp);
    times.dedup_by(|a, b| a.total_cmp(b).is_eq());
    times
}

fn one_stratum(data: &SurvData<'_>, at: &[f64], opts: &StateOptions) -> Result<Stratum> {
    let k = at.len();
    let grid = exit_times(data);
    let Some(&last) = grid.last() else {
        return Err(Error::no_information("no row has positive weight"));
    };
    if grid[0] < opts.origin {
        return Err(Error::value(format!(
            "the first exit time {} is before the origin {}",
            grid[0], opts.origin
        )));
    }
    let beyond: Vec<bool> = at.iter().map(|&t| t > last).collect();
    let ms = MultistateOptions {
        timefix: TimeFix::Exact,
        initial: opts.initial.clone(),
        ..MultistateOptions::default()
    };
    if opts.target == StateTarget::CumulativeHazard {
        return hazards(data, &grid, at, beyond);
    }
    let estimate = multistate::estimate(data, &grid, &ms)?;
    let states = estimate.n_states;
    let probability = |position: usize| -> &[f64] {
        if position == 0 {
            &estimate.initial
        } else {
            &estimate.probabilities[(position - 1) * states..position * states]
        }
    };

    // The cluster labels, from a first call that asks for nothing.
    let labels = multistate::variance(
        data,
        &grid,
        &ms,
        &OccupationVarianceOptions {
            origin: opts.origin,
            horizons: Vec::new(),
            influence_times: Vec::new(),
        },
    )?
    .clusters;
    let n = labels.len();
    let integrate = opts.target == StateTarget::TimeInState;
    let mut knots: Vec<f64> = Vec::new();
    if integrate {
        if opts.origin < grid[0] {
            knots.push(opts.origin);
        }
        knots.extend(grid.iter().copied().filter(|&t| t <= at[k - 1]));
    } else {
        knots.extend_from_slice(at);
    }
    let per_pass = match opts.max_influence_values {
        None => knots.len().max(1),
        Some(limit) => {
            let per_time = n.saturating_mul(states);
            let fit = limit.checked_div(per_time).unwrap_or(0);
            if fit == 0 {
                return Err(Error::options(format!(
                    "the influence of {n} clusters in {states} states at one time is \
                     {per_time} values, more than the {limit} allowed"
                )));
            }
            fit
        }
    };
    let influence = read(
        &Steps {
            knots: &knots,
            at,
            integrate,
        },
        &[n],
        states,
        per_pass,
        |chunk| {
            let (_, influence) = multistate::variance_dfbeta(
                data,
                &grid,
                &ms,
                &OccupationVarianceOptions {
                    origin: opts.origin,
                    horizons: Vec::new(),
                    influence_times: chunk.to_vec(),
                },
            )?;
            Ok(vec![influence])
        },
    )?;
    let influence = &influence[0];

    // The estimate at each time.
    let mut theta = vec![0.0f64; k * states];
    for (slot, &t) in at.iter().enumerate() {
        let position = grid.partition_point(|&x| x <= t);
        if integrate {
            // From the origin, each piece at its own level up to the time.
            let mut area = vec![0.0f64; states];
            let mut from = opts.origin;
            for p in 0..=position {
                let to = if p < grid.len() { grid[p].min(t) } else { t };
                let to = if p == position { t } else { to };
                if to > from {
                    for (a, &v) in area.iter_mut().zip(probability(p)) {
                        *a += v * (to - from);
                    }
                }
                from = from.max(to);
                if p == position {
                    break;
                }
            }
            theta[slot * states..(slot + 1) * states].copy_from_slice(&area);
        } else {
            theta[slot * states..(slot + 1) * states].copy_from_slice(probability(position));
        }
    }
    let n_f = n as f64;
    let mut values = Vec::with_capacity(n * k * states);
    for c in 0..n {
        for slot in 0..k {
            for j in 0..states {
                values
                    .push(theta[slot * states + j] + n_f * influence[(c * k + slot) * states + j]);
            }
        }
    }
    Ok(Stratum {
        labels,
        transitions: Vec::new(),
        estimate: theta,
        values,
        beyond,
    })
}

const OUTSIDE: u32 = u32::MAX;

/// A used row among the exit times of its stratum.
struct Piece {
    first: usize,
    last: usize,
    from: usize,
    to: u32,
    weight: f64,
    at_risk: bool,
    cluster: usize,
}

/// The cumulative hazards of the transitions that occur, and their influence.
#[expect(clippy::too_many_lines, reason = "one pass of the algorithm")]
fn hazards(data: &SurvData<'_>, grid: &[f64], at: &[f64], beyond: Vec<bool>) -> Result<Stratum> {
    let check = crate::survcheck::check(data)?;
    check.enforce(Policy::for_data(data))?;
    let surv = data.followup();
    let start = surv
        .start()
        .ok_or_else(|| Error::missing("multi-state estimates need the start of each interval"))?;
    let ids = data
        .id()
        .ok_or_else(|| Error::missing("multi-state estimates need an id column"))?;
    let states = surv.n_codes() as usize;
    let k = at.len();
    let m = grid.len();
    let rows: Vec<u32> = data.used_rows().collect();
    let (codes, levels) = match (data.cluster(), data.cluster_levels()) {
        (Some(c), l) => (c, l),
        (None, _) => (ids, data.id_levels()),
    };
    let present = dense_of_present(rows.iter().map(|&r| codes[r as usize]));
    let n = present.len();
    let labels: Vec<u32> = present
        .iter()
        .map(|&c| levels.map_or(c, |l| l.code(c as usize).unwrap_or(c)))
        .collect();

    let mut pieces = Vec::with_capacity(rows.len());
    let mut risk_diff = vec![0.0f64; states * (m + 1)];
    let mut moves = std::collections::BTreeMap::<(u32, u32), Vec<f64>>::new();
    for &r in &rows {
        let r = r as usize;
        let from = check.istate[r];
        if from == 0 {
            return Err(Error::missing(format!(
                "row {r} has no starting state: give istate, or drop the row"
            )));
        }
        let from = (from - 1) as usize;
        let to = match surv.status()[r] {
            0 => OUTSIDE,
            code => u32::try_from(code - 1).unwrap_or(OUTSIDE),
        };
        let weight = data.weight().map_or(1.0, |w| w[r]);
        let first = grid.partition_point(|&t| t <= start[r]);
        let last = grid
            .binary_search_by(|t| t.total_cmp(&surv.stop()[r]))
            .expect("the stop time of a used row is an exit time");
        let at_risk = first <= last;
        if at_risk {
            risk_diff[from * (m + 1) + first] += weight;
            risk_diff[from * (m + 1) + last + 1] -= weight;
            if (to as usize) < states {
                moves
                    .entry((from as u32, to))
                    .or_insert_with(|| vec![0.0; m])[last] += weight;
            }
        }
        pieces.push(Piece {
            first,
            last,
            from,
            to,
            weight,
            at_risk,
            cluster: dense_index(&present, codes[r]),
        });
    }
    let mut risk = vec![0.0f64; states * m];
    for j in 0..states {
        let mut run = 0.0f64;
        for l in 0..m {
            run += risk_diff[j * (m + 1) + l];
            risk[j * m + l] = run;
        }
    }
    let mut transitions: Vec<(u32, u32)> = moves.keys().copied().collect();
    transitions.sort_by_key(|&(from, to)| (to, from));
    let width = transitions.len();
    // The hazard of each transition at each exit time, and the prefix sums of
    // `n / Y^2`.
    let mut increment = vec![0.0f64; width * m];
    let mut prefix = vec![0.0f64; width * (m + 1)];
    for (t, &(from, to)) in transitions.iter().enumerate() {
        let counted = &moves[&(from, to)];
        for l in 0..m {
            let y = risk[from as usize * m + l];
            if counted[l] > 0.0 {
                increment[t * m + l] = counted[l] / y;
                prefix[t * (m + 1) + l + 1] = prefix[t * (m + 1) + l] + counted[l] / (y * y);
            } else {
                prefix[t * (m + 1) + l + 1] = prefix[t * (m + 1) + l];
            }
        }
    }
    let through: Vec<usize> = at
        .iter()
        .map(|&t| grid.partition_point(|&x| x <= t))
        .collect();
    let mut theta = vec![0.0f64; k * width];
    for t in 0..width {
        for (slot, &th) in through.iter().enumerate() {
            let mut h = 0.0f64;
            for l in 0..th {
                h += increment[t * m + l];
            }
            theta[slot * width + t] = h;
        }
    }

    // Rows by cluster, in row order.
    let mut offsets = vec![0usize; n + 1];
    for p in &pieces {
        offsets[p.cluster + 1] += 1;
    }
    for c in 0..n {
        offsets[c + 1] += offsets[c];
    }
    let mut fill = offsets.clone();
    let mut by_cluster = vec![0usize; pieces.len()];
    for (i, p) in pieces.iter().enumerate() {
        by_cluster[fill[p.cluster]] = i;
        fill[p.cluster] += 1;
    }
    let by_from: Vec<Vec<usize>> = (0..states)
        .map(|j| {
            transitions
                .iter()
                .enumerate()
                .filter(|&(_, &(from, _))| from as usize == j)
                .map(|(t, _)| t)
                .collect()
        })
        .collect();
    let n_f = n as f64;
    let values: Vec<f64> = (0..n)
        .into_par_iter()
        .flat_map_iter(|c| {
            let mut cell = vec![0.0f64; k * width];
            for &i in &by_cluster[offsets[c]..offsets[c + 1]] {
                let p = &pieces[i];
                if !p.at_risk {
                    continue;
                }
                for &t in &by_from[p.from] {
                    let (_, to) = transitions[t];
                    for (slot, &th) in through.iter().enumerate() {
                        let mut v = -(prefix[t * (m + 1) + (p.last + 1).min(th)]
                            - prefix[t * (m + 1) + p.first.min(th)]);
                        if p.to == to && p.last < th {
                            v += 1.0 / risk[p.from * m + p.last];
                        }
                        cell[slot * width + t] += p.weight * v;
                    }
                }
            }
            for slot in 0..k {
                for t in 0..width {
                    cell[slot * width + t] = theta[slot * width + t] + n_f * cell[slot * width + t];
                }
            }
            cell
        })
        .collect();
    Ok(Stratum {
        labels,
        transitions,
        estimate: theta,
        values,
        beyond,
    })
}
