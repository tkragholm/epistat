//! State occupation probabilities of a multi-state process, by the Aalen-Johansen
//! product integral, their infinitesimal jackknife standard errors, and a
//! clustered bootstrap of them.
//!
//! # Algorithm
//!
//! The process has $S$ states. Each row is an interval $(\text{start}, \text{stop}]$ spent in
//! a state `from` and ending in a state `to`, with a weight. The estimand is the
//! probability $p_j(t)$ of occupying state $j$ at time $t$, for each state. For an event time
//! $t$ the weight at risk in state $i$ and the weight moving from $i$ to $j$ are
//!
//! $$
//! \begin{aligned}
//! Y_i(t) &= \sum_{\text{start} < t \le \text{stop},\ \text{state } i} \text{weight} \cr
//! n_{ij}(t) &= \sum_{\text{stop} = t,\ \text{start} < t,\ i \to j} \text{weight}, \qquad j \ne i
//! \end{aligned}
//! $$
//!
//! The transition matrix at $t$ has off-diagonal entries $A_{ij} = n_{ij} / Y_i$
//! and diagonal $A_{ii} = \max\bigl(0,\ 1 - \sum_{j \ne i} A_{ij}\bigr)$. A state with
//! nobody at risk has an identity row. The occupation probabilities $p(t)$ start
//! at the distribution $p(0)$ over the opening states of the individuals and
//! advance by the Aalen-Johansen product integral \[1\]\[2\]
//!
//! $$
//! p_j(t) = \sum_i p_i(t^-)\thinspace A_{ij}(t) .
//! $$
//!
//! The condition $\text{start} < t$ on the transitions matters. An interval with
//! $\text{start} = \text{stop} = t$ satisfies $\text{stop} = t$ but not
//! $\text{start} < t \le \text{stop}$, so
//! without the condition it would be counted as leaving a state it was never
//! counted as occupying, the diagonal of $A$ would go negative and the running
//! product would oscillate with growing amplitude.
//!
//! A state rank at or above $S$ means outside the state space. It is used for a
//! censored interval, or a state deliberately left out, and it is counted
//! into neither the risk set nor the transitions.
//!
//! # Input
//!
//! [`estimate`] and [`bootstrap`] read a [`SurvData`]. Its states are the
//! codes `1..=n_codes`, so `S` is `n_codes` and state rank `r` is code `r + 1`.
//! The state a row starts in is its `istate`, as resolved by
//! [`survcheck`](crate::survcheck::check): the given `istate`, or the state
//! the earlier rows of the subject led to when there is none. The state it
//! ends in is its `status`. A status of 0 is censoring, and it is the one
//! way to say "outside the state space": a move to a state that is left out of
//! the analysis is recorded as status 0, which counts the row at risk until
//! its stop and as a move to nowhere. A row that starts in a left-out state is
//! left out by the caller, since a state without a code has no rank. A row
//! whose starting state is unknown (0) is an error, because it has no state to
//! be at risk in.
//!
//! The data must have an id column and a start column, and [`bootstrap`] a
//! cluster column. A subject's rows are checked with
//! [`survcheck`](crate::survcheck::check) and the policy for multi-state
//! data, so overlapping rows, jumps and teleports are errors, and gaps in the
//! follow-up of a subject are allowed. [`Stays::data`] makes such data from
//! stays recorded one row per person and stay, joining stays of zero length to
//! the stay before them and bridging a return in another state after a gap.
//! The times first go through the tie rule
//! of [`TimeFix`], `survival::aeqSurv` by default, as
//! `survfit` applies it. Rows of weight 0 are not used. The result reports
//! `n_rows`, all rows, and `n_used`, the rows of positive weight. The opening
//! row of a subject is its first row in time order, by stop and then start,
//! whatever its weight, so a subject whose first row has weight 0 adds nothing
//! to the initial distribution.
//!
//! The restricted expected time in each state up to a horizon $h$ is the integral
//! $\int_o^h p_j(u)\thinspace du$ of $p_j$ from an origin $o$ to $h$. Since `p` is a step function, the integral
//! is a sum of rectangles, and the segment from the origin to the first event
//! time after it uses the starting distribution.
//!
//! # Agreement with R
//!
//! The probabilities and the weight at risk agree with `survival::survfit` on
//! `Surv(start, stop, state)` with `id` and `istate`, given the initial
//! distribution `survfit` reports as `p0`. [`integrate`](crate::engine::lowlevel::integrate) agrees with the
//! restricted mean time in state of `summary(fit, rmean = tau)`, which sums the
//! probability at each event time times the time to the next, from the starting
//! time to `tau`. A time exactly at `tau` adds nothing, and a `tau` past the last
//! event time holds the last probabilities. `survfit` starts at time 0 when
//! everyone begins in one state or `start.time` is given, and otherwise at the
//! first transition time, so `origin` must be the starting time `survfit` used
//! (`fit$t0`) to get the same totals.
//!
//! # Summation order
//!
//! The accumulations of `Y` and `n` run over the intervals in input order, one
//! interval at a time, and the vector-matrix product and the total at risk use
//! compensated sums. A difference array over the sorted times would turn the
//! $O(T \cdot \text{rows})$ accumulation into $O(\text{rows} \cdot \log T)$, but it sums partial sums
//! instead of the weights in range and differs in the last digits, by about
//! $\text{rows} \cdot \varepsilon$. The accumulation here keeps the order of a direct
//! implementation, in parallel over times, and so gives the same bits. When the
//! times are ascending a precomputed plan finds, by binary search, the range of
//! times each interval is at risk at and the time it leaves at, and adds
//! the weights in the same order, so the sums are the same numbers. The plan
//! depends on the intervals and the times only, so a bootstrap builds it once.
//!
//! # The variance
//!
//! [`variance`] gives the standard errors that `survfit` reports for a
//! multi-state fit: of the state probabilities (`std.err`), of the cumulative
//! transition hazards (`std.chaz`), of the restricted time in each state from
//! the origin (`std.auc`), and of the initial distribution when it is estimated
//! (`se0`), by the infinitesimal jackknife \[4\]\[5\]. The influence of a row is the
//! derivative of the estimate with respect to its case weight times the weight,
//! the rows of a cluster, the cluster column or else the id column, are summed,
//! and the variance is the sum of squares over clusters,
//! $\widehat{\operatorname{Var}}\bigl(\hat p_j(t)\bigr) = \sum_g U_{gj}(t)^2$ with $U_g$ the
//! summed influence of cluster $g$, as set out in `influence`. `survfit` fixes the
//! origin of the restricted times from the data in a way that depends on the
//! initial states, so it is an argument here, as it is for [`integrate`](crate::engine::lowlevel::integrate).
//! The standard error of the restricted time to a horizon between event times is
//! exact, the one `summary(fit, rmean =)` gives for a fit made with
//! `influence = TRUE`, and not the interpolation it makes without. The recursion
//! and how its memory is bounded are described in `influence`: clusters are
//! processed in blocks, so the influence of every cluster at every time is never
//! held. The influence at times chosen by the caller is returned.
//!
//! # The bootstrap
//!
//! [`bootstrap`] reweights the intervals by random cluster
//! weights, $\mathrm{Dirichlet}(1, \dots, 1)$ scaled to mean 1 \[3\], one weight per cluster
//! drawn from a seed per replicate, and repeats the estimate. The point estimate
//! and every replicate go through one function, so an interval is
//! around what was reported. Replicates run in parallel and each depends on its
//! seed only, so the result does not depend on the number of threads. The
//! ranking of rows, the grid of event times and the opening state of each
//! individual are the same in every replicate, and the plan is built once.
//!
//! # Edge cases
//!
//! The estimate fails with an error when more weight leaves a state than was at
//! risk in it, beyond a tolerance. That cannot happen for well-formed data,
//! because every interval counted as moving was counted as at risk with the
//! same weight, and the check is there because the failure is otherwise silent:
//! the probabilities still sum to one and only their range gives it away. A
//! distribution at the origin with no weight is all zeros.
//!
//! # References
//!
//! 1. Aalen OO, Johansen S. An empirical transition matrix for non-homogeneous
//!    Markov chains based on censored observations. Scand J Stat
//!    1978;5(3):141-50.
//! 2. Andersen PK, Borgan O, Gill RD, Keiding N. Statistical models based on
//!    counting processes. New York: Springer; 1993.
//! 3. Rubin DB. The Bayesian bootstrap. Ann Stat 1981;9(1):130-4.
//!    doi:10.1214/aos/1176345338
//! 4. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000.
//! 5. Therneau TM. Methods of the survfit function, vignette `methods` of the
//!    survival package, on the infinitesimal jackknife for the Aalen-Johansen
//!    estimate.

#![expect(
    clippy::cast_possible_truncation,
    reason = "a plan is built only when the row and table counts fit in u32"
)]

use std::borrow::Cow;

use core::fmt;
use epistat_core::role::Weights;

use epistat_core::{
    CodeOrder, Curve, CurveRow, Diagnostics, Estimator, FitError, Fitted, Glance, Horizon, Level,
    Measure, Missing, Seed, StandardErrors, Table, TimeUnit,
};
use epistat_inference::Influence;
use epistat_rng::{dirichlet_weights, replicate_seed};
use epistat_stats::sum::compensated;
use rayon::prelude::*;

use crate::bind::{self, Kept, Roles};
use crate::check::{check_ascending, check_lengths, refuse_non_finite};
use crate::error::{Error, Result};
use crate::order::{dense_index, dense_of_present, pick_used};
use crate::surv::{Surv, SurvData};
use crate::survcheck::Policy;
use crate::survfit::confint::{Scale, limits};
use crate::survfit::{ConfType, RestrictedMean};
use crate::timefix::TimeFix;

mod records;
mod stays;
pub use records::{StayColumns, StayRecords};
pub use stays::Stays;

pub(crate) mod influence;

pub(crate) mod engine;
pub(crate) use engine::*;

/// The intervals as four slices of the same length, with the state ranks
/// of the data. A rank at or above the number of states is outside the space.
///
/// The starts and stops are the times after the tie policy, held by the
/// prepared data and not by the caller's data, and the ranks are derived from
/// the state labels. The struct only keeps the four slices together as one
/// argument.
#[derive(Debug, Clone, Copy)]
struct Rows<'a> {
    starts: &'a [f64],
    stops: &'a [f64],
    from_states: &'a [u32],
    to_states: &'a [u32],
}

impl Rows<'_> {
    const fn len(&self) -> usize {
        self.starts.len()
    }
}

/// The rank that stands for a state outside the space.
const OUTSIDE: u32 = u32::MAX;

/// The occupation probabilities at every event time, and the weight at risk.
struct Occupation {
    /// `time * state`, row-major: the probability of each state after each time.
    probabilities: Vec<f64>,
    /// The total weight at risk at each time.
    at_risk: Vec<f64>,
    /// `time * state`, row-major: the weight at risk in each state at each
    /// time.
    at_risk_by_state: Vec<f64>,
}

/// Which cells of the risk and transition tables each row adds its weight to.
///
/// With the times ascending, the times a row is at risk at, and the time it
/// leaves at, are ranges found by binary search, and they depend on the
/// intervals and the times only, so a bootstrap finds them once for all its
/// replicates. Each list is in row order. Walking it adds the weights to every
/// cell in the order of the two loops over the rows in the direct path, so each
/// sum is the same f64.
struct Plan {
    risk: Vec<RiskEntry>,
    moves: Vec<MoveEntry>,
}

struct RiskEntry {
    row: u32,
    origin: u32,
    first: u32,
    last: u32,
}

struct MoveEntry {
    row: u32,
    /// `origin * states + destination` within a time's block.
    slot: u32,
    first: u32,
    last: u32,
}

impl Plan {
    /// `None` when the times are not ascending and free of NaN, or a table
    /// would not be indexed by `u32`; the sums then run over every time.
    fn new(intervals: Rows<'_>, times: &[f64], states: usize) -> Option<Self> {
        if !times.windows(2).all(|pair| pair[0] <= pair[1])
            || u32::try_from(intervals.starts.len()).is_err()
            || u32::try_from(times.len() * states * states).is_err()
        {
            return None;
        }
        let mut risk = Vec::new();
        let mut moves = Vec::new();
        for row in 0..intervals.starts.len() {
            let (start, stop) = (intervals.starts[row], intervals.stops[row]);
            let origin = intervals.from_states[row] as usize;
            if origin >= states || start.is_nan() || stop.is_nan() {
                continue;
            }
            // `start < time <= stop`.
            let first = times.partition_point(|&time| time <= start);
            let last = times.partition_point(|&time| time <= stop);
            if first < last {
                risk.push(RiskEntry {
                    row: row as u32,
                    origin: origin as u32,
                    first: first as u32,
                    last: last as u32,
                });
            }
            let destination = intervals.to_states[row] as usize;
            // `time == stop` and `start < time`: all the times equal to `stop`
            // qualify when `start < stop`, and none otherwise.
            if destination < states && origin != destination && start < stop {
                let first = times.partition_point(|&time| time < stop);
                if first < last {
                    moves.push(MoveEntry {
                        row: row as u32,
                        slot: (origin * states + destination) as u32,
                        first: first as u32,
                        last: last as u32,
                    });
                }
            }
        }
        Some(Self { risk, moves })
    }
}

/// Weight at risk in each state, and weight moving between them, at every time.
///
/// A state rank of `states` or above means "outside the space", and is counted
/// into neither the risk set nor the transitions.
///
/// Returns `at_risk` as `time * state` and `moves` as `time * state * state`,
/// both row-major.
///
/// The `start < time` clause on the transitions keeps a zero-length interval
/// from being credited as leaving a state it was never at risk in.
// `stops[index] == time` is exact on purpose: the times are the intervals' own
// stop times, and a row leaves at its stop or it does not.
#[expect(clippy::float_cmp, reason = "a row leaves at its own stop time")]
fn accumulate(
    starts: &[f64],
    stops: &[f64],
    from_states: &[u32],
    to_states: &[u32],
    weights: &[f64],
    times: &[f64],
    states: usize,
    plan: Option<&Plan>,
) -> (Vec<f64>, Vec<f64>) {
    let rows = starts.len();

    let mut at_risk = vec![0.0f64; times.len() * states];
    let mut moves = vec![0.0f64; times.len() * states * states];

    if let Some(plan) = plan {
        for entry in &plan.risk {
            let weight = weights[entry.row as usize];
            for position in entry.first as usize..entry.last as usize {
                at_risk[position * states + entry.origin as usize] += weight;
            }
        }
        for entry in &plan.moves {
            let weight = weights[entry.row as usize];
            for position in entry.first as usize..entry.last as usize {
                moves[position * states * states + entry.slot as usize] += weight;
            }
        }
        return (at_risk, moves);
    }

    // Parallel over times. Each time owns one risk row and one transition
    // block and reads the intervals without writing them, so there is
    // nothing to reconcile between threads, and each accumulation runs over
    // the intervals in input order.
    at_risk
        .par_chunks_mut(states)
        .zip(moves.par_chunks_mut(states * states))
        .zip(times.par_iter())
        .for_each(|((risk, block), &time)| {
            for index in 0..rows {
                let origin = from_states[index] as usize;
                if starts[index] < time && time <= stops[index] && origin < states {
                    risk[origin] += weights[index];
                }
            }
            // A second pass rather than one fused with the first, so each
            // accumulation runs over the intervals in the same order.
            for index in 0..rows {
                let origin = from_states[index] as usize;
                let destination = to_states[index] as usize;
                if stops[index] == time
                    && starts[index] < time
                    && origin < states
                    && destination < states
                    && origin != destination
                {
                    block[origin * states + destination] += weights[index];
                }
            }
        });
    (at_risk, moves)
}

/// The occupation probabilities at every time of `times`, and the weight at
/// risk at each.
///
/// `weights` is one weight per interval, `times` the event times, usually
/// ascending, `initial` the distribution over the `states` states before the
/// first time, and `rate_tolerance` how far the summed leaving rate of a state
/// may exceed 1 before the data is refused. The accumulations and the product
/// into transition matrices happen in one call.
///
/// The arithmetic follows the textbook order throughout: a state with nobody
/// at risk gets an identity row rather than a division, the diagonal is
/// $1 - \sum \text{rates}$ clamped at zero, and the running product applies the matrix
/// on the right, so $p_j = \sum_i p_i A_{ij}$. Reassociating any of those moves the
/// last digits.
///
/// # Errors
///
/// An input error when `weights` does not hold one weight per interval,
/// `initial` does not hold one entry per state, or more weight leaves a state
/// than was at risk in it.
fn occupation(
    intervals: Rows<'_>,
    weights: &[f64],
    times: &[f64],
    initial: &[f64],
    states: usize,
    rate_tolerance: f64,
) -> Result<Occupation> {
    check_lengths(&[("starts", intervals.len()), ("weights", weights.len())])?;
    if initial.len() != states {
        return Err(Error::options(
            "the initial distribution must have one entry per state",
        ));
    }

    let plan = Plan::new(intervals, times, states);
    let (probabilities, at_risk, at_risk_by_state) = product_integral(
        intervals,
        weights,
        times,
        initial,
        states,
        rate_tolerance,
        true,
        plan.as_ref(),
    )?;
    Ok(Occupation {
        probabilities,
        at_risk,
        at_risk_by_state,
    })
}

/// The distribution at the origin, for one weighting.
///
/// The total is a compensated sum. It is a normalising denominator, so a
/// last-place difference here would move every probability of every curve.
///
/// A total weight of zero, which leaves no distribution to normalise, is an
/// An input error.
fn initial_distribution(
    first_states: &[i32],
    first_positions: &[u32],
    weights: &[f64],
    states: usize,
) -> Result<Vec<f64>> {
    let mut occupancy = vec![0.0f64; states];
    for (&opening, &position) in first_states.iter().zip(first_positions.iter()) {
        // A negative rank is a state outside the declared space.
        if let Ok(state) = usize::try_from(opening) {
            occupancy[state] += weights[position as usize];
        }
    }
    let total = compensated(occupancy.iter().copied());
    if total <= 0.0 {
        return Err(Error::no_information(
            "the opening intervals carry no weight in the state space, so there is no initial distribution",
        ));
    }
    Ok(occupancy.iter().map(|value| value / total).collect())
}

/// The product integral over `times`: `states` probabilities per time, and with
/// `with_risk` the total weight at risk at each time and the weight at risk in
/// each state at each time, `time * state`, otherwise empty vectors. The point estimate and every bootstrap replicate come through here.
fn product_integral(
    intervals: Rows<'_>,
    weights: &[f64],
    times: &[f64],
    initial: &[f64],
    states: usize,
    rate_tolerance: f64,
    with_risk: bool,
    plan: Option<&Plan>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    // The accumulations for every time at once.
    let (at_risk, moves) = accumulate(
        intervals.starts,
        intervals.stops,
        intervals.from_states,
        intervals.to_states,
        weights,
        times,
        states,
        plan,
    );

    // The product integral is sequential in time by construction, so no rayon
    // here. It is `T * S^2` and `T` is bounded; the parallelism that pays is
    // over replicates, one level up.
    let mut probabilities = initial.to_vec();
    let mut next = vec![0.0f64; states];
    let mut transition = vec![0.0f64; states * states];
    let mut out = Vec::with_capacity(times.len() * states);
    let mut totals = Vec::with_capacity(if with_risk { times.len() } else { 0 });

    for (position, &time) in times.iter().enumerate() {
        let risk = &at_risk[position * states..(position + 1) * states];
        let block = &moves[position * states * states..(position + 1) * states * states];
        transition.fill(0.0);
        for i in 0..states {
            if risk[i] <= 0.0 {
                transition[i * states + i] = 1.0;
                continue;
            }
            let mut leaving = 0.0f64;
            for j in 0..states {
                if i == j {
                    continue;
                }
                let rate = block[i * states + j] / risk[i];
                transition[i * states + j] = rate;
                leaving += rate;
            }
            if leaving > 1.0 + rate_tolerance {
                return Err(Error::inconsistent(format!(
                    "more weight left state {i} at time {time} than was at risk \
                     in it ({leaving:.4}); the interval data is malformed"
                )));
            }
            transition[i * states + i] = (1.0 - leaving).max(0.0);
        }
        for j in 0..states {
            next[j] =
                compensated((0..states).map(|i| probabilities[i] * transition[i * states + j]));
        }
        probabilities.copy_from_slice(&next);
        out.extend_from_slice(&probabilities);
        if with_risk {
            totals.push(compensated(risk.iter().copied()));
        }
    }
    Ok((out, totals, if with_risk { at_risk } else { Vec::new() }))
}

/// The restricted mean time in each state up to `horizon`, from one replicate's
/// curve.
///
/// The integral of the occupation probability, a sum of rectangles because the
/// curve is a step function. The segment from the origin to the first event
/// time uses the starting distribution.
///
/// `curve` holds one row of `states` probabilities for each of `times`, row
/// major, the row at a time being the distribution from that time on. Rows at
/// or before `origin` only set the current distribution. The result has one
/// total per state, all zero when `horizon` is not after `origin`. The slices
/// are not checked; [`lowlevel::integrate`](crate::engine::lowlevel::integrate) is the
/// checked public form.
#[must_use]
pub(crate) fn integrate_unchecked(
    curve: &[f64],
    times: &[f64],
    initial: &[f64],
    states: usize,
    horizon: f64,
    origin: f64,
) -> Vec<f64> {
    let mut totals = vec![0.0f64; states];
    if horizon <= origin {
        return totals;
    }
    let mut occupancy = initial.to_vec();
    let mut previous = origin;
    for (position, &time) in times.iter().enumerate() {
        let row = &curve[position * states..(position + 1) * states];
        if time <= origin {
            occupancy.copy_from_slice(row);
            continue;
        }
        let boundary = time.min(horizon);
        let width = boundary - previous;
        if width > 0.0 {
            for state in 0..states {
                totals[state] += occupancy[state] * width;
            }
        }
        previous = boundary;
        if previous >= horizon {
            return totals;
        }
        occupancy.copy_from_slice(row);
    }
    let width = horizon - previous;
    if width > 0.0 {
        for state in 0..states {
            totals[state] += occupancy[state] * width;
        }
    }
    totals
}

/// The clustered bootstrap of the occupation probabilities, replicates and all.
///
/// Replicate `r` draws one weight per cluster from the seed `seeds[r]` and multiplies
/// the base weight `base[i]` of each interval by the weight of its cluster
/// `cluster_codes[i]`. The opening distribution is formed from the weights of
/// the intervals at `first_positions`, which open the follow-up of each
/// individual, in the states `first_states`, where a negative rank means a
/// state outside the space.
///
/// `horizons` selects what comes back. Empty returns the occupation
/// probabilities, `replicate * time * state`. Non-empty returns the restricted
/// expected times from `origin`, `replicate * horizon * state`. Returns the
/// replicates concatenated in seed order.
///
/// # Errors
///
/// An input error for an empty state space, a slice of the wrong length, a
/// cluster code not below `n_clusters`, a position outside the intervals, an
/// opening state not below `states`, a replicate in which the opening
/// intervals carry no weight inside the state space (no initial distribution
/// exists), or when more weight leaves a state than was at risk in it in some
/// replicate.
fn bootstrap_rows(
    intervals: Rows<'_>,
    base: &[f64],
    cluster_codes: &[u32],
    first_positions: &[u32],
    first_states: &[i32],
    times: &[f64],
    horizons: &[f64],
    origin: f64,
    seeds: &[Seed],
    n_clusters: usize,
    states: usize,
    rate_tolerance: f64,
) -> Result<Vec<f64>> {
    if states == 0 {
        return Err(Error::no_information(
            "an empty state space has no occupation probabilities to estimate",
        ));
    }
    check_lengths(&[
        ("starts", intervals.len()),
        ("base", base.len()),
        ("cluster_codes", cluster_codes.len()),
    ])?;
    check_lengths(&[
        ("first_positions", first_positions.len()),
        ("first_states", first_states.len()),
    ])?;
    if cluster_codes
        .iter()
        .any(|&code| code as usize >= n_clusters)
    {
        return Err(Error::out_of_range(
            "cluster_codes must be below n_clusters",
        ));
    }
    if first_positions
        .iter()
        .any(|&position| position as usize >= intervals.len())
    {
        return Err(Error::out_of_range(
            "first_positions index past the intervals",
        ));
    }
    if first_states
        .iter()
        .any(|&state| usize::try_from(state).is_ok_and(|rank| rank >= states))
    {
        return Err(Error::out_of_range(
            "first_states must be below the state count",
        ));
    }

    let plan = Plan::new(intervals, times, states);
    let per_replicate: Vec<Vec<f64>> = seeds
        .par_iter()
        .map_init(
            || (Vec::<f64>::new(), Vec::<f64>::new()),
            |(draw, weights), &seed| {
                dirichlet_weights(n_clusters, seed, draw);
                // The replicate's row weights: the base weight times its
                // cluster's draw.
                weights.clear();
                weights.extend(
                    base.iter()
                        .zip(cluster_codes.iter())
                        .map(|(&weight, &code)| weight * draw[code as usize]),
                );
                let weights: &[f64] = weights;
                let initial = initial_distribution(first_states, first_positions, weights, states)?;
                let (curve, _, _) = product_integral(
                    intervals,
                    weights,
                    times,
                    &initial,
                    states,
                    rate_tolerance,
                    false,
                    plan.as_ref(),
                )?;
                if horizons.is_empty() {
                    return Ok(curve);
                }
                let mut out = Vec::with_capacity(horizons.len() * states);
                for &horizon in horizons {
                    out.extend_from_slice(&integrate_unchecked(
                        &curve, times, &initial, states, horizon, origin,
                    ));
                }
                Ok(out)
            },
        )
        .collect::<Result<_>>()?;

    Ok(per_replicate.concat())
}

epistat_core::spec! {
    /// State occupation probabilities of a multi-state process by the
    /// Aalen-Johansen product integral, R's `survfit(Surv(start, stop,
    /// state) ~ 1, id = id, istate = istate)`: the outcome, the subject ids,
    /// the starting states, weights and clusters by column name.
    ///
    /// The event column holds 0 for censoring and the code from 1 of the
    /// state a row ends in; the states are the codes from 1 to the largest.
    /// The outcome needs an entry time, the start of each row. See the
    /// [module documentation](self) for the data and the checks.
    /// [`fit`](Self::fit) gives a [`MultistateFit`], one [`Curve`] of state
    /// occupation with a series per state; [`fit_data`](Self::fit_data) is
    /// the engine path on bound data.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Multistate {
        required {
            /// The outcome: the entry and exit time of each row and the
            /// state it ends in, 0 for censoring.
            surv / get_surv: Surv, r "formula";
            /// The column of the subject ids.
            id / get_id: String as into, r "id";
        }
        optional {
            /// Whether the curve has standard errors and intervals, by the
            /// infinitesimal jackknife over the clusters that `survfit`
            /// reports.
            se / get_se: StandardErrors = StandardErrors::Compute, r "se.fit";
            /// The transformation of the confidence limits.
            conf_type / get_conf_type: ConfType = ConfType::Log, r "conf.type";
            /// The level of the confidence limits.
            level / get_level: Level = Level::P95, r "conf.int";
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the ids and clusters are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the state each row starts in, a code from 1;
            /// unset, it is resolved from the subject's earlier rows.
            istate / get_istate: String as into, r "istate";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of the variance; the ids without
            /// it.
            cluster / get_cluster: String as into, r "cluster";
            /// The distribution over the states before the first time, one
            /// entry per state; unset, it is formed from the opening rows of
            /// the subjects, weighted, as `survfit` without `p0`.
            initial / get_initial: Vec<f64> as into, r "p0";
            /// The horizon of the restricted time in each state, the area
            /// under each state's curve from the origin, as
            /// `summary(fit, rmean = )`; unset, none is computed.
            rmean / get_rmean: Horizon as into, r "rmean";
        }
    }
}

impl Multistate {
    /// The probability of every state over time, as one curve. Each series
    /// starts at the origin of follow-up, the smaller of 0 and every time,
    /// with the initial distribution, has a row at each event time, and ends
    /// at the last follow-up time, as `survfit`'s curves do, with a row there
    /// when it is after the last event. Each series is labelled by its state
    /// code. With [`rmean`](Self::rmean) set, the fit holds the restricted
    /// time in each state with its standard error.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null, and the
    /// errors of [`fit_data`](Self::fit_data). A curve is never refused.
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<MultistateFit, FitError<MultistateFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    /// [`fit`](Self::fit) with row `i` counted `counts[i]` times when given.
    fn fit_counted(&self, data: &Table<'_>, counts: Option<&[u32]>) -> Result<MultistateFit> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            weights: self.get_weights(),
            id: Some(self.get_id().as_str()),
            cluster: self.get_cluster().map(String::as_str),
            istate: self.get_istate().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let mut fit = self.fit_bound(&bound.data()?, bound.unit())?;
        kept.record(&mut fit.diagnostics);
        Ok(fit)
    }

    /// The occupation probabilities on bound data, the engine of
    /// [`fit`](Self::fit), giving the same [`MultistateFit`]. `data` holds
    /// the id column, and the starting states and clusters when used; the
    /// specification's column names are not read.
    ///
    /// # Errors
    ///
    /// The errors of [`estimate`] and [`variance`].
    pub fn fit_data(&self, data: &SurvData<'_>) -> Result<MultistateFit> {
        self.fit_bound(data, None)
    }

    /// The fit on bound data, its curve in `unit` when given.
    fn fit_bound(&self, data: &SurvData<'_>, unit: Option<TimeUnit>) -> Result<MultistateFit> {
        let fixed = data.clone().with_timefix(*self.get_timefix())?;
        let surv = fixed.followup();
        let mut times: Vec<f64> = fixed
            .used_rows()
            .filter(|&row| surv.status()[row as usize] != 0)
            .map(|row| surv.stop()[row as usize])
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        let origin = crate::survfit::used_origin(&fixed, surv);
        // The curve ends at the last follow-up time, as survfit's does; a
        // time without an event leaves the probabilities as they are.
        let last = fixed
            .used_rows()
            .map(|row| surv.stop()[row as usize])
            .fold(origin, f64::max);
        if last > times.last().copied().unwrap_or(origin) {
            times.push(last);
        }
        let options = MultistateOptions {
            timefix: TimeFix::Exact,
            initial: self.get_initial().cloned(),
            ..MultistateOptions::default()
        };
        let estimate = estimate(&fixed, &times, &options)?;
        let tau = self
            .get_rmean()
            .map(|&h| crate::check::horizon_time(h, unit))
            .transpose()?;
        if let Some(tau) = tau
            && tau < origin
        {
            return Err(Error::value(format!(
                "rmean: the horizon {tau} is before the origin of the curves, {origin}"
            )));
        }
        let se = if self.get_se().computed() {
            let mut variance_options = OccupationVarianceOptions::new(origin);
            variance_options.horizons = tau.map(Horizon::new).into_iter().collect();
            Some(variance(&fixed, &times, &options, &variance_options)?)
        } else {
            None
        };
        let restricted_means = tau
            .map(|tau| {
                let means = crate::engine::lowlevel::integrate(
                    &estimate.probabilities,
                    &times,
                    &estimate.initial,
                    estimate.n_states,
                    tau,
                    origin,
                )?;
                Ok::<_, Error>(
                    means
                        .into_iter()
                        .enumerate()
                        .map(|(s, mean)| RestrictedMean {
                            tau,
                            mean,
                            se: se
                                .as_ref()
                                .map(|v| v.se_rmean[s])
                                .filter(|value| value.is_finite()),
                        })
                        .collect::<Vec<_>>(),
                )
            })
            .transpose()?;
        let z = epistat_stats::dist::normal::quantile(self.get_level().upper_probability());
        let conf_type = *self.get_conf_type();
        let row = |time: f64, p: f64, se: Option<f64>| {
            let se = se.filter(|value| value.is_finite());
            let (lower, upper) = match se {
                Some(s) if conf_type != ConfType::None => {
                    let (lower, upper) = limits(conf_type, z, p, s, Scale::Surv, None);
                    (
                        Some(lower).filter(|v| v.is_finite()),
                        Some(upper).filter(|v| v.is_finite()),
                    )
                }
                _ => (None, None),
            };
            CurveRow::new(time, p)
                .with_se(se)
                .with_interval(lower, upper)
        };
        let states = estimate.n_states;
        let end = times.last().copied().unwrap_or(origin);
        let mut curve = Curve::builder(Measure::StateOccupation, *self.get_level());
        if let Some(unit) = unit {
            curve.unit(unit);
        }
        for s in 0..states {
            curve.series("all", &(s + 1).to_string(), origin, end)?;
            if times.first().is_none_or(|&t| t > origin) {
                let se_initial = se.as_ref().map(|v| v.se_initial[s]);
                curve.row(row(origin, estimate.initial[s], se_initial))?;
            }
            for (i, &time) in times.iter().enumerate() {
                let se = se.as_ref().map(|v| v.se[i * states + s]);
                let n_at_risk = estimate.at_risk_by_state.get(i * states + s).copied();
                curve.row(
                    row(time, estimate.probabilities[i * states + s], se).with_n_at_risk(n_at_risk),
                )?;
            }
        }
        Ok(MultistateFit {
            curve: curve.build()?,
            restricted_means,
            n_rows: fixed.n_rows(),
            n_used: fixed.n_used(),
            n_events: fixed
                .used_rows()
                .filter(|&row| fixed.followup().status()[row as usize] != 0)
                .count(),
            diagnostics: Diagnostics::default(),
        })
    }
}

impl Estimator for Multistate {
    type Fit = MultistateFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<MultistateFit, FitError<MultistateFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<MultistateFit, FitError<MultistateFit, Error>> {
        Ok(self.fit_counted(data, Some(counts))?)
    }
}

/// The state occupation curves of a [`Multistate`] fit: one [`Curve`] with
/// a series per state.
#[derive(Clone, Debug, PartialEq)]
pub struct MultistateFit {
    curve: Curve,
    restricted_means: Option<Vec<RestrictedMean>>,
    n_rows: usize,
    n_used: usize,
    n_events: usize,
    diagnostics: Diagnostics,
}

impl MultistateFit {
    /// The curves as one [`Curve`], a series per state.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }

    /// The curves as one [`Curve`], taken out of the fit.
    #[must_use]
    pub fn into_curve(self) -> Curve {
        self.curve
    }

    /// The labels of the states, `"1"` to the largest code.
    #[must_use]
    pub fn states(&self) -> &[String] {
        self.curve.states()
    }

    /// The restricted time in each state up to the horizon of
    /// [`Multistate::rmean`], one per state in the order of
    /// [`states`](Self::states), `None` when no horizon was set.
    ///
    /// The time in state $j$ is $\int_o^\tau \hat p_j(u)\thinspace du$ from the origin
    /// $o$ of the curves to the horizon $\tau$, the `rmean` column of
    /// `summary(fit, rmean = tau)$table` for a multi-state `survfit`, and the
    /// times sum to $\tau - o$. A horizon past the last follow-up holds the
    /// last probabilities. The standard error is the infinitesimal jackknife
    /// over the clusters, the ids without a cluster column, of the integral
    /// itself, which `survfit` reports as `se(rmean)` for a fit made with
    /// `influence = TRUE`; it is exact between event times, where `survfit`
    /// without `influence` interpolates. `mstate::ELOS` gives the same times
    /// and no standard error. It is `None` with
    /// [`StandardErrors::None`].
    #[must_use]
    pub fn rmean(&self) -> Option<&[RestrictedMean]> {
        self.restricted_means.as_deref()
    }
}

impl AsRef<Curve> for MultistateFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}

impl fmt::Display for MultistateFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.curve)?;
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl Fitted for MultistateFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The rows given and used, and the rows that end in a state as the
    /// events.
    fn glance(&self) -> Glance {
        let mut glance = Glance::new(self.n_rows, self.n_used);
        glance.n_events = Some(self.n_events);
        glance
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

/// The tolerance of the leaving-rate check: the one given, checked, or the
/// rounding bound of [`MultistateOptions::rate_tolerance`] for `rows` rows and `states`
/// states.
fn rate_tolerance(opts: &MultistateOptions, rows: usize, states: usize) -> Result<f64> {
    match opts.rate_tolerance {
        Some(tolerance) if tolerance.is_finite() && tolerance >= 0.0 => Ok(tolerance),
        Some(tolerance) => Err(Error::options(format!(
            "rate_tolerance must be finite and not negative, got {tolerance}"
        ))),
        None => Ok((2 * rows + states) as f64 * f64::EPSILON),
    }
}

/// The occupation probabilities at every time, with the rows behind them.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OccupationEstimate {
    pub(crate) probabilities: Vec<f64>,
    pub(crate) at_risk: Vec<f64>,
    pub(crate) at_risk_by_state: Vec<f64>,
    pub(crate) initial: Vec<f64>,
    pub(crate) n_states: usize,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl OccupationEstimate {
    /// `time * state`, row-major: the probability of each state after each
    /// time. State `k` is status code `k + 1`.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// The total weight at risk at each time.
    #[must_use]
    pub fn at_risk(&self) -> &[f64] {
        &self.at_risk
    }

    /// `time * state`, row-major: the weight at risk in each state at each
    /// time, the rows in the state whose interval covers the time.
    #[must_use]
    pub fn at_risk_by_state(&self) -> &[f64] {
        &self.at_risk_by_state
    }

    /// The distribution over the states before the first time, as given or as
    /// formed from the opening rows.
    #[must_use]
    pub fn initial(&self) -> &[f64] {
        &self.initial
    }

    /// The number of states, `n_codes` of the data.
    #[must_use]
    pub const fn n_states(&self) -> usize {
        self.n_states
    }

    /// The number of rows of the data, including rows of weight 0.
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

impl OccupationEstimate {
    /// The probability of each state after the time at position `time`, a
    /// row of [`OccupationEstimate::probabilities`]; `None` beyond the times.
    #[must_use]
    pub fn at(&self, time: usize) -> Option<&[f64]> {
        let s = self.n_states;
        self.probabilities.get(time * s..(time + 1) * s)
    }
}

/// The replicates of a clustered bootstrap, with the rows behind them.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[expect(
    clippy::struct_field_names,
    reason = "the field is the quantity the struct is named for, as its accessor is"
)]
pub struct Replicates {
    pub(crate) values: Vec<f64>,
    pub(crate) n_replicates: usize,
    pub(crate) n_states: usize,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl Replicates {
    /// The replicates concatenated in replicate order. Without horizons each is
    /// `time * state`, the occupation probabilities. With horizons each is
    /// `horizon * state`, the restricted expected time in each state from the
    /// origin to the horizon.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The number of replicates.
    #[must_use]
    pub const fn n_replicates(&self) -> usize {
        self.n_replicates
    }

    /// The number of states, `n_codes` of the data.
    #[must_use]
    pub const fn n_states(&self) -> usize {
        self.n_states
    }

    /// The number of rows of the data, including rows of weight 0.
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

/// Whether a row from `start` to `stop` is under observation at `time`. A row
/// that opens at `time` is not, save at the `earliest` start of all, which
/// nobody precedes.
fn covers(start: f64, stop: f64, time: f64, earliest: f64) -> bool {
    let entered = if time > earliest {
        start < time
    } else {
        start <= time
    };
    entered && time <= stop
}

/// What the data give the shared code, once checked: the ranks of the states,
/// the rows the curve starts from and the clusters, for the rows used.
struct Prepared<'a> {
    data: SurvData<'a>,
    /// The rows used, or `None` when every row is used.
    index: Option<Vec<u32>>,
    from_states: Vec<u32>,
    to_states: Vec<u32>,
    /// Positions among the rows used of the subjects under observation at the
    /// start, in the order of the subjects' dense ids.
    first_positions: Vec<u32>,
    first_states: Vec<i32>,
    clusters: Option<Vec<u32>>,
    n_states: usize,
}

impl<'a> Prepared<'a> {
    /// Apply the tie rule, check the follow-up of each subject and read the
    /// states of the rows used.
    fn new(data: &SurvData<'a>, opts: &MultistateOptions, clustered: bool) -> Result<Self> {
        let data = data.clone().with_timefix(opts.timefix)?;
        let check = crate::survcheck::check(&data)?;
        check.enforce(Policy::for_data(&data))?;
        let surv = data.followup();
        let stop = surv.stop();
        let start = surv.start().ok_or_else(|| {
            Error::missing(
                "multi-state estimates need the start of each interval, the start column",
            )
        })?;
        if data.n_used() == 0 {
            return Err(Error::no_information(
                "no row has positive weight, so there is nothing to estimate",
            ));
        }
        let ids = data.id().ok_or_else(|| {
            Error::missing(
                "multi-state estimates need an id column to know which rows belong together",
            )
        })?;
        let n_states = surv.n_codes() as usize;
        let index = data.used_index();
        let every: Vec<u32>;
        let rows: &[u32] = if let Some(used) = &index {
            used
        } else {
            every = (0..data.n_rows() as u32).collect();
            &every
        };

        let mut from_states = Vec::with_capacity(rows.len());
        let mut to_states = Vec::with_capacity(rows.len());
        for &row in rows {
            let state = check.istate[row as usize];
            if state == 0 {
                return Err(Error::missing(format!(
                    "row {row} has no starting state: give istate, or drop the row"
                )));
            }
            from_states.push(state - 1);
            to_states.push(match surv.status()[row as usize] {
                0 => OUTSIDE,
                code => u32::try_from(code - 1).expect("status is at least 1 here"),
            });
        }

        // The opening row of a subject: the first by stop, then start, then
        // row number, the order survcheck reads the rows in.
        let mut opening = vec![u32::MAX; data.n_ids()];
        for row in 0..data.n_rows() {
            let slot = &mut opening[ids[row] as usize];
            let earlier = *slot == u32::MAX
                || (stop[row], start[row])
                    .partial_cmp(&(stop[*slot as usize], start[*slot as usize]))
                    .is_some_and(std::cmp::Ordering::is_lt);
            if earlier {
                *slot = row as u32;
            }
        }
        let mut position = vec![u32::MAX; if index.is_some() { data.n_rows() } else { 0 }];
        if index.is_some() {
            for (at, &row) in rows.iter().enumerate() {
                position[row as usize] = at as u32;
            }
        }
        let opening: Vec<u32> = opening
            .iter()
            .map(|&row| {
                if index.is_some() {
                    position[row as usize]
                } else {
                    row
                }
            })
            .filter(|&at| at != u32::MAX)
            .collect();
        let first_positions = match opts.start_time.or_else(|| {
            let state = |at: u32| from_states[at as usize];
            let entry = |at: u32| start[rows[at as usize] as usize];
            let mut pairs = opening.windows(2).map(|two| (two[0], two[1]));
            let one_state = pairs.clone().all(|(a, b)| state(a) == state(b));
            if one_state || pairs.all(|(a, b)| entry(a).total_cmp(&entry(b)).is_eq()) {
                return None;
            }
            let events = rows.iter().filter(|&&row| surv.status()[row as usize] != 0);
            events.map(|&row| stop[row as usize]).min_by(f64::total_cmp)
        }) {
            Some(time) => {
                let earliest = rows.iter().map(|&row| start[row as usize]);
                let earliest = earliest.fold(f64::INFINITY, f64::min);
                let mut present: Vec<u32> = (0..rows.len() as u32)
                    .filter(|&at| {
                        let row = rows[at as usize] as usize;
                        covers(start[row], stop[row], time, earliest)
                    })
                    .collect();
                present.sort_by_key(|&at| ids[rows[at as usize] as usize]);
                present
            }
            None => opening,
        };
        let first_states = first_positions
            .iter()
            .map(|&at| {
                i32::try_from(from_states[at as usize]).map_err(|_| {
                    Error::out_of_range("a state code above the largest i32 is not supported")
                })
            })
            .collect::<Result<Vec<i32>>>()?;

        let clusters = if clustered {
            let codes = data.cluster().ok_or_else(|| {
                Error::missing(
                    "the bootstrap resamples clusters, so the data need a cluster column",
                )
            })?;
            Some(rows.iter().map(|&row| codes[row as usize]).collect())
        } else {
            None
        };
        Ok(Self {
            data,
            index,
            from_states,
            to_states,
            first_positions,
            first_states,
            clusters,
            n_states,
        })
    }

    /// The start, stop and weight of the rows used.
    fn columns(&self) -> Result<Columns<'_>> {
        let surv = self.data.followup();
        let start = surv
            .start()
            .ok_or_else(|| Error::missing("multi-state estimates need a start column"))?;
        let index = self.index.as_deref();
        Ok(Columns {
            starts: pick_used(start, index),
            stops: pick_used(surv.stop(), index),
            weights: match self.data.weight() {
                Some(weight) => pick_used(weight, index),
                None => Cow::Owned(vec![1.0; self.data.n_used()]),
            },
        })
    }
}

/// The columns of the rows used.
struct Columns<'a> {
    starts: Cow<'a, [f64]>,
    stops: Cow<'a, [f64]>,
    weights: Cow<'a, [f64]>,
}

/// A given initial distribution: one entry per state, none negative or not a
/// number, summing to 1 to within the rounding of its entries.
fn check_distribution(initial: &[f64], states: usize) -> Result<()> {
    if initial.len() != states {
        return Err(Error::options(
            "the initial distribution must have one entry per state",
        ));
    }
    if initial.iter().any(|&p| !(p >= 0.0 && p.is_finite())) {
        return Err(Error::options(
            "the initial distribution must not hold a negative or non-finite entry",
        ));
    }
    // Each entry is rounded to a double, which is off by at most half an
    // epsilon of itself, so the total is off by at most half an epsilon per
    // state. The sum itself is compensated.
    let total = compensated(initial.iter().copied());
    if (total - 1.0).abs() > states as f64 * f64::EPSILON {
        return Err(Error::options(format!(
            "the initial distribution must sum to 1, and sums to {total}"
        )));
    }
    Ok(())
}

impl OccupationVarianceOptions {
    /// Options with the given starting time and nothing else requested.
    #[must_use]
    pub const fn new(origin: f64) -> Self {
        Self {
            origin,
            horizons: Vec::new(),
            influence_times: Vec::new(),
        }
    }
}

/// The standard errors of the occupation probabilities and the cumulative
/// hazards by the infinitesimal jackknife, with what is needed to read them.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OccupationVariance {
    pub(crate) probabilities: Vec<f64>,
    pub(crate) se: Vec<f64>,
    pub(crate) transitions: Vec<(u32, u32)>,
    pub(crate) cumhaz: Vec<f64>,
    pub(crate) se_cumhaz: Vec<f64>,
    pub(crate) se_time: Vec<f64>,
    pub(crate) se_initial: Vec<f64>,
    pub(crate) horizons: Vec<f64>,
    pub(crate) se_rmean: Vec<f64>,
    pub(crate) n_states: usize,
    pub(crate) n_clusters: usize,
    pub(crate) clusters: Vec<u32>,
    pub(crate) influence_times: Vec<f64>,
    pub(crate) influence: Option<Influence>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl OccupationVariance {
    /// `time * state`, row-major: the probability of each state after each
    /// time, from the recursion the standard errors come from. It equals
    /// [`OccupationEstimate::probabilities`] up to rounding, and is the estimate the
    /// errors belong to.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// `time * state`, row-major: the standard error of the probability of each
    /// state, `fit$std.err` of `survfit`.
    #[must_use]
    pub fn se(&self) -> &[f64] {
        &self.se
    }

    /// The transitions that occur among the rows used, as `(from, to)` ranks of
    /// states, ordered by `to` and then `from`, the order of the columns of
    /// `fit$cumhaz`. A move to the state the row is in is a transition. `survfit`
    /// also has a column for a transition seen only in rows of weight 0, which
    /// is not used here.
    #[must_use]
    pub fn transitions(&self) -> &[(u32, u32)] {
        &self.transitions
    }

    /// `time * transition`: the cumulative hazard of each transition.
    #[must_use]
    pub fn cumhaz(&self) -> &[f64] {
        &self.cumhaz
    }

    /// `time * transition`: its standard error, `fit$std.chaz`.
    #[must_use]
    pub fn se_cumhaz(&self) -> &[f64] {
        &self.se_cumhaz
    }

    /// `time * state`: the standard error of the restricted time in each state
    /// from `origin` to each time, `fit$std.auc`. It is exact when `times`
    /// holds every event time.
    #[must_use]
    pub fn se_time(&self) -> &[f64] {
        &self.se_time
    }

    /// The standard error of each state's initial probability, 0 when the
    /// initial distribution is given.
    #[must_use]
    pub fn se_initial(&self) -> &[f64] {
        &self.se_initial
    }

    /// The horizons of [`OccupationVarianceOptions::horizons`].
    #[must_use]
    pub fn horizons(&self) -> &[f64] {
        &self.horizons
    }

    /// `horizon * state`: the standard error of the restricted time in each
    /// state from the origin to the horizon, the `se(rmean)` that
    /// `summary(fit, rmean = horizon)` gives for a `fit` made with
    /// `influence = TRUE`.
    #[must_use]
    pub fn se_rmean(&self) -> &[f64] {
        &self.se_rmean
    }

    /// The number of states.
    #[must_use]
    pub const fn n_states(&self) -> usize {
        self.n_states
    }

    /// The number of clusters, the cluster column or else the ids, among the
    /// rows used.
    #[must_use]
    pub const fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// The caller's code of each cluster, ascending.
    #[must_use]
    pub fn clusters(&self) -> &[u32] {
        &self.clusters
    }

    /// The times of [`OccupationVarianceOptions::influence_times`].
    #[must_use]
    pub fn influence_times(&self) -> &[f64] {
        &self.influence_times
    }

    /// The influence function of each cluster on the probability of each
    /// state at the influence times, per cluster, with the codes of `clusters`
    /// as units: column `t * n_states + s` is state `s` at influence time `t`.
    /// It is $G$ times the sum over the cluster's rows of the weight
    /// times the derivative of the probability with respect to it, with $G$ the
    /// number of clusters. Its rule
    /// has no small-sample factor, as the standard errors, which its variance
    /// gives up to rounding. Only the times asked for are kept, since all of
    /// them would hold $\text{clusters} \cdot \text{times} \cdot \text{states}$ values. `None` without
    /// influence times.
    #[must_use]
    pub const fn influence(&self) -> Option<&Influence> {
        self.influence.as_ref()
    }

    /// The number of rows of the data, including rows of weight 0.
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

impl OccupationVariance {
    /// The standard error of the probability of each state after the time at
    /// position `time`, a row of [`OccupationVariance::se`]; `None` beyond the
    /// times.
    #[must_use]
    pub fn se_at(&self, time: usize) -> Option<&[f64]> {
        let s = self.n_states;
        self.se.get(time * s..(time + 1) * s)
    }
}

/// For each of `at`, the index of the last of `times` not after it, or `None`
/// when it is before the first.
pub(crate) fn snapshot_positions(times: &[f64], at: &[f64]) -> Vec<Option<usize>> {
    at.iter()
        .map(|&t| times.partition_point(|&x| x <= t).checked_sub(1))
        .collect()
}

/// [`variance`] with the influence as the recursion writes it, cluster by
/// influence time by state on the dfbeta scale, beside a result whose
/// `influence` is `None`.
pub(crate) fn variance_dfbeta(
    data: &SurvData<'_>,
    times: &[f64],
    opts: &MultistateOptions,
    v: &OccupationVarianceOptions,
) -> Result<(OccupationVariance, Vec<f64>)> {
    check_ascending(times, "times", true)?;
    let horizons = v
        .horizons
        .iter()
        .map(|&h| crate::check::horizon_time(h, None))
        .collect::<Result<Vec<f64>>>()?;
    check_ascending(&horizons, "horizons", false)?;
    check_ascending(&v.influence_times, "influence_times", false)?;
    if !v.origin.is_finite() {
        return Err(Error::options("origin must be finite"));
    }
    if times.first().is_some_and(|&t| t < v.origin) {
        return Err(Error::value("no time may be before the origin"));
    }
    let prepared = Prepared::new(data, opts, false)?;
    let Columns {
        starts,
        stops,
        weights,
    } = prepared.columns()?;
    let states = prepared.n_states;
    let initial = match &opts.initial {
        Some(given) => {
            check_distribution(given, states)?;
            given.clone()
        }
        None => initial_distribution(
            &prepared.first_states,
            &prepared.first_positions,
            &weights,
            states,
        )?,
    };

    // Clusters: the cluster column, else the ids.
    let (codes, levels) = match prepared.data.cluster() {
        Some(codes) => (codes, prepared.data.cluster_levels()),
        None => (
            prepared.data.id().ok_or_else(|| {
                Error::missing(
                    "multi-state estimates need an id column to know which rows belong together",
                )
            })?,
            prepared.data.id_levels(),
        ),
    };
    let rows_used: Cow<'_, [u32]> = prepared.index.as_deref().map_or_else(
        || Cow::Owned((0..prepared.data.n_rows() as u32).collect()),
        Cow::Borrowed,
    );
    let row_cluster: Vec<u32> = rows_used.iter().map(|&r| codes[r as usize]).collect();
    let present = dense_of_present(row_cluster.iter().copied());
    let local: Vec<u32> = row_cluster
        .iter()
        .map(|&c| dense_index(&present, c) as u32)
        .collect();
    let n_clusters = present.len();

    // The influence of the initial distribution, when it is estimated.
    let u0 = if opts.initial.is_none() {
        let total = compensated(
            prepared
                .first_positions
                .iter()
                .map(|&position| weights[position as usize]),
        );
        let mut u0 = vec![0.0f64; n_clusters * states];
        for (&position, &opening) in prepared
            .first_positions
            .iter()
            .zip(prepared.first_states.iter())
        {
            let cluster = local[position as usize] as usize;
            let weight = weights[position as usize];
            for (j, &p0) in initial.iter().enumerate() {
                let indicator = if usize::try_from(opening) == Ok(j) {
                    1.0
                } else {
                    0.0
                };
                u0[cluster * states + j] += weight * (indicator - p0) / total;
            }
        }
        Some(u0)
    } else {
        None
    };

    let snapshots = snapshot_positions(times, &v.influence_times);
    let out = influence::run(
        &influence::Process {
            start: &starts,
            stop: &stops,
            from: &prepared.from_states,
            to: &prepared.to_states,
            weight: &weights,
            cluster: &local,
        },
        &influence::Request {
            states,
            n_clusters,
            times,
            p0: &initial,
            u0: u0.as_deref(),
            origin: v.origin,
            horizons: &horizons,
            snapshots: &snapshots,
        },
    );
    let variance = OccupationVariance {
        probabilities: out.p,
        se: out.std_p,
        transitions: out.transitions,
        cumhaz: out.cumhaz,
        se_cumhaz: out.std_c,
        se_time: out.std_a,
        se_initial: out.std_initial,
        horizons: horizons.clone(),
        se_rmean: out.std_h,
        n_states: states,
        n_clusters,
        clusters: present
            .iter()
            .map(|&c| levels.map_or(c, |l| l.code(c as usize).unwrap_or(c)))
            .collect(),
        influence_times: v.influence_times.clone(),
        influence: None,
        n_rows: prepared.data.n_rows(),
        n_used: prepared.data.n_used(),
    };
    Ok((variance, out.influence))
}

#[cfg(test)]
mod tests {
    use super::{Plan, Rows, accumulate, bootstrap_rows, occupation};
    use epistat_core::Seed;
    use epistat_testkit::Tolerance;

    // Person A moves from state 0 to 1 at 2 and stays until 5. Person B is
    // censored at 3, a state outside the space. Person C moves at 4 and stays
    // until 6.
    const STARTS: [f64; 5] = [0.0, 2.0, 0.0, 0.0, 4.0];
    const STOPS: [f64; 5] = [2.0, 5.0, 3.0, 4.0, 6.0];
    const FROM: [u32; 5] = [0, 1, 0, 0, 1];
    const TO: [u32; 5] = [1, 1, 2, 1, 1];

    fn intervals<'a>(
        starts: &'a [f64],
        stops: &'a [f64],
        from_states: &'a [u32],
        to_states: &'a [u32],
    ) -> Rows<'a> {
        Rows {
            starts,
            stops,
            from_states,
            to_states,
        }
    }

    const CLOSE: Tolerance = Tolerance::exact().abs(1e-14);

    /// Worked by hand. At 2 three are at risk in state 0 and one moves, so the
    /// state 0 probability is 2/3. At 4 one is at risk in each state and the
    /// one in state 0 moves, so everyone is in state 1.
    #[test]
    fn the_product_integral_matches_a_hand_computed_curve() {
        let intervals = intervals(&STARTS, &STOPS, &FROM, &TO);
        let out = occupation(intervals, &[1.0; 5], &[2.0, 4.0], &[1.0, 0.0], 2, 1e-9).unwrap();
        for (got, want) in out
            .probabilities
            .iter()
            .zip([2.0 / 3.0, 1.0 / 3.0, 0.0, 1.0])
        {
            assert!(CLOSE.accepts(*got, want), "{:?}", out.probabilities);
        }
        assert_eq!(out.at_risk, vec![3.0, 2.0]);
    }

    /// The precomputed plan and the direct loops add the weights in the same
    /// order, so the tables agree to the bit.
    #[test]
    fn the_plan_and_the_direct_sums_agree_to_the_bit() {
        let weights = [0.1, 0.7, 0.3, 1.9, 0.2];
        let times = [2.0, 3.0, 4.0, 6.0];
        let intervals = intervals(&STARTS, &STOPS, &FROM, &TO);
        let plan = Plan::new(intervals, &times, 2).expect("ascending times");
        let direct = accumulate(&STARTS, &STOPS, &FROM, &TO, &weights, &times, 2, None);
        let planned = accumulate(
            &STARTS,
            &STOPS,
            &FROM,
            &TO,
            &weights,
            &times,
            2,
            Some(&plan),
        );
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&direct.0), bits(&planned.0));
        assert_eq!(bits(&direct.1), bits(&planned.1));
    }

    #[test]
    fn a_zero_length_interval_is_not_a_transition() {
        let intervals = intervals(&[0.0, 1.0], &[3.0, 1.0], &[0, 0], &[0, 1]);
        let out = occupation(intervals, &[1.0; 2], &[1.0], &[1.0, 0.0], 2, 1e-9).unwrap();
        assert_eq!(out.probabilities, vec![1.0, 0.0]);
    }

    #[test]
    fn the_bootstrap_is_reproducible_and_has_the_documented_shape() {
        let intervals = intervals(&STARTS, &STOPS, &FROM, &TO);
        let run = |horizons: &[f64]| {
            bootstrap_rows(
                intervals,
                &[1.0; 5],
                &[0, 1, 0, 2, 2],
                &[0, 2, 3],
                &[0, 0, 0],
                &[2.0, 4.0],
                horizons,
                0.0,
                &[Seed(1), Seed(2), Seed(3)],
                3,
                2,
                1e-9,
            )
            .unwrap()
        };
        let curves = run(&[]);
        assert_eq!(curves.len(), 3 * 2 * 2);
        let again = run(&[]);
        assert_eq!(
            curves.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            again.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        let times_in_state = run(&[6.0]);
        assert_eq!(times_in_state.len(), 3 * 2);
        for pair in times_in_state.chunks(2) {
            assert!(CLOSE.accepts(pair[0] + pair[1], 6.0), "{pair:?}");
        }
    }

    #[test]
    fn malformed_input_is_refused() {
        let intervals = intervals(&STARTS, &STOPS, &FROM, &TO);
        assert!(
            occupation(intervals, &[1.0; 5], &[2.0], &[1.0], 2, 1e-9).is_err(),
            "initial distribution of the wrong size"
        );
        let refused = |states: usize, codes: &[u32]| {
            bootstrap_rows(
                intervals,
                &[1.0; 5],
                codes,
                &[0],
                &[0],
                &[2.0],
                &[],
                0.0,
                &[Seed(1)],
                2,
                states,
                1e-9,
            )
            .is_err()
        };
        assert!(refused(0, &[0; 5]), "empty state space");
        assert!(refused(2, &[0, 0, 0, 0, 2]), "cluster code out of range");
        assert!(!refused(2, &[0, 0, 0, 0, 1]));
    }

    /// Two people from 18 in the first state and one from 20 in the second.
    /// The shares are those of survival 3.8.13, without and with its
    /// `start.time`.
    #[test]
    fn who_enters_late_is_not_in_the_distribution_at_the_start() {
        use crate::multistate::{MultistateOptions, Stays, bootstrap, estimate};
        let close = |got: &[f64], want: &[f64]| {
            let near = |(got, want): (&f64, &f64)| CLOSE.accepts(*got, *want);
            assert!(got.iter().zip(want).all(near), "{got:?} {want:?}");
        };
        let person = [0, 1, 2];
        let start = [18.0, 18.0, 20.0];
        let stop = [21.0, 23.0, 24.0];
        let stays = Stays {
            person: &person,
            start: &start,
            stop: &stop,
            from: &[0, 0, 1],
            to: &[1, 2, 2],
            weight: None,
            cluster: Some(&person),
        };
        let data = stays.data(2).unwrap();
        let curve = |start_time| {
            let options = MultistateOptions {
                start_time,
                ..MultistateOptions::default()
            };
            estimate(&data.as_data(), &[21.0, 23.0], &options).unwrap()
        };
        let at_first_event = curve(None);
        close(at_first_event.initial(), &[2.0 / 3.0, 1.0 / 3.0]);
        close(
            at_first_event.probabilities(),
            &[1.0 / 3.0, 2.0 / 3.0, 1.0 / 3.0, 2.0 / 3.0],
        );
        let at_18 = curve(Some(18.0));
        close(at_18.initial(), &[1.0, 0.0]);
        close(at_18.probabilities(), &[0.5, 0.5, 0.5, 0.5]);
        let options = MultistateOptions {
            start_time: Some(18.0),
            ..MultistateOptions::default()
        };
        let draws = epistat_core::Bootstrap {
            replicates: 20,
            seed: Seed(1),
        };
        let replicates = bootstrap(&data.as_data(), &[20.5], &[], 18.0, draws, &options).unwrap();
        assert!(
            replicates
                .values()
                .chunks(2)
                .all(|shares| shares == [1.0, 0.0])
        );
    }

    #[test]
    fn opening_intervals_without_weight_have_no_initial_distribution() {
        let intervals = intervals(&STARTS, &STOPS, &FROM, &TO);
        let run = |base: &[f64]| {
            bootstrap_rows(
                intervals,
                base,
                &[0, 0, 0, 0, 0],
                &[0, 2, 3],
                &[0, 0, 0],
                &[2.0],
                &[],
                0.0,
                &[Seed(1)],
                1,
                2,
                1e-9,
            )
        };
        assert!(run(&[1.0; 5]).is_ok());
        assert!(run(&[0.0; 5]).is_err());
    }
}
