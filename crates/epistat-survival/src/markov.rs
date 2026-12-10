//! The Titman-Putter landmark test of the Markov property for one transition of
//! a multi-state process.
//!
//! # Algorithm
//!
//! Let the origin of the transition be qualifying state 0, and let the other
//! qualifying states be the states a person may have occupied at a landmark. The
//! stays in the origin are the episodes at risk. Episode $i$ has an entry $a_i$,
//! an exit $b_i$ and an indicator $d_i$ that it ends in the target state. A
//! stay covers a landmark $s$ when $\text{start} < s \le \text{stop}$. The
//! hypothesis is that the intensity of the transition does not depend on the
//! state occupied at $s$. The statistic and its null distribution follow
//! Titman and Putter \[1\] and `mstate::MarkovTest` \[3\].
//!
//! The risk-set sums are over $a_i < t \le b_i$. Let $Y_i$ be the number of
//! episodes at risk at $b_i$. The Nelson-Aalen estimate of the cumulative
//! intensity of the transition is the right-continuous step function $L$ with
//! increments $d_i / Y_i$ summed at each distinct exit time. For a landmark
//! $s$ and a qualifying state $j$, let $I_{ij}(s)$ be 1 when the person of episode
//! $i$ occupied $j$ at $s$ and let $A_i(s) = \mathbf{1}(b_i > s)$. The martingale
//! residual and the trace are
//!
//! $$
//! \begin{aligned}
//! M_i(s) &= d_i A_i(s) - \bigl[ L(\max(s, b_i)) - L(\max(s, a_i)) \bigr] \cr
//! Z_j(s) &= \sum_i M_i(s)\thinspace I_{ij}(s)\thinspace A_i(s) .
//! \end{aligned}
//! $$
//!
//! The variance estimate is
//!
//! $$
//! V_j(s) = \sum_i \frac{d_i}{Y_i} A_i(s)
//! \bigl[ B2_i - 2 m_i B_i + m_i^2 Y_i \bigr]
//! $$
//!
//! with $B_i$ the sum of $I_{kj}(s)$ over the risk set at $b_i$, $B2_i$ the sum of
//! its squares, which is $B_i$ since an indicator equals its square, and
//! $m_i = B_i / Y_i$. The normalised trace is
//! $z_j(s) = Z_j(s) / \sqrt{V_j(s)}$,
//! undefined when $V_j(s)$ is not positive. The statistic of state $j$ is the
//! mean over the $K$ landmarks of $\lvert z_j(s) \rvert$, an undefined one counted as 0.
//!
//! The p-value comes from a wild bootstrap \[1\]. Each replicate draws one
//! standard normal multiplier $G_i$ per episode, shared by every landmark and
//! state, because the trace at two landmarks is two readings of one sample. The
//! replicate score is
//!
//! $$
//! \frac{\sum_i d_i (I_{ij} - m_i)\thinspace A_i\thinspace G_i}{\sqrt{V_j}} ,
//! $$
//!
//! and its statistic is the mean of the absolute values over the
//! landmarks. With $B$ replicates, the p-value is
//!
//! $$
//! \frac{1 + \text{number of replicates at or above the observed statistic}}{B + 1} .
//! $$
//!
//! # Input
//!
//! [`fn@test`] reads a [`SurvData`]. A row is a stay of the subject given by its
//! id. The state of the stay is its `istate`, as resolved by
//! [`survcheck`](crate::survcheck::check), and it occupies the qualifying
//! state at its position in the list `qualifying`. A stay in a state that is
//! not in the list occupies no qualifying state, so it is never at risk and
//! never counted as occupied. The stays of `qualifying[0]` are the ones at
//! risk, and the event of a stay is `status == target`. The data need an id
//! and a start column and the starting state of every row. The rows are
//! checked with `survcheck` and the policy for multi-state data, after the tie
//! rule of [`TimeFix`] (`survival::aeqSurv` by default), so overlaps, jumps
//! and teleports are errors and gaps are allowed.
//!
//! The test is unweighted. A weight is 0, which leaves the row out, or 1. The
//! result reports `n_rows`, all rows, and `n_used`, the rows of weight 1.
//!
//! Stays recorded one row per person and stay, which may hold stays of zero
//! length and returns in another state after a gap, become such data through
//! [`multistate::Stays::data`](crate::multistate::Stays::data), which joins the
//! instants and bridges the gaps with rows of weight 0.
//!
//! # Arithmetic
//!
//! The sums of traces, variances and scores are compensated. The cumulative
//! intensity groups the increments at each instant before it accumulates them,
//! walking the rows in input order, and then adds one group total per sorted
//! distinct time. Adding the increments one at a time in sorted order is a
//! different sequence of roundings, which moves the traces by hundreds of
//! units in the last place.
//!
//! The multipliers are standard normals by the Box-Muller transform \[2\] over
//! `epistat_rng::Stream` (`Stream::normal`: $\sqrt{-2 \log u_1}\cos(2 \pi u_2)$ for
//! two successive uniforms). The stream is exact, but $\log$ and $\cos$ come from the platform's
//! maths library and may differ in the last place between platforms. The
//! p-value is a Monte Carlo quantity, so a difference of that size is
//! immaterial. Replicates and slots run in parallel, each depending on its seed
//! or its slot only, so the result does not depend on the number of threads.
//!
//! # Agreement with mstate
//!
//! `mstate::MarkovTest` is the authors' implementation. For a test without
//! covariates and with the mean of the absolute normalised traces as the
//! statistic, the traces, variances, event counts and statistics agree with it
//! to the rounding error of the sums, and the p-values agree within their
//! Monte Carlo error (`tests/competing/r_markov.rs`). The Rust test has no counterpart to
//! the covariates of the intensity model (`formula`), the chi-squared trace
//! over the other qualifying states (`fn2`), other summary functions, the
//! optimal weights or the centred Poisson multipliers. R's p-value is the
//! share of replicates that exceed the observed statistic, $c / B$, and this
//! test's is $(c + 1) / (B + 1)$ with ties counted. R's normalised trace of a
//! slot of zero variance is the trace itself, a rounding residue, and here it
//! is 0. Where several stays of one person cover a landmark R takes the first
//! and this test the last, which makes no difference for stays that do not
//! overlap.
//!
//! # Edge cases
//!
//! With no replicates the p-values are `None`. A slot whose variance is not
//! positive has no normalised trace (`None` in [`MarkovTest`]); it counts as
//! 0 in the statistic and contributes 0 to every replicate.
//! That amounts to dropping the slot from the sum, while the mean is still
//! taken over every landmark. A qualifying state for which every slot is of
//! that kind has no test: [`fn@test`] gives it no statistic and no p-value,
//! where 0 and 1 would read as a test that found nothing.
//! The test needs at least one qualifying state and one landmark.
//!
//! # References
//!
//! 1. Titman AC, Putter H. General tests of the Markov property in multi-state
//!    models. Biostatistics 2022;23(2):380-96. doi:10.1093/biostatistics/kxaa030
//! 2. Box GEP, Muller ME. A note on the generation of random normal deviates.
//!    Ann Math Stat 1958;29(2):610-1. doi:10.1214/aoms/1177706645
//! 3. de Wreede LC, Fiocco M, Putter H. mstate: an R package for the analysis of
//!    competing risks and multi-state models. J Stat Softw 2011;38(7):1-30.
//!    doi:10.18637/jss.v038.i07

#![expect(
    clippy::cast_possible_truncation,
    reason = "the row count is checked to fit in u32 before the rows are read"
)]

use std::collections::HashMap;

use core::fmt;

use epistat_core::{Bootstrap, CodeOrder, Missing, NullDistribution, Seed, Table, Test};
use epistat_rng::{Stream, replicate_seed};
use epistat_stats::sum::{Compensated, compensated};
use rayon::prelude::*;

use crate::bind::{self, Kept, Roles};
use crate::check::refuse_non_finite;
use crate::error::{Error, Result};
use crate::step::Steps;
use crate::surv::{Surv, SurvData};
use crate::survcheck::Policy;
use crate::timefix::TimeFix;

pub(crate) mod engine;
#[allow(unused_imports)]
pub(crate) use engine::*;

/// For each query time, the sum of `values` over the risk set `entry < t <= exit`.
///
/// Two suffix sums rather than a scan per query: the naive form is quadratic and
/// this runs once per landmark per qualifying state. Since `entry < exit` always, `entry >= t`
/// implies `exit > t`, so the risk set is the episodes still open minus those
/// not yet begun.
#[cfg(test)]
fn risk_set_sums(values: &[f64], entry: &[f64], exit: &[f64], at: &[f64]) -> Vec<f64> {
    RiskIndex::new(entry, exit, at).sums(values)
}

/// The part of [`risk_set_sums`] that depends on the episodes and the query
/// times but not on `values`: the sort order of the entries and exits, and
/// where each query time falls among them. A test runs the sums for many
/// `values` over the same episodes, so this is built once.
struct RiskIndex {
    exit_order: Vec<u32>,
    entry_order: Vec<u32>,
    exit_position: Vec<u32>,
    entry_position: Vec<u32>,
}

impl RiskIndex {
    fn new(entry: &[f64], exit: &[f64], at: &[f64]) -> Self {
        let sorted = |keys: &[f64]| -> (Vec<u32>, Vec<f64>) {
            let mut order: Vec<u32> = (0..keys.len() as u32).collect();
            order.sort_by(|&a, &b| keys[a as usize].total_cmp(&keys[b as usize]));
            let sorted_keys: Vec<f64> = order.iter().map(|&i| keys[i as usize]).collect();
            (order, sorted_keys)
        };
        let lower_bound =
            |keys: &[f64], target: f64| -> u32 { keys.partition_point(|&key| key < target) as u32 };
        let (exit_order, exit_keys) = sorted(exit);
        let (entry_order, entry_keys) = sorted(entry);
        Self {
            exit_position: at
                .iter()
                .map(|&time| lower_bound(&exit_keys, time))
                .collect(),
            entry_position: at
                .iter()
                .map(|&time| lower_bound(&entry_keys, time))
                .collect(),
            exit_order,
            entry_order,
        }
    }

    fn sums(&self, values: &[f64]) -> Vec<f64> {
        let suffix = |order: &[u32]| -> Vec<f64> {
            let mut totals = vec![0.0f64; order.len() + 1];
            for position in (0..order.len()).rev() {
                totals[position] = totals[position + 1] + values[order[position] as usize];
            }
            totals
        };
        let exit_suffix = suffix(&self.exit_order);
        let entry_suffix = suffix(&self.entry_order);
        self.exit_position
            .iter()
            .zip(&self.entry_position)
            .map(|(&exit, &entry)| exit_suffix[exit as usize] - entry_suffix[entry as usize])
            .collect()
    }
}

/// The Nelson-Aalen cumulative intensity as a right-continuous step function,
/// 0 before the first time.
///
/// Increments at one instant are summed before the running total: two
/// transitions recorded at the same time are one jump, and evaluating between
/// them would return a value the estimator never takes. Group first, then
/// accumulate. The increments at each instant are summed walking the rows in
/// input order, and then one group total at a time is added in sorted time
/// order. Adding the increments one by one in sorted order is a different
/// sequence of roundings.
fn cumulative_intensity(times: &[f64], increments: &[f64]) -> Steps {
    let mut grouped: HashMap<u64, f64> = HashMap::new();
    for (&time, &increment) in times.iter().zip(increments.iter()) {
        *grouped.entry(time.to_bits()).or_insert(0.0) += increment;
    }
    let mut distinct: Vec<f64> = grouped.keys().map(|&bits| f64::from_bits(bits)).collect();
    distinct.sort_by(f64::total_cmp);

    let mut totals = Vec::with_capacity(distinct.len());
    let mut running = 0.0f64;
    for time in &distinct {
        running += grouped[&time.to_bits()];
        totals.push(running);
    }
    Steps {
        time: distinct,
        first: 0.0,
        value: totals,
    }
}

/// Standard normal multipliers from the stream, one `Stream::normal` each.
fn standard_normals(count: usize, seed: Seed) -> Vec<f64> {
    let mut stream = Stream::seeded(seed);
    (0..count).map(|_| stream.normal()).collect()
}

/// The code of a stay in no qualifying state, and of an individual whose stays
/// cover no landmark.
const NOT_QUALIFYING: u32 = u32::MAX;

/// The stays as five columns of the same length. The state is the index among
/// the qualifying states, and a value at or above their count is a state that
/// does not qualify.
///
/// The columns are built from the data, the time-fixed stops and the
/// qualifying states, so none of them is a slice of the caller's data. The
/// struct only keeps the five slices together as one argument.
#[derive(Debug, Clone, Copy)]
struct Rows<'a> {
    person: &'a [u32],
    start: &'a [f64],
    stop: &'a [f64],
    state: &'a [u32],
    event: &'a [f64],
}

/// One byte per (stay at risk, landmark, qualifying state): whether the stay's
/// individual occupied that state at that landmark.
///
/// A stay covers landmark `s` when `start < s <= stop`, the convention of
/// `mstate`. Every stay is scanned, not only those at risk, because the
/// indicator records where the individual was before entering the origin. When
/// several stays of one individual cover a landmark, the last in input order
/// counts.
fn occupancy(stays: &Rows<'_>, at_risk: &[usize], grid: &[f64], qualifying: usize) -> Vec<u8> {
    let n_people = stays
        .person
        .iter()
        .copied()
        .max()
        .map_or(0, |most| most as usize + 1);
    let mut occupied = vec![NOT_QUALIFYING; n_people];
    let mut indicators = vec![0u8; at_risk.len() * grid.len() * qualifying];
    for (landmark_index, &landmark) in grid.iter().enumerate() {
        occupied.fill(NOT_QUALIFYING);
        for row in 0..stays.person.len() {
            if stays.start[row] < landmark && stays.stop[row] >= landmark {
                occupied[stays.person[row] as usize] = stays.state[row];
            }
        }
        for (i, &row) in at_risk.iter().enumerate() {
            let state = occupied[stays.person[row] as usize] as usize;
            if state < qualifying {
                indicators[(i * grid.len() + landmark_index) * qualifying + state] = 1;
            }
        }
    }
    indicators
}

/// What the test computes. Per-landmark-and-state values are flattened
/// `landmark * qualifying + state`.
#[derive(Debug, Clone, PartialEq)]
struct Computed {
    /// The trace $Z_j(s)$, `grid * qualifying` values.
    trace: Vec<f64>,
    /// The variance estimate $V_j(s)$, `grid * qualifying` values.
    variance: Vec<f64>,
    /// The normalised trace $z_j(s)$, 0 where the variance is not positive.
    normalised: Vec<f64>,
    /// Stays at risk whose individual occupied the state at the landmark,
    /// `grid * qualifying` values.
    n_occupied: Vec<f64>,
    /// Transitions under test after each landmark, `grid` values.
    n_events_after: Vec<f64>,
    /// The statistic of each qualifying state, `qualifying` values.
    statistic: Vec<f64>,
    /// The wild-bootstrap p-value of each qualifying state, `qualifying` values,
    /// `None` without replicates.
    p_value: Vec<Option<f64>>,
}

/// The observed traces, their variance, the summary statistic and the p-value,
/// with one wild-bootstrap replicate per seed.
fn titman_putter(stays: &Rows<'_>, grid: &[f64], qualifying: usize, seeds: &[Seed]) -> Computed {
    let at_risk: Vec<usize> = (0..stays.state.len())
        .filter(|&row| stays.state[row] == 0)
        .collect();
    let indicators = occupancy(stays, &at_risk, grid, qualifying);
    let t0: Vec<f64> = at_risk.iter().map(|&row| stays.start[row]).collect();
    let t1: Vec<f64> = at_risk.iter().map(|&row| stays.stop[row]).collect();
    let d: Vec<f64> = at_risk.iter().map(|&row| stays.event[row]).collect();
    let n = t0.len();
    let n_bootstrap = seeds.len();

    let ones = vec![1.0f64; n];
    let risk_index = RiskIndex::new(&t0, &t1, &t1);
    let at_risk_n = risk_index.sums(&ones);
    let increment: Vec<f64> = d
        .iter()
        .zip(at_risk_n.iter())
        .map(|(&event, &size)| if size > 0.0 { event / size } else { 0.0 })
        .collect();
    let cumulative = cumulative_intensity(&t1, &increment);

    let slots = grid.len() * qualifying;

    // Per landmark: who is still under observation after it, the events among
    // them, and the martingale residual. All of it is read-only below.
    let landmarks: Vec<(Vec<f64>, f64, Vec<f64>)> = grid
        .par_iter()
        .map(|&landmark| {
            let after: Vec<f64> = t1.iter().map(|&stop| f64::from(stop > landmark)).collect();
            let events_after: f64 = (0..n).map(|i| d[i] * after[i]).sum();
            let residual: Vec<f64> = (0..n)
                .map(|i| {
                    d[i] * after[i]
                        - (cumulative.at(landmark.max(t1[i])) - cumulative.at(landmark.max(t0[i])))
                })
                .collect();
            (after, events_after, residual)
        })
        .collect();
    let n_events_after: Vec<f64> = landmarks.iter().map(|(_, events, _)| *events).collect();

    // One (landmark, state) slot is independent of every other.
    let one_slot = |slot: usize| -> Slot {
        let (landmark_index, state) = (slot / qualifying, slot % qualifying);
        let (after, _, residual) = &landmarks[landmark_index];
        let indicator: Vec<f64> = (0..n)
            .map(|i| f64::from(indicators[(i * grid.len() + landmark_index) * qualifying + state]))
            .collect();

        let trace = compensated((0..n).map(|i| residual[i] * indicator[i] * after[i]));

        let bar = risk_index.sums(&indicator);
        let mean: Vec<f64> = bar
            .iter()
            .zip(at_risk_n.iter())
            .map(|(&total, &size)| if size > 0.0 { total / size } else { 0.0 })
            .collect();
        // An indicator is 0 or 1, so it equals its square and the risk-set sum
        // of the squares is `bar` bit for bit.
        let squared = &bar;

        let variance = compensated((0..n).map(|i| {
            increment[i]
                * after[i]
                * (squared[i] - 2.0 * mean[i] * bar[i] + mean[i] * mean[i] * at_risk_n[i])
        }));
        let occupied: f64 = indicator.iter().sum();
        let centred = (0..n)
            .filter_map(|i| {
                let value = d[i] * (indicator[i] - mean[i]) * after[i];
                (value != 0.0).then_some((i as u32, value))
            })
            .collect();
        Slot {
            trace,
            variance,
            occupied,
            centred,
        }
    };
    let per_slot: Vec<Slot> = (0..slots).into_par_iter().map(one_slot).collect();
    let traces: Vec<f64> = per_slot.iter().map(|slot| slot.trace).collect();
    let variances: Vec<f64> = per_slot.iter().map(|slot| slot.variance).collect();
    let n_occupied: Vec<f64> = per_slot.iter().map(|slot| slot.occupied).collect();
    let centred: Vec<&[(u32, f64)]> = per_slot.iter().map(|slot| &slot.centred[..]).collect();

    let normalised: Vec<f64> = (0..grid.len() * qualifying)
        .map(|slot| {
            if variances[slot] > 0.0 {
                traces[slot] / variances[slot].sqrt()
            } else {
                0.0
            }
        })
        .collect();
    let statistic: Vec<f64> = (0..qualifying)
        .map(|state| {
            let total = compensated(
                (0..grid.len()).map(|landmark| normalised[landmark * qualifying + state].abs()),
            );
            total / grid.len() as f64
        })
        .collect();

    // The replicates. One multiplier per episode, reused across the whole grid
    // and every qualifying state: the trace at two landmarks is two readings of
    // one sample, and drawing independently per landmark would break the
    // correlation the summary averages over.
    #[expect(
        clippy::disallowed_methods,
        reason = "integer counts added slot by slot are the same in any order"
    )]
    let exceeded: Vec<usize> = seeds
        .par_iter()
        .map(|&seed| {
            let scores = replicate_scores(&centred, &variances, &standard_normals(n, seed));
            (0..qualifying)
                .map(|state| {
                    let total: f64 = (0..grid.len())
                        .map(|landmark| scores[landmark * qualifying + state])
                        .sum();
                    usize::from(total / grid.len() as f64 >= statistic[state])
                })
                .collect::<Vec<usize>>()
        })
        .reduce(
            || vec![0usize; qualifying],
            |mut left, right| {
                for (slot, value) in left.iter_mut().zip(right) {
                    *slot += value;
                }
                left
            },
        );
    let p_value = exceeded
        .iter()
        .map(|&count| (n_bootstrap > 0).then(|| (count + 1) as f64 / (n_bootstrap + 1) as f64))
        .collect();

    Computed {
        trace: traces,
        variance: variances,
        normalised,
        n_occupied,
        n_events_after,
        statistic,
        p_value,
    }
}

/// What one (landmark, state) slot gives: its trace, its variance, the stays
/// at risk that occupied the state, and the centred event indicators
/// $d_i (I_{ij} - m_i) A_i$ that are not zero, with the position of
/// their stay.
struct Slot {
    trace: f64,
    variance: f64,
    occupied: f64,
    centred: Vec<(u32, f64)>,
}

/// The absolute normalised score of every slot in one replicate:
/// $\lvert \sum_i c_i G_i \rvert / \sqrt{V}$ with $c_i$ the centred values and $G_i$ the multipliers,
/// the sum compensated in stay order,
/// and 0 for a slot whose variance is not positive.
///
/// Only the nonzero centred values are listed, as most stays have no event
/// after the landmark. A zero term would not change the sum: it leaves the
/// running total as it is, and at most turns a compensation of -0 into +0,
/// which [`Compensated::value`] treats as no compensation. So the sum over the
/// listed terms has the bits of the sum over every stay.
fn replicate_scores(centred: &[&[(u32, f64)]], variances: &[f64], multipliers: &[f64]) -> Vec<f64> {
    centred
        .iter()
        .zip(variances)
        .map(|(terms, &variance)| {
            if variance <= 0.0 {
                return 0.0;
            }
            let mut score = Compensated::new();
            for &(i, value) in *terms {
                score.add(value * multipliers[i as usize]);
            }
            (score.value() / variance.sqrt()).abs()
        })
        .collect()
}

/// The test on the stays as columns. `qualifying` is the number of qualifying
/// states, and a stay in a state at or above it qualifies for none.
fn run(stays: &Rows<'_>, grid: &[f64], qualifying: usize, seeds: &[Seed]) -> Result<Computed> {
    if qualifying == 0 || grid.is_empty() {
        return Err(Error::options(
            "the test needs at least one qualifying state and one landmark",
        ));
    }
    Ok(titman_putter(stays, grid, qualifying, seeds))
}

/// State codes from 1, as [`Markov::qualifying`] takes them: an array or
/// a vector of plain integer literals, `[1, 2]`, a slice, or one code.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(transparent))]
pub struct StateCodes(Vec<u32>);

impl StateCodes {
    /// The codes, in the order given.
    #[must_use]
    pub fn as_slice(&self) -> &[u32] {
        &self.0
    }
}

impl<const N: usize> From<[u32; N]> for StateCodes {
    fn from(codes: [u32; N]) -> Self {
        Self(codes.to_vec())
    }
}

impl From<Vec<u32>> for StateCodes {
    fn from(codes: Vec<u32>) -> Self {
        Self(codes)
    }
}

impl From<&[u32]> for StateCodes {
    fn from(codes: &[u32]) -> Self {
        Self(codes.to_vec())
    }
}

impl From<u32> for StateCodes {
    fn from(code: u32) -> Self {
        Self(vec![code])
    }
}

epistat_core::spec! {
    /// The Titman-Putter landmark test of the Markov property for one
    /// transition of a multi-state process: the outcome, the subject and
    /// the starting state by column name, the qualifying states, the state
    /// the transition ends in, the landmarks and the wild bootstrap.
    ///
    /// The outcome's status is the state reached at the end of each row, 0
    /// for none, and [`istate`](Self::istate) the state each subject starts
    /// in, as codes from 1. [`test`](Self::test) gives a [`MarkovTest`]. See
    /// the [module documentation](self) for the statistic and the input.
    ///
    /// ```
    /// use epistat_core::{Bootstrap, Seed, Table};
    /// use epistat_survival::Surv;
    /// use epistat_survival::markov::Markov;
    ///
    /// let data = Table::builder()
    ///     .col("id", [1, 1, 2, 3, 3, 4])
    ///     .col("start", [0.0, 2.0, 0.0, 0.0, 1.0, 0.0])
    ///     .col("stop", [2.0, 5.0, 4.0, 1.0, 6.0, 3.0])
    ///     .col("state", [2, 3, 3, 2, 0, 0])
    ///     .col("from", [1, 2, 1, 1, 2, 1])
    ///     .build()?;
    /// let surv = Surv::right("stop", "state").entry("start");
    /// let test = Markov::new(surv, "id", [1, 2], 3, [1.5, 2.5])
    ///     .istate("from")
    ///     .bootstrap(Bootstrap::new(99, Seed::from(1)))
    ///     .test(&data)?;
    /// assert_eq!(test.statistic().len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Markov {
        required {
            /// The outcome: the exit time, the entry time and the state
            /// reached, 0 for none.
            surv / get_surv: Surv, r _;
            /// The column of the subject.
            id / get_id: String as into, r _;
            /// The states a subject may occupy at a landmark, as codes, the
            /// origin of the transition first.
            qualifying / get_qualifying: StateCodes as into, r _;
            /// The state the transition under test ends in.
            destination / get_destination: u32, r _;
            /// The landmark times.
            landmarks / get_landmarks: Vec<f64> as list, r _;
        }
        optional {
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the subjects are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the state each subject starts in.
            istate / get_istate: String as into, r "istate";
            /// The wild-bootstrap replicates of the p-values and their root
            /// seed; without it the test has no p-value.
            bootstrap / get_bootstrap: Bootstrap, r _;
        }
    }
}

impl Markov {
    /// The test on the follow-up in `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, an outcome without an entry column, and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn test(&self, data: &Table<'_>) -> Result<MarkovTest> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            id: Some(self.get_id()),
            istate: self.get_istate().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let bound = bind::bind(&roles, kept.table(data), None)?;
        self.fit_data(&bound.data()?)
    }

    /// The test on bound data with an id and a start column, the engine of
    /// [`test`](Self::test). The specification's columns are not read.
    ///
    /// # Errors
    ///
    /// As [`engine::markov::test`](fn@crate::engine::markov::test): the
    /// follow-up inconsistent for multi-state data, a row without a
    /// starting state, a weight other than 0 or 1, the states or landmarks
    /// empty, repeated or out of range.
    pub fn fit_data(&self, data: &SurvData<'_>) -> Result<MarkovTest> {
        test(
            data,
            self.get_qualifying().as_slice(),
            *self.get_destination(),
            self.get_landmarks(),
            self.get_bootstrap()
                .copied()
                .unwrap_or_else(|| Bootstrap::new(0, Seed::from(0))),
            &MarkovOptions {
                timefix: *self.get_timefix(),
            },
        )
    }
}

impl MarkovTest {
    /// The test of each qualifying state: the statistic, the mean absolute
    /// normalised trace, and its wild-bootstrap p-value, read from the
    /// resampled null distribution of the statistic.
    #[must_use]
    pub fn tests(&self) -> Vec<Test> {
        self.statistic
            .iter()
            .zip(&self.p_value)
            .map(|(&statistic, &p)| Test::new(statistic, None, p, NullDistribution::Exact))
            .collect()
    }

    /// One row per landmark and qualifying state: `landmark`, its position,
    /// `state`, the code, `trace`, `variance`, `normalised_trace` and
    /// `n_occupied`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let width = self.qualifying.len().max(1);
        let n = self.trace.len();
        Table::builder()
            .col(
                "landmark",
                (0..n).map(|k| (k / width) as u64).collect::<Vec<u64>>(),
            )
            .col(
                "state",
                (0..n)
                    .map(|k| self.qualifying[k % width])
                    .collect::<Vec<u32>>(),
            )
            .col("trace", self.trace.clone())
            .col("variance", self.variance.clone())
            .col(
                "normalised_trace",
                epistat_core::Col::from_options(&self.normalised_trace),
            )
            .col("n_occupied", self.n_occupied.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for MarkovTest {
    /// The test of each qualifying state.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Titman-Putter test of the Markov property, n = {} ({} used)",
            self.n_rows, self.n_used
        )?;
        for (state, test) in self.qualifying.iter().zip(self.tests()) {
            write!(f, "\nstate {state}: {test}")?;
        }
        Ok(())
    }
}

/// The result of [`fn@test`]. Per-landmark-and-state values are flattened
/// `landmark * qualifying + state`, where state `j` is the status code
/// `qualifying[j]`.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct MarkovTest {
    pub(crate) trace: Vec<f64>,
    pub(crate) variance: Vec<f64>,
    pub(crate) normalised_trace: Vec<Option<f64>>,
    pub(crate) n_occupied: Vec<f64>,
    pub(crate) n_events_after: Vec<f64>,
    pub(crate) statistic: Vec<Option<f64>>,
    pub(crate) p_value: Vec<Option<f64>>,
    pub(crate) qualifying: Vec<u32>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl MarkovTest {
    /// The trace $Z_j(s)$, `grid * qualifying` values.
    #[must_use]
    pub fn trace(&self) -> &[f64] {
        &self.trace
    }

    /// The variance estimate $V_j(s)$, `grid * qualifying` values.
    #[must_use]
    pub fn variance(&self) -> &[f64] {
        &self.variance
    }

    /// The normalised trace $Z_j(s) / \sqrt{V_j(s)}$, `grid * qualifying`
    /// values; `None` where the variance is not positive, a slot the
    /// statistic counts as 0.
    #[must_use]
    pub fn normalised_trace(&self) -> &[Option<f64>] {
        &self.normalised_trace
    }

    /// Stays at risk whose individual occupied the state at the landmark,
    /// `grid * qualifying` values.
    #[must_use]
    pub fn n_occupied(&self) -> &[f64] {
        &self.n_occupied
    }

    /// Transitions under test after each landmark, `grid` values.
    #[must_use]
    pub fn n_events_after(&self) -> &[f64] {
        &self.n_events_after
    }

    /// The statistic of each qualifying state, `qualifying` values. `None` for
    /// a state whose variance is not positive at any landmark: no trace of it
    /// can be normalised, so it has no test.
    #[must_use]
    pub fn statistic(&self) -> &[Option<f64>] {
        &self.statistic
    }

    /// The wild-bootstrap p-value of each qualifying state, `qualifying` values.
    /// `None` without replicates, and for a state without a statistic.
    #[must_use]
    pub fn p_value(&self) -> &[Option<f64>] {
        &self.p_value
    }

    /// The qualifying states as the caller gave them, which label the columns
    /// of the values above. The first is the origin of the transition.
    #[must_use]
    pub fn qualifying(&self) -> &[u32] {
        &self.qualifying
    }

    /// The number of rows of the data, including rows of weight 0.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows used, which are the rows of weight 1.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

#[cfg(test)]
mod tests {
    use super::{Rows, replicate_scores, risk_set_sums, run, titman_putter};
    use epistat_core::Seed;
    use epistat_rng::Stream;
    use epistat_stats::sum::compensated;

    /// The replicate scores summed over every stay, zero terms included.
    fn dense_replicate_scores(centred: &[f64], variances: &[f64], multipliers: &[f64]) -> Vec<f64> {
        let n = multipliers.len();
        variances
            .iter()
            .enumerate()
            .map(|(slot, &variance)| {
                if variance <= 0.0 {
                    return 0.0;
                }
                let base = slot * n;
                let score = compensated((0..n).map(|i| centred[base + i] * multipliers[i]));
                (score / variance.sqrt()).abs()
            })
            .collect()
    }

    /// Summing only the nonzero centred values gives the bits of the sum over
    /// every stay, with zeros of both signs among the terms, values of mixed
    /// magnitude that leave a compensation, and a slot without variance.
    #[test]
    fn the_scores_over_the_nonzero_terms_have_the_bits_of_the_full_sums() {
        let mut stream = Stream::seeded(Seed(11));
        for n in [1usize, 7, 64, 1001] {
            let slots = 6;
            let centred: Vec<f64> = (0..slots * n)
                .map(|_| {
                    let u = stream.uniform();
                    if u < 0.5 {
                        0.0
                    } else if u < 0.7 {
                        -0.0
                    } else if u < 0.8 {
                        1e12 * (stream.uniform() - 0.5)
                    } else {
                        stream.uniform() - 0.3
                    }
                })
                .collect();
            let variances = [1.0, 0.0, 2.5, 1e-3, 7.0, 0.5];
            let lists: Vec<Vec<(u32, f64)>> = centred
                .chunks_exact(n)
                .map(|row| {
                    row.iter()
                        .enumerate()
                        .filter(|&(_, &value)| value != 0.0)
                        .map(|(i, &value)| (i as u32, value))
                        .collect()
                })
                .collect();
            let lists: Vec<&[(u32, f64)]> = lists.iter().map(Vec::as_slice).collect();
            for seed in 0..20 {
                let mut normals = Stream::seeded(Seed(seed));
                let multipliers: Vec<f64> = (0..n).map(|_| normals.normal()).collect();
                let sparse = replicate_scores(&lists, &variances, &multipliers);
                let dense = dense_replicate_scores(&centred, &variances, &multipliers);
                assert_eq!(
                    sparse.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    dense.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "n {n}, seed {seed}"
                );
            }
        }
    }

    /// A three-state fixture with `a` as state 0, `b` as 1 and everything else
    /// as 2. Rows are
    /// `(person, start, stop, state, ends in b)`.
    const FIXTURE: [(u32, f64, f64, u32, f64); 21] = [
        (1, 0.0, 2.0, 0, 1.0),
        (1, 2.0, 5.5, 1, 0.0),
        (1, 5.5, 9.0, 0, 0.0),
        (2, 0.0, 3.5, 0, 1.0),
        (2, 3.5, 8.0, 1, 0.0),
        (3, 0.0, 4.0, 0, 1.0),
        (3, 4.0, 7.5, 1, 0.0),
        (4, 0.0, 6.0, 0, 0.0),
        (5, 0.0, 1.5, 0, 1.0),
        (5, 1.5, 3.0, 1, 0.0),
        (5, 3.0, 6.5, 0, 1.0),
        (5, 6.5, 10.0, 1, 0.0),
        (6, 0.0, 8.5, 0, 0.0),
        (7, 0.0, 2.5, 0, 1.0),
        (7, 2.5, 9.5, 1, 0.0),
        (8, 0.0, 5.0, 0, 0.0),
        (9, 0.0, 1.0, 0, 1.0),
        (9, 1.0, 4.5, 1, 0.0),
        (9, 4.5, 10.0, 0, 0.0),
        (10, 0.0, 7.0, 0, 1.0),
        (10, 7.0, 9.0, 1, 0.0),
    ];

    /// `mstate::MarkovTest(..., transition = 1, grid = c(1, 2, 3), dist =
    /// "normal")`, R 4.6.1, mstate 0.3.3: `zbar`, `est_cov[, 1, 1]`,
    /// `orig_stat` and `nobs_grid`.
    #[test]
    fn matches_mstate() {
        let column = |f: fn(&(u32, f64, f64, u32, f64)) -> f64| -> Vec<f64> {
            FIXTURE.iter().map(f).collect()
        };
        let person: Vec<u32> = FIXTURE.iter().map(|row| row.0).collect();
        let state: Vec<u32> = FIXTURE.iter().map(|row| row.3).collect();
        let (start, stop, event) = (column(|r| r.1), column(|r| r.2), column(|r| r.4));
        let stays = Rows {
            person: &person,
            start: &start,
            stop: &stop,
            state: &state,
            event: &event,
        };
        let out = titman_putter(&stays, &[1.0, 2.0, 3.0], 2, &[]);

        let zbar = [
            [-1.110_223_024_625_16e-16, 0.0],
            [-4.876_869_381_030_53e-2, 4.876_869_381_030_54e-2],
            [4.724_561_616_186_37e-1, -4.724_561_616_186_37e-1],
        ];
        let variance = [0.0, 0.688_837_868_480_726, 0.751_337_868_480_726];
        for (landmark, (expected, &expected_variance)) in zbar.iter().zip(&variance).enumerate() {
            for (state, &z) in expected.iter().enumerate() {
                let slot = landmark * 2 + state;
                let v = out.variance[slot];
                assert!((out.normalised[slot] - z).abs() < 1e-12);
                assert!((v - expected_variance).abs() < 1e-12);
            }
        }
        for statistic in &out.statistic {
            assert!((statistic - 0.173_741_618_476_314).abs() < 1e-12);
        }
        assert_eq!(out.n_events_after, vec![7.0, 5.0, 4.0]);
        assert!(out.p_value.iter().all(Option::is_none));
    }

    /// The indicator reads the stay covering the landmark, over every stay of
    /// the individual, including stays that are not at risk.
    #[test]
    fn occupancy_reads_the_stay_covering_the_landmark() {
        // Person 0 is in state 1 on (0, 2] and in the origin on (2, 5].
        let stays = Rows {
            person: &[0, 0],
            start: &[0.0, 2.0],
            stop: &[2.0, 5.0],
            state: &[1, 0],
            event: &[0.0, 1.0],
        };
        let indicators = super::occupancy(&stays, &[1], &[2.0, 3.0], 2);
        // At 2 the first stay covers it (start < 2 <= stop); at 3 the second.
        assert_eq!(indicators, vec![0, 1, 1, 0]);
    }

    /// The risk set at `t` is the stays with `entry < t <= exit`. The stays
    /// carry 1, 2, 4 and 8 on (0, 2], (1, 3], (2, 4] and (0, 2], so the last
    /// ties the first on both keys.
    #[test]
    fn risk_set_sums_count_entry_exclusive_and_exit_inclusive() {
        let values = [1.0, 2.0, 4.0, 8.0];
        let entry = [0.0, 1.0, 2.0, 0.0];
        let exit = [2.0, 3.0, 4.0, 2.0];
        let at = [0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 5.0];
        let sums = risk_set_sums(&values, &entry, &exit, &at);
        assert_eq!(sums, vec![0.0, 9.0, 9.0, 11.0, 6.0, 6.0, 4.0, 0.0]);
    }

    #[test]
    fn the_bootstrap_p_value_is_reproducible_and_in_range() {
        let person: Vec<u32> = FIXTURE.iter().map(|row| row.0).collect();
        let state: Vec<u32> = FIXTURE.iter().map(|row| row.3).collect();
        let start: Vec<f64> = FIXTURE.iter().map(|row| row.1).collect();
        let stop: Vec<f64> = FIXTURE.iter().map(|row| row.2).collect();
        let event: Vec<f64> = FIXTURE.iter().map(|row| row.4).collect();
        let stays = Rows {
            person: &person,
            start: &start,
            stop: &stop,
            state: &state,
            event: &event,
        };
        let seeds: Vec<Seed> = (0..50).map(Seed).collect();
        let first = run(&stays, &[1.0, 2.0, 3.0], 2, &seeds).unwrap();
        let second = run(&stays, &[1.0, 2.0, 3.0], 2, &seeds).unwrap();
        assert_eq!(
            first
                .p_value
                .iter()
                .map(|p| p.unwrap().to_bits())
                .collect::<Vec<_>>(),
            second
                .p_value
                .iter()
                .map(|p| p.unwrap().to_bits())
                .collect::<Vec<_>>()
        );
        assert!(
            first
                .p_value
                .iter()
                .all(|&p| (1.0 / 51.0..=1.0).contains(&p.unwrap()))
        );
    }

    #[test]
    fn a_test_without_states_or_landmarks_is_refused() {
        let stays = Rows {
            person: &[0],
            start: &[0.0],
            stop: &[1.0],
            state: &[0],
            event: &[1.0],
        };
        assert!(run(&stays, &[1.0], 0, &[]).is_err());
        assert!(run(&stays, &[], 1, &[]).is_err());
    }
}
