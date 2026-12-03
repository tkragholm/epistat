//! The Aalen-Johansen risk difference between two arms under the
//! fractional random weight cluster bootstrap, with the design weights held
//! fixed and with stratum weights recomputed in every replicate.

use std::borrow::Cow;

use epistat_core::Bootstrap;
use epistat_rng::{dirichlet_weights, replicate_seed};
use epistat_stats::sum::decimal::FixedPoint;
use rayon::prelude::*;

use super::advance_step;
use crate::check::check_lengths;
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::timefix::TimeFix;

const CENSORED: i32 = 0;

/// What [`stratum_weight_bootstrap`] does besides the data and the
/// replicates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StratumWeightOptions {
    /// The decimals each term of the stratum sums `N_E(s)` and `N_C(s)` is
    /// rounded to before the terms are added exactly, at most 22.
    pub places: u32,
    /// How near-equal times are treated. The default is `survival`'s rule,
    /// see [`TimeFix`].
    pub timefix: TimeFix,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

impl StratumWeightOptions {
    /// Options with `places` decimals and `survival`'s tie rule. The places
    /// have no default: they decide the rounding of the stratum sums, so the
    /// caller states them.
    #[must_use]
    pub fn new(places: u32) -> Self {
        Self {
            places,
            timefix: TimeFix::default(),
            _extensible: epistat_core::Extensible::NEW,
        }
    }
}

/// The risk differences of every replicate and age, from
/// [`stratum_weight_bootstrap`].
///
/// Replicate `r` holds `ages.len()` entries from `r * ages.len()`, in the
/// order of the ages given. Every entry is `None` when no row has the cause
/// as its status, since the cumulative incidence of a cause that does not
/// occur is undefined.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct StratumWeightDraws {
    /// With the baseline weights times the cluster draw.
    pub fixed: Vec<Option<f64>>,
    /// With the stratum weights recomputed from the draw.
    pub recomputed: Vec<Option<f64>>,
}

/// One arm: its rows in time order, grouped into distinct times.
struct Arm {
    /// Row numbers ordered by time, rows of one time in input order.
    order: Vec<u32>,
    /// The range of `order` of each distinct time.
    blocks: Vec<(u32, u32)>,
    /// The distinct times, ascending.
    times: Vec<f64>,
}

impl Arm {
    #[expect(clippy::float_cmp, reason = "rows share a time or they do not")]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the row count is checked to fit in u32"
    )]
    fn build(rows: Vec<u32>, time: &[f64]) -> Self {
        let mut order = rows;
        order.sort_by(|&a, &b| time[a as usize].total_cmp(&time[b as usize]));
        let mut blocks = Vec::new();
        let mut times = Vec::new();
        let mut start = 0usize;
        while start < order.len() {
            let t = time[order[start] as usize];
            let mut end = start + 1;
            while end < order.len() && time[order[end] as usize] == t {
                end += 1;
            }
            blocks.push((start as u32, end as u32));
            times.push(t);
            start = end;
        }
        Self {
            order,
            blocks,
            times,
        }
    }
}

/// Working vectors of one replicate.
#[derive(Default)]
struct Scratch {
    draw: Vec<f64>,
    fixed: Vec<f64>,
    recomputed: Vec<f64>,
    leaving: Vec<f64>,
    causes: Vec<f64>,
    at_risk: Vec<f64>,
    cif: Vec<f64>,
}

/// The columns of the rows, one value per row.
struct Rows<'a> {
    status: &'a [i32],
    exposed: &'a [bool],
    baseline: &'a [f64],
    stratum: &'a [u32],
    cluster: &'a [u32],
    n_strata: usize,
    n_clusters: usize,
}

/// What is the same in every replicate.
struct Design<'a> {
    rows: Rows<'a>,
    exposed: Arm,
    comparator: Arm,
    /// For each row, its position among the observed causes, or `usize::MAX`
    /// for censoring.
    cause_of: Vec<usize>,
    n_causes: usize,
    /// The position of the cause read among the observed causes.
    target: usize,
    ages: &'a [f64],
    fixed_point: FixedPoint,
}

impl Design<'_> {
    /// The cumulative incidence of the target cause at each age in one arm,
    /// under row weights `weight`.
    fn incidence(&self, arm: &Arm, weight: &[f64], scratch: &mut Scratch, out: &mut [f64]) {
        let k = self.n_causes;
        let n = arm.blocks.len();
        for buffer in [&mut scratch.leaving, &mut scratch.at_risk, &mut scratch.cif] {
            buffer.clear();
            buffer.resize(n, 0.0);
        }
        scratch.causes.clear();
        scratch.causes.resize(n * k, 0.0);

        for (b, &(lo, hi)) in arm.blocks.iter().enumerate() {
            for &row in &arm.order[lo as usize..hi as usize] {
                let i = row as usize;
                scratch.leaving[b] += weight[i];
                if self.cause_of[i] != usize::MAX {
                    scratch.causes[b * k + self.cause_of[i]] += weight[i];
                }
            }
        }
        let mut running = 0.0f64;
        for b in (0..n).rev() {
            running += scratch.leaving[b];
            scratch.at_risk[b] = running;
        }
        let mut survival = 1.0f64;
        let mut cif = 0.0f64;
        for b in 0..n {
            let d = &scratch.causes[b * k..(b + 1) * k];
            let d_any = d.iter().fold(0.0, |total, &d| total + d);
            advance_step(
                &mut survival,
                scratch.at_risk[b],
                d_any,
                &d[self.target..=self.target],
                std::slice::from_mut(&mut cif),
            );
            scratch.cif[b] = cif;
        }
        for (slot, &age) in out.iter_mut().zip(self.ages) {
            let steps = arm.times.partition_point(|&t| t <= age);
            *slot = if steps == 0 {
                0.0
            } else {
                scratch.cif[steps - 1]
            };
        }
    }

    /// The exposed minus the comparator incidence at each age under `weight`.
    fn differences(&self, weight: &[f64], scratch: &mut Scratch) -> Vec<f64> {
        let mut exposed = vec![0.0; self.ages.len()];
        let mut comparator = vec![0.0; self.ages.len()];
        self.incidence(&self.exposed, weight, scratch, &mut exposed);
        self.incidence(&self.comparator, weight, scratch, &mut comparator);
        exposed
            .iter()
            .zip(&comparator)
            .map(|(a, b)| a - b)
            .collect()
    }

    /// Both differences for the replicate seeded with `seed`.
    fn replicate(&self, seed: u64, scratch: &mut Scratch) -> Result<(Vec<f64>, Vec<f64>)> {
        let p = &self.rows;
        let n = p.status.len();
        dirichlet_weights(p.n_clusters, seed, &mut scratch.draw);

        // The cluster-weighted counts of each stratum and arm, in fixed point.
        let mut totals = vec![0i128; p.n_strata * 2];
        for i in 0..n {
            let u = scratch.draw[p.cluster[i] as usize];
            self.fixed_point.add(
                &mut totals[p.stratum[i] as usize * 2 + usize::from(p.exposed[i])],
                u,
            )?;
        }
        let mut counts = Vec::with_capacity(totals.len());
        for &total in &totals {
            counts.push(self.fixed_point.value(total)?);
        }

        scratch.fixed.clear();
        scratch.recomputed.clear();
        for i in 0..n {
            let u = scratch.draw[p.cluster[i] as usize];
            scratch.fixed.push(u * p.baseline[i]);
            let s = p.stratum[i] as usize;
            let (comparators, exposed) = (counts[s * 2], counts[s * 2 + 1]);
            scratch.recomputed.push(if p.exposed[i] {
                u
            } else if comparators > 0.0 {
                u * exposed / comparators
            } else {
                0.0
            });
        }
        let fixed = std::mem::take(&mut scratch.fixed);
        let recomputed = std::mem::take(&mut scratch.recomputed);
        let out = (
            self.differences(&fixed, scratch),
            self.differences(&recomputed, scratch),
        );
        scratch.fixed = fixed;
        scratch.recomputed = recomputed;
        Ok(out)
    }
}

/// Bootstrap the risk difference of `cause` between the arms with the
/// design weights fixed and with the stratum weights recomputed in each
/// replicate.
///
/// The clusters are the cluster column of `data`, which is required, as
/// recoded by [`SurvData`]: `G` is the number of distinct clusters. The
/// baseline weight of a row is the weight of `data`, 1 without one. The arm
/// of each row is `exposed`, `true` for the exposed arm, and its stratum is
/// `stratum`, any codes. Replicate `r` draws the cluster weights from
/// `replicate_seed(bootstrap.seed, r)`. The event is status `cause` and every
/// other nonzero status is a competing event. `ages` may come in any order.
///
/// # Algorithm
///
/// A row is a person with a cluster `f`, such as a family, a stratum `s`, an
/// arm and a baseline weight `b_i`. Replicate `r` draws a weight `u_f` for
/// every cluster with `epistat_rng::dirichlet_weights(G, seed_r)`, `G`
/// independent `Exp(1)` variates scaled to sum to `G` \[1\], and estimates the
/// cumulative incidence of one cause in each arm twice:
///
/// - with the weights fixed: row `i` weighs `u_f b_i`;
/// - with the weights recomputed: let `N_E(s)` and `N_C(s)` be the sums of
///   `u_f` over the exposed and over the comparator rows of stratum `s`.
///   An exposed row weighs `u_f` and a comparator row `u_f N_E(s) / N_C(s)`,
///   or 0 when `N_C(s)` is 0. These are the stratification weights of the
///   effect in the exposed \[2\], formed again from each replicate's draw, so
///   that the interval reflects that the weights are estimated \[3\].
///
/// The risk difference at an age is the exposed arm's cumulative incidence
/// minus the comparator arm's.
///
/// `N_E(s)` and `N_C(s)` are exact sums: each term is rounded to `places`
/// decimals and the terms are added in fixed point, with
/// `epistat_stats::sum::decimal::FixedPoint`, so they do not depend on the
/// order of the rows.
///
/// The curves are those of [`estimate`](super::estimate) with one group per
/// arm, in the same operations in the same order: the tie rule is applied to
/// the times of every row first, rows of one time are added in input order,
/// the weight of an event of any cause is the sum of each cause's weight in
/// ascending order of the causes, and the weight at risk is a reverse
/// cumulative sum. A row of weight 0 adds 0 to every sum, which changes no
/// value. The order of the rows by time, the blocks of equal time and the
/// causes do not depend on the weights and are found once.
///
/// The value at an age is that of the last distinct exit time of the arm at
/// or before the age, and 0 before the first.
///
/// # Determinism
///
/// Replicates run in parallel and each depends on its own seed alone, so the
/// result does not depend on the number of threads.
///
/// # References
///
/// 1. Rubin DB. The Bayesian bootstrap. Ann Stat. 1981;9(1):130-4.
/// 2. Desai RJ, Rothman KJ, Bateman BT, Hernandez-Diaz S, Huybrechts KF. A
///    propensity-score-based fine stratification approach for confounding
///    adjustment when exposure is infrequent. Epidemiology.
///    2017;28(2):249-57.
/// 3. Austin PC. Variance estimation when using inverse probability of
///    treatment weighting (IPTW) with survival analysis. Stat Med.
///    2016;35(30):5642-55.
///
/// # Errors
///
/// An input error when `data` has no cluster column or has a start column,
/// `exposed` or `stratum` does not have one value per row, `cause` is outside
/// `1..=n_codes`, an arm has no rows, the tie rule fails, `opts.places` is
/// above 22, or a cluster weight is too large for a sum of `Decimal(38,
/// places)`.
pub fn stratum_weight_bootstrap(
    data: &SurvData<'_>,
    exposed: &[bool],
    stratum: &[u32],
    ages: &[f64],
    cause: u32,
    bootstrap: Bootstrap,
    opts: &StratumWeightOptions,
) -> Result<StratumWeightDraws> {
    let data = data.clone().with_timefix(opts.timefix)?;
    let code = i32::try_from(data.cause(cause)?.code())
        .map_err(|_| Error::out_of_range("the cause must fit an i32 status"))?;
    let surv = data.followup();
    if surv.start().is_some() {
        return Err(Error::not_applicable(
            "the bootstrap takes no start times, everyone is at risk from a common origin",
        ));
    }
    let Some(cluster) = data.cluster() else {
        return Err(Error::missing("the bootstrap needs a cluster column"));
    };
    let n = data.n_rows();
    check_lengths(&[
        ("stop", n),
        ("exposed", exposed.len()),
        ("stratum", stratum.len()),
    ])?;
    let fixed_point = FixedPoint::new(opts.places)?;
    let baseline = data
        .weight()
        .map_or_else(|| Cow::Owned(vec![1.0; n]), Cow::Borrowed);
    let time = surv.stop();
    let status = surv.status();

    #[expect(
        clippy::cast_possible_truncation,
        reason = "SurvData refuses more rows than u32::MAX"
    )]
    let in_arm = |wanted: bool| -> Vec<u32> {
        (0..n as u32)
            .filter(|&i| exposed[i as usize] == wanted)
            .collect()
    };
    let (exposed_arm, comparator_arm) = (
        Arm::build(in_arm(true), time),
        Arm::build(in_arm(false), time),
    );
    if exposed_arm.order.is_empty() || comparator_arm.order.is_empty() {
        return Err(Error::value("both arms need at least one row"));
    }
    let mut causes: Vec<i32> = status.iter().copied().filter(|&e| e != CENSORED).collect();
    causes.sort_unstable();
    causes.dedup();
    let n_replicates = bootstrap.replicates;
    let Ok(target) = causes.binary_search(&code) else {
        let undefined = vec![None; n_replicates * ages.len()];
        return Ok(StratumWeightDraws {
            fixed: undefined.clone(),
            recomputed: undefined,
        });
    };
    let cause_of = status
        .iter()
        .map(|&e| causes.binary_search(&e).unwrap_or(usize::MAX))
        .collect();
    let design = Design {
        rows: Rows {
            status,
            exposed,
            baseline: &baseline,
            stratum,
            cluster,
            n_strata: stratum.iter().copied().max().map_or(0, |m| m as usize + 1),
            n_clusters: data.n_clusters(),
        },
        exposed: exposed_arm,
        comparator: comparator_arm,
        cause_of,
        n_causes: causes.len(),
        target,
        ages,
        fixed_point,
    };

    let seed = bootstrap.seed.value();
    let per_replicate: Vec<(Vec<f64>, Vec<f64>)> = (0..n_replicates as u64)
        .into_par_iter()
        .map_init(Scratch::default, |scratch, replicate| {
            design.replicate(replicate_seed(seed, replicate), scratch)
        })
        .collect::<Result<_>>()?;
    let mut out = StratumWeightDraws::default();
    for (fixed, recomputed) in per_replicate {
        out.fixed.extend(fixed.into_iter().map(Some));
        out.recomputed.extend(recomputed.into_iter().map(Some));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aalen_johansen::{AalenJohansenOptions, estimate};
    use epistat_core::{CaseWeights, Seed};
    use epistat_testkit::assert_same_on_threads;

    struct Cohort {
        time: Vec<f64>,
        event: Vec<i32>,
        exposed: Vec<bool>,
        baseline: Vec<f64>,
        stratum: Vec<u32>,
        family: Vec<u32>,
    }

    impl Cohort {
        fn new() -> Self {
            Self {
                time: vec![1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0, 7.0, 8.0, 9.0],
                event: vec![1, 0, 2, 1, 1, 0, 2, 1, 0, 1, 1, 0],
                exposed: vec![
                    true, true, false, false, true, false, true, false, true, false, true, false,
                ],
                baseline: vec![1.0, 1.0, 0.5, 0.5, 1.0, 0.25, 1.0, 0.75, 1.0, 0.5, 1.0, 0.3],
                stratum: vec![0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1],
                family: vec![0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5],
            }
        }

        fn data(&self) -> SurvData<'_> {
            SurvData::builder(&self.time, &self.event)
                .n_codes(2)
                .case_weights(CaseWeights::new(&self.baseline).unwrap())
                .cluster(&self.family)
                .build()
                .unwrap()
        }

        fn run(&self, ages: &[f64], cause: u32, replicates: usize) -> StratumWeightDraws {
            stratum_weight_bootstrap(
                &self.data(),
                &self.exposed,
                &self.stratum,
                ages,
                cause,
                Bootstrap::new(replicates, Seed(9)),
                &StratumWeightOptions::new(15),
            )
            .unwrap()
        }
    }

    /// One arm's incidence of `cause` at `age` from [`estimate`] on its rows
    /// with weights `weight`, read at the last time at or before the age.
    fn read(cohort: &Cohort, weight: &[f64], arm: bool, cause: u32, age: f64) -> f64 {
        let rows: Vec<usize> = (0..cohort.time.len())
            .filter(|&i| cohort.exposed[i] == arm)
            .collect();
        let pick = |column: &[f64]| rows.iter().map(|&i| column[i]).collect::<Vec<_>>();
        let (time, weight) = (pick(&cohort.time), pick(weight));
        let event: Vec<i32> = rows.iter().map(|&i| cohort.event[i]).collect();
        let data = SurvData::builder(&time, &event)
            .n_codes(2)
            .case_weights(CaseWeights::new(&weight).unwrap())
            .build()
            .unwrap();
        let curves = estimate(&data, None, &AalenJohansenOptions::default()).unwrap();
        let at = curves.causes.iter().position(|&c| c == cause).unwrap();
        let mut value = 0.0;
        for (t, v) in curves.time.iter().zip(&curves.cif[at]) {
            if *t <= age {
                value = *v;
            }
        }
        value
    }

    #[test]
    fn a_fixed_weight_difference_is_that_of_the_estimate_on_the_weighted_rows() {
        let c = Cohort::new();
        let ages = [0.5, 2.0, 4.5, 20.0];
        let out = c.run(&ages, 1, 3);
        assert_eq!(out.fixed.len(), 3 * ages.len());
        for replicate in 0..3u64 {
            let mut draw = Vec::new();
            dirichlet_weights(6, replicate_seed(9, replicate), &mut draw);
            let weight: Vec<f64> = (0..c.time.len())
                .map(|i| draw[c.family[i] as usize] * c.baseline[i])
                .collect();
            for (a, &age) in ages.iter().enumerate() {
                let want = read(&c, &weight, true, 1, age) - read(&c, &weight, false, 1, age);
                let got = out.fixed[replicate as usize * ages.len() + a].unwrap();
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "replicate {replicate} age {age}"
                );
            }
        }
    }

    #[test]
    fn a_recomputed_weight_difference_reweights_the_comparators_of_each_stratum() {
        let c = Cohort::new();
        let ages = [3.0, 7.5];
        let out = c.run(&ages, 1, 2);
        for replicate in 0..2u64 {
            let mut draw = Vec::new();
            dirichlet_weights(6, replicate_seed(9, replicate), &mut draw);
            let u = |i: usize| draw[c.family[i] as usize];
            let fixed_point = FixedPoint::new(15).unwrap();
            let count = |s: u32, arm: bool| {
                let terms = (0..c.time.len())
                    .filter(|&i| c.stratum[i] == s && c.exposed[i] == arm)
                    .map(u);
                fixed_point.sum(terms).unwrap()
            };
            let weight: Vec<f64> = (0..c.time.len())
                .map(|i| {
                    if c.exposed[i] {
                        u(i)
                    } else {
                        u(i) * count(c.stratum[i], true) / count(c.stratum[i], false)
                    }
                })
                .collect();
            for (a, &age) in ages.iter().enumerate() {
                let want = read(&c, &weight, true, 1, age) - read(&c, &weight, false, 1, age);
                let got = out.recomputed[replicate as usize * ages.len() + a].unwrap();
                assert_eq!(
                    got.to_bits(),
                    want.to_bits(),
                    "replicate {replicate} age {age}"
                );
            }
        }
    }

    #[test]
    fn replicates_do_not_depend_on_the_thread_count() {
        let c = Cohort::new();
        assert_same_on_threads(|| {
            let out = c.run(&[3.0, 6.0], 1, 40);
            out.fixed
                .into_iter()
                .chain(out.recomputed)
                .map(Option::unwrap)
                .collect()
        });
    }

    #[test]
    fn a_cause_that_does_not_occur_is_undefined() {
        let mut c = Cohort::new();
        c.event = c
            .event
            .iter()
            .map(|&e| if e == 2 { 1 } else { e })
            .collect();
        let out = c.run(&[3.0], 2, 2);
        assert_eq!(out.fixed, vec![None, None]);
        assert_eq!(out.recomputed, vec![None, None]);
    }

    #[test]
    fn bad_input_is_refused() {
        let c = Cohort::new();
        let run = |exposed: &[bool], stratum: &[u32], cause: u32, places: u32| {
            stratum_weight_bootstrap(
                &c.data(),
                exposed,
                stratum,
                &[1.0],
                cause,
                Bootstrap::new(1, Seed(1)),
                &StratumWeightOptions::new(places),
            )
        };
        assert!(run(&[true; 12], &c.stratum, 1, 15).is_err(), "an empty arm");
        assert!(run(&c.exposed[..3], &c.stratum, 1, 15).is_err());
        assert!(run(&c.exposed, &c.stratum[..3], 1, 15).is_err());
        assert!(
            run(&c.exposed, &c.stratum, 3, 15).is_err(),
            "cause past n_codes"
        );
        assert!(
            run(&c.exposed, &c.stratum, 1, 23).is_err(),
            "too many places"
        );
        let unclustered = SurvData::builder(&c.time, &c.event)
            .n_codes(2)
            .build()
            .unwrap();
        let options = StratumWeightOptions::new(15);
        let bootstrap = Bootstrap::new(1, Seed(1));
        let refused = stratum_weight_bootstrap(
            &unclustered,
            &c.exposed,
            &c.stratum,
            &[1.0],
            1,
            bootstrap,
            &options,
        );
        assert!(refused.is_err(), "no cluster column");
    }
}
