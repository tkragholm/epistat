//! The Aalen-Johansen risk difference between two arms under the
//! fractional random weight cluster bootstrap, with the design weights held
//! fixed and with stratum weights recomputed in every replicate.

use std::borrow::Cow;

use epistat_core::{Bootstrap, Seed};
use epistat_rng::{dirichlet_weights, replicate_seed};
use epistat_stats::sum::decimal::FixedPoint;
use rayon::prelude::*;

use super::advance_step;
use crate::check::check_lengths;
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::timefix::TimeFix;

mod contrast;
pub(crate) mod engine;
pub use contrast::{StratumWeightContrast, StratumWeightFit, StratumWeightRow};
pub(crate) use engine::*;

const CENSORED: i32 = 0;

impl StratumWeightOptions {
    /// Options with `places` decimals and `survival`'s tie rule. The places
    /// have no default: they decide the rounding of the stratum sums, so the
    /// caller states them.
    #[must_use]
    pub fn new(places: u32) -> Self {
        Self {
            places,
            timefix: TimeFix::default(),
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
    pub(crate) fixed: Vec<Option<f64>>,
    pub(crate) recomputed: Vec<Option<f64>>,
}

impl StratumWeightDraws {
    /// With the baseline weights times the cluster draw.
    #[must_use]
    pub fn fixed(&self) -> &[Option<f64>] {
        &self.fixed
    }

    /// With the stratum weights recomputed from the draw.
    #[must_use]
    pub fn recomputed(&self) -> &[Option<f64>] {
        &self.recomputed
    }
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
    fn replicate(&self, seed: Seed, scratch: &mut Scratch) -> Result<(Vec<f64>, Vec<f64>)> {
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
                .weights(CaseWeights::new(&self.baseline).unwrap())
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
            .weights(CaseWeights::new(&weight).unwrap())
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
            dirichlet_weights(6, replicate_seed(Seed(9), replicate), &mut draw);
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
            dirichlet_weights(6, replicate_seed(Seed(9), replicate), &mut draw);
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
