//! The exposure effect at each level of an axis, standardised to the case mix
//! of a reference level, with the gap to the reference split into a case-mix
//! part and a part within groups, all on one shared cluster draw. The method
//! is documented on [`case_mix`].

use std::collections::{BTreeMap, BTreeSet, HashMap};

use epistat_core::{Bootstrap, CaseWeights};
use epistat_inference::bootstrap::Replicated;
use rayon::prelude::*;

use super::{
    AalenJohansenOptions, BootstrapOptions, Draw, RowWindows, arm_horizon, bootstrap, estimate,
    incidence_at,
};
use crate::check::check_lengths;
use crate::error::{Error, Result};
use crate::surv::SurvData;

pub(crate) mod engine;
mod table;
pub use table::{CaseMixContrast, CaseMixFit};

/// Whether and why a level has the standardised estimates.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standardisation {
    /// The reference level.
    Reference,
    /// A level with the standardised estimates.
    Standardised,
    /// A level with too few exposed or comparators to be standardised.
    LevelTooSmall,
    /// A level of an axis whose reference is too small to standardise to.
    ReferenceTooSmall,
}

/// The pooled group of a mix code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    /// A group kept on its own.
    Keep(u32),
    /// The pooled group.
    Pooled,
}

/// One level at one age, from [`case_mix`](crate::engine::aalen_johansen::case_mix).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CaseMixRow {
    pub(crate) level: u32,
    pub(crate) age: f64,
    pub(crate) status: Standardisation,
    pub(crate) n: [usize; 2],
    pub(crate) events: [usize; 2],
    pub(crate) reference_events: [usize; 2],
    pub(crate) incidence: [f64; 2],
    pub(crate) difference: Replicated,
    pub(crate) risk_ratio: Replicated,
    pub(crate) own_mix_difference: Replicated,
    pub(crate) standardised_difference: Replicated,
    pub(crate) standardised_risk_ratio: Replicated,
    pub(crate) gap: Replicated,
    pub(crate) case_mix: Replicated,
    pub(crate) within_group: Replicated,
    pub(crate) case_mix_share: Replicated,
    pub(crate) ratio_to_reference: Replicated,
    pub(crate) standardised_ratio_to_reference: Replicated,
}

impl CaseMixRow {
    /// The level.
    #[must_use]
    pub const fn level(&self) -> u32 {
        self.level
    }

    /// The age.
    #[must_use]
    pub const fn age(&self) -> f64 {
        self.age
    }

    /// Whether the level is standardised.
    #[must_use]
    pub const fn status(&self) -> Standardisation {
        self.status
    }

    /// The level's exposed and comparator people with positive weight.
    #[must_use]
    pub const fn n(&self) -> [usize; 2] {
        self.n
    }

    /// Events of the cause at or before the age in the level's exposed and
    /// comparator arms, unweighted.
    #[must_use]
    pub const fn events(&self) -> [usize; 2] {
        self.events
    }

    /// The same for the reference level.
    #[must_use]
    pub const fn reference_events(&self) -> [usize; 2] {
        self.reference_events
    }

    /// $F_{E,k}$ and $F_{C,k}$ at the age.
    #[must_use]
    pub const fn incidence(&self) -> [f64; 2] {
        self.incidence
    }

    /// $RD_k$.
    #[must_use]
    pub const fn difference(&self) -> &Replicated {
        &self.difference
    }

    /// $RR_k$, undefined where the comparator incidence is not positive.
    #[must_use]
    pub const fn risk_ratio(&self) -> &Replicated {
        &self.risk_ratio
    }

    /// $E_k$, the difference at the level's own mix.
    #[must_use]
    pub const fn own_mix_difference(&self) -> &Replicated {
        &self.own_mix_difference
    }

    /// $E^\ast_k$, the difference at the reference's mix.
    #[must_use]
    pub const fn standardised_difference(&self) -> &Replicated {
        &self.standardised_difference
    }

    /// $RR^\ast_k$.
    #[must_use]
    pub const fn standardised_risk_ratio(&self) -> &Replicated {
        &self.standardised_risk_ratio
    }

    /// $E_k - E_r$.
    #[must_use]
    pub const fn gap(&self) -> &Replicated {
        &self.gap
    }

    /// The case-mix part of the gap.
    #[must_use]
    pub const fn case_mix(&self) -> &Replicated {
        &self.case_mix
    }

    /// The part of the gap within groups.
    #[must_use]
    pub const fn within_group(&self) -> &Replicated {
        &self.within_group
    }

    /// The case-mix part over the gap, undefined where the gap is 0.
    #[must_use]
    pub const fn case_mix_share(&self) -> &Replicated {
        &self.case_mix_share
    }

    /// $RR_k / RR_r$.
    #[must_use]
    pub const fn ratio_to_reference(&self) -> &Replicated {
        &self.ratio_to_reference
    }

    /// $RR^\ast_k / RR_r$.
    #[must_use]
    pub const fn standardised_ratio_to_reference(&self) -> &Replicated {
        &self.standardised_ratio_to_reference
    }
}

/// The result of [`case_mix`](crate::engine::aalen_johansen::case_mix).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CaseMix {
    pub(crate) rows: Vec<CaseMixRow>,
    pub(crate) groups: Vec<(u32, Group)>,
}

impl CaseMix {
    /// Per level, the reference first and the others in ascending code, one
    /// row per age at which the level has an estimate, in ascending age.
    #[must_use]
    pub fn rows(&self) -> &[CaseMixRow] {
        &self.rows
    }

    /// The group of each mix code that the exposed of a standardised level
    /// carry, in ascending code.
    #[must_use]
    pub fn groups(&self) -> &[(u32, Group)] {
        &self.groups
    }
}

impl CaseMix {
    /// The number of groups after pooling, 0 when no level is standardised.
    #[must_use]
    pub fn n_groups(&self) -> usize {
        self.groups
            .iter()
            .map(|&(_, group)| group)
            .collect::<BTreeSet<_>>()
            .len()
    }
}

/// The groups after pooling, from the exposed counts per standardised level.
fn pooled_groups(
    counts: &BTreeMap<u32, BTreeMap<u32, usize>>,
    min_group: usize,
) -> Vec<(u32, Group)> {
    let groups: BTreeSet<u32> = counts.values().flat_map(|c| c.keys().copied()).collect();
    let count = |c: &BTreeMap<u32, usize>, g: u32| c.get(&g).copied().unwrap_or(0);
    let mut kept: Vec<u32> = groups
        .iter()
        .copied()
        .filter(|&g| counts.values().all(|c| count(c, g) >= min_group))
        .collect();
    let other_short = |kept: &[u32]| {
        let pooled: Vec<u32> = groups
            .iter()
            .copied()
            .filter(|g| !kept.contains(g))
            .collect();
        !pooled.is_empty()
            && counts
                .values()
                .any(|c| pooled.iter().map(|&g| count(c, g)).sum::<usize>() < min_group)
    };
    while !kept.is_empty() && other_short(&kept) {
        let smallest = *kept
            .iter()
            .min_by_key(|&&g| (counts.values().map(|c| count(c, g)).sum::<usize>(), g))
            .expect("kept is not empty");
        kept.retain(|&g| g != smallest);
    }
    groups
        .into_iter()
        .map(|g| {
            (
                g,
                if kept.contains(&g) {
                    Group::Keep(g)
                } else {
                    Group::Pooled
                },
            )
        })
        .collect()
}

/// One cell of the stacked rows: the level, and the group or `None` for the
/// level as a whole.
type Key = (u32, Option<Group>);

/// The people of one level, with their strata numbered within the level.
struct Members {
    /// The people, in input order.
    rows: Vec<usize>,
    /// The stratum of each of `rows`, from 0.
    stratum: Vec<u32>,
    /// The comparators in each stratum.
    comparators: Vec<usize>,
}

/// The codes of `rows` numbered from 0 in ascending order, one per entry of
/// `rows`, and how many distinct codes there are.
fn dense(codes: &[u32], rows: &[usize]) -> (Vec<u32>, usize) {
    /// Entries of the table per row, at most. A wider range of codes is
    /// sorted.
    const TABLE_PER_ROW: usize = 8;
    let Some(top) = rows.iter().map(|&r| codes[r] as usize).max() else {
        return (Vec::new(), 0);
    };
    if top / TABLE_PER_ROW > rows.len() {
        let mut labels: Vec<u32> = rows.iter().map(|&r| codes[r]).collect();
        labels.par_sort_unstable();
        labels.dedup();
        let position = |&r: &usize| {
            let at = labels.partition_point(|&label| label < codes[r]);
            u32::try_from(at).unwrap_or(u32::MAX)
        };
        return (rows.par_iter().map(position).collect(), labels.len());
    }
    let mut rank = vec![0_u32; top + 1];
    for &r in rows {
        rank[codes[r] as usize] = 1;
    }
    let mut found = 0_u32;
    for slot in &mut rank {
        let used = *slot;
        *slot = found;
        found += used;
    }
    (
        rows.par_iter().map(|&r| rank[codes[r] as usize]).collect(),
        found as usize,
    )
}

/// The rows of every cell one after another: the person and the weight, and
/// each cell's range.
struct Stacked {
    person: Vec<usize>,
    weight: Vec<f64>,
    windows: Vec<(Key, std::ops::Range<usize>)>,
}

impl Stacked {
    /// Stack the cells that have rows.
    fn new(cells: Vec<(Key, Vec<(usize, f64)>)>) -> Self {
        let total = cells.iter().map(|(_, rows)| rows.len()).sum();
        let mut out = Self {
            person: Vec::with_capacity(total),
            weight: Vec::with_capacity(total),
            windows: Vec::with_capacity(cells.len()),
        };
        for (key, rows) in cells {
            if rows.is_empty() {
                continue;
            }
            let start = out.person.len();
            out.person.extend(rows.iter().map(|&(person, _)| person));
            out.weight.extend(rows.iter().map(|&(_, weight)| weight));
            out.windows.push((key, start..out.person.len()));
        }
        out
    }
}

/// One cell's arms at every age: the point incidences and the draws, and the
/// counts.
struct CellArms {
    point: Vec<[Option<f64>; 2]>,
    draws: Option<[Vec<Vec<f64>>; 2]>,
    rows: std::ops::Range<usize>,
}

impl CellArms {
    fn arm(&self, age: usize, arm: usize) -> Replicated {
        let draws = self.draws.as_ref().map_or_else(Vec::new, |d| {
            d[arm][age].iter().copied().map(Some).collect()
        });
        Replicated::new(self.point[age][arm], draws)
    }
}

#[cfg(test)]
mod tests {
    use super::engine::{CaseMixData, CaseMixOptions, case_mix};
    use super::*;
    use epistat_core::Seed;
    use epistat_testkit::assert_same_on_threads;

    /// Everyone is followed to 30 and an event happens at 20, so each arm's
    /// incidence by 25 is its weighted share with the event.
    #[derive(Default)]
    struct Cohort {
        time: Vec<f64>,
        status: Vec<i32>,
        exposed: Vec<bool>,
        level: Vec<Option<u32>>,
        mix: Vec<Option<u32>>,
        stratum: Vec<u32>,
        cluster: Vec<u32>,
    }

    impl Cohort {
        fn add(&mut self, level: u32, exposed: bool, mix: Option<u32>, n: usize, events: usize) {
            for i in 0..n {
                let event = i < events;
                self.time.push(if event { 20.0 } else { 30.0 });
                self.status.push(i32::from(event));
                self.exposed.push(exposed);
                self.level.push(Some(level));
                self.mix.push(mix);
                self.stratum.push(0);
                self.cluster.push(u32::try_from(self.time.len()).unwrap());
            }
        }

        /// The reference, level 0, has an even mix of groups 0 and 1; level
        /// 1 is three quarters group 0. The outcome is 20% in group 0 and 60%
        /// in group 1 among the exposed of both levels, and 50% and 30% among
        /// the comparators of the two levels.
        fn gradient() -> Self {
            let mut c = Self::default();
            c.add(0, true, Some(0), 100, 20);
            c.add(0, true, Some(1), 100, 60);
            c.add(0, false, None, 200, 100);
            c.add(1, true, Some(0), 150, 30);
            c.add(1, true, Some(1), 50, 30);
            c.add(1, false, None, 200, 60);
            c
        }

        fn data(&self) -> CaseMixData<'_> {
            CaseMixData {
                time: &self.time,
                status: &self.status,
                exposed: &self.exposed,
                level: &self.level,
                mix: &self.mix,
                stratum: &self.stratum,
                cluster: &self.cluster,
            }
        }

        fn run(&self, replicates: usize, min_level: usize) -> CaseMix {
            case_mix(
                &self.data(),
                &[25.0],
                Bootstrap::new(replicates, Seed(7)),
                &CaseMixOptions {
                    reference: 0,
                    cause: 1,
                    min_level_exposed: min_level,
                    min_group_exposed: 20,
                },
            )
            .unwrap()
        }
    }

    fn close(estimate: &Replicated, expected: f64) {
        let point = estimate.point().unwrap();
        assert!(
            (point - expected).abs() < 1e-12,
            "{point} against {expected}"
        );
    }

    #[test]
    fn the_gap_splits_into_case_mix_and_the_rest() {
        let out = Cohort::gradient().run(0, 100);
        assert_eq!(out.n_groups(), 2);
        let [reference, level] = out.rows.as_slice() else {
            panic!("{:?}", out.rows);
        };
        assert_eq!(reference.status, Standardisation::Reference);
        assert_eq!(level.status, Standardisation::Standardised);
        close(&reference.difference, -0.1);
        close(&level.difference, 0.0);
        // E_1 = 0.75 * -0.1 + 0.25 * 0.3, E*_1 = 0.5 * -0.1 + 0.5 * 0.3.
        close(&level.own_mix_difference, 0.0);
        close(&level.standardised_difference, 0.1);
        close(&level.gap, 0.1);
        // 0.25 * -0.3 - 0.25 * 0.1, and 0.75 * 0.2 + 0.25 * 0.2.
        close(&level.case_mix, -0.1);
        close(&level.within_group, 0.2);
        close(&level.case_mix_share, -1.0);
        // RR*_1 = (0.5 * 0.2 + 0.5 * 0.6) / 0.3 over RR_0 = 0.8.
        close(&level.standardised_ratio_to_reference, (0.4 / 0.3) / 0.8);
        close(&level.ratio_to_reference, 1.0 / 0.8);
        assert_eq!(level.n, [200, 200]);
        assert_eq!(level.events, [60, 60]);
        assert_eq!(level.reference_events, [80, 100]);
        assert_eq!(reference.gap, Replicated::undefined());
    }

    #[test]
    fn every_quantity_comes_from_the_same_draws() {
        let out = Cohort::gradient().run(30, 100);
        let level = &out.rows[1];
        assert_eq!(level.gap.draws().len(), 30);
        for ((gap, case_mix), within) in level
            .gap
            .defined()
            .zip(level.case_mix.defined())
            .zip(level.within_group.defined())
        {
            assert!((gap - case_mix - within).abs() < 1e-12);
        }
        assert_ne!(level.gap.draws()[0], level.gap.draws()[1]);
    }

    #[test]
    fn a_small_level_is_not_standardised_and_a_small_reference_none() {
        let small = Cohort::gradient().run(0, 201);
        let statuses: Vec<_> = small.rows.iter().map(|r| r.status).collect();
        assert_eq!(
            statuses,
            [
                Standardisation::Reference,
                Standardisation::ReferenceTooSmall
            ]
        );
        assert_eq!(small.n_groups(), 0);
        assert_eq!(
            small.rows[1].standardised_difference,
            Replicated::undefined()
        );
        close(&small.rows[1].ratio_to_reference, 1.0 / 0.8);

        let mut c = Cohort::gradient();
        c.add(2, true, Some(0), 10, 2);
        c.add(2, false, None, 10, 2);
        let out = c.run(0, 100);
        assert_eq!(out.rows[2].status, Standardisation::LevelTooSmall);
        assert_eq!(out.rows[2].gap, Replicated::undefined());
        close(&out.rows[2].difference, 0.0);
    }

    #[test]
    fn an_absent_reference_gives_no_rows() {
        let mut c = Cohort::default();
        c.add(1, true, Some(0), 10, 2);
        c.add(0, false, None, 10, 2);
        assert_eq!(c.run(5, 1).rows, []);
    }

    #[test]
    fn sparse_groups_are_pooled_until_the_pool_is_large_enough() {
        let counts = BTreeMap::from([
            (0, BTreeMap::from([(0, 100), (1, 50), (2, 5), (3, 30)])),
            (1, BTreeMap::from([(0, 80), (1, 25), (2, 30), (3, 22)])),
        ]);
        // Group 2 is short in level 0, so it is pooled; the pool then has 5
        // in level 0, so the kept group with the fewest exposed, 3, joins it.
        assert_eq!(
            pooled_groups(&counts, 20),
            [
                (0, Group::Keep(0)),
                (1, Group::Keep(1)),
                (2, Group::Pooled),
                (3, Group::Pooled)
            ]
        );
        let even = BTreeMap::from([(0, BTreeMap::from([(0, 30), (1, 30)]))]);
        assert_eq!(
            pooled_groups(&even, 20),
            [(0, Group::Keep(0)), (1, Group::Keep(1))]
        );
    }

    #[test]
    fn comparators_follow_the_exposed_of_their_level_over_the_strata() {
        // Stratum 1 has exposed of level 0 only in group 1, so its comparators
        // count in group 1's cell alone.
        let mut c = Cohort::gradient();
        let first = c.time.len();
        c.add(0, true, Some(1), 40, 10);
        c.add(0, false, None, 20, 0);
        for s in &mut c.stratum[first..] {
            *s = 1;
        }
        let out = c.run(0, 100);
        let reference = &out.rows[0];
        // Exposed 100 + 140 with 20 + 70 events; comparators weighted to
        // 200 and 40 with 100 and 0 events.
        assert!((reference.incidence[0] - 90.0 / 240.0).abs() < 1e-12);
        assert!((reference.incidence[1] - 100.0 / 240.0).abs() < 1e-12);
    }

    #[test]
    fn the_result_is_the_same_on_any_number_of_threads() {
        let c = Cohort::gradient();
        assert_same_on_threads(|| {
            let out = c.run(40, 100);
            out.rows[1].gap.defined().collect()
        });
    }

    #[test]
    fn codes_are_numbered_in_their_order_over_a_narrow_and_a_wide_range() {
        let rows = [4, 0, 2, 3];
        for wide in [1, 100_000_000] {
            let codes = [7, 1, 3, 7, 5].map(|code| code * wide);
            assert_eq!(dense(&codes, &rows), (vec![1, 2, 0, 2], 3));
        }
        assert_eq!(dense(&[1], &[]), (Vec::new(), 0));
    }

    #[test]
    fn only_the_order_of_the_stratum_and_cluster_codes_matters() {
        let mut c = Cohort::gradient();
        for (i, stratum) in c.stratum.iter_mut().enumerate() {
            *stratum = u32::try_from(i % 3).unwrap();
        }
        // Two people without a level, whose cluster is in no cell.
        for _ in 0..2 {
            c.add(0, true, Some(0), 1, 1);
            *c.level.last_mut().unwrap() = None;
        }
        let out = c.run(20, 100);
        assert!(out.rows[1].gap.defined().count() > 0);
        for code in c.stratum.iter_mut().chain(&mut c.cluster) {
            *code = *code * 4_000_000 + 17;
        }
        assert_eq!(c.run(20, 100), out);
    }

    #[test]
    fn inputs_are_checked() {
        let mut c = Cohort::gradient();
        c.status[3] = -1;
        assert!(
            case_mix(
                &c.data(),
                &[25.0],
                Bootstrap::new(0, Seed(1)),
                &CaseMixOptions {
                    reference: 0,
                    cause: 1,
                    min_level_exposed: 1,
                    min_group_exposed: 1,
                },
            )
            .is_err()
        );
        c.status[3] = 0;
        c.mix.pop();
        assert!(
            case_mix(
                &c.data(),
                &[25.0],
                Bootstrap::new(0, Seed(1)),
                &CaseMixOptions {
                    reference: 0,
                    cause: 0,
                    min_level_exposed: 1,
                    min_group_exposed: 1,
                },
            )
            .is_err()
        );
    }
}
