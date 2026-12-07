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

/// The columns of [`case_mix`], one entry per person.
#[derive(Debug, Clone, Copy)]
pub struct CaseMixData<'a> {
    /// The time of the event or censoring.
    pub time: &'a [f64],
    /// 0 for censoring and a positive cause code for an event.
    pub status: &'a [i32],
    /// The arm.
    pub exposed: &'a [bool],
    /// The level of the axis, `None` for a person without one.
    pub level: &'a [Option<u32>],
    /// The group of the mix, read for the exposed; `None` for no group.
    pub mix: &'a [Option<u32>],
    /// The matching stratum the comparators are weighted within.
    pub stratum: &'a [u32],
    /// The cluster of the bootstrap.
    pub cluster: &'a [u32],
}

/// What [`case_mix`] does besides the data and the bootstrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CaseMixOptions {
    /// The reference level.
    pub reference: u32,
    /// The cause whose incidence is estimated.
    pub cause: u32,
    /// The fewest exposed, and comparators, a level needs to be standardised.
    pub min_level_exposed: usize,
    /// The fewest exposed a group needs in every standardised level to be
    /// kept rather than pooled.
    pub min_group_exposed: usize,
}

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
    Kept(u32),
    /// The pooled group.
    Pooled,
}

/// One level at one age, from [`case_mix`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CaseMixRow {
    /// The level.
    pub level: u32,
    /// The age.
    pub age: f64,
    /// Whether the level is standardised.
    pub status: Standardisation,
    /// The level's exposed and comparator people with positive weight.
    pub n: [usize; 2],
    /// Events of the cause at or before the age in the level's exposed and
    /// comparator arms, unweighted.
    pub events: [usize; 2],
    /// The same for the reference level.
    pub reference_events: [usize; 2],
    /// `F_E,k` and `F_C,k` at the age.
    pub incidence: [f64; 2],
    /// `RD_k`.
    pub difference: Replicated,
    /// `RR_k`, undefined where the comparator incidence is not positive.
    pub risk_ratio: Replicated,
    /// `E_k`, the difference at the level's own mix.
    pub own_mix_difference: Replicated,
    /// `E*_k`, the difference at the reference's mix.
    pub standardised_difference: Replicated,
    /// `RR*_k`.
    pub standardised_risk_ratio: Replicated,
    /// `E_k - E_r`.
    pub gap: Replicated,
    /// The case-mix part of the gap.
    pub case_mix: Replicated,
    /// The part of the gap within groups.
    pub within_group: Replicated,
    /// The case-mix part over the gap, undefined where the gap is 0.
    pub case_mix_share: Replicated,
    /// `RR_k / RR_r`.
    pub ratio_to_reference: Replicated,
    /// `RR*_k / RR_r`.
    pub standardised_ratio_to_reference: Replicated,
}

/// The result of [`case_mix`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CaseMix {
    /// Per level, the reference first and the others in ascending code, one
    /// row per age at which the level has an estimate, in ascending age.
    pub rows: Vec<CaseMixRow>,
    /// The group of each mix code that the exposed of a standardised level
    /// carry, in ascending code.
    pub groups: Vec<(u32, Group)>,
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
                    Group::Kept(g)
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

/// The exposure effect at each level of an axis, at the level's own case mix
/// and at a reference level's, with the gap to the reference split into a
/// case-mix part and a part within groups, on one shared cluster draw.
///
/// The effect of an exposure on a cumulative incidence can differ between the
/// levels of an axis, such as parental education. The exposed of a level
/// differ in a mix variable, such as a diagnosis group, that governs the
/// outcome, so part of a gap between levels can be case mix. This function
/// estimates the effect at each level at its own mix and at the mix of a
/// reference level, and splits the gap to the reference.
///
/// # Algorithm
///
/// **Levels and weights.** A person belongs to the level they carry, in both
/// arms, and a person without a level is left out. Within level `k` and
/// stratum `s` of the matching, an exposed person has weight 1 and a
/// comparator `n_E,k(s) / n_C,k(s)`, so the comparators of a level are
/// standardised to its exposed; a comparator in a stratum without exposed of
/// the level has weight 0.
///
/// **Arms.** `F_E,k(t)` and `F_C,k(t)` are the weighted Aalen-Johansen
/// cumulative incidences of the cause by `t` in the two arms
/// ([`estimate`](super::estimate)), each read as the last step at or before
/// `t`. The difference is `RD_k = F_E,k - F_C,k` and the ratio `RR_k = F_E,k /
/// F_C,k`.
///
/// **Groups.** Within level `k` and pooled group `g` of the mix, the exposed
/// of the group have weight 1 and a comparator of the level in stratum `s`
/// the weight `n_E,k,g(s) / n_C,k(s)`, so the comparators follow the group's
/// exposed over the strata. The same estimator gives `F_E,k,g`, `F_C,k,g` and
/// the group's difference `d_k,g = F_E,k,g - F_C,k,g`.
///
/// **Standardisation and decomposition.** With `p_k,g` the share of the
/// exposed of level `k` in group `g`, the effect at the level's own mix is
/// `E_k = sum_g p_k,g d_k,g` and at the reference level `r`'s mix `E*_k =
/// sum_g p_r,g d_k,g`. The gap `E_k - E_r` is the sum of
///
/// ```text
/// case mix = sum_g (p_k,g - p_r,g) d_r,g
/// within   = sum_g p_k,g (d_k,g - d_r,g)
/// ```
///
/// the difference in composition at the reference's group differences and the
/// difference in group differences at the level's composition, a Kitagawa
/// split \[1\]. The case-mix share is the case-mix part over the gap. On the
/// ratio scale the result gives `RR_k / RR_r` and the standardised ratio
/// `RR*_k = sum_g p_r,g F_E,k,g / sum_g p_r,g F_C,k,g` over `RR_r`. The sums
/// over groups run over the groups of the reference in ascending code, with
/// the pooled group last, added as [`Replicated::weighted_sum`] adds.
///
/// **Which levels are standardised.** A level enters when it has at least
/// `min_level_exposed` exposed and as many comparators. A group is kept when
/// every entering level has at least `min_group_exposed` exposed in it, and
/// the others are pooled. When the pooled group is not empty and an entering
/// level has fewer than `min_group_exposed` exposed in it, the kept group with
/// the fewest exposed over the entering levels, ties by code, is pooled too,
/// until every entering level has enough or no group is kept. The groups are
/// fixed from the counts before the bootstrap. A level that does not enter
/// has its own difference and ratio only. When the reference does not enter,
/// no level is standardised. An exposed person without a mix group is in no
/// count of the shares, and belongs to the pooled group when there is one.
///
/// **Bootstrap.** Every level and every group within an entering level is a
/// cell, and one call of [`bootstrap`](super::bootstrap) under
/// [`Draw::Shared`](super::Draw::Shared) draws one Dirichlet weight per
/// cluster of the rows of positive weight in each replicate and applies it to
/// every cell \[2\], so every quantity comes from the same draws. The groups,
/// the pooling and the shares stay fixed. Each quantity is a [`Replicated`]:
/// its point from the point estimates and its draws from the replicates,
/// formed replicate by replicate.
///
/// **Rows.** A level has a row at an age within its horizon, the smaller of
/// its two arms' horizons as in
/// [`cell_risk_differences`](super::cell_risk_differences), where both arms
/// have an estimate. A comparison with the reference also needs the age
/// within the reference's horizon and both reference arms estimated.
///
/// # A status at one age
///
/// The share of people in a status at one age is the same estimator on rows
/// with that age as time, an event where the status holds and censoring
/// otherwise: the weighted Aalen-Johansen estimate at that age, which counts
/// an event before a censoring at the same time, is then the weighted share in
/// the status.
///
/// # Determinism
///
/// Rows enter every cell in input order, and the bootstrap's replicates
/// depend on their seeds alone, so the result is the same on any number of
/// threads.
///
/// # References
///
/// 1. Kitagawa EM. Components of a difference between two rates. J Am Stat
///    Assoc 1955;50:1168-1194. doi:10.1080/01621459.1955.10501299
/// 2. Rubin DB. The Bayesian bootstrap. Ann Stat 1981;9(1):130-4.
///    doi:10.1214/aos/1176345338
///
/// # Call
///
/// `ages` may come in any order; the rows are in ascending age. Replicate `r`
/// of `bootstrap` draws the cluster weights from
/// `replicate_seed(replicate_seed(bootstrap.seed, 0), r)`, as
/// [`bootstrap`](super::bootstrap) under [`Draw::Shared`](super::Draw::Shared).
/// The result has no rows when no person has a level, `ages` is empty, or the
/// reference level has no exposed.
///
/// # Errors
///
/// An input error when the columns differ in length, a time is not finite,
/// a status is negative, or `cause` is 0; and the errors of
/// [`estimate`](super::estimate) and [`bootstrap`](super::bootstrap).
#[expect(
    clippy::too_many_lines,
    reason = "the steps share the stacked rows and read best in sequence"
)]
pub fn case_mix(
    data: &CaseMixData<'_>,
    ages: &[f64],
    bootstrap_spec: Bootstrap,
    opts: &CaseMixOptions,
) -> Result<CaseMix> {
    let n = data.time.len();
    check_lengths(&[
        ("time", n),
        ("status", data.status.len()),
        ("exposed", data.exposed.len()),
        ("level", data.level.len()),
        ("mix", data.mix.len()),
        ("stratum", data.stratum.len()),
        ("cluster", data.cluster.len()),
    ])?;
    epistat_core::check::finite("time", data.time)?;
    if let Some(row) = data.status.iter().position(|&s| s < 0) {
        return Err(Error::out_of_range(format!(
            "the status of row {row} is negative"
        )));
    }
    let cause = i32::try_from(opts.cause)
        .ok()
        .filter(|&c| c > 0)
        .ok_or_else(|| {
            Error::out_of_range("the cause must be a positive status that fits an i32")
        })?;
    let empty = CaseMix {
        rows: Vec::new(),
        groups: Vec::new(),
    };
    if ages.is_empty() {
        return Ok(empty);
    }
    let mut grid = ages.to_vec();
    grid.sort_by(f64::total_cmp);

    // The people of each level, and its exposed and comparators.
    let mut people: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut sizes: BTreeMap<u32, [usize; 2]> = BTreeMap::new();
    for row in 0..n {
        let Some(level) = data.level[row] else {
            continue;
        };
        people.entry(level).or_default().push(row);
        sizes.entry(level).or_default()[usize::from(!data.exposed[row])] += 1;
    }
    let found: Vec<u32> = sizes
        .iter()
        .filter(|(_, s)| s[0] > 0)
        .map(|(&l, _)| l)
        .collect();
    if !found.contains(&opts.reference) {
        return Ok(empty);
    }
    let levels: Vec<u32> = std::iter::once(opts.reference)
        .chain(found.iter().copied().filter(|&l| l != opts.reference))
        .collect();
    let enters = |level: u32| {
        let s = sizes.get(&level).copied().unwrap_or_default();
        s[0].min(s[1]) >= opts.min_level_exposed
    };
    let status: HashMap<u32, Standardisation> = levels
        .iter()
        .map(|&level| {
            let status = if level == opts.reference {
                Standardisation::Reference
            } else if !enters(opts.reference) {
                Standardisation::ReferenceTooSmall
            } else if enters(level) {
                Standardisation::Standardised
            } else {
                Standardisation::LevelTooSmall
            };
            (level, status)
        })
        .collect();
    let any_standardised = status.values().any(|&s| s == Standardisation::Standardised);
    let entering: Vec<u32> = levels
        .iter()
        .copied()
        .filter(|&level| {
            status[&level] == Standardisation::Standardised
                || (level == opts.reference && any_standardised)
        })
        .collect();

    // The exposed per group in each entering level, the pooling and the
    // shares.
    // A level enters the counts with its first exposed person who has a
    // group, so a level whose exposed have none is not counted as short.
    let mut counts: BTreeMap<u32, BTreeMap<u32, usize>> = BTreeMap::new();
    for row in 0..n {
        if let (Some(level), Some(group), true) =
            (data.level[row], data.mix[row], data.exposed[row])
            && entering.contains(&level)
        {
            *counts.entry(level).or_default().entry(group).or_default() += 1;
        }
    }
    let groups = if entering.is_empty() {
        Vec::new()
    } else {
        pooled_groups(&counts, opts.min_group_exposed)
    };
    let group_of: HashMap<u32, Group> = groups.iter().copied().collect();
    let labels: BTreeSet<Group> = groups.iter().map(|&(_, g)| g).collect();
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of people are far below 2^53"
    )]
    let shares: HashMap<u32, BTreeMap<Group, f64>> = entering
        .iter()
        .map(|&level| {
            let mut pooled: BTreeMap<Group, usize> = BTreeMap::new();
            for (&g, &count) in counts.get(&level).into_iter().flatten() {
                *pooled.entry(group_of[&g]).or_default() += count;
            }
            let total: usize = pooled.values().sum();
            let shares = pooled
                .into_iter()
                .map(|(g, count)| (g, count as f64 / total as f64))
                .collect();
            (level, shares)
        })
        .collect();

    // The stacked rows: each level as a whole, then each group within each
    // entering level, the rows of a cell in input order.
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of people are far below 2^53"
    )]
    let ratio = |numerator: usize, denominator: usize| numerator as f64 / denominator as f64;
    let label_of = |row: usize| {
        data.mix[row]
            .and_then(|g| group_of.get(&g).copied())
            .unwrap_or(Group::Pooled)
    };
    let members: HashMap<u32, Members> = levels
        .par_iter()
        .map(|&level| {
            let rows = people.get(&level).cloned().unwrap_or_default();
            let (stratum, n_strata) = dense(data.stratum, &rows);
            let mut comparators = vec![0; n_strata];
            for (&r, &s) in rows.iter().zip(&stratum) {
                comparators[s as usize] += usize::from(!data.exposed[r]);
            }
            let members = Members {
                rows,
                stratum,
                comparators,
            };
            (level, members)
        })
        .collect();
    let keys: Vec<Key> = levels
        .iter()
        .map(|&level| (level, None))
        .chain(
            entering
                .iter()
                .flat_map(|&level| labels.iter().map(move |&label| (level, Some(label)))),
        )
        .collect();
    let stacked = Stacked::new(
        keys.par_iter()
            .map(|&(level, label)| {
                let Members {
                    rows,
                    stratum,
                    comparators,
                } = &members[&level];
                let in_cell = |r: usize| label.is_none_or(|label| label_of(r) == label);
                let mut exposed_in = vec![0; comparators.len()];
                for (&r, &s) in rows.iter().zip(stratum) {
                    exposed_in[s as usize] += usize::from(data.exposed[r] && in_cell(r));
                }
                let weighted = rows
                    .iter()
                    .zip(stratum)
                    .filter_map(|(&r, &s)| {
                        let s = s as usize;
                        if data.exposed[r] {
                            in_cell(r).then_some((r, 1.0))
                        } else {
                            (exposed_in[s] > 0).then(|| (r, ratio(exposed_in[s], comparators[s])))
                        }
                    })
                    .collect();
                ((level, label), weighted)
            })
            .collect(),
    );
    drop(members);

    // The stacked columns, with the clusters coded densely in their order. A
    // person of any cell is in the cell of their level as a whole, and those
    // cells come first and share nobody.
    let time: Vec<f64> = stacked.person.par_iter().map(|&r| data.time[r]).collect();
    let status_col: Vec<i32> = stacked.person.par_iter().map(|&r| data.status[r]).collect();
    let exposed: Vec<bool> = stacked
        .person
        .par_iter()
        .map(|&r| data.exposed[r])
        .collect();
    let whole = stacked
        .windows
        .iter()
        .filter(|((_, label), _)| label.is_none())
        .map(|(_, range)| range.end)
        .max()
        .unwrap_or(0);
    let used = &stacked.person[..whole];
    let mut cluster_of = vec![0_u32; n];
    for (&r, code) in used.iter().zip(dense(data.cluster, used).0) {
        cluster_of[r] = code;
    }
    let cluster: Vec<u32> = stacked.person.par_iter().map(|&r| cluster_of[r]).collect();
    let codes = status_col
        .iter()
        .copied()
        .max()
        .unwrap_or(0)
        .max(cause)
        .max(1);
    let n_codes = codes.unsigned_abs();
    let stacked_data = SurvData::builder(&time, &status_col)
        .n_codes(n_codes)
        .case_weights(CaseWeights::new(&stacked.weight)?)
        .cluster(&cluster)
        .build()?;
    let mut window_rows = Vec::with_capacity(stacked.person.len());
    let mut offsets = vec![0_u32];
    for (_, range) in &stacked.windows {
        window_rows.extend(range.clone().map(|r| u32::try_from(r).unwrap_or(u32::MAX)));
        offsets.push(u32::try_from(window_rows.len()).unwrap_or(u32::MAX));
    }
    let windows = RowWindows::new(window_rows, offsets, stacked.person.len(), "cells")?;
    let replicates = bootstrap_spec.replicates;
    let (on, off, estimable) = bootstrap(
        &stacked_data,
        &exposed,
        &windows,
        bootstrap_spec,
        &grid,
        opts.cause,
        &BootstrapOptions::new(Draw::Shared),
    )?;

    // The point incidences of each cell, from its own rows.
    let block = grid.len() * replicates;
    let cell_arms = |c: usize, range: &std::ops::Range<usize>| -> Result<CellArms> {
        let rows = range.clone();
        let cell_time = &time[rows.clone()];
        let cell_status = &status_col[rows.clone()];
        let point = if cell_status.contains(&cause) {
            let cell_codes = cell_status
                .iter()
                .copied()
                .max()
                .unwrap_or(0)
                .max(1)
                .unsigned_abs();
            let group: Vec<u32> = exposed[rows.clone()]
                .iter()
                .map(|&e| u32::from(e))
                .collect();
            let cell = SurvData::builder(cell_time, cell_status)
                .n_codes(cell_codes)
                .case_weights(CaseWeights::new(&stacked.weight[rows.clone()])?)
                .build()?;
            let curves = estimate(&cell, Some(&group), &AalenJohansenOptions::default())?;
            let column = curves
                .causes
                .binary_search(&opts.cause)
                .map_err(|_| Error::out_of_range("the cause is outside the status codes"))?;
            let cif = &curves.cif[column];
            grid.iter()
                .map(|&age| {
                    [
                        incidence_at(&curves, cif, 1, age),
                        incidence_at(&curves, cif, 0, age),
                    ]
                })
                .collect()
        } else {
            vec![[None, None]; grid.len()]
        };
        let draws = estimable[c].then(|| {
            let arm = |values: &[f64]| -> Vec<Vec<f64>> {
                (0..grid.len())
                    .map(|a| {
                        values[c * block + a * replicates..c * block + (a + 1) * replicates]
                            .to_vec()
                    })
                    .collect()
            };
            [arm(&on), arm(&off)]
        });
        Ok(CellArms { point, draws, rows })
    };
    let arms: Vec<Result<CellArms>> = stacked
        .windows
        .par_iter()
        .enumerate()
        .map(|(c, (_, range))| cell_arms(c, range))
        .collect();
    let mut cells: HashMap<Key, CellArms> = HashMap::new();
    for ((key, _), arms) in stacked.windows.iter().zip(arms) {
        cells.insert(*key, arms?);
    }

    let horizon = |level: u32| -> Option<f64> {
        let cell = cells.get(&(level, None))?;
        let rows: Vec<u32> = cell
            .rows
            .clone()
            .map(|r| u32::try_from(r).unwrap_or(u32::MAX))
            .collect();
        arm_horizon(&stacked_data, &exposed, &rows, true)
            .zip(arm_horizon(&stacked_data, &exposed, &rows, false))
            .map(|(a, b)| a.min(b))
    };
    let events = |level: u32, age: f64| -> [usize; 2] {
        let mut out = [0, 0];
        if let Some(cell) = cells.get(&(level, None)) {
            for r in cell.rows.clone() {
                if status_col[r] == cause && time[r] <= age {
                    out[usize::from(!exposed[r])] += 1;
                }
            }
        }
        out
    };
    let arm = |key: Key, age: usize, side: usize| -> Replicated {
        cells
            .get(&key)
            .map_or_else(Replicated::undefined, |cell| cell.arm(age, side))
    };
    let weighted = |terms: &[(f64, Replicated)]| -> Result<Replicated> {
        let refs: Vec<(f64, &Replicated)> = terms.iter().map(|(w, e)| (*w, e)).collect();
        Ok(Replicated::weighted_sum(&refs)?)
    };

    let reference = opts.reference;
    let reference_horizon = horizon(reference);
    let p_reference = shares.get(&reference);
    let mut rows = Vec::new();
    for &level in &levels {
        let level_horizon = horizon(level);
        let whole = &cells[&(level, None)];
        for (index, &age) in grid.iter().enumerate() {
            let [Some(exposed_value), Some(comparator_value)] = whole.point[index] else {
                continue;
            };
            if level_horizon.is_none_or(|h| age > h) {
                continue;
            }
            let base = cells.get(&(reference, None));
            let compared = level != reference
                && reference_horizon.is_some_and(|h| age <= h)
                && base.is_some_and(|b| b.point[index].iter().all(Option::is_some));
            let difference = whole.arm(index, 0).difference(&whole.arm(index, 1))?;
            let risk_ratio = whole.arm(index, 0).ratio(&whole.arm(index, 1))?;
            let undefined = Replicated::undefined;
            let (mut own_mix, mut standardised, mut standardised_ratio) =
                (undefined(), undefined(), undefined());
            let (mut gap, mut case_mix_part, mut within, mut share) =
                (undefined(), undefined(), undefined(), undefined());
            let (mut to_reference, mut moved_to_reference) = (undefined(), undefined());
            let standardise = shares.contains_key(&level) && p_reference.is_some();
            let p_level = shares.get(&level);
            let p_of = |p: Option<&BTreeMap<Group, f64>>, g: Group| {
                p.and_then(|p| p.get(&g)).copied().unwrap_or(0.0)
            };
            let reference_groups: Vec<Group> =
                p_reference.map_or_else(Vec::new, |p| p.keys().copied().collect());
            let mut d_level = Vec::new();
            if standardise {
                let mut exposed_terms = Vec::new();
                let mut comparator_terms = Vec::new();
                for &g in &reference_groups {
                    let e = arm((level, Some(g)), index, 0);
                    let c = arm((level, Some(g)), index, 1);
                    d_level.push(e.difference(&c)?);
                    exposed_terms.push((p_of(p_reference, g), e));
                    comparator_terms.push((p_of(p_reference, g), c));
                }
                own_mix = weighted(
                    &reference_groups
                        .iter()
                        .zip(&d_level)
                        .map(|(&g, d)| (p_of(p_level, g), d.clone()))
                        .collect::<Vec<_>>(),
                )?;
                standardised = weighted(
                    &reference_groups
                        .iter()
                        .zip(&d_level)
                        .map(|(&g, d)| (p_of(p_reference, g), d.clone()))
                        .collect::<Vec<_>>(),
                )?;
                standardised_ratio =
                    weighted(&exposed_terms)?.ratio(&weighted(&comparator_terms)?)?;
            }
            let base_ratio = base.map_or_else(undefined, |b| {
                b.arm(index, 0).ratio(&b.arm(index, 1)).unwrap_or_default()
            });
            if compared {
                to_reference = risk_ratio.ratio(&base_ratio)?;
                moved_to_reference = standardised_ratio.ratio(&base_ratio)?;
            }
            if compared && standardise {
                let mut d_reference = Vec::new();
                for &g in &reference_groups {
                    let e = arm((reference, Some(g)), index, 0);
                    let c = arm((reference, Some(g)), index, 1);
                    d_reference.push(e.difference(&c)?);
                }
                let reference_own = weighted(
                    &reference_groups
                        .iter()
                        .zip(&d_reference)
                        .map(|(&g, d)| (p_of(p_reference, g), d.clone()))
                        .collect::<Vec<_>>(),
                )?;
                gap = own_mix.difference(&reference_own)?;
                case_mix_part = weighted(
                    &reference_groups
                        .iter()
                        .zip(&d_reference)
                        .map(|(&g, d)| (p_of(p_level, g) - p_of(p_reference, g), d.clone()))
                        .collect::<Vec<_>>(),
                )?;
                within = weighted(
                    &reference_groups
                        .iter()
                        .zip(d_level.iter().zip(&d_reference))
                        .map(|(&g, (dl, dr))| Ok((p_of(p_level, g), dl.difference(dr)?)))
                        .collect::<Result<Vec<_>>>()?,
                )?;
                share = case_mix_part.share(&gap)?;
            }
            let mut n_arm = [0, 0];
            for r in whole.rows.clone() {
                n_arm[usize::from(!exposed[r])] += 1;
            }
            rows.push(CaseMixRow {
                level,
                age,
                status: status[&level],
                n: n_arm,
                events: events(level, age),
                reference_events: events(reference, age),
                incidence: [exposed_value, comparator_value],
                difference,
                risk_ratio,
                own_mix_difference: own_mix,
                standardised_difference: standardised,
                standardised_risk_ratio: standardised_ratio,
                gap,
                case_mix: case_mix_part,
                within_group: within,
                case_mix_share: share,
                ratio_to_reference: to_reference,
                standardised_ratio_to_reference: moved_to_reference,
            });
        }
    }
    Ok(CaseMix { rows, groups })
}

#[cfg(test)]
mod tests {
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
                (0, Group::Kept(0)),
                (1, Group::Kept(1)),
                (2, Group::Pooled),
                (3, Group::Pooled)
            ]
        );
        let even = BTreeMap::from([(0, BTreeMap::from([(0, 30), (1, 30)]))]);
        assert_eq!(
            pooled_groups(&even, 20),
            [(0, Group::Kept(0)), (1, Group::Kept(1))]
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
