//! The engine forms of [`case_mix`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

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
/// arms, and a person without a level is left out. Within level $k$ and
/// stratum $s$ of the matching, an exposed person has weight 1 and a
/// comparator $n_{E,k}(s) / n_{C,k}(s)$, where $n_{E,k}(s)$ and $n_{C,k}(s)$
/// count the exposed and the comparators, so the comparators of a level are
/// standardised to its exposed; a comparator in a stratum without exposed of
/// the level has weight 0.
///
/// **Arms.** $F_{E,k}(t)$ and $F_{C,k}(t)$ are the weighted Aalen-Johansen
/// cumulative incidences of the cause by $t$ in the two arms
/// ([`AalenJohansen::fit_data`](crate::AalenJohansen::fit_data)), each read as the last step at or before
/// $t$. The difference and the ratio are
///
/// $$
/// RD_k = F_{E,k} - F_{C,k}, \qquad RR_k = \frac{F_{E,k}}{F_{C,k}} .
/// $$
///
/// **Groups.** Within level $k$ and pooled group $g$ of the mix, the exposed
/// of the group have weight 1 and a comparator of the level in stratum $s$
/// the weight $n_{E,k,g}(s) / n_{C,k}(s)$, so the comparators follow the group's
/// exposed over the strata. The same estimator gives $F_{E,k,g}$, $F_{C,k,g}$ and
/// the group's difference $d_{k,g} = F_{E,k,g} - F_{C,k,g}$.
///
/// **Standardisation and decomposition.** With $p_{k,g}$ the share of the
/// exposed of level $k$ in group $g$, the effect at the level's own mix is
/// $E_k = \sum_g p_{k,g}\thinspace d_{k,g}$ and at the mix of the reference level $r$
/// it is $E^\ast_k = \sum_g p_{r,g}\thinspace d_{k,g}$. The gap $E_k - E_r$ is the sum of
///
/// $$
/// \begin{aligned}
/// \text{case mix} &= \sum_g (p_{k,g} - p_{r,g})\thinspace d_{r,g} \cr
/// \text{within} &= \sum_g p_{k,g}\thinspace (d_{k,g} - d_{r,g})
/// \end{aligned}
/// $$
///
/// the difference in composition at the reference's group differences and the
/// difference in group differences at the level's composition, a Kitagawa
/// split \[1\]. The case-mix share is the case-mix part over the gap. On the
/// ratio scale the result gives $RR_k / RR_r$ and the standardised ratio
/// $RR^\ast_k / RR_r$, with
///
/// $$
/// RR^\ast_k = \frac{\sum_g p_{r,g}\thinspace F_{E,k,g}}{\sum_g p_{r,g}\thinspace F_{C,k,g}} .
/// $$
///
/// The sums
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
/// [`cell_risk_differences`](crate::engine::aalen_johansen::cell_risk_differences), where both arms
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
/// [`AalenJohansen::fit_data`](crate::AalenJohansen::fit_data) and [`bootstrap`](super::bootstrap).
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
        .weights(CaseWeights::new(&stacked.weight)?)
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
                .weights(CaseWeights::new(&stacked.weight[rows.clone()])?)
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
