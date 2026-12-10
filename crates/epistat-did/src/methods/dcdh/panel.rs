//! The sample rules of `did_multiplegt_main`: which rows and groups enter,
//! the baseline treatment, the first-switch date, the missing-data
//! conventions and the balanced grid of groups and periods.

use crate::error::Error;

use super::{Dcdh, SwitchingPanel};
use epistat_kernels::math;

/// Not available, as R's `NA`. Every quantity that R stores with `NA` is NaN
/// here, so that sums with `na.rm = TRUE` skip the same terms.
pub(super) const NA: f64 = f64::NAN;

/// The balanced grid of the groups that remain and the periods $t_{\min}, \dots, t_{\max}$
/// (ranks of the distinct input periods, from 1), with the group-level
/// variables of the estimator.
pub(super) struct Panel {
    /// Input identifiers of the groups in the grid, increasing.
    pub group_ids: Vec<i64>,
    /// Input identifiers of all groups counted in `n_groups`, increasing.
    pub counted_ids: Vec<i64>,
    /// `G`, the number of groups after the baseline rule, which divides every
    /// estimate.
    pub n_groups: f64,
    pub t_min: i64,
    pub t_max: i64,
    /// Number of periods in the grid.
    pub nt: usize,
    /// The input period of each rank, `times[rank - 1]`.
    pub times: Vec<i64>,
    /// Outcome and treatment of each cell, NaN where missing or filled in.
    /// With `trends_lin` the outcome is its first difference.
    pub y: Vec<f64>,
    pub d: Vec<f64>,
    /// The outcome in levels, as `outcome_non_diff_XX`.
    pub y_level: Vec<f64>,
    /// The treatment that defines the switchers' cohorts: the treatment
    /// itself, or with `continuous` the indicator of having switched times
    /// the direction of the switch, as the package recodes it.
    pub d_cohort: Vec<f64>,
    /// The baseline that groups are compared within: $D_{g,1}$, or 0 for every
    /// group with `continuous`.
    pub base_value: Vec<f64>,
    /// The controls that `continuous` adds: `(rank, power)` of each, after
    /// the user's controls.
    pub generated: Vec<(i64, i32)>,
    /// $N_{g,t}$: the weight where outcome and treatment are both observed, else 0.
    pub n_gt: Vec<f64>,
    /// Sampling weight of the cell, NaN for a cell the balancing filled in.
    pub weight: Vec<f64>,
    /// Whether the treatment has differed from the baseline by this row
    /// (1 or 0), NaN for a filled cell.
    pub ever_change: Vec<f64>,
    /// Controls of each cell, `controls[k][cell]`, NaN for a filled cell.
    pub controls: Vec<Vec<f64>>,
    /// Group variables.
    pub d_sq: Vec<f64>,
    pub f_g: Vec<i64>,
    pub t_g: Vec<i64>,
    /// 1 for a switcher in, 0 for a switcher out, NaN otherwise.
    pub s_g: Vec<f64>,
    pub l_g: Vec<i64>,
    /// Number of placebos the group allows, `None` where $F_g \lt 3$.
    pub l_g_placebo: Vec<Option<i64>>,
    /// Index of the baseline $D_{g,1}$ and the stratum.
    pub base_id: Vec<usize>,
    pub n_base: usize,
    /// Index of $D_{g,1}$ alone, the baseline levels of the controls.
    pub level: Vec<usize>,
    pub n_level: usize,
    /// Index of $(D_{g,1}, F_g, D_{g,F_g})$ and the stratum, the switchers'
    /// cohorts.
    pub cohort_id: Vec<usize>,
    pub n_cohort: usize,
    /// Cluster index of each group, `None` without clustering.
    pub cluster: Option<Vec<usize>>,
    pub n_cluster: usize,
}

impl Panel {
    pub fn n_grid_groups(&self) -> usize {
        self.group_ids.len()
    }

    pub fn time_of(&self, tp: usize) -> i64 {
        self.t_min + i64::try_from(tp).expect("period index fits i64")
    }
}

/// One input row after validation, with the period as a rank.
#[derive(Clone)]
struct Row {
    group: usize,
    rank: i64,
    y: f64,
    y_level: f64,
    d: f64,
    weight: f64,
    controls: Vec<f64>,
}

pub(super) fn key(value: f64) -> u64 {
    // R groups by value, for which -0 and 0 are equal.
    (value + 0.0).to_bits()
}

/// Dense indices of the distinct keys, in increasing order of the keys.
pub(super) fn index_of<K: Ord + Clone>(keys: &[K]) -> (Vec<usize>, usize) {
    let mut sorted: Vec<(K, usize)> = keys.iter().cloned().zip(0..).collect();
    sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let mut index = vec![0; keys.len()];
    let mut distinct = 0;
    for (k, (key, at)) in sorted.iter().enumerate() {
        if k > 0 && *key != sorted[k - 1].0 {
            distinct += 1;
        }
        index[*at] = distinct;
    }
    (index, if keys.is_empty() { 0 } else { distinct + 1 })
}

pub(super) fn ordered(x: f64) -> i64 {
    // A total order on finite values for use as a sort key.
    let bits = key(x).cast_signed();
    if bits < 0 { bits ^ i64::MAX } else { bits }
}

#[expect(
    clippy::too_many_lines,
    reason = "the sample rules of did_multiplegt_main, in R's order"
)]
pub(super) fn prepare(data: &SwitchingPanel<'_>, options: &Dcdh) -> Result<Panel, Error> {
    let n = data.len();
    let n_controls = data.controls().map_or(0, |x| x.ncols());
    let clustered = data.clusters().is_some();
    let unit = data.unit();
    let time = |i: usize| data.period()[i];

    // The rows are sorted by group and then period, so each group is a run
    // of rows. Groups whose treatment or outcome is never observed are
    // dropped. The stratum and the cluster are constant within a group by
    // the panel's checks, and are read from its first row.
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut run_start = 0;
    for i in 1..=n {
        if i == n || unit[i] != unit[run_start] {
            let rows = run_start..i;
            let seen_d = rows.clone().any(|j| data.treatment()[j].is_some());
            let seen_y = rows.clone().any(|j| data.outcome()[j].is_some());
            if seen_d && seen_y {
                runs.push((run_start, i));
            }
            run_start = i;
        }
    }
    let ids: Vec<i64> = runs
        .iter()
        .map(|&(start, _)| i64::from(unit[start]))
        .collect();
    let stratum: Vec<i64> = runs
        .iter()
        .map(|&(start, _)| data.strata().map_or(0, |s| i64::from(s[start])))
        .collect();
    let cluster_of: Vec<Option<i64>> = runs
        .iter()
        .map(|&(start, _)| data.clusters().map(|c| i64::from(c[start])))
        .collect();
    let ng = ids.len();

    // Period ranks over the rows that remain.
    let mut times: Vec<i64> = runs
        .iter()
        .flat_map(|&(start, end)| (start..end).map(time))
        .collect();
    times.sort_unstable();
    times.dedup();
    if times.is_empty() {
        return Err(Error::NoEffect);
    }
    let rank_of = |t: i64| {
        let at = times.binary_search(&t).expect("a period of a kept row");
        i64::try_from(at).expect("rank fits i64") + 1
    };

    let mut rows: Vec<Row> = Vec::with_capacity(runs.iter().map(|&(start, end)| end - start).sum());
    for (g, &(start, end)) in runs.iter().enumerate() {
        rows.extend((start..end).map(|i| {
            Row {
                group: g,
                rank: rank_of(time(i)),
                y: data.outcome()[i].unwrap_or(NA),
                y_level: NA,
                d: data.treatment()[i].unwrap_or(NA),
                weight: data.weight(i),
                controls: data
                    .controls()
                    .map_or_else(Vec::new, |x| (0..n_controls).map(|k| x[(i, k)]).collect()),
            }
        }));
    }

    // Per group: first and last period with a treatment, first period with an
    // outcome, and the first period with a missing treatment after that.
    let mut min_d = vec![i64::MAX; ng];
    let mut max_d = vec![i64::MIN; ng];
    let mut min_y = vec![i64::MAX; ng];
    for r in &rows {
        if !r.d.is_nan() {
            min_d[r.group] = min_d[r.group].min(r.rank);
            max_d[r.group] = max_d[r.group].max(r.rank);
        }
        if !r.y.is_nan() {
            min_y[r.group] = min_y[r.group].min(r.rank);
        }
    }
    let mut min_d_miss_after_y: Vec<Option<i64>> = vec![None; ng];
    for r in &rows {
        if r.d.is_nan() && r.rank >= min_y[r.group] {
            let slot = &mut min_d_miss_after_y[r.group];
            *slot = Some(slot.map_or(r.rank, |m| m.min(r.rank)));
        }
    }

    // The baseline treatment: the first observed one.
    let mut d_sq = vec![NA; ng];
    for r in &rows {
        if r.rank == min_d[r.group] {
            d_sq[r.group] = r.d;
        }
    }

    // A group whose treatment has been both above and below its baseline
    // loses its rows from the period when the second of the two first happens.
    if !options.dont_drop_larger_lower {
        let mut up = vec![false; ng];
        let mut down = vec![false; ng];
        rows.retain(|r| {
            if !r.d.is_nan() {
                let diff = r.d - d_sq[r.group];
                up[r.group] |= diff > 0.0;
                down[r.group] |= diff < 0.0;
            }
            !(up[r.group] && down[r.group])
        });
    }

    // Whether the treatment has changed by each row, and the first period of
    // a change, 0 for none.
    let mut ever: Vec<bool> = Vec::with_capacity(rows.len());
    let mut f_g = vec![0_i64; ng];
    {
        let mut changed = vec![false; ng];
        for r in &rows {
            let g = r.group;
            let now = !r.d.is_nan() && (r.d - d_sq[g]).abs() > 0.0;
            if now && !changed[g] {
                f_g[g] = r.rank;
            }
            changed[g] |= now;
            ever.push(changed[g]);
        }
    }

    // Baseline levels, and baseline-by-stratum cells whose groups all share
    // one first-switch date, are dropped. R takes the standard deviation of
    // F_g over the rows of the cell, so a cell of one row goes too.
    // With `continuous` every group has the baseline 0 from here on, for the
    // comparisons; the switching direction keeps the original one.
    let continuous = options.continuous.is_some();
    let base_of = |g: usize| if continuous { 0.0 } else { d_sq[g] };
    let base_key = |g: usize| (ordered(base_of(g)), stratum[g]);
    let (cell_of, n_cells) = index_of(&(0..ng).map(base_key).collect::<Vec<_>>());
    let mut first_f: Vec<Option<i64>> = vec![None; n_cells];
    let mut mixed = vec![false; n_cells];
    let mut cell_rows = vec![0_usize; n_cells];
    for r in &rows {
        let c = cell_of[r.group];
        match first_f[c] {
            None => first_f[c] = Some(f_g[r.group]),
            Some(first) => mixed[c] |= first != f_g[r.group],
        }
        cell_rows[c] += 1;
    }
    let keep_row: Vec<bool> = rows
        .iter()
        .map(|r| {
            let c = cell_of[r.group];
            mixed[c] && cell_rows[c] > 1
        })
        .collect();
    let mut kept_rows = Vec::with_capacity(rows.len());
    let mut kept_ever = Vec::with_capacity(rows.len());
    for ((r, e), k) in rows.into_iter().zip(ever).zip(keep_row) {
        if k {
            kept_rows.push(r);
            kept_ever.push(e);
        }
    }
    let mut rows = kept_rows;
    let mut ever = kept_ever;
    let mut counted = vec![false; ng];
    for r in &rows {
        counted[r.group] = true;
    }
    let n_groups = counted.iter().filter(|&&c| c).count();
    if n_groups == 0 {
        return Err(Error::NoEffect);
    }
    let counted_ids: Vec<i64> = (0..ng).filter(|&g| counted[g]).map(|g| ids[g]).collect();

    // Periods without a group of the same baseline and stratum whose
    // treatment has not changed are dropped for that baseline and stratum.
    // The rows of a group are a run; the groups are taken a cell at a time,
    // with one flag per period that is cleared after the cell.
    let mut group_rows = vec![(0, 0); ng];
    for (k, r) in rows.iter().enumerate() {
        if k == 0 || rows[k - 1].group != r.group {
            group_rows[r.group].0 = k;
        }
        group_rows[r.group].1 = k + 1;
    }
    let mut cell_start = vec![0_usize; n_cells + 1];
    for &c in &cell_of {
        cell_start[c + 1] += 1;
    }
    for c in 0..n_cells {
        cell_start[c + 1] += cell_start[c];
    }
    let mut by_cell = vec![0_usize; ng];
    {
        let mut next = cell_start.clone();
        for (g, &c) in cell_of.iter().enumerate() {
            by_cell[next[c]] = g;
            next[c] += 1;
        }
    }
    let period = |r: &Row| usize::try_from(r.rank - 1).expect("ranks start at 1");
    let mut has_control = vec![false; times.len()];
    let mut keep_row = vec![false; rows.len()];
    for c in 0..n_cells {
        let groups = &by_cell[cell_start[c]..cell_start[c + 1]];
        let cell_rows = || {
            groups
                .iter()
                .flat_map(|&g| group_rows[g].0..group_rows[g].1)
        };
        for k in cell_rows() {
            has_control[period(&rows[k])] |= !ever[k];
        }
        for k in cell_rows() {
            keep_row[k] = has_control[period(&rows[k])];
        }
        for k in cell_rows() {
            has_control[period(&rows[k])] = false;
        }
    }
    let mut kept_rows = Vec::with_capacity(rows.len());
    let mut kept_ever = Vec::with_capacity(rows.len());
    for ((r, e), k) in rows.into_iter().zip(ever).zip(keep_row) {
        if k {
            kept_rows.push(r);
            kept_ever.push(e);
        }
    }
    rows = kept_rows;
    ever = kept_ever;
    let mut t_min = rows.iter().map(|r| r.rank).min().ok_or(Error::NoEffect)?;
    let t_max = rows.iter().map(|r| r.rank).max().ok_or(Error::NoEffect)?;
    {
        let mut present = vec![false; usize::try_from(t_max - t_min + 1).expect("periods")];
        for r in &rows {
            present[usize::try_from(r.rank - t_min).expect("rank")] = true;
        }
        if present.iter().any(|&p| !p) {
            return Err(Error::EmptyPeriod);
        }
    }
    let never_f = t_max + 1;
    for f in &mut f_g {
        if *f == 0 {
            *f = never_f;
        }
    }

    // Missing treatments and outcomes.
    if options.drop_if_d_miss_before_first_switch {
        for r in &mut rows {
            if let Some(m) = min_d_miss_after_y[r.group]
                && m < f_g[r.group]
                && r.rank >= m
            {
                r.y = NA;
            }
        }
    }
    let mut last_before = vec![i64::MIN; ng];
    for r in &rows {
        if r.rank < f_g[r.group] && !r.d.is_nan() {
            last_before[r.group] = last_before[r.group].max(r.rank);
        }
    }
    for r in &mut rows {
        let g = r.group;
        if r.rank < min_d[g] {
            r.y = NA;
        }
        if f_g[g] < never_f && r.d.is_nan() && r.rank < last_before[g] && r.rank > min_d[g] {
            r.d = d_sq[g];
        }
        if f_g[g] < never_f && r.rank > last_before[g] && last_before[g] < f_g[g] - 1 {
            r.y = NA;
        }
    }
    let mut trunc: Vec<Option<i64>> = vec![None; ng];
    for g in 0..ng {
        if f_g[g] < never_f && last_before[g] < f_g[g] - 1 {
            trunc[g] = Some(last_before[g] + 1);
            f_g[g] = never_f;
        }
    }
    let mut d_at_f = vec![NA; ng];
    for r in &rows {
        if r.rank == f_g[r.group] {
            d_at_f[r.group] = r.d;
        }
    }
    for r in &mut rows {
        let g = r.group;
        if f_g[g] < never_f && r.d.is_nan() && r.rank > f_g[g] && last_before[g] == f_g[g] - 1 {
            r.d = d_at_f[g];
        }
        if f_g[g] == never_f && r.d.is_nan() && r.rank > min_d[g] && r.rank < max_d[g] {
            r.d = d_sq[g];
        }
        if f_g[g] == never_f && r.rank > max_d[g] {
            r.y = NA;
        }
    }
    for g in 0..ng {
        if f_g[g] == never_f {
            trunc[g] = Some(max_d[g] + 1);
        }
    }
    for r in &mut rows {
        r.y_level = r.y;
    }

    // `trends_lin`: groups that switch in the second period go, the outcome
    // and the controls become first differences, and the first period goes.
    // The differences are between consecutive periods; a period missing from
    // a group's rows leaves the next difference missing.
    if options.trends_lin {
        let mut kept_rows = Vec::with_capacity(rows.len());
        let mut kept_ever = Vec::with_capacity(rows.len());
        for (r, e) in rows.into_iter().zip(ever) {
            if f_g[r.group] != 2 {
                kept_rows.push(r);
                kept_ever.push(e);
            }
        }
        let mut diffed: Vec<(f64, Vec<f64>)> = Vec::with_capacity(kept_rows.len());
        for (i, r) in kept_rows.iter().enumerate() {
            let prev = (i > 0)
                .then(|| &kept_rows[i - 1])
                .filter(|p| p.group == r.group && p.rank == r.rank - 1);
            diffed.push(match prev {
                Some(p) => (
                    r.y - p.y,
                    r.controls
                        .iter()
                        .zip(&p.controls)
                        .map(|(a, b)| a - b)
                        .collect(),
                ),
                None => (NA, vec![NA; n_controls]),
            });
        }
        rows = Vec::with_capacity(kept_rows.len());
        ever = Vec::with_capacity(kept_rows.len());
        for ((mut r, e), (y, x)) in kept_rows.into_iter().zip(kept_ever).zip(diffed) {
            if r.rank != 1 {
                r.y = y;
                r.controls = x;
                rows.push(r);
                ever.push(e);
            }
        }
        t_min = rows.iter().map(|r| r.rank).min().ok_or(Error::NoEffect)?;
    }

    // The balanced grid of the groups that still have rows.
    let mut in_grid = vec![false; ng];
    for r in &rows {
        in_grid[r.group] = true;
    }
    let nt = usize::try_from(t_max - t_min + 1).expect("periods");
    let grid_groups: Vec<usize> = (0..ng).filter(|&g| in_grid[g]).collect();
    let mut grid_pos = vec![usize::MAX; ng];
    for (i, &g) in grid_groups.iter().enumerate() {
        grid_pos[g] = i;
    }
    let gn = grid_groups.len();
    let cells = gn * nt;
    let mut y = vec![NA; cells];
    let mut y_level = vec![NA; cells];
    let mut d = vec![NA; cells];
    let mut weight = vec![NA; cells];
    let mut ever_change = vec![NA; cells];
    let mut controls = vec![vec![NA; cells]; n_controls];
    let mut filled = vec![true; cells];
    for (r, &e) in rows.iter().zip(&ever) {
        let c = grid_pos[r.group] * nt + usize::try_from(r.rank - t_min).expect("rank");
        y[c] = r.y;
        y_level[c] = r.y_level;
        d[c] = r.d;
        weight[c] = r.weight;
        ever_change[c] = if e { 1.0 } else { 0.0 };
        for (k, x) in r.controls.iter().enumerate() {
            controls[k][c] = *x;
        }
        filled[c] = false;
    }
    let n_gt: Vec<f64> = (0..cells)
        .map(|c| {
            if y[c].is_nan() || d[c].is_nan() {
                0.0
            } else {
                weight[c]
            }
        })
        .collect();

    // T_g: the last period in which the group's baseline-and-stratum cell
    // still has a control, from the truncated first-switch dates. A filled
    // cell enters with F_g itself, as in R, where the balancing leaves the
    // truncation date missing.
    let gd_sq: Vec<f64> = grid_groups.iter().map(|&g| d_sq[g]).collect();
    let gstratum: Vec<i64> = grid_groups.iter().map(|&g| stratum[g]).collect();
    let gf: Vec<i64> = grid_groups.iter().map(|&g| f_g[g]).collect();
    let (base_id, n_base) = index_of(&grid_groups.iter().map(|&g| base_key(g)).collect::<Vec<_>>());
    let mut base_max = vec![i64::MIN; n_base];
    for i in 0..gn {
        let g = grid_groups[i];
        let truncated = trunc[g].map_or(f_g[g], |t| f_g[g].min(t));
        for tp in 0..nt {
            let v = if filled[i * nt + tp] {
                f_g[g]
            } else {
                truncated
            };
            base_max[base_id[i]] = base_max[base_id[i]].max(v);
        }
    }
    let t_g: Vec<i64> = (0..gn).map(|i| base_max[base_id[i]] - 1).collect();

    // S_g from the mean treatment between F_g and T_g. A switcher whose mean
    // equals its baseline is neither a switcher in nor out and is dropped.
    let mut s_g = vec![NA; gn];
    let mut drop = vec![false; gn];
    for i in 0..gn {
        let (mut sum, mut count) = (0.0, 0.0);
        for tp in 0..nt {
            let t = t_min + i64::try_from(tp).expect("period");
            let c = i * nt + tp;
            if t >= gf[i] && t <= t_g[i] && !d[c].is_nan() {
                sum += d[c];
                count += 1.0;
            }
        }
        let avg = sum / count;
        if !avg.is_nan() && avg == gd_sq[i] && gf[i] != t_g[i] + 1 {
            drop[i] = true;
        }
        if gf[i] != never_f && !avg.is_nan() {
            s_g[i] = if avg > gd_sq[i] { 1.0 } else { 0.0 };
        }
    }
    let keep_idx: Vec<usize> = (0..gn).filter(|&i| !drop[i]).collect();
    Ok(finish(
        &Subset {
            keep: &keep_idx,
            nt,
            y: &y,
            y_level: &y_level,
            d: &d,
            n_gt: &n_gt,
            weight: &weight,
            ever_change: &ever_change,
            controls: &controls,
        },
        &Groups {
            ids: grid_groups.iter().map(|&g| ids[g]).collect(),
            d_sq: gd_sq,
            stratum: gstratum,
            f_g: gf,
            t_g,
            s_g,
            cluster: grid_groups.iter().map(|&g| cluster_of[g]).collect(),
        },
        counted_ids,
        n_groups,
        (t_min, t_max),
        times,
        clustered,
        options,
    ))
}

struct Subset<'a> {
    keep: &'a [usize],
    nt: usize,
    y: &'a [f64],
    y_level: &'a [f64],
    d: &'a [f64],
    n_gt: &'a [f64],
    weight: &'a [f64],
    ever_change: &'a [f64],
    controls: &'a [Vec<f64>],
}

struct Groups {
    ids: Vec<i64>,
    d_sq: Vec<f64>,
    stratum: Vec<i64>,
    f_g: Vec<i64>,
    t_g: Vec<i64>,
    s_g: Vec<f64>,
    cluster: Vec<Option<i64>>,
}

fn take(values: &[f64], keep: &[usize], nt: usize) -> Vec<f64> {
    keep.iter()
        .flat_map(|&i| values[i * nt..(i + 1) * nt].iter().copied())
        .collect()
}

/// The group variables that follow $S_g$, on the groups that remain.
#[expect(
    clippy::too_many_arguments,
    reason = "the state of did_multiplegt_main at this point"
)]
#[expect(
    clippy::too_many_lines,
    reason = "the steps of did_multiplegt_main after S_g, in R's order"
)]
fn finish(
    sub: &Subset<'_>,
    groups: &Groups,
    counted_ids: Vec<i64>,
    n_groups: usize,
    (t_min, t_max): (i64, i64),
    times: Vec<i64>,
    clustered: bool,
    options: &Dcdh,
) -> Panel {
    let &Subset {
        keep,
        nt,
        y,
        y_level,
        d,
        n_gt,
        weight,
        ever_change,
        controls,
    } = sub;
    let y = take(y, keep, nt);
    let y_level = take(y_level, keep, nt);
    let d = take(d, keep, nt);
    let n_gt = take(n_gt, keep, nt);
    let weight = take(weight, keep, nt);
    let ever_change = take(ever_change, keep, nt);
    let mut controls: Vec<Vec<f64>> = controls.iter().map(|x| take(x, keep, nt)).collect();
    let pick = |v: &[i64]| keep.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let pickf = |v: &[f64]| keep.iter().map(|&i| v[i]).collect::<Vec<_>>();
    let group_ids = pick(&groups.ids);
    let d_sq = pickf(&groups.d_sq);
    let stratum = pick(&groups.stratum);
    let f_g = pick(&groups.f_g);
    let t_g = pick(&groups.t_g);
    let s_g = pickf(&groups.s_g);
    let gn = group_ids.len();
    let never_f = t_max + 1;
    let time_of = |tp: usize| t_min + i64::try_from(tp).expect("period index fits i64");

    // With `continuous` the comparisons are within the baseline 0, the
    // cohorts use the indicator of having switched times the direction (1
    // in, -1 out, missing for a group that never switches), and the
    // controls gain the period effects times the powers of the baseline.
    let base_value: Vec<f64> = if options.continuous.is_some() {
        vec![0.0; gn]
    } else {
        d_sq.clone()
    };
    let d_cohort: Vec<f64> = if options.continuous.is_some() {
        (0..gn * nt)
            .map(|c| {
                let g = c / nt;
                let direction = if s_g[g] == 0.0 { -1.0 } else { s_g[g] };
                f64::from(u8::from(f_g[g] <= time_of(c % nt))) * direction
            })
            .collect()
    } else {
        d.clone()
    };
    let mut generated = Vec::new();
    if let Some(degree) = options.continuous {
        let degree = i32::try_from(degree).expect("degree fits i32");
        for j in t_min + 1..=t_max {
            for k in 1..=degree {
                generated.push((j, k));
                controls.push(
                    (0..gn * nt)
                        .map(|c| {
                            if weight[c].is_nan() {
                                NA
                            } else {
                                f64::from(u8::from(time_of(c % nt) >= j))
                                    * math::powi(d_sq[c / nt], k)
                            }
                        })
                        .collect(),
                );
            }
        }
    }

    // D at F_g; the baseline for a group that never switches.
    let d_fg: Vec<f64> = (0..gn)
        .map(|i| {
            let tp = f_g[i] - t_min;
            if f_g[i] <= t_max && tp >= 0 {
                let v = d_cohort[i * nt + usize::try_from(tp).expect("period")];
                if v.is_nan() && f_g[i] == never_f {
                    base_value[i]
                } else {
                    v
                }
            } else {
                base_value[i]
            }
        })
        .collect();
    let l_g: Vec<i64> = (0..gn).map(|i| t_g[i] - f_g[i] + 1).collect();
    let l_g_placebo: Vec<Option<i64>> = (0..gn)
        .map(|i| (f_g[i] >= 3).then(|| l_g[i].min(f_g[i] - 2)))
        .collect();
    let (base_id, n_base) = index_of(
        &(0..gn)
            .map(|i| (ordered(base_value[i]), stratum[i]))
            .collect::<Vec<_>>(),
    );
    let (level, n_level) = index_of(&base_value.iter().map(|&v| ordered(v)).collect::<Vec<_>>());
    let (cohort_id, n_cohort) = index_of(
        &(0..gn)
            .map(|i| (ordered(base_value[i]), f_g[i], ordered(d_fg[i]), stratum[i]))
            .collect::<Vec<_>>(),
    );
    let (cluster, n_cluster) = if clustered {
        let labels: Vec<i64> = keep
            .iter()
            .map(|&i| groups.cluster[i].expect("every row has a cluster"))
            .collect();
        let (idx, n) = index_of(&labels);
        (Some(idx), n)
    } else {
        (None, 0)
    };
    Panel {
        group_ids,
        counted_ids,
        n_groups: n_groups as f64,
        t_min,
        t_max,
        nt,
        times,
        y,
        d,
        y_level,
        d_cohort,
        base_value,
        generated,
        n_gt,
        weight,
        ever_change,
        controls,
        d_sq,
        f_g,
        t_g,
        s_g,
        l_g,
        l_g_placebo,
        base_id,
        n_base,
        level,
        n_level,
        cohort_id,
        n_cohort,
        cluster,
        n_cluster,
    }
}
