//! The sums of squares of the influence without the influence itself.
//!
//! # Algorithm
//!
//! Write $w_g$ for the weight of cluster $g$ at risk in each state. With
//! $B = I + H$ and $R$ the risk-set terms of a time, every cluster makes the
//! same linear step
//!
//! $$
//! A \leftarrow A + \delta U, \qquad U \leftarrow U B + w R, \qquad
//! C_{jk} \leftarrow C_{jk} - w_j\thinspace n_{jk} / Y_j^2,
//! $$
//!
//! and differs from the others only where one of its rows enters, leaves or
//! moves. The sums over the clusters of the products of $U$, $A$, $C$ and $w$
//! therefore follow the same step without the clusters, in
//! $O(\text{states}^3)$ per time, and change by a term of one cluster where
//! that cluster has such a row. The sums of squares the variance needs are on
//! their diagonals.
//!
//! The term of a cluster needs its own $U$, $A$ and $C$ at that time. They are
//! carried from its row before over the product of the steps between, which is
//! kept for runs of 16, 256, ... steps, so that a row costs
//! $O(\text{states}^2 \log \text{times})$. The time is
//! $O(\text{rows} \log \text{times} + \text{times})$ for a fixed number of states,
//! where the recursion over the clusters takes their product.
//!
//! # Rounding
//!
//! The sums of products are not the sums of squares of rounded values, so a
//! standard error differs from the one of the recursion in its last digits. A
//! state that everyone at risk leaves at once has no influence left from
//! before, which cancels only in exact arithmetic. Such a step is written as
//! what it is. The sums of $w_j w_k$ run backwards from the last time, where
//! few are at risk, so that the early risk sets leave no rounding in the late
//! ones.

use rayon::prelude::*;

use super::{NONE, Shared};

/// The steps one product covers at each level are a power of this.
const FAN: usize = 16;

/// The clusters are cut into at most this many parts, each with its own table
/// of terms. The number fixes the order of the sums.
const PARTS: usize = 16;

/// A hazard this close to 1 takes everyone at risk.
const EVERYONE: f64 = 1.0 - 1e-12;

/// A run of steps as a map of one cluster's $U$, $A$ and $C$, with its
/// weight at risk unchanged.
#[derive(Clone)]
struct Steps {
    /// $U \to U$, $w \to U$, $U \to A$ and $w \to A$, state by state.
    uu: Vec<f64>,
    wu: Vec<f64>,
    ua: Vec<f64>,
    wa: Vec<f64>,
    /// $w_j \to C_{jk}$, by transition.
    wc: Vec<f64>,
}

/// The influence of one cluster and its weight at risk.
struct Cluster {
    u: Vec<f64>,
    a: Vec<f64>,
    c: Vec<f64>,
    w: Vec<f64>,
    old: Vec<f64>,
}

/// What a row adds to its cluster before a step.
#[derive(Clone, Copy)]
enum Change {
    Enter,
    Leave,
    Move,
}

/// Where each sum of products is in a row of the table.
#[derive(Clone, Copy)]
struct Layout {
    s: usize,
    h: usize,
}

impl Layout {
    const UU: usize = 0;

    const fn au(self) -> usize {
        self.s * self.s
    }
    const fn uw(self) -> usize {
        2 * self.s * self.s
    }
    const fn aw(self) -> usize {
        3 * self.s * self.s
    }
    const fn ww(self) -> usize {
        4 * self.s * self.s
    }
    const fn aa(self) -> usize {
        5 * self.s * self.s
    }
    const fn cc(self) -> usize {
        self.aa() + self.s
    }
    const fn cw(self) -> usize {
        self.cc() + self.h
    }
    const fn len(self) -> usize {
        self.cw() + self.h
    }
}

/// `out += x m` for a row vector `x` and a square matrix `m`.
fn add_product(out: &mut [f64], x: &[f64], m: &[f64]) {
    for (&x, row) in x.iter().zip(m.chunks_exact(out.len())) {
        if x != 0.0 {
            for (out, &m) in out.iter_mut().zip(row) {
                *out += x * m;
            }
        }
    }
}

/// `out += x m` for square matrices.
fn add_matrix(out: &mut [f64], x: &[f64], m: &[f64], s: usize) {
    for (out, x) in out.chunks_exact_mut(s).zip(x.chunks_exact(s)) {
        add_product(out, x, m);
    }
}

impl Steps {
    fn zeros(s: usize, h: usize) -> Self {
        Self {
            uu: vec![0.0; s * s],
            wu: vec![0.0; s * s],
            ua: vec![0.0; s * s],
            wa: vec![0.0; s * s],
            wc: vec![0.0; h],
        }
    }

    fn identity(s: usize, h: usize) -> Self {
        let mut steps = Self::zeros(s, h);
        for j in 0..s {
            steps.uu[j * s + j] = 1.0;
        }
        steps
    }

    /// These steps and then `next`.
    fn then(&self, next: &Self, s: usize) -> Self {
        let mut out = Self {
            uu: vec![0.0; s * s],
            wu: next.wu.clone(),
            ua: self.ua.clone(),
            wa: self.wa.clone(),
            wc: self.wc.iter().zip(&next.wc).map(|(a, b)| a + b).collect(),
        };
        add_matrix(&mut out.uu, &self.uu, &next.uu, s);
        add_matrix(&mut out.wu, &self.wu, &next.uu, s);
        add_matrix(&mut out.ua, &self.uu, &next.ua, s);
        add_matrix(&mut out.wa, &self.wu, &next.ua, s);
        for (to, from) in out.wa.iter_mut().zip(&next.wa) {
            *to += from;
        }
        out
    }
}

/// The steps of the curve, one by one and in runs.
struct Timeline<'a> {
    shared: &'a Shared<'a>,
    s: usize,
    h: usize,
    /// The length of each step.
    width: Vec<f64>,
    /// Whether a state loses everyone at risk at a step, step by state.
    emptied: Vec<bool>,
    /// The products of [`FAN`] steps, of its square and so on.
    runs: Vec<Vec<Steps>>,
}

impl<'a> Timeline<'a> {
    fn new(shared: &'a Shared<'a>) -> Self {
        let (s, h) = (shared.req.states, shared.h_count);
        let times = shared.req.times;
        let mut before = shared.req.origin;
        let width = times
            .iter()
            .map(|&time| time - std::mem::replace(&mut before, time))
            .collect();
        let mut emptied = vec![false; times.len() * s];
        for i in 0..times.len() {
            for e in shared.hazards(i) {
                if e.j == e.k && -e.value >= EVERYONE {
                    emptied[i * s + e.j as usize] = true;
                }
            }
        }
        let mut timeline = Self {
            shared,
            s,
            h,
            width,
            emptied,
            runs: Vec::new(),
        };
        let first: Vec<Steps> = (0..times.len() / FAN)
            .into_par_iter()
            .map(|run| {
                let mut steps = timeline.step(run * FAN);
                for i in run * FAN + 1..(run + 1) * FAN {
                    steps = steps.then(&timeline.step(i), s);
                }
                steps
            })
            .collect();
        let mut level = first;
        while !level.is_empty() {
            let next = level
                .par_chunks_exact(FAN)
                .map(|run| {
                    let (first, rest) = run.split_first().expect("a run has steps");
                    rest.iter()
                        .fold(first.clone(), |all, next| all.then(next, s))
                })
                .collect();
            timeline.runs.push(std::mem::replace(&mut level, next));
        }
        timeline
    }

    /// Step `i` as a map.
    fn step(&self, i: usize) -> Steps {
        let s = self.s;
        let mut out = Steps::identity(s, self.h);
        for e in self.shared.hazards(i) {
            let (j, k) = (e.j as usize, e.k as usize);
            out.uu[j * s + k] += e.value;
            if j == k && self.emptied[i * s + j] {
                out.uu[j * s + j] = 0.0;
            }
        }
        for j in 0..s {
            out.ua[j * s + j] = self.width[i];
        }
        let before = self.shared.before(i);
        for e in self.shared.moves(i) {
            let (j, k) = (e.j as usize, e.k as usize);
            if !self.everyone(i, e.j, e.htemp) {
                out.wc[e.jk as usize] = -e.htemp;
            }
            if j != k {
                let q = before[j] * e.htemp;
                if !self.emptied[i * s + j] {
                    out.wu[j * s + j] += q;
                }
                out.wu[j * s + k] -= q;
            }
        }
        out
    }

    /// Whether a transition from `j` with hazard over weight at risk `htemp`
    /// takes everyone.
    fn everyone(&self, i: usize, j: u32, htemp: f64) -> bool {
        htemp * self.shared.risk(i)[j as usize] >= EVERYONE
    }

    /// Carry `z` over the steps from `from` up to `to`.
    fn carry(&self, z: &mut Cluster, from: usize, to: usize) {
        let mut at = from;
        while at < to {
            // The longest run that starts here and ends in time.
            let mut level = 0;
            let mut length = 1;
            while level < self.runs.len()
                && at.is_multiple_of(length * FAN)
                && at + length * FAN <= to
            {
                level += 1;
                length *= FAN;
            }
            if level == 0 {
                self.carry_one(z, at);
            } else {
                z.carry(&self.runs[level - 1][at / length], self.shared);
            }
            at += length;
        }
    }

    /// Carry `z` over step `i`, read from the hazards.
    fn carry_one(&self, z: &mut Cluster, i: usize) {
        let s = self.s;
        for (a, &u) in z.a.iter_mut().zip(&z.u) {
            *a += self.width[i] * u;
        }
        let hazards = self.shared.hazards(i);
        if hazards.is_empty() && self.shared.moves(i).is_empty() {
            return;
        }
        z.old.copy_from_slice(&z.u);
        for e in hazards {
            z.u[e.k as usize] += z.old[e.j as usize] * e.value;
        }
        for e in hazards {
            if e.j == e.k && self.emptied[i * s + e.j as usize] {
                let j = e.j as usize;
                z.u[j] = hazards
                    .iter()
                    .filter(|e| e.k as usize == j && e.j != e.k)
                    .map(|e| z.old[e.j as usize] * e.value)
                    .sum();
            }
        }
        let before = self.shared.before(i);
        for e in self.shared.moves(i) {
            let (j, k) = (e.j as usize, e.k as usize);
            let w = z.w[j];
            if w > 0.0 {
                if !self.everyone(i, e.j, e.htemp) {
                    z.c[e.jk as usize] -= w * e.htemp;
                }
                if j != k {
                    let q = w * before[j] * e.htemp;
                    if !self.emptied[i * s + j] {
                        z.u[j] += q;
                    }
                    z.u[k] -= q;
                }
            }
        }
    }
}

impl Cluster {
    fn new(s: usize, h: usize) -> Self {
        Self {
            u: vec![0.0; s],
            a: vec![0.0; s],
            c: vec![0.0; h],
            w: vec![0.0; s],
            old: vec![0.0; s],
        }
    }

    fn carry(&mut self, steps: &Steps, shared: &Shared<'_>) {
        add_product(&mut self.a, &self.u, &steps.ua);
        add_product(&mut self.a, &self.w, &steps.wa);
        self.old.copy_from_slice(&self.u);
        self.u.fill(0.0);
        add_product(&mut self.u, &self.old, &steps.uu);
        add_product(&mut self.u, &self.w, &steps.wu);
        for ((c, &wc), &from) in self.c.iter_mut().zip(&steps.wc).zip(shared.from_of) {
            *c += self.w[from as usize] * wc;
        }
    }

    /// Add `du`, `dc` and `dw` to the cluster and the change of its products
    /// to `sums`.
    fn change(
        &mut self,
        du: &[f64],
        dc: &[f64],
        dw: &[f64],
        sums: &mut [f64],
        at: Layout,
        from_of: &[u32],
    ) {
        let s = at.s;
        for j in 0..s {
            for k in 0..s {
                let jk = j * s + k;
                sums[Layout::UU + jk] += self.u[j] * du[k] + du[j] * (self.u[k] + du[k]);
                sums[at.au() + jk] += self.a[j] * du[k];
                sums[at.uw() + jk] += self.u[j] * dw[k] + du[j] * (self.w[k] + dw[k]);
                sums[at.aw() + jk] += self.a[j] * dw[k];
                sums[at.ww() + jk] += self.w[j] * dw[k] + dw[j] * (self.w[k] + dw[k]);
            }
        }
        for (jk, &from) in from_of.iter().enumerate() {
            let j = from as usize;
            sums[at.cc() + jk] += dc[jk] * (2.0 * self.c[jk] + dc[jk]);
            sums[at.cw() + jk] += self.c[jk] * dw[j] + dc[jk] * (self.w[j] + dw[j]);
        }
        for (value, d) in [(&mut self.u, du), (&mut self.c, dc), (&mut self.w, dw)] {
            for (value, d) in value.iter_mut().zip(d) {
                *value += d;
            }
        }
    }
}

/// The sums of squares in the order of `Shared::block`, over all the
/// clusters. The influence values of the snapshots go to `influence`.
pub(super) fn sums_of_squares(shared: &Shared<'_>, influence: &mut [f64]) -> Vec<f64> {
    let at = Layout {
        s: shared.req.states,
        h: shared.h_count,
    };
    let gaps = shared.req.times.len() + 1;
    let clusters = shared.req.n_clusters;
    let timeline = Timeline::new(shared);

    let parts = (clusters / (4 * gaps)).clamp(1, PARTS);
    let size = clusters.div_ceil(parts);
    let per_cluster = shared.req.snapshots.len() * at.s;
    let mut slices: Vec<&mut [f64]> = if per_cluster > 0 {
        influence.chunks_mut(size * per_cluster).collect()
    } else {
        (0..parts).map(|_| <&mut [f64]>::default()).collect()
    };
    let tables: Vec<Vec<f64>> = slices
        .par_iter_mut()
        .enumerate()
        .map(|(part, out)| {
            let range = part * size..((part + 1) * size).min(clusters);
            changes(shared, &timeline, range, at, out)
        })
        .collect();
    let mut tables = tables.into_iter();
    let mut table = tables.next().expect("there is at least one part");
    for other in tables {
        table
            .par_iter_mut()
            .zip(&other)
            .for_each(|(sum, value)| *sum += value);
    }
    evolve(shared, &timeline, table, at)
}

/// The changes of the sums of products before each step, over the clusters of
/// `range`.
fn changes(
    shared: &Shared<'_>,
    timeline: &Timeline<'_>,
    range: std::ops::Range<usize>,
    at: Layout,
    out: &mut [f64],
) -> Vec<f64> {
    let (process, req) = (shared.process, shared.req);
    let Layout { s, h } = at;
    let times = req.times;
    let mut table = vec![0.0f64; (times.len() + 1) * at.len()];
    let (mut du, mut dc, mut dw) = (vec![0.0; s], vec![0.0; h], vec![0.0; s]);
    let mut count = vec![0u32; s];
    let mut list: Vec<(u32, Change, u32)> = Vec::new();
    let mut z = Cluster::new(s, h);
    let n_snap = req.snapshots.len();
    for g in range.clone() {
        list.clear();
        for &row in &shared.cluster_rows[shared.cluster_offset[g]..shared.cluster_offset[g + 1]] {
            let r = row as usize;
            let enter = times.partition_point(|&time| time <= process.start[r]);
            let leave = times.partition_point(|&time| time <= process.stop[r]);
            if enter < leave {
                list.push((enter as u32, Change::Enter, row));
                list.push((leave as u32, Change::Leave, row));
            }
            if shared.ev_pos[r] != NONE && process.weight[r] > 0.0 {
                list.push((shared.ev_pos[r] + 1, Change::Move, row));
            }
        }
        // A stable sort, so that the rows of one gap stay in row order.
        list.sort_by_key(|&(gap, ..)| gap);

        for values in [&mut z.u, &mut z.a, &mut z.c, &mut z.w] {
            values.fill(0.0);
        }
        count.fill(0);
        if let Some(u0) = req.u0 {
            dc.fill(0.0);
            dw.fill(0.0);
            let sums = &mut table[..at.len()];
            z.change(&u0[g * s..(g + 1) * s], &dc, &dw, sums, at, shared.from_of);
        }
        let mut here = 0usize;
        let mut snap = 0usize;
        let mut write = |snap: usize, u: &[f64]| {
            let to = ((g - range.start) * n_snap + snap) * s;
            out[to..to + s].copy_from_slice(u);
        };
        // A snapshot is taken after the changes that follow its step.
        let gap_of = |snap: usize| req.snapshots[snap].map_or(0, |i| i + 1);
        for same in list.chunk_by(|a, b| a.0 == b.0) {
            let gap = same[0].0 as usize;
            while snap < n_snap && gap_of(snap) < gap {
                timeline.carry(&mut z, here, gap_of(snap));
                here = gap_of(snap);
                write(snap, &z.u);
                snap += 1;
            }
            timeline.carry(&mut z, here, gap);
            here = gap;
            du.fill(0.0);
            dc.fill(0.0);
            dw.fill(0.0);
            for &(_, change, row) in same {
                let r = row as usize;
                let (from, weight) = (process.from[r] as usize, process.weight[r]);
                match change {
                    Change::Enter => {
                        dw[from] += weight;
                        count[from] += 1;
                    }
                    Change::Leave => {
                        dw[from] -= weight;
                        count[from] -= 1;
                    }
                    Change::Move => {
                        let i = gap - 1;
                        let risk = shared.risk(i)[from];
                        let jk = shared.ev_jk[r];
                        let everyone = shared
                            .moves(i)
                            .iter()
                            .any(|e| e.jk == jk && timeline.everyone(i, e.j, e.htemp));
                        if !everyone {
                            dc[jk as usize] += weight / risk;
                        }
                        let to = process.to[r] as usize;
                        if from != to {
                            let q = weight * shared.before(i)[from] / risk;
                            if !timeline.emptied[i * s + from] {
                                du[from] -= q;
                            }
                            du[to] += q;
                        }
                    }
                }
            }
            for j in 0..s {
                // No row at risk is no weight at risk, without its rounding.
                if count[j] == 0 {
                    dw[j] = -z.w[j];
                }
            }
            let sums = &mut table[gap * at.len()..(gap + 1) * at.len()];
            z.change(&du, &dc, &dw, sums, at, shared.from_of);
        }
        while snap < n_snap {
            timeline.carry(&mut z, here, gap_of(snap));
            here = gap_of(snap);
            write(snap, &z.u);
            snap += 1;
        }
    }
    table
}

/// The sums of squares at every time and horizon, from the changes before each
/// step.
fn evolve(
    shared: &Shared<'_>,
    timeline: &Timeline<'_>,
    mut table: Vec<f64>,
    at: Layout,
) -> Vec<f64> {
    let req = shared.req;
    let Layout { s, h } = at;
    let (width, t_count) = (at.len(), req.times.len());
    let per_time = 2 * s + h;
    let horizon_base = t_count * per_time;
    let init_base = horizon_base + req.horizons.len() * s;
    let mut out = vec![0.0f64; init_base + s];

    // The products of the weights at risk after the changes before each step.
    // The change of a step is the value after it less the value before it, so
    // the value before is the sum of the later changes with the sign turned.
    let ww = at.ww()..at.ww() + s * s;
    let mut left: Vec<f64> = vec![0.0; s * s];
    for gap in 0..=t_count {
        for (left, d) in left.iter_mut().zip(&table[gap * width..][ww.clone()]) {
            *left += d;
        }
    }
    if shared.all_leave() {
        left.fill(0.0);
    }
    for gap in (0..=t_count).rev() {
        for (left, d) in left.iter_mut().zip(&mut table[gap * width..][ww.clone()]) {
            let after = *left;
            *left -= *d;
            *d = after;
        }
    }

    let mut sums = vec![0.0f64; width];
    let mut next_horizon = req.horizons.partition_point(|&h| h <= req.origin);
    let mut t_prev = req.origin;
    let mut work = [vec![0.0f64; s * s], vec![0.0f64; s * s]];
    for gap in 0..=t_count {
        let change = &table[gap * width..(gap + 1) * width];
        for (sum, d) in sums.iter_mut().zip(change) {
            *sum += d;
        }
        sums[ww.clone()].copy_from_slice(&change[ww.clone()]);
        if gap == 0 {
            for j in 0..s {
                out[init_base + j] = sums[Layout::UU + j * s + j].max(0.0);
            }
        } else {
            let row = &mut out[(gap - 1) * per_time..gap * per_time];
            for j in 0..s {
                row[j] = sums[Layout::UU + j * s + j].max(0.0);
                row[s + h + j] = sums[at.aa() + j].max(0.0);
            }
            for jk in 0..h {
                row[s + jk] = sums[at.cc() + jk].max(0.0);
            }
        }
        while next_horizon < req.horizons.len()
            && (gap == t_count || req.horizons[next_horizon] < req.times[gap])
        {
            let width = req.horizons[next_horizon] - t_prev;
            for j in 0..s {
                let jj = j * s + j;
                let value = width.mul_add(
                    width.mul_add(sums[Layout::UU + jj], 2.0 * sums[at.au() + jj]),
                    sums[at.aa() + j],
                );
                out[horizon_base + next_horizon * s + j] = value.max(0.0);
            }
            next_horizon += 1;
        }
        if gap < t_count {
            step_sums(
                &mut sums,
                &timeline.step(gap),
                shared.from_of,
                at,
                &mut work,
            );
            t_prev = req.times[gap];
        }
    }
    out
}

/// Take the sums of products over one step, whose $A$ adds $U$ times the
/// length of the step.
fn step_sums(
    sums: &mut [f64],
    step: &Steps,
    from_of: &[u32],
    at: Layout,
    work: &mut [Vec<f64>; 2],
) {
    let s = at.s;
    let square = s * s;
    let width = step.ua[0];
    for j in 0..s {
        let jj = j * s + j;
        sums[at.aa() + j] += width * (2.0 * sums[at.au() + jj] + width * sums[Layout::UU + jj]);
    }
    for jk in 0..square {
        sums[at.au() + jk] += width * sums[Layout::UU + jk];
        sums[at.aw() + jk] += width * sums[at.uw() + jk];
    }
    for (jk, &from) in from_of.iter().enumerate() {
        let (c, j) = (step.wc[jk], from as usize);
        let ww = sums[at.ww() + j * s + j];
        sums[at.cc() + jk] += c * (2.0 * sums[at.cw() + jk] + c * ww);
        sums[at.cw() + jk] += c * ww;
    }

    let [first, second] = work;
    // A'U <- A'U B + A'w R.
    first.fill(0.0);
    add_matrix(first, &sums[at.au()..at.au() + square], &step.uu, s);
    add_matrix(first, &sums[at.aw()..at.aw() + square], &step.wu, s);
    sums[at.au()..at.au() + square].copy_from_slice(first);
    // X = U'U B + U'w R, then U'U <- B'X + R'(w'U B + w'w R).
    first.fill(0.0);
    add_matrix(first, &sums[Layout::UU..Layout::UU + square], &step.uu, s);
    add_matrix(first, &sums[at.uw()..at.uw() + square], &step.wu, s);
    second.fill(0.0);
    for j in 0..s {
        for k in 0..s {
            for l in 0..s {
                second[j * s + k] += sums[at.uw() + l * s + j] * step.uu[l * s + k]
                    + sums[at.ww() + j * s + l] * step.wu[l * s + k];
            }
        }
    }
    for j in 0..s {
        for k in 0..s {
            let mut value = 0.0;
            for l in 0..s {
                value +=
                    step.uu[l * s + j] * first[l * s + k] + step.wu[l * s + j] * second[l * s + k];
            }
            sums[Layout::UU + j * s + k] = value;
            // `second` is w'U after the step.
            sums[at.uw() + j * s + k] = second[k * s + j];
        }
    }
}
