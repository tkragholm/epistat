//! The infinitesimal jackknife of the Aalen-Johansen estimate, shared by the
//! multi-state and the competing-risks entry points.
//!
//! # Algorithm
//!
//! The estimate is a function of the case weights $w_i$ of the rows. The
//! influence of row $i$ on the occupation probabilities $p(t)$ is the
//! derivative $U_i(t) = w_i\thinspace \partial p(t) / \partial w_i$, a vector over the states. The
//! influence of a cluster $g$, which is the sum of $U_i$ over its rows, is
//! $U_g(t)$, and the variance of $p_j(t)$ is
//!
//! $$
//! \widehat{\operatorname{Var}}\bigl(p_j(t)\bigr) = \sum_g U_{gj}(t)^2 .
//! $$
//!
//! This is the robust variance of the product integral \[1\]\[2\]. Without a cluster
//! or an id every row is its own cluster.
//!
//! With $p(t) = p(t^-)\thinspace (I + H(t))$, where $H$ has $H_{jk} = n_{jk} / Y_j$ for
//! $j \ne k$ and $H_{jj} = -\sum_k H_{jk}$, the product rule gives
//!
//! $$
//! U_g(t) = U_g(t^-)\thinspace (I + H(t)) + Q_g(t),
//! $$
//!
//! and $Q_g$ has two parts. A row of $g$ that moves from $j$ to $k$ at $t$
//! adds $w\thinspace p_j(t^-) / Y_j$ to entry $k$ and subtracts it from entry $j$.
//! Every row of $g$
//! at risk in $j$ at $t$ subtracts $w_{gj}\thinspace p_j(t^-)\thinspace n_{jk} / Y_j^2$ from entry $k$
//! and adds it to entry $j$, where $w_{gj}$ is the weight of $g$ at risk in $j$, for each
//! transition $j \to k$ that occurs at $t$. The cumulative hazard
//! $\Lambda_{jk} = \sum n_{jk} / Y_j$ has the influence
//!
//! $$
//! C_{g,jk}(t) = C_{g,jk}(t^-) + \sum_{\text{rows of } g,\ j \to k \text{ at } t} \frac{w}{Y_j}
//!   {}- \frac{w_{gj}\thinspace n_{jk}}{Y_j^2} \quad \text{(when the transition occurs at } t\text{)},
//! $$
//!
//! and the restricted time in state $j$ from the origin $t_0$, the integral of
//! $p_j$, has the influence $A_g(t) = \int U_g(s)\thinspace ds$, a step function
//! integrated exactly. A horizon between two event times uses the influence at
//! the earlier one. The standard errors are the square roots of the sums of
//! squares of $U$, $C$ and $A$ over the clusters. The initial distribution, when
//! it is estimated from the data, has the influence
//!
//! $$
//! U_{g,j}(t_0) = \sum_{\text{opening rows of } g} \frac{w\thinspace\bigl(\mathbf{1}(\text{state} = j) - p_{0,j}\bigr)}{W},
//! $$
//!
//! with $W$ the total weight of the opening rows, and none when it is given \[3\].
//!
//! # Memory and order
//!
//! A full influence array is clusters by times by states, and at register scale
//! it does not fit. The recursion above is the same for every cluster and
//! involves no other cluster, so the clusters are cut into blocks of
//! [`BLOCK`] and each block runs the whole recursion on its own, holding only
//! its $U$, $A$ and $C$, which are $O(\text{block} \cdot (3 \cdot \text{states} + \text{transitions}))$. A block adds
//! the squares into a per-time partial of $O(\text{times} \cdot (2 \cdot \text{states} +
//! \text{transitions}))$, and the partials are added in block order. The influence
//! values of chosen times are written out as they pass, and nothing else of the
//! influence is kept. Peak memory is the data, the global tables of size
//! $\text{times} \cdot (\text{states} + \text{transitions})$ and $O(\text{waves} \cdot \text{block})$ for the blocks in
//! flight, where a wave is as many blocks as there are threads. The
//! time cost is $O(\text{clusters} \cdot \text{times} \cdot \text{states})$, as for `survfit`, since every
//! cluster's influence moves at every event time.
//!
//! The sum of squares within a block runs over its clusters in code order, and
//! the blocks are added in order, whatever the number of threads or waves, so
//! the bits do not depend on the pool.
//!
//! # References
//!
//! 1. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000.
//! 2. Therneau TM. Methods of the survfit function in the survival package,
//!    vignette `methods`, section on the infinitesimal jackknife for the
//!    Aalen-Johansen estimate.
//! 3. Andersen PK, Borgan O, Gill RD, Keiding N. Statistical models based on
//!    counting processes. New York: Springer; 1993.

#![expect(
    clippy::cast_possible_truncation,
    reason = "row, cluster and time counts are checked to fit in u32 by the entry points"
)]

use epistat_inference::{ClusterRule, Influence, InfluenceScale, Keys};
use rayon::prelude::*;

use crate::error::Result;
use crate::order::{par_sort_by_key, sort_by_key};

mod moments;

/// The clusters in one block. A block is the unit of parallel work and of the
/// order of the sums, so changing it changes the last bits of a variance.
pub(crate) const BLOCK: usize = 256;

const NONE: u32 = u32::MAX;

/// The rows of one curve, one entry per row.
///
/// `to` at or above `states` is no transition, a censored row. `cluster` is a
/// dense code below `n_clusters`.
pub(crate) struct Process<'a> {
    pub start: &'a [f64],
    pub stop: &'a [f64],
    pub from: &'a [u32],
    pub to: &'a [u32],
    pub weight: &'a [f64],
    pub cluster: &'a [u32],
}

/// What the engine is asked for.
pub(crate) struct Request<'a> {
    pub states: usize,
    pub n_clusters: usize,
    /// The reporting times, strictly increasing and not before `origin`.
    pub times: &'a [f64],
    pub p0: &'a [f64],
    /// The influence of the initial distribution, cluster by state.
    pub u0: Option<&'a [f64]>,
    pub origin: f64,
    /// Ascending.
    pub horizons: &'a [f64],
    /// For each influence time, the index of the last reporting time not after
    /// it, or `None` when it is before the first. Ascending.
    pub snapshots: &'a [Option<usize>],
}

/// The result, all row-major in the order named.
pub(crate) struct Output {
    /// `(from, to)` of each cumulative hazard, ordered by `to` and then `from`.
    pub transitions: Vec<(u32, u32)>,
    /// Time by transition.
    pub cumhaz: Vec<f64>,
    /// Time by state.
    pub std_p: Vec<f64>,
    /// Time by transition.
    pub std_c: Vec<f64>,
    /// Time by state.
    pub std_a: Vec<f64>,
    /// State.
    pub std_initial: Vec<f64>,
    /// Horizon by state.
    pub std_h: Vec<f64>,
    /// Cluster by snapshot by state.
    pub influence: Vec<f64>,
    /// The probabilities after each time, time by state. The estimate the
    /// variance belongs to, for checking against the other entry points.
    pub p: Vec<f64>,
}

/// One transition at one time: its index, endpoints and the hazard over the
/// weight at risk.
struct Tr {
    jk: u32,
    j: u32,
    k: u32,
    htemp: f64,
}

/// One entry of `H`, the diagonal ones included.
struct Hentry {
    j: u32,
    k: u32,
    value: f64,
}

/// What every cluster shares: weights at risk, hazards and the probabilities.
struct Global {
    risk: Vec<f64>,
    phat_before: Vec<f64>,
    tr_off: Vec<usize>,
    tr: Vec<Tr>,
    h_off: Vec<usize>,
    h: Vec<Hentry>,
}

/// The most steps of a cluster over a time for which the recursion runs over
/// every cluster. Beyond it the sums of squares come from [`moments`].
const RECURSION_MAX: usize = 1 << 22;

/// Runs one curve.
pub(crate) fn run(process: &Process<'_>, req: &Request<'_>) -> Output {
    let steps = req.n_clusters.saturating_mul(req.times.len());
    // The sums of products hold the square of the states, so few clusters
    // over many times are taken one by one.
    let few = req.n_clusters < 16 * req.states * req.states;
    if steps <= RECURSION_MAX || few {
        run_with(process, req, recursion)
    } else {
        run_with(process, req, moments::sums_of_squares)
    }
}

/// The sums of squares by the recursion over every cluster.
fn recursion(shared: &Shared<'_>, influence: &mut [f64]) -> Vec<f64> {
    in_blocks(shared, influence, |g0, out| shared.block(g0, out))
}

/// [`run`] with the sums of squares given: a function that returns them in the
/// order of [`Shared::block`] and writes the influence values of the
/// snapshots.
fn run_with(
    process: &Process<'_>,
    req: &Request<'_>,
    squares: impl Fn(&Shared<'_>, &mut [f64]) -> Vec<f64>,
) -> Output {
    let s = req.states;
    let n = process.stop.len();
    let t_count = req.times.len();

    // Transitions that occur, ordered by destination and then origin.
    let mut seen = vec![false; s * s];
    for row in 0..n {
        let (from, to) = (process.from[row] as usize, process.to[row] as usize);
        if to < s {
            seen[to * s + from] = true;
        }
    }
    let mut transitions = Vec::new();
    let mut jk_of = vec![NONE; s * s];
    for to in 0..s {
        for from in 0..s {
            if seen[to * s + from] {
                jk_of[from * s + to] = transitions.len() as u32;
                transitions.push((from as u32, to as u32));
            }
        }
    }
    let h_count = transitions.len();

    // The reporting position of each move, and its transition.
    let mut ev_pos = vec![NONE; n];
    let mut ev_jk = vec![NONE; n];
    let mut ntrans = vec![0.0f64; t_count * h_count];
    for row in 0..n {
        let (from, to) = (process.from[row] as usize, process.to[row] as usize);
        if to >= s {
            continue;
        }
        if let Ok(position) = req
            .times
            .binary_search_by(|time| time.total_cmp(&process.stop[row]))
        {
            let jk = jk_of[from * s + to];
            ev_pos[row] = position as u32;
            ev_jk[row] = jk;
            ntrans[position * h_count + jk as usize] += process.weight[row];
        }
    }

    // Weight at risk in each state, accumulated backwards in time.
    let mut by_start: Vec<u32> = (0..n as u32).collect();
    par_sort_by_key(&mut by_start, |row| process.start[row as usize]);
    let mut by_stop: Vec<u32> = (0..n as u32).collect();
    par_sort_by_key(&mut by_stop, |row| process.stop[row as usize]);
    let mut risk = vec![0.0f64; t_count * s];
    let mut running = vec![0.0f64; s];
    let (mut left_start, mut left_stop) = (n, n);
    for i in (0..t_count).rev() {
        let time = req.times[i];
        while left_start > 0 && process.start[by_start[left_start - 1] as usize] >= time {
            let row = by_start[left_start - 1] as usize;
            running[process.from[row] as usize] -= process.weight[row];
            left_start -= 1;
        }
        while left_stop > 0 && process.stop[by_stop[left_stop - 1] as usize] >= time {
            let row = by_stop[left_stop - 1] as usize;
            running[process.from[row] as usize] += process.weight[row];
            left_stop -= 1;
        }
        risk[i * s..(i + 1) * s].copy_from_slice(&running);
    }

    // The estimate, its hazards and the sparse `H` at each time.
    let mut phat = req.p0.to_vec();
    let mut chaz = vec![0.0f64; h_count];
    let mut p = Vec::with_capacity(t_count * s);
    let mut cumhaz = Vec::with_capacity(t_count * h_count);
    let mut phat_before = Vec::with_capacity(t_count * s);
    let (mut tr_off, mut tr) = (vec![0usize], Vec::new());
    let (mut h_off, mut h) = (vec![0usize], Vec::new());
    let mut leaving = vec![0.0f64; s];
    for i in 0..t_count {
        phat_before.extend_from_slice(&phat);
        let before = phat.clone();
        leaving.fill(0.0);
        for (jk, &(from, to)) in transitions.iter().enumerate() {
            let count = ntrans[i * h_count + jk];
            if count > 0.0 {
                let (j, k) = (from as usize, to as usize);
                let haz = count / risk[i * s + j];
                tr.push(Tr {
                    jk: jk as u32,
                    j: from,
                    k: to,
                    htemp: haz / risk[i * s + j],
                });
                chaz[jk] += haz;
                if j != k {
                    phat[j] -= before[j] * haz;
                    phat[k] += before[j] * haz;
                    leaving[j] += haz;
                    h.push(Hentry {
                        j: from,
                        k: to,
                        value: haz,
                    });
                }
            }
        }
        for (j, &total) in leaving.iter().enumerate() {
            if total > 0.0 {
                h.push(Hentry {
                    j: j as u32,
                    k: j as u32,
                    value: -total,
                });
            }
        }
        tr_off.push(tr.len());
        h_off.push(h.len());
        p.extend_from_slice(&phat);
        cumhaz.extend_from_slice(&chaz);
    }
    let global = Global {
        risk,
        phat_before,
        tr_off,
        tr,
        h_off,
        h,
    };

    // Clusters in code order, each with its rows in row order.
    let g_count = req.n_clusters;
    let mut cluster_offset = vec![0usize; g_count + 1];
    for &g in process.cluster {
        cluster_offset[g as usize + 1] += 1;
    }
    for g in 0..g_count {
        cluster_offset[g + 1] += cluster_offset[g];
    }
    let mut fill = cluster_offset.clone();
    let mut cluster_rows = vec![0u32; n];
    for (row, &g) in process.cluster.iter().enumerate() {
        cluster_rows[fill[g as usize]] = row as u32;
        fill[g as usize] += 1;
    }

    let per_time = 2 * s + h_count;
    let horizon_base = t_count * per_time;
    let init_base = horizon_base + req.horizons.len() * s;
    let mut influence = vec![0.0f64; g_count * req.snapshots.len() * s];
    let from_of: Vec<u32> = transitions.iter().map(|&(from, _)| from).collect();
    let shared = Shared {
        process,
        req,
        global: &global,
        h_count,
        from_of: &from_of,
        ev_pos: &ev_pos,
        ev_jk: &ev_jk,
        cluster_offset: &cluster_offset,
        cluster_rows: &cluster_rows,
    };
    let totals = squares(&shared, &mut influence);

    let root = |values: &[f64]| values.iter().map(|v| v.sqrt()).collect::<Vec<_>>();
    let mut std_p = Vec::with_capacity(t_count * s);
    let mut std_c = Vec::with_capacity(t_count * h_count);
    let mut std_a = Vec::with_capacity(t_count * s);
    for i in 0..t_count {
        let row = &totals[i * per_time..(i + 1) * per_time];
        std_p.extend(root(&row[..s]));
        std_c.extend(root(&row[s..s + h_count]));
        std_a.extend(root(&row[s + h_count..]));
    }
    Output {
        transitions,
        cumhaz,
        std_p,
        std_c,
        std_a,
        std_initial: root(&totals[init_base..]),
        std_h: root(&totals[horizon_base..init_base]),
        influence,
        p,
    }
}

/// The sums of squares of `block`, over blocks of clusters in parallel and
/// added in block order.
fn in_blocks(
    shared: &Shared<'_>,
    influence: &mut [f64],
    block: impl Fn(usize, &mut [f64]) -> Vec<f64> + Sync,
) -> Vec<f64> {
    let req = shared.req;
    let s = req.states;
    let n_blocks = req.n_clusters.div_ceil(BLOCK);
    let per_block = BLOCK * req.snapshots.len() * s;
    let mut slices: Vec<&mut [f64]> = if per_block > 0 {
        influence.chunks_mut(per_block).collect()
    } else {
        (0..n_blocks).map(|_| <&mut [f64]>::default()).collect()
    };
    let per_time = 2 * s + shared.h_count;
    let mut totals = vec![0.0f64; req.times.len() * per_time + (req.horizons.len() + 1) * s];
    let wave = (rayon::current_num_threads() * 2).max(1);
    for (wave_index, group) in slices.chunks_mut(wave).enumerate() {
        let partials: Vec<Vec<f64>> = group
            .par_iter_mut()
            .enumerate()
            .map(|(offset, slice)| block((wave_index * wave + offset) * BLOCK, slice))
            .collect();
        for partial in &partials {
            for (total, value) in totals.iter_mut().zip(partial) {
                *total += value;
            }
        }
    }
    totals
}

/// Everything the sums of squares read.
struct Shared<'a> {
    process: &'a Process<'a>,
    req: &'a Request<'a>,
    global: &'a Global,
    h_count: usize,
    /// The state each transition leaves.
    from_of: &'a [u32],
    ev_pos: &'a [u32],
    ev_jk: &'a [u32],
    cluster_offset: &'a [usize],
    cluster_rows: &'a [u32],
}

/// The number of states, or of transitions, of a block's recursion: fixed
/// at compile time for the small models, so that the loops over the states of
/// a cluster have a known length and the sums over the clusters are held in
/// registers, or read at run time.
trait States: Copy {
    /// One value per state.
    type Values: AsRef<[f64]> + AsMut<[f64]>;
    fn count(self) -> usize;
    fn zeros(self) -> Self::Values;
}

#[derive(Clone, Copy)]
struct Fixed<const S: usize>;

impl<const S: usize> States for Fixed<S> {
    type Values = [f64; S];
    #[inline]
    fn count(self) -> usize {
        S
    }
    #[inline]
    fn zeros(self) -> [f64; S] {
        [0.0; S]
    }
}

#[derive(Clone, Copy)]
struct AnyStates(usize);

impl States for AnyStates {
    type Values = Vec<f64>;
    fn count(self) -> usize {
        self.0
    }
    fn zeros(self) -> Vec<f64> {
        vec![0.0; self.0]
    }
}

impl Shared<'_> {
    /// The weight at risk in each state at time `i`.
    fn risk(&self, i: usize) -> &[f64] {
        let s = self.req.states;
        &self.global.risk[i * s..(i + 1) * s]
    }

    /// The probabilities before time `i`.
    fn before(&self, i: usize) -> &[f64] {
        let s = self.req.states;
        &self.global.phat_before[i * s..(i + 1) * s]
    }

    /// The transitions at time `i`.
    fn moves(&self, i: usize) -> &[Tr] {
        &self.global.tr[self.global.tr_off[i]..self.global.tr_off[i + 1]]
    }

    /// The entries of `H` at time `i`.
    fn hazards(&self, i: usize) -> &[Hentry] {
        &self.global.h[self.global.h_off[i]..self.global.h_off[i + 1]]
    }

    /// Whether every row has left by the last time.
    fn all_leave(&self) -> bool {
        let last = self.req.times.last().copied().unwrap_or(f64::NEG_INFINITY);
        self.process.stop.iter().all(|&stop| stop <= last)
    }

    /// The whole recursion for the clusters from `g0` on, one block. Returns
    /// the sums of squares: per time the states of $U$, the transitions of $C$
    /// and the states of $A$, then per horizon the states, then the initial $U$. The
    /// influence values of the snapshots go to `out`, cluster by snapshot by
    /// state.
    fn block(&self, g0: usize, out: &mut [f64]) -> Vec<f64> {
        match (self.req.states, self.h_count) {
            (2, 1) => self.block_in(Fixed::<2>, Fixed::<1>, g0, out),
            (2, 2) => self.block_in(Fixed::<2>, Fixed::<2>, g0, out),
            (3, 2) => self.block_in(Fixed::<3>, Fixed::<2>, g0, out),
            (3, 3) => self.block_in(Fixed::<3>, Fixed::<3>, g0, out),
            (4, 3) => self.block_in(Fixed::<4>, Fixed::<3>, g0, out),
            (s, h) => self.block_in(AnyStates(s), AnyStates(h), g0, out),
        }
    }

    /// [`Shared::block`] for `states` states and `transitions` transitions.
    ///
    /// Each event time makes two passes over the block's clusters. The first
    /// adds $U$ to its integral $A$ and the square of $A$ to its sum, then
    /// forms $U (I + H)$. Between the passes the event rows add their own
    /// terms to $C$ and $U$. The second adds the risk-set terms of each
    /// transition, in transition order, and the squares of $U$ and $C$ to
    /// their sums. Each cluster's values see the same operations in the same
    /// order as in one pass per step, and each sum runs over the clusters in
    /// code order.
    fn block_in<N: States, M: States>(
        &self,
        states: N,
        transitions: M,
        g0: usize,
        out: &mut [f64],
    ) -> Vec<f64> {
        let s = states.count();
        let h_count = transitions.count();
        let process = self.process;
        let req = self.req;
        let global = self.global;
        let g1 = (g0 + BLOCK).min(req.n_clusters);
        let b = g1 - g0;
        let t_count = req.times.len();
        let per_time = 2 * s + h_count;
        let horizon_base = t_count * per_time;
        let init_base = horizon_base + req.horizons.len() * s;
        let mut part = vec![0.0f64; init_base + s];

        // A block is one task of a parallel wave, so its rows are sorted on
        // the task's own thread.
        let rows = &self.cluster_rows[self.cluster_offset[g0]..self.cluster_offset[g1]];
        let local = |row: u32| process.cluster[row as usize] as usize - g0;
        let mut by_start = rows.to_vec();
        sort_by_key(&mut by_start, |row| process.start[row as usize]);
        let mut by_stop = rows.to_vec();
        sort_by_key(&mut by_stop, |row| process.stop[row as usize]);
        let mut by_event: Vec<u32> = rows
            .iter()
            .copied()
            .filter(|&row| self.ev_pos[row as usize] != NONE)
            .collect();
        by_event.sort_by_key(|&row| (self.ev_pos[row as usize], row));

        let mut u = match req.u0 {
            Some(u0) => u0[g0 * s..g1 * s].to_vec(),
            None => vec![0.0f64; b * s],
        };
        let mut ua = vec![0.0f64; b * s];
        let mut c = vec![0.0f64; b * h_count];
        let mut wg = vec![0.0f64; b * s];
        let mut count = vec![0u32; b * s];
        let mut old = states.zeros();

        let mut cur_p = states.zeros();
        for row in u.chunks_exact(s) {
            for (sum, &value) in cur_p.as_mut().iter_mut().zip(row) {
                *sum += value * value;
            }
        }
        part[init_base..].copy_from_slice(cur_p.as_ref());
        let mut cur_c = transitions.zeros();

        let n_snap = req.snapshots.len();
        let write = |out: &mut [f64], k: usize, u: &[f64]| {
            for gl in 0..b {
                let at = (gl * n_snap + k) * s;
                out[at..at + s].copy_from_slice(&u[gl * s..(gl + 1) * s]);
            }
        };
        let mut snap = 0usize;
        while snap < n_snap && req.snapshots[snap].is_none() {
            write(out, snap, &u);
            snap += 1;
        }

        let horizon_sums = |part: &mut [f64], horizon: usize, width: f64, ua: &[f64], u: &[f64]| {
            let mut sums = vec![0.0f64; s];
            for gl in 0..b {
                for j in 0..s {
                    let value = ua[gl * s + j] + width * u[gl * s + j];
                    sums[j] += value * value;
                }
            }
            part[horizon_base + horizon * s..horizon_base + (horizon + 1) * s]
                .copy_from_slice(&sums);
        };
        let mut next_horizon = req.horizons.partition_point(|&h| h <= req.origin);

        let mut t_prev = req.origin;
        let (mut at_start, mut at_stop, mut at_event) = (0usize, 0usize, 0usize);
        for i in 0..t_count {
            let time = req.times[i];
            while next_horizon < req.horizons.len() && req.horizons[next_horizon] < time {
                horizon_sums(
                    &mut part,
                    next_horizon,
                    req.horizons[next_horizon] - t_prev,
                    &ua,
                    &u,
                );
                next_horizon += 1;
            }

            // Weight at risk in each state, per cluster, strictly after the
            // start and up to the stop.
            while at_start < by_start.len() && process.start[by_start[at_start] as usize] < time {
                let row = by_start[at_start];
                let at = local(row) * s + process.from[row as usize] as usize;
                wg[at] += process.weight[row as usize];
                count[at] += 1;
                at_start += 1;
            }
            while at_stop < by_stop.len() && process.stop[by_stop[at_stop] as usize] < time {
                let row = by_stop[at_stop];
                let at = local(row) * s + process.from[row as usize] as usize;
                count[at] -= 1;
                wg[at] = if count[at] == 0 {
                    0.0
                } else {
                    wg[at] - process.weight[row as usize]
                };
                at_stop += 1;
            }

            let trs = &global.tr[global.tr_off[i]..global.tr_off[i + 1]];
            let mut events_end = at_event;
            while events_end < by_event.len()
                && self.ev_pos[by_event[events_end] as usize] as usize == i
            {
                events_end += 1;
            }

            // The first pass: the integral of U up to this time, from U just
            // before it, and then U <- U (I + H) when something happens.
            let delta = time - t_prev;
            let mut sum_a = states.zeros();
            let entries = &global.h[global.h_off[i]..global.h_off[i + 1]];
            let moves = !trs.is_empty();
            for (row, row_a) in u.chunks_exact_mut(s).zip(ua.chunks_exact_mut(s)) {
                let (row, row_a) = (&mut row[..s], &mut row_a[..s]);
                for j in 0..s {
                    row_a[j] += delta * row[j];
                    sum_a.as_mut()[j] += row_a[j] * row_a[j];
                }
                if moves {
                    old.as_mut().copy_from_slice(row);
                    for e in entries {
                        row[e.k as usize] += old.as_ref()[e.j as usize] * e.value;
                    }
                }
            }

            if moves {
                let risk = &global.risk[i * s..(i + 1) * s];
                let before = &global.phat_before[i * s..(i + 1) * s];
                let events = &by_event[at_event..events_end];
                for &row in events {
                    let r = row as usize;
                    let j = process.from[r] as usize;
                    c[local(row) * h_count + self.ev_jk[r] as usize] += process.weight[r] / risk[j];
                }
                for &row in events {
                    let r = row as usize;
                    let (j, k) = (process.from[r] as usize, process.to[r] as usize);
                    if j != k {
                        let q = process.weight[r] * before[j] / risk[j];
                        let gl = local(row);
                        u[gl * s + j] -= q;
                        u[gl * s + k] += q;
                    }
                }
                // The second pass: the risk-set terms, then the squares.
                cur_p = states.zeros();
                cur_c = transitions.zeros();
                for gl in 0..b {
                    let row = &mut u[gl * s..(gl + 1) * s];
                    let row_c = &mut c[gl * h_count..(gl + 1) * h_count];
                    let row_w = &wg[gl * s..(gl + 1) * s];
                    for e in trs {
                        let (j, k) = (e.j as usize, e.k as usize);
                        let at_risk = row_w[j];
                        if at_risk > 0.0 {
                            row_c[e.jk as usize] -= at_risk * e.htemp;
                            if j != k {
                                let q = at_risk * before[j] * e.htemp;
                                row[j] += q;
                                row[k] -= q;
                            }
                        }
                    }
                    for (sum, &value) in cur_p.as_mut().iter_mut().zip(row.iter()) {
                        *sum += value * value;
                    }
                    for (sum, &value) in cur_c.as_mut().iter_mut().zip(row_c.iter()) {
                        *sum += value * value;
                    }
                }
            }
            at_event = events_end;

            let row = &mut part[i * per_time..(i + 1) * per_time];
            row[..s].copy_from_slice(cur_p.as_ref());
            row[s..s + h_count].copy_from_slice(cur_c.as_ref());
            row[s + h_count..].copy_from_slice(sum_a.as_ref());

            while snap < n_snap && req.snapshots[snap] == Some(i) {
                write(out, snap, &u);
                snap += 1;
            }
            t_prev = time;
        }
        while next_horizon < req.horizons.len() {
            horizon_sums(
                &mut part,
                next_horizon,
                req.horizons[next_horizon] - t_prev,
                &ua,
                &u,
            );
            next_horizon += 1;
        }
        part
    }
}

#[cfg(test)]
impl Shared<'_> {
    /// [`Shared::block`] in one pass over the clusters per step of the
    /// recursion, with the number of states read at run time: the reference the
    /// two-pass form is checked against.
    fn block_reference(&self, g0: usize, out: &mut [f64]) -> Vec<f64> {
        let s = self.req.states;
        let h_count = self.h_count;
        let process = self.process;
        let req = self.req;
        let global = self.global;
        let g1 = (g0 + BLOCK).min(req.n_clusters);
        let b = g1 - g0;
        let t_count = req.times.len();
        let per_time = 2 * s + h_count;
        let horizon_base = t_count * per_time;
        let init_base = horizon_base + req.horizons.len() * s;
        let mut part = vec![0.0f64; init_base + s];

        let rows = &self.cluster_rows[self.cluster_offset[g0]..self.cluster_offset[g1]];
        let local = |row: u32| process.cluster[row as usize] as usize - g0;
        let mut by_start = rows.to_vec();
        par_sort_by_key(&mut by_start, |row| process.start[row as usize]);
        let mut by_stop = rows.to_vec();
        par_sort_by_key(&mut by_stop, |row| process.stop[row as usize]);
        let mut by_event: Vec<u32> = rows
            .iter()
            .copied()
            .filter(|&row| self.ev_pos[row as usize] != NONE)
            .collect();
        by_event.sort_by_key(|&row| (self.ev_pos[row as usize], row));

        let mut u = match req.u0 {
            Some(u0) => u0[g0 * s..g1 * s].to_vec(),
            None => vec![0.0f64; b * s],
        };
        let mut ua = vec![0.0f64; b * s];
        let mut c = vec![0.0f64; b * h_count];
        let mut wg = vec![0.0f64; b * s];
        let mut count = vec![0u32; b * s];
        let mut old = vec![0.0f64; s];

        let mut cur_p = vec![0.0f64; s];
        for row in u.chunks_exact(s) {
            for (sum, &value) in cur_p.iter_mut().zip(row) {
                *sum += value * value;
            }
        }
        part[init_base..].copy_from_slice(&cur_p);
        let mut cur_c = vec![0.0f64; h_count];

        let n_snap = req.snapshots.len();
        let write = |out: &mut [f64], k: usize, u: &[f64]| {
            for gl in 0..b {
                let at = (gl * n_snap + k) * s;
                out[at..at + s].copy_from_slice(&u[gl * s..(gl + 1) * s]);
            }
        };
        let mut snap = 0usize;
        while snap < n_snap && req.snapshots[snap].is_none() {
            write(out, snap, &u);
            snap += 1;
        }

        let horizon_sums = |part: &mut [f64], horizon: usize, width: f64, ua: &[f64], u: &[f64]| {
            let mut sums = vec![0.0f64; s];
            for gl in 0..b {
                for j in 0..s {
                    let value = ua[gl * s + j] + width * u[gl * s + j];
                    sums[j] += value * value;
                }
            }
            part[horizon_base + horizon * s..horizon_base + (horizon + 1) * s]
                .copy_from_slice(&sums);
        };
        let mut next_horizon = req.horizons.partition_point(|&h| h <= req.origin);

        let mut t_prev = req.origin;
        let (mut at_start, mut at_stop, mut at_event) = (0usize, 0usize, 0usize);
        for i in 0..t_count {
            let time = req.times[i];
            while next_horizon < req.horizons.len() && req.horizons[next_horizon] < time {
                horizon_sums(
                    &mut part,
                    next_horizon,
                    req.horizons[next_horizon] - t_prev,
                    &ua,
                    &u,
                );
                next_horizon += 1;
            }

            // The integral of U up to this time, from U just before it.
            let delta = time - t_prev;
            let mut sum_a = vec![0.0f64; s];
            for gl in 0..b {
                for j in 0..s {
                    ua[gl * s + j] += delta * u[gl * s + j];
                    sum_a[j] += ua[gl * s + j] * ua[gl * s + j];
                }
            }

            // Weight at risk in each state, per cluster, strictly after the
            // start and up to the stop.
            while at_start < by_start.len() && process.start[by_start[at_start] as usize] < time {
                let row = by_start[at_start];
                let at = local(row) * s + process.from[row as usize] as usize;
                wg[at] += process.weight[row as usize];
                count[at] += 1;
                at_start += 1;
            }
            while at_stop < by_stop.len() && process.stop[by_stop[at_stop] as usize] < time {
                let row = by_stop[at_stop];
                let at = local(row) * s + process.from[row as usize] as usize;
                count[at] -= 1;
                wg[at] = if count[at] == 0 {
                    0.0
                } else {
                    wg[at] - process.weight[row as usize]
                };
                at_stop += 1;
            }

            let trs = &global.tr[global.tr_off[i]..global.tr_off[i + 1]];
            let mut events_end = at_event;
            while events_end < by_event.len()
                && self.ev_pos[by_event[events_end] as usize] as usize == i
            {
                events_end += 1;
            }
            if !trs.is_empty() {
                let risk = &global.risk[i * s..(i + 1) * s];
                let before = &global.phat_before[i * s..(i + 1) * s];
                let events = &by_event[at_event..events_end];
                for &row in events {
                    let r = row as usize;
                    let j = process.from[r] as usize;
                    c[local(row) * h_count + self.ev_jk[r] as usize] += process.weight[r] / risk[j];
                }
                // U <- U (I + H)
                let entries = &global.h[global.h_off[i]..global.h_off[i + 1]];
                for gl in 0..b {
                    let row = &mut u[gl * s..(gl + 1) * s];
                    old.copy_from_slice(row);
                    for e in entries {
                        row[e.k as usize] += old[e.j as usize] * e.value;
                    }
                }
                for &row in events {
                    let r = row as usize;
                    let (j, k) = (process.from[r] as usize, process.to[r] as usize);
                    if j != k {
                        let q = process.weight[r] * before[j] / risk[j];
                        let gl = local(row);
                        u[gl * s + j] -= q;
                        u[gl * s + k] += q;
                    }
                }
                for e in trs {
                    let (j, k) = (e.j as usize, e.k as usize);
                    for gl in 0..b {
                        let at_risk = wg[gl * s + j];
                        if at_risk > 0.0 {
                            c[gl * h_count + e.jk as usize] -= at_risk * e.htemp;
                            if j != k {
                                let q = at_risk * before[j] * e.htemp;
                                u[gl * s + j] += q;
                                u[gl * s + k] -= q;
                            }
                        }
                    }
                }
                cur_p.fill(0.0);
                for row in u.chunks_exact(s) {
                    for (sum, &value) in cur_p.iter_mut().zip(row) {
                        *sum += value * value;
                    }
                }
                cur_c.fill(0.0);
                for row in c.chunks_exact(h_count.max(1)) {
                    for (sum, &value) in cur_c.iter_mut().zip(row) {
                        *sum += value * value;
                    }
                }
            }
            at_event = events_end;

            let row = &mut part[i * per_time..(i + 1) * per_time];
            row[..s].copy_from_slice(&cur_p);
            row[s..s + h_count].copy_from_slice(&cur_c);
            row[s + h_count..].copy_from_slice(&sum_a);

            while snap < n_snap && req.snapshots[snap] == Some(i) {
                write(out, snap, &u);
                snap += 1;
            }
            t_prev = time;
        }
        while next_horizon < req.horizons.len() {
            horizon_sums(
                &mut part,
                next_horizon,
                req.horizons[next_horizon] - t_prev,
                &ua,
                &u,
            );
            next_horizon += 1;
        }
        part
    }
}

/// The influence function of `units` from the cluster-major values on the
/// dfbeta scale that the recursion writes, `cluster * column`, `None` without
/// columns.
pub(crate) fn per_cluster(
    values: &[f64],
    units: &[u32],
    columns: usize,
) -> Result<Option<Influence>> {
    if columns == 0 || units.is_empty() {
        return Ok(None);
    }
    let n = units.len();
    let mut by_column = vec![0.0; n * columns];
    for (c, row) in values.chunks_exact(columns).enumerate() {
        for (j, &value) in row.iter().enumerate() {
            by_column[j * n + c] = value;
        }
    }
    Ok(Some(Influence::from_values(
        by_column,
        Keys::Units(units.to_vec()),
        columns,
        InfluenceScale::Dfbeta,
        ClusterRule::NoSmallSample,
    )?))
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, Output, Process, Request, in_blocks, moments, recursion, run_with};
    use epistat_core::Seed;
    use epistat_rng::Stream;

    struct Rows {
        start: Vec<f64>,
        stop: Vec<f64>,
        from: Vec<u32>,
        to: Vec<u32>,
        weight: Vec<f64>,
        cluster: Vec<u32>,
    }

    /// Rows on a coarse grid of days, so that times tie, in clusters of one
    /// to three rows. Some rows are censored, some move to their own state,
    /// and some have weight 0.
    #[expect(
        clippy::cast_sign_loss,
        reason = "a uniform draw times a small count is a small whole number"
    )]
    fn rows(states: usize, clusters: usize, seed: u64) -> Rows {
        let mut stream = Stream::seeded(Seed(seed));
        let mut r = Rows {
            start: Vec::new(),
            stop: Vec::new(),
            from: Vec::new(),
            to: Vec::new(),
            weight: Vec::new(),
            cluster: Vec::new(),
        };
        let pick = |stream: &mut Stream, k: usize| (stream.uniform() * k as f64) as usize % k;
        for g in 0..clusters {
            for _ in 0..=pick(&mut stream, 3) {
                let start = pick(&mut stream, 40) as f64;
                r.start.push(start);
                r.stop.push(start + 1.0 + pick(&mut stream, 60) as f64);
                let from = pick(&mut stream, states);
                r.from.push(from as u32);
                let u = stream.uniform();
                r.to.push(if u < 0.4 {
                    u32::MAX
                } else if u < 0.45 {
                    from as u32
                } else {
                    pick(&mut stream, states) as u32
                });
                r.weight.push(if stream.uniform() < 0.05 {
                    0.0
                } else {
                    0.5 + stream.uniform()
                });
                r.cluster.push(g as u32);
            }
        }
        r
    }

    fn bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn same(a: &Output, b: &Output) {
        assert_eq!(a.transitions, b.transitions);
        for (x, y) in [
            (&a.cumhaz, &b.cumhaz),
            (&a.std_p, &b.std_p),
            (&a.std_c, &b.std_c),
            (&a.std_a, &b.std_a),
            (&a.std_initial, &b.std_initial),
            (&a.std_h, &b.std_h),
            (&a.influence, &b.influence),
            (&a.p, &b.p),
        ] {
            assert_eq!(bits(x), bits(y));
        }
    }

    /// The two-pass recursion with the states fixed, and with them read at
    /// run time above four, has the bits of the one-pass reference, with and
    /// without an initial influence, horizons and snapshots, on 1 and 4
    /// threads.
    #[test]
    fn the_two_pass_recursion_has_the_bits_of_the_one_pass_reference() {
        for states in 2..=5 {
            for (seed, clusters) in [(1u64, 2 * BLOCK + 17), (2, 5), (3, BLOCK)] {
                let r = rows(states, clusters, seed + 10 * states as u64);
                let process = Process {
                    start: &r.start,
                    stop: &r.stop,
                    from: &r.from,
                    to: &r.to,
                    weight: &r.weight,
                    cluster: &r.cluster,
                };
                let mut times = r.stop.clone();
                times.sort_by(f64::total_cmp);
                times.dedup();
                let p0: Vec<f64> = (0..states).map(|j| (j + 1) as f64).collect();
                let total: f64 = p0.iter().sum();
                let p0: Vec<f64> = p0.iter().map(|p| p / total).collect();
                let mut stream = Stream::seeded(Seed(seed));
                let u0: Vec<f64> = (0..clusters * states)
                    .map(|_| 1e-3 * (stream.uniform() - 0.5))
                    .collect();
                let snapshots = [None, Some(0), Some(times.len() / 2), Some(times.len() - 1)];
                for with_u0 in [false, true] {
                    let req = Request {
                        states,
                        n_clusters: clusters,
                        times: &times,
                        p0: &p0,
                        u0: with_u0.then_some(&u0[..]),
                        origin: 0.0,
                        horizons: &[0.0, 10.5, 30.0, 200.0],
                        snapshots: &snapshots,
                    };
                    let reference = run_with(&process, &req, |shared, influence| {
                        in_blocks(shared, influence, |g0, out| shared.block_reference(g0, out))
                    });
                    for out in
                        epistat_testkit::on_threads(&[1, 4], || run_with(&process, &req, recursion))
                    {
                        same(&out, &reference);
                    }
                }
            }
        }
    }

    /// The sums of products give the standard errors and the influence values
    /// of the recursion up to rounding, and the same bits on 1 and 4 threads.
    #[test]
    fn the_sums_of_products_are_the_squares_of_the_recursion() {
        for states in 2..=5 {
            for (seed, clusters) in [(1u64, 2000), (2, 40)] {
                let r = rows(states, clusters, seed + 10 * states as u64);
                let process = Process {
                    start: &r.start,
                    stop: &r.stop,
                    from: &r.from,
                    to: &r.to,
                    weight: &r.weight,
                    cluster: &r.cluster,
                };
                let mut every = r.stop.clone();
                every.sort_by(f64::total_cmp);
                every.dedup();
                // A list that ends while rows are at risk, too.
                for times in [&every[..], &every[..every.len().div_ceil(2)]] {
                    let p0 = vec![1.0 / states as f64; states];
                    let u0: Vec<f64> = (0..clusters * states)
                        .map(|i| 1e-3 * ((i * 7 % 11) as f64 - 5.0) / clusters as f64)
                        .collect();
                    let snapshots = [None, Some(0), Some(times.len() / 2), Some(times.len() - 1)];
                    for with_u0 in [false, true] {
                        let req = Request {
                            states,
                            n_clusters: clusters,
                            times,
                            p0: &p0,
                            u0: with_u0.then_some(&u0[..]),
                            origin: 0.0,
                            horizons: &[0.0, 10.5, 30.0, 200.0],
                            snapshots: &snapshots,
                        };
                        let reference = run_with(&process, &req, recursion);
                        let runs = epistat_testkit::on_threads(&[1, 4], || {
                            run_with(&process, &req, moments::sums_of_squares)
                        });
                        same(&runs[0], &runs[1]);
                        for (name, x, y) in [
                            ("std_p", &runs[0].std_p, &reference.std_p),
                            ("std_c", &runs[0].std_c, &reference.std_c),
                            ("std_a", &runs[0].std_a, &reference.std_a),
                            ("std_initial", &runs[0].std_initial, &reference.std_initial),
                            ("std_h", &runs[0].std_h, &reference.std_h),
                            ("influence", &runs[0].influence, &reference.influence),
                        ] {
                            let largest = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                            for (i, (x, y)) in x.iter().zip(y).enumerate() {
                                assert!(
                                    (x - y).abs() <= 1e-10 * y.abs() + 1e-9 * largest,
                                    "{name} {i} of {states} states, {clusters} clusters: {x} {y}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}
