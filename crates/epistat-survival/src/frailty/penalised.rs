//! The penalised partial likelihood of the shared frailty models, gamma and
//! log-normal: the layout of the rows, one evaluation with its score and the
//! pieces of its information, the product of the whole information with a
//! vector, the preconditioned conjugate gradient solve, the Newton iteration,
//! the covariance matrices and the log determinant of the frailty block. The
//! formulas are in the module documentation of [`crate::frailty`] and of
//! [`crate::frailty::lognormal`].

use epistat_linalg::cholesky::{Pivot, cholesky_lower_in_place};
use epistat_linalg::small::log_det_from_cholesky;

use crate::cox::moments::{self, Gathered};
use crate::ldl;
use epistat_kernels::math;

/// Pivot floor of the factorisation of the coefficient block, relative to its
/// largest diagonal element, `toler.chol` of `coxph.control`.
const TOLER_CHOL: f64 = 1.818_989_403_545_856_5e-12;
/// Relative residual, in the norm of the preconditioner, at which the
/// conjugate gradient solve stops.
const CG_TOLERANCE: f64 = 1e-12;
/// Most conjugate gradient iterations for one solve.
const CG_MAX_ITERATIONS: usize = 500;
/// Most step halvings in one Newton iteration.
const MAX_HALVINGS: u32 = 40;

/// One stratum of the layout.
pub(super) struct StratumLayout {
    /// Positions of its rows in the layout, sorted by exit index, events first.
    rows: std::ops::Range<usize>,
    /// Index of its first event time among all event times.
    time0: usize,
    /// Position of its first entry in the prefix arrays, `time0` plus the
    /// stratum's number.
    base: usize,
    /// Its number of distinct event times.
    times: usize,
    /// Positions of its rows that leave the risk set before the earliest event
    /// time, in ascending order of the index at which they leave.
    removal: Vec<u32>,
    /// Number of events at each of its event times.
    dying: Vec<u32>,
}

/// The rows of the fit, in the order of the sweep.
///
/// Event times of a stratum are numbered from the latest, $k = 0$, to the
/// earliest. A row is at risk at the event times with index in $[e, s)$, where
/// $e$ counts the event times after its exit and $s$ those after its entry.
/// Rows never at risk at an event time are left out of the layout.
pub(super) struct Layout {
    /// Columns of the design that are fitted.
    pub(super) p: usize,
    /// Clusters with a row of positive weight.
    pub(super) g: usize,
    pub(super) efron: bool,
    /// Covariates centred at their weighted mean, `p` per row.
    x: Vec<f64>,
    weight: Vec<f64>,
    /// Offsets less their weighted mean.
    offset: Vec<f64>,
    event: Vec<bool>,
    /// Dense cluster index of each row, `0..g`.
    cluster: Vec<u32>,
    /// Position in the prefix arrays of the row's exit index and entry index.
    pe: Vec<u32>,
    ps: Vec<u32>,
    /// Index among all event times of the first event time at or before the
    /// row's exit, which for an event row is its own time.
    te: Vec<u32>,
    strata: Vec<StratumLayout>,
    /// Number of event times over all strata.
    n_times: usize,
    /// For the sum of squared cluster risk totals: the change points of each
    /// cluster within a stratum, grouped, each `(index, position, adds)`.
    points: Vec<(u32, u32, bool)>,
    group_offset: Vec<usize>,
    /// Stratum of each group.
    group_stratum: Vec<u32>,
    /// Number of events of each cluster, unweighted.
    pub(super) events: Vec<u32>,
    /// Whether every case weight is 1.
    pub(super) unit_weights: bool,
}

/// What [`Layout::new`] reads.
pub(super) struct Rows<'a> {
    pub(super) x: &'a [f64],
    pub(super) p: usize,
    pub(super) start: &'a [f64],
    pub(super) stop: &'a [f64],
    pub(super) event: &'a [bool],
    pub(super) weight: &'a [f64],
    pub(super) stratum: &'a [u32],
    pub(super) n_strata: usize,
    /// Dense cluster index of each row, `u32::MAX` for a row left out.
    pub(super) cluster: &'a [u32],
    pub(super) g: usize,
    pub(super) offset: Option<&'a [f64]>,
    pub(super) efron: bool,
}

fn to_u32(value: usize) -> u32 {
    u32::try_from(value).expect("the entry point checks that the row count fits in u32")
}

impl Layout {
    /// The layout of the rows of positive weight; `x` holds the fitted columns
    /// only, `p` per row of the data.
    pub(super) fn new(rows: &Rows<'_>) -> Self {
        let n = rows.stop.len();
        let p = rows.p;
        let used: Vec<usize> = (0..n).filter(|&i| rows.weight[i] > 0.0).collect();
        let total: f64 = used.iter().map(|&i| rows.weight[i]).sum();
        let mut mean = vec![0.0; p];
        let mut mean_offset = 0.0;
        for &i in &used {
            let c = rows.weight[i];
            for (m, &v) in mean.iter_mut().zip(&rows.x[i * p..(i + 1) * p]) {
                *m += c * v;
            }
            if let Some(o) = rows.offset {
                mean_offset += c * o[i];
            }
        }
        for m in &mut mean {
            *m /= total;
        }
        mean_offset /= total;

        let mut events = vec![0u32; rows.g];
        let mut unit_weights = true;
        for &i in &used {
            if rows.event[i] {
                events[rows.cluster[i] as usize] += 1;
            }
            if rows.weight[i] - 1.0 != 0.0 {
                unit_weights = false;
            }
        }

        let mut by_stratum: Vec<Vec<usize>> = vec![Vec::new(); rows.n_strata.max(1)];
        for &i in &used {
            by_stratum[rows.stratum[i] as usize].push(i);
        }
        let mut layout = Self {
            p,
            g: rows.g,
            efron: rows.efron,
            x: Vec::new(),
            weight: Vec::new(),
            offset: Vec::new(),
            event: Vec::new(),
            cluster: Vec::new(),
            pe: Vec::new(),
            ps: Vec::new(),
            te: Vec::new(),
            strata: Vec::new(),
            n_times: 0,
            points: Vec::new(),
            group_offset: vec![0],
            group_stratum: Vec::new(),
            events,
            unit_weights,
        };
        for (s, members) in by_stratum.iter().enumerate() {
            let mut times: Vec<f64> = members
                .iter()
                .filter(|&&i| rows.event[i])
                .map(|&i| rows.stop[i])
                .collect();
            times.sort_by(|a, b| b.total_cmp(a));
            times.dedup();
            let k = times.len();
            let first = layout.n_times;
            let base = first + s;
            // (exit index, entry index, row)
            let mut keyed: Vec<(usize, usize, usize)> = members
                .iter()
                .map(|&i| {
                    let e = times.partition_point(|&t| t > rows.stop[i]);
                    let st = times.partition_point(|&t| t > rows.start[i]);
                    (e, st, i)
                })
                .filter(|&(e, st, _)| e < st)
                .collect();
            keyed.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then(rows.event[b.2].cmp(&rows.event[a.2]))
                    .then(a.2.cmp(&b.2))
            });
            let first_row = layout.weight.len();
            let mut dying = vec![0u32; k];
            for &(e, st, i) in &keyed {
                layout.x.extend(
                    rows.x[i * p..(i + 1) * p]
                        .iter()
                        .zip(&mean)
                        .map(|(v, m)| v - m),
                );
                layout.weight.push(rows.weight[i]);
                layout
                    .offset
                    .push(rows.offset.map_or(0.0, |o| o[i] - mean_offset));
                layout.event.push(rows.event[i]);
                layout.cluster.push(rows.cluster[i]);
                layout.pe.push(to_u32(base + e));
                layout.ps.push(to_u32(base + st));
                layout.te.push(to_u32(first + e.min(k.saturating_sub(1))));
                if rows.event[i] {
                    dying[e] += 1;
                }
            }
            let last = layout.weight.len();
            let mut removal: Vec<u32> = (first_row..last)
                .filter(|&pos| (layout.ps[pos] as usize - base) < k)
                .map(to_u32)
                .collect();
            removal.sort_by_key(|&pos| (layout.ps[pos as usize], pos));
            // Change points of each cluster in this stratum.
            let mut by_cluster: Vec<usize> = (first_row..last).collect();
            by_cluster.sort_by_key(|&pos| (layout.cluster[pos], pos));
            let mut start = 0;
            while start < by_cluster.len() {
                let c = layout.cluster[by_cluster[start]];
                let mut end = start;
                while end < by_cluster.len() && layout.cluster[by_cluster[end]] == c {
                    end += 1;
                }
                let mut pts: Vec<(u32, u32, bool)> = Vec::with_capacity(2 * (end - start));
                for &pos in &by_cluster[start..end] {
                    pts.push((to_u32(layout.pe[pos] as usize - base), to_u32(pos), true));
                    let st = layout.ps[pos] as usize - base;
                    if st < k {
                        pts.push((to_u32(st), to_u32(pos), false));
                    }
                }
                pts.sort_by_key(|&(index, pos, adds)| (index, adds, pos));
                layout.points.extend(pts);
                layout.group_offset.push(layout.points.len());
                layout.group_stratum.push(to_u32(s));
                start = end;
            }
            layout.strata.push(StratumLayout {
                rows: first_row..last,
                time0: first,
                base,
                times: k,
                removal,
                dying,
            });
            layout.n_times += k;
        }
        layout
    }

    fn n(&self) -> usize {
        self.weight.len()
    }

    fn n_prefix(&self) -> usize {
        self.n_times + self.strata.len()
    }
}

/// The penalty on the log frailties.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Penalty {
    /// No frailty: the log frailties are held at zero.
    None,
    /// Gamma frailty with variance $\theta = 1 / \nu$.
    Gamma { nu: f64 },
    /// Normal log frailties with variance $1 / \text{precision}$, the penalty
    /// $\text{precision} \cdot w^\top w / 2$.
    Gaussian { precision: f64 },
}

/// One evaluation of the penalised partial likelihood.
pub(super) struct Eval {
    /// The partial log likelihood.
    pub(super) loglik: f64,
    /// The penalised log likelihood, the partial less the penalty.
    pub(super) ppl: f64,
    /// The gradient of the penalised log likelihood, `p` coefficients and
    /// then `g` log frailties.
    pub(super) grad: Vec<f64>,
    /// The coefficient block of the information, `p * p`, symmetric.
    a: Vec<f64>,
    /// The cross block, row `i` the derivatives of the score of cluster `i`.
    b: Vec<f64>,
    /// The diagonal of the frailty block, penalty included.
    hdiag: Vec<f64>,
    /// The diagonal of the quadratic part of the frailty block.
    fdiag: Vec<f64>,
    /// The diagonal of the frailty block without the penalty.
    idiag: Vec<f64>,
    /// The second derivative of the penalty in each log frailty.
    pub(super) curvature: Vec<f64>,
    risk: Vec<f64>,
    k1: Vec<f64>,
    k2: Vec<f64>,
    k3: Vec<f64>,
}

/// Coefficients and log frailties.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct State {
    pub(super) beta: Vec<f64>,
    pub(super) w: Vec<f64>,
}

impl State {
    pub(super) fn zero(p: usize, g: usize) -> Self {
        Self {
            beta: vec![0.0; p],
            w: vec![0.0; g],
        }
    }

    /// Shift the log frailties so that the penalty is smallest over shifts,
    /// which leaves the partial likelihood as it is: the mean frailty is 1
    /// for the gamma penalty and the mean log frailty 0 for the Gaussian.
    fn recenter(&mut self, penalty: Penalty) {
        if self.w.is_empty() {
            return;
        }
        let shift = if let Penalty::Gaussian { .. } = penalty {
            self.w.iter().sum::<f64>() / self.w.len() as f64
        } else {
            let mean = self.w.iter().map(|w| math::exp(*w)).sum::<f64>() / self.w.len() as f64;
            math::ln(mean)
        };
        for w in &mut self.w {
            *w -= shift;
        }
    }
}

/// Buffers of the sweep over the event times in
/// [`Layout::subtract_quadratic`], kept across the iterations of a solve.
struct Sweep {
    /// Changes of the cluster-weighted risk total at each prefix position.
    q: Vec<f64>,
    /// The cluster-weighted total over the events at each event time.
    qe: Vec<f64>,
    /// Prefix sums over each stratum's event times of the coefficient of a
    /// row's risk-set term.
    phi: Vec<f64>,
    /// The coefficient of a row's event term at each event time.
    psi: Vec<f64>,
}

/// The factorised preconditioner, the information with its frailty block
/// replaced by the diagonal.
pub(super) struct Preconditioner {
    /// $A - B^\top \operatorname{diag}(1 / \text{hdiag}) B$, factorised by `ldl`.
    schur: Vec<f64>,
    rank: usize,
}

impl Layout {
    /// The partial likelihood, its score and the pieces of its information at
    /// `state`, or `None` when a risk score or a denominator is not finite.
    #[expect(
        clippy::too_many_lines,
        reason = "one sweep that forms every sum of the evaluation"
    )]
    pub(super) fn evaluate(&self, state: &State, penalty: Penalty) -> Option<Eval> {
        let (p, n, g) = (self.p, self.n(), self.g);
        let frail = !matches!(penalty, Penalty::None);
        let eta: Vec<f64> = (0..n)
            .map(|j| {
                let mut value: f64 = self.x[j * p..(j + 1) * p]
                    .iter()
                    .zip(&state.beta)
                    .map(|(x, b)| x * b)
                    .sum();
                value += self.offset[j];
                if frail {
                    value += state.w[self.cluster[j] as usize];
                }
                value
            })
            .collect();
        let mut risk = vec![0.0; n];
        epistat_kernels::math::exp_into(&eta, &mut risk);
        for (r, &w) in risk.iter_mut().zip(&self.weight) {
            *r *= w;
            if !r.is_finite() {
                return None;
            }
        }
        let t = self.n_times;
        let mut h = vec![0.0; t];
        let mut gq = vec![0.0; t];
        let mut k1 = vec![0.0; t];
        let mut k2 = vec![0.0; t];
        let mut k3 = vec![0.0; t];
        let mut m1 = vec![0.0; t * p];
        let mut m2 = vec![0.0; t * p];
        let mut loglik = 0.0;
        let mut score = vec![0.0; p];
        let mut a = vec![0.0; p * p];
        let mut s1 = vec![0.0; p];
        let mut s2 = vec![0.0; p * p];
        let mut e1 = vec![0.0; p];
        let mut e2 = vec![0.0; p * p];
        let mut d1 = vec![0.0; p];
        let mut quot = vec![0.0; p];
        let mut leaving_rows = Gathered::default();
        for stratum in &self.strata {
            let mut s0 = 0.0;
            s1.fill(0.0);
            s2.fill(0.0);
            let mut cursor = stratum.rows.start;
            let mut leaving = 0usize;
            for k in 0..stratum.times {
                let block = cursor;
                while cursor < stratum.rows.end && self.pe[cursor] as usize - stratum.base == k {
                    s0 += risk[cursor];
                    cursor += 1;
                }
                moments::add_rows(
                    p,
                    &self.x[block * p..cursor * p],
                    &risk[block..cursor],
                    &mut s1,
                    &mut s2,
                );
                leaving_rows.clear();
                while leaving < stratum.removal.len() {
                    let pos = stratum.removal[leaving] as usize;
                    if self.ps[pos] as usize - stratum.base != k {
                        break;
                    }
                    s0 -= risk[pos];
                    leaving_rows.push(-risk[pos], &self.x[pos * p..(pos + 1) * p]);
                    leaving += 1;
                }
                leaving_rows.add_to(p, &mut s1, &mut s2);
                let d = stratum.dying[k] as usize;
                let mut e0 = 0.0;
                e1.fill(0.0);
                e2.fill(0.0);
                let mut wsum = 0.0;
                for pos in block..block + d {
                    let c = self.weight[pos];
                    wsum += c;
                    loglik += c * eta[pos];
                    for (sc, &x) in score.iter_mut().zip(&self.x[pos * p..(pos + 1) * p]) {
                        *sc += c * x;
                    }
                    e0 += risk[pos];
                }
                moments::add_rows(
                    p,
                    &self.x[block * p..(block + d) * p],
                    &risk[block..block + d],
                    &mut e1,
                    &mut e2,
                );
                let (terms, u, spread) = if self.efron {
                    (d, wsum / d as f64, 1.0 / d as f64)
                } else {
                    (1, wsum, 0.0)
                };
                let tt = stratum.time0 + k;
                for term in 0..terms {
                    let f = term as f64 * spread;
                    let d0 = s0 - f * e0;
                    if !(d0.is_finite() && d0 > 0.0) {
                        return None;
                    }
                    for ((v, &r), &e) in d1.iter_mut().zip(&s1).zip(&e1) {
                        *v = r - f * e;
                    }
                    loglik -= u * math::ln(d0);
                    moments::quotients(&d1, d0, &mut quot);
                    for (sc, &q) in score.iter_mut().zip(&quot) {
                        *sc -= u * q;
                    }
                    moments::add_information(p, u, d0, f, &s2, &e2, &quot, &mut a);
                    let inv = u / d0;
                    let inv2 = inv / d0;
                    h[tt] += inv;
                    gq[tt] += f * inv;
                    k1[tt] += inv2;
                    k2[tt] += f * inv2;
                    k3[tt] += f * f * inv2;
                    for (col, &v) in d1.iter().enumerate() {
                        m1[tt * p + col] += inv2 * v;
                        m2[tt * p + col] += f * inv2 * v;
                    }
                }
            }
        }
        for r in 0..p {
            for c in 0..r {
                a[c * p + r] = a[r * p + c];
            }
        }
        if !(loglik.is_finite() && score.iter().all(|v| v.is_finite())) {
            return None;
        }
        let mut grad = score;
        grad.resize(p + g, 0.0);
        let mut b = vec![0.0; g * p];
        let mut hdiag = vec![0.0; g];
        let mut fdiag = vec![0.0; g];
        let mut curvature = vec![0.0; g];
        let mut ppl = loglik;
        let mut idiag = Vec::new();
        if frail {
            let hp = self.prefix(&h, 1);
            let k1p = self.prefix(&k1, 1);
            let m1p = self.prefix(&m1, p);
            let mut dm = vec![0.0; p];
            for (j, &r) in risk.iter().enumerate() {
                let (pe, ps, te) = (
                    self.pe[j] as usize,
                    self.ps[j] as usize,
                    self.te[j] as usize,
                );
                let ev = self.event[j];
                let mut dh = hp[ps] - hp[pe];
                if ev {
                    dh -= gq[te];
                }
                for (col, v) in dm.iter_mut().enumerate() {
                    *v = m1p[ps * p + col] - m1p[pe * p + col];
                    if ev {
                        *v -= m2[te * p + col];
                    }
                }
                let i = self.cluster[j] as usize;
                let mut gw = -r * dh;
                if ev {
                    gw += self.weight[j];
                }
                grad[p + i] += gw;
                hdiag[i] += r * dh;
                let x = &self.x[j * p..(j + 1) * p];
                for (col, (&xv, &mv)) in x.iter().zip(&dm).enumerate() {
                    b[i * p + col] += r * (xv * dh - mv);
                }
            }
            self.squared_totals(&risk, &k1p, &k2, &k3, &mut fdiag);
            for i in 0..g {
                hdiag[i] -= fdiag[i];
            }
            idiag.clone_from(&hdiag);
            match penalty {
                Penalty::Gamma { nu } => {
                    let mut pen = 0.0;
                    for (i, &w) in state.w.iter().enumerate() {
                        let z = math::exp(w);
                        pen += z - w;
                        grad[p + i] -= nu * (z - 1.0);
                        curvature[i] = nu * z;
                        hdiag[i] += nu * z;
                    }
                    ppl -= nu * pen;
                }
                Penalty::Gaussian { precision } => {
                    let mut pen = 0.0;
                    for (i, &w) in state.w.iter().enumerate() {
                        pen += w * w;
                        grad[p + i] -= precision * w;
                        curvature[i] = precision;
                        hdiag[i] += precision;
                    }
                    ppl -= 0.5 * precision * pen;
                }
                Penalty::None => unreachable!("frail excludes no penalty"),
            }
        }
        if !(ppl.is_finite() && grad.iter().all(|v| v.is_finite())) {
            return None;
        }
        Some(Eval {
            loglik,
            ppl,
            grad,
            a,
            b,
            hdiag,
            fdiag,
            idiag,
            curvature,
            risk,
            k1,
            k2,
            k3,
        })
    }

    /// Prefix sums over each stratum's event times of `values`, `width` per
    /// time: entry `base + k` is the sum over the first `k` times of the
    /// stratum, with `base = time0 + s`.
    fn prefix(&self, values: &[f64], width: usize) -> Vec<f64> {
        let mut out = vec![0.0; self.n_prefix() * width];
        for stratum in &self.strata {
            let base = stratum.base;
            for k in 0..stratum.times {
                for c in 0..width {
                    out[(base + k + 1) * width + c] =
                        out[(base + k) * width + c] + values[(stratum.time0 + k) * width + c];
                }
            }
        }
        out
    }

    /// The diagonal of the quadratic part of the frailty block: for each
    /// cluster the sum over event times of $k_1 R^2 - 2 k_2 R E + k_3 E^2$, with
    /// $R$ the cluster's risk total and $E$ its total over the events at the
    /// time, from the change points of the cluster's risk total.
    fn squared_totals(&self, risk: &[f64], k1p: &[f64], k2: &[f64], k3: &[f64], out: &mut [f64]) {
        for (group, &s) in self.group_stratum.iter().enumerate() {
            let stratum = &self.strata[s as usize];
            let base = stratum.base;
            let points = &self.points[self.group_offset[group]..self.group_offset[group + 1]];
            let cluster = self.cluster[points[0].1 as usize] as usize;
            let mut total = 0.0;
            let mut sum = 0.0;
            let mut i = 0;
            while i < points.len() {
                let index = points[i].0 as usize;
                let mut dying = 0.0;
                while i < points.len() && points[i].0 as usize == index {
                    let (_, pos, adds) = points[i];
                    let r = risk[pos as usize];
                    if adds {
                        total += r;
                        if self.event[pos as usize] {
                            dying += r;
                        }
                    } else {
                        total -= r;
                    }
                    i += 1;
                }
                let next = if i < points.len() {
                    points[i].0 as usize
                } else {
                    stratum.times
                };
                sum += total * total * (k1p[base + next] - k1p[base + index]);
                if self.efron && dying != 0.0 {
                    let tt = stratum.time0 + index;
                    sum += -2.0 * k2[tt] * total * dying + k3[tt] * dying * dying;
                }
            }
            out[cluster] += sum;
        }
    }

    /// The buffers of [`Layout::subtract_quadratic`] for this layout.
    fn sweep(&self) -> Sweep {
        Sweep {
            q: vec![0.0; self.n_prefix()],
            qe: vec![0.0; self.n_times],
            phi: vec![0.0; self.n_prefix()],
            psi: vec![0.0; self.n_times],
        }
    }

    /// `out` $= H v$ for the whole information $H$ at `ev`, `v` and `out` of
    /// length `p + g`.
    fn multiply(&self, ev: &Eval, v: &[f64], out: &mut [f64], sweep: &mut Sweep) {
        let (p, g) = (self.p, self.g);
        let (vb, vw) = v.split_at(p);
        let (ob, ow) = out.split_at_mut(p);
        for (r, o) in ob.iter_mut().enumerate() {
            let mut s = 0.0;
            for (&a, &vc) in ev.a[r * p..(r + 1) * p].iter().zip(vb) {
                s += a * vc;
            }
            *o = s;
        }
        for i in 0..g {
            let row = &ev.b[i * p..(i + 1) * p];
            let mut s = 0.0;
            for (c, &bv) in row.iter().enumerate() {
                ob[c] += bv * vw[i];
                s += bv * vb[c];
            }
            ow[i] = s + (ev.hdiag[i] + ev.fdiag[i]) * vw[i];
        }
        self.subtract_quadratic(ev, vw, ow, sweep);
    }

    /// `out` is reduced by $F v$ for the quadratic part $F$ of the frailty block at `ev`,
    /// by a sweep over the event times; `v` and `out` of length `g`.
    fn subtract_quadratic(&self, ev: &Eval, vw: &[f64], ow: &mut [f64], sweep: &mut Sweep) {
        let n = self.n();
        let Sweep { q, qe, phi, psi } = sweep;
        q.fill(0.0);
        qe.fill(0.0);
        for j in 0..n {
            let y = ev.risk[j] * vw[self.cluster[j] as usize];
            q[self.pe[j] as usize] += y;
            q[self.ps[j] as usize] -= y;
            if self.event[j] {
                qe[self.te[j] as usize] += y;
            }
        }
        // phi[base] stays 0 for every stratum and psi is written in full.
        for stratum in &self.strata {
            let base = stratum.base;
            let mut running = 0.0;
            for k in 0..stratum.times {
                running += q[base + k];
                let tt = stratum.time0 + k;
                let f = running * ev.k1[tt] - qe[tt] * ev.k2[tt];
                psi[tt] = running * ev.k2[tt] - qe[tt] * ev.k3[tt];
                phi[base + k + 1] = phi[base + k] + f;
            }
        }
        for j in 0..n {
            let mut v = phi[self.ps[j] as usize] - phi[self.pe[j] as usize];
            if self.event[j] {
                v -= psi[self.te[j] as usize];
            }
            ow[self.cluster[j] as usize] -= ev.risk[j] * v;
        }
    }

    /// The preconditioner at `ev`, or `None` when the diagonal of the frailty
    /// block is not positive or the Schur complement is not positive definite.
    pub(super) fn preconditioner(&self, ev: &Eval) -> Option<Preconditioner> {
        let (p, g) = (self.p, self.g);
        if ev.hdiag.iter().any(|&d| !(d.is_finite() && d > 0.0)) {
            return None;
        }
        let mut schur = ev.a.clone();
        for i in 0..g {
            let row = &ev.b[i * p..(i + 1) * p];
            let inv = 1.0 / ev.hdiag[i];
            for r in 0..p {
                let br = row[r] * inv;
                for c in 0..=r {
                    schur[r * p + c] -= br * row[c];
                }
            }
        }
        for r in 0..p {
            for c in 0..r {
                schur[c * p + r] = schur[r * p + c];
            }
        }
        let pivots = ldl::factorise(&mut schur, p, TOLER_CHOL);
        if !pivots.clean || pivots.rank < p {
            return None;
        }
        Some(Preconditioner {
            schur,
            rank: pivots.rank,
        })
    }

    /// $z = M^{-1} r$ for the preconditioner $M$.
    fn precondition(&self, ev: &Eval, m: &Preconditioner, r: &[f64], z: &mut [f64]) {
        let (p, g) = (self.p, self.g);
        debug_assert_eq!(m.rank, p);
        let (rb, rw) = r.split_at(p);
        let mut t = rb.to_vec();
        for (i, &rwi) in rw.iter().enumerate() {
            let yw = rwi / ev.hdiag[i];
            for (c, tv) in t.iter_mut().enumerate() {
                *tv -= ev.b[i * p + c] * yw;
            }
        }
        ldl::solve(&m.schur, p, &mut t);
        let (zb, zw) = z.split_at_mut(p);
        zb.copy_from_slice(&t);
        for i in 0..g {
            let row = &ev.b[i * p..(i + 1) * p];
            let mut s = rw[i];
            for (c, &bv) in row.iter().enumerate() {
                s -= bv * t[c];
            }
            zw[i] = s / ev.hdiag[i];
        }
    }

    /// Solve $H x = \text{rhs}$ by conjugate gradients preconditioned by `m`.
    /// Returns the solution and whether the residual fell below the
    /// tolerance.
    pub(super) fn solve(&self, ev: &Eval, m: &Preconditioner, rhs: &[f64]) -> (Vec<f64>, bool) {
        let dim = rhs.len();
        let mut x = vec![0.0; dim];
        let mut r = rhs.to_vec();
        let mut z = vec![0.0; dim];
        self.precondition(ev, m, &r, &mut z);
        let mut dir = z.clone();
        let mut rz: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
        let rz0 = rz;
        if rz0 == 0.0 {
            return (x, true);
        }
        let mut q = vec![0.0; dim];
        let mut sweep = self.sweep();
        for _ in 0..CG_MAX_ITERATIONS.min(2 * dim + 10) {
            self.multiply(ev, &dir, &mut q, &mut sweep);
            let dq: f64 = dir.iter().zip(&q).map(|(a, b)| a * b).sum();
            if !(dq.is_finite() && dq > 0.0) {
                return (x, false);
            }
            let alpha = rz / dq;
            for k in 0..dim {
                x[k] += alpha * dir[k];
                r[k] -= alpha * q[k];
            }
            self.precondition(ev, m, &r, &mut z);
            let rz_new: f64 = r.iter().zip(&z).map(|(a, b)| a * b).sum();
            if rz_new <= CG_TOLERANCE * CG_TOLERANCE * rz0 {
                return (x, true);
            }
            let beta = rz_new / rz;
            rz = rz_new;
            for k in 0..dim {
                dir[k] = z[k] + beta * dir[k];
            }
        }
        (x, false)
    }
}

impl Layout {
    /// The Breslow cumulative hazard of each cluster with its frailty left
    /// out, and the sum over the events of $x^\top\beta + o + \log dH_0$, where $dH_0$
    /// is the Breslow increment with the frailties in the risk scores, less
    /// $\sum_k (d_k \log d_k - d_k)$ over the event times, which puts the
    /// likelihood on the scale of the partial likelihood.
    pub(super) fn breslow_cluster_hazards(&self, state: &State) -> Option<(Vec<f64>, f64)> {
        let (p, n) = (self.p, self.n());
        let eta0: Vec<f64> = (0..n)
            .map(|j| {
                let value: f64 = self.x[j * p..(j + 1) * p]
                    .iter()
                    .zip(&state.beta)
                    .map(|(x, b)| x * b)
                    .sum();
                value + self.offset[j]
            })
            .collect();
        let mut exp_eta: Vec<f64> = eta0
            .iter()
            .zip(&self.cluster)
            .map(|(&value, &c)| value + state.w[c as usize])
            .collect();
        epistat_kernels::math::exp_in_place(&mut exp_eta);
        let mut q = vec![0.0; self.n_prefix()];
        let mut wk = vec![0.0; self.n_times];
        for j in 0..n {
            let r = self.weight[j] * exp_eta[j];
            if !r.is_finite() {
                return None;
            }
            q[self.pe[j] as usize] += r;
            q[self.ps[j] as usize] -= r;
            if self.event[j] {
                wk[self.te[j] as usize] += self.weight[j];
            }
        }
        let mut dh = vec![0.0; self.n_times];
        let mut hp = vec![0.0; self.n_prefix()];
        for stratum in &self.strata {
            let mut s0 = 0.0;
            for k in 0..stratum.times {
                s0 += q[stratum.base + k];
                let tt = stratum.time0 + k;
                dh[tt] = wk[tt] / s0;
                if !(dh[tt].is_finite() && dh[tt] > 0.0) {
                    return None;
                }
                hp[stratum.base + k + 1] = hp[stratum.base + k] + dh[tt];
            }
        }
        let scale: f64 = wk.iter().map(|&d| d * math::ln(d) - d).sum();
        let mut lambda = vec![0.0; self.g];
        let mut events = 0.0;
        epistat_kernels::math::exp_into(&eta0, &mut exp_eta);
        let mut ln_dh = vec![0.0; self.n_times];
        epistat_kernels::math::ln_into(&dh, &mut ln_dh);
        for j in 0..n {
            let base = self.weight[j] * exp_eta[j];
            lambda[self.cluster[j] as usize] +=
                base * (hp[self.ps[j] as usize] - hp[self.pe[j] as usize]);
            if self.event[j] {
                events += self.weight[j] * (eta0[j] + ln_dh[self.te[j] as usize]);
            }
        }
        Some((lambda, events - scale))
    }
}

/// The result of the Newton iteration at one $\theta$.
pub(super) struct Inner {
    pub(super) state: State,
    pub(super) eval: Eval,
    pub(super) iterations: usize,
    pub(super) converged: bool,
}

/// Why the Newton iteration has no result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Failure {
    /// A risk score or a denominator is not finite at the start.
    NotFinite,
    /// The information is not positive definite.
    Information,
}

impl Layout {
    /// The Newton direction at `ev`: $H^{-1}$`grad` and whether the solve met its
    /// tolerance. Without frailty the coefficient block is solved directly.
    fn direction(&self, ev: &Eval, penalty: Penalty) -> Result<(Vec<f64>, bool), Failure> {
        let p = self.p;
        if matches!(penalty, Penalty::None) {
            let mut a = ev.a.clone();
            let pivots = ldl::factorise(&mut a, p, TOLER_CHOL);
            if !pivots.clean || pivots.rank < p {
                return Err(Failure::Information);
            }
            let mut d = ev.grad[..p].to_vec();
            ldl::solve(&a, p, &mut d);
            d.resize(p + self.g, 0.0);
            return Ok((d, true));
        }
        let m = self.preconditioner(ev).ok_or(Failure::Information)?;
        Ok(self.solve(ev, &m, &ev.grad))
    }

    /// Maximise the penalised partial likelihood from `start` by Newton's
    /// method with step halving. Converged when the decrement
    /// $\text{grad}^\top H^{-1} \text{grad}$ at the last accepted point is at most `tolerance`; the step that
    /// it predicts is then taken and the iteration stops.
    pub(super) fn maximise(
        &self,
        start: &State,
        penalty: Penalty,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<Inner, Failure> {
        let frail = !matches!(penalty, Penalty::None);
        let mut state = start.clone();
        if frail {
            state.recenter(penalty);
        } else {
            state.w.fill(0.0);
        }
        let mut ev = self.evaluate(&state, penalty).ok_or(Failure::NotFinite)?;
        let mut iterations = 0;
        let mut converged = false;
        while iterations < max_iterations {
            let (step, _) = self.direction(&ev, penalty)?;
            let decrement: f64 = step.iter().zip(&ev.grad).map(|(a, b)| a * b).sum();
            if !decrement.is_finite() {
                return Err(Failure::Information);
            }
            let mut scale = 1.0;
            let mut accepted = None;
            for _ in 0..=MAX_HALVINGS {
                iterations += 1;
                let mut trial = state.clone();
                for (b, d) in trial.beta.iter_mut().zip(&step) {
                    *b += scale * d;
                }
                if frail {
                    for (w, d) in trial.w.iter_mut().zip(&step[self.p..]) {
                        *w += scale * d;
                    }
                    trial.recenter(penalty);
                }
                if let Some(next) = self.evaluate(&trial, penalty) {
                    let noise = 1e-12 * (1.0 + ev.ppl.abs());
                    if next.ppl >= ev.ppl || (decrement < 1e-6 && next.ppl >= ev.ppl - noise) {
                        accepted = Some((trial, next));
                        break;
                    }
                }
                scale *= 0.5;
                if iterations >= max_iterations {
                    break;
                }
            }
            let Some((trial, next)) = accepted else {
                break;
            };
            state = trial;
            ev = next;
            if decrement <= tolerance {
                converged = true;
                break;
            }
        }
        Ok(Inner {
            state,
            eval: ev,
            iterations,
            converged,
        })
    }
}

/// The covariance matrices of the coefficients at a solution.
pub(super) struct Covariances {
    /// The coefficient block of the inverse of the whole information.
    pub(super) exact: Option<Vec<f64>>,
    /// `exact` less $Y^\top P Y$, with $Y$ the frailty rows of the inverse and $P$
    /// the penalty's curvature, `var2` of `coxph`.
    pub(super) exact_sandwich: Option<Vec<f64>>,
    /// The same two with the frailty block taken as its diagonal.
    pub(super) diagonal: Vec<f64>,
    pub(super) diagonal_sandwich: Vec<f64>,
    /// The diagonal of the frailty block of the inverse of the information
    /// with the diagonal frailty block, `fvar` of `coxph`.
    pub(super) frailty_diagonal: Vec<f64>,
}

impl Layout {
    /// The covariance matrices at `ev`, or `None` when the information is not
    /// positive definite. Without frailty both are the inverse of the
    /// coefficient block.
    pub(super) fn covariances(&self, ev: &Eval, penalty: Penalty) -> Option<Covariances> {
        let (p, g) = (self.p, self.g);
        if matches!(penalty, Penalty::None) {
            let mut a = ev.a.clone();
            let pivots = ldl::factorise(&mut a, p, TOLER_CHOL);
            if !pivots.clean || pivots.rank < p {
                return None;
            }
            let v = ldl::inverse(&a, p);
            return Some(Covariances {
                exact: Some(v.clone()),
                exact_sandwich: Some(v.clone()),
                diagonal: v.clone(),
                diagonal_sandwich: v,
                frailty_diagonal: vec![0.0; g],
            });
        }
        let m = self.preconditioner(ev)?;
        let vs = ldl::inverse(&m.schur, p);
        // Y_s = -diag(1 / hdiag) B V_s, g by p.
        let mut ys = vec![0.0; g * p];
        let mut frailty_diagonal = vec![0.0; g];
        for i in 0..g {
            let row = &ev.b[i * p..(i + 1) * p];
            let inv = 1.0 / ev.hdiag[i];
            let mut quad = 0.0;
            for c in 0..p {
                let mut s = 0.0;
                for (k, &bv) in row.iter().enumerate() {
                    s += bv * vs[k * p + c];
                }
                ys[i * p + c] = -inv * s;
                quad += s * row[c];
            }
            frailty_diagonal[i] = inv + quad * inv * inv;
        }
        let diagonal_sandwich = sandwich(&vs, &ys, &ev.curvature, p, g);
        let mut exact = vec![0.0; p * p];
        let mut y = vec![0.0; g * p];
        let mut ok = true;
        for c in 0..p {
            let mut rhs = vec![0.0; p + g];
            rhs[c] = 1.0;
            let (x, converged) = self.solve(ev, &m, &rhs);
            ok &= converged;
            for r in 0..p {
                exact[r * p + c] = x[r];
            }
            for i in 0..g {
                y[i * p + c] = x[p + i];
            }
        }
        let (exact, exact_sandwich) = if ok {
            symmetrise(&mut exact, p);
            let s = sandwich(&exact, &y, &ev.curvature, p, g);
            (Some(exact), Some(s))
        } else {
            (None, None)
        };
        Some(Covariances {
            exact,
            exact_sandwich,
            diagonal: vs,
            diagonal_sandwich,
            frailty_diagonal,
        })
    }
}

/// The sum of the logarithms of the pivots of an $LDL^\top$ factor of side `p`.
fn pivot_log_sum(factor: &[f64], p: usize) -> f64 {
    (0..p).map(|j| math::ln(factor[j * p + j])).sum()
}

/// The values of `entries`, `(key, item, value)` with keys below `size`,
/// bucketed by key in their order: the offsets of each key's bucket and the
/// `(item, value)` pairs.
fn by_key(
    entries: impl Iterator<Item = (usize, usize, f64)>,
    size: usize,
) -> (Vec<usize>, Vec<(usize, f64)>) {
    let entries: Vec<(usize, usize, f64)> = entries.collect();
    let mut offsets = vec![0usize; size + 1];
    for &(key, _, _) in &entries {
        offsets[key + 1] += 1;
    }
    for k in 0..size {
        offsets[k + 1] += offsets[k];
    }
    let mut next = offsets.clone();
    let mut items = vec![(0, 0.0); entries.len()];
    for (key, item, value) in entries {
        items[next[key]] = (item, value);
        next[key] += 1;
    }
    (offsets, items)
}

fn symmetrise(m: &mut [f64], p: usize) {
    for r in 0..p {
        for c in 0..r {
            let v = f64::midpoint(m[r * p + c], m[c * p + r]);
            m[r * p + c] = v;
            m[c * p + r] = v;
        }
    }
}

/// $V - Y^\top \operatorname{diag}(\text{curvature}) Y$, made exactly symmetric.
fn sandwich(v: &[f64], y: &[f64], curvature: &[f64], p: usize, g: usize) -> Vec<f64> {
    let mut out = v.to_vec();
    for i in 0..g {
        let row = &y[i * p..(i + 1) * p];
        let c = curvature[i];
        for r in 0..p {
            for k in 0..p {
                out[r * p + k] -= row[r] * c * row[k];
            }
        }
    }
    symmetrise(&mut out, p);
    out
}

/// How the log determinant of the frailty block is computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Determinant {
    /// The whole block, by the smaller of its two dense forms.
    Exact,
    /// The diagonal of the block only.
    Diagonal,
    /// The whole block as a dense $G \times G$ matrix.
    Clusters,
    /// The whole block through the $T^{\prime} \times T^{\prime}$ matrix of its low-rank part.
    LowRank,
}

impl Layout {
    /// $\log\det S$ for the Schur complement $S = A - B^\top H_{ww}^{-1} B$ of the
    /// frailty block in the information at `ev`, the information of the
    /// coefficients with the log frailties integrated out: the coefficient
    /// block $A$ itself without frailty, from the preconditioner with the
    /// diagonal form of $H_{ww}$, and as $-\log\det V$ from the coefficient block
    /// $V$ of the inverse of the whole information otherwise. `None` when a
    /// matrix is not positive definite or a conjugate gradient solve does not
    /// meet its tolerance.
    pub(super) fn coefficient_log_det(
        &self,
        ev: &Eval,
        penalty: Penalty,
        how: Determinant,
    ) -> Option<f64> {
        let p = self.p;
        let (mut matrix, sign) = if matches!(penalty, Penalty::None) {
            (ev.a.clone(), 1.0)
        } else if how == Determinant::Diagonal {
            let m = self.preconditioner(ev)?;
            return Some(pivot_log_sum(&m.schur, p));
        } else {
            (self.covariances(ev, penalty)?.exact?, -1.0)
        };
        let pivots = ldl::factorise(&mut matrix, p, TOLER_CHOL);
        if !pivots.clean || pivots.rank < p {
            return None;
        }
        Some(sign * pivot_log_sum(&matrix, p))
    }

    /// The columns $\alpha R(t) + \beta E(t)$ of a factor $A$ with $F = A A^\top$,
    /// one or two per event time: `(time, alpha, beta)`.
    fn low_rank_columns(&self, ev: &Eval) -> Vec<(usize, f64, f64)> {
        let mut columns = Vec::with_capacity(self.n_times);
        for tt in 0..self.n_times {
            let s = ev.k1[tt].sqrt();
            columns.push((tt, s, -ev.k2[tt] / s));
            let rest = ev.k3[tt] - ev.k2[tt] * ev.k2[tt] / ev.k1[tt];
            if rest > 0.0 {
                columns.push((tt, 0.0, rest.sqrt()));
            }
        }
        columns
    }

    /// $\log\det(\sigma^2 H_{ww})$ for the frailty block $H_{ww}$ of the information
    /// at `ev` with the Gaussian penalty of the variance $\sigma^2$ (`variance`), that is
    /// $\log\det(I + \sigma^2 I_{ww})$ with $I_{ww}$ the block without the penalty.
    /// `None` when the matrix is not positive definite.
    pub(super) fn frailty_log_det(
        &self,
        ev: &Eval,
        variance: f64,
        how: Determinant,
    ) -> Option<f64> {
        let g = self.g;
        let how = match how {
            Determinant::Exact if g <= self.low_rank_columns(ev).len() => Determinant::Clusters,
            Determinant::Exact => Determinant::LowRank,
            other => other,
        };
        match how {
            Determinant::Diagonal => {
                let mut total = 0.0;
                for &d in &ev.idiag {
                    let y = variance * d;
                    if !(y.is_finite() && y > -1.0) {
                        return None;
                    }
                    total += math::ln_1p(y);
                }
                Some(total)
            }
            Determinant::Clusters => {
                let mut m = vec![0.0; g * g];
                let mut unit = vec![0.0; g];
                let mut column = vec![0.0; g];
                let mut sweep = self.sweep();
                for i in 0..g {
                    unit[i] = 1.0;
                    column.fill(0.0);
                    self.subtract_quadratic(ev, &unit, &mut column, &mut sweep);
                    unit[i] = 0.0;
                    for (r, &v) in column.iter().enumerate() {
                        m[r * g + i] = variance * v;
                    }
                    m[i * g + i] += 1.0 + variance * (ev.idiag[i] + ev.fdiag[i]);
                }
                cholesky_lower_in_place(&mut m, g, Pivot::Strict)?;
                log_det_from_cholesky(&m, g).ok()
            }
            Determinant::LowRank | Determinant::Exact => self.low_rank_log_det(ev, variance),
        }
    }

    /// $D = I + \sigma^2 \operatorname{diag}(I_{ww} + F)$ of [`Layout::low_rank_log_det`] and
    /// $\log\det D$, or `None` when a diagonal entry is not above 0.
    fn low_rank_diagonal(&self, ev: &Eval, variance: f64) -> Option<(Vec<f64>, f64)> {
        let mut diagonal = vec![0.0; self.g];
        let mut total = 0.0;
        for (i, d) in diagonal.iter_mut().enumerate() {
            let y = variance * (ev.idiag[i] + ev.fdiag[i]);
            if !(y.is_finite() && y > -1.0) {
                return None;
            }
            total += math::ln_1p(y);
            *d = 1.0 + y;
        }
        Some((diagonal, total))
    }

    /// $\log\det(D - \sigma^2 A A^\top)$ with $D = I + \sigma^2 \operatorname{diag}(I_{ww} + F)$ and
    /// $F = A A^\top$, as $\log\det D + \log\det(I - \sigma^2 A^\top D^{-1} A)$.
    fn low_rank_log_det(&self, ev: &Eval, variance: f64) -> Option<f64> {
        let (diagonal, total) = self.low_rank_diagonal(ev, variance)?;
        let columns = self.low_rank_columns(ev);
        let m = columns.len();
        let mut k_matrix = self.low_rank_matrix(ev, &columns, &diagonal, variance);
        cholesky_lower_in_place(&mut k_matrix, m, Pivot::Strict)?;
        Some(total + log_det_from_cholesky(&k_matrix, m).ok()?)
    }

    /// The lower triangle of $I - \sigma^2 A^\top D^{-1} A$, row-major, for the
    /// columns $\alpha R(t) + \beta E(t)$ of $A$.
    ///
    /// Entry $(r, c)$ is formed from three sums over the clusters at the
    /// event times $t$ and $u$ of the two columns,
    ///
    /// $$
    /// \begin{aligned}
    /// RR(t, u) &= \sum_i R_i(t) R_i(u) / D_{ii}, \cr
    /// RE(t, u) &= \sum_i R_i(t) E_i(u) / D_{ii}, \cr
    /// EE(t, u) &= \sum_i E_i(t) E_i(u) / D_{ii},
    /// \end{aligned}
    /// $$
    ///
    /// the last two only at the times with a column with $\beta \ne 0$. A
    /// cluster's risk total $R_i$ is a step function of the event times,
    /// held as its changes at its rows' exits and entries, so $RR$ is the
    /// two-dimensional prefix sum, within each pair of strata, of the
    /// products of the cluster's changes at pairs of times, and $RE$ the
    /// prefix sum in `t` of the products of its changes and its event
    /// totals. A cluster with $c$ changes adds $c^2$ products, at most the
    /// square of the number of event times, so the matrix costs
    /// $O(\sum_i c_i^2 + T^2)$ and does not grow with the rows beyond that.
    ///
    /// The sums are formed one event time `t` at a time, in time order
    /// within each stratum: the row $t$ of $RR$ and $RE$ from the clusters
    /// that change at $t$ and the rows above it, the row of $EE$ and the
    /// column of $RE$ at $t$ from the clusters with an event at $t$. The
    /// entries of the columns at $t$ are then complete, so beside the matrix
    /// only $O(T)$ is held.
    fn low_rank_matrix(
        &self,
        ev: &Eval,
        columns: &[(usize, f64, f64)],
        diagonal: &[f64],
        variance: f64,
    ) -> Vec<f64> {
        let t = self.n_times;
        let none = usize::MAX;
        // Position among the times with an event column of each event time.
        let mut at_event = vec![none; t];
        let mut ne = 0;
        for &(tt, _, beta) in columns {
            if beta != 0.0 && at_event[tt] == none {
                at_event[tt] = ne;
                ne += 1;
            }
        }
        // The groups of change points, cluster by cluster.
        let groups = self.group_stratum.len();
        let cluster_of =
            |group: usize| self.cluster[self.points[self.group_offset[group]].1 as usize] as usize;
        let mut order: Vec<usize> = (0..groups).collect();
        order.sort_by_key(|&group| (cluster_of(group), group));
        // Each cluster's changes of its risk total, (event time, change),
        // and its event totals, (position among event columns, total).
        let mut changes: Vec<(usize, f64)> = Vec::new();
        let mut totals: Vec<(usize, f64)> = Vec::new();
        let mut clusters: Vec<(usize, usize, usize)> = Vec::new();
        let mut start = 0;
        while start < order.len() {
            let cluster = cluster_of(order[start]);
            let mut end = start;
            while end < order.len() && cluster_of(order[end]) == cluster {
                let group = order[end];
                let time0 = self.strata[self.group_stratum[group] as usize].time0;
                let points = &self.points[self.group_offset[group]..self.group_offset[group + 1]];
                let mut i = 0;
                while i < points.len() {
                    let index = points[i].0 as usize;
                    let tt = time0 + index;
                    let mut change = 0.0;
                    let mut dying = 0.0;
                    while i < points.len() && points[i].0 as usize == index {
                        let (_, pos, adds) = points[i];
                        let r = ev.risk[pos as usize];
                        if adds {
                            change += r;
                            if self.event[pos as usize] {
                                dying += r;
                            }
                        } else {
                            change -= r;
                        }
                        i += 1;
                    }
                    changes.push((tt, change));
                    if at_event[tt] != none && dying != 0.0 {
                        totals.push((at_event[tt], dying));
                    }
                }
                end += 1;
            }
            clusters.push((cluster, changes.len(), totals.len()));
            start = end;
        }
        // Each time's clusters, in cluster order, with their change at it,
        // and each event column's clusters with their event total at it.
        let mut ranges = Vec::with_capacity(clusters.len());
        let (mut c0, mut e0) = (0, 0);
        for &(cluster, c1, e1) in &clusters {
            ranges.push((cluster, c0..c1, e0..e1));
            (c0, e0) = (c1, e1);
        }
        let (change_at, change_items) = by_key(
            ranges.iter().enumerate().flat_map(|(k, (_, own, _))| {
                changes[own.clone()].iter().map(move |&(a, x)| (a, k, x))
            }),
            t,
        );
        let (event_at, event_items) = by_key(
            ranges.iter().enumerate().flat_map(|(k, (_, _, events))| {
                totals[events.clone()].iter().map(move |&(a, x)| (a, k, x))
            }),
            ne,
        );
        // Columns sorted by time, so those of one time are consecutive.
        let mut columns_at = vec![0usize; t + 1];
        for &(tt, _, _) in columns {
            columns_at[tt + 1] += 1;
        }
        for k in 0..t {
            columns_at[k + 1] += columns_at[k];
        }
        let m = columns.len();
        let mut k_matrix = vec![0.0; m * m];
        // Row `a` of RR and RE, and the rows before it in its stratum; row
        // `at_event[a]` of EE; and RE at the event column of `a`, down the
        // times up to `a`. Each entry adds the clusters' products in cluster
        // order and is summed as in the whole matrices.
        let (mut rr, mut risk_rows_above) = (vec![0.0; t], vec![0.0; t]);
        let (mut re, mut event_rows_above) = (vec![0.0; ne], vec![0.0; ne]);
        let mut ee = vec![0.0; ne];
        let mut re_down = vec![0.0; t];
        for stratum in &self.strata {
            let rows = stratum.time0..stratum.time0 + stratum.times;
            for a in rows.clone() {
                rr.fill(0.0);
                re.fill(0.0);
                for &(k, x) in &change_items[change_at[a]..change_at[a + 1]] {
                    let (cluster, own, events) = &ranges[k];
                    let xd = x / diagonal[*cluster];
                    for &(b, y) in &changes[own.clone()] {
                        rr[b] += xd * y;
                    }
                    for &(b, y) in &totals[events.clone()] {
                        re[b] += xd * y;
                    }
                }
                // Prefix sums within each stratum: over u along the row of
                // RR, then over t down the rows of RR and RE.
                for other in &self.strata {
                    let mut running = 0.0;
                    for v in &mut rr[other.time0..other.time0 + other.times] {
                        running += *v;
                        *v = running;
                    }
                }
                if a > rows.start {
                    for b in 0..t {
                        rr[b] += risk_rows_above[b];
                    }
                    for b in 0..ne {
                        re[b] += event_rows_above[b];
                    }
                }
                let ea = at_event[a];
                if ea != none {
                    ee.fill(0.0);
                    re_down.fill(0.0);
                    for &(k, x) in &event_items[event_at[ea]..event_at[ea + 1]] {
                        let (cluster, own, events) = &ranges[k];
                        let d = diagonal[*cluster];
                        for &(b, y) in &totals[events.clone()] {
                            ee[b] += x / d * y;
                        }
                        for &(b, y) in &changes[own.clone()] {
                            re_down[b] += y / d * x;
                        }
                    }
                    for other in &self.strata {
                        let end = (other.time0 + other.times).min(a + 1);
                        for b in other.time0 + 1..end {
                            re_down[b] += re_down[b - 1];
                        }
                    }
                }
                for r in columns_at[a]..columns_at[a + 1] {
                    let (_, ar, br) = columns[r];
                    for (c, &(tc, ac, bc)) in columns[..=r].iter().enumerate() {
                        let mut value = 0.0;
                        if ar != 0.0 {
                            let mut s = ac * rr[tc];
                            if bc != 0.0 {
                                s += bc * re[at_event[tc]];
                            }
                            value += ar * s;
                        }
                        if br != 0.0 {
                            let mut s = 0.0;
                            if ac != 0.0 {
                                s += ac * re_down[tc];
                            }
                            if bc != 0.0 {
                                s += bc * ee[at_event[tc]];
                            }
                            value += br * s;
                        }
                        k_matrix[r * m + c] = -variance * value;
                    }
                    k_matrix[r * m + r] += 1.0;
                }
                std::mem::swap(&mut rr, &mut risk_rows_above);
                std::mem::swap(&mut re, &mut event_rows_above);
            }
        }
        k_matrix
    }

    /// The matrix of [`Layout::low_rank_matrix`] in full, formed one column
    /// at a time by a sweep over the rows and the event times, and the
    /// matrix of [`Layout::low_rank_matrix`] itself, for the tests.
    #[cfg(test)]
    pub(super) fn low_rank_matrices(&self, ev: &Eval, variance: f64) -> (Vec<f64>, Vec<f64>) {
        let n = self.n();
        let (diagonal, _) = self
            .low_rank_diagonal(ev, variance)
            .expect("a positive diagonal");
        let columns = self.low_rank_columns(ev);
        let m = columns.len();
        let mut position = vec![0usize; self.n_times];
        for stratum in &self.strata {
            for k in 0..stratum.times {
                position[stratum.time0 + k] = stratum.base + k;
            }
        }
        let mut k_matrix = vec![0.0; m * m];
        let mut v = vec![0.0; self.g];
        let mut q = vec![0.0; self.n_prefix()];
        let mut qe = vec![0.0; self.n_times];
        let mut at_risk = vec![0.0; self.n_times];
        for (c, &(tt, alpha, beta)) in columns.iter().enumerate() {
            v.fill(0.0);
            let pos = position[tt];
            for j in 0..n {
                let (pe, ps) = (self.pe[j] as usize, self.ps[j] as usize);
                if pe <= pos && pos < ps {
                    let mut weight = alpha;
                    if self.event[j] && self.te[j] as usize == tt {
                        weight += beta;
                    }
                    v[self.cluster[j] as usize] += weight * ev.risk[j];
                }
            }
            for (vi, &d) in v.iter_mut().zip(&diagonal) {
                *vi /= d;
            }
            q.fill(0.0);
            qe.fill(0.0);
            for j in 0..n {
                let y = ev.risk[j] * v[self.cluster[j] as usize];
                q[self.pe[j] as usize] += y;
                q[self.ps[j] as usize] -= y;
                if self.event[j] {
                    qe[self.te[j] as usize] += y;
                }
            }
            for stratum in &self.strata {
                let mut running = 0.0;
                for k in 0..stratum.times {
                    running += q[stratum.base + k];
                    at_risk[stratum.time0 + k] = running;
                }
            }
            for (r, &(t2, a2, b2)) in columns.iter().enumerate() {
                k_matrix[r * m + c] = -variance * (a2 * at_risk[t2] + b2 * qe[t2]);
            }
            k_matrix[c * m + c] += 1.0;
        }
        let formed = self.low_rank_matrix(ev, &columns, &diagonal, variance);
        (k_matrix, formed)
    }

    /// The bound on the rounding error of entry `(r, c)` of either form in
    /// [`Layout::low_rank_matrices`]: $\sigma^2$ (`variance`) times the sum of the
    /// absolute values of the products the entry adds, each product of two
    /// rows of a cluster counted at most four times, at the corners of its
    /// rectangle, times $\varepsilon$ and the longest chain of additions, the
    /// products of pairs of rows and two passes over the event times.
    #[cfg(test)]
    pub(super) fn low_rank_bounds(&self, ev: &Eval, variance: f64) -> Vec<f64> {
        let (diagonal, _) = self
            .low_rank_diagonal(ev, variance)
            .expect("a positive diagonal");
        let columns = self.low_rank_columns(ev);
        let mut cluster_risk = vec![0.0; self.g];
        let mut cluster_rows = vec![0usize; self.g];
        for j in 0..self.n() {
            cluster_risk[self.cluster[j] as usize] += ev.risk[j];
            cluster_rows[self.cluster[j] as usize] += 1;
        }
        let pairs: usize = cluster_rows.iter().map(|k| k * k).sum();
        let products: f64 = cluster_risk
            .iter()
            .zip(&diagonal)
            .map(|(r, d)| r * r / d)
            .sum();
        let chain = (pairs + self.n() + 2 * self.n_times) as f64 * f64::EPSILON;
        let m = columns.len();
        let mut bounds = vec![0.0; m * m];
        for (r, &(_, ar, br)) in columns.iter().enumerate() {
            for (c, &(_, ac, bc)) in columns.iter().enumerate() {
                bounds[r * m + c] = variance
                    * 2.0
                    * products
                    * (ar.abs() + br.abs())
                    * (ac.abs() + bc.abs())
                    * chain;
            }
        }
        bounds
    }
}
