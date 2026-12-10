//! The log likelihood of the model on a follow-up table, its score and
//! information, and the maximisation.

use epistat_linalg::MatRef;
use epistat_optim::bfgs::Bfgs;

use super::FlexparScale;
use super::design::Design;
use super::link;
use crate::cox::moments::Gathered;
use crate::ldl;
use crate::par;
use epistat_kernels::math;

const BLOCK: usize = 1024;
const WAVE: usize = 64;

/// The rows of a fit: the columns of the follow-up table and the design.
pub(super) struct Model<'a> {
    pub design: &'a Design,
    pub scale: FlexparScale,
    pub x: MatRef<'a, f64>,
    pub stop: &'a [f64],
    pub start: Option<&'a [f64]>,
    pub event: &'a [i32],
    pub weight: Option<&'a [f64]>,
    pub offset: Option<&'a [f64]>,
    /// The expected hazard of each row at its exit time, for an excess hazard
    /// model.
    pub bhazard: Option<&'a [f64]>,
}

/// The row terms of a block of rows, from [`Model::block`]: for row `k` of
/// the block, its terms (`None` for a row of weight 0, `Err(())` where the
/// derivative of the spline at an event is not positive or the value is not
/// finite) and its design rows `z`, `w` (at an event) and `z0` (with a
/// delayed entry), with the per-row values the terms are formed from.
#[derive(Default)]
pub(super) struct Block {
    q: usize,
    pub terms: Vec<std::result::Result<Option<RowTerms>, ()>>,
    z: Vec<f64>,
    w: Vec<f64>,
    z0: Vec<f64>,
    c: Vec<f64>,
    event: Vec<bool>,
    has_entry: Vec<bool>,
    u: Vec<f64>,
    u0: Vec<f64>,
    eta: Vec<f64>,
    eta0: Vec<f64>,
    ws: Vec<f64>,
    ln_ws: Vec<f64>,
    h: Vec<f64>,
    h0: Vec<f64>,
    p: Vec<f64>,
    p0: Vec<f64>,
    excess: Vec<f64>,
    share: Vec<f64>,
    ln_1p_share: Vec<f64>,
}

impl Block {
    fn resize(&mut self, n: usize, q: usize) {
        self.q = q;
        self.terms.clear();
        self.terms.resize_with(n, || Ok(None));
        for v in [&mut self.z, &mut self.w, &mut self.z0] {
            v.clear();
            v.resize(n * q, 0.0);
        }
        for v in [&mut self.event, &mut self.has_entry] {
            v.clear();
            v.resize(n, false);
        }
        for v in [
            &mut self.c,
            &mut self.u,
            &mut self.u0,
            &mut self.eta,
            &mut self.eta0,
            &mut self.ws,
            &mut self.ln_ws,
            &mut self.h,
            &mut self.h0,
            &mut self.p,
            &mut self.p0,
            &mut self.excess,
            &mut self.share,
            &mut self.ln_1p_share,
        ] {
            v.clear();
            v.resize(n, 0.0);
        }
    }

    /// The design rows `z`, `w` and `z0` of row `k` of the block.
    pub(super) fn rows(&self, k: usize) -> (&[f64], &[f64], &[f64]) {
        let r = k * self.q..(k + 1) * self.q;
        (&self.z[r.clone()], &self.w[r.clone()], &self.z0[r])
    }
}

/// Buffers for one row.
#[cfg(test)]
pub(super) struct Work {
    pub z: Vec<f64>,
    pub w: Vec<f64>,
    pub z0: Vec<f64>,
}

#[cfg(test)]
impl Work {
    pub(super) fn new(q: usize) -> Self {
        Self {
            z: vec![0.0; q],
            w: vec![0.0; q],
            z0: vec![0.0; q],
        }
    }
}

/// One row's log likelihood and the coefficients with which its score and
/// information are built from `z`, `w` and `z0`:
/// `score = sz z + sw w + s0 z0` and
/// $\text{information} = a\thinspace z z^\top + b\thinspace w w^\top + a_0\thinspace z_0 z_0^\top + \text{cross}\thinspace (z w^\top + w z^\top)$.
#[derive(Debug)]
pub(super) struct RowTerms {
    pub ll: f64,
    pub sz: f64,
    pub sw: f64,
    pub s0: f64,
    pub a: f64,
    pub b: f64,
    pub a0: f64,
    pub cross: f64,
    pub has_entry: bool,
}

/// The sum over rows.
#[derive(Clone, Debug)]
pub(super) struct Totals {
    pub ll: f64,
    pub score: Vec<f64>,
    /// Row-major, lower triangle only until [`Totals::symmetrise`].
    pub info: Vec<f64>,
}

impl Totals {
    fn zero(q: usize, derivatives: bool) -> Self {
        Self {
            ll: 0.0,
            score: vec![0.0; if derivatives { q } else { 0 }],
            info: vec![0.0; if derivatives { q * q } else { 0 }],
        }
    }

    fn add(&mut self, other: &Self) {
        self.ll += other.ll;
        for (a, b) in self.score.iter_mut().zip(&other.score) {
            *a += b;
        }
        for (a, b) in self.info.iter_mut().zip(&other.info) {
            *a += b;
        }
    }

    fn symmetrise(&mut self, q: usize) {
        for i in 0..q {
            for j in 0..i {
                self.info[j * q + i] = self.info[i * q + j];
            }
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The rank-one terms $\text{coefficient}\cdot v v^\top$ of the information that have not yet
/// been added to its lower triangle, at most [`PENDING`] of them, added as one
/// run by [`epistat_kernels::rank_one`] in the order they came.
///
/// A row of the run with $\text{coefficient}\cdot v_i = 0$ adds exact zeros to row `i` of
/// the triangle, as `v` is finite. The triangle starts at `+0.0`, and a sum
/// of floating-point values is `-0.0` only when both terms are, so its cells
/// are what they would be with those zeros left out.
struct Pending {
    terms: Gathered,
}

/// The number of rank-one terms held before they are added.
const PENDING: usize = 64;

impl Pending {
    fn push(&mut self, info: &mut [f64], q: usize, coefficient: f64, v: &[f64]) {
        self.terms.push(coefficient, v);
        if self.terms.weights().len() == PENDING {
            self.flush(info, q);
        }
    }

    fn flush(&mut self, info: &mut [f64], q: usize) {
        self.terms.add_to(q, &mut [], info);
        self.terms.clear();
    }
}

/// Adds $\text{coefficient}\cdot v v^\top$ to the lower triangle one row at a time, leaving
/// out the rows with $\text{coefficient}\cdot v_i = 0$: the reference for [`Pending`].
#[cfg(test)]
fn rank_one(info: &mut [f64], q: usize, coefficient: f64, v: &[f64]) {
    for i in 0..q {
        let c = coefficient * v[i];
        if c != 0.0 {
            let row = &mut info[i * q..=i * q + i];
            for (slot, vj) in row.iter_mut().zip(v) {
                *slot += c * vj;
            }
        }
    }
}

/// Adds $\text{coefficient}\cdot (z w^\top + w z^\top)$ to the lower triangle.
fn cross_one(info: &mut [f64], q: usize, coefficient: f64, z: &[f64], w: &[f64]) {
    for i in 0..q {
        for j in 0..=i {
            info[i * q + j] += coefficient * (z[i] * w[j] + w[i] * z[j]);
        }
    }
}

impl Model<'_> {
    pub(super) fn n(&self) -> usize {
        self.stop.len()
    }

    pub(super) fn dim(&self) -> usize {
        self.design.dim()
    }

    /// The terms of rows `range` at `theta` in `block`, as [`Block`]
    /// describes. The logarithms of the times and the exponentials,
    /// logarithms and logistic functions of the linear predictors are formed
    /// over the rows of the block at once, by [`epistat_kernels::math`] except on
    /// the probit scale, whose normal tail has no vector form.
    #[expect(
        clippy::too_many_lines,
        reason = "the phases of one block's row terms, in the order of a row's own"
    )]
    pub(super) fn block(&self, range: std::ops::Range<usize>, theta: &[f64], b: &mut Block) {
        let q = self.dim();
        let n = range.len();
        b.resize(n, q);
        let at = |k: usize| range.start + k;
        // Log times: u = ln t, and u0 = ln t0 for a row with a delayed entry.
        for k in 0..n {
            let i = at(k);
            b.u[k] = self.stop[i];
            b.u0[k] = self.start.map_or(0.0, |s| s[i]);
        }
        math::ln_in_place(&mut b.u);
        for k in 0..n {
            b.has_entry[k] = self.start.is_some_and(|s| s[at(k)] > 0.0);
            if !b.has_entry[k] {
                b.u0[k] = 1.0;
            }
        }
        math::ln_in_place(&mut b.u0);
        // Design rows and linear predictors.
        for k in 0..n {
            let i = at(k);
            b.c[k] = self.weight.map_or(1.0, |w| w[i]);
            b.event[k] = self.event[i] != 0;
            b.eta[k] = 0.0;
            b.eta0[k] = 0.0;
            b.ws[k] = 1.0;
            if b.c[k] == 0.0 {
                continue;
            }
            let off = self.offset.map_or(0.0, |o| o[i]);
            let (u, u0, event, has_entry) = (b.u[k], b.u0[k], b.event[k], b.has_entry[k]);
            let r = k * q..(k + 1) * q;
            let (z, w, z0) = (&mut b.z[r.clone()], &mut b.w[r.clone()], &mut b.z0[r]);
            self.design
                .fill(self.x, i, u, z, if event { Some(&mut *w) } else { None });
            b.eta[k] = dot(z, theta) + off;
            if event {
                b.ws[k] = dot(w, theta);
            }
            if has_entry {
                self.design.fill(self.x, i, u0, z0, None);
                b.eta0[k] = dot(z0, theta) + off;
            }
        }
        // H(eta) and its derivatives, at the exit and at the entry.
        match self.scale {
            FlexparScale::Hazard => {
                math::exp_into(&b.eta, &mut b.h);
                math::exp_into(&b.eta0, &mut b.h0);
            }
            FlexparScale::Odds => {
                math::expit_into(&b.eta, &mut b.p);
                math::log1p_exp_into(&b.eta, &mut b.h);
                math::expit_into(&b.eta0, &mut b.p0);
                math::log1p_exp_into(&b.eta0, &mut b.h0);
            }
            FlexparScale::Probit => {}
        }
        let cumulative = |b: &Block, k: usize, entry: bool| -> (f64, f64, f64) {
            let (eta, h, p) = if entry {
                (b.eta0[k], b.h0[k], b.p0[k])
            } else {
                (b.eta[k], b.h[k], b.p[k])
            };
            match self.scale {
                FlexparScale::Hazard => (h, h, h),
                FlexparScale::Odds => (h, p, p * (1.0 - p)),
                FlexparScale::Probit => link::cumulative(self.scale, eta),
            }
        };
        let log_hazard_factor = |b: &Block, k: usize| -> (f64, f64, f64) {
            let (eta, h, p) = (b.eta[k], b.h[k], b.p[k]);
            match self.scale {
                FlexparScale::Hazard => (eta, 1.0, 0.0),
                FlexparScale::Odds => (eta - h, 1.0 - p, -p * (1.0 - p)),
                FlexparScale::Probit => link::log_hazard_factor(self.scale, eta),
            }
        };
        // At an event: ln ws, and with an expected hazard h* the share of the
        // excess, through e = exp(-log_excess) and ln(1 + h* e).
        math::ln_into(&b.ws, &mut b.ln_ws);
        for k in 0..n {
            b.excess[k] = 0.0;
            if b.c[k] != 0.0 && b.event[k] && b.ws[k] > 0.0 {
                let (g, _, _) = log_hazard_factor(b, k);
                b.excess[k] = -(g + b.ln_ws[k] - b.u[k]);
            }
        }
        math::exp_in_place(&mut b.excess);
        for k in 0..n {
            let expected = self.bhazard.map_or(0.0, |h| h[at(k)]);
            b.share[k] = if expected > 0.0 {
                expected * b.excess[k]
            } else {
                0.0
            };
        }
        math::ln_1p_into(&b.share, &mut b.ln_1p_share);
        for k in 0..n {
            let i = at(k);
            let c = b.c[k];
            if c == 0.0 {
                b.terms[k] = Ok(None);
                continue;
            }
            let (h, h1, h2) = cumulative(b, k, false);
            let mut ll = -h;
            let (mut sz, mut sw, mut a, mut bb) = (-h1, 0.0, h2, 0.0);
            let mut cross = 0.0;
            if b.event[k] {
                let ws = b.ws[k];
                if ws.is_nan() || ws <= 0.0 {
                    b.terms[k] = Err(());
                    continue;
                }
                let (g, g1, g2) = log_hazard_factor(b, k);
                let log_excess = g + b.ln_ws[k] - b.u[k];
                match self.bhazard.map(|h| h[i]) {
                    Some(expected) if expected > 0.0 => {
                        // ln(h* + h_E) with h_E = exp(log_excess), and r the
                        // share of the excess in the observed hazard.
                        let r = 1.0 / (1.0 + expected * b.excess[k]);
                        ll += log_excess + b.ln_1p_share[k];
                        sz += r * g1;
                        sw = r / ws;
                        a += -r * (1.0 - r) * g1 * g1 - r * g2;
                        bb = r * r / (ws * ws);
                        cross = -r * (1.0 - r) * g1 / ws;
                    }
                    _ => {
                        ll += log_excess;
                        sz += g1;
                        sw = 1.0 / ws;
                        a -= g2;
                        bb = 1.0 / (ws * ws);
                    }
                }
            }
            let has_entry = b.has_entry[k];
            let (mut s0, mut a0) = (0.0, 0.0);
            if has_entry {
                let (h0, h01, h02) = cumulative(b, k, true);
                ll += h0;
                s0 = h01;
                a0 = -h02;
            }
            b.terms[k] = if ll.is_finite() {
                Ok(Some(RowTerms {
                    ll: c * ll,
                    sz: c * sz,
                    sw: c * sw,
                    s0: c * s0,
                    a: c * a,
                    b: c * bb,
                    a0: c * a0,
                    cross: c * cross,
                    has_entry,
                }))
            } else {
                Err(())
            };
        }
    }

    /// The terms of row `i` at `theta` one row at a time, with the scalar
    /// functions of the C library, with `work.z`, `work.w` and `work.z0` set:
    /// the reference for [`Model::block`]. `None` for a row of weight 0,
    /// `Err(())` where the derivative of the spline in an event row is not
    /// positive or the value is not finite.
    #[cfg(test)]
    pub(super) fn row(
        &self,
        i: usize,
        theta: &[f64],
        work: &mut Work,
    ) -> std::result::Result<Option<RowTerms>, ()> {
        let c = self.weight.map_or(1.0, |w| w[i]);
        if c == 0.0 {
            return Ok(None);
        }
        let event = self.event[i] != 0;
        let u = math::ln(self.stop[i]);
        let off = self.offset.map_or(0.0, |o| o[i]);
        self.design.fill(
            self.x,
            i,
            u,
            &mut work.z,
            if event { Some(&mut work.w) } else { None },
        );
        let eta = dot(&work.z, theta) + off;
        let (h, h1, h2) = link::cumulative(self.scale, eta);
        let mut ll = -h;
        let (mut sz, mut sw, mut a, mut b) = (-h1, 0.0, h2, 0.0);
        let mut cross = 0.0;
        if event {
            let ws = dot(&work.w, theta);
            if ws.is_nan() || ws <= 0.0 {
                return Err(());
            }
            let (g, g1, g2) = link::log_hazard_factor(self.scale, eta);
            let log_excess = g + math::ln(ws) - u;
            match self.bhazard.map(|h| h[i]) {
                Some(expected) if expected > 0.0 => {
                    // ln(h* + h_E) with h_E = exp(log_excess), and r the share
                    // of the excess in the observed hazard.
                    let r = 1.0 / (1.0 + expected * math::exp(-log_excess));
                    ll += log_excess + math::ln_1p(expected * math::exp(-log_excess));
                    sz += r * g1;
                    sw = r / ws;
                    a += -r * (1.0 - r) * g1 * g1 - r * g2;
                    b = r * r / (ws * ws);
                    cross = -r * (1.0 - r) * g1 / ws;
                }
                _ => {
                    ll += log_excess;
                    sz += g1;
                    sw = 1.0 / ws;
                    a -= g2;
                    b = 1.0 / (ws * ws);
                }
            }
        }
        let start = self.start.map_or(0.0, |s| s[i]);
        let has_entry = start > 0.0;
        let (mut s0, mut a0) = (0.0, 0.0);
        if has_entry {
            let u0 = math::ln(start);
            self.design.fill(self.x, i, u0, &mut work.z0, None);
            let eta0 = dot(&work.z0, theta) + off;
            let (h0, h01, h02) = link::cumulative(self.scale, eta0);
            ll += h0;
            s0 = h01;
            a0 = -h02;
        }
        if !ll.is_finite() {
            return Err(());
        }
        Ok(Some(RowTerms {
            ll: c * ll,
            sz: c * sz,
            sw: c * sw,
            s0: c * s0,
            a: c * a,
            b: c * b,
            a0: c * a0,
            cross: c * cross,
            has_entry,
        }))
    }

    /// The log likelihood and, with `derivatives`, the score and information.
    /// `None` where the model is undefined: a derivative of the spline that is
    /// not positive at an event, or a non-finite value.
    pub(super) fn evaluate(&self, theta: &[f64], derivatives: bool) -> Option<Totals> {
        let q = self.dim();
        let make = |range: std::ops::Range<usize>| -> std::result::Result<Totals, ()> {
            let mut block = Block::default();
            let mut t = Totals::zero(q, derivatives);
            let mut pending = Pending {
                terms: Gathered::default(),
            };
            self.block(range, theta, &mut block);
            for k in 0..block.terms.len() {
                let Some(r) = block.terms[k].as_ref().map_err(|&()| ())? else {
                    continue;
                };
                let (z, w, z0) = block.rows(k);
                t.ll += r.ll;
                if derivatives {
                    for j in 0..q {
                        t.score[j] += r.sz * z[j]
                            + r.sw * w[j]
                            + if r.has_entry { r.s0 * z0[j] } else { 0.0 };
                    }
                    pending.push(&mut t.info, q, r.a, z);
                    if r.b != 0.0 {
                        pending.push(&mut t.info, q, r.b, w);
                    }
                    if r.has_entry {
                        pending.push(&mut t.info, q, r.a0, z0);
                    }
                    if r.cross != 0.0 {
                        pending.flush(&mut t.info, q);
                        cross_one(&mut t.info, q, r.cross, z, w);
                    }
                }
            }
            if derivatives {
                pending.flush(&mut t.info, q);
            }
            Ok(t)
        };
        let mut total =
            par::try_ordered_reduce(self.n(), BLOCK, WAVE, make, |t: &mut Totals, p| t.add(&p))
                .ok()?;
        if derivatives {
            total.symmetrise(q);
        }
        Some(total)
    }
}

/// How the maximisation ended.
pub(super) struct Maximum {
    pub theta: Vec<f64>,
    pub totals: Totals,
    pub iterations: usize,
    pub converged: bool,
    /// Whether the estimate is Newton's from the minimum BFGS found.
    pub after_bfgs: bool,
}

/// Newton's method with step halving in the region where the model is
/// defined. The step solves `(I + r D) delta = score`, with the information
/// `I` and a ridge `r` of zero where `I` is positive definite, otherwise the
/// smallest of a ladder that makes it so. A fit that does not converge in
/// `max_iterations` or cannot improve along a step goes to BFGS and then back
/// to Newton.
pub(super) fn maximise(
    model: &Model<'_>,
    start: &[f64],
    tolerance: f64,
    max_iterations: usize,
) -> Option<Maximum> {
    let mut theta = start.to_vec();
    let mut used = 0_usize;
    let mut best = newton(model, &mut theta, tolerance, max_iterations, &mut used)?;
    if !best.converged {
        let q = theta.len();
        let f = |x: &[f64]| match model.evaluate(x, true) {
            Some(t) => (-t.ll, t.score.iter().map(|s| -s).collect()),
            None => (1e300, vec![0.0; q]),
        };
        let minimum = Bfgs::new()
            .max_iterations(200_usize)
            .policy(epistat_core::FitPolicy::strict().accept_non_convergence())
            .minimise(&best.theta, f, None);
        if let Ok(m) = minimum
            && m.value.is_finite()
            && m.value < 1e299
            && -m.value >= best.totals.ll
        {
            let mut again = m.x;
            if let Some(n) = newton(model, &mut again, tolerance, max_iterations, &mut used) {
                best = Maximum {
                    after_bfgs: true,
                    ..n
                };
            }
        }
    }
    best.iterations = used;
    Some(best)
}

fn newton(
    model: &Model<'_>,
    theta: &mut [f64],
    tolerance: f64,
    max_iterations: usize,
    used: &mut usize,
) -> Option<Maximum> {
    let q = theta.len();
    let mut current = model.evaluate(theta, true)?;
    let mut converged = false;
    for _ in 0..max_iterations {
        *used += 1;
        let (delta, ridge) = step(&current, q);
        let decrement = dot(&delta, &current.score);
        let scale = 1.0 + current.ll.abs();
        let finishing = ridge == 0.0 && decrement <= tolerance * scale;
        let mut alpha = 1.0;
        let mut accepted = false;
        for _ in 0..40 {
            let candidate: Vec<f64> = theta
                .iter()
                .zip(&delta)
                .map(|(t, d)| t + alpha * d)
                .collect();
            if let Some(t) = model.evaluate(&candidate, false)
                && (t.ll >= current.ll || (finishing && t.ll >= current.ll - 1e-12 * scale))
            {
                theta.copy_from_slice(&candidate);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if accepted {
            current = model.evaluate(theta, true)?;
        }
        if finishing {
            converged = true;
            break;
        }
        if !accepted {
            break;
        }
    }
    Some(Maximum {
        theta: theta.to_vec(),
        totals: current,
        iterations: 0,
        converged,
        after_bfgs: false,
    })
}

/// The Newton step and the ridge used.
fn step(totals: &Totals, q: usize) -> (Vec<f64>, f64) {
    let largest = (0..q)
        .map(|i| totals.info[i * q + i])
        .fold(0.0_f64, f64::max);
    let mut ridge = 0.0;
    for attempt in 0..14 {
        let mut a = totals.info.clone();
        for i in 0..q {
            a[i * q + i] += ridge * largest.max(1e-300);
        }
        let pivots = ldl::factorise(&mut a, q, 1e-13);
        if pivots.clean && pivots.rank == q {
            let mut y = totals.score.clone();
            ldl::solve(&a, q, &mut y);
            return (y, ridge);
        }
        ridge = if attempt == 0 { 1e-8 } else { ridge * 10.0 };
    }
    // A ridge as large as this makes the step a short gradient step.
    let scale = 1.0 / (largest.max(1e-300) * ridge);
    (totals.score.iter().map(|s| s * scale).collect(), ridge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flexpar::design::{Spline, TvcTerm};
    use crate::flexpar::start;
    use epistat_kernels::math;
    use epistat_linalg::Mat;

    /// Each row's terms from the block, with the vector functions, against
    /// one row at a time with the C library's, on every scale, with delayed
    /// entries, weights of 0, an offset, an expected hazard and a
    /// time-varying effect.
    #[test]
    fn block_terms_are_the_row_terms() {
        let n = 1500;
        let mut state = 5u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let x = Mat::<f64>::from_fn(n, 2, |_, _| uniform() * 2.0 - 1.0);
        let stop: Vec<f64> = (0..n).map(|_| 0.05 + 9.0 * uniform()).collect();
        let start: Vec<f64> = (0..n)
            .map(|i| {
                if i % 3 == 0 {
                    stop[i] * uniform() * 0.9
                } else {
                    0.0
                }
            })
            .collect();
        let event: Vec<i32> = (0..n).map(|_| i32::from(uniform() < 0.5)).collect();
        let weight: Vec<f64> = (0..n)
            .map(|i| if i % 17 == 4 { 0.0 } else { 0.5 + uniform() })
            .collect();
        let offset: Vec<f64> = (0..n).map(|_| 0.1 * uniform()).collect();
        let bhazard: Vec<f64> = (0..n)
            .map(|i| if i % 5 == 0 { 0.0 } else { 0.05 * uniform() })
            .collect();
        let mut events: Vec<f64> = (0..n)
            .filter(|&i| event[i] != 0)
            .map(|i| math::ln(stop[i]))
            .collect();
        events.sort_by(f64::total_cmp);
        let design = Design {
            baseline: Spline::new(&start::quantile_knots(&events, 3).unwrap()).unwrap(),
            kept: vec![0, 1],
            tvc: vec![TvcTerm {
                column: 1,
                spline: Spline::new(&start::quantile_knots(&events, 1).unwrap()).unwrap(),
            }],
            n_columns: 2,
        };
        let q = design.dim();
        for scale in [
            FlexparScale::Hazard,
            FlexparScale::Odds,
            FlexparScale::Probit,
        ] {
            for excess in [false, true] {
                let model = Model {
                    design: &design,
                    scale,
                    x: x.as_ref(),
                    stop: &stop,
                    start: Some(&start),
                    event: &event,
                    weight: Some(&weight),
                    offset: Some(&offset),
                    bhazard: excess.then_some(&bhazard[..]),
                };
                let theta = start::starting_values(
                    &design,
                    scale,
                    &stop,
                    Some(&start),
                    &event,
                    Some(&weight),
                );
                let mut block = Block::default();
                let mut work = Work::new(q);
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs()));
                for from in (0..n).step_by(700) {
                    let range = from..(from + 700).min(n);
                    model.block(range.clone(), &theta, &mut block);
                    for (k, i) in range.enumerate() {
                        let want = model.row(i, &theta, &mut work);
                        match (&block.terms[k], &want) {
                            (Ok(Some(g)), Ok(Some(w))) => {
                                for (a, b) in [
                                    (g.ll, w.ll),
                                    (g.sz, w.sz),
                                    (g.sw, w.sw),
                                    (g.s0, w.s0),
                                    (g.a, w.a),
                                    (g.b, w.b),
                                    (g.a0, w.a0),
                                    (g.cross, w.cross),
                                ] {
                                    assert!(close(a, b), "{scale:?} row {i}: {a} against {b}");
                                }
                                let (z, w, z0) = block.rows(k);
                                assert!(z.iter().zip(&work.z).all(|(a, b)| close(*a, *b)));
                                if event[i] != 0 {
                                    assert!(w.iter().zip(&work.w).all(|(a, b)| close(*a, *b)));
                                }
                                if g.has_entry {
                                    assert!(z0.iter().zip(&work.z0).all(|(a, b)| close(*a, *b)));
                                }
                            }
                            (Ok(None), Ok(None)) | (Err(()), Err(())) => {}
                            (got, want) => panic!("{scale:?} row {i}: {got:?} against {want:?}"),
                        }
                    }
                }
            }
        }
    }

    /// Terms as a row of the model gives them: `z` dense, `w` zero outside
    /// its first columns, some coefficients zero, and a cross term on some
    /// rows, through [`Pending`] against one term at a time.
    #[test]
    fn pending_terms_add_as_one_term_at_a_time() {
        let mut state = 41u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        for q in [1, 4, 6, 10, 11, 17] {
            for rows in [1, 30, 200] {
                let mut want = vec![0.0; q * q];
                let mut got = vec![0.0; q * q];
                let mut pending = Pending {
                    terms: Gathered::default(),
                };
                for row in 0..rows {
                    let z: Vec<f64> = (0..q).map(|_| uniform()).collect();
                    let w: Vec<f64> = (0..q)
                        .map(|j| if j < q.div_ceil(2) { uniform() } else { 0.0 })
                        .collect();
                    let a = if row % 9 == 4 { 0.0 } else { uniform() };
                    let b = uniform();
                    let cross = if row % 4 == 1 { uniform() } else { 0.0 };
                    rank_one(&mut want, q, a, &z);
                    rank_one(&mut want, q, b, &w);
                    pending.push(&mut got, q, a, &z);
                    pending.push(&mut got, q, b, &w);
                    if cross != 0.0 {
                        cross_one(&mut want, q, cross, &z, &w);
                        pending.flush(&mut got, q);
                        cross_one(&mut got, q, cross, &z, &w);
                    }
                }
                pending.flush(&mut got, q);
                for i in 0..q {
                    for j in 0..=i {
                        assert_eq!(
                            got[i * q + j].to_bits(),
                            want[i * q + j].to_bits(),
                            "q = {q}, rows = {rows}, cell {i}, {j}"
                        );
                    }
                }
            }
        }
    }
}
