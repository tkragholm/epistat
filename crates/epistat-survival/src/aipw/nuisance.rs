//! The influence of the estimated propensity and censoring models on the
//! weighting estimator, [`super::Nuisance::Estimated`].
//!
//! The estimator of [`super::AipwEstimator::Iptw`] is
//! $\hat F_a(t) = \sum_i \phi_i / n$ with
//! $\phi_i = \mathbf{1}(A_i = a) \thinspace Y_i(t) \exp(L_i)$ and the log weight
//! $L_i = -\log \pi_a(z_i) + \Lambda^C_i(T_i^-)$, or $-\log G_i(T_i^-)$ with the
//! product limit. With the nuisance parameters $\theta$ estimated, the
//! influence of a person $u$ gains
//! $\sum_i \phi_i \thinspace (\partial L_i / \partial \theta) \thinspace \mathrm{IF}_ u(\theta) / n$
//! for each of them, with $\mathrm{IF}_ u$ on the per-unit scale.
//!
//! The propensity model is logistic with coefficients $\alpha$:
//! $\partial(-\log \pi_1) / \partial \alpha = -(1 - \pi_1) z$ and
//! $\partial(-\log \pi_0) / \partial \alpha = \pi_1 z$, 0 for a propensity at a
//! limit of the truncation, and $\mathrm{IF}_ u(\alpha)$ is $n$ times the dfbeta
//! of the fit, `estfun %*% bread / n` of sandwich.
//!
//! A Kaplan-Meier censoring curve of group $g$ has the Nelson-Aalen hazard
//!
//! $$
//! \Lambda_g(s^-) = \sum_{l: t_l \lt s} \frac{d_l}{Y_l}
//! $$
//!
//! over its censoring times, with
//!
//! $$
//! \mathrm{IF}_ u = n \sum_{l: t_l \lt s} \Bigl[ \frac{dN^C_u(t_l)}{Y_l}
//!   {}- \frac{d_l \thinspace \mathbf{1}(T_u \ge t_l)}{Y_l^2} \Bigr]
//! $$
//!
//! for a person of the group and 0 for another. The term
//! $-\log G(s^-) = -\sum_{l} \log(1 - d_l / Y_l)$ has $1 / (Y_l - d_l)$ and
//! $d_l / (Y_l (Y_l - d_l))$ in the place of $1 / Y_l$ and $d_l / Y_l^2$. With
//! $W_l = \sum_{i \in g,\thinspace T_i \gt t_l} \phi_i$ the term of person $u$ is
//!
//! $$
//! \sum_l W_l \Bigl[ \frac{dN^C_u(t_l)}{Y_l}
//!   {}- \frac{d_l \thinspace \mathbf{1}(T_u \ge t_l)}{Y_l^2} \Bigr],
//! $$
//!
//! a suffix sum over the persons and a prefix sum over the censoring times, so
//! it costs $O(n + J)$ per column.
//!
//! A Cox censoring model has $\Lambda^C_i(s) = s_i \Lambda_0(s)$ with
//! $s_i = \exp(x_i^\top c)$ and the Breslow baseline
//! $\Lambda_0(s) = \sum_{l: t_l \le s} d_l / S_{0l}$, with
//! $S_{0l} = \sum_{j: T_j \ge t_l} s_j$ and
//! $S_{1l} = \sum_{j: T_j \ge t_l} s_j x_j$. Then
//!
//! $$
//! \begin{aligned}
//! \mathrm{IF}_ u(\Lambda^C_i(s^-)) &= s_i \bigl[ \Lambda_0(s^-) \thinspace x_i^\top \mathrm{IF}_ u(c)
//!   {}+ \mathrm{IF}_ u(\Lambda_0(s^-)) \bigr] \cr
//! \mathrm{IF}_ u(\Lambda_0(s^-)) &= n \sum_{l: t_l \lt s} \Bigl[ \frac{dN^C_u(t_l)}{S_{0l}}
//!   {}- \frac{d_l \thinspace \mathbf{1}(T_u \ge t_l) \thinspace s_u}{S_{0l}^2} \Bigr]
//!   {}- K(s^-)^\top \mathrm{IF}_ u(c) \cr
//! K(s^-) &= \sum_{l: t_l \lt s} \frac{d_l \thinspace S_{1l}}{S_{0l}^2}
//! \end{aligned}
//! $$
//!
//! with $\mathrm{IF}_ u(c) = n V r_u$, $V$ the model-based covariance of the
//! fit, and $r_u$ the score residuals. The baseline part is a suffix and a
//! prefix sum as above, with $W_l = \sum_{i: T_i \gt t_l} \phi_i s_i$, and the
//! coefficient part is $D^\top V r_u$ with
//! $D = \sum_i \phi_i s_i \bigl(\Lambda_0(T_i^-) x_i - K(T_i^-)\bigr)$.
//! These are the terms of `iidCox` of riskRegression for the Breslow baseline,
//! which `ate` adds with `known.nuisance = FALSE`.

use epistat_linalg::MatRef;

/// The propensity model's part: the design, the propensity of the treatment,
/// whether it was truncated, and the dfbeta of its coefficients, row-major
/// $n \times k$.
pub(super) struct Propensity<'a> {
    pub z: MatRef<'a, f64>,
    pub p1: &'a [f64],
    pub trimmed: &'a [bool],
    pub dfbeta: &'a [f64],
}

/// The censoring model's part.
pub(super) enum Censoring<'a> {
    None,
    KaplanMeier {
        group: &'a [u32],
        product_limit: bool,
    },
    Cox {
        x: MatRef<'a, f64>,
        /// $\exp(x_i^\top c)$ of each person.
        score: &'a [f64],
        /// The model-based covariance of the coefficients, row-major `p x p`.
        covariance: &'a [f64],
        /// The score residuals, one vector of `n` per column.
        residuals: &'a [Vec<f64>],
    },
}

/// The follow-up of the persons and the values `phi`, `n` rows of `columns`.
pub(super) struct Persons<'a> {
    pub stop: &'a [f64],
    pub status: &'a [i32],
    pub treated: &'a [bool],
    pub phi: &'a [f64],
    pub columns: usize,
}

/// Add the nuisance terms to `values`, column-major $n \times \text{columns}$ per-unit
/// influences.
pub(super) fn add(
    p: &Persons<'_>,
    propensity: &Propensity<'_>,
    censoring: &Censoring<'_>,
    values: &mut [f64],
) {
    add_propensity(p, propensity, values);
    match censoring {
        Censoring::None => {}
        Censoring::KaplanMeier {
            group,
            product_limit,
        } => add_kaplan_meier(p, group, *product_limit, values),
        Censoring::Cox {
            x,
            score,
            covariance,
            residuals,
        } => add_cox(p, *x, score, covariance, residuals, values),
    }
}

fn add_propensity(p: &Persons<'_>, m: &Propensity<'_>, values: &mut [f64]) {
    let n = p.stop.len();
    let k = m.z.ncols();
    // D[c][j] = sum_i phi_ic dL_i / d alpha_j.
    let mut d = vec![0.0; p.columns * k];
    for i in 0..n {
        if m.trimmed[i] {
            continue;
        }
        let slope = if p.treated[i] {
            -(1.0 - m.p1[i])
        } else {
            m.p1[i]
        };
        for c in 0..p.columns {
            let f = p.phi[i * p.columns + c];
            if f == 0.0 {
                continue;
            }
            for j in 0..k {
                d[c * k + j] += f * slope * m.z[(i, j)];
            }
        }
    }
    for c in 0..p.columns {
        let column = &mut values[c * n..(c + 1) * n];
        let dc = &d[c * k..(c + 1) * k];
        for (u, v) in column.iter_mut().enumerate() {
            let row = &m.dfbeta[u * k..(u + 1) * k];
            *v += dc.iter().zip(row).map(|(a, b)| a * b).sum::<f64>();
        }
    }
}

/// The censoring times of a set of persons with the number censored and the
/// number at risk at each, and for each person the number of times before
/// its exit, the number at or before it, and its own censoring time.
struct Process {
    times: Vec<f64>,
    d: Vec<f64>,
    at_risk: Vec<f64>,
    before: Vec<usize>,
    through: Vec<usize>,
    own: Vec<Option<usize>>,
}

impl Process {
    fn new(rows: &[usize], stop: &[f64], status: &[i32]) -> Self {
        let mut exits: Vec<f64> = rows.iter().map(|&i| stop[i]).collect();
        exits.sort_by(f64::total_cmp);
        let mut times: Vec<f64> = rows
            .iter()
            .filter(|&&i| status[i] == 0)
            .map(|&i| stop[i])
            .collect();
        times.sort_by(f64::total_cmp);
        let mut d = Vec::new();
        let mut jumps: Vec<f64> = Vec::new();
        for &t in &times {
            if jumps.last().is_some_and(|&last| last.total_cmp(&t).is_eq()) {
                *d.last_mut().unwrap_or(&mut 0.0) += 1.0;
            } else {
                jumps.push(t);
                d.push(1.0);
            }
        }
        let at_risk: Vec<f64> = jumps
            .iter()
            .map(|&u| (exits.len() - exits.partition_point(|&t| t < u)) as f64)
            .collect();
        let before = rows
            .iter()
            .map(|&i| jumps.partition_point(|&u| u < stop[i]))
            .collect();
        let through: Vec<usize> = rows
            .iter()
            .map(|&i| jumps.partition_point(|&u| u <= stop[i]))
            .collect();
        let own = rows
            .iter()
            .zip(&through)
            .map(|(&i, &t)| (status[i] == 0).then(|| t - 1))
            .collect();
        Self {
            times: jumps,
            d,
            at_risk,
            before,
            through,
            own,
        }
    }

    /// $W_l = \sum_{i: T_i \gt t_l} \text{weight}_ i$ for each censoring time, from the
    /// weights of the persons of the process in their order.
    fn suffix(&self, weight: impl Fn(usize) -> f64) -> Vec<f64> {
        let mut bucket = vec![0.0; self.d.len() + 1];
        for (r, &b) in self.before.iter().enumerate() {
            bucket[b] += weight(r);
        }
        // Person r adds to every l < before[r].
        let mut w = vec![0.0; self.d.len()];
        let mut running = 0.0;
        for l in (0..self.d.len()).rev() {
            running += bucket[l + 1];
            w[l] = running;
        }
        w
    }
}

fn add_kaplan_meier(p: &Persons<'_>, group: &[u32], product_limit: bool, values: &mut [f64]) {
    let n = p.stop.len();
    let groups = group.iter().copied().max().map_or(0, |g| g as usize + 1);
    let mut by_group: Vec<Vec<usize>> = vec![Vec::new(); groups];
    for (i, &g) in group.iter().enumerate() {
        by_group[g as usize].push(i);
    }
    for rows in &by_group {
        let process = Process::new(rows, p.stop, p.status);
        let jumps = process.d.len();
        // The derivatives with respect to a person's own jump and at-risk
        // indicator at each censoring time.
        let (own, risk): (Vec<f64>, Vec<f64>) = (0..jumps)
            .map(|l| {
                let (d, y) = (process.d[l], process.at_risk[l]);
                if product_limit {
                    (1.0 / (y - d), d / (y * (y - d)))
                } else {
                    (1.0 / y, d / (y * y))
                }
            })
            .unzip();
        for c in 0..p.columns {
            let w = process.suffix(|r| p.phi[rows[r] * p.columns + c]);
            let mut prefix = vec![0.0; jumps + 1];
            for l in 0..jumps {
                prefix[l + 1] = prefix[l] + w[l] * risk[l];
            }
            let column = &mut values[c * n..(c + 1) * n];
            for (r, &u) in rows.iter().enumerate() {
                let jump = process.own[r].map_or(0.0, |l| w[l] * own[l]);
                column[u] += jump - prefix[process.through[r]];
            }
        }
    }
}

fn add_cox(
    p: &Persons<'_>,
    x: MatRef<'_, f64>,
    score: &[f64],
    covariance: &[f64],
    residuals: &[Vec<f64>],
    values: &mut [f64],
) {
    let n = p.stop.len();
    let k = x.ncols();
    let rows: Vec<usize> = (0..n).collect();
    let process = Process::new(&rows, p.stop, p.status);
    let jumps = process.d.len();
    // S0 and S1 at each censoring time, from the persons at risk.
    let mut order: Vec<usize> = rows.clone();
    order.sort_by(|&a, &b| p.stop[b].total_cmp(&p.stop[a]));
    let mut s0 = vec![0.0; jumps];
    let mut s1 = vec![0.0; jumps * k];
    {
        let (mut acc0, mut acc1) = (0.0, vec![0.0; k]);
        let mut next = 0;
        // The censoring times from the last, each with the persons whose exit
        // is at or after it.
        for l in (0..jumps).rev() {
            while next < n && p.stop[order[next]] >= process.times[l] {
                let i = order[next];
                acc0 += score[i];
                for j in 0..k {
                    acc1[j] += score[i] * x[(i, j)];
                }
                next += 1;
            }
            s0[l] = acc0;
            s1[l * k..(l + 1) * k].copy_from_slice(&acc1);
        }
    }
    // Lambda_0 and K just before each person's exit, by prefix sums.
    let mut lam = vec![0.0; jumps + 1];
    let mut kk = vec![0.0; (jumps + 1) * k];
    for l in 0..jumps {
        let d = process.d[l];
        lam[l + 1] = lam[l] + d / s0[l];
        for j in 0..k {
            kk[(l + 1) * k + j] = kk[l * k + j] + d * s1[l * k + j] / (s0[l] * s0[l]);
        }
    }
    let own: Vec<f64> = (0..jumps).map(|l| 1.0 / s0[l]).collect();
    let risk: Vec<f64> = (0..jumps).map(|l| process.d[l] / (s0[l] * s0[l])).collect();
    for c in 0..p.columns {
        // The coefficient part, D' V, then times r_u.
        let mut dvec = vec![0.0; k];
        for i in 0..n {
            let f = p.phi[i * p.columns + c];
            if f == 0.0 {
                continue;
            }
            let b = process.before[i];
            for j in 0..k {
                dvec[j] += f * score[i] * (lam[b] * x[(i, j)] - kk[b * k + j]);
            }
        }
        let dv: Vec<f64> = (0..k)
            .map(|j| (0..k).map(|m| dvec[m] * covariance[m * k + j]).sum())
            .collect();
        let w = process.suffix(|i| p.phi[i * p.columns + c] * score[i]);
        let mut prefix = vec![0.0; jumps + 1];
        for l in 0..jumps {
            prefix[l + 1] = prefix[l] + w[l] * risk[l];
        }
        let column = &mut values[c * n..(c + 1) * n];
        for (u, v) in column.iter_mut().enumerate() {
            let jump = process.own[u].map_or(0.0, |l| w[l] * own[l]);
            let base = jump - score[u] * prefix[process.through[u]];
            let coefficients: f64 = (0..k).map(|j| dv[j] * residuals[j][u]).sum();
            *v += base + coefficients;
        }
    }
}
