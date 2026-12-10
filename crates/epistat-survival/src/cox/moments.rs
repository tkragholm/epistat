//! The moment sums of the Cox risk-set sweep and the information update from
//! them.
//!
//! The sums $\sum c x$ and the lower triangle of $\sum c x x^\top$ over a run of
//! rows are added by [`epistat_kernels::rank_one`], which holds the triangle in
//! vector registers for the whole run and adds each row's terms in row order,
//! with no fused multiply-add. A run of consecutive rows is added in place;
//! rows at scattered positions are first copied into a [`Gathered`] run. The
//! cells above the diagonal of the second moment are never written or read.

/// Adds $c_i x_i$ to `m1` and $c_i x_i x_i^\top$ to the lower triangle of `m2`
/// (a full $p \times p$ array, or empty when the second moment is not wanted) for
/// each row `i` of the row-major `x`, which has `p` columns and one row per
/// entry of `c`, in row order.
pub(crate) fn add_rows(p: usize, x: &[f64], c: &[f64], m1: &mut [f64], m2: &mut [f64]) {
    epistat_kernels::rank_one::add_rows(p, x, c, m1, m2);
}

/// Rows from scattered positions, copied one after another with their
/// weights, so that they are added to the moment sums as one run.
#[derive(Clone, Default)]
pub(crate) struct Gathered {
    x: Vec<f64>,
    c: Vec<f64>,
}

impl Gathered {
    pub(crate) fn clear(&mut self) {
        self.x.clear();
        self.c.clear();
    }

    /// Appends the row `x` with weight `c`.
    pub(crate) fn push(&mut self, c: f64, x: &[f64]) {
        self.c.push(c);
        self.x.extend_from_slice(x);
    }

    /// The weights of the rows, in the order pushed.
    pub(crate) fn weights(&self) -> &[f64] {
        &self.c
    }

    /// [`add_rows`] over the rows pushed, in the order pushed.
    pub(crate) fn add_to(&self, p: usize, m1: &mut [f64], m2: &mut [f64]) {
        add_rows(p, &self.x, &self.c, m1, m2);
    }
}

/// [`add_rows`] for one row, written out in the order of operations it
/// keeps: the reference the tests of the sweeps compare with.
#[cfg(test)]
pub(crate) fn add(c: f64, x: &[f64], m1: &mut [f64], m2: &mut [f64]) {
    let p = x.len();
    for a in 0..p {
        let cx = c * x[a];
        m1[a] += cx;
        if !m2.is_empty() {
            for (cell, &xb) in m2[a * p..=a * p + a].iter_mut().zip(x) {
                *cell += cx * xb;
            }
        }
    }
}

/// The quotients `d1[a] / d0`, formed once per column.
pub(crate) fn quotients(d1: &[f64], d0: f64, e: &mut [f64]) {
    for (q, &d) in e.iter_mut().zip(d1) {
        *q = d / d0;
    }
}

/// Adds $u (d_2 / d_0 - e_a e_b)$ to the lower triangle of `information`, with
/// $d_2 = \text{risk} - \text{fraction} \cdot \text{dying}$ cell by cell and $e$ from [`quotients`].
pub(crate) fn add_information(
    p: usize,
    u: f64,
    d0: f64,
    fraction: f64,
    risk: &[f64],
    dying: &[f64],
    e: &[f64],
    information: &mut [f64],
) {
    for a in 0..p {
        let ea = e[a];
        let range = a * p..=a * p + a;
        for (((cell, &r), &d), &eb) in information[range.clone()]
            .iter_mut()
            .zip(&risk[range.clone()])
            .zip(&dying[range])
            .zip(&e[..=a])
        {
            let d2 = r - fraction * d;
            *cell += u * (d2 / d0 - ea * eb);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_information(
        p: usize,
        u: f64,
        d0: f64,
        fraction: f64,
        risk: &[f64],
        dying: &[f64],
        d1: &[f64],
        information: &mut [f64],
    ) {
        for a in 0..p {
            for b in 0..=a {
                let d2 = risk[a * p + b] - fraction * dying[a * p + b];
                information[a * p + b] += u * (d2 / d0 - (d1[a] / d0) * (d1[b] / d0));
            }
        }
    }

    fn values(state: &mut u64, n: usize) -> Vec<f64> {
        (0..n)
            .map(|_| {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((*state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
            })
            .collect()
    }

    #[test]
    fn sums_and_information_equal_the_reference_bit_for_bit() {
        let mut state = 7u64;
        for p in [1usize, 2, 3, 5, 7, 8, 9, 15, 16, 17, 20, 33] {
            for second in [true, false] {
                let size = if second { p * p } else { 0 };
                let (mut m1, mut m2) = (vec![0.0; p], vec![0.0; size]);
                let (mut r1, mut r2) = (vec![0.0; p], vec![0.0; size]);
                let (mut d1m, mut d2m) = (vec![0.0; p], vec![0.0; size]);
                let x = values(&mut state, 50 * p);
                let c: Vec<f64> = (0..50)
                    .map(|row| {
                        let sign = if row % 7 == 3 { -0.75 } else { 1.25 };
                        sign * (1.0 + f64::from(row) / 9.0)
                    })
                    .collect();
                // Runs of 1 to 9 rows, as a sweep adds them between event
                // times, against one row at a time.
                let mut from = 0;
                for len in (1..10).cycle() {
                    let to = (from + len).min(50);
                    add_rows(p, &x[from * p..to * p], &c[from..to], &mut m1, &mut m2);
                    if to == 50 {
                        break;
                    }
                    from = to;
                }
                let mut gathered = Gathered::default();
                for (row, &w) in c.iter().enumerate() {
                    add(w, &x[row * p..(row + 1) * p], &mut r1, &mut r2);
                    if row % 5 == 0 {
                        gathered.push(w, &x[row * p..(row + 1) * p]);
                    }
                }
                gathered.add_to(p, &mut d1m, &mut d2m);
                assert_eq!(bits(&m1), bits(&r1), "m1, p = {p}");
                if !second {
                    continue;
                }
                for a in 0..p {
                    for b in 0..=a {
                        assert_eq!(m2[a * p + b].to_bits(), r2[a * p + b].to_bits());
                    }
                }
                let d0 = 41.5;
                let fraction = 0.5;
                let d1: Vec<f64> = (0..p).map(|a| m1[a] - fraction * d1m[a]).collect();
                let mut e = vec![0.0; p];
                quotients(&d1, d0, &mut e);
                let (mut info, mut expected) = (vec![0.25; p * p], vec![0.25; p * p]);
                add_information(p, 0.8, d0, fraction, &m2, &d2m, &e, &mut info);
                reference_information(p, 0.8, d0, fraction, &r2, &d2m, &d1, &mut expected);
                for a in 0..p {
                    for b in 0..=a {
                        assert_eq!(
                            info[a * p + b].to_bits(),
                            expected[a * p + b].to_bits(),
                            "information, p = {p}"
                        );
                    }
                }
            }
        }
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }
}
