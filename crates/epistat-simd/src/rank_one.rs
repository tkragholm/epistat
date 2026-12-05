//! `sum_i c_i x_i` and the lower triangle of `sum_i c_i x_i x_i'` over a run
//! of rows, added to running sums: the moment sums of a Cox risk set, an
//! information matrix built row by row, a weighted Gram matrix.
//!
//! Added one row at a time, each row loads and stores the whole lower
//! triangle. Here a run of rows is added in one call, and for up to
//! [`IN_REGISTERS`] columns the triangle stays in vector registers for the
//! whole run, loaded and stored once.
//!
//! # Order of operations
//!
//! For each row `i` of the run in order, with `p` columns:
//!
//! ```text
//! first[a]          += c_i * x_ia                 a < p
//! second[a * p + b] += (c_i * x_ia) * x_ib        b <= a < p
//! ```
//!
//! each product rounded before it is added, as a loop over the rows that
//! calls `first[a] += c * x[a]` and `second[a * p + b] += (c * x[a]) * x[b]`
//! gives it. No multiply is fused with an addition, so the bits are those of
//! that loop at every level. Cells above the diagonal of `second` are not
//! touched. A run of fewer than four rows is added without a choice of
//! level, since the registers then save less than the choice costs.

use fearless_simd::{Simd, f64x4, prelude::*};

use crate::Level;

/// The largest number of columns whose lower triangle is held in registers
/// for a whole run; above it each row loads and stores the triangle.
pub const IN_REGISTERS: usize = 10;

/// The shortest run that chooses its level.
const DISPATCH_FROM: usize = 4;

/// Where the rows of a run are: consecutive rows of `x`, or the rows listed.
#[derive(Clone, Copy)]
enum Run<'a> {
    Consecutive(usize),
    Listed(&'a [usize]),
}

impl Run<'_> {
    #[inline(always)]
    fn len(self) -> usize {
        match self {
            Self::Consecutive(n) => n,
            Self::Listed(rows) => rows.len(),
        }
    }

    #[inline(always)]
    fn row(self, k: usize) -> usize {
        match self {
            Self::Consecutive(_) => k,
            Self::Listed(rows) => rows[k],
        }
    }
}

/// Adds `c_i x_i` to `first` and `c_i x_i x_i'` to the lower triangle of
/// `second` for every row `i` of the row-major `x`, which has `p` columns and
/// one row per entry of `c`, in row order (see the [module](self)). `first`
/// has `p` entries, or none to leave out the first moment; `second` has
/// `p * p` entries, row-major, or none to leave out the second.
///
/// ```
/// use epistat_simd::rank_one::add_rows;
///
/// let x = [1.0, 2.0, 3.0, 4.0];
/// let (mut first, mut second) = (vec![0.0; 2], vec![0.0; 4]);
/// add_rows(2, &x, &[1.0, 0.5], &mut first, &mut second);
/// assert_eq!(first, [2.5, 4.0]);
/// assert_eq!(second, [5.5, 0.0, 8.0, 12.0]);
/// ```
///
/// # Panics
///
/// Panics when `x` does not have `p * c.len()` entries, or `first` or
/// `second` has a length other than those above.
pub fn add_rows(p: usize, x: &[f64], c: &[f64], first: &mut [f64], second: &mut [f64]) {
    add_rows_at(crate::level(), p, x, c, first, second);
}

#[doc(hidden)]
pub fn add_rows_at(
    level: Level,
    p: usize,
    x: &[f64],
    c: &[f64],
    first: &mut [f64],
    second: &mut [f64],
) {
    assert_eq!(x.len(), p * c.len(), "p entries of x for every row");
    add(level, p, x, c, Run::Consecutive(c.len()), first, second);
}

/// [`add_rows`] over the rows of `x` listed in `rows`, in the order listed:
/// row `i = rows[k]` has its values at `x[i * p..(i + 1) * p]` and its
/// coefficient at `c[i]`.
///
/// # Panics
///
/// Panics when a listed row is not a row of `x` and `c`, or `first` or
/// `second` has a length other than those of [`add_rows`].
pub fn add_listed_rows(
    p: usize,
    x: &[f64],
    c: &[f64],
    rows: &[usize],
    first: &mut [f64],
    second: &mut [f64],
) {
    add_listed_rows_at(crate::level(), p, x, c, rows, first, second);
}

#[doc(hidden)]
pub fn add_listed_rows_at(
    level: Level,
    p: usize,
    x: &[f64],
    c: &[f64],
    rows: &[usize],
    first: &mut [f64],
    second: &mut [f64],
) {
    assert!(
        rows.iter().all(|&i| i < c.len() && (i + 1) * p <= x.len()),
        "listed rows within x and c"
    );
    add(level, p, x, c, Run::Listed(rows), first, second);
}

fn add(
    level: Level,
    p: usize,
    x: &[f64],
    c: &[f64],
    run: Run<'_>,
    first: &mut [f64],
    second: &mut [f64],
) {
    assert!(
        first.is_empty() || first.len() == p,
        "p first moments or none"
    );
    assert!(
        second.is_empty() || second.len() == p * p,
        "p * p second moments or none"
    );
    if run.len() < DISPATCH_FROM {
        row_by_row(p, x, c, run, first, second);
        return;
    }
    macro_rules! fixed {
        ($simd:ident, $($n:literal)*) => {
            match p {
                $($n => in_registers::<_, $n>($simd, x, c, run, first, second),)*
                _ => row_by_row(p, x, c, run, first, second),
            }
        };
    }
    fearless_simd::dispatch!(level, simd => fixed!(simd, 1 2 3 4 5 6 7 8 9 10));
}

/// One row at a time, the triangle loaded and stored for each.
#[inline(always)]
fn row_by_row(p: usize, x: &[f64], c: &[f64], run: Run<'_>, first: &mut [f64], second: &mut [f64]) {
    for k in 0..run.len() {
        let i = run.row(k);
        let (xi, ci) = (&x[i * p..(i + 1) * p], c[i]);
        if !first.is_empty() {
            for (cell, &xa) in first.iter_mut().zip(xi) {
                *cell += ci * xa;
            }
        }
        if !second.is_empty() {
            for (a, &xa) in xi.iter().enumerate() {
                let cx = ci * xa;
                for (cell, &xb) in second[a * p..=a * p + a].iter_mut().zip(xi) {
                    *cell += cx * xb;
                }
            }
        }
    }
}

/// The run with the triangle of `P` columns in `f64x4` accumulators: row `a`
/// holds `a / 4 + 1` of them, over columns `0..4 (a / 4 + 1)`, of which those
/// above the diagonal are computed and dropped.
#[inline(always)]
fn in_registers<S: Simd, const P: usize>(
    simd: S,
    x: &[f64],
    c: &[f64],
    run: Run<'_>,
    first: &mut [f64],
    second: &mut [f64],
) {
    const CHUNKS: usize = IN_REGISTERS.div_ceil(4);
    let zero = f64x4::splat(simd, 0.0);
    let load = |values: &[f64], from: usize, to: usize| {
        let mut buffer = [0.0_f64; 4];
        buffer[..to - from].copy_from_slice(&values[from..to]);
        f64x4::from_slice(simd, &buffer)
    };
    let with_first = !first.is_empty();
    let with_second = !second.is_empty();
    let mut sum1 = [zero; CHUNKS];
    if with_first {
        for (j, s) in sum1.iter_mut().enumerate().take(P.div_ceil(4)) {
            *s = load(first, 4 * j, P.min(4 * j + 4));
        }
    }
    let mut sum2 = [[zero; CHUNKS]; P];
    if with_second {
        for (a, row) in sum2.iter_mut().enumerate() {
            for (j, s) in row.iter_mut().enumerate().take(a / 4 + 1) {
                *s = load(second, a * P + 4 * j, a * P + (a + 1).min(4 * j + 4));
            }
        }
    }
    for k in 0..run.len() {
        let i = run.row(k);
        let ci = c[i];
        let mut padded = [0.0_f64; 4 * CHUNKS];
        padded[..P].copy_from_slice(&x[i * P..(i + 1) * P]);
        let xs: [f64x4<S>; CHUNKS] =
            core::array::from_fn(|j| f64x4::from_slice(simd, &padded[4 * j..4 * j + 4]));
        if with_first {
            let cv = f64x4::splat(simd, ci);
            for (s, &xv) in sum1.iter_mut().zip(&xs).take(P.div_ceil(4)) {
                *s += cv * xv;
            }
        }
        if with_second {
            for (a, row) in sum2.iter_mut().enumerate() {
                let cx = f64x4::splat(simd, ci * padded[a]);
                for (s, &xv) in row.iter_mut().zip(&xs).take(a / 4 + 1) {
                    *s += cx * xv;
                }
            }
        }
    }
    let store = |v: f64x4<S>, values: &mut [f64], from: usize, to: usize| {
        let mut buffer = [0.0_f64; 4];
        v.store_slice(&mut buffer);
        values[from..to].copy_from_slice(&buffer[..to - from]);
    };
    if with_first {
        for (j, &s) in sum1.iter().enumerate().take(P.div_ceil(4)) {
            store(s, first, 4 * j, P.min(4 * j + 4));
        }
    }
    if with_second {
        for (a, row) in sum2.iter().enumerate() {
            for (j, &s) in row.iter().enumerate().take(a / 4 + 1) {
                store(s, second, a * P + 4 * j, a * P + (a + 1).min(4 * j + 4));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::levels;

    fn data(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0
            })
            .collect()
    }

    /// One row at a time, as a caller adds a row.
    fn reference(
        p: usize,
        x: &[f64],
        c: &[f64],
        rows: &[usize],
        first: &mut [f64],
        second: &mut [f64],
    ) {
        for &i in rows {
            for a in 0..p {
                let cx = c[i] * x[i * p + a];
                first[a] += cx;
                for b in 0..=a {
                    second[a * p + b] += cx * x[i * p + b];
                }
            }
        }
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn every_level_adds_the_rows_in_order() {
        for p in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 16, 21] {
            for n in [0, 1, 3, 4, 5, 17, 300] {
                let x = data(n * p, 3 + p as u64);
                let mut c = data(n, 5);
                if n > 4 {
                    c[1] = 0.0;
                    c[2] = -0.0;
                }
                let start1 = data(p, 11);
                let mut start2 = data(p * p, 13);
                start2[0] = -0.0;
                let all: Vec<usize> = (0..n).collect();
                let listed: Vec<usize> = (0..n).rev().step_by(2).collect();
                for (consecutive, rows) in [(true, &all), (false, &listed)] {
                    let (mut w1, mut w2) = (start1.clone(), start2.clone());
                    reference(p, &x, &c, rows, &mut w1, &mut w2);
                    for level in levels() {
                        let (mut g1, mut g2) = (start1.clone(), start2.clone());
                        if consecutive {
                            add_rows_at(level, p, &x, &c, &mut g1, &mut g2);
                        } else {
                            add_listed_rows_at(level, p, &x, &c, rows, &mut g1, &mut g2);
                        }
                        assert_eq!(bits(&g1), bits(&w1), "p = {p}, n = {n} at {level:?}");
                        assert_eq!(bits(&g2), bits(&w2), "p = {p}, n = {n} at {level:?}");
                        let mut only1 = start1.clone();
                        add_listed_rows_at(level, p, &x, &c, rows, &mut only1, &mut []);
                        assert_eq!(bits(&only1), bits(&w1));
                        let mut only2 = start2.clone();
                        add_listed_rows_at(level, p, &x, &c, rows, &mut [], &mut only2);
                        assert_eq!(bits(&only2), bits(&w2));
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "p * p second moments")]
    fn a_second_moment_of_the_wrong_size_panics() {
        add_rows(2, &[1.0, 2.0], &[1.0], &mut [0.0; 2], &mut [0.0; 3]);
    }
}
