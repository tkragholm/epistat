//! $\sum_i c_i x_i$ and the lower triangle of $\sum_i c_i x_i x_i^\top$ over a
//! run of rows $x_i$, added to running sums: the moment sums of a Cox risk
//! set, an information matrix built row by row, a weighted Gram matrix.
//!
//! Added one row at a time, each row loads and stores the whole lower
//! triangle. Here a run of rows is added in one call, and for up to
//! [`IN_REGISTERS`] columns the triangle stays in vector registers for the
//! whole run, loaded and stored once. Up to 24 columns the
//! accumulators are a local array of fixed size, which the compiler keeps on
//! the stack where the registers run out. Above that, the triangle is copied
//! once per run into rows padded to a multiple of four columns, where each
//! row of the run is added in whole four-lane chunks, and copied back.
//!
//! # Order of operations
//!
//! For each row $i$ of the run in order, with $p$ columns, $f_a$ the entry
//! `first[a]` and $S_{ab}$ the entry `second[a * p + b]`:
//!
//! $$
//! \begin{aligned}
//! f_a &\leftarrow f_a + c_i x_{ia}, && 0 \le a \lt p, \cr
//! S_{ab} &\leftarrow S_{ab} + (c_i x_{ia}) \thinspace x_{ib}, && 0 \le b \le a \lt p,
//! \end{aligned}
//! $$
//!
//! each product rounded before it is added, as a loop over the rows that
//! calls `first[a] += c * x[a]` and `second[a * p + b] += (c * x[a]) * x[b]`
//! gives it. No multiply is fused with an addition, so the bits are those of
//! that loop at every level. Cells above the diagonal of `second` are not
//! touched. A run of fewer than four rows, or of fewer than sixteen above
//! [`IN_REGISTERS`] columns, is added one row at a time without a choice of
//! level, since loading and storing the triangle once per run then saves
//! less than it costs.

use fearless_simd::{Simd, f64x4, prelude::*};

use crate::Level;

/// The largest number of columns whose lower triangle is held in registers
/// for a whole run; above it the accumulators spill to the stack.
pub const IN_REGISTERS: usize = 10;

/// The shortest run that chooses its level, up to [`IN_REGISTERS`] columns
/// and above.
const DISPATCH_FROM: usize = 4;
const DISPATCH_FROM_SPILLED: usize = 16;

/// The most columns whose padded triangle is held on the stack.
const ON_STACK: usize = 32;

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

/// Adds $c_i x_i$ to `first` and $c_i x_i x_i^\top$ to the lower triangle of
/// `second` for every row $x_i$ of the row-major `x`, which has $p$ columns
/// and one row per entry of `c`, in row order (see the [module](self)).
/// `first` has $p$ entries, or none to leave out the first moment; `second`
/// has $p^2$ entries, row-major, or none to leave out the second.
///
/// ```
/// use epistat_kernels::rank_one::add_rows;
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
#[inline]
pub fn add_rows(p: usize, x: &[f64], c: &[f64], first: &mut [f64], second: &mut [f64]) {
    add_rows_at(crate::level(), p, x, c, first, second);
}

#[doc(hidden)]
#[inline]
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
#[inline]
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
#[inline]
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

#[inline]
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
    let shortest = if p <= IN_REGISTERS {
        DISPATCH_FROM
    } else {
        DISPATCH_FROM_SPILLED
    };
    if run.len() < shortest {
        short_run(p, x, c, run, first, second);
    } else {
        dispatched(level, p, x, c, run, first, second);
    }
}

/// A run long enough to choose its level.
#[inline(never)]
fn dispatched(
    level: Level,
    p: usize,
    x: &[f64],
    c: &[f64],
    run: Run<'_>,
    first: &mut [f64],
    second: &mut [f64],
) {
    macro_rules! fixed {
        ($simd:ident, $($n:literal $chunks:literal)*) => {
            match p {
                $($n => fixed_columns::<_, $n, $chunks>($simd, x, c, run, first, second),)*
                _ if p <= ON_STACK => {
                    let mut scratch = [0.0_f64; ON_STACK * (ON_STACK + 2)];
                    padded($simd, p, x, c, run, first, second, &mut scratch);
                }
                _ => {
                    let mut scratch = vec![0.0_f64; p.next_multiple_of(4) * (p + 2)];
                    padded($simd, p, x, c, run, first, second, &mut scratch);
                }
            }
        };
    }
    fearless_simd::dispatch!(level, simd => fixed!(simd,
        1 1  2 1  3 1  4 1  5 2  6 2  7 2  8 2  9 3  10 3  11 3  12 3
        13 4  14 4  15 4  16 4  17 5  18 5  19 5  20 5  21 6  22 6  23 6  24 6
    ));
}

/// A short run, one row at a time, in a function of its own so that it does
/// not carry the stack frame of the dispatched kernels.
#[inline(never)]
fn short_run(p: usize, x: &[f64], c: &[f64], run: Run<'_>, first: &mut [f64], second: &mut [f64]) {
    macro_rules! short {
        ($($n:literal)*) => {
            match p {
                $($n => fixed_row_by_row::<$n>(x, c, run, first, second),)*
                _ => row_by_row(p, x, c, run, first, second),
            }
        };
    }
    short!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
}

/// [`row_by_row`] for `P` columns.
#[inline(always)]
fn fixed_row_by_row<const P: usize>(
    x: &[f64],
    c: &[f64],
    run: Run<'_>,
    first: &mut [f64],
    second: &mut [f64],
) {
    for k in 0..run.len() {
        let i = run.row(k);
        let xi: &[f64; P] = x[i * P..(i + 1) * P].try_into().expect("a row of P values");
        let ci = c[i];
        if let Ok(first) = <&mut [f64; P]>::try_from(&mut *first) {
            for (cell, &xa) in first.iter_mut().zip(xi) {
                *cell += ci * xa;
            }
        }
        for (a, row) in second.as_chunks_mut::<P>().0.iter_mut().enumerate() {
            let cx = ci * xi[a];
            for b in 0..=a {
                row[b] += cx * xi[b];
            }
        }
    }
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

/// The run with the triangle of `P` columns in `f64x4` accumulators, `CHUNKS`
/// of them per row: row $a$ uses $\lfloor a/4 \rfloor + 1$ of them, over
/// columns $0$ to $4(\lfloor a/4 \rfloor + 1) - 1$, of which those above the
/// diagonal are computed and dropped. Up to
/// [`IN_REGISTERS`] columns they fit in the vector registers; above, the
/// compiler keeps them in a fixed place on the stack.
#[inline(always)]
fn fixed_columns<S: Simd, const P: usize, const CHUNKS: usize>(
    simd: S,
    x: &[f64],
    c: &[f64],
    run: Run<'_>,
    first: &mut [f64],
    second: &mut [f64],
) {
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
        let mut lanes = [[0.0_f64; 4]; CHUNKS];
        let padded = lanes.as_flattened_mut();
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

/// The run with the triangle of $p$ columns copied into `scratch`, row $a$ at
/// offset $aq$ for $q$ the multiple of four at or above $p$, followed by the
/// first moments and the current row, each $q$ long. Row $a$ of the triangle
/// is added in $\lfloor a/4 \rfloor + 1$ chunks of four, of which the cells
/// above the diagonal are computed and dropped.
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the run's inputs and outputs and the caller's scratch space"
)]
fn padded<S: Simd>(
    simd: S,
    p: usize,
    x: &[f64],
    c: &[f64],
    run: Run<'_>,
    first: &mut [f64],
    second: &mut [f64],
    scratch: &mut [f64],
) {
    let q = p.next_multiple_of(4);
    let (triangle, rest) = scratch.split_at_mut(p * q);
    let (sum1, rest) = rest.split_at_mut(q);
    let row = &mut rest[..q];
    let with_first = !first.is_empty();
    let with_second = !second.is_empty();
    if with_first {
        sum1[..p].copy_from_slice(first);
    }
    if with_second {
        for a in 0..p {
            triangle[a * q..=a * q + a].copy_from_slice(&second[a * p..=a * p + a]);
        }
    }
    for k in 0..run.len() {
        let i = run.row(k);
        let ci = c[i];
        row[..p].copy_from_slice(&x[i * p..(i + 1) * p]);
        if with_first {
            let cv = f64x4::splat(simd, ci);
            for (s, xv) in sum1
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(row.as_chunks::<4>().0)
            {
                let xv = f64x4::from_slice(simd, xv);
                (f64x4::from_slice(simd, s) + cv * xv).store_slice(s);
            }
        }
        if with_second {
            for a in 0..p {
                let cx = f64x4::splat(simd, ci * row[a]);
                let cells = &mut triangle[a * q..a * q + 4 * (a / 4 + 1)];
                for (s, xv) in cells
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(row.as_chunks::<4>().0)
                {
                    let xv = f64x4::from_slice(simd, xv);
                    (f64x4::from_slice(simd, s) + cx * xv).store_slice(s);
                }
            }
        }
    }
    if with_first {
        first.copy_from_slice(&sum1[..p]);
    }
    if with_second {
        for a in 0..p {
            second[a * p..=a * p + a].copy_from_slice(&triangle[a * q..=a * q + a]);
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
        for p in [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 16, 21, 32, 35] {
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
