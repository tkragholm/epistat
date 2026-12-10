//! Sums and dot products over eight fixed lanes.
//!
//! A sequential sum adds each term to one running total, so every addition
//! waits for the one before it. These functions keep eight running totals, one
//! per position modulo 8, so eight additions are independent. The width is
//! fixed in the source and does not follow the hardware, so the result has the
//! same bits at every level and on every target.
//!
//! # Order of operations
//!
//! For $n$ terms, the first $n - (n \bmod 8)$ are added into the lanes, lane
//! $j$ taking the terms at positions $j$, $j + 8$, $j + 16$ and so on in
//! order. The lanes are folded onto each other, lane $j$ gaining lane $j + 4$,
//! then $j + 2$, then $j + 1$, so the total of the lanes $l_0, \dots, l_7$ is
//!
//! $$
//! ((l_0 + l_4) + (l_2 + l_6)) + ((l_1 + l_5) + (l_3 + l_7)).
//! $$
//!
//! The last $n \bmod 8$ terms are added to a separate total from left to
//! right, and the result is the lane total plus that tail. With fewer than 8 terms the lanes hold zero
//! and the result is the sequential sum. The terms of a map are rounded one by
//! one before they are added, and no product is fused with an addition.
//!
//! Sums of fewer than [`DISPATCH_FROM`] terms run the same code without a
//! choice of level. [`column_dots`], the dot products of every column of a
//! matrix with one vector, chooses its level once for the whole product.

use fearless_simd::{Simd, f64x8, prelude::*};

use crate::Level;

const LANES: usize = 8;

/// The length from which a sum chooses its level; below it the choice costs
/// more than the vector registers save.
pub const DISPATCH_FROM: usize = 128;

#[inline(always)]
fn fold(lanes: [f64; LANES]) -> f64 {
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

#[inline(always)]
fn sum_map_body(values: &[f64], f: &impl Fn(f64) -> f64) -> f64 {
    let (chunks, rest) = values.as_chunks::<LANES>();
    let mut lanes = [0.0_f64; LANES];
    for chunk in chunks {
        for (lane, &v) in lanes.iter_mut().zip(chunk) {
            *lane += f(v);
        }
    }
    let mut tail = 0.0;
    for &v in rest {
        tail += f(v);
    }
    fold(lanes) + tail
}

#[inline(always)]
fn sum_map2_body<A: Copy, B: Copy>(a: &[A], b: &[B], f: &impl Fn(A, B) -> f64) -> f64 {
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    let mut lanes = [0.0_f64; LANES];
    for (x, y) in ca.iter().zip(cb) {
        for ((lane, &u), &v) in lanes.iter_mut().zip(x).zip(y) {
            *lane += f(u, v);
        }
    }
    let mut tail = 0.0;
    for (&u, &v) in ra.iter().zip(rb) {
        tail += f(u, v);
    }
    fold(lanes) + tail
}

#[inline(always)]
fn sum_map3_body<A: Copy, B: Copy, C: Copy>(
    a: &[A],
    b: &[B],
    c: &[C],
    f: &impl Fn(A, B, C) -> f64,
) -> f64 {
    let (ca, ra) = a.as_chunks::<LANES>();
    let (cb, rb) = b.as_chunks::<LANES>();
    let (cc, rc) = c.as_chunks::<LANES>();
    let mut lanes = [0.0_f64; LANES];
    for ((x, y), z) in ca.iter().zip(cb).zip(cc) {
        for (((lane, &u), &v), &w) in lanes.iter_mut().zip(x).zip(y).zip(z) {
            *lane += f(u, v, w);
        }
    }
    let mut tail = 0.0;
    for ((&u, &v), &w) in ra.iter().zip(rb).zip(rc) {
        tail += f(u, v, w);
    }
    fold(lanes) + tail
}

#[inline(always)]
fn sum_indexed_body(n: usize, f: &impl Fn(usize) -> f64) -> f64 {
    let body = n - n % LANES;
    let mut lanes = [0.0_f64; LANES];
    for start in (0..body).step_by(LANES) {
        for (j, lane) in lanes.iter_mut().enumerate() {
            *lane += f(start + j);
        }
    }
    let mut tail = 0.0;
    for i in body..n {
        tail += f(i);
    }
    fold(lanes) + tail
}

/// The sum of `f(v)` over `values`, in the order of the [module](self). An
/// empty input gives 0.
#[inline]
pub fn sum_map(values: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    sum_map_at(crate::level(), values, f)
}

#[doc(hidden)]
#[inline]
pub fn sum_map_at(level: Level, values: &[f64], f: impl Fn(f64) -> f64) -> f64 {
    if values.len() < DISPATCH_FROM {
        return sum_map_body(values, &f);
    }
    fearless_simd::dispatch!(level, _simd => sum_map_body(values, &f))
}

/// The sum of `f(a, b)` over the pairs of two slices of the same length, in
/// the order of the [module](self).
///
/// # Panics
///
/// Panics when the lengths differ.
#[inline]
pub fn sum_map2<A: Copy, B: Copy>(a: &[A], b: &[B], f: impl Fn(A, B) -> f64) -> f64 {
    sum_map2_at(crate::level(), a, b, f)
}

#[doc(hidden)]
#[inline]
pub fn sum_map2_at<A: Copy, B: Copy>(
    level: Level,
    a: &[A],
    b: &[B],
    f: impl Fn(A, B) -> f64,
) -> f64 {
    assert_eq!(a.len(), b.len(), "slices of different lengths");
    if a.len() < DISPATCH_FROM {
        return sum_map2_body(a, b, &f);
    }
    fearless_simd::dispatch!(level, _simd => sum_map2_body(a, b, &f))
}

/// The sum of `f(a, b, c)` over the triples of three slices of the same
/// length, in the order of the [module](self).
///
/// # Panics
///
/// Panics when the lengths differ.
#[inline]
pub fn sum_map3<A: Copy, B: Copy, C: Copy>(
    a: &[A],
    b: &[B],
    c: &[C],
    f: impl Fn(A, B, C) -> f64,
) -> f64 {
    sum_map3_at(crate::level(), a, b, c, f)
}

#[doc(hidden)]
#[inline]
pub fn sum_map3_at<A: Copy, B: Copy, C: Copy>(
    level: Level,
    a: &[A],
    b: &[B],
    c: &[C],
    f: impl Fn(A, B, C) -> f64,
) -> f64 {
    assert!(
        a.len() == b.len() && a.len() == c.len(),
        "slices of different lengths"
    );
    if a.len() < DISPATCH_FROM {
        return sum_map3_body(a, b, c, &f);
    }
    fearless_simd::dispatch!(level, _simd => sum_map3_body(a, b, c, &f))
}

/// The sum of `f(i)` for `i` in `0..n`, in the order of the [module](self),
/// with term `i` in the place of the `i`th value: the lane sum of a term
/// that is not read from one slice in order, or that needs its index.
#[inline]
pub fn sum_indexed(n: usize, f: impl Fn(usize) -> f64) -> f64 {
    sum_indexed_at(crate::level(), n, f)
}

#[doc(hidden)]
#[inline]
pub fn sum_indexed_at(level: Level, n: usize, f: impl Fn(usize) -> f64) -> f64 {
    if n < DISPATCH_FROM {
        return sum_indexed_body(n, &f);
    }
    fearless_simd::dispatch!(level, _simd => sum_indexed_body(n, &f))
}

/// The sum of `values`.
#[must_use]
#[inline]
pub fn sum(values: &[f64]) -> f64 {
    sum_map(values, |v| v)
}

/// The dot product of `a` and `b`.
///
/// # Panics
///
/// Panics when the lengths differ.
#[must_use]
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    sum_map2(a, b, |x, y| x * y)
}

/// `out[j]` is $a_j^\top x$ for each column $a_j$ of the column-major matrix
/// $A$ held in `a`, which has `x.len()` rows and `out.len()` columns: the
/// product $A^\top x$. Each entry
/// is [`dot`] of its column and `x`, in the order of the [module](self), so
/// the bits are those of [`dot`] column by column. Four columns are taken per
/// pass over `x`, and the level is chosen once for the whole product.
///
/// ```
/// use epistat_kernels::lanes::column_dots;
///
/// // Two columns of three rows.
/// let a = [1.0, 2.0, 3.0, 0.5, 0.0, -1.0];
/// let mut out = [0.0; 2];
/// column_dots(&a, &[1.0, 1.0, 2.0], &mut out);
/// assert_eq!(out, [9.0, -1.5]);
/// ```
///
/// # Panics
///
/// Panics when `a` does not hold `x.len() * out.len()` values.
pub fn column_dots(a: &[f64], x: &[f64], out: &mut [f64]) {
    column_dots_at(crate::level(), a, x, out);
}

#[doc(hidden)]
pub fn column_dots_at(level: Level, a: &[f64], x: &[f64], out: &mut [f64]) {
    assert_eq!(
        a.len(),
        x.len() * out.len(),
        "x.len() rows for every column"
    );
    if x.is_empty() {
        out.fill(0.0);
        return;
    }
    fearless_simd::dispatch!(level, simd => column_dots_body(simd, a, x, out));
}

#[inline(always)]
fn column_dots_body<S: Simd>(simd: S, a: &[f64], x: &[f64], out: &mut [f64]) {
    let rows = x.len();
    let (blocks, rest) = x.as_chunks::<LANES>();
    let body = rows - rest.len();
    let (quads, single) = out.as_chunks_mut::<4>();
    let (quad_columns, single_columns) = a.split_at(quads.len() * 4 * rows);
    for (quad, columns) in quads.iter_mut().zip(quad_columns.chunks_exact(4 * rows)) {
        let column = |k: usize| columns[k * rows..k * rows + body].as_chunks::<LANES>().0;
        let (c0, c1, c2, c3) = (column(0), column(1), column(2), column(3));
        let zero = f64x8::splat(simd, 0.0);
        let (mut s0, mut s1, mut s2, mut s3) = (zero, zero, zero, zero);
        for ((((xv, a0), a1), a2), a3) in blocks.iter().zip(c0).zip(c1).zip(c2).zip(c3) {
            let xv = f64x8::simd_from(simd, *xv);
            s0 += f64x8::simd_from(simd, *a0) * xv;
            s1 += f64x8::simd_from(simd, *a1) * xv;
            s2 += f64x8::simd_from(simd, *a2) * xv;
            s3 += f64x8::simd_from(simd, *a3) * xv;
        }
        for (k, (slot, lanes)) in quad.iter_mut().zip([s0, s1, s2, s3]).enumerate() {
            let mut tail = 0.0;
            for (&u, &v) in columns[k * rows + body..(k + 1) * rows].iter().zip(rest) {
                tail += u * v;
            }
            *slot = fold(lanes.into()) + tail;
        }
    }
    for (slot, column) in single.iter_mut().zip(single_columns.chunks_exact(rows)) {
        *slot = sum_map2_body(column, x, &|u: f64, v: f64| u * v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::same_at_every_level;

    fn data(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| ((i * 2_654_435_761) % 1_000_003) as f64 / 997.0 - 500.0)
            .collect()
    }

    /// The order of the module, written out term by term.
    fn reference(terms: &[f64]) -> f64 {
        let n = terms.len();
        let body = n - n % 8;
        let mut l = [0.0_f64; 8];
        for (i, &v) in terms[..body].iter().enumerate() {
            l[i % 8] += v;
        }
        let mut tail = 0.0;
        for &v in &terms[body..] {
            tail += v;
        }
        (((l[0] + l[4]) + (l[2] + l[6])) + ((l[1] + l[5]) + (l[3] + l[7]))) + tail
    }

    const SIZES: [usize; 12] = [0, 1, 7, 8, 9, 127, 128, 129, 135, 1_000, 1_003, 65_541];

    #[test]
    fn every_level_adds_in_the_order_of_the_module() {
        for n in SIZES {
            let (a, b, c) = (data(n), data(n + 3), data(n + 5));
            let (b, c) = (&b[3..], &c[5..]);
            let products: Vec<f64> = (0..n).map(|i| a[i] * b[i]).collect();
            let triples: Vec<f64> = (0..n).map(|i| a[i] * b[i] * c[i]).collect();
            let squares: Vec<f64> = a.iter().map(|v| v * v).collect();
            let got = same_at_every_level(|level| {
                [
                    sum_map_at(level, &a, |v| v).to_bits(),
                    sum_map_at(level, &a, |v| v * v).to_bits(),
                    sum_map2_at(level, &a, b, |x, y| x * y).to_bits(),
                    sum_map3_at(level, &a, b, c, |x, y, z| x * y * z).to_bits(),
                    sum_indexed_at(level, n, |i| a[i] * b[i] * c[i]).to_bits(),
                ]
            });
            let want = [
                reference(&a).to_bits(),
                reference(&squares).to_bits(),
                reference(&products).to_bits(),
                reference(&triples).to_bits(),
                reference(&triples).to_bits(),
            ];
            assert_eq!(got, want, "n = {n}");
            assert_eq!(sum(&a).to_bits(), want[0]);
            assert_eq!(dot(&a, b).to_bits(), want[2]);
        }
    }

    #[test]
    fn signed_zeros_and_non_finite_terms_are_added_as_in_the_order() {
        for n in [8, 200, 1_001] {
            let mut x = vec![-0.0; n];
            let got = same_at_every_level(|level| sum_map_at(level, &x, |v| v).to_bits());
            assert_eq!(got, reference(&x).to_bits(), "n = {n}");
            assert_eq!(got, 0.0_f64.to_bits());
            x[n / 2] = f64::INFINITY;
            x[n / 3] = 1.0;
            let got = same_at_every_level(|level| sum_map_at(level, &x, |v| v).to_bits());
            assert_eq!(got, f64::INFINITY.to_bits());
            x[n - 1] = f64::NEG_INFINITY;
            let got = same_at_every_level(|level| sum_map_at(level, &x, |v| v).to_bits());
            assert_eq!(got, reference(&x).to_bits());
            assert!(f64::from_bits(got).is_nan());
        }
    }

    #[test]
    fn column_dots_are_the_dot_of_each_column_at_every_level() {
        for rows in [0, 1, 7, 8, 9, 16, 31, 80, 129] {
            for cols in [0, 1, 3, 4, 5, 8, 11] {
                let mut a = data(rows * cols + 2);
                a.drain(..2);
                if rows * cols > 3 {
                    a[3] = -0.0;
                }
                let x = data(rows);
                let want: Vec<u64> = (0..cols)
                    .map(|j| {
                        let terms: Vec<f64> = (0..rows).map(|i| a[j * rows + i] * x[i]).collect();
                        reference(&terms).to_bits()
                    })
                    .collect();
                let got = same_at_every_level(|level| {
                    let mut out = vec![f64::NAN; cols];
                    column_dots_at(level, &a, &x, &mut out);
                    out.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                });
                assert_eq!(got, want, "{rows} x {cols}");
                for (j, &bits) in got.iter().enumerate() {
                    assert_eq!(bits, dot(&a[j * rows..(j + 1) * rows], &x).to_bits());
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "different lengths")]
    fn unequal_lengths_panic() {
        let _ = dot(&[1.0], &[1.0, 2.0]);
    }
}
