//! A lower-triangular matrix times many vectors, each entry one chain of fused
//! multiply-adds: the multivariate normal draws $L z$ from standard normal
//! $z$, with $L$ a Cholesky factor.
//!
//! One vector at a time, each entry is a dependent chain over the columns, and
//! on plain x86-64 every link of it is a call into the C library's `fma`. Here
//! eight vectors are taken at a time, one per lane of an `f64x8`, so a link is
//! one vector instruction for eight chains.
//!
//! # Order of operations
//!
//! For a lower-triangular $L$ of dimension $d$, stored by row, and each vector
//! $z$, entry $r$ of $L z$ is $s^{(r)}$ in
//!
//! $$
//! s^{(-1)} = 0, \qquad
//! s^{(c)} = \operatorname{fl}\bigl(L_{rc} z_c + s^{(c-1)}\bigr), \quad c = 0, 1, \dots, r,
//! $$
//!
//! with $\operatorname{fl}$ one rounding of the exact value to an `f64`, as
//! `f64::mul_add` rounds the fused step, so the result is that of the loop
//! that calls `L[r][c].mul_add(z[c], s)` in column order. The fused step is
//! `mul_add_precise`, which rounds once at every level, so the bits are the
//! same at every level. Entries above the diagonal of $L$ are not read. The vectors after the last whole block of eight are padded with zeros
//! into one more block rather than finished one by one, which would make each
//! link a library call again.

use fearless_simd::{Simd, f64x8, prelude::*};

use crate::Level;

const LANES: usize = 8;

/// Replaces each vector $z$ of `vectors`, which holds vectors of `dim` values
/// one after another, by $L z$, with `lower` the row-major $L$ of `dim` rows
/// and `dim` columns, in the order of the [module](self).
///
/// ```
/// use epistat_kernels::triangular::lower_times;
///
/// let lower = [2.0, 0.0, 1.0, 3.0];
/// let mut vectors = [1.0, 1.0, 0.5, -1.0];
/// lower_times(&lower, 2, &mut vectors);
/// assert_eq!(vectors, [2.0, 4.0, 1.0, -2.5]);
/// ```
///
/// # Panics
///
/// Panics when `lower` does not hold `dim * dim` values or `vectors` does not
/// hold whole vectors of `dim`.
pub fn lower_times(lower: &[f64], dim: usize, vectors: &mut [f64]) {
    lower_times_at(crate::level(), lower, dim, vectors);
}

#[doc(hidden)]
pub fn lower_times_at(level: Level, lower: &[f64], dim: usize, vectors: &mut [f64]) {
    assert_eq!(lower.len(), dim * dim, "a dim * dim lower triangle");
    if dim == 0 {
        assert!(vectors.is_empty(), "whole vectors of dim values");
        return;
    }
    assert_eq!(vectors.len() % dim, 0, "whole vectors of dim values");
    if vectors.is_empty() {
        return;
    }
    fearless_simd::dispatch!(level, simd => lower_times_body(simd, lower, dim, vectors));
}

#[inline(always)]
fn lower_times_body<S: Simd>(simd: S, lower: &[f64], dim: usize, vectors: &mut [f64]) {
    // `block[c]` holds entry `c` of the block's eight vectors. Row `r` reads
    // entries `0..=r` only, so the rows are computed from the last to the
    // first and each overwrites its own entry.
    let mut block = vec![[0.0_f64; LANES]; dim];
    for chunk in vectors.chunks_mut(LANES * dim) {
        let count = chunk.len() / dim;
        for (lane, vector) in chunk.chunks_exact(dim).enumerate() {
            for (entry, &value) in block.iter_mut().zip(vector) {
                entry[lane] = value;
            }
        }
        for entry in &mut block {
            entry[count..].fill(0.0);
        }
        for r in (0..dim).rev() {
            let mut sum = f64x8::splat(simd, 0.0);
            for (&l, entry) in lower[r * dim..=r * dim + r].iter().zip(&block) {
                sum = f64x8::splat(simd, l).mul_add_precise(f64x8::simd_from(simd, *entry), sum);
            }
            block[r] = sum.into();
        }
        for (lane, vector) in chunk.chunks_exact_mut(dim).enumerate() {
            for (value, entry) in vector.iter_mut().zip(&block) {
                *value = entry[lane];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::same_at_every_level;

    /// The loop of the module's order, one vector at a time.
    fn reference(lower: &[f64], dim: usize, vectors: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; vectors.len()];
        for (z, y) in vectors.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            for (r, entry) in y.iter_mut().enumerate() {
                let mut sum = 0.0_f64;
                for c in 0..=r {
                    sum = lower[r * dim + c].mul_add(z[c], sum);
                }
                *entry = sum;
            }
        }
        out
    }

    fn data(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 11) as f64 / (1_u64 << 53) as f64 * 6.0 - 3.0
            })
            .collect()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn check(lower: &[f64], dim: usize, vectors: &[f64]) {
        let want = bits(&reference(lower, dim, vectors));
        let got = same_at_every_level(|level| {
            let mut v = vectors.to_vec();
            lower_times_at(level, lower, dim, &mut v);
            bits(&v)
        });
        assert_eq!(got, want, "dim {dim}, {} vectors", vectors.len() / dim);
    }

    #[test]
    fn every_level_gives_the_fused_chain_of_each_entry() {
        for dim in [1, 2, 3, 4, 7, 8, 12, 15, 16, 21] {
            // Above the diagonal is filled to show that it is not read.
            let lower = data(dim * dim, dim as u64);
            for count in [0, 1, 7, 8, 9, 16, 23, 1_000] {
                check(&lower, dim, &data(count * dim, 7 * count as u64 + 1));
            }
        }
    }

    #[test]
    fn signed_zeros_and_values_that_are_not_finite_follow_the_chain() {
        let dim = 5;
        let mut lower = data(dim * dim, 3);
        lower[0] = -0.0;
        lower[dim + 1] = 0.0;
        lower[2 * dim] = f64::INFINITY;
        let mut vectors = data(11 * dim, 4);
        vectors[0] = 0.0;
        vectors[1] = -0.0;
        vectors[dim] = -0.0;
        vectors[2 * dim + 2] = f64::NAN;
        vectors[3 * dim] = f64::NEG_INFINITY;
        vectors[4 * dim + 3] = 1e-310;
        vectors[5 * dim..6 * dim].fill(-0.0);
        check(&lower, dim, &vectors);
        let mut zero = vec![-0.0; 9 * dim];
        lower_times(&lower, dim, &mut zero);
        assert_eq!(
            bits(&zero),
            bits(&reference(&lower, dim, &vec![-0.0; 9 * dim]))
        );
    }

    #[test]
    #[should_panic(expected = "whole vectors")]
    fn a_partial_vector_panics() {
        lower_times(&[1.0, 0.0, 0.0, 1.0], 2, &mut [1.0, 2.0, 3.0]);
    }
}
