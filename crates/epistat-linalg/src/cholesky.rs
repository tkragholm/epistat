//! The lower Cholesky factor of a symmetric matrix on a row-major slice.
//!
//! The factor $L$ with $A = L L^\top$ is built row by row, with rows and
//! columns counted from 0. Entry $(i, j)$ for $j \lt i$ and the diagonal
//! entry are
//!
//! $$
//! l_{ij} = \frac{1}{l_{jj}} \Bigl( a_{ij} - \sum_{k=0}^{j-1} l_{ik} l_{jk} \Bigr),
//! \qquad
//! l_{jj} = \sqrt{a_{jj} - \sum_{k=0}^{j-1} l_{jk}^2},
//! $$
//!
//! each sum taken in increasing $k$ with no fused multiply-add. The
//! difference under the square root is the pivot. What counts as a usable
//! pivot is the caller's choice, see [`Pivot`].
//!
//! [`cholesky_lower`] computes each entry in turn into a new matrix.
//! [`cholesky_lower_in_place`] computes the same entries, with the same bits,
//! by tiles in the matrix itself, which is faster for a large matrix and can
//! use several threads.
//!
//! # The tiled factorisation
//!
//! The matrix is cut into square tiles of side 96. For each column of tiles
//! in turn, right-looking:
//!
//! 1. the diagonal tile is factorised entry by entry as above;
//! 2. each row below it gets its entries in the tile's columns by forward
//!    substitution against the diagonal tile;
//! 3. every entry $(i, j)$ of the lower triangle to the right of those
//!    columns has the products $l_{ik} l_{jk}$ over the tile's columns
//!    subtracted from it, one at a time in increasing $k$.
//!
//! Over all tiles, entry $(i, j)$ thus has $l_{i0} l_{j0}$, $l_{i1} l_{j1}$,
//! and so on subtracted from $a_{ij}$ in increasing $k$, the sequence of operations of
//! [`cholesky_lower`], so the two factors are equal bit for bit. Steps 2 and
//! 3 are the kernels of `epistat_kernels::tiles`, compiled for each instruction
//! set and run with the best one the CPU has: step 2 solves four rows at
//! once, one per vector lane, and step 3, which is where the time goes, works
//! on register blocks of 4 by 8 entries at AVX2 and 4 by 4 below it, with
//! copies of the tile's columns laid out for it. Neither changes the order of
//! any entry's operations, so the factor has the same bits at every level.
//! With the `parallel` feature, steps 2 and 3 run on the rayon pool in fixed
//! blocks of rows, or on the calling thread inside [`crate::serial::run`]. Each
//! entry is computed by one thread in the same order whatever the number of
//! threads, so the bits do not depend on it.
//!
//! # References
//!
//! 1. Golub GH, Van Loan CF. Matrix Computations. 4th ed. Baltimore: Johns
//!    Hopkins University Press; 2013. Section 4.2.

use epistat_kernels::tiles::{BLOCK, TILE, solve_panel, update_trailing};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// How a pivot, the difference under the square root of a diagonal entry, is
/// judged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Pivot {
    /// A pivot must be finite and positive, otherwise there is no factor. The
    /// matrix must be positive definite.
    Strict,
    /// For a positive semidefinite matrix. A pivot below `-negative_floor`
    /// gives no factor, one in between is taken as zero. An off-diagonal
    /// entry in a column whose diagonal entry is at most `pivot_floor` is
    /// left at zero.
    Semidefinite {
        /// The most negative pivot that is rounding error.
        negative_floor: f64,
        /// The largest diagonal entry that counts as zero.
        pivot_floor: f64,
    },
}

/// The lower Cholesky factor of the row-major `matrix` of side `dimension`,
/// row-major with zeros above the diagonal. `None` when `matrix` does not
/// have `dimension * dimension` entries or a pivot is refused by `pivot`.
#[must_use]
pub fn cholesky_lower(matrix: &[f64], dimension: usize, pivot: Pivot) -> Option<Vec<f64>> {
    if matrix.len() != dimension * dimension {
        return None;
    }
    let n = dimension;
    let mut lower = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = matrix[i * n + j];
            for k in 0..j {
                sum -= lower[i * n + k] * lower[j * n + k];
            }
            match pivot {
                Pivot::Strict => {
                    if i == j {
                        if !(sum.is_finite() && sum > 0.0) {
                            return None;
                        }
                        lower[i * n + i] = sum.sqrt();
                    } else {
                        lower[i * n + j] = sum / lower[j * n + j];
                    }
                }
                Pivot::Semidefinite {
                    negative_floor,
                    pivot_floor,
                } => {
                    if i == j {
                        if sum < -negative_floor {
                            return None;
                        }
                        lower[i * n + j] = sum.max(0.0).sqrt();
                    } else if lower[j * n + j] > pivot_floor {
                        lower[i * n + j] = sum / lower[j * n + j];
                    }
                }
            }
        }
    }
    Some(lower)
}

/// The lower Cholesky factor of the row-major `matrix` of side `dimension`,
/// computed in place by tiles: on `Some(())` the lower triangle holds the
/// factor and the upper triangle zeros, with the same bits as
/// [`cholesky_lower`] gives. Only the lower triangle of `matrix` is read.
/// `None` when `matrix` does not have `dimension * dimension` entries or a
/// pivot is refused by `pivot`; the matrix is then partly overwritten.
///
/// With the `parallel` feature the work runs on the rayon pool, and the
/// result does not depend on its number of threads. See the module
/// documentation for the algorithm.
#[must_use]
pub fn cholesky_lower_in_place(matrix: &mut [f64], dimension: usize, pivot: Pivot) -> Option<()> {
    if matrix.len() != dimension * dimension {
        return None;
    }
    let n = dimension;
    let mut packed = Vec::new();
    let mut k0 = 0;
    while k0 < n {
        let kb = TILE.min(n - k0);
        let r0 = k0 + kb;
        factor_diagonal_tile(matrix, n, k0, kb, pivot)?;
        if r0 < n {
            let (top, bottom) = matrix.split_at_mut(r0 * n);
            let tile = &top[k0 * n..];
            packed.clear();
            packed.resize((n - r0).div_ceil(BLOCK) * BLOCK * kb, 0.0);
            let zero_unless_above = match pivot {
                Pivot::Strict => None,
                Pivot::Semidefinite { pivot_floor, .. } => Some(pivot_floor),
            };
            let panel = |(rows, pack): (&mut [f64], &mut [f64])| {
                solve_panel(rows, n, tile, k0, kb, zero_unless_above, pack);
            };
            #[cfg(feature = "parallel")]
            if crate::serial::active() {
                bottom
                    .chunks_mut(TILE * n)
                    .zip(packed.chunks_mut(TILE * kb))
                    .for_each(panel);
            } else {
                bottom
                    .par_chunks_mut(TILE * n)
                    .zip(packed.par_chunks_mut(TILE * kb))
                    .for_each(panel);
            }
            #[cfg(not(feature = "parallel"))]
            bottom
                .chunks_mut(TILE * n)
                .zip(packed.chunks_mut(TILE * kb))
                .for_each(panel);
            let packed = &packed;
            let update = |(t, rows): (usize, &mut [f64])| {
                update_trailing(rows, n, t * TILE, r0, kb, packed);
            };
            #[cfg(feature = "parallel")]
            if crate::serial::active() {
                bottom.chunks_mut(TILE * n).enumerate().for_each(update);
            } else {
                bottom.par_chunks_mut(TILE * n).enumerate().for_each(update);
            }
            #[cfg(not(feature = "parallel"))]
            bottom.chunks_mut(TILE * n).enumerate().for_each(update);
        }
        k0 = r0;
    }
    for i in 0..n {
        matrix[i * n + i + 1..(i + 1) * n].fill(0.0);
    }
    Some(())
}

/// Factorises the diagonal tile of side `kb` at row and column `k0`, whose
/// entries already have the products over the columns before `k0`
/// subtracted.
fn factor_diagonal_tile(
    matrix: &mut [f64],
    n: usize,
    k0: usize,
    kb: usize,
    pivot: Pivot,
) -> Option<()> {
    for i in k0..k0 + kb {
        for j in k0..=i {
            let mut sum = matrix[i * n + j];
            for k in k0..j {
                sum -= matrix[i * n + k] * matrix[j * n + k];
            }
            matrix[i * n + j] = if i == j {
                diagonal_entry(sum, pivot)?
            } else {
                off_diagonal_entry(sum, matrix[j * n + j], pivot)
            };
        }
    }
    Some(())
}

/// The diagonal entry from its pivot `sum`, `None` when `pivot` refuses it,
/// by the rules of [`cholesky_lower`].
fn diagonal_entry(sum: f64, pivot: Pivot) -> Option<f64> {
    match pivot {
        Pivot::Strict => (sum.is_finite() && sum > 0.0).then(|| sum.sqrt()),
        Pivot::Semidefinite { negative_floor, .. } => {
            if sum < -negative_floor {
                None
            } else {
                Some(sum.max(0.0).sqrt())
            }
        }
    }
}

/// The entry below the diagonal entry `diagonal` from its difference `sum`,
/// by the rules of [`cholesky_lower`].
fn off_diagonal_entry(sum: f64, diagonal: f64, pivot: Pivot) -> f64 {
    match pivot {
        Pivot::Strict => sum / diagonal,
        Pivot::Semidefinite { pivot_floor, .. } => {
            if diagonal > pivot_floor {
                sum / diagonal
            } else {
                0.0
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_positive_definite_matrix_factors_in_both_rules() {
        let a = [4.0, 2.0, 2.0, 3.0];
        let strict = cholesky_lower(&a, 2, Pivot::Strict).unwrap();
        let loose = cholesky_lower(
            &a,
            2,
            Pivot::Semidefinite {
                negative_floor: 1e-10,
                pivot_floor: 1e-12,
            },
        )
        .unwrap();
        assert_eq!(strict, loose);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&strict), bits(&[2.0, 0.0, 1.0, 2.0_f64.sqrt()]));
    }

    #[test]
    fn a_singular_matrix_is_refused_only_by_the_strict_rule() {
        let a = [1.0, 1.0, 1.0, 1.0];
        assert!(cholesky_lower(&a, 2, Pivot::Strict).is_none());
        let lower = cholesky_lower(
            &a,
            2,
            Pivot::Semidefinite {
                negative_floor: 1e-10,
                pivot_floor: 1e-12,
            },
        )
        .unwrap();
        assert_eq!(lower, vec![1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn a_wrong_length_has_no_factor() {
        assert!(cholesky_lower(&[1.0, 2.0, 3.0], 2, Pivot::Strict).is_none());
        assert!(cholesky_lower_in_place(&mut [1.0, 2.0, 3.0], 2, Pivot::Strict).is_none());
    }

    /// A symmetric matrix $U U^\top / r + D$ of side $n$ with pseudo-random
    /// $U$ of $r$ = `rank` columns and diagonal
    /// $d_{ii} = s \thinspace (1 + (i \bmod 7) / 7)$, $s$ = `shift`, so that
    /// its entries are not exact in binary.
    fn low_rank_plus_diagonal(n: usize, rank: usize, shift: f64) -> Vec<f64> {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let u: Vec<f64> = (0..n * rank)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect();
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut s = 0.0;
                for k in 0..rank {
                    s += u[i * rank + k] * u[j * rank + k];
                }
                a[i * n + j] = s / rank as f64;
                a[j * n + i] = s / rank as f64;
            }
            a[i * n + i] += shift * (1.0 + (i % 7) as f64 / 7.0);
        }
        a
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The tiled factor equals the entry-by-entry one bit for bit, for sides
    /// inside one tile, at a tile's edge and across several tiles with
    /// partial blocks, and for both pivot rules, the semidefinite one on a
    /// matrix of rank 40 with columns left at zero.
    #[test]
    fn the_tiled_factor_has_the_bits_of_the_entry_by_entry_one() {
        let semidefinite = Pivot::Semidefinite {
            negative_floor: 1e-10,
            pivot_floor: 1e-7,
        };
        for (n, shift, pivot) in [
            (1, 1.0, Pivot::Strict),
            (7, 1.0, Pivot::Strict),
            (96, 1.0, Pivot::Strict),
            (97, 1.0, Pivot::Strict),
            (203, 1.0, Pivot::Strict),
            (389, 0.5, Pivot::Strict),
            (203, 0.0, semidefinite),
        ] {
            let a = low_rank_plus_diagonal(n, 40, shift);
            let want = cholesky_lower(&a, n, pivot).unwrap();
            let mut got = a.clone();
            cholesky_lower_in_place(&mut got, n, pivot).unwrap();
            assert_eq!(bits(&got), bits(&want), "side {n}");
        }
    }

    /// A matrix that is positive definite but for a negative diagonal entry
    /// in the third tile is refused by both rules, by both factorisations.
    #[test]
    fn the_tiled_factor_refuses_what_the_entry_by_entry_one_refuses() {
        let n = 250;
        let mut a = low_rank_plus_diagonal(n, 40, 1.0);
        a[200 * n + 200] = -1.0;
        let semidefinite = Pivot::Semidefinite {
            negative_floor: 1e-10,
            pivot_floor: 1e-7,
        };
        for pivot in [Pivot::Strict, semidefinite] {
            assert!(cholesky_lower(&a, n, pivot).is_none());
            assert!(cholesky_lower_in_place(&mut a.clone(), n, pivot).is_none());
        }
    }

    #[test]
    fn the_tiled_factor_does_not_depend_on_the_threads() {
        let n = 389;
        let a = low_rank_plus_diagonal(n, 40, 0.5);
        epistat_testkit::assert_same_on_pools(&epistat_testkit::POOLS, || {
            let mut l = a.clone();
            cholesky_lower_in_place(&mut l, n, Pivot::Strict).unwrap();
            l
        });
    }
}
