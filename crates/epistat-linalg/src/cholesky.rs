//! The lower Cholesky factor of a symmetric matrix on a row-major slice.
//!
//! The factor `L` with `A = L L^T` is built row by row. Entry `(i, j)` for
//! `j <= i` is `(a_ij - sum_{k<j} l_ik l_jk) / l_jj`, the sum taken in column
//! order with no fused multiply-add, and the diagonal entry is the square
//! root of the same difference. What counts as a usable pivot is the caller's
//! choice, see [`Pivot`].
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
//! 3. every entry `(i, j)` of the lower triangle to the right of those
//!    columns has the products `l_ik l_jk` over the tile's columns
//!    subtracted from it, one at a time in increasing `k`.
//!
//! Over all tiles, entry `(i, j)` thus has `l_i0 l_j0`, `l_i1 l_j1`, ...
//! subtracted from `a_ij` in increasing `k`, the sequence of operations of
//! [`cholesky_lower`], so the two factors are equal bit for bit. Step 3 works
//! on blocks of 4 by 4 entries with copies of the tile's columns laid out for
//! it, which is where the time goes. With the `parallel` feature, steps 2 and
//! 3 run on the rayon pool in fixed blocks of rows; each entry is computed by
//! one thread in the same order whatever the number of threads, so the bits
//! do not depend on it.
//!
//! # References
//!
//! 1. Golub GH, Van Loan CF. Matrix Computations. 4th ed. Baltimore: Johns
//!    Hopkins University Press; 2013. Section 4.2.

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

/// Side of the square tiles of [`cholesky_lower_in_place`].
const TILE: usize = 96;
/// Side of the register blocks of its trailing update; divides [`TILE`].
const BLOCK: usize = 4;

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
            let panel = |(rows, pack): (&mut [f64], &mut [f64])| {
                solve_panel(rows, pack, tile, n, k0, kb, pivot);
            };
            #[cfg(feature = "parallel")]
            bottom
                .par_chunks_mut(TILE * n)
                .zip(packed.par_chunks_mut(TILE * kb))
                .for_each(panel);
            #[cfg(not(feature = "parallel"))]
            bottom
                .chunks_mut(TILE * n)
                .zip(packed.chunks_mut(TILE * kb))
                .for_each(panel);
            let packed = &packed;
            let update = |(t, rows): (usize, &mut [f64])| {
                update_trailing(rows, t * TILE, packed, n, r0, kb);
            };
            #[cfg(feature = "parallel")]
            bottom.par_chunks_mut(TILE * n).enumerate().for_each(update);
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

/// The entries in columns `k0..k0 + kb` of the full rows `rows`, by forward
/// substitution against the factorised diagonal tile `tile` (its rows, full
/// width), and their copy into `pack` in blocks of [`BLOCK`] rows, column by
/// column within a block.
fn solve_panel(
    rows: &mut [f64],
    pack: &mut [f64],
    tile: &[f64],
    n: usize,
    k0: usize,
    kb: usize,
    pivot: Pivot,
) {
    for (r, row) in rows.chunks_exact_mut(n).enumerate() {
        let row = &mut row[k0..k0 + kb];
        for j in 0..kb {
            let above = &tile[j * n + k0..j * n + k0 + j];
            let mut sum = row[j];
            for (&l, &u) in row[..j].iter().zip(above) {
                sum -= l * u;
            }
            row[j] = off_diagonal_entry(sum, tile[j * n + k0 + j], pivot);
        }
        let block = &mut pack[(r / BLOCK) * BLOCK * kb..];
        for (k, &v) in row.iter().enumerate() {
            block[k * BLOCK + r % BLOCK] = v;
        }
    }
}

/// Subtracts from the entries of the full rows `rows`, which start `first`
/// rows below row `r0`, the products over the `kb` columns of the packed
/// panel `packed`, for the columns from `r0` to the diagonal.
fn update_trailing(rows: &mut [f64], first: usize, packed: &[f64], n: usize, r0: usize, kb: usize) {
    let height = rows.len() / n;
    let span = BLOCK * kb;
    let mut j0 = 0;
    while j0 < first + height {
        for ib in (0..height).step_by(BLOCK) {
            let i = first + ib;
            let a = &packed[(i / BLOCK) * span..(i / BLOCK + 1) * span];
            let jend = (j0 + TILE).min(i + 1);
            for j in (j0..jend).step_by(BLOCK) {
                let b = &packed[(j / BLOCK) * span..(j / BLOCK + 1) * span];
                let block_rows = BLOCK.min(height - ib);
                let block_cols = BLOCK.min(n - r0 - j);
                let mut acc = [[0.0_f64; BLOCK]; BLOCK];
                for (r, acc_row) in acc.iter_mut().enumerate().take(block_rows) {
                    let at = (ib + r) * n + r0 + j;
                    acc_row[..block_cols].copy_from_slice(&rows[at..at + block_cols]);
                }
                for (ak, bk) in a
                    .as_chunks::<BLOCK>()
                    .0
                    .iter()
                    .zip(b.as_chunks::<BLOCK>().0)
                {
                    for (acc_row, &x) in acc.iter_mut().zip(ak) {
                        for (s, &y) in acc_row.iter_mut().zip(bk) {
                            *s -= x * y;
                        }
                    }
                }
                for (r, acc_row) in acc.iter().enumerate().take(block_rows) {
                    let at = (ib + r) * n + r0 + j;
                    rows[at..at + block_cols].copy_from_slice(&acc_row[..block_cols]);
                }
            }
        }
        j0 += TILE;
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

    /// A symmetric matrix `U U' / rank + diag(shift)` of side `n` with
    /// pseudo-random `U`, so that its entries are not exact in binary.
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
