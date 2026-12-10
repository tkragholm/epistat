//! The two inner steps of a right-looking tiled Cholesky factorisation of a
//! row-major matrix: the forward substitution of a panel of rows against the
//! factorised diagonal tile, and the update of the trailing lower triangle by
//! the panel's products.
//!
//! The factorisation itself, the diagonal tiles and the choice of rows per
//! task, is the caller's; `epistat-linalg`'s `cholesky_lower_in_place` is
//! one. The matrix has side $n$ and row stride $n$. The tile covers columns
//! $k_0$ to $k_0 + k_b - 1$, given as `k0` and `kb`, with $k_b$ at most
//! [`TILE`], and the rows below it start at row $r_0 = k_0 + k_b$, given as
//! `r0`.
//!
//! # The packed panel
//!
//! [`solve_panel`] writes the panel's entries twice: into the rows, as the
//! factor, and into a packed copy that [`update_trailing`] reads. The packed
//! copy holds the rows below the tile in blocks of [`BLOCK`] rows, column by
//! column within a block: with $B$ the value of [`BLOCK`], the entry of row
//! $r_0 + r$ in column $k_0 + k$ is at position
//!
//! $$
//! \lfloor r/B \rfloor B k_b + k B + (r \bmod B).
//! $$
//!
//! Its length is a multiple of $B k_b$, and the slots of rows past the last
//! are zero.
//!
//! # Order of operations
//!
//! Entry $(i, j)$ of the panel, for a column $k_0 \le j \lt k_0 + k_b$ of the
//! tile, is
//!
//! $$
//! l_{ij} = \Bigl(a_{ij} - \sum_{k=k_0}^{j-1} l_{ik} l_{jk}\Bigr) \Big/ l_{jj},
//! $$
//!
//! with $a_{ij}$ the entry as the updates of earlier tiles left it, each
//! product rounded and subtracted one at a time in increasing $k$, then one
//! division, so the panel is what an entry-by-entry factorisation computes. [`solve_panel`] computes four
//! rows at once, one per lane of a vector, each lane in that order.
//!
//! [`update_trailing`] subtracts from every entry $(i, j)$ of the trailing
//! lower triangle the products $l_{ik} l_{jk}$ over the tile's columns
//! $k_0 \le k \lt k_0 + k_b$, one at a time in increasing $k$. It works on register blocks of 4 rows by 8 columns
//! at the AVX2, AVX-512 and NEON levels, which hold 8 vector accumulators,
//! and 4 by 4 at the levels with 128-bit registers, where 4 by 8 does not fit
//! in the registers. The block changes which entries are computed together,
//! not the order of any entry's subtractions, so the bits are the same at
//! every level. Blocks that cross the diagonal also write entries above it,
//! which the caller ignores. No multiply is fused with a subtraction.

use fearless_simd::{Simd, f64x4, prelude::*};

use crate::Level;

/// The largest side of a diagonal tile, and the width of the column stripes
/// over which [`update_trailing`] walks the trailing matrix.
pub const TILE: usize = 96;

/// Rows per block of the packed panel; divides [`TILE`].
pub const BLOCK: usize = 4;

/// Solves the panel of rows `rows`, full rows of the matrix below the
/// diagonal tile, for their entries in the tile's columns `k0..k0 + kb`, and
/// writes those entries into `rows` and into `pack`, the packed copy of these
/// rows (see the [module](self)). `tile` is the matrix from the tile's first
/// row on, its tile already factorised.
///
/// An entry is divided by the diagonal entry of its column, or, with
/// `zero_unless_above = Some(floor)`, set to zero where that diagonal entry
/// is not above `floor`, as for a positive semidefinite matrix.
///
/// # Panics
///
/// Panics when `rows` is not whole rows, or `pack` has fewer than
/// `rows.div_ceil(BLOCK) * BLOCK * kb` entries.
pub fn solve_panel(
    rows: &mut [f64],
    n: usize,
    tile: &[f64],
    k0: usize,
    kb: usize,
    zero_unless_above: Option<f64>,
    pack: &mut [f64],
) {
    solve_panel_at(
        crate::level(),
        rows,
        n,
        tile,
        k0,
        kb,
        zero_unless_above,
        pack,
    );
}

#[doc(hidden)]
pub fn solve_panel_at(
    level: Level,
    rows: &mut [f64],
    n: usize,
    tile: &[f64],
    k0: usize,
    kb: usize,
    zero_unless_above: Option<f64>,
    pack: &mut [f64],
) {
    assert_eq!(rows.len() % n, 0, "whole rows");
    assert!(
        pack.len() >= (rows.len() / n).div_ceil(BLOCK) * BLOCK * kb,
        "a packed block for every four rows"
    );
    fearless_simd::dispatch!(level, simd => solve_panel_body(simd, rows, n, tile, k0, kb, zero_unless_above, pack));
}

#[inline(always)]
fn solve_panel_body<S: Simd>(
    simd: S,
    rows: &mut [f64],
    n: usize,
    tile: &[f64],
    k0: usize,
    kb: usize,
    zero_unless_above: Option<f64>,
    pack: &mut [f64],
) {
    let height = rows.len() / n;
    for b in 0..height.div_ceil(BLOCK) {
        let live = BLOCK.min(height - b * BLOCK);
        let block = &mut pack[b * BLOCK * kb..(b + 1) * BLOCK * kb];
        for j in 0..kb {
            let mut a = [0.0_f64; BLOCK];
            for (r, slot) in a.iter_mut().enumerate().take(live) {
                *slot = rows[(b * BLOCK + r) * n + k0 + j];
            }
            let mut acc = f64x4::from_slice(simd, &a);
            let above = &tile[j * n + k0..j * n + k0 + j];
            for (k, &u) in above.iter().enumerate() {
                let l = f64x4::from_slice(simd, &block[k * BLOCK..(k + 1) * BLOCK]);
                acc -= l * f64x4::splat(simd, u);
            }
            let diagonal = tile[j * n + k0 + j];
            let entry = if zero_unless_above.is_none_or(|floor| diagonal > floor) {
                acc / f64x4::splat(simd, diagonal)
            } else {
                f64x4::splat(simd, 0.0)
            };
            let mut out = [0.0_f64; BLOCK];
            entry.store_slice(&mut out);
            block[j * BLOCK..j * BLOCK + live].copy_from_slice(&out[..live]);
        }
        for r in 0..live {
            let row = &mut rows[(b * BLOCK + r) * n + k0..(b * BLOCK + r) * n + k0 + kb];
            for (j, entry) in row.iter_mut().enumerate() {
                *entry = block[j * BLOCK + r];
            }
        }
    }
}

/// Subtracts from the entries of `rows`, full rows of the matrix that start
/// `first` rows below row `r0`, the products over the `kb` columns of the
/// packed panel `packed` (all rows below the tile, see the [module](self)),
/// for the columns from `r0` to the diagonal.
///
/// # Panics
///
/// Panics when `rows` is not whole rows or `packed` is shorter than the
/// panel of every row below the tile.
pub fn update_trailing(
    rows: &mut [f64],
    n: usize,
    first: usize,
    r0: usize,
    kb: usize,
    packed: &[f64],
) {
    update_trailing_at(crate::level(), rows, n, first, r0, kb, packed);
}

#[doc(hidden)]
pub fn update_trailing_at(
    level: Level,
    rows: &mut [f64],
    n: usize,
    first: usize,
    r0: usize,
    kb: usize,
    packed: &[f64],
) {
    assert_eq!(rows.len() % n, 0, "whole rows");
    assert!(
        packed.len() >= (n - r0).div_ceil(BLOCK) * BLOCK * kb,
        "a packed block for every four rows below the tile"
    );
    let wide = wide_registers(level);
    fearless_simd::dispatch!(level, simd => update_trailing_body(simd, wide, rows, n, first, r0, kb, packed));
}

/// Whether the level has 256-bit or wider registers, or NEON's 32 registers,
/// so that a block of 4 by 8 accumulators stays in registers.
fn wide_registers(level: Level) -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        level.as_avx2().is_some()
    }
    #[cfg(target_arch = "aarch64")]
    {
        level.as_neon().is_some()
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = level;
        false
    }
}

#[inline(always)]
fn update_trailing_body<S: Simd>(
    simd: S,
    wide: bool,
    rows: &mut [f64],
    n: usize,
    first: usize,
    r0: usize,
    kb: usize,
    packed: &[f64],
) {
    let height = rows.len() / n;
    let span = BLOCK * kb;
    let width = n - r0;
    let panel = |q: usize| &packed[q * span..(q + 1) * span];
    let mut j0 = 0;
    while j0 < first + height {
        for ib in (0..height).step_by(BLOCK) {
            let i = first + ib;
            let a = panel(i / BLOCK);
            let jend = (j0 + TILE).min(i + 1);
            let mut j = j0;
            while j < jend {
                let at = Block {
                    n,
                    row: ib,
                    col: r0 + j,
                    rows: BLOCK.min(height - ib),
                    cols: width - j,
                };
                if !wide {
                    block_4x4(rows, at, a, panel(j / BLOCK));
                    j += BLOCK;
                } else if j + BLOCK < jend {
                    block_4xw::<S, 2>(simd, rows, at, a, [panel(j / BLOCK), panel(j / BLOCK + 1)]);
                    j += 2 * BLOCK;
                } else {
                    block_4xw::<S, 1>(simd, rows, at, a, [panel(j / BLOCK)]);
                    j += BLOCK;
                }
            }
        }
        j0 += TILE;
    }
}

/// Where a register block sits in `rows`: its first row and column, the rows
/// of it that exist, and the columns from its first to the matrix's edge.
#[derive(Clone, Copy)]
struct Block {
    n: usize,
    row: usize,
    col: usize,
    rows: usize,
    cols: usize,
}

/// The 4 by 4 block in plain arrays, for the levels with 128-bit registers.
#[inline(always)]
fn block_4x4(rows: &mut [f64], at: Block, a: &[f64], b: &[f64]) {
    let cols = BLOCK.min(at.cols);
    let mut acc = [[0.0_f64; BLOCK]; BLOCK];
    for (r, acc_row) in acc.iter_mut().enumerate().take(at.rows) {
        let start = (at.row + r) * at.n + at.col;
        acc_row[..cols].copy_from_slice(&rows[start..start + cols]);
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
    for (r, acc_row) in acc.iter().enumerate().take(at.rows) {
        let start = (at.row + r) * at.n + at.col;
        rows[start..start + cols].copy_from_slice(&acc_row[..cols]);
    }
}

/// The block of 4 rows by $4W$ columns in `f64x4` accumulators, `W` of
/// them per row.
#[inline(always)]
fn block_4xw<S: Simd, const W: usize>(
    simd: S,
    rows: &mut [f64],
    at: Block,
    a: &[f64],
    b: [&[f64]; W],
) {
    let cols = (BLOCK * W).min(at.cols);
    let mut tmp = [[0.0_f64; 8]; BLOCK];
    for (r, row) in tmp.iter_mut().enumerate().take(at.rows) {
        let start = (at.row + r) * at.n + at.col;
        row[..cols].copy_from_slice(&rows[start..start + cols]);
    }
    let mut acc: [[f64x4<S>; W]; BLOCK] = core::array::from_fn(|r| {
        core::array::from_fn(|w| f64x4::from_slice(simd, &tmp[r][BLOCK * w..BLOCK * (w + 1)]))
    });
    for k in 0..a.len() / BLOCK {
        let bk: [f64x4<S>; W] =
            core::array::from_fn(|w| f64x4::from_slice(simd, &b[w][k * BLOCK..(k + 1) * BLOCK]));
        for (r, acc_row) in acc.iter_mut().enumerate() {
            let x = f64x4::splat(simd, a[k * BLOCK + r]);
            for (s, &y) in acc_row.iter_mut().zip(&bk) {
                *s -= x * y;
            }
        }
    }
    for (row, acc_row) in tmp.iter_mut().zip(&acc) {
        for (w, s) in acc_row.iter().enumerate() {
            s.store_slice(&mut row[BLOCK * w..BLOCK * (w + 1)]);
        }
    }
    for (r, row) in tmp.iter().enumerate().take(at.rows) {
        let start = (at.row + r) * at.n + at.col;
        rows[start..start + cols].copy_from_slice(&row[..cols]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::levels;

    /// A symmetric positive definite matrix of side $n$ with entries that are
    /// not exact in binary.
    fn matrix(n: usize) -> Vec<f64> {
        let rank = 30;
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
            a[i * n + i] += 1.0 + (i % 7) as f64 / 7.0;
        }
        a
    }

    /// The entry-by-entry factor, its products in increasing $k$.
    fn entry_by_entry(a: &[f64], n: usize) -> Vec<f64> {
        let mut l = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                l[i * n + j] = if i == j {
                    sum.sqrt()
                } else {
                    sum / l[j * n + j]
                };
            }
        }
        l
    }

    /// The tiled factor with these kernels at `level`, rows in tasks of
    /// `TILE` rows as a caller would split them.
    fn tiled(level: Level, a: &[f64], n: usize) -> Vec<f64> {
        let mut m = a.to_vec();
        let mut packed = Vec::new();
        let mut k0 = 0;
        while k0 < n {
            let kb = TILE.min(n - k0);
            let r0 = k0 + kb;
            for i in k0..r0 {
                for j in k0..=i {
                    let mut sum = m[i * n + j];
                    for k in k0..j {
                        sum -= m[i * n + k] * m[j * n + k];
                    }
                    m[i * n + j] = if i == j {
                        sum.sqrt()
                    } else {
                        sum / m[j * n + j]
                    };
                }
            }
            if r0 < n {
                let (top, bottom) = m.split_at_mut(r0 * n);
                let tile = &top[k0 * n..];
                packed.clear();
                packed.resize((n - r0).div_ceil(BLOCK) * BLOCK * kb, 0.0);
                for (rows, pack) in bottom
                    .chunks_mut(TILE * n)
                    .zip(packed.chunks_mut(TILE * kb))
                {
                    solve_panel_at(level, rows, n, tile, k0, kb, None, pack);
                }
                for (t, rows) in bottom.chunks_mut(TILE * n).enumerate() {
                    update_trailing_at(level, rows, n, t * TILE, r0, kb, &packed);
                }
            }
            k0 = r0;
        }
        for i in 0..n {
            m[i * n + i + 1..(i + 1) * n].fill(0.0);
        }
        m
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn the_tiled_factor_has_the_bits_of_the_entry_by_entry_one_at_every_level() {
        for n in [1, 5, 96, 97, 101, 199, 203, 290] {
            let a = matrix(n);
            let want = bits(&entry_by_entry(&a, n));
            for level in levels() {
                assert_eq!(bits(&tiled(level, &a, n)), want, "n = {n} at {level:?}");
            }
        }
    }

    #[test]
    fn a_column_with_a_small_pivot_is_zero_in_the_semidefinite_rule() {
        let (n, k0, kb) = (7, 0, 3);
        let mut tile = vec![0.0; n * n];
        tile[0] = 2.0;
        tile[n + 1] = 1e-9;
        tile[n] = 0.5;
        tile[2 * n + 2] = 3.0;
        let rows_in: Vec<f64> = (0..2 * n).map(|i| i as f64 * 0.37 - 1.0).collect();
        for level in levels() {
            let mut rows = rows_in.clone();
            let mut pack = vec![0.0; BLOCK * kb];
            solve_panel_at(level, &mut rows, n, &tile, k0, kb, Some(1e-7), &mut pack);
            for r in 0..2 {
                let row = &rows_in[r * n..r * n + kb];
                let l0 = row[0] / 2.0;
                let l2 = (row[2] - l0 * tile[2 * n]) / 3.0;
                assert_eq!(bits(&rows[r * n..r * n + kb]), bits(&[l0, 0.0, l2]));
                assert_eq!(
                    bits(&[pack[r], pack[BLOCK + r], pack[2 * BLOCK + r]]),
                    bits(&[l0, 0.0, l2])
                );
            }
            assert_eq!(bits(&pack[2..4]), bits(&[0.0, 0.0]));
        }
    }
}
