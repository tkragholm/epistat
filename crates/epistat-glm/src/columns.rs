//! The columns of a design as contiguous slices, the linear predictor formed
//! from them, and loops over rows that run in parallel.
//!
//! Every loop here computes each row's values from that row's inputs alone,
//! so splitting the rows into chunks for threads changes no bit of a result.
//! Inside `epistat_linalg::serial::run` the chunks run one after another on
//! the calling thread.
//! Sums over rows are not formed here: a caller that needs one writes its
//! terms with these loops and adds them in row order itself.

use epistat_linalg::MatRef;

/// Rows per tile of [`linear_predictor`]: the tile of `eta` stays in the
/// first-level cache while every column is added to it.
const TILE: usize = 1024;

/// The columns of `x` as a column-major copy, empty when `x` is already
/// column-major and is read in place by [`column_slices`]. Chunks of the copy
/// are filled in parallel.
pub(crate) fn contiguous_copy(x: MatRef<'_, f64>) -> Vec<f64> {
    if x.try_as_col_major().is_some() {
        return Vec::new();
    }
    let (n, p) = (x.nrows(), x.ncols());
    if n == 0 {
        return Vec::new();
    }
    let mut copy = vec![0.0; n * p];
    rows::chunks(&mut copy, |at, chunk| {
        let (mut j, mut i) = (at / n, at % n);
        for value in chunk {
            *value = x[(i, j)];
            i += 1;
            if i == n {
                (i, j) = (0, j + 1);
            }
        }
    });
    copy
}

/// The columns of `x` as slices, of `x` itself when it is column-major and
/// otherwise of `copy`, which [`contiguous_copy`] made.
pub(crate) fn column_slices<'a>(x: MatRef<'a, f64>, copy: &'a [f64]) -> Vec<&'a [f64]> {
    let (n, p) = (x.nrows(), x.ncols());
    if let Some(major) = x.try_as_col_major() {
        return (0..p).map(|j| major.col(j).as_slice()).collect();
    }
    if n == 0 {
        return vec![&[]; p];
    }
    copy.chunks_exact(n).collect()
}

/// $\eta_i = \sum_j x_{ij} \beta_j + o_i$ with each row's terms added in column
/// order from negative zero, so every $\eta_i$ has the bits of a sum taken row
/// by row. The
/// design is read a column at a time, a tile of rows after another.
pub(crate) fn linear_predictor(columns: &[&[f64]], beta: &[f64], offset: &[f64]) -> Vec<f64> {
    let mut eta = vec![0.0; offset.len()];
    linear_predictor_into(columns, beta, Some(offset), &mut eta);
    eta
}

/// [`linear_predictor`] written into `eta`, with an offset of zero when
/// `offset` is `None`. The zero is added as an offset would be, so the sign of
/// a zero predictor is that of a zero offset. Chunks of tiles run in parallel.
pub(crate) fn linear_predictor_into(
    columns: &[&[f64]],
    beta: &[f64],
    offset: Option<&[f64]>,
    eta: &mut [f64],
) {
    rows::chunks(eta, |at, chunk| {
        for (t, tile) in chunk.chunks_mut(TILE).enumerate() {
            let at = at + t * TILE;
            tile.fill(-0.0);
            for (column, &b) in columns.iter().zip(beta) {
                for (e, v) in tile.iter_mut().zip(&column[at..]) {
                    *e += v * b;
                }
            }
            match offset {
                Some(offset) => {
                    for (e, o) in tile.iter_mut().zip(&offset[at..]) {
                        *e += o;
                    }
                }
                None => {
                    for e in tile.iter_mut() {
                        *e += 0.0;
                    }
                }
            }
        }
    });
}

/// Loops over the rows of vectors with one value per row, in chunks of
/// [`rows::CHUNK`] rows that run in parallel when there are several, unless
/// [`rows::serial`] holds.
pub(crate) mod rows {
    use rayon::prelude::*;

    /// The rows of one task, a multiple of the tile of the linear predictor.
    pub(crate) const CHUNK: usize = 16 * super::TILE;

    /// Whether the calling thread runs its row loops itself, inside
    /// `epistat_linalg::serial::run`: the chunks of a loop then run one
    /// after another on it, the same chunks as on the pool.
    pub(crate) fn serial() -> bool {
        epistat_linalg::serial::active()
    }

    /// Calls `f(first row, chunk)` on consecutive chunks of `out`.
    pub(crate) fn chunks<T: Send>(out: &mut [T], f: impl Fn(usize, &mut [T]) + Sync) {
        if out.len() <= CHUNK {
            f(0, out);
            return;
        }
        if serial() {
            out.chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(c, chunk)| f(c * CHUNK, chunk));
            return;
        }
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(c, chunk)| f(c * CHUNK, chunk));
    }

    /// Calls `f(row, value)` on every value of `out`.
    pub(crate) fn each<T: Send>(out: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
        chunks(out, |at, chunk| {
            for (k, value) in chunk.iter_mut().enumerate() {
                f(at + k, value);
            }
        });
    }

    /// Calls `f(row, a, b)` on the values of every row of `a` and `b`, which
    /// have the same length.
    pub(crate) fn each2(
        a: &mut [f64],
        b: &mut [f64],
        f: impl Fn(usize, &mut f64, &mut f64) + Sync,
    ) {
        assert_eq!(a.len(), b.len(), "one value per row");
        let run = |at: usize, a: &mut [f64], b: &mut [f64]| {
            for (k, (x, y)) in a.iter_mut().zip(b).enumerate() {
                f(at + k, x, y);
            }
        };
        if a.len() <= CHUNK {
            run(0, a, b);
            return;
        }
        if serial() {
            a.chunks_mut(CHUNK)
                .zip(b.chunks_mut(CHUNK))
                .enumerate()
                .for_each(|(c, (a, b))| run(c * CHUNK, a, b));
            return;
        }
        a.par_chunks_mut(CHUNK)
            .zip(b.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(c, (a, b))| run(c * CHUNK, a, b));
    }

    /// Calls `f(first row, a, b, c, d)` on consecutive chunks of four
    /// vectors with one value per row, which have the same length.
    pub(crate) fn chunks4<A: Send, B: Send, C: Send, D: Send>(
        a: &mut [A],
        b: &mut [B],
        c: &mut [C],
        d: &mut [D],
        f: impl Fn(usize, &mut [A], &mut [B], &mut [C], &mut [D]) + Sync,
    ) {
        let n = a.len();
        assert!(
            b.len() == n && c.len() == n && d.len() == n,
            "one value per row"
        );
        if n <= CHUNK {
            f(0, a, b, c, d);
            return;
        }
        if serial() {
            a.chunks_mut(CHUNK)
                .zip(b.chunks_mut(CHUNK))
                .zip(c.chunks_mut(CHUNK))
                .zip(d.chunks_mut(CHUNK))
                .enumerate()
                .for_each(|(k, (((a, b), c), d))| f(k * CHUNK, a, b, c, d));
            return;
        }
        a.par_chunks_mut(CHUNK)
            .zip(b.par_chunks_mut(CHUNK))
            .zip(c.par_chunks_mut(CHUNK))
            .zip(d.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(k, (((a, b), c), d))| f(k * CHUNK, a, b, c, d));
    }

    /// Whether `a` and `b`, of the same length, have the same bits in every
    /// row.
    pub(crate) fn same_bits(a: &[f64], b: &[f64]) -> bool {
        assert_eq!(a.len(), b.len(), "one value per row");
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());
        if a.len() <= CHUNK || serial() {
            return same(a, b);
        }
        a.par_chunks(CHUNK)
            .zip(b.par_chunks(CHUNK))
            .all(|(a, b)| same(a, b))
    }

    /// Whether `f` holds for every value of `values`.
    #[cfg(test)]
    pub(crate) fn all(values: &[f64], f: impl Fn(f64) -> bool + Sync) -> bool {
        if values.len() <= CHUNK {
            return values.iter().all(|&v| f(v));
        }
        values.par_iter().with_min_len(CHUNK).all(|&v| f(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_linalg::Mat;

    fn by_rows(x: MatRef<'_, f64>, beta: &[f64], offset: &[f64]) -> Vec<f64> {
        (0..x.nrows())
            .map(|i| (0..x.ncols()).map(|j| x[(i, j)] * beta[j]).sum::<f64>() + offset[i])
            .collect()
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    fn design(n: usize, p: usize) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        let mut x = Mat::from_fn(n, p, |_, _| next() * 1e3);
        for i in (0..n).step_by(7) {
            if p > 0 {
                x[(i, 0)] = -0.0;
            }
        }
        for i in (0..n).step_by(5) {
            if p > 1 {
                x[(i, 1)] = 0.0;
            }
        }
        let mut beta: Vec<f64> = (0..p).map(|_| next()).collect();
        if p > 2 {
            beta[2] = -0.0;
        }
        let offset = (0..n)
            .map(|i| if i % 11 == 0 { -0.0 } else { next() })
            .collect();
        (x, beta, offset)
    }

    #[test]
    fn the_predictor_has_the_bits_of_the_row_by_row_sum() {
        for n in [0, 1, 3, 7, 1023, 1024, 1025, 5000] {
            for p in [0, 1, 2, 3, 6, 13] {
                let (x, beta, offset) = design(n, p);
                let copy = contiguous_copy(x.as_ref());
                let cols = column_slices(x.as_ref(), &copy);
                assert_eq!(
                    bits(&linear_predictor(&cols, &beta, &offset)),
                    bits(&by_rows(x.as_ref(), &beta, &offset)),
                    "n {n}, p {p}"
                );
            }
        }
    }

    #[test]
    fn a_nan_and_an_infinity_pass_through_alike() {
        let (mut x, beta, offset) = design(100, 4);
        x[(10, 1)] = f64::NAN;
        x[(20, 2)] = f64::INFINITY;
        let copy = contiguous_copy(x.as_ref());
        let cols = column_slices(x.as_ref(), &copy);
        assert_eq!(
            bits(&linear_predictor(&cols, &beta, &offset)),
            bits(&by_rows(x.as_ref(), &beta, &offset))
        );
    }

    #[test]
    fn a_copy_and_a_comparison_over_several_chunks_see_every_row() {
        let n = 2 * rows::CHUNK + 5;
        let transposed = Mat::from_fn(3, n, |j, i| (i * 3 + j) as f64);
        let copy = contiguous_copy(transposed.as_ref().transpose());
        let expected: Vec<f64> = (0..3)
            .flat_map(|j| (0..n).map(move |i| (i * 3 + j) as f64))
            .collect();
        assert_eq!(bits(&copy), bits(&expected));
        let mut other = expected.clone();
        assert!(rows::same_bits(&copy, &other));
        other[3 * n - 1] = -other[3 * n - 1];
        other[0] = -0.0;
        assert!(!rows::same_bits(&copy, &other));
        other[3 * n - 1] = -other[3 * n - 1];
        assert!(!rows::same_bits(&copy, &other));
    }

    #[test]
    fn a_transposed_design_is_copied_and_gives_the_same_columns() {
        let (x, beta, offset) = design(300, 5);
        let transposed = Mat::from_fn(5, 300, |j, i| x[(i, j)]);
        let view = transposed.as_ref().transpose();
        let copy = contiguous_copy(view);
        assert_eq!(copy.len(), 5 * 300);
        let cols = column_slices(view, &copy);
        assert_eq!(
            bits(&linear_predictor(&cols, &beta, &offset)),
            bits(&by_rows(x.as_ref(), &beta, &offset))
        );
    }
}
