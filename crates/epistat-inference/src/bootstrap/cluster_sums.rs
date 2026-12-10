//! Per-cluster sums under the fractional random weight bootstrap.

use std::collections::HashMap;

use epistat_core::{Seed, check};
use epistat_rng::Stream;
use rayon::prelude::*;

use crate::{Error, check_length};

/// Columns of per-cluster sums, read under the fractional random weight
/// bootstrap: each replicate gives cluster $g$ a weight $w_g$, and the
/// replicate total of column $c$ is $\sum_g w_g v_{cg}$.
///
/// An estimator that is a function of weighted sums over rows, such as a
/// weighted mean $\sum_i w_i y_i / \sum_i w_i$ or a difference of two of them, is a
/// function of these totals once each column holds one cluster's contribution
/// to one sum. The rows are reduced to the columns once, with [`add`], and a
/// replicate never reads them again: its cost is that of a dot product over
/// the clusters, whatever the number of rows.
///
/// # Method
///
/// The weights of replicate $r$ are those of
/// `epistat_rng::dirichlet_weights(G, seeds[r])`: $G$ independent $\operatorname{Exp}(1)$
/// variates scaled to sum to $G$, the $\operatorname{Dirichlet}(1, \dots, 1)$ weights of the
/// Bayesian bootstrap \[1\] scaled to mean one, which is the fractional random
/// weight bootstrap \[2\]. Every column of a replicate reads the same weights,
/// so statistics built from different columns are resampled together.
///
/// # Determinism
///
/// With $e_g$ the $\operatorname{Exp}(1)$ variates of a replicate and $s = G / \sum_g e_g$, so
/// that $w_g = s e_g$, a replicate total is $s \sum_g v_{cg} e_g$. Both sums run
/// in cluster order, that of the terms from `-0.0` as `Iterator::sum` does, so
/// each total is that expression to the bit. It differs from $\sum_g v_{cg} w_g$
/// by rounding only. Replicates are computed eight at a time and clusters in
/// tiles, which changes the order of the loops and not of any sum. Columns
/// with the same values are summed once, and a column that is mostly zero is
/// summed over its non-zero values, which gives the same bits. Each
/// replicate depends on its seed alone, so the result is the same on any
/// number of threads.
///
/// # References
///
/// 1. Rubin DB. The Bayesian bootstrap. Ann Stat. 1981;9(1):130-4.
/// 2. Xu L, Gotwalt C, Hong Y, King CB, Meeker WQ. Applications of the
///    fractional-random-weight bootstrap. Am Stat. 2020;74(4):345-58.
///
/// [`add`]: Self::add
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterSums {
    clusters: usize,
    columns: usize,
    /// Column-major: column `c` is `values[c * clusters..(c + 1) * clusters]`.
    values: Vec<f64>,
}

/// Replicates whose weights are drawn together, one pass over the sums
/// serving all of them.
const REPLICATE_BLOCK: usize = 8;

/// Clusters whose weights for one block of replicates are held at once.
const CLUSTER_TILE: usize = 1024;

impl ClusterSums {
    /// `columns` columns of zeros over `clusters` clusters.
    #[must_use]
    pub fn zeros(clusters: usize, columns: usize) -> Self {
        Self {
            clusters,
            columns,
            values: vec![0.0; clusters * columns],
        }
    }

    /// The sums given column by column, each with one value per cluster.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when the columns differ in length.
    ///
    /// [`InputError::Length`]: epistat_core::InputError::Length
    pub fn from_columns(columns: &[&[f64]]) -> Result<Self, Error> {
        let clusters = columns.first().map_or(0, |column| column.len());
        let mut values = Vec::with_capacity(clusters * columns.len());
        for column in columns {
            check_length("per-cluster column", clusters, column.len())?;
            values.extend_from_slice(column);
        }
        Ok(Self {
            clusters,
            columns: columns.len(),
            values,
        })
    }

    /// The sums as one column-major vector: column `c` is
    /// `values[c * clusters..(c + 1) * clusters]`. A caller that fills the
    /// columns in parallel, with `par_chunks_mut(clusters)`, hands them over
    /// without a copy.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when `values` does not hold
    /// `clusters * columns` values.
    ///
    /// [`InputError::Length`]: epistat_core::InputError::Length
    pub fn from_column_major(
        clusters: usize,
        columns: usize,
        values: Vec<f64>,
    ) -> Result<Self, Error> {
        check_length("per-cluster sums", clusters * columns, values.len())?;
        Ok(Self {
            clusters,
            columns,
            values,
        })
    }

    /// The number of clusters.
    #[must_use]
    pub const fn clusters(&self) -> usize {
        self.clusters
    }

    /// The number of columns.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// Column `column`, one value per cluster.
    ///
    /// # Panics
    ///
    /// When `column` is not below [`columns`](Self::columns).
    #[must_use]
    pub fn column(&self, column: usize) -> &[f64] {
        &self.values[column * self.clusters..(column + 1) * self.clusters]
    }

    /// Add `value` to the sum of `cluster` in `column`. Repeated calls add in
    /// the order they are made.
    ///
    /// # Panics
    ///
    /// When `column` or `cluster` is out of range.
    pub fn add(&mut self, column: usize, cluster: usize, value: f64) {
        assert!(
            cluster < self.clusters,
            "cluster {cluster} of {}",
            self.clusters
        );
        self.values[column * self.clusters + cluster] += value;
    }

    /// Every column's total under explicit cluster weights, in cluster order
    /// from `-0.0`.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when `weights` does not hold one weight per
    /// cluster.
    ///
    /// [`InputError::Length`]: epistat_core::InputError::Length
    pub fn totals(&self, weights: &[f64]) -> Result<Vec<f64>, Error> {
        check_length("cluster weights", self.clusters, weights.len())?;
        Ok((0..self.columns)
            .map(|c| self.column(c).iter().zip(weights).map(|(v, w)| v * w).sum())
            .collect())
    }

    /// `statistic` of each replicate's totals, one replicate per seed, in the
    /// order of `seeds`.
    ///
    /// Replicate `r` gives the clusters the weights of
    /// `epistat_rng::dirichlet_weights(G, seeds[r])` and passes `statistic`
    /// the totals of every column, in column order, as [`totals`] gives them
    /// under those weights up to rounding. Seeds from `epistat_rng::replicate_seeds` make
    /// replicate `r` depend on the root seed and `r` only.
    ///
    /// # Errors
    ///
    /// [`InputError::NotFinite`] when a sum is NaN or infinite.
    ///
    /// [`totals`]: Self::totals
    /// [`InputError::NotFinite`]: epistat_core::InputError::NotFinite
    pub fn map_replicates<T, F>(&self, seeds: &[Seed], statistic: F) -> Result<Vec<T>, Error>
    where
        T: Send,
        F: Fn(&[f64]) -> T + Sync,
    {
        (0..self.columns)
            .into_par_iter()
            .try_for_each(|c| check::finite_column("per-cluster sums", c, self.column(c)))?;
        let terms = Terms::new(self);
        Ok(seeds
            .par_chunks(REPLICATE_BLOCK)
            .flat_map_iter(|block| {
                self.block_totals(&terms, block)
                    .into_iter()
                    .map(|totals| statistic(&totals))
            })
            .collect())
    }

    /// The totals of every column in each replicate of `seeds`, at most
    /// [`REPLICATE_BLOCK`] of them. The terms are summed under the clusters'
    /// $\operatorname{Exp}(1)$ variates and the totals multiplied by the replicate's scale,
    /// which is known once every variate is drawn. A block therefore draws
    /// each variate once and holds one tile of them whatever the number of
    /// clusters.
    fn block_totals(&self, terms: &Terms, seeds: &[Seed]) -> Vec<Vec<f64>> {
        self.block_totals_at(epistat_kernels::level(), terms, seeds)
    }

    /// [`block_totals`](Self::block_totals) with the tile sums compiled for
    /// `level`.
    fn block_totals_at(
        &self,
        level: epistat_kernels::Level,
        terms: &Terms,
        seeds: &[Seed],
    ) -> Vec<Vec<f64>> {
        let width = seeds.len();
        let mut streams: Vec<Stream> = seeds.iter().map(|&seed| Stream::seeded(seed)).collect();
        let mut dense = vec![[-0.0_f64; REPLICATE_BLOCK]; terms.dense.len()];
        // A sparse column has at least one zero term, which takes a total
        // from `-0.0` to `0.0`.
        let mut sparse = vec![[0.0_f64; REPLICATE_BLOCK]; terms.sparse.len()];
        let mut tile = vec![[0.0_f64; REPLICATE_BLOCK]; CLUSTER_TILE.min(self.clusters)];
        let mut variates = vec![0.0_f64; CLUSTER_TILE.min(self.clusters)];
        let mut drawn = [0.0_f64; REPLICATE_BLOCK];
        for (t, start) in (0..self.clusters).step_by(CLUSTER_TILE).enumerate() {
            let len = CLUSTER_TILE.min(self.clusters - start);
            let tile = &mut tile[..len];
            let variates = &mut variates[..len];
            for (lane, stream) in streams.iter_mut().enumerate() {
                stream.fill_exp1(variates);
                for (slot, &variate) in tile.iter_mut().zip(variates.iter()) {
                    slot[lane] = variate;
                    drawn[lane] += variate;
                }
            }
            let range = start..start + len;
            let tile = &*tile;
            epistat_kernels::run(
                level,
                #[inline(always)]
                || {
                    for (g, group) in dense.chunks_mut(COLUMN_GROUP).enumerate() {
                        let column = |k: usize| {
                            &self.column(terms.dense[g * COLUMN_GROUP + k])[range.clone()]
                        };
                        if let Ok(four) =
                            <&mut [[f64; REPLICATE_BLOCK]; COLUMN_GROUP]>::try_from(&mut *group)
                        {
                            add_tile(four, std::array::from_fn(column), tile);
                        } else {
                            for (k, total) in group.iter_mut().enumerate() {
                                add_tile(std::array::from_mut(total), [column(k)], tile);
                            }
                        }
                    }
                    for (total, column) in sparse.iter_mut().zip(&terms.sparse) {
                        add_sparse_tile(total, column.tile(t), tile);
                    }
                },
            );
        }
        (0..width)
            .map(|lane| {
                // The scale of `dirichlet_weights`, from the same sum.
                let scale = if drawn[lane] > 0.0 {
                    self.clusters as f64 / drawn[lane]
                } else {
                    1.0
                };
                terms
                    .source
                    .iter()
                    .map(|source| match *source {
                        Source::Dense(at) => dense[at][lane] * scale,
                        Source::Sparse(at) => sparse[at][lane] * scale,
                    })
                    .collect()
            })
            .collect()
    }
}

/// Where the total of a column is accumulated: a position in
/// [`Terms::dense`] or in [`Terms::sparse`].
#[derive(Clone, Copy, Debug)]
enum Source {
    Dense(usize),
    Sparse(usize),
}

/// The non-zero sums of one column, in cluster order.
#[derive(Debug)]
struct SparseColumn {
    /// The position of each entry within its tile, and its sum.
    entries: Vec<(u32, f64)>,
    /// The entries of tile `t` are `entries[tiles[t]..tiles[t + 1]]`.
    tiles: Vec<usize>,
}

impl SparseColumn {
    fn new(column: &[f64], nonzero: usize) -> Self {
        let mut entries = Vec::with_capacity(nonzero);
        let mut tiles = vec![0];
        for tile in column.chunks(CLUSTER_TILE) {
            entries.extend(
                (0_u32..)
                    .zip(tile)
                    .filter(|(_, v)| **v != 0.0)
                    .map(|(i, v)| (i, *v)),
            );
            tiles.push(entries.len());
        }
        Self { entries, tiles }
    }

    fn tile(&self, t: usize) -> &[(u32, f64)] {
        &self.entries[self.tiles[t]..self.tiles[t + 1]]
    }
}

/// The columns a replicate reads. A column equal to an earlier one takes its
/// total, and a column with few non-zero sums is read through a list of them:
/// a zero term leaves a running total as it is, so leaving it out changes no
/// bit.
#[derive(Debug)]
struct Terms {
    /// The columns read in full.
    dense: Vec<usize>,
    /// The columns read through their non-zero sums.
    sparse: Vec<SparseColumn>,
    /// Where each column's total is.
    source: Vec<Source>,
}

/// A column is read through its non-zero sums when at most one in this many is
/// non-zero. One entry of a list costs up to four of a full column, whose
/// totals advance [`COLUMN_GROUP`] columns side by side.
const SPARSE_RATIO: usize = 4;

impl Terms {
    fn new(sums: &ClusterSums) -> Self {
        // The number of non-zero sums and the sum of the bits, so that only
        // likely equal columns are compared.
        let keys: Vec<(usize, u64)> = (0..sums.columns)
            .into_par_iter()
            .map(|c| {
                sums.column(c)
                    .iter()
                    .fold((0, 0_u64), |(nonzero, hash), v| {
                        (
                            nonzero + usize::from(*v != 0.0),
                            hash.wrapping_add(v.to_bits()),
                        )
                    })
            })
            .collect();
        let mut first: HashMap<(usize, u64), usize> = HashMap::new();
        let mut owner = Vec::with_capacity(sums.columns);
        for (c, &key) in keys.iter().enumerate() {
            let earlier = *first.entry(key).or_insert(c);
            let same = sums.column(earlier) == sums.column(c);
            owner.push(if same { earlier } else { c });
        }
        let own: Vec<usize> = (0..sums.columns).filter(|&c| owner[c] == c).collect();
        let (few, dense): (Vec<usize>, Vec<usize>) = own
            .into_iter()
            .partition(|&c| keys[c].0 < sums.clusters && keys[c].0 * SPARSE_RATIO <= sums.clusters);
        let mut source = vec![Source::Dense(0); sums.columns];
        for (at, &c) in dense.iter().enumerate() {
            source[c] = Source::Dense(at);
        }
        for (at, &c) in few.iter().enumerate() {
            source[c] = Source::Sparse(at);
        }
        for c in 0..sums.columns {
            source[c] = source[owner[c]];
        }
        let sparse = few
            .par_iter()
            .map(|&c| SparseColumn::new(sums.column(c), keys[c].0))
            .collect();
        Self {
            dense,
            sparse,
            source,
        }
    }
}

/// Columns whose totals are advanced together in one pass over a tile, so
/// that `4 * REPLICATE_BLOCK` independent sums run side by side and each
/// weight is read once for all of them.
const COLUMN_GROUP: usize = 4;

/// Add one tile's terms to the totals of `K` columns, for every replicate of
/// the block. Each total still adds its terms in cluster order. Inlined into
/// the body that `epistat_kernels::run` compiles for the CPU's level, where the
/// replicates' lanes are vector registers of that level.
#[expect(
    clippy::inline_always,
    reason = "compiled for the level of its caller only when inlined into it"
)]
#[inline(always)]
fn add_tile<const K: usize>(
    totals: &mut [[f64; REPLICATE_BLOCK]; K],
    values: [&[f64]; K],
    tile: &[[f64; REPLICATE_BLOCK]],
) {
    let n = tile.len();
    let values = values.map(|column| &column[..n]);
    for (i, weights) in tile.iter().enumerate() {
        for k in 0..K {
            let v = values[k][i];
            let total = &mut totals[k];
            for lane in 0..REPLICATE_BLOCK {
                total[lane] += v * weights[lane];
            }
        }
    }
}

/// Add one tile's non-zero terms to the totals of one column, for every
/// replicate of the block, in cluster order. Inlined as [`add_tile`] is.
#[expect(
    clippy::inline_always,
    reason = "compiled for the level of its caller only when inlined into it"
)]
#[inline(always)]
fn add_sparse_tile(
    total: &mut [f64; REPLICATE_BLOCK],
    entries: &[(u32, f64)],
    tile: &[[f64; REPLICATE_BLOCK]],
) {
    let mut sum = *total;
    for &(i, v) in entries {
        let weights = &tile[i as usize];
        for lane in 0..REPLICATE_BLOCK {
            sum[lane] += v * weights[lane];
        }
    }
    *total = sum;
}

/// The difference of two weighted means from the four totals
/// $[e_n, e_d, c_n, c_d]$, the exposed numerator and denominator and the
/// comparator numerator and denominator: $e_n / e_d - c_n / c_d$, or `None` when either denominator is not
/// positive, so that a replicate in which an arm has no weight is undefined
/// rather than a difference of zero.
#[must_use]
pub fn mean_difference([en, ed, cn, cd]: [f64; 4]) -> Option<f64> {
    if ed <= 0.0 || cd <= 0.0 {
        return None;
    }
    Some(en / ed - cn / cd)
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_rng::{dirichlet_scale, dirichlet_weights, replicate_seed};

    fn sums(clusters: usize, columns: usize) -> ClusterSums {
        let mut sums = ClusterSums::zeros(clusters, columns);
        let mut stream = Stream::seeded(Seed(7));
        for c in 0..columns {
            for g in 0..clusters {
                sums.add(c, g, stream.uniform() * 100.0 - 30.0);
            }
        }
        sums
    }

    /// The totals under the $\operatorname{Exp}(1)$ variates of `seed`, times the scale.
    fn scaled_totals(sums: &ClusterSums, seed: Seed) -> Vec<f64> {
        let mut variates = vec![0.0; sums.clusters()];
        Stream::seeded(seed).fill_exp1(&mut variates);
        let scale = dirichlet_scale(sums.clusters(), seed);
        sums.totals(&variates)
            .unwrap()
            .into_iter()
            .map(|total| total * scale)
            .collect()
    }

    fn same_bits(a: &[f64], b: &[f64]) {
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(a), bits(b));
    }

    #[test]
    fn each_total_is_the_left_to_right_sum_under_the_dirichlet_weights() {
        // Across a tile boundary and a block boundary.
        let sums = sums(CLUSTER_TILE * 2 + 3, 5);
        let seeds: Vec<Seed> = (0..19).map(|r| replicate_seed(Seed(11), r)).collect();
        let drawn = sums.map_replicates(&seeds, <[f64]>::to_vec).unwrap();
        let mut weights = Vec::new();
        for (&seed, totals) in seeds.iter().zip(&drawn) {
            same_bits(totals, &scaled_totals(&sums, seed));
            dirichlet_weights(sums.clusters(), seed, &mut weights);
            for (c, (total, direct)) in totals
                .iter()
                .zip(sums.totals(&weights).unwrap())
                .enumerate()
            {
                // Each side rounds at most `G + 2` times, every time by at most
                // half an epsilon of the sum of the absolute terms.
                let size: f64 = sums
                    .column(c)
                    .iter()
                    .zip(&weights)
                    .map(|(v, w)| (v * w).abs())
                    .sum();
                let bound = (sums.clusters() + 2) as f64 * f64::EPSILON * size;
                assert!((total - direct).abs() <= bound, "{total} and {direct}");
            }
        }
    }

    #[test]
    fn every_level_gives_the_same_totals() {
        for columns in [1, 4, 6] {
            let sums = sums(CLUSTER_TILE + 5, columns);
            let seeds: Vec<Seed> = (0..REPLICATE_BLOCK as u64)
                .map(|r| replicate_seed(Seed(5), r))
                .collect();
            epistat_kernels::same_at_every_level(|level| {
                sums.block_totals_at(level, &Terms::new(&sums), &seeds)
                    .iter()
                    .flatten()
                    .map(|t| t.to_bits())
                    .collect::<Vec<_>>()
            });
        }
    }

    #[test]
    fn sparse_and_repeated_columns_have_the_bits_of_the_full_sum() {
        let clusters = CLUSTER_TILE * 2 + 3;
        let mut sums = ClusterSums::zeros(clusters, 7);
        let mut stream = Stream::seeded(Seed(9));
        for g in 0..clusters {
            let (value, rare) = (stream.uniform() - 0.4, stream.uniform());
            sums.add(0, g, value);
            sums.add(2, g, value);
            if rare < 0.1 {
                sums.add(1, g, value);
                sums.add(5, g, value);
                sums.add(6, g, -value);
            }
        }
        // Column 3 stays zero, and column 4 has one sum, in the last tile.
        sums.add(4, clusters - 1, 2.5);
        let terms = Terms::new(&sums);
        assert_eq!((terms.dense.len(), terms.sparse.len()), (1, 4));
        let seeds: Vec<Seed> = (0..11).map(|r| replicate_seed(Seed(2), r)).collect();
        let drawn = sums.map_replicates(&seeds, <[f64]>::to_vec).unwrap();
        for (&seed, totals) in seeds.iter().zip(&drawn) {
            same_bits(totals, &scaled_totals(&sums, seed));
        }
    }

    #[test]
    fn replicates_do_not_depend_on_the_thread_count() {
        let sums = sums(300, 4);
        let seeds: Vec<Seed> = (0..40).map(|r| replicate_seed(Seed(3), r)).collect();
        let many = sums.map_replicates(&seeds, <[f64]>::to_vec).unwrap();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let single = one.install(|| sums.map_replicates(&seeds, <[f64]>::to_vec).unwrap());
        assert_eq!(many, single);
    }

    #[test]
    fn edges() {
        let empty = ClusterSums::zeros(0, 2);
        assert_eq!(
            empty
                .map_replicates(&[Seed(1), Seed(2)], <[f64]>::to_vec)
                .unwrap(),
            vec![vec![-0.0, -0.0]; 2]
        );
        assert!(ClusterSums::from_columns(&[&[1.0, 2.0], &[1.0]]).is_err());
        assert!(ClusterSums::from_column_major(2, 2, vec![0.0; 3]).is_err());
        let two = ClusterSums::from_column_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(two.column(1), &[3.0, 4.0]);
        let mut nan = ClusterSums::zeros(2, 1);
        nan.add(0, 1, f64::NAN);
        assert!(nan.map_replicates(&[Seed(1)], <[f64]>::to_vec).is_err());
        assert_eq!(mean_difference([3.0, 1.0, 1.0, 2.0]), Some(2.5));
        assert_eq!(mean_difference([3.0, 0.0, 1.0, 2.0]), None);
    }
}
