//! Per-cluster sums under the fractional random weight bootstrap.

use epistat_core::check;
use epistat_rng::{Stream, dirichlet_scale};
use rayon::prelude::*;

use crate::{Error, check_length};

/// Columns of per-cluster sums, read under the fractional random weight
/// bootstrap: each replicate gives cluster `g` a weight `w_g`, and the
/// replicate total of column `c` is `sum_g w_g v_cg`.
///
/// An estimator that is a function of weighted sums over rows, such as a
/// weighted mean `sum w y / sum w` or a difference of two of them, is a
/// function of these totals once each column holds one cluster's contribution
/// to one sum. The rows are reduced to the columns once, with [`add`], and a
/// replicate never reads them again: its cost is that of a dot product over
/// the clusters, whatever the number of rows.
///
/// # Method
///
/// The weights of replicate `r` are those of
/// `epistat_rng::dirichlet_weights(G, seeds[r])`: `G` independent `Exp(1)`
/// variates scaled to sum to `G`, the Dirichlet(1, ..., 1) weights of the
/// Bayesian bootstrap \[1\] scaled to mean one, which is the fractional random
/// weight bootstrap \[2\]. Every column of a replicate reads the same weights,
/// so statistics built from different columns are resampled together.
///
/// # Determinism
///
/// A replicate total adds its terms `v_cg * w_g` in cluster order, starting
/// from `-0.0` as `Iterator::sum` does, so each total is that left-to-right
/// sum to the bit. Replicates are computed eight at a time and clusters in
/// tiles, which changes the order of the loops and not of any sum. Each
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
    /// under those weights. Seeds from `epistat_rng::replicate_seeds` make
    /// replicate `r` depend on the root seed and `r` only.
    ///
    /// # Errors
    ///
    /// [`InputError::NotFinite`] when a sum is NaN or infinite.
    ///
    /// [`totals`]: Self::totals
    /// [`InputError::NotFinite`]: epistat_core::InputError::NotFinite
    pub fn map_replicates<T, F>(&self, seeds: &[u64], statistic: F) -> Result<Vec<T>, Error>
    where
        T: Send,
        F: Fn(&[f64]) -> T + Sync,
    {
        (0..self.columns)
            .into_par_iter()
            .try_for_each(|c| check::finite_column("per-cluster sums", c, self.column(c)))?;
        Ok(seeds
            .par_chunks(REPLICATE_BLOCK)
            .flat_map_iter(|block| {
                self.block_totals(block)
                    .into_iter()
                    .map(|totals| statistic(&totals))
            })
            .collect())
    }

    /// The totals of every column in each replicate of `seeds`, at most
    /// [`REPLICATE_BLOCK`] of them. A weight is the cluster's `Exp(1)` variate
    /// times the replicate's scale, the product `dirichlet_weights` stores;
    /// each variate is drawn twice, once for the scale and once for its tile,
    /// so a block holds one tile of weights whatever the number of clusters.
    fn block_totals(&self, seeds: &[u64]) -> Vec<Vec<f64>> {
        self.block_totals_at(epistat_simd::level(), seeds)
    }

    /// [`block_totals`](Self::block_totals) with the tile sums compiled for
    /// `level`.
    fn block_totals_at(&self, level: epistat_simd::Level, seeds: &[u64]) -> Vec<Vec<f64>> {
        let width = seeds.len();
        let scales: Vec<f64> = seeds
            .iter()
            .map(|&seed| dirichlet_scale(self.clusters, seed))
            .collect();
        let mut streams: Vec<Stream> = seeds.iter().map(|&seed| Stream::seeded(seed)).collect();
        let mut totals = vec![[-0.0_f64; REPLICATE_BLOCK]; self.columns];
        let mut tile = vec![[0.0_f64; REPLICATE_BLOCK]; CLUSTER_TILE.min(self.clusters)];
        let mut variates = vec![0.0_f64; CLUSTER_TILE.min(self.clusters)];
        let mut start = 0;
        while start < self.clusters {
            let len = CLUSTER_TILE.min(self.clusters - start);
            let tile = &mut tile[..len];
            let variates = &mut variates[..len];
            for (lane, (stream, &scale)) in streams.iter_mut().zip(&scales).enumerate() {
                stream.fill_exp1(variates);
                for (slot, &variate) in tile.iter_mut().zip(variates.iter()) {
                    slot[lane] = variate * scale;
                }
            }
            let range = start..start + len;
            let tile = &*tile;
            epistat_simd::run(
                level,
                #[inline(always)]
                || {
                    for (g, group) in totals.chunks_mut(COLUMN_GROUP).enumerate() {
                        let column = |k: usize| &self.column(g * COLUMN_GROUP + k)[range.clone()];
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
                },
            );
            start += len;
        }
        (0..width)
            .map(|lane| totals.iter().map(|total| total[lane]).collect())
            .collect()
    }
}

/// Columns whose totals are advanced together in one pass over a tile, so
/// that `4 * REPLICATE_BLOCK` independent sums run side by side and each
/// weight is read once for all of them.
const COLUMN_GROUP: usize = 4;

/// Add one tile's terms to the totals of `K` columns, for every replicate of
/// the block. Each total still adds its terms in cluster order. Inlined into
/// the body that `epistat_simd::run` compiles for the CPU's level, where the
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

/// The difference of two weighted means from the four totals `[exposed
/// numerator, exposed denominator, comparator numerator, comparator
/// denominator]`: `en / ed - cn / cd`, or `None` when either denominator is not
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
    use epistat_rng::{dirichlet_weights, replicate_seed};

    fn sums(clusters: usize, columns: usize) -> ClusterSums {
        let mut sums = ClusterSums::zeros(clusters, columns);
        let mut stream = Stream::seeded(7);
        for c in 0..columns {
            for g in 0..clusters {
                sums.add(c, g, stream.uniform() * 100.0 - 30.0);
            }
        }
        sums
    }

    #[test]
    fn each_total_is_the_left_to_right_sum_under_the_dirichlet_weights() {
        // Across a tile boundary and a block boundary.
        let sums = sums(CLUSTER_TILE * 2 + 3, 5);
        let seeds: Vec<u64> = (0..19).map(|r| replicate_seed(11, r)).collect();
        let drawn = sums.map_replicates(&seeds, <[f64]>::to_vec).unwrap();
        let mut weights = Vec::new();
        for (&seed, totals) in seeds.iter().zip(&drawn) {
            dirichlet_weights(sums.clusters(), seed, &mut weights);
            let expected = sums.totals(&weights).unwrap();
            assert_eq!(
                totals.iter().map(|t| t.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|t| t.to_bits()).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn every_level_gives_the_same_totals() {
        for columns in [1, 4, 6] {
            let sums = sums(CLUSTER_TILE + 5, columns);
            let seeds: Vec<u64> = (0..REPLICATE_BLOCK as u64)
                .map(|r| replicate_seed(5, r))
                .collect();
            epistat_simd::same_at_every_level(|level| {
                sums.block_totals_at(level, &seeds)
                    .iter()
                    .flatten()
                    .map(|t| t.to_bits())
                    .collect::<Vec<_>>()
            });
        }
    }

    #[test]
    fn replicates_do_not_depend_on_the_thread_count() {
        let sums = sums(300, 4);
        let seeds: Vec<u64> = (0..40).map(|r| replicate_seed(3, r)).collect();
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
            empty.map_replicates(&[1, 2], <[f64]>::to_vec).unwrap(),
            vec![vec![-0.0, -0.0]; 2]
        );
        assert!(ClusterSums::from_columns(&[&[1.0, 2.0], &[1.0]]).is_err());
        assert!(ClusterSums::from_column_major(2, 2, vec![0.0; 3]).is_err());
        let two = ClusterSums::from_column_major(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(two.column(1), &[3.0, 4.0]);
        let mut nan = ClusterSums::zeros(2, 1);
        nan.add(0, 1, f64::NAN);
        assert!(nan.map_replicates(&[1], <[f64]>::to_vec).is_err());
        assert_eq!(mean_difference([3.0, 1.0, 1.0, 2.0]), Some(2.5));
        assert_eq!(mean_difference([3.0, 0.0, 1.0, 2.0]), None);
    }
}
