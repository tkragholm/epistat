//! The weighted linear model with one absorbed factor, fitted from sums that
//! do not depend on the order of the rows, with the pairs cluster bootstrap of
//! its coefficients.
//!
//! # Algorithm
//!
//! Row `i` has an outcome `y_i`, regressors `x_i1, ..., x_ik`, a weight
//! `w_i >= 0`, a group `f(i)` whose effect is absorbed, and a cluster `g(i)`
//! that the bootstrap draws. For a linear probability model of a binary `y`
//! with a fixed effect per family and the family as the cluster, this is the
//! within-family (sibling) estimator of a risk difference.
//!
//! With [`Centre::Groups`] the group is the cluster: each cluster has its own
//! intercept. With [`Centre::Sample`] every row is in one group, which is the
//! same model with one common intercept, fitted to the same rows and bootstrap.
//!
//! Each column `v` (the regressors and the outcome) is centred at its
//! weighted group mean,
//!
//! ```text
//! v~_i = v_i - S_f(v) / S_f(1),      S_f(v) = sum_{j in f} w_j v_j,
//! ```
//!
//! and the coefficients solve the normal equations of the centred columns,
//! which give the coefficients of the model with group effects by the
//! Frisch-Waugh-Lovell theorem \[1\]:
//!
//! ```text
//! A b = c,      A_ab = sum_i (w_i x~_ia) x~_ib,      c_a = sum_i (w_i x~_ia) y~_i.
//! ```
//!
//! The products are rounded as written, `w x~_a` first, with `a` the earlier
//! regressor of the pair. A group of one row has every `v~` zero and
//! contributes nothing. The system is solved by
//! [`epistat_linalg::small::solve_dropping_aliased`], which leaves out a
//! regressor whose pivot, given the regressors kept before it, is at most
//! [`Within::tolerance`] times `max(A_aa, 1)`; its coefficient is `None`. The
//! first [`Within::always_keep`] regressors are not tested, and when one of
//! them fails the test every coefficient is `None`.
//!
//! ## Sums
//!
//! The group sums `S_f` and the point's `A` and `c` are fixed-point sums
//! ([`FixedPoint`]): each term is rounded to [`Within::sums`] decimals and the
//! terms are added exactly, so the point estimate does not depend on the order
//! of the rows. A column with large values needs few enough decimals that the
//! scaled total stays below `10^38`.
//!
//! ## Bootstrap
//!
//! Replicate `r` of the pairs cluster bootstrap \[2\]\[3\] draws `G` of the `G`
//! clusters with replacement, by [`epistat_inference::bootstrap::cluster_totals`]
//! with `replicate_seed(seed, r)`. The centring is not repeated: every
//! replicate reads the centred columns of the point fit, which under
//! [`Centre::Groups`] are those of the replicate too, since a family drawn
//! twice has the same mean in both copies. Each entry of `A` and `c` in the
//! replicate is
//!
//! ```text
//! A*_ab = sum_g k_g T_g(a, b),
//! ```
//!
//! with `k_g` the times cluster `g` is drawn and `T_g` the sum of the terms of
//! its rows, added in row order by Kahan's compensated sum
//! ([`epistat_stats::sum::kahan`]). The replicate solves the same system with
//! the same rule for aliased regressors. The point and a replicate that draws
//! every cluster once can therefore differ in the last bits, since their sums
//! are taken differently.
//!
//! # Determinism
//!
//! The point is independent of row order and threads. A replicate depends on
//! the row order within clusters through its Kahan sums, and on the seed and
//! its number; it does not depend on the number of threads.
//!
//! # Edge cases
//!
//! - No regressor, columns of different lengths, a value that is not finite,
//!   or a weight that is negative or not finite is [`Error::Input`].
//! - A group whose weights sum to zero is [`Error::Undefined`].
//! - No rows, or zero replicates, give coefficients without draws.
//!
//! # References
//!
//! 1. Lovell MC. A simple proof of the FWL theorem. J Econ Educ.
//!    2008;39(1):88-91. doi:10.3200/JECE.39.1.88-91
//! 2. Cameron AC, Gelbach JB, Miller DL. Bootstrap-based improvements for
//!    inference with clustered errors. Rev Econ Stat. 2008;90(3):414-27.
//!    doi:10.1162/rest.90.3.414
//! 3. Efron B, Tibshirani RJ. An introduction to the bootstrap. New York:
//!    Chapman & Hall; 1993.
//! 4. Frisell T, Öberg S, Kuja-Halkola R, Sjölander A. Sibling comparison
//!    designs: bias from non-shared confounders and measurement error.
//!    Epidemiology. 2012;23(5):713-20. doi:10.1097/EDE.0b013e31825fa230

use epistat_core::{Bootstrap, Extensible, check};
use epistat_inference::Clusters;
use epistat_inference::bootstrap::{Replicated, cluster_totals};
use epistat_linalg::small::solve_dropping_aliased;
use epistat_stats::sum::Kahan;
use epistat_stats::sum::decimal::FixedPoint;
use rayon::prelude::*;

use crate::Error;
use crate::error::{length, weights};

/// The share of a regressor's own sum of squares below which its pivot is
/// taken as zero, for [`Within::new`]. A conventional margin over the rounding
/// of sums of the size met in register data, not derived.
pub const ALIAS_TOLERANCE: f64 = 1e-9;

/// Which rows share an absorbed intercept.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Centre {
    /// Each cluster has its own intercept: the within-cluster estimator.
    Groups,
    /// All rows share one intercept: the pooled estimator on the same rows.
    Sample,
}

/// The controls of a fit by [`Within::fit`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Within {
    /// Which rows share an absorbed intercept.
    pub centre: Centre,
    /// The decimals of the fixed-point sums.
    pub sums: FixedPoint,
    /// A pivot at most this share of `max(A_aa, 1)` drops regressor `a`.
    pub tolerance: f64,
    /// The leading regressors kept without the test.
    pub always_keep: usize,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

/// The coefficients of a fit by [`Within::fit`], one per regressor in the
/// order given.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct WithinFit {
    /// Each coefficient at the point and in each replicate, `None` where the
    /// regressor was left out.
    pub coefficients: Vec<Replicated>,
}

impl Within {
    /// The controls for `centre`, with sums to `sums` decimals,
    /// [`ALIAS_TOLERANCE`] and the first regressor kept without the test.
    #[must_use]
    pub fn new(centre: Centre, sums: FixedPoint) -> Self {
        Self {
            centre,
            sums,
            tolerance: ALIAS_TOLERANCE,
            always_keep: 1,
            _extensible: Extensible::default(),
        }
    }

    /// Fit `y` on the `columns` with the absorbed intercepts of
    /// the `centre` field, weights `weight`, and the pairs cluster
    /// bootstrap over `clusters`. See the [module documentation](self).
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no columns, a column, weight or cluster list of
    /// another length than `y`, a value that is not finite, or a weight that
    /// is negative or not finite; [`Error::Undefined`] for a group of zero
    /// total weight; [`Error::Sum`] for a fixed-point total out of range.
    pub fn fit(
        &self,
        y: &[f64],
        columns: &[&[f64]],
        weight: &[f64],
        clusters: &Clusters,
        bootstrap: Bootstrap,
    ) -> Result<WithinFit, Error> {
        let n = y.len();
        let k = columns.len();
        if k == 0 {
            return Err(Error::Invalid("the model has no regressor"));
        }
        check::finite("outcome", y)?;
        for (index, column) in columns.iter().enumerate() {
            length("regressor", n, column.len())?;
            check::finite_column("regressor", index, column)?;
        }
        length("weight", n, weight.len())?;
        weights("weight", weight)?;
        length("clusters", n, clusters.len())?;

        let centred = self.centre(y, columns, weight, clusters)?;
        let terms = Terms::new(k);
        let (point_totals, per_cluster) = self.totals(&centred, weight, clusters, &terms)?;
        let point = self.solve(&terms, &point_totals)?;

        let views: Vec<&[f64]> = per_cluster.iter().map(Vec::as_slice).collect();
        let draws: Vec<Vec<Option<f64>>> = if n == 0 || bootstrap.replicates == 0 {
            Vec::new()
        } else {
            let flat = cluster_totals(&views, bootstrap)?;
            flat.par_chunks(terms.len())
                .map(|totals| self.solve(&terms, totals))
                .collect::<Result<_, _>>()?
        };
        let coefficients = (0..k)
            .map(|a| Replicated::new(point[a], draws.iter().map(|draw| draw[a]).collect()))
            .collect();
        Ok(WithinFit { coefficients })
    }

    /// The centred regressors and then the centred outcome, column by column.
    fn centre(
        &self,
        y: &[f64],
        columns: &[&[f64]],
        weight: &[f64],
        clusters: &Clusters,
    ) -> Result<Vec<Vec<f64>>, Error> {
        let (groups, group_of): (usize, Box<dyn Fn(usize) -> usize>) = match self.centre {
            Centre::Groups => (clusters.count(), Box::new(|i| clusters.of()[i] as usize)),
            Centre::Sample => (1, Box::new(|_| 0)),
        };
        let values: Vec<&[f64]> = columns.iter().copied().chain([y]).collect();
        let fixed = |error| Error::Sum(error);
        let mut weight_sums = vec![0_i128; groups];
        let mut value_sums = vec![vec![0_i128; groups]; values.len()];
        for (i, &w) in weight.iter().enumerate() {
            let group = group_of(i);
            self.sums.add(&mut weight_sums[group], w).map_err(fixed)?;
            for (sums, column) in value_sums.iter_mut().zip(&values) {
                self.sums
                    .add(&mut sums[group], w * column[i])
                    .map_err(fixed)?;
            }
        }
        let totals: Vec<f64> = weight_sums
            .iter()
            .map(|&total| self.sums.value(total))
            .collect::<Result<_, _>>()
            .map_err(fixed)?;
        if totals.iter().any(|&total| total <= 0.0) && !y.is_empty() {
            return Err(Error::Undefined("a group whose weights sum to zero"));
        }
        values
            .iter()
            .zip(&value_sums)
            .map(|(column, sums)| {
                let means: Vec<f64> = sums
                    .iter()
                    .zip(&totals)
                    .map(|(&sum, &total)| Ok(self.sums.value(sum)? / total))
                    .collect::<Result<_, epistat_stats::Error>>()
                    .map_err(fixed)?;
                Ok(column
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| v - means[group_of(i)])
                    .collect())
            })
            .collect()
    }

    /// The point's fixed-point totals of every term, and the Kahan sums of
    /// every term within each cluster, term by term.
    fn totals(
        &self,
        centred: &[Vec<f64>],
        weight: &[f64],
        clusters: &Clusters,
        terms: &Terms,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        let width = terms.len();
        let count = clusters.count();
        let mut fixed = vec![0_i128; width];
        let mut kahan = vec![vec![Kahan::new(); count]; width];
        let y = &centred[terms.k];
        for (i, &w) in weight.iter().enumerate() {
            let g = clusters.of()[i] as usize;
            for (t, (a, b)) in terms.pairs().enumerate() {
                let value = w * centred[a][i] * centred[b][i];
                self.sums.add(&mut fixed[t], value).map_err(Error::Sum)?;
                kahan[t][g].add(value);
            }
            for (a, column) in centred[..terms.k].iter().enumerate() {
                let t = terms.rhs(a);
                let value = w * column[i] * y[i];
                self.sums.add(&mut fixed[t], value).map_err(Error::Sum)?;
                kahan[t][g].add(value);
            }
        }
        let point = fixed
            .iter()
            .map(|&total| self.sums.value(total))
            .collect::<Result<_, _>>()
            .map_err(Error::Sum)?;
        let per_cluster = kahan
            .iter()
            .map(|sums| sums.iter().map(Kahan::value).collect())
            .collect();
        Ok((point, per_cluster))
    }

    /// The coefficients from the totals of every term, `None` where dropped.
    fn solve(&self, terms: &Terms, totals: &[f64]) -> Result<Vec<Option<f64>>, Error> {
        let k = terms.k;
        let mut matrix = vec![0.0; k * k];
        for (t, (a, b)) in terms.pairs().enumerate() {
            matrix[a * k + b] = totals[t];
            matrix[b * k + a] = totals[t];
        }
        let rhs: Vec<f64> = (0..k).map(|a| totals[terms.rhs(a)]).collect();
        let solved = solve_dropping_aliased(&matrix, k, &rhs, self.tolerance, self.always_keep)?;
        Ok(solved.unwrap_or_else(|| vec![None; k]))
    }
}

/// The layout of the summed terms: the pairs `(a, b)` with `a <= b` of the
/// normal matrix, row by row, then the right-hand side.
struct Terms {
    k: usize,
}

impl Terms {
    const fn new(k: usize) -> Self {
        Self { k }
    }

    const fn len(&self) -> usize {
        self.k * (self.k + 1) / 2 + self.k
    }

    fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.k).flat_map(move |a| (a..self.k).map(move |b| (a, b)))
    }

    const fn rhs(&self, a: usize) -> usize {
        self.k * (self.k + 1) / 2 + a
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::{Bootstrap, Seed};
    use epistat_inference::Clusters;
    use epistat_stats::sum::decimal::FixedPoint;

    use super::{Centre, Within};

    fn model(centre: Centre) -> Within {
        Within::new(centre, FixedPoint::new(6).unwrap())
    }

    #[test]
    fn a_family_effect_cancels_and_the_difference_is_within_families() {
        // Two families with very different baselines; within each, the
        // exposed sibling is 0.25 above the unexposed one.
        let y = [0.25, 0.0, 1.0, 0.75];
        let x = [1.0, 0.0, 1.0, 0.0];
        let clusters = Clusters::from_codes(&[0, 0, 1, 1]);
        let fit = model(Centre::Groups)
            .fit(&y, &[&x], &[1.0; 4], &clusters, Bootstrap::new(0, Seed(1)))
            .unwrap();
        assert_eq!(fit.coefficients[0].point(), Some(0.25));
    }

    #[test]
    fn the_weight_of_a_pair_is_the_product_over_the_sum() {
        // Family 0 differs by 1, family 1 by 0. With weights (1, 3) and
        // (1, 1), the families enter with 3/4 and 1/2.
        let y = [1.0, 0.0, 0.0, 0.0];
        let x = [1.0, 0.0, 1.0, 0.0];
        let w = [1.0, 3.0, 1.0, 1.0];
        let clusters = Clusters::from_codes(&[0, 0, 1, 1]);
        let fit = model(Centre::Groups)
            .fit(&y, &[&x], &w, &clusters, Bootstrap::new(0, Seed(1)))
            .unwrap();
        let expected = 0.75 / (0.75 + 0.5);
        assert!((fit.coefficients[0].point().unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn a_regressor_without_variation_within_families_is_left_out() {
        let y = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let x = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let constant_within = [2.0, 2.0, 5.0, 5.0, 7.0, 7.0];
        let clusters = Clusters::from_codes(&[0, 0, 1, 1, 2, 2]);
        let fit = model(Centre::Groups)
            .fit(
                &y,
                &[&x, &constant_within],
                &[1.0; 6],
                &clusters,
                Bootstrap::new(5, Seed(3)),
            )
            .unwrap();
        assert!(fit.coefficients[0].point().is_some());
        assert_eq!(fit.coefficients[1].point(), None);
        assert_eq!(fit.coefficients[1].draws().len(), 5);
        // Pooled, the same regressor varies and is kept.
        let pooled = model(Centre::Sample)
            .fit(
                &y,
                &[&x, &constant_within],
                &[1.0; 6],
                &clusters,
                Bootstrap::new(0, Seed(3)),
            )
            .unwrap();
        assert!(pooled.coefficients[1].point().is_some());
    }

    #[test]
    fn without_variation_in_the_first_regressor_nothing_is_estimated() {
        let y = [1.0, 0.0, 1.0, 0.0];
        let x = [1.0, 1.0, 0.0, 0.0];
        let z = [0.5, 1.5, 2.0, 1.0];
        let clusters = Clusters::from_codes(&[0, 0, 1, 1]);
        let fit = model(Centre::Groups)
            .fit(
                &y,
                &[&x, &z],
                &[1.0; 4],
                &clusters,
                Bootstrap::new(0, Seed(1)),
            )
            .unwrap();
        assert!(fit.coefficients.iter().all(|c| c.point().is_none()));
    }

    #[test]
    fn replicates_do_not_depend_on_threads_and_draw_whole_clusters() {
        let n: u32 = 60;
        let codes: Vec<u32> = (0..n).map(|i| i / 3).collect();
        let x: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 3 == 0))).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from((i * 7) % 5) / 4.0).collect();
        let w: Vec<f64> = (0..n).map(|i| 0.5 + f64::from(i % 4)).collect();
        let clusters = Clusters::from_codes(&codes);
        let run = || {
            model(Centre::Groups)
                .fit(&y, &[&x], &w, &clusters, Bootstrap::new(40, Seed(11)))
                .unwrap()
        };
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(run);
        assert_eq!(one, run());
        assert_eq!(one.coefficients[0].defined().count(), 40);
    }

    #[test]
    fn refused_input() {
        let clusters = Clusters::from_codes(&[0, 0]);
        let none: [&[f64]; 0] = [];
        let fits = model(Centre::Groups);
        let b = Bootstrap::new(0, Seed(1));
        assert!(
            fits.fit(&[1.0, 0.0], &none, &[1.0; 2], &clusters, b)
                .is_err()
        );
        assert!(
            fits.fit(&[1.0, f64::NAN], &[&[1.0, 0.0]], &[1.0; 2], &clusters, b)
                .is_err()
        );
        assert!(
            fits.fit(&[1.0, 0.0], &[&[1.0, 0.0]], &[1.0, -1.0], &clusters, b)
                .is_err()
        );
        assert!(
            fits.fit(&[1.0, 0.0], &[&[1.0, 0.0]], &[0.0, 0.0], &clusters, b)
                .is_err()
        );
    }
}
