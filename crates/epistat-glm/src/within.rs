//! The weighted linear model with one absorbed factor, fitted from sums that
//! do not depend on the order of the rows, with the pairs cluster bootstrap of
//! its coefficients.
//!
//! # Algorithm
//!
//! Row $i$ has an outcome $y_i$, regressors $x_{i1}, \dots, x_{ik}$, a weight
//! $w_i \ge 0$, a group $f(i)$ whose effect is absorbed, and a cluster $g(i)$
//! that the bootstrap draws. For a linear probability model of a binary $y$
//! with a fixed effect per family and the family as the cluster, this is the
//! within-family (sibling) estimator of a risk difference.
//!
//! With [`Centre::Groups`] the group is the cluster: each cluster has its own
//! intercept. With [`Centre::Sample`] every row is in one group, which is the
//! same model with one common intercept, fitted to the same rows and bootstrap.
//!
//! Each column $v$ (the regressors and the outcome) is centred at its
//! weighted group mean,
//!
//! $$
//! \tilde v_i = v_i - S_{f(i)}(v) / S_{f(i)}(1), \qquad S_f(v) = \sum_{j \in f} w_j v_j,
//! $$
//!
//! and the coefficients solve the normal equations of the centred columns,
//! which give the coefficients of the model with group effects by the
//! Frisch-Waugh-Lovell theorem \[1\]:
//!
//! $$
//! A b = c, \qquad A_{ab} = \sum_i (w_i \tilde x_{ia}) \tilde x_{ib}, \qquad
//! c_a = \sum_i (w_i \tilde x_{ia}) \tilde y_i.
//! $$
//!
//! The products are rounded as written, $w \tilde x_a$ first, with $a$ the earlier
//! regressor of the pair. A group of one row has every $\tilde v$ zero and
//! contributes nothing. The system is solved by
//! [`epistat_linalg::small::solve_dropping_aliased`], which leaves out a
//! regressor whose pivot, given the regressors kept before it, is at most
//! [`Within::tolerance`] times $\max(A_{aa}, 1)$; its coefficient is `None`. The
//! first [`Within::always_keep`] regressors are not tested, and when one of
//! them fails the test every coefficient is `None`.
//!
//! ## Sums
//!
//! The group sums $S_f$ and the point's $A$ and $c$ are fixed-point sums
//! ([`FixedPoint`]): each term is rounded to [`Within::decimals`] decimals and the
//! terms are added exactly, so the point estimate does not depend on the order
//! of the rows. A column with large values needs few enough decimals that the
//! scaled total stays below $10^{38}$.
//!
//! ## Bootstrap
//!
//! Replicate $r$ of the pairs cluster bootstrap \[2\]\[3\] draws $G$ of the $G$
//! clusters with replacement, by [`epistat_inference::bootstrap::cluster_totals`]
//! with `replicate_seed(seed, r)`. The centring is not repeated: every
//! replicate reads the centred columns of the point fit, which under
//! [`Centre::Groups`] are those of the replicate too, since a family drawn
//! twice has the same mean in both copies. Each entry of $A$ and $c$ in the
//! replicate is
//!
//! $$
//! A^\ast_{ab} = \sum_g k_g T_g(a, b),
//! $$
//!
//! with $k_g$ the times cluster $g$ is drawn and $T_g$ the correctly rounded
//! sum of the terms of its rows ([`epistat_stats::sum::exact_by_group`]). The
//! replicate solves the same system with the same rule for aliased
//! regressors. The point and a replicate that draws every cluster once can
//! differ in the last bits, since the point's terms are rounded to fixed
//! point first.
//!
//! The variance is the covariance of the draws $b^\ast_r$ over the $R^{\prime}$
//! replicates in which every coefficient defined at the point is defined and
//! finite,
//!
//! $$
//! \hat V_{ab} = \frac{1}{R^{\prime} - 1} \sum_r (b^\ast_{ra} - \bar b^\ast_a)(b^\ast_{rb} - \bar b^\ast_b),
//! $$
//!
//! and the intervals are Wald intervals from it, referred to the normal.
//!
//! # Determinism
//!
//! The point and every replicate are independent of row order and threads;
//! a replicate depends on the seed and its number.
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

use epistat_core::Missing;
use epistat_core::{
    Acceptances, Bootstrap, CodeOrder, Coefficients, Covariance, Diagnostics, EffectScale,
    Estimator, FitError, Fitted, Glance, InputError, Level, Table, Tidy, VarianceKind, Weights,
    check,
};
use epistat_inference::Clusters;
use epistat_inference::bootstrap::{Replicated, cluster_totals};
use epistat_linalg::design::{Coding, Intercept, Terms};
use epistat_linalg::small::solve_dropping_aliased;
use epistat_stats::sum::decimal::FixedPoint;
use epistat_stats::sum::exact_by_group;
use rayon::prelude::*;

use crate::Error;
use crate::bind::{self, Roles};
use crate::error::{length, weights};

/// The share of a regressor's own sum of squares below which its pivot is
/// taken as zero, for [`Within::new`]. A conventional margin over the rounding
/// of sums of the size met in register data, not derived.
pub const ALIAS_TOLERANCE: f64 = 1e-9;

/// Which rows share an absorbed intercept.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Centre {
    /// Each cluster has its own intercept: the within-cluster estimator.
    Groups,
    /// All rows share one intercept: the pooled estimator on the same rows.
    Sample,
}

epistat_core::spec! {
    /// The weighted linear model with one absorbed factor and the pairs
    /// cluster bootstrap of its coefficients: the outcome, weights and
    /// clusters by name, the covariates as terms, and the controls of the
    /// [module](self).
    #[derive(Clone, Debug, PartialEq)]
    pub struct Within {
        required {
            /// Which rows share an absorbed intercept.
            centre / get_centre: Centre, r _;
            /// The decimals of the fixed-point sums.
            decimals / get_decimals: u32, r _;
        }
        optional {
            /// The covariates, built into the design without a column of
            /// ones, which the centring absorbs.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// A pivot at most this share of $\max(A_{aa}, 1)$ drops
            /// regressor $a$.
            tolerance / get_tolerance: f64 = ALIAS_TOLERANCE, r _;
            /// The leading regressors kept without the test.
            always_keep / get_always_keep: usize = 1, r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the weights, 1 for every row without it.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, the groups of
            /// [`Centre::Groups`] and the units the bootstrap draws.
            cluster / get_cluster: String as into, r "cluster";
            /// The replicates and seed of the bootstrap, none without it.
            bootstrap / get_bootstrap: Bootstrap, r "R";
        }
    }
}

/// The data of a [`Within`] fit: the outcome, the regressors as columns,
/// the cluster of each row and optional weights, checked once when built.
#[derive(Clone, Copy, Debug)]
pub struct WithinData<'a> {
    y: &'a [f64],
    columns: &'a [&'a [f64]],
    weights: Option<&'a [f64]>,
    clusters: &'a Clusters,
}

/// The builder of [`WithinData`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct WithinDataBuilder<'a> {
    data: WithinData<'a>,
}

impl<'a> WithinData<'a> {
    /// The outcome `y` on the regressors `columns`, one value per row each,
    /// with the cluster of each row.
    pub const fn builder(
        y: &'a [f64],
        columns: &'a [&'a [f64]],
        clusters: &'a Clusters,
    ) -> WithinDataBuilder<'a> {
        WithinDataBuilder {
            data: Self {
                y,
                columns,
                weights: None,
                clusters,
            },
        }
    }

    /// The outcome.
    #[must_use]
    pub const fn y(&self) -> &'a [f64] {
        self.y
    }

    /// The regressors.
    #[must_use]
    pub const fn columns(&self) -> &'a [&'a [f64]] {
        self.columns
    }

    /// The weights, 1 for every row when `None`.
    #[must_use]
    pub const fn weights(&self) -> Option<&'a [f64]> {
        self.weights
    }

    /// The cluster of each row.
    #[must_use]
    pub const fn clusters(&self) -> &'a Clusters {
        self.clusters
    }
}

impl<'a> WithinDataBuilder<'a> {
    /// A weight for each row.
    pub const fn weights(mut self, weights: &'a [f64]) -> Self {
        self.data.weights = Some(weights);
        self
    }

    /// The view, checked.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no columns, a column, weight or cluster list of
    /// another length than `y`, a value that is not finite, or a weight that
    /// is negative or not finite.
    pub fn build(self) -> Result<WithinData<'a>, Error> {
        let data = self.data;
        let n = data.y.len();
        if data.columns.is_empty() {
            return Err(Error::Invalid("the model has no regressor"));
        }
        check::finite("outcome", data.y)?;
        for (index, column) in data.columns.iter().enumerate() {
            length("regressor", n, column.len())?;
            check::finite_column("regressor", index, column)?;
        }
        if let Some(weight) = data.weights {
            length("weight", n, weight.len())?;
            weights("weight", weight)?;
        }
        length("clusters", n, data.clusters.len())?;
        Ok(data)
    }
}

/// The coefficients of a fit by [`Within`], one per regressor in the order
/// of the design.
#[derive(Clone, Debug, PartialEq)]
pub struct WithinFit {
    coefficients: Vec<Replicated>,
    names: Option<Vec<String>>,
    coding: Option<Coding>,
    level: Level,
    diagnostics: Diagnostics,
}

impl WithinFit {
    /// Each coefficient at the point and in each replicate, `None` where
    /// the regressor was left out.
    #[must_use]
    pub fn estimates(&self) -> &[Replicated] {
        &self.coefficients
    }
}

impl Within {
    /// Fits the model to `data`: the outcome, weights and clusters read from
    /// the columns the specification names and the design built from its
    /// terms without a column of ones, with the bootstrap of the
    /// specification.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for an outcome or cluster role that is not set, a
    /// column that is missing, of the wrong kind or null, and decimals out of
    /// range; [`Error::Design`] when the design cannot be built; and the
    /// errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<WithinFit, FitError<WithinFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    fn fit_counted(&self, data: &Table<'_>, counts: Option<&[u32]>) -> Result<WithinFit, Error> {
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            offset: None,
            exposure: None,
            cluster: Some(
                self.cluster
                    .as_deref()
                    .ok_or(InputError::RoleNotSet { role: "cluster" })?,
            ),
            cluster_order: self.cluster_order,
            terms: &self.terms,
            intercept: Intercept::Absorbed,
        };
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let (data, counts) = (kept.table(data), kept.counts(counts));
        let bound = bind::bind(&roles, data, counts)?;
        let x = bound.design.x();
        let columns: Vec<&[f64]> = (0..x.ncols())
            .map(|j| {
                x.col(j)
                    .try_as_col_major()
                    .map_or(&[][..], |column| column.as_slice())
            })
            .collect();
        let clusters = bound
            .clusters
            .as_ref()
            .ok_or(InputError::RoleNotSet { role: "cluster" })?;
        let mut view = WithinData::builder(bound.outcome.values(), &columns, clusters);
        if let Some(w) = bound.weights() {
            view = view.weights(w);
        }
        let mut fit = self.fit_data(&view.build()?)?;
        fit.names = Some(bound.design.names().to_vec());
        fit.coding = Some(bound.design.coding().clone());
        kept.record(&mut fit.diagnostics);
        Ok(fit)
    }

    /// Fits the outcome of `data` on its columns with the absorbed
    /// intercepts of the specification's centre, its weights, and the pairs
    /// cluster bootstrap of the specification over its clusters: the engine
    /// of [`fit`](Self::fit). The specification's roles and terms are not
    /// read. See the [module documentation](self).
    ///
    /// # Errors
    ///
    /// [`Error::Undefined`] for a group of zero total weight;
    /// [`Error::Sum`] for decimals out of range or a fixed-point total out
    /// of range.
    pub fn fit_data(&self, data: &WithinData<'_>) -> Result<WithinFit, Error> {
        let (y, columns, clusters) = (data.y, data.columns, data.clusters);
        let ones;
        let weight = match data.weights {
            Some(w) => w,
            None => {
                ones = vec![1.0; y.len()];
                &ones
            }
        };
        let bootstrap = self
            .bootstrap
            .unwrap_or(Bootstrap::new(0, epistat_core::Seed(0)));
        let n = y.len();
        let k = columns.len();
        let sums = FixedPoint::new(self.decimals).map_err(Error::Sum)?;
        let centred = self.centre_columns(sums, y, columns, weight, clusters)?;
        let terms = Layout::new(k);
        let (point_totals, per_cluster) = Self::totals(sums, &centred, weight, clusters, &terms)?;
        let point = self.solve(&terms, &point_totals)?;

        let views: Vec<&[f64]> = per_cluster.iter().map(Vec::as_slice).collect();
        let draws: Vec<Vec<Option<f64>>> = if n == 0 || bootstrap.replicates == 0 {
            Vec::new()
        } else {
            let flat = cluster_totals(&views, bootstrap)?;
            flat.as_slice()
                .par_chunks(terms.len())
                .map(|totals| self.solve(&terms, totals))
                .collect::<Result<_, _>>()?
        };
        let coefficients = (0..k)
            .map(|a| Replicated::new(point[a], draws.iter().map(|draw| draw[a]).collect()))
            .collect();
        Ok(WithinFit {
            coefficients,
            names: None,
            coding: None,
            level: self.level,
            diagnostics: Diagnostics::new(Acceptances::none()),
        })
    }

    /// The centred regressors and then the centred outcome, column by column.
    fn centre_columns(
        &self,
        fixed_point: FixedPoint,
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
            fixed_point.add(&mut weight_sums[group], w).map_err(fixed)?;
            for (sums, column) in value_sums.iter_mut().zip(&values) {
                fixed_point
                    .add(&mut sums[group], w * column[i])
                    .map_err(fixed)?;
            }
        }
        let totals: Vec<f64> = weight_sums
            .iter()
            .map(|&total| fixed_point.value(total))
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
                    .map(|(&sum, &total)| Ok(fixed_point.value(sum)? / total))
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

    /// The point's fixed-point totals of every term, and the correctly
    /// rounded sums of every term within each cluster, term by term.
    fn totals(
        fixed_point: FixedPoint,
        centred: &[Vec<f64>],
        weight: &[f64],
        clusters: &Clusters,
        terms: &Layout,
    ) -> Result<(Vec<f64>, Vec<Vec<f64>>), Error> {
        let width = terms.len();
        let y = &centred[terms.k];
        let row_terms = |i: usize, out: &mut [f64]| {
            let w = weight[i];
            for (t, (a, b)) in terms.pairs().enumerate() {
                out[t] = w * centred[a][i] * centred[b][i];
            }
            for (a, column) in centred[..terms.k].iter().enumerate() {
                out[terms.rhs(a)] = w * column[i] * y[i];
            }
        };
        let mut fixed = vec![0_i128; width];
        let mut row = vec![0.0; width];
        for i in 0..weight.len() {
            row_terms(i, &mut row);
            for (total, &value) in fixed.iter_mut().zip(&row) {
                fixed_point.add(total, value).map_err(Error::Sum)?;
            }
        }
        let point = fixed
            .iter()
            .map(|&total| fixed_point.value(total))
            .collect::<Result<_, _>>()
            .map_err(Error::Sum)?;
        let per_cluster = exact_by_group(clusters.of(), clusters.count(), width, row_terms)
            .map_err(Error::Sum)?;
        Ok((point, per_cluster))
    }

    /// The coefficients from the totals of every term, `None` where dropped.
    fn solve(&self, terms: &Layout, totals: &[f64]) -> Result<Vec<Option<f64>>, Error> {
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

impl Estimator for Within {
    type Fit = WithinFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<WithinFit, FitError<WithinFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts as weights, multiplying the weights
    /// when the specification has them.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<WithinFit, FitError<WithinFit, Error>> {
        Ok(self.fit_counted(data, Some(counts))?)
    }
}

impl WithinFit {
    /// The covariance of the draws over the replicates in which every
    /// coefficient that is defined at the point is defined and finite,
    ///
    /// $$
    /// \hat V_{ab} = \frac{1}{R^{\prime} - 1} \sum_r (b^\ast_{ra} - \bar b^\ast_a)(b^\ast_{rb} - \bar b^\ast_b),
    /// $$
    ///
    /// each sum added in replicate order. `None` for an aliased coefficient,
    /// and everywhere with fewer than two such replicates.
    fn replicate_covariance(&self) -> Result<Covariance, Error> {
        let k = self.coefficients.len();
        let kept: Vec<usize> = (0..k)
            .filter(|&a| self.coefficients[a].point().is_some())
            .collect();
        let n_draws = self.coefficients.first().map_or(0, |c| c.draws().len());
        let usable: Vec<usize> = (0..n_draws)
            .filter(|&r| {
                kept.iter().all(|&a| {
                    self.coefficients[a]
                        .draws()
                        .get(r)
                        .copied()
                        .flatten()
                        .is_some_and(f64::is_finite)
                })
            })
            .collect();
        let mut values = vec![None; k * k];
        if usable.len() >= 2 {
            let draw = |a: usize, r: usize| self.coefficients[a].draws()[r].unwrap_or(f64::NAN);
            let count = usable.len() as f64;
            let means: Vec<f64> = (0..k)
                .map(|a| {
                    if kept.contains(&a) {
                        usable.iter().map(|&r| draw(a, r)).sum::<f64>() / count
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            for &a in &kept {
                for &b in &kept {
                    let sum: f64 = usable
                        .iter()
                        .map(|&r| (draw(a, r) - means[a]) * (draw(b, r) - means[b]))
                        .sum();
                    values[a * k + b] = Some(sum / (count - 1.0));
                }
            }
        }
        Ok(Covariance::new(k, values)?)
    }
}

/// The point estimates with Wald intervals from the covariance of the
/// bootstrap draws, referred to the normal.
impl Tidy for WithinFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        if variance != VarianceKind::Replicate {
            return Err(Error::Unsupported {
                what: "a covariance of a within fit other than that of its bootstrap",
            });
        }
        let k = self.coefficients.len();
        let estimates: Vec<Option<f64>> = self.coefficients.iter().map(Replicated::point).collect();
        let names = self
            .names
            .clone()
            .unwrap_or_else(|| Coefficients::positional_names(k));
        let table = epistat_stats::coefficients(
            names,
            &estimates,
            self.replicate_covariance()?,
            level,
            variance,
            EffectScale::Identity,
            None,
        )
        .map_err(Error::Table)?;
        match &self.coding {
            Some(coding) => Ok(table.with_groups(coding.groups())?),
            None => Ok(table),
        }
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Replicate
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for WithinFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(0, 0)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for WithinFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "Within-cluster linear model", f)
    }
}

/// The layout of the summed terms: the pairs `(a, b)` with `a <= b` of the
/// normal matrix, row by row, then the right-hand side.
struct Layout {
    k: usize,
}

impl Layout {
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

    use super::{Centre, Within, WithinData, WithinFit};
    use crate::Error;

    /// The model with six decimals and the fit of the parts given.
    struct Model(Within);

    fn model(centre: Centre) -> Model {
        Model(Within::new(centre, 6))
    }

    impl Model {
        fn fit(
            &self,
            y: &[f64],
            columns: &[&[f64]],
            weights: &[f64],
            clusters: &Clusters,
            bootstrap: Bootstrap,
        ) -> Result<WithinFit, Error> {
            let data = WithinData::builder(y, columns, clusters)
                .weights(weights)
                .build()?;
            self.0.clone().bootstrap(bootstrap).fit_data(&data)
        }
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
        assert_eq!(fit.estimates()[0].point(), Some(0.25));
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
        assert!((fit.estimates()[0].point().unwrap() - expected).abs() < 1e-12);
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
        assert!(fit.estimates()[0].point().is_some());
        assert_eq!(fit.estimates()[1].point(), None);
        assert_eq!(fit.estimates()[1].draws().len(), 5);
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
        assert!(pooled.estimates()[1].point().is_some());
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
        assert!(fit.estimates().iter().all(|c| c.point().is_none()));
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
        assert_eq!(one.estimates()[0].defined().count(), 40);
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
