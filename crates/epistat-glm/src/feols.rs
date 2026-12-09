//! Linear models with absorbed fixed effects and their covariances, as
//! `fixest::feols` fits them.
//!
//! # Method
//!
//! The estimand is the coefficient vector $\beta$ of the linear model
//! $y_i = x_i^\top \beta + \sum_q \alpha_{q, g_q(i)} + \varepsilon_i$, with the
//! fixed effects $\alpha$ of the absorbed factors as nuisance parameters.
//! [`Feols::fit`] demeans the outcome and the covariates by
//! [`FixedEffects::demean`] and solves the weighted normal equations of the
//! demeaned columns $\tilde X$ and $\tilde y$ (the Frisch-Waugh-Lovell
//! theorem \[1\]):
//!
//! $$
//! \hat\beta = (\tilde X^\top W \tilde X)^{-1} \tilde X^\top W \tilde y, \qquad
//! e = \tilde y - \tilde X \hat\beta
//! $$
//!
//! [`Feols::fit_owned`] takes the design by value and demeans its columns in
//! their own storage, so the demeaned design is the only copy of it; the
//! results are those of `fit` to the bit.
//!
//! The fit owns its results. The methods that need the fixed effects again,
//! the covariances, the influence and the fixed-effect values, take the
//! [`FixedEffects`] the fit was made with as an argument, and refuse one with
//! other rows or levels.
//!
//! A covariate is aliased when its demeaned column, after the columns before
//! it are projected out, keeps less than `1e-7` of the weighted norm of the
//! covariate centred at its mean, which is the rule of `Glm::fit` applied to
//! the norms before demeaning; its coefficient is `None`, as `fixest` drops
//! it. The Gram-Schmidt pass is skipped when every Cholesky pivot of
//! $\tilde X^\top W \tilde X$ exceeds `1e-10` of the squared centred norm, a
//! margin over the rule's `1e-14` that rounding cannot cross, so the decision
//! is the same. The fixed effects of the fit are those of $y - X \hat\beta$,
//! which by linearity are those of $y$ minus $\hat\beta$ times those of each
//! covariate.
//!
//! # Covariances
//!
//! With $B = (\tilde X^\top W \tilde X)^{-1}$, the scores
//! $s_i = w_i e_i \tilde x_i$, $n$ rows and $K$ parameters, the covariances
//! of [`FeolsVcov`] are those of `fixest::vcov` 0.14.2 \[2, 3\]:
//!
//! $$
//! \begin{aligned}
//! V_{\text{iid}} &= \frac{\sum_i w_i e_i^2}{n - K} B \cr
//! V_{\text{hetero}} &= \frac{n}{n - K} B \Big(\sum_i s_i s_i^\top\Big) B \cr
//! V_{\text{cluster}} &= a \frac{n - 1}{n - K} \sum_c (-1)^{\lvert c \rvert + 1} b_c
//!   B \Big(\sum_g s_g s_g^\top\Big) B
//! \end{aligned}
//! $$
//!
//! For clusters, $c$ runs over the non-empty sets of the cluster variables,
//! clustered by the intersection of their values (one way: the variable
//! itself; two ways: the two and their intersection, subtracted), and $s_g$
//! sums the scores of a cluster. With [`GDf::Min`] $a = G/(G - 1)$ for the
//! smallest number of clusters $G$ of a single variable and $b_c = 1$; with
//! [`GDf::Conventional`] $a = 1$ and $b_c = G_c/(G_c - 1)$. Without
//! [`Ssc::k_adj`] the factors in $n$ and $K$ are 1, except that the iid
//! covariance divides by $n - 1$; without [`Ssc::g_adj`] $a = b_c = 1$.
//!
//! $K$ counts the covariates that are not aliased and the fixed effects. With
//! $G_q$ levels of factor $q$ and $Q$ factors, `fixest` counts
//! $\sum_q G_q - (Q - 1)$ fixed effects, and [`KFixef`] and [`Ssc::k_exact`]
//! change that as in `fixest`'s `ssc_compute_K`:
//!
//! - [`KFixef::None`]: no fixed effects.
//! - [`KFixef::Full`], and [`KFixef::Nonnested`] without clusters: all of
//!   them, or with `k_exact` the levels minus the references of
//!   [`FixedEffectValues::references`].
//! - [`KFixef::Nonnested`] with clusters: a factor is nested when each of its
//!   levels lies in one cluster of some cluster variable. When all are,
//!   $K$ is the covariates plus 1. Otherwise each nested factor counts
//!   nothing ($G_q - 1$ fewer); with `k_exact`, `fixest` subtracts the
//!   references from the full count instead, with the references of the
//!   nested factors set to their levels when more than one is nested. $K$ is
//!   at least the covariates plus 1.
//!
//! `fixest` makes a covariance that is not positive definite positive
//! definite by raising its eigenvalues to `1e-16`; this module reports the
//! covariance as computed, with its smallest eigenvalue, and
//! [`FeolsCovariance::positive_definite`] gives `fixest`'s repair.
//!
//! # Influence
//!
//! [`FeolsFit::influence`] is $B s_i$ for each row, the first-order
//! contribution of the row to $\hat\beta - \beta_0$. Its sums within clusters
//! give the unadjusted clustered covariance $B (\sum_g s_g s_g^\top) B$.
//!
//! [`FeolsFit::coefficient_influence`] gives the same values on the per-unit
//! scale of `epistat_inference::influence`, $n B s_i$ over the $n$ rows that
//! enter, as an `Influence` keyed by input row, the scale of
//! `GlmFit::coefficient_influence` for a generalised linear model. Its rule is
//! `ClusterRule::SmallSample`, so its variance with one cluster variable is
//! the cluster covariance with `Ssc { k_adj: false, ..Ssc::new() }`,
//! $G/(G - 1) \cdot B (\sum_g s_g s_g^\top) B$, and under `ClusterRule::NoSmallSample` without
//! clusters it is the hetero covariance with [`Ssc::k_adj`] false.
//!
//! # References
//!
//! 1. Lovell MC. A simple proof of the FWL theorem. J Econ Educ.
//!    2008;39(1):88-91. doi:10.3200/JECE.39.1.88-91
//! 2. Bergé L. The R package `fixest` 0.14.2: `feols`, `vcov.fixest`,
//!    `ssc` and `ssc_compute_K`.
//! 3. Cameron AC, Gelbach JB, Miller DL. Robust inference with multiway
//!    clustering. J Bus Econ Stat. 2011;29(2):238-49.
//!    doi:10.1198/jbes.2010.07136

use epistat_core::Missing;
use epistat_core::covariance::Vcov;
use epistat_core::role::Role;
use epistat_core::{
    CodeOrder, Coefficients, Covariance, EffectScale, Estimator, FitError, InputError, Level,
    Table, Tidy, VarianceKind, WeightKind, Weights,
};
use epistat_inference::sandwich::{meat, sandwich_with_inverse};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::design::{Coding, Intercept, Terms};
use epistat_linalg::{Attempt, Factor, Mat, MatRef, ROW_BLOCK, matvec_into, row_scaled_gram, xtv};
use rayon::prelude::*;

use epistat_stats::sum::lanes;

use crate::Error;
use crate::absorb::{Absorb, Demeaned, FixedEffectValues, FixedEffects, Singletons, blocked_total};
use crate::bind::{self, Roles};
use crate::error::length;
use crate::fit::covariance;

/// The share of a covariate's centred norm below which it is aliased.
const ALIAS_TOLERANCE: f64 = 1e-7;

epistat_core::spec! {
    /// A linear model with absorbed fixed effects, as `fixest::feols`: the
    /// outcome, weights and clusters by name, the covariates as terms, and
    /// the factors whose effects are absorbed.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Feols {
        optional {
            /// The covariates, built into the design without a column of
            /// ones, which the fixed effects absorb.
            terms / get_terms: Terms as into = Terms::new(), r "fml";
            /// The columns of the factors whose effects are absorbed, the
            /// part of `fml` after `|`.
            fixed_effects / get_fixed_effects: Vec<String> as list = Vec::new(), r "fml";
            /// Whether the rows of levels with one row are removed.
            singletons / get_singletons: Singletons = Singletons::Remove, r "fixef.rm";
            /// The controls of the demeaning.
            absorb / get_absorb: Absorb = Absorb::new(), r "fixef.tol";
            /// The small-sample correction of the robust covariance.
            ssc / get_ssc: Ssc = Ssc::new(), r "ssc";
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the factor and cluster roles number their
            /// labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "fml";
            /// The column of the prior or frequency weights.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of the default covariance.
            cluster / get_cluster: String as into, r "cluster";
            /// The covariance the fit's table reports: unset, it is
            /// [`Vcov::Cluster`] with a cluster role and
            /// [`Vcov::ModelBased`] otherwise; [`Vcov::Robust`] is
            /// `fixest`'s `vcov = "hetero"`.
            vcov / get_vcov: Vcov, r "vcov";
        }
    }
}

impl Default for Feols {
    fn default() -> Self {
        Self::new()
    }
}

/// The data of a [`Feols`] fit: a design and an outcome with one row per
/// input row of the fixed effects, and optional cluster codes for the
/// covariance.
#[derive(Clone, Copy, Debug)]
pub struct FeolsData<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    fe: &'a FixedEffects,
    cluster: Option<&'a [u32]>,
}

/// The builder of [`FeolsData`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct FeolsDataBuilder<'a> {
    data: FeolsData<'a>,
}

impl<'a> FeolsData<'a> {
    /// The outcome `y` on the columns of `x` with the fixed effects `fe`.
    pub const fn builder(
        x: MatRef<'a, f64>,
        y: &'a [f64],
        fe: &'a FixedEffects,
    ) -> FeolsDataBuilder<'a> {
        FeolsDataBuilder {
            data: Self {
                x,
                y,
                fe,
                cluster: None,
            },
        }
    }

    /// The design.
    #[must_use]
    pub const fn x(&self) -> MatRef<'a, f64> {
        self.x
    }

    /// The outcome.
    #[must_use]
    pub const fn y(&self) -> &'a [f64] {
        self.y
    }

    /// The fixed effects.
    #[must_use]
    pub const fn fixed_effects(&self) -> &'a FixedEffects {
        self.fe
    }

    /// The cluster of each input row, if given.
    #[must_use]
    pub const fn cluster(&self) -> Option<&'a [u32]> {
        self.cluster
    }
}

impl<'a> FeolsDataBuilder<'a> {
    /// The cluster of each input row, which the clustered covariance sums
    /// the scores within.
    pub const fn cluster(mut self, cluster: &'a [u32]) -> Self {
        self.data.cluster = Some(cluster);
        self
    }

    /// The view, checked.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a design, outcome or cluster list of another
    /// length than the input rows of the fixed effects.
    pub fn build(self) -> Result<FeolsData<'a>, Error> {
        let data = self.data;
        let n_input = data.fe.n_input();
        length("x", n_input, data.x.nrows())?;
        length("y", n_input, data.y.len())?;
        if let Some(cluster) = data.cluster {
            length("cluster", n_input, cluster.len())?;
        }
        Ok(data)
    }
}

/// A linear fit with absorbed fixed effects.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct FeolsFit {
    coefficients: Vec<Option<f64>>,
    dropped_columns: Vec<usize>,
    rank: usize,
    residuals: Vec<f64>,
    rss: f64,
    sigma2: Option<f64>,
    r2_within: Option<f64>,
    iterations: Vec<usize>,
    n_parameters: usize,
    shape: (usize, usize, Vec<usize>),
    rows: Vec<usize>,
    columns: Vec<usize>,
    design: Mat<f64>,
    bread: Mat<f64>,
    alpha: Vec<Vec<f64>>,
    pub(crate) diagnostics: epistat_core::Diagnostics,
    names: Option<Vec<String>>,
    coding: Option<Coding>,
    fixed: Option<FixedEffects>,
    robust: Option<(Covariance, Option<f64>)>,
    level: Level,
}

impl FeolsFit {
    /// The coefficients, `None` for an aliased covariate.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The aliased covariates.
    #[must_use]
    pub fn dropped_columns(&self) -> &[usize] {
        &self.dropped_columns
    }

    /// The covariates that are not aliased.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// The residuals, one per row that enters ([`FixedEffects::rows`]);
    /// [`FeolsFit::residuals_by_row`] places them at the input rows.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// $\sum_i w_i e_i^2$.
    #[must_use]
    pub const fn rss(&self) -> f64 {
        self.rss
    }

    /// $\mathrm{RSS} / (n - K)$ with $K$ the parameters of [`FeolsFit::n_parameters`],
    /// `None` without residual degrees of freedom.
    #[must_use]
    pub const fn sigma2(&self) -> Option<f64> {
        self.sigma2
    }

    /// $1 - \mathrm{RSS} / \sum_i w_i \tilde y_i^2$, `None` when the outcome does not vary within
    /// the fixed effects.
    #[must_use]
    pub const fn r2_within(&self) -> Option<f64> {
        self.r2_within
    }

    /// The iterations of the demeaning of each covariate and of the outcome,
    /// last.
    #[must_use]
    pub fn iterations(&self) -> &[usize] {
        &self.iterations
    }
}

/// The covariance to compute.
#[derive(Clone, Copy, Debug)]
pub enum FeolsVcov<'c> {
    /// Homoskedastic.
    Iid,
    /// Heteroskedasticity-robust (HC1).
    Hetero,
    /// Clustered by one or more variables, each with one code per input row.
    Cluster(&'c [&'c [u32]]),
}

/// How the fixed effects enter `K`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum KFixef {
    /// Not at all.
    None,
    /// All of them.
    Full,
    /// Those not nested in a cluster variable.
    Nonnested,
}

/// The number of clusters in the factor `G/(G - 1)` with several cluster
/// variables.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum GDf {
    /// The smallest number of clusters, for the whole covariance.
    Min,
    /// Each term's own.
    Conventional,
}

/// The small-sample correction, as `fixest::ssc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Ssc {
    /// The factor `(n - 1)/(n - K)`.
    pub k_adj: bool,
    /// How the fixed effects enter `K`.
    pub k_fixef: KFixef,
    /// Whether redundant fixed effects are found from the references.
    pub k_exact: bool,
    /// The factor `G/(G - 1)`.
    pub g_adj: bool,
    /// Which `G`.
    pub g_df: GDf,
}

impl Ssc {
    /// The default of `fixest::ssc()`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            k_adj: true,
            k_fixef: KFixef::Nonnested,
            k_exact: false,
            g_adj: true,
            g_df: GDf::Min,
        }
    }
}

impl Default for Ssc {
    fn default() -> Self {
        Self::new()
    }
}

/// A covariance of the coefficients, with the quantities of its correction.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct FeolsCovariance {
    /// `p x p`, `None` for aliased covariates and everywhere when a factor of
    /// the correction does not exist.
    pub matrix: Covariance,
    /// The `K` of the correction.
    pub df_k: usize,
    /// The smallest number of clusters of a single cluster variable.
    pub min_clusters: Option<usize>,
    /// The smallest eigenvalue of the matrix over the covariates that are not
    /// aliased.
    pub min_eigenvalue: Option<f64>,
}

impl FeolsCovariance {
    /// The matrix with eigenvalues below `1e-16` raised to `1e-16`, as
    /// `fixest` repairs a covariance that is not positive definite; the
    /// matrix itself when it is.
    #[must_use]
    pub fn positive_definite(&self) -> Covariance {
        let p = self.matrix.dim();
        let kept: Vec<usize> = (0..p)
            .filter(|&j| self.matrix.get(j, j).is_some())
            .collect();
        let k = kept.len();
        if k == 0 || self.min_eigenvalue.is_none_or(|m| m > 0.0) {
            return self.matrix.clone();
        }
        let a: Vec<f64> = (0..k * k)
            .map(|ab| self.matrix.get(kept[ab / k], kept[ab % k]).unwrap_or(0.0))
            .collect();
        let (values, vectors) = epistat_linalg::eigen::symmetric_eigen_jacobi(&a, k);
        let mut out = self.matrix.as_slice().to_vec();
        for a in 0..k {
            for b in 0..k {
                let mut total = 0.0;
                for (m, &v) in values.iter().enumerate() {
                    total += vectors[a * k + m] * v.max(1e-16) * vectors[b * k + m];
                }
                out[kept[a] * p + kept[b]] = Some(total);
            }
        }
        covariance(p, out).unwrap_or_else(|_| self.matrix.clone())
    }
}

/// The Cholesky pivots of the Gram matrix of `sqrt(W) X~` over the squared
/// reference norms, below which the columns are screened by Gram-Schmidt.
const SCREEN: f64 = 1e-10;

/// Whether every column is clearly not aliased: each Cholesky pivot of the
/// Gram matrix, in column order, exceeds [`SCREEN`] times the squared
/// reference norm. In exact arithmetic the pivot is the squared norm left
/// after projecting out the columns before, so the Gram-Schmidt rule then
/// keeps every column: the squared threshold of that rule is `1e-14`, and the
/// rounding of the Gram matrix, summed over blocks, and of its factor is
/// below `1e-12` of the squared norms for any number of rows that fits in
/// memory.
fn clearly_independent(gram: &Mat<f64>, reference: &[f64]) -> bool {
    let p = gram.nrows();
    let mut l = vec![0.0; p * p];
    for j in 0..p {
        let mut d = gram[(j, j)];
        for k in 0..j {
            d -= l[j * p + k] * l[j * p + k];
        }
        if d.is_nan() || d <= SCREEN * reference[j] * reference[j] {
            return false;
        }
        let root = d.sqrt();
        l[j * p + j] = root;
        for i in j + 1..p {
            let mut v = gram[(i, j)];
            for k in 0..j {
                v -= l[i * p + k] * l[j * p + k];
            }
            l[i * p + j] = v / root;
        }
    }
    true
}

/// The columns of `sqrt(W) X~` that are not aliased: Gram-Schmidt with a
/// second pass in column order, aliased where the norm left is below
/// [`ALIAS_TOLERANCE`] times `reference[j]`. Sums run over blocks of rows
/// added in block order.
fn independent_columns(x: MatRef<'_, f64>, w: Option<&[f64]>, reference: &[f64]) -> Vec<bool> {
    let n = x.nrows();
    let dot = |a: &[f64], b: &[f64]| blocked_total(n, |i| a[i] * b[i]);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    (0..x.ncols())
        .map(|j| {
            let mut u: Vec<f64> = (0..n)
                .into_par_iter()
                .map(|i| w.map_or(1.0, |w| w[i].sqrt()) * x[(i, j)])
                .collect();
            for _ in 0..2 {
                for q in &basis {
                    let d = dot(q, &u);
                    u.par_iter_mut()
                        .zip(q.par_iter())
                        .for_each(|(v, a)| *v -= d * a);
                }
            }
            let left = dot(&u, &u).sqrt();
            if reference[j] == 0.0 || left < ALIAS_TOLERANCE * reference[j] {
                return false;
            }
            u.par_iter_mut().for_each(|v| *v /= left);
            basis.push(u);
            true
        })
        .collect()
}

impl Feols {
    /// Fits the model to `data`: the outcome, weights and clusters read from
    /// the columns the specification names, the design built from its terms
    /// without a column of ones, and the factors of its fixed effects coded
    /// from their columns. The fit keeps the fixed effects, so that
    /// [`FeolsFit::vcov`] and [`FeolsFit::fixed_effects`] can be given
    /// [`FeolsFit::absorbed`]. A cluster role makes the clustered covariance
    /// with the specification's [`ssc`](Self::ssc) the default of the fit's
    /// table, referred to $t$ on $G - 1$ degrees of freedom, as `fixest`
    /// does.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for an outcome role or fixed effects that are not
    /// set, a column that is missing, of the wrong kind or null, and
    /// sampling weights; [`Error::Design`] when the design cannot be built,
    /// such as for a constant covariate; and the errors of
    /// [`FixedEffects::new`], [`fit_owned`](Self::fit_owned) and
    /// [`FeolsFit::vcov`].
    pub fn fit(&self, data: &Table<'_>) -> Result<FeolsFit, FitError<FeolsFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    fn fit_counted(&self, data: &Table<'_>, counts: Option<&[u32]>) -> Result<FeolsFit, Error> {
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            offset: None,
            exposure: None,
            cluster: None,
            cluster_order: self.code_order,
            terms: &self.terms,
            intercept: Intercept::Absorbed,
        };
        if self.fixed_effects.is_empty() {
            return Err(InputError::RoleNotSet {
                role: "fixed effects",
            }
            .into());
        }
        let mut columns = roles.columns();
        columns.extend(self.fixed_effects.iter().map(String::as_str));
        columns.extend(self.cluster.as_deref());
        let kept = bind::Kept::rows(data, &columns, self.missing, counts)?;
        let (data, counts) = (kept.table(data), kept.counts(counts));
        let bound = bind::bind(&roles, data, counts)?;
        if bound.weight_kind == WeightKind::Sampling {
            return Err(Error::Unsupported {
                what: "sampling weights in a fixed-effects regression",
            });
        }
        let factors: Vec<_> = self
            .fixed_effects
            .iter()
            .map(|name| Role::new("fixed effect", name).code(data, self.code_order))
            .collect::<Result<_, _>>()?;
        let codes: Vec<&[u32]> = factors.iter().map(|f| f.codes().values()).collect();
        let fe = FixedEffects::new(&codes, bound.weights(), self.singletons)?;
        let names = bound.design.names().to_vec();
        let cluster = self
            .cluster
            .as_deref()
            .map(|name| Role::new("cluster", name).code(data, self.code_order))
            .transpose()?;
        let (x, coding) = bound.design.into_parts();
        let mut fit = self.solve_owned(x, bound.outcome.values(), &fe)?;
        fit.robust = self.robust(&fit, &fe, cluster.as_ref().map(|c| c.codes().values()))?;
        fit.names = Some(names);
        fit.coding = Some(coding);
        fit.fixed = Some(fe);
        fit.level = self.level;
        kept.record(&mut fit.diagnostics);
        Ok(fit)
    }
}

impl Estimator for Feols {
    type Fit = FeolsFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<FeolsFit, FitError<FeolsFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<FeolsFit, FitError<FeolsFit, Error>> {
        Ok(self.fit_counted(data, Some(counts))?)
    }
}

impl Feols {
    /// Fits the outcome of `data` on the columns of its design with its
    /// fixed effects, the engine of [`fit`](Self::fit), with the covariance
    /// of [`vcov`](Self::vcov) over the clusters of `data`. The design and
    /// outcome have one row per input row of the fixed effects; only the
    /// rows that enter are read. The specification's roles, terms and fixed
    /// effects are not read.
    ///
    /// # Errors
    ///
    /// The errors of [`FixedEffects::demean`]; [`Error::Solve`] when the
    /// normal equations cannot be solved; [`Error::Input`] for
    /// [`Vcov::Cluster`] without clusters in `data`; and the errors of
    /// [`FeolsFit::vcov`].
    pub fn fit_data(&self, data: &FeolsData<'_>) -> Result<FeolsFit, Error> {
        let (x, y, fe) = (data.x, data.y, data.fe);
        let n_input = fe.n_input();
        let p = x.ncols();
        // Columns of a column-major matrix are read in place; others are
        // copied.
        let copies: Vec<Option<Vec<f64>>> = (0..p)
            .map(|j| {
                x.col(j)
                    .try_as_col_major()
                    .is_none()
                    .then(|| (0..n_input).map(|i| x[(i, j)]).collect())
            })
            .collect();
        let mut columns: Vec<&[f64]> = (0..p)
            .map(|j| {
                copies[j].as_deref().unwrap_or_else(|| {
                    x.col(j)
                        .try_as_col_major()
                        .map_or(&[][..], |column| column.as_slice())
                })
            })
            .collect();
        columns.push(y);
        let mut demeaned = fe.demean(&columns, &self.absorb)?;
        drop(copies);
        let y_tilde = demeaned.columns.col_as_slice(p).to_vec();
        let mut matrix = std::mem::replace(&mut demeaned.columns, Mat::<f64>::zeros(0, 0));
        matrix.truncate(fe.n_rows(), p);
        let mut fit = Self::solve(fe, matrix, &y_tilde, demeaned)?;
        fit.robust = self.robust(&fit, fe, data.cluster)?;
        fit.level = self.level;
        Ok(fit)
    }

    /// [`Feols::fit_data`] with the design taken by value and demeaned in its own
    /// storage, so that no demeaned copy is made: the peak memory is about
    /// half that of `fit_data`. The results are those of `fit_data` to the
    /// bit, for data without clusters.
    ///
    /// # Errors
    ///
    /// As [`Feols::fit_data`], with [`Vcov::Cluster`] refused.
    pub fn fit_owned(
        &self,
        x: Mat<f64>,
        y: &[f64],
        fe: &FixedEffects,
    ) -> Result<FeolsFit, Error> {
        let mut fit = self.solve_owned(x, y, fe)?;
        fit.robust = self.robust(&fit, fe, None)?;
        fit.level = self.level;
        Ok(fit)
    }

    /// The fit of [`fit_owned`](Self::fit_owned) without its covariance.
    fn solve_owned(
        &self,
        mut x: Mat<f64>,
        y: &[f64],
        fe: &FixedEffects,
    ) -> Result<FeolsFit, Error> {
        let n_input = fe.n_input();
        length("x", n_input, x.nrows())?;
        length("y", n_input, y.len())?;
        let (y_tilde, demeaned) = fe.demean_matrix(&mut x, y, &self.absorb)?;
        Self::solve(fe, x, &y_tilde, demeaned)
    }

    /// The covariance of [`vcov`](Self::vcov) and its degrees of freedom,
    /// `None` for the model-based covariance; unset, clustered over
    /// `cluster` when given.
    fn robust(
        &self,
        fit: &FeolsFit,
        fe: &FixedEffects,
        cluster: Option<&[u32]>,
    ) -> Result<Option<(Covariance, Option<f64>)>, Error> {
        let vcov = self.vcov.unwrap_or(if cluster.is_some() {
            Vcov::Cluster
        } else {
            Vcov::ModelBased
        });
        Ok(match vcov {
            Vcov::Cluster => {
                let cluster = cluster.ok_or(InputError::RoleNotSet { role: "cluster" })?;
                let ways = [cluster];
                let v = fit.vcov(fe, FeolsVcov::Cluster(&ways), self.ssc)?;
                let df = v
                    .min_clusters
                    .and_then(|g| g.checked_sub(1))
                    .map(|d| d as f64);
                Some((v.matrix, df))
            }
            Vcov::Robust => {
                let v = fit.vcov(fe, FeolsVcov::Hetero, self.ssc)?;
                let n = fit.residuals.len();
                Some((v.matrix, n.checked_sub(fit.n_parameters).map(|d| d as f64)))
            }
            _ => None,
        })
    }

    /// The fit from the demeaned covariates, one row per row that enters,
    /// and the demeaned outcome; `demeaned` carries the scales, iterations
    /// and coefficients of the covariates and then of the outcome.
    fn solve(
        fe: &FixedEffects,
        mut matrix: Mat<f64>,
        y_tilde: &[f64],
        demeaned: Demeaned,
    ) -> Result<FeolsFit, Error> {
        let Demeaned {
            scale,
            iterations,
            coefficients: column_coefficients,
            ..
        } = demeaned;
        let p = matrix.ncols();
        let n = fe.n_rows();
        let w = fe.weights();
        let total_weight = w.map_or(n as f64, |w| blocked_total(w.len(), |k| w[k]));
        let x_tilde = matrix.as_ref();
        let reference: Vec<f64> = scale[..p].iter().map(|s| s * total_weight.sqrt()).collect();
        let root: Vec<f64> = w.map_or_else(Vec::new, |w| w.iter().map(|v| v.sqrt()).collect());
        let scaled = |k: usize| root.get(k).copied().unwrap_or(1.0);
        let full_gram = row_scaled_gram(x_tilde, scaled);
        let keep = if clearly_independent(&full_gram, &reference) {
            vec![true; p]
        } else {
            independent_columns(x_tilde, w, &reference)
        };
        let columns: Vec<usize> = (0..p).filter(|&j| keep[j]).collect();
        let rank = columns.len();
        let dropped_columns: Vec<usize> = (0..p).filter(|&j| !keep[j]).collect();
        let (design, gram) = if rank == p {
            (matrix, full_gram)
        } else {
            // The kept columns move left in place, in order.
            for (a, &j) in columns.iter().enumerate() {
                if a < j {
                    let (left, right) = matrix.as_mut().split_at_col_mut(j);
                    left.col_mut(a).copy_from(right.col(0));
                }
            }
            matrix.truncate(n, rank);
            let gram = row_scaled_gram(matrix.as_ref(), scaled);
            (matrix, gram)
        };
        let weighted_y: Vec<f64> = (0..n)
            .map(|k| w.map_or(1.0, |w| w[k]) * y_tilde[k])
            .collect();
        let rhs = xtv(design.as_ref(), &weighted_y);
        let (bread, beta) = if rank == 0 {
            (Mat::<f64>::zeros(0, 0), Mat::<f64>::zeros(0, 1))
        } else {
            let factor = Factor::new(gram.as_ref(), &Attempt::SYMMETRIC)?;
            let bread = factor.solve(Mat::<f64>::identity(rank, rank).as_ref())?;
            let beta = factor.solve(rhs.as_ref())?;
            (bread, beta)
        };
        let mut fitted = vec![0.0; n];
        if rank > 0 {
            matvec_into(&mut fitted, design.as_ref(), beta.as_ref());
        }
        let residuals: Vec<f64> = y_tilde.iter().zip(&fitted).map(|(y, f)| y - f).collect();
        let mut coefficients = vec![None; p];
        for (a, &j) in columns.iter().enumerate() {
            coefficients[j] = Some(beta[(a, 0)]);
        }
        let weight = |k: usize| w.map_or(1.0, |w| w[k]);
        let rss = blocked_total(n, |k| weight(k) * residuals[k] * residuals[k]);
        let tss = blocked_total(n, |k| weight(k) * y_tilde[k] * y_tilde[k]);
        let mut alpha = column_coefficients[p].clone();
        for (a, &j) in columns.iter().enumerate() {
            let b = beta[(a, 0)];
            for (target, source) in alpha.iter_mut().zip(&column_coefficients[j]) {
                for (t, s) in target.iter_mut().zip(source) {
                    *t -= b * s;
                }
            }
        }
        let levels = fe.levels();
        let n_parameters = rank + levels.iter().sum::<usize>() + 1 - fe.n_factors();
        let demeaned_in = iterations.iter().copied().max().unwrap_or(0);
        let mut fit = FeolsFit {
            coefficients,
            dropped_columns,
            rank,
            residuals,
            rss,
            sigma2: None,
            r2_within: (tss > 0.0).then(|| 1.0 - rss / tss),
            iterations,
            n_parameters,
            shape: (fe.n_input(), n, levels),
            rows: fe.rows().to_vec(),
            columns,
            design,
            bread,
            alpha,
            diagnostics: crate::fitted::iterative(true, demeaned_in),
            names: None,
            coding: None,
            fixed: None,
            robust: None,
            level: Level::P95,
        };
        let k = fit.n_parameters();
        fit.sigma2 = (n > k).then(|| rss / (n - k) as f64);
        Ok(fit)
    }
}

/// The coefficients with the iid covariance $\sigma^2 (\tilde X^\top W \tilde X)^{-1}$,
/// the `vcov = "iid"` of `fixest::feols` with its default small-sample
/// correction, referred to $t$ on $n - K$ degrees of freedom; or, for a fit
/// from a table with a cluster role or a heteroskedastic specification, that
/// robust covariance, which is then the default. Another covariance needs
/// the fixed effects again, through [`FeolsFit::vcov`].
impl Tidy for FeolsFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let p = self.coefficients.len();
        let n = self.residuals.len();
        let (matrix, df) = match variance {
            VarianceKind::ModelBased => {
                let mut values = vec![None; p * p];
                if let Some(s) = self.sigma2 {
                    for (a, &i) in self.columns.iter().enumerate() {
                        for (b, &j) in self.columns.iter().enumerate() {
                            values[i * p + j] = Some(s * self.bread[(a, b)]);
                        }
                    }
                }
                let df = n
                    .checked_sub(self.n_parameters)
                    .filter(|&d| d > 0)
                    .map(|d| d as f64);
                (covariance(p, values)?, df)
            }
            VarianceKind::Robust => match &self.robust {
                Some((matrix, df)) => (matrix.clone(), df.filter(|&d| d > 0.0)),
                None => {
                    return Err(Error::Unsupported {
                        what: "a robust table without the fixed effects; use FeolsFit::vcov",
                    });
                }
            },
            _ => {
                return Err(Error::Unsupported {
                    what: "a replicate covariance of a fixed-effects regression",
                });
            }
        };
        let names = self
            .names
            .clone()
            .unwrap_or_else(|| Coefficients::positional_names(p));
        let table = epistat_stats::coefficients(
            names,
            &self.coefficients,
            matrix,
            level,
            variance,
            EffectScale::Identity,
            df,
        )
        .map_err(Error::Table)?;
        match &self.coding {
            Some(coding) => Ok(table.with_groups(coding.groups())?),
            None => Ok(table),
        }
    }

    fn default_variance(&self) -> VarianceKind {
        if self.robust.is_some() {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        }
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl epistat_core::Fitted for FeolsFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> epistat_core::Glance {
        let n = self.residuals.len();
        epistat_core::Glance::new(self.shape.0, n).with_deviance(
            Some(self.rss),
            n.checked_sub(self.n_parameters).map(|d| d as f64),
        )
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for FeolsFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "Linear model with absorbed fixed effects", f)
    }
}

impl FeolsFit {
    /// The fixed effects of a fit from a table, `None` for a fit made by
    /// [`Feols::fit_data`] or [`Feols::fit_owned`].
    #[must_use]
    pub const fn absorbed(&self) -> Option<&FixedEffects> {
        self.fixed.as_ref()
    }

    /// The number of parameters `fixest` reports as `nparams`: the covariates
    /// that are not aliased and $\sum_q G_q - (Q - 1)$ fixed effects.
    #[must_use]
    pub const fn n_parameters(&self) -> usize {
        self.n_parameters
    }

    /// `fe` has the input rows, the rows that enter and the levels of the
    /// fixed effects of the fit.
    pub(crate) fn check(&self, fe: &FixedEffects) -> Result<(), Error> {
        let (n_input, n_rows, levels) = &self.shape;
        length("fixed effects input rows", *n_input, fe.n_input())?;
        length("fixed effects rows", *n_rows, fe.n_rows())?;
        if fe.levels() != *levels {
            return Err(Error::Invalid(
                "the fixed effects have other levels than those of the fit",
            ));
        }
        Ok(())
    }

    /// The residuals at the input rows, `None` at a row that did not enter
    /// the fit: a row of weight zero or a removed singleton.
    ///
    /// ```
    /// use epistat_glm::engine::FeolsData;
    /// use epistat_glm::{Feols, FixedEffects, Singletons};
    /// use epistat_linalg::Mat;
    ///
    /// let group = [0, 0, 1, 1, 2];
    /// let fe = FixedEffects::new(&[&group], None, Singletons::Remove)?;
    /// let x = Mat::from_fn(5, 1, |i, _| i as f64 * i as f64);
    /// let y = [1.0, 2.0, 2.0, 5.0, 3.0];
    /// let fit = Feols::default().fit_data(&FeolsData::builder(x.as_ref(), &y, &fe).build()?)?;
    /// let by_row = fit.residuals_by_row();
    /// assert_eq!(by_row.len(), 5);
    /// assert_eq!(by_row[4], None);
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    #[must_use]
    pub fn residuals_by_row(&self) -> Vec<Option<f64>> {
        let mut out = vec![None; self.shape.0];
        for (&row, &residual) in self.rows.iter().zip(&self.residuals) {
            out[row] = Some(residual);
        }
        out
    }

    /// The demeaned covariates that are not aliased, one row per row that
    /// enters.
    #[must_use]
    pub fn design(&self) -> MatRef<'_, f64> {
        self.design.as_ref()
    }

    /// $(\tilde X^\top W \tilde X)^{-1}$ over the covariates that are not aliased.
    #[must_use]
    pub fn bread(&self) -> MatRef<'_, f64> {
        self.bread.as_ref()
    }

    /// The covariates that are not aliased, in order.
    #[must_use]
    pub fn kept_columns(&self) -> &[usize] {
        &self.columns
    }

    /// The fixed effects of the fit, normalised as `fixest::fixef` does, with
    /// `fe` the fixed effects the fit was made with.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] or [`Error::Invalid`] when `fe` has other rows or
    /// levels than the fixed effects of the fit.
    pub fn fixed_effects(&self, fe: &FixedEffects) -> Result<FixedEffectValues, Error> {
        self.check(fe)?;
        Ok(fe.normalise(&self.alpha))
    }

    /// $B w_i e_i \tilde x_i$ for each row that enters: one row per row, one column
    /// per covariate that is not aliased, with `fe` the fixed effects the fit
    /// was made with. These are the dfbeta-scale values, whose squares sum to
    /// the variance, `1/n` of those of [`FeolsFit::coefficient_influence`].
    ///
    /// # Errors
    ///
    /// As [`FeolsFit::fixed_effects`].
    pub fn influence(&self, fe: &FixedEffects) -> Result<Mat<f64>, Error> {
        self.check(fe)?;
        let n = self.residuals.len();
        let k = self.rank;
        let w = fe.weights();
        let mut out = Mat::<f64>::zeros(n, k);
        for a in 0..k {
            let column = out.col_as_slice_mut(a);
            column
                .par_chunks_mut(ROW_BLOCK)
                .enumerate()
                .for_each(|(block, chunk)| {
                    for (r, o) in chunk.iter_mut().enumerate() {
                        let i = block * ROW_BLOCK + r;
                        let s = w.map_or(1.0, |w| w[i]) * self.residuals[i];
                        let mut total = 0.0;
                        for b in 0..k {
                            total += self.bread[(a, b)] * self.design[(i, b)];
                        }
                        *o = total * s;
                    }
                });
        }
        Ok(out)
    }

    /// The influence function of the coefficients that are not aliased on the
    /// per-unit scale of [`epistat_inference::influence`]: `n` times
    /// [`FeolsFit::influence`] over the `n` rows that enter, keyed by their
    /// input rows ([`FixedEffects::rows`]), under
    /// [`ClusterRule::SmallSample`]. [`Influence::variance`] with clusters
    /// from [`Clusters::per_row`] over the input rows is the cluster
    /// covariance of [`FeolsFit::vcov`] with `Ssc { k_adj: false, ..Ssc::new() }`; see
    /// the [module](crate::feols#influence).
    ///
    /// ```
    /// use epistat_glm::engine::FeolsData;
    /// use epistat_glm::{Feols, FeolsVcov, FixedEffects, Singletons, Ssc};
    /// use epistat_inference::Clusters;
    /// use epistat_linalg::Mat;
    ///
    /// let group = [0, 0, 0, 1, 1, 1, 2, 2, 2];
    /// let fe = FixedEffects::new(&[&group], None, Singletons::Remove)?;
    /// let x = Mat::from_fn(9, 1, |i, _| (i * i % 7) as f64);
    /// let y = [1.0, 2.0, 2.5, 5.0, 3.0, 4.5, 2.0, 1.0, 3.5];
    /// let fit = Feols::default().fit_data(&FeolsData::builder(x.as_ref(), &y, &fe).build()?)?;
    /// let influence = fit.coefficient_influence(&fe)?;
    /// let cluster = [0, 0, 1, 1, 2, 2, 3, 3, 3];
    /// let from_influence = influence.variance(Some(&Clusters::per_row(&cluster)?))?;
    /// let ssc = Ssc { k_adj: false, ..Ssc::new() };
    /// let covariance = fit.vcov(&fe, FeolsVcov::Cluster(&[&cluster]), ssc)?;
    /// let (a, b) = (from_influence.get(0, 0).unwrap(), covariance.matrix.get(0, 0).unwrap());
    /// assert!((a - b).abs() < 1e-12 * b);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`FeolsFit::fixed_effects`], [`Error::Input`] for an input row
    /// beyond what a `u32` counts, and [`Error::Inference`] when every
    /// covariate is aliased.
    pub fn coefficient_influence(&self, fe: &FixedEffects) -> Result<Influence, Error> {
        let values = self.influence(fe)?;
        epistat_core::check::fits_u32("input rows of an influence function", fe.n_input())?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "every input row is below the input's row count, which fits a u32"
        )]
        let rows = fe.rows().iter().map(|&row| row as u32).collect();
        let (n, k) = (values.nrows(), values.ncols());
        let mut column_major = Vec::with_capacity(n * k);
        for a in 0..k {
            column_major.extend_from_slice(values.col_as_slice(a));
        }
        // `influence` gives `B s_i`, whose squares sum to the variance: the
        // dfbeta scale, which `from_values` multiplies by `n`.
        Ok(Influence::from_values(
            column_major,
            Keys::Rows(rows),
            k,
            InfluenceScale::Dfbeta,
            ClusterRule::SmallSample,
        )?)
    }

    /// The influence summed within groups: $B \sum_{i \in g} w_i e_i \tilde x_i$ for
    /// each group $g$ of `groups` (one code below `count` per row that enters),
    /// one row per group, one column per covariate that is not aliased, with
    /// `fe` the fixed effects the fit was made with. The scores are added in
    /// row order and then multiplied by `B`, so no matrix of one row per row
    /// is formed.
    ///
    /// # Errors
    ///
    /// As [`FeolsFit::fixed_effects`], [`Error::Input`] when `groups` does not
    /// have one code per row that enters, and [`Error::Invalid`] for a code
    /// not below `count`.
    pub fn influence_sums(
        &self,
        fe: &FixedEffects,
        groups: &[u32],
        count: usize,
    ) -> Result<Mat<f64>, Error> {
        self.check(fe)?;
        let n = self.residuals.len();
        length("groups", n, groups.len())?;
        if groups.iter().any(|&g| g as usize >= count) {
            return Err(Error::Invalid("a group code is not below the count"));
        }
        let k = self.rank;
        let w = fe.weights();
        let mut scores = vec![0.0; count * k];
        for (i, &g) in groups.iter().enumerate() {
            let s = w.map_or(1.0, |w| w[i]) * self.residuals[i];
            let row = &mut scores[g as usize * k..(g as usize + 1) * k];
            for (a, r) in row.iter_mut().enumerate() {
                *r += s * self.design[(i, a)];
            }
        }
        Ok(Mat::from_fn(count, k, |g, a| {
            let row = &scores[g * k..(g + 1) * k];
            lanes::sum_indexed(k, |b| self.bread[(a, b)] * row[b])
        }))
    }

    /// The codes of `codes` on the rows that enter, as clusters.
    /// The cluster of each row that enters and the number of clusters,
    /// numbered in order of first appearance as [`Clusters::from_labels_first_seen`]
    /// numbers them, through a table of the codes instead of a hash map.
    pub(crate) fn clusters_of(fe: &FixedEffects, codes: &[u32]) -> (Vec<u32>, usize) {
        let rows = fe.rows();
        let largest = rows
            .iter()
            .map(|&i| codes[i])
            .max()
            .map_or(0, |m| m as usize + 1);
        let mut number = vec![u32::MAX; largest];
        let mut count = 0u32;
        let of = rows
            .iter()
            .map(|&i| {
                let slot = &mut number[codes[i] as usize];
                if *slot == u32::MAX {
                    *slot = count;
                    count += 1;
                }
                *slot
            })
            .collect();
        (of, count as usize)
    }

    /// Whether each factor is nested in one of the cluster variables.
    pub(crate) fn nested(fe: &FixedEffects, ways: &[&[u32]]) -> Vec<bool> {
        let rows = fe.rows();
        let all_levels = fe.levels();
        (0..fe.n_factors())
            .map(|q| {
                let codes = fe.codes(q);
                let levels = all_levels[q];
                ways.iter().any(|way| {
                    let mut first = vec![u32::MAX; levels];
                    let mut seen = vec![false; levels];
                    rows.iter().zip(codes).all(|(&i, &g)| {
                        let g = g as usize;
                        if seen[g] {
                            first[g] == way[i]
                        } else {
                            seen[g] = true;
                            first[g] = way[i];
                            true
                        }
                    })
                })
            })
            .collect()
    }

    /// The `K` of the correction, as `fixest`'s `ssc_compute_K`.
    fn df_k(&self, fe: &FixedEffects, ssc: Ssc, ways: Option<&[&[u32]]>) -> usize {
        let levels = fe.levels();
        let q = levels.len();
        let total: usize = levels.iter().sum();
        let nparams = self.n_parameters();
        let references = || {
            if q >= 2 {
                fe.normalise(&self.alpha).references
            } else {
                vec![0; q]
            }
        };
        match (ssc.k_fixef, ways) {
            (KFixef::None, _) => nparams - (total + 1 - q),
            (KFixef::Full, _) | (KFixef::Nonnested, None) => {
                if ssc.k_exact && q >= 2 {
                    nparams + (q - 1) - references().iter().sum::<usize>()
                } else {
                    nparams
                }
            }
            (KFixef::Nonnested, Some(ways)) => {
                let nested = Self::nested(fe, ways);
                let k = if nested.iter().all(|&b| b) {
                    nparams + 1 - (total + 1 - q)
                } else if ssc.k_exact && q >= 2 {
                    let mut refs = references();
                    if nested.iter().filter(|&&b| b).count() > 1 {
                        for (r, (&b, &g)) in refs.iter_mut().zip(nested.iter().zip(&levels)) {
                            if b {
                                *r = g;
                            }
                        }
                    }
                    nparams.saturating_sub(refs.iter().sum::<usize>())
                } else {
                    let nested_levels: usize = nested
                        .iter()
                        .zip(&levels)
                        .filter(|&(&b, _)| b)
                        .map(|(_, &g)| g - 1)
                        .sum();
                    nparams - nested_levels
                };
                k.max(self.rank + 1)
            }
        }
    }

    /// The covariance `kind` with the correction `ssc`, with `fe` the fixed
    /// effects the fit was made with.
    ///
    /// # Errors
    ///
    /// As [`FeolsFit::fixed_effects`], [`Error::Input`] for no cluster
    /// variables or cluster codes of the wrong length, and
    /// [`Error::Inference`] when a cluster sum cannot be formed.
    pub fn vcov(
        &self,
        fe: &FixedEffects,
        kind: FeolsVcov<'_>,
        ssc: Ssc,
    ) -> Result<FeolsCovariance, Error> {
        self.check(fe)?;
        let n = self.residuals.len();
        let p = self.coefficients.len();
        let w = fe.weights();
        let score = |k: usize| w.map_or(1.0, |w| w[k]) * self.residuals[k];
        let ways = match kind {
            FeolsVcov::Cluster(ways) => {
                epistat_core::check::non_empty("cluster variables", ways.len())?;
                for way in ways {
                    length("cluster codes", fe.n_input(), way.len())?;
                }
                Some(ways)
            }
            FeolsVcov::Iid | FeolsVcov::Hetero => None,
        };
        let k = self.df_k(fe, ssc, ways);
        let design = self.design.as_ref();
        let mut min_clusters = None;
        let matrix: Option<Mat<f64>> = match kind {
            FeolsVcov::Iid => {
                let denominator = if ssc.k_adj {
                    n.checked_sub(k)
                } else {
                    n.checked_sub(1)
                };
                denominator.filter(|&d| d > 0).map(|d| {
                    let s = self.rss / d as f64;
                    Mat::from_fn(self.rank, self.rank, |a, b| s * self.bread[(a, b)])
                })
            }
            FeolsVcov::Hetero => {
                let middle = meat(design, score, None)?;
                let v = sandwich_with_inverse(self.bread.as_ref(), middle.as_ref());
                let factor = if ssc.k_adj {
                    (n > k).then(|| n as f64 / (n - k) as f64)
                } else {
                    Some(1.0)
                };
                factor.map(|f| Mat::from_fn(self.rank, self.rank, |a, b| f * v[(a, b)]))
            }
            FeolsVcov::Cluster(ways) => {
                let singles: Vec<Clusters> = ways
                    .iter()
                    .map(|way| Clusters::from_codes(&Self::clusters_of(fe, way).0))
                    .collect();
                let g_min = singles.iter().map(Clusters::count).min().unwrap_or(0);
                min_clusters = Some(g_min);
                let mut total = Mat::<f64>::zeros(self.rank, self.rank);
                let mut defined = true;
                for subset in 1..(1usize << ways.len()) {
                    let members: Vec<&Clusters> = singles
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| subset >> j & 1 == 1)
                        .map(|(_, single)| single)
                        .collect();
                    // The clusters are numbered in order of first appearance,
                    // so the score sums are added in that order.
                    let clusters = Clusters::intersection(&members)?;
                    let g = clusters.count();
                    let middle = meat(design, score, Some(&clusters))?;
                    let v = sandwich_with_inverse(self.bread.as_ref(), middle.as_ref());
                    let factor = if ssc.g_adj && ssc.g_df == GDf::Conventional {
                        if g < 2 {
                            defined = false;
                            1.0
                        } else {
                            g as f64 / (g - 1) as f64
                        }
                    } else {
                        1.0
                    };
                    let sign = if members.len() % 2 == 1 { 1.0 } else { -1.0 };
                    for a in 0..self.rank {
                        for b in 0..self.rank {
                            total[(a, b)] += sign * factor * v[(a, b)];
                        }
                    }
                }
                let mut factor = 1.0;
                if ssc.g_adj && ssc.g_df == GDf::Min {
                    if g_min < 2 {
                        defined = false;
                    } else {
                        factor *= g_min as f64 / (g_min - 1) as f64;
                    }
                }
                if ssc.k_adj {
                    if n > k {
                        factor *= (n - 1) as f64 / (n - k) as f64;
                    } else {
                        defined = false;
                    }
                }
                defined.then(|| Mat::from_fn(self.rank, self.rank, |a, b| factor * total[(a, b)]))
            }
        };
        let mut out = vec![None; p * p];
        let mut min_eigenvalue = None;
        if let Some(v) = matrix {
            for (a, &i) in self.columns.iter().enumerate() {
                for (b, &j) in self.columns.iter().enumerate() {
                    out[i * p + j] = Some(v[(a, b)]);
                }
            }
            if self.rank > 0 {
                let flat: Vec<f64> = (0..self.rank * self.rank)
                    .map(|ab| v[(ab / self.rank, ab % self.rank)])
                    .collect();
                let (values, _) = epistat_linalg::eigen::symmetric_eigen_jacobi(&flat, self.rank);
                min_eigenvalue = values.iter().copied().reduce(f64::min);
            }
        }
        Ok(FeolsCovariance {
            matrix: covariance(p, out)?,
            df_k: k,
            min_clusters,
            min_eigenvalue,
        })
    }
}
