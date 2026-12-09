//! Weights that balance the covariates directly: entropy balancing and the
//! covariate balancing propensity score, with outcome estimates whose variance
//! accounts for the estimation of the weights.
//!
//! - [`entropy`]: entropy balancing (Hainmueller 2012). Weights closest to the
//!   base weights in Kullback-Leibler distance among those that give the
//!   weighted group exactly the moments of the target group.
//! - [`mod@cbps`]: the covariate balancing propensity score (Imai and Ratkovic
//!   2014) for a binary treatment. The propensity coefficients are chosen so
//!   that the weighted covariate means balance, just identified or
//!   over-identified with the score equations.
//!
//! Both return [`BalanceWeights`]. Its methods estimate an outcome mean in each
//! group, their difference or a weighted linear regression, with the variance of
//! the stacked estimating equations of the weights and the outcome model.
//!
//! # Algorithm
//!
//! Write $s_i$ for the sample weight of person $i$ and $w_i$ for the weight
//! the method gives. The person counts as $s_i w_i$. The weights depend on a
//! parameter $\phi$ (the multipliers of entropy balancing, the propensity
//! coefficients of CBPS) that solves estimating equations
//! $\sum_i \psi_i(\phi) = 0$ or, for the over-identified CBPS, the first-order
//! condition of a quadratic form in them. In each case $\phi$ has an influence
//! function $\phi_i$ with $\hat\phi - \phi = \sum_i \phi_i$, given in the
//! module of the method.
//!
//! The outcome stage is a weighted least squares fit of the outcome $y$ on a
//! design $z$, $\sum_i s_i w_i z_i (y_i - z_i^\top \theta) = 0$.
//! Differentiating the equation, with $H = \sum_i s_i w_i z_i z_i^\top$,
//! $r_i = y_i - z_i^\top \theta$ and
//! $d_i = \partial \log w_i / \partial \phi$, gives the influence function of
//! $\hat\theta$
//!
//! $$
//! \mathrm{IF}_ i = H^{-1} ( s_i w_i r_i z_i + B \phi_i ), \qquad
//! B = \sum_j s_j w_j r_j z_j d_j^\top
//! $$
//!
//! on the dfbeta scale. The variance is `Influence::variance` of $n \thinspace \mathrm{IF}_ i$:
//! the influences of a cluster summed first and centred, every person its own
//! cluster when there are none. The rule is that of `WeightIt`'s M-estimation
//! variance (`vcov = "asympt"`, WeightIt 2.2.0), which is also the variance of
//! the infinitesimal jackknife: `ClusterRule::NoSmallSample` without clusters,
//! $\sum_i \mathrm{IF}_ i \mathrm{IF}_ i^\top$ up to the centring, and
//! `ClusterRule::SmallSample` with them, the factor $G / (G - 1)$ for $G$
//! clusters. Fewer than two clusters leave the variances `None`. The term
//! $B \phi_i$ is
//! what the estimation of the weights adds. [`WeightVariance::Fixed`] leaves it
//! out, which treats the weights as given and, for balancing weights, gives a
//! variance that is too large when the model is right, since the weights remove
//! part of the variation of the outcome that they balance.
//!
//! Sample weights are probability weights: the score of person $i$ carries the
//! factor $s_i$, so the variance has $s_i^2$ where a frequency weight would
//! have $s_i$. Repeated rows are the same estimate as a case weight, but not the same
//! variance.
//!
//! The design $[1 - A, A]$ gives the mean outcome in each group, whose
//! difference is the effect of the estimand: the weighted regression with it is
//! the Hajek estimator of each mean. A design that has more columns than the group
//! indicators is also valid. For CBPS with standardised weights, the sum of the weights
//! of a group, which the weights are divided by, is a parameter of the stack.
//!
//! # Memory
//!
//! A [`BalanceWeights`] stores $\phi_i$ and $d_i$ for every person, two
//! matrices of $n$ rows and as many columns as the weights have parameters
//! ($p + 1$ per weighted group for entropy balancing, $p$ for CBPS).
//!
//! # References
//!
//! 1. Hainmueller J. Entropy balancing for causal effects: a multivariate
//!    reweighting method to produce balanced samples in observational studies.
//!    Polit Anal. 2012;20(1):25-46.
//! 2. Imai K, Ratkovic M. Covariate balancing propensity score. J R Stat Soc B.
//!    2014;76(1):243-63.
//! 3. Zhao Q, Percival D. Entropy balancing is doubly robust. J Causal Inference.
//!    2017;5(1).
//! 4. Newey WK, McFadden D. Large sample estimation and hypothesis testing. In:
//!    Handbook of Econometrics, vol. 4. 1994. p. 2111-245.

pub mod cbps;
pub mod entropy;

use epistat_core::{
    Coefficients, Contrast, Covariance, Diagnostics, EffectScale, Estimand, Estimate, Fitted,
    Glance, Level, Table, Tidy, VarianceKind,
};
use epistat_inference::Influence;
use epistat_linalg::design::Coding;
use epistat_linalg::{Mat, MatRef};
use epistat_stats::sum::Compensated;

use crate::error::{Error, Result};
pub(crate) use crate::shared::{case_weights as resolve_weights, compensated};
use crate::shared::{clusters, contrast_and_covariance, means_table};
pub(crate) use crate::stack::{Nuisance, Stage};
use crate::stack::{least_squares, row_influence, weighted_regression};

pub use cbps::{Cbps, CbpsFit, CbpsInput, Identification, TwoStepStart};
pub use entropy::{EntropyBalance, EntropyBalanceFit, EntropyInput, balance_columns};

/// What the variance of an outcome estimate takes into account.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum WeightVariance {
    /// The weights were estimated: the stacked estimating equations of the
    /// weights and the outcome model.
    #[default]
    Estimated,
    /// The weights are taken as given.
    Fixed,
}

/// What an outcome estimate does besides the data.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct OutcomeOptions {
    /// What the variance takes into account. The default is
    /// [`WeightVariance::Estimated`].
    pub variance: WeightVariance,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
}

/// The weights of one group of persons.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupSummary {
    weighted: bool,
    n: usize,
    sum: f64,
    min: f64,
    max: f64,
    effective_sample_size: Option<f64>,
}

impl GroupSummary {
    /// Whether the method changed the weights of the group. The weights of the
    /// target group of an ATT or ATC estimate are fixed.
    #[must_use]
    pub const fn weighted(&self) -> bool {
        self.weighted
    }

    /// The number of persons with positive sample weight.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The sum of `s w`.
    #[must_use]
    pub const fn sum(&self) -> f64 {
        self.sum
    }

    /// The smallest weight.
    #[must_use]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// The largest weight.
    #[must_use]
    pub const fn max(&self) -> f64 {
        self.max
    }

    /// The effective sample size $(\sum s w)^2 / \sum s w^2$, `None` when the
    /// group has no weight.
    #[must_use]
    pub const fn effective_sample_size(&self) -> Option<f64> {
        self.effective_sample_size
    }
}

/// Weights for a binary treatment and what is needed for the variance of the
/// estimates that use them.
///
/// The fields are private, since the variance of the outcome estimates relies
/// on the weights being those the method found for the treatment and sample
/// weights it was given.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct BalanceWeights {
    estimand: Estimand,
    weights: Vec<f64>,
    sample_weight: Vec<f64>,
    treatment: Vec<bool>,
    controls: GroupSummary,
    treated: GroupSummary,
    iterations: usize,
    nuisance: Nuisance,
    level: Level,
}

/// A weighted linear regression and its variance.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedRegression {
    pub(crate) coefficients: Vec<f64>,
    pub(crate) covariance: Covariance,
    pub(crate) influence: Influence,
    pub(crate) variance: WeightVariance,
    pub(crate) level: Level,
    pub(crate) coding: Option<Coding>,
}

impl WeightedRegression {
    /// The coefficients, one per design column.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The covariance matrix of the coefficients.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The influence functions of the coefficients, one column each, per
    /// person on the per-unit scale, the units the row numbers, with the rule
    /// of the covariance: `NoSmallSample` without clusters, `SmallSample`
    /// with them.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// Which variance it is.
    #[must_use]
    pub const fn variance(&self) -> &WeightVariance {
        &self.variance
    }
}

impl WeightedRegression {
    /// The same regression with its coefficients named and grouped by the
    /// terms of `coding`, the coding of the design it was fitted on.
    pub(crate) fn with_coding(mut self, coding: Coding) -> Self {
        self.coding = Some(coding);
        self
    }

    /// The name of each coefficient: the design's names when it was built
    /// from terms, `x0, x1, ..` otherwise.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        match &self.coding {
            Some(coding) if coding.names().len() == self.coefficients.len() => {
                coding.names().to_vec()
            }
            _ => Coefficients::positional_names(self.coefficients.len()),
        }
    }

    /// The standard error of coefficient `j`, `None` for a column that is not
    /// in the design or a variance that is undefined or negative.
    #[must_use]
    pub fn se(&self, j: usize) -> Option<f64> {
        if j >= self.coefficients.len() {
            return None;
        }
        crate::shared::se(self.covariance.get(j, j))
    }
}

/// The coefficient table of the regression on the outcome's scale, with the
/// covariance of the stacked estimating equations, a sandwich
/// ([`VarianceKind::Robust`]), the only one it has. The coefficients carry
/// the names of [`WeightedRegression::names`] and, for a design built from
/// terms, their term groups.
impl Tidy for WeightedRegression {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        if variance != VarianceKind::Robust {
            return Err(Error::invalid(
                "variance",
                "the regression has the sandwich (robust) covariance only",
            ));
        }
        let estimates: Vec<Option<f64>> = self.coefficients.iter().copied().map(Some).collect();
        let table = epistat_stats::coefficients(
            self.names(),
            &estimates,
            self.covariance.clone(),
            level,
            VarianceKind::Robust,
            EffectScale::Identity,
            None,
        )
        .map_err(|e| match e {
            epistat_stats::Error::Input(e) => Error::Input(e),
            _ => Error::invalid("coefficients", "the table could not be formed"),
        })?;
        match &self.coding {
            Some(coding) if coding.names().len() == self.coefficients.len() => {
                Ok(table.with_groups(coding.groups())?)
            }
            _ => Ok(table),
        }
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

crate::fitted::fitted!(WeightedRegression, "Weighted regression", |s| diagnostics &crate::fitted::CLEAN, glance { let n = s.influence.n_units(); Glance::new(n, n) });

/// The mean outcome in each group and their contrast.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct MeanDifference {
    contrast: Contrast,
    influence: Influence,
    variance: WeightVariance,
    covariance: Covariance,
    level: Level,
}

impl MeanDifference {
    /// The influence functions of `mean1` (column 0) and `mean0` (column 1),
    /// per person on the per-unit scale, the units the row numbers, with the
    /// rule of the standard errors: `NoSmallSample` without clusters,
    /// `SmallSample` with them.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// Which variance it is.
    #[must_use]
    pub const fn variance(&self) -> &WeightVariance {
        &self.variance
    }
}

/// The table of the two means `mean1` and `mean0` on the outcome's scale,
/// with the influence-function covariance of [`MeanDifference::influence`],
/// the only one it has ([`VarianceKind::Robust`]).
impl Tidy for MeanDifference {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let theta = [self.contrast.mean1.estimate, self.contrast.mean0.estimate];
        means_table(theta, &self.covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl MeanDifference {
    /// The weighted mean outcome of the treated (`mean1`) and of the
    /// controls (`mean0`), their difference and their ratio, the ratio with
    /// the delta-method standard error, its interval on its own scale and
    /// the p-value of a ratio of 1; `None` when `mean0` is 0.
    #[must_use]
    pub const fn contrast(&self) -> &Contrast {
        &self.contrast
    }

    /// The treated mean minus the control mean, the effect for the target:
    /// a risk difference for a binary outcome.
    #[must_use]
    pub const fn difference(&self) -> &Estimate {
        &self.contrast.difference
    }
}

impl Fitted for MeanDifference {
    type Error = crate::Error;

    fn diagnostics(&self) -> &Diagnostics {
        &crate::fitted::CLEAN
    }

    fn glance(&self) -> Glance {
        let n = self.influence.n_units();
        Glance::new(n, n)
    }

    fn to_table(&self) -> Table<'static> {
        crate::fitted::tidy_table(self)
    }
}

impl core::fmt::Display for MeanDifference {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display_contrast(
            f,
            "Weighted mean difference",
            &self.contrast,
            &crate::fitted::CLEAN,
        )
    }
}

/// The totals of a [`GroupSummary`], added one person at a time.
#[derive(Clone, Copy)]
struct SummaryTotals {
    n: usize,
    sum: Compensated,
    squares: Compensated,
    min: f64,
    max: f64,
}

impl SummaryTotals {
    const EMPTY: Self = Self {
        n: 0,
        sum: Compensated::new(),
        squares: Compensated::new(),
        min: f64::INFINITY,
        max: f64::NEG_INFINITY,
    };

    fn add(&mut self, s: f64, w: f64) {
        self.n += 1;
        self.sum.add(s * w);
        self.squares.add(s * w * w);
        self.min = self.min.min(w);
        self.max = self.max.max(w);
    }

    fn finish(self, weighted: bool) -> GroupSummary {
        let (sum, sq) = (self.sum.value(), self.squares.value());
        GroupSummary {
            weighted,
            n: self.n,
            sum,
            min: self.min,
            max: self.max,
            effective_sample_size: (sq > 0.0).then(|| sum * sum / sq),
        }
    }
}

/// The summary of the weights `w` of the persons in `arm` with positive
/// sample weight `s`.
pub(crate) fn summarise(
    weighted: bool,
    arm: bool,
    treatment: &[bool],
    s: &[f64],
    w: &[f64],
) -> GroupSummary {
    let mut totals = SummaryTotals::EMPTY;
    for i in (0..s.len()).filter(|&i| treatment[i] == arm && s[i] > 0.0) {
        totals.add(s[i], w[i]);
    }
    totals.finish(weighted)
}

/// [`summarise`] for each of the `k` levels of `levels` in one pass, level
/// `l` marked as weighted when `weighted(l)`.
pub(crate) fn summarise_levels(
    weighted: impl Fn(usize) -> bool,
    levels: &[usize],
    k: usize,
    s: &[f64],
    w: &[f64],
) -> Vec<GroupSummary> {
    let mut totals = vec![SummaryTotals::EMPTY; k];
    for i in (0..s.len()).filter(|&i| s[i] > 0.0) {
        totals[levels[i]].add(s[i], w[i]);
    }
    totals
        .into_iter()
        .enumerate()
        .map(|(level, t)| t.finish(weighted(level)))
        .collect()
}

impl BalanceWeights {
    #[expect(
        clippy::too_many_arguments,
        reason = "the parts the two methods compute"
    )]
    pub(crate) const fn new(
        estimand: Estimand,
        weights: Vec<f64>,
        sample_weight: Vec<f64>,
        treatment: Vec<bool>,
        controls: GroupSummary,
        treated: GroupSummary,
        iterations: usize,
        nuisance: Nuisance,
    ) -> Self {
        Self {
            estimand,
            weights,
            sample_weight,
            treatment,
            controls,
            treated,
            iterations,
            nuisance,
            level: Level::P95,
        }
    }

    /// The weights with the level of the intervals of the estimates that use
    /// them.
    pub(crate) const fn with_level(mut self, level: Level) -> Self {
        self.level = level;
        self
    }

    /// The population the weights refer to.
    #[must_use]
    pub const fn estimand(&self) -> Estimand {
        self.estimand
    }

    /// The weight of each person, to be multiplied with the sample weight. For
    /// entropy balancing the sum of `s w` in a weighted group is the sum of `s`
    /// in the target group. For CBPS with standardised weights it is 1 in each
    /// group, as in the `CBPS` package.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The sample weight of each person, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        &self.sample_weight
    }

    /// Whether each person is treated.
    #[must_use]
    pub fn treatment(&self) -> &[bool] {
        &self.treatment
    }

    /// The summary of the weights of the controls.
    #[must_use]
    pub const fn controls(&self) -> GroupSummary {
        self.controls
    }

    /// The summary of the weights of the treated.
    #[must_use]
    pub const fn treated(&self) -> GroupSummary {
        self.treated
    }

    /// The iterations the solver used.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    fn n(&self) -> usize {
        self.weights.len()
    }

    /// The influence of the parameters of the weights and the derivative of
    /// the log weights.
    pub(crate) fn nuisance(&self) -> crate::stack::NuisanceRef<'_> {
        self.nuisance.view()
    }

    fn stage(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        variance: WeightVariance,
    ) -> Result<Stage> {
        least_squares(
            &self.sample_weight,
            &self.weights,
            self.nuisance.view(),
            outcome,
            design,
            variance,
        )
    }

    fn influence(&self, columns: &[&[f64]], clustered: bool) -> Result<Influence> {
        row_influence(columns.concat(), self.n(), clustered)
    }

    /// A weighted least squares regression of `outcome` on `design`, with the
    /// weights `s w`, and its covariance matrix.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for values of different lengths, a design without
    /// columns and a value that is not finite; [`Error::Aliased`] for a design
    /// column that is aliased among the persons with positive weight.
    pub fn weighted_regression(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        cluster: Option<&[u32]>,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        weighted_regression(
            &self.sample_weight,
            &self.weights,
            self.nuisance.view(),
            outcome,
            design,
            cluster,
            variance,
            self.level,
        )
    }

    /// The mean outcome of the treated and of the controls with the weights,
    /// their difference, which estimates the effect for the target, and their
    /// ratio, with the variance that includes the estimation of the weights
    /// ([`WeightVariance::Estimated`]) at the level of the weights.
    /// [`mean_difference_with`](Self::mean_difference_with) takes other
    /// options.
    ///
    /// # Errors
    ///
    /// As [`BalanceWeights::weighted_regression`].
    pub fn mean_difference(
        &self,
        outcome: &[f64],
        cluster: Option<&[u32]>,
    ) -> Result<MeanDifference> {
        let options = OutcomeOptions {
            variance: WeightVariance::Estimated,
            level: self.level,
        };
        self.mean_difference_with(outcome, cluster, &options)
    }

    /// [`mean_difference`](Self::mean_difference) with the variance and
    /// level of `options`.
    ///
    /// # Errors
    ///
    /// As [`BalanceWeights::weighted_regression`].
    pub fn mean_difference_with(
        &self,
        outcome: &[f64],
        cluster: Option<&[u32]>,
        options: &OutcomeOptions,
    ) -> Result<MeanDifference> {
        let n = self.n();
        let clusters = clusters(cluster, n)?;
        // Column 0 of the design is the controls' indicator, column 1 the
        // treated's.
        let z = Mat::from_fn(n, 2, |i, j| {
            f64::from(u8::from(self.treatment[i] == (j == 1)))
        });
        let st = self.stage(outcome, z.as_ref(), options.variance)?;
        let influence = self.influence(
            &[st.influence.column(1), st.influence.column(0)],
            cluster.is_some(),
        )?;
        let (contrast, covariance) = contrast_and_covariance(
            [st.theta[1], st.theta[0]],
            &influence,
            clusters.as_ref(),
            options.level,
        )?;
        Ok(MeanDifference {
            level: options.level,
            contrast,
            influence,
            variance: options.variance,
            covariance,
        })
    }
}
