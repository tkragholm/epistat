//! Inverse probability of treatment weights from a logistic propensity
//! model, with what the variance of an outcome estimate fitted with them
//! needs to include the estimation of the model.
//!
//! # Weights
//!
//! The propensity $e_i = \Pr(A_i = 1 \mid z_i) = \operatorname{expit}(z_i^\top\gamma)$
//! is the fit of a logistic regression of the treatment on the design $z$,
//! with the case weights $s_i$ when there are any. The weight of person $i$
//! for the estimand is
//!
//! | estimand | treated | control |
//! |---|---|---|
//! | ATE | $1 / e$ | $1 / (1 - e)$ |
//! | ATT | $1$ | $e / (1 - e)$ |
//! | ATC | $(1 - e) / e$ | $1$ |
//! | ATO | $1 - e$ | $e$ |
//! | ATM | $\min(e, 1 - e) / e$ | $\min(e, 1 - e) / (1 - e)$ |
//!
//! the weights of `WeightIt::weightit(method = "glm")` and of
//! `PSweight::PSweight`. The overlap weights (ATO) target the population with
//! weight $e(1 - e)$ and, with an intercept, balance every covariate of the
//! model exactly, since its score equation is $\sum_i (a_i - e_i) z_i = 0$
//! \[1\]. The matching weights (ATM) give the population that one-to-one
//! matching on the propensity would give \[2\].
//!
//! An [`OptimalSubset`] restricts the weights of the ATE to the persons with
//! $\alpha \le e_i \le 1 - \alpha$ and gives the others weight 0, the
//! `estimand = "ATOS"` of `WeightIt`. The $\alpha$ of Crump, Hotz, Imbens and
//! Mitnik \[3\] is, over the candidates in increasing order among the sorted
//! values of $e$ and $1 - e$ below one half, the first with
//!
//! $$
//! 2\alpha(1 - \alpha) \cdot \operatorname{mean}\lbrace 1 / (e_i (1 - e_i)) : e_i (1 - e_i) \ge \alpha (1 - \alpha)\rbrace \ge 1,
//! $$
//!
//! as `WeightIt` computes it, 0 if none qualifies; candidates within
//! $10^{-8}$ of the previous are skipped, as there.
//!
//! [`Stabilisation::Marginal`] multiplies the weights of the ATE by the
//! marginal probability of the arm a person is in, the share treated among
//! the case weights \[4\]. `WeightIt` stabilises only the ATE, and so does
//! this module.
//!
//! # Variance
//!
//! An outcome estimate $\beta$ from the weights $w_i(\gamma)$ solves
//! $\sum_i U_i(\beta; w(\gamma)) = 0$, and $\gamma$ the score equations
//! $\sum_i \psi_i(\gamma) = 0$ of the propensity model. The influence of
//! person $i$ on $\beta$ that includes the estimation of $\gamma$ is
//!
//! $$
//! \mathrm{IF}_ i = H^{-1} \Big(U_i + \Big(\sum_j \frac{\partial U_j}{\partial \log w_j} \frac{\partial \log w_j}{\partial \gamma^\top}\Big) \phi_i\Big),
//! $$
//!
//! with $\phi_i$ the influence of $\gamma$
//! ([`PropensityWeights::influence`]) and
//! $\partial \log w_i / \partial \gamma = \kappa_i z_i$
//! ([`PropensityWeights::log_weight_derivative`]), where
//!
//! | estimand | treated | control |
//! |---|---|---|
//! | ATE | $-(1 - e)$ | $e$ |
//! | ATT | $0$ | $1$ |
//! | ATC | $-1$ | $0$ |
//! | ATO | $-e$ | $1 - e$ |
//! | ATM | $-1$ if $e > 1/2$, else $0$ | $1$ if $e < 1/2$, else $0$ |
//!
//! the cut-off $\alpha$ of the optimal subset and the $1/2$ of the ATM taken
//! as fixed, and $\kappa_i = 0$ outside the subset. This is the M-estimation
//! variance of `WeightIt::glm_weightit` (`vcov = "asympt"`) and of
//! `PSweight` \[5\].
//!
//! # Edge cases
//!
//! A treatment that is not 0 or 1, an arm without persons of positive weight,
//! an aliased column of the design, and a fitted propensity within
//! $10\varepsilon$ of 0 or 1, where a weight is infinite or the model is
//! separated, are errors. A model that does not converge is refused unless
//! the policy accepts it. A weight that is large without the propensity
//! reaching 0 or 1 is not an error and shows in the summary. The weights are
//! not truncated.
//!
//! # References
//!
//! 1. Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity
//!    score weighting. J Am Stat Assoc. 2018;113(521):390-400.
//! 2. Li L, Greene T. A weighting analogue to pair matching in propensity
//!    score analysis. Int J Biostat. 2013;9(2):215-34.
//! 3. Crump RK, Hotz VJ, Imbens GW, Mitnik OA. Dealing with limited overlap
//!    in estimation of average treatment effects. Biometrika.
//!    2009;96(1):187-99.
//! 4. Robins JM, Hernan MA, Brumback B. Marginal structural models and
//!    causal inference in epidemiology. Epidemiology. 2000;11(5):550-60.
//! 5. Zhou T, Tong G, Li F, Thomas LE, Li F. PSweight: an R package for
//!    propensity score weighting analysis. R J. 2022;14(1):282-300.

use epistat_core::Missing;
use epistat_core::{
    CaseWeights, CodeOrder, Coefficients, Diagnostics, Estimand, Estimator, FitError, FitPolicy,
    Fitted, Glance, InputError, Level, Matrix, Table, Tidy, VarianceKind, WeightKind, Weights,
};
use epistat_linalg::Mat;
use epistat_linalg::design::{Intercept, Terms};

use crate::bind::{self, Roles};
use crate::{ConvergenceRule, Error, Glm, GlmData, GlmFit, Link};

/// The subset of the population the weights of the ATE are restricted to,
/// the persons whose propensity is in $[\alpha, 1 - \alpha]$.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum OptimalSubset {
    /// The cut-off of Crump et al., as `WeightIt` finds it with
    /// `estimand = "ATOS"`.
    #[default]
    Crump,
    /// A cut-off in $[0, 0.5)$.
    Alpha(f64),
}

pub use epistat_core::propensity::Stabilisation;

/// The summary of the weights of one arm, as `summary.weightit` reports it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightSummary {
    n: usize,
    sum: f64,
    min: f64,
    max: f64,
    mean: f64,
    coefficient_of_variation: Option<f64>,
    effective_sample_size: f64,
}

impl WeightSummary {
    /// The number of weights.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The sum of the weights.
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

    /// The mean weight.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// The standard deviation, with divisor $n - 1$, over the mean. `None`
    /// for fewer than two weights.
    #[must_use]
    pub const fn coefficient_of_variation(&self) -> Option<f64> {
        self.coefficient_of_variation
    }

    /// Kish's effective sample size $(\sum w)^2 / \sum w^2$.
    #[must_use]
    pub const fn effective_sample_size(&self) -> f64 {
        self.effective_sample_size
    }
}

impl WeightSummary {
    /// The summary of `weights`, `None` when there are none. The sums are
    /// compensated and added in the order given.
    #[must_use]
    pub fn new(weights: impl IntoIterator<Item = f64>) -> Option<Self> {
        let weights: Vec<f64> = weights.into_iter().collect();
        let n = weights.len();
        if n == 0 {
            return None;
        }
        let sum = epistat_stats::sum::compensated(weights.iter().copied());
        let sum_sq = epistat_stats::sum::compensated(weights.iter().map(|w| w * w));
        let mean = sum / n as f64;
        let coefficient_of_variation = (n > 1).then(|| {
            let ss =
                epistat_stats::sum::compensated(weights.iter().map(|w| (w - mean) * (w - mean)));
            (ss / (n - 1) as f64).sqrt() / mean
        });
        Some(Self {
            n,
            sum,
            min: weights.iter().copied().fold(f64::INFINITY, f64::min),
            max: weights.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            mean,
            coefficient_of_variation,
            effective_sample_size: sum * sum / sum_sq,
        })
    }
}

epistat_core::spec! {
    /// Inverse probability of treatment weights from a logistic propensity
    /// model, as `WeightIt::weightit(method = "glm")`: the treatment and
    /// case weights by name, the covariates as terms, and the estimand.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Propensity {
        optional {
            /// The covariates of the propensity model.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The population the weights refer to.
            estimand / get_estimand: Estimand = Estimand::Ate, r "estimand";
            /// Whether the weights of the ATE are stabilised.
            stabilisation / get_stabilisation: Stabilisation = Stabilisation::None, r "stabilize";
            /// When the iteration of the propensity model stops.
            convergence / get_convergence: ConvergenceRule =
                ConvergenceRule::DevianceAndCoefficients(1e-10), r _;
            /// What the propensity model accepts of a result it flags.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the propensity model's table.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the treatment, a bool or 0 and 1.
            treatment / get_treatment: String as into, r "formula";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "s.weights";
            /// Restricts the weights of the ATE to an optimal subset.
            optimal_subset / get_optimal_subset: OptimalSubset, r "estimand";
        }
    }
}

impl Default for Propensity {
    fn default() -> Self {
        Self::new()
    }
}

/// The weights of a propensity model, and what the variance of an outcome
/// estimate fitted with them needs.
#[derive(Clone, Debug)]
pub struct PropensityWeights {
    estimand: Estimand,
    stabilisation: Stabilisation,
    weights: Vec<f64>,
    propensity: Vec<f64>,
    kappa: Vec<f64>,
    marginal: Option<f64>,
    cutoff: Option<f64>,
    treated: Option<WeightSummary>,
    control: Option<WeightSummary>,
    treatment: Vec<bool>,
    case_weights: Option<Vec<f64>>,
    weight_kind: WeightKind,
    design: Mat<f64>,
    model: GlmFit,
    /// The rows of the table the persons are, when rows with a null were
    /// left out.
    rows: Option<Vec<usize>>,
}

impl Propensity {
    /// Fits the propensity model to `data`, the treatment and case weights
    /// read from the columns the specification names and the design built
    /// from its terms with an intercept, and weights the persons.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the weights when the model did not
    /// converge and the policy does not accept it; [`FitError::Failed`] with
    /// the errors of reading the roles and building the design, as in
    /// [`Glm::fit`], and of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> Result<PropensityWeights, FitError<PropensityWeights, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<PropensityWeights, FitError<PropensityWeights, Error>> {
        let treatment = self
            .treatment
            .as_deref()
            .ok_or(Error::from(InputError::RoleNotSet { role: "treatment" }))?;
        let roles = Roles {
            outcome: Some(treatment),
            weights: self.weights.as_ref(),
            offset: None,
            exposure: None,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            terms: &self.terms,
            intercept: Intercept::Included,
        };
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let view = bind::view(&bound, &names, None)?;
        bind::finish(self.fit_data(&view), |mut weights| {
            weights.model.coding = Some(bound.design.coding().clone());
            kept.record(&mut weights.model.diagnostics);
            weights.rows = kept.positions().map(<[usize]>::to_vec);
            Ok(weights)
        })
    }

    /// Fits the propensity model of the treatment, the response of `data` in
    /// 0 and 1, on its design, with its case weights, and weights the
    /// persons: the engine of [`fit`](Self::fit). The specification's roles
    /// and terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the weights when the model did not
    /// converge and the policy does not accept it. [`FitError::Failed`] with
    /// [`Error::Response`] for a treatment other than 0 and 1;
    /// [`Error::Invalid`] for an arm without persons of positive weight, an
    /// optimal subset or stabilisation with an estimand other than the ATE,
    /// and an estimand without weights here; [`Error::Input`] for a cut-off
    /// outside $[0, 0.5)$; [`Error::Aliased`] for an aliased column;
    /// [`Error::Undefined`] for a fitted propensity within $10\varepsilon$ of
    /// 0 or 1; and the errors of [`Glm::fit_data`].
    #[expect(clippy::float_cmp, reason = "a treatment indicator is exactly 0 or 1")]
    pub fn fit_data(
        &self,
        data: &GlmData<'_>,
    ) -> Result<PropensityWeights, FitError<PropensityWeights, Error>> {
        self.check()?;
        let y = data.y();
        if let Some((row, &value)) = y.iter().enumerate().find(|&(_, &v)| v != 0.0 && v != 1.0) {
            return Err(Error::Response { row, value }.into());
        }
        let treatment: Vec<bool> = y.iter().map(|&v| v == 1.0).collect();
        let s = data.weights();
        let positive = |arm: bool| {
            treatment
                .iter()
                .enumerate()
                .any(|(i, &a)| a == arm && s.is_none_or(|s| s[i] > 0.0))
        };
        if !(positive(true) && positive(false)) {
            return Err(Error::Invalid("an arm without persons of positive weight").into());
        }
        let model = Glm::binomial(Link::Logit)
            .convergence(self.convergence)
            .policy(self.policy)
            .level(self.level)
            .fit_data(data);
        bind::finish(model, |model| self.weigh(model, &treatment, data))
    }

    /// The checks of the options.
    fn check(&self) -> Result<(), Error> {
        if let Some(OptimalSubset::Alpha(alpha)) = self.optimal_subset
            && !(0.0..0.5).contains(&alpha)
        {
            return Err(InputError::Domain {
                what: "the cut-off of the optimal subset",
                value: alpha,
                domain: "[0, 0.5)",
                row: None,
            }
            .into());
        }
        if self.estimand != Estimand::Ate
            && (self.optimal_subset.is_some() || self.stabilisation != Stabilisation::None)
        {
            return Err(Error::Invalid(
                "an optimal subset or stabilisation with an estimand other than the ATE",
            ));
        }
        if !matches!(
            self.estimand,
            Estimand::Ate | Estimand::Att | Estimand::Atc | Estimand::Ato | Estimand::Atm
        ) {
            return Err(Error::Invalid(
                "an estimand other than the ATE, ATT, ATC, ATO and ATM",
            ));
        }
        Ok(())
    }

    /// The weights from the fitted model.
    fn weigh(
        &self,
        model: GlmFit,
        treatment: &[bool],
        data: &GlmData<'_>,
    ) -> Result<PropensityWeights, Error> {
        let x = data.x();
        if let Some(column) = model.estimates().iter().position(Option::is_none) {
            return Err(Error::Aliased { column });
        }
        let propensity = model.fitted().to_vec();
        let eps = 10.0 * f64::EPSILON;
        if propensity.iter().any(|&e| !(e >= eps && e <= 1.0 - eps)) {
            return Err(Error::Undefined(
                "a fitted propensity at 0 or 1, where a weight is infinite",
            ));
        }
        let s = data.weights();
        let marginal = (self.stabilisation == Stabilisation::Marginal).then(|| {
            let ones = || core::iter::repeat_n(1.0, treatment.len());
            let weight = |i: usize| s.map_or(1.0, |s| s[i]);
            let total = match s {
                Some(s) => epistat_stats::sum::compensated(s.iter().copied()),
                None => epistat_stats::sum::compensated(ones()),
            };
            let treated = epistat_stats::sum::compensated(
                (0..treatment.len()).filter(|&i| treatment[i]).map(weight),
            );
            treated / total
        });
        let cutoff = self.optimal_subset.map(|subset| match subset {
            OptimalSubset::Alpha(alpha) => alpha,
            OptimalSubset::Crump => crump_alpha(&propensity),
        });
        let (weights, kappa): (Vec<f64>, Vec<f64>) = treatment
            .iter()
            .zip(&propensity)
            .map(|(&a, &e)| {
                let outside = cutoff.is_some_and(|alpha| e < alpha || e > 1.0 - alpha);
                let (w, k) = if outside {
                    (0.0, 0.0)
                } else {
                    weight(self.estimand, a, e)
                };
                match marginal {
                    Some(pi) if a => (pi * w, k),
                    Some(pi) => ((1.0 - pi) * w, k),
                    None => (w, k),
                }
            })
            .unzip();
        let summary = |arm: bool| {
            WeightSummary::new(
                weights
                    .iter()
                    .zip(treatment)
                    .filter(|&(_, &a)| a == arm)
                    .map(|(&w, _)| w),
            )
        };
        Ok(PropensityWeights {
            estimand: self.estimand,
            stabilisation: self.stabilisation,
            treated: summary(true),
            control: summary(false),
            weights,
            propensity,
            kappa,
            marginal,
            cutoff,
            treatment: treatment.to_vec(),
            case_weights: s.map(<[f64]>::to_vec),
            weight_kind: data.weight_kind(),
            design: x.to_owned(),
            model,
            rows: None,
        })
    }
}

impl Estimator for Propensity {
    type Fit = PropensityWeights;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> Result<PropensityWeights, FitError<PropensityWeights, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<PropensityWeights, FitError<PropensityWeights, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// The weight of a person in arm `treated` with propensity `e` for the
/// estimand, and $\kappa$ with $\partial \log w / \partial \gamma = \kappa z$.
/// The estimand is one of those [`Propensity::check`] lets through.
#[expect(
    clippy::match_same_arms,
    reason = "matching weights equal the ATC weights where e > 0.5 but are another estimand"
)]
fn weight(estimand: Estimand, treated: bool, e: f64) -> (f64, f64) {
    match (estimand, treated) {
        (Estimand::Att, true) | (Estimand::Atc, false) => (1.0, 0.0),
        (Estimand::Att, false) => (e / (1.0 - e), 1.0),
        (Estimand::Atc, true) => ((1.0 - e) / e, -1.0),
        (Estimand::Ato, true) => (1.0 - e, -e),
        (Estimand::Ato, false) => (e, 1.0 - e),
        (Estimand::Atm, true) if e > 0.5 => ((1.0 - e) / e, -1.0),
        (Estimand::Atm, false) if e < 0.5 => (e / (1.0 - e), 1.0),
        (Estimand::Atm, _) => (1.0, 0.0),
        (_, true) => (1.0 / e, -(1.0 - e)),
        (_, false) => (1.0 / (1.0 - e), e),
    }
}

/// The cut-off of Crump et al. as `WeightIt` finds it, 0 if none qualifies.
fn crump_alpha(propensity: &[f64]) -> f64 {
    let n = propensity.len();
    let mut sorted: Vec<f64> = propensity
        .iter()
        .copied()
        .chain(propensity.iter().map(|&p| 1.0 - p))
        .collect();
    sorted.sort_by(f64::total_cmp);
    // `z` ascending with the suffix sums of `1 / z`.
    let mut z: Vec<f64> = propensity.iter().map(|&p| p * (1.0 - p)).collect();
    z.sort_by(f64::total_cmp);
    let mut suffix = vec![0.0; n + 1];
    for i in (0..n).rev() {
        suffix[i] = suffix[i + 1] + 1.0 / z[i];
    }
    let below = propensity.iter().filter(|&&p| p < 0.5).count();
    for i in 0..below {
        if i > 0 && (sorted[i] - sorted[i - 1]).abs() < 1e-8 {
            continue;
        }
        let alpha = sorted[i];
        let a = alpha * (1.0 - alpha);
        let first = z.partition_point(|&v| v < a);
        let count = (n - first) as f64;
        if count > 0.0 && 2.0 * a * suffix[first] / count >= 1.0 {
            return alpha;
        }
    }
    0.0
}

impl PropensityWeights {
    /// The population the weights refer to.
    #[must_use]
    pub const fn estimand(&self) -> Estimand {
        self.estimand
    }

    /// Whether the weights are stabilised.
    #[must_use]
    pub const fn stabilisation(&self) -> Stabilisation {
        self.stabilisation
    }

    /// The rows of the table the persons are, in order, when the
    /// specification's [`Missing::DropRows`] left rows with a null out;
    /// `None` when every row is a person.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }

    /// The weight of each person, to be multiplied with the case weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The fitted propensity of each person.
    #[must_use]
    pub fn propensity(&self) -> &[f64] {
        &self.propensity
    }

    /// Whether each person is treated.
    #[must_use]
    pub fn treatment(&self) -> &[bool] {
        &self.treatment
    }

    /// The case weights of the propensity model, `None` for none.
    #[must_use]
    pub fn case_weights(&self) -> Option<&[f64]> {
        self.case_weights.as_deref()
    }

    /// The share treated that stabilised weights multiply by, `None` for
    /// weights that are not stabilised.
    #[must_use]
    pub const fn marginal(&self) -> Option<f64> {
        self.marginal
    }

    /// The cut-off $\alpha$ of the optimal subset, `None` without one.
    #[must_use]
    pub const fn cutoff(&self) -> Option<f64> {
        self.cutoff
    }

    /// The summary of the weights of the treated, `None` when there are
    /// none.
    #[must_use]
    pub const fn treated(&self) -> Option<WeightSummary> {
        self.treated
    }

    /// The summary of the weights of the controls.
    #[must_use]
    pub const fn control(&self) -> Option<WeightSummary> {
        self.control
    }

    /// The fit of the propensity model.
    #[must_use]
    pub const fn model(&self) -> &GlmFit {
        &self.model
    }

    /// The design of the propensity model, one row per person.
    #[must_use]
    pub fn design(&self) -> epistat_linalg::MatRef<'_, f64> {
        self.design.as_ref()
    }

    /// $\kappa_i$ of the module, with
    /// $\partial \log w_i / \partial \gamma = \kappa_i z_i$.
    #[must_use]
    pub fn kappa(&self) -> &[f64] {
        &self.kappa
    }

    /// $\partial \log w_i / \partial \gamma^\top$, $n \times q$: row $i$ is
    /// $\kappa_i z_i$.
    #[must_use]
    pub fn log_weight_derivative(&self) -> Mat<f64> {
        Mat::from_fn(self.design.nrows(), self.design.ncols(), |i, j| {
            self.kappa[i] * self.design[(i, j)]
        })
    }

    /// The influence $\phi_i$ of each person on $\hat\gamma$, $n \times q$,
    /// as [`GlmFit::influence_functions`].
    ///
    /// # Errors
    ///
    /// Those of [`GlmFit::influence_functions`].
    pub fn influence(&self) -> Result<Matrix, Error> {
        let y: Vec<f64> = self
            .treatment
            .iter()
            .map(|&a| f64::from(u8::from(a)))
            .collect();
        let mut builder = GlmData::builder(self.design.as_ref(), &y);
        if let Some(s) = &self.case_weights {
            builder = builder.weights(CaseWeights::of_kind(s, self.weight_kind)?);
        }
        self.model.influence_functions_data(&builder.build()?)
    }
}

/// The coefficients of the propensity model.
impl Tidy for PropensityWeights {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        self.model.coefficients(level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.model.default_variance()
    }

    fn level(&self) -> Level {
        self.model.level()
    }
}

impl Fitted for PropensityWeights {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        Fitted::diagnostics(&self.model)
    }

    fn glance(&self) -> Glance {
        Fitted::glance(&self.model)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for PropensityWeights {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "Propensity model of the treatment", f)
    }
}
