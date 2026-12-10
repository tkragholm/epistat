//! Targeted maximum likelihood estimation for binary and bounded continuous
//! outcomes, as the R package `tmle` does it. The risk by a time with right
//! censoring, in discrete time, is in [`survival`]. Cross-validated TMLE, on
//! predictions from models fitted outside each person's fold, is
//! [`Tmle::fit_cross_validated`].
//!
//! # Algorithm
//!
//! With treatment $A$, outcome $Y$, the outcome regressions
//! $Q_a(x) = \mathbb{E}[Y \mid A = a, X = x]$ and the propensity score
//! $g(x) = \Pr(A = 1 \mid X = x)$, the estimator starts from the predictions of
//! the two models and moves the outcome predictions along a path chosen so
//! that the efficient influence function of the target has mean 0 at the end.
//! The estimate is then the mean of the moved predictions, a plug-in, and
//! stays inside the range of the outcome.
//!
//! Scale. The outcome is mapped to $[0, 1]$ by $Y^\ast = (Y - l) / (u - l)$,
//! with $[l, u]$ the observed range of $Y$ ([`OutcomeRange::Observed`], as
//! `tmle`) or a known one ([`OutcomeRange::Known`]), and so are the
//! predictions, which are then bounded to $[\delta, 1 - \delta]$ with
//! $\delta$ = [`Tmle::outcome_bound`] ($1 - \alpha$ of `tmle`, by default
//! 0.0005). A binary outcome has $l = 0$ and $u = 1$. Estimates and influences
//! are mapped back by $u - l$.
//!
//! Propensity bound. With the truncation bounds $[b_l, b_u]$ of
//! [`Tmle::propensity_rule`], $g_1 = \max(g, b_l)$ and
//! $g_0 = \max(1 - g, 1 - b_u)$, as `tmle`'s `gbound`, with $b = b_l$ for both
//! when the bounds are symmetric about 1/2 ($b_u = 1 - b_l$). `tmle`'s
//! default is $b = 5 / (\sqrt{n} \log n)$, here [`default_propensity_bound`];
//! the default here is no bound, so a comparison with `tmle` at its defaults
//! sets `PropensityRule::truncate_symmetric(default_propensity_bound(n)?)`.
//! Trimming is refused.
//!
//! Predictions. For a binary outcome, every outcome 0 or 1, the predictions
//! given to [`Tmle::fit_predictions`] are probabilities, and one outside $[0, 1]$, such as a log
//! odds or a percent, is refused rather than moved into the range. Predictions
//! of a continuous outcome outside its range are bounded with the others, as
//! `tmle` bounds them by its `Qbounds`.
//!
//! The effect in the population ([`Estimand::Ate`]). Logistic fluctuation with
//! the two clever covariates $H_0 = (1 - A) / g_0$ and $H_1 = A / g_1$, a
//! logistic fit with offset and case weights:
//!
//! $$
//! \begin{aligned}
//! \operatorname{logit} Q^\ast(A, x) &= \operatorname{logit} Q(A, x) + \epsilon_0 H_0 + \epsilon_1 H_1 \cr
//! \operatorname{logit} Q^\ast_1(x) &= \operatorname{logit} Q_1(x) + \epsilon_1 / g_1 \cr
//! \operatorname{logit} Q^\ast_0(x) &= \operatorname{logit} Q_0(x) + \epsilon_0 / g_0 \cr
//! \hat\theta_a &= \textstyle\sum w Q^\ast_a / \sum w \cr
//! \mathrm{IF}_ {1,i} &= w_i \bigl[ A_i / g_{1,i} \thinspace (Y_i - Q^\ast_{1,i}) + Q^\ast_{1,i} - \hat\theta_1 \bigr] / \textstyle\sum w \cr
//! \mathrm{IF}_ {0,i} &= w_i \bigl[ (1 - A_i) / g_{0,i} \thinspace (Y_i - Q^\ast_{0,i}) + Q^\ast_{0,i} - \hat\theta_0 \bigr] / \textstyle\sum w
//! \end{aligned}
//! $$
//!
//! The fit of $(\epsilon_0, \epsilon_1)$ solves the score equations
//! $\sum w H_a (Y^\ast - Q^\ast) = 0$, which are the means of the augmentation
//! terms, so the plug-in equals the augmented estimator of [`crate::aipw`] at
//! $Q^\ast$. The two covariates target each mean separately; the single
//! covariate $H_1 - H_0$ would target the difference only. The fit stops at
//! R's `glm` rule, so the equations hold to its tolerance, which
//! [`TmleFit::score`] reports.
//!
//! Solving the score equations. No person has both covariates, so the fit
//! is two separate one-coefficient fits, and each arm's score
//! $U_a(\epsilon_a) = \sum w H_a (Y^\ast - \operatorname{expit}(\operatorname{logit} Q_a + \epsilon_a H_a))$
//! falls in $\epsilon_a$. When the clever covariates run into the hundreds, as
//! under poor overlap, the iteratively reweighted least squares of the
//! logistic fit can fail to converge, or stop by its deviance rule far from
//! the root with a coefficient that sends the arm's predictions to 0 or 1. So
//! each arm's score is checked after the fit against the tolerance
//!
//! $$
//! \begin{aligned}
//! \lvert S_a \rvert &\le \max\Bigl( \frac{\mathrm{se}_ a}{\sqrt{n} \log n}, \thinspace n \epsilon_{\text{mach}} \frac{\sum \lvert w H_a (Y^\ast - Q^\ast_a) \rvert}{\sum w} \Bigr), \cr
//! S_a &= \textstyle\sum w H_a (Y^\ast - Q^\ast_a) / \sum w, \cr
//! \mathrm{se}_ a &= \sqrt{\textstyle\sum_i \mathrm{IF}_ {a,i}^2},
//! \end{aligned}
//! $$
//!
//! with $\mathrm{IF}_ a$ the influence function below on the scale of
//! $Y^\ast$. The first term is the rule of `survtmle` and `tmle3` for an
//! equation that is solved well enough not to move the estimate against its
//! standard error; the second is the rounding of the sum, below which no
//! solution can go. Where the fit did not converge, or an arm's score is above
//! the tolerance, the arm's coefficient is the root of its equation, bracketed
//! by stepping out from 0 and located by the ITP method
//! ([`TmleFit::fluctuation_root`]). The root solves the equation to the
//! rounding of the score, and a root that still misses the tolerance is an
//! error, so no reported fluctuation leaves its score away from 0.
//!
//! The weighted fluctuation ([`Fluctuation::Weighted`]), the targeting step
//! of `ltmle`, moves each arm by an intercept fitted with the clever
//! covariate as a case weight:
//!
//! $$
//! \operatorname{logit} Q^\ast_a(x) = \operatorname{logit} Q_a(x) + \epsilon_a,
//! \qquad \sum_{A = a} w H_a (Y^\ast - Q^\ast_a) = 0,
//! $$
//!
//! the same score equation as the covariate form, so the plug-in equals the
//! augmented estimator at $Q^\ast$ and keeps its double robustness and its
//! influence function. Every person's prediction moves by the same amount on
//! the logit scale, where the covariate form moves a person with a large
//! clever covariate the most, which makes it steadier under poor overlap
//! (Robins et al. 2007). Each $\epsilon_a$ is the bracketed root above.
//!
//! The effect on the treated ([`Estimand::Att`]). The one-step estimator of van der
//! Laan and Gruber (2016) along the universal least favourable path, which moves
//! both $Q$ and $g$ in steps of size $h$ ([`Tmle::step`]), as `tmle`'s
//! `oneStepATT`. With $q = \operatorname{mean}(w A)$, the target is
//! $\psi = \operatorname{mean}(w (Q_1 - Q_0) g_1) / q$ and the efficient
//! influence function
//! $\mathrm{IC} = w [ (A - (1 - A) g_1 / g_0)(Y^\ast - Q(A)) + A (Q_1 - Q_0 - \psi) ] / q$.
//! The sign of $h$ is that of $-\operatorname{mean}(q \thinspace \mathrm{IC})$.
//! Each step is
//!
//! $$
//! \begin{aligned}
//! \operatorname{logit} g &\leftarrow \operatorname{logit} g - h (Q_1 - Q_0 - \psi^{\prime}) \cr
//! \operatorname{logit} Q(A) &\leftarrow \operatorname{logit} Q(A) - h \bigl(A - (1 - A) g / (1 - g)\bigr) \cr
//! \operatorname{logit} Q_0 &\leftarrow \operatorname{logit} Q_0 + h g / (1 - g) \cr
//! \operatorname{logit} Q_1 &\leftarrow \operatorname{logit} Q_1 - h
//! \end{aligned}
//! $$
//!
//! with $Q$ bounded to $[\delta, 1 - \delta]$ and $g_1$, $g_0$ bounded below by
//! $b$ after the step, and $\psi^{\prime}$ the target two steps back (one step
//! back at the first step), as `tmle` computes it. The steps continue while
//! the loss
//! $-\operatorname{mean}(w [Y^\ast \log Q(A) + (1 - Y^\ast) \log(1 - Q(A)) + A \log g_1 + (1 - A) \log g_0])$
//! falls; the estimate is the one before the first step that does not lower
//! it. At most $\max(1000, 2 / h)$ steps are taken. As $h$ goes to 0 the mean
//! of $\mathrm{IC}$ at the estimate ([`TmleFit::score`]) tends to
//! $\psi (q - \operatorname{mean}(w g_1)) / q$ and not to 0: the derivative of
//! the loss along the path has $(A - g)(Q_1 - Q_0 - \psi)$ where $\mathrm{IC}$
//! has $A (Q_1 - Q_0 - \psi)$, and the plug-in divides by $q$ and not by the
//! mean of the moved $g$. The remainder is of the order of the movement
//! of $g$; it is `tmle`'s estimator and is kept for agreement with it. The
//! effect on the controls ([`Estimand::Atc`]) is minus the effect on the
//! treated with the roles of the arms swapped. The influence of the difference
//! is $\mathrm{IC} \thinspace (u - l)$ per person over the $m$ persons used.
//! The mean of the treated arm is the weighted mean of $Y$ among the treated,
//! and that of the other arm is it minus the effect, with the influences that
//! follow (for the controls the other way round).
//!
//! Support of the effect on the treated. With
//! [`Support::Restrict`], as `tmle`: the controls whose propensity is
//! below the smallest of the treated are left out of the effect on the treated,
//! and the treated above the largest of the controls out of the effect on the
//! controls, when more than 10 controls and more than 10 treated remain in those
//! two sets. The propensity of the persons used is then recalibrated: when at
//! least 90 percent of the arm that loses persons remain, by the intercept $c$ of
//! an unweighted logistic regression of $A$ with offset $\operatorname{logit} g$
//! among them, $\operatorname{logit} g \leftarrow c + \operatorname{logit} g$.
//! Otherwise `tmle` refits its learners on the covariates and $g$ among them,
//! which [`Tmle::fit`] does with a logistic model on the propensity design and
//! $g$, and [`Tmle::fit_predictions`], which has no covariates, with the
//! intercept as above. Case weights are rescaled to mean 1 among the persons
//! used.
//!
//! # Variance
//!
//! The variance of the efficient influence function with the fitted models
//! taken as given, from [`TmleFit::influence`]: the influences of the rows of a
//! cluster summed first, centred, with the factor $G / (G - 1)$ for $G$
//! clusters (`ClusterRule::SmallSample`), every person used its own cluster
//! when there are none. The rule is `tmle`'s, whose `var.psi` is
//! `var(IC) / n.id` with R's $n - 1$ divisor. Without clusters this is
//! $\operatorname{var}(n \thinspace \mathrm{IF}) / n$ over the persons used.
//! With clusters `tmle` reports the variance of the cluster means of
//! $n \thinspace \mathrm{IF}$ over $G$, the same for clusters of equal size and
//! different for clusters of unequal size by the weighting of the clusters.
//! The ratio $r = \hat\theta_1 / \hat\theta_0$ has the delta-method influence
//! $(\mathrm{IF}_ 1 - r \thinspace \mathrm{IF}_ 0) / \hat\theta_0$.
//! Clusters without a person used do not count. For the one-step path the
//! influence function does not have mean 0 (see [`TmleFit::score`]), and the
//! centring removes its mean.
//!
//! This variance takes the predictions as given. It is right when both models
//! are right, since the targeted estimator is then efficient and the models'
//! estimation adds nothing to first order, and for predictions from
//! cross-fitting or from data other than the sample. When one of two models
//! fitted to the same data is wrong, the estimate stays consistent but this
//! variance can be too small or too large. For the effect in the population
//! [`Tmle::fit`] then offers [`Variance::Stacked`]: the score equations of the
//! propensity and outcome models are stacked under the fluctuation's equations
//! and the means', and the influence of a person is that of the whole stack by
//! M-estimation, valid when either model is right. The derivation is in the
//! `stacked` module's documentation. Its influences are summed within clusters
//! by the same rule. The two agree when both models are right, up to terms
//! that vanish with `n`.
//!
//! [`TmleFit::initial`] is the plug-in estimate from the predictions before
//! targeting: the weighted means of the bounded predictions for the effect in
//! the population, and the target $\psi$ at the start of the one-step path for
//! the effect on an arm.
//!
//! # Edge cases
//!
//! A propensity of 0 or 1 or outside the open interval, an outcome outside a
//! known range, an outcome with one value under the observed range, a group
//! without persons of positive weight, a fluctuation whose fit is not used and
//! whose score equation has no finite root (every outcome of the arm at the
//! same end of the range) and a one-step path that reaches its step limit
//! while the loss still falls are errors. A fluctuation coefficient that the
//! logistic fit reports as aliased while its clever covariate is not 0 for
//! every person of positive weight is the root of its equation. When the
//! covariate is 0 for every such person, any coefficient solves the score
//! equation and the coefficient is 0. The ratio is `None` when the
//! mean of the controls is 0. The targeted predictions of persons left out by
//! the support rule are `None`.
//!
//! # References
//!
//! 1. van der Laan MJ, Rubin D. Targeted maximum likelihood learning. Int J
//!    Biostat. 2006;2(1):Article 11.
//! 2. Gruber S, van der Laan MJ. A targeted maximum likelihood estimator of a
//!    causal effect on a bounded continuous outcome. Int J Biostat.
//!    2010;6(1):Article 26.
//! 3. Gruber S, van der Laan MJ. tmle: An R package for targeted maximum
//!    likelihood estimation. J Stat Softw. 2012;51(13):1-35.
//! 4. van der Laan MJ, Gruber S. One-step targeted minimum loss-based estimation
//!    based on universal least favorable one-dimensional submodels. Int J
//!    Biostat. 2016;12(1):351-78.
//! 5. Schuler MS, Rose S. Targeted maximum likelihood estimation for causal
//!    inference in observational studies. Am J Epidemiol. 2017;185(1):65-73.
//! 6. Robins J, Sued M, Lei-Gomez Q, Rotnitzky A. Comment: Performance of
//!    double-robust estimators when "inverse probability" weights are highly
//!    variable. Stat Sci. 2007;22(4):544-59.
//! 7. Lendle SD, Schwab J, Petersen ML, van der Laan MJ. ltmle: An R package
//!    implementing targeted minimum loss-based estimation for longitudinal
//!    data. J Stat Softw. 2017;81(1):1-21.

mod cross_validated;
pub(crate) mod fluctuation;
mod stacked;
pub mod survival;

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Coefficients, Contrast, Covariance, Diagnostics, Estimand,
    Estimate, Estimator, FitError, FitPolicy, Fitted, Glance, Level, Missing, OpenProbability,
    Probability, Table, Tidy, VarianceKind, Weights,
};
use epistat_glm::{Family, Glm, GlmFit, Link};
use epistat_inference::{ClusterRule, Influence};
use epistat_kernels::math;
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};
use epistat_stats::weighted::ProbabilityBounds;

use crate::aipw::{AipwInput, GlmInput, Variance, fit_and_predict_data, fitted_mean};
use crate::bind::Roles;
use crate::choices::{PredictionRange, PropensityRule, Support};
use crate::error::{Error, Model, Result, domain, domain_at, empty};
use crate::shared::{
    binary_predictions, case_weights, check_arms, check_design, check_estimand, check_finite,
    check_intercept, check_len, check_separation, clusters, compensated, contrast_and_covariance,
    fit_glm, glm_data, influence, means_table, row_keys, step_policy,
};
use crate::stack::fit_influence;

/// The predictions of the models and the data of [`Tmle::fit_predictions`], the same as those of
/// [`crate::aipw::Aipw::fit_predictions`]. The predictions `mu1` and `mu0` are on the scale of the
/// outcome.
pub type TmleInput<'a> = AipwInput<'a>;

/// The range `[l, u]` that maps the outcome to `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum OutcomeRange {
    /// The smallest and largest outcome, as `tmle`.
    #[default]
    Observed,
    /// Limits known in advance, which every outcome must lie within.
    Known {
        /// The lower limit `l`.
        lower: f64,
        /// The upper limit `u`, above `l`.
        upper: f64,
    },
}

/// The bound $b = 5 / (\sqrt{n} \log n)$ of $g$ that `tmle` uses by default for
/// `n` persons, for [`PropensityRule::truncate_symmetric`].
///
/// # Errors
///
/// [`Error::Invalid`] when `b` is not in `(0, 0.5)`, as for fewer than 7
/// persons.
pub fn default_propensity_bound(n: usize) -> Result<OpenProbability> {
    let m = n as f64;
    let b = 5.0 / m.sqrt() / math::ln(m);
    if !(b > 0.0 && b < 0.5) {
        return Err(Error::invalid(
            "propensity_rule",
            "tmle's bound 5 / (sqrt(n) ln n) is not in (0, 0.5) for this number of persons",
        ));
    }
    OpenProbability::new(b).map_err(|_| domain("propensity_rule", b, "(0, 0.5)"))
}

/// The bounds `[lower, upper]` of a truncation, with `lower < upper`.
pub(crate) fn at_bounds(
    lower: OpenProbability,
    upper: OpenProbability,
) -> Result<ProbabilityBounds> {
    let (l, u) = (lower.value(), upper.value());
    if l >= u {
        return Err(domain("propensity_rule", u, "0 < lower < upper < 1"));
    }
    let probability = |p: f64| Probability::new(p).expect("an open probability is a probability");
    ProbabilityBounds::new(probability(l), probability(u))
        .map_err(|_| domain("propensity_rule", u, "0 < lower < upper < 1"))
}

/// The outcome model of [`Tmle::fit`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum OutcomeModel {
    /// One model with the treatment as a column after the design, the main-terms
    /// model of `tmle` with `Q.SL.library = "SL.glm"`.
    #[default]
    Pooled,
    /// One model in each arm, as [`crate::aipw::Aipw::fit`].
    ByArm,
}

epistat_core::spec! {
    /// Targeted maximum likelihood estimation, as R's `tmle`: the outcome,
    /// treatment, case weights and clusters by name, the terms of the
    /// outcome and propensity models, and the population of the estimate.
    ///
    /// [`fit`](Self::fit) fits the outcome model and a logistic propensity
    /// model, each with an intercept. [`fit_predictions`](Self::fit_predictions)
    /// takes the predictions of models fitted elsewhere, and
    /// [`fit_cross_validated`](Self::fit_cross_validated) out-of-fold
    /// predictions with their folds. A nuisance model that did not converge
    /// or whose classes the covariates separate is refused unless
    /// [`nuisance_policy`](Self::nuisance_policy) accepts it.
    ///
    /// ```
    /// use epistat_causal::tmle::Tmle;
    /// use epistat_causal::{Estimand, Family};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
    /// let treated: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
    /// let event: Vec<bool> = (0..n)
    ///     .map(|i| (i * 13) % 10 < 4 + usize::from(treated[i]) * 2)
    ///     .collect();
    /// let cohort = Table::builder()
    ///     .col("age", &age)
    ///     .col("statin", &treated)
    ///     .col("mace", &event)
    ///     .build()?;
    /// let x = Terms::new().numeric("age");
    /// let fit = Tmle::new(Estimand::Ate, Family::Binomial)
    ///     .outcome("mace")
    ///     .treatment("statin")
    ///     .terms(x)
    ///     .fit(&cohort)?;
    /// assert!(fit.difference().se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Tmle {
        required {
            /// The population the effect refers to: everyone, the treated or
            /// the controls, `tmle`'s `ATE`, `ATT` and `ATC`. Another estimand
            /// is refused at the fit.
            estimand / get_estimand: Estimand, r _;
            /// The family of the outcome model: binomial, or Gaussian for a
            /// bounded continuous outcome.
            family / get_family: Family, r "family";
        }
        optional {
            /// The covariates of both models, the outcome model and the
            /// logistic propensity model, unless
            /// [`outcome_terms`](Self::outcome_terms) or
            /// [`propensity_terms`](Self::propensity_terms) sets a model's
            /// own.
            terms / get_terms: Terms as into = Terms::new(), r "W";
            /// The form of the fitted outcome model: one model with the
            /// treatment as a column, as `tmle`, or one in each arm.
            outcome_model / get_outcome_model: OutcomeModel = OutcomeModel::Pooled, r _;
            /// The variance of a fit with fitted models: of the efficient
            /// influence function, or, for the effect in the population, of
            /// the models' estimating equations stacked with the estimator's.
            variance / get_variance: Variance = Variance::Efficient, r _;
            /// The range that maps the outcome to `[0, 1]`: the observed one,
            /// as `tmle`, or one known in advance.
            range / get_range: OutcomeRange = OutcomeRange::Observed, r _;
            /// The bounds of the propensity in the clever covariates, a
            /// truncation: none by default, where `tmle`'s is
            /// [`default_propensity_bound`]. Trimming is refused.
            propensity_rule / get_propensity_rule: PropensityRule = PropensityRule::None, r "gbound";
            /// The bound $\delta$ of the scaled outcome predictions, kept in
            /// $[\delta, 1 - \delta]$ with $0 < \delta < 0.5$; 0.0005, as
            /// `tmle`.
            outcome_bound / get_outcome_bound: f64 = 0.0005, r "alpha";
            /// The step $h$ of the one-step estimator of the effect on the
            /// treated or on the controls; 0.001, as `tmle`.
            step / get_step: f64 = 0.001, r _;
            /// The persons the effect on the treated or on the controls uses:
            /// those within the support of the other arm, as `tmle`, or all.
            support / get_support: Support = Support::Restrict, r _;
            /// What is done with a given prediction of a binary outcome
            /// outside `[0, 1]`: refused by default.
            predictions / get_predictions: PredictionRange = PredictionRange::Error, r _;
            /// The fluctuation of the effect in the population: with the
            /// clever covariates, as `tmle`, or weighted, as `ltmle`.
            fluctuation / get_fluctuation: Fluctuation = Fluctuation::Covariate, r _;
            /// What the outcome and propensity models accept of a fit they
            /// flag: non-convergence and separation are refused unless
            /// accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "Y";
            /// The column of the treatment: a bool, or 0 and 1.
            treatment / get_treatment: String as into, r "A";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r "obsWeights";
            /// The column of the clusters, whose influences are summed
            /// before the variance is formed.
            cluster / get_cluster: String as into, r "id";
            /// The covariates of the outcome model alone, in place of
            /// [`terms`](Self::terms).
            outcome_terms / get_outcome_terms: Terms as into, r "Q.SL.library";
            /// The covariates of the propensity model alone, in place of
            /// [`terms`](Self::terms).
            propensity_terms / get_propensity_terms: Terms as into, r "g.SL.library";
        }
    }
}

impl Tmle {
    /// The settings of the specification.
    fn settings(&self) -> Settings {
        Settings {
            estimand: self.estimand,
            level: self.level,
            range: self.range,
            propensity_rule: self.propensity_rule,
            outcome_bound: self.outcome_bound,
            step: self.step,
            restrict_support: self.support == Support::Restrict,
            clamp_predictions: self.predictions.clamps(),
            fluctuation: self.fluctuation,
            policy: self.nuisance_policy,
        }
    }

    /// `fit` with the specification and the diagnostics of a fit with
    /// fitted models, whose nuisance policy it records.
    fn finished(&self, mut fit: TmleFit, fitted_models: bool) -> TmleFit {
        let acceptances = if fitted_models {
            Acceptances::none().with_policy(self.nuisance_policy)
        } else {
            Acceptances::none()
        };
        fit.diagnostics = Diagnostics::new(acceptances);
        fit.spec = self.clone();
        fit
    }

    /// Fits the outcome and propensity models to `data`, the roles read from
    /// the columns the specification names and each design built from its
    /// terms with an intercept, and targets the estimate.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Unsupported`] for frequency weights; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<TmleFit, FitError<TmleFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<TmleFit, FitError<TmleFit, Error>> {
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            treatment: self.treatment.as_deref(),
            weights: self.weights.as_ref(),
            cluster: self.cluster.as_deref(),
            cluster_order: self.cluster_order,
            terms: vec![
                (
                    self.outcome_terms.as_ref().unwrap_or(&self.terms),
                    Model::Outcome,
                ),
                (
                    self.propensity_terms.as_ref().unwrap_or(&self.terms),
                    Model::Propensity,
                ),
            ],
            missing: self.missing,
        };
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let input = GlmInput {
            outcome: bound.outcome.values(),
            treatment: bound.treatment.values(),
            outcome_design: bound.designs[0].x(),
            propensity_design: bound.designs[1].x(),
            weight: bound.case_weights()?,
            cluster: bound.cluster(),
        };
        let mut fit = self.fit_data(&input)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The targeted estimator with generalised linear models fitted to
    /// `input`, the engine of [`fit`](Self::fit) for a caller that has built
    /// the designs and read the roles itself. The specification's roles and
    /// terms are not read.
    ///
    /// The outcome model is fitted to the scaled outcome $Y^\ast$, logistic for
    /// [`Family::Binomial`] and linear for [`Family::Gaussian`], as `tmle`
    /// with `Q.SL.library = "SL.glm"` and `cvQinit = FALSE`, in the form of
    /// [`outcome_model`](Self::outcome_model). Both designs need a constant
    /// column, the intercept. Both models get the case weights rescaled to
    /// mean 1.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`fit_predictions`](Self::fit_predictions); [`Error::Input`] for a
    /// design with another number of rows than the data, without columns or
    /// with a value that is not finite; [`Error::Invalid`] for a family
    /// other than the two above, a design without a constant column and
    /// [`Variance::Stacked`] with an estimand other than the effect in the
    /// population; [`Error::Aliased`] for a model that has an aliased
    /// column; [`Error::Separation`] for a propensity model whose fitted
    /// probabilities are numerically 0 or 1; [`Error::Fit`] for a model the
    /// nuisance policy refuses.
    pub fn fit_data(
        &self,
        input: &GlmInput<'_>,
    ) -> core::result::Result<TmleFit, FitError<TmleFit, Error>> {
        let fit = tmle_glm(
            input,
            self.family,
            self.outcome_model,
            self.variance,
            &self.settings(),
        )?;
        Ok(self.finished(fit, true))
    }

    /// The targeted estimator on the predictions of the outcome and
    /// propensity models in `input`, on the scale of the outcome. The
    /// specification's roles, terms, family and nuisance policy are not
    /// read.
    ///
    /// For a binary outcome the predictions are probabilities, and one
    /// outside `[0, 1]` is refused, unless
    /// [`predictions`](Self::predictions) moves it to the nearer bound.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons, a value that is not finite, a propensity outside
    /// `(0, 1)`, an outcome outside the known range, a prediction of a
    /// binary outcome outside `[0, 1]` unless it is clamped, and options
    /// outside their ranges; [`Error::Invalid`] for an outcome with one
    /// value and a group without persons of positive weight;
    /// [`Error::Infeasible`] for a fluctuation whose score equation has no
    /// finite root; [`Error::SearchFailed`] for a recalibration or a
    /// one-step path that does not converge.
    pub fn fit_predictions(
        &self,
        input: &AipwInput<'_>,
    ) -> core::result::Result<TmleFit, FitError<TmleFit, Error>> {
        let fit = tmle(input, &self.settings())?;
        Ok(self.finished(fit, false))
    }

    /// The cross-validated targeted estimator of the effect in the
    /// population on out-of-fold predictions, `fold` the fold of each person
    /// numbered from 0.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`fit_predictions`](Self::fit_predictions); [`Error::Input`] for
    /// `fold` without one entry per person; [`Error::Invalid`] for an
    /// estimand other than the ATE, fewer than two folds, a fold number
    /// without persons and a fold without persons of positive weight.
    pub fn fit_cross_validated(
        &self,
        input: &AipwInput<'_>,
        fold: &[usize],
    ) -> core::result::Result<TmleFit, FitError<TmleFit, Error>> {
        let fit = cross_validated::cv_tmle(input, fold, &self.settings())?;
        Ok(self.finished(fit, false))
    }
}

impl Estimator for Tmle {
    type Fit = TmleFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<TmleFit, FitError<TmleFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<TmleFit, FitError<TmleFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// The settings of the estimator a specification gives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Settings {
    pub estimand: Estimand,
    pub level: Level,
    pub range: OutcomeRange,
    pub propensity_rule: PropensityRule,
    pub outcome_bound: f64,
    pub step: f64,
    pub restrict_support: bool,
    pub clamp_predictions: bool,
    pub fluctuation: Fluctuation,
    pub policy: FitPolicy,
}

/// The fluctuation of the effect in the population.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Fluctuation {
    /// $\operatorname{logit} Q^\ast_a = \operatorname{logit} Q_a + \epsilon_a H_a$,
    /// a logistic fit with the clever covariates, as `tmle`.
    #[default]
    Covariate,
    /// $\operatorname{logit} Q^\ast_a = \operatorname{logit} Q_a + \epsilon_a$,
    /// an intercept fitted in each arm with the case weights $w H_a$, as
    /// `ltmle`.
    Weighted,
}

/// How the outcome predictions were moved.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Targeting {
    /// The logistic fluctuation of the effect in the population.
    Fluctuation {
        /// The coefficients `(e0, e1)` of the clever covariates of the controls
        /// and of the treated.
        epsilon: [f64; 2],
        /// The iterations of the logistic fit.
        iterations: usize,
    },
    /// The weighted fluctuation of the effect in the population.
    Weighted {
        /// The intercepts `(e0, e1)` of the controls and of the treated.
        epsilon: [f64; 2],
    },
    /// The one-step path of the effect on the treated or on the controls.
    OneStep {
        /// The number of steps to the estimate.
        steps: usize,
        /// Whether the propensity was recalibrated by the support rule.
        recalibrated: bool,
    },
}

/// A plug-in estimate of the two means without standard errors.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlugIn {
    mean1: f64,
    mean0: f64,
    difference: f64,
}

impl PlugIn {
    /// The mean (or risk) had everyone been treated.
    #[must_use]
    pub const fn mean1(&self) -> f64 {
        self.mean1
    }

    /// The mean (or risk) had no one been treated.
    #[must_use]
    pub const fn mean0(&self) -> f64 {
        self.mean0
    }

    /// `mean1 - mean0`.
    #[must_use]
    pub const fn difference(&self) -> f64 {
        self.difference
    }
}

impl PlugIn {
    pub(crate) fn new(mean1: f64, mean0: f64) -> Self {
        Self {
            mean1,
            mean0,
            difference: mean1 - mean0,
        }
    }
}

/// The result of a targeted estimator.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TmleFit {
    estimand: Estimand,
    contrast: Contrast,
    initial: PlugIn,
    influence: Influence,
    targeted1: Vec<Option<f64>>,
    targeted0: Vec<Option<f64>>,
    targeting: Targeting,
    fluctuation_root: [bool; 2],
    variance: Variance,
    score: f64,
    range: (f64, f64),
    propensity_bound: Option<ProbabilityBounds>,
    n_truncated: usize,
    n_used: usize,
    n_clamped: usize,
    covariance: Covariance,
    level: Level,
    diagnostics: Diagnostics,
    spec: Tmle,
    rows: Option<Vec<usize>>,
}

impl TmleFit {
    /// The population of the estimate.
    #[must_use]
    pub const fn estimand(&self) -> &Estimand {
        &self.estimand
    }

    /// The plug-in estimate from the predictions before targeting.
    #[must_use]
    pub const fn initial(&self) -> &PlugIn {
        &self.initial
    }

    /// The influence functions of `mean1` (column 0) and `mean0` (column 1) on
    /// the per-unit scale, over the persons used and keyed by their rows, with
    /// the rule `SmallSample`. Their `variance` with the clusters
    /// `Clusters::per_row(cluster)` (or none) reproduces the standard errors.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The targeted prediction $Q^\ast_1$ of each person on the scale of the
    /// outcome, `None` for persons not used.
    #[must_use]
    pub fn targeted1(&self) -> &[Option<f64>] {
        &self.targeted1
    }

    /// The targeted prediction $Q^\ast_0$ of each person.
    #[must_use]
    pub fn targeted0(&self) -> &[Option<f64>] {
        &self.targeted0
    }

    /// How the predictions were moved.
    #[must_use]
    pub const fn targeting(&self) -> &Targeting {
        &self.targeting
    }

    /// Whether the fluctuation coefficient of the controls (0) and of the
    /// treated (1) is the bracketed root of its score equation, taken where
    /// the logistic fit did not converge or left a score above the tolerance
    /// of the module documentation. False for the one-step path.
    #[must_use]
    pub const fn fluctuation_root(&self) -> &[bool; 2] {
        &self.fluctuation_root
    }

    /// The variance the standard errors are of.
    #[must_use]
    pub const fn variance(&self) -> &Variance {
        &self.variance
    }

    /// The mean of the efficient influence function of the difference at the
    /// targeted predictions, the mean of the combination `[1, -1]` of
    /// [`TmleFit::influence`]: 0 up to the tolerance of the
    /// fluctuation for the effect in the population, and up to the step and the
    /// remainder described in the module documentation for the one-step path.
    #[must_use]
    pub const fn score(&self) -> f64 {
        self.score
    }

    /// The range `(l, u)` that mapped the outcome to `[0, 1]`.
    #[must_use]
    pub const fn range(&self) -> &(f64, f64) {
        &self.range
    }

    /// The bounds of the propensity, `None` when there are none.
    #[must_use]
    pub fn propensity_bound(&self) -> Option<&ProbabilityBounds> {
        self.propensity_bound.as_ref()
    }

    /// The number of persons used whose $g$ or $1 - g$ was below the bound.
    #[must_use]
    pub const fn n_truncated(&self) -> usize {
        self.n_truncated
    }

    /// The number of persons used, fewer than all for the effect on the treated
    /// or on the controls under the support rule.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// The given predictions of a binary outcome moved into `[0, 1]` under
    /// [`PredictionRange::Clamp`], 0 otherwise.
    #[must_use]
    pub const fn n_clamped(&self) -> usize {
        self.n_clamped
    }
}

impl TmleFit {
    /// The mean outcome had everyone been treated (`mean1`), had no one been
    /// treated (`mean0`), their difference and their ratio, the ratio with
    /// its interval on its own scale and the p-value of a ratio of 1; `None`
    /// when `mean0` is 0.
    #[must_use]
    pub const fn contrast(&self) -> &Contrast {
        &self.contrast
    }

    /// The treated mean minus the control mean: a risk difference for a
    /// binary outcome.
    #[must_use]
    pub const fn difference(&self) -> &Estimate {
        &self.contrast.difference
    }

    /// The specification that was fitted.
    #[must_use]
    pub const fn spec(&self) -> &Tmle {
        &self.spec
    }

    /// The rows of the table the persons are, when rows with a null were
    /// left out; `None` when every row was read.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

/// The table of the two means `mean1` and `mean0` on the outcome's scale,
/// with the influence-function covariance of [`TmleFit::influence`], the only
/// one the estimator has ([`VarianceKind::Robust`]).
impl Tidy for TmleFit {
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

impl Fitted for TmleFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.targeted1.len(), self.n_used)
    }

    fn to_table(&self) -> Table<'static> {
        crate::fitted::tidy_table(self)
    }
}

impl core::fmt::Display for TmleFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let title = format!("Targeted maximum likelihood estimation, {}", self.estimand);
        crate::fitted::display_contrast(f, &title, &self.contrast, &self.diagnostics)
    }
}

/// The data after the checks, on the scale of the targeting.
struct Prepared<'a> {
    treatment: &'a [bool],
    outcome: &'a [f64],
    cluster: Option<&'a [u32]>,
    /// The case weights rescaled to mean 1.
    w: Vec<f64>,
    ystar: Vec<f64>,
    lower: f64,
    width: f64,
    /// The lower bound of `g`, 0 without one.
    bound: f64,
    /// The lower bound of $1 - g$, 0 without one.
    bound0: f64,
    bounds: Option<ProbabilityBounds>,
    delta: f64,
}

/// R's `qlogis` of every value, through the vector logarithm.
pub(crate) fn logits(p: impl Iterator<Item = f64>) -> Vec<f64> {
    let mut l: Vec<f64> = p.map(|p| p / (1.0 - p)).collect();
    math::ln_in_place(&mut l);
    l
}

/// R's `plogis` of every value, through the vector form.
pub(crate) fn expits(mut x: Vec<f64>) -> Vec<f64> {
    math::expit_in_place(&mut x);
    x
}

pub(crate) fn flag(t: bool) -> f64 {
    f64::from(u8::from(t))
}

fn prepare<'a>(
    outcome: &'a [f64],
    treatment: &'a [bool],
    weight: Option<CaseWeights<'_>>,
    cluster: Option<&'a [u32]>,
    opts: &Settings,
) -> Result<Prepared<'a>> {
    let n = treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_estimand(opts.estimand)?;
    check_len("outcome", outcome.len(), n)?;
    if let Some(c) = cluster {
        check_len("cluster", c.len(), n)?;
    }
    if !(opts.outcome_bound > 0.0 && opts.outcome_bound < 0.5) {
        return Err(domain("outcome_bound", opts.outcome_bound, "(0, 0.5)"));
    }
    if !(opts.step.is_finite() && opts.step > 0.0) {
        return Err(domain("step", opts.step, "(0, inf)"));
    }
    if opts.fluctuation == Fluctuation::Weighted && opts.estimand != Estimand::Ate {
        return Err(Error::invalid(
            "fluctuation",
            "the weighted fluctuation targets the effect in the population; the effect on an arm takes the one-step path",
        ));
    }
    check_finite("outcome", outcome)?;
    let raw = case_weights("weight", weight, n)?;
    check_arms(&raw, treatment)?;
    let total = compensated(raw.iter().copied());
    let w: Vec<f64> = raw.iter().map(|&x| x / total * n as f64).collect();
    let (lower, upper) = match opts.range {
        OutcomeRange::Observed => {
            let lo = outcome.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = outcome.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if lo >= hi {
                return Err(Error::invalid(
                    "outcome",
                    "has one value, so the observed range is empty",
                ));
            }
            (lo, hi)
        }
        OutcomeRange::Known { lower, upper } => {
            if !(lower.is_finite() && upper.is_finite() && lower < upper) {
                return Err(Error::invalid(
                    "range",
                    "the limits must be finite with lower < upper",
                ));
            }
            if let Some(i) = outcome.iter().position(|&y| y < lower || y > upper) {
                return Err(domain_at("outcome", outcome[i], "the known range", i));
            }
            (lower, upper)
        }
    };
    let width = upper - lower;
    let ystar = outcome.iter().map(|&y| (y - lower) / width).collect();
    let (bound, bound0, limits) = match opts.propensity_rule {
        PropensityRule::None => (0.0, 0.0, None),
        PropensityRule::Truncate { lower, upper } => {
            let bounds = at_bounds(lower, upper)?;
            let (lower, upper) = (bounds.lower(), bounds.upper());
            // Bounds symmetric about 1/2 bound g and 1 - g by the same value.
            let lower0 = if (1.0 - lower).to_bits() == upper.to_bits() {
                lower
            } else {
                1.0 - upper
            };
            if opts.estimand != Estimand::Ate && lower0.to_bits() != lower.to_bits() {
                return Err(Error::invalid(
                    "propensity_rule",
                    "the effect on the treated or on the controls takes bounds symmetric about 1/2",
                ));
            }
            (lower, lower0, Some(bounds))
        }
        PropensityRule::Trim { .. } => {
            return Err(Error::Unsupported {
                what: "trimming the propensity; truncate it instead",
            });
        }
    };
    Ok(Prepared {
        treatment,
        outcome,
        cluster,
        w,
        ystar,
        lower,
        width,
        bound,
        bound0,
        bounds: limits,
        delta: opts.outcome_bound,
    })
}

fn check_propensity(g: &[f64]) -> Result<()> {
    check_finite("propensity", g)?;
    match g.iter().position(|&p| !(p > 0.0 && p < 1.0)) {
        Some(i) => Err(domain_at("propensity", g[i], "(0, 1)", i)),
        None => Ok(()),
    }
}

/// Coefficient `j` of a fluctuation, whose clever covariate `column` has the
/// case weights `weights`: the fitted value, or 0 for an aliased coefficient
/// when the covariate is 0 for every person of positive weight, where every
/// coefficient solves the score equation.
pub(crate) fn fluctuation_coefficient(
    fit: &GlmFit,
    j: usize,
    column: impl IntoIterator<Item = f64>,
    weights: impl IntoIterator<Item = f64>,
    model: Model,
) -> Result<f64> {
    if !fit.converged() {
        return Err(Error::SearchFailed {
            model,
            iterations: Some(fit.iterations()),
        });
    }
    if let Some(e) = fit.estimates()[j] {
        return Ok(e);
    }
    if column
        .into_iter()
        .zip(weights)
        .all(|(h, w)| w <= 0.0 || h == 0.0)
    {
        Ok(0.0)
    } else {
        Err(Error::Aliased { model, column: j })
    }
}

/// How the propensity is refitted when the support rule leaves out more than a
/// tenth of an arm.
#[derive(Clone, Copy)]
enum Refit<'a> {
    /// The intercept recalibration of the other case.
    Intercept,
    /// A logistic model on these columns and `g`, with the case weights.
    Design(MatRef<'a, f64>),
}

/// The targeted estimator on scaled and bounded predictions `q1`, `q0` and the
/// propensity `g`.
fn targeted(
    p: &Prepared<'_>,
    q1: &[f64],
    q0: &[f64],
    g: &[f64],
    refit: Refit<'_>,
    opts: &Settings,
) -> Result<TmleFit> {
    match opts.estimand {
        Estimand::Att | Estimand::Atc => on_arm(p, q1, q0, g, refit, opts),
        _ => population(p, q1, q0, g, opts),
    }
}

/// The fluctuation of the effect in the population on the scale of the
/// targeting: the bounded propensities and logits of each arm, the
/// coefficients and the targeted predictions.
struct Fluctuated {
    /// $g_0$ and $g_1$, bounded.
    g: [Vec<f64>; 2],
    /// The coefficients of the controls and of the treated.
    epsilon: [f64; 2],
    /// $Q^\ast_0$ and $Q^\ast_1$ of every person, on $[0, 1]$.
    targeted: [Vec<f64>; 2],
    /// Which coefficients are the bracketed root.
    root: [bool; 2],
    /// The iterations of the logistic fit of the covariate form.
    iterations: usize,
}

/// The fluctuation of [`Tmle::fluctuation`] on scaled and bounded
/// predictions, each arm's equation solved as the module documentation
/// describes.
fn fluctuate(
    p: &Prepared<'_>,
    q1: &[f64],
    q0: &[f64],
    g: &[f64],
    opts: &Settings,
) -> Result<Fluctuated> {
    let weighted = opts.fluctuation == Fluctuation::Weighted;
    let g1: Vec<f64> = g.iter().map(|&x| x.max(p.bound)).collect();
    let g0: Vec<f64> = g.iter().map(|&x| (1.0 - x).max(p.bound0)).collect();
    let l1 = logits(q1.iter().copied());
    let l0 = logits(q0.iter().copied());
    let (fitted, iterations) = if weighted {
        ([None, None], 0)
    } else {
        covariate_fit(p, [&l0, &l1], [&g0, &g1])?
    };
    let mut root = [false; 2];
    let mut epsilon = [0.0; 2];
    let mut targeted: [Vec<f64>; 2] = [Vec::new(), Vec::new()];
    for (j, (logit, g)) in [(&l0, &g0), (&l1, &g1)].into_iter().enumerate() {
        let arm = ArmData {
            p,
            logit,
            g,
            treated: j == 1,
            weighted,
        };
        let moved = fitted[j].map(|e| (e, arm.targeted(e)));
        let (e, q) = match moved {
            Some((e, q)) if arm.solves(&q) => (e, q),
            _ => {
                let e = arm.root()?;
                let q = arm.targeted(e);
                if !arm.solves(&q) {
                    return Err(Error::SearchFailed {
                        model: Model::Fluctuation,
                        iterations: None,
                    });
                }
                root[j] = true;
                (e, q)
            }
        };
        epsilon[j] = e;
        targeted[j] = q;
    }
    Ok(Fluctuated {
        g: [g0, g1],
        epsilon,
        targeted,
        root,
        iterations,
    })
}

/// The logistic fit of the covariate form with the two clever covariates,
/// its coefficient of each arm where it converged, and its iterations.
fn covariate_fit(
    p: &Prepared<'_>,
    logit: [&[f64]; 2],
    g: [&[f64]; 2],
) -> Result<([Option<f64>; 2], usize)> {
    let n = p.w.len();
    let offset: Vec<f64> = (0..n)
        .map(|i| {
            if p.treatment[i] {
                logit[1][i]
            } else {
                logit[0][i]
            }
        })
        .collect();
    let clever = |i: usize, j: usize| {
        let a = flag(p.treatment[i]);
        if j == 0 {
            (1.0 - a) / g[0][i]
        } else {
            a / g[1][i]
        }
    };
    let design = Mat::from_fn(n, 2, clever);
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .policy(step_policy())
        .fit_data(&glm_data(
            design.as_ref(),
            &p.ystar,
            Some(&p.w),
            Some(&offset),
            Model::Fluctuation,
        )?)
        .ok();
    let iterations = fit.as_ref().map_or(0, epistat_glm::GlmFit::iterations);
    let fit = fit.filter(epistat_glm::GlmFit::converged);
    let fitted = [0, 1].map(|j| {
        fit.as_ref().and_then(|fit| {
            fluctuation_coefficient(
                fit,
                j,
                (0..n).map(|i| clever(i, j)),
                p.w.iter().copied(),
                Model::Fluctuation,
            )
            .ok()
        })
    });
    Ok((fitted, iterations))
}

fn population(
    p: &Prepared<'_>,
    q1: &[f64],
    q0: &[f64],
    g: &[f64],
    opts: &Settings,
) -> Result<TmleFit> {
    let f = fluctuate(p, q1, q0, g, opts)?;
    let influence = efficient_influence(p, &f);
    population_result(p, q1, q0, g, f, influence, Variance::Efficient, opts)
}

/// The efficient influence functions of the two means at the targeted
/// predictions, on the outcome's scale and the dfbeta scale.
fn efficient_influence(p: &Prepared<'_>, f: &Fluctuated) -> [Vec<f64>; 2] {
    let n = p.w.len();
    let back = |x: f64| x * p.width + p.lower;
    let total = compensated(p.w.iter().copied());
    let y = p.outcome;
    [1, 0].map(|j| {
        let s: Vec<f64> = f.targeted[j].iter().map(|&q| back(q)).collect();
        let mean = compensated((0..n).map(|i| p.w[i] * s[i])) / total;
        let g = &f.g[j];
        (0..n)
            .map(|i| {
                let own = flag(p.treatment[i] == (j == 1));
                p.w[i] * (own / g[i] * (y[i] - s[i]) + s[i] - mean) / total
            })
            .collect()
    })
}

/// The result of the effect in the population from its fluctuation and the
/// influence functions of the two means.
#[expect(
    clippy::too_many_arguments,
    reason = "the data, the predictions, the fluctuation and its influence"
)]
fn population_result(
    p: &Prepared<'_>,
    q1: &[f64],
    q0: &[f64],
    g: &[f64],
    f: Fluctuated,
    influence: [Vec<f64>; 2],
    variance: Variance,
    opts: &Settings,
) -> Result<TmleFit> {
    let n = p.w.len();
    let back = |x: f64| x * p.width + p.lower;
    let [s0, s1] = f
        .targeted
        .map(|q| q.into_iter().map(back).collect::<Vec<f64>>());
    let total = compensated(p.w.iter().copied());
    let mean1 = compensated((0..n).map(|i| p.w[i] * s1[i])) / total;
    let mean0 = compensated((0..n).map(|i| p.w[i] * s0[i])) / total;
    let initial = PlugIn::new(
        compensated((0..n).map(|i| p.w[i] * back(q1[i]))) / total,
        compensated((0..n).map(|i| p.w[i] * back(q0[i]))) / total,
    );
    let n_truncated = g
        .iter()
        .filter(|&&x| x < p.bound || 1.0 - x < p.bound0)
        .count();
    let targeting = if opts.fluctuation == Fluctuation::Weighted {
        Targeting::Weighted { epsilon: f.epsilon }
    } else {
        Targeting::Fluctuation {
            epsilon: f.epsilon,
            iterations: f.iterations,
        }
    };
    let [if1, if0] = influence;
    finish(
        p,
        [mean1, mean0],
        initial,
        [&if1, &if0],
        None,
        (
            s1.into_iter().map(Some).collect(),
            s0.into_iter().map(Some).collect(),
        ),
        targeting,
        n_truncated,
        ClusterRule::SmallSample,
        opts,
    )
    .map(|result| TmleFit {
        fluctuation_root: f.root,
        variance,
        ..result
    })
}

/// One arm of the fluctuation of the effect in the population, on the scale
/// of the targeting.
struct ArmData<'a> {
    p: &'a Prepared<'a>,
    /// $\operatorname{logit} Q_a$ of every person.
    logit: &'a [f64],
    /// $g_a$ of every person, bounded.
    g: &'a [f64],
    treated: bool,
    /// The weighted form, with the coefficient as an intercept.
    weighted: bool,
}

impl ArmData<'_> {
    /// $Q^\ast_a = \operatorname{expit}(\operatorname{logit} Q_a + \epsilon / g_a)$
    /// of every person, or
    /// $\operatorname{expit}(\operatorname{logit} Q_a + \epsilon)$ for the
    /// weighted form, with $\epsilon$ the value `e`.
    fn targeted(&self, e: f64) -> Vec<f64> {
        let (l, g) = (self.logit, self.g);
        if self.weighted {
            expits(l.iter().map(|&l| l + e).collect())
        } else {
            expits((0..l.len()).map(|i| l[i] + e / g[i]).collect())
        }
    }

    /// The rows of the arm.
    fn rows(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.g.len()).filter(|&i| self.p.treatment[i] == self.treated)
    }

    /// Whether the targeted predictions `q` solve the arm's score equation
    /// to the tolerance of the module documentation: the mean $S_a$ of
    /// $w H_a (Y^\ast - Q^\ast_a)$ is at most
    /// $\mathrm{se}_ a / (\sqrt{n} \log n)$, or the rounding bound
    /// $n \epsilon_{\text{mach}} \sum \lvert w H_a (Y^\ast - Q^\ast_a) \rvert / \sum w$
    /// of its sum where that is larger.
    fn solves(&self, q: &[f64]) -> bool {
        let p = self.p;
        let n = q.len();
        let total = compensated(p.w.iter().copied());
        let term = |i: usize| {
            if p.treatment[i] == self.treated {
                (p.ystar[i] - q[i]) / self.g[i]
            } else {
                0.0
            }
        };
        let score = compensated((0..n).map(|i| p.w[i] * term(i))) / total;
        let mean = compensated((0..n).map(|i| p.w[i] * q[i])) / total;
        let se = compensated((0..n).map(|i| {
            let v = p.w[i] * (term(i) + q[i] - mean) / total;
            v * v
        }))
        .sqrt();
        #[expect(
            clippy::cast_precision_loss,
            reason = "a count of persons, far below 2^53"
        )]
        let m = n as f64;
        let rounding =
            m * f64::EPSILON * compensated((0..n).map(|i| (p.w[i] * term(i)).abs())) / total;
        let tolerance = (se / (m.sqrt() * math::ln(m))).max(rounding);
        score.is_finite() && score.abs() <= tolerance
    }

    /// The bracketed root of the arm's score equation.
    fn root(&self) -> Result<f64> {
        let p = self.p;
        let rows: Vec<usize> = self.rows().collect();
        let pick = |f: &dyn Fn(usize) -> f64| -> Vec<f64> { rows.iter().map(|&i| f(i)).collect() };
        let (weight, covariate) = if self.weighted {
            (pick(&|i| p.w[i] / self.g[i]), vec![1.0; rows.len()])
        } else {
            (pick(&|i| p.w[i]), pick(&|i| 1.0 / self.g[i]))
        };
        let offset = pick(&|i| self.logit[i]);
        let response = pick(&|i| p.ystar[i]);
        let data = fluctuation::Logistic {
            weight: &weight,
            covariate: &covariate,
            offset: &offset,
            response: &response,
        };
        Ok(fluctuation::root(&data, Model::Fluctuation)?.0)
    }
}

/// The rows used for the effect on the treated (or on the controls) and their
/// propensity, after the support rule of `tmle`.
fn support(
    p: &Prepared<'_>,
    g: &[f64],
    refit: Refit<'_>,
    opts: &Settings,
) -> Result<(Vec<usize>, Vec<f64>, bool)> {
    let n = g.len();
    let all = || (0..n).collect::<Vec<usize>>();
    if !opts.restrict_support {
        return Ok((all(), g.to_vec(), false));
    }
    let a = p.treatment;
    let min_treated = (0..n)
        .filter(|&i| a[i])
        .map(|i| g[i])
        .fold(f64::INFINITY, f64::min);
    let max_control = (0..n)
        .filter(|&i| !a[i])
        .map(|i| g[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let att: Vec<usize> = (0..n).filter(|&i| g[i] >= min_treated).collect();
    let atc: Vec<usize> = (0..n).filter(|&i| g[i] <= max_control).collect();
    let controls_kept = att.iter().filter(|&&i| !a[i]).count();
    let treated_kept = atc.iter().filter(|&&i| a[i]).count();
    if !(controls_kept > 10 && treated_kept > 10) {
        return Ok((all(), g.to_vec(), false));
    }
    let (rows, kept, total) = if opts.estimand == Estimand::Att {
        (att, controls_kept, a.iter().filter(|&&t| !t).count())
    } else {
        (atc, treated_kept, a.iter().filter(|&&t| t).count())
    };
    let ar: Vec<f64> = rows.iter().map(|&i| flag(a[i])).collect();
    let calibrated = if kept as f64 >= 0.9 * total as f64 {
        intercept(&rows, &ar, g)?
    } else {
        match refit {
            Refit::Intercept => intercept(&rows, &ar, g)?,
            Refit::Design(z) => {
                let x = Mat::from_fn(rows.len(), z.ncols() + 1, |r, j| {
                    if j < z.ncols() {
                        z[(rows[r], j)]
                    } else {
                        g[rows[r]]
                    }
                });
                let wr: Vec<f64> = rows.iter().map(|&i| p.w[i]).collect();
                fitted_mean(
                    &Glm::new(Family::Binomial, Link::Logit),
                    x.as_ref(),
                    &ar,
                    &wr,
                    Model::Propensity,
                )?
            }
        }
    };
    Ok((rows, calibrated, true))
}

/// `plogis(c + qlogis(g))` on `rows`, with `c` the intercept of an unweighted
/// logistic regression of the treatment on `rows` with offset `qlogis(g)`.
fn intercept(rows: &[usize], a: &[f64], g: &[f64]) -> Result<Vec<f64>> {
    let offset = logits(rows.iter().map(|&i| g[i]));
    let ones = Mat::from_fn(rows.len(), 1, |_, _| 1.0);
    let what = Model::Propensity;
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .policy(step_policy())
        .fit_data(&glm_data(ones.as_ref(), a, None, Some(&offset), what)?)
        .map_err(|e| Error::fit(what, e.into_error()))?;
    let c = fluctuation_coefficient(
        &fit,
        0,
        std::iter::repeat_n(1.0, rows.len()),
        std::iter::repeat_n(1.0, rows.len()),
        what,
    )?;
    Ok(expits(offset.iter().map(|&l| c + l).collect()))
}

/// The state of the one-step path.
#[derive(Clone)]
struct State {
    /// $Q(A)$, $Q_0$, $Q_1$.
    q: [Vec<f64>; 3],
    g1: Vec<f64>,
    g0: Vec<f64>,
    psi: f64,
}

struct OneStep {
    state: State,
    ic: Vec<f64>,
    steps: usize,
    /// The target at the start of the path.
    initial: f64,
}

/// The one-step estimator of the effect on the arm $a = 1$, on scaled data.
fn one_step(
    y: &[f64],
    a: &[f64],
    q: [Vec<f64>; 3],
    g: &[f64],
    w: &[f64],
    b: f64,
    delta: f64,
    step: f64,
) -> Result<OneStep> {
    let m = y.len();
    let mean = |v: &mut dyn Iterator<Item = f64>| compensated(v) / m as f64;
    let qq = mean(&mut (0..m).map(|i| a[i] * w[i]));
    let g1: Vec<f64> = g.iter().map(|&x| x.clamp(b, 1.0)).collect();
    let g0: Vec<f64> = g1.iter().map(|&x| (1.0 - x).clamp(b, 1.0)).collect();
    let psi_of = |q: &[Vec<f64>; 3], g1: &[f64]| {
        mean(&mut (0..m).map(|i| w[i] * (q[2][i] - q[1][i]) * g1[i] / qq))
    };
    let loss = |q: &[Vec<f64>; 3], g1: &[f64], g0: &[f64]| {
        let logs = |v: &mut dyn Iterator<Item = f64>| {
            let mut l: Vec<f64> = v.collect();
            math::ln_in_place(&mut l);
            l
        };
        let lq = logs(&mut q[0].iter().copied());
        let lq_not = logs(&mut q[0].iter().map(|q| 1.0 - q));
        let lg1 = logs(&mut g1.iter().copied());
        let lg0 = logs(&mut g0.iter().copied());
        let l = -mean(&mut (0..m).map(|i| {
            w[i] * (y[i] * lq[i] + (1.0 - y[i]) * lq_not[i] + a[i] * lg1[i] + (1.0 - a[i]) * lg0[i])
        }));
        if l.is_finite() { l } else { f64::INFINITY }
    };
    let ic = |s: &State| -> Vec<f64> {
        (0..m)
            .map(|i| {
                w[i] * ((a[i] - (1.0 - a[i]) * s.g1[i] / s.g0[i]) * (y[i] - s.q[0][i])
                    + a[i] * (s.q[2][i] - s.q[1][i] - s.psi))
                    / qq
            })
            .collect()
    };
    let psi = psi_of(&q, &g1);
    let initial = psi;
    let mut current = State { q, g1, g0, psi };
    let mut current_ic = ic(&current);
    let derivative = mean(&mut current_ic.iter().map(|&x| qq * x));
    let h = if derivative > 0.0 { -step } else { step };
    let mut loss_current = loss(&current.q, &current.g1, &current.g0);
    if !loss_current.is_finite() {
        return Err(Error::Infeasible {
            model: Model::OneStep,
            why: "the loss at the start is not finite",
        });
    }
    let mut loss_previous = f64::INFINITY;
    let limit = (2.0 / step).max(1000.0);
    // The target that the next update of `g` uses, which lags one step.
    let mut lag = psi;
    let mut k = 0usize;
    let mut previous = current.clone();
    let mut previous_ic = current_ic.clone();
    while loss_previous > loss_current && (k as f64) < limit {
        previous.clone_from(&current);
        previous_ic.clone_from(&current_ic);
        let s = &previous;
        let lg = logits(s.g1.iter().copied());
        let gn = expits(
            (0..m)
                .map(|i| lg[i] - h * (s.q[2][i] - s.q[1][i] - lag))
                .collect(),
        );
        let next_q: [Vec<f64>; 3] = std::array::from_fn(|c| {
            let lq = logits(s.q[c].iter().copied());
            let moved = (0..m)
                .map(|i| {
                    let odds = s.g1[i] / (1.0 - s.g1[i]);
                    let hh = [a[i] - (1.0 - a[i]) * odds, -odds, 1.0];
                    lq[i] - h * hh[c]
                })
                .collect();
            expits(moved)
                .into_iter()
                .map(|q| q.clamp(delta, 1.0 - delta))
                .collect()
        });
        let g0: Vec<f64> = gn.iter().map(|&g| (1.0 - g).clamp(b, 1.0)).collect();
        let g1: Vec<f64> = gn.iter().map(|&g| g.clamp(b, 1.0)).collect();
        lag = current.psi;
        let psi = psi_of(&next_q, &g1);
        current = State {
            q: next_q,
            g1,
            g0,
            psi,
        };
        loss_previous = loss_current;
        loss_current = loss(&current.q, &current.g1, &current.g0);
        current_ic = ic(&current);
        k += 1;
    }
    if loss_previous > loss_current {
        return Err(Error::SearchFailed {
            model: Model::OneStep,
            iterations: Some(k),
        });
    }
    Ok(OneStep {
        state: previous,
        ic: previous_ic,
        steps: k - 1,
        initial,
    })
}

fn on_arm(
    p: &Prepared<'_>,
    q1: &[f64],
    q0: &[f64],
    g: &[f64],
    refit: Refit<'_>,
    opts: &Settings,
) -> Result<TmleFit> {
    let n = g.len();
    let (rows, calibrated, recalibrated) = support(p, g, refit, opts)?;
    let m = rows.len();
    let treated_arm = opts.estimand == Estimand::Att;
    // The arm whose effect is estimated is the arm `a = 1` of the one-step path.
    let arm = |i: usize| p.treatment[i] == treated_arm;
    let a: Vec<f64> = rows.iter().map(|&i| flag(arm(i))).collect();
    let y: Vec<f64> = rows.iter().map(|&i| p.ystar[i]).collect();
    let sum_rows = compensated(rows.iter().map(|&i| p.w[i]));
    let w: Vec<f64> = rows.iter().map(|&i| p.w[i] / sum_rows * m as f64).collect();
    let (own, other) = if treated_arm { (q1, q0) } else { (q0, q1) };
    let q = [
        expits(logits(
            rows.iter()
                .map(|&i| if p.treatment[i] { q1[i] } else { q0[i] }),
        )),
        expits(logits(rows.iter().map(|&i| other[i]))),
        expits(logits(rows.iter().map(|&i| own[i]))),
    ];
    let ga: Vec<f64> = (0..m)
        .map(|r| {
            if treated_arm {
                calibrated[r]
            } else {
                1.0 - calibrated[r]
            }
        })
        .collect();
    let n_truncated = ga
        .iter()
        .filter(|&&x| x < p.bound || 1.0 - x.clamp(p.bound, 1.0) < p.bound)
        .count();
    let path = one_step(&y, &a, q, &ga, &w, p.bound, p.delta, opts.step)?;
    let sign = if treated_arm { 1.0 } else { -1.0 };
    let effect = sign * path.state.psi * p.width;
    let initial_effect = sign * path.initial * p.width;
    let mut influence = vec![0.0; n];
    for (r, &i) in rows.iter().enumerate() {
        influence[i] = sign * path.ic[r] * p.width / m as f64;
    }
    // The mean of the arm of the estimand is the weighted mean of its outcomes.
    let size = compensated((0..m).map(|r| w[r] * a[r]));
    let own_mean = compensated((0..m).map(|r| w[r] * a[r] * p.outcome[rows[r]])) / size;
    let mut own_if = vec![0.0; n];
    for (r, &i) in rows.iter().enumerate() {
        own_if[i] = w[r] * a[r] * (p.outcome[i] - own_mean) / size;
    }
    let (means, initial, if1, if0) = if treated_arm {
        let if0: Vec<f64> = (0..n).map(|i| own_if[i] - influence[i]).collect();
        (
            [own_mean, own_mean - effect],
            PlugIn::new(own_mean, own_mean - initial_effect),
            own_if,
            if0,
        )
    } else {
        let if1: Vec<f64> = (0..n).map(|i| own_if[i] + influence[i]).collect();
        (
            [own_mean + effect, own_mean],
            PlugIn::new(own_mean + initial_effect, own_mean),
            if1,
            own_if,
        )
    };
    let back = |x: f64| x * p.width + p.lower;
    let (mut t1, mut t0) = (vec![None; n], vec![None; n]);
    for (r, &i) in rows.iter().enumerate() {
        let (s_own, s_other) = (back(path.state.q[2][r]), back(path.state.q[1][r]));
        if treated_arm {
            (t1[i], t0[i]) = (Some(s_own), Some(s_other));
        } else {
            (t1[i], t0[i]) = (Some(s_other), Some(s_own));
        }
    }
    finish(
        p,
        means,
        initial,
        [&if1, &if0],
        Some(&rows),
        (t1, t0),
        Targeting::OneStep {
            steps: path.steps,
            recalibrated,
        },
        n_truncated,
        ClusterRule::SmallSample,
        opts,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "the parts of the result that the two targetings compute differently"
)]
fn finish(
    p: &Prepared<'_>,
    values: [f64; 2],
    initial: PlugIn,
    dfbeta: [&[f64]; 2],
    rows: Option<&[usize]>,
    targeted: (Vec<Option<f64>>, Vec<Option<f64>>),
    targeting: Targeting,
    n_truncated: usize,
    rule: ClusterRule,
    opts: &Settings,
) -> Result<TmleFit> {
    let n = p.w.len();
    let all: Vec<usize>;
    let rows = if let Some(rows) = rows {
        rows
    } else {
        all = (0..n).collect();
        &all
    };
    // The influence over the persons used, so that clusters without them do
    // not count.
    let pick = |v: &[f64]| -> Vec<f64> { rows.iter().map(|&i| v[i]).collect() };
    let (d1, d0) = (pick(dfbeta[0]), pick(dfbeta[1]));
    let score = compensated((0..n).map(|i| dfbeta[0][i] - dfbeta[1][i]));
    let influence = influence([&d1, &d0], row_keys(rows.iter().copied())?, rule)?;
    let clusters = clusters(p.cluster, n)?;
    let (contrast, covariance) =
        contrast_and_covariance(values, &influence, clusters.as_ref(), opts.level)?;
    Ok(TmleFit {
        level: opts.level,
        estimand: opts.estimand,
        contrast,
        initial,
        influence,
        targeted1: targeted.0,
        targeted0: targeted.1,
        targeting,
        fluctuation_root: [false; 2],
        variance: Variance::Efficient,
        score,
        range: (p.lower, p.lower + p.width),
        propensity_bound: p.bounds,
        n_truncated,
        n_used: rows.len(),
        n_clamped: 0,
        covariance,
        diagnostics: Diagnostics::new(Acceptances::none()),
        // Replaced by the specification that fits it.
        spec: Tmle::new(opts.estimand, Family::Gaussian),
        rows: None,
    })
}

/// The targeted estimator on given predictions of the outcome and propensity
/// models, with the variance of the efficient influence function.
///
/// The predictions are mapped to `[0, 1]` by the range of
/// [`Tmle::range`] and bounded by [`Tmle::outcome_bound`], as
/// `tmle` does with predictions it is given. For the effect on the treated or on
/// the controls the support rule recalibrates the propensity by an intercept in
/// both of its cases.
///
/// For a binary outcome the predictions are probabilities, and one outside
/// `[0, 1]` is refused, unless [`PredictionRange::Clamp`] moves it to
/// the nearer bound.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value that is
/// not finite, a propensity outside `(0, 1)`, an outcome outside the known
/// range, a prediction of a binary outcome outside `[0, 1]` unless it is
/// clamped, and options
/// outside their ranges;
/// [`Error::Invalid`] for an outcome with one value, an estimand other than
/// the ATE, ATT and ATC and a group without persons of positive weight;
/// [`Error::Infeasible`] for a fluctuation whose score equation has no
/// finite root; [`Error::SearchFailed`] for a recalibration or a one-step path
/// that does not converge.
fn tmle(input: &TmleInput<'_>, opts: &Settings) -> Result<TmleFit> {
    let p = prepare(
        input.outcome,
        input.treatment,
        input.weight,
        input.cluster,
        opts,
    )?;
    let n = p.w.len();
    check_len("mu1", input.predictions.treated.len(), n)?;
    check_len("mu0", input.predictions.control.len(), n)?;
    check_len("propensity", input.propensity.len(), n)?;
    check_finite("mu1", input.predictions.treated)?;
    check_finite("mu0", input.predictions.control)?;
    let ([mu1, mu0], n_clamped) = binary_predictions(
        input.outcome,
        [
            ("mu1", input.predictions.treated),
            ("mu0", input.predictions.control),
        ],
        opts.clamp_predictions,
    )?;
    check_propensity(input.propensity)?;
    let scale = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .map(|&x| ((x - p.lower) / p.width).clamp(p.delta, 1.0 - p.delta))
            .collect()
    };
    let (q1, q0) = (scale(&mu1), scale(&mu0));
    let mut result = targeted(&p, &q1, &q0, input.propensity, Refit::Intercept, opts)?;
    result.n_clamped = n_clamped;
    Ok(result)
}

/// The targeted estimator with generalised linear models for the outcome and a
/// logistic model for the treatment, with the variance of the efficient
/// influence function or, for the effect in the population, of the models'
/// estimating equations stacked with the estimator's
/// ([`Tmle::variance`]).
///
/// The outcome model is fitted to the scaled outcome $Y^\ast$, logistic for
/// [`Family::Binomial`] and linear for [`Family::Gaussian`], as `tmle` with
/// `Q.SL.library = "SL.glm"` and `cvQinit = FALSE`, in the form of
/// [`Tmle::outcome_model`]; [`OutcomeModel::Pooled`] is `tmle`'s
/// main-terms model. Both designs need a constant column, the intercept. The propensity model is a logistic regression of the
/// treatment on `propensity_design`. Both get the case weights rescaled to
/// mean 1.
///
/// # Errors
///
/// The errors of [`Tmle::fit_predictions`]; [`Error::Input`] for a design with another number
/// of rows than the data, without columns or with a value that is not finite;
/// [`Error::Invalid`] for a family other than the two above, a design
/// without a constant column and [`Variance::Stacked`] with an estimand other
/// than the effect in the population;
/// [`Error::Aliased`] for a model that has an aliased column;
/// [`Error::Separation`] for a propensity model whose fitted probabilities are
/// numerically 0 or 1; [`Error::SearchFailed`] for a model that does not
/// converge.
fn tmle_glm(
    input: &GlmInput<'_>,
    family: Family,
    outcome_model: OutcomeModel,
    variance: Variance,
    opts: &Settings,
) -> Result<TmleFit> {
    let p = prepare(
        input.outcome,
        input.treatment,
        input.weight,
        input.cluster,
        opts,
    )?;
    let n = p.w.len();
    check_design("outcome_design", input.outcome_design, n)?;
    check_design("propensity_design", input.propensity_design, n)?;
    check_intercept("outcome_design", input.outcome_design)?;
    check_intercept("propensity_design", input.propensity_design)?;
    let link = match family {
        Family::Binomial => Link::Logit,
        Family::Gaussian => Link::Identity,
        _ => {
            return Err(Error::invalid(
                "family",
                "the outcome model is binomial or Gaussian",
            ));
        }
    };
    let stacked = variance == Variance::Stacked;
    if stacked && opts.estimand != Estimand::Ate {
        return Err(Error::invalid(
            "variance",
            "the stacked variance is for the effect in the population",
        ));
    }
    let a: Vec<f64> = p.treatment.iter().map(|&t| flag(t)).collect();
    let z = input.propensity_design;
    let logistic = Glm::new(Family::Binomial, Link::Logit).policy(opts.policy);
    let propensity_data = glm_data(z, &a, Some(&p.w), None, Model::Propensity)?;
    let (propensity_fit, propensity) =
        fit_and_predict_data(&logistic, &propensity_data, Model::Propensity)?;
    check_separation(&propensity)?;
    let glm = Glm::new(family, link).policy(opts.policy);
    let x = input.outcome_design;
    let what = Model::Outcome;
    let (q1, q0, outcome) = match outcome_model {
        OutcomeModel::Pooled => {
            let k = x.ncols();
            let design = Mat::from_fn(n, k + 1, |i, j| if j < k { x[(i, j)] } else { a[i] });
            let data = glm_data(design.as_ref(), &p.ystar, Some(&p.w), None, what)?;
            let (fit, beta) = fit_glm(&glm, &data, what)?;
            let eta = |i: usize| -> f64 { (0..k).map(|j| x[(i, j)] * beta[j]).sum() };
            let q1: Vec<f64> = (0..n).map(|i| link.inverse(eta(i) + beta[k])).collect();
            let q0: Vec<f64> = (0..n).map(|i| link.inverse(eta(i))).collect();
            let outcome = stacked
                .then(|| fit_influence(&fit, &data, what))
                .transpose()?
                .map(|influence| stacked::Outcome::Pooled { x, influence });
            (q1, q0, outcome)
        }
        OutcomeModel::ByArm => {
            let arm = |treated: bool| -> Vec<f64> {
                (0..n)
                    .map(|i| {
                        if p.treatment[i] == treated {
                            p.w[i]
                        } else {
                            0.0
                        }
                    })
                    .collect()
            };
            let (w1, w0) = (arm(true), arm(false));
            let data1 = glm_data(x, &p.ystar, Some(&w1), None, what)?;
            let data0 = glm_data(x, &p.ystar, Some(&w0), None, what)?;
            let (fit1, m1) = fit_and_predict_data(&glm, &data1, what)?;
            let (fit0, m0) = fit_and_predict_data(&glm, &data0, what)?;
            let outcome = if stacked {
                Some(stacked::Outcome::ByArm {
                    x,
                    influence: [
                        fit_influence(&fit0, &data0, what)?,
                        fit_influence(&fit1, &data1, what)?,
                    ],
                })
            } else {
                None
            };
            (m1, m0, outcome)
        }
    };
    let bound =
        |v: &[f64]| -> Vec<f64> { v.iter().map(|&q| q.clamp(p.delta, 1.0 - p.delta)).collect() };
    let (b1, b0) = (bound(&q1), bound(&q0));
    let Some(outcome) = outcome else {
        return targeted(&p, &b1, &b0, &propensity, Refit::Design(z), opts);
    };
    // d logit Q / d eta, 0 at the outcome bound.
    let slope = |raw: &[f64], q: &[f64]| -> Vec<f64> {
        raw.iter()
            .zip(q)
            .map(|(&r, &q)| {
                if r.to_bits() != q.to_bits() {
                    0.0
                } else if link == Link::Logit {
                    1.0
                } else {
                    1.0 / (q * (1.0 - q))
                }
            })
            .collect()
    };
    let models = stacked::Models {
        z,
        propensity: &propensity,
        alpha: fit_influence(&propensity_fit, &propensity_data, Model::Propensity)?,
        outcome,
        slope: [slope(&q0, &b0), slope(&q1, &b1)],
    };
    let f = fluctuate(&p, &b1, &b0, &propensity, opts)?;
    let influence = stacked::influence(&p, &f, &models, opts.fluctuation == Fluctuation::Weighted);
    population_result(
        &p,
        &b1,
        &b0,
        &propensity,
        f,
        influence,
        Variance::Stacked,
        opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A logistic fit whose second column is aliased: a copy of the first, or
    /// zero.
    fn aliased_fit(second: impl Fn(f64) -> f64) -> (GlmFit, Vec<f64>) {
        let n = 40_u32;
        let x: Vec<f64> = (0..n).map(|i| f64::from(i) / 10.0 - 2.0).collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 3 == 0))).collect();
        let column: Vec<f64> = x.iter().map(|&v| second(v)).collect();
        let design = Mat::from_fn(x.len(), 2, |i, j| if j == 0 { x[i] } else { column[i] });
        let fit = Glm::new(Family::Binomial, Link::Logit)
            .fit_data(&glm_data(design.as_ref(), &y, None, None, Model::Fluctuation).unwrap())
            .unwrap();
        assert!(fit.converged() && fit.estimates()[1].is_none());
        (fit, column)
    }

    #[test]
    fn an_aliased_fluctuation_coefficient_is_an_error_unless_its_covariate_is_zero() {
        let ones = || std::iter::repeat_n(1.0, 40);
        let (fit, column) = aliased_fit(|v| v);
        let refused =
            fluctuation_coefficient(&fit, 1, column.iter().copied(), ones(), Model::Fluctuation);
        assert!(matches!(refused, Err(Error::Aliased { column: 1, .. })));
        let (fit, column) = aliased_fit(|_| 0.0);
        let zero =
            fluctuation_coefficient(&fit, 1, column.iter().copied(), ones(), Model::Fluctuation);
        assert_eq!(zero.unwrap(), 0.0);
        // A covariate that is not 0 only where the weight is 0 counts as 0.
        let weights = (0..40).map(|i| if i == 5 { 0.0 } else { 1.0 });
        let covariate = (0..40).map(|i| if i == 5 { 1.0 } else { 0.0 });
        assert_eq!(
            fluctuation_coefficient(&fit, 1, covariate, weights, Model::Fluctuation).unwrap(),
            0.0
        );
        assert_eq!(
            fluctuation_coefficient(&fit, 0, column.iter().copied(), ones(), Model::Fluctuation)
                .unwrap(),
            fit.estimates()[0].unwrap()
        );
    }
}
