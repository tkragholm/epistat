//! Inverse probability of treatment weighting from a logistic propensity
//! model, with outcome estimates whose variance includes the estimation of
//! the propensity model.
//!
//! # Weights
//!
//! The propensity `e_i = P(A_i = 1 | z_i) = expit(z_i' gamma)` is the fit of a
//! logistic regression of the treatment on the design `z` with the case
//! weights `s`. The weight of person `i` for the estimand is
//!
//! ```text
//!        treated          control           population
//! ATE    1 / e            1 / (1 - e)       everyone
//! ATT    1                e / (1 - e)       the treated
//! ATC    (1 - e) / e      1                 the controls
//! ATO    1 - e            e                 the overlap population, weight e (1 - e)
//! ```
//!
//! the weights of `WeightIt::weightit(method = "glm")` and of
//! `PSweight::PSweight` (`"IPW"`, `"treated"`, `"overlap"`). The overlap
//! weights of Li, Morgan and Zaslavsky (2018) balance the covariates of the
//! propensity model exactly and are bounded by 1.
//!
//! The mean outcome in each arm under the weights, `theta_a = sum s w A_a y /
//! sum s w A_a`, is the Hájek estimator, and their difference estimates the
//! effect in the population of the estimand.
//!
//! # Variance
//!
//! The outcome estimates are weighted least squares or generalised linear
//! models with the weights `s w`, the means a regression on the indicators of
//! the two arms, and their variance is that of the stacked estimating
//! equations of the propensity model and the outcome model, as in
//! [`crate::balance`]: `IF_i = H^-1 (U_i + B phi_i)` with `B = sum_j U_j
//! dlog_j'`, `phi_i` the influence of `gamma` from
//! `epistat_glm::Fit::influence_functions` and
//!
//! ```text
//!        treated           control
//! ATE    -(1 - e) z        e z
//! ATT    0                 z
//! ATC    -z                0
//! ATO    -e z              (1 - e) z
//! ```
//!
//! the derivative `dlog w / d gamma`. This is the M-estimation variance of
//! `WeightIt::glm_weightit` (`vcov = "asympt"`) and of `PSweight`, with the
//! `n` divisor, and with clusters the factor `G / (G - 1)`.
//! [`WeightVariance::Fixed`] leaves out `B phi_i` and takes the weights as
//! known, `glm_weightit`'s `vcov = "HC0"`; `survey::svyglm` gives the same
//! with the factor `n / (n - 1)`. Taking the weights as known overstates the
//! variance of the effect in the population and can understate that of the
//! effect on the treated (Lunceford and Davidian 2004; Reifeis and Hudgens
//! 2022).
//!
//! # Edge cases
//!
//! An estimand other than the four above, an arm without persons of positive
//! weight, a design without an intercept, and a propensity model that does
//! not converge, has an aliased column or has fitted probabilities
//! numerically 0 or 1 are errors. The weights are not truncated.
//! [`crate::positivity::propensity_overlap`] describes how far the
//! propensities of the two arms overlap.
//!
//! # References
//!
//! 1. Lunceford JK, Davidian M. Stratification and weighting via the
//!    propensity score in estimation of causal treatment effects: a
//!    comparative study. Stat Med. 2004;23(19):2937-60.
//! 2. Li F, Morgan KL, Zaslavsky AM. Balancing covariates via propensity score
//!    weighting. J Am Stat Assoc. 2018;113(521):390-400.
//! 3. Reifeis SA, Hudgens MG. On variance of the treatment effect in the
//!    treated when estimated by inverse probability weighting. Am J
//!    Epidemiol. 2022;191(6):1092-7.
//! 4. Greifer N. WeightIt: weighting for covariate balance in observational
//!    studies. R package, version 2.1.0.
//! 5. Zhou T, Tong G, Li F, Thomas LE, Li F. PSweight: an R package for
//!    propensity score weighting analysis. R J. 2022;14(1):282-300.

use epistat_core::{CaseWeights, Estimand};
use epistat_glm::{Family, Link};
use epistat_linalg::{Mat, MatRef};

use crate::balance::{
    BalanceWeights, GroupSummary, MeanDifference, OutcomeOptions, WeightVariance,
    WeightedRegression, summarise,
};
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_arms, check_design, check_intercept, check_separation, fit_glm, glm_data,
};
use crate::stack::{Nuisance, fit_influence, root_glm, weighted_glm};

/// The data of [`propensity_weights`].
#[derive(Debug, Clone, Copy)]
pub struct PropensityInput<'a> {
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The design of the propensity model, one row per person, with an
    /// intercept column.
    pub design: MatRef<'a, f64>,
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimates.
    pub weight: Option<CaseWeights<'a>>,
}

/// What [`propensity_weights`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PropensityOptions {
    /// The population the weights refer to: [`Estimand::Ate`], the default,
    /// [`Estimand::Att`], [`Estimand::Atc`] or [`Estimand::Ato`].
    pub estimand: Estimand,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

impl Default for PropensityOptions {
    fn default() -> Self {
        Self {
            estimand: Estimand::Ate,
            _extensible: epistat_core::Extensible::NEW,
        }
    }
}

/// Inverse probability of treatment weights and what the variance of the
/// estimates that use them needs.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct PropensityWeights {
    balance: BalanceWeights,
    propensity: Vec<f64>,
    coefficients: Vec<f64>,
}

/// The weight of a person in arm `treated` with propensity `e` for the
/// estimand, and `kappa` with `dlog w / d gamma = kappa z` for the logistic
/// model's coefficients `gamma`. The estimand is one of the ATE, ATT, ATC and
/// ATO, which the caller has checked.
pub(crate) fn treatment_weight(estimand: Estimand, treated: bool, e: f64) -> (f64, f64) {
    match (estimand, treated) {
        (Estimand::Att, true) | (Estimand::Atc, false) => (1.0, 0.0),
        (Estimand::Att, false) => (e / (1.0 - e), 1.0),
        (Estimand::Atc, true) => ((1.0 - e) / e, -1.0),
        (Estimand::Ato, true) => (1.0 - e, -e),
        (Estimand::Ato, false) => (e, 1.0 - e),
        (_, true) => (1.0 / e, -(1.0 - e)),
        (_, false) => (1.0 / (1.0 - e), e),
    }
}

impl PropensityWeights {
    /// The population the weights refer to.
    #[must_use]
    pub const fn estimand(&self) -> Estimand {
        self.balance.estimand()
    }

    /// The weight of each person, to be multiplied with the case weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        self.balance.weights()
    }

    /// The case weight of each person, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        self.balance.sample_weight()
    }

    /// Whether each person is treated.
    #[must_use]
    pub fn treatment(&self) -> &[bool] {
        self.balance.treatment()
    }

    /// The fitted propensity of each person.
    #[must_use]
    pub fn propensity(&self) -> &[f64] {
        &self.propensity
    }

    /// The coefficients of the propensity model, one per design column.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The summary of the weights of the treated.
    #[must_use]
    pub const fn treated(&self) -> GroupSummary {
        self.balance.treated()
    }

    /// The summary of the weights of the controls.
    #[must_use]
    pub const fn controls(&self) -> GroupSummary {
        self.balance.controls()
    }

    /// The Hájek mean outcome of each arm, their difference and their ratio,
    /// with the variance that includes the propensity model or, for
    /// [`WeightVariance::Fixed`], takes the weights as known.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for an outcome or clusters of another length than the
    /// treatment and an outcome that is not finite.
    pub fn mean_difference(
        &self,
        outcome: &[f64],
        cluster: Option<&[u32]>,
        options: &OutcomeOptions,
    ) -> Result<MeanDifference> {
        self.balance.mean_difference(outcome, cluster, options)
    }

    /// A weighted least squares regression of `outcome` on `design` with the
    /// weights `s w`, a marginal structural model, and its covariance.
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
        self.balance
            .weighted_regression(outcome, design, cluster, variance)
    }

    /// A generalised linear model of `outcome` on `design`, `family` Gaussian,
    /// binomial or Poisson with its canonical link, fitted with the weights `s
    /// w`, and its covariance, as `WeightIt::glm_weightit`.
    ///
    /// # Errors
    ///
    /// Those of [`PropensityWeights::weighted_regression`]; [`Error::Invalid`]
    /// for another family, and the errors of the fit.
    pub fn weighted_glm(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        family: Family,
        cluster: Option<&[u32]>,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        weighted_glm(
            self.sample_weight(),
            self.weights(),
            self.balance.nuisance(),
            outcome,
            design,
            family,
            cluster,
            variance,
        )
    }
}

/// Inverse probability of treatment weights from a logistic propensity model
/// of `treatment` on `design`, as the module documentation describes.
///
/// ```
/// use epistat_causal::balance::OutcomeOptions;
/// use epistat_causal::ipw::{PropensityInput, PropensityOptions, propensity_weights};
/// use epistat_linalg::Mat;
///
/// let n = 200;
/// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
/// let treatment: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
/// let outcome: Vec<f64> = (0..n)
///     .map(|i| f64::from(u8::from((i * 13) % 10 < 4 + usize::from(treatment[i]) * 2)))
///     .collect();
/// let design = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { age[i] });
/// let input = PropensityInput { treatment: &treatment, design: design.as_ref(), weight: None };
/// let w = propensity_weights(&input, &PropensityOptions::default())?;
/// let risks = w.mean_difference(&outcome, None, &OutcomeOptions::default())?;
/// assert!(risks.contrast.difference.se.is_some());
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for a design of another number of rows than the
/// treatment, without columns or with a value that is not finite, case
/// weights of another length and no persons; [`Error::Invalid`] for an
/// estimand other than the ATE, ATT, ATC and ATO, an arm without persons of
/// positive weight and a design without an intercept; [`Error::Separation`]
/// for fitted probabilities numerically 0 or 1; [`Error::Aliased`] and
/// [`Error::NotConverged`] for a propensity model that has an aliased column
/// or does not converge.
pub fn propensity_weights(
    input: &PropensityInput<'_>,
    opts: &PropensityOptions,
) -> Result<PropensityWeights> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    let estimand = opts.estimand;
    if !matches!(
        estimand,
        Estimand::Ate | Estimand::Att | Estimand::Atc | Estimand::Ato
    ) {
        return Err(Error::invalid(
            "estimand",
            "is not estimated; the estimands are ATE, ATT, ATC and ATO",
        ));
    }
    let z = input.design;
    check_design("design", z, n)?;
    check_intercept("design", z)?;
    let s = case_weights("weight", input.weight, n)?;
    check_arms(&s, input.treatment)?;
    let a: Vec<f64> = input
        .treatment
        .iter()
        .map(|&t| f64::from(u8::from(t)))
        .collect();
    let model = Model::Propensity;
    let data = glm_data(z, &a, Some(&s), None, model)?;
    let glm = root_glm(Family::Binomial, Link::Logit);
    let (fit, coefficients) = fit_glm(&glm, &data, model)?;
    let e = glm
        .predict(&fit, z, None)
        .map_err(|e| Error::fit(model, e))?;
    check_separation(&e)?;
    let influence = fit_influence(&fit, &data, model)?;
    let (weights, kappa): (Vec<f64>, Vec<f64>) = (0..n)
        .map(|i| treatment_weight(estimand, input.treatment[i], e[i]))
        .unzip();
    let dlog = Mat::from_fn(n, z.ncols(), |i, j| kappa[i] * z[(i, j)]);
    let treated = summarise(
        estimand != Estimand::Att,
        true,
        input.treatment,
        &s,
        &weights,
    );
    let controls = summarise(
        estimand != Estimand::Atc,
        false,
        input.treatment,
        &s,
        &weights,
    );
    let balance = BalanceWeights::new(
        estimand,
        weights,
        s,
        input.treatment.to_vec(),
        controls,
        treated,
        fit.iterations,
        Nuisance { influence, dlog },
    );
    Ok(PropensityWeights {
        balance,
        propensity: e,
        coefficients,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kappa_is_the_derivative_of_the_log_weight() {
        let expit = |t: f64| 1.0 / (1.0 + (-t).exp());
        for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
            for treated in [true, false] {
                let (eta, h) = (-0.4, 1e-6);
                let log_w = |t: f64| treatment_weight(estimand, treated, expit(t)).0.ln();
                let numeric = (log_w(eta + h) - log_w(eta - h)) / (2.0 * h);
                let exact = treatment_weight(estimand, treated, expit(eta)).1;
                assert!((numeric - exact).abs() < 1e-8, "{estimand} {treated}");
            }
        }
    }
}
