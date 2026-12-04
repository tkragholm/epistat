//! Inverse probability weighting for missing covariates: the complete cases,
//! each weighted by the inverse of its probability of being complete given
//! variables observed on everyone, with outcome models whose variance accounts
//! for the estimation of that probability (Robins, Rotnitzky and Zhao 1994;
//! Seaman and White 2013).
//!
//! If the data are missing at random given the variables of the response
//! model, the weighted complete-case estimating equations are unbiased, where
//! the unweighted ones are biased whenever being complete depends on the
//! outcome or on predictors of it outside the outcome model. The response
//! model may contain the outcome.
//!
//! # Algorithm
//!
//! With `R_i = 1` for a complete person, the response model is a logistic
//! regression of `R` on the design `z`, fitted to everyone with the sample
//! weights `s`, and
//!
//! ```text
//! p_i = P(R_i = 1 | z_i) = expit(z_i' alpha)
//! w_i = R_i / p_i                          unstabilised
//! w_i = R_i pi / p_i,  pi = sum s R / sum s    stabilised
//! ```
//!
//! The outcome model, a weighted least squares or generalised linear model, is
//! fitted with the weights `s w`, so an incomplete person, whose weight is 0,
//! does not enter it and its covariates may hold any finite value. The variance
//! stacks the estimating equations of `alpha` (and `pi`) and the outcome model,
//! as in [`crate::balance`]: `IF_i = H^-1 (U_i + B phi_i)` with `B = sum_j U_j
//! dlog_j'`, where for a complete person
//!
//! ```text
//! dlog w / d alpha = -(1 - p) z,    dlog w / d pi = 1 / pi
//! ```
//!
//! and an incomplete person has no outcome score, so no derivative is formed
//! for it. Its influence on `alpha` still enters through `phi_i`. Without
//! clusters the rule is the `n` divisor; with clusters the factor `G / (G -
//! 1)`, as the rest of the crate.
//!
//! # Edge cases
//!
//! No complete or no incomplete person, a design without an intercept, and a
//! complete person with a fitted probability numerically 0 (a violation of
//! positivity) are errors, as is a response model that does not fit. The
//! weights are not truncated.
//!
//! # References
//!
//! 1. Robins JM, Rotnitzky A, Zhao LP. Estimation of regression coefficients
//!    when some regressors are not always observed. J Am Stat Assoc.
//!    1994;89(427):846-66.
//! 2. Seaman SR, White IR. Review of inverse probability weighting for dealing
//!    with missing data. Stat Methods Med Res. 2013;22(3):278-95.
//! 3. Hernán MA, Hernández-Díaz S, Robins JM. A structural approach to
//!    selection bias. Epidemiology. 2004;15(5):615-25.
//! 4. Newey WK, McFadden D. Large sample estimation and hypothesis testing. In:
//!    Handbook of Econometrics, vol. 4. 1994. p. 2111-245.

use epistat_core::CaseWeights;
use epistat_glm::{Family, Link};
use epistat_linalg::{Mat, MatRef};

use crate::balance::{GroupSummary, WeightVariance, WeightedRegression, summarise};
use crate::error::{Error, Model, Result, empty};
use crate::shared::{case_weights, check_design, check_intercept, compensated, fit_glm, glm_data};
use crate::stack::{Nuisance, fit_influence, root_glm, weighted_glm, weighted_regression};

/// The data of [`response_weights`].
#[derive(Debug, Clone, Copy)]
pub struct ResponseInput<'a> {
    /// Whether each person's data are complete.
    pub complete: &'a [bool],
    /// The design of the response model, observed on everyone, with an
    /// intercept column.
    pub design: MatRef<'a, f64>,
    /// Sample weights, 1 for each person when `None`.
    pub weight: Option<CaseWeights<'a>>,
}

/// What [`response_weights`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ResponseOptions {
    /// Whether the weights are multiplied by the weighted proportion of
    /// complete persons.
    pub stabilise: bool,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

/// The weights of [`response_weights`] and what the variance of the
/// estimates that use them needs.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ResponseWeights {
    weights: Vec<f64>,
    sample_weight: Vec<f64>,
    probability: Vec<f64>,
    coefficients: Vec<f64>,
    complete: GroupSummary,
    nuisance: Nuisance,
}

impl ResponseWeights {
    /// The weight of each person, 0 for an incomplete one, to be multiplied
    /// with the sample weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The sample weight of each person, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        &self.sample_weight
    }

    /// The fitted probability of being complete of each person.
    #[must_use]
    pub fn probability(&self) -> &[f64] {
        &self.probability
    }

    /// The coefficients of the response model.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The summary of the weights of the complete persons.
    #[must_use]
    pub const fn complete(&self) -> GroupSummary {
        self.complete
    }

    /// A weighted least squares regression of `outcome` on `design` over the
    /// complete persons with the weights `s w`, and the covariance of its
    /// influence functions, clustered when clusters are given. The rows of
    /// incomplete persons may hold any finite value.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for values of different lengths, a design without
    /// columns and a value that is not finite; [`Error::Aliased`] for a design
    /// column that is aliased among the complete persons.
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
            &self.nuisance,
            outcome,
            design,
            cluster,
            variance,
        )
    }

    /// A generalised linear model of `outcome` on `design` over the complete
    /// persons, `family` Gaussian, binomial or Poisson with its canonical
    /// link, fitted with the weights `s w`, and the covariance of its
    /// influence functions.
    ///
    /// # Errors
    ///
    /// Those of [`ResponseWeights::weighted_regression`]; [`Error::Invalid`]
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
            &self.sample_weight,
            &self.weights,
            &self.nuisance,
            outcome,
            design,
            family,
            cluster,
            variance,
        )
    }
}

/// Inverse probability of response weights from a logistic model of being
/// complete, as the module documentation describes.
///
/// ```
/// use epistat_causal::balance::WeightVariance;
/// use epistat_causal::missing::{ResponseInput, ResponseOptions, response_weights};
/// use epistat_linalg::Mat;
///
/// let n = 200;
/// let z: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
/// let complete: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 6 + usize::from(z[i] > 0.0) * 2).collect();
/// let design = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z[i] });
/// let input = ResponseInput { complete: &complete, design: design.as_ref(), weight: None };
/// let w = response_weights(&input, &ResponseOptions::default())?;
/// let y: Vec<f64> = (0..n).map(|i| 1.0 + z[i] + ((i * 13) % 7) as f64 / 7.0).collect();
/// let x = Mat::from_fn(n, 1, |_, _| 1.0);
/// let mean = w.weighted_regression(&y, x.as_ref(), None, WeightVariance::Estimated)?;
/// assert!(mean.se(0).is_some());
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons and a value
/// that is not finite; [`Error::Invalid`] for no complete or no incomplete
/// person of positive weight and a design without an intercept;
/// [`Error::Separation`] for a complete person whose fitted probability is
/// numerically 0; [`Error::Aliased`], [`Error::NotConverged`] and
/// [`Error::Fit`] for a response model that has an aliased column, does not
/// converge or does not fit.
pub fn response_weights(
    input: &ResponseInput<'_>,
    opts: &ResponseOptions,
) -> Result<ResponseWeights> {
    let n = input.complete.len();
    if n == 0 {
        return Err(empty("complete"));
    }
    check_design("design", input.design, n)?;
    check_intercept("design", input.design)?;
    let s = case_weights("weight", input.weight, n)?;
    let r: Vec<f64> = input
        .complete
        .iter()
        .map(|&c| f64::from(u8::from(c)))
        .collect();
    let total = compensated(s.iter().copied());
    let pi = compensated((0..n).map(|i| s[i] * r[i])) / total;
    if pi <= 0.0 || pi >= 1.0 {
        return Err(Error::invalid(
            "complete",
            "needs complete and incomplete persons of positive weight",
        ));
    }
    let model = Model::Response;
    let z = input.design;
    let (fit, alpha) = fit_glm(
        &root_glm(Family::Binomial, Link::Logit),
        &glm_data(z, &r, Some(&s), None, model)?,
        model,
    )?;
    let p = fit.fitted.clone();
    let eps10 = 10.0 * f64::EPSILON;
    if let Some(row) = (0..n).find(|&i| input.complete[i] && p[i] < eps10) {
        return Err(Error::Separation { model, row });
    }
    let scale = if opts.stabilise { pi } else { 1.0 };
    let w: Vec<f64> = (0..n)
        .map(|i| if input.complete[i] { scale / p[i] } else { 0.0 })
        .collect();
    let q = z.ncols();
    let d = q + usize::from(opts.stabilise);
    let alpha_influence = fit_influence(&fit, z, &r);
    let mut influence = Mat::<f64>::zeros(n, d);
    let mut dlog = Mat::<f64>::zeros(n, d);
    for i in 0..n {
        for j in 0..q {
            influence[(i, j)] = alpha_influence[j][i];
            if input.complete[i] {
                dlog[(i, j)] = -(1.0 - p[i]) * z[(i, j)];
            }
        }
        if opts.stabilise {
            influence[(i, q)] = s[i] * (r[i] - pi) / total;
            if input.complete[i] {
                dlog[(i, q)] = 1.0 / pi;
            }
        }
    }
    let complete = summarise(true, true, input.complete, &s, &w);
    Ok(ResponseWeights {
        weights: w,
        sample_weight: s,
        probability: p,
        coefficients: alpha,
        complete,
        nuisance: Nuisance { influence, dlog },
    })
}
