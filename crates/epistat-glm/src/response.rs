//! Inverse probability of response weights: a logistic model of being
//! complete, fitted to everyone, and the weights of the complete persons,
//! with what a stacked variance of a weighted outcome model needs.
//!
//! If data are missing at random given the variables of the response model,
//! an estimating equation summed over the complete persons, each weighted by
//! the inverse of its probability of being complete, is unbiased for the one
//! summed over everyone \[1, 2\]. The outcome models that use the weights
//! live with their estimators: weighted regressions in `epistat-causal` and
//! the weighted Cox model in `epistat-survival`.
//!
//! # Algorithm
//!
//! With $R_i = 1$ for a complete person, the sample weights $s_i$ and the
//! design $z_i$, the response model is the logistic regression of $R$ on $z$
//! fitted with the weights $s$, by [`Glm::fit`] until the coefficients stop
//! moving (a change below `1e-10`, by
//! [`ConvergenceRule::DevianceAndCoefficients`]),
//! so that the stacked equations are at their root, and
//!
//! $$
//! p_i = \operatorname{expit}(z_i^\top \alpha)
//! $$
//!
//! and the weights are $w_i = R_i / p_i$ unstabilised, and
//!
//! $$
//! w_i = R_i \pi / p_i, \qquad \pi = \frac{\sum_i s_i R_i}{\sum_i s_i}
//! $$
//!
//! stabilised.
//!
//! An outcome model fitted with the weights $s w$ leaves out the incomplete
//! persons, whose weight is 0. The parameters of the weights are
//! $\theta = (\alpha)$, or $(\alpha, \pi)$ when stabilised. Their influence
//! functions on their own scale, one row per person, are
//! [`GlmFit::influence_functions`] for $\alpha$,
//! $(X^\top W X)^{-1} z_i s_i (R_i - p_i)$, and
//! $s_i (R_i - \pi) / \sum_j s_j$ for $\pi$. The derivative of the log weight
//! of a complete person is
//!
//! $$
//! \frac{\partial \log w}{\partial \alpha} = -(1 - p) z, \qquad
//! \frac{\partial \log w}{\partial \pi} = \frac{1}{\pi}
//! $$
//!
//! and that of an incomplete person is 0: its weight is 0 whatever $\theta$
//! is, and it is not formed as a quotient. An outcome estimate $\beta$ with
//! the scores $U_i$ and the inverse $H^{-1}$ of the derivative of their sum
//! then has the influence functions
//!
//! $$
//! \mathrm{IF}_ i = H^{-1} (U_i + B \phi_i), \qquad
//! B = \sum_j U_j \Big(\frac{\partial \log w_j}{\partial \theta}\Big)^\top
//! $$
//!
//! with $\phi_i$ the influence of $\theta$ (Newey and McFadden \[3\], section
//! 6). An incomplete person adds $B \phi_i$ through the response model alone.
//!
//! # Edge cases
//!
//! No complete or no incomplete person of positive weight is an error, as is
//! a response model that does not converge or has an aliased column, and a
//! complete person whose fitted probability is below `10 * f64::EPSILON`, a
//! violation of positivity whose weight would be numerically infinite. The
//! response model may contain the outcome. The weights are not truncated.
//!
//! # References
//!
//! 1. Robins JM, Rotnitzky A, Zhao LP. Estimation of regression coefficients
//!    when some regressors are not always observed. J Am Stat Assoc.
//!    1994;89(427):846-66.
//! 2. Seaman SR, White IR. Review of inverse probability weighting for
//!    dealing with missing data. Stat Methods Med Res. 2013;22(3):278-95.
//! 3. Newey WK, McFadden D. Large sample estimation and hypothesis testing.
//!    In: Handbook of Econometrics, vol. 4. 1994. p. 2111-245.

use epistat_core::propensity::Stabilisation;
use epistat_core::{CaseWeights, FitError, FitPolicy, InputError};
use epistat_linalg::{Mat, MatRef};

use crate::fit::GlmFit;
use crate::{ConvergenceRule, Error, Family, Glm, GlmData, Link};

/// The `what` of the input error for a complete person whose fitted
/// probability of being complete is numerically 0.
pub const POSITIVITY: &str = "probability of being complete";

/// What [`ResponseModel::fit`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ResponseOptions {
    /// Whether the weights are multiplied by the weighted proportion of
    /// complete persons, [`Stabilisation::Marginal`].
    pub stabilisation: Stabilisation,
    /// What the logistic model of being complete accepts: non-convergence
    /// and separation are refused by default.
    pub policy: FitPolicy,
}

/// A fitted logistic model of being complete, the weights of the complete
/// persons, and the influence functions of the parameters of the weights;
/// see the [module](self).
#[derive(Debug, Clone)]
pub struct ResponseModel {
    fit: GlmFit,
    coefficients: Vec<f64>,
    probability: Vec<f64>,
    weights: Vec<f64>,
    sample_weight: Vec<f64>,
    complete: Vec<bool>,
    marginal: Option<f64>,
    influence: Mat<f64>,
    log_weight_gradient: Mat<f64>,
}

impl ResponseModel {
    /// Fits the logistic model of `complete` on `design`, observed on
    /// everyone, with the sample weights `sample_weight` (1 for each person
    /// when `None`), and forms the weights.
    ///
    /// ```
    /// use epistat_glm::response::{ResponseModel, ResponseOptions};
    /// use epistat_linalg::Mat;
    ///
    /// let n = 200;
    /// let z: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
    /// let complete: Vec<bool> =
    ///     (0..n).map(|i| (i * 7) % 10 < 6 + usize::from(z[i] > 0.0) * 2).collect();
    /// let design = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { z[i] });
    /// let model = ResponseModel::fit(&complete, design.as_ref(), None, &ResponseOptions::default())?;
    /// // The incomplete persons have weight 0, the complete ones at least 1.
    /// assert!(model.weights().iter().zip(&complete).all(|(w, c)| (*w >= 1.0) == *c));
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a design or weights of another length than
    /// `complete`, a value that is not finite and a negative weight, and,
    /// with `what` [`POSITIVITY`], for a complete person whose fitted
    /// probability is below `10 * f64::EPSILON`; [`Error::Invalid`] for no
    /// complete or no incomplete person of positive weight;
    /// [`Error::Aliased`] for a model with an aliased column; and the errors
    /// of [`Glm::fit_data`]. A model that did not converge or is separated
    /// and that [`ResponseOptions::policy`] does not accept is
    /// [`FitError::Refused`] with the weights inside.
    pub fn fit(
        complete: &[bool],
        design: MatRef<'_, f64>,
        sample_weight: Option<CaseWeights<'_>>,
        options: &ResponseOptions,
    ) -> Result<Self, FitError<Self, Error>> {
        let n = complete.len();
        crate::error::length("rows of the design", n, design.nrows())?;
        let s = match sample_weight {
            Some(w) => {
                crate::error::length("sample weights", n, w.len())?;
                w.as_slice().to_vec()
            }
            None => vec![1.0; n],
        };
        let r: Vec<f64> = complete.iter().map(|&c| f64::from(u8::from(c))).collect();
        let total = epistat_stats::sum::compensated(s.iter().copied());
        let pi = epistat_stats::sum::compensated((0..n).map(|i| s[i] * r[i])) / total;
        if !(pi > 0.0 && pi < 1.0) {
            return Err(Error::Invalid(
                "the response model needs complete and incomplete persons of positive weight",
            )
            .into());
        }
        let data = GlmData::builder(design, &r)
            .weights(CaseWeights::new(&s).map_err(Error::from)?)
            .build()?;
        let fit = Glm::new(Family::Binomial, Link::Logit)
            .convergence(ConvergenceRule::DevianceAndCoefficients(1e-10))
            .policy(options.policy)
            .fit_data(&data);
        crate::bind::finish(fit, |fit| {
            Self::weigh(fit, complete, design, &data, &s, pi, total, *options)
        })
    }

    /// The weights from the fitted response model `fit` of `data`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the fit, its data and what the weights are built from"
    )]
    fn weigh(
        fit: GlmFit,
        complete: &[bool],
        design: MatRef<'_, f64>,
        data: &GlmData<'_>,
        s: &[f64],
        pi: f64,
        total: f64,
        options: ResponseOptions,
    ) -> Result<Self, Error> {
        let n = complete.len();
        let r: Vec<f64> = complete.iter().map(|&c| f64::from(u8::from(c))).collect();
        let coefficients = fit
            .estimates()
            .iter()
            .enumerate()
            .map(|(column, c)| c.ok_or(Error::Aliased { column }))
            .collect::<Result<Vec<f64>, Error>>()?;
        let p = fit.fitted.clone();
        let eps10 = 10.0 * f64::EPSILON;
        if let Some(row) = (0..n).find(|&i| complete[i] && p[i] < eps10) {
            return Err(InputError::Domain {
                what: POSITIVITY,
                value: p[row],
                domain: "at least 10 * f64::EPSILON for a complete person",
                row: Some(row),
            }
            .into());
        }
        let scale = if options.stabilisation == Stabilisation::Marginal {
            pi
        } else {
            1.0
        };
        let weights: Vec<f64> = (0..n)
            .map(|i| if complete[i] { scale / p[i] } else { 0.0 })
            .collect();
        let q = design.ncols();
        let d = q + usize::from(options.stabilisation == Stabilisation::Marginal);
        let mut influence = Mat::<f64>::zeros(n, d);
        fit.checked(data)?
            .influence_into(influence.as_mut().subcols_mut(0, q))?;
        let mut log_weight_gradient = Mat::<f64>::zeros(n, d);
        for j in 0..q {
            for i in (0..n).filter(|&i| complete[i]) {
                log_weight_gradient[(i, j)] = -(1.0 - p[i]) * design[(i, j)];
            }
        }
        if options.stabilisation == Stabilisation::Marginal {
            for i in 0..n {
                influence[(i, q)] = s[i] * (r[i] - pi) / total;
                if complete[i] {
                    log_weight_gradient[(i, q)] = 1.0 / pi;
                }
            }
        }
        Ok(Self {
            fit,
            coefficients,
            probability: p,
            weights,
            sample_weight: s.to_vec(),
            complete: complete.to_vec(),
            marginal: (options.stabilisation == Stabilisation::Marginal).then_some(pi),
            influence,
            log_weight_gradient,
        })
    }

    /// The number of persons.
    #[must_use]
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    /// Whether there are no persons, which a fit never gives.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    /// The fit of the response model.
    #[must_use]
    pub const fn response_fit(&self) -> &GlmFit {
        &self.fit
    }

    /// The coefficients $\alpha$ of the response model.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The fitted probability of being complete of each person.
    #[must_use]
    pub fn probability(&self) -> &[f64] {
        &self.probability
    }

    /// The weight `w` of each person, 0 for an incomplete one, to be
    /// multiplied with the sample weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The sample weight of each person, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        &self.sample_weight
    }

    /// Whether each person is complete.
    #[must_use]
    pub fn complete(&self) -> &[bool] {
        &self.complete
    }

    /// The weighted proportion of complete persons $\pi$ for stabilised
    /// weights, `None` otherwise.
    #[must_use]
    pub const fn marginal(&self) -> Option<f64> {
        self.marginal
    }

    /// The number of parameters of the weights: the coefficients, and $\pi$
    /// when stabilised.
    #[must_use]
    pub fn n_params(&self) -> usize {
        self.influence.ncols()
    }

    /// The influence functions of the parameters of the weights on their own
    /// scale, one row per person and one column per parameter.
    #[must_use]
    pub fn influence(&self) -> MatRef<'_, f64> {
        self.influence.as_ref()
    }

    /// The derivative of the log weight of each person with respect to the
    /// parameters, one row per person, 0 for an incomplete person.
    #[must_use]
    pub fn log_weight_gradient(&self) -> MatRef<'_, f64> {
        self.log_weight_gradient.as_ref()
    }
}
