//! Natural direct and indirect effects by weighting: the nested means
//! $\mathbb{E}[Y(a, M(a^{\prime}))]$ as weighted means of the outcome among
//! the persons at exposure level $a$, with weights from the propensity model
//! and either a mediator model or a model of the exposure given the mediator.
//!
//! # Estimator
//!
//! With exposure $A$ at the exposed level $a$ or the reference $a^\ast$,
//! mediator $M$, outcome $Y$, covariates $C$, case weights $w$ and the
//! propensity $\Pr(A = a \mid C)$ from a logistic model on $(1, C)$, the mean
//! with the exposure at $e$ and the mediator as under $m$ is the Hájek mean
//!
//! $$
//! y(e, m) = \frac{\sum_{A_i = e} w_i W_i Y_i}{\sum_{A_i = e} w_i W_i}
//! $$
//!
//! with one of two weights, equal by Bayes' rule when the models are right:
//!
//! $$
//! \begin{aligned}
//! &\text{MediatorRatio:} && W = \frac{f(M \mid m, C)}{f(M \mid e, C) \Pr(A = e \mid C)} \cr
//! &\text{ExposureModels:} && W = \frac{\Pr(A = m \mid M, C)}{\Pr(A = e \mid M, C) \Pr(A = m \mid C)}
//! \end{aligned}
//! $$
//!
//! [`WeightingForm::MediatorRatio`] is the ratio of mediator probabilities of
//! Hong (2010), with $f$ from a model of the mediator on $(1, A, C)$: a
//! logistic model of a binary mediator, or a normal linear model with
//! variance $s^2 = \sum w r^2 / \sum w$, whose density ratio is
//! $\exp(-(r_m^2 - r_e^2) / (2 s^2))$ with $r$ the residual under each level.
//! [`WeightingForm::ExposureModels`] replaces the mediator model with a
//! logistic model of the exposure on $(1, M, C)$ (Huber 2014; VanderWeele
//! and Vansteelandt 2014), which needs no model of the mediator's
//! distribution and suits a continuous mediator or several mediators as
//! columns of $M$. With $e = m$ both weights are $1 / \Pr(A = e \mid C)$,
//! inverse probability of treatment weighting.
//!
//! With a binary mediator and the ratio form, the controlled direct effect
//! at mediator level $m^\ast$ is $y(a, m^\ast) - y(a^\ast, m^\ast)$, each the
//! Hájek mean among the persons at $A = e$ and $M = m^\ast$ with the weight
//! $1 / (\Pr(M = m^\ast \mid e, C) \Pr(A = e \mid C))$.
//!
//! # Variance
//!
//! Each mean solves
//! $\sum_i w_i \mathbf{1}(A_i = e) W_i(\phi) (Y_i - y) = 0$, stacked with the
//! score equations of the models, whose coefficients and residual variance
//! are $\phi$. On the dfbeta scale its influence is
//!
//! $$
//! \begin{aligned}
//! \mathrm{IF}_ i &= ( U_i + B \phi_i ) / S, & U_i &= w_i \mathbf{1}(A_i = e) W_i (Y_i - y), \cr
//! B &= \textstyle\sum_j U_j \thinspace \partial \log W_j / \partial \phi, & S &= \textstyle\sum_j w_j \mathbf{1}(A_j = e) W_j
//! \end{aligned}
//! $$
//!
//! with $\phi_i$ the influence of the models' parameters (`sandwich`'s estfun
//! times bread for each model, $w_i (r_i^2 - s^2) / \sum w$ for $s^2$), and,
//! for a logistic model of a binary $V$ with linear predictor $x^\top b$,
//! $\partial \log \Pr(V = v \mid x) / \partial b = (v - \Pr(V = 1 \mid x)) x$.
//! The effects are differences of the means, with the difference of their
//! influences, and the variances those of `Influence::variance` with the
//! crate's rule (the $n$ divisor without clusters, $G / (G - 1)$ with $G$
//! clusters).
//!
//! # Edge cases
//!
//! The exposure is binary: every value is the exposed or the reference
//! level, and both levels need persons of positive weight. A logistic model
//! needs a mediator of 0 and 1, and the controlled direct effect a mediator
//! level of 0 or 1 that persons at each exposure level have. A model that
//! does not converge or has an aliased column is an error, as is a fitted
//! propensity numerically 0 or 1. The covariate values of
//! [`MediationInput::covariates_at`] are refused, since the means average
//! over the covariates.
//!
//! # References
//!
//! 1. Hong G. Ratio of mediator probability weighting for estimating natural
//!    direct and indirect effects. In: Proceedings of the American
//!    Statistical Association, Biometrics Section. Alexandria, VA: American
//!    Statistical Association; 2010. p. 2401-15.
//! 2. Huber M. Identifying causal mechanisms (primarily) based on inverse
//!    probability weighting. J Appl Econom. 2014;29(6):920-43.
//! 3. VanderWeele TJ, Vansteelandt S. Mediation analysis with multiple
//!    mediators. Epidemiol Methods. 2014;2(1):95-115.
//! 4. Lange T, Vansteelandt S, Bekaert M. A simple unified approach for
//!    estimating natural direct and indirect effects. Am J Epidemiol.
//!    2012;176(3):190-5.
//! 5. Stefanski LA, Boos DD. The calculus of M-estimation. Am Stat.
//!    2002;56(1):29-38.

use epistat_core::{
    Acceptances, CodeOrder, Diagnostics, Estimator, FitError, FitPolicy, Level, Missing, Table,
    Weights,
};
use epistat_glm::{Family, Link};
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};
use epistat_stats::logistic::expit;

use super::marginal::{FittedModel, MarginalMediation, NestedMeans, finish};
use super::{
    ExposureLevels, MediationInput, Regression, mediation_roles, residual_variance_influence,
};
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_arms, check_finite, check_len, compensated, finite_design, fit_glm,
    glm_data, is_binary,
};
use crate::stack::{NuisanceRef, estimated_influence, fit_influence, root_glm};
use epistat_kernels::math;

/// The weights of [`MediateWeighting`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum WeightingForm {
    /// The ratio of the mediator's probabilities (or densities) under the two
    /// exposure levels, from a model of the mediator.
    #[default]
    MediatorRatio,
    /// The ratio of the exposure's probabilities given the mediator, from a
    /// logistic model of the exposure on the mediator and the covariates.
    ExposureModels,
}

/// What the weighting estimator does besides the data, as the specification
/// gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WeightingOptions {
    /// The weights, by default [`WeightingForm::MediatorRatio`].
    pub form: WeightingForm,
    /// The model of the mediator for [`WeightingForm::MediatorRatio`],
    /// linear by default.
    pub mediator_model: Regression,
    /// The exposed level `a`, by default 1.
    pub exposed: f64,
    /// The reference level $a^\ast$, by default 0.
    pub reference: f64,
    /// The mediator level of the controlled direct effect, 0 or 1, by
    /// default 0; the effect is given for a logistic mediator model with
    /// [`WeightingForm::MediatorRatio`].
    pub mediator_level: f64,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    /// What the models accept of a fit they flag.
    pub policy: FitPolicy,
}

/// The weight of each person in the mean of one exposure level, 0 outside
/// it, and the derivative of its logarithm in the parameters, `n x d`.
struct Target {
    weight: Vec<f64>,
    dlog: Mat<f64>,
}

/// The Hájek mean of `y` with the weights `w W` of `target` and its
/// influence on the dfbeta scale, with the parameters' influences $\phi$.
fn hajek(
    target: &Target,
    omega: &[f64],
    y: &[f64],
    phi: MatRef<'_, f64>,
) -> Result<(f64, Vec<f64>)> {
    let n = y.len();
    let total = compensated((0..n).map(|i| omega[i] * target.weight[i]));
    if total <= 0.0 {
        return Err(Error::invalid(
            "mediator_level",
            "no person of an exposure level has the mediator at the level of the controlled direct effect",
        ));
    }
    let theta = compensated((0..n).map(|i| omega[i] * target.weight[i] * y[i])) / total;
    let scores = Mat::from_fn(n, 1, |i, _| omega[i] * target.weight[i] * (y[i] - theta));
    let bread = Mat::from_fn(1, 1, |_, _| 1.0 / total);
    let columns = estimated_influence(
        bread.as_ref(),
        scores.as_ref(),
        Some(NuisanceRef::Matrices {
            influence: phi,
            dlog: target.dlog.as_ref(),
        }),
    );
    Ok((theta, columns.values))
}

/// `P(V = v | x)` of a logistic model with `P(V = 1 | x) = p`.
fn probability(v: f64, p: f64) -> f64 {
    if v > 0.5 { p } else { 1.0 - p }
}

/// Natural direct and indirect effects by weighting: the nested means
/// `E[Y(a, M(a'))]` as Hájek means of the outcome, with the variance of the
/// stacked estimating equations of the means and the models.
///
/// The propensity model is the logistic model of being at the exposed level
/// on `(1, C)`; the mediator model, of the mediator on `(1, A, C)`; and the
/// model of the exposure given the mediator, of being at the exposed level
/// on `(1, M, C)`, each fitted with the case weights. Their coefficients are
/// in [`MarginalMediation::models`], in that order.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons and a value
/// that is not finite; [`Error::Invalid`] for an exposure with a value other
/// than the two levels or a level without persons of positive weight, equal
/// levels, a logistic model of a mediator that is not 0 and 1, covariate
/// values given, and a mediator level of the controlled direct effect other
/// than 0 and 1 or that no one at an exposure level has; [`Error::Aliased`] and
/// [`Error::Fit`] for a model that has an aliased column or does not fit, and
/// a refusal of the nuisance policy for one that does not converge;
/// [`Error::Separation`] for a
/// fitted probability of the exposure numerically 0 or 1.
pub(crate) fn mediate_weighting(
    input: &MediationInput<'_>,
    opts: &WeightingOptions,
) -> Result<MarginalMediation> {
    let n = input.outcome.len();
    if n == 0 {
        return Err(empty("outcome"));
    }
    check_len("exposure", input.exposure.len(), n)?;
    check_len("mediator", input.mediator.len(), n)?;
    check_len("covariates", input.covariates.nrows(), n)?;
    check_finite("outcome", input.outcome)?;
    check_finite("exposure", input.exposure)?;
    check_finite("mediator", input.mediator)?;
    finite_design("covariates", input.covariates)?;
    if let Some(cl) = input.cluster {
        check_len("cluster", cl.len(), n)?;
    }
    if input.covariates_at.is_some() {
        return Err(Error::invalid(
            "covariates_at",
            "the weighting estimator averages over the covariates and takes no covariate values",
        ));
    }
    let omega = case_weights("weight", input.weight, n)?;
    if !(opts.exposed.is_finite() && opts.reference.is_finite()) {
        return Err(Error::invalid(
            "options",
            "the exposure levels must be finite",
        ));
    }
    #[expect(clippy::float_cmp, reason = "the levels are compared as given")]
    {
        if opts.exposed == opts.reference {
            return Err(Error::invalid(
                "options",
                "the exposed and reference levels are equal",
            ));
        }
        if input
            .exposure
            .iter()
            .any(|&x| x != opts.exposed && x != opts.reference)
        {
            return Err(Error::invalid(
                "exposure",
                "weighting needs every exposure at the exposed or the reference level",
            ));
        }
    }
    #[expect(clippy::float_cmp, reason = "the levels are compared as given")]
    let exposed: Vec<bool> = input.exposure.iter().map(|&x| x == opts.exposed).collect();
    check_arms(&omega, &exposed)?;
    let ratio = opts.form == WeightingForm::MediatorRatio;
    let binary_mediator = ratio && opts.mediator_model == Regression::Logistic;
    if binary_mediator && !is_binary(input.mediator) {
        return Err(Error::invalid(
            "mediator",
            "a logistic model needs values of 0 and 1",
        ));
    }
    #[expect(clippy::float_cmp, reason = "a binary level is exactly 0 or 1")]
    if binary_mediator && opts.mediator_level != 0.0 && opts.mediator_level != 1.0 {
        return Err(Error::invalid(
            "mediator_level",
            "the controlled direct effect of a binary mediator needs a level of 0 or 1",
        ));
    }
    let c = input.covariates;
    let q = c.ncols();
    let t: Vec<f64> = exposed.iter().map(|&e| f64::from(u8::from(e))).collect();
    let logistic = root_glm(Family::Binomial, Link::Logit).policy(opts.policy);

    // The propensity model of being at the exposed level.
    let z = Mat::from_fn(n, 1 + q, |i, j| if j == 0 { 1.0 } else { c[(i, j - 1)] });
    let model = Model::Propensity;
    let data = glm_data(z.as_ref(), &t, Some(&omega), None, model)?;
    let (fit, gamma) = fit_glm(&logistic, &data, model)?;
    let e = fit.fitted().to_vec();
    check_extreme(&e, &omega, model)?;
    let phi_e = fit_influence(&fit, &data, model)?;
    let pe = gamma.len();
    let mut models = vec![FittedModel {
        model,
        coefficients: gamma,
        residual_variance: None,
    }];

    // The second model, its influences and what the weights need.
    let level = |x: bool| if x { opts.exposed } else { opts.reference };
    let second = if ratio {
        let x = |a: f64| {
            Mat::from_fn(n, 2 + q, move |i, j| match j {
                0 => 1.0,
                1 => a,
                _ => c[(i, j - 2)],
            })
        };
        let observed = Mat::from_fn(n, 2 + q, |i, j| match j {
            0 => 1.0,
            1 => input.exposure[i],
            _ => c[(i, j - 2)],
        });
        let model = Model::Mediator;
        let data = glm_data(observed.as_ref(), input.mediator, Some(&omega), None, model)?;
        let glm = match opts.mediator_model {
            Regression::Linear => root_glm(Family::Gaussian, Link::Identity).policy(opts.policy),
            Regression::Logistic => logistic,
        };
        let (fit, beta) = fit_glm(&glm, &data, model)?;
        let phi = fit_influence(&fit, &data, model)?;
        let linear = opts.mediator_model == Regression::Linear;
        let mut s2_column = vec![0.0; n];
        let s2 = linear.then(|| {
            residual_variance_influence(input.mediator, fit.fitted(), &omega, &mut s2_column)
        });
        let designs = [x(level(false)), x(level(true))];
        let eta: [Vec<f64>; 2] = core::array::from_fn(|l| {
            (0..n)
                .map(|i| (0..beta.len()).map(|j| designs[l][(i, j)] * beta[j]).sum())
                .collect()
        });
        models.push(FittedModel {
            model,
            coefficients: beta,
            residual_variance: s2,
        });
        Second::Mediator {
            phi,
            s2: s2.map(|s| (s, s2_column)),
            designs,
            eta,
        }
    } else {
        let x = Mat::from_fn(n, 2 + q, |i, j| match j {
            0 => 1.0,
            1 => input.mediator[i],
            _ => c[(i, j - 2)],
        });
        let model = Model::MediatorPropensity;
        let data = glm_data(x.as_ref(), &t, Some(&omega), None, model)?;
        let (fit, delta) = fit_glm(&logistic, &data, model)?;
        check_extreme(fit.fitted(), &omega, model)?;
        let phi = fit_influence(&fit, &data, model)?;
        let p = fit.fitted().to_vec();
        models.push(FittedModel {
            model,
            coefficients: delta,
            residual_variance: None,
        });
        Second::Exposure { phi, design: x, p }
    };

    // The parameters' influences, the propensity model's first.
    let d = pe + second.width();
    let phi = Mat::from_fn(n, d, |i, j| {
        if j < pe {
            phi_e[(i, j)]
        } else {
            second.influence(i, j - pe)
        }
    });
    let target = |ev: bool, mv: bool| -> Target {
        let mut weight = vec![0.0; n];
        let mut dlog = Mat::<f64>::zeros(n, d);
        let (ei, mi) = (usize::from(ev), usize::from(mv));
        for i in 0..n {
            if exposed[i] != ev || omega[i] <= 0.0 {
                continue;
            }
            // The propensity of the denominator: of `e` for the ratio of
            // mediator probabilities, of `m` for the exposure models.
            let tv = f64::from(u8::from(if ratio { ev } else { mv }));
            for j in 0..pe {
                dlog[(i, j)] = -(tv - e[i]) * z[(i, j)];
            }
            let r = second.ratio_into(i, ei, mi, input.mediator[i], &mut dlog, pe);
            weight[i] = r / probability(tv, e[i]);
        }
        Target { weight, dlog }
    };
    let mut theta = [0.0; 4];
    let mut values = Vec::with_capacity(5 * n);
    for (k, (ev, mv)) in [(true, true), (true, false), (false, true), (false, false)]
        .into_iter()
        .enumerate()
    {
        let (value, column) = hajek(&target(ev, mv), &omega, input.outcome, phi.as_ref())?;
        theta[k] = value;
        values.extend(column);
    }
    let cde = if binary_mediator {
        let level_m = opts.mediator_level;
        let Second::Mediator { designs, eta, .. } = &second else {
            unreachable!("the ratio form has a mediator model")
        };
        let mut means = [(0.0, Vec::new()), (0.0, Vec::new())];
        for (slot, ev) in means.iter_mut().zip([true, false]) {
            let mut weight = vec![0.0; n];
            let mut dlog = Mat::<f64>::zeros(n, d);
            let ei = usize::from(ev);
            #[expect(clippy::float_cmp, reason = "a binary mediator is exactly 0 or 1")]
            for i in 0..n {
                if exposed[i] != ev || omega[i] <= 0.0 || input.mediator[i] != level_m {
                    continue;
                }
                let tv = f64::from(u8::from(ev));
                let pz = probability(tv, e[i]);
                let p = expit(eta[ei][i]);
                for j in 0..pe {
                    dlog[(i, j)] = -(tv - e[i]) * z[(i, j)];
                }
                for j in 0..d - pe {
                    dlog[(i, pe + j)] = -(level_m - p) * designs[ei][(i, j)];
                }
                weight[i] = 1.0 / (pz * probability(level_m, p));
            }
            *slot = hajek(
                &Target { weight, dlog },
                &omega,
                input.outcome,
                phi.as_ref(),
            )?;
        }
        let column: Vec<f64> = (0..n).map(|i| means[0].1[i] - means[1].1[i]).collect();
        values.extend(column);
        Some(means[0].0 - means[1].0)
    } else {
        None
    };
    let used = omega.iter().filter(|&&w| w > 0.0).count();
    finish(
        NestedMeans { theta, cde, values },
        n,
        used,
        input.cluster,
        opts.level,
        models,
    )
}

/// The model that gives the ratio in the weights besides the propensity.
enum Second {
    /// The mediator model: its influences, its residual variance with that
    /// variance's influences for a linear model, its designs and linear
    /// predictors with the exposure at the reference (0) and exposed (1)
    /// level.
    Mediator {
        phi: Mat<f64>,
        s2: Option<(f64, Vec<f64>)>,
        designs: [Mat<f64>; 2],
        eta: [Vec<f64>; 2],
    },
    /// The model of the exposure given the mediator: its influences, design
    /// and fitted probabilities of the exposed level.
    Exposure {
        phi: Mat<f64>,
        design: Mat<f64>,
        p: Vec<f64>,
    },
}

impl Second {
    /// The number of parameters.
    fn width(&self) -> usize {
        match self {
            Self::Mediator { phi, s2, .. } => phi.ncols() + usize::from(s2.is_some()),
            Self::Exposure { phi, .. } => phi.ncols(),
        }
    }

    /// The influence of person `i` on parameter `j`.
    fn influence(&self, i: usize, j: usize) -> f64 {
        match self {
            Self::Mediator { phi, s2, .. } => match s2 {
                Some((_, column)) if j == phi.ncols() => column[i],
                _ => phi[(i, j)],
            },
            Self::Exposure { phi, .. } => phi[(i, j)],
        }
    }

    /// The ratio in person `i`'s weight besides the propensity, for the
    /// exposure at level `e` and the mediator as under level `m` (1 exposed,
    /// 0 reference), after writing the derivative of its logarithm into
    /// `dlog` from column `offset`.
    fn ratio_into(
        &self,
        i: usize,
        e: usize,
        m: usize,
        mediator: f64,
        dlog: &mut Mat<f64>,
        offset: usize,
    ) -> f64 {
        match self {
            Self::Mediator {
                phi,
                s2,
                designs,
                eta,
            } => {
                let p = phi.ncols();
                match s2 {
                    None => {
                        let (pm, pe) = (expit(eta[m][i]), expit(eta[e][i]));
                        for j in 0..p {
                            dlog[(i, offset + j)] = (mediator - pm) * designs[m][(i, j)]
                                - (mediator - pe) * designs[e][(i, j)];
                        }
                        probability(mediator, pm) / probability(mediator, pe)
                    }
                    Some((s2, _)) => {
                        let (rm, re) = (mediator - eta[m][i], mediator - eta[e][i]);
                        for j in 0..p {
                            dlog[(i, offset + j)] =
                                (rm * designs[m][(i, j)] - re * designs[e][(i, j)]) / s2;
                        }
                        let squares = rm * rm - re * re;
                        dlog[(i, offset + p)] = squares / (2.0 * s2 * s2);
                        math::exp(-squares / (2.0 * s2))
                    }
                }
            }
            Self::Exposure { phi, design, p } => {
                let (ev, mv) = (e as f64, m as f64);
                for j in 0..phi.ncols() {
                    dlog[(i, offset + j)] = (mv - ev) * design[(i, j)];
                }
                probability(mv, p[i]) / probability(ev, p[i])
            }
        }
    }
}

/// Refuses a fitted probability below `10 * f64::EPSILON` or above `1 - 10 *
/// f64::EPSILON` of a person of positive weight.
fn check_extreme(p: &[f64], omega: &[f64], model: Model) -> Result<()> {
    let eps10 = 10.0 * f64::EPSILON;
    match (0..p.len()).find(|&i| omega[i] > 0.0 && (p[i] < eps10 || p[i] > 1.0 - eps10)) {
        Some(row) => Err(Error::Separation { model, row }),
        None => Ok(()),
    }
}

epistat_core::spec! {
    /// Natural direct and indirect effects by weighting, as
    /// `CMAverse::cmest(model = "wb")`: the outcome, exposure, mediator,
    /// case weights and clusters by name, the covariates of the models, and
    /// the two levels of the exposure contrasted. The nested means are Hájek
    /// means of the outcome, with the variance of the stacked estimating
    /// equations of the means and the models.
    ///
    /// ```
    /// use epistat_causal::mediation::{ExposureLevels, MediateWeighting};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 400;
    /// let c: Vec<f64> = (0..n).map(|i| ((i * 7) % 10) as f64 / 10.0).collect();
    /// let a: Vec<f64> = (0..n).map(|i| f64::from(u8::from((i * 13) % 10 < 3 + (i % 4)))).collect();
    /// let m: Vec<f64> = (0..n).map(|i| 0.5 * a[i] + c[i] + ((i * 17) % 7) as f64 / 7.0).collect();
    /// let y: Vec<f64> = (0..n).map(|i| a[i] + 2.0 * m[i] + ((i * 5) % 11) as f64 / 11.0).collect();
    /// let data = Table::builder()
    ///     .col("y", &y).col("a", &a).col("m", &m).col("c", &c)
    ///     .build()?;
    /// let fit = MediateWeighting::new(ExposureLevels { exposed: 1.0, reference: 0.0 })
    ///     .outcome("y")
    ///     .exposure("a")
    ///     .mediator("m")
    ///     .terms(Terms::new().numeric("c"))
    ///     .fit(&data)?;
    /// assert!(fit.total_indirect().se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct MediateWeighting {
        required {
            /// The exposed and reference levels of the exposure.
            levels / get_levels: ExposureLevels, r "astar";
        }
        optional {
            /// The covariates of the models.
            terms / get_terms: Terms as into = Terms::new(), r "basec";
            /// The weights: the ratio of the mediator's probabilities by
            /// default, or the exposure's given the mediator.
            form / get_form: WeightingForm = WeightingForm::MediatorRatio, r _;
            /// The model of the mediator of [`WeightingForm::MediatorRatio`].
            mediator_model / get_mediator_model: Regression = Regression::Linear, r "mreg";
            /// The mediator level of the controlled direct effect, 0 or 1;
            /// the effect is given for a logistic mediator model with
            /// [`WeightingForm::MediatorRatio`].
            mediator_level / get_mediator_level: f64 = 0.0, r "mval";
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r _;
            /// What the propensity, mediator and exposure models accept of a
            /// fit they flag: non-convergence and separation are refused
            /// unless accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "outcome";
            /// The column of the exposure: a number, or a bool or 0 and 1.
            exposure / get_exposure: String as into, r "exposure";
            /// The column of the mediator: a number, or a bool or 0 and 1.
            mediator / get_mediator: String as into, r "mediator";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r _;
            /// The column of the clusters.
            cluster / get_cluster: String as into, r _;
        }
    }
}

impl MediateWeighting {
    /// The effects from `data`, the roles read from the columns the
    /// specification names and the covariates' design built from its terms
    /// with each factor and bool coded against its reference level and no
    /// column of ones, since the models add their own intercept.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Unsupported`] for frequency weights; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        let roles = mediation_roles!(self, None);
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let mut fit = self.fit_data(&bound.input(None)?)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The effects on the columns of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles and terms are not read.
    ///
    /// The propensity model is the logistic model of being at the exposed
    /// level on `(1, C)`; the mediator model, of the mediator on `(1, A,
    /// C)`; and the model of the exposure given the mediator, of being at
    /// the exposed level on `(1, M, C)`, each fitted with the case weights.
    /// Their coefficients are in [`MarginalMediation::models`], in that
    /// order.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons and a value that is not finite;
    /// [`Error::Invalid`] for an exposure with a value other than the two
    /// levels or a level without persons of positive weight, equal levels, a
    /// logistic model of a mediator that is not 0 and 1, covariate values
    /// given, and a mediator level of the controlled direct effect other
    /// than 0 and 1 or that no one at an exposure level has;
    /// [`Error::Aliased`] and [`Error::Fit`] for a model that has an
    /// aliased column or does not fit, and a refusal of the nuisance policy
    /// for one that does not converge;
    /// [`Error::Separation`] for a fitted probability of the exposure
    /// numerically 0 or 1.
    pub fn fit_data(
        &self,
        input: &MediationInput<'_>,
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        let opts = WeightingOptions {
            form: self.form,
            mediator_model: self.mediator_model,
            exposed: self.levels.exposed,
            reference: self.levels.reference,
            mediator_level: self.mediator_level,
            level: self.level,
            policy: self.nuisance_policy,
        };
        let mut fit = mediate_weighting(input, &opts)?;
        fit.diagnostics = Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy));
        Ok(fit)
    }
}

impl Estimator for MediateWeighting {
    type Fit = MarginalMediation;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        self.fit_counted(data, Some(counts))
    }
}
