//! The fits of the logit and gamma log-link parts.

use epistat_core::{CaseWeights, FitPolicy};
use epistat_glm::engine::GlmData;
use epistat_glm::{ElasticNet, Family, Link, PenaltyFactors, ResponseScaling};
use epistat_linalg::{Mat, MatRef};

use super::elastic_net::elastic_net_wls;
use super::{InterceptOnly, Regularisation, TwoPartOptions};
use crate::Error;
use crate::glm_part::{self, Control, Fitted, Rows};
use crate::matrix_ops::DesignBuffer;
use crate::utils::{exp_clamped_in_place, linear_predictor};
use epistat_kernels::math;

/// Bound on the logit linear predictor of the intercept-only prevalence model.
pub(crate) const LOGIT_ETA_CLAMP: f64 = 40.0;

/// Bound on the gamma log-link linear predictor. Predictions clamp it, so
/// $\mu = \exp(\eta)$ stays in roughly $[9 \cdot 10^{-14}, 10^{13}]$, and a converged fit that
/// reaches it is refused with [`Error::Saturated`]: its predictions would no
/// longer be multiplicative in the covariates.
pub(crate) const GAMMA_LOG_LINK_ETA_CLAMP: f64 = 30.0;

/// The bound on the largest variance-weighted squared coefficient change of
/// the binomial elastic net.
const ELASTIC_NET_TOLERANCE: f64 = 1e-14;

/// A fitted part: by glm, by the elastic net, or the intercept-only model.
pub(super) enum PartEstimate {
    /// A fit of [`epistat_glm::Glm`], which carries its covariance.
    Glm(Box<Fitted>),
    /// An elastic-net fit, which has no covariance.
    Penalised {
        coefficients: Vec<f64>,
        iterations: usize,
        converged: bool,
    },
    /// The intercept-only prevalence model of the logit part.
    InterceptOnly {
        coefficients: Vec<f64>,
        reason: InterceptOnly,
    },
}

impl PartEstimate {
    pub(super) fn coefficients(&self) -> &[f64] {
        match self {
            Self::Glm(fitted) => &fitted.coefficients,
            Self::Penalised { coefficients, .. } | Self::InterceptOnly { coefficients, .. } => {
                coefficients
            }
        }
    }

    pub(super) const fn iterations(&self) -> usize {
        match self {
            Self::Glm(fitted) => fitted.iterations,
            Self::Penalised { iterations, .. } => *iterations,
            Self::InterceptOnly { .. } => 0,
        }
    }

    /// Whether the part met its convergence rule; the intercept-only model
    /// is in closed form.
    pub(super) const fn converged(&self) -> bool {
        match self {
            Self::Glm(fitted) => fitted.converged,
            Self::Penalised { converged, .. } => *converged,
            Self::InterceptOnly { .. } => true,
        }
    }
}

/// Why the indicator `y` of a positive outcome has no finite logit on the
/// design `x`, if it has none: it is constant, or the covariates separate its
/// classes completely or quasi-completely, as
/// [`epistat_glm::separation::check`] decides. Rows with weight 0 do not
/// count. A penalised logit has a finite estimate under separation, so only
/// a constant indicator is looked for. With
/// [`TwoPartOptions::intercept_only_when_sparse`] a smaller class with no more
/// rows than the design has columns is a reason as well.
pub(crate) fn separation(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: &[f64],
    options: &TwoPartOptions,
) -> Result<Option<InterceptOnly>, Error> {
    let (mut positive, mut used) = (0usize, 0usize);
    for (&yi, &wi) in y.iter().zip(weights) {
        if wi > 0.0 {
            used += 1;
            positive += usize::from(yi > 0.0);
        }
    }
    if positive == 0 {
        return Ok(Some(InterceptOnly::AllZero));
    }
    if positive == used {
        return Ok(Some(InterceptOnly::AllPositive));
    }
    let (minority, columns) = (positive.min(used - positive), x.ncols());
    if options.intercept_only_when_sparse && minority <= columns {
        return Ok(Some(InterceptOnly::Sparse { minority, columns }));
    }
    if options.regularisation.is_active() {
        return Ok(None);
    }
    let data = GlmData::builder(x, y)
        .weights(CaseWeights::new(weights)?)
        .build()?;
    let separated = epistat_glm::separation::check(&data)?.separated();
    Ok(separated.then_some(InterceptOnly::Separable { minority, columns }))
}

/// The intercept $\operatorname{logit}(p)$ of the weighted share $p$ of
/// positive outcomes, with $p$ kept in `[min_prevalence, 1 - min_prevalence]`,
/// and zero slopes.
pub(crate) fn prevalence_coefficients(
    y: &[f64],
    weights: &[f64],
    columns: usize,
    min_prevalence: f64,
) -> Vec<f64> {
    let mut beta = vec![0.0; columns];
    let total = epistat_stats::sum::lanes::sum(weights);
    let positive = epistat_stats::sum::lanes::dot(y, weights);
    if total > 0.0 && columns > 0 {
        let p = (positive / total).clamp(min_prevalence, 1.0 - min_prevalence);
        beta[0] = math::ln(p / (1.0 - p)).clamp(-LOGIT_ETA_CLAMP, LOGIT_ETA_CLAMP);
    }
    beta
}

/// The ridge of a penalty other than the elastic net.
pub(crate) fn ridge(regularisation: Regularisation) -> f64 {
    match regularisation {
        Regularisation::None | Regularisation::ElasticNet { .. } => 0.0,
        Regularisation::Ridge { lambda } => lambda,
        Regularisation::BayesianRidge { prior_scale } => 1.0 / (prior_scale * prior_scale),
    }
}

/// The logit part on the indicator `y` of a positive outcome, or its
/// intercept-only model when it has no finite estimate, with the design it
/// was fitted on: `x`, or `x` centred into `buffer` for a fit by glm.
pub(super) fn fit_logit<'a>(
    x: MatRef<'a, f64>,
    y: &[f64],
    weights: CaseWeights<'_>,
    options: TwoPartOptions,
    warm: Option<&[f64]>,
    buffer: &'a mut DesignBuffer,
) -> Result<(PartEstimate, MatRef<'a, f64>), Error> {
    let p = x.ncols();
    if let Some(reason) = separation(x, y, weights.as_slice(), &options)? {
        let estimate = PartEstimate::InterceptOnly {
            coefficients: prevalence_coefficients(y, weights.as_slice(), p, options.min_prevalence),
            reason,
        };
        return Ok((estimate, x));
    }
    if let Regularisation::ElasticNet { lambda, alpha } = options.regularisation {
        return elastic_net_logit(x, y, weights.as_slice(), lambda, alpha, options)
            .map(|estimate| (estimate, x));
    }
    let control = Control {
        family: Family::Binomial,
        link: Link::Logit,
        ridge: ridge(options.regularisation),
        max_iterations: options.max_iterations,
        tolerance: options.tolerance,
        eta_bound: f64::INFINITY,
    };
    let (design, means) = glm_part::centred(x, weights.as_slice(), buffer);
    let rows = Rows {
        x: design,
        y,
        weights,
    };
    glm_part::fit(rows, means, control, warm)
        .map(|fitted| (PartEstimate::Glm(Box::new(fitted)), design))
}

/// The gamma part with log link on the rows `rows` of the design `x`, whose
/// outcomes `y` are positive and whose weights are `weights`, with the design
/// it was fitted on: those rows gathered into `buffer`, and centred there for
/// a fit by glm.
pub(super) fn fit_gamma<'a>(
    x: MatRef<'_, f64>,
    rows: &[usize],
    y: &[f64],
    weights: CaseWeights<'_>,
    options: TwoPartOptions,
    warm: Option<&[f64]>,
    buffer: &'a mut DesignBuffer,
) -> Result<(PartEstimate, MatRef<'a, f64>), Error> {
    if let Regularisation::ElasticNet { .. } = options.regularisation {
        let x = buffer.gathered(x, rows);
        return elastic_net_gamma(x, y, weights.as_slice(), options, warm)
            .map(|estimate| (estimate, x));
    }
    let control = Control {
        family: Family::Gamma,
        link: Link::Log,
        ridge: ridge(options.regularisation),
        max_iterations: options.max_iterations,
        tolerance: options.tolerance,
        eta_bound: GAMMA_LOG_LINK_ETA_CLAMP,
    };
    // Without a warm start the iteration starts from the intercept-only
    // model, `ln` of the weighted mean of `y`, rather than glm's start at
    // `mu = y`: from there a heavy-tailed outcome sends the second step's
    // linear predictor beyond the range of `exp`.
    let cold;
    let start = match warm {
        Some(warm) if warm.len() == x.ncols() => Some(warm),
        _ => {
            cold = intercept_only_start(y, weights.as_slice(), x.ncols());
            Some(cold.as_slice())
        }
    };
    let (design, means) = glm_part::centred_rows(x, rows, weights.as_slice(), buffer);
    let rows = Rows {
        x: design,
        y,
        weights,
    };
    glm_part::fit(rows, means, control, start)
        .map(|fitted| (PartEstimate::Glm(Box::new(fitted)), design))
}

/// The coefficients of the intercept-only log-link model: $\log$ of the
/// weighted mean of `y` and zero slopes, on the centred design and on the
/// design as given alike.
pub(crate) fn intercept_only_start(y: &[f64], weights: &[f64], p: usize) -> Vec<f64> {
    let mut beta = vec![0.0; p];
    let mean = epistat_stats::sum::lanes::dot(y, weights) / epistat_stats::sum::lanes::sum(weights);
    if p > 0 && mean > 0.0 {
        beta[0] = math::ln(mean);
    }
    beta
}

/// The penalty factors of the elastic net: 0 for the intercept, 1 otherwise.
pub(super) fn penalty_factors(p: usize) -> Vec<f64> {
    (0..p).map(|j| if j == 0 { 0.0 } else { 1.0 }).collect()
}

/// The binomial elastic net of [`epistat_glm::ElasticNet`], with the penalty
/// on the sum scale of the weights: glm's is per unit of weight, so it is given
/// $\lambda / \sum_i w_i$.
fn elastic_net_logit(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: &[f64],
    lambda: f64,
    alpha: f64,
    options: TwoPartOptions,
) -> Result<PartEstimate, Error> {
    let total = epistat_stats::sum::lanes::sum(weights);
    if !(total.is_finite() && total > 0.0) {
        return Err(Error::Singular);
    }
    // The convergence is checked below; the penalty keeps a separated
    // outcome finite.
    let model = ElasticNet::new(Family::Binomial, lambda / total, alpha)
        .tolerance(ELASTIC_NET_TOLERANCE)
        .max_iterations(options.max_iterations)
        .scaling(ResponseScaling::None)
        .penalty_factor(penalty_factors(x.ncols()))
        .penalty_scaling(PenaltyFactors::AsGiven)
        .policy(
            FitPolicy::strict()
                .accept_non_convergence()
                .accept_separation(),
        );
    let data = GlmData::builder(x, y)
        .weights(CaseWeights::new(weights)?)
        .build()
        .map_err(glm_part::glm_error)?;
    let fit = model
        .fit_data(&data)
        .map_err(|e| glm_part::glm_error(e.into()))?;
    if fit.estimates().iter().any(|b| !b.is_finite()) {
        return Err(Error::NotFinite);
    }
    Ok(PartEstimate::Penalised {
        coefficients: fit.estimates().to_vec(),
        iterations: fit.iterations(),
        converged: fit.converged(),
    })
}

/// The gamma log-link elastic net: the iteration of [`epistat_glm::Glm`],
/// with each weighted least-squares step the Gaussian elastic net of
/// [`elastic_net_wls`], since glm's elastic net has no gamma family.
///
/// The working weights of the gamma family with log link are the prior
/// weights, and the working response is $z = \eta + (y - \mu) / \mu$. A step
/// whose deviance is not finite is halved toward the coefficients before it,
/// and the fit stops when
/// $\lvert D - D_{\text{old}} \rvert / (\lvert D \rvert + 0.1)$ falls below
/// `tolerance`, or after `max_iterations` with its last coefficients, marked
/// unconverged. The start is `warm`, or the intercept $\log$ of the weighted
/// mean of `y`.
fn elastic_net_gamma(
    x: MatRef<'_, f64>,
    y: &[f64],
    weights: &[f64],
    options: TwoPartOptions,
    warm: Option<&[f64]>,
) -> Result<PartEstimate, Error> {
    let (n, p) = (x.nrows(), x.ncols());
    let mut beta = match warm {
        Some(warm) if warm.len() == p => warm.to_vec(),
        _ => {
            let mut beta = vec![0.0; p];
            let total = epistat_stats::sum::lanes::sum(weights);
            let mean = epistat_stats::sum::lanes::dot(y, weights) / total;
            if p > 0 && mean > 0.0 {
                beta[0] = math::ln(mean);
            }
            beta
        }
    };
    let weight_column = crate::data::column(weights);
    let eta_at = |beta: &[f64]| -> Vec<f64> {
        let eta = linear_predictor(x, &Mat::from_fn(p, 1, |j, _| beta[j]));
        eta.col_as_slice(0).to_vec()
    };
    let mean_of = |eta: &[f64]| -> Vec<f64> {
        let mut mu = eta.to_vec();
        exp_clamped_in_place(&mut mu, GAMMA_LOG_LINK_ETA_CLAMP);
        mu
    };
    let mut eta = eta_at(&beta);
    let mut mu = mean_of(&eta);
    let mut deviance = gamma_deviance(y, &mu, weights);
    for iteration in 1..=options.max_iterations {
        let z = Mat::from_fn(n, 1, |i, _| eta[i] + (y[i] - mu[i]) / mu[i]);
        let step = elastic_net_wls(x, weight_column, z.as_ref(), options.regularisation)?;
        let previous = std::mem::replace(&mut beta, step.col_as_slice(0).to_vec());
        eta = eta_at(&beta);
        mu = mean_of(&eta);
        let mut next = gamma_deviance(y, &mu, weights);
        let mut halvings = 0;
        while !next.is_finite() {
            halvings += 1;
            if halvings > options.max_iterations {
                return Err(Error::NotFinite);
            }
            for (b, old) in beta.iter_mut().zip(&previous) {
                *b = f64::midpoint(*b, *old);
            }
            eta = eta_at(&beta);
            mu = mean_of(&eta);
            next = gamma_deviance(y, &mu, weights);
        }
        if (next - deviance).abs() / (0.1 + next.abs()) < options.tolerance {
            let max_eta = eta.iter().fold(0.0_f64, |acc, e| acc.max(e.abs()));
            if max_eta >= GAMMA_LOG_LINK_ETA_CLAMP {
                return Err(Error::Saturated);
            }
            return Ok(PartEstimate::Penalised {
                coefficients: beta,
                iterations: iteration,
                converged: true,
            });
        }
        deviance = next;
    }
    Ok(PartEstimate::Penalised {
        coefficients: beta,
        iterations: options.max_iterations,
        converged: false,
    })
}

/// The gamma deviance
/// $-2 \sum_i w_i \left( \log(y_i / \mu_i) - (y_i - \mu_i) / \mu_i \right)$ of
/// positive outcomes, its terms added by the lanes of `epistat_stats`.
pub(crate) fn gamma_deviance(y: &[f64], mu: &[f64], weights: &[f64]) -> f64 {
    let mut logs: Vec<f64> = y.iter().zip(mu).map(|(&yi, &mui)| yi / mui).collect();
    math::ln_in_place(&mut logs);
    let terms: Vec<f64> = y
        .iter()
        .zip(mu)
        .zip(weights)
        .zip(&logs)
        .map(|(((&yi, &mui), &wi), &l)| -2.0 * wi * (l - (yi - mui) / mui))
        .collect();
    epistat_stats::sum::lanes::sum(&terms)
}
