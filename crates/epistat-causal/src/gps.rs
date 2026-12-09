//! Weights from the generalised propensity score, for a treatment with several
//! levels (Imbens 2000) or a continuous treatment (Hirano and Imbens 2004;
//! Robins, Hernán and Brumback 2000), with outcome estimates whose variance
//! accounts for the estimation of the weights, and balance diagnostics.
//!
//! # Weights
//!
//! A treatment with levels `0, ..., K - 1` has the generalised propensity
//! score `p_k(x) = P(A = k | x)` from a multinomial logistic model on the
//! design `x`, fitted by maximum likelihood with the sample weights `s`. The
//! weight of a person with level `a` is
//!
//! ```text
//! ATE                    w = 1 / p_a(x)
//! ATT, focal level f     w = p_f(x) / p_a(x),   1 in the focal level
//! stabilised             w times pi_a,          pi_a = sum s 1[A = a] / sum s
//! ```
//!
//! A continuous treatment has the normal linear model `A | x ~ N(x' b, s^2)`,
//! fitted by weighted least squares with `s^2 = sum s r^2 / sum s`, and the
//! stabilised weight
//!
//! ```text
//! w = phi((A - m) / t) / t  /  ( phi((A - x' b) / s) / s )
//! ```
//!
//! with the marginal normal density of the treatment in the numerator, `m` and
//! `t^2` the weighted mean and variance (`sum s` divisor), and `phi` the
//! standard normal density. The weights are those of `WeightIt` with `method =
//! "glm"` for a multi-category treatment. For a continuous treatment `WeightIt`
//! 2 takes the numerator as the average of the conditional densities, read
//! from a grid and a spline; the marginal normal density here is that of
//! Robins, Hernán and Brumback (2000) and of `WeightIt` before version 1.
//!
//! # Variance
//!
//! The outcome estimates, a weighted least squares or generalised linear model
//! with the weights `s w`, have the influence functions of the stacked
//! estimating equations of the weight model and the outcome model, as in
//! [`crate::balance`]: `IF_i = H^-1 (U_i + B phi_i)` with `B = sum_j U_j
//! dlog_j'`. The parameters `phi` of the weights and the derivatives of the log
//! weights are
//!
//! ```text
//! multinomial   b_k, k = 1..K-1   dlog w / d b_k = -(1[a = k] - p_k) x            (ATE)
//!                                                  (1[f = k] - 1[a = k]) x        (ATT, a != f)
//!               pi_k, stabilised  dlog w / d pi_k = 1[a = k] / pi_k
//! normal        b                 dlog w / d b    = -(A - x'b) x / s^2
//!               s^2               dlog w / d s^2  = (1 - (A - x'b)^2 / s^2) / (2 s^2)
//!               m                 dlog w / d m    = (A - m) / t^2
//!               t^2               dlog w / d t^2  = ((A - m)^2 / t^2 - 1) / (2 t^2)
//! ```
//!
//! with the influence functions of maximum likelihood for `b` and those of
//! weighted means for `pi`, `s^2`, `m` and `t^2`. For the multinomial model
//! these are formed one person at a time from the design and the fitted
//! probabilities, `phi_i = G t_i` with `t_i` the person's scores and level
//! terms and `G = diag(Cov b, I)`, so that `B phi_i = (B G) t_i` and no
//! matrix with a row per person is kept. The variance and its rule
//! are those of [`crate::balance`]: `WeightIt`'s `glm_weightit` with `vcov =
//! "asympt"`, clustered with the factor `G / (G - 1)`.
//!
//! # Balance
//!
//! [`GpsWeights::balance`] gives, for each covariate, a statistic before and
//! after weighting, both with the sample weights. For a treatment with levels
//! it is the largest standardised difference between the weighted means of
//! two levels, the difference divided by `sqrt(mean_k v_k)` with `v_k` the
//! variance of the covariate in level `k` before weighting (`sum s` divisor).
//! For a continuous treatment it is the weighted correlation of the treatment
//! and the covariate. Both are 0 under exact balance.
//!
//! # Edge cases
//!
//! A level without persons of positive weight, a design without an intercept,
//! a multinomial fit that does not converge or has a probability numerically
//! 0 or 1, and a treatment that the model predicts exactly are errors. The
//! weights are not truncated.
//!
//! # References
//!
//! 1. Imbens GW. The role of the propensity score in estimating dose-response
//!    functions. Biometrika. 2000;87(3):706-10.
//! 2. Hirano K, Imbens GW. The propensity score with continuous treatments. In:
//!    Gelman A, Meng XL, editors. Applied Bayesian Modeling and Causal
//!    Inference from Incomplete-Data Perspectives. Chichester: Wiley; 2004.
//!    p. 73-84.
//! 3. Robins JM, Hernán MA, Brumback B. Marginal structural models and causal
//!    inference in epidemiology. Epidemiology. 2000;11(5):550-60.
//! 4. McCaffrey DF, Griffin BA, Almirall D, Slaughter ME, Ramchand R, Burgette
//!    LF. A tutorial on propensity score estimation for multiple treatments
//!    using generalized boosted models. Stat Med. 2013;32(19):3388-414.
//! 5. Greifer N. WeightIt: weighting for covariate balance in observational
//!    studies. R package, version 2.1.0.

use epistat_core::{CaseWeights, Estimand, Level};
use epistat_glm::engine::MultinomData;
use epistat_glm::{Family, Glm, Link, Multinom};
use epistat_linalg::{Mat, MatRef};
use epistat_simd::math;
use epistat_stats::sum::Compensated;

use crate::balance::{
    GroupSummary, WeightVariance, WeightedRegression, summarise, summarise_levels,
};
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_design, check_finite, check_intercept, check_len, compensated, fit_glm,
    glm_data,
};
use crate::stack::{
    Nuisance, NuisanceRef, NuisanceRows, fit_influence_into, weighted_glm, weighted_regression,
};

/// The treatment of [`gps_weights`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy)]
pub enum GpsTreatment<'a> {
    /// A treatment with levels `0, ..., K - 1`, `K` at least 2.
    Levels(&'a [usize]),
    /// A continuous treatment.
    Continuous(&'a [f64]),
}

/// The data of [`gps_weights`].
#[derive(Debug, Clone, Copy)]
pub struct GpsInput<'a> {
    /// The treatment.
    pub treatment: GpsTreatment<'a>,
    /// The design of the treatment model, one row per person, with an
    /// intercept column.
    pub design: MatRef<'a, f64>,
    /// Sample weights, 1 for each person when `None`.
    pub weight: Option<CaseWeights<'a>>,
}

/// What [`gps_weights`] does besides the data.
#[derive(Debug, Clone, PartialEq)]
pub struct GpsOptions {
    /// The population the weights refer to: [`Estimand::Ate`], or
    /// [`Estimand::Att`] with a focal level. A continuous treatment has the
    /// ATE only.
    pub estimand: Estimand,
    /// The focal level of [`Estimand::Att`].
    pub focal: Option<usize>,
    /// Whether the weights of a treatment with levels are multiplied by the
    /// proportion of the person's level. The weights of a continuous
    /// treatment are always stabilised.
    pub stabilise: bool,
    /// The controls of the multinomial fit, and what it accepts: a fit that
    /// did not converge or whose classes the covariates separate is refused
    /// unless its policy accepts it.
    pub multinom: Multinom,
}

impl GpsOptions {
    /// The options for `estimand`, with the defaults otherwise: no focal
    /// level, no stabilisation and a strict multinomial fit.
    #[must_use]
    pub fn new(estimand: Estimand) -> Self {
        Self {
            estimand,
            focal: None,
            stabilise: false,
            multinom: Multinom::new(),
        }
    }
}

/// The balance of one covariate before and after weighting; `None` where the
/// statistic is undefined, as for a covariate without variation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovariateBalance {
    /// The statistic with the sample weights only.
    pub before: Option<f64>,
    /// The statistic with the weights.
    pub after: Option<f64>,
}

/// The weights of [`gps_weights`] and what the variance of the estimates that
/// use them needs.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct GpsWeights {
    weights: Vec<f64>,
    sample_weight: Vec<f64>,
    levels: Option<Vec<usize>>,
    continuous: Option<Vec<f64>>,
    groups: Vec<GroupSummary>,
    coefficients: Vec<f64>,
    sigma: Option<f64>,
    nuisance: GpsNuisance,
    pub(crate) level: Level,
}

impl GpsWeights {
    /// The weight of each person, to be multiplied with the sample weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The sample weight of each person, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        &self.sample_weight
    }

    /// The summary of the weights of each level, or of all persons for a
    /// continuous treatment.
    #[must_use]
    pub fn groups(&self) -> &[GroupSummary] {
        &self.groups
    }

    /// The coefficients of the treatment model: those of the levels after the
    /// first, level by level, or those of the normal linear model.
    #[must_use]
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    /// The residual standard deviation `s` of the normal linear model of a
    /// continuous treatment.
    #[must_use]
    pub const fn sigma(&self) -> Option<f64> {
        self.sigma
    }

    /// A weighted least squares regression of `outcome` on `design` with the
    /// weights `s w`, a marginal structural model when the design holds the
    /// treatment, and the covariance of its influence functions, clustered
    /// when clusters are given.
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
        self.with_nuisance(|nuisance| {
            weighted_regression(
                &self.sample_weight,
                &self.weights,
                nuisance,
                outcome,
                design,
                cluster,
                variance,
                self.level,
            )
        })
    }

    /// A generalised linear model of `outcome` on `design`, `family`
    /// Gaussian, binomial or Poisson with its canonical link, fitted with the
    /// weights `s w`, and the covariance of its influence functions.
    ///
    /// # Errors
    ///
    /// Those of [`GpsWeights::weighted_regression`]; [`Error::Invalid`] for
    /// another family, and the errors of the fit.
    pub fn weighted_glm(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        family: Family,
        cluster: Option<&[u32]>,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        self.with_nuisance(|nuisance| {
            weighted_glm(
                &self.sample_weight,
                &self.weights,
                nuisance,
                outcome,
                design,
                family,
                cluster,
                variance,
                self.level,
            )
        })
    }

    /// The balance of each column of `covariates` before and after weighting,
    /// the statistics of the module documentation.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for covariates of another number of rows or a value
    /// that is not finite.
    pub fn balance(&self, covariates: MatRef<'_, f64>) -> Result<Vec<CovariateBalance>> {
        let n = self.weights.len();
        check_len("covariates", covariates.nrows(), n)?;
        crate::shared::finite_design("covariates", covariates)?;
        let s = &self.sample_weight;
        let after: Vec<f64> = (0..n).map(|i| s[i] * self.weights[i]).collect();
        Ok((0..covariates.ncols())
            .map(|j| {
                let x: Vec<f64> = (0..n).map(|i| covariates[(i, j)]).collect();
                match (&self.levels, &self.continuous) {
                    (Some(levels), _) => {
                        let k = self.groups.len();
                        let scale = pooled_sd(&x, levels, k, s);
                        CovariateBalance {
                            before: scale.and_then(|d| largest_difference(&x, levels, k, s, d)),
                            after: scale.and_then(|d| largest_difference(&x, levels, k, &after, d)),
                        }
                    }
                    (None, Some(a)) => CovariateBalance {
                        before: correlation(a, &x, s),
                        after: correlation(a, &x, &after),
                    },
                    (None, None) => CovariateBalance {
                        before: None,
                        after: None,
                    },
                }
            })
            .collect())
    }
}

/// The weighted mean of `x` over the persons of level `k`, `None` without
/// weight.
fn level_mean(x: &[f64], levels: &[usize], k: usize, w: &[f64]) -> Option<f64> {
    let idx = || (0..x.len()).filter(|&i| levels[i] == k);
    let total = compensated(idx().map(|i| w[i]));
    (total > 0.0).then(|| compensated(idx().map(|i| w[i] * x[i])) / total)
}

/// `sqrt(mean_k v_k)` over the levels, `v_k` the variance of `x` in level `k`
/// with the weights `s` and the `sum s` divisor.
fn pooled_sd(x: &[f64], levels: &[usize], k: usize, s: &[f64]) -> Option<f64> {
    let mut sum = 0.0;
    for level in 0..k {
        let m = level_mean(x, levels, level, s)?;
        let idx = || (0..x.len()).filter(|&i| levels[i] == level);
        let total = compensated(idx().map(|i| s[i]));
        sum += compensated(idx().map(|i| s[i] * (x[i] - m) * (x[i] - m))) / total;
    }
    let sd = (sum / k as f64).sqrt();
    (sd > 0.0).then_some(sd)
}

/// The largest absolute difference of the weighted means of two levels,
/// divided by `scale`.
fn largest_difference(x: &[f64], levels: &[usize], k: usize, w: &[f64], scale: f64) -> Option<f64> {
    let means: Option<Vec<f64>> = (0..k)
        .map(|level| level_mean(x, levels, level, w))
        .collect();
    let means = means?;
    let hi = means.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = means.iter().copied().fold(f64::INFINITY, f64::min);
    Some((hi - lo) / scale)
}

/// The weighted correlation of `a` and `x`, `None` when either has no
/// variation.
fn correlation(a: &[f64], x: &[f64], w: &[f64]) -> Option<f64> {
    let n = a.len();
    let total = compensated(w.iter().copied());
    let ma = compensated((0..n).map(|i| w[i] * a[i])) / total;
    let mx = compensated((0..n).map(|i| w[i] * x[i])) / total;
    let cov = compensated((0..n).map(|i| w[i] * (a[i] - ma) * (x[i] - mx)));
    let va = compensated((0..n).map(|i| w[i] * (a[i] - ma) * (a[i] - ma)));
    let vx = compensated((0..n).map(|i| w[i] * (x[i] - mx) * (x[i] - mx)));
    (va > 0.0 && vx > 0.0).then(|| cov / (va * vx).sqrt())
}

/// Weights from the generalised propensity score of a treatment with levels or
/// a continuous treatment, as the module documentation describes.
///
/// ```
/// use epistat_causal::gps::{GpsInput, GpsOptions, GpsTreatment, gps_weights};
/// use epistat_causal::balance::WeightVariance;
/// use epistat_linalg::Mat;
///
/// let n = 300;
/// let x: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
/// let a: Vec<usize> = (0..n).map(|i| (i * 7 + usize::from(x[i] > 0.0)) % 3).collect();
/// let design = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x[i] });
/// let input = GpsInput {
///     treatment: GpsTreatment::Levels(&a),
///     design: design.as_ref(),
///     weight: None,
/// };
/// let weights = gps_weights(&input, &GpsOptions::new(Estimand::Ate))?;
/// let y: Vec<f64> = (0..n).map(|i| x[i] + a[i] as f64).collect();
/// let levels = Mat::from_fn(n, 3, |i, j| f64::from(u8::from(a[i] == j)));
/// let means = weights.weighted_regression(&y, levels.as_ref(), None, WeightVariance::Estimated)?;
/// assert_eq!(means.coefficients.len(), 3);
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons and a value
/// that is not finite; [`Error::Invalid`] for fewer than two levels, a level
/// without persons of positive weight, a design without an intercept, an
/// estimand other than the ATE and the ATT with a focal level of the
/// treatment, and a continuous treatment with the ATT; [`Error::NotConverged`]
/// and [`Error::Separation`] for a multinomial fit that does not converge or
/// has a probability numerically 0 or 1; [`Error::Aliased`] and
/// [`Error::Fit`] for a treatment model that has an aliased column or does not
/// fit.
pub fn gps_weights(input: &GpsInput<'_>, opts: &GpsOptions) -> Result<GpsWeights> {
    let n = input.design.nrows();
    if n == 0 {
        return Err(empty("design"));
    }
    check_design("design", input.design, n)?;
    check_intercept("design", input.design)?;
    let s = case_weights("weight", input.weight, n)?;
    match input.treatment {
        GpsTreatment::Levels(a) => levels(a, input.design, s, opts),
        GpsTreatment::Continuous(a) => {
            if opts.estimand != Estimand::Ate || opts.focal.is_some() {
                return Err(Error::invalid(
                    "estimand",
                    "a continuous treatment has the ATE only",
                ));
            }
            continuous(a, input.design, s)
        }
    }
}

fn levels(a: &[usize], x: MatRef<'_, f64>, s: Vec<f64>, opts: &GpsOptions) -> Result<GpsWeights> {
    let n = x.nrows();
    let p = x.ncols();
    check_len("treatment", a.len(), n)?;
    let k = a.iter().max().map_or(0, |&m| m + 1);
    if k < 2 {
        return Err(Error::invalid("treatment", "needs at least two levels"));
    }
    let total = compensated(s.iter().copied());
    let mut level_totals = vec![Compensated::new(); k];
    for (&level, &si) in a.iter().zip(&s) {
        level_totals[level].add(si);
    }
    let pi: Vec<f64> = level_totals.iter().map(|t| t.value() / total).collect();
    if let Some(level) = pi.iter().position(|&q| q <= 0.0) {
        return Err(Error::Invalid {
            what: "treatment",
            index: Some(level),
            rule: "a level has no persons of positive weight",
        });
    }
    let focal = match (opts.estimand, opts.focal) {
        (Estimand::Ate, None) => None,
        (Estimand::Att, Some(f)) if f < k => Some(f),
        _ => {
            return Err(Error::invalid(
                "estimand",
                "is the ATE, or the ATT with a focal level of the treatment",
            ));
        }
    };
    let model = Model::Propensity;
    let weights = CaseWeights::new(&s).map_err(|e| Error::fit(model, e.into()))?;
    let data = MultinomData::builder(x, a, k)
        .case_weights(weights)
        .build()
        .map_err(|e| Error::fit(model, e))?;
    let fit = opts
        .multinom
        .fit_data(&data)
        .map_err(|e| Error::fit(model, e.into_error()))?;
    let prob = |i: usize, level: usize| fit.probabilities[i * k + level];
    let eps10 = 10.0 * f64::EPSILON;
    if let Some(row) = (0..n).find(|&i| (0..k).any(|l| prob(i, l) < eps10)) {
        return Err(Error::Separation { model, row });
    }
    let stabilise = |i: usize, w: f64| if opts.stabilise { w * pi[a[i]] } else { w };
    let w: Vec<f64> = (0..n)
        .map(|i| match focal {
            None => stabilise(i, 1.0 / prob(i, a[i])),
            Some(f) if a[i] == f => stabilise(i, 1.0),
            Some(f) => stabilise(i, prob(i, f) / prob(i, a[i])),
        })
        .collect();
    let q = (k - 1) * p;
    let cov: Vec<f64> = (0..q * q)
        .map(|e| fit.covariance.get(e / q, e % q).unwrap_or(f64::NAN))
        .collect();
    let groups = summarise_levels(|level| focal != Some(level), a, k, &s, &w);
    Ok(GpsWeights {
        weights: w,
        sample_weight: s,
        levels: Some(a.to_vec()),
        continuous: None,
        groups,
        coefficients: fit.coefficients,
        sigma: None,
        level: Level::P95,
        nuisance: GpsNuisance::Levels(LevelsNuisance {
            x: x.to_owned(),
            probabilities: fit.probabilities,
            covariance: cov,
            pi,
            total,
            focal,
            stabilise: opts.stabilise,
        }),
    })
}

/// What the variance needs of a multinomial treatment model, from which
/// the influence of its parameters and the derivatives of the log weights
/// are formed one person at a time.
#[derive(Debug, Clone)]
struct LevelsNuisance {
    /// The design of the treatment model.
    x: Mat<f64>,
    /// The fitted probability of each level, person by person.
    probabilities: Vec<f64>,
    /// The covariance of the coefficients, `q x q` row by row.
    covariance: Vec<f64>,
    /// The weighted share of each level.
    pi: Vec<f64>,
    /// The sum of the sample weights.
    total: f64,
    focal: Option<usize>,
    stabilise: bool,
}

/// The nuisance of the weights: matrices, or that of a multinomial model.
#[derive(Debug, Clone)]
enum GpsNuisance {
    Matrices(Nuisance),
    Levels(LevelsNuisance),
}

/// A [`LevelsNuisance`] with the levels and sample weights of its persons.
///
/// The parameters are the coefficients of the levels after the first and,
/// with stabilised weights, the share of each level. Person `i` has
///
/// ```text
/// t_i  = (s_i (1[a_i = l] - p_il) x_i  for l = 1..K-1,  s_i (1[a_i = l] - pi_l) / sum s  for l = 0..K-1)
/// G    = diag(Cov, I)            phi_i = G t_i
/// dlog = (c_il x_i               for l = 1..K-1,  1[a_i = l] / pi_l                  for l = 0..K-1)
/// ```
///
/// with `c_il = -(1[a_i = l] - p_il)` for the ATE, and for the ATT with
/// focal level `f` 0 for a person of level `f` and `1[f = l] - 1[a_i = l]`
/// otherwise.
struct LevelRows<'a> {
    nuisance: &'a LevelsNuisance,
    levels: &'a [usize],
    sample_weight: &'a [f64],
}

impl LevelRows<'_> {
    fn k(&self) -> usize {
        self.nuisance.pi.len()
    }

    fn q(&self) -> usize {
        (self.k() - 1) * self.nuisance.x.ncols()
    }
}

fn indicator(c: bool) -> f64 {
    f64::from(u8::from(c))
}

impl NuisanceRows for LevelRows<'_> {
    fn n_params(&self) -> usize {
        self.q() + if self.nuisance.stabilise { self.k() } else { 0 }
    }

    fn dlog(&self, i: usize, out: &mut [f64]) {
        let (k, q, u) = (self.k(), self.q(), self.nuisance);
        let (x, a) = (&u.x, self.levels[i]);
        let p = x.ncols();
        for level in 1..k {
            let factor = match u.focal {
                None => -(indicator(a == level) - u.probabilities[i * k + level]),
                Some(f) if a == f => 0.0,
                Some(f) => indicator(f == level) - indicator(a == level),
            };
            for j in 0..p {
                out[(level - 1) * p + j] = factor * x[(i, j)];
            }
        }
        if u.stabilise {
            for level in 0..k {
                out[q + level] = indicator(a == level) / u.pi[level];
            }
        }
    }

    fn n_terms(&self) -> usize {
        self.n_params()
    }

    fn terms(&self, i: usize, out: &mut [f64]) {
        let (k, q, u) = (self.k(), self.q(), self.nuisance);
        let (x, a, s) = (&u.x, self.levels[i], self.sample_weight[i]);
        let p = x.ncols();
        for level in 1..k {
            let r = s * (indicator(a == level) - u.probabilities[i * k + level]);
            for j in 0..p {
                out[(level - 1) * p + j] = r * x[(i, j)];
            }
        }
        if u.stabilise {
            for level in 0..k {
                out[q + level] = s * (indicator(a == level) - u.pi[level]) / u.total;
            }
        }
    }

    fn premultiply(&self, b: &[f64], k: usize) -> Vec<f64> {
        let (d, q) = (self.n_params(), self.q());
        let cov = &self.nuisance.covariance;
        let mut out = vec![0.0; k * d];
        for (b, out) in b.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
            for c in 0..q {
                out[c] = (0..q).map(|e| b[e] * cov[e * q + c]).sum();
            }
            out[q..].copy_from_slice(&b[q..]);
        }
        out
    }
}

impl GpsWeights {
    /// Calls `f` with the nuisance of the weights.
    fn with_nuisance<R>(&self, f: impl FnOnce(NuisanceRef<'_>) -> R) -> R {
        match &self.nuisance {
            GpsNuisance::Matrices(m) => f(m.view()),
            GpsNuisance::Levels(nuisance) => f(NuisanceRef::Rows(&LevelRows {
                nuisance,
                levels: self.levels.as_deref().unwrap_or(&[]),
                sample_weight: &self.sample_weight,
            })),
        }
    }
}

fn continuous(a: &[f64], x: MatRef<'_, f64>, s: Vec<f64>) -> Result<GpsWeights> {
    let n = x.nrows();
    let p = x.ncols();
    check_len("treatment", a.len(), n)?;
    check_finite("treatment", a)?;
    let model = Model::Propensity;
    let data = glm_data(x, a, Some(&s), None, model)?;
    let (fit, beta) = fit_glm(&Glm::new(Family::Gaussian, Link::Identity), &data, model)?;
    let total = compensated(s.iter().copied());
    let r: Vec<f64> = (0..n).map(|i| a[i] - fit.fitted()[i]).collect();
    let sigma2 = compensated((0..n).map(|i| s[i] * r[i] * r[i])) / total;
    let m = compensated((0..n).map(|i| s[i] * a[i])) / total;
    let tau2 = compensated((0..n).map(|i| s[i] * (a[i] - m) * (a[i] - m))) / total;
    if sigma2 <= 0.0 || tau2 <= 0.0 {
        return Err(Error::invalid(
            "treatment",
            "the treatment model predicts the treatment exactly",
        ));
    }
    let mut w: Vec<f64> = (0..n)
        .map(|i| {
            let c = a[i] - m;
            0.5 * (r[i] * r[i] / sigma2 - c * c / tau2) + 0.5 * (sigma2 / tau2).ln()
        })
        .collect();
    math::exp_in_place(&mut w);
    let d = p + 3;
    let mut influence = Mat::<f64>::zeros(n, d);
    let mut dlog = Mat::<f64>::zeros(n, d);
    fit_influence_into(&fit, &data, model, influence.as_mut().subcols_mut(0, p))?;
    for i in 0..n {
        let c = a[i] - m;
        for j in 0..p {
            dlog[(i, j)] = -r[i] * x[(i, j)] / sigma2;
        }
        influence[(i, p)] = s[i] * (r[i] * r[i] - sigma2) / total;
        dlog[(i, p)] = (1.0 - r[i] * r[i] / sigma2) / (2.0 * sigma2);
        influence[(i, p + 1)] = s[i] * c / total;
        dlog[(i, p + 1)] = c / tau2;
        influence[(i, p + 2)] = s[i] * (c * c - tau2) / total;
        dlog[(i, p + 2)] = (c * c / tau2 - 1.0) / (2.0 * tau2);
    }
    let everyone = vec![true; n];
    let groups = vec![summarise(true, true, &everyone, &s, &w)];
    Ok(GpsWeights {
        weights: w,
        sample_weight: s,
        levels: None,
        continuous: Some(a.to_vec()),
        groups,
        coefficients: beta,
        sigma: Some(sigma2.sqrt()),
        level: Level::P95,
        nuisance: GpsNuisance::Matrices(Nuisance { influence, dlog }),
    })
}
