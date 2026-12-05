//! G-computation for a treatment given once: an outcome model fitted to the
//! data, every person's outcome predicted under each treatment, and the
//! predictions averaged over the population of the estimand.
//!
//! # Estimator
//!
//! With treatment `A`, outcome `Y`, case weights `w` and a generalised
//! linear model `mu(x) = g^-1(x' beta)` of the outcome, `x1_i` and `x0_i` are
//! person `i`'s row of the design with the treatment set to 1 and to 0, so
//! that a product of the treatment and a covariate moves with it, and the
//! model is fitted on the observed rows, `x1_i` for the treated and `x0_i`
//! for the controls. The standardised mean under treatment `a` is
//!
//! ```text
//! theta_a = sum w_i D_i mu(xa_i) / sum w_i D_i,     D = 1 (ATE), A (ATT), 1 - A (ATC)
//! ```
//!
//! the mean of the predictions over everyone, over the treated or over the
//! controls (Robins 1986; Snowden, Rose and Mortimer 2011). It is the
//! estimate of `stdReg::stdGlm` (`subsetnew` for the treated or the
//! controls) and of `riskRegression::ate(estimator = "GFORMULA")`. It is
//! consistent when the outcome model is right.
//!
//! # Variance
//!
//! The means are solutions of estimating equations stacked with the score
//! equations of the outcome model, as in [`crate::aipw`]. On the dfbeta scale
//! the influence of person `i` on `theta_a` is
//!
//! ```text
//! IF_i = w_i D_i (mu(xa_i) - theta_a) / S  +  G' IF_beta,i
//! G = sum_j w_j D_j mu'(xa_j' beta) xa_j / S,     S = sum w D
//! ```
//!
//! with `IF_beta,i` the influence of the outcome model's coefficients, from
//! `epistat_glm::Fit::influence_functions` (`sandwich::estfun` times `bread`,
//! with the working weights of the last iteration). The model is fitted by
//! R's rule and on until its coefficients stop moving, so that the variance is
//! evaluated at the root of the score equations: at R's rule alone a
//! standard error can differ from that at the root by `1e-5` relative. The first term is the
//! variation of the covariates over the population, the second that of the
//! fitted model (Stefanski and Boos 2002). The variance is
//! `Influence::variance` of the per-unit influences, with the crate's rule:
//! the `n` divisor without clusters, and the factor `G / (G - 1)` for `G`
//! clusters. `stdReg::stdGlm` has the divisor `n - 1` and, with clusters, the
//! same factor.
//!
//! # Edge cases
//!
//! The outcome family is Gaussian, binomial or Poisson with its canonical link.
//! Both arms need persons of positive weight, and the target population a
//! positive weight. An outcome model that does not converge or has an aliased
//! column is an error. The ratio is `None` when the mean under control is 0.
//!
//! # References
//!
//! 1. Robins JM. A new approach to causal inference in mortality studies with
//!    a sustained exposure period. Math Model. 1986;7(9-12):1393-512.
//! 2. Snowden JM, Rose S, Mortimer KM. Implementation of G-computation on a
//!    simulated data set: demonstration of a causal inference technique. Am J
//!    Epidemiol. 2011;173(7):731-8.
//! 3. Sjölander A. Regression standardization with the R package stdReg. Eur J
//!    Epidemiol. 2016;31(6):563-74.
//! 4. Stefanski LA, Boos DD. The calculus of M-estimation. Am Stat.
//!    2002;56(1):29-38.

use epistat_core::{
    CaseWeights, Coefficients, Contrast, Covariance, Estimand, Glance, Level, Tidy, VarianceKind,
};
use epistat_glm::{Family, Fit, Glm, Link};
use epistat_inference::Influence;
use epistat_linalg::{Mat, MatRef};

use crate::aipw::{VarianceFunction, canonical};
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_arms, check_design, check_estimand, check_finite, check_len, clusters,
    compensated, contrast_and_covariance, fit_glm, glm_data, influence, means_table, row_keys,
    rule,
};
use crate::stack::{Columns, Correction, corrected_influence, fit_influence, root_glm};

/// The data of [`gcomputation_glm`].
#[derive(Debug, Clone, Copy)]
pub struct GcomputationInput<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The design of the outcome model with every person treated, one row
    /// per person, including the intercept and the treatment's columns.
    pub treated_design: MatRef<'a, f64>,
    /// The design with no one treated, with the columns of `treated_design`.
    /// The model is fitted on the row of `treated_design` of a treated person
    /// and the row of `control_design` of a control.
    pub control_design: MatRef<'a, f64>,
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, each person a cluster when `None`.
    pub cluster: Option<&'a [u32]>,
}

/// What the estimators do besides the data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GcomputationOptions {
    /// The population the means are standardised to: everyone (ATE, the
    /// default), the treated (ATT) or the controls (ATC).
    pub estimand: Estimand,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

impl Default for GcomputationOptions {
    fn default() -> Self {
        Self {
            estimand: Estimand::Ate,
            level: Level::default(),
            _extensible: epistat_core::Extensible::NEW,
        }
    }
}

/// Standardised means and their contrast.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Gcomputation {
    /// The population of the means.
    pub estimand: Estimand,
    /// The mean outcome had everyone in the population been treated
    /// (`mean1`), had no one been (`mean0`), their difference and their
    /// ratio, the ratio with the delta-method standard error, its interval on
    /// the scale of the ratio and the p-value of a ratio of 1; `None` when
    /// `mean0` is 0.
    pub contrast: Contrast,
    /// The influence functions of `mean1` (column 0) and `mean0` (column 1),
    /// per person on the per-unit scale, keyed by row, with the rule of the
    /// standard errors: `NoSmallSample` without clusters, `SmallSample` with
    /// them.
    pub influence: Influence,
    /// The coefficients of the outcome model, one per column of the design.
    pub coefficients: Vec<f64>,
    /// The persons, and those of them with a positive weight.
    n: (usize, usize),
    covariance: Covariance,
}

/// The table of the two means `mean1` and `mean0` on the outcome's scale,
/// with the influence-function covariance of [`Gcomputation::influence`],
/// the only one the estimator has ([`VarianceKind::Robust`]).
impl Tidy for Gcomputation {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let theta = [self.contrast.mean1.estimate, self.contrast.mean0.estimate];
        means_table(theta, &self.covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n.0, self.n.1, true)
    }
}

/// The checked data of an estimator.
struct Prepared<'a> {
    input: &'a GcomputationInput<'a>,
    omega: Vec<f64>,
    /// The target indicator `D` of each person.
    target: Vec<f64>,
    link: Link,
    variance_function: VarianceFunction,
}

fn prepare<'a>(
    input: &'a GcomputationInput<'a>,
    family: Family,
    opts: &GcomputationOptions,
) -> Result<Prepared<'a>> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_estimand(opts.estimand)?;
    check_len("outcome", input.outcome.len(), n)?;
    check_finite("outcome", input.outcome)?;
    check_design("treated_design", input.treated_design, n)?;
    check_design("control_design", input.control_design, n)?;
    check_len(
        "control_design",
        input.control_design.ncols(),
        input.treated_design.ncols(),
    )?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    let (link, variance_function) = canonical(family)?;
    let omega = case_weights("weight", input.weight, n)?;
    check_arms(&omega, input.treatment)?;
    let target: Vec<f64> = input
        .treatment
        .iter()
        .map(|&a| match opts.estimand {
            Estimand::Att => f64::from(u8::from(a)),
            Estimand::Atc => f64::from(u8::from(!a)),
            _ => 1.0,
        })
        .collect();
    if compensated(omega.iter().zip(&target).map(|(w, d)| w * d)) <= 0.0 {
        return Err(Error::invalid(
            "weight",
            "the target population has weight 0",
        ));
    }
    Ok(Prepared {
        input,
        omega,
        target,
        link,
        variance_function,
    })
}

/// The design each person was observed on: the row of `treated` for a
/// treated person and of `control` for a control.
fn observed(treated: MatRef<'_, f64>, control: MatRef<'_, f64>, treatment: &[bool]) -> Mat<f64> {
    Mat::from_fn(treated.nrows(), treated.ncols(), |i, j| {
        if treatment[i] {
            treated[(i, j)]
        } else {
            control[(i, j)]
        }
    })
}

/// The standardised means of a fitted outcome model, with what their
/// influence needs.
struct Standardised {
    theta: [f64; 2],
    /// `w_i D_i (mu_a,i - theta_a) / S`, `n x 2`.
    terms: Mat<f64>,
    /// `G'`, `2 x p`: the derivative of the means with respect to the
    /// outcome model's coefficients.
    derivative: Mat<f64>,
}

/// The means of the predictions of `fit` on the designs `[treated, control]`
/// over the target, the one routine of every estimator of the module.
fn standardise(
    p: &Prepared<'_>,
    glm: &Glm,
    fit: &Fit,
    designs: [MatRef<'_, f64>; 2],
) -> Result<Standardised> {
    let n = p.omega.len();
    let model = Model::Outcome;
    let mu = [
        glm.predict(fit, designs[0], None)
            .map_err(|e| Error::fit(model, e))?,
        glm.predict(fit, designs[1], None)
            .map_err(|e| Error::fit(model, e))?,
    ];
    let size = compensated((0..n).map(|i| p.omega[i] * p.target[i]));
    let theta =
        [0, 1].map(|a| compensated((0..n).map(|i| p.omega[i] * p.target[i] * mu[a][i])) / size);
    let terms = Mat::from_fn(n, 2, |i, a| {
        p.omega[i] * p.target[i] * (mu[a][i] - theta[a]) / size
    });
    let k = designs[0].ncols();
    let derivative = Mat::from_fn(2, k, |a, j| {
        let x = designs[a];
        compensated(
            (0..n).map(|i| p.omega[i] * p.target[i] * (p.variance_function)(mu[a][i]) * x[(i, j)]),
        ) / size
    });
    Ok(Standardised {
        theta,
        terms,
        derivative,
    })
}

fn finish(
    p: &Prepared<'_>,
    s: &Standardised,
    columns: &Columns,
    coefficients: Vec<f64>,
    opts: &GcomputationOptions,
) -> Result<Gcomputation> {
    let n = p.omega.len();
    let cluster = p.input.cluster;
    let influence = influence(
        [columns.column(0), columns.column(1)],
        row_keys(0..n)?,
        rule(cluster.is_some()),
    )?;
    let clusters = clusters(cluster, n)?;
    let (contrast, covariance) =
        contrast_and_covariance(s.theta, &influence, clusters.as_ref(), opts.level)?;
    Ok(Gcomputation {
        estimand: opts.estimand,
        contrast,
        influence,
        coefficients,
        n: (n, p.omega.iter().filter(|&&w| w > 0.0).count()),
        covariance,
    })
}

/// G-computation: the outcome model `family`, with its canonical link, fitted
/// with the case weights, and its predictions under each treatment averaged
/// over the population of the estimand, with the variance that accounts for
/// the estimation of the model.
///
/// ```
/// use epistat_causal::gcomputation::{GcomputationInput, GcomputationOptions, gcomputation_glm};
/// use epistat_glm::Family;
/// use epistat_linalg::Mat;
///
/// let n = 200;
/// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
/// let treatment: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
/// let outcome: Vec<f64> = (0..n)
///     .map(|i| f64::from(u8::from((i * 13) % 10 < 4 + usize::from(treatment[i]) * 2)))
///     .collect();
/// // Intercept, treatment, age: the design with the treatment set to 1 and 0.
/// let design = |a: f64| Mat::from_fn(n, 3, |i, j| [1.0, a, age[i]][j]);
/// let (treated, control) = (design(1.0), design(0.0));
/// let input = GcomputationInput {
///     outcome: &outcome,
///     treatment: &treatment,
///     treated_design: treated.as_ref(),
///     control_design: control.as_ref(),
///     weight: None,
///     cluster: None,
/// };
/// let fit = gcomputation_glm(&input, Family::Binomial, &GcomputationOptions::default())?;
/// assert!(fit.contrast.difference.se.is_some());
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value that
/// is not finite and designs without columns or with different numbers of
/// columns; [`Error::Invalid`] for an outcome family other than the Gaussian,
/// binomial and Poisson, an estimand other than the ATE, ATT and ATC, an arm
/// without persons of positive weight and a target population of weight 0;
/// [`Error::Aliased`] for an outcome model with an aliased column,
/// [`Error::Fit`] for a response outside the support of the family and
/// [`Error::NotConverged`] for a model that does not converge.
pub fn gcomputation_glm(
    input: &GcomputationInput<'_>,
    family: Family,
    opts: &GcomputationOptions,
) -> Result<Gcomputation> {
    let p = prepare(input, family, opts)?;
    let (x1, x0) = (input.treated_design, input.control_design);
    let x = observed(x1, x0, input.treatment);
    let model = Model::Outcome;
    let data = glm_data(x.as_ref(), input.outcome, Some(&p.omega), None, model)?;
    let glm = root_glm(family, p.link);
    let (fit, beta) = fit_glm(&glm, &data, model)?;
    let outcome = fit_influence(&fit, &data, model)?;
    let s = standardise(&p, &glm, &fit, [x1, x0])?;
    let columns = corrected_influence(
        Mat::<f64>::identity(2, 2).as_ref(),
        s.terms.as_ref(),
        &[Correction::new(s.derivative.as_ref(), outcome.as_ref())],
    );
    finish(&p, &s, &columns, beta, opts)
}
