//! Instrumental variable estimators: the Wald estimator for a binary
//! instrument, two-stage least squares with its diagnostics, and two-stage
//! residual inclusion for a binary or count outcome.
//!
//! An instrument `Z` moves the exposure `A`, has no effect on the outcome `Y`
//! except through `A`, and shares no cause with `Y`. Under these conditions,
//! and monotonicity for the Wald estimator, the estimators below give the
//! effect of the exposure in the persons whose exposure the instrument moves
//! (Angrist, Imbens and Rubin 1996). Whether the conditions hold is a matter of
//! design, not of the data; the diagnostics test only what the data can
//! test.
//!
//! # Wald estimator
//!
//! [`wald_iv`], for a binary instrument, with case weights `w`:
//!
//! ```text
//! effect = (ybar_1 - ybar_0) / (abar_1 - abar_0)
//! ```
//!
//! with `ybar_z` and `abar_z` the weighted means of the outcome and the exposure
//! where `Z = z`. The influence of each difference on the dfbeta scale is
//! `w_i (y_i - ybar_1) / S_1` for `Z = 1` and `- w_i (y_i - ybar_0) / S_0` for
//! `Z = 0`, with `S_z` the sum of the weights where `Z = z`, and the effect has
//! the delta-method influence `(IF_y - effect IF_a) / (abar_1 - abar_0)`. The
//! estimate equals the two-stage least squares slope of `Y` on `A` with `Z` as
//! instrument, and its variance equals that estimator's sandwich without a
//! small-sample factor (`sandwich::vcovHC(type = "HC0")`), or with clusters
//! `G / (G - 1)` times the clustered one (`sandwich::vcovCL(type = "HC0")`).
//!
//! # Two-stage least squares
//!
//! [`two_sls`] takes the endogenous regressors `X_1` (`k_1` columns), the
//! exogenous regressors `X_0` (`k_0` columns, the intercept among them) and the
//! excluded instruments `Z_1` (`l_1 >= k_1` columns). With the regressors `X =
//! [X_1, X_0]` (`k` columns), the instruments `W = [X_0, Z_1]` (`l` columns), the
//! diagonal `Omega` of the case weights and `P = W (W' Omega W)^-1 W' Omega`:
//!
//! ```text
//! X_hat = P X = [P X_1, X_0]
//! beta  = (X_hat' Omega X_hat)^-1 X_hat' Omega y
//! u     = y - X beta
//! ```
//!
//! The residuals `u` use the observed `X`, not `X_hat`: the residuals of the
//! second-stage regression of `y` on `X_hat` are not those of the model, and
//! the standard errors of that regression are wrong. With `n` the persons of
//! positive weight, `B = (X_hat' Omega X_hat)^-1` and the residual degrees of
//! freedom `n - k`:
//!
//! ```text
//! model-based   V = sigma^2 B,              sigma^2 = sum w_i u_i^2 / (n - k)
//! robust        V = c B M B,                M = sum_i (w_i u_i)^2 x_hat_i x_hat_i'
//! clustered     V = c B M B,                M = sum_g s_g s_g',  s_g = sum_{i in g} w_i u_i x_hat_i
//! ```
//!
//! as `AER::ivreg`'s `vcov` and `sandwich::vcovHC` and `vcovCL` give them, with
//! the small-sample factor `c` of [`SandwichAdjustment`] on `n` rows, rank `k`
//! and `G` clusters with a person of positive weight. The intervals and
//! p-values of [`TwoSls`]'s table use Student's t on `n - k` degrees of freedom
//! for either covariance, as `AER`'s `summary` does.
//!
//! The diagnostics are those of `summary(fit, diagnostics = TRUE)` in `AER`,
//! each from weighted least squares fits:
//!
//! ```text
//! weak instruments   F_j = ((RSS_0j - RSS_1j) / l_1) / (RSS_1j / (n - l))       on l_1 and n - l df
//!                    RSS_1j, RSS_0j: X_1j on W, and on X_0 alone
//!                    partial R^2_j = (RSS_0j - RSS_1j) / RSS_0j
//! Wu-Hausman         F = ((RSS_X - RSS_XV) / k_1) / (RSS_XV / (n - k - k_1))   on k_1 and n - k - k_1 df
//!                    RSS_X: y on X; RSS_XV: y on [X, V], V = X_1 - P X_1
//! Sargan             S = n (1 - RSS_u / TSS_u)                                 chi-square on l_1 - k_1 df
//!                    RSS_u: u on W; TSS_u = sum w_i u_i^2
//! ```
//!
//! The first-stage F is the one for each endogenous regressor alone, as `AER`
//! gives it, not the conditional F of Sanderson and Windmeijer for several.
//! An F below 10 is the usual sign of a weak instrument (Staiger and Stock
//! 1997); the critical values of Stock and Yogo (2005) are a table the user
//! reads, and a weak instrument is reported, not refused. Wu-Hausman adds the
//! first-stage residuals `V` where `AER` adds the first-stage fitted values;
//! the two span the same columns with `X`, so the residual sums are the same.
//! The Sargan test is `None` for an exactly identified model. Its `R^2` is
//! uncentered, `u' Omega P u / u' Omega u`. `AER` centres it; the two agree
//! when the instruments include an intercept, since the residuals then have
//! weighted mean 0, and without an intercept `AER`'s can be negative.
//!
//! # Two-stage residual inclusion
//!
//! [`tsri`] (Terza, Basu and Rathouz 2008) regresses each endogenous regressor
//! on `W` by weighted least squares, and fits a generalised linear model with
//! the canonical link of the outcome on `D = [X_1, X_0, V]`, with `V` the
//! first-stage residuals. The coefficients of `V` test endogeneity. The
//! second-stage model treats `V` as known, so its covariance is too small. The
//! covariance of [`Tsri`] is the sandwich of the stacked estimating equations
//! of the two stages, with the first-stage coefficients `Pi_j` and the
//! second-stage `theta`:
//!
//! ```text
//! psi_1ij = w_i W_i v_ij,                 v_ij = x_1ij - W_i' Pi_j
//! psi_2i  = w_i D_i (y_i - mu_i),         mu_i = g^-1(D_i' theta)
//! IF_i    = A^-1 ( psi_2i + sum_j M_j (W' Omega W)^-1 psi_1ij )
//! A       = sum_i w_i V(mu_i) D_i D_i'
//! M_j     = sum_i w_i [ V(mu_i) theta_(k + j) D_i W_i' - (y_i - mu_i) e_(k + j) W_i' ]
//! ```
//!
//! where `V(mu)` is the variance function and `e_(k + j)` the unit vector of
//! the coefficient of `v_j`; `M_j` is the derivative of the second-stage
//! equations with respect to `Pi_j`. The influences `IF_i` are on the dfbeta
//! scale, `theta_hat - theta ~ sum_i IF_i`, so the covariance is `sum_i IF_i
//! IF_i'` without clusters and `G / (G - 1) sum_g S_g S_g'` of the cluster sums
//! with them, the rule of [`ClusterRule`](epistat_inference::ClusterRule) that
//! the crate's other estimators follow. It is the infinitesimal jackknife of the
//! whole two-stage procedure, which a bootstrap approximates. With a Gaussian
//! outcome the coefficients of `X` are those of two-stage least squares, and
//! with as many instruments as endogenous regressors so is the covariance:
//! the robust one of [`two_sls`] without a small-sample factor.
//!
//! The coefficient of `X_1` in a logistic second stage is an odds ratio
//! conditional on the first-stage residual, not the marginal or the complier
//! odds ratio, and it is consistent only under the conditions of Terza et al.
//!
//! # Edge cases
//!
//! Fewer excluded instruments than endogenous regressors is an error: the model
//! is not identified. A system whose Gram matrix has a reciprocal condition
//! number below the machine epsilon (`W` or `X_hat` of rank below its columns,
//! about the point where R's `lm.fit` would drop a column) is
//! [`Error::Singular`]. A diagnostic whose own regression is singular is
//! `None`. `sigma` and the model-based covariance are `None` without residual
//! degrees of freedom; the robust covariance is `None` where the small-sample
//! factor does not exist. [`WaldIv::effect`] is `None` when the exposure
//! difference is 0. Persons of weight 0 leave every sum and count.
//!
//! # References
//!
//! 1. Angrist JD, Imbens GW, Rubin DB. Identification of causal effects using
//!    instrumental variables. J Am Stat Assoc. 1996;91(434):444-55.
//! 2. Hernan MA, Robins JM. Instruments for causal inference: an
//!    epidemiologist's dream? Epidemiology. 2006;17(4):360-72.
//! 3. Wooldridge JM. Econometric Analysis of Cross Section and Panel Data.
//!    2nd ed. Cambridge (MA): MIT Press; 2010. Chapters 5 and 6.
//! 4. Terza JV, Basu A, Rathouz PJ. Two-stage residual inclusion estimation:
//!    addressing endogeneity in health econometric modeling. J Health Econ.
//!    2008;27(3):531-43.
//! 5. Staiger D, Stock JH. Instrumental variables regression with weak
//!    instruments. Econometrica. 1997;65(3):557-86.
//! 6. Stock JH, Yogo M. Testing for weak instruments in linear IV regression.
//!    In: Andrews DWK, Stock JH, editors. Identification and Inference for
//!    Econometric Models. Cambridge: Cambridge University Press; 2005. p.
//!    80-108.
//! 7. Kleiber C, Zeileis A. Applied Econometrics with R. New York: Springer;
//!    2008. (The `AER` package.)

use epistat_core::{
    CaseWeights, Coefficients, Covariance, EffectScale, Estimate, Glance, Level, Reference, Test,
    Tidy, VarianceKind,
};
use epistat_glm::{Family, Glm};
use epistat_inference::sandwich::{SandwichAdjustment, meat, sandwich_with_inverse};
use epistat_inference::{Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::{Attempt, Factor, Mat, MatRef, Method, weighted_gram, xtv};

use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_design, check_finite, check_len, clusters, coefficient_table,
    combined_variance, compensated, fit_glm, glm_data, row_keys, rule, wald,
};

/// The data of [`two_sls`] and [`tsri`].
#[derive(Debug, Clone, Copy)]
pub struct IvInput<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// The endogenous regressors, one row per person and at least one column.
    pub endogenous: MatRef<'a, f64>,
    /// The exogenous regressors, the intercept among them, which are their own
    /// instruments; no columns for a model without intercept or covariates.
    pub exogenous: MatRef<'a, f64>,
    /// The excluded instruments, at least as many columns as `endogenous`.
    pub instruments: MatRef<'a, f64>,
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, for the robust covariance.
    pub cluster: Option<&'a [u32]>,
}

/// What [`two_sls`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IvOptions {
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    /// The small-sample factor of the robust covariance, by default
    /// [`SandwichAdjustment::Hc1`], the default of `sandwich::vcovCL` and
    /// Stata's `vce(robust)` and `vce(cluster)`.
    pub adjustment: SandwichAdjustment,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

impl Default for IvOptions {
    fn default() -> Self {
        Self {
            _extensible: epistat_core::Extensible::NEW,
            level: Level::default(),
            adjustment: SandwichAdjustment::Hc1,
        }
    }
}

/// The first-stage regression of one endogenous regressor.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FirstStage {
    /// The F test of the excluded instruments, on `l_1` and `n - l` degrees of
    /// freedom; its statistic is `None` without residual degrees of freedom.
    pub f: Test,
    /// The share of the variance of the regressor, given the exogenous
    /// regressors, that the excluded instruments account for; `None` when the
    /// regressor is a combination of the exogenous regressors.
    pub partial_r2: Option<f64>,
    /// The coefficients of the regression on `[exogenous, instruments]`, in
    /// that order.
    pub coefficients: Vec<f64>,
}

/// The result of [`two_sls`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TwoSls {
    /// The coefficients of the endogenous regressors, then of the exogenous
    /// ones, named `endogenous0`, ..., `exogenous0`, ... in the table.
    pub coefficients: Vec<f64>,
    /// `sigma^2 (X_hat' Omega X_hat)^-1`, `AER::ivreg`'s `vcov`; every entry
    /// `None` without residual degrees of freedom.
    pub model_covariance: Covariance,
    /// The sandwich, clustered when clusters were given, with the factor of
    /// [`IvOptions::adjustment`]; every entry `None` where the factor does
    /// not exist.
    pub robust_covariance: Covariance,
    /// The residual standard deviation, `None` without residual degrees of
    /// freedom.
    pub sigma: Option<f64>,
    /// The residual degrees of freedom, `n - k`.
    pub df_residual: usize,
    /// The residuals `y - X beta` of every person, with the observed
    /// regressors.
    pub residuals: Vec<f64>,
    /// The first-stage regression of each endogenous regressor.
    pub first_stage: Vec<FirstStage>,
    /// The Wu-Hausman test of the endogeneity of the regressors, `None` when
    /// its regression is singular or has no residual degrees of freedom.
    pub wu_hausman: Option<Test>,
    /// The Sargan test of the over-identifying restrictions, `None` for an
    /// exactly identified model.
    pub sargan: Option<Test>,
    /// The estimated reciprocal condition number of `X_hat' Omega X_hat`,
    /// which a weak instrument makes small; the error of the coefficients is
    /// about `eps / rcond` relative.
    pub rcond: f64,
    /// The factor of the robust covariance.
    pub adjustment: SandwichAdjustment,
    names: Vec<String>,
    clustered: bool,
    n: (usize, usize),
}

impl TwoSls {
    /// The names of the coefficients, in their order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// The table of the coefficients with Student's t on the residual degrees of
/// freedom, `AER`'s `summary`: the model-based covariance
/// ([`VarianceKind::ModelBased`]) or the sandwich ([`VarianceKind::Robust`]).
/// The default is the sandwich with clusters and the model-based covariance
/// without.
impl Tidy for TwoSls {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let covariance = match variance {
            VarianceKind::ModelBased => &self.model_covariance,
            VarianceKind::Robust => &self.robust_covariance,
            _ => {
                return Err(Error::invalid(
                    "variance",
                    "two-stage least squares has the model-based and robust covariances",
                ));
            }
        };
        coefficient_table(
            self.names.clone(),
            &self.coefficients,
            covariance.clone(),
            level,
            variance,
            EffectScale::Identity,
            (self.df_residual > 0).then_some(self.df_residual as f64),
        )
    }

    fn default_variance(&self) -> VarianceKind {
        if self.clustered {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        }
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n.0, self.n.1, true)
    }
}

/// The checked data of an instrumental variable estimator.
struct Checked {
    omega: Vec<f64>,
    n_used: usize,
    /// `[exogenous, instruments]`.
    w: Mat<f64>,
    /// `[endogenous, exogenous]`.
    x: Mat<f64>,
}

fn check(input: &IvInput<'_>) -> Result<Checked> {
    let n = input.outcome.len();
    if n == 0 {
        return Err(empty("outcome"));
    }
    check_finite("outcome", input.outcome)?;
    check_design("endogenous", input.endogenous, n)?;
    check_design("instruments", input.instruments, n)?;
    check_len("exogenous", input.exogenous.nrows(), n)?;
    crate::shared::finite_design("exogenous", input.exogenous)?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    let omega = case_weights("weight", input.weight, n)?;
    if input.instruments.ncols() < input.endogenous.ncols() {
        return Err(Error::invalid(
            "instruments",
            "fewer excluded instruments than endogenous regressors; the model is not identified",
        ));
    }
    let n_used = omega.iter().filter(|&&w| w > 0.0).count();
    let (k1, k0) = (input.endogenous.ncols(), input.exogenous.ncols());
    if n_used <= k1 + k0 {
        return Err(Error::invalid(
            "weight",
            "needs more persons of positive weight than regressors",
        ));
    }
    let w = hcat(input.exogenous, input.instruments);
    let x = hcat(input.endogenous, input.exogenous);
    Ok(Checked {
        omega,
        n_used,
        w,
        x,
    })
}

/// The columns of `a` followed by those of `b`.
fn hcat(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let ka = a.ncols();
    Mat::from_fn(a.nrows(), ka + b.ncols(), |i, j| {
        if j < ka { a[(i, j)] } else { b[(i, j - ka)] }
    })
}

/// A weighted least squares fit of the columns of `y` on `d`.
struct Projection {
    /// `p x m`.
    coefficients: Mat<f64>,
    /// `n x m`, `y - d coefficients`.
    residuals: Mat<f64>,
}

/// The Cholesky factor of a Gram matrix, refused as singular when it does not
/// exist or its reciprocal condition is below the machine epsilon, with the
/// reciprocal condition.
fn gram_factor(g: MatRef<'_, f64>, model: Model) -> Result<(Factor, f64)> {
    let factor = Factor::new(g, &[Attempt::plain(Method::Cholesky)])
        .map_err(|_| Error::Singular { model })?;
    let rcond = factor.rcond();
    if rcond >= f64::EPSILON {
        Ok((factor, rcond))
    } else {
        Err(Error::Singular { model })
    }
}

/// `sum_i omega_i y_ij d_i` for each column `j` of `y`, as a `p x m` matrix.
fn weighted_cross(d: MatRef<'_, f64>, omega: &[f64], y: MatRef<'_, f64>) -> Mat<f64> {
    let (n, p, m) = (d.nrows(), d.ncols(), y.ncols());
    let mut out = Mat::<f64>::zeros(p, m);
    for j in 0..m {
        let v: Vec<f64> = (0..n).map(|i| omega[i] * y[(i, j)]).collect();
        let column = xtv(d, &v);
        for r in 0..p {
            out[(r, j)] = column[(r, 0)];
        }
    }
    out
}

/// `y - d b`, each entry a sum over the columns of `d` in order.
fn residuals(d: MatRef<'_, f64>, b: MatRef<'_, f64>, y: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(y.nrows(), y.ncols(), |i, j| {
        let fitted: f64 = (0..d.ncols()).map(|r| d[(i, r)] * b[(r, j)]).sum();
        y[(i, j)] - fitted
    })
}

fn project(
    d: MatRef<'_, f64>,
    omega: &[f64],
    y: MatRef<'_, f64>,
    model: Model,
) -> Result<Projection> {
    if d.ncols() == 0 {
        return Ok(Projection {
            coefficients: Mat::zeros(0, y.ncols()),
            residuals: y.to_owned(),
        });
    }
    let g = weighted_gram(d, omega).map_err(|e| Error::linalg(model, e))?;
    let (factor, _) = gram_factor(g.as_ref(), model)?;
    let coefficients = factor
        .solve(weighted_cross(d, omega, y).as_ref())
        .map_err(|e| Error::linalg(model, e))?;
    let residuals = residuals(d, coefficients.as_ref(), y);
    Ok(Projection {
        coefficients,
        residuals,
    })
}

/// `sum_i omega_i r_ij^2` of column `j`.
fn rss(omega: &[f64], r: MatRef<'_, f64>, j: usize) -> f64 {
    compensated((0..r.nrows()).map(|i| omega[i] * r[(i, j)] * r[(i, j)]))
}

/// One column as an `n x 1` matrix.
fn column(v: &[f64]) -> Mat<f64> {
    Mat::from_fn(v.len(), 1, |i, _| v[i])
}

/// The F test of `(a - b) / df1` against `b / df2`, with its statistic `None`
/// where `df2` is 0 or `b` is not positive.
fn f_test(restricted: f64, full: f64, df1: usize, df2: usize) -> Test {
    let (d1, d2) = (df1 as f64, df2 as f64);
    let statistic = (df2 > 0 && full > 0.0).then(|| ((restricted - full) / d1) / (full / d2));
    let p_value = statistic.map(|f| epistat_stats::dist::f::sf(f, d1, d2));
    Test::new(statistic, Some(d1), p_value, Reference::F { df2: d2 })
}

/// The inverse of a factorised symmetric matrix, made exactly symmetric.
fn symmetric_inverse(factor: &Factor, p: usize, model: Model) -> Result<Mat<f64>> {
    let inverse = factor
        .solve(Mat::<f64>::identity(p, p).as_ref())
        .map_err(|e| Error::linalg(model, e))?;
    Ok(Mat::from_fn(p, p, |a, b| {
        inverse[(a, b)].midpoint(inverse[(b, a)])
    }))
}

/// A `Covariance` of `p x p` with every entry `scale * m`, or every entry
/// `None` when `scale` is.
fn scaled_covariance(m: MatRef<'_, f64>, scale: Option<f64>) -> Result<Covariance> {
    let p = m.nrows();
    let values = (0..p * p)
        .map(|e| scale.map(|s| s * m[(e / p, e % p)]))
        .collect();
    Ok(Covariance::new(p, values)?)
}

/// The number of distinct clusters among the persons of positive weight.
fn used_clusters(cluster: &[u32], omega: &[f64]) -> usize {
    let mut codes: Vec<u32> = cluster
        .iter()
        .zip(omega)
        .filter(|&(_, &w)| w > 0.0)
        .map(|(&c, _)| c)
        .collect();
    codes.sort_unstable();
    codes.dedup();
    codes.len()
}

/// Two-stage least squares, with the model-based and robust covariances and
/// the diagnostics of `AER::ivreg`'s `summary(fit, diagnostics = TRUE)`.
///
/// ```
/// use epistat_causal::iv::{IvInput, IvOptions, two_sls};
/// use epistat_linalg::Mat;
///
/// let n = 200;
/// let z: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
/// let u: Vec<f64> = (0..n).map(|i| ((i * 13) % 5) as f64 - 2.0).collect();
/// let a: Vec<f64> = (0..n).map(|i| 0.5 * z[i] + u[i] + ((i * 3) % 4) as f64).collect();
/// let y: Vec<f64> = (0..n).map(|i| 2.0 * a[i] + 3.0 * u[i] + ((i * 5) % 3) as f64).collect();
/// let endogenous = Mat::from_fn(n, 1, |i, _| a[i]);
/// let intercept = Mat::from_fn(n, 1, |_, _| 1.0);
/// let instruments = Mat::from_fn(n, 1, |i, _| z[i]);
/// let input = IvInput {
///     outcome: &y,
///     endogenous: endogenous.as_ref(),
///     exogenous: intercept.as_ref(),
///     instruments: instruments.as_ref(),
///     weight: None,
///     cluster: None,
/// };
/// let fit = two_sls(&input, &IvOptions::default())?;
/// assert!(fit.first_stage[0].f.statistic.unwrap() > 10.0);
/// assert!(fit.sargan.is_none());
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value
/// that is not finite and no endogenous regressor or instrument;
/// [`Error::Invalid`] for fewer instruments than endogenous regressors and
/// no more persons of positive weight than regressors; [`Error::Singular`]
/// for instruments or projected regressors of deficient rank.
pub fn two_sls(input: &IvInput<'_>, opts: &IvOptions) -> Result<TwoSls> {
    let c = check(input)?;
    let (n, omega, n_used) = (input.outcome.len(), &c.omega, c.n_used);
    let (k1, k0, l1) = (
        input.endogenous.ncols(),
        input.exogenous.ncols(),
        input.instruments.ncols(),
    );
    let (k, l) = (k1 + k0, k0 + l1);
    let first = project(c.w.as_ref(), omega, input.endogenous, Model::FirstStage)?;
    let v = first.residuals.as_ref();
    let xhat = Mat::from_fn(n, k, |i, j| {
        if j < k1 {
            input.endogenous[(i, j)] - v[(i, j)]
        } else {
            input.exogenous[(i, j - k1)]
        }
    });
    let a = weighted_gram(xhat.as_ref(), omega).map_err(|e| Error::linalg(Model::Outcome, e))?;
    let (factor, rcond) = gram_factor(a.as_ref(), Model::Outcome)?;
    let y = column(input.outcome);
    let beta = factor
        .solve(weighted_cross(xhat.as_ref(), omega, y.as_ref()).as_ref())
        .map_err(|e| Error::linalg(Model::Outcome, e))?;
    let u = residuals(c.x.as_ref(), beta.as_ref(), y.as_ref());
    let u: Vec<f64> = (0..n).map(|i| u[(i, 0)]).collect();
    let df_residual = n_used - k;
    let sigma2 = (df_residual > 0)
        .then(|| compensated((0..n).map(|i| omega[i] * u[i] * u[i])) / df_residual as f64);
    let bread = symmetric_inverse(&factor, k, Model::Outcome)?;
    let model_covariance = scaled_covariance(bread.as_ref(), sigma2)?;
    let cluster_codes = input.cluster.map(Clusters::from_codes);
    let m = meat(xhat.as_ref(), |i| omega[i] * u[i], cluster_codes.as_ref())?;
    let core = sandwich_with_inverse(bread.as_ref(), m.as_ref());
    let groups = input.cluster.map(|cl| used_clusters(cl, omega));
    let robust_covariance =
        scaled_covariance(core.as_ref(), opts.adjustment.factor(n_used, k, groups))?;

    // The first stage of each endogenous regressor, against the exogenous
    // regressors alone.
    let restricted = project(input.exogenous, omega, input.endogenous, Model::FirstStage)?;
    let first_stage = (0..k1)
        .map(|j| {
            let (full, reduced) = (
                rss(omega, v, j),
                rss(omega, restricted.residuals.as_ref(), j),
            );
            FirstStage {
                f: f_test(reduced, full, l1, n_used - l),
                partial_r2: (reduced > 0.0).then(|| (reduced - full) / reduced),
                coefficients: (0..l).map(|r| first.coefficients[(r, j)]).collect(),
            }
        })
        .collect();

    // Wu-Hausman: y on X, and on X with the first-stage residuals.
    let xv = hcat(c.x.as_ref(), v);
    let wu_hausman = match (
        project(c.x.as_ref(), omega, y.as_ref(), Model::Outcome),
        project(xv.as_ref(), omega, y.as_ref(), Model::Outcome),
    ) {
        (Ok(o), Ok(e)) if n_used > k + k1 => Some(f_test(
            rss(omega, o.residuals.as_ref(), 0),
            rss(omega, e.residuals.as_ref(), 0),
            k1,
            n_used - k - k1,
        )),
        _ => None,
    };

    // Sargan: n R^2 of the residuals on the instruments.
    let sargan = if l1 > k1 {
        let r = project(c.w.as_ref(), omega, column(&u).as_ref(), Model::FirstStage)?;
        let tss = compensated((0..n).map(|i| omega[i] * u[i] * u[i]));
        let df = (l1 - k1) as f64;
        let statistic =
            (tss > 0.0).then(|| n_used as f64 * (1.0 - rss(omega, r.residuals.as_ref(), 0) / tss));
        Some(Test::chi_square(
            statistic,
            df,
            statistic.map(|s| epistat_stats::dist::chi_square::sf(s, df)),
        ))
    } else {
        None
    };

    let names = (0..k1)
        .map(|j| format!("endogenous{j}"))
        .chain((0..k0).map(|j| format!("exogenous{j}")))
        .collect();
    Ok(TwoSls {
        coefficients: (0..k).map(|j| beta[(j, 0)]).collect(),
        model_covariance,
        robust_covariance,
        sigma: sigma2.map(f64::sqrt),
        df_residual,
        residuals: u,
        first_stage,
        wu_hausman,
        sargan,
        rcond,
        adjustment: opts.adjustment,
        names,
        clustered: input.cluster.is_some(),
        n: (n, n_used),
    })
}

/// The data of [`wald_iv`].
#[derive(Debug, Clone, Copy)]
pub struct WaldInput<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// The exposure, binary or not.
    pub exposure: &'a [f64],
    /// The binary instrument.
    pub instrument: &'a [bool],
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person.
    pub cluster: Option<&'a [u32]>,
}

/// What [`wald_iv`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaldOptions {
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

impl Default for WaldOptions {
    fn default() -> Self {
        Self {
            _extensible: epistat_core::Extensible::NEW,
            level: Level::default(),
        }
    }
}

/// The result of [`wald_iv`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct WaldIv {
    /// The ratio of the two differences, the effect of the exposure in the
    /// persons whose exposure the instrument moves; `None` when the exposure
    /// difference is 0.
    pub effect: Option<Estimate>,
    /// `ybar_1 - ybar_0`, the intention-to-treat effect of the instrument.
    pub outcome_difference: Estimate,
    /// `abar_1 - abar_0`, the effect of the instrument on the exposure.
    pub exposure_difference: Estimate,
    /// The influence functions of the outcome difference (column 0) and the
    /// exposure difference (column 1), per person on the per-unit scale, keyed
    /// by row, with the rule of the standard errors: `NoSmallSample` without
    /// clusters, `SmallSample` with them.
    pub influence: Influence,
}

/// The Wald estimator of the effect of an exposure with a binary instrument,
/// with the delta-method variance.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons and a value
/// that is not finite; [`Error::Invalid`] when either value of the instrument
/// has no person of positive weight.
pub fn wald_iv(input: &WaldInput<'_>, opts: &WaldOptions) -> Result<WaldIv> {
    let n = input.instrument.len();
    if n == 0 {
        return Err(empty("instrument"));
    }
    check_len("outcome", input.outcome.len(), n)?;
    check_len("exposure", input.exposure.len(), n)?;
    check_finite("outcome", input.outcome)?;
    check_finite("exposure", input.exposure)?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    let omega = case_weights("weight", input.weight, n)?;
    let arm = |z: bool| {
        compensated((0..n).map(|i| {
            if input.instrument[i] == z {
                omega[i]
            } else {
                0.0
            }
        }))
    };
    let (s1, s0) = (arm(true), arm(false));
    if !(s1 > 0.0 && s0 > 0.0) {
        return Err(Error::invalid(
            "instrument",
            "both values need persons of positive weight",
        ));
    }
    let mean = |v: &[f64], z: bool, s: f64| {
        compensated((0..n).map(|i| {
            if input.instrument[i] == z {
                omega[i] * v[i]
            } else {
                0.0
            }
        })) / s
    };
    let (y1, y0) = (
        mean(input.outcome, true, s1),
        mean(input.outcome, false, s0),
    );
    let (a1, a0) = (
        mean(input.exposure, true, s1),
        mean(input.exposure, false, s0),
    );
    let dfbeta = |v: &[f64], m1: f64, m0: f64| -> Vec<f64> {
        (0..n)
            .map(|i| {
                if input.instrument[i] {
                    omega[i] * (v[i] - m1) / s1
                } else {
                    -omega[i] * (v[i] - m0) / s0
                }
            })
            .collect()
    };
    let influence = crate::shared::influence(
        [
            &dfbeta(input.outcome, y1, y0),
            &dfbeta(input.exposure, a1, a0),
        ],
        row_keys(0..n)?,
        rule(input.cluster.is_some()),
    )?;
    let groups = clusters(input.cluster, n)?;
    let (dy, da) = (y1 - y0, a1 - a0);
    let outcome_difference = wald(
        dy,
        combined_variance(&influence, &[1.0, 0.0], groups.as_ref())?,
        opts.level,
    );
    let exposure_difference = wald(
        da,
        combined_variance(&influence, &[0.0, 1.0], groups.as_ref())?,
        opts.level,
    );
    let effect = if da == 0.0 {
        None
    } else {
        let ratio = dy / da;
        Some(wald(
            ratio,
            combined_variance(&influence, &[1.0 / da, -ratio / da], groups.as_ref())?,
            opts.level,
        ))
    };
    Ok(WaldIv {
        effect,
        outcome_difference,
        exposure_difference,
        influence,
    })
}

/// What [`tsri`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TsriOptions {
    /// The family of the second stage, with its canonical link: binomial (the
    /// default), Poisson or Gaussian.
    pub family: Family,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

impl Default for TsriOptions {
    fn default() -> Self {
        Self {
            _extensible: epistat_core::Extensible::NEW,
            family: Family::Binomial,
            level: Level::default(),
        }
    }
}

/// The result of [`tsri`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Tsri {
    /// The second-stage coefficients: the endogenous regressors, the exogenous
    /// ones, then the first-stage residual of each endogenous regressor, named
    /// `endogenous0`, ..., `exogenous0`, ..., `residual0`, ... in the table.
    pub coefficients: Vec<f64>,
    /// The covariance of the stacked estimating equations of both stages.
    pub covariance: Covariance,
    /// The model-based covariance of the second-stage fit, which treats the
    /// first-stage residuals as known and is too small; kept for comparison.
    pub second_stage_covariance: Covariance,
    /// The Wald test, with [`Tsri::covariance`], that the coefficients of the
    /// residuals are 0, a test of endogeneity; chi-square on `k_1` degrees of
    /// freedom.
    pub endogeneity: Test,
    /// The influence functions of the coefficients, per person on the
    /// per-unit scale, keyed by row, with the rule of the covariance:
    /// `NoSmallSample` without clusters, `SmallSample` with them.
    pub influence: Influence,
    /// The family of the second stage.
    pub family: Family,
    names: Vec<String>,
    n: (usize, usize),
}

impl Tsri {
    /// The names of the coefficients, in their order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// The table of the second-stage coefficients with the stacked covariance,
/// the only one reported ([`VarianceKind::Robust`]), on the scale of the
/// family's link: log odds ratios, log rate ratios or differences.
impl Tidy for Tsri {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        if variance != VarianceKind::Robust {
            return Err(Error::invalid(
                "variance",
                "two-stage residual inclusion has the stacked (robust) covariance only",
            ));
        }
        let effect = match self.family {
            Family::Binomial => EffectScale::LogOddsRatio,
            Family::Poisson => EffectScale::LogRateRatio,
            _ => EffectScale::Identity,
        };
        coefficient_table(
            self.names.clone(),
            &self.coefficients,
            self.covariance.clone(),
            level,
            variance,
            effect,
            None,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n.0, self.n.1, true)
    }
}

/// Two-stage residual inclusion: a generalised linear model of the outcome on
/// the regressors and the first-stage residuals, with the covariance of the
/// stacked estimating equations of both stages.
///
/// # Errors
///
/// The errors of [`two_sls`]'s input; [`Error::Invalid`] for a family other
/// than Gaussian, binomial and Poisson; [`Error::Singular`] for instruments of
/// deficient rank or a second stage whose information is singular;
/// [`Error::Aliased`], [`Error::NotConverged`] and [`Error::Fit`] for a
/// second-stage fit that has an aliased column, does not converge or has an
/// outcome outside the family's support.
pub fn tsri(input: &IvInput<'_>, opts: &TsriOptions) -> Result<Tsri> {
    let c = check(input)?;
    let (link, variance_function) = crate::aipw::canonical(opts.family)?;
    let (n, omega) = (input.outcome.len(), &c.omega);
    let (k1, k) = (input.endogenous.ncols(), c.x.ncols());
    let l = c.w.ncols();
    let p = k + k1;
    let first = project(c.w.as_ref(), omega, input.endogenous, Model::FirstStage)?;
    let v = first.residuals.as_ref();
    let d = hcat(c.x.as_ref(), v);
    let glm = Glm::new(opts.family, link);
    let (fit, theta) = fit_glm(
        &glm,
        &glm_data(d.as_ref(), input.outcome, Some(omega), None, Model::Outcome)?,
        Model::Outcome,
    )?;
    let mu = &fit.fitted;
    let var: Vec<f64> = mu.iter().map(|&m| variance_function(m)).collect();
    let resid: Vec<f64> = (0..n).map(|i| input.outcome[i] - mu[i]).collect();

    // A = D' Omega V D; C = D' Omega V W; s = W' Omega (y - mu).
    let ov: Vec<f64> = (0..n).map(|i| omega[i] * var[i]).collect();
    let a = weighted_gram(d.as_ref(), &ov).map_err(|e| Error::linalg(Model::Outcome, e))?;
    let (a_factor, _) = gram_factor(a.as_ref(), Model::Outcome)?;
    let cross = weighted_cross(d.as_ref(), &ov, c.w.as_ref());
    let s_vec = weighted_cross(c.w.as_ref(), omega, column(&resid).as_ref());
    let gww =
        weighted_gram(c.w.as_ref(), omega).map_err(|e| Error::linalg(Model::FirstStage, e))?;
    let (g_factor, _) = gram_factor(gww.as_ref(), Model::FirstStage)?;
    // N_j = M_j (W' Omega W)^-1, from M_j' solved against W' Omega W.
    let n_blocks: Vec<Mat<f64>> = (0..k1)
        .map(|j| {
            let r = k + j;
            let m_t = Mat::from_fn(l, p, |s, q| {
                let own = theta[r] * cross[(q, s)];
                if q == r { own - s_vec[(s, 0)] } else { own }
            });
            g_factor
                .solve(m_t.as_ref())
                .map(|x| x.transpose().to_owned())
                .map_err(|e| Error::linalg(Model::FirstStage, e))
        })
        .collect::<Result<_>>()?;
    // The terms q_i, one column per person.
    let q = Mat::from_fn(p, n, |r, i| {
        let mut value = omega[i] * resid[i] * d[(i, r)];
        for (j, nj) in n_blocks.iter().enumerate() {
            let dot: f64 = (0..l).map(|s| nj[(r, s)] * c.w[(i, s)]).sum();
            value += omega[i] * v[(i, j)] * dot;
        }
        value
    });
    let dfbeta = a_factor
        .solve(q.as_ref())
        .map_err(|e| Error::linalg(Model::Outcome, e))?;
    let mut values = Vec::with_capacity(p * n);
    for r in 0..p {
        values.extend((0..n).map(|i| dfbeta[(r, i)]));
    }
    let influence = Influence::from_values(
        values,
        Keys::Rows(row_keys(0..n)?),
        p,
        InfluenceScale::Dfbeta,
        rule(input.cluster.is_some()),
    )?;
    let groups = clusters(input.cluster, n)?;
    let covariance = influence.variance(groups.as_ref())?;
    let endogeneity = residual_test(&theta[k..], &covariance, k);
    let names = (0..k1)
        .map(|j| format!("endogenous{j}"))
        .chain((0..k - k1).map(|j| format!("exogenous{j}")))
        .chain((0..k1).map(|j| format!("residual{j}")))
        .collect();
    Ok(Tsri {
        coefficients: theta,
        covariance,
        second_stage_covariance: fit.covariance.clone(),
        endogeneity,
        influence,
        family: opts.family,
        names,
        n: (n, c.n_used),
    })
}

/// The Wald chi-square of `b = 0` for the coefficients from position `start`
/// on, with their block of `covariance`; `None` where the block is undefined
/// or too ill-conditioned to invert.
fn residual_test(b: &[f64], covariance: &Covariance, start: usize) -> Test {
    let k1 = b.len();
    let block: Option<Vec<f64>> = (0..k1 * k1)
        .map(|e| covariance.get(start + e / k1, start + e % k1))
        .collect();
    block
        .and_then(|block| Covariance::from_values(k1, &block).ok())
        .and_then(|block| epistat_inference::wald::wald(b, &block).ok())
        .unwrap_or_else(|| Test::chi_square(None, k1 as f64, None))
}
