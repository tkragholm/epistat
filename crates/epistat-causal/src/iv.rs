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
//! The Fieller set (Fieller 1954) of the effect is the set of the `beta` that
//! the Wald test of `ybar_1 - ybar_0 - beta (abar_1 - abar_0) = 0` does not
//! reject. With `V` the covariance of the two differences `dy` and `da` and
//! `z` the normal quantile of the level, it is the quadratic inequality
//!
//! ```text
//! (dy - beta da)^2 <= z^2 (V_yy - 2 beta V_ya + beta^2 V_aa)
//! ```
//!
//! an interval when `da^2 > z^2 V_aa`, the exposure difference significant,
//! and otherwise the union of two rays or the whole line, as
//! [`ConfidenceSet`] has them. Unlike the delta-method interval its level
//! does not depend on the strength of the instrument; it is the robust
//! Anderson-Rubin set of [`crate::weak_iv`] with a binary instrument and no
//! covariates.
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
//! Every coefficient comes from one cross-product matrix, as in `ivreg2`
//! (Baum, Schaffer and Stillman 2003). With `Z = [W, X_1, y]`, `S = Z' Omega
//! Z` is summed in fixed blocks of rows, and
//!
//! ```text
//! Pi    = S_WW^-1 S_WX1,          Pi_full = [Pi, E_0],  X_hat = W Pi_full
//! beta  = (Pi_full' S_WW Pi_full)^-1 Pi_full' S_Wy
//! ```
//!
//! with `E_0` the columns of `W` that are `X_0`. The regressions of the
//! diagnostics take their coefficients from blocks of `S` too, the one on
//! `[X, V]` in the basis `[X, X_hat_1]`, which spans the same columns. A
//! second pass over the rows forms `u`, the meat and every residual sum of
//! squares directly, not as a difference of cross products, so none loses
//! digits when an `R^2` is near 1.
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
//! equations with respect to `Pi_j`. With `A^-1` and `C_j = A^-1 M_j (W'
//! Omega W)^-1` formed once, `IF_i = A^-1 psi_2i + sum_j w_i v_ij C_j W_i` is
//! formed row by row. The influences `IF_i` are on the dfbeta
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
//! 8. Baum CF, Schaffer ME, Stillman S. Instrumental variables and GMM:
//!    estimation and testing. Stata J. 2003;3(1):1-31.
//! 9. Fieller EC. Some problems in interval estimation. J R Stat Soc Series B.
//!    1954;16(2):175-85.

use epistat_core::{
    CaseWeights, Coefficients, Covariance, EffectScale, Estimate, Glance, Level, Reference, Test,
    Tidy, VarianceKind,
};
use epistat_glm::{Family, Glm};
use epistat_inference::sandwich::{SandwichAdjustment, meat, sandwich_with_inverse};
use epistat_inference::{Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::{
    Attempt, BlockSum, Factor, Mat, MatRef, Method, ROW_BLOCK, block_scaled_gram, weighted_gram,
    weighted_xtz, xtv,
};
use epistat_stats::sum::Compensated;
use rayon::prelude::*;

use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_design, check_finite, check_len, clusters, coefficient_table,
    combined_variance, compensated, fit_glm, glm_data, row_keys, rule, wald,
};
use crate::weak_iv::ConfidenceSet;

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
pub(crate) struct Checked {
    pub omega: Vec<f64>,
    pub n_used: usize,
}

pub(crate) fn check(input: &IvInput<'_>) -> Result<Checked> {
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
    Ok(Checked { omega, n_used })
}

/// The columns of `a` followed by those of `b`.
pub(crate) fn hcat(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let ka = a.ncols();
    Mat::from_fn(a.nrows(), ka + b.ncols(), |i, j| {
        if j < ka { a[(i, j)] } else { b[(i, j - ka)] }
    })
}

/// The Cholesky factor of a Gram matrix, refused as singular when it does not
/// exist or its reciprocal condition is below the machine epsilon, with the
/// reciprocal condition.
pub(crate) fn gram_factor(g: MatRef<'_, f64>, model: Model) -> Result<(Factor, f64)> {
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

/// The residuals `y - d b`, `n x m`, of the weighted least squares fit of
/// the columns of `y` on `d`.
fn project(
    d: MatRef<'_, f64>,
    omega: &[f64],
    y: MatRef<'_, f64>,
    model: Model,
) -> Result<Mat<f64>> {
    if d.ncols() == 0 {
        return Ok(y.to_owned());
    }
    Ok(least_squares(d, omega, y, model)?.residuals)
}

/// The weighted least squares fit of the columns of `y` on `d`.
pub(crate) struct LeastSquares {
    /// The coefficients, `p x m`.
    pub coefficients: Mat<f64>,
    /// The residuals, `n x m`.
    pub residuals: Mat<f64>,
    /// The Cholesky factor of `d' Omega d`.
    pub factor: Factor,
}

/// The weighted least squares fit of the columns of `y` on `d`, which has at
/// least one column.
pub(crate) fn least_squares(
    d: MatRef<'_, f64>,
    omega: &[f64],
    y: MatRef<'_, f64>,
    model: Model,
) -> Result<LeastSquares> {
    let g = weighted_gram(d, omega).map_err(|e| Error::linalg(model, e))?;
    let (factor, _) = gram_factor(g.as_ref(), model)?;
    let coefficients = factor
        .solve(weighted_cross(d, omega, y).as_ref())
        .map_err(|e| Error::linalg(model, e))?;
    let residuals = residuals(d, coefficients.as_ref(), y);
    Ok(LeastSquares {
        coefficients,
        residuals,
        factor,
    })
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
pub(crate) fn symmetric_inverse(factor: &Factor, p: usize, model: Model) -> Result<Mat<f64>> {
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
pub(crate) fn used_clusters(cluster: &[u32], omega: &[f64]) -> usize {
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
    // Columns of the cross-product matrix S = Z' Omega Z, Z = [W, X_1, y]
    // with W = [X_0, Z_1].
    let w_cols: Vec<usize> = (0..l).collect();
    let x0_cols: Vec<usize> = (0..k0).collect();
    let x1_cols: Vec<usize> = (l..l + k1).collect();
    let regressor_cols: Vec<usize> = x1_cols.iter().chain(&x0_cols).copied().collect();
    let y_col = [l + k1];
    let s = cross_products(input, omega);
    let block = |rows: &[usize], cols: &[usize]| {
        Mat::from_fn(rows.len(), cols.len(), |a, b| s[(rows[a], cols[b])])
    };

    // The first stage, Pi = S_WW^-1 S_WX1, and the second, beta = A^-1
    // Pi_full' S_Wy with A = Pi_full' S_WW Pi_full and Pi_full = [Pi, E_0],
    // E_0 the columns of W that are X_0, so that X_hat = W Pi_full.
    let s_ww = block(&w_cols, &w_cols);
    let (g_factor, _) = gram_factor(s_ww.as_ref(), Model::FirstStage)?;
    let solve_w = |rhs: Mat<f64>| {
        g_factor
            .solve(rhs.as_ref())
            .map_err(|e| Error::linalg(Model::FirstStage, e))
    };
    let pi = solve_w(block(&w_cols, &x1_cols))?;
    let pi_full = Mat::from_fn(l, k, |r, j| {
        if j < k1 {
            pi[(r, j)]
        } else {
            f64::from(u8::from(r == j - k1))
        }
    });
    let ww_pi = product(s_ww.as_ref(), pi_full.as_ref());
    let a = symmetric(&product(pi_full.transpose(), ww_pi.as_ref()));
    let (factor, rcond) = gram_factor(a.as_ref(), Model::Outcome)?;
    let rhs = product(pi_full.transpose(), block(&w_cols, &y_col).as_ref());
    let beta = factor
        .solve(rhs.as_ref())
        .map_err(|e| Error::linalg(Model::Outcome, e))?;
    let beta: Vec<f64> = (0..k).map(|j| beta[(j, 0)]).collect();

    // The auxiliary regressions of the diagnostics: X_1 on X_0 alone, y on
    // X, y on [X, X_hat_1], which spans [X, V], and the residuals u on W,
    // whose cross products with W are S_Wy - S_WX beta.
    let restricted = if k0 == 0 {
        Mat::zeros(0, k1)
    } else {
        let (f, _) = gram_factor(block(&x0_cols, &x0_cols).as_ref(), Model::FirstStage)?;
        f.solve(block(&x0_cols, &x1_cols).as_ref())
            .map_err(|e| Error::linalg(Model::FirstStage, e))?
    };
    let on_x = solve_gram(
        &block(&regressor_cols, &regressor_cols),
        &block(&regressor_cols, &y_col),
    );
    let on_xv = {
        // [X, W Pi]' Omega [X, W Pi] and [X, W Pi]' Omega y.
        let x_w_pi = product(block(&regressor_cols, &w_cols).as_ref(), pi.as_ref());
        let pi_ww_pi = product(pi.transpose(), ww_pi.subcols(0, k1));
        let g = symmetric(&Mat::from_fn(k + k1, k + k1, |a, b| match (a < k, b < k) {
            (true, true) => s[(regressor_cols[a], regressor_cols[b])],
            (true, false) => x_w_pi[(a, b - k)],
            (false, true) => x_w_pi[(b, a - k)],
            (false, false) => pi_ww_pi[(a - k, b - k)],
        }));
        let y_w_pi = product(pi.transpose(), block(&w_cols, &y_col).as_ref());
        let rhs = Mat::from_fn(k + k1, 1, |a, _| {
            if a < k {
                s[(regressor_cols[a], y_col[0])]
            } else {
                y_w_pi[(a - k, 0)]
            }
        });
        solve_gram(&g, &rhs)
    };
    let sargan_coefficients = (l1 > k1)
        .then(|| {
            let w_x = block(&w_cols, &regressor_cols);
            let w_u = Mat::from_fn(l, 1, |r, _| {
                s[(r, y_col[0])] - (0..k).map(|j| w_x[(r, j)] * beta[j]).sum::<f64>()
            });
            solve_w(w_u)
        })
        .transpose()?;

    // The second pass: residuals, the meat and the residual sums of squares,
    // each summed directly.
    let models = Models {
        pi: &pi,
        beta: &beta,
        restricted: &restricted,
        on_x: on_x.as_ref(),
        on_xv: on_xv.as_ref(),
        sargan: sargan_coefficients.as_ref(),
    };
    let clustered = input.cluster.is_some();
    let pass = second_pass(input, omega, &models, !clustered);
    let u = pass.residuals;
    let df_residual = n_used - k;
    let sigma2 = (df_residual > 0).then(|| pass.uu / df_residual as f64);
    let bread = symmetric_inverse(&factor, k, Model::Outcome)?;
    let model_covariance = scaled_covariance(bread.as_ref(), sigma2)?;
    let m = match input.cluster {
        Some(cluster) => {
            let xhat = Mat::from_fn(n, k, |i, j| {
                if j < k1 {
                    (0..l).map(|r| w_entry(input, i, r) * pi[(r, j)]).sum()
                } else {
                    input.exogenous[(i, j - k1)]
                }
            });
            meat(
                xhat.as_ref(),
                |i| omega[i] * u[i],
                Some(&Clusters::from_codes(cluster)),
            )?
        }
        None => pass.meat,
    };
    let core = sandwich_with_inverse(bread.as_ref(), m.as_ref());
    let groups = input.cluster.map(|cl| used_clusters(cl, omega));
    let robust_covariance =
        scaled_covariance(core.as_ref(), opts.adjustment.factor(n_used, k, groups))?;

    let first_stage = (0..k1)
        .map(|j| {
            let (full, reduced) = (pass.first[j], pass.restricted[j]);
            FirstStage {
                f: f_test(reduced, full, l1, n_used - l),
                partial_r2: (reduced > 0.0).then(|| (reduced - full) / reduced),
                coefficients: (0..l).map(|r| pi[(r, j)]).collect(),
            }
        })
        .collect();
    let wu_hausman = match (pass.on_x, pass.on_xv) {
        (Some(o), Some(e)) if n_used > k + k1 => Some(f_test(o, e, k1, n_used - k - k1)),
        _ => None,
    };
    let sargan = pass.sargan.map(|rss| {
        let tss = pass.uu;
        let df = (l1 - k1) as f64;
        let statistic = (tss > 0.0).then(|| n_used as f64 * (1.0 - rss / tss));
        Test::chi_square(
            statistic,
            df,
            statistic.map(|s| epistat_stats::dist::chi_square::sf(s, df)),
        )
    });

    let names = (0..k1)
        .map(|j| format!("endogenous{j}"))
        .chain((0..k0).map(|j| format!("exogenous{j}")))
        .collect();
    Ok(TwoSls {
        coefficients: beta,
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
        clustered,
        n: (n, n_used),
    })
}

/// Entry `(i, r)` of `W = [X_0, Z_1]`.
fn w_entry(input: &IvInput<'_>, i: usize, r: usize) -> f64 {
    let k0 = input.exogenous.ncols();
    if r < k0 {
        input.exogenous[(i, r)]
    } else {
        input.instruments[(i, r - k0)]
    }
}

/// `S = Z' Omega Z` for `Z = [X_0, Z_1, X_1, y]`, from blocks of
/// [`ROW_BLOCK`] rows formed one at a time, in parallel, and added in block
/// order, so the result does not depend on the number of threads.
fn cross_products(input: &IvInput<'_>, omega: &[f64]) -> Mat<f64> {
    let n = omega.len();
    let (k0, l1, k1) = (
        input.exogenous.ncols(),
        input.instruments.ncols(),
        input.endogenous.ncols(),
    );
    let l = k0 + l1;
    let q = l + k1 + 1;
    let term = |b: usize| {
        let rows = b * ROW_BLOCK..((b + 1) * ROW_BLOCK).min(n);
        let z = Mat::from_fn(rows.len(), q, |t, j| {
            let i = rows.start + t;
            if j < l {
                w_entry(input, i, j)
            } else if j < l + k1 {
                input.endogenous[(i, j - l)]
            } else {
                input.outcome[i]
            }
        });
        let factors: Vec<f64> = rows.map(|i| omega[i].sqrt()).collect();
        block_scaled_gram(z.as_ref(), &factors)
    };
    let terms: Vec<Mat<f64>> = (0..n.div_ceil(ROW_BLOCK))
        .into_par_iter()
        .map(term)
        .collect();
    let mut sum = BlockSum::new(n, q, q);
    for t in &terms {
        sum.add(t);
    }
    sum.finish_symmetric()
}

/// `A B`, each entry a sum over the inner index in increasing order.
fn product(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
        (0..a.ncols()).map(|t| a[(i, t)] * b[(t, j)]).sum()
    })
}

/// `(m + m') / 2`, exactly symmetric.
fn symmetric(m: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(m.nrows(), m.ncols(), |a, b| m[(a, b)].midpoint(m[(b, a)]))
}

/// The solution of the normal equations `g c = rhs`, or `None` when `g` is
/// singular, as for a diagnostic whose regression is singular.
fn solve_gram(g: &Mat<f64>, rhs: &Mat<f64>) -> Option<Mat<f64>> {
    let (factor, _) = gram_factor(g.as_ref(), Model::Outcome).ok()?;
    factor.solve(rhs.as_ref()).ok()
}

/// The coefficients of the regressions the second pass forms residuals of.
struct Models<'a> {
    /// The first stage, `l x k_1`.
    pi: &'a Mat<f64>,
    /// The second stage.
    beta: &'a [f64],
    /// `X_1` on `X_0`, `k_0 x k_1`.
    restricted: &'a Mat<f64>,
    /// `y` on `X`.
    on_x: Option<&'a Mat<f64>>,
    /// `y` on `[X, X_hat_1]`.
    on_xv: Option<&'a Mat<f64>>,
    /// `u` on `W`.
    sargan: Option<&'a Mat<f64>>,
}

/// What [`second_pass`] sums.
struct Pass {
    residuals: Vec<f64>,
    /// `sum w u^2`.
    uu: f64,
    meat: Mat<f64>,
    /// The residual sums of squares of the first stage, of `X_1` on `X_0`
    /// alone, of `y` on `X` and on `[X, X_hat_1]`, and of `u` on `W`.
    first: Vec<f64>,
    restricted: Vec<f64>,
    on_x: Option<f64>,
    on_xv: Option<f64>,
    sargan: Option<f64>,
}

/// One pass over the rows in blocks of [`ROW_BLOCK`], in parallel: the
/// residuals `u_i = y_i - x_i' beta`, the meat `sum (w_i u_i)^2 x_hat_i
/// x_hat_i'` when `meat` is set, and each residual sum of squares as a
/// compensated sum within a block, the blocks added in order.
fn second_pass(input: &IvInput<'_>, omega: &[f64], m: &Models<'_>, meat: bool) -> Pass {
    let n = omega.len();
    let (k0, l1, k1) = (
        input.exogenous.ncols(),
        input.instruments.ncols(),
        input.endogenous.ncols(),
    );
    let (k, l) = (k0 + k1, k0 + l1);
    // The sums of one block: u'u, the first stage and restricted sums of
    // each endogenous regressor, then y on X, on [X, X_hat_1], u on W.
    let width = 1 + 2 * k1 + 3;
    let mut residuals = vec![0.0; n];
    let block = |(b, u): (usize, &mut [f64])| {
        let start = b * ROW_BLOCK;
        let mut sums = vec![Compensated::new(); width];
        let mut xhat = Mat::<f64>::zeros(if meat { u.len() } else { 0 }, k);
        let mut factors = vec![0.0; if meat { u.len() } else { 0 }];
        let (mut wi, mut x1i, mut fit1) = (vec![0.0; l], vec![0.0; k1], vec![0.0; k1]);
        for (t, ui) in u.iter_mut().enumerate() {
            let i = start + t;
            for (r, v) in wi.iter_mut().enumerate() {
                *v = w_entry(input, i, r);
            }
            for (j, v) in x1i.iter_mut().enumerate() {
                *v = input.endogenous[(i, j)];
            }
            let (y, w) = (input.outcome[i], omega[i]);
            for (j, f) in fit1.iter_mut().enumerate() {
                *f = (0..l).map(|r| wi[r] * m.pi[(r, j)]).sum();
            }
            // x_i = [x_1i, x_0i], x_0i the first k_0 entries of w_i.
            let x = |j: usize| if j < k1 { x1i[j] } else { wi[j - k1] };
            *ui = y - (0..k).map(|j| x(j) * m.beta[j]).sum::<f64>();
            sums[0].add(w * *ui * *ui);
            for j in 0..k1 {
                let v = x1i[j] - fit1[j];
                sums[1 + j].add(w * v * v);
                let r0 = x1i[j] - (0..k0).map(|r| wi[r] * m.restricted[(r, j)]).sum::<f64>();
                sums[1 + k1 + j].add(w * r0 * r0);
            }
            if let Some(c) = m.on_x {
                let e = y - (0..k).map(|j| x(j) * c[(j, 0)]).sum::<f64>();
                sums[1 + 2 * k1].add(w * e * e);
            }
            if let Some(c) = m.on_xv {
                let e = y
                    - (0..k).map(|j| x(j) * c[(j, 0)]).sum::<f64>()
                    - (0..k1).map(|j| fit1[j] * c[(k + j, 0)]).sum::<f64>();
                sums[2 + 2 * k1].add(w * e * e);
            }
            if let Some(c) = m.sargan {
                let e = *ui - (0..l).map(|r| wi[r] * c[(r, 0)]).sum::<f64>();
                sums[3 + 2 * k1].add(w * e * e);
            }
            if meat {
                for j in 0..k {
                    xhat[(t, j)] = if j < k1 { fit1[j] } else { wi[j - k1] };
                }
                factors[t] = w * *ui;
            }
        }
        let gram = meat.then(|| block_scaled_gram(xhat.as_ref(), &factors));
        (
            sums.iter().map(Compensated::value).collect::<Vec<f64>>(),
            gram,
        )
    };
    let parts: Vec<(Vec<f64>, Option<Mat<f64>>)> = residuals
        .par_chunks_mut(ROW_BLOCK)
        .enumerate()
        .map(block)
        .collect();
    let mut totals = vec![Compensated::new(); width];
    let mut gram = BlockSum::new(n, k, k);
    for (sums, g) in &parts {
        for (total, &v) in totals.iter_mut().zip(sums) {
            total.add(v);
        }
        if let Some(g) = g {
            gram.add(g);
        }
    }
    let totals: Vec<f64> = totals.iter().map(Compensated::value).collect();
    Pass {
        residuals,
        uu: totals[0],
        meat: gram.finish_symmetric(),
        first: totals[1..=k1].to_vec(),
        restricted: totals[1 + k1..=2 * k1].to_vec(),
        on_x: m.on_x.map(|_| totals[1 + 2 * k1]),
        on_xv: m.on_xv.map(|_| totals[2 + 2 * k1]),
        sargan: m.sargan.map(|_| totals[3 + 2 * k1]),
    }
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
    /// The Fieller set of the effect at the level of the options, from the
    /// covariance of the two differences; `None` where that covariance is
    /// undefined.
    pub fieller: Option<ConfidenceSet>,
}

/// The Wald estimator of the effect of an exposure with a binary instrument,
/// with the delta-method variance and the Fieller set.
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
    let fieller = fieller(&influence, groups.as_ref(), dy, da, opts.level)?;
    Ok(WaldIv {
        effect,
        outcome_difference,
        exposure_difference,
        influence,
        fieller,
    })
}

/// The Fieller set of `dy / da` at `level` from the influence of the two
/// differences.
fn fieller(
    influence: &Influence,
    groups: Option<&Clusters>,
    dy: f64,
    da: f64,
    level: Level,
) -> Result<Option<ConfidenceSet>> {
    let v = influence.variance(groups)?;
    let (Some(vyy), Some(vya), Some(vaa)) = (v.get(0, 0), v.get(0, 1), v.get(1, 1)) else {
        return Ok(None);
    };
    let c = epistat_stats::dist::normal::two_sided_z(level).powi(2);
    Ok(Some(ConfidenceSet::quadratic(
        da * da - c * vaa,
        -2.0 * (dy * da - c * vya),
        dy * dy - c * vyy,
    )))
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
    let cw = hcat(input.exogenous, input.instruments);
    let (link, variance_function) = crate::aipw::canonical(opts.family)?;
    let (n, omega) = (input.outcome.len(), &c.omega);
    let (k1, k) = (
        input.endogenous.ncols(),
        input.endogenous.ncols() + input.exogenous.ncols(),
    );
    let l = cw.ncols();
    let p = k + k1;
    let v = project(cw.as_ref(), omega, input.endogenous, Model::FirstStage)?;
    // D = [X_1, X_0, V].
    let d = Mat::from_fn(n, p, |i, j| {
        if j < k1 {
            input.endogenous[(i, j)]
        } else if j < k {
            input.exogenous[(i, j - k1)]
        } else {
            v[(i, j - k)]
        }
    });
    let glm = Glm::new(opts.family, link);
    let (fit, theta) = fit_glm(
        &glm,
        &glm_data(d.as_ref(), input.outcome, Some(omega), None, Model::Outcome)?,
        Model::Outcome,
    )?;
    let mu = &fit.fitted;
    let resid: Vec<f64> = (0..n).map(|i| input.outcome[i] - mu[i]).collect();

    // A = D' Omega V D; C = D' Omega V W; s = W' Omega (y - mu).
    let ov: Vec<f64> = (0..n)
        .map(|i| omega[i] * variance_function(mu[i]))
        .collect();
    let a = weighted_gram(d.as_ref(), &ov).map_err(|e| Error::linalg(Model::Outcome, e))?;
    let (a_factor, _) = gram_factor(a.as_ref(), Model::Outcome)?;
    let cross = weighted_cross(d.as_ref(), &ov, cw.as_ref());
    let s_vec = weighted_xtz(cw.as_ref(), omega, &resid)
        .map_err(|e| Error::linalg(Model::FirstStage, e))?;
    let gww = weighted_gram(cw.as_ref(), omega).map_err(|e| Error::linalg(Model::FirstStage, e))?;
    let (g_factor, _) = gram_factor(gww.as_ref(), Model::FirstStage)?;
    let solve_a = |m: MatRef<'_, f64>| {
        a_factor
            .solve(m)
            .map_err(|e| Error::linalg(Model::Outcome, e))
    };
    // C_j = A^-1 N_j with N_j = M_j (W' Omega W)^-1, from M_j' solved
    // against W' Omega W; each row-major for the pass below.
    let c_blocks: Vec<Vec<f64>> = (0..k1)
        .map(|j| {
            let r = k + j;
            let m_t = Mat::from_fn(l, p, |s, q| {
                let own = theta[r] * cross[(q, s)];
                if q == r { own - s_vec[(s, 0)] } else { own }
            });
            let n_j = g_factor
                .solve(m_t.as_ref())
                .map_err(|e| Error::linalg(Model::FirstStage, e))?;
            let c_j = solve_a(n_j.transpose())?;
            Ok((0..p * l).map(|e| c_j[(e / l, e % l)]).collect())
        })
        .collect::<Result<_>>()?;
    let a_inverse = solve_a(Mat::<f64>::identity(p, p).as_ref())?;
    let a_inverse: Vec<f64> = (0..p * p).map(|e| a_inverse[(e / p, e % p)]).collect();
    // The influence of person i, written once in its final place:
    // A^-1 (omega_i r_i d_i) + sum_j omega_i v_ij C_j w_i.
    let mut values = vec![0.0; p * n];
    let (mut di, mut wi) = (vec![0.0; p], vec![0.0; l]);
    for i in 0..n {
        for (j, x) in di.iter_mut().enumerate() {
            *x = d[(i, j)];
        }
        for (s, x) in wi.iter_mut().enumerate() {
            *x = cw[(i, s)];
        }
        let own = omega[i] * resid[i];
        for r in 0..p {
            let row = &a_inverse[r * p..(r + 1) * p];
            let mut value = own * row.iter().zip(&di).map(|(a, x)| a * x).sum::<f64>();
            for (j, c_j) in c_blocks.iter().enumerate() {
                let row = &c_j[r * l..(r + 1) * l];
                let dot: f64 = row.iter().zip(&wi).map(|(c, x)| c * x).sum();
                value += omega[i] * v[(i, j)] * dot;
            }
            values[r * n + i] = value;
        }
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
