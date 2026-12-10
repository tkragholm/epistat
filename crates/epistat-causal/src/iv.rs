//! Instrumental variable estimators: the Wald estimator for a binary
//! instrument, two-stage least squares with its diagnostics, and two-stage
//! residual inclusion for a binary or count outcome.
//!
//! An instrument $Z$ moves the exposure $A$, has no effect on the outcome $Y$
//! except through $A$, and shares no cause with $Y$. Under these conditions,
//! and monotonicity for the Wald estimator, the estimators below give the
//! effect of the exposure in the persons whose exposure the instrument moves
//! (Angrist, Imbens and Rubin 1996). Whether the conditions hold is a matter of
//! design, not of the data; the diagnostics test only what the data can
//! test.
//!
//! # Wald estimator
//!
//! [`WaldIv`], for a binary instrument, with case weights $w$:
//!
//! $$
//! \hat\beta = \frac{\bar y_1 - \bar y_0}{\bar a_1 - \bar a_0}
//! $$
//!
//! with $\bar y_z$ and $\bar a_z$ the weighted means of the outcome and the
//! exposure where $Z = z$. The influence of each difference on the dfbeta
//! scale is $w_i (y_i - \bar y_1) / S_1$ for $Z = 1$ and
//! $-w_i (y_i - \bar y_0) / S_0$ for $Z = 0$, with $S_z$ the sum of the weights
//! where $Z = z$, and the effect has the delta-method influence
//! $(\mathrm{IF}_ y - \hat\beta \thinspace \mathrm{IF}_ a) / (\bar a_1 - \bar a_0)$.
//! The estimate equals the two-stage least squares slope of $Y$ on $A$ with
//! $Z$ as instrument, and its variance equals that estimator's sandwich
//! without a small-sample factor (`sandwich::vcovHC(type = "HC0")`), or with
//! clusters $G / (G - 1)$ times the clustered one
//! (`sandwich::vcovCL(type = "HC0")`).
//!
//! The Fieller set (Fieller 1954) of the effect is the set of the $\beta$ that
//! the Wald test of $\bar y_1 - \bar y_0 - \beta (\bar a_1 - \bar a_0) = 0$
//! does not reject. With $V$ the covariance of the two differences
//! $\Delta_y$ and $\Delta_a$ and $z$ the normal quantile of the level, it is
//! the quadratic inequality
//!
//! $$
//! (\Delta_y - \beta \Delta_a)^2 \le z^2 (V_{yy} - 2 \beta V_{ya} + \beta^2 V_{aa}),
//! $$
//!
//! an interval when $\Delta_a^2 > z^2 V_{aa}$, the exposure difference
//! significant, and otherwise the union of two rays or the whole line, as
//! [`ConfidenceSet`] has them. Unlike the delta-method interval its level
//! does not depend on the strength of the instrument; it is the robust
//! Anderson-Rubin set of [`crate::weak_iv`] with a binary instrument and no
//! covariates.
//!
//! # Two-stage least squares
//!
//! [`TwoSls`] takes the endogenous regressors $X_1$ ($k_1$ columns), the
//! exogenous regressors $X_0$ ($k_0$ columns, the intercept among them) and the
//! excluded instruments $Z_1$ ($l_1 \ge k_1$ columns). With the regressors
//! $X = [X_1, X_0]$ ($k$ columns), the instruments $W = [X_0, Z_1]$ ($l$
//! columns), the diagonal $\Omega$ of the case weights and
//! $P = W (W^\top \Omega W)^{-1} W^\top \Omega$:
//!
//! $$
//! \begin{aligned}
//! \hat X &= P X = [P X_1, X_0] \cr
//! \hat\beta &= (\hat X^\top \Omega \hat X)^{-1} \hat X^\top \Omega y \cr
//! u &= y - X \hat\beta
//! \end{aligned}
//! $$
//!
//! The residuals $u$ use the observed $X$, not $\hat X$: the residuals of the
//! second-stage regression of $y$ on $\hat X$ are not those of the model, and
//! the standard errors of that regression are wrong. With $n$ the persons of
//! positive weight, $B = (\hat X^\top \Omega \hat X)^{-1}$ and the residual
//! degrees of freedom $n - k$:
//!
//! $$
//! \begin{aligned}
//! &\text{model-based:} && V = \hat\sigma^2 B, && \hat\sigma^2 = \textstyle\sum_i w_i u_i^2 / (n - k) \cr
//! &\text{robust:} && V = c B M B, && M = \textstyle\sum_i (w_i u_i)^2 \hat x_i \hat x_i^\top \cr
//! &\text{clustered:} && V = c B M B, && M = \textstyle\sum_g s_g s_g^\top, \quad s_g = \textstyle\sum_{i \in g} w_i u_i \hat x_i
//! \end{aligned}
//! $$
//!
//! as `AER::ivreg`'s `vcov` and `sandwich::vcovHC` and `vcovCL` give them, with
//! the small-sample factor $c$ of [`SandwichType`] on $n$ rows, rank $k$
//! and $G$ clusters with a person of positive weight. The intervals and
//! p-values of [`TwoSlsFit`]'s table use Student's t on $n - k$ degrees of freedom
//! for either covariance, as `AER`'s `summary` does.
//!
//! The diagnostics are those of `summary(fit, diagnostics = TRUE)` in `AER`,
//! each from weighted least squares fits. The weak-instrument test of
//! endogenous regressor $j$, on $l_1$ and $n - l$ degrees of freedom, with
//! $\mathrm{RSS}_ {1j}$ and $\mathrm{RSS}_ {0j}$ the residual sums of squares of
//! $X_{1j}$ on $W$ and on $X_0$ alone:
//!
//! $$
//! F_j = \frac{(\mathrm{RSS}_ {0j} - \mathrm{RSS}_ {1j}) / l_1}{\mathrm{RSS}_ {1j} / (n - l)},
//! \qquad
//! \text{partial } R^2_j = \frac{\mathrm{RSS}_ {0j} - \mathrm{RSS}_ {1j}}{\mathrm{RSS}_ {0j}}.
//! $$
//!
//! The Wu-Hausman test, on $k_1$ and $n - k - k_1$ degrees of freedom, with
//! $\mathrm{RSS}_ X$ that of $y$ on $X$ and $\mathrm{RSS}_ {XV}$ that of $y$ on
//! $[X, V]$, $V = X_1 - P X_1$:
//!
//! $$
//! F = \frac{(\mathrm{RSS}_ X - \mathrm{RSS}_ {XV}) / k_1}{\mathrm{RSS}_ {XV} / (n - k - k_1)}.
//! $$
//!
//! The Sargan test, chi-square on $l_1 - k_1$ degrees of freedom, with
//! $\mathrm{RSS}_ u$ that of $u$ on $W$ and $\mathrm{TSS}_ u = \sum_i w_i u_i^2$:
//!
//! $$
//! S = n (1 - \mathrm{RSS}_ u / \mathrm{TSS}_ u).
//! $$
//!
//! The first-stage F is the one for each endogenous regressor alone, as `AER`
//! gives it, not the conditional F of Sanderson and Windmeijer for several.
//! An F below 10 is the usual sign of a weak instrument (Staiger and Stock
//! 1997); the critical values of Stock and Yogo (2005) are a table the user
//! reads, and a weak instrument is reported, not refused. Wu-Hausman adds the
//! first-stage residuals $V$ where `AER` adds the first-stage fitted values;
//! the two span the same columns with $X$, so the residual sums are the same.
//! The Sargan test is `None` for an exactly identified model. Its $R^2$ is
//! uncentered, $u^\top \Omega P u / u^\top \Omega u$. `AER` centres it; the two
//! agree when the instruments include an intercept, since the residuals then
//! have weighted mean 0, and without an intercept `AER`'s can be negative.
//!
//! Every coefficient comes from one cross-product matrix, as in `ivreg2`
//! (Baum, Schaffer and Stillman 2003). With $Z = [W, X_1, y]$,
//! $S = Z^\top \Omega Z$ is summed in fixed blocks of rows, and
//!
//! $$
//! \begin{aligned}
//! \Pi &= S_{WW}^{-1} S_{WX_1}, \qquad \Pi_{\text{full}} = [\Pi, E_0], \qquad \hat X = W \Pi_{\text{full}} \cr
//! \hat\beta &= (\Pi_{\text{full}}^\top S_{WW} \Pi_{\text{full}})^{-1} \Pi_{\text{full}}^\top S_{Wy}
//! \end{aligned}
//! $$
//!
//! with $E_0$ the columns of $W$ that are $X_0$. The regressions of the
//! diagnostics take their coefficients from blocks of $S$ too, the one on
//! $[X, V]$ in the basis $[X, \hat X_1]$, which spans the same columns. A
//! second pass over the rows forms $u$, the meat and every residual sum of
//! squares directly, not as a difference of cross products, so none loses
//! digits when an $R^2$ is near 1.
//!
//! # Two-stage residual inclusion
//!
//! [`Tsri`] (Terza, Basu and Rathouz 2008) regresses each endogenous regressor
//! on $W$ by weighted least squares, and fits a generalised linear model with
//! the canonical link of the outcome on $D = [X_1, X_0, V]$, with $V$ the
//! first-stage residuals. The coefficients of $V$ test endogeneity. The
//! second-stage model treats $V$ as known, so its covariance is too small. The
//! covariance of [`TsriFit`] is the sandwich of the stacked estimating equations
//! of the two stages, with the first-stage coefficients $\Pi_j$ and the
//! second-stage $\theta$:
//!
//! $$
//! \begin{aligned}
//! \psi_{1ij} &= w_i W_i v_{ij}, & v_{ij} &= x_{1ij} - W_i^\top \Pi_j \cr
//! \psi_{2i} &= w_i D_i (y_i - \mu_i), & \mu_i &= g^{-1}(D_i^\top \theta) \cr
//! \mathrm{IF}_ i &= A^{-1} \Bigl( \psi_{2i} + \textstyle\sum_j M_j (W^\top \Omega W)^{-1} \psi_{1ij} \Bigr) \cr
//! A &= \textstyle\sum_i w_i V(\mu_i) D_i D_i^\top \cr
//! M_j &= \textstyle\sum_i w_i \bigl[ V(\mu_i) \theta_{k + j} D_i W_i^\top - (y_i - \mu_i) e_{k + j} W_i^\top \bigr]
//! \end{aligned}
//! $$
//!
//! where $V(\mu)$ is the variance function and $e_{k + j}$ the unit vector of
//! the coefficient of $v_j$; $M_j$ is the derivative of the second-stage
//! equations with respect to $\Pi_j$. With $A^{-1}$ and
//! $C_j = A^{-1} M_j (W^\top \Omega W)^{-1}$ formed once,
//! $\mathrm{IF}_ i = A^{-1} \psi_{2i} + \sum_j w_i v_{ij} C_j W_i$ is formed
//! row by row. The influences $\mathrm{IF}_ i$ are on the dfbeta scale,
//! $\hat\theta - \theta \approx \sum_i \mathrm{IF}_ i$, so the covariance is
//! $\sum_i \mathrm{IF}_ i \mathrm{IF}_ i^\top$ without clusters and
//! $G / (G - 1) \sum_g S_g S_g^\top$ of the cluster sums
//! with them, the rule of [`ClusterRule`](epistat_inference::ClusterRule) that
//! the crate's other estimators follow. It is the infinitesimal jackknife of the
//! whole two-stage procedure, which a bootstrap approximates. With a Gaussian
//! outcome the coefficients of $X$ are those of two-stage least squares, and
//! with as many instruments as endogenous regressors so is the covariance:
//! the robust one of [`TwoSls`] without a small-sample factor.
//!
//! The coefficient of $X_1$ in a logistic second stage is an odds ratio
//! conditional on the first-stage residual, not the marginal or the complier
//! odds ratio, and it is consistent only under the conditions of Terza et al.
//!
//! # Edge cases
//!
//! Fewer excluded instruments than endogenous regressors is an error: the model
//! is not identified. A system whose Gram matrix has a reciprocal condition
//! number below the machine epsilon ($W$ or $\hat X$ of rank below its columns,
//! about the point where R's `lm.fit` would drop a column) is
//! [`Error::Singular`]. A diagnostic whose own regression is singular is
//! `None`. `sigma` and the model-based covariance are `None` without residual
//! degrees of freedom; the robust covariance is `None` where the small-sample
//! factor does not exist. [`WaldIvFit::effect`] is `None` when the exposure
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
    Acceptances, CaseWeights, CodeOrder, Coded, Coefficients, Col, Covariance, Diagnostics,
    EffectScale, Estimate, Estimator, FitError, Fitted, Glance, InputError, Level, Missing,
    NullDistribution, Table, Test, Tidy, VarianceKind, Weights,
};
use epistat_glm::{Family, Glm};
use epistat_inference::sandwich::{SandwichType, meat, sandwich_with_inverse};
use epistat_inference::{Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_linalg::{
    Attempt, BlockSum, Factor, Mat, MatRef, Method, ROW_BLOCK, block_scaled_gram, weighted_gram,
    weighted_xtz, xtv,
};
use epistat_stats::sum::Compensated;
use rayon::prelude::*;

use crate::bind::{Kept, WeightRole, binary, columns, design, outcome_column, required};
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_design, check_finite, check_len, clusters, coefficient_table,
    combined_variance, compensated, fit_glm, glm_data, row_keys, rule, wald,
};
use crate::weak_iv::ConfidenceSet;

/// The data of [`TwoSls`] and [`Tsri`].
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

/// What two-stage least squares does besides the data, as the
/// specification gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct IvOptions {
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    /// The small-sample factor of the robust covariance, by default
    /// [`SandwichType::Hc1`], the default of `sandwich::vcovCL` and
    /// Stata's `vce(robust)` and `vce(cluster)`.
    pub sandwich: SandwichType,
}

/// The first-stage regression of one endogenous regressor.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct FirstStage {
    f: Test,
    partial_r2: Option<f64>,
    coefficients: Vec<f64>,
}

impl FirstStage {
    /// The F test of the excluded instruments, on $l_1$ and $n - l$ degrees of
    /// freedom; its statistic is `None` without residual degrees of freedom.
    #[must_use]
    pub const fn f(&self) -> &Test {
        &self.f
    }

    /// The share of the variance of the regressor, given the exogenous
    /// regressors, that the excluded instruments account for; `None` when the
    /// regressor is a combination of the exogenous regressors.
    #[must_use]
    pub const fn partial_r2(&self) -> Option<f64> {
        self.partial_r2
    }

    /// The coefficients of the regression on `[exogenous, instruments]`, in
    /// that order.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }
}

/// The result of [`TwoSls`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TwoSlsFit {
    coefficients: Vec<f64>,
    model_covariance: Covariance,
    robust_covariance: Covariance,
    sigma: Option<f64>,
    df_residual: usize,
    residuals: Vec<f64>,
    first_stage: Vec<FirstStage>,
    wu_hausman: Option<Test>,
    sargan: Option<Test>,
    rcond: f64,
    sandwich: SandwichType,
    names: Vec<String>,
    clustered: bool,
    n: (usize, usize),
    level: Level,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<TwoSls>,
}

impl TwoSlsFit {
    /// The coefficients of the endogenous regressors, then of the exogenous
    /// ones, named `endogenous0`, ..., `exogenous0`, ... in the table.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// $\hat\sigma^2 (\hat X^\top \Omega \hat X)^{-1}$, `AER::ivreg`'s `vcov`; every entry
    /// `None` without residual degrees of freedom.
    #[must_use]
    pub const fn model_covariance(&self) -> &Covariance {
        &self.model_covariance
    }

    /// The sandwich, clustered when clusters were given, with the factor of
    /// [`TwoSls::sandwich`]; every entry `None` where the factor does
    /// not exist.
    #[must_use]
    pub const fn robust_covariance(&self) -> &Covariance {
        &self.robust_covariance
    }

    /// The residual standard deviation, `None` without residual degrees of
    /// freedom.
    #[must_use]
    pub const fn sigma(&self) -> Option<f64> {
        self.sigma
    }

    /// The residual degrees of freedom, $n - k$.
    #[must_use]
    pub const fn df_residual(&self) -> usize {
        self.df_residual
    }

    /// The residuals $y - X \hat\beta$ of every person, with the observed
    /// regressors.
    #[must_use]
    pub fn residuals(&self) -> &[f64] {
        &self.residuals
    }

    /// The first-stage regression of each endogenous regressor.
    #[must_use]
    pub fn first_stage(&self) -> &[FirstStage] {
        &self.first_stage
    }

    /// The Wu-Hausman test of the endogeneity of the regressors, `None` when
    /// its regression is singular or has no residual degrees of freedom.
    #[must_use]
    pub const fn wu_hausman(&self) -> Option<Test> {
        self.wu_hausman
    }

    /// The Sargan test of the over-identifying restrictions, `None` for an
    /// exactly identified model.
    #[must_use]
    pub const fn sargan(&self) -> Option<Test> {
        self.sargan
    }

    /// The estimated reciprocal condition number of $\hat X^\top \Omega \hat X$,
    /// which a weak instrument makes small; the error of the coefficients is
    /// about $\epsilon / \mathrm{rcond}$ relative.
    #[must_use]
    pub const fn rcond(&self) -> f64 {
        self.rcond
    }

    /// The factor of the robust covariance.
    #[must_use]
    pub const fn sandwich(&self) -> &SandwichType {
        &self.sandwich
    }
}

impl TwoSlsFit {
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
impl Tidy for TwoSlsFit {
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

    fn level(&self) -> Level {
        self.level
    }
}

crate::fitted::fitted!(TwoSlsFit, "Two-stage least squares", |s| diagnostics &s.diagnostics, glance Glance::new(s.n.0, s.n.1));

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

/// $\sum_i \omega_i y_{ij} d_i$ for each column $j$ of $y$, as a $p \times m$ matrix.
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

/// $y - d b$, each entry a sum over the columns of $d$ in order.
fn residuals(d: MatRef<'_, f64>, b: MatRef<'_, f64>, y: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(y.nrows(), y.ncols(), |i, j| {
        let fitted: f64 = (0..d.ncols()).map(|r| d[(i, r)] * b[(r, j)]).sum();
        y[(i, j)] - fitted
    })
}

/// The residuals $y - d b$, $n \times m$, of the weighted least squares fit of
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
    /// The Cholesky factor of $d^\top \Omega d$.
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

/// The F test of $(a - b) / \mathrm{df}_ 1$ against $b / \mathrm{df}_ 2$, with its statistic `None`
/// where `df2` is 0 or `b` is not positive.
fn f_test(restricted: f64, full: f64, df1: usize, df2: usize) -> Test {
    let (d1, d2) = (df1 as f64, df2 as f64);
    let statistic = (df2 > 0 && full > 0.0).then(|| ((restricted - full) / d1) / (full / d2));
    let p_value = statistic.map(|f| epistat_stats::dist::f::sf(f, d1, d2));
    Test::new(
        statistic,
        Some(d1),
        p_value,
        NullDistribution::F { df2: d2 },
    )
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
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value
/// that is not finite and no endogenous regressor or instrument;
/// [`Error::Invalid`] for fewer instruments than endogenous regressors and
/// no more persons of positive weight than regressors; [`Error::Singular`]
/// for instruments or projected regressors of deficient rank.
pub(crate) fn two_sls(input: &IvInput<'_>, opts: &IvOptions) -> Result<TwoSlsFit> {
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
        scaled_covariance(core.as_ref(), opts.sandwich.factor(n_used, k, groups))?;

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
    Ok(TwoSlsFit {
        level: opts.level,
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
        sandwich: opts.sandwich,
        names,
        clustered,
        n: (n, n_used),
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}

/// Entry $(i, r)$ of $W = [X_0, Z_1]$.
fn w_entry(input: &IvInput<'_>, i: usize, r: usize) -> f64 {
    let k0 = input.exogenous.ncols();
    if r < k0 {
        input.exogenous[(i, r)]
    } else {
        input.instruments[(i, r - k0)]
    }
}

/// $S = Z^\top \Omega Z$ for $Z = [X_0, Z_1, X_1, y]$, from blocks of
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

/// $(m + m^\top) / 2$, exactly symmetric.
fn symmetric(m: &Mat<f64>) -> Mat<f64> {
    Mat::from_fn(m.nrows(), m.ncols(), |a, b| m[(a, b)].midpoint(m[(b, a)]))
}

/// The solution of the normal equations $g c = \mathrm{rhs}$, or `None` when $g$ is
/// singular, as for a diagnostic whose regression is singular.
fn solve_gram(g: &Mat<f64>, rhs: &Mat<f64>) -> Option<Mat<f64>> {
    let (factor, _) = gram_factor(g.as_ref(), Model::Outcome).ok()?;
    factor.solve(rhs.as_ref()).ok()
}

/// The coefficients of the regressions the second pass forms residuals of.
struct Models<'a> {
    /// The first stage, $l \times k_1$.
    pi: &'a Mat<f64>,
    /// The second stage.
    beta: &'a [f64],
    /// $X_1$ on $X_0$, $k_0 \times k_1$.
    restricted: &'a Mat<f64>,
    /// `y` on `X`.
    on_x: Option<&'a Mat<f64>>,
    /// $y$ on $[X, \hat X_1]$.
    on_xv: Option<&'a Mat<f64>>,
    /// `u` on `W`.
    sargan: Option<&'a Mat<f64>>,
}

/// What [`second_pass`] sums.
struct Pass {
    residuals: Vec<f64>,
    /// $\sum_i w_i u_i^2$.
    uu: f64,
    meat: Mat<f64>,
    /// The residual sums of squares of the first stage, of $X_1$ on $X_0$
    /// alone, of $y$ on $X$ and on $[X, \hat X_1]$, and of $u$ on $W$.
    first: Vec<f64>,
    restricted: Vec<f64>,
    on_x: Option<f64>,
    on_xv: Option<f64>,
    sargan: Option<f64>,
}

/// One pass over the rows in blocks of [`ROW_BLOCK`], in parallel: the
/// residuals $u_i = y_i - x_i^\top \hat\beta$, the meat
/// $\sum_i (w_i u_i)^2 \hat x_i \hat x_i^\top$ when `meat` is set, and each
/// residual sum of squares as a compensated sum within a block, the blocks
/// added in order.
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

/// The data of [`WaldIv`].
#[derive(Debug, Clone, Copy)]
pub struct WaldInput<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// The endogenous exposure, binary or not.
    pub endogenous: &'a [f64],
    /// The binary instrument.
    pub instrument: &'a [bool],
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person.
    pub cluster: Option<&'a [u32]>,
}

/// What the Wald estimator does besides the data, as the specification
/// gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WaldOptions {
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
}

/// The result of [`WaldIv`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct WaldIvFit {
    effect: Option<Estimate>,
    outcome_difference: Estimate,
    exposure_difference: Estimate,
    influence: Influence,
    fieller: Option<ConfidenceSet>,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<WaldIv>,
}

impl WaldIvFit {
    /// The ratio of the two differences, the effect of the exposure in the
    /// persons whose exposure the instrument moves; `None` when the exposure
    /// difference is 0.
    #[must_use]
    pub fn effect(&self) -> Option<&Estimate> {
        self.effect.as_ref()
    }

    /// $\bar y_1 - \bar y_0$, the intention-to-treat effect of the instrument.
    #[must_use]
    pub const fn outcome_difference(&self) -> &Estimate {
        &self.outcome_difference
    }

    /// $\bar a_1 - \bar a_0$, the effect of the instrument on the exposure.
    #[must_use]
    pub const fn exposure_difference(&self) -> &Estimate {
        &self.exposure_difference
    }

    /// The influence functions of the outcome difference (column 0) and the
    /// exposure difference (column 1), per person on the per-unit scale, keyed
    /// by row, with the rule of the standard errors: `NoSmallSample` without
    /// clusters, `SmallSample` with them.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The Fieller set of the effect at the level of the options, from the
    /// covariance of the two differences; `None` where that covariance is
    /// undefined.
    #[must_use]
    pub fn fieller(&self) -> Option<&ConfidenceSet> {
        self.fieller.as_ref()
    }
}

/// The Wald estimator of the effect of an exposure with a binary instrument,
/// with the delta-method variance and the Fieller set.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons and a value
/// that is not finite; [`Error::Invalid`] when either value of the instrument
/// has no person of positive weight.
pub(crate) fn wald_iv(input: &WaldInput<'_>, opts: &WaldOptions) -> Result<WaldIvFit> {
    let n = input.instrument.len();
    if n == 0 {
        return Err(empty("instrument"));
    }
    check_len("outcome", input.outcome.len(), n)?;
    check_len("exposure", input.endogenous.len(), n)?;
    check_finite("outcome", input.outcome)?;
    check_finite("exposure", input.endogenous)?;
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
        mean(input.endogenous, true, s1),
        mean(input.endogenous, false, s0),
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
            &dfbeta(input.endogenous, a1, a0),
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
    Ok(WaldIvFit {
        effect,
        outcome_difference,
        exposure_difference,
        influence,
        fieller,
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}

/// The Fieller set of $\Delta_y / \Delta_a$ at `level` from the influence of the two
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
    let c = math::powi(epistat_stats::dist::normal::two_sided_z(level), 2);
    Ok(Some(ConfidenceSet::quadratic(
        da * da - c * vaa,
        -2.0 * (dy * da - c * vya),
        dy * dy - c * vyy,
    )))
}

/// What two-stage residual inclusion does besides the data, as the
/// specification gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TsriOptions {
    /// The family of the second stage, with its canonical link: binomial (the
    /// default), Poisson or Gaussian.
    pub family: Family,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
}

/// The result of [`Tsri`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct TsriFit {
    coefficients: Vec<f64>,
    covariance: Covariance,
    second_stage_covariance: Covariance,
    endogeneity: Test,
    influence: Influence,
    family: Family,
    names: Vec<String>,
    n: (usize, usize),
    level: Level,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<Tsri>,
}

impl TsriFit {
    /// The second-stage coefficients: the endogenous regressors, the exogenous
    /// ones, then the first-stage residual of each endogenous regressor, named
    /// `endogenous0`, ..., `exogenous0`, ..., `residual0`, ... in the table.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The covariance of the stacked estimating equations of both stages.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The model-based covariance of the second-stage fit, which treats the
    /// first-stage residuals as known and is too small; kept for comparison.
    #[must_use]
    pub const fn second_stage_covariance(&self) -> &Covariance {
        &self.second_stage_covariance
    }

    /// The Wald test, with [`TsriFit::covariance`], that the coefficients of the
    /// residuals are 0, a test of endogeneity; chi-square on $k_1$ degrees of
    /// freedom.
    #[must_use]
    pub const fn endogeneity(&self) -> &Test {
        &self.endogeneity
    }

    /// The influence functions of the coefficients, per person on the
    /// per-unit scale, keyed by row, with the rule of the covariance:
    /// `NoSmallSample` without clusters, `SmallSample` with them.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The family of the second stage.
    #[must_use]
    pub const fn family(&self) -> &Family {
        &self.family
    }
}

impl TsriFit {
    /// The names of the coefficients, in their order.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }
}

/// The table of the second-stage coefficients with the stacked covariance,
/// the only one reported ([`VarianceKind::Robust`]), on the scale of the
/// family's link: log odds ratios, log rate ratios or differences.
impl Tidy for TsriFit {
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

    fn level(&self) -> Level {
        self.level
    }
}

crate::fitted::fitted!(TsriFit, "Two-stage residual inclusion", |s| diagnostics &s.diagnostics, glance Glance::new(s.n.0, s.n.1));

/// Two-stage residual inclusion: a generalised linear model of the outcome on
/// the regressors and the first-stage residuals, with the covariance of the
/// stacked estimating equations of both stages.
///
/// # Errors
///
/// The errors of [`TwoSls`]'s input; [`Error::Invalid`] for a family other
/// than Gaussian, binomial and Poisson; [`Error::Singular`] for instruments of
/// deficient rank or a second stage whose information is singular;
/// [`Error::Aliased`], [`Error::SearchFailed`] and [`Error::Fit`] for a
/// second-stage fit that has an aliased column, does not converge or has an
/// outcome outside the family's support.
pub(crate) fn tsri(input: &IvInput<'_>, opts: &TsriOptions) -> Result<TsriFit> {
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
    let mu = &fit.fitted();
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
    Ok(TsriFit {
        level: opts.level,
        coefficients: theta,
        covariance,
        second_stage_covariance: fit.covariance().clone(),
        endogeneity,
        influence,
        family: opts.family,
        names,
        n: (n, c.n_used),
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}

/// The Wald chi-square of $b = 0$ for the coefficients from position `start`
/// on, with their block of `covariance`; `None` where the block is undefined
/// or too ill-conditioned to invert.
fn residual_test(b: &[f64], covariance: &Covariance, start: usize) -> Test {
    let k1 = b.len();
    let block: Option<Vec<f64>> = (0..k1 * k1)
        .map(|e| covariance.get(start + e / k1, start + e % k1))
        .collect();
    block
        .and_then(|block| Covariance::from_values(k1, &block).ok())
        .and_then(|block| epistat_inference::wald::test(b, &block).ok())
        .unwrap_or_else(|| Test::chi_square(None, k1 as f64, None))
}

/// The roles of an instrumental variable estimator, by the names its
/// specification gives.
pub(crate) struct IvRoles<'s> {
    pub outcome: Option<&'s str>,
    pub endogenous: &'s Terms,
    pub covariates: &'s Terms,
    pub instruments: &'s Terms,
    pub weights: Option<&'s Weights>,
    pub cluster: Option<&'s str>,
    pub cluster_order: CodeOrder,
    pub missing: Missing,
}

/// A table bound to the roles of an instrumental variable estimator.
pub(crate) struct BoundIv<'t> {
    outcome: Col<'t, f64>,
    endogenous: Design,
    covariates: Design,
    instruments: Design,
    weights: WeightRole<'t>,
    clusters: Option<Coded<'t>>,
}

impl IvRoles<'_> {
    /// The rows of `data` the fit reads.
    pub(crate) fn kept<'t>(&self, data: &Table<'t>, counts: Option<&[u32]>) -> Result<Kept<'t>> {
        let read = columns(
            &[self.outcome, self.cluster],
            self.weights,
            &[self.endogenous, self.covariates, self.instruments],
        );
        Kept::of(data, &read, self.missing, counts)
    }

    /// The roles read from `table`: the outcome, a number or a bool read as
    /// 0 and 1; the covariates with an intercept; the endogenous regressors
    /// and the instruments with each factor and bool coded against its
    /// reference level and no column of ones, since the covariates hold it.
    pub(crate) fn bind<'t>(
        &self,
        table: &Table<'t>,
        counts: Option<&[u32]>,
    ) -> Result<BoundIv<'t>> {
        let outcome = outcome_column(table, required("outcome", self.outcome)?)?;
        if self.endogenous.is_empty() {
            return Err(InputError::RoleNotSet { role: "endogenous" }.into());
        }
        if self.instruments.is_empty() {
            return Err(InputError::RoleNotSet {
                role: "instruments",
            }
            .into());
        }
        Ok(BoundIv {
            outcome,
            endogenous: design(table, self.endogenous, Intercept::Absorbed, Model::Outcome)?,
            covariates: design(table, self.covariates, Intercept::Included, Model::Outcome)?,
            instruments: design(
                table,
                self.instruments,
                Intercept::Absorbed,
                Model::FirstStage,
            )?,
            weights: WeightRole::read(table, self.weights, counts)?,
            clusters: crate::bind::clusters(table, self.cluster, self.cluster_order)?,
        })
    }
}

impl BoundIv<'_> {
    /// The engine view of the bound table.
    pub(crate) fn input(&self) -> Result<IvInput<'_>> {
        Ok(IvInput {
            outcome: self.outcome.values(),
            endogenous: self.endogenous.x(),
            exogenous: self.covariates.x(),
            instruments: self.instruments.x(),
            weight: self.weights.case_weights()?,
            cluster: self.clusters.as_ref().map(|c| c.codes().values()),
        })
    }

    /// The names of the regressors: the endogenous ones, then the
    /// covariates with the intercept.
    pub(crate) fn names(&self) -> impl Iterator<Item = String> + '_ {
        self.endogenous
            .names()
            .iter()
            .chain(self.covariates.names())
            .cloned()
    }

    /// The names of the endogenous regressors.
    pub(crate) fn endogenous_names(&self) -> &[String] {
        self.endogenous.names()
    }
}

/// The roles of an instrumental variable specification, which has the
/// fields `outcome`, `endogenous`, `covariates`, `instruments`, `weights`,
/// `cluster`, `cluster_order` and `missing`.
macro_rules! iv_roles {
    ($spec:expr) => {
        IvRoles {
            outcome: $spec.outcome.as_deref(),
            endogenous: &$spec.endogenous,
            covariates: &$spec.terms,
            instruments: &$spec.instruments,
            weights: $spec.weights.as_ref(),
            cluster: $spec.cluster.as_deref(),
            cluster_order: $spec.cluster_order,
            missing: $spec.missing,
        }
    };
}
use epistat_kernels::math;
pub(crate) use iv_roles;

epistat_core::spec! {
    /// Two-stage least squares, as `AER::ivreg(y ~ a + x | z + x)`: the
    /// outcome, case weights and clusters by name, and the terms of the
    /// endogenous regressors, the covariates and the excluded instruments.
    ///
    /// [`fit`](Self::fit) builds the covariates' design with an intercept
    /// and the endogenous regressors and instruments without one, and gives
    /// the coefficients with the model-based and robust covariances and the
    /// diagnostics of `summary(fit, diagnostics = TRUE)`, named by their
    /// terms.
    ///
    /// ```
    /// use epistat_causal::iv::TwoSls;
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let z: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
    /// let u: Vec<f64> = (0..n).map(|i| ((i * 13) % 5) as f64 - 2.0).collect();
    /// let a: Vec<f64> = (0..n).map(|i| 0.5 * z[i] + u[i] + ((i * 3) % 4) as f64).collect();
    /// let y: Vec<f64> = (0..n).map(|i| 2.0 * a[i] + 3.0 * u[i] + ((i * 5) % 3) as f64).collect();
    /// let data = Table::builder().col("y", &y).col("a", &a).col("z", &z).build()?;
    /// let fit = TwoSls::new()
    ///     .outcome("y")
    ///     .endogenous(Terms::new().numeric("a"))
    ///     .instruments(Terms::new().numeric("z"))
    ///     .fit(&data)?;
    /// assert!(fit.first_stage()[0].f().statistic().unwrap() > 10.0);
    /// assert!(fit.sargan().is_none());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct TwoSls {
        required {}
        optional {
            /// The endogenous regressors.
            endogenous / get_endogenous: Terms as into = Terms::new(), r "formula";
            /// The covariates, which are their own instruments; the
            /// intercept is added.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The excluded instruments, at least as many columns as the
            /// endogenous regressors.
            instruments / get_instruments: Terms as into = Terms::new(), r "formula";
            /// The small-sample factor of the robust covariance:
            /// [`SandwichType::Hc1`] by default, as `sandwich::vcovCL` and
            /// Stata's `vce(robust)` and `vce(cluster)`. HC3 is refused.
            sandwich / get_sandwich: SandwichType = SandwichType::Hc1, r "type";
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of the robust covariance.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl TwoSls {
    /// Fits the model to `data`, the roles read from the columns the
    /// specification names and the designs built from its terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role or terms not
    /// set, a column missing or of a kind its role cannot read and a null
    /// unless [`Missing::DropRows`] is set; [`Error::Linalg`] for a design
    /// that cannot be built; [`Error::Unsupported`] for frequency weights;
    /// and the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<TwoSlsFit, FitError<TwoSlsFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<TwoSlsFit, FitError<TwoSlsFit, Error>> {
        let roles = iv_roles!(self);
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let mut fit = self.fit_data(&bound.input()?)?;
        fit.names = bound.names().collect();
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// Two-stage least squares on the designs of `input`, the engine of
    /// [`fit`](Self::fit), with the coefficients named `endogenous0`, ...,
    /// `exogenous0`, .... The specification's roles and terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons, a value that is not finite and no endogenous
    /// regressor or instrument; [`Error::Invalid`] for fewer instruments than
    /// endogenous regressors and no more persons of positive weight than
    /// regressors; [`Error::Singular`] for instruments or projected
    /// regressors of deficient rank.
    pub fn fit_data(
        &self,
        input: &IvInput<'_>,
    ) -> core::result::Result<TwoSlsFit, FitError<TwoSlsFit, Error>> {
        let opts = IvOptions {
            level: self.level,
            sandwich: crate::choices::sandwich_form(self.sandwich)?,
        };
        let mut fit = two_sls(input, &opts)?;
        fit.spec = Some(self.clone());
        Ok(fit)
    }
}

impl Estimator for TwoSls {
    type Fit = TwoSlsFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<TwoSlsFit, FitError<TwoSlsFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<TwoSlsFit, FitError<TwoSlsFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl TwoSlsFit {
    /// The specification of the fit, `None` for a fit through the engine
    /// alone.
    #[must_use]
    pub fn spec(&self) -> Option<&TwoSls> {
        self.spec.as_ref()
    }

    /// The rows of the table the fit used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

epistat_core::spec! {
    /// The Wald estimator of the effect of an exposure with a binary
    /// instrument, as `ivreg(y ~ a | z)` with a binary `z`: the outcome, the
    /// exposure, the instrument, case weights and clusters by name. It
    /// gives the ratio of the instrument's effects on the outcome and on the
    /// exposure with the delta-method variance and the Fieller set.
    ///
    /// ```
    /// use epistat_causal::iv::WaldIv;
    /// use epistat_core::Table;
    ///
    /// let n = 200;
    /// let z: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    /// let a: Vec<f64> = (0..n).map(|i| f64::from(u8::from(z[i] || i % 5 == 0))).collect();
    /// let y: Vec<f64> = (0..n).map(|i| 2.0 * a[i] + ((i * 7) % 3) as f64).collect();
    /// let data = Table::builder().col("y", &y).col("a", &a).col("z", &z).build()?;
    /// let fit = WaldIv::new().outcome("y").endogenous("a").instrument("z").fit(&data)?;
    /// assert!(fit.effect().is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct WaldIv {
        required {}
        optional {
            /// The level of the intervals and of the Fieller set.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the endogenous exposure: a number, or a bool or
            /// 0 and 1.
            endogenous / get_endogenous: String as into, r "formula";
            /// The column of the binary instrument: a bool, or 0 and 1.
            instrument / get_instrument: String as into, r "formula";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl WaldIv {
    /// The estimate from `data`, the roles read from the columns the
    /// specification names.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Unsupported`] for frequency
    /// weights; and the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<WaldIvFit, FitError<WaldIvFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<WaldIvFit, FitError<WaldIvFit, Error>> {
        let outcome = required("outcome", self.outcome.as_deref())?;
        let endogenous = required("endogenous", self.endogenous.as_deref())?;
        let instrument = required("instrument", self.instrument.as_deref())?;
        let read = columns(
            &[
                Some(outcome),
                Some(endogenous),
                Some(instrument),
                self.cluster.as_deref(),
            ],
            self.weights.as_ref(),
            &[],
        );
        let kept = Kept::of(data, &read, self.missing, counts)?;
        let table = kept.table(data);
        let y = outcome_column(table, outcome)?;
        let a = outcome_column(table, endogenous)?;
        let z = binary(table, "instrument", instrument)?;
        let weights = WeightRole::read(table, self.weights.as_ref(), kept.counts(counts))?;
        let clusters = crate::bind::clusters(table, self.cluster.as_deref(), self.cluster_order)?;
        let input = WaldInput {
            outcome: y.values(),
            endogenous: a.values(),
            instrument: z.values(),
            weight: weights.case_weights()?,
            cluster: clusters.as_ref().map(|c| c.codes().values()),
        };
        let mut fit = self.fit_data(&input)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The estimate on the columns of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons and a value that is not finite;
    /// [`Error::Invalid`] when either value of the instrument has no person
    /// of positive weight.
    pub fn fit_data(
        &self,
        input: &WaldInput<'_>,
    ) -> core::result::Result<WaldIvFit, FitError<WaldIvFit, Error>> {
        let mut fit = wald_iv(input, &WaldOptions { level: self.level })?;
        fit.spec = Some(self.clone());
        Ok(fit)
    }
}

impl Estimator for WaldIv {
    type Fit = WaldIvFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<WaldIvFit, FitError<WaldIvFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<WaldIvFit, FitError<WaldIvFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl WaldIvFit {
    /// The specification of the fit, `None` for a fit through the engine
    /// alone.
    #[must_use]
    pub fn spec(&self) -> Option<&WaldIv> {
        self.spec.as_ref()
    }

    /// The rows of the table the fit used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }

    fn named(&self) -> [(&'static str, Option<&Estimate>); 3] {
        [
            ("effect", self.effect.as_ref()),
            ("outcome_difference", Some(&self.outcome_difference)),
            ("exposure_difference", Some(&self.exposure_difference)),
        ]
    }
}

impl Fitted for WaldIvFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.influence.n_units();
        Glance::new(n, n)
    }

    /// One row per estimate: `effect`, `outcome_difference` and
    /// `exposure_difference`.
    fn to_table(&self) -> Table<'static> {
        crate::fitted::estimates_table(&self.named())
    }
}

impl core::fmt::Display for WaldIvFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display_estimates(
            f,
            "Wald estimator with a binary instrument",
            &self.named(),
            &self.diagnostics,
        )?;
        match &self.fieller {
            Some(set) => write!(f, "Fieller set: {set:?}"),
            None => Ok(()),
        }
    }
}

epistat_core::spec! {
    /// Two-stage residual inclusion, as `glm(y ~ a + x +
    /// residuals(lm(a ~ z + x)), family)`: the roles and terms of
    /// [`TwoSls`] and the family of the second stage, with the covariance of
    /// the stacked estimating equations of both stages.
    ///
    /// ```
    /// use epistat_causal::iv::Tsri;
    /// use epistat_causal::Family;
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 300;
    /// let z: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64 / 10.0).collect();
    /// let a: Vec<f64> = (0..n).map(|i| z[i] + ((i * 3) % 4) as f64 / 4.0).collect();
    /// let y: Vec<bool> = (0..n).map(|i| (i * 13) % 10 < 3 + (a[i] * 2.0) as usize).collect();
    /// let data = Table::builder().col("y", &y).col("a", &a).col("z", &z).build()?;
    /// let fit = Tsri::new(Family::Binomial)
    ///     .outcome("y")
    ///     .endogenous(Terms::new().numeric("a"))
    ///     .instruments(Terms::new().numeric("z"))
    ///     .fit(&data)?;
    /// assert_eq!(fit.names()[0], "a");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Tsri {
        required {
            /// The family of the second stage, with its canonical link:
            /// binomial, Poisson or Gaussian. It sets the scale of the
            /// effect: a log odds ratio, a log rate ratio or a difference.
            family / get_family: Family, r "family";
        }
        optional {
            /// The endogenous regressors.
            endogenous / get_endogenous: Terms as into = Terms::new(), r "formula";
            /// The covariates, which are their own instruments; the
            /// intercept is added.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The excluded instruments.
            instruments / get_instruments: Terms as into = Terms::new(), r "formula";
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl Tsri {
    /// Fits both stages to `data`, the roles read from the columns the
    /// specification names and the designs built from its terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role or terms not
    /// set, a column missing or of a kind its role cannot read and a null
    /// unless [`Missing::DropRows`] is set; [`Error::Linalg`] for a design
    /// that cannot be built; [`Error::Unsupported`] for frequency weights;
    /// and the errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<TsriFit, FitError<TsriFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<TsriFit, FitError<TsriFit, Error>> {
        let roles = iv_roles!(self);
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let mut fit = self.fit_data(&bound.input()?)?;
        fit.names = bound
            .names()
            .chain(
                bound
                    .endogenous_names()
                    .iter()
                    .map(|name| format!("residual({name})")),
            )
            .collect();
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// Both stages on the designs of `input`, the engine of
    /// [`fit`](Self::fit), with the coefficients named `endogenous0`, ...,
    /// `exogenous0`, ..., `residual0`, .... The specification's roles and
    /// terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of [`TwoSls::fit_data`]'s input;
    /// [`Error::Invalid`] for a family other than Gaussian, binomial and
    /// Poisson; [`Error::Singular`] for instruments of deficient rank or a
    /// second stage whose information is singular; [`Error::Aliased`],
    /// [`Error::SearchFailed`] and [`Error::Fit`] for a second-stage fit that
    /// has an aliased column, does not converge or has an outcome outside the
    /// family's support.
    pub fn fit_data(
        &self,
        input: &IvInput<'_>,
    ) -> core::result::Result<TsriFit, FitError<TsriFit, Error>> {
        let opts = TsriOptions {
            family: self.family,
            level: self.level,
        };
        let mut fit = tsri(input, &opts)?;
        fit.spec = Some(self.clone());
        Ok(fit)
    }
}

impl Estimator for Tsri {
    type Fit = TsriFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<TsriFit, FitError<TsriFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<TsriFit, FitError<TsriFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl TsriFit {
    /// The specification of the fit, `None` for a fit through the engine
    /// alone.
    #[must_use]
    pub fn spec(&self) -> Option<&Tsri> {
        self.spec.as_ref()
    }

    /// The rows of the table the fit used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}
