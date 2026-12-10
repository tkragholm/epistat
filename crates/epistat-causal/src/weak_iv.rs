//! Inference on the coefficient of one endogenous regressor that keeps its
//! level however weak the instruments are: the Anderson-Rubin test and set,
//! the conditional likelihood ratio test of Moreira and its set, and the
//! [`ConfidenceSet`] they and the Fieller set of
//! [`WaldIv`](crate::iv::WaldIv) return.
//!
//! The Wald interval of two-stage least squares, $\hat\beta \mp z \thinspace \mathrm{se}$,
//! covers the coefficient far less often than its level says when the
//! instruments are weak, and the first-stage F says
//! only that they may be. The tests below invert a test whose size does not
//! depend on the strength of the instruments; the set of the values they do
//! not reject is then an interval, the union of two rays, the whole line,
//! or, for Anderson-Rubin with more instruments than regressors, empty. A set
//! that is not bounded is the data saying that the instruments do not
//! identify the effect at that level.
//!
//! # Model
//!
//! The outcome $y$ has the model $y = \beta a + X_0 \gamma + u$ with one
//! endogenous regressor $a$, the exogenous regressors $X_0$ ($k_0$ columns,
//! the intercept among them) and the excluded instruments $Z_1$ ($l$
//! columns), $W = [X_0, Z_1]$, as [`IvInput`] holds them with one endogenous
//! column. With $Y = [y, a]$, the case weights $\Omega$, $E_W$ the residuals of
//! the weighted least squares fit of $Y$ on $W$ and $E_0$ those of the fit on
//! $X_0$,
//!
//! $$
//! \begin{aligned}
//! \Psi &= (E_0 - E_W)^\top \Omega (E_0 - E_W) && \text{the part of } Y \text{ that } Z_1 \text{ explains given } X_0 \cr
//! R &= E_W^\top \Omega E_W && \text{the residual cross products} \cr
//! \mathrm{df} &= n - k_0 - l && n \text{ the persons of positive weight}
//! \end{aligned}
//! $$
//!
//! both $2 \times 2$, each entry summed directly from the residuals.
//!
//! # Anderson-Rubin
//!
//! Under $\beta = \beta_0$, $y - \beta_0 a = X_0 \gamma + u$ does not depend on
//! $Z_1$. With $b = (1, -\beta_0)^\top$, the test of Anderson and Rubin (1949)
//! is the F test of the instruments in the regression of $y - \beta_0 a$ on
//! $W$, F on $l$ and $\mathrm{df}$ degrees of freedom:
//!
//! $$
//! \mathrm{AR}(\beta_0) = \frac{b^\top \Psi b / l}{b^\top R b / \mathrm{df}},
//! $$
//!
//! as `ivmodel::AR.test` gives it. Its set, the $\beta$ with
//! $\mathrm{AR}(\beta) \le F_c$ for the upper $\alpha$ quantile $F_c$, is a
//! quadratic inequality,
//!
//! $$
//! b^\top (\Psi - c R) b \le 0, \qquad c = F_c l / \mathrm{df}, \qquad b = (1, -\beta)^\top.
//! $$
//!
//! With the robust variance ([`VarianceKind::Robust`]) the statistic is the
//! Wald test that the coefficients $\pi_y - \beta_0 \pi_a$ of $Z_1$ are 0, with
//! $\pi_y$ and $\pi_a$ those of the fits of $y$ and $a$ on $W$ (Chernozhukov and
//! Hansen 2008). The residuals of $y - \beta a$ are $u_y - \beta u_a$, so its
//! sandwich is quadratic in $\beta$:
//!
//! $$
//! \begin{aligned}
//! V(\beta) &= f H^{-1} (M_{yy} - 2 \beta M_{ya} + \beta^2 M_{aa}) H^{-1}, && \text{restricted to } Z_1 \cr
//! M_{jk} &= \textstyle\sum_i (w_i u_{ji} W_i) (w_i u_{ki} W_i)^\top && \text{or the sums over clusters} \cr
//! \mathrm{AR}_ r &= (\pi_y - \beta_0 \pi_a)^\top V(\beta_0)^{-1} (\pi_y - \beta_0 \pi_a) && \text{chi-square on } l
//! \end{aligned}
//! $$
//!
//! with $H = W^\top \Omega W$ and $f$ the small-sample factor of
//! [`SandwichType`] on $n$ rows, rank $k_0 + l$ and the clusters. With
//! one instrument its set, $(\pi_y - \beta \pi_a)^2 \le \chi_c V(\beta)$, is
//! again a quadratic inequality. With more, its boundary is a root of a
//! polynomial of degree $2 l$, and the set is not computed.
//!
//! # Conditional likelihood ratio
//!
//! The test of Moreira (2003), homoskedastic, with $\hat\Omega = R / \mathrm{df}$,
//! $b = (1, -\beta_0)^\top$ and $a = (\beta_0, 1)^\top$:
//!
//! $$
//! Q_T = \frac{a^\top \hat\Omega^{-1} \Psi \hat\Omega^{-1} a}{a^\top \hat\Omega^{-1} a},
//! \qquad
//! \mathrm{LR} = \lambda_{\max} - Q_T,
//! $$
//!
//! with $\lambda_{\max}$ the largest eigenvalue of $\hat\Omega^{-1} \Psi$,
//! which does not depend on $\beta_0$; this is
//! $\bigl(Q_S - Q_T + \sqrt{(Q_S + Q_T)^2 - 4 (Q_S Q_T - Q_{ST}^2)}\bigr) / 2$
//! of the paper. Under the null, given $Q_T = q$, $\mathrm{LR}$ has the
//! distribution of Andrews, Moreira and Stock (2007), whose survival function
//! for $l \ge 2$ is
//!
//! $$
//! \begin{aligned}
//! \Pr(\mathrm{LR} > m \mid q) &= 2 K \int_0^{\pi/2} S_l\Bigl(\frac{q + m}{1 + q \sin^2(x) / m}\Bigr) \cos^{l-2}(x) \thinspace dx \cr
//! K &= \frac{\Gamma(l / 2)}{\sqrt{\pi} \thinspace \Gamma((l - 1) / 2)}
//! \end{aligned}
//! $$
//!
//! with $S_l$ the chi-square survival function on $l$ degrees of freedom; the
//! integral is that of `ivmodel`'s `CLR` after $s = \sin(x)$, which removes the
//! singularity of $(1 - s^2)^{(l - 3) / 2}$ at $s = 1$, and of the survival
//! function rather than of one minus the distribution function, which keeps
//! small p-values. It is evaluated by adaptive Gauss-Kronrod quadrature (7 and
//! 15 points) to a relative error estimate of $10^{-13}$, or to the rounding of
//! the rules where that is larger. With one instrument $\mathrm{LR}$
//! is the Anderson-Rubin statistic and its p-value is the F one, as `ivmodel`
//! has it.
//!
//! The test accepts $\beta$ when $\lambda_{\max} - Q_T(\beta) \le c(Q_T(\beta))$,
//! the conditional critical value. Mikusheva (2010) shows that $q + c(q)$
//! rises with $q$, so the set is $\lbrace \beta : Q_T(\beta) \ge C \rbrace$,
//! with $C$ the root in $(0, \lambda_{\max})$ of
//! $\Pr(\mathrm{LR} > \lambda_{\max} - C \mid C) = \alpha$, found by the ITP
//! method to the machine epsilon times $\lambda_{\max}$; it is the whole line
//! when $\Pr(\mathrm{LR} > \lambda_{\max} \mid 0) \ge \alpha$.
//! $Q_T(\beta) \ge C$ is the quadratic inequality
//! $a^\top (\hat\Omega^{-1} \Psi \hat\Omega^{-1} - C \hat\Omega^{-1}) a \ge 0$.
//! `ivmodel` finds $C$ with `uniroot` at its default tolerance, `1.2e-4`, so
//! its set moves within that tolerance of $C$.
//!
//! # Edge cases
//!
//! More than one endogenous regressor is an error. A quadratic inequality
//! whose leading coefficient is 0 gives a ray. A statistic whose denominator
//! is 0, or which has no residual degrees of freedom, is `None`, with its
//! p-value and set. The robust set with more than one instrument is `None`.
//! Clusters enter the robust variance only; the conditional likelihood ratio
//! test, which is homoskedastic, refuses them.
//!
//! # References
//!
//! 1. Anderson TW, Rubin H. Estimation of the parameters of a single equation
//!    in a complete system of stochastic equations. Ann Math Stat.
//!    1949;20(1):46-63.
//! 2. Moreira MJ. A conditional likelihood ratio test for structural models.
//!    Econometrica. 2003;71(4):1027-48.
//! 3. Andrews DWK, Moreira MJ, Stock JH. Performance of conditional Wald tests
//!    in IV regression with weak instruments. J Econom. 2007;139(1):116-32.
//! 4. Mikusheva A. Robust confidence sets in the presence of weak
//!    instruments. J Econom. 2010;157(2):236-47.
//! 5. Chernozhukov V, Hansen C. The reduced form: a simple approach to
//!    inference with weak instruments. Econ Lett. 2008;100(1):68-71.
//! 6. Fieller EC. Some problems in interval estimation. J R Stat Soc Series B.
//!    1954;16(2):175-85.
//! 7. Kang H, Jiang Y, Zhao Q, Small DS. ivmodel: an R package for inference
//!    and sensitivity analysis of instrumental variables models with one
//!    endogenous variable. Obs Stud. 2021;7(2):1-24.

use epistat_core::{
    Acceptances, CodeOrder, Diagnostics, Estimator, FitError, Fitted, Glance, InputError, Level,
    Missing, NullDistribution, Table, Test, VarianceKind, Vcov, Weights,
};
use epistat_inference::Clusters;
use epistat_inference::sandwich::{SandwichType, meat_from};
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};
use epistat_optim::root::Itp;
use epistat_stats::dist::{chi_square, f};

use crate::error::{Error, Model, Result};
use crate::iv::{
    IvInput, IvRoles, check, hcat, iv_roles, least_squares, symmetric_inverse, used_clusters,
};
use crate::shared::compensated;
use epistat_kernels::math;

/// A set of values of a coefficient: the values a test does not reject.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConfidenceSet {
    /// `[lower, upper]`.
    Interval {
        /// The lower end.
        lower: f64,
        /// The upper end.
        upper: f64,
    },
    /// `[lower, infinity)`.
    Above(f64),
    /// `(-infinity, upper]`.
    Below(f64),
    /// $(-\infty, \text{lower}] \cup [\text{upper}, \infty)$, with $\text{lower} \lt \text{upper}$.
    TwoRays {
        /// The end of the lower ray.
        lower: f64,
        /// The start of the upper ray.
        upper: f64,
    },
    /// Every value.
    WholeLine,
    /// No value: the test rejects every coefficient, which for the
    /// Anderson-Rubin test with more instruments than regressors rejects the
    /// over-identifying restrictions.
    Empty,
}

impl ConfidenceSet {
    /// Whether the set holds `value`.
    #[must_use]
    pub fn contains(&self, value: f64) -> bool {
        match *self {
            Self::Interval { lower, upper } => lower <= value && value <= upper,
            Self::Above(lower) => value >= lower,
            Self::Below(upper) => value <= upper,
            Self::TwoRays { lower, upper } => value <= lower || value >= upper,
            Self::WholeLine => true,
            Self::Empty => false,
        }
    }

    /// Whether the set is bounded: an interval or empty.
    #[must_use]
    pub const fn is_bounded(&self) -> bool {
        matches!(self, Self::Interval { .. } | Self::Empty)
    }

    /// The set $\lbrace x : a x^2 + b x + c \le 0 \rbrace$.
    pub(crate) fn quadratic(a: f64, b: f64, c: f64) -> Self {
        if a == 0.0 {
            return if b > 0.0 {
                Self::Below(-c / b)
            } else if b < 0.0 {
                Self::Above(-c / b)
            } else if c <= 0.0 {
                Self::WholeLine
            } else {
                Self::Empty
            };
        }
        let disc = b * b - 4.0 * a * c;
        if disc < 0.0 || (disc == 0.0 && a < 0.0) {
            return if a > 0.0 {
                Self::Empty
            } else {
                Self::WholeLine
            };
        }
        // The root of larger magnitude from the formula without cancellation,
        // the other from the product of the roots, c / a.
        let q = -0.5 * (b + b.signum() * disc.sqrt());
        let (r1, r2) = if q == 0.0 { (0.0, 0.0) } else { (q / a, c / q) };
        let (lower, upper) = (r1.min(r2), r1.max(r2));
        if a > 0.0 {
            Self::Interval { lower, upper }
        } else {
            Self::TwoRays { lower, upper }
        }
    }
}

/// What the Anderson-Rubin test does besides the data, as the specification
/// gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct AndersonRubinOptions {
    /// The coefficient under the null hypothesis, by default 0.
    pub null: f64,
    /// The level of the set, by default 95%.
    pub level: Level,
    /// The homoskedastic F test ([`VarianceKind::ModelBased`], the default,
    /// `ivmodel`'s) or the Wald test with the sandwich, clustered when the
    /// input has clusters ([`VarianceKind::Robust`]).
    pub variance: VarianceKind,
    /// The small-sample factor of the sandwich, by default none (`HC0`).
    pub sandwich: SandwichType,
}

/// The result of [`AndersonRubin`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct AndersonRubinFit {
    test: Test,
    set: Option<ConfidenceSet>,
    level: Level,
    variance: VarianceKind,
    n: (usize, usize),
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<AndersonRubin>,
}

impl AndersonRubinFit {
    /// The test of the null value: F on $l$ and $n - k_0 - l$ degrees of
    /// freedom, or chi-square on $l$ with the robust variance.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The values the test does not reject at [`AndersonRubin::level`];
    /// `None` where the statistic is undefined and with the robust variance
    /// and more than one instrument.
    #[must_use]
    pub fn set(&self) -> Option<&ConfidenceSet> {
        self.set.as_ref()
    }

    /// The variance of the test.
    #[must_use]
    pub const fn variance(&self) -> &VarianceKind {
        &self.variance
    }
}

/// What the conditional likelihood ratio test does besides the data, as the
/// specification gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ClrOptions {
    /// The coefficient under the null hypothesis, by default 0.
    pub null: f64,
    /// The level of the set, by default 95%.
    pub level: Level,
}

/// The result of [`Clr`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ClrFit {
    test: Test,
    qt: Option<f64>,
    set: Option<ConfidenceSet>,
    level: Level,
    n: (usize, usize),
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<Clr>,
}

impl ClrFit {
    /// The test of the null value: the likelihood ratio statistic, with the
    /// p-value of its distribution given [`ClrFit::qt`]
    /// ([`NullDistribution::Exact`]); with one instrument the F test on 1 and
    /// $n - k_0 - 1$ degrees of freedom.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The statistic $Q_T$ at the null value that the test conditions on, a
    /// measure of the strength of the instruments.
    #[must_use]
    pub const fn qt(&self) -> Option<f64> {
        self.qt
    }

    /// The values the test does not reject at [`Clr::level`]; `None` without
    /// residual degrees of freedom.
    #[must_use]
    pub fn set(&self) -> Option<&ConfidenceSet> {
        self.set.as_ref()
    }
}

/// The cross products of the module documentation, `[yy, ya, aa]`.
struct ReducedForm {
    psi: [f64; 3],
    resid: [f64; 3],
    /// $n - k_0 - l$.
    df: usize,
    l: usize,
    k0: usize,
    n_used: usize,
    omega: Vec<f64>,
    /// $[X_0, Z_1]$.
    w: Mat<f64>,
    /// The fit of $[y, a]$ on $W$.
    fit: crate::iv::LeastSquares,
}

fn reduced_form(input: &IvInput<'_>) -> Result<ReducedForm> {
    let c = check(input)?;
    if input.endogenous.ncols() != 1 {
        return Err(Error::invalid(
            "endogenous",
            "the weak-instrument tests take one endogenous regressor",
        ));
    }
    let n = input.outcome.len();
    let (k0, l) = (input.exogenous.ncols(), input.instruments.ncols());
    let y = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            input.outcome[i]
        } else {
            input.endogenous[(i, 0)]
        }
    });
    let w = hcat(input.exogenous, input.instruments);
    let fit = least_squares(w.as_ref(), &c.omega, y.as_ref(), Model::FirstStage)?;
    let e0 = if k0 == 0 {
        y.clone()
    } else {
        least_squares(input.exogenous, &c.omega, y.as_ref(), Model::FirstStage)?.residuals
    };
    let ew = &fit.residuals;
    let omega = c.omega;
    let cross = |f: &dyn Fn(usize, usize) -> f64| {
        let entry = |j: usize, k: usize| compensated((0..n).map(|i| omega[i] * f(i, j) * f(i, k)));
        [entry(0, 0), entry(0, 1), entry(1, 1)]
    };
    let psi = cross(&|i, j| e0[(i, j)] - ew[(i, j)]);
    let resid = cross(&|i, j| ew[(i, j)]);
    Ok(ReducedForm {
        psi,
        resid,
        df: c.n_used.saturating_sub(k0 + l),
        l,
        k0,
        n_used: c.n_used,
        omega,
        w,
        fit,
    })
}

/// $b^\top S b$ for the symmetric $S = \begin{bmatrix} s_0 & s_1 \cr s_1 & s_2 \end{bmatrix}$
/// and $b = (b_0, b_1)$.
fn form(s: [f64; 3], b: [f64; 2]) -> f64 {
    b[0] * b[0] * s[0] + 2.0 * b[0] * b[1] * s[1] + b[1] * b[1] * s[2]
}

/// The Anderson-Rubin test of a null value of the coefficient of one
/// endogenous regressor and its set, as the module documentation describes.
///
/// # Errors
///
/// The errors of [`TwoSls::fit_data`](crate::iv::TwoSls::fit_data)'s input; [`Error::Invalid`]
/// for more than one endogenous regressor or a variance other than the
/// model-based and the robust; [`Error::Singular`] for covariates or
/// instruments of deficient rank.
pub(crate) fn anderson_rubin(
    input: &IvInput<'_>,
    opts: &AndersonRubinOptions,
) -> Result<AndersonRubinFit> {
    let r = reduced_form(input)?;
    let (l, df) = (r.l as f64, r.df as f64);
    let alpha = opts.level.alpha_value();
    let (test, set) = match opts.variance {
        VarianceKind::ModelBased => {
            let b = [1.0, -opts.null];
            let (num, den) = (form(r.psi, b), form(r.resid, b));
            let statistic = (r.df > 0 && den > 0.0).then(|| (num / l) / (den / df));
            let p_value = statistic.map(|s| f::sf(s, l, df));
            let test = Test::new(statistic, Some(l), p_value, NullDistribution::F { df2: df });
            let set = (r.df > 0).then(|| {
                let c = f::isf(alpha, l, df) * l / df;
                let q = [
                    r.psi[0] - c * r.resid[0],
                    r.psi[1] - c * r.resid[1],
                    r.psi[2] - c * r.resid[2],
                ];
                ConfidenceSet::quadratic(q[2], -2.0 * q[1], q[0])
            });
            (test, set)
        }
        VarianceKind::Robust => robust(input, &r, opts)?,
        _ => {
            return Err(Error::invalid(
                "variance",
                "the Anderson-Rubin test has the model-based and robust variances",
            ));
        }
    };
    Ok(AndersonRubinFit {
        test,
        set,
        level: opts.level,
        variance: opts.variance,
        n: (input.outcome.len(), r.n_used),
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}

/// The robust Anderson-Rubin test and, with one instrument, its set.
fn robust(
    input: &IvInput<'_>,
    r: &ReducedForm,
    opts: &AndersonRubinOptions,
) -> Result<(Test, Option<ConfidenceSet>)> {
    let (n, p, l) = (r.omega.len(), r.w.ncols(), r.l);
    let model = Model::FirstStage;
    // The scores of the fits of y and a on W, side by side.
    let scores = Mat::from_fn(n, 2 * p, |i, j| {
        let (k, c) = (j / p, j % p);
        r.omega[i] * r.fit.residuals[(i, k)] * r.w[(i, c)]
    });
    let clusters = input.cluster.map(Clusters::from_codes);
    let meat = meat_from(scores.as_ref(), None, clusters.as_ref())?;
    let bread = symmetric_inverse(&r.fit.factor, p, model)?;
    let groups = input.cluster.map(|c| used_clusters(c, &r.omega));
    let factor = opts.sandwich.factor(r.n_used, p, groups);
    // The Z_1 block of H^-1 M_jk H^-1 for jk = yy, ya, aa.
    let block = |j: usize, k: usize| -> Mat<f64> {
        let m = Mat::from_fn(p, p, |a, b| meat[(j * p + a, k * p + b)]);
        let left = product(bread.as_ref(), m.as_ref());
        let full = product(left.as_ref(), bread.as_ref());
        Mat::from_fn(l, l, |a, b| full[(r.k0 + a, r.k0 + b)])
    };
    let (vyy, vya, vaa) = (block(0, 0), block(0, 1), block(1, 1));
    let pi = |k: usize| -> Vec<f64> { (0..l).map(|a| r.fit.coefficients[(r.k0 + a, k)]).collect() };
    let (py, pa) = (pi(0), pi(1));
    let b0 = opts.null;
    let lf = l as f64;
    let test = factor.map_or_else(
        || Test::chi_square(None, lf, None),
        |f| {
            let g: Vec<f64> = (0..l).map(|a| py[a] - b0 * pa[a]).collect();
            let v = Mat::from_fn(l, l, |a, b| {
                let ya = vya[(a, b)].midpoint(vya[(b, a)]);
                f * (vyy[(a, b)] - 2.0 * b0 * ya + b0 * b0 * vaa[(a, b)])
            });
            epistat_inference::wald::test(&g, v.as_ref())
                .unwrap_or_else(|_| Test::chi_square(None, lf, None))
        },
    );
    let set = match (l, factor) {
        (1, Some(f)) => {
            let c = chi_square::isf(opts.level.alpha_value(), 1.0) * f;
            Some(ConfidenceSet::quadratic(
                pa[0] * pa[0] - c * vaa[(0, 0)],
                -2.0 * (py[0] * pa[0] - c * vya[(0, 0)]),
                py[0] * py[0] - c * vyy[(0, 0)],
            ))
        }
        _ => None,
    };
    Ok((test, set))
}

/// `A B`, each entry a sum over the inner index in increasing order.
fn product(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    Mat::from_fn(a.nrows(), b.ncols(), |i, j| {
        (0..a.ncols()).map(|t| a[(i, t)] * b[(t, j)]).sum()
    })
}

/// The conditional likelihood ratio test of Moreira (2003) of a null value of
/// the coefficient of one endogenous regressor and its set, homoskedastic,
/// as the module documentation describes.
///
/// # Errors
///
/// The errors of [`TwoSls::fit_data`](crate::iv::TwoSls::fit_data)'s input; [`Error::Invalid`]
/// for more than one endogenous regressor or clusters; [`Error::Singular`]
/// for covariates or instruments of deficient rank or a residual cross
/// product matrix that is singular.
pub(crate) fn conditional_lr(input: &IvInput<'_>, opts: &ClrOptions) -> Result<ClrFit> {
    if input.cluster.is_some() {
        return Err(Error::invalid(
            "cluster",
            "the conditional likelihood ratio test is homoskedastic; use the robust Anderson-Rubin test with clusters",
        ));
    }
    let r = reduced_form(input)?;
    let n = (input.outcome.len(), r.n_used);
    let undefined = || ClrFit {
        test: Test::new(None, None, None, NullDistribution::Exact),
        qt: None,
        set: None,
        level: opts.level,
        n,
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    };
    if r.df == 0 {
        return Ok(undefined());
    }
    let df = r.df as f64;
    let omega = r.resid.map(|v| v / df);
    let det = omega[0] * omega[2] - omega[1] * omega[1];
    if !det.is_finite() || det <= 0.0 {
        return Err(Error::Singular {
            model: Model::FirstStage,
        });
    }
    let inv = [omega[2] / det, -omega[1] / det, omega[0] / det];
    // Omega^-1 Psi Omega^-1, symmetric.
    let mul = |a: [f64; 3], b: [f64; 3]| {
        // The full products of the symmetric 2 x 2 matrices a and b.
        [
            [a[0] * b[0] + a[1] * b[1], a[0] * b[1] + a[1] * b[2]],
            [a[1] * b[0] + a[2] * b[1], a[1] * b[1] + a[2] * b[2]],
        ]
    };
    let ip = mul(inv, r.psi);
    let ipi = [
        ip[0][0] * inv[0] + ip[0][1] * inv[1],
        ip[0][0] * inv[1] + ip[0][1] * inv[2],
        ip[1][0] * inv[1] + ip[1][1] * inv[2],
    ];
    let trace = ip[0][0] + ip[1][1];
    let det_ip = (r.psi[0] * r.psi[2] - r.psi[1] * r.psi[1]) / det;
    let lambda = trace.midpoint((trace * trace - 4.0 * det_ip).max(0.0).sqrt());
    let a = [opts.null, 1.0];
    let qt = form(ipi, a) / form(inv, a);
    let lr = (lambda - qt).max(0.0);
    let p_value = conditional_p(lr, qt, r.l, df);
    let test = if r.l == 1 {
        Test::new(
            Some(lr),
            Some(1.0),
            Some(p_value),
            NullDistribution::F { df2: df },
        )
    } else {
        Test::new(Some(lr), None, Some(p_value), NullDistribution::Exact)
    };
    let alpha = opts.level.alpha_value();
    let at = |c: f64| conditional_p(lambda - c, c, r.l, df) - alpha;
    let cut = if at(0.0) >= 0.0 {
        0.0
    } else {
        Itp::new()
            .tolerance(f64::EPSILON * lambda)
            .solve(at, 0.0, lambda)
            // The ends differ in sign: at lambda the p-value is 1 and alpha < 1.
            .map_err(|_| Error::SearchFailed {
                model: Model::FirstStage,
                iterations: None,
            })?
            .x
    };
    // QT(beta) >= C: -(a' (Omega^-1 Psi Omega^-1 - C Omega^-1) a) <= 0 for a
    // = (beta, 1).
    let q = [
        ipi[0] - cut * inv[0],
        ipi[1] - cut * inv[1],
        ipi[2] - cut * inv[2],
    ];
    let set = ConfidenceSet::quadratic(-q[0], -2.0 * q[1], -q[2]);
    Ok(ClrFit {
        test,
        qt: Some(qt),
        set: Some(set),
        level: opts.level,
        n,
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}

/// $\Pr(\mathrm{LR} > m \mid Q_T = \mathtt{qt})$ with $l$ instruments and `df` residual degrees of
/// freedom, as the module documentation gives it.
pub(crate) fn conditional_p(m: f64, qt: f64, l: usize, df: f64) -> f64 {
    if m <= 0.0 {
        return 1.0;
    }
    if l == 1 {
        return f::sf(m, 1.0, df);
    }
    let lf = l as f64;
    let ln_k = epistat_stats::dist::gamma::ln_gamma(lf / 2.0)
        - epistat_stats::dist::gamma::ln_gamma((lf - 1.0) / 2.0)
        - 0.5 * math::ln(std::f64::consts::PI);
    let power = i32::try_from(l - 2).unwrap_or(i32::MAX);
    let integrand = |x: f64| {
        let s = math::sin(x);
        chi_square::sf((qt + m) / (1.0 + qt * s * s / m), lf) * math::powi(math::cos(x), power)
    };
    let value = gauss_kronrod(integrand, 0.0, std::f64::consts::FRAC_PI_2, 1e-13);
    (2.0 * math::exp(ln_k) * value).min(1.0)
}

/// The nodes of the 15-point Kronrod rule on `[-1, 1]` from the largest, the
/// odd ones those of the 7-point Gauss rule, and 0 last (Piessens et al. 1983,
/// QUADPACK's `qk15`).
const KRONROD_NODES: [f64; 8] = [
    0.991_455_371_120_812_6,
    0.949_107_912_342_758_5,
    0.864_864_423_359_769_1,
    0.741_531_185_599_394_4,
    0.586_087_235_467_691_1,
    0.405_845_151_377_397_2,
    0.207_784_955_007_898_5,
    0.0,
];

/// The weights of the 15-point Kronrod rule at [`KRONROD_NODES`].
const KRONROD_WEIGHTS: [f64; 8] = [
    0.022_935_322_010_529_225,
    0.063_092_092_629_978_55,
    0.104_790_010_322_250_18,
    0.140_653_259_715_525_92,
    0.169_004_726_639_267_9,
    0.190_350_578_064_785_4,
    0.204_432_940_075_298_9,
    0.209_482_141_084_727_83,
];

/// The weights of the 7-point Gauss rule at the nodes 1, 3, 5 and 7 of
/// [`KRONROD_NODES`].
const GAUSS_WEIGHTS: [f64; 4] = [
    0.129_484_966_168_869_7,
    0.279_705_391_489_276_7,
    0.381_830_050_505_118_9,
    0.417_959_183_673_469_4,
];

/// The 15-point Kronrod estimate of the integral of `g` over `[a, b]` and
/// its difference from the 7-point Gauss estimate.
fn kronrod(g: &impl Fn(f64) -> f64, a: f64, b: f64) -> (f64, f64) {
    let (centre, half) = (a.midpoint(b), 0.5 * (b - a));
    let mid = g(centre);
    let mut k = KRONROD_WEIGHTS[7] * mid;
    let mut gauss = GAUSS_WEIGHTS[3] * mid;
    for j in 0..7 {
        let x = half * KRONROD_NODES[j];
        let pair = g(centre - x) + g(centre + x);
        k += KRONROD_WEIGHTS[j] * pair;
        if j % 2 == 1 {
            gauss += GAUSS_WEIGHTS[j / 2] * pair;
        }
    }
    (k * half, (k - gauss) * half)
}

/// The integral of `g` over `[a, b]` by adaptive Gauss-Kronrod quadrature.
///
/// An interval is kept when its Kronrod and Gauss estimates differ by no more
/// than its share of `relative` times the whole estimate, or by no more than
/// 50 machine epsilons of its own estimate, the rounding of the rules, or at a
/// depth of 30, or after 4,000 intervals; otherwise it is halved, depth first. The Kronrod estimates of
/// the intervals kept are added from left to right.
fn gauss_kronrod(g: impl Fn(f64) -> f64, a: f64, b: f64, relative: f64) -> f64 {
    let (whole, _) = kronrod(&g, a, b);
    let target = relative * whole.abs();
    let width = b - a;
    let mut total = 0.0;
    // The intervals still to do, the leftmost on top.
    let mut stack = vec![(a, b, 0_u32)];
    let mut intervals = 0_usize;
    while let Some((lo, hi, depth)) = stack.pop() {
        let (value, error) = kronrod(&g, lo, hi);
        let error = error.abs();
        intervals += 1;
        if error <= target * (hi - lo) / width
            || error <= 50.0 * f64::EPSILON * value.abs()
            || depth >= 30
            || intervals >= 4000
        {
            total += value;
        } else {
            let mid = lo.midpoint(hi);
            stack.push((mid, hi, depth + 1));
            stack.push((lo, mid, depth + 1));
        }
    }
    total
}

/// The test and its set as one long, owned table of one row: `statistic`,
/// `df`, `p_value`, and `lower` and `upper` of the set, null where it is not
/// an interval.
fn test_table(test: &Test, set: Option<&ConfidenceSet>) -> Table<'static> {
    let (lower, upper) = match set {
        Some(ConfidenceSet::Interval { lower, upper }) => (Some(*lower), Some(*upper)),
        _ => (None, None),
    };
    let one = |v: Option<f64>| epistat_core::Col::from_options(&[v]);
    Table::builder()
        .col("statistic", one(test.statistic()))
        .col("df", one(test.df()))
        .col("p_value", one(test.p_value()))
        .col("lower", one(lower))
        .col("upper", one(upper))
        .build()
        .expect("five columns of one row with distinct names")
}

/// The printed form of a test and its set.
fn display_test(
    f: &mut core::fmt::Formatter<'_>,
    title: &str,
    test: &Test,
    set: Option<&ConfidenceSet>,
    level: Level,
    diagnostics: &Diagnostics,
) -> core::fmt::Result {
    writeln!(f, "{title}")?;
    writeln!(f, "{test}")?;
    match set {
        Some(set) => writeln!(f, "{level} set: {set:?}")?,
        None => writeln!(f, "{level} set: undefined")?,
    }
    let lines = diagnostics.to_string();
    if !lines.is_empty() {
        write!(f, "{lines}")?;
    }
    Ok(())
}

epistat_core::spec! {
    /// The Anderson-Rubin test of a null value of the coefficient of one
    /// endogenous regressor, and its set, as `ivmodel::AR.test`: the roles
    /// and terms of [`TwoSls`](crate::iv::TwoSls), with one endogenous
    /// regressor.
    ///
    /// ```
    /// use epistat_causal::weak_iv::{AndersonRubin, ConfidenceSet};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let z: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
    /// let u: Vec<f64> = (0..n).map(|i| ((i * 13) % 5) as f64 - 2.0).collect();
    /// let a: Vec<f64> = (0..n).map(|i| 0.5 * z[i] + u[i] + ((i * 3) % 4) as f64).collect();
    /// let y: Vec<f64> = (0..n).map(|i| 2.0 * a[i] + 3.0 * u[i] + ((i * 5) % 3) as f64).collect();
    /// let data = Table::builder().col("y", &y).col("a", &a).col("z", &z).build()?;
    /// let ar = AndersonRubin::new()
    ///     .outcome("y")
    ///     .endogenous(Terms::new().numeric("a"))
    ///     .instruments(Terms::new().numeric("z"))
    ///     .fit(&data)?;
    /// assert!(ar.test().p_value().unwrap() < 0.05);
    /// assert!(matches!(ar.set(), Some(ConfidenceSet::Interval { .. })));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct AndersonRubin {
        required {}
        optional {
            /// The endogenous regressor, one column.
            endogenous / get_endogenous: Terms as into = Terms::new(), r "D";
            /// The covariates; the intercept is added.
            terms / get_terms: Terms as into = Terms::new(), r "X";
            /// The excluded instruments.
            instruments / get_instruments: Terms as into = Terms::new(), r "Z";
            /// The coefficient under the null hypothesis.
            null / get_null: f64 = 0.0, r "beta0";
            /// The level of the set.
            level / get_level: Level = Level::P95, r "alpha";
            /// The small-sample factor of the sandwich, none (`HC0`) by
            /// default. HC3 is refused.
            sandwich / get_sandwich: SandwichType = SandwichType::Unadjusted, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The homoskedastic F test ([`Vcov::ModelBased`], `ivmodel`'s
            /// and the default without clusters), or the Wald test with the
            /// sandwich: [`Vcov::Robust`] with each person its own cluster
            /// and [`Vcov::Cluster`] over the cluster role, the default with
            /// one.
            vcov / get_vcov: Vcov, r "heteroSE";
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "Y";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r _;
            /// The column of the clusters of the robust test.
            cluster / get_cluster: String as into, r "clusterID";
        }
    }
}

impl AndersonRubin {
    /// The test on `data`, the roles read from the columns the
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
    ) -> core::result::Result<AndersonRubinFit, FitError<AndersonRubinFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<AndersonRubinFit, FitError<AndersonRubinFit, Error>> {
        let roles = iv_roles!(self);
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let mut fit = self.fit_data(&bound.input()?)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The test on the designs of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles and terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`TwoSls::fit_data`](crate::iv::TwoSls::fit_data)'s input;
    /// [`Error::Invalid`] for more than one endogenous regressor or a
    /// variance other than the model-based and the robust;
    /// [`Error::Singular`] for covariates or instruments of deficient rank.
    pub fn fit_data(
        &self,
        input: &IvInput<'_>,
    ) -> core::result::Result<AndersonRubinFit, FitError<AndersonRubinFit, Error>> {
        let vcov = self.vcov.unwrap_or(if input.cluster.is_some() {
            Vcov::Cluster
        } else {
            Vcov::ModelBased
        });
        let mut input = *input;
        match vcov {
            Vcov::Cluster if input.cluster.is_none() => {
                return Err(FitError::Failed(
                    InputError::RoleNotSet { role: "cluster" }.into(),
                ));
            }
            Vcov::Robust => input.cluster = None,
            _ => {}
        }
        let input = &input;
        let opts = AndersonRubinOptions {
            null: self.null,
            level: self.level,
            variance: vcov.variance_kind(),
            sandwich: crate::choices::sandwich_form(self.sandwich)?,
        };
        let mut fit = anderson_rubin(input, &opts)?;
        fit.spec = Some(self.clone());
        Ok(fit)
    }
}

impl Estimator for AndersonRubin {
    type Fit = AndersonRubinFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<AndersonRubinFit, FitError<AndersonRubinFit, Error>> {
        Self::fit(self, data)
    }

    /// The test with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<AndersonRubinFit, FitError<AndersonRubinFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl AndersonRubinFit {
    /// The specification of the test, `None` for a test through the engine
    /// alone.
    #[must_use]
    pub fn spec(&self) -> Option<&AndersonRubin> {
        self.spec.as_ref()
    }

    /// The rows of the table the test used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

impl Fitted for AndersonRubinFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n.0, self.n.1)
    }

    /// One row: the test and the set's limits.
    fn to_table(&self) -> Table<'static> {
        test_table(&self.test, self.set.as_ref())
    }
}

impl core::fmt::Display for AndersonRubinFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        display_test(
            f,
            "Anderson-Rubin test",
            &self.test,
            self.set.as_ref(),
            self.level,
            &self.diagnostics,
        )
    }
}

epistat_core::spec! {
    /// The conditional likelihood ratio test of Moreira (2003) of a null
    /// value of the coefficient of one endogenous regressor, and its set,
    /// homoskedastic, as `ivmodel::CLR`: the roles and terms of
    /// [`TwoSls`](crate::iv::TwoSls), with one endogenous regressor and no
    /// clusters.
    ///
    /// ```
    /// use epistat_causal::weak_iv::Clr;
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let z: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
    /// let u: Vec<f64> = (0..n).map(|i| ((i * 13) % 5) as f64 - 2.0).collect();
    /// let a: Vec<f64> = (0..n).map(|i| 0.5 * z[i] + u[i] + ((i * 3) % 4) as f64).collect();
    /// let y: Vec<f64> = (0..n).map(|i| 2.0 * a[i] + 3.0 * u[i] + ((i * 5) % 3) as f64).collect();
    /// let data = Table::builder().col("y", &y).col("a", &a).col("z", &z).build()?;
    /// let clr = Clr::new()
    ///     .outcome("y")
    ///     .endogenous(Terms::new().numeric("a"))
    ///     .instruments(Terms::new().numeric("z"))
    ///     .fit(&data)?;
    /// assert!(clr.test().p_value().unwrap() < 0.05);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Clr {
        required {}
        optional {
            /// The endogenous regressor, one column.
            endogenous / get_endogenous: Terms as into = Terms::new(), r "D";
            /// The covariates; the intercept is added.
            terms / get_terms: Terms as into = Terms::new(), r "X";
            /// The excluded instruments.
            instruments / get_instruments: Terms as into = Terms::new(), r "Z";
            /// The coefficient under the null hypothesis.
            null / get_null: f64 = 0.0, r "beta0";
            /// The level of the set.
            level / get_level: Level = Level::P95, r "alpha";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "Y";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r _;
            /// The column of clusters, which the test refuses.
            cluster / get_cluster: String as into, r _;
        }
    }
}

impl Clr {
    /// The test on `data`, the roles read from the columns the
    /// specification names and the designs built from its terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role or terms not
    /// set, a column missing or of a kind its role cannot read and a null
    /// unless [`Missing::DropRows`] is set; [`Error::Linalg`] for a design
    /// that cannot be built; [`Error::Unsupported`] for frequency weights;
    /// and the errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<ClrFit, FitError<ClrFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<ClrFit, FitError<ClrFit, Error>> {
        let roles = iv_roles!(self);
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let mut fit = self.fit_data(&bound.input()?)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The test on the designs of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles and terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`TwoSls::fit_data`](crate::iv::TwoSls::fit_data)'s input;
    /// [`Error::Invalid`] for more than one endogenous regressor or
    /// clusters; [`Error::Singular`] for covariates or instruments of
    /// deficient rank or a residual cross product matrix that is singular.
    pub fn fit_data(
        &self,
        input: &IvInput<'_>,
    ) -> core::result::Result<ClrFit, FitError<ClrFit, Error>> {
        let opts = ClrOptions {
            null: self.null,
            level: self.level,
        };
        let mut fit = conditional_lr(input, &opts)?;
        fit.spec = Some(self.clone());
        Ok(fit)
    }
}

impl Estimator for Clr {
    type Fit = ClrFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<ClrFit, FitError<ClrFit, Error>> {
        Self::fit(self, data)
    }

    /// The test with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<ClrFit, FitError<ClrFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl ClrFit {
    /// The specification of the test, `None` for a test through the engine
    /// alone.
    #[must_use]
    pub fn spec(&self) -> Option<&Clr> {
        self.spec.as_ref()
    }

    /// The rows of the table the test used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

impl Fitted for ClrFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n.0, self.n.1)
    }

    /// One row: the test and the set's limits.
    fn to_table(&self) -> Table<'static> {
        test_table(&self.test, self.set.as_ref())
    }
}

impl core::fmt::Display for ClrFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        display_test(
            f,
            "Conditional likelihood ratio test",
            &self.test,
            self.set.as_ref(),
            self.level,
            &self.diagnostics,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_kernels::math;

    #[test]
    fn quadrature_reaches_the_machine_precision_on_smooth_integrands() {
        let one = gauss_kronrod(math::cos, 0.0, std::f64::consts::FRAC_PI_2, 1e-13);
        assert!((one - 1.0).abs() < 4.0 * f64::EPSILON, "{one}");
        // A sharp peak near 0: int_0^1 100 / (1 + (100 x)^2) dx = atan(100).
        let peak = gauss_kronrod(|x| 100.0 / (1.0 + 1e4 * x * x), 0.0, 1.0, 1e-13);
        assert!((peak - math::atan(100.0_f64)).abs() < 1e-12, "{peak}");
    }

    #[test]
    fn the_conditional_distribution_integrates_to_one_at_zero() {
        // At m -> 0 the p-value is 1, and with qt = 0 it is the chi-square
        // survival function of m.
        for l in 2..7 {
            let p = conditional_p(3.0, 0.0, l, 100.0);
            let want = chi_square::sf(3.0, l as f64);
            assert!((p - want).abs() < 1e-13 * want, "{l}: {p} {want}");
        }
        assert_eq!(conditional_p(0.0, 5.0, 3, 100.0), 1.0);
    }

    #[test]
    fn quadratic_sets_have_every_shape() {
        use ConfidenceSet as S;
        assert_eq!(
            S::quadratic(1.0, 0.0, -1.0),
            S::Interval {
                lower: -1.0,
                upper: 1.0
            }
        );
        assert_eq!(
            S::quadratic(-1.0, 0.0, 1.0),
            S::TwoRays {
                lower: -1.0,
                upper: 1.0
            }
        );
        assert_eq!(S::quadratic(-1.0, 0.0, -1.0), S::WholeLine);
        assert_eq!(S::quadratic(1.0, 0.0, 1.0), S::Empty);
        assert_eq!(S::quadratic(0.0, 2.0, -2.0), S::Below(1.0));
        assert_eq!(S::quadratic(0.0, -2.0, 2.0), S::Above(1.0));
        assert_eq!(S::quadratic(0.0, 0.0, -1.0), S::WholeLine);
        assert_eq!(S::quadratic(0.0, 0.0, 1.0), S::Empty);
        assert!(
            S::Interval {
                lower: 0.0,
                upper: 1.0
            }
            .contains(0.5)
        );
        assert!(
            !S::TwoRays {
                lower: 0.0,
                upper: 1.0
            }
            .contains(0.5)
        );
        assert!(!S::Above(0.0).is_bounded());
    }
}
