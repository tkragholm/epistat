//! Residuals, leverages, influence measures and goodness-of-fit tests of a
//! fitted generalised linear model, as R's `residuals.glm`, `hatvalues`,
//! `rstandard`, `rstudent` and `cooks.distance` give them.
//!
//! Each takes the fit's own data again, since a fit keeps its means and
//! linear predictor but not the response or the weights, and checks that
//! they are the data the fit was made from, as [`GlmFit::sandwich`] does.
//!
//! # Residuals
//!
//! For row $i$ with response $y$, prior weight $w$, mean $\mu$, linear
//! predictor $\eta$, variance function $V$ and unit deviance $d$
//! ([`GlmFit::residuals`]):
//!
//! $$
//! \begin{aligned}
//! \text{response} &\quad y - \mu \cr
//! \text{working} &\quad (y - \mu) / \mu^{\prime}(\eta) \cr
//! \text{Pearson} &\quad (y - \mu) \sqrt{w} / \sqrt{V(\mu)} \cr
//! \text{deviance} &\quad \operatorname{sign}(y - \mu) \sqrt{w \thinspace d(y, \mu)} \cr
//! \text{Anscombe} &\quad \sqrt{w} \big(A(y) - A(\mu)\big) / \big(A^{\prime}(\mu) \sqrt{V(\mu)}\big),
//! \qquad A = \textstyle\int V^{-1/3}
//! \end{aligned}
//! $$
//!
//! The deviance residual is negative when $y \le \mu$, as R's. A row of prior
//! weight 0 has Pearson and deviance residuals of 0 and the response and
//! working residuals of its response and mean, as in R, except that R's
//! binomial family sets the response of such a row to 0 before the fit. The Anscombe residual \[3\] makes
//! the residual of the transformed response nearly normal. For the variance
//! $\mu^p$ of the Gaussian, Poisson, gamma and Tweedie families,
//! $A(t) = t^{1 - p/3} / (1 - p/3)$ ($\log t$ at $p = 3$) and the residual is
//! $\sqrt{w} \big(A(y) - A(\mu)\big) / \mu^{p/6}$: $1.5 (y^{2/3} - \mu^{2/3}) / \mu^{1/6}$
//! for the Poisson and $3 (y^{1/3} - \mu^{1/3}) / \mu^{1/3}$ for the gamma
//! family, each times $\sqrt{w}$. For the binomial
//! $A(t) = B(2/3, 2/3) \thinspace I_t(2/3, 2/3)$, with $I$ the
//! regularised incomplete beta function, and the residual is
//! $\sqrt{w} \big(A(y) - A(\mu)\big) / \big(\mu (1 - \mu)\big)^{1/6}$. The quasi families take the
//! residual of their variance. The negative binomial has no closed form and
//! is refused.
//!
//! # Leverages
//!
//! The leverage of row `i` is the diagonal of the hat matrix of the weighted
//! least-squares problem of the last iteration,
//!
//! $$
//! h_i = W_i x_i^\top (X^\top W X)^{-1} x_i, \qquad W_i = w_i \mu^{\prime}(\eta_i)^2 / V(\mu_i)
//! $$
//!
//! over the columns that are not aliased, with $W$ the working weights the
//! fit reports and $(X^\top W X)^{-1}$ its covariance divided by its dispersion. The
//! same function gives the leverages of the HC3 sandwich of
//! [`GlmFit::sandwich`], so the two agree to the bit. R forms them from the QR
//! decomposition of $\sqrt{W} X$ and agrees to about $\kappa(X^\top W X) \cdot 10^{-16}$,
//! with $\kappa$ the condition number. As R, a
//! leverage above $1 - 10 \varepsilon$ is taken as 1. A row of prior weight 0 has no
//! leverage, `None`, where R leaves the row out.
//!
//! # Standardised and studentised residuals and Cook's distance
//!
//! With $\phi$ the dispersion of the fit (1 for the binomial, Poisson and
//! negative binomial families, the Pearson estimate otherwise), $p$ the rank
//! and $r_P$, $r_D$ the Pearson and deviance residuals ([`GlmFit::influence`]):
//!
//! $$
//! \begin{aligned}
//! \text{standardised} &\quad r_i / \sqrt{\phi (1 - h_i)}, \qquad r = r_P \text{ or } r_D \cr
//! \text{studentised} &\quad r_{P,i} / \sqrt{1 - h_i} \quad (\phi \text{ fixed}), \qquad
//!   r_{P,i} / \big(\sigma_{(i)} \sqrt{1 - h_i}\big) \quad (\phi \text{ estimated}) \cr
//! \text{Cook distance} &\quad \big(r_{P,i} / (1 - h_i)\big)^2 h_i / (\phi p) \cr
//! \sigma_{(i)}^2 &= \Big(\sum_j e_j^2 - e_i^2 / (1 - h_i)\Big) / (n - p - 1)
//! \end{aligned}
//! $$
//!
//! with $e_j = \sqrt{W_j} (y_j - \mu_j) / \mu^{\prime}(\eta_j)$ and $n$ the rows of positive
//! prior weight, so that $\sum_j e_j^2 = \phi (n - p)$. $\sigma_{(i)}$ is the residual
//! scale with row $i$ left out, by the one-step deletion formula of a
//! weighted least-squares fit \[1\]. These are R 4.6's `rstandard.glm` (both
//! types), `rstudent.glm` and `cooks.distance.glm`, and for a Gaussian fit
//! with the identity link those of `lm`. A value whose leverage is 1, or
//! whose $\sigma_{(i)}$ is undefined ($n - p - 1 \le 0$), is `None`.
//!
//! R differs in two places. `rstudent` divides by $\sigma_{(i)}$ for a
//! `negative.binomial` family, whose dispersion it estimates; here it is 1,
//! as the fit's. And R sets to zero, before $\sigma_{(i)}$, the $e_j$ below
//! $100 \varepsilon$ times their median; the difference is below the rounding of
//! $\sum_j e_j^2$.
//!
//! # Goodness of fit
//!
//! The Pearson statistic is
//! $X^2 = \sum_i w_i (y_i - \mu_i)^2 / V(\mu_i) = \sum_i r_{P,i}^2$ over the
//! rows of positive weight, at the final means ([`GlmFit::pearson_chi_square`],
//! and [`pearson_statistic`] for any model with Pearson residuals). The
//! residual degrees of freedom are the rows of positive weight less the
//! rank, or the sum of the weights less the rank under frequency weights
//! ([`residual_df`]). It differs from the
//! fit's dispersion times its residual degrees of freedom, which uses the
//! working weights of the last iteration, by the last step of the
//! iteration. [`GlmFit::goodness_of_fit`] refers $X^2$ or the deviance to the
//! chi-square on the residual degrees of freedom, for a family whose
//! dispersion is fixed at 1; the approximation needs fitted means that are
//! not small \[2\].
//!
//! # References
//!
//! 1. Belsley DA, Kuh E, Welsch RE. Regression Diagnostics. New York: Wiley;
//!    1980.
//! 2. McCullagh P, Nelder JA. Generalized Linear Models. 2nd ed. London:
//!    Chapman and Hall; 1989. Sections 2.4 and 12.6.
//! 3. Anscombe FJ. Contribution to the discussion of H. Hotelling's paper.
//!    J R Stat Soc Ser B. 1953;15(2):229-30.
//! 4. Williams DA. Generalized linear model diagnostics using the deviance
//!    and single case deletions. J R Stat Soc Ser C. 1987;36(2):181-91.

use epistat_core::{Test, WeightKind};
use epistat_kernels::math;
use epistat_linalg::{Mat, MatRef};
use epistat_stats::dist::gamma::ln_gamma;
use epistat_stats::dist::{beta, chi_square};
use epistat_stats::sum::lanes;

use crate::columns::{column_slices, contiguous_copy, rows};
use crate::robust::{bread, kept_columns};
use crate::{Error, Family, GlmData, GlmFit};

/// A kind of residual of [`GlmFit::residuals`]; see the
/// [module](self#residuals) for the formulas.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residual {
    /// $y - \mu$, R's `type = "response"`.
    Response,
    /// $(y - \mu) / \mu^{\prime}(\eta)$, R's `type = "working"`.
    Working,
    /// $(y - \mu) \sqrt{w} / \sqrt{V(\mu)}$, R's `type = "pearson"`.
    Pearson,
    /// $\operatorname{sign}(y - \mu) \sqrt{w \thinspace d(y, \mu)}$, R's `type = "deviance"`, the default
    /// of `residuals.glm`.
    Deviance,
    /// The Anscombe residual, for the Gaussian, binomial, Poisson, gamma and
    /// Tweedie families and their quasi forms.
    Anscombe,
}

/// The statistic of [`GlmFit::goodness_of_fit`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoodnessOfFit {
    /// The residual deviance.
    Deviance,
    /// The Pearson statistic of [`GlmFit::pearson_chi_square`].
    Pearson,
}

/// The influence measures of each row of a fit, R's `hatvalues`,
/// `rstandard`, `rstudent` and `cooks.distance`; see the
/// [module](self#standardised-and-studentised-residuals-and-cooks-distance).
///
/// Each has one value per row of the data, `None` for a row of prior weight
/// 0, which R leaves out, and where the measure is undefined.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct InfluenceMeasures {
    /// The leverage $h_i$, the diagonal of the hat matrix.
    pub leverage: Vec<Option<f64>>,
    /// The Pearson residual over $\sqrt{\phi (1 - h)}$, R's
    /// `rstandard(type = "pearson")`.
    pub standardised_pearson: Vec<Option<f64>>,
    /// The deviance residual over $\sqrt{\phi (1 - h)}$, R's
    /// `rstandard(type = "deviance")`.
    pub standardised_deviance: Vec<Option<f64>>,
    /// The Pearson residual over $\sigma_{(i)} \sqrt{1 - h}$, with the scale of the
    /// fit without the row, R's `rstudent`.
    pub studentised: Vec<Option<f64>>,
    /// Cook's distance, R's `cooks.distance`.
    pub cooks_distance: Vec<Option<f64>>,
}

/// The leverages $W_i x_i^\top A x_i$ of the rows of `reduced`, the design
/// without aliased columns, with `inverse` the inverse $A$ of $X^\top W X$ over those
/// columns and `working_weights` the $W_i$. The terms of each quadratic form
/// are added in the order of the entries of `inverse`, row by row.
pub(crate) fn leverages_of(
    reduced: MatRef<'_, f64>,
    inverse: &Mat<f64>,
    working_weights: &[f64],
) -> Vec<f64> {
    let copy = contiguous_copy(reduced);
    leverages_of_columns(&column_slices(reduced, &copy), inverse, working_weights)
}

/// [`leverages_of`] with the design's columns as slices, one value per
/// weight. Each row's leverage depends on that row alone, so the rows run in
/// parallel chunks with no change to any bit.
fn leverages_of_columns(
    columns: &[&[f64]],
    inverse: &Mat<f64>,
    working_weights: &[f64],
) -> Vec<f64> {
    let k = columns.len();
    let entries: Vec<f64> = (0..k * k).map(|e| inverse[(e / k, e % k)]).collect();
    let mut out = vec![0.0; working_weights.len()];
    rows::chunks(&mut out, |at, chunk| {
        let mut x = vec![0.0; k];
        for (r, h) in chunk.iter_mut().enumerate() {
            let i = at + r;
            for (value, column) in x.iter_mut().zip(columns) {
                *value = column[i];
            }
            let mut quad = 0.0;
            for (&xa, row) in x.iter().zip(entries.chunks_exact(k.max(1))) {
                for (&a, &xb) in row.iter().zip(&x) {
                    quad += xa * a * xb;
                }
            }
            *h = working_weights[i] * quad;
        }
    });
    out
}

/// The prior weight of row `i` of `data`.
/// The Pearson statistic $\sum_i w_i r_i^2$ of the $n$ rows with unweighted
/// Pearson residuals $r_i$ = `residual(i)` and prior or frequency weights $w_i$
/// (1 without weights), summed in row order over the rows of positive
/// weight; `residual` is not called for a row of weight 0. Divided by
/// [`residual_df`] it is the Pearson estimate of the dispersion.
///
/// ```
/// use epistat_glm::diagnostics::pearson_statistic;
///
/// let (y, mu): ([f64; 3], [f64; 3]) = ([2.0, 0.0, 5.0], [1.5, 0.5, 4.0]);
/// let weights = [1.0, 0.0, 2.0];
/// let x2 = pearson_statistic(3, Some(&weights), |i| (y[i] - mu[i]) / mu[i].sqrt());
/// assert!((x2 - (0.25 / 1.5 + 2.0 * 1.0 / 4.0)).abs() < 1e-15);
/// ```
///
/// # Panics
///
/// Panics if `weights` has fewer than `n` entries.
pub fn pearson_statistic(
    n: usize,
    weights: Option<&[f64]>,
    residual: impl Fn(usize) -> f64,
) -> f64 {
    let mut sum = 0.0;
    for i in 0..n {
        let w = weights.map_or(1.0, |w| w[i]);
        if w > 0.0 {
            let r = residual(i);
            sum += w * r * r;
        }
    }
    sum
}

/// The rows a fit uses and its residual degrees of freedom.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ResidualDf {
    /// The rows of positive weight.
    pub used: usize,
    /// The rows of positive weight less the rank, or the sum of the weights
    /// less the rank under frequency weights; `None` when not positive.
    pub df: Option<f64>,
}

/// The rows of positive weight among `n` rows with weights `weights` (all
/// of them without weights) and the residual degrees of freedom of a fit of
/// rank `rank` to them: `used - rank`, or $\sum_i w_i$ less `rank` when `kind` is
/// [`WeightKind::Frequency`], each row counting its weight times. This is
/// R's `df.residual` of a `glm` with prior weights.
///
/// ```
/// use epistat_core::WeightKind;
/// use epistat_glm::diagnostics::residual_df;
///
/// let weights = [2.0, 0.0, 3.0, 1.0];
/// let prior = residual_df(4, Some(&weights), WeightKind::Prior, 2);
/// assert_eq!((prior.used, prior.df), (3, Some(1.0)));
/// let frequency = residual_df(4, Some(&weights), WeightKind::Frequency, 2);
/// assert_eq!(frequency.df, Some(4.0));
/// ```
///
/// # Panics
///
/// Panics if `weights` has fewer than `n` entries.
#[must_use]
pub fn residual_df(n: usize, weights: Option<&[f64]>, kind: WeightKind, rank: usize) -> ResidualDf {
    let used = (0..n)
        .filter(|&i| weights.map_or(1.0, |w| w[i]) > 0.0)
        .count();
    let rows = match (kind, weights) {
        (WeightKind::Frequency, Some(w)) => lanes::sum(&w[..n]),
        _ => used as f64,
    };
    let df = rows - rank as f64;
    ResidualDf {
        used,
        df: (df > 0.0).then_some(df),
    }
}

fn prior(data: &GlmData<'_>, i: usize) -> f64 {
    data.weights().map_or(1.0, |w| w[i])
}

/// $B(2/3, 2/3)$, the scale of the binomial Anscombe transform.
fn beta_two_thirds() -> f64 {
    math::exp(2.0 * ln_gamma(2.0 / 3.0) - ln_gamma(4.0 / 3.0))
}

/// The Anscombe residual of `y` at `mu` with prior weight `w` under the
/// variance $\mu^{\text{power}}$.
fn anscombe_power(y: f64, mu: f64, w: f64, power: f64) -> f64 {
    let exponent = 1.0 - power / 3.0;
    let transform = |t: f64| {
        if exponent == 0.0 {
            math::ln(t)
        } else {
            math::pow(t, exponent) / exponent
        }
    };
    w.sqrt() * (transform(y) - transform(mu)) / math::pow(mu, power / 6.0)
}

impl GlmFit {
    /// The residuals of every row of `data`, the engine view of the fit's
    /// data, of the `kind` asked for, as R's `residuals(fit, type = ...)`;
    /// see the [module](crate::diagnostics#residuals). A fit from a table
    /// takes the table in [`residuals`](Self::residuals).
    ///
    /// ```
    /// use epistat_glm::diagnostics::Residual;
    /// use epistat_glm::{Family, Glm, Link, Mat};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let columns: [&[f64]; 1] = [&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]];
    /// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let y = [1.0, 0.0, 3.0, 2.0, 6.0, 5.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
    /// let r = fit.residuals_data(&data, Residual::Response)?;
    /// assert!((r[0] - (y[0] - fit.fitted()[0])).abs() < 1e-15);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit, and [`Error::Unsupported`] for Anscombe residuals of the
    /// negative binomial family.
    pub fn residuals_data(&self, data: &GlmData<'_>, kind: Residual) -> Result<Vec<f64>, Error> {
        self.check_data(data)?;
        self.residuals_of(data, kind)
    }

    /// [`residuals_data`](Self::residuals_data) of data already checked.
    fn residuals_of(&self, data: &GlmData<'_>, kind: Residual) -> Result<Vec<f64>, Error> {
        let (family, link) = (self.family(), self.link());
        if kind == Residual::Anscombe && matches!(family, Family::NegativeBinomial { .. }) {
            return Err(Error::Unsupported {
                what: "Anscombe residuals of the negative binomial family",
            });
        }
        let y = data.y();
        let beta_scale = beta_two_thirds();
        let one = |i: usize| -> f64 {
            let (yi, mu, w) = (y[i], self.fitted[i], prior(data, i));
            match kind {
                Residual::Response => yi - mu,
                Residual::Working => (yi - mu) / link.derivative(self.linear_predictor[i]),
                Residual::Pearson => (yi - mu) * w.sqrt() / family.variance(mu).sqrt(),
                Residual::Deviance => {
                    let d = family.deviance(yi, mu, w).max(0.0).sqrt();
                    if yi > mu { d } else { -d }
                }
                Residual::Anscombe => match family {
                    Family::Gaussian => anscombe_power(yi, mu, w, 0.0),
                    Family::Poisson | Family::QuasiPoisson => anscombe_power(yi, mu, w, 1.0),
                    Family::Gamma => anscombe_power(yi, mu, w, 2.0),
                    Family::Tweedie { power } => anscombe_power(yi, mu, w, power),
                    Family::Binomial | Family::QuasiBinomial => {
                        let a = |t: f64| beta_scale * beta::cdf(t, 2.0 / 3.0, 2.0 / 3.0);
                        w.sqrt() * (a(yi) - a(mu)) / math::pow(mu * (1.0 - mu), 1.0 / 6.0)
                    }
                    Family::NegativeBinomial { .. } => unreachable!("refused above"),
                },
            }
        };
        let mut out = vec![0.0; y.len()];
        rows::each(&mut out, |i, r| *r = one(i));
        Ok(out)
    }

    /// The leverage of every row of `data`, the engine view of the fit's
    /// data, as R's `hatvalues`: `None` for a row of prior weight 0. See the
    /// [module](crate::diagnostics#leverages). A fit from a table takes the
    /// table in [`leverages`](Self::leverages).
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit, and [`Error::Undefined`] when the fit has no positive
    /// dispersion to divide its covariance by.
    pub fn leverages_data(&self, data: &GlmData<'_>) -> Result<Vec<Option<f64>>, Error> {
        let copy = self.check_data(data)?;
        self.leverages_of(data, &copy)
    }

    /// [`leverages_data`](Self::leverages_data) of data already checked, with `copy`
    /// the design's column-major copy that the check made: the inverse of
    /// `X'WX` and the quadratic forms, formed once.
    fn leverages_of(&self, data: &GlmData<'_>, copy: &[f64]) -> Result<Vec<Option<f64>>, Error> {
        let x = data.x();
        let columns = kept_columns(self);
        let all = column_slices(x, copy);
        let kept: Vec<&[f64]> = columns.iter().map(|&j| all[j]).collect();
        let inverse = bread(self, &columns)?;
        let threshold = 1.0 - 10.0 * f64::EPSILON;
        let h = leverages_of_columns(&kept, &inverse, &self.working_weights);
        let mut out = vec![None; h.len()];
        rows::each(&mut out, |i, value| {
            *value = (prior(data, i) > 0.0).then_some(if h[i] > threshold { 1.0 } else { h[i] });
        });
        Ok(out)
    }

    /// The leverages, standardised and studentised residuals and Cook's
    /// distances of every row of `data`, the engine view of the fit's data.
    /// See the
    /// [module](crate::diagnostics#standardised-and-studentised-residuals-and-cooks-distance).
    /// A fit from a table takes the table in [`influence`](Self::influence).
    ///
    /// ```
    /// use epistat_glm::{Family, Glm, Link, Mat};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let columns: [&[f64]; 1] = [&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]];
    /// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let y = [1.2, 1.9, 3.4, 3.8, 5.3, 5.9, 7.4];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Gaussian, Link::Identity).fit_data(&data)?;
    /// let influence = fit.influence_data(&data)?;
    /// let total: f64 = influence.leverage.iter().flatten().sum();
    /// assert!((total - 2.0).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`leverages_data`](Self::leverages_data), and [`Error::Unsupported`] for
    /// frequency or sampling weights, under which R's measures, which treat
    /// weights as prior weights, are not those of the expanded rows.
    pub fn influence_data(&self, data: &GlmData<'_>) -> Result<InfluenceMeasures, Error> {
        if data.weight_kind() != WeightKind::Prior {
            return Err(Error::Unsupported {
                what: "influence measures under frequency or sampling weights",
            });
        }
        let copy = self.check_data(data)?;
        let leverage = self.leverages_of(data, &copy)?;
        let pearson = self.residuals_of(data, Residual::Pearson)?;
        let deviance = self.residuals_of(data, Residual::Deviance)?;
        let dispersion = self
            .dispersion
            .filter(|&d| d > 0.0)
            .ok_or(Error::Undefined("a positive dispersion"))?;
        let y = data.y();
        let link = self.link();
        let n = y.len();
        // The working residuals scaled by the root working weights, whose
        // squares add to the dispersion's numerator.
        let mut scaled = vec![0.0; n];
        rows::each(&mut scaled, |i, e| {
            let w = self.working_weights[i];
            *e = if prior(data, i) > 0.0 && w > 0.0 {
                w.sqrt() * (y[i] - self.fitted[i]) / link.derivative(self.linear_predictor[i])
            } else {
                0.0
            };
        });
        let total: f64 = scaled.iter().map(|e| e * e).sum();
        let used = self.n_used() as f64;
        let rank = self.rank as f64;
        let deleted_df = used - rank - 1.0;
        let estimated = !self.family().fixed_dispersion();
        let mut out = InfluenceMeasures {
            leverage,
            standardised_pearson: vec![None; n],
            standardised_deviance: vec![None; n],
            studentised: vec![None; n],
            cooks_distance: vec![None; n],
        };
        let leverage = &out.leverage;
        rows::chunks4(
            &mut out.standardised_pearson,
            &mut out.standardised_deviance,
            &mut out.studentised,
            &mut out.cooks_distance,
            |at, sp, sd, st, cd| {
                for k in 0..sp.len() {
                    let i = at + k;
                    let Some(h) = leverage[i] else { continue };
                    if h >= 1.0 {
                        continue;
                    }
                    let room = 1.0 - h;
                    let scale = (dispersion * room).sqrt();
                    sp[k] = Some(pearson[i] / scale);
                    sd[k] = Some(deviance[i] / scale);
                    let ratio = pearson[i] / room;
                    cd[k] = Some(ratio * ratio * h / (dispersion * rank));
                    st[k] = if estimated {
                        let left = (total - scaled[i] * scaled[i] / room) / deleted_df;
                        (deleted_df > 0.0 && left > 0.0)
                            .then(|| pearson[i] / (left.sqrt() * room.sqrt()))
                    } else {
                        Some(pearson[i] / room.sqrt())
                    };
                }
            },
        );
        Ok(out)
    }

    /// The Pearson statistic $\sum_i w_i (y_i - \mu_i)^2 / V(\mu_i)$ over the rows of positive
    /// prior weight of `data`, the data of the fit, at the final means.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit.
    pub fn pearson_chi_square_data(&self, data: &GlmData<'_>) -> Result<f64, Error> {
        self.check_data(data)?;
        let (y, family) = (data.y(), self.family());
        Ok(pearson_statistic(y.len(), data.weights(), |i| {
            (y[i] - self.fitted[i]) / family.variance(self.fitted[i]).sqrt()
        }))
    }

    /// The goodness-of-fit test of the deviance or the Pearson statistic
    /// against the chi-square on the residual degrees of freedom, as
    /// `pchisq(deviance(fit), df.residual(fit), lower.tail = FALSE)` in R.
    /// The p-value is `None` without residual degrees of freedom.
    ///
    /// ```
    /// use epistat_glm::diagnostics::GoodnessOfFit;
    /// use epistat_glm::{Family, Glm, Link, Mat};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let columns: [&[f64]; 1] = [&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]];
    /// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let y = [1.0, 0.0, 3.0, 2.0, 6.0, 5.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
    /// let test = fit.goodness_of_fit_data(&data, GoodnessOfFit::Deviance)?;
    /// assert_eq!(test.statistic(), Some(fit.deviance()));
    /// assert_eq!(test.df(), Some(4.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit, and [`Error::Unsupported`] for a family whose dispersion
    /// is estimated, whose statistics have no chi-square reference, and for
    /// sampling weights.
    pub fn goodness_of_fit_data(
        &self,
        data: &GlmData<'_>,
        statistic: GoodnessOfFit,
    ) -> Result<Test, Error> {
        if !self.family().fixed_dispersion() {
            return Err(Error::Unsupported {
                what: "a goodness-of-fit test for a family whose dispersion is estimated",
            });
        }
        if data.weight_kind() == WeightKind::Sampling {
            return Err(Error::Unsupported {
                what: "a goodness-of-fit test under sampling weights",
            });
        }
        let value = match statistic {
            GoodnessOfFit::Deviance => {
                self.check_data(data)?;
                self.deviance
            }
            GoodnessOfFit::Pearson => self.pearson_chi_square_data(data)?,
        };
        let df = self.residual_df as f64;
        let p_value = (df > 0.0).then(|| chi_square::sf(value, df));
        Ok(Test::chi_square(Some(value), df, p_value))
    }
}
