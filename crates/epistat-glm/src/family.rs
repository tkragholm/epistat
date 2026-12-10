//! Error distributions and link functions, as R's `family` objects define them.
//!
//! A [`Family`] gives the variance function $V(\mu)$, the unit deviance, the
//! starting mean and the valid responses. A [`Link`] gives the link $g(\mu)$,
//! its inverse and the derivative $d\mu / d\eta$ of the inverse. The model is
//! $g(\mu) = \eta$, with $\eta$ the linear predictor.
//!
//! # Families and links
//!
//! Every family takes the identity and log links. The logit, probit and
//! complementary log-log links map a probability to the line, so they are
//! refused for a family whose mean is a count or a positive amount, as R's
//! `poisson(link = logit)` is refused:
//!
//! ```text
//! family                                        links           canonical
//! Binomial, QuasiBinomial                       all five        logit
//! Gaussian                                      all five        identity
//! Poisson, QuasiPoisson, NegativeBinomial       identity, log   log
//! Gamma, Tweedie                                identity, log   log
//! ```
//!
//! The Gaussian family takes the links of a probability because a
//! quasi-likelihood fit of a mean in `(0, 1)`, such as a regression on
//! pseudo-values, uses it with them. R's canonical gamma link is the inverse,
//! which is not among the links here; the log link is the one used for costs
//! and the one [`Family::canonical_link`] gives. A model refuses a pair this
//! table does not list with [`Error::Unsupported`](crate::Error::Unsupported)
//! before it fits.
//!
//! ```
//! use epistat_core::FitError;
//! use epistat_glm::{Error, Family, Glm, Link};
//! use epistat_glm::engine::GlmData;
//! use epistat_linalg::Mat;
//!
//! assert!(Family::Poisson.supports(Link::Log));
//! assert!(!Family::Poisson.supports(Link::Logit));
//! assert_eq!(Family::Binomial.canonical_link(), Link::Logit);
//!
//! let x = Mat::from_fn(4, 1, |_, _| 1.0);
//! let y = [0.0, 1.0, 2.0, 1.0];
//! let data = GlmData::builder(x.as_ref(), &y).build()?;
//! let refused = Glm::new(Family::Poisson, Link::Logit).fit_data(&data);
//! assert!(matches!(refused, Err(FitError::Failed(Error::Unsupported { .. }))));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Families
//!
//! With prior weight $w$, response $y$ and mean $\mu$, the unit deviance below is
//! multiplied by $w$ \[3\].
//!
//! | family | $V(\mu)$ | unit deviance $d(y, \mu)$ | start $\mu_0$ |
//! | --- | --- | --- | --- |
//! | Gaussian | $1$ | $(y - \mu)^2$ | $y$ |
//! | Binomial | $\mu (1 - \mu)$ | $2 \lbrack y \log(y / \mu) + (1 - y) \log((1 - y) / (1 - \mu)) \rbrack$ | $(w y + 0.5) / (w + 1)$ |
//! | Poisson | $\mu$ | $2 \lbrack y \log(y / \mu) - (y - \mu) \rbrack$ | $y + 0.1$ |
//! | Gamma | $\mu^2$ | $-2 \lbrack \log(y / \mu) - (y - \mu) / \mu \rbrack$ | $y$ |
//! | Tweedie($p$) | $\mu^p$ | see below | $y$, or $0.1$ if $y = 0$ |
//! | NegBin($\theta$) | $\mu + \mu^2 / \theta$ | $2 \lbrack y \log(\max(1, y) / \mu) - (y + \theta) \log((y + \theta) / (\mu + \theta)) \rbrack$ | $y$, or $1/6$ if $y = 0$ |
//!
//! The negative binomial family of type 2 \[4\] has variance
//! $\mu + \mu^2 / \theta$ for a given $\theta$, and its deviance is that of
//! `MASS::negative.binomial`. $\theta$ is
//! estimated by [`crate::negbin`]. The quasi-Poisson and quasi-binomial
//! families have the variance and deviance of the Poisson and binomial
//! families, with the dispersion estimated by the Pearson statistic instead of
//! fixed at 1, so the standard errors are scaled by its square root and the
//! fit has no likelihood.
//!
//! A term $y \log(y / \mu)$ is 0 when $y = 0$. For the Poisson family with
//! $y = 0$ the deviance is $2 \mu$. In the gamma deviance the logarithm
//! $\log(y / \mu)$ of a response of 0 is taken as 0.
//!
//! The binomial response is a proportion of successes in $\lbrack 0, 1 \rbrack$, and the prior
//! weight is the number of trials. The Tweedie family has variance $\mu^p$ \[1\],
//! defined for $p$ outside $(0, 1)$, and a fit with $p$ in $(0, 1)$ is refused.
//! For $p$ other than 0, 1 and 2 its unit deviance is
//!
//! $$
//! d(y, \mu) = 2 \Bigl\lbrack \frac{y^{2-p}}{(1-p)(2-p)} - \frac{y \mu^{1-p}}{1-p} + \frac{\mu^{2-p}}{2-p} \Bigr\rbrack
//! $$
//!
//! with the first term taken as 0 when $y = 0$. The powers 0, 1 and 2 use the
//! Gaussian, Poisson and gamma deviances. For $1 \lt p \lt 2$ the distribution is a
//! compound Poisson-gamma law with a point mass at 0 \[1\] \[2\].
//!
//! At $p = 2$ a response of 0 has no gamma density, but the fit accepts it as
//! the quasi-likelihood of `statmod::tweedie(var.power = 2)` does, with the
//! unit deviance
//!
//! $$
//! d(y, \mu) = 2 \Bigl\lbrack \frac{y}{\mu} - \frac{y}{y_1} + \log \frac{\mu}{y_1} \Bigr\rbrack,
//! \qquad y_1 = y \text{, or } 0.1 \text{ if } y = 0
//! $$
//!
//! which is the gamma deviance for $y \gt 0$ and $2 \log(10 \mu)$ for $y = 0$.
//! Above 2 the deviance of a zero is infinite and a zero is refused.
//!
//! # Valid responses and means
//!
//! | family | valid $y$ | valid $\mu$ |
//! | --- | --- | --- |
//! | Gaussian | finite | finite |
//! | Binomial | $0 \le y \le 1$ | $0 \lt \mu \lt 1$ |
//! | Poisson | finite, $y \ge 0$ | finite, $\mu \gt 0$ |
//! | Tweedie, $p \le 2$ | finite, $y \ge 0$ | finite, $\mu \gt 0$ |
//! | Tweedie, $p \gt 2$ | finite, $y \gt 0$ | finite, $\mu \gt 0$ |
//! | Gamma | finite, $y \gt 0$ | finite, $\mu \gt 0$ |
//! | NegBin, QuasiPoisson | finite, $y \ge 0$ | finite, $\mu \gt 0$ |
//! | QuasiBinomial | $0 \le y \le 1$ | $0 \lt \mu \lt 1$ |
//!
//! An invalid response is an error before fitting. An invalid mean during
//! fitting triggers step halving. The binomial, Poisson and negative binomial
//! dispersion is fixed at 1, and that of the other families is estimated.
//!
//! # Links
//!
//! | link | $g(\mu)$ | $\mu = g^{-1}(\eta)$ | $d\mu / d\eta$ |
//! | --- | --- | --- | --- |
//! | identity | $\mu$ | $\eta$ | $1$ |
//! | log | $\log \mu$ | $\max(e^{\eta}, \varepsilon)$ | $\max(e^{\eta}, \varepsilon)$ |
//! | logit | $\log(\mu / (1 - \mu))$ | $e / (1 + e)$ | $e^{\eta} / (1 + e^{\eta})^2$ |
//! | cloglog | $\log(-\log(1 - \mu))$ | $1 - \exp(-e^{\eta})$ | $\max(\exp(\eta_c - e^{\eta_c}), \varepsilon)$ |
//! | probit | $\Phi^{-1}(\mu)$ | $\Phi(\eta)$ | $\max(\varphi(\eta), \varepsilon)$ |
//!
//! with $\varepsilon$ = `f64::EPSILON`, $\Phi$ and $\varphi$ the standard
//! normal distribution function and density of `epistat-stats`, and
//! $\eta_c = \min(\eta, 700)$. The cloglog and probit inverses are clamped to
//! $\lbrack \varepsilon, 1 - \varepsilon \rbrack$, and the probit inverse
//! clamps $\eta$ to $\pm T$ first, with $T = -\Phi^{-1}(\varepsilon)$, as R's
//! `binomial("probit")` does.
//!
//! For the logit inverse, $e = e^{\eta}$ for $\lvert \eta \rvert \le 30$,
//! $e = \varepsilon$ for $\eta \lt -30$ and $e = 1/\varepsilon$ for
//! $\eta \gt 30$. The derivative of the logit inverse is $\varepsilon$ for
//! $\lvert \eta \rvert \gt 30$. These are the bounds of R's
//! `binomial()$linkinv` and `mu.eta`, and they keep the mean off 0 and 1 and
//! the working weight off 0 when $\eta$ is large.
//!
//! # References
//!
//! 1. Jørgensen B. Exponential dispersion models. J R Stat Soc Ser B.
//!    1987;49(2):127-62.
//! 2. Dunn PK, Smyth GK. Series evaluation of Tweedie exponential dispersion
//!    model densities. Stat Comput. 2005;15(4):267-80.
//! 3. McCullagh P, Nelder JA. Generalized Linear Models. 2nd ed. London: Chapman
//!    and Hall; 1989. Chapter 2.
//! 4. Venables WN, Ripley BD. Modern Applied Statistics with S. 4th ed. New
//!    York: Springer; 2002. Section 7.4.

#![expect(
    clippy::float_cmp,
    reason = "the special powers and zero responses are exact values"
)]

use epistat_core::InputError;
use epistat_kernels::math;

/// The link between the mean and the linear predictor.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Link {
    /// $\eta = \mu$.
    Identity,
    /// $\eta = \log \mu$.
    Log,
    /// $\eta = \log(\mu / (1 - \mu))$.
    Logit,
    /// $\eta = \log(-\log(1 - \mu))$, with $\mu$ in $(0, 1)$.
    Cloglog,
    /// $\eta = \Phi^{-1}(\mu)$, with $\Phi$ the standard normal distribution
    /// function and $\mu$ in $(0, 1)$.
    Probit,
}

/// The distribution of the response.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Family {
    /// Constant variance.
    Gaussian,
    /// A proportion of successes, with the number of trials as the prior
    /// weight.
    Binomial,
    /// Variance $\mu$.
    Poisson,
    /// Variance $\mu^2$.
    Gamma,
    /// Variance $\mu^p$ with $p$ = `power`, outside $(0, 1)$. Powers 0, 1 and 2
    /// are the Gaussian, Poisson and gamma variances.
    Tweedie {
        /// The exponent of the variance function.
        power: f64,
    },
    /// Negative binomial of type 2: variance $\mu + \mu^2 / \theta$ for a given
    /// finite $\theta \gt 0$. The dispersion is fixed at 1.
    NegativeBinomial {
        /// The shape $\theta$.
        theta: f64,
    },
    /// The Poisson variance with the dispersion estimated.
    QuasiPoisson,
    /// The binomial variance with the dispersion estimated.
    QuasiBinomial,
}

const EPS: f64 = f64::EPSILON;
const THRESHOLD: f64 = 30.0;
const CLOGLOG_ETA_CAP: f64 = 700.0;

impl Link {
    /// The linear predictor $g(\mu)$ at the mean `mu`.
    #[must_use]
    pub fn link(self, mu: f64) -> f64 {
        match self {
            Self::Identity => mu,
            Self::Log => math::ln(mu),
            Self::Logit => math::ln(mu / (1.0 - mu)),
            Self::Cloglog => math::ln(-math::ln_1p(-mu)),
            Self::Probit => epistat_stats::dist::normal::quantile(mu),
        }
    }

    /// The mean $g^{-1}(\eta)$ at `eta`. The inverses keep the mean off 0 and
    /// 1 by machine epsilon, as R's do.
    #[must_use]
    pub fn inverse(self, eta: f64) -> f64 {
        match self {
            Self::Identity => eta,
            Self::Log | Self::Logit => self.inverse_and_derivative(eta).0,
            Self::Cloglog => (-math::exp_m1(-math::exp(eta))).clamp(EPS, 1.0 - EPS),
            Self::Probit => {
                let bound = -epistat_stats::dist::normal::quantile(EPS);
                epistat_stats::dist::normal::cdf(eta.clamp(-bound, bound)).clamp(EPS, 1.0 - EPS)
            }
        }
    }

    /// The mean and $d\mu / d\eta$ at `eta`, as [`Link::inverse`] and
    /// [`Link::derivative`] give them, with the exponential of the log and
    /// logit links computed once.
    #[must_use]
    pub fn inverse_and_derivative(self, eta: f64) -> (f64, f64) {
        if self.takes_exp() {
            self.inverse_and_derivative_from(eta, math::exp(eta))
        } else {
            (self.inverse(eta), self.derivative(eta))
        }
    }

    /// [`Link::inverse_and_derivative`] of every value of `eta`, into `mu`
    /// and `slope`, with the exponentials of the log and logit links formed
    /// by the vector forms of `epistat_kernels::math`. The values have the bits
    /// of the function of one value.
    ///
    /// # Panics
    ///
    /// Panics if the three slices are not of the same length.
    pub fn inverse_and_derivative_into(self, eta: &[f64], mu: &mut [f64], slope: &mut [f64]) {
        assert!(
            mu.len() == eta.len() && slope.len() == eta.len(),
            "one value per linear predictor"
        );
        if !self.takes_exp() {
            for ((m, d), &e) in mu.iter_mut().zip(slope.iter_mut()).zip(eta) {
                (*m, *d) = self.inverse_and_derivative(e);
            }
            return;
        }
        math::exp_into(eta, mu);
        for ((m, d), &e) in mu.iter_mut().zip(slope.iter_mut()).zip(eta) {
            (*m, *d) = self.inverse_and_derivative_from(e, *m);
        }
    }

    /// [`Link::inverse`] of every value of `eta`, into `mu`, as
    /// [`Link::inverse_and_derivative_into`] forms it.
    ///
    /// # Panics
    ///
    /// Panics if the two slices are not of the same length.
    pub fn inverse_into(self, eta: &[f64], mu: &mut [f64]) {
        assert_eq!(mu.len(), eta.len(), "one value per linear predictor");
        if !self.takes_exp() {
            for (m, &e) in mu.iter_mut().zip(eta) {
                *m = self.inverse(e);
            }
            return;
        }
        math::exp_into(eta, mu);
        for (m, &e) in mu.iter_mut().zip(eta) {
            *m = self.inverse_and_derivative_from(e, *m).0;
        }
    }

    /// Whether the inverse and slope of the link are functions of $e^{\eta}$,
    /// which [`Link::inverse_and_derivative_from`] takes.
    #[inline]
    pub(crate) fn takes_exp(self) -> bool {
        matches!(self, Self::Log | Self::Logit)
    }

    /// [`Link::inverse_and_derivative`] of the log and logit links from
    /// $e^{\eta}$, `exp` from `epistat_kernels::math`; the other links compute
    /// their own.
    #[inline]
    pub(crate) fn inverse_and_derivative_from(self, eta: f64, exp: f64) -> (f64, f64) {
        match self {
            Self::Log => {
                let mu = exp.max(EPS);
                (mu, mu)
            }
            Self::Logit => {
                let e = if eta < -THRESHOLD {
                    EPS
                } else if eta > THRESHOLD {
                    1.0 / EPS
                } else {
                    exp
                };
                let derivative = if eta.abs() > THRESHOLD {
                    EPS
                } else {
                    e / ((1.0 + e) * (1.0 + e))
                };
                (e / (1.0 + e), derivative)
            }
            _ => self.inverse_and_derivative(eta),
        }
    }

    /// $d\mu / d\eta$ at `eta`.
    #[must_use]
    pub fn derivative(self, eta: f64) -> f64 {
        match self {
            Self::Identity => 1.0,
            Self::Log | Self::Logit => self.inverse_and_derivative(eta).1,
            Self::Cloglog => {
                let e = eta.min(CLOGLOG_ETA_CAP);
                math::exp(e - math::exp(e)).max(EPS)
            }
            Self::Probit => epistat_stats::dist::normal::pdf(eta).max(EPS),
        }
    }
}

impl Family {
    #[inline]
    pub(crate) fn variance(self, mu: f64) -> f64 {
        match self {
            Self::Gaussian => 1.0,
            Self::Binomial | Self::QuasiBinomial => mu * (1.0 - mu),
            Self::Poisson | Self::QuasiPoisson => mu,
            Self::Gamma => mu * mu,
            Self::Tweedie { power } => math::pow(mu, power),
            Self::NegativeBinomial { theta } => mu + mu * mu / theta,
        }
    }

    /// The unit deviance times the prior weight.
    #[inline]
    pub(crate) fn deviance(self, y: f64, mu: f64, weight: f64) -> f64 {
        let arguments = self.log_arguments(y, mu);
        self.deviance_from(y, mu, weight, |slot| math::ln(arguments[slot]))
    }

    /// How many logarithms the unit deviance takes, the first slots of
    /// [`Family::log_arguments`].
    #[inline]
    pub(crate) fn logs(self) -> usize {
        match self {
            Self::Binomial | Self::QuasiBinomial | Self::NegativeBinomial { .. } => 2,
            Self::Poisson | Self::QuasiPoisson | Self::Gamma => 1,
            Self::Tweedie { power } if power == 1.0 || power == 2.0 => 1,
            Self::Gaussian | Self::Tweedie { .. } => 0,
        }
    }

    /// The arguments of the logarithms the unit deviance of `y` at `mu` takes,
    /// 1 in a slot it does not use.
    #[inline]
    pub(crate) fn log_arguments(self, y: f64, mu: f64) -> [f64; 2] {
        match self {
            Self::Binomial | Self::QuasiBinomial => [y / mu, (1.0 - y) / (1.0 - mu)],
            Self::NegativeBinomial { theta } => [y.max(1.0) / mu, (y + theta) / (mu + theta)],
            Self::Poisson | Self::QuasiPoisson => [y / mu, 1.0],
            Self::Gamma => [if y == 0.0 { 1.0 } else { y / mu }, 1.0],
            Self::Tweedie { power: 1.0 } => Self::Poisson.log_arguments(y, mu),
            Self::Tweedie { power } if power == 2.0 && y == 0.0 => [mu / 0.1, 1.0],
            Self::Tweedie { power: 2.0 } => Self::Gamma.log_arguments(y, mu),
            Self::Gaussian | Self::Tweedie { .. } => [1.0, 1.0],
        }
    }

    /// The unit deviance times the prior weight, with `ln(slot)` the
    /// logarithm of slot `slot` of [`Family::log_arguments`].
    #[inline]
    pub(crate) fn deviance_from(
        self,
        y: f64,
        mu: f64,
        weight: f64,
        ln: impl Fn(usize) -> f64,
    ) -> f64 {
        match self {
            Self::Gaussian => weight * (y - mu) * (y - mu),
            Self::Binomial | Self::QuasiBinomial => {
                let event = if y > 0.0 { y * ln(0) } else { 0.0 };
                let other = if 1.0 - y > 0.0 {
                    (1.0 - y) * ln(1)
                } else {
                    0.0
                };
                2.0 * weight * (event + other)
            }
            Self::NegativeBinomial { theta } => 2.0 * weight * (y * ln(0) - (y + theta) * ln(1)),
            Self::Poisson | Self::QuasiPoisson => {
                if y > 0.0 {
                    2.0 * weight * (y * ln(0) - (y - mu))
                } else {
                    2.0 * weight * mu
                }
            }
            Self::Gamma => -2.0 * weight * (ln(0) - (y - mu) / mu),
            Self::Tweedie { power } => {
                if power == 0.0 {
                    return Self::Gaussian.deviance(y, mu, weight);
                }
                if power == 1.0 {
                    return Self::Poisson.deviance_from(y, mu, weight, ln);
                }
                if power == 2.0 {
                    if y == 0.0 {
                        return 2.0 * weight * ln(0);
                    }
                    return Self::Gamma.deviance_from(y, mu, weight, ln);
                }
                let y_term = if y > 0.0 {
                    math::pow(y, 2.0 - power) / ((1.0 - power) * (2.0 - power))
                } else {
                    0.0
                };
                2.0 * weight
                    * (y_term - y * math::pow(mu, 1.0 - power) / (1.0 - power)
                        + math::pow(mu, 2.0 - power) / (2.0 - power))
            }
        }
    }

    /// The starting mean R uses for an observation.
    pub(crate) fn start(self, y: f64, weight: f64) -> f64 {
        match self {
            Self::Gaussian | Self::Gamma => y,
            Self::Binomial | Self::QuasiBinomial => (weight * y + 0.5) / (weight + 1.0),
            Self::Poisson | Self::QuasiPoisson => y + 0.1,
            Self::NegativeBinomial { .. } => {
                if y == 0.0 {
                    1.0 / 6.0
                } else {
                    y
                }
            }
            Self::Tweedie { .. } => {
                if y == 0.0 {
                    y + 0.1
                } else {
                    y
                }
            }
        }
    }

    /// Whether `y` is a possible response.
    pub(crate) fn valid_response(self, y: f64) -> bool {
        match self {
            Self::Gaussian => y.is_finite(),
            Self::Binomial | Self::QuasiBinomial => (0.0..=1.0).contains(&y),
            Self::Poisson | Self::QuasiPoisson | Self::NegativeBinomial { .. } => {
                y.is_finite() && y >= 0.0
            }
            // Zero has probability mass for powers between 1 and 2, and at 2 it
            // enters the quasi-likelihood; above 2 its deviance is infinite.
            Self::Tweedie { power } => y.is_finite() && (y > 0.0 || (y == 0.0 && power <= 2.0)),
            Self::Gamma => y.is_finite() && y > 0.0,
        }
    }

    #[inline]
    pub(crate) fn valid_mean(self, mu: f64) -> bool {
        match self {
            Self::Gaussian => mu.is_finite(),
            Self::Binomial | Self::QuasiBinomial => mu.is_finite() && mu > 0.0 && mu < 1.0,
            Self::Poisson
            | Self::QuasiPoisson
            | Self::NegativeBinomial { .. }
            | Self::Gamma
            | Self::Tweedie { .. } => mu.is_finite() && mu > 0.0,
        }
    }

    /// The family's parameter is in its range: a Tweedie power not in
    /// `(0, 1)`, where no Tweedie distribution exists, and a finite positive
    /// negative binomial $\theta$; otherwise [`InputError::Domain`].
    pub(crate) fn check(self) -> Result<(), crate::Error> {
        let (what, value, domain, valid) = match self {
            Self::Tweedie { power } => (
                "Tweedie power",
                power,
                "finite and outside (0, 1)",
                power.is_finite() && !(power > 0.0 && power < 1.0),
            ),
            Self::NegativeBinomial { theta } => (
                "negative binomial theta",
                theta,
                "(0, inf)",
                theta.is_finite() && theta > 0.0,
            ),
            _ => return Ok(()),
        };
        if valid {
            Ok(())
        } else {
            Err(InputError::Domain {
                what,
                value,
                domain,
                row: None,
            }
            .into())
        }
    }

    /// Whether a model of this family may use `link`, as the table of the
    /// module lists.
    #[must_use]
    pub const fn supports(self, link: Link) -> bool {
        match link {
            Link::Identity | Link::Log => true,
            Link::Logit | Link::Probit | Link::Cloglog => {
                matches!(self, Self::Gaussian | Self::Binomial | Self::QuasiBinomial)
            }
        }
    }

    /// The link a model of this family takes by default: logit for the
    /// binomial families, identity for the Gaussian and log for the others.
    #[must_use]
    pub const fn canonical_link(self) -> Link {
        match self {
            Self::Binomial | Self::QuasiBinomial => Link::Logit,
            Self::Gaussian => Link::Identity,
            Self::Poisson
            | Self::QuasiPoisson
            | Self::NegativeBinomial { .. }
            | Self::Gamma
            | Self::Tweedie { .. } => Link::Log,
        }
    }

    /// `link` is one this family takes, or [`Error::Unsupported`] naming the
    /// family's canonical link.
    ///
    /// [`Error::Unsupported`]: crate::Error::Unsupported
    pub(crate) const fn check_link(self, link: Link) -> Result<(), crate::Error> {
        if self.supports(link) {
            return Ok(());
        }
        let what = match self {
            Self::Poisson | Self::QuasiPoisson => {
                "a link of a probability for a Poisson family; its links are log, the canonical one, and identity"
            }
            Self::NegativeBinomial { .. } => {
                "a link of a probability for the negative binomial family; its links are log, the canonical one, and identity"
            }
            Self::Gamma => {
                "a link of a probability for the gamma family; its links are log and identity"
            }
            _ => "a link of a probability for the Tweedie family; its links are log and identity",
        };
        Err(crate::Error::Unsupported { what })
    }

    /// Whether the dispersion is fixed at 1 rather than estimated.
    pub(crate) const fn fixed_dispersion(self) -> bool {
        matches!(
            self,
            Self::Binomial | Self::Poisson | Self::NegativeBinomial { .. }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_probit_inverse_undoes_the_link_and_stays_inside_the_unit_interval() {
        for mu in [1e-6, 0.05, 0.5, 0.9, 1.0 - 1e-9] {
            let back = Link::Probit.inverse(Link::Probit.link(mu));
            assert!((back - mu).abs() <= 1e-13 * mu.max(1e-3), "{mu}: {back}");
        }
        // The bound is the quantile at EPS, so the end values are EPS up to the
        // rounding of the quantile and the distribution function.
        assert!((Link::Probit.inverse(40.0) - (1.0 - EPS)).abs() <= EPS);
        assert!((Link::Probit.inverse(-40.0) - EPS).abs() <= 1e-14 * EPS);
        assert_eq!(Link::Probit.derivative(40.0), EPS);
        let h = 1e-6;
        let numeric = (Link::Probit.inverse(0.3 + h) - Link::Probit.inverse(0.3 - h)) / (2.0 * h);
        assert!((numeric - Link::Probit.derivative(0.3)).abs() < 1e-9);
    }

    #[test]
    fn the_cloglog_inverse_undoes_the_link_and_stays_inside_the_unit_interval() {
        for mu in [1e-6, 0.05, 0.5, 0.9, 1.0 - 1e-9] {
            let back = Link::Cloglog.inverse(Link::Cloglog.link(mu));
            assert!((back - mu).abs() <= 1e-14 * mu.max(1e-3), "{mu}: {back}");
        }
        assert_eq!(Link::Cloglog.inverse(800.0), 1.0 - EPS);
        assert_eq!(Link::Cloglog.inverse(-800.0), EPS);
        assert_eq!(Link::Cloglog.derivative(800.0), EPS);
        let h = 1e-6;
        let numeric = (Link::Cloglog.inverse(0.3 + h) - Link::Cloglog.inverse(0.3 - h)) / (2.0 * h);
        assert!((numeric - Link::Cloglog.derivative(0.3)).abs() < 1e-9);
    }

    #[test]
    fn the_mean_and_derivative_together_have_the_bits_of_the_two_calls() {
        let mut grid = vec![
            0.0,
            -0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            THRESHOLD,
            -THRESHOLD,
            THRESHOLD + 1e-12,
            -THRESHOLD - 1e-12,
            CLOGLOG_ETA_CAP,
            800.0,
            -800.0,
        ];
        grid.extend((-400..400).map(|k| f64::from(k) * 0.173));
        for link in [
            Link::Identity,
            Link::Log,
            Link::Logit,
            Link::Cloglog,
            Link::Probit,
        ] {
            for &eta in &grid {
                let (mu, derivative) = link.inverse_and_derivative(eta);
                assert_eq!(mu.to_bits(), link.inverse(eta).to_bits(), "{link:?} {eta}");
                assert_eq!(
                    derivative.to_bits(),
                    link.derivative(eta).to_bits(),
                    "{link:?} {eta}"
                );
            }
        }
    }
}
