//! Cameron and Trivedi's regression-based test of overdispersion in a
//! Poisson model, as `AER::dispersiontest`.
//!
//! # Method
//!
//! Under the Poisson model $\mathbb{E}\big((y - \mu)^2 - y\big) = 0$. Against
//! the alternative $\operatorname{Var}(y) = \mu + \alpha g(\mu)$ the auxiliary
//! variable
//!
//! $$
//! a_i = \frac{(y_i - \mu_i)^2 - y_i}{\mu_i}
//! $$
//!
//! has mean $\alpha g(\mu_i) / \mu_i$, and the test is the t statistic of the
//! slope of the least-squares regression of $a$ on $g(\mu)/\mu$ without an
//! intercept \[1\]. With $x_i = g(\mu_i)/\mu_i$ and $m$ rows,
//!
//! $$
//! \hat\alpha = \frac{\sum_i x_i a_i}{\sum_i x_i^2}, \qquad
//! s^2 = \frac{\sum_i (a_i - \hat\alpha x_i)^2}{m - 1}, \qquad
//! z = \frac{\hat\alpha}{s / \sqrt{\sum_i x_i^2}}.
//! $$
//!
//! [`Trafo::Linear`] is $g(\mu) = \mu$, NB1, a variance $(1 + \alpha) \mu$;
//! [`Trafo::Quadratic`] is $g(\mu) = \mu^2$, NB2, the variance of the negative
//! binomial $\mu + \alpha \mu^2$. [`Trafo::None`] tests the dispersion $\phi$
//! of the quasi-Poisson variance $\phi \mu$, with
//! $z = \sqrt{m} \thinspace \bar a / \operatorname{sd}(a)$, $\operatorname{sd}$ with
//! divisor $m - 1$, and the estimate $\hat\phi = 1 + \bar a$, as
//! `trafo = NULL`. The statistic is referred to the standard normal,
//! one-sided against overdispersion by default.
//!
//! The means are the fitted means, the offset included. The rows of prior
//! weight 0, which did not enter the fit, are left out; AER keeps them. The
//! other prior weights enter the fit only, as in AER, whose auxiliary
//! regression is unweighted.
//!
//! # References
//!
//! 1. Cameron AC, Trivedi PK. Regression-based tests for overdispersion in
//!    the Poisson model. J Econom. 1990;46(3):347-64.
//! 2. Kleiber C, Zeileis A. Applied Econometrics with R. New York: Springer;
//!    2008. Section 5.3.

use core::fmt;

use epistat_core::{Table, Test, WeightKind};
use epistat_stats::dist::normal;

use crate::{Error, Family, GlmData, GlmFit};

/// The form of the alternative variance of [`Overdispersion`], AER's
/// `trafo`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Trafo {
    /// The quasi-Poisson variance $\phi \mu$, AER's `trafo = NULL`.
    #[default]
    None,
    /// $\mu + \alpha \mu$, NB1, AER's `trafo = 1`.
    Linear,
    /// $\mu + \alpha \mu^2$, NB2, AER's `trafo = 2`.
    Quadratic,
}

/// The alternative hypothesis of a one-parameter test: for
/// [`Overdispersion`], `Greater` is overdispersion and `Less`
/// underdispersion.
pub use epistat_stats::ttest::Alternative;

epistat_core::spec! {
    /// Cameron and Trivedi's test of a Poisson fit for over- or
    /// underdispersion, as `AER::dispersiontest(fit, trafo, alternative)`;
    /// see the [module](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_glm::overdispersion::{Overdispersion, Trafo};
    /// use epistat_glm::{Family, Glm, Link};
    /// use epistat_linalg::design::Terms;
    ///
    /// let data = Table::builder()
    ///     .col("x", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    ///     .col("y", &[0.0, 4.0, 1.0, 7.0, 2.0, 12.0, 3.0, 15.0])
    ///     .build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log)
    ///     .outcome("y")
    ///     .terms(Terms::new().numeric("x"))
    ///     .fit(&data)?;
    /// let test = Overdispersion::new().trafo(Trafo::Quadratic).test(&fit, &data)?;
    /// assert!(test.estimate() > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Overdispersion {
        optional {
            /// The form of the alternative variance.
            trafo / get_trafo: Trafo = Trafo::None, r "trafo";
            /// The alternative hypothesis: [`Alternative::Greater`] is
            /// overdispersion, AER's default.
            alternative / get_alternative: Alternative = Alternative::Greater, r "alternative";
        }
    }
}

impl Default for Overdispersion {
    fn default() -> Self {
        Self::new()
    }
}

/// The result of [`Overdispersion::test`]: the estimate and its test.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispersionTest {
    estimate: f64,
    test: Test,
}

impl DispersionTest {
    /// $\hat\alpha$, or the dispersion $\hat\phi = 1 + \bar a$ for [`Trafo::None`].
    #[must_use]
    pub const fn estimate(&self) -> f64 {
        self.estimate
    }

    /// The z statistic and its p-value under the alternative asked for.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }
}

impl AsRef<Test> for DispersionTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for DispersionTest {
    /// `z = 2.10, p = 0.018` and the estimate on the next line.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.test)?;
        write!(f, "estimate: {:.4}", self.estimate)
    }
}

impl Overdispersion {
    /// Tests the Poisson fit `fit` made from `data` by [`Glm::fit`](crate::Glm::fit).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table, and
    /// [`Error::Input`] and [`Error::OtherData`] when `data` is not its
    /// table; and the errors of
    /// [`engine::dispersion_test`](crate::engine::dispersion_test).
    pub fn test(&self, fit: &GlmFit, data: &Table<'_>) -> Result<DispersionTest, Error> {
        fit.on_table(data, |view| self.test_data(fit, view))
    }

    /// The test of `fit` on the engine view of its data; see
    /// [`engine::dispersion_test`](crate::engine::dispersion_test).
    pub(crate) fn test_data(
        &self,
        fit: &GlmFit,
        data: &GlmData<'_>,
    ) -> Result<DispersionTest, Error> {
        let (trafo, alternative) = (self.trafo, self.alternative);
        if fit.family() != Family::Poisson {
            return Err(Error::Unsupported {
                what: "a dispersion test of a fit that is not Poisson",
            });
        }
        if data.weight_kind() != WeightKind::Prior {
            return Err(Error::Unsupported {
                what: "a dispersion test under frequency or sampling weights",
            });
        }
        fit.check_data(data)?;
        let y = data.y();
        let rows: Vec<usize> = (0..y.len())
            .filter(|&i| data.weights().is_none_or(|w| w[i] > 0.0))
            .collect();
        let m = rows.len() as f64;
        if rows.len() < 2 {
            return Err(Error::Undefined("two rows of positive weight"));
        }
        let aux: Vec<f64> = rows
            .iter()
            .map(|&i| {
                let (yi, mu) = (y[i], fit.fitted[i]);
                ((yi - mu) * (yi - mu) - yi) / mu
            })
            .collect();
        let (estimate, statistic) = match trafo {
            Trafo::None => {
                let mean = aux.iter().sum::<f64>() / m;
                let variance = aux.iter().map(|a| (a - mean) * (a - mean)).sum::<f64>() / (m - 1.0);
                (1.0 + mean, m.sqrt() * mean / variance.sqrt())
            }
            Trafo::Linear | Trafo::Quadratic => {
                let x: Vec<f64> = rows
                    .iter()
                    .map(|&i| match trafo {
                        Trafo::Quadratic => fit.fitted[i],
                        _ => 1.0,
                    })
                    .collect();
                let sxx: f64 = x.iter().map(|v| v * v).sum();
                let sxa: f64 = x.iter().zip(&aux).map(|(v, a)| v * a).sum();
                let alpha = sxa / sxx;
                let rss: f64 = x
                    .iter()
                    .zip(&aux)
                    .map(|(v, a)| (a - alpha * v) * (a - alpha * v))
                    .sum();
                let se = (rss / (m - 1.0)).sqrt() / sxx.sqrt();
                (alpha, alpha / se)
            }
        };
        if !statistic.is_finite() {
            return Err(Error::Undefined("auxiliary values with spread"));
        }
        let p = match alternative {
            Alternative::Greater => normal::sf(statistic),
            Alternative::Less => normal::cdf(statistic),
            Alternative::TwoSided => 2.0 * normal::sf(statistic.abs()),
        };
        Ok(DispersionTest {
            estimate,
            test: Test::normal(Some(statistic), Some(p)),
        })
    }
}
