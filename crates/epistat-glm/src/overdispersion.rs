//! Cameron and Trivedi's regression-based test of overdispersion in a
//! Poisson model, as `AER::dispersiontest`.
//!
//! # Method
//!
//! Under the Poisson model `E[(y - μ)² - y] = 0`. Against the alternative
//! `Var(y) = μ + α g(μ)` the auxiliary variable
//!
//! ```text
//! a_i = ((y_i - μ_i)² - y_i) / μ_i
//! ```
//!
//! has mean `α g(μ_i) / μ_i`, and the test is the t statistic of the slope
//! of the least-squares regression of `a` on `g(μ)/μ` without an intercept
//! \[1\]. With `x_i = g(μ_i)/μ_i` and `m` rows,
//!
//! ```text
//! α̂ = Σ x a / Σ x²,   s² = Σ (a - α̂ x)² / (m - 1),   z = α̂ / (s / sqrt(Σ x²))
//! ```
//!
//! [`Trafo::Linear`] is `g(μ) = μ`, NB1, a variance `(1 + α) μ`;
//! [`Trafo::Quadratic`] is `g(μ) = μ²`, NB2, the variance of the negative
//! binomial `μ + α μ²`. [`Trafo::None`] tests the dispersion `φ` of the
//! quasi-Poisson variance `φ μ`, with `z = sqrt(m) ā / sd(a)` and the
//! estimate `φ̂ = 1 + ā`, as `trafo = NULL`. The statistic is referred to the
//! standard normal, one-sided against overdispersion by default.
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

use epistat_core::{Test, WeightKind};
use epistat_stats::dist::normal;

use crate::{Error, Family, Fit, GlmData};

/// The form of the alternative variance of [`dispersion_test`], AER's
/// `trafo`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trafo {
    /// The quasi-Poisson variance `φ μ`, AER's `trafo = NULL`.
    None,
    /// `μ + α μ`, NB1, AER's `trafo = 1`.
    Linear,
    /// `μ + α μ²`, NB2, AER's `trafo = 2`.
    Quadratic,
}

/// The alternative hypothesis of a one-parameter test.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alternative {
    /// The parameter is above its null value: overdispersion.
    Greater,
    /// The parameter differs from its null value.
    TwoSided,
    /// The parameter is below its null value: underdispersion.
    Less,
}

/// The result of [`dispersion_test`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispersionTest {
    /// `α̂`, or the dispersion `φ̂ = 1 + ā` for [`Trafo::None`].
    pub estimate: f64,
    /// The z statistic and its p-value under the alternative asked for.
    pub test: Test,
}

/// Tests the Poisson fit `fit` of `data` for over- or underdispersion, as
/// `AER::dispersiontest(fit, trafo, alternative)`; see the [module](self).
///
/// ```
/// use epistat_glm::overdispersion::{Alternative, Trafo, dispersion_test};
/// use epistat_glm::{Family, Glm, GlmData, Link, from_columns};
///
/// let x = from_columns(&[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], true)?;
/// let y = [0.0, 4.0, 1.0, 7.0, 2.0, 12.0, 3.0, 15.0];
/// let data = GlmData::builder(x.as_ref(), &y).build()?;
/// let fit = Glm::new(Family::Poisson, Link::Log).fit(&data)?;
/// let test = dispersion_test(&fit, &data, Trafo::Quadratic, Alternative::Greater)?;
/// assert!(test.estimate > 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data of
/// the fit, [`Error::Unsupported`] for a fit that is not of the Poisson
/// family or weights that are not prior weights, and [`Error::Undefined`]
/// with fewer than two rows of positive weight or auxiliary values without
/// spread.
pub fn dispersion_test(
    fit: &Fit,
    data: &GlmData<'_>,
    trafo: Trafo,
    alternative: Alternative,
) -> Result<DispersionTest, Error> {
    if fit.model().family != Family::Poisson {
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
