//! Fisher's exact test of a 2 x 2 table, the conditional maximum likelihood
//! estimate of the odds ratio and its exact interval, as R's `fisher.test`.
//!
//! # Method
//!
//! Given the margins of the table, the number of exposed cases `a` follows
//! Fisher's noncentral hypergeometric distribution with the odds ratio `ψ`
//! of the table: with `m = a + c` cases, `n = b + d` non-cases and
//! `k = a + b` exposed,
//!
//! ```text
//! P(a = x; ψ) = C(m, x) C(n, k - x) ψ^x / Σ_j C(m, j) C(n, k - j) ψ^j
//! ```
//!
//! over the support `max(0, k - n) <= x <= min(k, m)` \[1\], formed by
//! `epistat_stats::dist::hypergeometric::Noncentral`. Under the null odds
//! ratio `ψ0`, 1 unless asked otherwise, the p-value is
//!
//! ```text
//! less        P(a <= x; ψ0)
//! greater     P(a >= x; ψ0)
//! two-sided   Σ P(a = j; ψ0) over the j with P(a = j; ψ0) <= P(a = x; ψ0) (1 + 1e-7)
//! ```
//!
//! the two-sided rule summing the outcomes no more likely than the one
//! observed, within the relative tolerance `1e-7` that R allows for their
//! rounding. At `ψ0 = 1` the one-sided tails are those of the central
//! hypergeometric distribution, as R takes them.
//!
//! The conditional maximum likelihood estimate of the odds ratio is the `ψ`
//! at which the mean of the distribution equals the observed count,
//! `E(a; ψ) = x`, and the central interval at level `1 - α` has the limits
//!
//! ```text
//! lower:  P(a >= x; ψ_L) = α / 2,        upper:  P(a <= x; ψ_U) = α / 2,
//! ```
//!
//! with `α` in place of `α / 2` for the single limit of a one-sided
//! alternative \[2\]. Each side is monotone in `θ = ln ψ`, and its root is
//! found by ITP (`epistat_optim::root::itp`) on `θ` to within `1e-12`,
//! after doubling a bracket from `[-1, 1]`. R's `fisher.test` finds the
//! same roots by `uniroot` at its default tolerance, about `1.2e-4` in `ψ`
//! when `ψ < 1` and in `1 / ψ` otherwise, so its estimates and limits differ
//! from these in about the fourth significant digit.
//!
//! When `x` is the smallest value of the support the estimate is 0 and the
//! lower limit 0; when it is the largest, the estimate is infinite and the
//! upper limit infinite. The log odds ratio is infinite either way, and the
//! estimate is then `None`, where R reports 0 or `Inf`. An infinite limit is
//! `f64::INFINITY`.
//!
//! # References
//!
//! 1. Fisher RA. On the interpretation of χ² from contingency tables, and
//!    the calculation of P. J R Stat Soc. 1922;85(1):87-94.
//! 2. Agresti A. Categorical Data Analysis. 3rd ed. Hoboken: Wiley; 2013.
//!    Section 16.6.
//! 3. R Core Team. Fisher's exact test for count data: `fisher.test`. Help
//!    page of the stats package of R.

#![expect(
    clippy::float_cmp,
    reason = "counts and the ends of the support are integers, compared exactly"
)]

use core::fmt;

use epistat_core::{Extensible, InputError, Interval, Level, Reference, Test};
use epistat_optim::root::{Itp, itp};
use epistat_stats::dist::Hypergeometric;
use epistat_stats::dist::hypergeometric::Noncentral;

use crate::{Counts2x2, Error};

/// R's relative tolerance on the point probability of the observed table
/// when the two-sided p-value collects the outcomes no more likely.
const REL_ERR: f64 = 1.0 + 1e-7;

/// The tolerance on `θ = ln ψ` to which an estimate or a limit is found.
const THETA_TOLERANCE: f64 = 1e-12;

/// The alternative hypothesis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Alternative {
    /// The odds ratio differs from the null value.
    #[default]
    TwoSided,
    /// The odds ratio is below the null value.
    Less,
    /// The odds ratio is above the null value.
    Greater,
}

/// The options of [`fisher_test`], R's `alternative`, `conf.level` and `or`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FisherOptions {
    /// The alternative hypothesis, two-sided by default.
    pub alternative: Alternative,
    /// The level of the interval, 0.95 by default.
    pub level: Level,
    /// The odds ratio under the null hypothesis, 1 by default.
    pub null_odds_ratio: f64,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

impl Default for FisherOptions {
    fn default() -> Self {
        Self {
            alternative: Alternative::TwoSided,
            level: Level::P95,
            null_odds_ratio: 1.0,
            _extensible: Extensible::NEW,
        }
    }
}

/// The result of [`fisher_test`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FisherTest {
    /// The p-value of the alternative asked for.
    pub p_value: f64,
    /// The conditional maximum likelihood estimate of the odds ratio, `None`
    /// when it is 0 or infinite.
    pub odds_ratio: Option<f64>,
    /// The exact interval of the odds ratio: central for a two-sided
    /// alternative, from 0 for `Less` and to infinity for `Greater`.
    pub interval: Interval,
    /// The alternative tested.
    pub alternative: Alternative,
    /// The null odds ratio tested.
    pub null_odds_ratio: f64,
}

impl FisherTest {
    /// The p-value as a [`Test`] on the exact reference, with the exposed
    /// cases as the statistic.
    #[must_use]
    pub const fn test(&self, exposed_cases: f64) -> Test {
        Test::new(
            Some(exposed_cases),
            None,
            Some(self.p_value),
            Reference::Exact,
        )
    }
}

impl fmt::Display for FisherTest {
    /// The p-value, the estimate and the interval, as R prints them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Fisher's exact test")?;
        writeln!(f, "p-value = {:.4}", self.p_value)?;
        let limit = |v: Option<f64>| v.map_or_else(|| "NA".into(), |v| format!("{v:.4}"));
        writeln!(
            f,
            "{} percent confidence interval: {} {}",
            100.0 * self.interval.level.confidence_value(),
            limit(self.interval.lower),
            limit(self.interval.upper)
        )?;
        write!(f, "odds ratio: {}", limit(self.odds_ratio))
    }
}

/// The counts of the table, which must be whole numbers.
fn whole(what: &'static str, value: f64) -> Result<u64, Error> {
    crate::error::count(what, value, None)?;
    if value.fract() != 0.0 || value > 9_007_199_254_740_992.0 {
        return Err(InputError::Domain {
            what,
            value,
            domain: "a whole number up to 2^53",
            row: None,
        }
        .into());
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a whole number from 0 to 2^53"
    )]
    Ok(value as u64)
}

/// The noncentral distribution of the exposed cases and the observed count.
struct Conditional {
    central: Noncentral,
    x: f64,
    lo: f64,
    hi: f64,
}

/// The largest `|θ|` a bracket may reach before the search gives up; the
/// weights `exp(θ x)` of a support of whole numbers have put all their mass
/// on one end of it long before.
const THETA_LIMIT: f64 = 1_048_576.0;

/// The error of a search that found no root, which the monotone tails of a
/// support with at least two points always have.
const NO_ROOT: Error = Error::Invalid {
    what: "table",
    rule: "no odds ratio solves the equation for these margins",
};

/// The error of a distribution built from checked counts: its input errors
/// are this crate's, and it has no other.
fn from_stats(error: epistat_stats::Error) -> Error {
    match error {
        epistat_stats::Error::Input(error) => Error::Input(error),
        _ => NO_ROOT,
    }
}

impl Conditional {
    /// `value` of the distribution at log odds ratio `theta`, NaN for a NaN
    /// `theta`.
    fn at(&self, theta: f64, value: impl Fn(&Noncentral) -> f64) -> f64 {
        self.central
            .with_log_odds_ratio(theta)
            .map_or(f64::NAN, |d| value(&d))
    }

    /// The root in `θ` of `f`, increasing in `θ`, by ITP after doubling a
    /// bracket from `[-1, 1]` until `f` changes sign.
    fn root(f: impl Fn(f64) -> f64) -> Result<f64, Error> {
        let (mut lower, mut upper) = (-1.0, 1.0);
        while f(lower) > 0.0 {
            lower *= 2.0;
            if lower < -THETA_LIMIT {
                return Err(NO_ROOT);
            }
        }
        while f(upper) < 0.0 {
            upper *= 2.0;
            if upper > THETA_LIMIT {
                return Err(NO_ROOT);
            }
        }
        let options = Itp {
            tolerance: THETA_TOLERANCE,
            ..Itp::default()
        };
        itp(f, lower, upper, &options)
            .map(|root| root.x)
            .map_err(|_| NO_ROOT)
    }

    /// The conditional maximum likelihood estimate of `θ`, `None` at an end
    /// of the support.
    fn estimate(&self) -> Result<Option<f64>, Error> {
        if self.x == self.lo || self.x == self.hi {
            return Ok(None);
        }
        Self::root(|theta| self.at(theta, Noncentral::mean) - self.x).map(Some)
    }

    /// The lower limit of `ψ` at tail probability `alpha`.
    fn lower(&self, alpha: f64) -> Result<f64, Error> {
        if self.x == self.lo {
            return Ok(0.0);
        }
        Self::root(|theta| self.at(theta, |d| d.sf(self.x - 1.0)) - alpha).map(f64::exp)
    }

    /// The upper limit of `ψ` at tail probability `alpha`.
    fn upper(&self, alpha: f64) -> Result<f64, Error> {
        if self.x == self.hi {
            return Ok(f64::INFINITY);
        }
        Self::root(|theta| alpha - self.at(theta, |d| d.cdf(self.x))).map(f64::exp)
    }
}

/// Fisher's exact test of `table`, the conditional maximum likelihood
/// estimate of its odds ratio and the exact interval, as R's
/// `fisher.test(matrix(c(a, c, b, d), 2))` with the options given.
///
/// ```
/// use epistat_epi::Counts2x2;
/// use epistat_epi::fisher::{FisherOptions, fisher_test};
///
/// let table = Counts2x2 {
///     exposed_cases: 3.0,
///     exposed_noncases: 41.0,
///     unexposed_cases: 9.0,
///     unexposed_noncases: 27.0,
/// };
/// let result = fisher_test(&table, &FisherOptions::default())?;
/// assert!((result.p_value - 0.030_079_159_175_167).abs() < 1e-12);
/// assert!((result.odds_ratio.unwrap() - 0.223_720_366).abs() < 1e-8);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for a cell that is negative, not finite or not a whole
/// number, a null odds ratio that is negative or NaN, or margins above
/// `2^53`.
pub fn fisher_test(table: &Counts2x2, options: &FisherOptions) -> Result<FisherTest, Error> {
    let a = whole("exposed_cases", table.exposed_cases)?;
    let b = whole("exposed_noncases", table.exposed_noncases)?;
    let c = whole("unexposed_cases", table.unexposed_cases)?;
    let d = whole("unexposed_noncases", table.unexposed_noncases)?;
    let psi0 = options.null_odds_ratio;
    if psi0.is_nan() || psi0 < 0.0 {
        return Err(InputError::Domain {
            what: "null_odds_ratio",
            value: psi0,
            domain: "[0, inf]",
            row: None,
        }
        .into());
    }
    let sum = |u: u64, v: u64| {
        u.checked_add(v).ok_or(InputError::TooLarge {
            what: "table total",
            limit: u64::MAX,
            found: u64::MAX,
        })
    };
    let urn = Hypergeometric::new(sum(a, c)?, sum(b, d)?, sum(a, b)?).map_err(from_stats)?;
    let (lo, hi) = urn.support();
    let x = table.exposed_cases;
    let null = urn.noncentral(psi0).map_err(from_stats)?;
    let central_one = psi0 == 1.0;
    let p_value = match options.alternative {
        Alternative::Less if central_one => urn.cdf(x),
        Alternative::Less => null.cdf(x),
        Alternative::Greater if central_one => urn.sf(x - 1.0),
        Alternative::Greater => null.sf(x - 1.0),
        Alternative::TwoSided => {
            if psi0 == 0.0 {
                f64::from(u8::from(x == lo))
            } else if psi0 == f64::INFINITY {
                f64::from(u8::from(x == hi))
            } else {
                let probabilities = null.probabilities();
                let observed = null.pmf(x) * REL_ERR;
                probabilities
                    .iter()
                    .filter(|&&p| p <= observed)
                    .sum::<f64>()
            }
        }
    }
    .clamp(0.0, 1.0);
    let conditional = Conditional {
        central: urn.noncentral(1.0).map_err(from_stats)?,
        x,
        lo,
        hi,
    };
    let alpha = options.level.alpha_value();
    let (lower, upper) = match options.alternative {
        Alternative::TwoSided => (
            conditional.lower(alpha / 2.0)?,
            conditional.upper(alpha / 2.0)?,
        ),
        Alternative::Less => (0.0, conditional.upper(alpha)?),
        Alternative::Greater => (conditional.lower(alpha)?, f64::INFINITY),
    };
    Ok(FisherTest {
        p_value,
        odds_ratio: conditional.estimate()?.map(f64::exp),
        interval: Interval::new(Some(lower), Some(upper), options.level),
        alternative: options.alternative,
        null_odds_ratio: psi0,
    })
}
