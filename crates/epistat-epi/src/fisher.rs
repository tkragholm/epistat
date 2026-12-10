//! Fisher's exact test of a 2 x 2 table, the conditional maximum likelihood
//! estimate of the odds ratio and its exact interval, as R's `fisher.test`.
//!
//! # Method
//!
//! Given the margins of the table, the number of exposed cases $a$ follows
//! Fisher's noncentral hypergeometric distribution with the odds ratio $\psi$
//! of the table: with $m = a + c$ cases, $n = b + d$ non-cases and
//! $k = a + b$ exposed,
//!
//! $$
//! \Pr(a = x; \psi) = \frac{\binom{m}{x} \binom{n}{k - x} \psi^x}{\sum_j \binom{m}{j} \binom{n}{k - j} \psi^j}
//! $$
//!
//! over the support $\max(0, k - n) \le x \le \min(k, m)$ \[1\], formed by
//! `epistat_stats::dist::hypergeometric::Noncentral`. Under the null odds
//! ratio $\psi_0$, 1 unless asked otherwise, the p-value is
//!
//! $$
//! \begin{aligned}
//! \text{less:} &\quad \Pr(a \le x; \psi_0), \cr
//! \text{greater:} &\quad \Pr(a \ge x; \psi_0), \cr
//! \text{two-sided:} &\quad \sum_{j :\thinspace \Pr(a = j; \psi_0) \le \Pr(a = x; \psi_0) (1 + 10^{-7})} \Pr(a = j; \psi_0),
//! \end{aligned}
//! $$
//!
//! the two-sided rule summing the outcomes no more likely than the one
//! observed, within the relative tolerance `1e-7` that R allows for their
//! rounding. At $\psi_0 = 1$ the one-sided tails are those of the central
//! hypergeometric distribution, as R takes them.
//!
//! The conditional maximum likelihood estimate of the odds ratio is the $\psi$
//! at which the mean of the distribution equals the observed count,
//! $\mathbb{E}(a; \psi) = x$, and the central interval at level $1 - \alpha$
//! has the limits
//!
//! $$
//! \text{lower:} \quad \Pr(a \ge x; \psi_L) = \alpha / 2, \qquad
//! \text{upper:} \quad \Pr(a \le x; \psi_U) = \alpha / 2,
//! $$
//!
//! with $\alpha$ in place of $\alpha / 2$ for the single limit of a one-sided
//! alternative \[2\]. The interval is exact, inverting the two one-sided
//! tests; the estimate has no standard error. Each side is monotone in
//! $\theta = \log \psi$, and its root is found on $\theta$ to within `1e-12`
//! by Newton's method inside a bracket doubled from $[-1, 1]$, halving the
//! bracket where a Newton step would leave it. R's `fisher.test` finds the
//! same roots by `uniroot` at its default tolerance, about `1.2e-4` in $\psi$
//! when $\psi \lt 1$ and in $1 / \psi$ otherwise, so its estimates and limits differ
//! from these in about the fourth significant digit.
//!
//! When $x$ is the smallest value of the support the estimate is 0 and the
//! lower limit 0; when it is the largest, the estimate is infinite and the
//! upper limit infinite. The log odds ratio is infinite either way, and the
//! estimate is then `None`, where R reports 0 or `Inf`. An infinite limit is
//! `f64::INFINITY`.
//!
//! # References
//!
//! 1. Fisher RA. On the interpretation of $\chi^2$ from contingency tables, and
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

use epistat_core::{InputError, Interval, Level, Table, Test};
use epistat_kernels::math;
use epistat_stats::dist::Hypergeometric;
pub use epistat_stats::ttest::Alternative;

use crate::conditional::Conditional;
use crate::{Counts2x2, Error};

/// R's relative tolerance on the point probability of the observed table
/// when the two-sided p-value collects the outcomes no more likely.
const REL_ERR: f64 = 1.0 + 1e-7;

epistat_core::spec! {
    /// Fisher's exact test of a 2 x 2 table, as R's `fisher.test`.
    ///
    /// ```
    /// use epistat_epi::Counts2x2;
    /// use epistat_epi::fisher::Fisher;
    ///
    /// let table = Counts2x2 {
    ///     exposed_cases: 3.0,
    ///     exposed_noncases: 41.0,
    ///     unexposed_cases: 9.0,
    ///     unexposed_noncases: 27.0,
    /// };
    /// let result = Fisher::new().test(&table)?;
    /// assert!((result.p_value() - 0.030_079_159_175_167).abs() < 1e-12);
    /// assert!((result.odds_ratio().unwrap() - 0.223_720_366).abs() < 1e-8);
    /// # Ok::<(), epistat_epi::Error>(())
    /// ```
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub struct Fisher {
        optional {
            /// The alternative hypothesis. Default two-sided.
            alternative / get_alternative: Alternative = Alternative::TwoSided, r "alternative";
            /// The level of the interval. Default 95%.
            level / get_level: Level = Level::P95, r "conf.level";
            /// The odds ratio under the null hypothesis, in `[0, inf]`.
            /// Default 1.
            null_odds_ratio / get_null_odds_ratio: f64 = 1.0, r "or";
        }
    }
}

impl Default for Fisher {
    fn default() -> Self {
        Self::new()
    }
}

/// The result of [`Fisher::test`]: the test, the conditional maximum
/// likelihood estimate of the odds ratio and its exact interval.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FisherTest {
    test: Test,
    odds_ratio: Option<f64>,
    interval: Interval,
    alternative: Alternative,
    null_odds_ratio: f64,
}

impl FisherTest {
    /// The test of the alternative asked for, on the exact distribution,
    /// with the exposed cases as the statistic.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The p-value of the alternative asked for.
    #[must_use]
    pub fn p_value(&self) -> f64 {
        self.test.p_value().unwrap_or(f64::NAN)
    }

    /// The conditional maximum likelihood estimate of the odds ratio, `None`
    /// when it is 0 or infinite.
    #[must_use]
    pub const fn odds_ratio(&self) -> Option<f64> {
        self.odds_ratio
    }

    /// The exact interval of the odds ratio: central for a two-sided
    /// alternative, from 0 for `Less` and to infinity for `Greater`.
    #[must_use]
    pub const fn interval(&self) -> &Interval {
        &self.interval
    }

    /// The alternative tested.
    #[must_use]
    pub const fn alternative(&self) -> Alternative {
        self.alternative
    }

    /// The null odds ratio tested.
    #[must_use]
    pub const fn null_odds_ratio(&self) -> f64 {
        self.null_odds_ratio
    }
}

impl AsRef<Test> for FisherTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for FisherTest {
    /// The p-value, the estimate and the interval, as R prints them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Fisher's exact test")?;
        writeln!(f, "p-value = {:.4}", self.p_value())?;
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

impl Fisher {
    /// Fisher's exact test of `table`, the conditional maximum likelihood
    /// estimate of its odds ratio and the exact interval, as R's
    /// `fisher.test(matrix(c(a, c, b, d), 2))` with these options.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a cell that is negative, not finite or not a
    /// whole number, a null odds ratio that is negative or NaN, or margins
    /// above $2^{53}$.
    pub fn test(&self, table: &Counts2x2) -> Result<FisherTest, Error> {
        fisher_test(table, self)
    }

    /// [`test`](Self::test) of the table of `data`, one row per person: the
    /// binary column `exposure` and the binary column `case`, each a bool
    /// column or 0 and 1.
    ///
    /// # Errors
    ///
    /// As [`test`](Self::test), and [`Error::Input`] for a column that is
    /// missing, not binary or null.
    pub fn test_table(
        &self,
        data: &Table<'_>,
        exposure: &str,
        case: &str,
    ) -> Result<FisherTest, Error> {
        self.test(&Counts2x2::from_table(data, exposure, case)?)
    }
}

fn fisher_test(table: &Counts2x2, options: &Fisher) -> Result<FisherTest, Error> {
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
    // The central weights are formed once and tilted to the null.
    let central = urn.noncentral(1.0).map_err(from_stats)?;
    let central_one = psi0 == 1.0;
    let null = if central_one {
        central.clone()
    } else {
        central
            .with_log_odds_ratio(math::ln(psi0))
            .map_err(from_stats)?
    };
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
    let conditional = Conditional::new(central.tilted().clone(), x);
    let alpha = options.level.alpha_value();
    let lower = |alpha| conditional.lower(alpha).map(math::exp);
    let upper = |alpha| conditional.upper(alpha).map(math::exp);
    let (lower, upper) = match options.alternative {
        Alternative::TwoSided => (lower(alpha / 2.0), upper(alpha / 2.0)),
        Alternative::Less => (Ok(0.0), upper(alpha)),
        Alternative::Greater => (lower(alpha), Ok(f64::INFINITY)),
    };
    let estimate = conditional.estimate().map_err(|_| NO_ROOT)?;
    Ok(FisherTest {
        test: Test::exact(Some(x), Some(p_value)),
        odds_ratio: estimate.map(math::exp),
        interval: Interval::new(
            Some(lower.map_err(|_| NO_ROOT)?),
            Some(upper.map_err(|_| NO_ROOT)?),
            options.level,
        ),
        alternative: options.alternative,
        null_odds_ratio: psi0,
    })
}
