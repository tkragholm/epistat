//! The hypergeometric distribution, and Fisher's noncentral hypergeometric
//! distribution.
//!
//! $X$ is the number of successes among $k$ items drawn without replacement
//! from an urn of $m$ successes and $n$ failures, R's `dhyper(x, m, n, k)`.
//! Its support is $\max(0, k - n) \le x \le \min(k, m)$.
//!
//! # Algorithm
//!
//! The point probability is Loader's \[1\] product of three binomial point
//! probabilities at the common $p = k / (m + n)$,
//!
//! $$
//! \Pr(X = x) = \frac{b(x; m, p) \thinspace b(k - x; n, p)}{b(k; m + n, p)},
//! $$
//!
//! each from the saddle-point form of `binomial::pmf`, which keeps its
//! relative accuracy where the binomial coefficients overflow. The terms of
//! the support satisfy
//!
//! $$
//! r_j = \frac{\Pr(X = j - 1)}{\Pr(X = j)} = \frac{j (n - k + j)}{(m - j + 1)(k - j + 1)},
//! $$
//!
//! so the lower tail is $\Pr(X \le x) = \Pr(X = x) (1 + r_x + r_x r_{x-1} + \dots)$,
//! summed down the support until a term falls below machine epsilon times
//! the sum. When $x$ is above the mean $k m / (m + n)$ the series would be
//! long and its tail is the complement, so the upper tail is formed instead
//! as the lower tail of the failures drawn: $\Pr(X > x) = \Pr(Y \le k - x - 1)$
//! for $Y = k - X$, hypergeometric with $m$ and $n$ exchanged. Each tail is
//! then accurate to a few units in the last place of the point probability,
//! and the other is its complement. This is the method of R's `phyper`.
//!
//! The quantile is the smallest $x$ of the support with
//! $\Pr(X \le x) \ge q (1 - 1000 \epsilon)$, R's rule for `qhyper`, found by doubling
//! steps and bisection over the support; [`isf`] compares the upper tail
//! with $q (1 + 1000 \epsilon)$ in the same way.
//!
//! Fisher's noncentral hypergeometric distribution with odds ratio $\psi$
//! weights each point of the support by $\psi^x$:
//!
//! $$
//! \Pr(X = x; \psi) = \frac{\Pr(X = x) \thinspace \psi^x}{\sum_j \Pr(X = j) \thinspace \psi^j}.
//! $$
//!
//! [`Noncentral`] is the [`Tilted`] distribution with the logarithms of the
//! central probabilities as its base weights and $\log \psi$ as its slope, which
//! forms these weights as $\exp(\log \Pr(X = x) + x \log \psi - c)$, with $c$ the
//! largest exponent, so that neither a large support nor an extreme $\psi$
//! overflows, and adds them in the order of the support. It is the
//! distribution of the exposed cases of a 2 x 2 table given its margins
//! when the odds ratio is $\psi$, which Fisher's exact test and the conditional
//! maximum likelihood estimate of the odds ratio rest on \[2\].
//!
//! # References
//!
//! 1. Loader C. Fast and accurate computation of binomial probabilities.
//!    2000. <https://www.r-project.org/doc/reports/CLoader-dbinom-2002.pdf>
//! 2. Fog A. Calculation methods for Wallenius' noncentral hypergeometric
//!    distribution. Commun Stat Simul Comput. 2008;37(2):258-73. Section 2
//!    defines Fisher's noncentral hypergeometric distribution.

#![expect(
    clippy::float_cmp,
    reason = "counts and the ends of the support are integers, compared exactly"
)]

use epistat_core::InputError;
use epistat_kernels::math;

use super::discrete::{dbinom, floor_count, ln_dbinom, smallest_count, support_point};
use super::tilted::Tilted;
use crate::Error;

/// The relative amount by which $q$ is lowered (raised for an upper tail)
/// before a quantile compares a tail with it, R's $1 - 1000 \epsilon$ in
/// `qhyper`, so that a $q$ computed as $\Pr(X \le x)$ by any order of summation
/// still gives $x$.
const QUANTILE_FUZZ: f64 = 1000.0 * f64::EPSILON;

/// Whether $m$, $n$ and $k$ are a hypergeometric distribution: three
/// non-negative integers with $k \le m + n$.
fn valid(m: f64, n: f64, k: f64) -> bool {
    [m, n, k]
        .iter()
        .all(|v| *v >= 0.0 && v.is_finite() && v.fract() == 0.0)
        && k <= m + n
}

/// The support $(\max(0, k - n), \min(k, m))$.
fn support(m: f64, n: f64, k: f64) -> (f64, f64) {
    ((k - n).max(0.0), k.min(m))
}

/// $\Pr(X = x)$ for $x$ in the support, by Loader's product.
fn point(x: f64, m: f64, n: f64, k: f64) -> f64 {
    let total = m + n;
    if total == 0.0 {
        return 1.0;
    }
    let p = k / total;
    dbinom(x, m, p) * dbinom(k - x, n, p) / dbinom(k, total, p)
}

/// $\log \Pr(X = x)$ for $x$ in the support.
fn ln_point(x: f64, m: f64, n: f64, k: f64) -> f64 {
    let total = m + n;
    if total == 0.0 {
        return 0.0;
    }
    let p = k / total;
    ln_dbinom(x, m, p) + ln_dbinom(k - x, n, p) - ln_dbinom(k, total, p)
}

/// $\Pr(X \le x) / \Pr(X = x)$ for an integer $x$ in the support: the series of
/// the module documentation, summed down until a term is below machine
/// epsilon times the sum.
fn lower_ratio(x: f64, m: f64, n: f64, k: f64) -> f64 {
    let (lo, _) = support(m, n, k);
    let (mut sum, mut term, mut j) = (1.0, 1.0, x);
    while j > lo && term >= f64::EPSILON * sum {
        term *= j * (n - k + j) / ((m - j + 1.0) * (k - j + 1.0));
        sum += term;
        j -= 1.0;
    }
    sum
}

/// $(\Pr(X \le x), \Pr(X > x))$ for an integer $x$, each tail formed directly on
/// the side of the mean where the series is short.
fn tails(x: f64, m: f64, n: f64, k: f64) -> (f64, f64) {
    let (lo, hi) = support(m, n, k);
    if x < lo {
        return (0.0, 1.0);
    }
    if x >= hi {
        return (1.0, 0.0);
    }
    if x * (m + n) > k * m {
        // The lower tail of the failures drawn, `Y = k - X`.
        let y = k - x - 1.0;
        let upper = point(y, n, m, k) * lower_ratio(y, n, m, k);
        (1.0 - upper, upper)
    } else {
        let lower = point(x, m, n, k) * lower_ratio(x, m, n, k);
        (lower, 1.0 - lower)
    }
}

/// $\Pr(X = x)$ for $X$ hypergeometric with $m$ successes, $n$ failures and
/// $k$ draws, R's `dhyper(x, m, n, k)`.
///
/// 0 for an $x$ outside the support or not an integer. NaN when an argument
/// is NaN or $m$, $n$ and $k$ are not non-negative integers with
/// $k \le m + n$.
#[must_use]
pub fn pmf(x: f64, m: f64, n: f64, k: f64) -> f64 {
    if x.is_nan() || !valid(m, n, k) {
        return f64::NAN;
    }
    let (lo, hi) = support(m, n, k);
    match support_point(x) {
        Some(x) if x >= lo && x <= hi => point(x, m, n, k),
        _ => 0.0,
    }
}

/// $\log \Pr(X = x)$, R's `dhyper(x, m, n, k, log = TRUE)`, finite where
/// [`pmf`] underflows. `-inf` where [`pmf`] is 0; NaN as for [`pmf`].
#[must_use]
pub fn ln_pmf(x: f64, m: f64, n: f64, k: f64) -> f64 {
    if x.is_nan() || !valid(m, n, k) {
        return f64::NAN;
    }
    let (lo, hi) = support(m, n, k);
    match support_point(x) {
        Some(x) if x >= lo && x <= hi => ln_point(x, m, n, k),
        _ => f64::NEG_INFINITY,
    }
}

/// $\Pr(X \le x)$, R's `phyper(x, m, n, k)`, with $x$ taken down to an integer
/// as R takes it, $\lfloor x + 10^{-7} \rfloor$. NaN as for [`pmf`].
#[must_use]
pub fn cdf(x: f64, m: f64, n: f64, k: f64) -> f64 {
    if x.is_nan() || !valid(m, n, k) {
        return f64::NAN;
    }
    tails(floor_count(x), m, n, k).0
}

/// $\Pr(X > x)$, R's `phyper(x, m, n, k, lower.tail = FALSE)`, computed
/// directly when it is the smaller tail. NaN as for [`pmf`].
#[must_use]
pub fn sf(x: f64, m: f64, n: f64, k: f64) -> f64 {
    if x.is_nan() || !valid(m, n, k) {
        return f64::NAN;
    }
    tails(floor_count(x), m, n, k).1
}

/// The $q$ quantile, R's `qhyper(q, m, n, k)`: the smallest $x$ of the
/// support with $\Pr(X \le x) \ge q (1 - 1000 \epsilon)$, the bottom of the support
/// at $q = 0$ and the top at $q = 1$. NaN for $q$ outside
/// $[0, 1]$ or $m$, $n$ and $k$ as for [`pmf`].
#[must_use]
pub fn quantile(q: f64, m: f64, n: f64, k: f64) -> f64 {
    if !(valid(m, n, k) && (0.0..=1.0).contains(&q)) {
        return f64::NAN;
    }
    let (lo, hi) = support(m, n, k);
    if q == 0.0 {
        return lo;
    }
    if q == 1.0 {
        return hi;
    }
    let target = q * (1.0 - QUANTILE_FUZZ);
    lo + smallest_count(start(q, m, n, k) - lo, hi - lo, |j| {
        tails(lo + j, m, n, k).0 >= target
    })
}

/// The upper-tail quantile, R's `qhyper(q, m, n, k, lower.tail = FALSE)`:
/// the smallest $x$ of the support with $\Pr(X > x) \le q (1 + 1000 \epsilon)$,
/// from the upper tail formed directly, so that an upper tail below
/// $10^{-13}$, which R's $1 - q$ loses, still has its quantile; the top of the support at $q = 0$
/// and the bottom at $q = 1$. NaN as for [`quantile`].
#[must_use]
pub fn isf(q: f64, m: f64, n: f64, k: f64) -> f64 {
    if !(valid(m, n, k) && (0.0..=1.0).contains(&q)) {
        return f64::NAN;
    }
    let (lo, hi) = support(m, n, k);
    if q == 0.0 {
        return hi;
    }
    if q == 1.0 {
        return lo;
    }
    let target = q * (1.0 + QUANTILE_FUZZ);
    lo + smallest_count(start(1.0 - q, m, n, k) - lo, hi - lo, |j| {
        tails(lo + j, m, n, k).1 <= target
    })
}

/// The start of a quantile search: the mean plus $2 (q - 1/2)$ standard
/// deviations, a cheap guess the search corrects by doubling steps.
fn start(q: f64, m: f64, n: f64, k: f64) -> f64 {
    let total = m + n;
    if total <= 1.0 {
        return 0.0;
    }
    let mean = k * m / total;
    let variance = mean * (n / total) * ((total - k) / (total - 1.0));
    mean + (q - 0.5) * 2.0 * variance.sqrt()
}

/// The hypergeometric distribution of the successes among $k$ items drawn
/// without replacement from $m$ successes and $n$ failures.
///
/// ```
/// use epistat_stats::dist::Hypergeometric;
///
/// // 12 cases drawn from 20 exposed and 30 unexposed people.
/// let urn = Hypergeometric::new(20, 30, 12)?;
/// // R: phyper(3, 20, 30, 12)
/// assert!((urn.cdf(3.0) - 0.191_085_747_486_139_07).abs() < 1e-14);
/// assert!(Hypergeometric::new(2, 3, 6).is_err());
/// # Ok::<(), epistat_stats::Error>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hypergeometric {
    m: f64,
    n: f64,
    k: f64,
}

/// The largest count, $2^{53}$, below which every count is an exact `f64`.
const MAX_COUNT: u64 = 1 << 53;

/// `value` is at most [`MAX_COUNT`], as an `f64`.
fn count(what: &'static str, value: u64) -> Result<f64, Error> {
    if value > MAX_COUNT {
        return Err(InputError::TooLarge {
            what,
            limit: MAX_COUNT,
            found: value,
        }
        .into());
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "the count is at most 2^53, which an f64 holds exactly"
    )]
    Ok(value as f64)
}

impl Hypergeometric {
    /// The distribution of the successes among `draws` items drawn from
    /// `successes` successes and `failures` failures, R's $m$, $n$ and $k$.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `draws` exceeds `successes + failures` or a
    /// count is above $2^{53}$.
    pub fn new(successes: u64, failures: u64, draws: u64) -> Result<Self, Error> {
        let m = count("successes", successes)?;
        let n = count("failures", failures)?;
        let k = count("draws", draws)?;
        if k > m + n {
            return Err(InputError::Domain {
                what: "draws",
                value: k,
                domain: "at most successes + failures",
                row: None,
            }
            .into());
        }
        Ok(Self { m, n, k })
    }

    /// The successes in the urn, R's $m$.
    #[must_use]
    pub const fn successes(&self) -> f64 {
        self.m
    }

    /// The failures in the urn, R's $n$.
    #[must_use]
    pub const fn failures(&self) -> f64 {
        self.n
    }

    /// The items drawn, R's $k$.
    #[must_use]
    pub const fn draws(&self) -> f64 {
        self.k
    }

    /// The smallest and the largest value of the support,
    /// $\max(0, k - n)$ and $\min(k, m)$.
    #[must_use]
    pub fn support(&self) -> (f64, f64) {
        support(self.m, self.n, self.k)
    }

    /// The mean, $k m / (m + n)$, 0 for an empty urn.
    #[must_use]
    pub fn mean(&self) -> f64 {
        let total = self.m + self.n;
        if total == 0.0 {
            0.0
        } else {
            self.k * self.m / total
        }
    }

    /// $\Pr(X = x)$, R's `dhyper(x, m, n, k)`.
    #[must_use]
    pub fn pmf(&self, x: f64) -> f64 {
        pmf(x, self.m, self.n, self.k)
    }

    /// $\log \Pr(X = x)$, finite where [`Hypergeometric::pmf`] underflows.
    #[must_use]
    pub fn ln_pmf(&self, x: f64) -> f64 {
        ln_pmf(x, self.m, self.n, self.k)
    }

    /// $\Pr(X \le x)$.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        cdf(x, self.m, self.n, self.k)
    }

    /// $\Pr(X > x)$, computed directly when it is the smaller tail.
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        sf(x, self.m, self.n, self.k)
    }

    /// $\log \Pr(X \le x)$, the log of [`Hypergeometric::cdf`].
    #[must_use]
    pub fn ln_cdf(&self, x: f64) -> f64 {
        math::ln(self.cdf(x))
    }

    /// $\log \Pr(X > x)$, the log of [`Hypergeometric::sf`].
    #[must_use]
    pub fn ln_sf(&self, x: f64) -> f64 {
        math::ln(self.sf(x))
    }

    /// The smallest $x$ with $\Pr(X \le x) \ge q$, R's `qhyper(q, m, n, k)`.
    #[must_use]
    pub fn quantile(&self, q: f64) -> f64 {
        quantile(q, self.m, self.n, self.k)
    }

    /// The smallest $x$ with $\Pr(X > x) \le q$, R's
    /// `qhyper(q, m, n, k, lower.tail = FALSE)`.
    #[must_use]
    pub fn isf(&self, q: f64) -> f64 {
        isf(q, self.m, self.n, self.k)
    }

    /// Fisher's noncentral hypergeometric distribution on the same urn with
    /// odds ratio `odds_ratio`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `odds_ratio` is negative or NaN.
    pub fn noncentral(&self, odds_ratio: f64) -> Result<Noncentral, Error> {
        Noncentral::new(*self, odds_ratio)
    }

    /// The logarithms of the central point probabilities over the support,
    /// in order.
    fn ln_points(&self) -> Vec<f64> {
        let (lo, hi) = self.support();
        let mut values = Vec::new();
        let mut x = lo;
        while x <= hi {
            values.push(ln_point(x, self.m, self.n, self.k));
            x += 1.0;
        }
        values
    }
}

/// Fisher's noncentral hypergeometric distribution: the hypergeometric
/// distribution with each point $x$ of the support weighted by $\psi^x$, for an
/// odds ratio $\psi$. At $\psi = 0$ all its mass is on the smallest point of the
/// support and at $\psi = \infty$ on the largest.
///
/// The probabilities of the whole support are formed when it is built, in
/// $O(k)$ operations, and the methods read them.
///
/// ```
/// use epistat_stats::dist::Hypergeometric;
///
/// let urn = Hypergeometric::new(10, 10, 10)?;
/// let shifted = urn.noncentral(3.0)?;
/// assert!(shifted.mean() > urn.mean());
/// assert!((urn.noncentral(1.0)?.pmf(4.0) - urn.pmf(4.0)).abs() < 1e-15);
/// # Ok::<(), epistat_stats::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Noncentral {
    odds_ratio: f64,
    tilted: Tilted,
}

impl Noncentral {
    /// The distribution on the urn of `central` with odds ratio
    /// `odds_ratio`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `odds_ratio` is negative or NaN.
    pub fn new(central: Hypergeometric, odds_ratio: f64) -> Result<Self, Error> {
        if odds_ratio.is_nan() || odds_ratio < 0.0 {
            return Err(InputError::Domain {
                what: "odds_ratio",
                value: odds_ratio,
                domain: "[0, inf]",
                row: None,
            }
            .into());
        }
        let ln_points = central.ln_points();
        Ok(Self::of(Tilted::from_logs(
            central.support().0,
            ln_points,
            math::ln(odds_ratio),
        )))
    }

    /// The distribution on the same urn with the log odds ratio
    /// `log_odds_ratio`, which may be infinite, without forming the central
    /// probabilities again. A search over the odds ratio, such as that of a
    /// conditional maximum likelihood estimate, takes its steps on this
    /// scale.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a NaN `log_odds_ratio`.
    pub fn with_log_odds_ratio(&self, log_odds_ratio: f64) -> Result<Self, Error> {
        if log_odds_ratio.is_nan() {
            return Err(InputError::NotFinite {
                what: "log_odds_ratio",
                row: 0,
                column: None,
            }
            .into());
        }
        Ok(Self::of(self.tilted.with_slope(log_odds_ratio)?))
    }

    /// The distribution of `tilted`, whose slope is the log odds ratio.
    fn of(tilted: Tilted) -> Self {
        Self {
            odds_ratio: math::exp(tilted.slope()),
            tilted,
        }
    }

    /// The same distribution as a [`Tilted`] one: the central probabilities
    /// as base weights and the log odds ratio as the slope.
    #[must_use]
    pub const fn tilted(&self) -> &Tilted {
        &self.tilted
    }

    /// The odds ratio $\psi$.
    #[must_use]
    pub const fn odds_ratio(&self) -> f64 {
        self.odds_ratio
    }

    /// The smallest and the largest value of the support.
    #[must_use]
    pub fn support(&self) -> (f64, f64) {
        self.tilted.support()
    }

    /// The point probabilities over the support, in order.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        self.tilted.probabilities()
    }

    /// $\Pr(X = x; \psi)$, 0 outside the support or for an $x$ that is not an
    /// integer, NaN for a NaN $x$.
    #[must_use]
    pub fn pmf(&self, x: f64) -> f64 {
        self.tilted.pmf(x)
    }

    /// $\Pr(X \le x; \psi)$, the point probabilities summed upward from the
    /// bottom of the support, with $x$ taken down to an integer as
    /// $\lfloor x + 10^{-7} \rfloor$.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        self.tilted.cdf(x)
    }

    /// $\Pr(X > x; \psi)$, the point probabilities above $x$ summed upward,
    /// formed directly rather than as `1 - cdf`.
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        self.tilted.sf(x)
    }

    /// The mean, $\sum_x x \Pr(X = x; \psi)$.
    #[must_use]
    pub fn mean(&self) -> f64 {
        self.tilted.mean()
    }
}
