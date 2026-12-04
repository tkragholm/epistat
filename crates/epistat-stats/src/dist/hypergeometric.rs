//! The hypergeometric distribution, and Fisher's noncentral hypergeometric
//! distribution.
//!
//! `X` is the number of successes among `k` items drawn without replacement
//! from an urn of `m` successes and `n` failures, R's `dhyper(x, m, n, k)`.
//! Its support is `max(0, k - n) <= x <= min(k, m)`.
//!
//! # Algorithm
//!
//! The point probability is Loader's \[1\] product of three binomial point
//! probabilities at the common `p = k / (m + n)`,
//!
//! ```text
//! P(X = x) = b(x; m, p) b(k - x; n, p) / b(k; m + n, p),
//! ```
//!
//! each from the saddle-point form of `binomial::pmf`, which keeps its
//! relative accuracy where the binomial coefficients overflow. The terms of
//! the support satisfy
//!
//! ```text
//! P(X = j - 1) / P(X = j) = j (n - k + j) / ((m - j + 1) (k - j + 1)),
//! ```
//!
//! so the lower tail is `P(X <= x) = P(X = x) (1 + r_x + r_x r_{x-1} + ...)`,
//! summed down the support until a term falls below machine epsilon times
//! the sum. When `x` is above the mean `k m / (m + n)` the series would be
//! long and its tail is the complement, so the upper tail is formed instead
//! as the lower tail of the failures drawn: `P(X > x) = P(Y <= k - x - 1)`
//! for `Y = k - X`, hypergeometric with `m` and `n` exchanged. Each tail is
//! then accurate to a few units in the last place of the point probability,
//! and the other is its complement. This is the method of R's `phyper`.
//!
//! The quantile is the smallest `x` of the support with
//! `P(X <= x) >= q (1 - 1000 eps)`, R's rule for `qhyper`, found by doubling
//! steps and bisection over the support; [`isf`] compares the upper tail
//! with `q (1 + 1000 eps)` in the same way.
//!
//! Fisher's noncentral hypergeometric distribution with odds ratio `ψ`
//! weights each point of the support by `ψ^x`:
//!
//! ```text
//! P(X = x; ψ) = P(X = x) ψ^x / Σ_j P(X = j) ψ^j.
//! ```
//!
//! [`Noncentral`] holds the logarithms of the central probabilities and
//! forms these weights as `exp(ln P(X = x) + x ln ψ - c)`, with `c` the
//! largest exponent, so that neither a large support nor an extreme `ψ`
//! overflows, and adds them in the order of the support. It is the
//! distribution of the exposed cases of a 2 x 2 table given its margins
//! when the odds ratio is `ψ`, which Fisher's exact test and the conditional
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

use super::discrete::{dbinom, floor_count, ln_dbinom, smallest_count, support_point};
use crate::Error;

/// The relative amount by which `q` is lowered (raised for an upper tail)
/// before a quantile compares a tail with it, R's `1 - 1000 eps` in
/// `qhyper`, so that a `q` computed as `P(X <= x)` by any order of summation
/// still gives `x`.
const QUANTILE_FUZZ: f64 = 1000.0 * f64::EPSILON;

/// Whether `m`, `n` and `k` are a hypergeometric distribution: three
/// non-negative integers with `k <= m + n`.
fn valid(m: f64, n: f64, k: f64) -> bool {
    [m, n, k]
        .iter()
        .all(|v| *v >= 0.0 && v.is_finite() && v.fract() == 0.0)
        && k <= m + n
}

/// The support `(max(0, k - n), min(k, m))`.
fn support(m: f64, n: f64, k: f64) -> (f64, f64) {
    ((k - n).max(0.0), k.min(m))
}

/// `P(X = x)` for `x` in the support, by Loader's product.
fn point(x: f64, m: f64, n: f64, k: f64) -> f64 {
    let total = m + n;
    if total == 0.0 {
        return 1.0;
    }
    let p = k / total;
    dbinom(x, m, p) * dbinom(k - x, n, p) / dbinom(k, total, p)
}

/// `ln P(X = x)` for `x` in the support.
fn ln_point(x: f64, m: f64, n: f64, k: f64) -> f64 {
    let total = m + n;
    if total == 0.0 {
        return 0.0;
    }
    let p = k / total;
    ln_dbinom(x, m, p) + ln_dbinom(k - x, n, p) - ln_dbinom(k, total, p)
}

/// `P(X <= x) / P(X = x)` for an integer `x` in the support: the series of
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

/// `(P(X <= x), P(X > x))` for an integer `x`, each tail formed directly on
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

/// `P(X = x)` for `X` hypergeometric with `m` successes, `n` failures and
/// `k` draws, R's `dhyper(x, m, n, k)`.
///
/// 0 for an `x` outside the support or not an integer. NaN when an argument
/// is NaN or `m`, `n` and `k` are not non-negative integers with
/// `k <= m + n`.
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

/// `ln P(X = x)`, R's `dhyper(x, m, n, k, log = TRUE)`, finite where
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

/// `P(X <= x)`, R's `phyper(x, m, n, k)`, with `x` taken down to an integer
/// as R takes it, `floor(x + 1e-7)`. NaN as for [`pmf`].
#[must_use]
pub fn cdf(x: f64, m: f64, n: f64, k: f64) -> f64 {
    if x.is_nan() || !valid(m, n, k) {
        return f64::NAN;
    }
    tails(floor_count(x), m, n, k).0
}

/// `P(X > x)`, R's `phyper(x, m, n, k, lower.tail = FALSE)`, computed
/// directly when it is the smaller tail. NaN as for [`pmf`].
#[must_use]
pub fn sf(x: f64, m: f64, n: f64, k: f64) -> f64 {
    if x.is_nan() || !valid(m, n, k) {
        return f64::NAN;
    }
    tails(floor_count(x), m, n, k).1
}

/// The `q` quantile, R's `qhyper(q, m, n, k)`: the smallest `x` of the
/// support with `P(X <= x) >= q (1 - 1000 eps)`, the bottom of the support
/// at `q = 0` and the top at `q = 1`. NaN for `q` outside
/// `[0, 1]` or `m`, `n` and `k` as for [`pmf`].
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
/// the smallest `x` of the support with `P(X > x) <= q (1 + 1000 eps)`,
/// from the upper tail formed directly, so that an upper tail below
/// `1e-13`, which R's `1 - q` loses, still has its quantile; the top of the support at `q = 0`
/// and the bottom at `q = 1`. NaN as for [`quantile`].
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

/// The start of a quantile search: the mean plus `q - 1/2` standard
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

/// The hypergeometric distribution of the successes among `k` items drawn
/// without replacement from `m` successes and `n` failures.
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

/// The largest count, `2^53`, below which every count is an exact `f64`.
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
    /// `successes` successes and `failures` failures, R's `m`, `n` and `k`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `draws` exceeds `successes + failures` or a
    /// count is above `2^53`.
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

    /// The successes in the urn, R's `m`.
    #[must_use]
    pub const fn successes(&self) -> f64 {
        self.m
    }

    /// The failures in the urn, R's `n`.
    #[must_use]
    pub const fn failures(&self) -> f64 {
        self.n
    }

    /// The items drawn, R's `k`.
    #[must_use]
    pub const fn draws(&self) -> f64 {
        self.k
    }

    /// The smallest and the largest value of the support,
    /// `max(0, k - n)` and `min(k, m)`.
    #[must_use]
    pub fn support(&self) -> (f64, f64) {
        support(self.m, self.n, self.k)
    }

    /// The mean, `k m / (m + n)`, 0 for an empty urn.
    #[must_use]
    pub fn mean(&self) -> f64 {
        let total = self.m + self.n;
        if total == 0.0 {
            0.0
        } else {
            self.k * self.m / total
        }
    }

    /// `P(X = x)`, R's `dhyper(x, m, n, k)`.
    #[must_use]
    pub fn pmf(&self, x: f64) -> f64 {
        pmf(x, self.m, self.n, self.k)
    }

    /// `ln P(X = x)`, finite where [`Hypergeometric::pmf`] underflows.
    #[must_use]
    pub fn ln_pmf(&self, x: f64) -> f64 {
        ln_pmf(x, self.m, self.n, self.k)
    }

    /// `P(X <= x)`.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        cdf(x, self.m, self.n, self.k)
    }

    /// `P(X > x)`, computed directly when it is the smaller tail.
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        sf(x, self.m, self.n, self.k)
    }

    /// `ln P(X <= x)`, the log of [`Hypergeometric::cdf`].
    #[must_use]
    pub fn ln_cdf(&self, x: f64) -> f64 {
        self.cdf(x).ln()
    }

    /// `ln P(X > x)`, the log of [`Hypergeometric::sf`].
    #[must_use]
    pub fn ln_sf(&self, x: f64) -> f64 {
        self.sf(x).ln()
    }

    /// The smallest `x` with `P(X <= x) >= q`, R's `qhyper(q, m, n, k)`.
    #[must_use]
    pub fn quantile(&self, q: f64) -> f64 {
        quantile(q, self.m, self.n, self.k)
    }

    /// The smallest `x` with `P(X > x) <= q`, R's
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
/// distribution with each point `x` of the support weighted by `ψ^x`, for an
/// odds ratio `ψ`. At `ψ = 0` all its mass is on the smallest point of the
/// support and at `ψ = inf` on the largest.
///
/// The probabilities of the whole support are formed when it is built, in
/// `O(k)` operations, and the methods read them.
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
    lo: f64,
    odds_ratio: f64,
    ln_points: Vec<f64>,
    probabilities: Vec<f64>,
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
        Ok(Self::from_logs(
            central.support().0,
            ln_points,
            odds_ratio.ln(),
        ))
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
        Ok(Self::from_logs(
            self.lo,
            self.ln_points.clone(),
            log_odds_ratio,
        ))
    }

    /// The distribution with log odds ratio `slope`, not NaN, over a support
    /// starting at `lo` whose central probabilities have the logarithms
    /// `ln_points`, which [`Hypergeometric`] forms.
    fn from_logs(lo: f64, ln_points: Vec<f64>, slope: f64) -> Self {
        let size = ln_points.len();
        let mut probabilities = vec![0.0; size];
        if slope == f64::NEG_INFINITY {
            probabilities[0] = 1.0;
        } else if slope == f64::INFINITY {
            probabilities[size - 1] = 1.0;
        } else {
            let mut x = 0.0;
            for (p, &l) in probabilities.iter_mut().zip(&ln_points) {
                *p = l + slope * (lo + x);
                x += 1.0;
            }
            let top = probabilities
                .iter()
                .fold(f64::NEG_INFINITY, |a, &b| a.max(b));
            for p in &mut probabilities {
                *p = (*p - top).exp();
            }
            let total: f64 = probabilities.iter().sum();
            for p in &mut probabilities {
                *p /= total;
            }
        }
        Self {
            lo,
            odds_ratio: slope.exp(),
            ln_points,
            probabilities,
        }
    }

    /// The odds ratio `ψ`.
    #[must_use]
    pub const fn odds_ratio(&self) -> f64 {
        self.odds_ratio
    }

    /// The smallest and the largest value of the support.
    #[must_use]
    pub fn support(&self) -> (f64, f64) {
        #[expect(
            clippy::cast_precision_loss,
            reason = "the support of a distribution with counts below 2^53"
        )]
        let width = (self.probabilities.len() - 1) as f64;
        (self.lo, self.lo + width)
    }

    /// The point probabilities over the support, in order.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// The index of the count `x` in the support, if it is one.
    fn index(&self, x: f64) -> Option<usize> {
        let (lo, hi) = self.support();
        let x = support_point(x)?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a non-negative whole number within the support"
        )]
        (x >= lo && x <= hi).then_some((x - lo) as usize)
    }

    /// `P(X = x; ψ)`, 0 outside the support or for an `x` that is not an
    /// integer, NaN for a NaN `x`.
    #[must_use]
    pub fn pmf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        self.index(x).map_or(0.0, |i| self.probabilities[i])
    }

    /// `P(X <= x; ψ)`, the point probabilities summed upward from the
    /// bottom of the support, with `x` taken down to an integer as
    /// `floor(x + 1e-7)`.
    #[must_use]
    pub fn cdf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let x = floor_count(x);
        let mut at = self.lo;
        let mut total = 0.0;
        for &p in &self.probabilities {
            if at > x {
                break;
            }
            total += p;
            at += 1.0;
        }
        total
    }

    /// `P(X > x; ψ)`, the point probabilities above `x` summed upward,
    /// formed directly rather than as `1 - cdf`.
    #[must_use]
    pub fn sf(&self, x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let x = floor_count(x);
        let mut at = self.lo;
        let mut total = 0.0;
        for &p in &self.probabilities {
            if at > x {
                total += p;
            }
            at += 1.0;
        }
        total
    }

    /// The mean, `Σ x P(X = x; ψ)`.
    #[must_use]
    pub fn mean(&self) -> f64 {
        let mut at = self.lo;
        let mut total = 0.0;
        for &p in &self.probabilities {
            total += at * p;
            at += 1.0;
        }
        total
    }
}
