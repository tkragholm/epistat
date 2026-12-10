//! Kernel density estimates with a normal kernel, the bandwidth rules of
//! Silverman and of Sheather and Jones, and the influence function of a
//! sample quantile from the density.
//!
//! # Density
//!
//! With $n$ values $x_i$, a bandwidth $h$ and the standard normal density
//! $\phi$, [`KernelDensity::at`] evaluates
//!
//! $$
//! \hat f(x) = \frac{1}{n h} \sum_{i=1}^{n} \phi\Bigl(\frac{x - x_i}{h}\Bigr)
//! $$
//!
//! exactly, term by term. R's `density()` gives the same estimate on a grid
//! of 512 points from a binned approximation, so its values agree with these
//! to the accuracy of the binning, not to the last bits. The bandwidth is
//! chosen by a [`Bandwidth`] rule and is kept in the result, since it sets
//! the width of every interval built on the density.
//!
//! # Bandwidth rules
//!
//! [`Bandwidth::Nrd0`] is Silverman's rule of thumb \[1\], R's `bw.nrd0`:
//! with $s$ the standard deviation (the $n - 1$ divisor) and $\mathrm{IQR}$ the
//! difference of the type 7 quartiles,
//!
//! $$
//! h = 0.9 \min(s, \mathrm{IQR} / 1.34) \thinspace n^{-1/5},
//! $$
//!
//! where a minimum of 0 is replaced by $s$, then by $\lvert x_1 \rvert$, then by 1.
//!
//! [`Bandwidth::SheatherJones`] solves the equation of Sheather and Jones
//! \[2\], R's `bw.SJ(method = "ste")`. With $S(a)$ and $T(b)$ the
//! estimates of the integrated squared second and third derivatives of the
//! density from pilot bandwidths $a$ and $b$, $\phi^{(4)}$ and $\phi^{(6)}$ the fourth
//! and sixth derivatives of $\phi$, and $c = \min(s, \mathrm{IQR} / 1.349)$,
//!
//! $$
//! \begin{aligned}
//! S(a) &= \frac{1}{n (n - 1) a^5} \sum_{i,j} \phi^{(4)}\Bigl(\frac{x_i - x_j}{a}\Bigr), &
//! T(b) &= \frac{-1}{n (n - 1) b^7} \sum_{i,j} \phi^{(6)}\Bigl(\frac{x_i - x_j}{b}\Bigr), \cr
//! a &= 1.24 \thinspace c \thinspace n^{-1/7}, &
//! b &= 1.23 \thinspace c \thinspace n^{-1/9}, \cr
//! \alpha &= 1.357 \thinspace \bigl(S(a) / T(b)\bigr)^{1/7}, &
//! h &= \Bigl(\frac{1}{2 \sqrt{\pi} \thinspace n \thinspace S(\alpha h^{5/7})}\Bigr)^{1/5}.
//! \end{aligned}
//! $$
//!
//! The double sums run over all ordered pairs, the pairs $i = j$ included.
//! As in R, the pairwise differences are binned: with
//! $d = 1.01 (\max_i x_i - \min_i x_i) / 1000$, each value is placed in bin
//! $\operatorname{trunc}(x_i / d)$, and a pair whose bins are $k$ apart enters
//! at the difference $k d$. The equation is solved by bisection from the
//! bracket $[0.1 h_{\max}, h_{\max}]$, $h_{\max} = 1.144 \thinspace c \thinspace n^{-1/5}$,
//! widened by a factor 1.2 at alternate ends until it holds a
//! sign change, to adjacent doubles. R's `uniroot` stops at a tolerance of
//! $0.1$ times the lower end by default, so its bandwidth carries about two digits; with
//! a small `tol` the two agree to the rounding of the sums.
//!
//! The terms of a sum are formed with the slice `exp` of
//! `epistat_kernels::math` and added over the fixed lanes of
//! [`crate::sum::lanes`], so the results do not depend on the number of
//! threads.
//!
//! # The influence function of a quantile
//!
//! For the $p$ quantile $q$ of a distribution with density $f$, the
//! influence function is $(p - \mathbf{1}(x \le q)) / f(q)$ \[3\]. [`quantile_influence`]
//! evaluates it at the type 7 quantile $\hat q$ of the sample, the estimate of
//! $q$, with $\hat f(\hat q)$ the kernel
//! density at $\hat q$:
//!
//! $$
//! \psi_i = \frac{p - \mathbf{1}(x_i \le \hat q)}{\hat f(\hat q)}, \qquad
//! \mathrm{se} = \frac{\sqrt{p (1 - p) / n}}{\hat f(\hat q)},
//! $$
//!
//! on the scale $\hat q - q \approx \frac{1}{n} \sum_i \psi_i$ of `epistat_inference::influence`.
//! The standard error is that of `summary(quantreg::rq(x ~ 1, tau = p), se =
//! "ker")` \[4\] when $\hat f(\hat q)$ uses the same bandwidth; the variance of the influence
//! values themselves differs from its square by the gap between the share of
//! values at or below $\hat q$ and $p$, at most $1/n$.
//!
//! # Edge cases
//!
//! Fewer than two values, a value that is not finite, a probability outside
//! $(0, 1)$ and a fixed bandwidth that is not positive and finite are
//! errors. Values that are all equal have no Sheather-Jones bandwidth
//! ([`Error::Constant`]), nor do values whose pilot estimates are not
//! positive ([`Error::NonPositiveDivisor`], R's "sample is too sparse").
//! A density at the quantile that underflows to 0 is
//! [`Error::NonPositiveDivisor`].
//!
//! # References
//!
//! 1. Silverman BW. Density Estimation for Statistics and Data Analysis.
//!    London: Chapman & Hall; 1986. Equation 3.31.
//! 2. Sheather SJ, Jones MC. A reliable data-based bandwidth selection method
//!    for kernel density estimation. J R Stat Soc Series B Stat Methodol.
//!    1991;53(3):683-90.
//! 3. Serfling RJ. Approximation Theorems of Mathematical Statistics. New
//!    York: Wiley; 1980. Section 2.5.
//! 4. Koenker R. Quantile Regression. Cambridge: Cambridge University Press;
//!    2005. Section 3.4.

use epistat_core::{InputError, check};
use epistat_kernels::math;
use epistat_optim::root::Bisection;

use crate::Error;
use crate::moments::{Divisor, mean_sd};
use crate::quantile::type7;
use crate::sum::lanes;

/// $1 / \sqrt{2 \pi}$.
const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_677_939_946_059_934;

/// The number of bins of the Sheather-Jones sums, R's default `nb`.
const BINS: usize = 1000;

/// A pairwise term enters the Sheather-Jones sums while $(k d / h)^2$ is
/// below this, as in R; beyond it the term is below $e^{-500}$.
const DELTA_MAX: f64 = 1000.0;

/// How the bandwidth of a kernel density estimate is chosen; see the
/// [module](self#bandwidth-rules).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bandwidth {
    /// Silverman's rule of thumb, R's `bw.nrd0`.
    Nrd0,
    /// The solve-the-equation rule of Sheather and Jones, R's `bw.SJ`.
    SheatherJones,
    /// The bandwidth given.
    Fixed(f64),
}

impl Bandwidth {
    /// The bandwidth this rule gives for `values`.
    ///
    /// # Errors
    ///
    /// [`InputError`] for fewer than two values, a value that is not finite
    /// or a fixed bandwidth that is not positive and finite; for
    /// Sheather-Jones, [`Error::Constant`] for values that are all equal and
    /// [`Error::NonPositiveDivisor`] for values too sparse for its pilot
    /// estimates.
    pub fn select(self, values: &[f64]) -> Result<f64, Error> {
        check::finite("values", values)?;
        if values.len() < 2 {
            return Err(InputError::Length {
                what: "values",
                expected: 2,
                found: values.len(),
            }
            .into());
        }
        match self {
            Self::Nrd0 => Ok(nrd0(values)),
            Self::SheatherJones => sheather_jones(values),
            Self::Fixed(h) => {
                check::positive("bandwidth", h)?;
                check::finite("bandwidth", &[h])?;
                Ok(h)
            }
        }
    }
}

/// The values sorted ascending, their standard deviation and their type 7
/// interquartile range.
fn spread(values: &[f64]) -> (Vec<f64>, f64, f64) {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let (_, sd) = mean_sd(values, Divisor::NMinusOne).unwrap_or((0.0, 0.0));
    let iqr = type7(&sorted, 0.75).unwrap_or(0.0) - type7(&sorted, 0.25).unwrap_or(0.0);
    (sorted, sd, iqr)
}

/// $n^{\text{power}}$ for a count $n$.
fn count_power(n: usize, power: f64) -> f64 {
    math::pow(n as f64, power)
}

/// R's `bw.nrd0` of at least two finite values.
fn nrd0(values: &[f64]) -> f64 {
    let (_, sd, iqr) = spread(values);
    let mut lo = sd.min(iqr / 1.34);
    for fallback in [sd, values[0].abs(), 1.0] {
        if lo != 0.0 {
            break;
        }
        lo = fallback;
    }
    0.9 * lo * count_power(values.len(), -0.2)
}

/// The pair counts of the Sheather-Jones sums: entry $k$ counts the pairs
/// $i \lt j$ whose bins are $k$ apart, with the bin width.
fn pair_counts(values: &[f64], sorted: &[f64]) -> Result<(Vec<f64>, f64), Error> {
    let width = (sorted[sorted.len() - 1] - sorted[0]) * 1.01 / BINS as f64;
    if width <= 0.0 {
        return Err(Error::Constant { what: "values" });
    }
    // Bins numbered from the lowest, `trunc(x / d)` as R places them.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "x / d is at most about 1000 / 1.01 bins from the lowest value"
    )]
    let bin = |v: f64| (v / width).trunc() as i64;
    let low = bin(sorted[0]);
    let mut occupied = vec![0.0; BINS + 1];
    for &v in values {
        #[expect(
            clippy::cast_sign_loss,
            clippy::cast_possible_truncation,
            reason = "bins lie at or above the lowest, fewer than 1000 apart"
        )]
        let at = (bin(v) - low) as usize;
        occupied[at.min(BINS)] += 1.0;
    }
    let bins: Vec<(usize, f64)> = occupied
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c > 0.0)
        .map(|(k, &c)| (k, c))
        .collect();
    let mut counts = vec![0.0; BINS + 1];
    for (a, &(i, ci)) in bins.iter().enumerate() {
        counts[0] += ci * (ci - 1.0) / 2.0;
        for &(j, cj) in &bins[..a] {
            counts[i - j] += ci * cj;
        }
    }
    Ok((counts, width))
}

/// $\sum_k c_k \thinspace g(\delta_k) \exp(-\delta_k / 2)$ with $c_k$ the entry $k$ of `counts`
/// and $\delta_k = (k d / h)^2$, over the $k$ with $\delta_k \lt 1000$, the
/// terms formed in a buffer.
fn binned_sum(counts: &[f64], width: f64, h: f64, g: impl Fn(f64) -> f64) -> f64 {
    let squares: Vec<f64> = (0..counts.len())
        .map(|k| {
            let delta = k as f64 * width / h;
            delta * delta
        })
        .take_while(|&delta| delta < DELTA_MAX)
        .collect();
    let mut weights: Vec<f64> = squares.iter().map(|&delta| -delta / 2.0).collect();
    math::exp_in_place(&mut weights);
    lanes::sum_indexed(squares.len(), |k| counts[k] * weights[k] * g(squares[k]))
}

/// R's `bw.SJ(method = "ste")` solved to adjacent doubles.
fn sheather_jones(values: &[f64]) -> Result<f64, Error> {
    let n = values.len();
    let nf = n as f64;
    let (sorted, sd, iqr) = spread(values);
    let (counts, width) = pair_counts(values, &sorted)?;
    let pairs = nf * (nf - 1.0);
    let root_2pi = 1.0 / FRAC_1_SQRT_2PI;
    let s = |h: f64| {
        let sum = binned_sum(&counts, width, h, |d| d * d - 6.0 * d + 3.0);
        (2.0 * sum + 3.0 * nf) / (pairs * math::powi(h, 5) * root_2pi)
    };
    let t = |h: f64| {
        let sum = binned_sum(&counts, width, h, |d| ((d - 15.0) * d + 45.0) * d - 15.0);
        -(2.0 * sum - 15.0 * nf) / (pairs * math::powi(h, 7) * root_2pi)
    };
    let scale = sd.min(iqr / 1.349);
    let a = 1.24 * scale * count_power(n, -1.0 / 7.0);
    let b = 1.23 * scale * count_power(n, -1.0 / 9.0);
    let c1 = 1.0 / (2.0 * std::f64::consts::PI.sqrt() * nf);
    let td = t(b);
    let sparse = Error::NonPositiveDivisor {
        what: "a pilot estimate of Sheather and Jones",
    };
    if !(td.is_finite() && td > 0.0) {
        return Err(sparse);
    }
    let alpha = 1.357 * math::pow(s(a) / td, 1.0 / 7.0);
    if !alpha.is_finite() {
        return Err(sparse);
    }
    let equation = |h: f64| math::pow(c1 / s(alpha * math::pow(h, 5.0 / 7.0)), 0.2) - h;
    let h_max = 1.144 * scale * count_power(n, -0.2);
    let (mut lower, mut upper) = (0.1 * h_max, h_max);
    let mut tries = 1;
    while equation(lower) * equation(upper) > 0.0 {
        if tries > 99 {
            return Err(sparse);
        }
        if tries % 2 == 1 {
            upper *= 1.2;
        } else {
            lower /= 1.2;
        }
        tries += 1;
    }
    let root = Bisection::new()
        .solve(equation, lower, upper)
        .map_err(|_| sparse)?;
    Ok(root.x)
}

/// A kernel density estimate with a normal kernel; see the
/// [module](self).
#[derive(Clone, Debug, PartialEq)]
pub struct KernelDensity {
    values: Vec<f64>,
    bandwidth: f64,
    rule: Bandwidth,
}

impl KernelDensity {
    /// The estimate of the density of `values` with the bandwidth of
    /// `rule`.
    ///
    /// ```
    /// use epistat_stats::density::{Bandwidth, KernelDensity};
    ///
    /// let x = [1.2, 2.3, 2.9, 3.1, 3.4, 4.0, 4.8, 6.1];
    /// let density = KernelDensity::new(&x, Bandwidth::Nrd0)?;
    /// // R: bw.nrd0(x)
    /// assert!((density.bandwidth() - 0.642_521_575_954_711_6).abs() < 1e-14);
    /// assert!(density.at(3.2) > density.at(6.1));
    /// # Ok::<(), epistat_stats::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Bandwidth::select`].
    pub fn new(values: &[f64], rule: Bandwidth) -> Result<Self, Error> {
        let bandwidth = rule.select(values)?;
        Ok(Self {
            values: values.to_vec(),
            bandwidth,
            rule,
        })
    }

    /// The bandwidth $h$.
    #[must_use]
    pub const fn bandwidth(&self) -> f64 {
        self.bandwidth
    }

    /// The rule the bandwidth came from.
    #[must_use]
    pub const fn rule(&self) -> Bandwidth {
        self.rule
    }

    /// The estimate at `x`.
    #[must_use]
    pub fn at(&self, x: f64) -> f64 {
        let mut buffer = Vec::with_capacity(self.values.len());
        self.at_with(x, &mut buffer)
    }

    /// The estimate at each of `points`.
    #[must_use]
    pub fn evaluate(&self, points: &[f64]) -> Vec<f64> {
        let mut buffer = Vec::with_capacity(self.values.len());
        points
            .iter()
            .map(|&x| self.at_with(x, &mut buffer))
            .collect()
    }

    /// The estimate at `x` with `buffer` holding the terms.
    fn at_with(&self, x: f64, buffer: &mut Vec<f64>) -> f64 {
        let h = self.bandwidth;
        buffer.clear();
        buffer.extend(self.values.iter().map(|v| {
            let z = (x - v) / h;
            -0.5 * z * z
        }));
        math::exp_in_place(buffer);
        FRAC_1_SQRT_2PI * lanes::sum(buffer) / (self.values.len() as f64 * h)
    }
}

/// The influence function of a sample quantile; see the
/// [module](self#the-influence-function-of-a-quantile).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct QuantileInfluence {
    /// The probability $p$.
    pub p: f64,
    /// The type 7 quantile $\hat q$.
    pub quantile: f64,
    /// The kernel density at $\hat q$.
    pub density: f64,
    /// The bandwidth of the density.
    pub bandwidth: f64,
    /// The rule the bandwidth came from.
    pub rule: Bandwidth,
    /// $\sqrt{p (1 - p) / n} \thinspace / \hat f(\hat q)$.
    pub se: f64,
    /// $(p - \mathbf{1}(x_i \le \hat q)) / \hat f(\hat q)$, one value per input value in its order,
    /// on the per-unit scale.
    pub influence: Vec<f64>,
}

/// The influence function of the type 7 $p$ quantile of `values`, with the
/// density at the quantile from a normal kernel with the bandwidth of
/// `rule`; see the [module](self#the-influence-function-of-a-quantile).
///
/// ```
/// use epistat_stats::density::{Bandwidth, quantile_influence};
///
/// let x = [1.2, 2.3, 2.9, 3.1, 3.4, 4.0, 4.8, 6.1, 2.2, 3.7, 5.0];
/// let median = quantile_influence(&x, 0.5, Bandwidth::Nrd0)?;
/// assert_eq!(median.quantile, 3.4);
/// assert_eq!(median.influence.len(), x.len());
/// // Values above the median have influence p / f(q).
/// assert!((median.influence[7] - 0.5 / median.density).abs() < 1e-15);
/// # Ok::<(), epistat_stats::Error>(())
/// ```
///
/// # Errors
///
/// As [`Bandwidth::select`], [`InputError::Domain`] for $p$ outside
/// $(0, 1)$, and [`Error::NonPositiveDivisor`] when the density at the
/// quantile is 0.
pub fn quantile_influence(
    values: &[f64],
    p: f64,
    rule: Bandwidth,
) -> Result<QuantileInfluence, Error> {
    if !(p > 0.0 && p < 1.0) {
        return Err(InputError::Domain {
            what: "p",
            value: p,
            domain: "(0, 1)",
            row: None,
        }
        .into());
    }
    let density = KernelDensity::new(values, rule)?;
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let quantile = type7(&sorted, p).ok_or(InputError::Empty { what: "values" })?;
    let f = density.at(quantile);
    if f <= 0.0 {
        return Err(Error::NonPositiveDivisor {
            what: "the density at the quantile",
        });
    }
    let influence = values
        .iter()
        .map(|&v| (p - f64::from(u8::from(v <= quantile))) / f)
        .collect();
    let n = values.len() as f64;
    Ok(QuantileInfluence {
        p,
        quantile,
        density: f,
        bandwidth: density.bandwidth,
        rule,
        se: (p * (1.0 - p) / n).sqrt() / f,
        influence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_density_integrates_to_one() {
        let x = [0.3, -1.2, 4.0, 2.2, 0.9, 7.5, -0.4, 1.1, 1.9, 0.2, 3.3];
        let density = KernelDensity::new(&x, Bandwidth::Fixed(0.8)).unwrap();
        // The trapezoid rule over [-6, 12] in steps of 0.01.
        let grid: Vec<f64> = (0..=1800).map(|i| -6.0 + f64::from(i) * 0.01).collect();
        let f = density.evaluate(&grid);
        let total: f64 = f.windows(2).map(|w| (w[0] + w[1]) * 0.005).sum();
        assert!((total - 1.0).abs() < 1e-8, "{total}");
        assert_eq!(density.at(grid[100]), f[100]);
    }

    #[test]
    fn nrd0_falls_back_when_the_spread_is_zero() {
        // The quartiles coincide: the standard deviation is used.
        let x = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 9.0];
        let (_, sd, _) = spread(&x);
        let want = 0.9 * sd * math::pow(7.0_f64, -0.2);
        assert_eq!(Bandwidth::Nrd0.select(&x).unwrap(), want);
        // All equal: |x_1|, then 1.
        let h = Bandwidth::Nrd0.select(&[2.0, 2.0]).unwrap();
        assert_eq!(h, 0.9 * 2.0 * math::pow(2.0_f64, -0.2));
        let h = Bandwidth::Nrd0.select(&[0.0, 0.0]).unwrap();
        assert_eq!(h, 0.9 * math::pow(2.0_f64, -0.2));
    }

    #[test]
    fn refuses_bad_input() {
        assert!(Bandwidth::Nrd0.select(&[1.0]).is_err());
        assert!(Bandwidth::Nrd0.select(&[1.0, f64::NAN]).is_err());
        assert!(Bandwidth::Fixed(0.0).select(&[1.0, 2.0]).is_err());
        assert!(Bandwidth::Fixed(f64::INFINITY).select(&[1.0, 2.0]).is_err());
        assert_eq!(
            Bandwidth::SheatherJones.select(&[3.0, 3.0, 3.0]),
            Err(Error::Constant { what: "values" })
        );
        assert!(quantile_influence(&[1.0, 2.0, 3.0], 0.0, Bandwidth::Nrd0).is_err());
        assert!(quantile_influence(&[1.0, 2.0, 3.0], 1.0, Bandwidth::Nrd0).is_err());
        let far = quantile_influence(&[0.0, 1e6], 0.5, Bandwidth::Fixed(1e-3));
        assert!(matches!(far, Err(Error::NonPositiveDivisor { .. })));
    }
}
