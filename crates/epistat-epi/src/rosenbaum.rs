//! Rosenbaum bounds for sensitivity to hidden bias in matched studies.
//!
//! In a matched study without hidden bias, the units in a matched set have the
//! same chance of being the treated one. If an unmeasured covariate changes
//! the odds of treatment of two units in a set by at most a factor
//! $\Gamma \ge 1$ (`gamma`), each unit's chance of being the treated one lies
//! in bounds that depend on $\Gamma$ \[1\]. A test statistic then has a range
//! of null distributions, and the largest p-value over the range is the
//! p-value bound. $\Gamma = 1$ is no hidden bias. The functions here report
//! the bounds for a given $\Gamma$; the study's sensitivity is the $\Gamma$ at which the upper bound
//! crosses the significance level, the sensitivity value \[5\], which
//! [`sensitivity_value`] finds for any bound and [`wilcoxon_sensitivity_value`],
//! [`scores_sensitivity_value`] and [`binary_sensitivity_value`] find for
//! the bounds here.
//!
//! # Matched pairs: the signed rank test
//!
//! For pair differences $d_i$ (treated minus control), with zero differences
//! left out and $r_i$ the average ranks of $\lvert d_i \rvert$, the statistic
//! is $T = \sum_i r_i \mathbf{1}(d_i > 0)$. Each pair is positive with
//! probability at most $p_+ = \Gamma / (1 + \Gamma)$ and at least
//! $p_- = 1 / (1 + \Gamma)$. The bounds on the one-sided p-value of $T$ are
//! the upper tails of $\sum_i r_i B_i$ with $B_i$ Bernoulli($p_-$), the
//! smaller, and Bernoulli($p_+$), the larger, by the normal approximation
//! with mean $p \sum_i r_i$ and variance $p (1 - p) \sum_i r_i^2$
//! ([`WilcoxonDistribution::Normal`]) or exactly
//! ([`WilcoxonDistribution::Exact`], by [`crate::signed_rank`]).
//!
//! # Matched pairs: the Hodges-Lehmann estimate
//!
//! For a shift $\tau$ the signed rank statistic of $d_i - \tau$ is
//! $T(\tau)$, which does not increase in $\tau$. With $n$ pairs, the point
//! estimate of the shift is where $T$ crosses $n (n + 1) / 4$, the median of
//! the Walsh averages $(d_i + d_j) / 2$. Under $\Gamma$ the expectation of $T$
//! lies between $n (n + 1) / \bigl(2 (1 + \Gamma)\bigr)$ and
//! $\Gamma n (n + 1) / \bigl(2 (1 + \Gamma)\bigr)$. The bounds of the
//! estimate are the shifts where $T$ crosses these. The upper bound is the
//! smallest $\tau$ with $T(\tau)$ at most the lower expectation, and the lower
//! bound the largest $\tau$ with $T(\tau)$ at least the upper one. $T$ is a
//! step function that changes only at Walsh
//! averages, so the bounds are Walsh averages. Zero differences stay in, at the
//! lowest ranks.
//!
//! ## Algorithm
//!
//! The Walsh averages are never listed. With the differences sorted, the
//! averages form a matrix $w_{ij} = (d_i + d_j) / 2$, $i \le j$, whose rows and
//! columns do not decrease. A bound is the first Walsh average $v$ for which
//! $T$ evaluated just above $v$ (halfway to the next larger average) has
//! crossed its threshold. $T$ does not increase in $\tau$, so the crossing is
//! found as a quickselect does it, in the manner of Johnson and Mizoguchi
//! \[3\] and Monahan \[4\]. Two values bracket the answer, and per row the
//! columns whose averages lie between them. A random average between them is
//! drawn, the number of averages at most it in each row is found by a pointer
//! that only moves one way along the sorted differences, `T` is evaluated just
//! above it, and the bracket narrows to one side. One step costs $O(n)$: the
//! row pointers, the next larger average (the least entry just past the pointer
//! of each row), and $T$ itself, which is a merge of the shifted differences
//! below and above $\tau$, already in order of their absolute values. The
//! expected number of steps is $O(\log n)$ because the number of averages in
//! the bracket falls by a constant factor in expectation, so a bound at one
//! $\Gamma$ costs expected $O(n \log n)$ time, after one $O(n \log n)$ sort, and
//! $O(n)$ memory. The number of pairs is not limited. The random draws come
//! from a fixed generator, so a call gives the same result every time.
//!
//! $T$ is a sum of ranks that are multiples of one half, which is exact in
//! floating point while $n (n + 1) / 2$ is below $2^{52}$, so the order in which
//! ranks are added does not matter.
//!
//! # Matched sets: m-statistics
//!
//! For matched sets of one treated unit and one or more controls, the
//! statistic is the sum over sets of a score of the treated unit \[2\].
//! In a set with responses $y_1, \dots, y_m$ (the treated unit first) the
//! score of unit $j$ is
//!
//! $$
//! q_j = \frac{1}{m} \sum_{k \ne j} \psi\Bigl(\frac{y_j - y_k}{h}\Bigr)
//! $$
//!
//! with $\psi$ the Huber-type function with inner trim $a$ and outer trim $b$,
//! $\psi(x) = \operatorname{sign}(x) \min\bigl(1, \max(0, \lvert x \rvert - a) / (b - a)\bigr)$,
//! and $h$ the $\lambda$ quantile of all $\lvert y_j - y_k \rvert$,
//! $\lambda = 1/2$ by default (the scores are the raw differences when there
//! is no trim at all, $b$ infinite and $a = 0$; with an infinite $b$ and
//! $a > 0$, $\psi$ is soft thresholding, and with $a = b$ it is the sign of
//! the differences larger than $a$). Under $\Gamma$, the unit in a set that
//! is treated has probability proportional to $\Gamma$ for the units with the
//! larger scores, so with the scores of a set sorted, the expectation of the
//! treated unit's score is largest when the $k$ lowest scores have weight 1
//! and the rest $\Gamma$, for the $k$ that maximises it. The upper bounds on the expectation
//! and the variance, summed over sets, standardise `T`, and the p-value
//! bound is the upper normal tail of the deviate.
//!
//! The scores can instead be divided by $m - 1$ and by the number of sets
//! ([`ScoreEstimand::TreatedOnTreated`]), the form of the
//! "treatment-on-the-treated" statistic with $b$ infinite, which is the mean
//! difference between the treated unit and its controls.
//!
//! # Other outcomes
//!
//! A binary outcome is tested by the Mantel-Haenszel statistic over the sets,
//! whose bounds are exact sums of noncentral hypergeometric variables
//! ([`binary_bounds`]); an m-statistic fails there, because most differences
//! within sets are zero and so is their scale. A censored time to an event
//! is scored by Gehan's comparison of every two units in a set
//! ([`gehan_scores`]), and the scores go to [`set_bounds`].
//!
//! # Estimates and intervals
//!
//! [`m_statistic_interval`] inverts the m-statistic bound over additive
//! effects for the range of point estimates and the confidence interval
//! under $\Gamma$. [`hodges_lehmann_gamma`] gives the $\Gamma$ at which the
//! lower bound of the Hodges-Lehmann estimate reaches a value, in closed
//! form from the signed rank statistic.
//!
//! # Amplification
//!
//! A $\Gamma$ is equivalent to every pair of an odds ratio $\lambda$ of an
//! unmeasured covariate with treatment and $\delta$ with a positive pair
//! difference with $\Gamma = (\lambda \delta + 1) / (\lambda + \delta)$ \[6\]
//! ([`amplify`]).
//!
//! # Sensitivity value
//!
//! The bounds rise with $\Gamma$, so the crossing is bracketed by doubling
//! $\Gamma$ from 2 and bisected to adjacent doubles. Each step evaluates one
//! bound; the signed ranks, the m-scores and the grouped strata are computed
//! once.
//!
//! # Validation
//!
//! Checked against `rbounds::psens` and `hlsens` 2.2, `sensitivitymv::senmv`
//! 1.4.4 and `sensitivitymw::senmw` 2.1 in `epistat-matching`'s
//! `r_sensitivity` test, and against `uniroot` on `senmv` and on the normal
//! bound of the signed rank test, `sensitivitymv::amplify` and `separable1v`,
//! `sensitivitymw::senmwCI` and `sensitivity2x2xk::mh` and `mhLS` 1.1 in its
//! `r_rosenbaum_methods` test. `psens` rounds its p-values to four digits and
//! `hlsens` finds its bounds by steps of its argument `pr`, which the
//! comparisons allow for. Weighting of sets by the range of their scores
//! (`method` `"w"`, `"q"`, `"s"`, `"l"`) is not implemented.
//!
//! # References
//!
//! 1. Rosenbaum PR. Observational Studies, 2nd ed. Springer; 2002. Chapter 4.
//! 2. Rosenbaum PR. Sensitivity analysis for m-estimates, tests, and
//!    confidence intervals in matched observational studies. Biometrics.
//!    2007;63(2):456-64.
//! 3. Johnson DB, Mizoguchi T. Selecting the K-th element in X + Y and
//!    X1 + X2 + ... + Xm. SIAM Journal on Computing. 1978;7(2):147-53.
//! 4. Monahan JF. Algorithm 616: fast computation of the Hodges-Lehmann
//!    location estimator. ACM Transactions on Mathematical Software.
//!    1984;10(3):265-70.
//! 5. Zhao Q. On sensitivity value of pair-matched observational studies.
//!    J Am Stat Assoc. 2019;114(526):713-22.
//! 6. Rosenbaum PR, Silber JH. Amplification of sensitivity analysis in
//!    matched observational studies. J Am Stat Assoc. 2009;104(488):1398-405.

use crate::Error;
use crate::error::finite_set;
use epistat_core::{Level, OpenProbability, Seed, check};
use std::fmt::{Display, Formatter};

mod binary;
mod censored;
mod interval;

pub use binary::{
    BinaryBounds, BinaryDistribution, BinaryStratum, MAX_CONVOLUTION_WORK, binary_bounds,
    binary_sensitivity_value,
};
pub use censored::{Censored, EventDirection, gehan_scores};
pub use interval::{EffectInterval, Sides, m_statistic_interval};

use crate::signed_rank::{self, SignedRankError, average_ranks};
use epistat_rng::Stream;
use epistat_stats::dist::normal;
use epistat_stats::quantile::type7_unsorted;
use epistat_stats::sum::lanes;

/// What goes wrong in a sensitivity analysis.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub(crate) enum SensitivityError {
    /// `gamma` below 1 or not finite.
    Gamma(f64),
    /// A response that is not finite.
    NotFinite,
    /// No pair with a non-zero difference, or no informative set.
    NoInformation,
    /// An input with no rows: the differences, the sets or the strata.
    Empty(&'static str),
    /// A matched set with fewer than two units.
    SetTooSmall,
    /// The scale of the scores, a quantile of the differences within sets,
    /// is zero.
    ZeroScale,
    /// A tuning value outside its range.
    Parameter(&'static str),
    /// The variance of the statistic is zero.
    ZeroVariance,
    /// From the exact signed rank distribution.
    SignedRank(SignedRankError),
}

impl Display for SensitivityError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gamma(g) => write!(f, "gamma must be at least 1, got {g}"),
            Self::NotFinite => write!(f, "a response is not finite"),
            Self::NoInformation => write!(f, "no pair has a non-zero difference"),
            Self::Empty(what) => write!(f, "{what} is empty"),
            Self::SetTooSmall => write!(f, "a matched set has fewer than two units"),
            Self::ZeroScale => write!(
                f,
                "the scale of the differences within sets is zero; increase lambda, or for a binary outcome use binary_bounds"
            ),
            Self::Parameter(what) => write!(f, "{what} is out of range"),
            Self::ZeroVariance => write!(f, "the variance of the statistic is zero"),
            Self::SignedRank(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for SensitivityError {}

impl From<SignedRankError> for SensitivityError {
    fn from(e: SignedRankError) -> Self {
        Self::SignedRank(e)
    }
}

fn check_gamma(gamma: f64) -> Result<(), Error> {
    if gamma.is_finite() && gamma >= 1.0 {
        Ok(())
    } else {
        Err(SensitivityError::Gamma(gamma).into())
    }
}

/// How the p-value bounds of the signed rank test are computed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WilcoxonDistribution {
    /// The normal approximation.
    Normal,
    /// The exact distribution, for up to a few hundred pairs.
    Exact,
}

/// The bounds of the signed rank test at one `gamma`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WilcoxonBounds {
    gamma: f64,
    pairs: usize,
    statistic: f64,
    p_lower: f64,
    p_upper: f64,
}

impl WilcoxonBounds {
    /// The sensitivity parameter.
    #[must_use]
    pub const fn gamma(&self) -> f64 {
        self.gamma
    }

    /// The number of pairs with a non-zero difference.
    #[must_use]
    pub const fn pairs(&self) -> usize {
        self.pairs
    }

    /// The signed rank statistic, the rank sum of the positive differences.
    #[must_use]
    pub const fn statistic(&self) -> f64 {
        self.statistic
    }

    /// The smaller bound of the one-sided p-value.
    #[must_use]
    pub const fn p_lower(&self) -> f64 {
        self.p_lower
    }

    /// The larger bound of the one-sided p-value.
    #[must_use]
    pub const fn p_upper(&self) -> f64 {
        self.p_upper
    }
}

/// The bounds of the one-sided signed rank test of positive differences.
///
/// # Errors
///
/// [`Error::Input`] for a `gamma` below 1, [`Error::Invalid`] for a
/// difference that is not finite, [`Error::NoInformation`] when every
/// difference is zero, and the errors of the exact distribution.
pub fn wilcoxon_bounds(
    differences: &[f64],
    gamma: f64,
    distribution: WilcoxonDistribution,
) -> Result<WilcoxonBounds, Error> {
    check_gamma(gamma)?;
    SignedRanks::new(differences)?.bounds(gamma, distribution)
}

/// The sensitivity value of the one-sided signed rank test: the smallest
/// `gamma` at which the upper bound of the p-value reaches the alpha of
/// `level`, found as [`sensitivity_value`] does. The ranks are computed once.
///
/// # Errors
///
/// As [`wilcoxon_bounds`].
pub fn wilcoxon_sensitivity_value(
    differences: &[f64],
    level: Level,
    distribution: WilcoxonDistribution,
) -> Result<f64, Error> {
    let ranks = SignedRanks::new(differences)?;
    sensitivity_value(level, |gamma| {
        ranks.bounds(gamma, distribution).map(|b| b.p_upper)
    })
}

/// The ranks of the non-zero differences and the signed rank statistic.
struct SignedRanks {
    ranks: Vec<f64>,
    statistic: f64,
}

impl SignedRanks {
    fn new(differences: &[f64]) -> Result<Self, Error> {
        if differences.is_empty() {
            return Err(SensitivityError::Empty("differences").into());
        }
        check::finite("differences", differences)?;
        let kept: Vec<f64> = differences.iter().copied().filter(|d| *d != 0.0).collect();
        if kept.is_empty() {
            return Err(SensitivityError::NoInformation.into());
        }
        let absolute: Vec<f64> = kept.iter().map(|d| d.abs()).collect();
        let ranks = average_ranks(&absolute)?;
        let statistic = lanes::sum_map2(&ranks, &kept, |r, d| if d > 0.0 { r } else { 0.0 });
        Ok(Self { ranks, statistic })
    }

    fn bounds(
        &self,
        gamma: f64,
        distribution: WilcoxonDistribution,
    ) -> Result<WilcoxonBounds, Error> {
        check_gamma(gamma)?;
        let p_plus = gamma / (1.0 + gamma);
        let p_minus = 1.0 / (1.0 + gamma);
        let tail = |p: f64| -> Result<f64, Error> {
            match distribution {
                WilcoxonDistribution::Normal => {
                    signed_rank::normal_upper_tail(&self.ranks, self.statistic, p)
                        .ok_or(SensitivityError::ZeroVariance.into())
                }
                WilcoxonDistribution::Exact => Ok(signed_rank::exact_upper_tail(
                    &self.ranks,
                    self.statistic,
                    p,
                )?),
            }
        };
        Ok(WilcoxonBounds {
            gamma,
            pairs: self.ranks.len(),
            statistic: self.statistic,
            p_lower: tail(p_minus)?,
            p_upper: tail(p_plus)?,
        })
    }
}

/// The sensitivity value: the smallest `gamma` at which `p_upper(gamma)`, the
/// upper bound of a one-sided p-value, reaches the alpha of `level` \[5\].
///
/// The alpha is the significance level of the one-sided test, as it is for
/// every sensitivity value in this module: `Level::alpha(0.05)` compares the
/// bound with 0.05 itself, and `Level::confidence(0.95)` with `1 - 0.95`,
/// which is not the same double.
///
/// `p_upper` must not decrease in `gamma`, which holds for every bound in
/// this module. The search doubles `gamma` from 2 until the bound reaches
/// `alpha` and then bisects to adjacent doubles, so the value is the crossing
/// to the last bit of the bracket. The result is 1 when the bound reaches
/// `alpha` already at $\Gamma = 1$, where the test is not significant without
/// hidden bias, and infinite when it stays below `alpha` up to
/// $\Gamma = 2^{64}$.
///
/// # Errors
///
/// [`crate::Error`] for a bound that is not a number, and those of
/// `p_upper`.
pub fn sensitivity_value<E: From<Error>>(
    level: Level,
    mut p_upper: impl FnMut(f64) -> Result<f64, E>,
) -> Result<f64, E> {
    let alpha = level.alpha_value();
    let mut reached = |gamma: f64| -> Result<bool, E> {
        let p = p_upper(gamma)?;
        if p.is_nan() {
            return Err(Error::from(SensitivityError::Parameter("a p-value bound")).into());
        }
        Ok(p >= alpha)
    };
    if reached(1.0)? {
        return Ok(1.0);
    }
    let mut low = 1.0_f64;
    let mut high = 2.0_f64;
    while !reached(high)? {
        low = high;
        high *= 2.0;
        if high > 18_446_744_073_709_551_616.0 {
            return Ok(f64::INFINITY);
        }
    }
    loop {
        let mid = low + (high - low) / 2.0;
        if mid <= low || mid >= high {
            return Ok(high);
        }
        if reached(mid)? {
            high = mid;
        } else {
            low = mid;
        }
    }
}

/// The amplification of a sensitivity parameter \[6\], as
/// `sensitivitymv::amplify`: the `delta` that goes with `lambda` for a given
/// `gamma`, where an unmeasured covariate that multiplies the odds of
/// treatment by `lambda` and the odds of a positive pair difference by
/// `delta` is equivalent to $\Gamma = (\lambda \delta + 1) / (\lambda + \delta)$.
/// Solving for $\delta$ gives $(\Gamma \lambda - 1) / (\lambda - \Gamma)$. The
/// relation is symmetric, so the same function gives `lambda` from `delta`.
/// An infinite `lambda` gives `gamma`.
///
/// # Errors
///
/// [`Error::Input`] for a `gamma` below 1, [`Error::Invalid`] for a
/// `lambda` that is not a number, and [`Error::Undefined`] when
/// $\lambda \le \Gamma$, for which no $\delta$ exists.
pub fn amplify(gamma: f64, lambda: f64) -> Result<f64, Error> {
    check_gamma(gamma)?;
    if lambda.is_nan() {
        return Err(SensitivityError::Parameter("lambda").into());
    }
    if lambda <= gamma {
        return Err(crate::error::undefined(
            "the amplification",
            "lambda is not above gamma",
        ));
    }
    if lambda.is_infinite() {
        return Ok(gamma);
    }
    Ok((gamma * lambda - 1.0) / (lambda - gamma))
}

/// The signed rank statistic of the sorted differences shifted by `tau`, with
/// the zeros at the lowest ranks and tied absolute values at their average
/// rank. The shifted differences below `tau` and above it are each in order of
/// their absolute values, so the ranks come from one merge.
#[expect(clippy::float_cmp, reason = "tied values are equal")]
fn shifted_statistic(sorted: &[f64], tau: f64) -> f64 {
    let n = sorted.len();
    let below = sorted.partition_point(|d| d - tau < 0.0);
    let zeros = sorted[below..].partition_point(|d| d - tau == 0.0);
    let mut negative = below;
    let mut positive = below + zeros;
    let mut used = zeros;
    let mut statistic = 0.0;
    while negative > 0 || positive < n {
        let low = if negative > 0 {
            (sorted[negative - 1] - tau).abs()
        } else {
            f64::INFINITY
        };
        let high = if positive < n {
            sorted[positive] - tau
        } else {
            f64::INFINITY
        };
        let value = low.min(high);
        let mut from_below = 0;
        while negative > 0 && (sorted[negative - 1] - tau).abs() == value {
            negative -= 1;
            from_below += 1;
        }
        let mut from_above = 0;
        while positive < n && sorted[positive] - tau == value {
            positive += 1;
            from_above += 1;
        }
        let group = from_below + from_above;
        // The group takes ranks used + 1 ..= used + group.
        let mean = (2 * used + 1 + group) as f64 / 2.0;
        statistic += from_above as f64 * mean;
        used += group;
    }
    statistic
}

/// The bounds of the Hodges-Lehmann estimate of the shift at one `gamma`.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HodgesLehmannBounds {
    gamma: f64,
    lower: f64,
    upper: f64,
}

impl HodgesLehmannBounds {
    /// The sensitivity parameter.
    #[must_use]
    pub const fn gamma(&self) -> f64 {
        self.gamma
    }

    /// The lower bound of the estimate.
    #[must_use]
    pub const fn lower(&self) -> f64 {
        self.lower
    }

    /// The upper bound of the estimate.
    #[must_use]
    pub const fn upper(&self) -> f64 {
        self.upper
    }
}

/// The bounds of the Hodges-Lehmann estimate of the shift of paired
/// differences, for each `gamma`.
///
/// # Errors
///
/// [`Error::Input`] for a `gamma` below 1, [`Error::Invalid`] for a
/// difference that is not finite, [`Error::NoInformation`] for no pairs,
/// and an error when the range of the differences is not finite, since a
/// shifted difference could then overflow.
pub fn hodges_lehmann_bounds(
    differences: &[f64],
    gammas: &[f64],
) -> Result<Vec<HodgesLehmannBounds>, Error> {
    for g in gammas {
        check_gamma(*g)?;
    }
    check::finite("differences", differences)?;
    let n = differences.len();
    if n == 0 {
        return Err(SensitivityError::Empty("differences").into());
    }
    let mut sorted = differences.to_vec();
    sorted.sort_by(f64::total_cmp);
    // Every shift tried lies between the smallest and the largest difference.
    if !(sorted[n - 1] - sorted[0]).is_finite() {
        return Err(SensitivityError::SignedRank(SignedRankError::NotFinite).into());
    }
    let negative_zero = sorted.iter().any(|d| *d == 0.0 && d.is_sign_negative());
    let total = (n * (n + 1)) as f64 / 2.0;
    let mut walsh = WalshSearch::new(&sorted);
    let mut out = Vec::with_capacity(gammas.len());
    for &gamma in gammas {
        let t_low = total / (1.0 + gamma);
        let t_high = total * gamma / (1.0 + gamma);
        // Upper bound: the first average above which T is at most t_low.
        let upper = walsh.first_crossing(|tau| shifted_statistic(&sorted, tau) <= t_low);
        // Lower bound: the first average above which T is below t_high.
        let lower = walsh.first_crossing(|tau| shifted_statistic(&sorted, tau) < t_high);
        // A zero average is -0.0 when a difference is.
        let sign = |v: f64| if v == 0.0 && negative_zero { -0.0 } else { v };
        out.push(HodgesLehmannBounds {
            gamma,
            lower: sign(lower),
            upper: sign(upper),
        });
    }
    Ok(out)
}

/// The smallest `gamma` at which the lower bound of the Hodges-Lehmann
/// estimate of [`hodges_lehmann_bounds`] reaches `tau0`, for example 0 for no
/// effect.
///
/// The lower bound at $\Gamma$ is at most $\tau_0$ = `tau0` when the signed
/// rank statistic $T^{\ast}$, taken just above the largest Walsh average
/// $v^{\ast} \le \tau_0$, is below $\Gamma n (n + 1) / \bigl(2 (1 + \Gamma)\bigr)$.
/// With $N = n (n + 1) / 2$ this holds for every
/// $\Gamma > T^{\ast} / (N - T^{\ast})$, which is the value returned. It is 1
/// when the bound is at or below $\tau_0$ already at $\Gamma = 1$, and
/// infinite when no Walsh average is at or below $\tau_0$, or $T^{\ast} = N$,
/// so that no $\Gamma$ brings the bound there. $T^{\ast}$ is a sum of half-integers and
/// exact, so the value is one division.
///
/// # Errors
///
/// As [`hodges_lehmann_bounds`], and [`crate::Error`] for a
/// `tau0` that is not finite.
pub fn hodges_lehmann_gamma(differences: &[f64], tau0: f64) -> Result<f64, Error> {
    check::finite("differences", differences)?;
    check::finite("tau0", &[tau0])?;
    let n = differences.len();
    if n == 0 {
        return Err(SensitivityError::Empty("differences").into());
    }
    let mut sorted = differences.to_vec();
    sorted.sort_by(f64::total_cmp);
    if !(sorted[n - 1] - sorted[0]).is_finite() {
        return Err(SensitivityError::SignedRank(SignedRankError::NotFinite).into());
    }
    // The largest Walsh average at or below tau0, by a pointer per row that
    // moves down as the row moves up.
    let mut largest: Option<f64> = None;
    let mut column = n;
    for row in 0..n {
        while column > row && sorted[row].midpoint(sorted[column - 1]) > tau0 {
            column -= 1;
        }
        if column <= row {
            break;
        }
        let v = sorted[row].midpoint(sorted[column - 1]);
        if largest.is_none_or(|best| v > best) {
            largest = Some(v);
        }
    }
    let Some(largest) = largest else {
        return Ok(f64::INFINITY);
    };
    let mut walsh = WalshSearch::new(&sorted);
    let tau = match walsh.cut_above(largest) {
        Some(next) => largest + (next - largest) / 2.0,
        None => largest + 1.0,
    };
    let statistic = shifted_statistic(&sorted, tau);
    let total = (n * (n + 1)) as f64 / 2.0;
    if statistic >= total {
        return Ok(f64::INFINITY);
    }
    Ok((statistic / (total - statistic)).max(1.0))
}

/// Search among the Walsh averages $(d_i + d_j) / 2$, $i \le j$, of sorted
/// differences, without listing them.
struct WalshSearch<'a> {
    sorted: &'a [f64],
    /// Per row, the first column of the averages still possible.
    first: Vec<usize>,
    /// Per row, one past the last column of those.
    end: Vec<usize>,
    /// Per row, the first column whose average is above the value last tried.
    cut: Vec<usize>,
    /// The generator of the pivots, seeded at `GAMMA` so that its first draw
    /// is `mix64(2 GAMMA)`.
    stream: Stream,
}

impl<'a> WalshSearch<'a> {
    fn new(sorted: &'a [f64]) -> Self {
        let n = sorted.len();
        Self {
            sorted,
            first: Vec::with_capacity(n),
            end: Vec::with_capacity(n),
            cut: vec![0; n],
            stream: Stream::seeded(Seed(epistat_rng::GAMMA)),
        }
    }

    fn average(&self, row: usize, column: usize) -> f64 {
        self.sorted[row].midpoint(self.sorted[column])
    }

    /// Fill `cut` with, per row, the first column from the diagonal on whose
    /// average is above `value`, and return the smallest average above `value`
    /// anywhere, or `None` when there is none.
    fn cut_above(&mut self, value: f64) -> Option<f64> {
        let n = self.sorted.len();
        let mut columns = n;
        let mut next: Option<f64> = None;
        for row in 0..n {
            while columns > 0 && self.average(row, columns - 1) > value {
                columns -= 1;
            }
            let cut = columns.max(row);
            self.cut[row] = cut;
            if cut < n {
                let candidate = self.average(row, cut);
                if next.is_none_or(|best| candidate < best) {
                    next = Some(candidate);
                }
            }
        }
        next
    }

    /// The smallest average `v` such that `above(tau)` holds for `tau` halfway
    /// between `v` and the next larger average, or `v + 1` when there is none.
    /// `above` must go from false to true as `tau` increases, and be true above
    /// every average.
    fn first_crossing(&mut self, above: impl Fn(f64) -> bool) -> f64 {
        let n = self.sorted.len();
        self.first.clear();
        self.first.extend(0..n);
        self.end.clear();
        self.end.resize(n, n);
        // The answer is in (low, high]: `high` is known to cross, and every
        // average up to `low` is known not to.
        let mut high = self.sorted[n - 1];
        loop {
            let mut active = 0_usize;
            let mut least: Option<f64> = None;
            for row in 0..n {
                if self.first[row] < self.end[row] {
                    active += self.end[row] - self.first[row];
                    let candidate = self.average(row, self.first[row]);
                    if least.is_none_or(|best| candidate < best) {
                        least = Some(candidate);
                    }
                }
            }
            let Some(least) = least else { return high };
            if least >= high {
                return high;
            }
            // A random average of the active ones below `high`; the least
            // one when the draws keep landing on `high`.
            let mut pivot = least;
            for _ in 0..4 {
                let bound = u64::try_from(active).unwrap_or(u64::MAX);
                let mut draw = usize::try_from(self.stream.next_u64() % bound).unwrap_or(0);
                let mut row = 0;
                while draw >= self.end[row].saturating_sub(self.first[row]) {
                    draw -= self.end[row].saturating_sub(self.first[row]);
                    row += 1;
                }
                let candidate = self.average(row, self.first[row] + draw);
                if candidate < high {
                    pivot = candidate;
                    break;
                }
            }
            let next = self.cut_above(pivot);
            let tau = match next {
                Some(next) => pivot + (next - pivot) / 2.0,
                None => pivot + 1.0,
            };
            if above(tau) {
                high = pivot;
                for row in 0..n {
                    self.end[row] = self.end[row].min(self.cut[row]);
                }
            } else {
                for row in 0..n {
                    self.first[row] = self.first[row].max(self.cut[row]);
                }
            }
        }
    }
}

epistat_core::spec! {
    /// The scores of an m-statistic over matched sets. The defaults are
    /// Huber's m-statistic as `sensitivitymv::senmv` has it: no inner trim,
    /// outer trim 2.5, the median scale.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct MScore {
        optional {
            /// The inner trim `a` in units of the scale. Default 0.
            inner / get_inner: f64 = 0.0, r "inner";
            /// The outer trim `b`; infinite for no trimming. Default 2.5.
            trim / get_trim: f64 = 2.5, r "trim";
            /// The quantile of the differences within sets that sets the
            /// scale. Default 1/2, the median.
            lambda / get_lambda: OpenProbability = OpenProbability::HALF, r "lambda";
            /// What the scores estimate. Default Huber's m-statistic.
            estimand / get_estimand: ScoreEstimand = ScoreEstimand::Huber, r "TonT";
        }
    }
}

/// What the scores of an m-statistic estimate, R's `TonT`.
///
/// In a set of `m` units, unit `j`'s sum of `psi` over the other units is
/// divided by `m` for Huber's m-statistic and by `m - 1` and the number of
/// sets for the treatment-on-the-treated statistic.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ScoreEstimand {
    /// Huber's m-statistic, a constant additive effect. R's `TonT = FALSE`.
    #[default]
    Huber,
    /// The effect on the treated: with `b` infinite, the mean over sets of
    /// the difference between the treated unit and its controls. R's
    /// `TonT = TRUE`.
    TreatedOnTreated,
}

impl Default for MScore {
    fn default() -> Self {
        Self::new()
    }
}

/// The scores of every unit of every set, the treated unit first in each.
///
/// # Errors
///
/// [`Error::Invalid`] for a matched set of fewer than two units, a response
/// that is not finite or a parameter of `spec` out of range, and
/// [`Error::ZeroScale`] when the scale of the differences is zero.
pub fn m_scores(sets: &[Vec<f64>], spec: &MScore) -> Result<Vec<Vec<f64>>, Error> {
    if !(spec.inner >= 0.0 && spec.inner <= spec.trim) {
        return Err(SensitivityError::Parameter("inner trim").into());
    }
    if sets.is_empty() {
        return Err(SensitivityError::Empty("sets").into());
    }
    for (row, set) in sets.iter().enumerate() {
        if set.len() < 2 {
            return Err(SensitivityError::SetTooSmall.into());
        }
        finite_set("sets", row, set)?;
    }
    let rescale = spec.trim < f64::INFINITY || spec.inner > 0.0;
    let scale = if rescale {
        let mut all = Vec::new();
        for set in sets {
            for (j, a) in set.iter().enumerate() {
                for (k, b) in set.iter().enumerate() {
                    if j != k {
                        all.push((a - b).abs());
                    }
                }
            }
        }
        let h = type7_unsorted(&mut all, spec.lambda.value()).ok_or(SensitivityError::NotFinite)?;
        if h > 0.0 {
            h
        } else {
            return Err(SensitivityError::ZeroScale.into());
        }
    } else {
        1.0
    };
    let psi = |x: f64| -> f64 {
        if !rescale {
            return x;
        }
        let z = x / scale;
        let magnitude = if spec.trim < f64::INFINITY && spec.inner < spec.trim {
            ((z.abs() - spec.inner).max(0.0) / (spec.trim - spec.inner)).min(1.0)
        } else if spec.trim < f64::INFINITY {
            f64::from(z.abs() > spec.inner)
        } else {
            (z.abs() - spec.inner).max(0.0)
        };
        if z > 0.0 {
            magnitude
        } else if z < 0.0 {
            -magnitude
        } else {
            0.0
        }
    };
    let n_sets = sets.len() as f64;
    Ok(sets
        .iter()
        .map(|set| {
            let m = set.len() as f64;
            set.iter()
                .enumerate()
                .map(|(j, a)| {
                    let mut sum = 0.0;
                    for (k, b) in set.iter().enumerate() {
                        if k != j {
                            sum += psi(a - b);
                        }
                    }
                    match spec.estimand {
                        ScoreEstimand::Huber => sum / m,
                        ScoreEstimand::TreatedOnTreated => sum / (m - 1.0) / n_sets,
                    }
                })
                .collect()
        })
        .collect())
}

/// The bound of a test on the treated unit's score summed over sets.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SetBounds {
    gamma: f64,
    statistic: f64,
    expectation: f64,
    variance: f64,
    deviate: f64,
    p_upper: f64,
}

impl SetBounds {
    /// The sensitivity parameter.
    #[must_use]
    pub const fn gamma(&self) -> f64 {
        self.gamma
    }

    /// The sum over sets of the treated unit's score.
    #[must_use]
    pub const fn statistic(&self) -> f64 {
        self.statistic
    }

    /// The largest expectation of the statistic under `gamma`.
    #[must_use]
    pub const fn expectation(&self) -> f64 {
        self.expectation
    }

    /// The variance at that expectation.
    #[must_use]
    pub const fn variance(&self) -> f64 {
        self.variance
    }

    /// The standardised statistic, $(T - \text{expectation}) / \sqrt{\text{variance}}$.
    #[must_use]
    pub const fn deviate(&self) -> f64 {
        self.deviate
    }

    /// The upper bound of the one-sided p-value, the normal tail of the
    /// deviate.
    #[must_use]
    pub const fn p_upper(&self) -> f64 {
        self.p_upper
    }
}

/// The bound of the one-sided test from the scores of matched sets, the
/// treated unit's score first in each.
///
/// # Errors
///
/// [`Error::Input`] for a `gamma` below 1, [`Error::Invalid`] for a matched
/// set of fewer than two units or a score that is not finite, and
/// [`Error::ZeroVariance`] when the null variance is zero.
pub fn set_bounds(scores: &[Vec<f64>], gamma: f64) -> Result<SetBounds, Error> {
    check_gamma(gamma)?;
    if scores.is_empty() {
        return Err(SensitivityError::Empty("scores").into());
    }
    let mut statistic = 0.0;
    let mut expectation = 0.0;
    let mut variance = 0.0;
    for (row, set) in scores.iter().enumerate() {
        if set.len() < 2 {
            return Err(SensitivityError::SetTooSmall.into());
        }
        finite_set("scores", row, set)?;
        statistic += set[0];
        let mut sorted = set.clone();
        sorted.sort_by(f64::total_cmp);
        let m = sorted.len();
        let mut best_mean = f64::NEG_INFINITY;
        let mut best_var = f64::NEG_INFINITY;
        for a in 1..m {
            let (low, high) = sorted.split_at(a);
            let denom = a as f64 + gamma * (m - a) as f64;
            let low_sum: f64 = low.iter().sum();
            let high_sum: f64 = high.iter().sum();
            let low_sq: f64 = low.iter().map(|v| v * v).sum();
            let high_sq: f64 = high.iter().map(|v| v * v).sum();
            let mean = (low_sum + gamma * high_sum) / denom;
            let var = (low_sq + gamma * high_sq) / denom - mean * mean;
            if mean > best_mean {
                best_mean = mean;
                best_var = var;
            } else if mean.total_cmp(&best_mean).is_eq() {
                best_var = best_var.max(var);
            }
        }
        expectation += best_mean;
        variance += best_var;
    }
    if !(variance > 0.0 && variance.is_finite()) {
        return Err(SensitivityError::ZeroVariance.into());
    }
    let deviate = (statistic - expectation) / variance.sqrt();
    Ok(SetBounds {
        gamma,
        statistic,
        expectation,
        variance,
        deviate,
        p_upper: normal::cdf(-deviate),
    })
}

/// The sensitivity value of a test on the treated unit's score summed over
/// sets: the smallest `gamma` at which the upper bound of [`set_bounds`]
/// reaches the alpha of `level`. The scores can be those of [`m_scores`] or
/// [`gehan_scores`], or any scores fixed under the null hypothesis.
///
/// # Errors
///
/// As [`set_bounds`] and [`sensitivity_value`].
pub fn scores_sensitivity_value(scores: &[Vec<f64>], level: Level) -> Result<f64, Error> {
    sensitivity_value(level, |gamma| set_bounds(scores, gamma).map(|b| b.p_upper))
}

/// The m-statistic bound for matched sets of raw responses, the treated unit
/// first in each: [`m_scores`] followed by [`set_bounds`].
///
/// # Errors
///
/// Those of the two.
pub fn matched_sets_bounds(
    sets: &[Vec<f64>],
    gamma: f64,
    spec: &MScore,
) -> Result<SetBounds, Error> {
    set_bounds(&m_scores(sets, spec)?, gamma)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pivots come from the SplitMix64 counter that started at `GAMMA`
    /// and was advanced before each draw: `Stream::seeded(GAMMA)` gives the
    /// same draws, so the search visits the same pivots.
    #[test]
    fn the_pivot_stream_is_the_counter_from_gamma() {
        let mut stream = Stream::seeded(epistat_core::Seed(epistat_rng::GAMMA));
        let mut state = epistat_rng::GAMMA;
        for _ in 0..1000 {
            state = state.wrapping_add(epistat_rng::GAMMA);
            assert_eq!(stream.next_u64(), epistat_rng::mix64(state));
        }
    }

    /// The bounds from all the Walsh averages, sorted, bisected one by one.
    fn reference(differences: &[f64], gammas: &[f64]) -> Vec<HodgesLehmannBounds> {
        let shifted = |tau: f64| -> f64 {
            let s: Vec<f64> = differences.iter().map(|d| d - tau).collect();
            let a: Vec<f64> = s.iter().map(|d| d.abs()).collect();
            let ranks = average_ranks(&a).unwrap();
            ranks
                .iter()
                .zip(&s)
                .filter(|(_, d)| **d > 0.0)
                .map(|(r, _)| *r)
                .sum()
        };
        let n = differences.len();
        let mut walsh = Vec::new();
        for i in 0..n {
            for j in i..n {
                walsh.push(differences[i].midpoint(differences[j]));
            }
        }
        walsh.sort_by(f64::total_cmp);
        walsh.dedup();
        let k = walsh.len();
        let representative = |m: usize| -> f64 {
            if m == 0 {
                walsh[0] - 1.0
            } else if m == k {
                walsh[k - 1] + 1.0
            } else {
                walsh[m - 1] + (walsh[m] - walsh[m - 1]) / 2.0
            }
        };
        let total = (n * (n + 1)) as f64 / 2.0;
        let mut out = Vec::new();
        for &gamma in gammas {
            let t_low = total / (1.0 + gamma);
            let t_high = total * gamma / (1.0 + gamma);
            let (mut lo, mut hi) = (0, k);
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if shifted(representative(mid)) <= t_low {
                    hi = mid;
                } else {
                    lo = mid + 1;
                }
            }
            let upper = if lo == 0 { walsh[0] } else { walsh[lo - 1] };
            let (mut lo, mut hi) = (0, k);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if shifted(representative(mid)) >= t_high {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            let lower = if lo == k { walsh[k - 1] } else { walsh[lo] };
            out.push(HodgesLehmannBounds {
                gamma,
                lower,
                upper,
            });
        }
        out
    }

    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
    }

    #[test]
    fn hodges_lehmann_equals_the_listing_of_all_averages_to_the_bit() {
        let gammas = [1.0, 1.1, 1.5, 2.0, 3.7, 9.0];
        let mut rng = Lcg(12345);
        for case in 0..400 {
            let n = 1 + (rng.next() % 120) as usize;
            let kind = case % 4;
            let d: Vec<f64> = (0..n)
                .map(|_| match kind {
                    // Continuous.
                    0 => (rng.next() % 1_000_000) as f64 / 1000.0 - 400.0,
                    // Small integers, many ties and zeros.
                    1 => (rng.next() % 9) as f64 - 3.0,
                    // Halves and negative zeros.
                    2 => {
                        let v = (rng.next() % 7) as f64 / 2.0 - 1.5;
                        if v == 0.0 && rng.next().is_multiple_of(2) {
                            -0.0
                        } else {
                            v
                        }
                    }
                    // Mostly positive.
                    _ => (rng.next() % 100) as f64 / 10.0 - 1.0,
                })
                .collect();
            let want = reference(&d, &gammas);
            let got = hodges_lehmann_bounds(&d, &gammas).unwrap();
            for (w, g) in want.iter().zip(&got) {
                assert_eq!(w.lower.to_bits(), g.lower.to_bits(), "case {case} lower");
                assert_eq!(w.upper.to_bits(), g.upper.to_bits(), "case {case} upper");
            }
        }
    }

    #[test]
    fn hodges_lehmann_takes_more_than_five_thousand_pairs() {
        let mut rng = Lcg(7);
        let d: Vec<f64> = (0..40_000)
            .map(|_| (rng.next() % 2_000_001) as f64 / 1000.0 - 900.0)
            .collect();
        let b = hodges_lehmann_bounds(&d, &[1.0, 2.0]).unwrap();
        assert!(b[0].lower <= b[0].upper);
        assert!(b[1].lower <= b[0].lower && b[0].upper <= b[1].upper);
    }

    #[test]
    fn gamma_one_signed_rank_bounds_coincide() {
        let d = [1.2, -0.4, 2.2, 0.7, 3.1, -1.5, 0.9];
        let b = wilcoxon_bounds(&d, 1.0, WilcoxonDistribution::Normal).unwrap();
        assert!((b.p_lower - b.p_upper).abs() < 1e-15);
        let e = wilcoxon_bounds(&d, 1.0, WilcoxonDistribution::Exact).unwrap();
        assert!((e.p_lower - e.p_upper).abs() < 1e-15);
    }

    #[test]
    fn bounds_widen_with_gamma() {
        let d = [1.2, -0.4, 2.2, 0.7, 3.1, -1.5, 0.9, 2.4, 1.1];
        let a = wilcoxon_bounds(&d, 1.5, WilcoxonDistribution::Exact).unwrap();
        let b = wilcoxon_bounds(&d, 3.0, WilcoxonDistribution::Exact).unwrap();
        assert!(b.p_upper > a.p_upper);
        assert!(b.p_lower < a.p_lower);
    }

    #[test]
    fn hodges_lehmann_at_gamma_one_is_the_median_walsh_average() {
        let d = [1.0, 2.0, 4.0, 7.0, 8.0];
        let b = hodges_lehmann_bounds(&d, &[1.0]).unwrap();
        // The 15 Walsh averages have median 4.5.
        assert!(b[0].lower <= 4.5 && 4.5 <= b[0].upper);
    }

    #[test]
    fn hodges_lehmann_bounds_are_ordered_and_widen() {
        let d = [0.3, 1.2, -0.5, 2.0, 1.7, 0.9, 2.6, 0.1];
        let b = hodges_lehmann_bounds(&d, &[1.0, 1.5, 2.0]).unwrap();
        assert!(b[1].lower <= b[0].lower && b[0].upper <= b[1].upper);
        assert!(b[2].lower <= b[1].lower && b[1].upper <= b[2].upper);
    }

    #[test]
    fn set_bound_at_gamma_one_has_the_plain_expectation() {
        let scores = vec![vec![0.5, -0.1, -0.4], vec![0.2, 0.3, -0.5]];
        let b = set_bounds(&scores, 1.0).unwrap();
        assert!(b.expectation.abs() < 1e-12);
    }

    #[test]
    fn invalid_input_is_an_error() {
        assert!(wilcoxon_bounds(&[1.0], 0.5, WilcoxonDistribution::Normal).is_err());
        assert!(wilcoxon_bounds(&[0.0, 0.0], 1.0, WilcoxonDistribution::Normal).is_err());
        assert!(m_scores(&[vec![1.0]], &MScore::default()).is_err());
        assert!(m_scores(&[vec![1.0, 1.0], vec![2.0, 2.0]], &MScore::default()).is_err());
    }

    #[test]
    fn hodges_lehmann_gamma_is_where_the_lower_bound_reaches_the_value() {
        // Just above the value the lower bound is at or below tau0, and just
        // below it above; the margin 1e-9 relative is far above the rounding
        // of gamma / (1 + gamma) in the bound.
        let mut rng = Lcg(99);
        for case in 0..200 {
            let n = 3 + (rng.next() % 60) as usize;
            let d: Vec<f64> = (0..n)
                .map(|_| match case % 3 {
                    0 => (rng.next() % 10_000) as f64 / 1000.0 - 2.0,
                    1 => (rng.next() % 7) as f64 - 1.0,
                    _ => (rng.next() % 9) as f64 / 2.0 - 0.5,
                })
                .collect();
            for tau0 in [0.0, 0.5, 1.0] {
                let g = hodges_lehmann_gamma(&d, tau0).unwrap();
                let at_one = hodges_lehmann_bounds(&d, &[1.0]).unwrap()[0].lower;
                if g.to_bits() == 1.0_f64.to_bits() {
                    let above = hodges_lehmann_bounds(&d, &[1.0 + 1e-9]).unwrap()[0].lower;
                    assert!(above <= tau0 || at_one <= tau0, "case {case}");
                    continue;
                }
                if g.is_infinite() {
                    let far = hodges_lehmann_bounds(&d, &[1e12]).unwrap()[0].lower;
                    assert!(far > tau0, "case {case} {far}");
                    continue;
                }
                let b = hodges_lehmann_bounds(&d, &[g * (1.0 - 1e-9), g * (1.0 + 1e-9)]).unwrap();
                assert!(b[0].lower > tau0, "case {case} below {g}: {}", b[0].lower);
                assert!(b[1].lower <= tau0, "case {case} above {g}: {}", b[1].lower);
            }
        }
    }

    #[test]
    fn the_sensitivity_value_is_the_crossing() {
        let d: Vec<f64> = (0..40).map(|i| f64::from(i % 7) - 1.5).collect();
        let five = Level::alpha(0.05).unwrap();
        let g = wilcoxon_sensitivity_value(&d, five, WilcoxonDistribution::Normal).unwrap();
        let below = wilcoxon_bounds(&d, g * (1.0 - 1e-12), WilcoxonDistribution::Normal).unwrap();
        let at = wilcoxon_bounds(&d, g, WilcoxonDistribution::Normal).unwrap();
        assert!(below.p_upper < 0.05 && at.p_upper >= 0.05);
        // Not significant without hidden bias.
        let none = [1.0, -1.0, 2.0, -2.0];
        assert_eq!(
            wilcoxon_sensitivity_value(&none, five, WilcoxonDistribution::Exact).unwrap(),
            1.0
        );
    }

    #[test]
    fn amplification_inverts_its_relation() {
        let (gamma, lambda) = (2.0, 3.0);
        let delta = amplify(gamma, lambda).unwrap();
        assert!(((lambda * delta + 1.0) / (lambda + delta) - gamma).abs() < 1e-15);
        assert_eq!(amplify(gamma, f64::INFINITY).unwrap(), gamma);
        assert_eq!(
            epistat_core::Classify::code(&amplify(gamma, 1.5).unwrap_err()),
            epistat_core::Concept::Undefined
        );
        assert!(amplify(0.5, 3.0).is_err());
        assert!(amplify(2.0, f64::NAN).is_err());
    }

    #[test]
    fn hodges_lehmann_with_overflowing_shift_is_an_error() {
        let d = [1.7e308, -1.7e308, 1.0e308, -1.0e308, 5.0e307];
        assert!(hodges_lehmann_bounds(&d, &[1.0, 2.0]).is_err());
    }
}
