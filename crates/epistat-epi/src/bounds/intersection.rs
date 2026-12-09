//! Inference on intersection bounds, ends that are the largest or smallest
//! of several estimated bounding functions, by the method of Chernozhukov,
//! Lee and Rosen (2013) for a finite set of functions: a half-median-unbiased
//! estimate of each end, a one-sided confidence limit, and intervals for the
//! parameter and for the set it is identified to.
//!
//! # The problem
//!
//! A parameter $\theta$ lies between a lower end that is the largest of the
//! lower bounding functions and an upper end that is the smallest of the
//! upper ones,
//!
//! $$
//! \max_{v \in L} \theta(v) \le \theta \le \min_{v \in U} \theta(v).
//! $$
//!
//! The plug-in end, the largest of the estimates $\hat\theta(v)$, is biased towards
//! the inside of the set, the more so the more functions are near the
//! largest, and it is not normal near a tie, where the Imbens-Manski interval
//! of [`super::interval`] fails. The ends of [`ate_bounds`](super::ate_bounds)
//! are of this form wherever an unobserved mean is cut by two observed
//! risks, as under a monotone response and a monotone selection of opposite
//! directions, and those of [`iv_bounds`](super::instrument::iv_bounds) are
//! extremes over the levels of the instrument or over the vertices of
//! Balke and Pearl.
//!
//! # The method
//!
//! The estimates are jointly normal around the functions, with
//! $\hat\theta(v) - \theta(v) \approx g(v)^\top N$ for $N$ standard normal in
//! $d$ coordinates. When the functions are $\theta(v) = p(v)^\top \beta$ of a
//! parameter $\beta$ whose estimate has covariance $\Omega$, as in
//! [`BoundingFunctions`], the loadings are $g(v) = \Omega^{1/2} p(v)$, with
//! $\Omega^{1/2}$ the symmetric square root. The standard error of
//! $\hat\theta(v)$ is $s(v) = \lVert g(v) \rVert$, and the standardised error
//! of a lower function is $Z(v) = g(v)^\top N / s(v)$, of an upper one
//! $-g(v)^\top N / s(v)$. Each of $R$ vectors of normals gives one draw of
//! every $Z(v)$, and for a set $V$ of functions and a probability $p$,
//! $k_V(p)$ is the $\lceil p R \rceil$-th smallest over the draws of
//! $\max_{v \in V} Z(v)$, the inverse of the empirical distribution function.
//! For the lower end, with $\gamma = 1 - 0.1 / \log n$ and $n$ the sample
//! size,
//!
//! $$
//! \begin{aligned}
//! \tilde k &= k_L(\gamma), \cr
//! \hat L &= \Bigl\lbrace v \in L : \hat\theta(v) \ge \max_{u \in L} \bigl(\hat\theta(u) - \tilde k s(u)\bigr) - 2 \tilde k s(v) \Bigr\rbrace, \cr
//! \hat\theta_l(p) &= \max_{v \in L} \bigl(\hat\theta(v) - k_{\hat L}(p) s(v)\bigr),
//! \end{aligned}
//! $$
//!
//! and the upper end is the same with the signs turned:
//! $\hat\theta_u(p) = \min_{v \in U} \bigl(\hat\theta(v) + k_{\hat U}(p) s(v)\bigr)$.
//! The set $\hat L$ is the adaptive inequality selection: it keeps the
//! functions that may be the largest, so that the critical value is that of
//! their maximum alone. Then $\Pr\bigl(\theta_l \ge \hat\theta_l(p)\bigr) \ge p - o(1)$
//! (Theorems 1 and 2 of the paper): $\hat\theta_l(1/2)$ is
//! half-median-unbiased, an estimate no more likely to lie above the end
//! than below it, and $\hat\theta_l(1 - \alpha)$ is a one-sided lower limit at
//! level $1 - \alpha$. This is Algorithm 1 of the paper, with the maximum of
//! $\hat\theta_l(p)$ over all functions as its equation (3.7) has it.
//!
//! # Two intervals
//!
//! $[\hat\theta_l(\tilde p), \hat\theta_u(\tilde p)]$ with
//! $\tilde p = (1 + \text{level}) / 2$ covers the identified set
//! at the level, by Bonferroni's inequality, as Stata's `clr2bound` gives it:
//! [`IntersectionBounds::set_interval`]. It covers the parameter too, with
//! more than the level. [`IntersectionBounds::interval`] covers the
//! parameter: it collects the values $\theta$ that the test of the paper's
//! Section 6 does not reject, as `clr3bound` does on a grid. The test puts
//! all functions on one side,
//!
//! $$
//! T(v, \theta) = \begin{cases}
//! \hat\theta(v) - \theta, & v \in L, \cr
//! \theta - \hat\theta(v), & v \in U,
//! \end{cases}
//! $$
//!
//! selects among them as above with $\tilde k = k_{L \cup U}(\gamma)$, and
//! accepts $\theta$ when the largest $T(v, \theta) - k(\theta) s(v)$ over all
//! functions is at most 0, with $k(\theta)$ the critical value at the level
//! over the selected functions. The selection depends on $\theta$ only
//! through which of a finite number of breakpoints it lies beyond: with
//! $A = \max_L (\hat\theta - \tilde k s)$ and
//! $B = \min_U (\hat\theta + \tilde k s)$, below $(A + B) / 2$ the lower
//! functions kept are fixed and an upper function $v$ is kept from
//! $\theta \ge (A + \hat\theta(v)) / 2 - \tilde k s(v)$ on, and above it the
//! reverse, a lower function up to
//! $\theta \le (\hat\theta(v) + B) / 2 + \tilde k s(v)$. Between two
//! breakpoints $k(\theta)$ is a constant and the accepted values are those in
//! $[\max_L (\hat\theta - k s), \min_U (\hat\theta + k s)]$. The interval
//! reported is the hull of the accepted values over all pieces, found
//! exactly rather than on a grid.
//!
//! # Details
//!
//! A function whose standard error is at most $64 \epsilon$ times the largest is
//! taken as known: it is a constant, or a combination of shares whose
//! variance is zero but for rounding. It has no draws, and a set without a
//! function with draws has critical value 0. The normal draws are
//! [`Normals::Seeded`], $R$ vectors of $d$, each filled in turn by
//! `Stream::fill_normals` from one stream of `epistat_rng` seeded with the
//! seed, so the results do not depend on the number of threads; or given,
//! as a reference in another language would pass them. Memory is $R$ times
//! the number of functions, and time $R d$ times the number of functions.
//!
//! # Bounds on a treatment effect
//!
//! [`ate_intersection`] takes the functions of each end of
//! [`ate_bounds`](super::ate_bounds). In a stratum, an unobserved mean is
//! bounded on one side by the constant 0 or 1 and by up to two observed
//! risks; the constant is left out where a risk bounds the same side, since
//! a risk is never below 0 or above 1. An end over strata is the weighted
//! sum of the strata's ends, the largest of the sums over every choice of one
//! function per stratum, so a stratum with two functions doubles the count,
//! and more than 256 functions for one end is an error: pool strata. The
//! functions are differentiable functions of the cell shares, and the
//! loadings of function $v$ with derivative $G$ by the shares $\pi$ of all
//! cells, one multinomial sample of $n$ persons, are
//!
//! $$
//! g(v)_ c = \Bigl(G_c - \sum_{c^{\prime}} \pi_{c^{\prime}} G_{c^{\prime}}\Bigr) \sqrt{\pi_c} \big/ \sqrt{n},
//! $$
//!
//! a square root of the multinomial covariance
//! $(\operatorname{diag} \pi - \pi \pi^\top) / n$; with given weights each
//! stratum is a sample of its own and its block is
//! $w_s \bigl(G_c - \sum_{c^{\prime}} q_{c^{\prime}} G_{c^{\prime}}\bigr) \sqrt{q_c} / \sqrt{n_s}$. Then $s(v)$
//! is the delta-method standard error of [`super::End`]. The functions of an
//! end are ordered with the first stratum's choice varying slowest.
//! [`iv_intersection`] does the same with the shares within each level of
//! the instrument and the linear functions of [`super::instrument`], in the
//! order listed there: two levels for each natural risk end, eight vertices
//! for each effect end and four for each risk end under Balke and Pearl's
//! model, one for each end without defiers. An effect end that is the
//! difference of two risk ends has every pair of their functions.
//!
//! # References
//!
//! 1. Chernozhukov V, Lee S, Rosen AM. Intersection bounds: estimation and
//!    inference. Econometrica. 2013;81(2):667-737.
//! 2. Chernozhukov V, Kim W, Lee S, Rosen AM. Implementing intersection
//!    bounds in Stata. Stata J. 2015;15(1):21-44.

use epistat_core::{InputError, Interval, Level, Matrix, Seed, check};
use epistat_linalg::eigen::symmetric_eigen_jacobi;
use epistat_rng::Stream;

use crate::bounds::instrument::{self, Shares};
use crate::bounds::stratum::{self, Candidate};
use crate::bounds::{BoundsOptions, StratumShares, stratum_weights};
use crate::{Counts2x2, Error};

/// The most functions [`ate_intersection`] forms for one end.
const MAX_FUNCTIONS: usize = 256;

/// The standard normal draws of the critical values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Normals<'a> {
    /// `draws` vectors of standard normals, each filled in turn by
    /// `Stream::fill_normals` from the stream of `epistat_rng` seeded with
    /// `seed`.
    Seeded {
        /// The number of vectors, $R$; Stata's `rnd`.
        draws: usize,
        /// The seed of the stream.
        seed: Seed,
    },
    /// Given draws, one vector per row, with one column per coordinate of
    /// the estimation error.
    Given(&'a Matrix),
}

/// Which bounding functions the critical values are taken over.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum FunctionSelection {
    /// The functions kept by the adaptive inequality selection, as Stata's
    /// `clrbound` without `noais`.
    #[default]
    Adaptive,
    /// Every function, as `clrbound` with `noais`.
    All,
}

/// The options of [`intersection_bounds`], [`ate_intersection`] and
/// [`iv_intersection`]. `new` takes the seed of the normal draws, and the
/// setters named after the fields set the rest.
///
/// ```
/// use epistat_core::{Level, Seed};
/// use epistat_epi::bounds::intersection::{ClrOptions, FunctionSelection, Normals};
///
/// let options = ClrOptions::new(Seed(7)).level(Level::P90).selection(FunctionSelection::All);
/// assert_eq!(options.get_normals(), Normals::Seeded { draws: 10_000, seed: Seed(7) });
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClrOptions<'a> {
    level: Level,
    normals: Normals<'a>,
    selection: FunctionSelection,
}

impl<'a> ClrOptions<'a> {
    /// The level 95%, 10,000 vectors of normal draws from `seed`, as Stata's
    /// default `rnd(10000)`, and the adaptive selection.
    #[must_use]
    pub const fn new(seed: Seed) -> Self {
        Self {
            level: Level::P95,
            normals: Normals::Seeded {
                draws: 10_000,
                seed,
            },
            selection: FunctionSelection::Adaptive,
        }
    }

    /// The level of the one-sided limits and the intervals. Default 95%.
    #[must_use]
    pub const fn level(mut self, level: Level) -> Self {
        self.level = level;
        self
    }

    /// The normal draws. Default: 10,000 vectors from the seed given to
    /// [`new`](Self::new).
    #[must_use]
    pub const fn normals(mut self, normals: Normals<'a>) -> Self {
        self.normals = normals;
        self
    }

    /// The functions the critical values are taken over. Default: the
    /// adaptive selection.
    #[must_use]
    pub const fn selection(mut self, selection: FunctionSelection) -> Self {
        self.selection = selection;
        self
    }

    /// The value of [`level`](Self::level).
    #[must_use]
    pub const fn get_level(&self) -> Level {
        self.level
    }

    /// The value of [`normals`](Self::normals).
    #[must_use]
    pub const fn get_normals(&self) -> Normals<'a> {
        self.normals
    }

    /// The value of [`selection`](Self::selection).
    #[must_use]
    pub const fn get_selection(&self) -> FunctionSelection {
        self.selection
    }
}

/// Bounding functions $\theta(v) = p(v)^\top \beta$ of a parameter, through their
/// estimates and the covariance of the estimate of $\beta$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BoundingFunctions<'a> {
    /// The estimates of the lower bounding functions, whose largest is the
    /// lower end; empty for a parameter without a lower end.
    pub lower: &'a [f64],
    /// The estimates of the upper bounding functions, whose smallest is the
    /// upper end; empty for a parameter without an upper end.
    pub upper: &'a [f64],
    /// The derivatives $p(v)$ of the functions by $\beta$, one row per
    /// function, the lower then the upper; the identity for functions
    /// estimated directly, with `covariance` theirs.
    pub gradients: &'a Matrix,
    /// The covariance of the estimate of $\beta$, symmetric and positive
    /// semi-definite.
    pub covariance: &'a Matrix,
    /// The sample size $n$, at least 2, which sets the selection's level
    /// $1 - 0.1 / \log n$.
    pub sample_size: f64,
}

/// One end of intersection bounds.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct IntersectionEnd {
    /// The plug-in end: the largest estimate of a lower end, the smallest
    /// of an upper one.
    pub analog: f64,
    /// The half-median-unbiased estimate, $\hat\theta_l(1/2)$ or $\hat\theta_u(1/2)$.
    pub estimate: f64,
    /// The one-sided confidence limit at the level: below the end with
    /// that probability for a lower end, above it for an upper one.
    pub limit: f64,
    /// The positions of the functions that the adaptive selection kept,
    /// among the end's functions; all of them without the selection.
    pub selected: Vec<usize>,
}

/// The result of [`intersection_bounds`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct IntersectionBounds {
    lower: Option<IntersectionEnd>,
    upper: Option<IntersectionEnd>,
    interval: Option<Interval>,
    set_interval: Option<Interval>,
}

impl IntersectionBounds {
    /// The lower end, `None` without lower bounding functions.
    #[must_use]
    pub fn lower(&self) -> Option<&IntersectionEnd> {
        self.lower.as_ref()
    }

    /// The upper end, `None` without upper bounding functions.
    #[must_use]
    pub fn upper(&self) -> Option<&IntersectionEnd> {
        self.upper.as_ref()
    }

    /// The interval for the parameter at the level, by inversion of the
    /// test; `None` when the test rejects every value, as when the data
    /// contradict the bounds. An end without bounding functions is `None`
    /// in the interval.
    #[must_use]
    pub fn interval(&self) -> Option<&Interval> {
        self.interval.as_ref()
    }

    /// The interval for the identified set: the one-sided limits at
    /// $(1 + \text{level}) / 2$, by Bonferroni's inequality, or the one limit at
    /// the level for a parameter with one end; `None` when the limits cross.
    #[must_use]
    pub fn set_interval(&self) -> Option<&Interval> {
        self.set_interval.as_ref()
    }
}

/// The intersection bounds of the effect and of the two risks.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ClrBounds {
    effect: IntersectionBounds,
    risk1: IntersectionBounds,
    risk0: IntersectionBounds,
}

impl ClrBounds {
    /// The average effect, $\mathbb{E}[Y(1)] - \mathbb{E}[Y(0)]$.
    #[must_use]
    pub const fn effect(&self) -> &IntersectionBounds {
        &self.effect
    }

    /// The risk with the treatment, $\mathbb{E}[Y(1)]$.
    #[must_use]
    pub const fn risk1(&self) -> &IntersectionBounds {
        &self.risk1
    }

    /// The risk without it, $\mathbb{E}[Y(0)]$.
    #[must_use]
    pub const fn risk0(&self) -> &IntersectionBounds {
        &self.risk0
    }
}

/// The bounds of an instrument that [`iv_intersection`] takes the functions
/// of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IvModel {
    /// The natural bounds, under mean independence.
    Natural,
    /// The sharp bounds of Balke and Pearl.
    BalkePearl,
    /// The sharp bounds without defiers.
    NoDefiers,
}

/// Inference on the intersection bounds of `functions`; see the
/// [module](self).
///
/// ```
/// use epistat_core::{Matrix, Seed};
/// use epistat_epi::bounds::intersection::{BoundingFunctions, ClrOptions, intersection_bounds};
///
/// // Two lower functions 0.20 and 0.21 and one upper 0.60, independent,
/// // each with standard error 0.02.
/// let identity = Matrix::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 })?;
/// let covariance = Matrix::from_fn(3, 3, |i, j| if i == j { 0.0004 } else { 0.0 })?;
/// let functions = BoundingFunctions {
///     lower: &[0.20, 0.21],
///     upper: &[0.60],
///     gradients: &identity,
///     covariance: &covariance,
///     sample_size: 1_000.0,
/// };
/// let got = intersection_bounds(&functions, &ClrOptions::new(Seed(7)))?;
/// let lower = got.lower().expect("lower functions");
/// // The plug-in end is biased upwards; the estimate corrects it.
/// assert_eq!(lower.analog, 0.21);
/// assert!(lower.estimate < lower.analog);
/// assert!(lower.limit < lower.estimate);
/// let interval = got.interval().expect("the test accepts values");
/// assert!(interval.lower.unwrap() < 0.21 && interval.upper.unwrap() > 0.60);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when there are no functions, an estimate or the sample
/// size is not finite, the sample size is below 2, the gradients, the
/// covariance or given normals have the wrong shape, there are no draws, or
/// the level's confidence is not above 0.5; [`Error::Invalid`] when the
/// covariance is not symmetric or has an eigenvalue below $-\sqrt{\epsilon}$ times
/// its largest.
pub fn intersection_bounds(
    functions: &BoundingFunctions<'_>,
    options: &ClrOptions<'_>,
) -> Result<IntersectionBounds, Error> {
    let k = functions.lower.len() + functions.upper.len();
    check::non_empty("bounding functions", k)?;
    check::finite("lower", functions.lower)?;
    check::finite("upper", functions.upper)?;
    let d = functions.covariance.n_rows();
    check::non_empty("covariance", d)?;
    check::same_length("covariance", d, functions.covariance.n_columns())?;
    check::same_length("gradients", k, functions.gradients.n_rows())?;
    check::same_length("gradients", d, functions.gradients.n_columns())?;
    let root = square_root(functions.covariance.as_slice(), d)?;
    let p = functions.gradients.as_slice();
    let mut loadings = vec![0.0; k * d];
    for v in 0..k {
        for j in 0..d {
            let mut sum = 0.0;
            for i in 0..d {
                sum += p[v * d + i] * root[i * d + j];
            }
            loadings[v * d + j] = sum;
        }
    }
    Problem {
        lower: functions.lower.to_vec(),
        upper: functions.upper.to_vec(),
        loadings,
        dimension: d,
        sample_size: functions.sample_size,
    }
    .solve(options)
}

/// Inference on the intersection bounds of the effect and the two risks of
/// [`ate_bounds`](super::ate_bounds) for the tables `strata` under
/// `bounds`; see the [module](self). The bounds are formed whether or not
/// the data meet the assumptions: when they fail by more than chance, the
/// test rejects every value and [`IntersectionBounds::interval`] is `None`.
///
/// ```
/// use epistat_core::Seed;
/// use epistat_epi::Counts2x2;
/// use epistat_epi::bounds::intersection::{ClrOptions, ate_intersection};
/// use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone};
///
/// // Risks 0.24 and 0.25: under an increasing response and a decreasing
/// // selection the unobserved mean of Y(1) is at least the larger of the
/// // two, and the lower end of the risk with the treatment is a maximum.
/// let table = Counts2x2 {
///     exposed_cases: 24.0,
///     exposed_noncases: 76.0,
///     unexposed_cases: 50.0,
///     unexposed_noncases: 150.0,
/// };
/// let bounds = BoundsOptions {
///     assumptions: Assumptions {
///         response: Some(Monotone::Increasing),
///         selection: Some(Monotone::Decreasing),
///     },
///     ..BoundsOptions::default()
/// };
/// let got = ate_intersection(&[table], &bounds, &ClrOptions::new(Seed(11)))?;
/// let lower = got.risk1().lower().expect("a lower end");
/// assert!(lower.estimate < lower.analog);
/// assert_eq!(lower.selected, [0, 1]);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// Those of [`ate_bounds`](super::ate_bounds) for the tables and weights;
/// [`Error::Invalid`] when an end has more than 256 functions; and those of
/// [`intersection_bounds`] for the options.
pub fn ate_intersection(
    strata: &[Counts2x2],
    bounds: &BoundsOptions<'_>,
    options: &ClrOptions<'_>,
) -> Result<ClrBounds, Error> {
    let (w, persons) = stratum_weights(strata, bounds.shares)?;
    let shares = matches!(bounds.shares, StratumShares::Observed);
    let kept: Vec<usize> = (0..strata.len()).filter(|&s| w[s] > 0.0).collect();
    let total: f64 = kept.iter().map(|&s| persons[s]).sum();
    let candidates: Vec<[Vec<Candidate>; stratum::ENDS]> = kept
        .iter()
        .map(|&s| stratum::candidates(&strata[s], bounds.assumptions))
        .collect();
    let q: Vec<[f64; 4]> = kept
        .iter()
        .map(|&s| stratum::cell_shares(&strata[s]))
        .collect();
    let d = 4 * kept.len();
    // The values and the loadings, row-major, of the functions of end `e`.
    let functions = |e: usize| -> Result<(Vec<f64>, Vec<f64>), Error> {
        let sizes: Vec<usize> = candidates.iter().map(|c| c[e].len()).collect();
        let count = sizes
            .iter()
            .try_fold(1_usize, |n, &m| n.checked_mul(m))
            .filter(|&n| n <= MAX_FUNCTIONS)
            .ok_or_else(|| {
                crate::error::invalid(
                    "strata",
                    "an end has more than 256 bounding functions; pool strata",
                )
            })?;
        let mut values = Vec::with_capacity(count);
        let mut loadings = Vec::with_capacity(count * d);
        let mut picked = vec![candidates[0][e][0]; kept.len()];
        for index in 0..count {
            let mut rest = index;
            for j in (0..kept.len()).rev() {
                picked[j] = candidates[j][e][rest % sizes[j]];
                rest /= sizes[j];
            }
            values.push(
                picked
                    .iter()
                    .zip(&kept)
                    .map(|(piece, &s)| w[s] * piece.value)
                    .sum::<f64>(),
            );
            if shares {
                let pi = |j: usize, c: usize| persons[kept[j]] / total * q[j][c];
                let mean: f64 = picked
                    .iter()
                    .enumerate()
                    .map(|(j, piece)| (0..4).map(|c| piece.gradient[c] * pi(j, c)).sum::<f64>())
                    .sum();
                let scale = total.sqrt();
                for (j, piece) in picked.iter().enumerate() {
                    for (c, g) in piece.gradient.iter().enumerate() {
                        loadings.push((g - mean) * pi(j, c).sqrt() / scale);
                    }
                }
            } else {
                for (j, piece) in picked.iter().enumerate() {
                    let mean: f64 = (0..4).map(|c| piece.gradient[c] * q[j][c]).sum();
                    let scale = w[kept[j]] / persons[kept[j]].sqrt();
                    for c in 0..4 {
                        loadings.push(scale * ((piece.gradient[c] - mean) * q[j][c].sqrt()));
                    }
                }
            }
        }
        Ok((values, loadings))
    };
    let target = |e: usize| -> Result<IntersectionBounds, Error> {
        let (lower, mut loadings) = functions(e)?;
        let (upper, more) = functions(e + 1)?;
        loadings.extend(more);
        Problem {
            lower,
            upper,
            loadings,
            dimension: d,
            sample_size: total,
        }
        .solve(options)
    };
    Ok(ClrBounds {
        effect: target(0)?,
        risk1: target(2)?,
        risk0: target(4)?,
    })
}

/// Inference on the intersection bounds of the effect and the two risks of
/// [`iv_bounds`](super::instrument::iv_bounds) for the tables `tables`, one
/// per level of the instrument, under `model`; see the [module](self). The
/// bounds are formed whether or not the data meet the model's inequalities:
/// when they fail by more than chance, the test rejects every value and
/// [`IntersectionBounds::interval`] is `None`.
///
/// ```
/// use epistat_core::Seed;
/// use epistat_epi::Counts2x2;
/// use epistat_epi::bounds::intersection::{ClrOptions, IvModel, iv_intersection};
///
/// let tables = [
///     Counts2x2 {
///         exposed_cases: 30.0,
///         exposed_noncases: 70.0,
///         unexposed_cases: 50.0,
///         unexposed_noncases: 150.0,
///     },
///     Counts2x2 {
///         exposed_cases: 60.0,
///         exposed_noncases: 140.0,
///         unexposed_cases: 20.0,
///         unexposed_noncases: 80.0,
///     },
/// ];
/// let got = iv_intersection(&tables, IvModel::BalkePearl, &ClrOptions::new(Seed(3)))?;
/// let effect = got.effect().interval().expect("the instrumental inequalities hold");
/// assert!(effect.lower.unwrap() < effect.upper.unwrap());
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// Those of [`iv_bounds`](super::instrument::iv_bounds) for the tables, and
/// those of [`intersection_bounds`] for the options.
pub fn iv_intersection(
    tables: &[Counts2x2; 2],
    model: IvModel,
    options: &ClrOptions<'_>,
) -> Result<ClrBounds, Error> {
    let s = Shares::new(tables)?;
    let candidates = instrument::candidates(model == IvModel::Natural, model == IvModel::NoDefiers);
    let functions = |e: usize| -> (Vec<f64>, Vec<f64>) {
        let mut loadings = Vec::with_capacity(candidates[e].len() * 8);
        for f in &candidates[e] {
            for z in 0..2 {
                let a = |c: usize| f64::from(f.1[4 * z + c]);
                let mean: f64 = (0..4).map(|c| a(c) * s.q[4 * z + c]).sum();
                let scale = s.n[z].sqrt();
                for c in 0..4 {
                    loadings.push((a(c) - mean) * s.q[4 * z + c].sqrt() / scale);
                }
            }
        }
        (
            candidates[e].iter().map(|&f| s.value(f)).collect(),
            loadings,
        )
    };
    let target = |e: usize| -> Result<IntersectionBounds, Error> {
        let (lower, mut loadings) = functions(e);
        let (upper, more) = functions(e + 1);
        loadings.extend(more);
        Problem {
            lower,
            upper,
            loadings,
            dimension: 8,
            sample_size: s.n[0] + s.n[1],
        }
        .solve(options)
    };
    Ok(ClrBounds {
        effect: target(0)?,
        risk1: target(2)?,
        risk0: target(4)?,
    })
}

/// The symmetric square root of the covariance `c` of order `d`, row-major,
/// with eigenvalues up to $64 d \epsilon$ times the largest set to 0.
fn square_root(c: &[f64], d: usize) -> Result<Vec<f64>, Error> {
    let largest_entry = c.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for i in 0..d {
        for j in 0..i {
            if (c[i * d + j] - c[j * d + i]).abs() > 64.0 * f64::EPSILON * largest_entry {
                return Err(crate::error::invalid("covariance", "is not symmetric"));
            }
        }
    }
    let (values, vectors) = symmetric_eigen_jacobi(c, d);
    let largest = values.iter().fold(0.0_f64, |m, &v| m.max(v));
    if values.iter().any(|&v| v < -f64::EPSILON.sqrt() * largest) {
        return Err(crate::error::invalid(
            "covariance",
            "is not positive semi-definite",
        ));
    }
    // The rotations give the eigenvalues of a positive semi-definite matrix
    // to an absolute error of a small multiple of `d ε` times the largest;
    // below `64 d ε` times it an eigenvalue is 0 but for rounding.
    #[expect(
        clippy::cast_precision_loss,
        reason = "the order of a covariance held in memory"
    )]
    let floor = 64.0 * (d as f64) * f64::EPSILON * largest;
    let roots: Vec<f64> = values
        .iter()
        .map(|&v| if v > floor { v.sqrt() } else { 0.0 })
        .collect();
    let mut root = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut sum = 0.0;
            for (e, r) in roots.iter().enumerate() {
                sum += vectors[i * d + e] * r * vectors[j * d + e];
            }
            root[i * d + j] = sum;
        }
    }
    Ok(root)
}

/// Bounding functions with the loadings of their errors.
struct Problem {
    lower: Vec<f64>,
    upper: Vec<f64>,
    /// Row `v`, of `dimension` values, holds the loadings of function `v`,
    /// the lower ones then the upper ones.
    loadings: Vec<f64>,
    dimension: usize,
    sample_size: f64,
}

/// The standardised draws of every function.
struct Simulation {
    /// Draw `r` of function `v` at `r * functions + v`, negative infinity
    /// for a function taken as known.
    z: Vec<f64>,
    draws: usize,
    functions: usize,
}

impl Simulation {
    /// $k_V(p)$ for each $p$ of `ps`, $V$ the functions `members`: the
    /// $\lceil p R \rceil$-th smallest of the largest draw over $V$, or 0 when no
    /// function of $V$ has draws.
    fn critical(&self, members: &[usize], ps: &[f64]) -> Vec<f64> {
        let mut sups: Vec<f64> = self
            .z
            .chunks_exact(self.functions)
            .map(|row| {
                members
                    .iter()
                    .fold(f64::NEG_INFINITY, |m, &v| m.max(row[v]))
            })
            .collect();
        if sups.iter().all(|&v| v == f64::NEG_INFINITY) {
            return vec![0.0; ps.len()];
        }
        sups.sort_unstable_by(f64::total_cmp);
        ps.iter().map(|&p| sups[order(p, self.draws) - 1]).collect()
    }
}

/// $\lceil p r \rceil$, between 1 and $r$.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    reason = "p is in (0, 1) and r a count of draws held in memory"
)]
fn order(p: f64, r: usize) -> usize {
    ((p * r as f64).ceil() as usize).clamp(1, r)
}

/// The largest of $x - k s$ over the positions of `x`.
fn shifted_max(x: &[f64], s: &[f64], k: f64) -> f64 {
    x.iter()
        .zip(s)
        .fold(f64::NEG_INFINITY, |m, (&x, &s)| m.max(x - k * s))
}

impl Problem {
    fn solve(&self, options: &ClrOptions<'_>) -> Result<IntersectionBounds, Error> {
        let confidence = options.level.confidence_value();
        if confidence <= 0.5 {
            return Err(Error::Input(InputError::Domain {
                what: "level",
                value: confidence,
                domain: "a confidence in (0.5, 1)",
                row: None,
            }));
        }
        let n = self.sample_size;
        check::finite("sample size", &[n])?;
        if n < 2.0 {
            return Err(Error::Input(InputError::Domain {
                what: "sample size",
                value: n,
                domain: "[2, inf)",
                row: None,
            }));
        }
        let (nl, k, d) = (
            self.lower.len(),
            self.lower.len() + self.upper.len(),
            self.dimension,
        );
        let draws = match options.normals {
            Normals::Seeded { draws, .. } => draws,
            Normals::Given(m) => {
                check::same_length("normals", d, m.n_columns())?;
                m.n_rows()
            }
        };
        check::non_empty("draws", draws)?;
        let size = draws.checked_mul(k).ok_or(InputError::TooLarge {
            what: "draws",
            limit: u64::try_from(usize::MAX).unwrap_or(u64::MAX),
            found: u64::MAX,
        })?;
        let mut s: Vec<f64> = self
            .loadings
            .chunks_exact(d)
            .map(|g| g.iter().map(|v| v * v).sum::<f64>().sqrt())
            .collect();
        let largest = s.iter().fold(0.0_f64, |m, &v| m.max(v));
        for v in &mut s {
            if *v <= 64.0 * f64::EPSILON * largest {
                *v = 0.0;
            }
        }
        let mut z = vec![f64::NEG_INFINITY; size];
        let mut stream = Stream::seeded(match options.normals {
            Normals::Seeded { seed, .. } => seed,
            Normals::Given(_) => Seed(0),
        });
        let mut buffer = vec![0.0; d];
        for (r, row) in z.chunks_exact_mut(k).enumerate() {
            let e: &[f64] = match options.normals {
                Normals::Seeded { .. } => {
                    stream.fill_normals(&mut buffer);
                    &buffer
                }
                Normals::Given(m) => &m.as_slice()[r * d..(r + 1) * d],
            };
            for v in 0..k {
                if s[v] > 0.0 {
                    let g = &self.loadings[v * d..(v + 1) * d];
                    let dot: f64 = g.iter().zip(e).map(|(a, b)| a * b).sum();
                    let sign = if v < nl { 1.0 } else { -1.0 };
                    row[v] = sign * dot / s[v];
                }
            }
        }
        let sim = Simulation {
            z,
            draws,
            functions: k,
        };
        let gamma = 1.0 - 0.1 / n.ln();
        let ps = [0.5, confidence, f64::midpoint(1.0, confidence)];
        let flipped: Vec<f64> = self.upper.iter().map(|v| -v).collect();
        let adaptive = options.selection == FunctionSelection::Adaptive;
        let lower = (!self.lower.is_empty())
            .then(|| side(&self.lower, &s[..nl], 0, &sim, gamma, &ps, adaptive));
        let upper = (!self.upper.is_empty())
            .then(|| side(&flipped, &s[nl..], nl, &sim, gamma, &ps, adaptive));
        let end = |side: Option<&Side>, sign: f64| {
            side.map(|e| IntersectionEnd {
                analog: sign * e.analog,
                estimate: sign * e.values[0],
                limit: sign * e.values[1],
                selected: e.selected.clone(),
            })
        };
        let set_interval = match (&lower, &upper) {
            (Some(l), Some(u)) => (l.values[2] <= -u.values[2])
                .then(|| Interval::new(Some(l.values[2]), Some(-u.values[2]), options.level)),
            (l, u) => Some(Interval::new(
                l.as_ref().map(|e| e.values[1]),
                u.as_ref().map(|e| -e.values[1]),
                options.level,
            )),
        };
        let interval = invert(
            &self.lower,
            &self.upper,
            &s,
            &sim,
            confidence,
            gamma,
            adaptive,
        )
        .map(|(l, u)| Interval::new(l, u, options.level));
        Ok(IntersectionBounds {
            lower: end(lower.as_ref(), 1.0),
            upper: end(upper.as_ref(), -1.0),
            interval,
            set_interval,
        })
    }
}

/// One end in the form of a lower end: the largest of $x - k s$.
struct Side {
    analog: f64,
    /// The end at $1/2$, at the level and at $(1 + \text{level}) / 2$.
    values: [f64; 3],
    selected: Vec<usize>,
}

/// The lower end of the functions with estimates `x`, standard errors `s`
/// and draws at `offset + v` in `sim`.
fn side(
    x: &[f64],
    s: &[f64],
    offset: usize,
    sim: &Simulation,
    gamma: f64,
    ps: &[f64; 3],
    adaptive: bool,
) -> Side {
    let global = |set: &[usize]| -> Vec<usize> { set.iter().map(|v| v + offset).collect() };
    let all: Vec<usize> = (0..x.len()).collect();
    let selected = if adaptive {
        let k = sim.critical(&global(&all), &[gamma])[0];
        let top = shifted_max(x, s, k);
        all.into_iter()
            .filter(|&v| x[v] >= top - 2.0 * k * s[v])
            .collect()
    } else {
        all
    };
    let k = sim.critical(&global(&selected), ps);
    Side {
        analog: x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v)),
        values: [0, 1, 2].map(|i| shifted_max(x, s, k[i])),
        selected,
    }
}

/// The hull of the values the test accepts at `confidence`, with `None`
/// for an end without functions; `None` when it accepts none.
fn invert(
    lower: &[f64],
    upper: &[f64],
    s: &[f64],
    sim: &Simulation,
    confidence: f64,
    gamma: f64,
    adaptive: bool,
) -> Option<(Option<f64>, Option<f64>)> {
    let nl = lower.len();
    let (sl, su) = s.split_at(nl);
    let lo = |k: f64| shifted_max(lower, sl, k);
    let hi = |k: f64| {
        upper
            .iter()
            .zip(su)
            .fold(f64::INFINITY, |m, (&x, &s)| m.min(x + k * s))
    };
    let all: Vec<usize> = (0..s.len()).collect();
    let pieces: Vec<(f64, f64, Vec<usize>)> = if adaptive {
        let kt = sim.critical(&all, &[gamma])[0];
        let (a, b) = (lo(kt), hi(kt));
        let mid = match (lower.is_empty(), upper.is_empty()) {
            (true, _) => f64::NEG_INFINITY,
            (_, true) => f64::INFINITY,
            _ => f64::midpoint(a, b),
        };
        let fixed_lower: Vec<usize> = (0..nl)
            .filter(|&v| lower[v] >= a - 2.0 * kt * sl[v])
            .collect();
        let fixed_upper: Vec<usize> = (0..upper.len())
            .filter(|&v| upper[v] <= b + 2.0 * kt * su[v])
            .map(|v| nl + v)
            .collect();
        // Below `mid` an upper function is kept from `c` on; above it a
        // lower function up to `d`.
        let c: Vec<f64> = (0..upper.len())
            .map(|v| f64::midpoint(a, upper[v]) - kt * su[v])
            .collect();
        let d: Vec<f64> = (0..nl)
            .map(|v| f64::midpoint(lower[v], b) + kt * sl[v])
            .collect();
        let kept = |theta: f64| -> Vec<usize> {
            if theta < mid {
                let mut set = fixed_lower.clone();
                set.extend((0..upper.len()).filter(|&v| theta >= c[v]).map(|v| nl + v));
                set
            } else {
                let mut set: Vec<usize> = (0..nl).filter(|&v| theta <= d[v]).collect();
                set.extend(&fixed_upper);
                set
            }
        };
        let mut edges: Vec<f64> = c.iter().copied().filter(|&v| v < mid).collect();
        edges.extend(d.iter().copied().filter(|&v| v > mid));
        if mid.is_finite() {
            edges.push(mid);
        }
        edges.sort_unstable_by(f64::total_cmp);
        edges.dedup();
        edges.insert(0, f64::NEG_INFINITY);
        edges.push(f64::INFINITY);
        edges
            .windows(2)
            .map(|w| {
                let (start, end) = (w[0], w[1]);
                let inside = match (start.is_finite(), end.is_finite()) {
                    (true, true) => f64::midpoint(start, end),
                    (false, true) => end - end.abs().max(1.0),
                    (true, false) => start + start.abs().max(1.0),
                    (false, false) => 0.0,
                };
                (start, end, kept(inside))
            })
            .collect()
    } else {
        vec![(f64::NEG_INFINITY, f64::INFINITY, all)]
    };
    let mut hull: Option<(f64, f64)> = None;
    for (start, end, set) in pieces {
        let k = sim.critical(&set, &[confidence])[0];
        let (l, h) = (start.max(lo(k)), end.min(hi(k)));
        if l <= h {
            hull = Some(hull.map_or((l, h), |(a, b)| (a.min(l), b.max(h))));
        }
    }
    hull.map(|(l, h)| (l.is_finite().then_some(l), h.is_finite().then_some(h)))
}
