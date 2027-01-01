//! The Kitagawa decomposition of a difference between two weighted means into
//! a composition part and a rate part.
//!
//! # Algorithm
//!
//! Two populations have the same strata. In stratum $i$, population A has the
//! share $a_i$ of its weight and the rate $r_i$, and population B has the share
//! $b_i$ and the rate $q_i$. The shares of each population sum to 1. The gap in
//! the overall rate is
//!
//! $$
//! \text{gap} = \sum_i a_i r_i - \sum_i b_i q_i.
//! $$
//!
//! [`kitagawa`] takes B as the reference. The composition part is the
//! change in shares at the reference rates, and the rate part is the change in
//! rates at A's shares:
//!
//! $$
//! \text{composition} = \sum_i (a_i - b_i) q_i, \qquad
//! \text{rate} = \sum_i a_i (r_i - q_i).
//! $$
//!
//! The two add to the gap exactly, since
//! $\sum_i (a_i - b_i) q_i + \sum_i a_i (r_i - q_i) = \sum_i a_i r_i - \sum_i b_i q_i$.
//! This is the decomposition of Kitagawa \[1\] with the rates of B as the
//! standard. [`kitagawa_symmetric`] weights both parts at the average of the
//! two populations,
//!
//! $$
//! \text{composition} = \sum_i (a_i - b_i) \frac{r_i + q_i}{2}, \qquad
//! \text{rate} = \sum_i (r_i - q_i) \frac{a_i + b_i}{2},
//! $$
//!
//! which also add to the gap and do not depend on which population is the
//! reference \[1\], \[2\]. The choice between them changes the split, not the gap.
//! [`shares`] turns weights into shares.
//!
//! [`kitagawa_levels`] takes weights and means for populations that need not
//! hold the same strata: the gap is over each population's own strata, both
//! parts over the strata both hold, at either population's rates, and the
//! strata held by one population are what remains of the gap.
//!
//! [`kitagawa_totals`] takes the weight and the weighted outcome sum of each
//! stratum in place of the weight and the mean, and divides them.
//! [`kitagawa_cluster_bootstrap`] adds the pairs cluster bootstrap \[3\] of that
//! decomposition: from per-cluster totals of each stratum, each replicate
//! draws the clusters with replacement, sums the totals over the drawn
//! clusters and decomposes them, so the gap and both splits of a replicate
//! come from one draw. The shares are drawn again in each replicate, since
//! they are totals too. [`composition_share`] is the composition part over the
//! gap, withheld where the two parts largely cancel.
//!
//! [`kitagawa_parts`] forms the same three quantities as [`kitagawa`] but
//! reports each one on its own, so a quantity that is undefined does not take
//! the others with it.
//!
//! # Summation
//!
//! Each sum is the correctly rounded sum of its terms ([`epistat_stats::sum::exact`]),
//! so it does not depend on the order of the strata. In [`kitagawa`] a term with
//! a share of exactly 0 is left out, even where its rate is NaN, since a
//! stratum without members has no rate. Any other term that is not finite makes
//! the decomposition undefined. [`kitagawa_parts`] applies the same rule to each part:
//! the gap needs the shares and rates of both populations, the composition part
//! needs the share gaps and the reference rates, and the rate part needs the
//! shares and the rate gaps. A part whose terms are all skipped or finite is
//! defined, even when another part is not. With reference rates that are all
//! NaN and shares equal to the reference shares, the composition part is 0
//! while the gap and the rate part are `None`.
//!
//! # Edge cases
//!
//! Columns that differ in length or are empty, and a weight that is NaN,
//! infinite or negative, are [`Error::Input`]. A decomposition that a term
//! used leaves undefined, NaN or infinite, or a population without weight, is
//! [`Error::Undefined`]. [`kitagawa_parts`] instead reports each part on its
//! own, `None` only for the part with a term that is not finite. [`shares`]
//! is [`Error::Undefined`] when the weights do not have a positive finite
//! total.
//!
//! In [`kitagawa_cluster_bootstrap`] a replicate whose draw gives a
//! population no weight has no decomposition, and is `None` among the
//! replicates rather than an error. A negative or non-finite cluster total is
//! refused.
//!
//! # Variances
//!
//! With the shares fixed, both parts are linear in the rates, so for
//! independent rates with variances $v_i$ (A) and $u_i$ (B) their variances
//! and covariance are exact sums, which [`kitagawa_variance`] forms. The gap
//! has the variance $\sum_i a_i^2 v_i + \sum_i b_i^2 u_i$; with the reference's
//! rates as the standard
//!
//! $$
//! \begin{aligned}
//! \operatorname{Var}(\text{composition}) &= \sum_i (a_i - b_i)^2 u_i, &
//! \operatorname{Var}(\text{rate}) &= \sum_i a_i^2 (v_i + u_i), \cr
//! \operatorname{Cov}(\text{composition}, \text{rate}) &= -\sum_i (a_i - b_i) a_i u_i,
//! \end{aligned}
//! $$
//!
//! and in the symmetric split
//!
//! $$
//! \begin{aligned}
//! \operatorname{Var}(\text{composition}) &= \sum_i \Bigl(\frac{a_i - b_i}{2}\Bigr)^2 (v_i + u_i), &
//! \operatorname{Var}(\text{rate}) &= \sum_i \Bigl(\frac{a_i + b_i}{2}\Bigr)^2 (v_i + u_i), \cr
//! \operatorname{Cov}(\text{composition}, \text{rate}) &= \sum_i \frac{a_i - b_i}{2} \cdot \frac{a_i + b_i}{2} (v_i - u_i).
//! \end{aligned}
//! $$
//!
//! The variance of the composition part plus that of the rate part plus twice
//! their covariance is the variance of the gap. [`kitagawa_poisson`] takes
//! events and person-time by stratum: the shares are those of the person-time,
//! which is taken as fixed, and the counts are Poisson, so $v_i = d_i / y_i^2$
//! times the square of the multiplier of `per`, estimated from the counts.
//! The intervals are normal, $\text{estimate} \mp z\thinspace\mathrm{se}$ with
//! $z$ the normal quantile at the
//! level's [`Level::upper_probability`]. Rates whose variance has another source,
//! such as a bootstrap or a binomial risk, go to [`kitagawa_variance`]
//! directly. Shares estimated from a sample add a term of their own, which
//! these variances leave out.
//!
//! # Agreement with other software
//!
//! The symmetric decomposition is Das Gupta's decomposition of a rate into an
//! age structure and a rate factor, and the tests check it against
//! `DasGuptR::dgnpop` with `crossclassified`. They check the decomposition
//! with a reference and the variances against the formulas written out in R,
//! the exact addition of the parts to the gap, and the reference
//! decomposition of a downstream analysis that forms the same sums with
//! Python's `math.fsum`.
//!
//! # References
//!
//! 1. Kitagawa EM. Components of a difference between two rates. J Am Stat
//!    Assoc 1955;50:1168-1194. doi:10.1080/01621459.1955.10501299
//! 2. Das Gupta P. Standardization and Decomposition of Rates: A User's Manual.
//!    Washington: US Bureau of the Census; 1993. Current Population Reports,
//!    P23-186.
//! 3. Efron B, Tibshirani RJ. An Introduction to the Bootstrap. New York:
//!    Chapman & Hall; 1993.

use core::fmt;

use epistat_core::role::{Role, Weights};
use epistat_core::{
    Bootstrap, CodeOrder, Diagnostics, Estimate, Estimator, FitError, Fitted, Glance, InputError,
    Interval, Level, Missing, Per, Table, TimeUnit, check,
};
use epistat_inference::bootstrap::{Replicated, cluster_totals};
use epistat_stats::sum::{exact, exact_by_group};
use epistat_stats::wald;

use crate::Error;
use crate::error::undefined;
use crate::rates::StrataPair;
use crate::standardisation::{Kept, contrast_clusters, estimate_columns, outcome, shown};
use crate::tables::numbers;

/// A gap split into its two parts.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Decomposition {
    gap: f64,
    composition: f64,
    rate: f64,
}

impl Decomposition {
    /// The overall rate of A minus that of B.
    #[must_use]
    pub const fn gap(&self) -> f64 {
        self.gap
    }

    /// The part from the difference in shares.
    #[must_use]
    pub const fn composition(&self) -> f64 {
        self.composition
    }

    /// The part from the difference in rates.
    #[must_use]
    pub const fn rate(&self) -> f64 {
        self.rate
    }
}

impl std::fmt::Display for Decomposition {
    /// The gap and its two parts, to four significant digits.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "gap {:.4} = composition {:.4} + rate {:.4}",
            self.gap, self.composition, self.rate
        )
    }
}

/// A gap split into its two parts, each `None` when its own terms are not
/// finite. See [`kitagawa_parts`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecompositionParts {
    /// The overall rate of A minus that of B.
    pub gap: Option<f64>,
    /// The part from the difference in shares.
    pub composition: Option<f64>,
    /// The part from the difference in rates.
    pub rate: Option<f64>,
}

/// Two populations over the same strata: in stratum `i`, A has the share
/// `shares[i]` of its weight and the rate `rates[i]`, and the reference B
/// has `reference_shares[i]` and `reference_rates[i]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Populations<'a> {
    /// A's share of its weight in each stratum.
    pub shares: &'a [f64],
    /// A's rate in each stratum.
    pub rates: &'a [f64],
    /// B's share of its weight in each stratum.
    pub reference_shares: &'a [f64],
    /// B's rate in each stratum.
    pub reference_rates: &'a [f64],
}

impl Populations<'_> {
    /// The four columns, checked to be of one length with at least one row.
    fn columns(&self) -> Result<[&[f64]; 4], Error> {
        check_columns([
            ("shares", self.shares),
            ("rates", self.rates),
            ("reference_shares", self.reference_shares),
            ("reference_rates", self.reference_rates),
        ])
    }
}

impl<'a> Populations<'a> {
    /// The populations of `table`, one row per stratum, borrowed: the `f64` columns of the same names as the fields.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not `f64` or null.
    pub fn from_table(
        table: &'a Table<'_>,
        shares: &str,
        rates: &str,
        reference_shares: &str,
        reference_rates: &str,
    ) -> Result<Self, Error> {
        Ok(Self {
            shares: numbers(table, "shares", shares)?,
            rates: numbers(table, "rates", rates)?,
            reference_shares: numbers(table, "reference_shares", reference_shares)?,
            reference_rates: numbers(table, "reference_rates", reference_rates)?,
        })
    }
}

/// Two populations whose strata need not be the same: in stratum `i`, A has
/// the weight `weights[i]` and the mean rate `rates[i]`, and the reference B
/// `reference_weights[i]` and `reference_rates[i]`. A weight of 0 means the
/// population does not hold the stratum, and its rate is not read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelRates<'a> {
    /// A's weight in each stratum.
    pub weights: &'a [f64],
    /// A's mean rate in each stratum.
    pub rates: &'a [f64],
    /// B's weight in each stratum.
    pub reference_weights: &'a [f64],
    /// B's mean rate in each stratum.
    pub reference_rates: &'a [f64],
}

impl<'a> LevelRates<'a> {
    /// The populations of `table`, one row per stratum, borrowed: the `f64` columns of the same names as the fields.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not `f64` or null.
    pub fn from_table(
        table: &'a Table<'_>,
        weights: &str,
        rates: &str,
        reference_weights: &str,
        reference_rates: &str,
    ) -> Result<Self, Error> {
        Ok(Self {
            weights: numbers(table, "weights", weights)?,
            rates: numbers(table, "rates", rates)?,
            reference_weights: numbers(table, "reference_weights", reference_weights)?,
            reference_rates: numbers(table, "reference_rates", reference_rates)?,
        })
    }
}

/// The shares of two populations and the variances of their rates, over the
/// same strata, for [`kitagawa_variance`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RateVariances<'a> {
    /// A's share of its weight in each stratum.
    pub shares: &'a [f64],
    /// The variance of A's rate in each stratum.
    pub variances: &'a [f64],
    /// B's share of its weight in each stratum.
    pub reference_shares: &'a [f64],
    /// The variance of B's rate in each stratum.
    pub reference_variances: &'a [f64],
}

impl<'a> RateVariances<'a> {
    /// The shares and variances of `table`, one row per stratum, borrowed: the `f64` columns of the same names as the fields.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not `f64` or null.
    pub fn from_table(
        table: &'a Table<'_>,
        shares: &str,
        variances: &str,
        reference_shares: &str,
        reference_variances: &str,
    ) -> Result<Self, Error> {
        Ok(Self {
            shares: numbers(table, "shares", shares)?,
            variances: numbers(table, "variances", variances)?,
            reference_shares: numbers(table, "reference_shares", reference_shares)?,
            reference_variances: numbers(table, "reference_variances", reference_variances)?,
        })
    }
}

/// Four named columns, checked to be of one length with at least one row.
fn check_columns<'a>(columns: [(&'static str, &'a [f64]); 4]) -> Result<[&'a [f64]; 4], Error> {
    crate::error::columns(&columns.map(|(what, values)| (what, values.len())))?;
    Ok(columns.map(|(_, values)| values))
}

/// The error of a decomposition with a term that is not finite.
const fn not_finite_term() -> Error {
    undefined(
        "the decomposition",
        "a term it uses is not finite, as a rate where the share is positive",
    )
}

/// The sum of `left * right` over the strata, skipping a zero `left`, or
/// `None` when a term that is used is not finite.
fn sum_products(left: &[f64], right: &[f64]) -> Option<f64> {
    let mut terms = Vec::with_capacity(left.len());
    for (&a, &b) in left.iter().zip(right) {
        if a == 0.0 {
            continue;
        }
        let term = a * b;
        if !term.is_finite() {
            return None;
        }
        terms.push(term);
    }
    Some(exact(terms))
}

/// The shares $w_i / \sum_j w_j$ of non-negative weights, the total taken as a
/// correctly rounded sum.
///
/// # Errors
///
/// [`Error::Input`] for a weight that is NaN, infinite or negative, and
/// [`Error::Undefined`] when the weights do not have a positive finite total.
pub fn shares(weights: &[f64]) -> Result<Vec<f64>, Error> {
    check::weights("weights", weights)?;
    share_values(weights).ok_or(undefined(
        "the shares",
        "the weights have no positive finite total",
    ))
}

/// [`shares`] of weights already checked, `None` without a positive finite
/// total.
fn share_values(weights: &[f64]) -> Option<Vec<f64>> {
    if weights.iter().any(|&w| !(w >= 0.0 && w.is_finite())) {
        return None;
    }
    let total = exact(weights.iter().copied());
    (total > 0.0 && total.is_finite()).then(|| weights.iter().map(|&w| w / total).collect())
}

/// The decomposition of the gap between A and the reference B, with B's rates
/// as the standard: $\text{composition} = \sum_i (a_i - b_i) q_i$ and
/// $\text{rate} = \sum_i a_i (r_i - q_i)$. The gap is
/// $\sum_i a_i r_i - \sum_i b_i q_i$.
///
/// ```
/// use epistat_epi::decomposition::{Populations, kitagawa};
///
/// let d = kitagawa(Populations {
///     shares: &[0.75, 0.25],
///     rates: &[8.0, 16.0],
///     reference_shares: &[0.5, 0.5],
///     reference_rates: &[4.0, 12.0],
/// })?;
/// assert_eq!(d.gap(), 2.0);
/// assert_eq!(d.composition() + d.rate(), d.gap());
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or are empty, and
/// [`Error::Undefined`] when a term used is not finite.
pub fn kitagawa(populations: Populations<'_>) -> Result<Decomposition, Error> {
    let [shares, rates, reference_shares, reference_rates] = populations.columns()?;
    reference_split(shares, rates, reference_shares, reference_rates).ok_or(not_finite_term())
}

/// The arithmetic of [`kitagawa`] on columns already checked.
fn reference_split(
    shares: &[f64],
    rates: &[f64],
    reference_shares: &[f64],
    reference_rates: &[f64],
) -> Option<Decomposition> {
    let own = sum_products(shares, rates)?;
    let reference = sum_products(reference_shares, reference_rates)?;
    let share_gap: Vec<f64> = shares
        .iter()
        .zip(reference_shares)
        .map(|(a, b)| a - b)
        .collect();
    let rate_gap: Vec<f64> = rates
        .iter()
        .zip(reference_rates)
        .map(|(a, b)| a - b)
        .collect();
    Some(Decomposition {
        gap: own - reference,
        composition: sum_products(&share_gap, reference_rates)?,
        rate: sum_products(shares, &rate_gap)?,
    })
}

/// The same decomposition as [`kitagawa`], with each of the gap, the
/// composition part and the rate part `None` on its own when a term it uses is
/// not finite. A term with a share or share gap of exactly 0 is left out.
///
/// Where [`kitagawa`] is `Ok`, every part here is `Some` and equal to it bit
/// for bit.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or are empty.
pub fn kitagawa_parts(populations: Populations<'_>) -> Result<DecompositionParts, Error> {
    let [shares, rates, reference_shares, reference_rates] = populations.columns()?;
    let gaps = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
    let gap = sum_products(shares, rates)
        .zip(sum_products(reference_shares, reference_rates))
        .map(|(own, reference)| own - reference);
    Ok(DecompositionParts {
        gap,
        composition: sum_products(&gaps(shares, reference_shares), reference_rates),
        rate: sum_products(shares, &gaps(rates, reference_rates)),
    })
}

/// The decomposition with both parts weighted at the average of A and B:
/// $\text{composition} = \sum_i (a_i - b_i) (r_i + q_i) / 2$ and
/// $\text{rate} = \sum_i (r_i - q_i) (a_i + b_i) / 2$. The gap is
/// $\sum_i a_i r_i - \sum_i b_i q_i$.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or are empty, and
/// [`Error::Undefined`] when a term is not finite.
pub fn kitagawa_symmetric(populations: Populations<'_>) -> Result<Decomposition, Error> {
    let [shares, rates, reference_shares, reference_rates] = populations.columns()?;
    symmetric_split(shares, rates, reference_shares, reference_rates).ok_or(not_finite_term())
}

/// The arithmetic of [`kitagawa_symmetric`] on columns already checked.
#[expect(
    clippy::manual_midpoint,
    reason = "the average is (x + y) / 2, as in the Python it reproduces"
)]
fn symmetric_split(
    shares: &[f64],
    rates: &[f64],
    reference_shares: &[f64],
    reference_rates: &[f64],
) -> Option<Decomposition> {
    let n = shares.len();
    let mut own = Vec::with_capacity(n);
    let mut reference = Vec::with_capacity(n);
    let mut composition = Vec::with_capacity(n);
    let mut rate = Vec::with_capacity(n);
    for i in 0..n {
        let (a, r, b, q) = (shares[i], rates[i], reference_shares[i], reference_rates[i]);
        own.push(a * r);
        reference.push(b * q);
        composition.push((a - b) * ((r + q) / 2.0));
        rate.push((r - q) * ((a + b) / 2.0));
    }
    let finite = |terms: &[f64]| terms.iter().all(|t| t.is_finite());
    if !(finite(&own) && finite(&reference) && finite(&composition) && finite(&rate)) {
        return None;
    }
    Some(Decomposition {
        gap: exact(own) - exact(reference),
        composition: exact(composition),
        rate: exact(rate),
    })
}

/// The composition and rate parts of a gap over the strata both populations
/// hold, and the remainder from the strata only one holds.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelSplit {
    /// The part from the difference in shares, over the shared strata.
    pub composition: f64,
    /// The part from the difference in rates, over the shared strata.
    pub rate: f64,
    /// $\text{gap} - \text{composition} - \text{rate}$: what the strata held by one population
    /// contribute.
    pub unmatched: f64,
}

/// [`kitagawa_levels`]: the gap, its split at each population's rates, and
/// the number of strata both hold and one holds.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LevelDecomposition {
    gap: f64,
    at_reference_rates: LevelSplit,
    at_own_rates: LevelSplit,
    shared: usize,
    unmatched: usize,
}

impl LevelDecomposition {
    /// The overall rate of A minus that of B, each over its own strata.
    #[must_use]
    pub const fn gap(&self) -> f64 {
        self.gap
    }

    /// The split with B's rates as the standard:
    /// $\text{composition} = \sum_i (a_i - b_i) q_i$ and
    /// $\text{rate} = \sum_i a_i (r_i - q_i)$ over the shared strata.
    #[must_use]
    pub const fn at_reference_rates(&self) -> &LevelSplit {
        &self.at_reference_rates
    }

    /// The split with A's rates as the standard:
    /// $\text{composition} = \sum_i (a_i - b_i) r_i$ and
    /// $\text{rate} = \sum_i b_i (r_i - q_i)$ over the shared strata.
    #[must_use]
    pub const fn at_own_rates(&self) -> &LevelSplit {
        &self.at_own_rates
    }

    /// Strata with positive weight in both populations.
    #[must_use]
    pub const fn shared(&self) -> usize {
        self.shared
    }

    /// Strata with positive weight in one population only.
    #[must_use]
    pub const fn unmatched(&self) -> usize {
        self.unmatched
    }
}

/// The Kitagawa decomposition of two weighted means whose populations need
/// not hold the same strata.
///
/// The strata are those of [`LevelRates`]. The
/// shares are each population's weights over its own total, so the gap is
/// $\sum_i a_i r_i - \sum_i b_i q_i$ over all strata. The composition and rate parts are
/// formed over the strata both hold, at B's rates and at A's, and the strata
/// held by one population, which have no comparison within the stratum, are
/// what remains of the gap. Every sum is correctly rounded, as in
/// [`kitagawa`].
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or are empty, or a
/// weight is NaN, infinite or negative, and [`Error::Undefined`] when a
/// population has no weight or a term used is not finite.
pub fn kitagawa_levels(levels: LevelRates<'_>) -> Result<LevelDecomposition, Error> {
    let [weights, rates, reference_weights, reference_rates] = check_columns([
        ("weights", levels.weights),
        ("rates", levels.rates),
        ("reference_weights", levels.reference_weights),
        ("reference_rates", levels.reference_rates),
    ])?;
    check::weights("weights", weights)?;
    check::weights("reference_weights", reference_weights)?;
    if share_values(weights).is_none() || share_values(reference_weights).is_none() {
        return Err(undefined("the decomposition", "a population has no weight"));
    }
    level_split(weights, rates, reference_weights, reference_rates).ok_or(not_finite_term())
}

/// The arithmetic of [`kitagawa_levels`] on columns of one length, `None`
/// for a population without weight, a weight that is not finite and
/// non-negative, or a term that is not finite.
fn level_split(
    weights: &[f64],
    rates: &[f64],
    reference_weights: &[f64],
    reference_rates: &[f64],
) -> Option<LevelDecomposition> {
    let a = share_values(weights)?;
    let b = share_values(reference_weights)?;
    let gap = sum_products(&a, rates)? - sum_products(&b, reference_rates)?;
    let both: Vec<usize> = (0..a.len()).filter(|&i| a[i] > 0.0 && b[i] > 0.0).collect();
    let held = (0..a.len()).filter(|&i| a[i] > 0.0 || b[i] > 0.0).count();
    let pick = |values: &[f64]| -> Vec<f64> { both.iter().map(|&i| values[i]).collect() };
    let (a, b, r, q) = (pick(&a), pick(&b), pick(rates), pick(reference_rates));
    let share_gap: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
    let rate_gap: Vec<f64> = r.iter().zip(&q).map(|(x, y)| x - y).collect();
    let split = |composition: f64, rate: f64| LevelSplit {
        composition,
        rate,
        unmatched: gap - composition - rate,
    };
    Some(LevelDecomposition {
        gap,
        at_reference_rates: split(sum_products(&share_gap, &q)?, sum_products(&a, &rate_gap)?),
        at_own_rates: split(sum_products(&share_gap, &r)?, sum_products(&b, &rate_gap)?),
        shared: both.len(),
        unmatched: held - both.len(),
    })
}

/// Totals of two populations over the same strata, from which their weights
/// and mean rates follow: in stratum `i`, A has the weight `weights[i]` and
/// the weighted outcome sum `weighted_sums[i]`, and B the same in the two
/// reference columns. The mean rate of a stratum is its weighted sum over its
/// weight, and a population with weight 0 in a stratum does not hold it.
#[derive(Debug, Clone, Copy)]
pub struct LevelTotals<'a> {
    /// A's weight in each stratum.
    pub weights: &'a [f64],
    /// A's sum of weight times outcome in each stratum.
    pub weighted_sums: &'a [f64],
    /// B's weight in each stratum.
    pub reference_weights: &'a [f64],
    /// B's sum of weight times outcome in each stratum.
    pub reference_weighted_sums: &'a [f64],
}

impl<'a> LevelTotals<'a> {
    /// The totals of `table`, one row per stratum, borrowed: the `f64` columns of the same names as the fields.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not `f64` or null.
    pub fn from_table(
        table: &'a Table<'_>,
        weights: &str,
        weighted_sums: &str,
        reference_weights: &str,
        reference_weighted_sums: &str,
    ) -> Result<Self, Error> {
        Ok(Self {
            weights: numbers(table, "weights", weights)?,
            weighted_sums: numbers(table, "weighted_sums", weighted_sums)?,
            reference_weights: numbers(table, "reference_weights", reference_weights)?,
            reference_weighted_sums: numbers(
                table,
                "reference_weighted_sums",
                reference_weighted_sums,
            )?,
        })
    }
}

/// The mean rates of weighted sums: `sum / weight` where the weight is
/// positive and 0, which is not read, where it is not.
fn rates_of(weights: &[f64], sums: &[f64]) -> Vec<f64> {
    weights
        .iter()
        .zip(sums)
        .map(|(&w, &s)| if w > 0.0 { s / w } else { 0.0 })
        .collect()
}

/// [`kitagawa_levels`] of the weights and the mean rates of `totals`. A
/// stratum's rate is its weighted sum divided by its weight, in one division.
///
/// # Errors
///
/// As [`kitagawa_levels`].
pub fn kitagawa_totals(totals: LevelTotals<'_>) -> Result<LevelDecomposition, Error> {
    check_columns([
        ("weights", totals.weights),
        ("weighted_sums", totals.weighted_sums),
        ("reference_weights", totals.reference_weights),
        ("reference_weighted_sums", totals.reference_weighted_sums),
    ])?;
    kitagawa_levels(LevelRates {
        weights: totals.weights,
        rates: &rates_of(totals.weights, totals.weighted_sums),
        reference_weights: totals.reference_weights,
        reference_rates: &rates_of(totals.reference_weights, totals.reference_weighted_sums),
    })
}

/// [`kitagawa_totals`] on columns of one length, `None` where it is
/// undefined or the weights are not finite and non-negative.
fn totals_split(totals: LevelTotals<'_>) -> Option<LevelDecomposition> {
    level_split(
        totals.weights,
        &rates_of(totals.weights, totals.weighted_sums),
        totals.reference_weights,
        &rates_of(totals.reference_weights, totals.reference_weighted_sums),
    )
}

/// The composition part of a split as a share of the gap,
/// $\text{composition} / \text{gap}$, or `None` when the gap is 0 or
/// $\lvert \text{gap} \rvert \le c \thinspace (\lvert \text{composition} \rvert + \lvert \text{rate} \rvert)$,
/// with $c$ = `cancellation`.
///
/// Where the two parts largely cancel, the gap is a small remainder of two
/// larger numbers and the share swings with it. `cancellation` is how small
/// that remainder may be, relative to the movement of the two parts, before
/// the share is withheld; `0.01` withholds it when the gap is at most 1% of
/// the movement. The threshold is the caller's choice and is not derived.
#[must_use]
pub fn composition_share(gap: f64, split: &LevelSplit, cancellation: f64) -> Option<f64> {
    let movement = split.composition.abs() + split.rate.abs();
    if gap.abs() <= cancellation * movement || gap == 0.0 {
        return None;
    }
    Some(split.composition / gap)
}

/// [`kitagawa_cluster_bootstrap`]: the decomposition at the point and in each
/// replicate, `None` in a replicate where it is undefined.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct LevelBootstrap {
    /// The decomposition of the point totals.
    pub point: LevelDecomposition,
    /// The decomposition of each replicate's totals, in replicate order.
    pub replicates: Vec<Option<LevelDecomposition>>,
}

impl LevelBootstrap {
    /// One quantity of the decomposition at the point and in each replicate,
    /// undefined where the decomposition is. For example
    /// `boot.replicated(|d| d.at_reference_rates().composition)`.
    #[must_use]
    pub fn replicated(&self, part: impl Fn(&LevelDecomposition) -> f64) -> Replicated {
        Replicated::new(
            Some(part(&self.point)),
            self.replicates
                .iter()
                .map(|replicate| replicate.as_ref().map(&part))
                .collect(),
        )
    }
}

/// The decomposition of [`kitagawa_totals`] with its pairs cluster bootstrap.
///
/// `point` gives the totals of the estimate itself, one value per stratum.
/// `clusters` gives, for each stratum in the same order, the four totals of
/// each cluster: every column holds one value per cluster, in the same
/// cluster order. Each replicate draws `G` of the `G` clusters with
/// replacement, as `epistat_inference::bootstrap::cluster_totals` does, sums
/// each column over the drawn clusters, and decomposes those totals as
/// [`kitagawa_totals`] does the point. Replicate `r` draws from
/// `replicate_seed(bootstrap.seed, r)`.
///
/// The point totals are the caller's: they may be summed more exactly than
/// the per-cluster ones, or over rows the bootstrap does not see, so the
/// point need not be the decomposition of the summed cluster totals.
///
/// # Errors
///
/// [`InputError::Length`] when `clusters` does not hold one entry per
/// stratum of `point` or its columns differ in length, [`InputError::Empty`]
/// for no strata, [`InputError::NotFinite`] for a cluster total that is not
/// finite, and [`InputError::Domain`] for a negative cluster weight; those of
/// [`kitagawa_totals`] for the point.
pub fn kitagawa_cluster_bootstrap(
    point: LevelTotals<'_>,
    clusters: &[LevelTotals<'_>],
    bootstrap: Bootstrap,
) -> Result<LevelBootstrap, Error> {
    let point_decomposition = kitagawa_totals(point)?;
    let strata = point.weights.len();
    check::same_length("strata of the cluster totals", strata, clusters.len())?;
    let mut columns: Vec<&[f64]> = Vec::with_capacity(4 * strata);
    for totals in clusters {
        columns.extend([
            totals.weights,
            totals.weighted_sums,
            totals.reference_weights,
            totals.reference_weighted_sums,
        ]);
        check::weights("cluster weight", totals.weights)?;
        check::weights("cluster weight", totals.reference_weights)?;
    }
    let draws = cluster_totals(&columns, bootstrap).map_err(|error| match error {
        epistat_inference::Error::Input(input) => Error::Input(input),
        _ => Error::Input(InputError::Empty {
            what: "the per-cluster totals",
        }),
    })?;
    let replicates = draws
        .rows()
        .map(|row| {
            let column =
                |offset: usize| -> Vec<f64> { (0..strata).map(|i| row[4 * i + offset]).collect() };
            let (w, s, rw, rs) = (column(0), column(1), column(2), column(3));
            totals_split(LevelTotals {
                weights: &w,
                weighted_sums: &s,
                reference_weights: &rw,
                reference_weighted_sums: &rs,
            })
        })
        .collect();
    Ok(LevelBootstrap {
        point: point_decomposition,
        replicates,
    })
}

epistat_core::spec! {
    /// The Kitagawa decomposition of the difference between the weighted mean
    /// outcomes of two arms over the levels of a column, with its pairs
    /// cluster bootstrap: [`kitagawa_cluster_bootstrap`] of the totals of a
    /// table with one row per person.
    ///
    /// The treated are population A and the comparison rows population B. A
    /// row of weight 0 is left out, and a cluster of such rows alone is not
    /// drawn. The point is formed from correctly rounded sums over the rows,
    /// and the replicates from correctly rounded sums over each cluster.
    ///
    /// ```
    /// use epistat_core::{Estimator, Table};
    /// use epistat_epi::decomposition::KitagawaContrast;
    ///
    /// let people = Table::builder()
    ///     .col("ill", &[true, true, false, false])
    ///     .col("school", &["short", "long", "long", "long"][..])
    ///     .col("income", &[1.0, 3.0, 3.0, 5.0])
    ///     .build()?;
    /// let fit = KitagawaContrast::new("income").treated("ill").by("school").fit(&people)?;
    /// assert_eq!(fit.point().gap(), -2.0);
    /// // Those with a long schooling differ by 1, and half the ill have it.
    /// assert_eq!(fit.point().at_reference_rates().rate, -0.5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct KitagawaContrast {
        required {
            /// The numeric or binary column of the outcome.
            outcome / get_outcome: String as into, r _;
        }
        optional {
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "conf.level";
            /// The fewest defined draws an interval is formed from.
            min_draws / get_min_draws: usize = 3, r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// Whether the rows are independent, so that the bootstrap draws
            /// rows. It takes the place of [`cluster`](Self::cluster).
            independent_rows / get_independent_rows: bool = false, r _;
        }
        maybe {
            /// The binary column of population A.
            treated / get_treated: String as into, r _;
            /// The column of the levels the difference is decomposed over.
            by / get_by: String as into, r _;
            /// The weights; without them every row weighs 1.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, which a bootstrap needs unless
            /// the rows are [independent](Self::independent_rows).
            cluster / get_cluster: String as into, r "cluster";
            /// The replicates and the seed of a pairs cluster bootstrap: a
            /// replicate draws as many whole clusters as there are, with
            /// replacement. Without it there are no intervals.
            bootstrap / get_bootstrap: Bootstrap, r _;
        }
    }
}

/// The decomposition of a [`KitagawaContrast`].
#[derive(Clone, Debug, PartialEq)]
pub struct KitagawaFit {
    found: LevelBootstrap,
    level: Level,
    min_draws: usize,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

impl KitagawaFit {
    /// The decomposition of the rows.
    #[must_use]
    pub const fn point(&self) -> &LevelDecomposition {
        &self.found.point
    }

    /// The decomposition in each replicate, `None` where it is undefined.
    #[must_use]
    pub fn replicates(&self) -> &[Option<LevelDecomposition>] {
        &self.found.replicates
    }

    /// One quantity of the decomposition at the point and in each replicate,
    /// as [`LevelBootstrap::replicated`].
    #[must_use]
    pub fn replicated(&self, part: impl Fn(&LevelDecomposition) -> f64) -> Replicated {
        self.found.replicated(part)
    }

    /// The percentile interval of one quantity of the decomposition, `None`
    /// with fewer draws than [`min_draws`](KitagawaContrast::min_draws).
    #[must_use]
    pub fn interval(&self, part: impl Fn(&LevelDecomposition) -> f64) -> Option<Interval> {
        let found = self.replicated(part);
        found.percentile_interval(self.level, self.min_draws)
    }

    /// The level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
}

/// The name of a number of [`LevelDecomposition`] in a table, and how it is read.
type Quantity = (&'static str, fn(&LevelDecomposition) -> f64);

/// The quantities of a [`LevelDecomposition`] and their names in a table.
const QUANTITIES: [Quantity; 7] = [
    ("gap", |d| d.gap),
    ("composition_at_reference_rates", |d| {
        d.at_reference_rates.composition
    }),
    ("rate_at_reference_rates", |d| d.at_reference_rates.rate),
    ("unmatched_at_reference_rates", |d| {
        d.at_reference_rates.unmatched
    }),
    ("composition_at_own_rates", |d| d.at_own_rates.composition),
    ("rate_at_own_rates", |d| d.at_own_rates.rate),
    ("unmatched_at_own_rates", |d| d.at_own_rates.unmatched),
];

impl Fitted for KitagawaFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The rows used are those of positive weight.
    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// One row per `quantity`, the gap and then the composition, the rate
    /// and the unmatched part at each population's rates, with its
    /// `estimate`, `lower` and `upper` and the number of `draws`.
    fn to_table(&self) -> Table<'static> {
        let found = QUANTITIES.map(|(_, part)| self.replicated(part));
        let table = Table::builder().col("quantity", QUANTITIES.map(|(name, _)| name).to_vec());
        estimate_columns(table, &found.each_ref(), self.level, self.min_draws)
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for KitagawaFit {
    /// Each quantity with its interval.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Kitagawa decomposition of two arms, cluster bootstrap, {} intervals",
            self.level
        )?;
        for (name, part) in QUANTITIES {
            let interval = self.interval(part);
            write!(
                f,
                "\n  {name}: {} ({}, {})",
                shown(Some(part(self.point()))),
                shown(interval.and_then(|i| i.lower)),
                shown(interval.and_then(|i| i.upper)),
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl Estimator for KitagawaContrast {
    type Fit = KitagawaFit;
    type Error = Error;

    /// The decomposition of the rows of `data`.
    ///
    /// # Errors
    ///
    /// Inside [`FitError::Failed`]: [`InputError::RoleNotSet`] without
    /// `treated` or `by`, and for a bootstrap without a cluster of rows that
    /// are not said to be independent; the errors of the role readers for a
    /// column that is missing, of another kind or null; and
    /// [`Error::Undefined`] when an arm has no weight.
    fn fit(&self, data: &Table<'_>) -> Result<KitagawaFit, FitError<KitagawaFit, Error>> {
        Ok(self.fit_table(data)?)
    }

    /// Refused: the fit is a bootstrap already.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<KitagawaFit, FitError<KitagawaFit, Error>> {
        Err(Error::Unsupported {
            what: "fit_resampled of a Kitagawa contrast, which carries its own bootstrap",
        }
        .into())
    }
}

impl KitagawaContrast {
    fn fit_table(&self, whole: &Table<'_>) -> Result<KitagawaFit, Error> {
        let unset = |role| InputError::RoleNotSet { role };
        let treated = self.treated.as_deref().ok_or(unset("treated"))?;
        let by = self.by.as_deref().ok_or(unset("by"))?;
        let mut columns = vec![self.outcome.as_str(), treated, by];
        columns.extend(self.weights.as_ref().map(Weights::column));
        columns.extend(self.cluster.as_deref());
        let complete = Kept::rows(whole, &columns, self.missing)?;
        let data = complete.table(whole);
        let kept = match &self.weights {
            Some(weights) => {
                let weights = weights.read(data)?;
                Some(data.select_when_read(&row_positions(weights.values(), |w| w > 0.0))?)
            }
            None => None,
        };
        let data = kept.as_ref().unwrap_or(data);
        let n = data.n_rows();
        let cluster = contrast_clusters(
            self.cluster.as_deref(),
            self.independent_rows,
            self.bootstrap.is_some(),
            data,
        )?;
        if n == 0 {
            return Err(undefined("the decomposition", "a population has no weight"));
        }
        let outcome = outcome(&self.outcome, data)?;
        let outcome = outcome.values();
        let treated = Role::new("treated", treated).binary(data)?;
        let treated = treated.values();
        let level = Role::new("by", by).code(data, CodeOrder::Natural)?;
        let strata = level.n_codes();
        let level = level.codes().values();
        let weights = self.weights.as_ref().map(|w| w.read(data)).transpose()?;
        let weight = |row: usize| weights.as_ref().map_or(1.0, |w| w.values()[row]);

        // Per level: A's weight and weighted sum, then B's.
        let slot = |row: usize| 4 * level[row] as usize + if treated[row] { 0 } else { 2 };
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); 4 * strata];
        for row in 0..n {
            members[slot(row)].push(row);
        }
        let total = |part: usize, term: &dyn Fn(usize) -> f64| -> Vec<f64> {
            let of = |level: usize| exact(members[4 * level + part].iter().map(|&row| term(row)));
            (0..strata).map(of).collect()
        };
        let sum = |row: usize| weight(row) * outcome[row];
        let (w, s) = (total(0, &weight), total(0, &sum));
        let (rw, rs) = (total(2, &weight), total(2, &sum));
        let point = LevelTotals {
            weights: &w,
            weighted_sums: &s,
            reference_weights: &rw,
            reference_weighted_sums: &rs,
        };
        let fit = |found| KitagawaFit {
            found,
            level: self.level,
            min_draws: self.min_draws,
            n_rows: whole.n_rows(),
            n_used: n,
            diagnostics: complete.diagnostics().clone(),
        };
        let Some(bootstrap) = self.bootstrap else {
            return Ok(fit(LevelBootstrap {
                point: kitagawa_totals(point)?,
                replicates: Vec::new(),
            }));
        };
        let n_clusters = cluster.iter().max().map_or(0, |&last| last as usize + 1);
        let sums = exact_by_group(&cluster, n_clusters, 4 * strata, |row, out| {
            out.fill(0.0);
            out[slot(row)] = weight(row);
            out[slot(row) + 1] = sum(row);
        })
        .map_err(|error| match error {
            epistat_stats::Error::Input(input) => Error::Input(input),
            _ => Error::Invalid {
                what: "cluster",
                rule: "the cluster sums of the weighted outcome must be finite",
            },
        })?;
        let (levels, _) = sums.as_chunks::<4>();
        let totals: Vec<LevelTotals<'_>> = levels
            .iter()
            .map(|[w, s, rw, rs]| LevelTotals {
                weights: w,
                weighted_sums: s,
                reference_weights: rw,
                reference_weighted_sums: rs,
            })
            .collect();
        Ok(fit(kitagawa_cluster_bootstrap(point, &totals, bootstrap)?))
    }
}

/// The positions of the values that `keep` keeps.
fn row_positions(values: &[f64], keep: impl Fn(f64) -> bool) -> Vec<usize> {
    let rows = values.iter().enumerate();
    rows.filter(|(_, v)| keep(**v))
        .map(|(row, _)| row)
        .collect()
}

/// Which split of a gap a variance is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split {
    /// The rates of the reference as the standard, as [`kitagawa`].
    Reference,
    /// Both parts at the average of the two populations, as
    /// [`kitagawa_symmetric`].
    Symmetric,
}

/// The variances of the gap and the two parts of a decomposition, and the
/// covariance of the parts.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PartVariances {
    /// The variance of the gap.
    pub gap: f64,
    /// The variance of the composition part.
    pub composition: f64,
    /// The variance of the rate part.
    pub rate: f64,
    /// The covariance of the composition part and the rate part.
    pub covariance: f64,
}

/// The sum of `coefficient * variance` over the strata, skipping a zero
/// coefficient, or `None` when a term used is not finite.
fn weighted_variances(coefficients: &[f64], variances: &[f64]) -> Option<f64> {
    sum_products(coefficients, variances)
}

/// The variances of the gap and of the parts of a decomposition with fixed
/// shares and independent rates whose variances are `variances` (A) and
/// `reference_variances` (B). The parts are linear in the rates, so with
/// $v_i$ and $u_i$ the variances of $r_i$ and $q_i$, the gap has the variance
/// $\sum_i a_i^2 v_i + \sum_i b_i^2 u_i$ and the parts those of the
/// [module](self): under [`Split::Reference`]
///
/// $$
/// \sum_i (a_i - b_i)^2 u_i, \qquad \sum_i a_i^2 (v_i + u_i), \qquad -\sum_i (a_i - b_i) a_i u_i,
/// $$
///
/// for the composition, the rate and their covariance, and under
/// [`Split::Symmetric`]
///
/// $$
/// \sum_i \Bigl(\frac{a_i - b_i}{2}\Bigr)^2 (v_i + u_i), \qquad
/// \sum_i \Bigl(\frac{a_i + b_i}{2}\Bigr)^2 (v_i + u_i), \qquad
/// \sum_i \frac{a_i - b_i}{2} \cdot \frac{a_i + b_i}{2} (v_i - u_i).
/// $$
///
/// A term with a coefficient of exactly 0 is left out, as in [`kitagawa`],
/// and the sums are correctly rounded.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or are empty or a
/// variance is negative, and [`Error::Undefined`] when a term used is not
/// finite.
pub fn kitagawa_variance(columns: RateVariances<'_>, split: Split) -> Result<PartVariances, Error> {
    let [shares, variances, reference_shares, reference_variances] = check_columns([
        ("shares", columns.shares),
        ("variances", columns.variances),
        ("reference_shares", columns.reference_shares),
        ("reference_variances", columns.reference_variances),
    ])?;
    for (what, values) in [
        ("variances", variances),
        ("reference_variances", reference_variances),
    ] {
        if let Some(row) = values.iter().position(|&v| v < 0.0) {
            return Err(InputError::Domain {
                what,
                value: values[row],
                domain: "[0, inf)",
                row: Some(row),
            }
            .into());
        }
    }
    part_variances(
        shares,
        variances,
        reference_shares,
        reference_variances,
        split,
    )
    .ok_or(not_finite_term())
}

/// The arithmetic of [`kitagawa_variance`] on columns already checked.
#[expect(
    clippy::manual_midpoint,
    reason = "the average is (x + y) / 2, as in kitagawa_symmetric"
)]
fn part_variances(
    shares: &[f64],
    variances: &[f64],
    reference_shares: &[f64],
    reference_variances: &[f64],
    split: Split,
) -> Option<PartVariances> {
    let map = |f: &dyn Fn(f64, f64) -> f64| -> Vec<f64> {
        shares
            .iter()
            .zip(reference_shares)
            .map(|(&a, &b)| f(a, b))
            .collect()
    };
    let both: Vec<f64> = variances
        .iter()
        .zip(reference_variances)
        .map(|(v, u)| v + u)
        .collect();
    let gap = weighted_variances(&map(&|a, _| a * a), variances)?
        + weighted_variances(&map(&|_, b| b * b), reference_variances)?;
    let (composition, rate, covariance) = match split {
        Split::Reference => (
            weighted_variances(&map(&|a, b| (a - b) * (a - b)), reference_variances)?,
            weighted_variances(&map(&|a, _| a * a), &both)?,
            -weighted_variances(&map(&|a, b| (a - b) * a), reference_variances)?,
        ),
        Split::Symmetric => {
            let difference: Vec<f64> = variances
                .iter()
                .zip(reference_variances)
                .map(|(v, u)| v - u)
                .collect();
            let half_gap = |a: f64, b: f64| (a - b) / 2.0;
            let half_sum = |a: f64, b: f64| (a + b) / 2.0;
            (
                weighted_variances(&map(&|a, b| half_gap(a, b) * half_gap(a, b)), &both)?,
                weighted_variances(&map(&|a, b| half_sum(a, b) * half_sum(a, b)), &both)?,
                weighted_variances(&map(&|a, b| half_gap(a, b) * half_sum(a, b)), &difference)?,
            )
        }
    };
    Some(PartVariances {
        gap,
        composition,
        rate,
        covariance,
    })
}

/// The decomposition of a gap between two sets of Poisson rates with
/// standard errors. See [`kitagawa_poisson`].
///
/// Each part is an [`Estimate`] with its standard error, the normal interval
/// $\text{estimate} \mp z\thinspace\mathrm{se}$ and the two-sided normal p-value that the part is 0,
/// as [`epistat_stats::wald`] forms them.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoissonDecomposition {
    gap: Estimate,
    composition: Estimate,
    rate: Estimate,
    covariance: f64,
}

impl PoissonDecomposition {
    /// The crude rate of A minus that of B.
    #[must_use]
    pub const fn gap(&self) -> &Estimate {
        &self.gap
    }

    /// The part from the difference in shares of person-time.
    #[must_use]
    pub const fn composition(&self) -> &Estimate {
        &self.composition
    }

    /// The part from the difference in rates.
    #[must_use]
    pub const fn rate(&self) -> &Estimate {
        &self.rate
    }

    /// The covariance of the composition part and the rate part.
    #[must_use]
    pub const fn covariance(&self) -> f64 {
        self.covariance
    }
}

/// The Kitagawa decomposition of the gap in crude rates between A and the
/// reference B from events and person-time by stratum, with standard errors
/// and normal intervals at `level`.
///
/// The shares are each population's shares of its person-time, from
/// [`shares`], and the rates $m d / y$ with $m$ the multiplier of `per` for
/// the person-time's `unit`, so the gap is the difference of the crude rates
/// expressed `per` person-time. The estimates are those of [`kitagawa`] or
/// [`kitagawa_symmetric`], bit for bit. The person-time is taken as fixed and
/// the counts as Poisson, so a rate has the variance $m^2 d / y^2$ and the
/// variances are those of [`kitagawa_variance`]; they are exact for the
/// linear parts and estimated from the counts, so a stratum without events
/// adds nothing to them.
///
/// # Errors
///
/// [`crate::Error::Input`] when the slices differ in length or are empty, or
/// a count or a person-time is negative or not finite,
/// [`crate::Error::Invalid`] for a stratum with events and no person-time,
/// and [`crate::Error::Undefined`] when a population has no person-time, or a
/// rate that is used is undefined: a stratum without person-time in one
/// population and with it in the other has no rate where one is needed.
pub fn kitagawa_poisson(
    groups: StrataPair<'_>,
    split: Split,
    level: Level,
    per: Per,
    unit: TimeUnit,
) -> Result<PoissonDecomposition, Error> {
    let StrataPair { group, reference } = groups;
    let per = per.multiplier(unit)?;
    let n = group.events.len();
    crate::error::columns(&[
        ("events", n),
        ("person-time", group.time.len()),
        ("reference events", reference.events.len()),
        ("reference person-time", reference.time.len()),
    ])?;
    for (what, values) in [
        ("events", group.events),
        ("person-time", group.time),
        ("reference events", reference.events),
        ("reference person-time", reference.time),
    ] {
        check::finite(what, values)?;
        if let Some(&value) = values.iter().find(|&&v| v < 0.0) {
            return Err(InputError::Domain {
                what,
                value,
                domain: "[0, inf)",
                row: None,
            }
            .into());
        }
    }
    let events_without_time =
        |events: &[f64], time: &[f64]| events.iter().zip(time).any(|(&d, &y)| y == 0.0 && d > 0.0);
    if events_without_time(group.events, group.time)
        || events_without_time(reference.events, reference.time)
    {
        return Err(Error::Invalid {
            what: "stratum",
            rule: "has events without person-time",
        });
    }
    let (Some(share_a), Some(share_b)) = (share_values(group.time), share_values(reference.time))
    else {
        return Err(undefined(
            "the decomposition",
            "a population has no person-time",
        ));
    };
    let rates = |events: &[f64], time: &[f64]| -> (Vec<f64>, Vec<f64>) {
        events
            .iter()
            .zip(time)
            .map(|(&d, &y)| (per * d / y, per * per * d / (y * y)))
            .unzip()
    };
    let (rate_a, var_a) = rates(group.events, group.time);
    let (rate_b, var_b) = rates(reference.events, reference.time);
    let d = match split {
        Split::Reference => reference_split(&share_a, &rate_a, &share_b, &rate_b),
        Split::Symmetric => symmetric_split(&share_a, &rate_a, &share_b, &rate_b),
    }
    .ok_or(not_finite_term())?;
    let v = part_variances(&share_a, &var_a, &share_b, &var_b, split).ok_or(not_finite_term())?;
    let part = |estimate: f64, variance: f64| wald(estimate, Some(variance.sqrt()), level);
    Ok(PoissonDecomposition {
        gap: part(d.gap, v.gap),
        composition: part(d.composition, v.composition),
        rate: part(d.rate, v.rate),
        covariance: v.covariance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Binary fractions, so every value below is exact.
    const A: [f64; 2] = [0.75, 0.25];
    const R: [f64; 2] = [8.0, 16.0];
    const B: [f64; 2] = [0.5, 0.5];
    const Q: [f64; 2] = [4.0, 12.0];

    #[test]
    fn a_table_gives_the_decomposition_of_its_totals() {
        let ill = [true, true, true, false, false, false, false];
        let school = ["s", "l", "l", "s", "l", "l", "s"];
        let y = [2.0, 5.0, 3.0, 4.0, 6.0, 9.0, 1.0];
        let w = [1.0, 1.0, 2.0, 0.5, 1.5, 1.0, 0.0];
        let family = ["a", "b", "b", "a", "c", "d", "z"];
        let data = Table::builder()
            .col("ill", ill.to_vec())
            .col("school", school.map(str::to_owned).to_vec())
            .col("y", y.to_vec())
            .col("w", w.to_vec())
            .col("family", family.map(str::to_owned).to_vec())
            .build()
            .unwrap();
        let contrast = KitagawaContrast::new("y")
            .treated("ill")
            .by("school")
            .weights(Weights::sampling("w"))
            .cluster("family")
            .bootstrap(Bootstrap::new(40, epistat_core::Seed(3)));
        // The levels in order are "l" and "s", and the clusters a, b, c, d:
        // the row of weight 0 brings no cluster.
        let point = LevelTotals {
            weights: &[3.0, 1.0],
            weighted_sums: &[11.0, 2.0],
            reference_weights: &[2.5, 0.5],
            reference_weighted_sums: &[18.0, 2.0],
        };
        let by_cluster = [
            LevelTotals {
                weights: &[0.0, 3.0, 0.0, 0.0],
                weighted_sums: &[0.0, 11.0, 0.0, 0.0],
                reference_weights: &[0.0, 0.0, 1.5, 1.0],
                reference_weighted_sums: &[0.0, 0.0, 9.0, 9.0],
            },
            LevelTotals {
                weights: &[1.0, 0.0, 0.0, 0.0],
                weighted_sums: &[2.0, 0.0, 0.0, 0.0],
                reference_weights: &[0.5, 0.0, 0.0, 0.0],
                reference_weighted_sums: &[2.0, 0.0, 0.0, 0.0],
            },
        ];
        let expected =
            kitagawa_cluster_bootstrap(point, &by_cluster, *contrast.get_bootstrap().unwrap());
        let fit = contrast.fit(&data).unwrap();
        assert_eq!(fit.found, expected.unwrap());
        let interval = fit
            .replicated(LevelDecomposition::gap)
            .percentile_interval(Level::P95, 3);
        assert_eq!(fit.interval(LevelDecomposition::gap), interval);
        assert_eq!(fit.to_table().n_rows(), 7);
        let one_arm = data.select(&[0, 1, 2]).unwrap();
        assert!(matches!(
            contrast.fit(&one_arm),
            Err(FitError::Failed(Error::Undefined { .. }))
        ));
        assert!(KitagawaContrast::new("y").fit(&data).is_err());
        let rows = KitagawaContrast::new("y")
            .treated("ill")
            .by("school")
            .bootstrap(Bootstrap::new(4, epistat_core::Seed(3)));
        let error = rows.fit(&data).unwrap_err().into_error();
        let unset = InputError::RoleNotSet { role: "cluster" };
        assert_eq!(error.to_string(), unset.to_string());
        let fit = rows.independent_rows(true).fit(&data).unwrap();
        assert_eq!(fit.replicates().len(), 4);

        // A binary outcome is a share: 1/3 and 1/2 of the arms' people.
        let marks = Table::builder()
            .col("ill", ill[..5].to_vec())
            .col("one", vec!["a".to_owned(); 5])
            .col("mark", vec![true, false, false, true, false])
            .build()
            .unwrap();
        let share = KitagawaContrast::new("mark").treated("ill").by("one");
        let gap = share.fit(&marks).unwrap().point().gap();
        assert!((gap - (1.0 / 3.0 - 0.5)).abs() < 1e-15);
    }

    fn pops<'a>(a: &'a [f64], r: &'a [f64], b: &'a [f64], q: &'a [f64]) -> Populations<'a> {
        Populations {
            shares: a,
            rates: r,
            reference_shares: b,
            reference_rates: q,
        }
    }

    fn levels<'a>(w: &'a [f64], r: &'a [f64], rw: &'a [f64], q: &'a [f64]) -> LevelRates<'a> {
        LevelRates {
            weights: w,
            rates: r,
            reference_weights: rw,
            reference_rates: q,
        }
    }

    /// With every stratum shared, the split at B's rates is [`kitagawa`]'s,
    /// the split at A's rates is [`kitagawa`]'s with the populations swapped
    /// and the signs turned, and nothing is unmatched.
    #[test]
    fn shared_strata_give_kitagawa_at_either_standard() {
        // Weights in the proportions of A and B.
        let d = kitagawa_levels(levels(&[3.0, 1.0], &R, &[2.0, 2.0], &Q)).unwrap();
        let at_b = kitagawa(pops(&A, &R, &B, &Q)).unwrap();
        let swapped = kitagawa(pops(&B, &Q, &A, &R)).unwrap();
        assert_eq!(d.gap(), at_b.gap());
        assert_eq!(
            (
                d.at_reference_rates().composition,
                d.at_reference_rates().rate
            ),
            (at_b.composition(), at_b.rate())
        );
        assert_eq!(
            (d.at_own_rates().composition, d.at_own_rates().rate),
            (-swapped.composition(), -swapped.rate())
        );
        assert_eq!(d.at_reference_rates().unmatched, 0.0);
        assert_eq!(d.at_own_rates().unmatched, 0.0);
        assert_eq!((d.shared(), d.unmatched()), (2, 0));
    }

    /// A stratum held by one population enters the gap and neither part, and
    /// its rate in the other population is not read.
    #[test]
    fn a_stratum_held_by_one_population_is_the_remainder() {
        // A: shares 1/2, 1/4, 1/4 with rates 8, 16, 4. B: shares 1/2, 1/2, 0.
        let d = kitagawa_levels(levels(
            &[2.0, 1.0, 1.0],
            &[8.0, 16.0, 4.0],
            &[1.0, 1.0, 0.0],
            &[4.0, 12.0, f64::NAN],
        ))
        .unwrap();
        // sum(a r) = 4 + 4 + 1 = 9, sum(b q) = 2 + 6 = 8.
        assert_eq!(d.gap(), 1.0);
        // At B's rates: (0 * 4) + (-1/4 * 12) = -3; 1/2 * 4 + 1/4 * 4 = 3.
        assert_eq!(d.at_reference_rates().composition, -3.0);
        assert_eq!(d.at_reference_rates().rate, 3.0);
        assert_eq!(d.at_reference_rates().unmatched, 1.0);
        // At A's rates: -1/4 * 16 = -4; 1/2 * 4 + 1/2 * 4 = 4.
        assert_eq!(d.at_own_rates().composition, -4.0);
        assert_eq!(d.at_own_rates().rate, 4.0);
        assert_eq!(d.at_own_rates().unmatched, 1.0);
        assert_eq!((d.shared(), d.unmatched()), (2, 1));
    }

    #[test]
    fn levels_without_weight_or_with_bad_input_are_refused() {
        assert!(kitagawa_levels(levels(&[1.0], &[1.0], &[0.0], &[1.0])).is_err());
        assert!(
            kitagawa_levels(levels(&[1.0, -1.0], &[1.0, 1.0], &[1.0, 1.0], &[1.0, 1.0])).is_err()
        );
        assert!(kitagawa_levels(levels(&[1.0], &[f64::NAN], &[1.0], &[1.0])).is_err());
        assert!(kitagawa_levels(levels(&[1.0], &[1.0], &[1.0, 1.0], &[1.0, 1.0])).is_err());
        assert!(kitagawa_levels(levels(&[], &[], &[], &[])).is_err());
    }

    #[test]
    fn hand_computed_reference_decomposition() {
        // sum(a r) = 10, sum(b q) = 8, composition = 0.25 * 4 - 0.25 * 12,
        // rate = 0.75 * 4 + 0.25 * 4.
        let d = kitagawa(pops(&A, &R, &B, &Q)).unwrap();
        assert_eq!(d.gap().to_bits(), 2.0_f64.to_bits());
        assert_eq!(d.composition().to_bits(), (-2.0_f64).to_bits());
        assert_eq!(d.rate().to_bits(), 4.0_f64.to_bits());
    }

    #[test]
    fn hand_computed_symmetric_decomposition() {
        // composition = 0.25 * 6 - 0.25 * 14, rate = 4 * 0.625 + 4 * 0.375.
        let d = kitagawa_symmetric(pops(&A, &R, &B, &Q)).unwrap();
        assert_eq!(d.gap().to_bits(), 2.0_f64.to_bits());
        assert_eq!(d.composition().to_bits(), (-2.0_f64).to_bits());
        assert_eq!(d.rate().to_bits(), 4.0_f64.to_bits());
        // Swapping the populations swaps the signs of the parts.
        let swapped = kitagawa_symmetric(pops(&B, &Q, &A, &R)).unwrap();
        assert_eq!(swapped.composition().to_bits(), 2.0_f64.to_bits());
        assert_eq!(swapped.rate().to_bits(), (-4.0_f64).to_bits());
    }

    #[test]
    fn the_parts_add_to_the_gap() {
        let a = shares(&[3.0, 5.0, 2.0, 9.0]).unwrap();
        let b = shares(&[4.0, 1.0, 7.0, 1.0]).unwrap();
        let r = [10.5, 3.25, 8.0, 1.5];
        let q = [9.0, 4.5, 7.25, 2.0];
        for d in [
            kitagawa(pops(&a, &r, &b, &q)).unwrap(),
            kitagawa_symmetric(pops(&a, &r, &b, &q)).unwrap(),
        ] {
            assert!((d.composition() + d.rate() - d.gap()).abs() <= 1e-14 * d.gap().abs().max(1.0));
        }
    }

    #[test]
    fn a_stratum_without_members_has_no_rate() {
        let a = [0.5, 0.5, 0.0];
        let r = [8.0, 16.0, f64::NAN];
        let b = [0.25, 0.75, 0.0];
        let q = [4.0, 12.0, f64::NAN];
        let d = kitagawa(pops(&a, &r, &b, &q)).unwrap();
        // 0.25 * 4 + (-0.25) * 12 and 0.5 * 4 + 0.5 * 4.
        assert_eq!(d.composition().to_bits(), (-2.0_f64).to_bits());
        assert_eq!(d.rate().to_bits(), 4.0_f64.to_bits());
        assert!(kitagawa(pops(&[0.5, 0.5, 0.1], &r, &b, &q)).is_err());
        assert!(kitagawa_symmetric(pops(&a, &r, &b, &q)).is_err());
    }

    /// The sums a downstream analysis forms for one level against the
    /// reference: `sum_products` with `math.fsum`, then the gap and the two
    /// parts.
    fn kernel_copy(
        shares: &[f64],
        excess: &[f64],
        ref_shares: &[f64],
        ref_excess: &[f64],
    ) -> [f64; 3] {
        fn sum_products(left: &[f64], right: &[f64]) -> f64 {
            let mut terms = Vec::with_capacity(left.len());
            for (&a, &b) in left.iter().zip(right) {
                if a == 0.0 {
                    continue;
                }
                terms.push(a * b);
            }
            if terms.iter().all(|t| t.is_finite()) {
                exact(terms)
            } else {
                f64::NAN
            }
        }
        let own = sum_products(shares, excess);
        let own_ref = sum_products(ref_shares, ref_excess);
        let share_gap: Vec<f64> = shares.iter().zip(ref_shares).map(|(a, b)| a - b).collect();
        let excess_gap: Vec<f64> = excess.iter().zip(ref_excess).map(|(a, b)| a - b).collect();
        [
            own - own_ref,
            sum_products(&share_gap, ref_excess),
            sum_products(shares, &excess_gap),
        ]
    }

    #[test]
    fn the_equity_kernel_gives_the_same_bits() {
        let a = shares(&[3.0, 5.0, 0.0, 9.0, 2.5]).unwrap();
        let b = shares(&[4.0, 1.0, 7.0, 1.0, 0.0]).unwrap();
        let r = [10.5, 3.3, f64::NAN, 1.7, 8.1];
        let q = [9.1, 4.5, 7.25, 2.0, f64::NAN];
        // A has no members in stratum 2 and B none in stratum 4, so each has a
        // NaN rate where the other's share is not zero: the product is NaN.
        assert!(kitagawa(pops(&a, &r, &b, &q)).is_err());
        let a = shares(&[3.0, 5.0, 2.0, 9.0, 2.5]).unwrap();
        let b = shares(&[4.0, 1.0, 7.0, 1.0, 6.1]).unwrap();
        let r = [10.5, 3.3, 8.3, 1.7, 8.1];
        let q = [9.1, 4.5, 7.25, 2.0, 0.3];
        let d = kitagawa(pops(&a, &r, &b, &q)).unwrap();
        let reference = kernel_copy(&a, &r, &b, &q);
        assert_eq!(d.gap().to_bits(), reference[0].to_bits());
        assert_eq!(d.composition().to_bits(), reference[1].to_bits());
        assert_eq!(d.rate().to_bits(), reference[2].to_bits());
    }

    #[test]
    fn parts_agree_with_the_whole_and_split_when_undefined() {
        let d = kitagawa(pops(&A, &R, &B, &Q)).unwrap();
        let p = kitagawa_parts(pops(&A, &R, &B, &Q)).unwrap();
        assert_eq!(p.gap.unwrap().to_bits(), d.gap().to_bits());
        assert_eq!(p.composition.unwrap().to_bits(), d.composition().to_bits());
        assert_eq!(p.rate.unwrap().to_bits(), d.rate().to_bits());
        // No comparator weight: every rate is NaN. The reference level has a
        // share gap of exactly 0 in each stratum, so its composition part is 0.
        let nan = [f64::NAN; 2];
        let p = kitagawa_parts(pops(&B, &nan, &B, &nan)).unwrap();
        assert_eq!(p.composition.unwrap().to_bits(), 0.0_f64.to_bits());
        assert_eq!((p.gap, p.rate), (None, None));
        // Another level: the composition part needs the reference rates too.
        let p = kitagawa_parts(pops(&A, &nan, &B, &nan)).unwrap();
        assert_eq!(
            p,
            DecompositionParts {
                gap: None,
                composition: None,
                rate: None
            }
        );
        assert!(kitagawa_parts(pops(&A, &R, &B, &Q[..1])).is_err());
    }

    #[test]
    fn refusals_are_none() {
        assert!(kitagawa(pops(&A, &R, &B, &Q[..1])).is_err());
        assert!(kitagawa(pops(&[], &[], &[], &[])).is_err());
        assert!(shares(&[0.0, 0.0]).is_err());
        assert!(shares(&[1.0, -1.0]).is_err());
        assert!(shares(&[1.0, f64::NAN]).is_err());
        assert_eq!(shares(&[1.0, 3.0]).unwrap(), [0.25, 0.75]);
    }

    #[test]
    fn totals_divide_into_the_rates_of_kitagawa_levels() {
        let (w, sums, rw, rsums) = (
            [2.0, 0.0, 3.0],
            [1.0, 0.0, 2.4],
            [1.0, 4.0, 0.0],
            [0.5, 1.0, 0.0],
        );
        let from_totals = kitagawa_totals(LevelTotals {
            weights: &w,
            weighted_sums: &sums,
            reference_weights: &rw,
            reference_weighted_sums: &rsums,
        })
        .unwrap();
        let direct =
            kitagawa_levels(levels(&w, &[0.5, 0.0, 2.4 / 3.0], &rw, &[0.5, 0.25, 0.0])).unwrap();
        assert_eq!(from_totals, direct);
        assert_eq!((direct.shared(), direct.unmatched()), (1, 2));
    }

    #[test]
    fn the_share_is_withheld_where_the_parts_cancel() {
        let split = LevelSplit {
            composition: 2.0,
            rate: -1.0,
            unmatched: 0.0,
        };
        assert_eq!(composition_share(1.0, &split, 0.01), Some(2.0));
        assert_eq!(composition_share(0.0, &split, 0.01), None);
        assert_eq!(composition_share(0.03, &split, 0.01), None);
        assert_eq!(composition_share(0.031, &split, 0.01), Some(2.0 / 0.031));
    }

    /// Four clusters over two strata, every cluster in both populations.
    fn cluster_columns() -> [[Vec<f64>; 4]; 2] {
        [
            [
                vec![1.0, 2.0, 0.0, 1.0],
                vec![0.5, 1.0, 0.0, 0.25],
                vec![2.0, 0.0, 1.0, 1.0],
                vec![0.4, 0.0, 0.1, 0.3],
            ],
            [
                vec![0.0, 1.0, 3.0, 1.0],
                vec![0.0, 0.9, 1.2, 0.5],
                vec![1.0, 1.0, 0.0, 2.0],
                vec![0.6, 0.2, 0.0, 1.5],
            ],
        ]
    }

    fn views(columns: &[[Vec<f64>; 4]; 2]) -> Vec<LevelTotals<'_>> {
        columns
            .iter()
            .map(|[w, s, rw, rs]| LevelTotals {
                weights: w,
                weighted_sums: s,
                reference_weights: rw,
                reference_weighted_sums: rs,
            })
            .collect()
    }

    #[test]
    fn each_replicate_decomposes_the_totals_of_its_draw() {
        let columns = cluster_columns();
        let clusters = views(&columns);
        let point = LevelTotals {
            weights: &[4.0, 5.0],
            weighted_sums: &[1.75, 2.6],
            reference_weights: &[4.0, 4.0],
            reference_weighted_sums: &[0.8, 2.3],
        };
        let bootstrap = Bootstrap::new(50, epistat_core::Seed(11));
        let out = kitagawa_cluster_bootstrap(point, &clusters, bootstrap).unwrap();
        assert_eq!(out.point, kitagawa_totals(point).unwrap());
        assert_eq!(out.replicates.len(), 50);
        let flat: Vec<&[f64]> = columns
            .iter()
            .flat_map(|c| c.iter().map(Vec::as_slice))
            .collect();
        let totals = cluster_totals(&flat, bootstrap).unwrap();
        for (r, replicate) in out.replicates.iter().enumerate() {
            let t = totals.row(r).unwrap();
            let expected = kitagawa_totals(LevelTotals {
                weights: &[t[0], t[4]],
                weighted_sums: &[t[1], t[5]],
                reference_weights: &[t[2], t[6]],
                reference_weighted_sums: &[t[3], t[7]],
            })
            .ok();
            assert_eq!(*replicate, expected);
        }
        let gap = out.replicated(super::LevelDecomposition::gap);
        assert_eq!(gap.point(), Some(out.point.gap()));
        assert_eq!(gap.draws().len(), 50);
    }

    #[test]
    fn a_draw_without_weight_in_a_population_has_no_decomposition() {
        // Only the first cluster holds the reference population, so a draw
        // that misses it has none.
        let w = [1.0, 1.0, 1.0];
        let s = [0.5, 0.2, 0.1];
        let rw = [1.0, 0.0, 0.0];
        let rs = [0.3, 0.0, 0.0];
        let clusters = [LevelTotals {
            weights: &w,
            weighted_sums: &s,
            reference_weights: &rw,
            reference_weighted_sums: &rs,
        }];
        let point = LevelTotals {
            weights: &[3.0],
            weighted_sums: &[0.8],
            reference_weights: &[1.0],
            reference_weighted_sums: &[0.3],
        };
        let out = kitagawa_cluster_bootstrap(
            point,
            &clusters,
            Bootstrap::new(200, epistat_core::Seed(5)),
        )
        .unwrap();
        let undefined = out.replicates.iter().filter(|d| d.is_none()).count();
        assert!(undefined > 0 && undefined < 200, "{undefined}");
    }

    #[test]
    fn bootstrap_refusals() {
        let columns = cluster_columns();
        let clusters = views(&columns);
        let point = LevelTotals {
            weights: &[1.0, 1.0],
            weighted_sums: &[1.0, 1.0],
            reference_weights: &[1.0, 1.0],
            reference_weighted_sums: &[1.0, 1.0],
        };
        let boot = Bootstrap::new(5, epistat_core::Seed(1));
        assert!(kitagawa_cluster_bootstrap(point, &clusters[..1], boot).is_err());
        let empty = LevelTotals {
            weights: &[],
            weighted_sums: &[],
            reference_weights: &[],
            reference_weighted_sums: &[],
        };
        assert!(kitagawa_cluster_bootstrap(empty, &[], boot).is_err());
        let negative = [-1.0, 1.0, 1.0, 1.0];
        let mut bad = views(&columns);
        bad[0].weights = &negative;
        assert!(kitagawa_cluster_bootstrap(point, &bad, boot).is_err());
        let nan = [f64::NAN, 1.0, 1.0, 1.0];
        let mut bad = views(&columns);
        bad[1].weighted_sums = &nan;
        assert!(kitagawa_cluster_bootstrap(point, &bad, boot).is_err());
    }
}
