//! Diagnostics of positivity: how far the propensities of the two arms
//! overlap, and which covariate cells have no one in an arm.
//!
//! # Overlap of the propensities
//!
//! [`propensity_overlap`] describes the propensities of each arm among the
//! persons of positive weight: their number and weight, their smallest and
//! largest value, type 7 quantiles at the probabilities of the options (R's
//! `quantile` default, unweighted), and the number and weight of persons with
//! a propensity strictly below and strictly above the bounds of the options,
//! whom [`crate::aipw::AipwOptions::trim`] with those bounds would remove.
//!
//! The common support is the interval from the larger of the two arms'
//! smallest propensities to the smaller of their largest, its ends included,
//! and the persons outside it are counted per arm. A person is outside when
//! the propensity is outside the range of the other arm, which is MatchIt's
//! `discard = "both"`. When the two ranges do not meet there is no common
//! support and everyone is outside.
//!
//! # Empty cells
//!
//! [`empty_cells`] cross-classifies the persons of positive weight by
//! discrete covariates given as codes and lists the cells that have persons
//! in one arm and none in the other, as `table(cells, a)` shows them in R. In
//! such a cell the propensity of a saturated model is 0 or 1 and the effect
//! there is not identified without a model that extrapolates.
//!
//! # Edge cases
//!
//! A propensity outside `[0, 1]` or not finite, inputs of different lengths,
//! no persons, an arm without persons of positive weight, and quantile
//! probabilities outside `[0, 1]` are errors. A propensity of exactly 0 or 1
//! is accepted and counted below or above the bounds.
//!
//! # References
//!
//! 1. Petersen ML, Porter KE, Gruber S, Wang Y, van der Laan MJ. Diagnosing
//!    and responding to violations in the positivity assumption. Stat Methods
//!    Med Res. 2012;21(1):31-54.
//! 2. Crump RK, Hotz VJ, Imbens GW, Mitnik OA. Dealing with limited overlap in
//!    estimation of average treatment effects. Biometrika. 2009;96(1):187-99.
//! 3. Ho DE, Imai K, King G, Stuart EA. MatchIt: nonparametric preprocessing
//!    for parametric causal inference. J Stat Softw. 2011;42(8):1-28.
//! 4. Hyndman RJ, Fan Y. Sample quantiles in statistical packages. Am Stat.
//!    1996;50(4):361-5.

use std::collections::BTreeMap;

use epistat_core::{CaseWeights, Probability};
use epistat_stats::quantile;
use epistat_stats::weighted::ProbabilityBounds;

use crate::error::{Error, Result, domain_at, empty};
use crate::shared::{case_weights, check_arms, check_finite, check_len, compensated};

/// The data of [`propensity_overlap`].
#[derive(Debug, Clone, Copy)]
pub struct OverlapInput<'a> {
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The propensity of each person, in `[0, 1]`.
    pub propensity: &'a [f64],
    /// Case weights, 1 for each person when `None`; a person of weight 0 is
    /// left out.
    pub weight: Option<CaseWeights<'a>>,
}

/// What [`propensity_overlap`] reports besides the data.
#[derive(Debug, Clone, PartialEq)]
pub struct OverlapOptions {
    /// The propensities below `lower` and above `upper` are counted. The
    /// default is `[0.1, 0.9]`, the rule of thumb of Crump and others (2009).
    pub bounds: ProbabilityBounds,
    /// The probabilities of the quantiles, each in `[0, 1]`. The default is
    /// 0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99 and 1.
    pub probabilities: Vec<f64>,
}

impl Default for OverlapOptions {
    fn default() -> Self {
        Self {
            bounds: ProbabilityBounds::new(
                Probability::new(0.1).expect("0.1 is a probability"),
                Probability::new(0.9).expect("0.9 is a probability"),
            )
            .expect("0.1 <= 0.9"),
            probabilities: vec![0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0],
        }
    }
}

/// The propensities of one arm, among its persons of positive weight.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ArmOverlap {
    /// The number of persons.
    pub n: usize,
    /// Their total weight.
    pub weight: f64,
    /// The smallest propensity.
    pub min: f64,
    /// The largest propensity.
    pub max: f64,
    /// The type 7 quantiles at [`Overlap::probabilities`].
    pub quantiles: Vec<f64>,
    /// The number of persons with a propensity below the lower bound.
    pub n_below: usize,
    /// Their weight.
    pub weight_below: f64,
    /// The number of persons with a propensity above the upper bound.
    pub n_above: usize,
    /// Their weight.
    pub weight_above: f64,
    /// The number of persons outside the common support.
    pub n_outside_support: usize,
    /// Their weight.
    pub weight_outside_support: f64,
}

/// The overlap of the propensities of the two arms.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Overlap {
    /// The bounds the counts below and above refer to.
    pub bounds: ProbabilityBounds,
    /// The probabilities of the quantiles.
    pub probabilities: Vec<f64>,
    /// The treated.
    pub treated: ArmOverlap,
    /// The controls.
    pub controls: ArmOverlap,
    /// The common support `[lower, upper]`, `None` when the ranges of the two
    /// arms do not meet.
    pub common_support: Option<(f64, f64)>,
}

/// The overlap of the propensities of the treated and the controls.
///
/// # Errors
///
/// [`Error::Input`] for no persons, inputs of different lengths and a
/// propensity that is not finite or is outside `[0, 1]`; [`Error::Invalid`]
/// for an arm without persons of positive weight and a quantile probability
/// outside `[0, 1]`.
pub fn propensity_overlap(input: &OverlapInput<'_>, opts: &OverlapOptions) -> Result<Overlap> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_len("propensity", input.propensity.len(), n)?;
    check_finite("propensity", input.propensity)?;
    if let Some(i) = input
        .propensity
        .iter()
        .position(|&e| !(0.0..=1.0).contains(&e))
    {
        return Err(domain_at("propensity", input.propensity[i], "[0, 1]", i));
    }
    if let Some(i) = opts
        .probabilities
        .iter()
        .position(|p| !(0.0..=1.0).contains(p))
    {
        return Err(Error::invalid_at(
            "probabilities",
            i,
            "a probability is in [0, 1]",
        ));
    }
    let omega = case_weights("weight", input.weight, n)?;
    check_arms(&omega, input.treatment)?;
    let arm = |treated: bool| -> Vec<(f64, f64)> {
        (0..n)
            .filter(|&i| input.treatment[i] == treated && omega[i] > 0.0)
            .map(|i| (input.propensity[i], omega[i]))
            .collect()
    };
    let (treated, controls) = (arm(true), arm(false));
    let range = |persons: &[(f64, f64)]| {
        persons
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(e, _)| {
                (lo.min(e), hi.max(e))
            })
    };
    let (rt, rc) = (range(&treated), range(&controls));
    let (lower, upper) = (rt.0.max(rc.0), rt.1.min(rc.1));
    let common_support = (lower <= upper).then_some((lower, upper));
    let summary = |persons: &[(f64, f64)], (min, max): (f64, f64)| {
        let mut sorted: Vec<f64> = persons.iter().map(|&(e, _)| e).collect();
        sorted.sort_by(f64::total_cmp);
        let quantiles = opts
            .probabilities
            .iter()
            // None only for a sample that is empty or not sorted, which an arm
            // with persons, sorted above, is not.
            .map(|&p| quantile::type7(&sorted, p).unwrap_or(f64::NAN))
            .collect();
        let count = |keep: &dyn Fn(f64) -> bool| {
            let chosen = persons.iter().filter(|&&(e, _)| keep(e));
            (chosen.clone().count(), compensated(chosen.map(|&(_, w)| w)))
        };
        let (n_below, weight_below) = count(&|e| e < opts.bounds.lower());
        let (n_above, weight_above) = count(&|e| e > opts.bounds.upper());
        let (n_outside_support, weight_outside_support) =
            count(&|e| common_support.is_none_or(|(lo, hi)| e < lo || e > hi));
        ArmOverlap {
            n: persons.len(),
            weight: compensated(persons.iter().map(|&(_, w)| w)),
            min,
            max,
            quantiles,
            n_below,
            weight_below,
            n_above,
            weight_above,
            n_outside_support,
            weight_outside_support,
        }
    };
    Ok(Overlap {
        bounds: opts.bounds,
        probabilities: opts.probabilities.clone(),
        treated: summary(&treated, rt),
        controls: summary(&controls, rc),
        common_support,
    })
}

/// The data of [`empty_cells`].
#[derive(Debug, Clone, Copy)]
pub struct CellInput<'a> {
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The discrete covariates, each a code per person.
    pub covariates: &'a [&'a [u32]],
    /// Case weights, 1 for each person when `None`; a person of weight 0 is
    /// left out.
    pub weight: Option<CaseWeights<'a>>,
}

/// A covariate cell with no one in one of the arms.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    /// The code of each covariate, in the order of [`CellInput::covariates`].
    pub codes: Vec<u32>,
    /// The number of treated persons in the cell.
    pub n_treated: usize,
    /// The number of controls in the cell.
    pub n_controls: usize,
    /// The weight of the treated persons in the cell.
    pub weight_treated: f64,
    /// The weight of the controls in the cell.
    pub weight_controls: f64,
}

/// The cells of the covariates that leave an arm empty.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Cells {
    /// The number of cells with persons of positive weight.
    pub n_cells: usize,
    /// The cells with persons in one arm and none in the other, in increasing
    /// order of their codes.
    pub empty: Vec<Cell>,
    /// The number of persons in those cells.
    pub n_persons: usize,
    /// Their weight.
    pub weight: f64,
}

/// The number of controls and of treated persons in a cell, and their
/// weights.
type Tally = ([usize; 2], [Vec<f64>; 2]);

/// The cells of the cross-classification of `covariates` with persons in
/// one arm and none in the other.
///
/// # Errors
///
/// [`Error::Input`] for no persons and inputs of different lengths;
/// [`Error::Invalid`] for no covariates and an arm without persons of
/// positive weight.
pub fn empty_cells(input: &CellInput<'_>) -> Result<Cells> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    if input.covariates.is_empty() {
        return Err(Error::invalid("covariates", "at least one covariate"));
    }
    for c in input.covariates {
        check_len("covariates", c.len(), n)?;
    }
    let omega = case_weights("weight", input.weight, n)?;
    check_arms(&omega, input.treatment)?;
    let mut cells: BTreeMap<Vec<u32>, Tally> = BTreeMap::new();
    for i in (0..n).filter(|&i| omega[i] > 0.0) {
        let codes = input.covariates.iter().map(|c| c[i]).collect();
        let (counts, weights) = cells.entry(codes).or_default();
        let arm = usize::from(input.treatment[i]);
        counts[arm] += 1;
        weights[arm].push(omega[i]);
    }
    let n_cells = cells.len();
    let empty: Vec<Cell> = cells
        .into_iter()
        .filter(|(_, (counts, _))| counts[0] == 0 || counts[1] == 0)
        .map(|(codes, ([n0, n1], [w0, w1]))| Cell {
            codes,
            n_treated: n1,
            n_controls: n0,
            weight_treated: compensated(w1),
            weight_controls: compensated(w0),
        })
        .collect();
    Ok(Cells {
        n_cells,
        n_persons: empty.iter().map(|c| c.n_treated + c.n_controls).sum(),
        weight: compensated(empty.iter().map(|c| c.weight_treated + c.weight_controls)),
        empty,
    })
}
