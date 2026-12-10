//! The closure-free engine forms of the positivity diagnostics: slices in,
//! results out.

use std::collections::BTreeMap;

use epistat_core::{Acceptances, CaseWeights, Diagnostics, Probability};
use epistat_stats::quantile;
use epistat_stats::weighted::ProbabilityBounds;

use super::{ArmOverlap, Cell, Cells, Overlap};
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
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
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
        cell_count: n_cells,
        n_persons: empty.iter().map(|c| c.n_treated + c.n_controls).sum(),
        weight: compensated(empty.iter().map(|c| c.weight_treated + c.weight_controls)),
        empty,
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}
