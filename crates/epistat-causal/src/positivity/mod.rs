//! Diagnostics of positivity: how far the propensities of the two arms
//! overlap, and which covariate cells have no one in an arm.
//!
//! # Overlap of the propensities
//!
//! [`PropensityOverlap`] describes the propensities of each arm among the
//! persons of positive weight: their number and weight, their smallest and
//! largest value, type 7 quantiles at the probabilities of the options (R's
//! `quantile` default, unweighted), and the number and weight of persons with
//! a propensity strictly below and strictly above the bounds of the options,
//! whom [`crate::PropensityRule::Trim`] with those bounds would remove.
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
//! [`EmptyCells`] cross-classifies the persons of positive weight by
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

pub(crate) mod forms;

use epistat_core::{
    Diagnostics, Estimator, FitError, Fitted, Glance, Missing, OpenProbability, PropensityRule,
    Table, Weights,
};
use epistat_linalg::design::Terms;
use epistat_stats::weighted::ProbabilityBounds;

use crate::bind::{Kept, WeightRole, binary, columns, numeric, required};
use crate::error::{Error, Result};
use forms::{CellInput, OverlapInput, OverlapOptions, empty_cells, propensity_overlap};

/// The propensities of one arm, among its persons of positive weight.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ArmOverlap {
    n: usize,
    weight: f64,
    min: f64,
    max: f64,
    quantiles: Vec<f64>,
    n_below: usize,
    weight_below: f64,
    n_above: usize,
    weight_above: f64,
    n_outside_support: usize,
    weight_outside_support: f64,
}

impl ArmOverlap {
    /// The number of persons.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// Their total weight.
    #[must_use]
    pub const fn weight(&self) -> f64 {
        self.weight
    }

    /// The smallest propensity.
    #[must_use]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// The largest propensity.
    #[must_use]
    pub const fn max(&self) -> f64 {
        self.max
    }

    /// The type 7 quantiles at [`Overlap::probabilities`].
    #[must_use]
    pub fn quantiles(&self) -> &[f64] {
        &self.quantiles
    }

    /// The number of persons with a propensity below the lower bound.
    #[must_use]
    pub const fn n_below(&self) -> usize {
        self.n_below
    }

    /// Their weight.
    #[must_use]
    pub const fn weight_below(&self) -> f64 {
        self.weight_below
    }

    /// The number of persons with a propensity above the upper bound.
    #[must_use]
    pub const fn n_above(&self) -> usize {
        self.n_above
    }

    /// Their weight.
    #[must_use]
    pub const fn weight_above(&self) -> f64 {
        self.weight_above
    }

    /// The number of persons outside the common support.
    #[must_use]
    pub const fn n_outside_support(&self) -> usize {
        self.n_outside_support
    }

    /// Their weight.
    #[must_use]
    pub const fn weight_outside_support(&self) -> f64 {
        self.weight_outside_support
    }
}

/// The overlap of the propensities of the two arms.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Overlap {
    bounds: ProbabilityBounds,
    probabilities: Vec<f64>,
    treated: ArmOverlap,
    controls: ArmOverlap,
    common_support: Option<(f64, f64)>,
    pub(crate) diagnostics: Diagnostics,
    pub(crate) rows: Option<Vec<usize>>,
    pub(crate) spec: Option<PropensityOverlap>,
}

impl Overlap {
    /// The bounds the counts below and above refer to.
    #[must_use]
    pub const fn bounds(&self) -> &ProbabilityBounds {
        &self.bounds
    }

    /// The probabilities of the quantiles.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// The treated.
    #[must_use]
    pub const fn treated(&self) -> &ArmOverlap {
        &self.treated
    }

    /// The controls.
    #[must_use]
    pub const fn controls(&self) -> &ArmOverlap {
        &self.controls
    }

    /// The common support `[lower, upper]`, `None` when the ranges of the two
    /// arms do not meet.
    #[must_use]
    pub fn common_support(&self) -> Option<&(f64, f64)> {
        self.common_support.as_ref()
    }
}

/// A covariate cell with no one in one of the arms.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    codes: Vec<u32>,
    n_treated: usize,
    n_controls: usize,
    weight_treated: f64,
    weight_controls: f64,
}

impl Cell {
    /// The code of each covariate, in the order of [`CellInput::covariates`].
    #[must_use]
    pub fn codes(&self) -> &[u32] {
        &self.codes
    }

    /// The number of treated persons in the cell.
    #[must_use]
    pub const fn n_treated(&self) -> usize {
        self.n_treated
    }

    /// The number of controls in the cell.
    #[must_use]
    pub const fn n_controls(&self) -> usize {
        self.n_controls
    }

    /// The weight of the treated persons in the cell.
    #[must_use]
    pub const fn weight_treated(&self) -> f64 {
        self.weight_treated
    }

    /// The weight of the controls in the cell.
    #[must_use]
    pub const fn weight_controls(&self) -> f64 {
        self.weight_controls
    }
}

/// The cells of the covariates that leave an arm empty.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Cells {
    cell_count: usize,
    empty: Vec<Cell>,
    n_persons: usize,
    weight: f64,
    pub(crate) diagnostics: Diagnostics,
    pub(crate) rows: Option<Vec<usize>>,
    pub(crate) spec: Option<EmptyCells>,
}

impl Cells {
    /// The number of cells with persons of positive weight.
    #[must_use]
    pub const fn n_cells(&self) -> usize {
        self.cell_count
    }

    /// The cells with persons in one arm and none in the other, in increasing
    /// order of their codes.
    #[must_use]
    pub fn empty(&self) -> &[Cell] {
        &self.empty
    }

    /// The number of persons in those cells.
    #[must_use]
    pub const fn n_persons(&self) -> usize {
        self.n_persons
    }

    /// Their weight.
    #[must_use]
    pub const fn weight(&self) -> f64 {
        self.weight
    }
}

/// The bounds that count as outside the overlap: those of a trimming or a
/// truncation, none for no rule.
fn count_bounds(rule: PropensityRule) -> Result<ProbabilityBounds> {
    match (
        crate::choices::trimming(rule)?,
        crate::choices::truncation(rule)?,
    ) {
        (Some(bounds), _) | (None, Some(bounds)) => Ok(bounds),
        (None, None) => Ok(ProbabilityBounds::new(
            epistat_core::Probability::new(0.0).expect("0 is a probability"),
            epistat_core::Probability::new(1.0).expect("1 is a probability"),
        )
        .expect("0 <= 1")),
    }
}

/// The rule of thumb of Crump and others (2009): propensities outside
/// `[0.1, 0.9]` are counted.
fn crump_rule() -> PropensityRule {
    PropensityRule::trim_symmetric(OpenProbability::new(0.1).expect("0.1 is an open probability"))
}

/// The quantile probabilities of the overlap summary by default.
fn default_probabilities() -> Vec<f64> {
    vec![0.0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0]
}

epistat_core::spec! {
    /// How far the propensities of the two arms overlap, among the persons
    /// of positive weight: the quantiles of each arm, the persons below and
    /// above the bounds of a [`PropensityRule`], and the persons outside the
    /// common support. The propensity is a column of the table.
    ///
    /// ```
    /// use epistat_causal::positivity::PropensityOverlap;
    /// use epistat_core::Table;
    ///
    /// let treated = [true, true, true, false, false, false];
    /// let propensity = [0.4, 0.6, 0.95, 0.05, 0.3, 0.5];
    /// let data = Table::builder()
    ///     .col("a", &treated)
    ///     .col("e", &propensity)
    ///     .build()?;
    /// let overlap = PropensityOverlap::new().treatment("a").propensity("e").fit(&data)?;
    /// assert_eq!(overlap.treated().n(), 3);
    /// assert!(overlap.common_support().is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct PropensityOverlap {
        required {}
        optional {
            /// The bounds that count persons as outside the overlap: those
            /// of a trimming or a truncation, `[0.1, 0.9]` by default, the
            /// rule of thumb of Crump and others. No rule counts none.
            propensity_rule / get_propensity_rule: PropensityRule = crump_rule(), r "bounds";
            /// The probabilities of the quantiles, each in `[0, 1]`.
            probabilities / get_probabilities: Vec<f64> as list = default_probabilities(), r "probs";
            /// What a null in a column a role reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the treatment: a bool, or 0 and 1.
            treatment / get_treatment: String as into, r "treat";
            /// The column of the propensity of each person, in `[0, 1]`.
            propensity / get_propensity: String as into, r "ps";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused. A person of weight 0 is left out.
            weights / get_weights: Weights as into, r "weights";
        }
    }
}

impl PropensityOverlap {
    /// The overlap in `data`, the roles read from the columns the
    /// specification names.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read, a null unless
    /// [`Missing::DropRows`] is set, no persons and a propensity that is not
    /// finite or outside `[0, 1]`; [`Error::Invalid`] for an arm without
    /// persons of positive weight and a quantile probability outside
    /// `[0, 1]`; [`Error::Unsupported`] for frequency weights.
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<Overlap, FitError<Overlap, Error>> {
        let treatment = required("treatment", self.treatment.as_deref())?;
        let propensity = required("propensity", self.propensity.as_deref())?;
        let read = columns(
            &[Some(treatment), Some(propensity)],
            self.weights.as_ref(),
            &[],
        );
        let kept = Kept::of(data, &read, self.missing, None)?;
        let table = kept.table(data);
        let a = binary(table, "treatment", treatment)?;
        let e = numeric(table, "propensity", propensity)?;
        let weights = WeightRole::read(table, self.weights.as_ref(), None)?;
        let input = OverlapInput {
            treatment: a.values(),
            propensity: e.values(),
            weight: weights.case_weights()?,
        };
        let opts = OverlapOptions {
            bounds: count_bounds(self.propensity_rule)?,
            probabilities: self.probabilities.clone(),
        };
        let mut overlap = propensity_overlap(&input, &opts)?;
        overlap.diagnostics = kept.record(overlap.diagnostics);
        overlap.rows = kept.rows().map(<[usize]>::to_vec);
        overlap.spec = Some(self.clone());
        Ok(overlap)
    }
}

impl Estimator for PropensityOverlap {
    type Fit = Overlap;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<Overlap, FitError<Overlap, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<Overlap, FitError<Overlap, Error>> {
        Err(FitError::Failed(Error::Unsupported {
            what: "refitting a positivity diagnostic on a resample",
        }))
    }
}

impl Overlap {
    /// The specification that was fitted.
    #[must_use]
    pub const fn spec(&self) -> Option<&PropensityOverlap> {
        self.spec.as_ref()
    }

    /// The rows of the table the persons are, when rows with a null were
    /// left out; `None` when every row was read.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

impl Fitted for Overlap {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.treated.n + self.controls.n;
        Glance::new(n, n)
    }

    /// One row per arm: `arm`, `n`, `weight`, `min`, `max`, the persons
    /// below and above the bounds and outside the common support, and a
    /// column `q<p>` per quantile probability.
    fn to_table(&self) -> Table<'static> {
        let arms = [("treated", &self.treated), ("controls", &self.controls)];
        let mut table = Table::builder()
            .col(
                "arm",
                arms.iter()
                    .map(|(name, _)| (*name).to_owned())
                    .collect::<Vec<String>>(),
            )
            .col(
                "n",
                arms.iter().map(|(_, a)| a.n as f64).collect::<Vec<f64>>(),
            )
            .col(
                "weight",
                arms.iter().map(|(_, a)| a.weight).collect::<Vec<f64>>(),
            )
            .col("min", arms.iter().map(|(_, a)| a.min).collect::<Vec<f64>>())
            .col("max", arms.iter().map(|(_, a)| a.max).collect::<Vec<f64>>())
            .col(
                "n_below",
                arms.iter()
                    .map(|(_, a)| a.n_below as f64)
                    .collect::<Vec<f64>>(),
            )
            .col(
                "n_above",
                arms.iter()
                    .map(|(_, a)| a.n_above as f64)
                    .collect::<Vec<f64>>(),
            )
            .col(
                "n_outside_support",
                arms.iter()
                    .map(|(_, a)| a.n_outside_support as f64)
                    .collect::<Vec<f64>>(),
            );
        for (j, p) in self.probabilities.iter().enumerate() {
            let values: Vec<f64> = arms.iter().map(|(_, a)| a.quantiles[j]).collect();
            table = table.col(format!("q{p}"), values);
        }
        table
            .build()
            .expect("the columns of the overlap table have one length and distinct names")
    }
}

impl core::fmt::Display for Overlap {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(f, "Overlap of the propensities")?;
        for (name, arm) in [("treated", &self.treated), ("controls", &self.controls)] {
            writeln!(
                f,
                "{name}: n = {}, propensity {:.4} to {:.4}, {} below and {} above the bounds, {} outside the common support",
                arm.n, arm.min, arm.max, arm.n_below, arm.n_above, arm.n_outside_support
            )?;
        }
        match self.common_support {
            Some((lower, upper)) => writeln!(f, "common support {lower:.4} to {upper:.4}")?,
            None => writeln!(f, "no common support")?,
        }
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "{lines}")?;
        }
        Ok(())
    }
}

epistat_core::spec! {
    /// The covariate cells with persons in one arm and none in the other,
    /// among the persons of positive weight, as `table(cells, a)` shows them
    /// in R. Each covariate is a column whose values are the cell's
    /// categories: text, integers or bools.
    ///
    /// ```
    /// use epistat_causal::positivity::EmptyCells;
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let treated = [true, true, false, false, true, false];
    /// let sex = [0_i64, 1, 0, 0, 1, 0];
    /// let data = Table::builder().col("a", &treated).col("sex", &sex).build()?;
    /// let cells = EmptyCells::new().treatment("a").terms(Terms::new().factor("sex")).fit(&data)?;
    /// assert_eq!(cells.empty().len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct EmptyCells {
        required {}
        optional {
            /// The columns that make the cells, one term for each, at least
            /// one.
            terms / get_terms: Terms as into = Terms::new(), r "cells";
            /// What a null in a column a role reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the treatment: a bool, or 0 and 1.
            treatment / get_treatment: String as into, r "treat";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused. A person of weight 0 is left out.
            weights / get_weights: Weights as into, r "weights";
        }
    }
}

impl EmptyCells {
    /// The empty cells of `data`, the roles read from the columns the
    /// specification names.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing, a null unless [`Missing::DropRows`] is set and no
    /// persons; [`Error::Invalid`] for no covariates and an arm without
    /// persons of positive weight; [`Error::Unsupported`] for frequency
    /// weights.
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<Cells, FitError<Cells, Error>> {
        let treatment = required("treatment", self.treatment.as_deref())?;
        let cell_columns = self.terms.columns();
        let mut names: Vec<&str> = vec![treatment];
        names.extend(cell_columns.iter().copied());
        let read = columns(
            &names.iter().map(|&n| Some(n)).collect::<Vec<_>>(),
            self.weights.as_ref(),
            &[],
        );
        let kept = Kept::of(data, &read, self.missing, None)?;
        let table = kept.table(data);
        let a = binary(table, "treatment", treatment)?;
        let coded = cell_columns
            .iter()
            .map(|name| {
                epistat_core::Role::new("covariate", name)
                    .code(table, epistat_core::CodeOrder::Natural)
                    .map_err(Error::from)
            })
            .collect::<Result<Vec<_>>>()?;
        let columns: Vec<&[u32]> = coded.iter().map(|c| c.codes().values()).collect();
        let weights = WeightRole::read(table, self.weights.as_ref(), None)?;
        let input = CellInput {
            treatment: a.values(),
            covariates: &columns,
            weight: weights.case_weights()?,
        };
        let mut cells = empty_cells(&input)?;
        cells.diagnostics = kept.record(cells.diagnostics);
        cells.rows = kept.rows().map(<[usize]>::to_vec);
        cells.spec = Some(self.clone());
        Ok(cells)
    }
}

impl Estimator for EmptyCells {
    type Fit = Cells;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<Cells, FitError<Cells, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<Cells, FitError<Cells, Error>> {
        Err(FitError::Failed(Error::Unsupported {
            what: "refitting a positivity diagnostic on a resample",
        }))
    }
}

impl Cells {
    /// The specification that was fitted.
    #[must_use]
    pub const fn spec(&self) -> Option<&EmptyCells> {
        self.spec.as_ref()
    }

    /// The rows of the table the persons are, when rows with a null were
    /// left out; `None` when every row was read.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

impl Fitted for Cells {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_persons, self.n_persons)
    }

    /// One row per empty cell: `cell` (its codes, joined by a comma), the
    /// persons and the weight of each arm.
    fn to_table(&self) -> Table<'static> {
        let cell = |c: &Cell| {
            c.codes
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",")
        };
        Table::builder()
            .col("cell", self.empty.iter().map(cell).collect::<Vec<String>>())
            .col(
                "n_treated",
                self.empty
                    .iter()
                    .map(|c| c.n_treated as f64)
                    .collect::<Vec<f64>>(),
            )
            .col(
                "n_controls",
                self.empty
                    .iter()
                    .map(|c| c.n_controls as f64)
                    .collect::<Vec<f64>>(),
            )
            .col(
                "weight_treated",
                self.empty
                    .iter()
                    .map(|c| c.weight_treated)
                    .collect::<Vec<f64>>(),
            )
            .col(
                "weight_controls",
                self.empty
                    .iter()
                    .map(|c| c.weight_controls)
                    .collect::<Vec<f64>>(),
            )
            .build()
            .expect("the columns of the cell table have one length and distinct names")
    }
}

impl core::fmt::Display for Cells {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "{} of {} covariate cells have persons in one arm only, {} persons",
            self.empty.len(),
            self.cell_count,
            self.n_persons
        )?;
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "{lines}")?;
        }
        Ok(())
    }
}
