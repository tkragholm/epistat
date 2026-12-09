//! The one error of the crate.
//!
//! Every matcher, the spec, the outputs, the balance, effect, sensitivity and
//! imputation functions and the sequential trials return [`Error`]. Invalid
//! input whose payload the shared type can carry is [`Error::Input`] with
//! [`InputError`], so a column of the wrong length is reported as in every
//! other epistat crate. Input errors that name a unit, a column or a variable
//! by the caller's label have variants of their own. The variants after them
//! are failures of a method on accepted input. [`Classify`] gives a binding the
//! concept, shared by every epistat crate, and the crate that raised it.

use crate::spec::MatchMode;
use crate::types::{CommonSupportFailureReason, InvalidCriteriaReason};
use epistat_core::{Classify, CoefficientError, Concept, FitError, InputError, Refusal};

/// The crate the errors of this crate come from.
pub(crate) const ORIGIN: &str = "epistat-matching";

/// Why a matching, an output or an estimate after matching could not be
/// formed.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum Error {
    /// The input cannot be used: an argument of the wrong length, a value
    /// that is not finite, an argument outside its range.
    #[error(transparent)]
    Input(#[from] InputError),
    /// `input.domain`: an option of a method is out of range or contradicts
    /// another, by the option's name.
    #[error("option `{option}`: {message}")]
    Option {
        /// The option, by the name the spec gives it.
        option: &'static str,
        /// What is wrong with it.
        message: String,
    },
    /// `input.domain`: the birth-date window is
    /// negative.
    #[error("the birth date window is negative; use a window of 0 days or more")]
    NegativeBirthDateWindow,
    /// `input.domain`: the match ratio is 0.
    #[error("the match ratio is 0; use a ratio of 1 or more")]
    ZeroMatchRatio,
    /// `input.domain`: the job's criteria are invalid, such as a
    /// fallback ratio above the primary ratio or nearest-neighbour options that
    /// contradict the distance.
    #[error(
        "the matcher refused the configuration ({0}); \
         check the options of the method against the distance"
    )]
    InvalidCriteria(InvalidCriteriaReason),
    /// `fit.undefined`: common support was asked for and could not be
    /// set.
    #[error("common support could not be set ({0})")]
    CommonSupport(CommonSupportFailureReason),
    /// `unsupported.option`: the spec's mode needs input of another shape than
    /// was given.
    #[error("{}", input_mode_message(*mode))]
    InputMode {
        /// The mode of the spec.
        mode: MatchMode,
    },
    /// `input.duplicate`: two units share a code where every unit needs
    /// its own.
    #[error("the code {id} occurs more than once; give every unit its own code")]
    DuplicateId {
        /// The code.
        id: u32,
    },
    /// `input.domain`: a case's event date is before its birth
    /// date.
    #[error("the event date of unit {id} is before its birth date")]
    EventBeforeBirth {
        /// The code of the case.
        id: u32,
    },
    /// `input.length`: a column has `found` rows where the ids have
    /// `expected`.
    #[error("column {column} has {found} rows, but there are {expected} ids")]
    ColumnLength {
        /// The column.
        column: String,
        /// Its number of rows.
        found: usize,
        /// The number of ids.
        expected: usize,
    },
    /// `input.duplicate`: two columns of the same kind have the same
    /// name.
    #[error("two columns of the same kind are called {column}")]
    DuplicateColumn {
        /// The name.
        column: String,
    },
    /// `input.domain`: a column has more distinct values than a
    /// cohort can code.
    #[error("column {column} has more than {} distinct values", u32::MAX - 1)]
    TooManyValues {
        /// The column.
        column: String,
    },
    /// `input.no_column`: a column is not in the record batch.
    #[error("column {column} is not in the record batch; it has {}", present.join(", "))]
    MissingColumn {
        /// The column asked for.
        column: String,
        /// The columns the batch has.
        present: Vec<String>,
    },
    /// `input.duplicate`: an id is on two rows of a view, named by
    /// its label and both rows.
    #[error("the id `{id}` is on rows {first} and {row}; give every unit its own id")]
    DuplicateIdRows {
        /// The id.
        id: String,
        /// Its first row.
        first: usize,
        /// The row that repeats it.
        row: usize,
    },
    /// `input.duplicate`: two distinct labels of a column print as the
    /// same text, which the engine would read as one.
    #[error("two distinct labels of {column} print as `{text}`; give them distinct text")]
    AmbiguousLabel {
        /// The column, or `ids`.
        column: String,
        /// The text both print as.
        text: String,
    },
    /// `input.not_finite`: a numeric column holds NaN or an infinity;
    /// a missing value is a null.
    #[error(
        "column {column} is not finite at row {row} (id `{id}`); give a missing value as a null"
    )]
    NonFiniteValue {
        /// The column.
        column: String,
        /// The row.
        row: usize,
        /// The id of the row.
        id: String,
    },
    /// `input.no_column`: an option names a column the view does not
    /// have.
    #[error("no column `{name}`; the data have {}", known.join(", "))]
    UnknownColumn {
        /// The name asked for.
        name: String,
        /// The columns the view has, in the order they were added.
        known: Vec<String>,
    },
    /// `input.domain`: the data given to
    /// [`Matched::balance`](crate::Matched::balance) are not the data the match
    /// was run on.
    #[error("these are not the data the match was run on: {reason}")]
    DataMismatch {
        /// What differs.
        reason: String,
    },
    /// `input.column_kind`: a column has another kind than the option
    /// that names it needs.
    #[error("column {name} is {found}, and a {expected} column is needed here")]
    WrongColumnKind {
        /// The column.
        name: String,
        /// The kind needed.
        expected: crate::ColumnKind,
        /// The kind it has.
        found: crate::ColumnKind,
    },
    /// `input.missing`: an exact key is null on a row, and a null is not a
    /// value of it.
    #[error(
        "the exact key {column} is null at row {row} (id `{id}`); give it a value, or let a null \
         be a level of its own with missing_as_level()"
    )]
    NullKey {
        /// The column.
        column: String,
        /// The first row with a null.
        row: usize,
        /// The id of the row.
        id: String,
    },
    /// `input.domain`: a person's index date is before their
    /// birth date.
    #[error("the index date of `{id}` at row {row} is before their birth date")]
    IndexBeforeBirth {
        /// The id.
        id: String,
        /// The row.
        row: usize,
    },
    /// `input.domain`: a residence spell belongs to a person
    /// who is not in the cohort.
    #[error("residence spell {row} is of `{person}`, who is not in the cohort")]
    UnknownSpellPerson {
        /// The person's label.
        person: String,
        /// The row of the spell.
        row: usize,
    },
    /// `input.unsorted`: a residence spell starts after it ends.
    #[error("residence spell {row} of `{person}` starts after it ends")]
    SpellOrder {
        /// The person's label.
        person: String,
        /// The row of the spell.
        row: usize,
    },
    /// `input.missing`: no case, or no control, has a value under a
    /// strata key a constraint requires, so every pair would be refused on it.
    #[error(
        "no {group} has a value under the strata key `{key}`; store the stratum under that key \
         or name the key the records have"
    )]
    MissingStratum {
        /// The strata key.
        key: String,
        /// `"case"` or `"control"`.
        group: &'static str,
    },
    /// `fit.numerical`: a match ended with cases that are neither in a
    /// matched set nor listed as unmatched. It is a defect of the matcher, not
    /// of the input.
    #[error(
        "the match accounts for {accounted} of its {cases} cases; this is a defect of \
         epistat-matching, please report it"
    )]
    Unaccounted {
        /// The cases of the cohort.
        cases: usize,
        /// The cases in a set or listed as unmatched.
        accounted: usize,
    },
    /// `input.domain`: a table of a match names a row that the
    /// labels given have no label for: they are not the id column of the data
    /// matched.
    #[error(
        "the table names row {row}, and {labels} labels were given; give the id column of the data matched"
    )]
    TooFewLabels {
        /// The row.
        row: u32,
        /// The labels given.
        labels: usize,
    },
    /// `input.domain`: writing a table failed.
    #[error("writing the table failed: {message}")]
    Write {
        /// The error of the writer, as text.
        message: String,
    },
    /// `input.column_kind`: a column has another type than the one asked for.
    #[error(
        "column {column} has type {found}, expected {expected}; cast it before building the records"
    )]
    WrongType {
        /// The column.
        column: String,
        /// Its type.
        found: String,
        /// The type needed.
        expected: &'static str,
    },
    /// `input.missing`: a column has a null where every record needs a
    /// value.
    #[error("column {column} has a null at row {row}; every record needs a value there")]
    NullValue {
        /// The column.
        column: String,
        /// The row.
        row: usize,
    },
    /// `input.domain`: a date column has a date out of the range
    /// of a calendar date.
    #[error("column {column} has a date at row {row} out of range")]
    DateOutOfRange {
        /// The column.
        column: String,
        /// The row.
        row: usize,
    },
    /// `input.domain`: a value of an argument is not finite, or a weight is
    /// negative.
    #[error("{what} in row {row} is not finite or is a negative weight")]
    Value {
        /// The argument.
        what: &'static str,
        /// The row.
        row: usize,
    },
    /// `input.domain`: a weight is negative or not finite.
    #[error("the weight {weight} of {id} is not a finite number of at least 0")]
    InvalidWeight {
        /// The unit's code.
        id: u32,
        /// The weight.
        weight: f64,
    },
    /// `input.domain`: a matched unit is not among the units given.
    #[error("the matched unit {id} is not in the unit data")]
    UnknownUnit {
        /// The unit's code.
        id: u32,
    },
    /// `input.domain`: a pair names a case that is not a case among
    /// the units given.
    #[error(
        "a pair has the case {id}, which is not a case among the units given; \
         pass the units the match was run on"
    )]
    UnknownCase {
        /// The case's code.
        id: u32,
    },
    /// `input.domain`: a pair names a control that is not a control
    /// among the units given.
    #[error(
        "a pair has the control {id}, which is not a control among the units given; \
         pass the units the match was run on"
    )]
    UnknownControl {
        /// The control's code.
        id: u32,
    },
    /// `input.domain`: an output needs every unit to keep one role,
    /// and a unit is a case in one pair and a control in another.
    #[error(
        "{output} needs each unit to be a case or a control throughout; \
         these units have a role in each pair"
    )]
    NoFixedRoles {
        /// The output.
        output: &'static str,
    },
    /// `input.domain`: the selection was not paired.
    #[error("the selection was not paired; give mahvars to pair the selected units")]
    NotPaired,
    /// `input.domain`: an exposure-density pair does not match
    /// the cohort.
    #[error("the pair of units {case_id} and {control_id} does not match the cohort")]
    InconsistentPair {
        /// The case's code.
        case_id: u32,
        /// The control's code.
        control_id: u32,
    },
    /// `input.unsorted`: the periods of a person do not
    /// increase.
    #[error(
        "the periods of unit {id} do not increase: period {period} does not follow the one before it"
    )]
    PeriodsNotIncreasing {
        /// The person's code.
        id: u32,
        /// The first period out of order.
        period: i64,
    },
    /// `input.not_constant`: a period has more than one date where
    /// every person needs the same.
    #[error(
        "period {period} has more than one date; every person needs the same date for a period"
    )]
    InconsistentDate {
        /// The period.
        period: i64,
    },
    /// `input.unsorted`: a person's dates do not increase with
    /// the period.
    #[error("the date of period {period} is not after the date of the period before it")]
    DatesNotIncreasing {
        /// The first period whose date is not after the one before.
        period: i64,
    },
    /// `input.length`: period strata do not have one value for every
    /// row of the panel.
    #[error(
        "the period strata have {found} values for the {expected} rows of the panel; \
         give one per row, in the order of the panel"
    )]
    StrataRows {
        /// The values needed.
        expected: usize,
        /// The values given.
        found: usize,
    },
    /// `input.domain`: a member of a matched trial is not enrolled
    /// in it.
    #[error(
        "unit {id} is a member of the trial of period {period} but is not enrolled in it; \
         give the panel and options the trials were matched with"
    )]
    UnknownMember {
        /// The member's code.
        id: u32,
        /// The period at which the trial starts.
        period: i64,
    },
    /// The matching of one trial failed.
    #[error("the trial that starts at period {period}: {source}")]
    Trial {
        /// The period at which the trial starts.
        period: i64,
        /// Why its matching failed.
        source: Box<Error>,
    },
    /// `input.empty`: no variable to match on exactly or to coarsen
    /// was given.
    #[error("no variable to match on was given")]
    NoVariables,
    /// `input.missing`: a unit has no value for a variable it is
    /// matched on.
    #[error("unit {id} has no value for the variable {variable}")]
    MissingValue {
        /// The unit's code.
        id: u32,
        /// The variable.
        variable: String,
    },
    /// `input.empty`: no stratum holds units of both groups.
    #[error("no stratum holds units of both groups")]
    NoSharedStratum,
    /// `input.domain`: the binning of a coarsened variable is invalid.
    #[error("the binning of {variable} is invalid: {message}")]
    Binning {
        /// The variable.
        variable: String,
        /// What is wrong with the binning.
        message: String,
    },
    /// `unsupported.combination`: the largest and smallest orders of coarsened exact
    /// matching need a score.
    #[error("the largest and smallest orders need a score; use data, random, closest or farthest")]
    CemOrder,
    /// `input.empty`: one of the two groups is empty, or too small for
    /// the distance.
    #[error(
        "one of the two groups is empty, or too small for the distance; both groups need units"
    )]
    EmptyGroup,
    /// `input.missing`: a covariate has missing values and the policy
    /// does not impute.
    #[error(
        "the covariate {covariate} has missing values; \
         remove them or choose the imputing missing-value policy"
    )]
    MissingValues {
        /// The covariate.
        covariate: String,
    },
    /// `input.not_finite`: a numeric covariate is not finite for a
    /// unit.
    #[error(
        "the covariate {covariate} is not finite for unit {id}; \
         give it a finite value or mark it missing"
    )]
    NonFiniteCovariate {
        /// The unit's code.
        id: u32,
        /// The covariate.
        covariate: String,
    },
    /// `input.column_kind`: a covariate is numeric for some units
    /// and text for others.
    #[error(
        "the covariate {covariate} is numeric for some units and text for others; \
         give it one type"
    )]
    MixedCovariateType {
        /// The covariate.
        covariate: String,
    },
    /// `input.missing`: a covariate has no observed value.
    #[error("the covariate {covariate} has no observed value")]
    NoObservedValues {
        /// The covariate.
        covariate: String,
    },
    /// `input.empty`: there is no covariate that varies to match on.
    #[error("there is no covariate that varies to match on")]
    NoCovariates,
    /// `fit.singular`: a covariate has no variation.
    #[error("covariate {0} has no variation")]
    ConstantCovariate(usize),
    /// `fit.singular`: a column does not vary within
    /// either group, so it cannot be scaled by its within-group standard
    /// deviation.
    #[error(
        "the column {column} does not vary within either group, \
         so it cannot be scaled by its within-group standard deviation; \
         drop it or do not scale"
    )]
    ZeroWithinGroupVariance {
        /// The column.
        column: String,
    },
    /// `input.domain`: the elastic net settings are out of
    /// range.
    #[error(
        "the elastic net settings are out of range; \
         alpha must lie in [0, 1] and lambda must not be negative"
    )]
    InvalidElasticNet,
    /// `input.domain`: the model's iteration settings are out
    /// of range.
    #[error(
        "the model settings are out of range; \
         the iteration limit must be at least 1 and the tolerance positive"
    )]
    InvalidModelControl,
    /// `input.domain`: the cross-validation settings are
    /// out of range, or a training set lacks one of the two groups.
    #[error(
        "the cross-validation settings are out of range, \
         or a training set lacks one of the two groups; use at least 3 folds"
    )]
    InvalidCrossValidation,
    /// `input.domain`: a unit's sampling weight is missing,
    /// negative or not finite.
    #[error(
        "the sampling weight of unit {id} is missing, negative or not finite; \
         every unit needs a finite weight of 0 or more"
    )]
    InvalidSamplingWeight {
        /// The unit's code.
        id: u32,
    },
    /// `unsupported.combination`: refitting the propensity score
    /// needs a common-support rule.
    #[error(
        "refitting the propensity score needs a common-support rule; \
         choose which group to discard outside the overlap"
    )]
    ReestimateWithoutDiscard,
    /// `fit.undefined`: the propensity scores of the two groups do
    /// not overlap.
    #[error(
        "the propensity scores of the two groups do not overlap, \
         so no common-support rule can be applied"
    )]
    NoCommonSupport,
    /// `unsupported.option`: the covariate balancing propensity
    /// score needs an intercept column.
    #[error(
        "the covariate balancing propensity score needs an intercept column; \
         include the intercept in the encoding"
    )]
    CbpsNeedsIntercept,
    /// `fit.singular`: the covariates are not of full rank, or there
    /// are no more units than columns.
    #[error(
        "the covariates are not of full rank, or there are no more units than columns; \
         drop collinear covariates"
    )]
    NotFullRank,
    /// `input.domain`: the covariate balancing settings are out of
    /// range.
    #[error(
        "the covariate balancing settings are out of range: \
         the iteration limit must be at least 1, the tolerance positive, \
         and both groups need weight"
    )]
    InvalidCbps,
    /// `fit.singular`: the covariance matrix of the covariates
    /// is not valid.
    #[error(
        "the covariance matrix of the covariates is not valid; \
         check for constant or perfectly collinear covariates"
    )]
    InvalidCovariance,
    /// `fit.numerical`: the distance could not be built from the
    /// covariates.
    #[error("the distance could not be built from the covariates")]
    DistanceBuild,
    /// `input.empty`: a Mahalanobis distance has no covariates.
    #[error("the distance has no covariates; give at least one")]
    ZeroDimension,
    /// `input.length`: the inverse covariance matrix is
    /// not square in the number of covariates.
    #[error("the inverse covariance matrix is not square in the number of covariates")]
    InverseCovarianceLength,
    /// `input.length`: the vector values are not a whole number of
    /// vectors.
    #[error("the vector values are not a whole number of vectors of the given length")]
    VectorLength,
    /// `fit.singular`: the inverse covariance matrix is
    /// not positive semi-definite.
    #[error("the inverse covariance matrix is not positive semi-definite, so it gives no distance")]
    NotPositiveSemiDefinite,
    /// `fit.numerical`: a distance matrix has no number for a
    /// pair.
    #[error(
        "the distance matrix has no number at row {case}, column {control}; \
         use an infinite value to forbid a pair"
    )]
    DistanceNotANumber {
        /// The row of the case.
        case: usize,
        /// The column of the control.
        control: usize,
    },
    /// `input.domain`: a distance matrix has a negative distance.
    #[error("the distance matrix has a negative distance at row {case}, column {control}")]
    NegativeDistance {
        /// The row of the case.
        case: usize,
        /// The column of the control.
        control: usize,
    },
    /// `input.length`: coordinates do not make whole units.
    #[error("the coordinates do not make whole units")]
    Coordinates,
    /// `input.not_finite`: a unit has a coordinate that is not
    /// finite.
    #[error("unit {unit} has a coordinate that is not finite")]
    NonFiniteCoordinate {
        /// The position of the unit.
        unit: usize,
    },
    /// `input.missing`: a unit has no coordinates of the right
    /// length.
    #[error("unit {id} has no coordinates of the right length")]
    MissingCoordinates {
        /// The unit's code.
        id: u32,
    },
    /// `input.domain`: a subclass minimum is below one.
    #[error(
        "a subclass must hold at least one case and one control; \
         use minimums of 1 or more"
    )]
    SubclassMinimum,
    /// `input.domain`: the size constraint is smaller than the
    /// minimums together.
    #[error("the size constraint is smaller than the minimum cases and controls together")]
    SizeBelowMinimums,
    /// `input.domain`: a caliper is not positive and finite.
    #[error("the caliper must be positive and finite")]
    InvalidCaliper,
    /// `input.empty`: too few units to make one subclass, in a
    /// stratum or overall.
    #[error("{}", too_few_units_message(stratum.as_deref()))]
    TooFewUnits {
        /// The stratum, `None` without strata.
        stratum: Option<String>,
    },
    /// `input.empty`: no unit fits a subclass within the caliper.
    #[error("no unit fits a subclass within the caliper")]
    NoSubclass,
    /// `input.domain`: there are more units than can be indexed.
    #[error("there are more units than can be indexed")]
    TooManyUnits,
    /// `input.empty`: the number of subclasses is 0.
    #[error("the number of subclasses must be at least 1")]
    NoSubclasses,
    /// `input.domain`: the largest ratio of reconstructed matching
    /// is 0.
    #[error("max_ratio must be at least 1")]
    ZeroMaxRatio,
    /// `input.domain`: the caliper of reconstructed matching
    /// is negative.
    #[error("match_caliper_days is {0}, which is negative")]
    NegativeCaliperDays(i64),
    /// `input.domain`: the average ratio of variable-ratio
    /// matching is not above 1.
    #[error("the average ratio must be a number above 1")]
    AverageNotAboveOne,
    /// `input.domain`: the minimum number of controls is below 1.
    #[error("the minimum number of controls must be at least 1")]
    MinimumBelowOne,
    /// `input.domain`: the minimum number of controls is
    /// not below the average ratio.
    #[error("the minimum number of controls must be below the average ratio")]
    MinimumNotBelowAverage,
    /// `input.domain`: the maximum number of controls is
    /// not above the average ratio.
    #[error("the maximum number of controls must be above the average ratio")]
    MaximumNotAboveAverage,
    /// `input.length`: malformed input, as text.
    #[error("malformed input: {0}")]
    Shape(String),
    /// `input.not_finite`: a value is not finite, as text.
    #[error("{0} is not finite")]
    NotFinite(String),
    /// `input.domain`: an argument is invalid, as text.
    #[error("{0}")]
    Invalid(String),
    /// `input.domain`: a tolerance is negative.
    #[error("a tolerance is negative")]
    NegativeTolerance,
    /// `input.domain`: the ratio of cardinality matching is invalid.
    #[error("invalid ratio: {0}")]
    InvalidRatio(String),
    /// `input.domain`: a distance tolerance is not finite and
    /// non-negative.
    #[error("the distance tolerance must be finite and non-negative")]
    InvalidTolerance,
    /// `input.empty`: the units are all treated or all untreated.
    #[error("the units are all treated or all untreated")]
    OneGroup,
    /// `input.domain`: more matches were asked for than a group
    /// has.
    #[error("{asked} matches asked for from a group of {available}")]
    TooManyMatches {
        /// The matches asked for.
        asked: usize,
        /// The units of the group.
        available: usize,
    },
    /// `input.domain`: more neighbours were asked for the
    /// variance than a group has.
    #[error("{asked} neighbours asked for the variance in a group of {group}")]
    TooManyVarianceMatches {
        /// The neighbours asked for.
        asked: usize,
        /// The units of the group.
        group: usize,
    },
    /// `input.domain`: the number of matches is 0.
    #[error("the number of matches is zero")]
    ZeroMatches,
    /// `input.missing`: matched sets after matching with replacement
    /// need the long form.
    #[error(
        "row {row} has no pair; after matching with replacement build the sample from \
         the long form of the matches"
    )]
    MissingPair {
        /// The row.
        row: usize,
    },
    /// `input.empty`: the target has no weighted treated rows or no
    /// weighted control rows.
    #[error("the target has no weighted treated rows or no weighted control rows")]
    EmptyTarget,
    /// `input.domain`: an outcome is outside [0, 1] for a logistic model.
    #[error("the outcome in row {row} is outside [0, 1] for a logistic model")]
    Outcome {
        /// The row.
        row: usize,
    },
    /// `input.empty`: the model has more coefficients than rows.
    #[error("the model has more coefficients than rows")]
    TooFewRows,
    /// `input.domain`: the bootstrap needs at least two replicates and
    /// two pairs.
    #[error("the bootstrap needs at least two replicates and at least two pairs")]
    Bootstrap,
    /// `input.empty`: fewer than two imputed data sets were given.
    #[error("{found} imputed data sets were given; pooling needs at least 2")]
    TooFewSets {
        /// The number given.
        found: usize,
    },
    /// `input.domain`: a unit of an imputed data set is not in the
    /// first.
    #[error(
        "unit {id} of data set {set} is not in the first data set; \
         the across approach needs the same units in every set"
    )]
    UnitsDiffer {
        /// The data set.
        set: usize,
        /// The unit's code.
        id: u32,
    },
    /// `input.domain`: the group labels do not lie in `0..groups` with at
    /// least two groups, or the focal group is not one of them.
    #[error(
        "the group labels must lie in 0..{groups} with at least two groups, \
         and the focal group must be one of them"
    )]
    Groups {
        /// The number of groups.
        groups: usize,
    },
    /// `input.domain`: the number of clusters is 0.
    #[error("the number of clusters must be at least 1")]
    Clusters,
    /// `fit.undefined`: no unit of a group lies inside the common
    /// support.
    #[error("no unit of group {group} lies inside the common support")]
    EmptySupport {
        /// The group.
        group: usize,
    },
    /// `input.domain`: a matched set does not have one treated
    /// unit.
    #[error("set {set} has {treated} treated units, not one")]
    NotOneTreated {
        /// The set.
        set: usize,
        /// Its treated units.
        treated: usize,
    },
    /// `input.domain`: a matched set has no control.
    #[error("set {set} has no control")]
    NoControl {
        /// The set.
        set: usize,
    },
    /// `input.domain`: a matched set has more than one control where
    /// pairs are needed.
    #[error("set {set} has {controls} controls, not one")]
    NotAPair {
        /// The set.
        set: usize,
        /// Its controls.
        controls: usize,
    },
    /// `input.domain`: a unit has more than one row in the matched
    /// sets.
    #[error("unit {id} has more than one row in the matched sets, so the sets are not independent")]
    ReusedUnit {
        /// The unit.
        id: String,
    },
    /// `input.empty`: there are no matched sets.
    #[error("there are no matched sets")]
    NoSets,
    /// `input.domain`: an outcome is not 0 or 1.
    #[error("the outcome {0} is not 0 or 1")]
    NotBinary(f64),
    /// `unsupported.option`: the method does not estimate the
    /// estimand asked for.
    #[error("{method} does not estimate the {estimand}")]
    UnsupportedEstimand {
        /// The estimand asked for.
        estimand: epistat_core::Estimand,
        /// The method.
        method: &'static str,
    },
    /// `unsupported.combination`: sampling weights need profile
    /// matching.
    #[error(
        "sampling weights need profile matching (ratio unset or the ATE): \
         cardinality matching has no fixed target population"
    )]
    SamplingWeightsNeedProfile,
    /// `unsupported.combination`: pairing needs the ATT or the ATE
    /// and a whole-number ratio.
    #[error("pairing needs the ATT or the ATE and a whole-number ratio")]
    PairingNeedsWholeRatio,
    /// `unsupported.combination`: reestimating the score is not available
    /// with the across approach.
    #[error(
        "reestimate is not available with the across approach; \
         the score is fitted in each set before it is averaged"
    )]
    ReestimateAcross,
    /// `fit.undefined`: no case and control form an admissible pair.
    #[error("no case and control form an admissible pair")]
    NoMatches,
    /// `fit.infeasible`: no matching satisfies the limits in a stratum.
    #[error("no matching satisfies the limits in stratum {stratum}: {message}")]
    Infeasible {
        /// The stratum.
        stratum: usize,
        /// Why.
        message: String,
    },
    /// `input.domain`: a stratum is too large to solve.
    #[error("stratum {stratum} is too large to solve")]
    TooLarge {
        /// The stratum.
        stratum: usize,
    },
    /// `fit.infeasible`: no subset satisfies the balance
    /// constraints in a stratum.
    #[error(
        "no subset satisfies the balance constraints in stratum {stratum}; relax the tolerances"
    )]
    InfeasibleBalance {
        /// The stratum, by its key.
        stratum: u64,
    },
    /// `fit.limit_reached`: the solver found no subset within its
    /// limits.
    #[error("the solver found no subset in stratum {stratum} within its limits")]
    NoSolutionInTime {
        /// The stratum, by its key.
        stratum: u64,
    },
    /// `fit.numerical`: the solver failed.
    #[error("the solver failed: {0}")]
    Solver(String),
    /// `fit.singular`: a group has no variance to standardise
    /// by.
    #[error("a group has no variance to standardise by")]
    ZeroVarianceGroup,
    /// `fit.singular`: a covariance of the covariates is
    /// singular.
    #[error("the covariance of the covariates is singular")]
    SingularCovariance,
    /// `fit.singular`: the regression for the bias adjustment
    /// is singular.
    #[error("the regression for the bias adjustment is singular")]
    SingularRegression,
    /// `fit.singular`: a linear system in a fit could not be solved.
    #[error(
        "a linear system in the fit could not be solved; check the covariates for perfect collinearity"
    )]
    LinearSystem,
    /// `fit.separation`: a generalised propensity score is 0 or 1 to
    /// machine precision.
    #[error(
        "a generalised propensity score is 0 or 1 to machine precision; \
         the groups are separated by the covariates"
    )]
    Separated,
    /// `fit.singular`: a coefficient of an outcome model is aliased with
    /// the others.
    #[error("a coefficient of the model is aliased with the others")]
    Aliased,
    /// `fit.not_converged`: an outcome model did not converge.
    #[error("the model did not converge")]
    NotConverged,
    /// `fit.numerical`: a bootstrap replicate could not be fitted.
    #[error("replicate {index} could not be fitted: {reason}")]
    Replicate {
        /// The replicate.
        index: usize,
        /// Why.
        reason: String,
    },
    /// A model of the scores or the outcome could not be fitted.
    #[error(transparent)]
    Glm(#[from] epistat_glm::Error),
    /// An optimiser failed.
    #[error(transparent)]
    Optim(#[from] epistat_optim::Error),
    /// The covariate balancing propensity score could not be fitted.
    #[error(transparent)]
    Causal(#[from] epistat_causal::Error),
    /// A variance, a pooled estimate or a cluster sum could not be formed.
    #[error(transparent)]
    Inference(#[from] epistat_inference::Error),
    /// A statistic of the shared statistics crate could not be formed.
    #[error(transparent)]
    Stats(#[from] epistat_stats::Error),
    /// A sensitivity bound could not be formed.
    #[error(transparent)]
    Epi(#[from] epistat_epi::Error),
    /// A result the method flags and the caller did not accept: a search
    /// stopped at its limit, a propensity model that did not converge or
    /// whose groups the covariates separate. The code is the concern's.
    #[error(transparent)]
    Refused(Refusal),
    /// A coefficient asked for by name that the fit does not have.
    #[error(transparent)]
    Coefficient(CoefficientError),
}

fn input_mode_message(mode: MatchMode) -> &'static str {
    match mode {
        MatchMode::Standard => {
            "the spec is for standard matching and needs cases and controls; \
             pass them, or set the mode to risk_set"
        }
        MatchMode::RiskSet | MatchMode::ExposureDensity => {
            "the spec is for risk-set matching and needs one cohort; \
             pass it, or set the mode to standard"
        }
        MatchMode::SequentialTrials => {
            "the spec is for sequential trials and needs a panel of people \
             with their periods; pass it, or set the mode to standard"
        }
    }
}

fn too_few_units_message(stratum: Option<&str>) -> String {
    match stratum {
        None => "too few units to make one subclass with the constraints given".to_string(),
        Some(stratum) => format!(
            "the stratum {stratum} has too few units to make one subclass \
             with the constraints given"
        ),
    }
}

impl Error {
    /// An [`Error::Option`] for `option`.
    pub(crate) fn option(option: &'static str, message: impl Into<String>) -> Self {
        Self::Option {
            option,
            message: message.into(),
        }
    }

    /// An [`InputError::Length`].
    pub(crate) const fn length(what: &'static str, expected: usize, found: usize) -> Self {
        Self::Input(InputError::Length {
            what,
            expected,
            found,
        })
    }

    /// An [`InputError::NotFinite`].
    pub(crate) const fn not_finite(what: &'static str, row: usize) -> Self {
        Self::Input(InputError::NotFinite {
            what,
            row,
            column: None,
        })
    }

    /// An [`InputError::Empty`].
    pub(crate) const fn empty(what: &'static str) -> Self {
        Self::Input(InputError::Empty { what })
    }
}

impl Classify for Error {
    fn code(&self) -> Concept {
        match self {
            Self::Input(error) => error.code(),
            Self::Glm(error) => error.code(),
            Self::Optim(error) => error.code(),
            Self::Causal(error) => error.code(),
            Self::Inference(error) => error.code(),
            Self::Stats(error) => error.code(),
            Self::Epi(error) => error.code(),
            Self::Trial { source, .. } => source.code(),
            Self::Refused(refusal) => refusal.code(),
            Self::Coefficient(error) => error.code(),
            Self::Option { .. }
            | Self::NegativeBirthDateWindow
            | Self::ZeroMatchRatio
            | Self::InvalidCriteria(_)
            | Self::EventBeforeBirth { .. }
            | Self::TooManyValues { .. }
            | Self::DataMismatch { .. }
            | Self::IndexBeforeBirth { .. }
            | Self::UnknownSpellPerson { .. }
            | Self::TooFewLabels { .. }
            | Self::Write { .. }
            | Self::DateOutOfRange { .. }
            | Self::Value { .. }
            | Self::InvalidWeight { .. }
            | Self::UnknownUnit { .. }
            | Self::UnknownCase { .. }
            | Self::UnknownControl { .. }
            | Self::NoFixedRoles { .. }
            | Self::NotPaired
            | Self::InconsistentPair { .. }
            | Self::UnknownMember { .. }
            | Self::Binning { .. }
            | Self::InvalidElasticNet
            | Self::InvalidModelControl
            | Self::InvalidCrossValidation
            | Self::InvalidSamplingWeight { .. }
            | Self::InvalidCbps
            | Self::NegativeDistance { .. }
            | Self::SubclassMinimum
            | Self::SizeBelowMinimums
            | Self::InvalidCaliper
            | Self::TooManyUnits
            | Self::ZeroMaxRatio
            | Self::NegativeCaliperDays(_)
            | Self::AverageNotAboveOne
            | Self::MinimumBelowOne
            | Self::MinimumNotBelowAverage
            | Self::MaximumNotAboveAverage
            | Self::Invalid(_)
            | Self::NegativeTolerance
            | Self::InvalidRatio(_)
            | Self::InvalidTolerance
            | Self::TooManyMatches { .. }
            | Self::TooManyVarianceMatches { .. }
            | Self::ZeroMatches
            | Self::Outcome { .. }
            | Self::Bootstrap
            | Self::UnitsDiffer { .. }
            | Self::Groups { .. }
            | Self::Clusters
            | Self::NotOneTreated { .. }
            | Self::NoControl { .. }
            | Self::NotAPair { .. }
            | Self::ReusedUnit { .. }
            | Self::NotBinary(_)
            | Self::TooLarge { .. } => Concept::Domain,
            Self::CommonSupport(_)
            | Self::NoCommonSupport
            | Self::EmptySupport { .. }
            | Self::NoMatches => Concept::Undefined,
            Self::InputMode { .. }
            | Self::CbpsNeedsIntercept
            | Self::UnsupportedEstimand { .. } => Concept::UnsupportedOption,
            Self::DuplicateId { .. }
            | Self::DuplicateColumn { .. }
            | Self::DuplicateIdRows { .. }
            | Self::AmbiguousLabel { .. } => Concept::Duplicate,
            Self::ColumnLength { .. }
            | Self::StrataRows { .. }
            | Self::InverseCovarianceLength
            | Self::VectorLength
            | Self::Coordinates
            | Self::Shape(_) => Concept::Length,
            Self::MissingColumn { .. }
            | Self::UnknownColumn { .. } => Concept::NoColumn,
            Self::NonFiniteValue { .. }
            | Self::NonFiniteCovariate { .. }
            | Self::NonFiniteCoordinate { .. }
            | Self::NotFinite(_) => Concept::NotFinite,
            Self::WrongColumnKind { .. }
            | Self::WrongType { .. }
            | Self::MixedCovariateType { .. } => Concept::ColumnKind,
            Self::NullKey { .. }
            | Self::MissingStratum { .. }
            | Self::NullValue { .. }
            | Self::MissingValue { .. }
            | Self::MissingValues { .. }
            | Self::NoObservedValues { .. }
            | Self::MissingCoordinates { .. }
            | Self::MissingPair { .. } => Concept::Missing,
            Self::SpellOrder { .. }
            | Self::PeriodsNotIncreasing { .. }
            | Self::DatesNotIncreasing { .. } => Concept::Unsorted,
            Self::Unaccounted { .. }
            | Self::DistanceBuild
            | Self::DistanceNotANumber { .. }
            | Self::Solver(_)
            | Self::Replicate { .. } => Concept::Numerical,
            Self::InconsistentDate { .. } => Concept::NotConstant,
            Self::NoVariables
            | Self::NoSharedStratum
            | Self::EmptyGroup
            | Self::NoCovariates
            | Self::ZeroDimension
            | Self::TooFewUnits { .. }
            | Self::NoSubclass
            | Self::NoSubclasses
            | Self::OneGroup
            | Self::EmptyTarget
            | Self::TooFewRows
            | Self::TooFewSets { .. }
            | Self::NoSets => Concept::Empty,
            Self::CemOrder
            | Self::ReestimateWithoutDiscard
            | Self::SamplingWeightsNeedProfile
            | Self::PairingNeedsWholeRatio
            | Self::ReestimateAcross => Concept::UnsupportedCombination,
            Self::ConstantCovariate(_)
            | Self::ZeroWithinGroupVariance { .. }
            | Self::NotFullRank
            | Self::InvalidCovariance
            | Self::NotPositiveSemiDefinite
            | Self::ZeroVarianceGroup
            | Self::SingularCovariance
            | Self::SingularRegression
            | Self::LinearSystem
            | Self::Aliased => Concept::Singular,
            Self::Infeasible { .. }
            | Self::InfeasibleBalance { .. } => Concept::Infeasible,
            Self::NoSolutionInTime { .. } => Concept::LimitReached,
            Self::Separated => Concept::Separation,
            Self::NotConverged => Concept::NotConverged,
        }
    }

    fn origin(&self) -> &'static str {
        match self {
            Self::Input(error) => error.origin(),
            Self::Glm(error) => error.origin(),
            Self::Optim(error) => error.origin(),
            Self::Causal(error) => error.origin(),
            Self::Inference(error) => error.origin(),
            Self::Stats(error) => error.origin(),
            Self::Epi(error) => error.origin(),
            Self::Trial { source, .. } => source.origin(),
            Self::Refused(refusal) => refusal.origin(),
            Self::Coefficient(error) => error.origin(),
            _ => ORIGIN,
        }
    }
}

impl From<Refusal> for Error {
    fn from(refusal: Refusal) -> Self {
        Self::Refused(refusal)
    }
}

impl<F> From<FitError<F, Self>> for Error {
    fn from(error: FitError<F, Self>) -> Self {
        error.into_error()
    }
}

impl From<CoefficientError> for Error {
    fn from(error: CoefficientError) -> Self {
        Self::Coefficient(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One value of every variant whose code is the crate's own. The match
    /// below has no wildcard, so a new variant does not compile until it is
    /// listed here.
    fn every_own_variant() -> Vec<Error> {
        let errors = vec![
            Error::Option {
                option: "x",
                message: String::new(),
            },
            Error::NegativeBirthDateWindow,
            Error::ZeroMatchRatio,
            Error::InvalidCriteria(InvalidCriteriaReason::StudyOptions),
            Error::CommonSupport(CommonSupportFailureReason::NoOverlap),
            Error::InputMode {
                mode: MatchMode::Standard,
            },
            Error::DuplicateId { id: 0 },
            Error::EventBeforeBirth { id: 0 },
            Error::ColumnLength {
                column: String::new(),
                found: 0,
                expected: 0,
            },
            Error::DuplicateColumn {
                column: String::new(),
            },
            Error::TooManyValues {
                column: String::new(),
            },
            Error::MissingColumn {
                column: String::new(),
                present: Vec::new(),
            },
            Error::DuplicateIdRows {
                id: String::new(),
                first: 0,
                row: 1,
            },
            Error::AmbiguousLabel {
                column: String::new(),
                text: String::new(),
            },
            Error::NonFiniteValue {
                column: String::new(),
                row: 0,
                id: String::new(),
            },
            Error::UnknownColumn {
                name: String::new(),
                known: Vec::new(),
            },
            Error::DataMismatch {
                reason: String::new(),
            },
            Error::WrongColumnKind {
                name: String::new(),
                expected: crate::ColumnKind::Categorical,
                found: crate::ColumnKind::Numeric,
            },
            Error::NullKey {
                column: String::new(),
                row: 0,
                id: String::new(),
            },
            Error::IndexBeforeBirth {
                id: String::new(),
                row: 0,
            },
            Error::UnknownSpellPerson {
                person: String::new(),
                row: 0,
            },
            Error::SpellOrder {
                person: String::new(),
                row: 0,
            },
            Error::MissingStratum {
                key: "x".to_string(),
                group: "case",
            },
            Error::Unaccounted {
                cases: 2,
                accounted: 1,
            },
            Error::TooFewLabels { row: 3, labels: 2 },
            Error::Write {
                message: String::new(),
            },
            Error::WrongType {
                column: String::new(),
                found: String::new(),
                expected: "x",
            },
            Error::NullValue {
                column: String::new(),
                row: 0,
            },
            Error::DateOutOfRange {
                column: String::new(),
                row: 0,
            },
            Error::Value { what: "x", row: 0 },
            Error::InvalidWeight { id: 0, weight: 0.0 },
            Error::UnknownUnit { id: 0 },
            Error::UnknownCase { id: 0 },
            Error::UnknownControl { id: 0 },
            Error::NoFixedRoles { output: "x" },
            Error::NotPaired,
            Error::InconsistentPair {
                case_id: 0,
                control_id: 0,
            },
            Error::PeriodsNotIncreasing { id: 0, period: 0 },
            Error::InconsistentDate { period: 0 },
            Error::DatesNotIncreasing { period: 0 },
            Error::StrataRows {
                expected: 0,
                found: 0,
            },
            Error::UnknownMember { id: 0, period: 0 },
            Error::NoVariables,
            Error::MissingValue {
                id: 0,
                variable: String::new(),
            },
            Error::NoSharedStratum,
            Error::Binning {
                variable: String::new(),
                message: String::new(),
            },
            Error::CemOrder,
            Error::EmptyGroup,
            Error::MissingValues {
                covariate: String::new(),
            },
            Error::NonFiniteCovariate {
                id: 0,
                covariate: String::new(),
            },
            Error::MixedCovariateType {
                covariate: String::new(),
            },
            Error::NoObservedValues {
                covariate: String::new(),
            },
            Error::NoCovariates,
            Error::ConstantCovariate(0),
            Error::ZeroWithinGroupVariance {
                column: String::new(),
            },
            Error::InvalidElasticNet,
            Error::InvalidModelControl,
            Error::InvalidCrossValidation,
            Error::InvalidSamplingWeight { id: 0 },
            Error::ReestimateWithoutDiscard,
            Error::NoCommonSupport,
            Error::CbpsNeedsIntercept,
            Error::NotFullRank,
            Error::InvalidCbps,
            Error::InvalidCovariance,
            Error::DistanceBuild,
            Error::ZeroDimension,
            Error::InverseCovarianceLength,
            Error::VectorLength,
            Error::NotPositiveSemiDefinite,
            Error::DistanceNotANumber {
                case: 0,
                control: 0,
            },
            Error::NegativeDistance {
                case: 0,
                control: 0,
            },
            Error::Coordinates,
            Error::NonFiniteCoordinate { unit: 0 },
            Error::MissingCoordinates { id: 0 },
            Error::SubclassMinimum,
            Error::SizeBelowMinimums,
            Error::InvalidCaliper,
            Error::TooFewUnits { stratum: None },
            Error::NoSubclass,
            Error::TooManyUnits,
            Error::NoSubclasses,
            Error::ZeroMaxRatio,
            Error::NegativeCaliperDays(0),
            Error::AverageNotAboveOne,
            Error::MinimumBelowOne,
            Error::MinimumNotBelowAverage,
            Error::MaximumNotAboveAverage,
            Error::Shape(String::new()),
            Error::NotFinite(String::new()),
            Error::Invalid(String::new()),
            Error::NegativeTolerance,
            Error::InvalidRatio(String::new()),
            Error::InvalidTolerance,
            Error::OneGroup,
            Error::TooManyMatches {
                asked: 0,
                available: 0,
            },
            Error::TooManyVarianceMatches { asked: 0, group: 0 },
            Error::ZeroMatches,
            Error::MissingPair { row: 0 },
            Error::EmptyTarget,
            Error::Outcome { row: 0 },
            Error::TooFewRows,
            Error::Bootstrap,
            Error::TooFewSets { found: 0 },
            Error::UnitsDiffer { set: 0, id: 0 },
            Error::Groups { groups: 0 },
            Error::Clusters,
            Error::EmptySupport { group: 0 },
            Error::NotOneTreated { set: 0, treated: 0 },
            Error::NoControl { set: 0 },
            Error::NotAPair {
                set: 0,
                controls: 0,
            },
            Error::ReusedUnit { id: String::new() },
            Error::NoSets,
            Error::NotBinary(0.0),
            Error::UnsupportedEstimand {
                estimand: epistat_core::Estimand::Ato,
                method: "x",
            },
            Error::SamplingWeightsNeedProfile,
            Error::PairingNeedsWholeRatio,
            Error::ReestimateAcross,
            Error::NoMatches,
            Error::Infeasible {
                stratum: 0,
                message: String::new(),
            },
            Error::TooLarge { stratum: 0 },
            Error::InfeasibleBalance { stratum: 0 },
            Error::NoSolutionInTime { stratum: 0 },
            Error::Solver(String::new()),
            Error::ZeroVarianceGroup,
            Error::SingularCovariance,
            Error::SingularRegression,
            Error::LinearSystem,
            Error::Separated,
            Error::Aliased,
            Error::NotConverged,
            Error::Replicate {
                index: 0,
                reason: String::new(),
            },
        ];
        for error in &errors {
            match error {
                Error::Input(_)
                | Error::Option { .. }
                | Error::NegativeBirthDateWindow
                | Error::ZeroMatchRatio
                | Error::InvalidCriteria(_)
                | Error::CommonSupport(_)
                | Error::InputMode { .. }
                | Error::DuplicateId { .. }
                | Error::EventBeforeBirth { .. }
                | Error::ColumnLength { .. }
                | Error::DuplicateColumn { .. }
                | Error::TooManyValues { .. }
                | Error::MissingColumn { .. }
                | Error::DuplicateIdRows { .. }
                | Error::AmbiguousLabel { .. }
                | Error::NonFiniteValue { .. }
                | Error::UnknownColumn { .. }
                | Error::DataMismatch { .. }
                | Error::WrongColumnKind { .. }
                | Error::NullKey { .. }
                | Error::IndexBeforeBirth { .. }
                | Error::UnknownSpellPerson { .. }
                | Error::SpellOrder { .. }
                | Error::MissingStratum { .. }
                | Error::Unaccounted { .. }
                | Error::TooFewLabels { .. }
                | Error::Write { .. }
                | Error::WrongType { .. }
                | Error::NullValue { .. }
                | Error::DateOutOfRange { .. }
                | Error::Value { .. }
                | Error::InvalidWeight { .. }
                | Error::UnknownUnit { .. }
                | Error::UnknownCase { .. }
                | Error::UnknownControl { .. }
                | Error::NoFixedRoles { .. }
                | Error::NotPaired
                | Error::InconsistentPair { .. }
                | Error::PeriodsNotIncreasing { .. }
                | Error::InconsistentDate { .. }
                | Error::DatesNotIncreasing { .. }
                | Error::StrataRows { .. }
                | Error::UnknownMember { .. }
                | Error::Trial { .. }
                | Error::NoVariables
                | Error::MissingValue { .. }
                | Error::NoSharedStratum
                | Error::Binning { .. }
                | Error::CemOrder
                | Error::EmptyGroup
                | Error::MissingValues { .. }
                | Error::NonFiniteCovariate { .. }
                | Error::MixedCovariateType { .. }
                | Error::NoObservedValues { .. }
                | Error::NoCovariates
                | Error::ConstantCovariate(_)
                | Error::ZeroWithinGroupVariance { .. }
                | Error::InvalidElasticNet
                | Error::InvalidModelControl
                | Error::InvalidCrossValidation
                | Error::InvalidSamplingWeight { .. }
                | Error::ReestimateWithoutDiscard
                | Error::NoCommonSupport
                | Error::CbpsNeedsIntercept
                | Error::NotFullRank
                | Error::InvalidCbps
                | Error::InvalidCovariance
                | Error::DistanceBuild
                | Error::ZeroDimension
                | Error::InverseCovarianceLength
                | Error::VectorLength
                | Error::NotPositiveSemiDefinite
                | Error::DistanceNotANumber { .. }
                | Error::NegativeDistance { .. }
                | Error::Coordinates
                | Error::NonFiniteCoordinate { .. }
                | Error::MissingCoordinates { .. }
                | Error::SubclassMinimum
                | Error::SizeBelowMinimums
                | Error::InvalidCaliper
                | Error::TooFewUnits { .. }
                | Error::NoSubclass
                | Error::TooManyUnits
                | Error::NoSubclasses
                | Error::ZeroMaxRatio
                | Error::NegativeCaliperDays(_)
                | Error::AverageNotAboveOne
                | Error::MinimumBelowOne
                | Error::MinimumNotBelowAverage
                | Error::MaximumNotAboveAverage
                | Error::Shape(_)
                | Error::NotFinite(_)
                | Error::Invalid(_)
                | Error::NegativeTolerance
                | Error::InvalidRatio(_)
                | Error::InvalidTolerance
                | Error::OneGroup
                | Error::TooManyMatches { .. }
                | Error::TooManyVarianceMatches { .. }
                | Error::ZeroMatches
                | Error::MissingPair { .. }
                | Error::EmptyTarget
                | Error::Outcome { .. }
                | Error::TooFewRows
                | Error::Bootstrap
                | Error::TooFewSets { .. }
                | Error::UnitsDiffer { .. }
                | Error::Groups { .. }
                | Error::Clusters
                | Error::EmptySupport { .. }
                | Error::NotOneTreated { .. }
                | Error::NoControl { .. }
                | Error::NotAPair { .. }
                | Error::ReusedUnit { .. }
                | Error::NoSets
                | Error::NotBinary(_)
                | Error::UnsupportedEstimand { .. }
                | Error::SamplingWeightsNeedProfile
                | Error::PairingNeedsWholeRatio
                | Error::ReestimateAcross
                | Error::NoMatches
                | Error::Infeasible { .. }
                | Error::TooLarge { .. }
                | Error::InfeasibleBalance { .. }
                | Error::NoSolutionInTime { .. }
                | Error::Solver(_)
                | Error::ZeroVarianceGroup
                | Error::SingularCovariance
                | Error::SingularRegression
                | Error::LinearSystem
                | Error::Separated
                | Error::Aliased
                | Error::NotConverged
                | Error::Replicate { .. }
                | Error::Glm(_)
                | Error::Optim(_)
                | Error::Causal(_)
                | Error::Inference(_)
                | Error::Stats(_)
                | Error::Epi(_) => {}
            }
        }
        errors
    }

    #[test]
    fn every_code_is_unique_and_names_the_crate() {
        epistat_testkit::assert_codes_unique("matching", &every_own_variant());
        epistat_testkit::assert_codes_documented(include_str!("error.rs"), &every_own_variant());
    }

    #[test]
    fn a_delegating_variant_has_the_code_of_its_source() {
        let input = Error::from(InputError::Empty { what: "x" });
        assert_eq!(input.code(), "input.empty");
        let trial = Error::Trial {
            period: 1,
            source: Box::new(Error::NoMatches),
        };
        assert_eq!(trial.code(), Error::NoMatches.code());
        assert_eq!(trial.kind(), Error::NoMatches.kind());
    }
}
