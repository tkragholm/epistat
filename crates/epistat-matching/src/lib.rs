//! # `epistat_matching`
//!
//! Matching for cohort studies, as R's `MatchIt` and `Epi::ccwc()` do it,
//! with results that do not depend on the number of threads.
//!
//! Treatment-group matching reads a core [`Table`](epistat_core::Table):
//! [`MatchGroups`] names its columns by role, takes the estimand, which has
//! no default, and returns a [`Matched`]: the matched sets, the weights, and
//! every focal unit left unmatched with the reason. The result keeps its
//! specification, so [`Matched::balance`] and [`Matched::effect`] read the
//! same table by name.
//!
//! | the data | the task | the door |
//! |---|---|---|
//! | one row per unit, a treatment fixed at baseline, covariates | treatment-group matching, `matchit()` | [`MatchGroups`] on a table |
//! | one row per person; people become cases on a date and controls must be at risk on that date | risk-set matching, `ccwc()` with the rules of a register study | [`RiskSet`] on a person table and a table of residence spells |
//! | people start treatment in periods, one trial per period | sequential trials | [`engine::match_trials`] |
//!
//! Ids are numbered in their natural order, integers by value and text by
//! its bytes; [`CodeOrder::Text`](epistat_core::CodeOrder::Text) numbers
//! integers as text, the order of earlier releases. The [`engine`] module holds the views a match reads,
//! the records and matchers it runs and the options of each method, for a
//! caller that builds its columns itself. The [`prelude`] holds the names
//! of the doors.
//!
//! ## Treatment-group matching, as `matchit()`
//!
//! ```
//! use epistat_core::Table;
//! use epistat_linalg::design::Terms;
//! use epistat_matching::prelude::*;
//! use epistat_matching::treatment::Nearest;
//!
//! // Twelve units, four of them treated.
//! let treat: Vec<bool> = (0..12).map(|i| i < 4).collect();
//! let age = [30.0, 42.0, 25.0, 51.0, 28.0, 33.0, 45.0, 22.0, 39.0, 60.0, 31.0, 48.0];
//! let sex = ["f", "m", "f", "m", "f", "m", "m", "f", "f", "m", "f", "m"];
//! let y = [3.0, 4.5, 2.0, 5.0, 2.5, 3.5, 4.0, 1.5, 3.0, 6.0, 2.5, 4.5];
//! let table = Table::builder()
//!     .col("treat", &treat[..])
//!     .col("age", &age[..])
//!     .col("sex", &sex[..])
//!     .col("y", &y[..])
//!     .build()?;
//!
//! // matchit(treat ~ age + sex, data): 1:1 nearest neighbour on a logistic
//! // propensity score, for the ATT, without replacement.
//! let spec = MatchGroups::new(Estimand::Att)
//!     .treatment("treat")
//!     .terms(Terms::new().numeric("age").factor("sex"));
//! let m = spec.fit(&table)?;
//! println!("{m}");
//!
//! // summary(m)
//! let balance = m.balance(&table)?;
//! println!("{balance}");
//!
//! // avg_comparisons(lm(y ~ treat, match.data(m), weights), vcov = ~subclass)
//! let effect = m.effect(MatchOutcome::linear("y")).fit(&table)?;
//! assert!(effect.difference().estimate.is_finite());
//!
//! // matchit(..., ratio = 2, replace = TRUE, caliper = 0.5, exact = ~sex)
//! let m2 = spec
//!     .method(Nearest::new().ratio(2).replace(true).caliper(Caliper::Sd(0.5)))
//!     .constraints([Constraint::exact("sex")])
//!     .fit(&table)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//! ## Risk-set matching, as `ccwc()`
//!
//! Each case is matched to controls drawn among the people at risk on its
//! index date: alive, resident, not yet a case. The passes are a cascade:
//! the cases the first pass leaves go to the second, with other exact keys.
//!
//! ```
//! use epistat_core::Table;
//! use epistat_matching::prelude::*;
//! use epistat_matching::risk_set::{Pass, Ratio};
//!
//! // Two cases, c1 and c2, and twelve others; days since 1970-01-01.
//! let ids: Vec<String> = (0..14)
//!     .map(|i| if i < 2 { format!("c{}", i + 1) } else { format!("p{i:02}") })
//!     .collect();
//! let birth: Vec<i64> = (0..14).map(|i| 14_610 + i % 5).collect();
//! let diagnosis: Vec<Option<i64>> = (0..14).map(|i| (i < 2).then_some(15_500)).collect();
//! let emigration: Vec<Option<i64>> = vec![None; 14];
//! let sex = vec!["F"; 14];
//! // c2's municipality has no one else, so c2 is matched in its region.
//! let municipality: Vec<&str> = (0..14)
//!     .map(|i| match i { 0 | 2..=4 => "101", 1 => "102", _ => "103" })
//!     .collect();
//! let region = vec!["R1"; 14];
//! let persons = Table::builder()
//!     .col("id", &ids)
//!     .unix_days("birth", &birth[..])
//!     .unix_days("diagnosis", &diagnosis[..])
//!     .unix_days("emigration", &emigration[..])
//!     .col("sex", &sex)
//!     .col("municipality", &municipality)
//!     .col("region", &region)
//!     .build()?;
//!
//! // Up to 4 controls of the same sex born within 30 days, in the case's
//! // municipality and then in its region; no control drawn twice.
//! let spec = RiskSet::new(Seed(20_261_128), Ratio::up_to(4)?)
//!     .id("id")
//!     .birth_date("birth")
//!     .index_date("diagnosis")
//!     .emigration_date("emigration")
//!     .passes([
//!         Pass::new("municipality", ["sex", "municipality"]),
//!         Pass::new("region", ["sex", "region"]),
//!     ])
//!     .constraints([Constraint::birth_window(30)]);
//! let matched = spec.fit(&persons)?;
//! println!("{matched}");
//! let sizes: Vec<usize> = matched.sets().map(|set| set.controls().len()).collect();
//! assert_eq!(sizes, [3, 4]);
//!
//! let balance = matched.balance(&persons)?;
//! println!("{balance}");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! With residence spells in a table of their own, name its columns with
//! [`risk_set::SpellColumns`] and call [`RiskSet::fit_spells`] with both tables.
//! The engine form is [`risk_set::match_cases`] on an
//! [`engine::RiskSetCohort`], with the options of [`RiskSet::options`].
//!
//! ## From R
//!
//! | R | here |
//! |---|---|
//! | `matchit(treat ~ x1 + x2, data)` | [`MatchGroups`]`::new(estimand).treatment("treat").terms(["x1", "x2"]).fit(&table)` |
//! | `matchit(method = "nearest", ratio, replace, caliper, m.order)` | `.method(`[`treatment::Nearest`]`::new().ratio(2).replace(true))` |
//! | `method = "optimal"`, `"full"`, `"quick"`, `"genetic"`, `"subclass"`, `"exact"`, `"cem"`, `"cardinality"` | the variant of [`treatment::Method`] of that name; the [`treatment`] module has a table of their estimands |
//! | `distance = "glm"`, `"mahalanobis"`, `"robust_mahalanobis"`, `"euclidean"`, a vector, a matrix | [`treatment::Distance`] |
//! | `exact = ~x`, `caliper = c(x = 5)`, `std.caliper` | [`Constraint::exact`], [`Constraint::within`], [`Caliper::Sd`] or [`Caliper::Units`] |
//! | `estimand = "ATC"` | `MatchGroups::new(Estimand::Atc)` |
//! | `print(m)` | `println!("{m}")` on the [`Matched`] |
//! | `match.data(m)` | [`Matched::unit_table`], with `weight` and `weight_normalized` |
//! | `get_matches(m)` | [`Matched::long_table`] |
//! | `m$match.matrix` | [`Matched::match_matrix`] |
//! | `summary(m)` | [`Matched::balance`], printed; [`Matched::balance_with`] takes [`BalanceOptions`] |
//! | `summary(m, interactions = TRUE, addlvariables = ~z)` | [`BalanceOptions`] `terms` and `covariates` |
//! | `cobalt::bal.tab(m, thresholds = c(m = .1), binary = "raw")` | [`BalanceOptions`] with [`Thresholds`] and [`BinaryDifference::Raw`], then [`Balance::threshold_checks`] |
//! | `Epi::ccwc(entry, exit, fail, controls, match)` | [`RiskSet`]`::new(seed, ratio)`: `entry` is `entry`, `index_date` and `can_be_case` are `exit` and `fail`, the ratio is `controls`, the exact keys of a [`risk_set::Pass`] are `match` |
//! | `marginaleffects::avg_comparisons(lm(y ~ treat * x, md, weights), vcov = ~subclass)` after `match.data(m)` | [`Matched::effect`] with [`MatchOutcome`], fitted to the table; [`MatchGroups::effect`] gives the match and the effect as one [`MatchedEffect`], an estimator that can be bootstrapped or pooled over imputed tables |
//! | `rbounds::psens(y_treated, y_control, Gamma)` on the matched pairs | [`sensitivity::wilcoxon_bounds`] on [`sensitivity::matched_sets_from`] |
//! | `MatchThem::matchthem()` and `mice::pool()` of the effects | the door on each completed set and [`imputation::pooled_from_matched`] |
//!
//! ## Defaults
//!
//! Treatment-group matching takes `matchit()`'s defaults. The [`treatment`]
//! module lists them all.
//!
//! | option | default | `matchit()` |
//! |---|---|---|
//! | method | nearest neighbour, ratio 1, without replacement | `method = "nearest"` |
//! | distance | logistic propensity score on the probability scale | `distance = "glm"` |
//! | covariates | every numeric and categorical column | `treat ~ .` |
//! | estimand | ATT | `estimand = "ATT"` |
//! | caliper | none; the unit is written, [`Caliper::Sd`] or [`Caliper::Units`] | `caliper = NULL` |
//! | seed | none; required exactly when the method draws, refused otherwise | `set.seed()` |
//!
//! Risk-set matching holds the rules every register study shares and leaves
//! out what differs from study to study. The [`risk_set`] module lists them
//! all.
//!
//! | option | default | `ccwc()` |
//! |---|---|---|
//! | seed, ratio | none, both required | `set.seed()`, `controls` |
//! | passes | one, without exact keys | `match`, one pass |
//! | birth window, age limit | none | none |
//! | alive, resident on the index date | required; resident is refused without residence data | through `exit` |
//! | controls | drawn once across the passes | independent per risk set |
//! | pass seeds | [`epistat_rng::replicate_seed`]`(seed, k)` for pass `k`; [`risk_set::PassSeeds::Legacy`] gives `seed + k` | |
//!
//! ## Reading the result
//!
//! A [`Matched`] prints the design, the sets by size, the sample sizes by
//! role and the unmatched focal units by reason. Rows are the rows of the
//! caller's columns. [`Matched::sets`] gives each set's focal row and its
//! controls, [`Matched::unmatched`] each focal unit in no set with an
//! [`Unmatched`] reason, and [`Matched::sample_sizes`] the counts of
//! `summary.matchit()`. [`UnitTable`] has two weights: `weight`, raw (a
//! focal unit 1, a control the sum of 1/m over its sets), and
//! `weight_normalized`, with a mean of 1 in each role as `match.data()`.
//!
//! A [`Balance`] prints `summary.matchit()`'s tables, and `bal.tab()`'s
//! when a threshold is set. [`Balance::rows`] gives one [`BalanceRow`] per
//! term, the distance first, with its [`Stats`] before and after matching:
//! the weighted means, the standardised mean difference, the variance ratio,
//! and the eCDF and eQQ distances. [`Balance::tidy`] gives them as a long
//! table. The data passed to [`Matched::balance`] must be those matched;
//! other data are refused with [`Error::DataMismatch`].
//!
//! ## Where the old API went
//!
//! | 0.2.0 | now |
//! |---|---|
//! | `MatchSpec` and `run_spec` | [`MatchGroups`] and [`RiskSet`], whose serde form a binding reads |
//! | `balance_report`, `balance_summary`, `BalanceWeights` | [`Matched::balance`] and [`Matched::balance_with`] |
//! | `output::match_data`, `output::get_matches`, `MatchData`, `LongMatches`, `Units` and the `*_from_*` forms | [`Matched::unit_table`], [`Matched::long_table`], [`Matched::match_matrix`] |
//! | `MatchJob::with_gender_match` | [`Constraint::exact`] on the column that holds sex |
//! | `exposure_density_sets` | [`RiskSet`], whose [`LongTable`] gives a control's later index date |
//! | `estimate_propensity_and_match`, `PropensityMatchedOutcome` | [`MatchGroups`] with a propensity score |
//! | `MatchedSample::from_match_data`, `from_long_matches` | [`Matched::effect`], or [`effects::MatchedSample::from_matched`] |
//! | `sensitivity::matched_sets` | [`sensitivity::matched_sets_from`] |
//! | `imputation::match_imputed`, `estimate_pooled` | the door on each completed set and [`imputation::pooled_from_matched`] |
//! | `arrow::ArrowRecords` | `epistat-arrow`'s table, read by [`MatchGroups`] and [`RiskSet`] |
//! | `treatment::match_groups(&data, &Options::default())` | [`MatchGroups`] on a table; the engine's [`treatment::Options::new`] takes the estimand |
//! | `risk_set::match_cases(&cohort, &options)` | [`RiskSet`] on a person table and a spells table; the engine form stays |
//! | `Matched::balance` on a view | [`Matched::balance_data`]; [`Matched::balance`] reads the table |
//! | `MatchGroups::apply`, `RiskSet::apply`, `apply_persons`, `apply_data` | [`MatchGroups::fit`], [`RiskSet::fit_spells`], [`Estimator::fit`](epistat_core::Estimator::fit), [`RiskSet::fit_data`] |
//! | `MatchGroups::covariates`, `Outcome::covariates` | [`MatchGroups::terms`], [`MatchOutcome::terms`] |
//! | `Outcome`, `Role` | [`MatchOutcome`], [`MatchRole`] |
//! | `Nearest { ratio, .. }` | [`treatment::Nearest::new`] and its setters |
//! | `Effect` and its fields | [`effects::EffectEstimates::contrast`], [`effects::EffectEstimates::difference`] and [`effects::EffectEstimates::risk_ratio`], each an [`Estimate`](epistat_core::Estimate) |
//! | `EffectSpec::new(model)` | [`effects::EffectSpec::new`] with the target |
//! | the views, [`engine::MatchJob`], the record traits and the methods' functions at the root | [`engine`] |
#![warn(missing_docs)]

// The unit tests that share the integration tests' helpers name the crate
// as those helpers do.
#[cfg(test)]
extern crate self as epistat_matching;

// ---------------------------------------------------------------------------
// Shared builder-setter macros, which remove identical 3-line setter bodies
// that arise from the builder pattern on structs with a `reason` or
// `distance_config` field.
// ---------------------------------------------------------------------------

/// Generates a `with_reason` builder setter for any struct that has a
/// `reason: &'static str` field.
#[doc(hidden)]
#[macro_export]
macro_rules! impl_with_reason {
    () => {
        /// Override the default reason string used in diagnostics or rejection messages.
        #[must_use]
        pub const fn with_reason(mut self, reason: &'static str) -> Self {
            self.reason = reason;
            self
        }
    };
}

/// Generates a `with_distance_config` builder setter for structs that carry
/// `distance_config: Option<&'a DistanceConfig>`.  The invoking `impl` block
/// must have a lifetime `'a` in scope and `DistanceConfig` must be imported.
#[doc(hidden)]
#[macro_export]
macro_rules! impl_with_distance_config {
    () => {
        /// Sets the distance configuration the matcher reads its distances from.
        #[must_use]
        pub const fn with_distance_config(mut self, distance_config: &'a DistanceConfig) -> Self {
            self.distance_config = Some(distance_config);
            self
        }
    };
}

/// Implements every method of [`MatchingRecord`] by forwarding it to an inner
/// record: to the field `$field` with `delegate_matching_record!(field)`, or
/// to the record behind a reference or a box with `delegate_matching_record!(*)`.
///
/// A wrapper that adds data of its own to a record, such as the flags a
/// risk-set policy reads, implements the trait with this macro, so that a
/// method the wrapper does not write by hand reads the inner record rather
/// than the trait's default. Forwarding by hand misses a method silently: a
/// forgotten [`MatchingRecord::numeric`] refuses every pair on a caliper, and
/// a forgotten [`MatchingRecord::entry_date`] ignores the entry date. The
/// crate's tests check that the macro forwards every method of the trait.
///
/// ```
/// use epistat_matching::{Day, delegate_matching_record};
/// use epistat_matching::engine::{BaseRecord, MatchingRecord};
///
/// struct Person {
///     base: BaseRecord,
///     exposed: bool,
/// }
///
/// impl MatchingRecord for Person {
///     delegate_matching_record!(base);
/// }
///
/// let birth = Day::civil(2010, 1, 1).unwrap();
/// let mut base = BaseRecord::new(0, birth);
/// base.strata.insert("sex".into(), "F".into());
/// let person = Person { base, exposed: true };
/// assert_eq!(person.stratum("sex"), Some("F"));
/// assert!(person.exposed);
/// ```
#[macro_export]
macro_rules! delegate_matching_record {
    ($field:ident) => {
        $crate::delegate_matching_methods!(self, self.$field);
    };
    (*) => {
        $crate::delegate_matching_methods!(self, (**self));
    };
}

/// The methods of `MatchingRecord`, each forwarded to `$target`, which names
/// the record through `$this`.
#[doc(hidden)]
#[macro_export]
macro_rules! delegate_matching_methods {
    ($this:ident, $target:expr) => {
        fn id(&$this) -> u32 {
            $target.id()
        }
        fn birth_date(&$this) -> $crate::Day {
            $target.birth_date()
        }
        fn strata(&$this) -> &std::collections::HashMap<String, String> {
            $target.strata()
        }
        fn stratum(&$this, key: &str) -> Option<&str> {
            $target.stratum(key)
        }
        fn numeric(&$this, name: &str) -> Option<f64> {
            $target.numeric(name)
        }
        fn numeric_table(&$this) -> Option<usize> {
            $target.numeric_table()
        }
        fn numeric_slot(&$this, name: &str) -> Option<usize> {
            $target.numeric_slot(name)
        }
        fn numeric_in_slot(&$this, slot: usize) -> Option<f64> {
            $target.numeric_in_slot(slot)
        }
        fn unique_key(&$this) -> Option<&str> {
            $target.unique_key()
        }
        fn death_date(&$this) -> Option<$crate::Day> {
            $target.death_date()
        }
        fn emigration_date(&$this) -> Option<$crate::Day> {
            $target.emigration_date()
        }
        fn entry_date(&$this) -> Option<$crate::Day> {
            $target.entry_date()
        }
    };
}

/// The same for the methods of `CovariateRecord`. A method added to the trait
/// must be added here:
/// `matching::records::tests::delegate_macro_forwards_every_covariate_method`
/// fails until it is.
macro_rules! delegate_covariate_record {
    ($field:ident) => {
        delegate_covariate_record!(@methods self, self.$field);
    };
    (*) => {
        delegate_covariate_record!(@methods self, (**self));
    };
    (@methods $this:ident, $target:expr) => {
        fn covariates(&$this) -> &HashMap<String, CovariateValue> {
            $target.covariates()
        }
        fn covariate(&$this, name: &str) -> Option<CovariateRef<'_>> {
            $target.covariate(name)
        }
        fn covariate_names(&$this) -> impl Iterator<Item = &str> {
            $target.covariate_names()
        }
        fn covariate_table(&$this) -> Option<usize> {
            $target.covariate_table()
        }
        fn covariate_slot(&$this, name: &str) -> Option<usize> {
            $target.covariate_slot(name)
        }
        fn covariate_in_slot(&$this, slot: usize) -> CovariateRef<'_> {
            $target.covariate_in_slot(slot)
        }
    };
}

/// `NaiveDate::num_days_from_ce` of 1970-01-01, the day 0 of Arrow's
/// `Date32` and of `epistat_register`'s days.
pub(crate) const UNIX_EPOCH_DAYS_FROM_CE: i32 = 719_163;

/// The days of `day` since 1 January of the year 1, as chrono's
/// `num_days_from_ce` counts them, the day number the matchers sort and
/// compare.
///
/// A day more than about 5.9 million years from the epoch is held at the
/// nearest end of an `i32`, so such days compare as equal. Every chrono date
/// and every day of a [`Cohort`] is within the range and keeps its count.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the count is clamped to the range of an i32 first"
)]
pub(crate) const fn days_from_ce_i32(day: Day) -> i32 {
    let days = day
        .unix_days()
        .saturating_add(UNIX_EPOCH_DAYS_FROM_CE as i64);
    if days < i32::MIN as i64 {
        i32::MIN
    } else if days > i32::MAX as i64 {
        i32::MAX
    } else {
        days as i32
    }
}

/// The days of `day` since 1 January of the year 1, as chrono's
/// `num_days_from_ce` counts them, the scale of a birth date as a number in
/// distances and scales.
#[expect(
    clippy::cast_precision_loss,
    reason = "a Day is within 2^40 days of the epoch, exact in an f64"
)]
pub(crate) const fn days_from_ce(day: Day) -> f64 {
    (day.unix_days() + UNIX_EPOCH_DAYS_FROM_CE as i64) as f64
}

pub mod abadie_imbens;
mod balance;
mod cohort;
#[cfg(test)]
mod cohort_rows_tests;
pub mod constraints;
mod door;
pub use door::{EffectFit, MatchGroups, MatchOutcome, MatchedEffect};
pub use effects::EffectEstimates;
pub use risk_set::{ControlReuse, RiskSet};
pub use treatment::Nearest;
pub mod effects;
mod error;
pub use error::Error;
pub mod imputation;
mod kdtree;
mod matched;
mod matching;
pub mod multigroup;
mod named_constraints;
mod output;
mod overlap;
#[cfg(test)]
mod reference_tests;
pub mod risk_set;
mod role_transition;
pub mod sensitivity;
mod sorting;
mod spec;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod thread_tests;
pub mod treatment;
mod trials;
mod types;
mod views;

#[cfg(any(test, feature = "test-utils"))]
pub mod test_utils;
#[cfg(any(test, feature = "test-utils"))]
pub use test_utils::{code, date, label, numbered, record, test_outcome};

pub use balance::{
    Balance, BalanceInput, BalanceOptions, BalanceRow, BinaryDifference, MaxImbalance, Statistic,
    Stats, TermKind, ThresholdCheck, Thresholds, TidyBalance,
};
pub use constraints::CaliperMissing;
pub use epistat_core::Day;
pub use matched::{
    EstimandReport, GroupSizes, LongTable, MatchKind, MatchMatrix, MatchRole, Matched, MatchedSet,
    MethodReport, PairTable, PassSummary, SampleSizes, Subclass, UnitTable, Unmatched,
    UnmatchedUnit,
};
pub use named_constraints::{Caliper, Constraint, OnMissing, Rule};

/// The engine under the table doors: the views a match reads, the records
/// and matchers it runs, and the options of each method, for a caller that
/// builds its columns itself or runs one matcher alone.
pub mod engine {
    pub use crate::cohort::{Cohort, CohortBuilder, CohortRow};
    pub use crate::matching::exact_match_subclasses;
    pub use crate::matching::{
        Assignment, CbpsConfig, CbpsFit, CbpsMethod, CovariateEncodingConfig, CovariateMatrix,
        CovariateRecord, CrossValidation, DateDistance, DeterministicSelection, DiscardedUnits,
        DistanceChannel, DistanceConfig, DistanceMetric, ElasticNetCvConfig,
        ElasticNetLogisticConfig, EuclideanDistancePreparation, EuclideanPreparationConfig,
        EuclideanScale, IdMapEuclideanDistance, IdMapMahalanobisDistance,
        IdMapPropensityScoreDistance, LambdaRule, LogisticRegressionConfig,
        MahalanobisCovarianceStrategy, MahalanobisDistance, MahalanobisDistancePreparation,
        MahalanobisPreparationConfig, MahalanobisTransform, MatchJob, MatchOrder,
        MatchWeightMethod, MatchingRecord, MatrixDistance, MissingValuePolicy,
        NearestBirthDateSelection, NearestSelection, PairDistanceMatrix, PairWeight, PairWeightRow,
        PairWeightSet, PairWeightTable, PropensityDistancePreparation, PropensityEstimator,
        PropensityLink, PropensityScoreConfig, PropensityScoreDistance, PropensityScoreEstimate,
        PropensityScoreOutputScale, RandomSelection, ReconstructedEpisode,
        ReconstructedMatchedPair, ReconstructedMatchingOptions, ReconstructedMatchingOutput,
        ReconstructedMatchingTier, RoleIndexedRecord, Rounds, ScoreTable, SelectionStrategy,
        SubclassReferenceGroup, SubclassSummary, SubclassedUnits, SubclassificationConfig,
        SubclassificationOutcome, UnitRole, UnitWeightRow, UnitWeightSet, UnitWeightTable,
        VariableRatio, VectorTable, cross_validation_folds, match_weights_from_pairs,
        pair_weights_from_pairs, prepare_euclidean_distance_config,
        prepare_mahalanobis_distance_config, prepare_propensity_distance_config,
        reconstruct_case_control_pairs, subclassify_by_propensity_score_map,
        subclassify_with_set_aside_scores,
    };
    pub use crate::matching::{
        BalanceCategory, BalanceLevel, BalanceMode, FineBalance, FineBalanceOutcome,
        match_fine_balance,
    };
    pub use crate::matching::{
        BalanceMeasure, CardinalityLimits, CardinalityOutcome, CardinalityRequest, GeneticFit,
        GeneticLoss, GeneticMatchOptions, GeneticMatches, GeneticOutcome, GeneticProblem,
        GeneticSearch, LossRule, StratumReport, match_cardinality, pair_units,
    };
    pub use crate::matching::{
        CemBinning, CemKind, CemRule, CemStrata, CemVariable, cem_k2k_pairs, cem_strata,
        cem_subclasses,
    };
    pub use crate::matching::{
        FullMatchConfig, OptimalRequest, QuickMatchOptions, Retain, SeedMethod, match_full,
        match_optimal, quick_clusters, quick_match_subclasses,
    };
    pub use crate::role_transition::{
        AtRiskSpan, DefaultAtRiskRule, DefaultRiskSetPolicy, RiskSetPolicy,
    };
    pub use crate::trials::{
        PeriodDates, PeriodStrata, TrialColumns, TrialMatching, TrialMember, TrialOptions,
        TrialOutcome, TrialPanel, TrialPanelBuilder, TrialPool, TrialRecord, TrialResult,
        TrialView, expand_trial_columns, match_trials, matched_trial_columns, trial_seed,
    };
    pub use crate::types::{
        AgeLimitYears, BalanceDiagnostics, BalanceRecord, BalanceRecordBuilder, BalanceReport,
        BalanceReportOptions, BaseRecord, BirthDateWindowDays, CategoricalBalance,
        CategoricalLevelBalance, CommonSupport, CommonSupportFailureReason, ConstraintReason,
        ControlIdx, CovariateRef, CovariateValue, DistanceCaliper, DistanceCaliperReason,
        EstimandDriftReason, ExclusionReason, InvalidCriteriaReason, MatchDiagnostics, MatchRatio,
        MatchedPair, MatchingCriteria, NumericBalance, NumericBalanceTransform, PassOutcome,
        RoleTransitionOptions, RoleTransitionRecord, SupplementalBalanceCovariates, TrimmedUnits,
        UniqueValueId, ValidatedMatchingCriteria,
    };
    pub use crate::types::{
        BalanceSummary, GroupSampleSizes, NumericImprovement, PairDistance, SampleSizeTable,
    };
    pub use crate::views::{
        Col, ColumnKind, DateCol, ExactMissing, Label, LabelColumn, Residence, RiskSetCohort,
        RiskSetCohortBuilder, SpellEnd, TreatmentData, TreatmentDataBuilder, UnixDays,
    };
}
#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the crate's own modules name the engine's items from the root"
    )
)]
pub(crate) use engine::*;

// The types of other epistat crates that the public items name, so a
// caller needs no second dependency, and no second version of one. Wrapped
// errors keep their crate's name.
pub use epistat_causal::Error as CausalError;
pub use epistat_core::spec::{List, Setter};
pub use epistat_core::{
    Bootstrap, CaseWeights, Classify, Codes, ErrorKind, Estimand, InputError, Interval, Level,
    Panel, Seed,
};
pub use epistat_epi::Error as EpiError;
pub use epistat_glm::{Error as GlmError, Multinom};
pub use epistat_inference::Replicates;
pub use epistat_inference::{Error as InferenceError, pooling::Pooled};
pub use epistat_linalg::design::Terms;
pub use epistat_optim::Error as OptimError;
pub use epistat_register::residence::Spells;
pub use epistat_stats::{Error as StatsError, cluster::KMeansAlgorithm};

#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub use kdtree::BenchmarkTree;

/// The two eCDF distance statistics of `case_values` against `control_values`, for benchmarks. `None` when either slice is empty.
#[cfg(feature = "bench-internals")]
#[must_use]
pub fn benchmark_ecdf_distance_stats(
    case_values: &[f64],
    control_values: &[f64],
) -> Option<(f64, f64)> {
    balance::benchmark_ecdf_distance_stats(case_values, control_values)
}

/// The two empirical QQ distance statistics of `case_values` against `control_values`, for benchmarks. `None` when either slice is empty.
#[cfg(feature = "bench-internals")]
#[must_use]
pub fn benchmark_eqq_distance_stats(
    case_values: &[f64],
    control_values: &[f64],
) -> Option<(f64, f64)> {
    balance::benchmark_eqq_distance_stats(case_values, control_values)
}

/// The names a first match needs: the table doors, the risk-set and
/// treatment modules, the constraints, the seed, the result, its unit roles,
/// balance, the outcome of an effect and the estimand.
///
/// ```
/// use epistat_matching::prelude::*;
///
/// let spec = MatchGroups::new(Estimand::Atc).treatment("treat");
/// assert_eq!(*spec.get_estimand(), Estimand::Atc);
/// ```
///
/// The engine underneath ([`engine::MatchJob`], the views, the record traits
/// and the methods' functions) is in [`engine`], and [`Error`] is imported
/// from the crate root, as every epistat crate's error is.
pub mod prelude {
    pub use crate::abadie_imbens::{AbadieImbens, AbadieImbensFit};
    pub use crate::{
        Balance, BalanceOptions, BinaryDifference, Caliper, CaliperMissing, Constraint,
        ControlReuse, MatchGroups, MatchOutcome, MatchRole, Matched, MatchedEffect, RiskSet,
        Thresholds, Unmatched, risk_set, treatment,
    };
    pub use epistat_core::prelude::*;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
