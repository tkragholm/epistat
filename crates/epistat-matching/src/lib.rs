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
//! | one row per person; people become cases on a date and controls must be at risk on that date | risk-set matching, `ccwc()` with the rules of a register study | [`risk_set::match_cases`] on an [`engine::RiskSetCohort`] |
//! | people start treatment in periods, one trial per period | sequential trials | [`engine::match_trials`] |
//!
//! Ids are numbered in their natural order, integers by value and text by
//! its bytes; [`IdOrder::Text`] numbers integers as text, the order of
//! earlier releases. The [`engine`] module holds the views a match reads,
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
//! use epistat_matching::treatment::{Method, Nearest};
//!
//! // Twelve units, four of them treated.
//! let treat: Vec<bool> = (0..12).map(|i| i < 4).collect();
//! let age = [30.0, 42.0, 25.0, 51.0, 28.0, 33.0, 45.0, 22.0, 39.0, 60.0, 31.0, 48.0];
//! let sex = ["f", "m", "f", "m", "f", "m", "m", "f", "f", "m", "f", "m"];
//! let y = [3.0, 4.5, 2.0, 5.0, 2.5, 3.5, 4.0, 1.5, 3.0, 6.0, 2.5, 4.5];
//! let table = Table::builder()
//!     .bool("treat", &treat[..])
//!     .f64("age", &age[..])
//!     .text("sex", &sex[..])
//!     .f64("y", &y[..])
//!     .build()?;
//!
//! // matchit(treat ~ age + sex, data): 1:1 nearest neighbour on a logistic
//! // propensity score, for the ATT, without replacement.
//! let spec = MatchGroups::new(Estimand::Att)
//!     .treatment("treat")
//!     .covariates(Terms::new().numeric("age").factor("sex"));
//! let m = spec.apply(&table)?;
//! println!("{m}");
//!
//! // summary(m)
//! let balance = m.balance(&table, &BalanceOptions::default())?;
//! println!("{balance}");
//!
//! // avg_comparisons(lm(y ~ treat, match.data(m), weights), vcov = ~subclass)
//! let effect = m.effect(Outcome::linear("y")).fit(&table)?;
//! assert!(effect.difference.estimate.is_finite());
//!
//! // matchit(..., ratio = 2, replace = TRUE, caliper = 0.5, exact = ~sex)
//! let m2 = spec
//!     .method(Method::Nearest(Nearest {
//!         ratio: 2,
//!         replace: true,
//!         caliper: Some(Caliper::Sd(0.5)),
//!         ..Nearest::default()
//!     }))
//!     .constraints(vec![Constraint::exact("sex")])
//!     .apply(&table)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//! ## Risk-set matching, as `ccwc()`
//!
//! Each case is matched to controls drawn among the people at risk on its
//! index date: alive, resident, not yet a case. The passes are a cascade:
//! the cases the first pass leaves go to the second, with other exact keys.
//!
//! ```
//! use epistat_matching::prelude::*;
//! use epistat_matching::engine::{DateCol, Residence, RiskSetCohort, SpellEnd};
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
//!
//! let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth))
//!     .index_date(DateCol::unix_days(&diagnosis))
//!     .residence(Residence::until_emigration(DateCol::unix_days(&emigration)))
//!     .categorical("sex", &sex)
//!     .categorical("municipality", &municipality)
//!     .categorical("region", &region)
//!     .build()?;
//!
//! // Up to 4 controls of the same sex born within 30 days, in the case's
//! // municipality and then in its region; no control drawn twice.
//! let options = risk_set::Options {
//!     passes: vec![
//!         Pass::new("municipality", ["sex", "municipality"]),
//!         Pass::new("region", ["sex", "region"]),
//!     ],
//!     constraints: vec![Constraint::birth_window(30)],
//!     ..risk_set::Options::new(Seed(20_261_128), Ratio::up_to(4)?)
//! };
//! let matched = risk_set::match_cases(&cohort, &options)?;
//! println!("{matched}");
//! let sizes: Vec<usize> = matched.sets().map(|set| set.controls.len()).collect();
//! assert_eq!(sizes, [3, 4]);
//!
//! let balance = matched.balance_data(&cohort, &BalanceOptions::default())?;
//! println!("{balance}");
//! # Ok::<(), epistat_matching::Error>(())
//! ```
//!
//! ## From R
//!
//! | R | here |
//! |---|---|
//! | `matchit(treat ~ x1 + x2, data)` | [`MatchGroups`]`::new(estimand).treatment("treat").covariates(Terms::new().numeric("x1").numeric("x2")).apply(&table)` |
//! | `matchit(method = "nearest", ratio, replace, caliper, m.order)` | [`treatment::Method::Nearest`] with [`treatment::Nearest`] |
//! | `method = "optimal"`, `"full"`, `"quick"`, `"genetic"`, `"subclass"`, `"exact"`, `"cem"`, `"cardinality"` | the variant of [`treatment::Method`] of that name; the [`treatment`] module has a table of their estimands |
//! | `distance = "glm"`, `"mahalanobis"`, `"robust_mahalanobis"`, `"euclidean"`, a vector, a matrix | [`treatment::Distance`] |
//! | `exact = ~x`, `caliper = c(x = 5)`, `std.caliper` | [`Constraint::exact`], [`Constraint::within`], [`Caliper::Sd`] or [`Caliper::Units`] |
//! | `estimand = "ATC"` | `MatchGroups::new(Estimand::Atc)` |
//! | `print(m)` | `println!("{m}")` on the [`Matched`] |
//! | `match.data(m)` | [`Matched::unit_table`], with `weight` and `weight_normalized` |
//! | `get_matches(m)` | [`Matched::long_table`] |
//! | `m$match.matrix` | [`Matched::match_matrix`] |
//! | `summary(m)` | [`Matched::balance`], printed |
//! | `summary(m, interactions = TRUE, addlvariables = ~z)` | [`BalanceOptions`] `terms` and `covariates` |
//! | `cobalt::bal.tab(m, thresholds = c(m = .1), binary = "raw")` | [`BalanceOptions`] with [`Thresholds`] and [`BinaryDifference::Raw`], then [`Balance::threshold_checks`] |
//! | `Epi::ccwc(entry, exit, fail, controls, match)` | [`risk_set::match_cases`]: `index_date` is `fail`, the ratio is `controls`, the exact keys of a [`risk_set::Pass`] are `match` |
//! | `marginaleffects::avg_comparisons(lm(y ~ treat * x, md, weights), vcov = ~subclass)` after `match.data(m)` | [`Matched::effect`] with [`Outcome`], fitted to the table |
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
//! | `MatchSpec` and `run_spec` | the serde form of [`treatment::Options`] and [`risk_set::Options`], run by the doors; deprecated |
//! | `balance_report`, `balance_summary`, `BalanceWeights` | [`Matched::balance`]; deprecated |
//! | `output::match_data`, `output::get_matches`, `MatchData`, `LongMatches`, `Units` and the `*_from_*` forms | [`Matched::unit_table`], [`Matched::long_table`], [`Matched::match_matrix`]; deprecated |
//! | `MatchJob::with_gender_match` | [`Constraint::exact`] on the column that holds sex; deprecated |
//! | `exposure_density_sets` | [`risk_set::match_cases`], whose [`LongTable`] gives a control's later index date; deprecated |
//! | `estimate_propensity_and_match`, `PropensityMatchedOutcome` | [`treatment::match_groups`] with a propensity score; deprecated |
//! | `MatchedSample::from_match_data`, `from_long_matches` | [`effects::MatchedSample::from_matched`]; deprecated |
//! | `sensitivity::matched_sets` | [`sensitivity::matched_sets_from`]; deprecated |
//! | `imputation::match_imputed`, `estimate_pooled` | the door on each completed set and [`imputation::pooled_from_matched`]; deprecated |
//! | `arrow::ArrowRecords` | `epistat-arrow`'s table, read by [`MatchGroups`] |
//! | `treatment::match_groups(&data, &Options::default())` | [`MatchGroups`] on a table; the engine's [`treatment::Options::new`] takes the estimand |
//! | `Matched::balance` on a view | [`Matched::balance_data`]; [`Matched::balance`] reads the table |
//! | `EffectSpec::new(model)` | [`effects::EffectSpec::new`] with the target |
//! | the views, [`engine::MatchJob`], the record traits and the methods' functions at the root | [`engine`] |
//!
//! The deprecated items work for this release, are hidden from these pages,
//! and are removed in 0.4.0.
#![warn(missing_docs)]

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
/// use epistat_matching::{BaseRecord, Day, MatchingRecord, delegate_matching_record};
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
/// let birth = Day::from_civil(2010, 1, 1).unwrap();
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
pub mod constraints;
mod door;
pub use door::{EffectFit, MatchGroups, Outcome};
pub mod effects;
mod error;
pub use error::Error;
pub mod imputation;
mod kdtree;
mod matched;
mod matching;
pub mod multigroup;
mod named_constraints;
pub mod output;
mod overlap;
pub mod risk_set;
mod role_transition;
pub mod sensitivity;
mod sorting;
pub mod spec;
pub mod treatment;
mod trials;
mod types;
mod views;

#[cfg(any(test, feature = "test-utils"))]
pub mod test_utils;
#[cfg(any(test, feature = "test-utils"))]
pub use test_utils::{code, date, label, numbered, record, test_outcome};

pub use constraints::CaliperMissing;
pub use epistat_core::Day;
pub use matched::{
    EstimandReport, GroupSizes, LongTable, MatchKind, MatchMatrix, Matched, MatchedSet,
    MethodReport, PairTable, PassSummary, Role, SampleSizes, Subclass, UnitTable, Unmatched,
    UnmatchedUnit,
};
pub use named_constraints::{Caliper, Constraint, OnMissing, Rule};
#[expect(
    deprecated,
    reason = "the deprecated items stay at their paths for one release"
)]
pub use balance::{
    Balance, BalanceInput, BalanceOptions, BalanceRow, BalanceWeights, BinaryDifference,
    MaxImbalance, Statistic, Stats, TermKind, ThresholdCheck, Thresholds, TidyBalance,
    balance_diagnostics, balance_improvement, balance_report, balance_summary,
    balance_threshold_summary,
};
pub use views::IdOrder;

/// The engine under the table doors: the views a match reads, the records
/// and matchers it runs, and the options of each method, for a caller that
/// builds its columns itself or runs one matcher alone.
pub mod engine {
    pub use crate::cohort::{Cohort, CohortBuilder, CohortRow};
    pub use crate::views::{
        Col, ColumnKind, DateCol, ExactMissing, IdOrder, Label, LabelColumn, Residence, RiskSetCohort,
        RiskSetCohortBuilder, SpellEnd, TreatmentData, TreatmentDataBuilder, UnixDays,
    };
    #[expect(
        deprecated,
        reason = "the released path of the effective sample size, kept for one release"
    )]
    pub use crate::matching::effective_sample_size;
    pub use crate::matching::exact_match_subclasses;
    #[expect(
        deprecated,
        reason = "the deprecated items stay at their paths for one release"
    )]
    pub use crate::matching::{
        Assignment, CbpsConfig, CbpsFit, CbpsMethod, CovariateEncodingConfig, CovariateMatrix,
        CovariateRecord, CrossValidation, DateDistance, DeterministicSelection, DiscardedUnits,
        DistanceChannel, DistanceConfig, DistanceMetric, ElasticNetCvConfig, ElasticNetLogisticConfig,
        EuclideanDistancePreparation, EuclideanPreparationConfig, EuclideanScale,
        IdMapEuclideanDistance, IdMapMahalanobisDistance, IdMapPropensityScoreDistance, LambdaRule,
        LogisticRegressionConfig, MahalanobisCovarianceStrategy, MahalanobisDistance,
        MahalanobisDistancePreparation, MahalanobisPreparationConfig, MahalanobisTransform, MatchJob,
        MatchOrder, MatchWeightMethod, MatchingRecord, MatrixDistance, MissingValuePolicy,
        NearestBirthDateSelection, NearestSelection, PairDistanceMatrix, PairWeight, PairWeightRow,
        PairWeightSet, PairWeightTable, PropensityDistancePreparation, PropensityEstimator,
        PropensityLink, PropensityMatchedOutcome, PropensityScoreConfig, PropensityScoreDistance,
        PropensityScoreEstimate, PropensityScoreOutputScale, RandomSelection, ReconstructedEpisode,
        ReconstructedMatchedPair, ReconstructedMatchingOptions, ReconstructedMatchingOutput,
        ReconstructedMatchingTier, ResidentAtIndexRecord, RoleIndexedRecord, Rounds, ScoreTable,
        SelectionStrategy, SubclassReferenceGroup, SubclassSummary, SubclassedUnits,
        SubclassificationConfig, SubclassificationOutcome, UnitRole, UnitWeightRow, UnitWeightSet,
        UnitWeightTable, VariableRatio, VectorTable, cross_validation_folds,
        estimate_propensity_and_match, match_weights_from_pairs, pair_weights_from_pairs,
        prepare_euclidean_distance_config, prepare_mahalanobis_distance_config,
        prepare_propensity_distance_config, reconstruct_case_control_pairs,
        subclassify_by_propensity_score_map, subclassify_with_set_aside_scores,
    };
    pub use crate::matching::{
        BalanceCategory, BalanceLevel, BalanceMode, FineBalance, FineBalanceOutcome, match_fine_balance,
    };
    pub use crate::matching::{
        BalanceMeasure, CardinalityLimits, CardinalityOutcome, CardinalityRequest, GeneticFit,
        GeneticLoss, GeneticMatchOptions, GeneticMatches, GeneticOutcome, GeneticProblem,
        GeneticSearch, LossRule, StratumReport, match_cardinality, pair_units,
    };
    pub use crate::matching::{
        CemBinning, CemKind, CemRule, CemStrata, CemVariable, cem_k2k_pairs, cem_strata, cem_subclasses,
    };
    pub use crate::matching::{
        FullMatchConfig, OptimalRequest, QuickMatchOptions, Retain, SeedMethod, match_full,
        match_optimal, quick_clusters, quick_match_subclasses,
    };
    pub use crate::role_transition::{AtRiskSpan, DefaultAtRiskRule, DefaultRiskSetPolicy, RiskSetPolicy};
    #[expect(
        deprecated,
        reason = "the deprecated items stay at their paths for one release"
    )]
    pub use crate::role_transition::{
        ExposedPerson, ExposureDensityControl, ExposureDensityOutcome, exposure_density_sets,
    };
    pub use crate::trials::{
        ControlReuse, PeriodDates, PeriodStrata, TrialColumns, TrialMatching, TrialMember,
        TrialOptions, TrialOutcome, TrialPanel, TrialPanelBuilder, TrialPool, TrialRecord, TrialResult,
        TrialView, expand_trial_columns, match_trials, matched_trial_columns, trial_seed,
    };
    pub use crate::types::{
        AgeLimitYears, BalanceDiagnostics, BalanceRecord, BalanceRecordBuilder, BalanceReport,
        BalanceReportOptions, BalanceThresholdSummary, BalanceThresholds, BaseRecord,
        BirthDateWindowDays, CategoricalBalance, CategoricalLevelBalance, CommonSupport,
        CommonSupportFailureReason, ConstraintReason, ControlIdx, CovariateRef, CovariateValue,
        DistanceCaliper, DistanceCaliperReason, EstimandDriftReason, ExclusionReason,
        InvalidCriteriaReason, MatchDiagnostics, MatchOutcome, MatchRatio, MatchedPair,
        MatchingCriteria, NumericBalance, NumericBalanceThresholdCheck, NumericBalanceTransform,
        RoleTransitionOptions, RoleTransitionRecord, SupplementalBalanceCovariates, TrimmedUnits,
        UniqueValueId, ValidatedMatchingCriteria,
    };
    pub use crate::types::{
        BalanceImprovement, BalanceSummary, GroupSampleSizes, LevelImprovement, NumericImprovement,
        PairDistance, SampleSizeTable,
    };
    #[expect(
        deprecated,
        reason = "the deprecated items stay at their paths for one release"
    )]
    pub use crate::spec::{MatchSpec, SpecInput, SpecOutput, run_spec};
}
pub(crate) use engine::*;

// The types of other epistat crates that the public items name, so a
// caller needs no second dependency, and no second version of one. Wrapped
// errors keep their crate's name.
pub use epistat_causal::Error as CausalError;
pub use epistat_core::{
    Bootstrap, CaseWeights, Classify, Codes, ErrorKind, Estimand, InputError, Interval, Level,
    Panel, Seed,
};
pub use epistat_epi::Error as EpiError;
pub use epistat_glm::{Error as GlmError, Multinom};
pub use epistat_inference::{Error as InferenceError, pooling::Pooled};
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

/// The names a first match needs: the table door and its outcome, the
/// risk-set and treatment modules, the constraints, the seed, the result,
/// balance and the estimand.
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
    pub use crate::{
        Balance, BalanceOptions, BinaryDifference, Caliper, CaliperMissing, Constraint, Day,
        IdOrder, MatchGroups, Matched, Outcome, Role, Seed, Thresholds, Unmatched, risk_set,
        treatment,
    };
    pub use epistat_core::Estimand;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
