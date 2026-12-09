//! Treatment-group matching: units treated at baseline matched to untreated
//! ones, as `matchit()` does it.
//!
//! [`match_groups`] takes a [`TreatmentData`] and [`Options`], which
//! [`MatchGroups`](crate::MatchGroups) fills from the columns of a table. The method's
//! options sit in its own variant of [`Method`], so an option of one method
//! cannot be given to another. The focal group follows the estimand: the
//! treated for the ATT, the untreated for the ATC, and every unit for the
//! ATE where the method allows it. The two groups are never swapped by hand.
//!
//! The defaults are `matchit()`'s:
//!
//! | option | default | `matchit()` |
//! |---|---|---|
//! | method | [`Method::Nearest`] | `method = "nearest"` |
//! | ratio | 1 | `ratio = 1` |
//! | replace | false | `replace = FALSE` |
//! | caliper | none; [`Caliper::Sd`] or [`Caliper::Units`] when given | `caliper = NULL`, `std.caliper = TRUE` |
//! | `m_order` | largest score first, smallest under the ATC; data order for a covariate distance | `m.order = NULL` |
//! | distance | [`Distance::Propensity`], logistic, probability scale | `distance = "glm"`, `link = "logit"` |
//! | covariates | every numeric and categorical column | `treat ~ .` |
//! | estimand | none: [`Options::new`] takes it | `estimand = "ATT"` |
//! | seed | none; required exactly when something draws | `set.seed()` before the call |
//! | subclasses | 6 | `subclass = 6` |
//! | full matching controls | 0 to no limit | `min.controls = 0`, `max.controls = Inf` |
//! | discard, reestimate | none, false | `discard = "none"`, `reestimate = FALSE` |
//! | sampling weights | none; [`TreatmentDataBuilder::sampling_weights`](crate::TreatmentDataBuilder::sampling_weights) | `s.weights = NULL` |
//! | genetic search | a population of 100, 100 generations, stop after 4 without improvement | `pop.size = 100`, `max.generations = 100`, `wait.generations = 4` |
//! | cardinality | ratio 1, tolerance 0.05 standard deviations, 120 seconds a stratum | `ratio = 1`, `tols = .05`, `std.tols = TRUE`, `time = 120` |
//! | k:k pairs | Mahalanobis distance, data order | `k2k.method = "mahalanobis"` |
//!
//! Which estimands each method takes, and which draw at random:
//!
//! | method | `matchit()` | estimands | draws |
//! |---|---|---|---|
//! | [`Nearest`] | `"nearest"` | ATT, ATC | with [`Order::Random`] |
//! | [`Optimal`] | `"optimal"` | ATT, ATC | no |
//! | [`Full`] | `"full"` | ATT, ATC, ATE | no |
//! | [`Quick`] | `"quick"` | ATT, ATC, ATE | no |
//! | [`Genetic`] | `"genetic"` | ATT | with a population or bootstrapped p-values |
//! | [`Subclass`] | `"subclass"` | ATT, ATC, ATE | no |
//! | [`Method::Exact`] | `"exact"` | ATT, ATC, ATE | no |
//! | [`Cem`] | `"cem"` | ATT, ATC, ATE; ATT, ATC with [`K2k`] | k:k pairs in a random order or without a distance |
//! | [`Cardinality`] | `"cardinality"` | ATT, ATC, ATE | no |
//! | [`RandomEligible`] | none | ATT, ATC | always |
//!
//! A propensity model draws too when it is fitted by
//! [`PsModel::ElasticNetCv`], whose folds are drawn. A seed given when
//! nothing draws is refused, as are draws without one. The result's
//! weights are those of the estimand: for pairs a focal unit weighs 1 and a
//! matched unit the sum of 1/m over the focal units it serves, m their
//! numbers of matches; for subclasses and strata the subclass weights of
//! `matchit()`, with the shares of treated units weighted by the sampling
//! weights when there are any; for cardinality matching the weights of the
//! selection.
//!
//! The options are turned into the crate's internal description of a match
//! and run by the matcher of the method.

mod run;

use std::collections::BTreeMap;
use std::time::Duration;

use epistat_core::{Seed, Solver};
use serde::{Deserialize, Serialize};

pub use crate::matching::{BalanceMode, FineBalance};
pub use crate::named_constraints::Caliper;
use crate::named_constraints::Rule;
use crate::spec::{
    AssignmentSpec, BinRuleSpec, BinningSpec, CardinalitySpec, CovarianceSpec, CovariatesSpec,
    DiscardSpec, DistanceSpec, EstimatorSpec, FitFuncSpec, GeneticSpec, K2kSpec, LambdaSpec,
    LinkSpec, LossSpec, MatchMethod, MatchSpec, NearestSpec, OrderSpec, QuickSpec, ReferenceSpec,
    ScaleSpec, StdCaliperEach, StdCaliperSpec, SubclassSpec, TransformSpec, VariableRatioSpec,
};
use crate::types::Estimand;
use crate::{CaliperMissing, Constraint, Error, Matched, SeedMethod, TreatmentData};
use crate::{OnMissing, views::ExactMissing};

/// Matches the treated and untreated units of `data`, as `matchit()` does.
///
/// Every focal unit is in the result: in a matched set or subclass, or in
/// [`Matched::unmatched`] with a reason.
///
/// ```
/// use epistat_core::Estimand;
/// use epistat_matching::treatment::{self, Caliper, Method, Nearest};
/// use epistat_matching::{MatchRole, TreatmentData};
///
/// let ids: Vec<String> = (1..=12).map(|i| format!("u{i}")).collect();
/// let treat = [true, true, true, true, false, false, false, false, false, false, false, false];
/// let age = [30.0, 42.0, 25.0, 51.0, 28.0, 33.0, 45.0, 22.0, 39.0, 60.0, 31.0, 48.0];
/// let income = [1.0, 0.0, 2.5, 3.0, 1.5, 0.5, 2.0, 0.0, 1.0, 3.5, 2.0, 0.5];
/// let data = TreatmentData::builder(&ids, &treat)
///     .numeric("age", &age[..])
///     .numeric("income", &income[..])
///     .build()?;
///
/// // matchit(treat ~ age + income, data): 1:1 nearest neighbour on a
/// // logistic propensity score, for the ATT, without replacement.
/// let m = treatment::match_groups(&data, &treatment::Options::new(Estimand::Att))?;
/// assert_eq!((m.n_sets(), m.focal_role()), (4, MatchRole::Treated));
/// assert_eq!(m.distance().map(<[f64]>::len), Some(12));
/// println!("{m}");
///
/// // matchit(..., ratio = 2, replace = TRUE, caliper = 0.5, estimand = "ATC"):
/// // the untreated are focal and take treated units.
/// let atc = treatment::match_groups(
///     &data,
///     &treatment::Options {
///         method: Nearest::new().ratio(2).replace(true).caliper(Caliper::Sd(0.5)).into(),
///         estimand: Estimand::Atc,
///         ..treatment::Options::new(Estimand::Att)
///     },
/// )?;
/// assert_eq!(atc.focal_role(), MatchRole::Control);
/// assert_eq!(atc.n_sets() + atc.unmatched().len(), 8);
/// # Ok::<(), epistat_matching::Error>(())
/// ```
///
/// # Errors
///
/// The refusals of [`Options::check`]; then, when the options meet the
/// data, a group without units ([`Error::EmptyGroup`]), a column the options
/// name that the data do not have ([`Error::UnknownColumn`]) or that is of
/// another kind ([`Error::WrongColumnKind`]), a null in an exact key
/// ([`Error::NullKey`]), a caliper column with no value in one group
/// (`Error::Option` for `constraints`), a score column with a null
/// (`Error::Option` for `distance`), and the failures of the propensity
/// model and of the method. A focal unit without a match is not an error.
pub fn match_groups(data: &TreatmentData, options: &Options) -> Result<Matched, Error> {
    Plan::new(options.clone())?.run(data)
}

/// Options checked once, to be run on several data sets: bootstrap samples
/// or imputations.
#[derive(Clone, Debug)]
pub struct Plan {
    options: Options,
}

impl Plan {
    /// Checks the options; see [`Options::check`].
    ///
    /// # Errors
    ///
    /// The refusals of [`Options::check`].
    pub fn new(options: Options) -> Result<Self, Error> {
        options.check()?;
        Ok(Self { options })
    }

    /// The checked options.
    #[must_use]
    pub const fn options(&self) -> &Options {
        &self.options
    }

    /// Matches the groups of `data`; see [`match_groups`].
    ///
    /// # Errors
    ///
    /// The refusals of [`match_groups`] that need the data.
    pub fn run(&self, data: &TreatmentData) -> Result<Matched, Error> {
        run::run(data, &self.options)
    }
}

/// The engine's options of treatment-group matching, which
/// [`MatchGroups`](crate::MatchGroups) fills from a table. Start from
/// [`Options::new`] with the estimand and write the ones that differ from
/// `matchit()`'s defaults.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    /// The method, with the options only it reads. Default: 1:1 nearest
    /// neighbour without replacement.
    #[serde(default)]
    pub method: Method,
    /// The distance between units. Default: a logistic propensity score on
    /// the probability scale.
    #[serde(default)]
    pub distance: Distance,
    /// The columns the distance, or the exact and CEM methods, read.
    /// Default: every numeric and categorical column of the data.
    #[serde(default)]
    pub covariates: Covariates,
    /// The effect the match targets, which sets the focal group and the
    /// weights. It has no default.
    pub estimand: Estimand,
    /// Rules every matched pair must satisfy: exact keys and calipers on
    /// columns. Default: none.
    #[serde(default)]
    pub constraints: Vec<Constraint>,
    /// Leave out the units outside the common support of the score before
    /// matching, `discard` and `reestimate`. Default: none.
    #[serde(default)]
    pub discard: Option<Discard>,
    /// The seed of the draws: required when something draws at random
    /// ([`Method::draws`]) and refused otherwise.
    #[serde(default)]
    pub seed: Option<Seed>,
}

impl Options {
    /// The options of `matchit()`'s defaults for `estimand`.
    #[must_use]
    pub fn new(estimand: Estimand) -> Self {
        Self {
            method: Method::default(),
            distance: Distance::default(),
            covariates: Covariates::All,
            estimand,
            constraints: Vec::new(),
            discard: None,
            seed: None,
        }
    }
}

/// `discard` and `reestimate` of `matchit()`: the units whose score lies
/// outside the range of the other group's scores are left out before the
/// match and listed as [`Unmatched::Discarded`](crate::Unmatched::Discarded).
/// Needs a score distance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Discard {
    /// The group whose units outside the other's range are left out.
    pub group: DiscardGroup,
    /// Fit the propensity model again on the units that remain and match on
    /// the new scores, `reestimate = TRUE`. Needs a propensity score.
    #[serde(default)]
    pub reestimate: bool,
}

impl Discard {
    /// Leave out the units of `group` outside the common support, without
    /// a second fit.
    #[must_use]
    pub const fn group(group: DiscardGroup) -> Self {
        Self {
            group,
            reestimate: false,
        }
    }

    /// The same, with the propensity model fitted again on the units that
    /// remain.
    #[must_use]
    pub const fn reestimated(self) -> Self {
        Self {
            reestimate: true,
            ..self
        }
    }
}

/// Which units `discard` leaves out. The groups are the treated and the
/// untreated whatever the estimand, as in `matchit()`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscardGroup {
    /// Treated units outside the untreated units' range, `"treated"`.
    Treated,
    /// Untreated units outside the treated units' range, `"control"`.
    Control,
    /// Both, `"both"`.
    Both,
}

/// The matching method, each with the options it reads.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", from = "forms::MethodForm")]
pub enum Method {
    /// Nearest neighbour matching, `matchit(method = "nearest")`.
    Nearest(Nearest),
    /// Pairs that minimise the total distance, `method = "optimal"`.
    Optimal(Optimal),
    /// Optimal full matching, `method = "full"`.
    Full(Full),
    /// Generalised full matching, `method = "quick"`.
    Quick(Quick),
    /// Nearest neighbour matching on a distance whose covariate weights are
    /// searched for balance, `method = "genetic"`.
    Genetic(Genetic),
    /// Subclasses of the score, `method = "subclass"`.
    Subclass(Subclass),
    /// Strata of the covariates' values, `method = "exact"`. Every covariate
    /// must be categorical.
    Exact,
    /// Coarsened exact matching, `method = "cem"`.
    Cem(Cem),
    /// The largest subset whose covariate means are balanced within
    /// tolerances, `method = "cardinality"`, and profile matching.
    Cardinality(Cardinality),
    /// A control drawn at random among the eligible for each focal unit.
    /// Not a `matchit()` method: the fixed-group design of a register
    /// study, such as a sibling or birth-cohort comparison, with the
    /// constraints deciding who is eligible.
    RandomEligible(RandomEligible),
}

impl Default for Method {
    fn default() -> Self {
        Self::Nearest(Nearest::default())
    }
}

impl Method {
    /// The method's name as `matchit()`'s `method` spells it, and
    /// `"random_eligible"`.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Nearest(_) => "nearest",
            Self::Optimal(_) => "optimal",
            Self::Full(_) => "full",
            Self::Quick(_) => "quick",
            Self::Genetic(_) => "genetic",
            Self::Subclass(_) => "subclass",
            Self::Exact => "exact",
            Self::Cem(_) => "cem",
            Self::Cardinality(_) => "cardinality",
            Self::RandomEligible(_) => "random_eligible",
        }
    }

    /// Whether the method draws at random with these options: nearest
    /// neighbour matching in a random order, genetic matching with a
    /// population or bootstrapped p-values, k:k pairing within CEM's strata
    /// in a random order or without a distance, and random choice among the
    /// eligible. The distance may draw as well; see [`Options::draws`].
    #[must_use]
    pub const fn draws(&self) -> bool {
        match self {
            Self::Nearest(nearest) => matches!(nearest.m_order, Some(Order::Random)),
            Self::Genetic(genetic) => {
                genetic.population > 0
                    || matches!(genetic.loss, Loss::PValues(PValues { nboots, .. }) if nboots > 0)
            }
            Self::Cem(Cem { k2k: Some(k2k), .. }) => {
                matches!(k2k.distance, Distance::None) || matches!(k2k.m_order, Some(Order::Random))
            }
            Self::RandomEligible(_) => true,
            _ => false,
        }
    }

    /// The estimands the method targets.
    #[must_use]
    pub const fn estimands(&self) -> &'static [Estimand] {
        match self {
            Self::Genetic(_) => &[Estimand::Att],
            Self::Cem(Cem { k2k: Some(_), .. })
            | Self::Nearest(_)
            | Self::Optimal(_)
            | Self::RandomEligible(_) => &[Estimand::Att, Estimand::Atc],
            Self::Full(_)
            | Self::Quick(_)
            | Self::Subclass(_)
            | Self::Exact
            | Self::Cem(_)
            | Self::Cardinality(_) => &[Estimand::Att, Estimand::Atc, Estimand::Ate],
        }
    }

    /// Whether the method matches units of one group to the other's (pairs,
    /// or full matching's subclasses), so that the untreated are passed as
    /// the first group under the ATC.
    const fn focal_first(&self) -> bool {
        matches!(
            self,
            Self::Nearest(_)
                | Self::Optimal(_)
                | Self::Full(_)
                | Self::Genetic(_)
                | Self::RandomEligible(_)
                | Self::Cem(Cem { k2k: Some(_), .. })
        )
    }
}

/// `matchit(method = "nearest")`: each focal unit, in the order of
/// `m_order`, takes the nearest units of the other group.
///
/// A specification: [`Nearest::new`] has `matchit()`'s defaults, and a
/// setter named after each argument changes one.
///
/// ```
/// use epistat_matching::Caliper;
/// use epistat_matching::treatment::Nearest;
///
/// // matchit(method = "nearest", ratio = 2, replace = TRUE, caliper = 0.2)
/// let nearest = Nearest::new().ratio(2).replace(true).caliper(Caliper::Sd(0.2));
/// assert_eq!(nearest.get_ratio(), 2);
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Nearest {
    ratio: usize,
    replace: bool,
    caliper: Option<Caliper>,
    m_order: Option<Order>,
    variable_ratio: Option<VariableRatio>,
    mahvars: Option<Vec<String>>,
    assignment: Option<Assignment>,
}

impl Default for Nearest {
    fn default() -> Self {
        Self {
            ratio: 1,
            replace: false,
            caliper: None,
            m_order: None,
            variable_ratio: None,
            mahvars: None,
            assignment: None,
        }
    }
}

impl Nearest {
    /// Nearest neighbour matching with `matchit()`'s defaults: one unit of
    /// the other group per focal unit, without replacement or caliper.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Units of the other group per focal unit. Default 1. Follows R's
    /// `ratio`.
    #[must_use]
    pub const fn ratio(mut self, ratio: usize) -> Self {
        self.ratio = ratio;
        self
    }

    /// Whether a unit of the other group may serve several focal units.
    /// Default false. Follows R's `replace`.
    #[must_use]
    pub const fn replace(mut self, replace: bool) -> Self {
        self.replace = replace;
        self
    }

    /// The widest distance of a pair, with its unit. Unset by default.
    /// Follows R's `caliper` and `std.caliper`.
    #[must_use]
    pub fn caliper(mut self, caliper: Caliper) -> Self {
        self.caliper = Some(caliper);
        self
    }

    /// The order the focal units take their matches in. Unset, the largest
    /// score first (the smallest under the ATC) for a score distance, the
    /// data order for a covariate distance. Follows R's `m.order`.
    #[must_use]
    pub const fn m_order(mut self, order: Order) -> Self {
        self.m_order = Some(order);
        self
    }

    /// A number of matches that varies between focal units around a mean.
    /// Needs a score distance and the ratio left at 1. Unset by default.
    /// Follows R's `ratio` with `min.controls` and `max.controls`.
    #[must_use]
    pub const fn variable_ratio(mut self, variable_ratio: VariableRatio) -> Self {
        self.variable_ratio = Some(variable_ratio);
        self
    }

    /// Rank the other group by the Mahalanobis distance of these columns,
    /// with the score distance used only for the caliper and the order.
    /// Unset by default. Follows R's `mahvars`.
    #[must_use]
    pub fn mahvars(mut self, columns: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.mahvars = Some(columns.into_iter().map(Into::into).collect());
        self
    }

    /// How the focal units share the other group when each takes several.
    /// Unset, rounds: each focal unit takes its first match before any
    /// takes a second, as `matchit()`. No R argument: an epistat option.
    #[must_use]
    pub const fn assignment(mut self, assignment: Assignment) -> Self {
        self.assignment = Some(assignment);
        self
    }

    /// The value of [`ratio`](Self::ratio).
    #[must_use]
    pub const fn get_ratio(&self) -> usize {
        self.ratio
    }

    /// The value of [`replace`](Self::replace).
    #[must_use]
    pub const fn get_replace(&self) -> bool {
        self.replace
    }

    /// The value of [`caliper`](Self::caliper), `None` when unset.
    #[must_use]
    pub const fn get_caliper(&self) -> Option<&Caliper> {
        self.caliper.as_ref()
    }

    /// The value of [`m_order`](Self::m_order), `None` when unset.
    #[must_use]
    pub const fn get_m_order(&self) -> Option<Order> {
        self.m_order
    }

    /// The value of [`variable_ratio`](Self::variable_ratio), `None` when
    /// unset.
    #[must_use]
    pub const fn get_variable_ratio(&self) -> Option<&VariableRatio> {
        self.variable_ratio.as_ref()
    }

    /// The value of [`mahvars`](Self::mahvars), `None` when unset.
    #[must_use]
    pub fn get_mahvars(&self) -> Option<&[String]> {
        self.mahvars.as_deref()
    }

    /// The value of [`assignment`](Self::assignment), `None` when unset.
    #[must_use]
    pub const fn get_assignment(&self) -> Option<Assignment> {
        self.assignment
    }
}

impl From<Nearest> for Method {
    fn from(nearest: Nearest) -> Self {
        Self::Nearest(nearest)
    }
}

/// A variable number of matches per focal unit, as `matchit()` sets it from
/// `ratio`, `min.controls` and `max.controls`: units with scores in the
/// thick of the other group's take more.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariableRatio {
    /// The mean number of matches per focal unit, above 1: `ratio`.
    pub mean: f64,
    /// The fewest matches of a focal unit, at least 1 and below the mean:
    /// `min.controls`.
    pub min: usize,
    /// The most matches of a focal unit, above the mean: `max.controls`.
    pub max: usize,
}

/// How focal units that each take several matches share the other group.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Assignment {
    /// Each focal unit takes all its matches before the next starts.
    Sequential,
    /// Every focal unit takes a first match before any takes a second, as
    /// `matchit()` does.
    Rounds,
}

/// `m.order` of nearest neighbour matching.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Order {
    /// Largest score first. Needs a score distance.
    Largest,
    /// Smallest score first. Needs a score distance.
    Smallest,
    /// The order of the rows.
    Data,
    /// An order drawn from the seed.
    Random,
    /// The closest pair first, over all focal units. Without replacement.
    Closest,
    /// The farthest unit's closest pair first. Without replacement.
    Farthest,
}

/// `matchit(method = "optimal")`: the pairs of least total distance.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Optimal {
    /// Units of the other group per focal unit. Default 1.
    pub ratio: usize,
    /// Fine, near-fine or refined balance on categorical columns, as
    /// `rcbalance` and `designmatch` give it: the matched units of the other
    /// group have the focal group's counts in each category, or come as
    /// close as they can, before the distance is minimised. The columns
    /// must be categorical and have no nulls. Default none.
    pub fine_balance: Option<FineBalance>,
}

impl Default for Optimal {
    fn default() -> Self {
        Self {
            ratio: 1,
            fine_balance: None,
        }
    }
}

/// `matchit(method = "full")`: subclasses of one focal unit and several of
/// the other group, or the reverse, of least total distance, with the
/// limits of `optmatch::fullmatch()`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Full {
    /// Fewest units of the other group per focal unit in a subclass,
    /// `min.controls`. Below 1 a subclass may have several focal units.
    /// Default 0.
    pub min_controls: f64,
    /// Most units of the other group per focal unit, `max.controls`.
    /// Default none.
    pub max_controls: Option<f64>,
    /// The fraction of the other group (positive) or of the focal group
    /// (negative) to leave out, `omit.fraction`. Not with `mean_controls`.
    pub omit_fraction: Option<f64>,
    /// The mean number of the other group's units per focal unit,
    /// `mean.controls`. Not with `omit_fraction`.
    pub mean_controls: Option<f64>,
    /// The widest distance within a subclass. Default none.
    pub caliper: Option<Caliper>,
}

impl Default for Full {
    fn default() -> Self {
        Self {
            min_controls: 0.0,
            max_controls: None,
            omit_fraction: None,
            mean_controls: None,
            caliper: None,
        }
    }
}

/// `matchit(method = "quick")`: generalised full matching, subclasses of
/// small total distance found fast.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Quick {
    /// Fewest treated units in a subclass. Default 1.
    pub min_treated: usize,
    /// Fewest untreated units in a subclass. Default 1.
    pub min_controls: usize,
    /// Fewest units in a subclass. Default: the two minimums together.
    pub size: Option<usize>,
    /// The order in which units are tried as the seeds of subclasses, as
    /// `quickmatch`'s `seed_method`. It draws nothing.
    pub seed_method: SeedMethod,
}

impl Default for Quick {
    fn default() -> Self {
        let spec = QuickSpec::default();
        Self {
            min_treated: spec.min_cases,
            min_controls: spec.min_controls,
            size: spec.size,
            seed_method: spec.seed_method,
        }
    }
}

/// `matchit(method = "genetic")`: nearest neighbour matching on a weighted
/// distance of the covariates, and of the score when the distance is one,
/// whose weights a genetic search chooses for the best balance, as
/// `Matching::GenMatch()` does. The search draws from the seed.
///
/// Its draws are this crate's, so the weights it finds are not R's; the
/// match for given weights is. A population of 0 evaluates the starting
/// weights, all 1, and draws nothing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Genetic {
    /// Units of the other group per focal unit. Default 1.
    pub ratio: usize,
    /// Let a unit of the other group serve several focal units. Default
    /// false.
    pub replace: bool,
    /// The widest difference of the score in a pair. Needs a score distance.
    /// Default none.
    pub caliper: Option<Caliper>,
    /// The order the focal units take their matches in: largest, smallest
    /// (with a score) or data. Default: largest with a score, the data
    /// order without one.
    pub m_order: Option<Order>,
    /// Sets of weights per generation, `pop.size`. 0 evaluates the
    /// starting weights only; 1 is refused. Default 100.
    pub population: usize,
    /// Generations to run, `max.generations`; it binds only with
    /// `hard_generation_limit`. Default 100.
    pub max_generations: usize,
    /// Generations without improvement after which the search stops,
    /// `wait.generations`. Default 4.
    pub wait_generations: usize,
    /// Stop at `max_generations`, `hard.generation.limit`. Default false.
    pub hard_generation_limit: bool,
    /// The balance the search maximises, `fit.func` and `loss`. Default:
    /// the p-values of t-tests and Kolmogorov-Smirnov tests, sorted.
    pub loss: Loss,
}

impl Default for Genetic {
    fn default() -> Self {
        let spec = crate::spec::GeneticSpec::default();
        Self {
            ratio: 1,
            replace: false,
            caliper: None,
            m_order: None,
            population: spec.pop_size,
            max_generations: spec.max_generations,
            wait_generations: spec.wait_generations,
            hard_generation_limit: spec.hard_generation_limit,
            loss: Loss::default(),
        }
    }
}

/// The balance genetic matching maximises, `fit.func` of `GenMatch()`.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", from = "forms::LossForm")]
pub enum Loss {
    /// The p-values of tests of every covariate, `"pvals"`, to be made
    /// large.
    PValues(PValues),
    /// The mean over covariates of the mean distance between the empirical
    /// quantile functions, `"qqmean.mean"`, to be made small.
    QqMeanMean,
    /// The mean distances of every covariate, largest first, `"qqmean.max"`.
    QqMeanMax,
    /// The mean over covariates of the largest distance, `"qqmax.mean"`.
    QqMaxMean,
    /// The largest distances of every covariate, largest first, `"qqmax.max"`.
    QqMaxMax,
    /// The median over covariates of the median distance,
    /// `"qqmedian.median"`.
    QqMedianMedian,
    /// The median distances of every covariate, largest first,
    /// `"qqmedian.max"`.
    QqMedianMax,
}

impl Default for Loss {
    fn default() -> Self {
        Self::PValues(PValues::default())
    }
}

/// The tests of [`Loss::PValues`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PValues {
    /// Compare the smallest p-value only, `loss = "min"`; otherwise all of
    /// them, smallest first. Default false.
    pub smallest_only: bool,
    /// A Kolmogorov-Smirnov test of each covariate besides the t-test,
    /// `ks`. Default true.
    pub ks: bool,
    /// Paired t-tests, `paired`; Welch's tests when false. Default true.
    pub paired: bool,
    /// Bootstrap replicates of the Kolmogorov-Smirnov p-value, `nboots`;
    /// they draw from the seed. Default 0, the exact or asymptotic p-value.
    pub nboots: usize,
}

impl Default for PValues {
    fn default() -> Self {
        let spec = crate::spec::GeneticSpec::default();
        Self {
            smallest_only: false,
            ks: spec.ks,
            paired: spec.paired,
            nboots: spec.nboots,
        }
    }
}

/// `matchit(method = "cardinality")`: the largest subset of units whose
/// covariate means differ between the groups by at most the tolerances,
/// found by an integer program, and, without a ratio or for the ATE,
/// profile matching to a target mean. Every covariate is balanced as
/// indicator columns, one per level of a categorical covariate. The search
/// draws nothing.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Cardinality {
    /// Units of the untreated per treated unit in the subset, `ratio`.
    /// `None` is profile matching, `ratio = NA`. Default 1.
    pub ratio: Option<f64>,
    /// The tolerance of the difference in means, one for every covariate
    /// column or one per column in the order of the encoded columns,
    /// `tols` and `std.tols`. Default 0.05 standard deviations.
    pub tols: Vec<Tolerance>,
    /// Pair the selected units by optimal matching on the Mahalanobis
    /// distance of these columns, `mahvars`. Needs a whole-number ratio.
    /// Default none.
    pub mahvars: Option<Vec<String>>,
    /// The limits of the search in each exact stratum.
    pub limits: SolverLimits,
    /// What a search stopped by a limit gives: an error with the subset
    /// inside by default, the best subset found with
    /// [`Solver::AcceptLimitReached`], as `matchit()` returns it with a
    /// warning.
    pub solver: Solver,
}

impl Default for Cardinality {
    fn default() -> Self {
        Self {
            ratio: Some(1.0),
            tols: vec![Tolerance::Sd(0.05)],
            mahvars: None,
            limits: SolverLimits::default(),
            solver: Solver::Error,
        }
    }
}

/// A tolerance of cardinality matching with its unit.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Tolerance {
    /// In standard deviations of the column, `std.tols = TRUE`.
    Sd(f64),
    /// In the units of the column, `std.tols = FALSE`.
    Units(f64),
}

/// The limits of cardinality matching's search in each exact stratum. A
/// search stopped by a limit is refused unless [`Cardinality::solver`] is
/// [`Solver::AcceptLimitReached`]; it then gives the best subset it found,
/// and [`Matched::method_report`](crate::Matched::method_report) says whether
/// each stratum was solved to the optimum. The time limit makes the result
/// depend on the speed of the machine; the node limit does not.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SolverLimits {
    /// The time per stratum, R's `time` in seconds. `None` for no limit.
    /// Default 120 seconds, as `matchit()`.
    pub time_limit: Option<Duration>,
    /// Relaxations solved per stratum. `None` for no limit, the default.
    pub node_limit: Option<u64>,
}

impl Default for SolverLimits {
    fn default() -> Self {
        let spec = crate::spec::CardinalitySpec::default();
        Self {
            time_limit: spec.time.and_then(|time| Duration::try_from_secs_f64(time).ok()),
            node_limit: spec.nodes,
        }
    }
}

/// `matchit(method = "subclass")`: subclasses cut at the quantiles of the
/// score.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Subclass {
    /// The number of subclasses, `subclass`. Default 6.
    pub n: usize,
    /// Fewest units of each group in a subclass, `min.n`. Default 1.
    pub min_n: usize,
    /// The group whose scores give the cut points. Default: the focal
    /// group, every unit under the ATE.
    pub reference: Option<Reference>,
}

impl Default for Subclass {
    fn default() -> Self {
        let spec = SubclassSpec::default();
        Self {
            n: spec.n,
            min_n: spec.min_n,
            reference: None,
        }
    }
}

/// The group whose scores give the subclass cut points.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Reference {
    /// The treated.
    Treated,
    /// The untreated.
    Control,
    /// Both groups.
    Pooled,
}

/// `matchit(method = "cem")`: strata of the covariates coarsened into
/// bins. A numeric covariate not named in `cutpoints` is cut by Sturges'
/// rule and a categorical one is taken as it is, as `matchit()` does.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Cem {
    /// How each named numeric covariate is cut, `cutpoints`.
    pub cutpoints: Vec<(String, Bins)>,
    /// Values of a categorical covariate that count as one, `grouping`.
    pub grouping: Vec<(String, Vec<Vec<String>>)>,
    /// Pair the units of each stratum one to one, `k2k = TRUE`, so the
    /// result is pairs of weight 1. Default none.
    pub k2k: Option<K2k>,
}

/// The pairing within the strata of coarsened exact matching, `k2k`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct K2k {
    /// The distance that pairs the units of a stratum, `k2k.method`.
    /// [`Distance::None`] pairs
    /// them in an order drawn from the seed, `k2k.method = NULL`. Default
    /// the Mahalanobis distance of the covariates, as `matchit()`.
    pub distance: Distance,
    /// The order the focal units take their match in: data, random,
    /// closest or farthest. Default the data order.
    pub m_order: Option<Order>,
}

impl Default for K2k {
    fn default() -> Self {
        Self {
            distance: Distance::Mahalanobis(Mahalanobis::default()),
            m_order: None,
        }
    }
}

/// How coarsened exact matching cuts a numeric covariate.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Bins {
    /// Sturges' number of bins of equal width.
    Sturges,
    /// Freedman and Diaconis' number of bins.
    FreedmanDiaconis,
    /// Scott's number of bins.
    Scott,
    /// This many bins of equal width.
    Count(usize),
    /// These cut points; a value on one goes to the bin above.
    Cutpoints(Vec<f64>),
    /// This many groups of equal share, cut at quantiles.
    Quantiles(usize),
    /// No coarsening: units must share the value.
    Exact,
}

/// A control drawn at random among the eligible for each focal unit, in
/// the order of the rows: the fixed-group matching of a register study.
/// Not a `matchit()` method.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RandomEligible {
    /// Units of the other group per focal unit. Default 1.
    pub ratio: usize,
    /// Let a unit of the other group serve several focal units. Default
    /// false.
    pub replace: bool,
}

impl Default for RandomEligible {
    fn default() -> Self {
        Self {
            ratio: 1,
            replace: false,
        }
    }
}

/// The distance between two units.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", from = "forms::DistanceForm")]
pub enum Distance {
    /// The difference of propensity scores fitted from the covariates,
    /// `distance = "glm"` and the other models of [`PsModel`].
    Propensity(Propensity),
    /// The Mahalanobis distance of the covariates, `distance =
    /// "mahalanobis"`.
    Mahalanobis(Mahalanobis),
    /// Rosenbaum's rank-based Mahalanobis distance, `distance =
    /// "robust_mahalanobis"`: the Mahalanobis distance of the covariates'
    /// ranks with the covariance of the whole sample, its diagonal adjusted
    /// for ties.
    RobustMahalanobis,
    /// The Euclidean distance of the covariates, `distance = "euclidean"`,
    /// or of the covariates scaled by their pooled within-group standard
    /// deviations, `"scaled_euclidean"`.
    Euclidean {
        /// Scale each covariate first.
        scaled: bool,
    },
    /// The difference of a numeric column of the data, `distance` given as
    /// a vector.
    Score {
        /// The column.
        column: String,
    },
    /// A distance for every treated and untreated pair, `distance` given as
    /// a matrix. Nearest neighbour, optimal and full matching and CEM's k:k
    /// pairing read it.
    Matrix(PairDistances),
    /// No distance: exact matching, coarsened exact matching, cardinality
    /// matching and random choice among the eligible.
    None,
}

impl Default for Distance {
    fn default() -> Self {
        Self::Propensity(Propensity::default())
    }
}

impl Distance {
    /// Whether the distance is one score per unit.
    const fn is_score(&self) -> bool {
        matches!(self, Self::Propensity(_) | Self::Score { .. })
    }

    /// Whether the distance is computed from the covariates' values.
    const fn is_covariate(&self) -> bool {
        matches!(
            self,
            Self::Mahalanobis(_) | Self::RobustMahalanobis | Self::Euclidean { .. }
        )
    }
}

/// The Mahalanobis distance of the covariates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Mahalanobis {
    /// The covariance matrix. Default the pooled within-group covariance,
    /// as `matchit()`.
    pub covariance: Covariance,
}

/// The covariance matrix of a Mahalanobis distance.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Covariance {
    /// The covariance of the covariates centred on their group means, over
    /// the units less two, as `matchit()`.
    #[default]
    Pooled,
    /// The mean of the two groups' covariance matrices.
    GroupMean,
    /// The covariance of the whole sample, ignoring the groups.
    Sample,
}

/// A distance for every treated and untreated pair, as `matchit()` takes
/// `distance` given as a matrix with a row per treated and a column per
/// untreated unit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairDistances {
    /// One row per treated unit, in the order of the data's rows, each with
    /// one entry per untreated unit, in the same order. An entry is a
    /// finite distance of 0 or more, or `None` to forbid the pair, as an
    /// infinite entry does in R.
    pub rows: Vec<Vec<Option<f64>>>,
}

/// A propensity score fitted from the covariates.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Propensity {
    /// How the model is fitted, `distance`. Default a generalised linear
    /// model, `"glm"`.
    pub model: PsModel,
    /// The link, `link`. Default logit.
    pub link: Link,
    /// The scale the score is compared on. Default the probability.
    pub scale: Scale,
}

/// How a propensity model is fitted.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", from = "forms::PsModelForm")]
pub enum PsModel {
    /// A generalised linear model with no penalty, R's `glm()`,
    /// `distance = "glm"`.
    #[default]
    Glm,
    /// A penalised logistic model at the given penalty, as `glmnet()` with
    /// one `lambda`. Logit link only.
    ElasticNet {
        /// The mixing of the lasso and ridge penalties, `glmnet()`'s
        /// `alpha`: 1 the lasso, 0 ridge.
        mixing: f64,
        /// The strength of the penalty.
        lambda: f64,
        /// Scale the columns to unit standard deviation before the fit, as
        /// `glmnet()` does by default.
        #[serde(default = "yes")]
        standardise: bool,
    },
    /// A penalised logistic model with the penalty chosen by
    /// cross-validation, `distance = "lasso"`, `"ridge"` or `"elasticnet"`,
    /// as `cv.glmnet()`. The folds are drawn from the seed. Logit link only.
    ElasticNetCv {
        /// The mixing of the lasso and ridge penalties, `glmnet()`'s
        /// `alpha`: 1 for `"lasso"`, 0
        /// for `"ridge"`, 0.5 for `"elasticnet"`.
        mixing: f64,
        /// The folds, at least 3. Default 10.
        #[serde(default = "ten")]
        folds: usize,
        /// The penalty taken from the cross-validated deviance. Default the
        /// largest within one standard error of the smallest, as
        /// `cv.glmnet()`'s predictions use.
        #[serde(default)]
        rule: PenaltyRule,
    },
    /// The covariate balancing propensity score, `distance = "cbps"`, as
    /// `CBPS::CBPS()`, whose balance conditions are those of the estimand:
    /// the ATT or the ATE. Logit link only.
    Cbps {
        /// The score and balance conditions together, CBPS's `method =
        /// "over"`; false is `"exact"`, the balance conditions alone.
        #[serde(default = "yes")]
        over: bool,
    },
}

const fn yes() -> bool {
    true
}

const fn ten() -> usize {
    10
}

/// The penalty a cross-validated elastic net takes.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PenaltyRule {
    /// The penalty of the smallest cross-validated deviance, `lambda.min`.
    Min,
    /// The largest penalty within one standard error of the smallest
    /// deviance, `lambda.1se`.
    #[default]
    OneStandardError,
}

impl PsModel {
    /// Whether fitting the model draws at random.
    const fn draws(&self) -> bool {
        matches!(self, Self::ElasticNetCv { .. })
    }
}

/// The link of the propensity model.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Link {
    /// Logistic regression, `link = "logit"`.
    #[default]
    Logit,
    /// `link = "probit"`.
    Probit,
    /// `link = "cloglog"`.
    Cloglog,
}

/// The scale a propensity score is compared on.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    /// The probability.
    #[default]
    Probability,
    /// The linear predictor, `link = "linear.logit"` and its kin.
    Linear,
}

/// The columns the distance or the method reads.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Covariates {
    /// Every numeric and categorical column of the data, as `treat ~ .`.
    /// A column used only for a constraint or as the score is read too;
    /// name the covariates to leave it out.
    #[default]
    All,
    /// These columns.
    Named(Vec<String>),
}

impl Options {
    /// Checks the options without the data, so a binding can check a
    /// configuration when it reads it.
    ///
    /// ```
    /// use epistat_core::{Estimand, Seed};
    /// use epistat_matching::treatment::{Method, Nearest, Options, Order};
    ///
    /// assert!(Options::new(Estimand::Att).check().is_ok());
    /// // Nearest neighbour matching in the data order draws nothing.
    /// let seeded = Options { seed: Some(Seed(7)), ..Options::new(Estimand::Att) };
    /// assert!(seeded.check().is_err());
    /// // A random order needs the seed.
    /// let random = Options {
    ///     method: Nearest::new().m_order(Order::Random).into(),
    ///     ..Options::new(Estimand::Att)
    /// };
    /// assert!(random.check().is_err());
    /// assert!(Options { seed: Some(Seed(7)), ..random }.check().is_ok());
    /// // Pairs have no weights for the ATE.
    /// assert!(Options { estimand: Estimand::Ate, ..Options::new(Estimand::Att) }.check().is_err());
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedEstimand`] for an estimand the method, or the
    /// covariate balancing propensity score, does not target;
    /// [`Error::Option`] naming the option for: a seed given when nothing
    /// draws or missing when something does (`seed`); a ratio of 0
    /// (`ratio`); a caliper that is negative or not finite, or in standard
    /// deviations on a covariate distance (`caliper`); `m_order` the method
    /// or the distance cannot take (`m_order`); a variable ratio out of
    /// range, with a ratio or without a score (`variable_ratio`); `mahvars`
    /// without a score or naming no column (`mahvars`); a distance the
    /// method does not read, no distance where one is needed, or a
    /// propensity model out of range (`distance`); covariates named for a
    /// distance that reads none (`covariates`); full matching's limits out
    /// of range (`full`); 0 subclasses (`subclass`); a fine balance level
    /// without columns (`fine_balance`); genetic, cardinality and k:k
    /// options out of range (`genetic`, `cardinality`, `k2k`); `discard`
    /// without a score, on a method that takes none, or `reestimate`
    /// without a propensity model (`discard`); a constraint that
    /// [`Constraint::check`] refuses, a birth window, a missing-value policy
    /// other than refusal, or a constraint the method does not take
    /// (`constraints`).
    pub fn check(&self) -> Result<(), Error> {
        let method = &self.method;
        if !method.estimands().contains(&self.estimand) {
            return Err(Error::UnsupportedEstimand {
                estimand: self.estimand,
                method: method.name(),
            });
        }
        if self.fitted_models().any(|propensity| {
            matches!(propensity.model, PsModel::Cbps { .. }) && self.estimand == Estimand::Atc
        }) {
            return Err(Error::UnsupportedEstimand {
                estimand: self.estimand,
                method: "cbps",
            });
        }
        match (self.draw_reason(), self.seed) {
            (Some(reason), None) => {
                return Err(Error::option(
                    "seed",
                    format!("{reason} at random with these options; give the seed of the draws"),
                ));
            }
            (None, Some(_)) => {
                return Err(Error::option(
                    "seed",
                    format!(
                        "{} draws nothing at random with these options, so the seed would not \
                         be used; drop it",
                        describe(method)
                    ),
                ));
            }
            _ => {}
        }
        self.check_distance()?;
        self.check_method()?;
        self.check_constraints()?;
        self.check_discard()?;
        self.to_spec(self.spec_distance(BTreeMap::new(), None))
            .validate()
    }

    /// Whether these options draw at random: the method does
    /// ([`Method::draws`]), or a propensity model is fitted by a
    /// cross-validated elastic net, whose folds are drawn. The seed is
    /// required exactly when this is true.
    #[must_use]
    pub fn draws(&self) -> bool {
        self.draw_reason().is_some()
    }

    /// What draws, in words, for the message on the seed.
    fn draw_reason(&self) -> Option<String> {
        if self.method.draws() {
            return Some(format!("{} draws", describe(&self.method)));
        }
        self.fitted_models()
            .any(|propensity| propensity.model.draws())
            .then(|| "the cross-validated elastic net draws its folds".to_string())
    }

    /// The propensity models the options fit: the distance's, and the k:k
    /// distance of coarsened exact matching.
    fn fitted_models(&self) -> impl Iterator<Item = &Propensity> {
        let k2k = match &self.method {
            Method::Cem(Cem { k2k: Some(k2k), .. }) => Some(&k2k.distance),
            _ => None,
        };
        [Some(&self.distance), k2k]
            .into_iter()
            .flatten()
            .filter_map(|distance| match distance {
                Distance::Propensity(propensity) => Some(propensity),
                _ => None,
            })
    }

    /// The anchors of the spec, the matcher's first group, are the treated:
    /// always but under the ATC for a method that takes the focal group
    /// first.
    pub(crate) fn anchors_treated(&self) -> bool {
        self.estimand != Estimand::Atc || !self.method.focal_first()
    }

    /// The distance of the spec: the scores of a score distance (the
    /// propensity model itself when it is fitted again after `discard`),
    /// the covariates of a covariate distance, none otherwise. A distance
    /// matrix is filled in from the data by the run.
    pub(crate) fn spec_distance(
        &self,
        scores: BTreeMap<u32, f64>,
        sampling: Option<&BTreeMap<u32, f64>>,
    ) -> DistanceSpec {
        match &self.distance {
            Distance::Propensity(propensity) if self.reestimate() => {
                self.propensity_spec(*propensity, sampling)
            }
            Distance::Propensity(_) | Distance::Score { .. } => DistanceSpec::Scores {
                scores,
                caliper: None,
            },
            Distance::None => DistanceSpec::default(),
            Distance::Matrix(_) => DistanceSpec::Matrix {
                case_ids: Vec::new(),
                control_ids: Vec::new(),
                values: Vec::new(),
                caliper: None,
            },
            Distance::Mahalanobis(_) | Distance::RobustMahalanobis | Distance::Euclidean { .. } => {
                self.covariate_distance(&self.distance).unwrap_or_default()
            }
        }
    }

    /// Whether the propensity model is fitted again after `discard`.
    fn reestimate(&self) -> bool {
        self.discard.is_some_and(|discard| discard.reestimate)
    }

    /// The spec of a propensity model on the options' covariates.
    pub(crate) fn propensity_spec(
        &self,
        propensity: Propensity,
        sampling: Option<&BTreeMap<u32, f64>>,
    ) -> DistanceSpec {
        DistanceSpec::Propensity {
            covariates: self.covariates_spec(),
            link: link_spec(propensity.link),
            estimator: estimator_spec(propensity.model),
            scale: scale_spec(propensity.scale),
            sampling_weights: sampling.cloned(),
            caliper: None,
        }
    }

    fn check_distance(&self) -> Result<(), Error> {
        // Whether the method needs a distance (`Some(true)`), may take one
        // (`Some(false)`), or reads none (`None`).
        let reads = match self.method {
            Method::Exact | Method::Cem(_) | Method::Cardinality(_) | Method::RandomEligible(_) => {
                None
            }
            Method::Genetic(_) => Some(false),
            _ => Some(true),
        };
        match (&self.distance, reads) {
            (Distance::None, Some(true)) => {
                return Err(Error::option(
                    "distance",
                    format!(
                        "{} needs a distance; set one, such as Distance::Propensity",
                        describe(&self.method)
                    ),
                ));
            }
            (Distance::None, _) => {}
            (_, None) => {
                return Err(Error::option(
                    "distance",
                    format!(
                        "{} reads no distance; set distance to Distance::None",
                        describe(&self.method)
                    ),
                ));
            }
            (distance, Some(false)) if !distance.is_score() => {
                return Err(Error::option(
                    "distance",
                    "genetic matching adds a score to the covariates it matches on; use a \
                     propensity score, a score column or Distance::None",
                ));
            }
            (Distance::Matrix(_), _)
                if !matches!(
                    self.method,
                    Method::Nearest(_) | Method::Optimal(_) | Method::Full(_)
                ) =>
            {
                return Err(Error::option(
                    "distance",
                    format!(
                        "{} cannot read a distance matrix; use nearest neighbour, optimal or \
                         full matching, or a score",
                        describe(&self.method)
                    ),
                ));
            }
            _ => {}
        }
        check_distance_values(&self.distance, "distance")?;
        let reads_covariates = match self.method {
            Method::Exact | Method::Cem(_) | Method::Cardinality(_) | Method::Genetic(_) => true,
            Method::RandomEligible(_) => false,
            _ => !matches!(self.distance, Distance::Score { .. } | Distance::Matrix(_)),
        };
        if !reads_covariates && self.covariates != Covariates::All {
            return Err(Error::option(
                "covariates",
                "the distance and the method read no covariates; drop them",
            ));
        }
        if let Covariates::Named(names) = &self.covariates
            && names.is_empty()
        {
            return Err(Error::option(
                "covariates",
                "no covariate is named; name at least one, or use Covariates::All",
            ));
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per method, each the refusals of its own options"
    )]
    fn check_method(&self) -> Result<(), Error> {
        let ratio = |ratio: usize| {
            if ratio == 0 {
                Err(Error::option(
                    "ratio",
                    "the ratio is 0; use 1 or more units per focal unit",
                ))
            } else {
                Ok(())
            }
        };
        let covariate_distance = self.distance.is_covariate();
        let caliper = |caliper: Option<Caliper>| -> Result<(), Error> {
            let Some(caliper) = caliper else {
                return Ok(());
            };
            caliper.check("caliper")?;
            if covariate_distance && matches!(caliper, Caliper::Sd(_)) {
                return Err(Error::option(
                    "caliper",
                    "a caliper in standard deviations needs a score; give the caliper of a \
                     Mahalanobis or Euclidean distance in its units, Caliper::Units",
                ));
            }
            if matches!(self.distance, Distance::Matrix(_)) && matches!(caliper, Caliper::Sd(_)) {
                return Err(Error::option(
                    "caliper",
                    "a caliper in standard deviations needs a score; give the caliper of a \
                     distance matrix in its units, Caliper::Units",
                ));
            }
            Ok(())
        };
        match &self.method {
            Method::Nearest(nearest) => {
                ratio(nearest.ratio)?;
                caliper(nearest.caliper)?;
                match nearest.m_order {
                    Some(Order::Largest | Order::Smallest) if !self.distance.is_score() => {
                        return Err(Error::option(
                            "m_order",
                            "largest and smallest order the focal units by a score, which a \
                             covariate distance or a matrix does not have; use data, random, \
                             closest or farthest",
                        ));
                    }
                    Some(Order::Closest | Order::Farthest) if nearest.replace => {
                        return Err(Error::option(
                            "m_order",
                            "closest and farthest order the pairs as units are used up, which \
                             does not happen with replacement; use another order or no \
                             replacement",
                        ));
                    }
                    Some(Order::Closest | Order::Farthest)
                        if nearest.assignment == Some(Assignment::Sequential) =>
                    {
                        return Err(Error::option(
                            "m_order",
                            "closest and farthest take the pairs one at a time over all focal \
                             units, which is rounds; drop the sequential assignment",
                        ));
                    }
                    _ => {}
                }
                if let Some(variable) = nearest.variable_ratio {
                    crate::matching::VariableRatio::new(variable.mean, variable.min, variable.max)
                        .map_err(|error| Error::option("variable_ratio", error.to_string()))?;
                    if nearest.ratio != 1 {
                        return Err(Error::option(
                            "variable_ratio",
                            "a variable ratio sets the number of matches from its mean; leave \
                             the ratio at 1",
                        ));
                    }
                    if !self.distance.is_score() {
                        return Err(Error::option(
                            "variable_ratio",
                            "a variable ratio is set from the scores of the units; use a \
                             propensity score or a score column",
                        ));
                    }
                }
                if let Some(names) = &nearest.mahvars {
                    if names.is_empty() {
                        return Err(Error::option(
                            "mahvars",
                            "no column is named; name the columns of the Mahalanobis distance",
                        ));
                    }
                    if !self.distance.is_score() {
                        return Err(Error::option(
                            "mahvars",
                            "mahvars matches on the Mahalanobis distance within a score's \
                             caliper and order; use a propensity score or a score column as \
                             the distance, or make the distance Mahalanobis",
                        ));
                    }
                }
            }
            Method::Optimal(optimal) => {
                ratio(optimal.ratio)?;
                if let Some(balance) = &optimal.fine_balance
                    && (balance.levels.is_empty() || balance.levels.iter().any(Vec::is_empty))
                {
                    return Err(Error::option(
                        "fine_balance",
                        "a level names no column; give each level the categorical columns to \
                         balance",
                    ));
                }
            }
            Method::RandomEligible(random) => ratio(random.ratio)?,
            Method::Full(full) => {
                caliper(full.caliper)?;
                let finite = |value: f64| value.is_finite() && value >= 0.0;
                if !finite(full.min_controls)
                    || full
                        .max_controls
                        .is_some_and(|max| !finite(max) || max < full.min_controls)
                {
                    return Err(Error::option(
                        "full",
                        "min_controls must be a finite number of 0 or more and max_controls \
                         one of at least min_controls",
                    ));
                }
                if full.omit_fraction.is_some() && full.mean_controls.is_some() {
                    return Err(Error::option(
                        "full",
                        "omit_fraction and mean_controls cannot both be set",
                    ));
                }
            }
            Method::Genetic(genetic) => {
                ratio(genetic.ratio)?;
                caliper(genetic.caliper)?;
                if genetic.caliper.is_some() && !self.distance.is_score() {
                    return Err(Error::option(
                        "caliper",
                        "the caliper of genetic matching is on the score; set a score distance, \
                         or put calipers on covariates with Constraint::within",
                    ));
                }
                match genetic.m_order {
                    Some(Order::Largest | Order::Smallest) if !self.distance.is_score() => {
                        return Err(Error::option(
                            "m_order",
                            "largest and smallest order the focal units by a score; set a \
                             score distance, or use data",
                        ));
                    }
                    Some(Order::Random | Order::Closest | Order::Farthest) => {
                        return Err(Error::option(
                            "m_order",
                            "genetic matching orders the focal units by largest, smallest or \
                             data",
                        ));
                    }
                    _ => {}
                }
                if genetic.population == 1 {
                    return Err(Error::option(
                        "genetic",
                        "a population of 1 cannot recombine; use 0 or at least 2",
                    ));
                }
                if genetic.max_generations == 0 || genetic.wait_generations == 0 {
                    return Err(Error::option(
                        "genetic",
                        "max_generations and wait_generations must be 1 or more",
                    ));
                }
            }
            Method::Subclass(subclass) => {
                if subclass.n == 0 {
                    return Err(Error::option(
                        "subclass",
                        "the number of subclasses is 0; use 1 or more",
                    ));
                }
                if !self.distance.is_score() {
                    return Err(Error::option(
                        "distance",
                        "subclasses are cut from a score; use a propensity score or a score \
                         column",
                    ));
                }
            }
            Method::Cem(Cem { k2k: Some(k2k), .. }) => {
                if matches!(k2k.m_order, Some(Order::Largest | Order::Smallest)) {
                    return Err(Error::option(
                        "k2k",
                        "k:k pairing orders the focal units by data, random, closest or \
                         farthest",
                    ));
                }
                check_distance_values(&k2k.distance, "k2k")?;
            }
            Method::Cardinality(cardinality) => {
                if cardinality
                    .ratio
                    .is_some_and(|ratio| !(ratio.is_finite() && ratio > 0.0))
                {
                    return Err(Error::option(
                        "cardinality",
                        "the ratio must be positive and finite, or None for profile matching",
                    ));
                }
                if cardinality.tols.is_empty()
                    || cardinality.tols.iter().any(|tol| {
                        let (Tolerance::Sd(value) | Tolerance::Units(value)) = *tol;
                        !(value.is_finite() && value >= 0.0)
                    })
                {
                    return Err(Error::option(
                        "cardinality",
                        "give one tolerance, or one per covariate column, each finite and 0 or \
                         more",
                    ));
                }
                if let Some(names) = &cardinality.mahvars {
                    let whole = cardinality.ratio.is_some_and(|ratio| ratio.fract() == 0.0);
                    if names.is_empty() || !whole || self.estimand == Estimand::Atc {
                        return Err(Error::option(
                            "mahvars",
                            "pairing after the selection needs columns, a whole-number ratio, \
                             and the ATT or the ATE",
                        ));
                    }
                }
                if cardinality.limits.time_limit == Some(Duration::ZERO)
                    || cardinality.limits.node_limit == Some(0)
                {
                    return Err(Error::option(
                        "cardinality",
                        "the time limit must be positive and the node limit 1 or more, or \
                         None for no limit",
                    ));
                }
            }
            Method::Quick(_) | Method::Exact | Method::Cem(_) => {}
        }
        Ok(())
    }

    fn check_constraints(&self) -> Result<(), Error> {
        for constraint in &self.constraints {
            constraint.check()?;
            match (constraint.rule(), constraint.missing()) {
                (Rule::BirthWindow { .. }, _) => {
                    return Err(Error::option(
                        "constraints",
                        "the treatment task has no birth dates; enter the date as a column and \
                         use Constraint::within_days",
                    ));
                }
                (_, Some(OnMissing::Caliper(CaliperMissing::MatchMissing))) => {
                    return Err(Error::option(
                        "constraints",
                        "treatment-group matching refuses a pair with a missing value, as \
                         matchit() refuses missing values; drop on_missing()",
                    ));
                }
                (_, Some(OnMissing::Exact(ExactMissing::OwnLevel))) => {
                    return Err(Error::option(
                        "constraints",
                        "treatment-group matching refuses a null exact key, as matchit() \
                         refuses missing values; drop missing_as_level()",
                    ));
                }
                _ => {}
            }
            let takes = match self.method {
                Method::Subclass(_) | Method::Cem(_) => false,
                Method::Exact | Method::Quick(_) | Method::Cardinality(_) => {
                    matches!(constraint.rule(), Rule::Exact { .. })
                }
                Method::Genetic(_) => {
                    matches!(constraint.rule(), Rule::Exact { .. } | Rule::Within { .. })
                }
                _ => true,
            };
            if !takes {
                return Err(Error::option(
                    "constraints",
                    format!(
                        "{} does not take the constraint on {}; drop it",
                        describe(&self.method),
                        constraint.column().unwrap_or("the birth date")
                    ),
                ));
            }
        }
        Ok(())
    }

    fn check_discard(&self) -> Result<(), Error> {
        let Some(discard) = self.discard else {
            return Ok(());
        };
        if matches!(
            self.method,
            Method::Exact | Method::Cem(_) | Method::Cardinality(_) | Method::RandomEligible(_)
        ) {
            return Err(Error::option(
                "discard",
                format!(
                    "{} reads no score to trim on; drop discard",
                    describe(&self.method)
                ),
            ));
        }
        if !self.distance.is_score() {
            return Err(Error::option(
                "discard",
                "common support is read from a score; use a propensity score or a score \
                 column as the distance",
            ));
        }
        if discard.reestimate {
            if !matches!(self.distance, Distance::Propensity(_)) {
                return Err(Error::option(
                    "discard",
                    "only a propensity model can be fitted again; set reestimate to false or \
                     the distance to a propensity score",
                ));
            }
            let caliper = match &self.method {
                Method::Full(full) => full.caliper,
                Method::Genetic(genetic) => genetic.caliper,
                _ => None,
            };
            if matches!(caliper, Some(Caliper::Sd(_))) {
                return Err(Error::option(
                    "discard",
                    format!(
                        "{} with reestimate scales a caliper by the scores of the second fit, \
                         which this crate does not do; give the caliper in units",
                        describe(&self.method)
                    ),
                ));
            }
        }
        Ok(())
    }

    /// The spec the options run as, with `distance` the distance of the
    /// spec (the scores once the data are read). The parts that need the
    /// data (a distance matrix, a score column of k:k pairing, sampling
    /// weights) are filled in by the run.
    #[expect(
        clippy::too_many_lines,
        reason = "one arm per method, each a plain copy of its options"
    )]
    pub(crate) fn to_spec(&self, distance: DistanceSpec) -> MatchSpec {
        let mut spec = MatchSpec {
            estimand: self.estimand,
            // The seed of a method that draws nothing is never read.
            seed: Some(self.seed.map_or(0, Seed::value)),
            ..MatchSpec::default()
        };
        for constraint in &self.constraints {
            match constraint.rule() {
                Rule::Exact { column } => spec.exact.push(column.clone()),
                Rule::Within { column, width } => {
                    spec.calipers.insert(column.clone(), *width);
                }
                Rule::WithinDays { column, days } => {
                    spec.calipers.insert(column.clone(), f64::from(*days));
                }
                Rule::BirthWindow { .. } => {}
            }
        }
        if let Some(discard) = self.discard {
            let treated = self.anchors_treated();
            spec.discard = Some(match discard.group {
                DiscardGroup::Both => DiscardSpec::Both,
                DiscardGroup::Treated if treated => DiscardSpec::Treated,
                DiscardGroup::Control if !treated => DiscardSpec::Treated,
                DiscardGroup::Treated | DiscardGroup::Control => DiscardSpec::Control,
            });
            spec.reestimate = discard.reestimate;
        }
        let units = |caliper: Option<Caliper>| caliper.map(Caliper::width);
        match &self.method {
            Method::Nearest(nearest) => {
                spec.method = MatchMethod::Nearest;
                spec.ratio = nearest.ratio;
                spec.replace = nearest.replace;
                spec.nearest = NearestSpec {
                    m_order: nearest.m_order.map(order_spec),
                    mahvars: nearest
                        .mahvars
                        .as_ref()
                        .map(|names| DistanceSpec::Mahalanobis {
                            covariates: CovariatesSpec {
                                names: names.clone(),
                                ..CovariatesSpec::default()
                            },
                            covariance: CovarianceSpec::default(),
                            transform: TransformSpec::default(),
                            caliper: None,
                        }),
                    variable_ratio: nearest.variable_ratio.map(|variable| VariableRatioSpec {
                        average: variable.mean,
                        min: variable.min,
                        max: variable.max,
                    }),
                };
                spec.assignment = nearest.assignment.map(|assignment| match assignment {
                    Assignment::Sequential => AssignmentSpec::Sequential,
                    Assignment::Rounds => AssignmentSpec::Rounds,
                });
                if matches!(nearest.caliper, Some(Caliper::Sd(_))) {
                    // Only the distance caliper: a caliper on a column is in
                    // its units.
                    spec.std_caliper = StdCaliperSpec::Each(StdCaliperEach {
                        distance: true,
                        fields: BTreeMap::new(),
                    });
                }
                spec.distance = with_caliper(distance, units(nearest.caliper));
            }
            Method::Optimal(optimal) => {
                spec.method = MatchMethod::Optimal;
                spec.ratio = optimal.ratio;
                spec.fine_balance.clone_from(&optimal.fine_balance);
                spec.distance = distance;
            }
            Method::Full(full) => {
                spec.method = MatchMethod::Full;
                spec.full = crate::spec::FullSpec {
                    min_controls: full.min_controls,
                    max_controls: full.max_controls,
                    omit_fraction: full.omit_fraction,
                    mean_controls: full.mean_controls,
                };
                // A caliper in SDs is scaled by the run, which has the scores.
                spec.distance = with_caliper(distance, units(full.caliper));
            }
            Method::Quick(quick) => {
                spec.method = MatchMethod::Quick;
                spec.quick = QuickSpec {
                    min_cases: quick.min_treated,
                    min_controls: quick.min_controls,
                    size: quick.size,
                    seed_method: quick.seed_method,
                };
                spec.estimand = Estimand::Att;
                spec.distance = distance;
            }
            Method::Genetic(genetic) => {
                spec.method = MatchMethod::Genetic;
                spec.ratio = genetic.ratio;
                spec.replace = genetic.replace;
                let (fit_func, loss, tests) = match genetic.loss {
                    Loss::PValues(tests) => (
                        FitFuncSpec::Pvals,
                        if tests.smallest_only {
                            LossSpec::Minimum
                        } else {
                            LossSpec::Sorted
                        },
                        tests,
                    ),
                    other => (
                        match other {
                            Loss::QqMeanMax => FitFuncSpec::QqMeanMax,
                            Loss::QqMaxMean => FitFuncSpec::QqMaxMean,
                            Loss::QqMaxMax => FitFuncSpec::QqMaxMax,
                            Loss::QqMedianMedian => FitFuncSpec::QqMedianMedian,
                            Loss::QqMedianMax => FitFuncSpec::QqMedianMax,
                            _ => FitFuncSpec::QqMeanMean,
                        },
                        LossSpec::Sorted,
                        PValues::default(),
                    ),
                };
                spec.genetic = GeneticSpec {
                    covariates: self.covariates_spec(),
                    pop_size: genetic.population,
                    max_generations: genetic.max_generations,
                    wait_generations: genetic.wait_generations,
                    hard_generation_limit: genetic.hard_generation_limit,
                    fit_func,
                    loss,
                    ks: tests.ks,
                    paired: tests.paired,
                    nboots: tests.nboots,
                    m_order: genetic.m_order.map(order_spec),
                    ..GeneticSpec::default()
                };
                spec.estimand = Estimand::Att;
                // A caliper in SDs is scaled by the run, which has the scores.
                spec.distance = with_caliper(distance, units(genetic.caliper));
            }
            Method::Subclass(subclass) => {
                spec.method = MatchMethod::Subclass;
                spec.subclass = SubclassSpec {
                    n: subclass.n,
                    min_n: subclass.min_n,
                    reference: subclass.reference.map(|reference| match reference {
                        Reference::Treated => ReferenceSpec::Cases,
                        Reference::Control => ReferenceSpec::Controls,
                        Reference::Pooled => ReferenceSpec::Pooled,
                    }),
                };
                spec.distance = distance;
            }
            Method::Exact => {
                spec.method = MatchMethod::Exact;
                spec.estimand = Estimand::Att;
                if let Covariates::Named(names) = &self.covariates {
                    spec.exact.extend(names.iter().cloned());
                } else if spec.exact.is_empty() {
                    // Filled from the data's columns by the run.
                    spec.exact.push(String::new());
                }
            }
            Method::Cem(cem) => {
                spec.method = MatchMethod::Cem;
                spec.estimand = Estimand::Att;
                // Filled from the data's columns by the run.
                spec.cem.variables = vec![crate::spec::CemVariableSpec::Categorical {
                    name: String::new(),
                    groups: Vec::new(),
                }];
                if let Some(k2k) = &cem.k2k {
                    spec.cem.k2k = Some(K2kSpec {
                        distance: self.k2k_distance(&k2k.distance),
                        m_order: k2k.m_order.map(order_spec),
                    });
                }
            }
            Method::Cardinality(cardinality) => {
                spec.method = MatchMethod::Cardinality;
                spec.cardinality = CardinalitySpec {
                    covariates: self.covariates_spec(),
                    ratio: cardinality.ratio,
                    tols: cardinality
                        .tols
                        .iter()
                        .map(|tol| match *tol {
                            Tolerance::Sd(value) | Tolerance::Units(value) => value,
                        })
                        .collect(),
                    std_tols: cardinality
                        .tols
                        .iter()
                        .map(|tol| matches!(tol, Tolerance::Sd(_)))
                        .collect(),
                    mahvars: cardinality.mahvars.clone().unwrap_or_default(),
                    time: cardinality.limits.time_limit.map(|time| time.as_secs_f64()),
                    nodes: cardinality.limits.node_limit,
                    solver: cardinality.solver,
                    sampling_weights: None,
                };
            }
            Method::RandomEligible(random) => {
                spec.method = MatchMethod::Random;
                spec.ratio = random.ratio;
                spec.replace = random.replace;
            }
        }
        spec
    }

    /// The distance of k:k pairing in the spec: none for random pairing; a
    /// score column is filled in by the run.
    fn k2k_distance(&self, distance: &Distance) -> Option<DistanceSpec> {
        match distance {
            Distance::None => None,
            Distance::Propensity(propensity) => Some(self.propensity_spec(*propensity, None)),
            Distance::Score { .. } => Some(DistanceSpec::Scores {
                scores: BTreeMap::new(),
                caliper: None,
            }),
            Distance::Matrix(_) => Some(DistanceSpec::Matrix {
                case_ids: Vec::new(),
                control_ids: Vec::new(),
                values: Vec::new(),
                caliper: None,
            }),
            Distance::Mahalanobis(_) | Distance::RobustMahalanobis | Distance::Euclidean { .. } => {
                self.covariate_distance(distance)
            }
        }
    }

    /// The covariates of a distance spec.
    pub(crate) fn covariates_spec(&self) -> CovariatesSpec {
        CovariatesSpec {
            names: match &self.covariates {
                Covariates::All => Vec::new(),
                Covariates::Named(names) => names.clone(),
            },
            ..CovariatesSpec::default()
        }
    }

    /// The distance spec of a covariate distance; `None` for the others.
    pub(crate) fn covariate_distance(&self, distance: &Distance) -> Option<DistanceSpec> {
        match *distance {
            Distance::Mahalanobis(mahalanobis) => Some(DistanceSpec::Mahalanobis {
                covariates: self.covariates_spec(),
                covariance: match mahalanobis.covariance {
                    Covariance::Pooled => CovarianceSpec::PooledByDegreesOfFreedom,
                    Covariance::GroupMean => CovarianceSpec::PooledWithinGroups,
                    Covariance::Sample => CovarianceSpec::FullSample,
                },
                transform: TransformSpec::Raw,
                caliper: None,
            }),
            Distance::RobustMahalanobis => Some(DistanceSpec::Mahalanobis {
                covariates: self.covariates_spec(),
                covariance: CovarianceSpec::FullSample,
                transform: TransformSpec::RankTieAdjusted,
                caliper: None,
            }),
            Distance::Euclidean { scaled } => Some(DistanceSpec::Euclidean {
                covariates: self.covariates_spec(),
                scaled,
                caliper: None,
            }),
            _ => None,
        }
    }
}

/// Refuses a propensity model out of range and a model whose link it does
/// not take, under the option name `option`.
fn check_distance_values(distance: &Distance, option: &'static str) -> Result<(), Error> {
    match distance {
        Distance::Score { column } if column.is_empty() => {
            Err(Error::option(option, "the score column has no name"))
        }
        Distance::Propensity(propensity) => {
            let unit = |value: f64| (0.0..=1.0).contains(&value);
            let problem = match propensity.model {
                PsModel::ElasticNet { mixing, lambda, .. } => {
                    (!(unit(mixing) && lambda.is_finite() && lambda >= 0.0)).then_some(
                        "the elastic net needs mixing from 0 to 1 and a finite lambda of 0 or more",
                    )
                }
                PsModel::ElasticNetCv { mixing, folds, .. } => (!unit(mixing) || folds < 3)
                    .then_some("the elastic net needs mixing from 0 to 1 and at least 3 folds"),
                PsModel::Glm | PsModel::Cbps { .. } => None,
            };
            if let Some(problem) = problem {
                return Err(Error::option(option, problem));
            }
            if !matches!(propensity.model, PsModel::Glm) && propensity.link != Link::Logit {
                return Err(Error::option(
                    option,
                    "the elastic nets and the covariate balancing score are logistic; use the \
                     logit link",
                ));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// `distance` with the caliper `width`.
fn with_caliper(distance: DistanceSpec, width: Option<f64>) -> DistanceSpec {
    match distance {
        DistanceSpec::Scores { scores, .. } => DistanceSpec::Scores {
            scores,
            caliper: width,
        },
        DistanceSpec::Mahalanobis {
            covariates,
            covariance,
            transform,
            ..
        } => DistanceSpec::Mahalanobis {
            covariates,
            covariance,
            transform,
            caliper: width,
        },
        DistanceSpec::Euclidean {
            covariates, scaled, ..
        } => DistanceSpec::Euclidean {
            covariates,
            scaled,
            caliper: width,
        },
        DistanceSpec::Propensity {
            covariates,
            link,
            estimator,
            scale,
            sampling_weights,
            ..
        } => DistanceSpec::Propensity {
            covariates,
            link,
            estimator,
            scale,
            sampling_weights,
            caliper: width,
        },
        other => other,
    }
}

const fn order_spec(order: Order) -> OrderSpec {
    match order {
        Order::Largest => OrderSpec::Largest,
        Order::Smallest => OrderSpec::Smallest,
        Order::Data => OrderSpec::Data,
        Order::Random => OrderSpec::Random,
        Order::Closest => OrderSpec::Closest,
        Order::Farthest => OrderSpec::Farthest,
    }
}

pub(crate) const fn link_spec(link: Link) -> LinkSpec {
    match link {
        Link::Logit => LinkSpec::Logit,
        Link::Probit => LinkSpec::Probit,
        Link::Cloglog => LinkSpec::Cloglog,
    }
}

pub(crate) const fn estimator_spec(model: PsModel) -> EstimatorSpec {
    match model {
        PsModel::Glm => EstimatorSpec::Glm,
        PsModel::ElasticNet {
            mixing,
            lambda,
            standardise,
        } => EstimatorSpec::ElasticNet {
            alpha: mixing,
            lambda,
            standardize: standardise,
        },
        PsModel::ElasticNetCv {
            mixing,
            folds,
            rule,
        } => EstimatorSpec::ElasticNetCv {
            alpha: mixing,
            nfolds: folds,
            // The spec's defaults: glmnet's path of 100 penalties and its
            // smallest penalty by the shape of the data.
            nlambda: 100,
            lambda_min_ratio: None,
            rule: match rule {
                PenaltyRule::Min => LambdaSpec::Min,
                PenaltyRule::OneStandardError => LambdaSpec::OneStandardError,
            },
            standardize: true,
        },
        PsModel::Cbps { over } => EstimatorSpec::Cbps { over },
    }
}

pub(crate) const fn scale_spec(scale: Scale) -> ScaleSpec {
    match scale {
        Scale::Probability => ScaleSpec::Probability,
        Scale::Linear => ScaleSpec::Linear,
    }
}

pub(crate) fn binning_spec(bins: &Bins) -> BinningSpec {
    match bins {
        Bins::Sturges => BinningSpec::Rule {
            rule: BinRuleSpec::Sturges,
        },
        Bins::FreedmanDiaconis => BinningSpec::Rule {
            rule: BinRuleSpec::FreedmanDiaconis,
        },
        Bins::Scott => BinningSpec::Rule {
            rule: BinRuleSpec::Scott,
        },
        Bins::Count(n) => BinningSpec::Bins { n: *n },
        Bins::Cutpoints(values) => BinningSpec::Cutpoints {
            values: values.clone(),
        },
        Bins::Quantiles(n) => BinningSpec::Quantiles { n: *n },
        Bins::Exact => BinningSpec::Exact,
    }
}

/// The method in words, for messages and `Display`.
fn describe(method: &Method) -> String {
    match method {
        Method::Nearest(nearest) => format!(
            "{}:1 nearest neighbour matching {} replacement",
            nearest.ratio,
            if nearest.replace { "with" } else { "without" }
        ),
        Method::Optimal(optimal) => format!("{}:1 optimal pair matching", optimal.ratio),
        Method::Full(_) => "optimal full matching".to_string(),
        Method::Quick(_) => "generalised full matching".to_string(),
        Method::Genetic(genetic) => format!(
            "{}:1 genetic matching {} replacement",
            genetic.ratio,
            if genetic.replace { "with" } else { "without" }
        ),
        Method::Subclass(subclass) => format!("subclassification into {}", subclass.n),
        Method::Exact => "exact matching".to_string(),
        Method::Cem(Cem { k2k: Some(_), .. }) => {
            "coarsened exact matching with k:k pairs".to_string()
        }
        Method::Cem(_) => "coarsened exact matching".to_string(),
        Method::Cardinality(Cardinality {
            ratio: Some(ratio), ..
        }) => {
            format!("cardinality matching at {ratio}:1")
        }
        Method::Cardinality(_) => "profile matching".to_string(),
        Method::RandomEligible(random) => format!(
            "{}:1 random choice among the eligible {} replacement",
            random.ratio,
            if random.replace { "with" } else { "without" }
        ),
    }
}

/// The serde forms the tagged enums are read through. A unit variant of an
/// internally tagged enum ignores the keys beside its tag, so each is read
/// here as a struct variant without fields, which refuses them.
mod forms {
    use serde::Deserialize;

    use super::{
        Cardinality, Cem, Full, Genetic, Mahalanobis, Nearest, Optimal, PValues, PairDistances,
        PenaltyRule, Propensity, Quick, RandomEligible, Subclass,
    };

    #[derive(Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub(super) enum MethodForm {
        Nearest(Nearest),
        Optimal(Optimal),
        Full(Full),
        Quick(Quick),
        Genetic(Genetic),
        Subclass(Subclass),
        Exact {},
        Cem(Cem),
        Cardinality(Cardinality),
        RandomEligible(RandomEligible),
    }

    impl From<MethodForm> for super::Method {
        fn from(form: MethodForm) -> Self {
            match form {
                MethodForm::Nearest(m) => Self::Nearest(m),
                MethodForm::Optimal(m) => Self::Optimal(m),
                MethodForm::Full(m) => Self::Full(m),
                MethodForm::Quick(m) => Self::Quick(m),
                MethodForm::Genetic(m) => Self::Genetic(m),
                MethodForm::Subclass(m) => Self::Subclass(m),
                MethodForm::Exact {} => Self::Exact,
                MethodForm::Cem(m) => Self::Cem(m),
                MethodForm::Cardinality(m) => Self::Cardinality(m),
                MethodForm::RandomEligible(m) => Self::RandomEligible(m),
            }
        }
    }

    #[derive(Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub(super) enum LossForm {
        PValues(PValues),
        QqMeanMean {},
        QqMeanMax {},
        QqMaxMean {},
        QqMaxMax {},
        QqMedianMedian {},
        QqMedianMax {},
    }

    impl From<LossForm> for super::Loss {
        fn from(form: LossForm) -> Self {
            match form {
                LossForm::PValues(p) => Self::PValues(p),
                LossForm::QqMeanMean {} => Self::QqMeanMean,
                LossForm::QqMeanMax {} => Self::QqMeanMax,
                LossForm::QqMaxMean {} => Self::QqMaxMean,
                LossForm::QqMaxMax {} => Self::QqMaxMax,
                LossForm::QqMedianMedian {} => Self::QqMedianMedian,
                LossForm::QqMedianMax {} => Self::QqMedianMax,
            }
        }
    }

    #[derive(Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub(super) enum DistanceForm {
        Propensity(Propensity),
        Mahalanobis(Mahalanobis),
        RobustMahalanobis {},
        Euclidean { scaled: bool },
        Score { column: String },
        Matrix(PairDistances),
        None {},
    }

    impl From<DistanceForm> for super::Distance {
        fn from(form: DistanceForm) -> Self {
            match form {
                DistanceForm::Propensity(p) => Self::Propensity(p),
                DistanceForm::Mahalanobis(m) => Self::Mahalanobis(m),
                DistanceForm::RobustMahalanobis {} => Self::RobustMahalanobis,
                DistanceForm::Euclidean { scaled } => Self::Euclidean { scaled },
                DistanceForm::Score { column } => Self::Score { column },
                DistanceForm::Matrix(m) => Self::Matrix(m),
                DistanceForm::None {} => Self::None,
            }
        }
    }

    #[derive(Deserialize)]
    #[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
    pub(super) enum PsModelForm {
        Glm {},
        ElasticNet {
            mixing: f64,
            lambda: f64,
            #[serde(default = "super::yes")]
            standardise: bool,
        },
        ElasticNetCv {
            mixing: f64,
            #[serde(default = "super::ten")]
            folds: usize,
            #[serde(default)]
            rule: PenaltyRule,
        },
        Cbps {
            #[serde(default = "super::yes")]
            over: bool,
        },
    }

    impl From<PsModelForm> for super::PsModel {
        fn from(form: PsModelForm) -> Self {
            match form {
                PsModelForm::Glm {} => Self::Glm,
                PsModelForm::ElasticNet {
                    mixing,
                    lambda,
                    standardise,
                } => Self::ElasticNet {
                    mixing,
                    lambda,
                    standardise,
                },
                PsModelForm::ElasticNetCv { mixing, folds, rule } => {
                    Self::ElasticNetCv { mixing, folds, rule }
                }
                PsModelForm::Cbps { over } => Self::Cbps { over },
            }
        }
    }
}

#[cfg(test)]
mod tests;
