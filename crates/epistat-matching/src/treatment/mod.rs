//! Treatment-group matching: units treated at baseline matched to untreated
//! ones, as `matchit()` does it.
//!
//! [`match_groups`] takes a [`TreatmentData`] and [`Options`]. The method's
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
//! | estimand | ATT | `estimand = "ATT"` |
//! | seed | none; required exactly when the method draws | `set.seed()` before the call |
//! | subclasses | 6 | `subclass = 6` |
//! | full matching controls | 0 to no limit | `min.controls = 0`, `max.controls = Inf` |
//!
//! Which estimands each method takes, and which draw at random:
//!
//! | method | `matchit()` | estimands | draws |
//! |---|---|---|---|
//! | [`Nearest`] | `"nearest"` | ATT, ATC | with [`Order::Random`] |
//! | [`Optimal`] | `"optimal"` | ATT, ATC | no |
//! | [`Full`] | `"full"` | ATT, ATC, ATE | no |
//! | [`Quick`] | `"quick"` | ATT, ATC, ATE | no |
//! | [`Subclass`] | `"subclass"` | ATT, ATC, ATE | no |
//! | [`Method::Exact`] | `"exact"` | ATT, ATC, ATE | no |
//! | [`Cem`] | `"cem"` | ATT, ATC, ATE | no |
//! | [`RandomEligible`] | none | ATT, ATC | always |
//!
//! A seed given to a method that draws nothing is refused, as is a method
//! that draws without one. The result's weights are those of the estimand:
//! for pairs a focal unit weighs 1 and a matched unit the sum of 1/m over the
//! focal units it serves, m their numbers of matches; for subclasses and
//! strata the subclass weights of `matchit()`.
//!
//! The matchers are those of [`run_spec`](crate::run_spec): the options are
//! turned into a [`MatchSpec`](crate::MatchSpec) and run, so the two routes
//! give the same pairs and weights.

mod run;

use serde::{Deserialize, Serialize};

pub use crate::named_constraints::Caliper;
use crate::named_constraints::Rule;
use crate::spec::{
    BinRuleSpec, BinningSpec, CovarianceSpec, CovariatesSpec, DistanceSpec, LinkSpec, MatchMethod,
    MatchSpec, NearestSpec, OrderSpec, QuickSpec, ReferenceSpec, ScaleSpec, StdCaliperSpec,
    SubclassSpec, TransformSpec,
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
/// use epistat_matching::{Role, TreatmentData};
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
/// let m = treatment::match_groups(&data, &treatment::Options::default())?;
/// assert_eq!((m.n_sets(), m.focal_role()), (4, Role::Treated));
/// assert_eq!(m.distance().map(<[f64]>::len), Some(12));
/// println!("{m}");
///
/// // matchit(..., ratio = 2, replace = TRUE, caliper = 0.5, estimand = "ATC"):
/// // the untreated are focal and take treated units.
/// let atc = treatment::match_groups(
///     &data,
///     &treatment::Options {
///         method: Method::Nearest(Nearest {
///             ratio: 2,
///             replace: true,
///             caliper: Some(Caliper::Sd(0.5)),
///             ..Nearest::default()
///         }),
///         estimand: Estimand::Atc,
///         ..treatment::Options::default()
///     },
/// )?;
/// assert_eq!(atc.focal_role(), Role::Control);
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

/// The options of treatment-group matching. Write the ones that differ from
/// `matchit()`'s defaults and take the rest from [`Options::default`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Options {
    /// The method, with the options only it reads. Default: 1:1 nearest
    /// neighbour without replacement.
    pub method: Method,
    /// The distance between units. Default: a logistic propensity score on
    /// the probability scale.
    pub distance: Distance,
    /// The columns the distance, or the exact and CEM methods, read.
    /// Default: every numeric and categorical column of the data.
    pub covariates: Covariates,
    /// The effect the match targets, which sets the focal group and the
    /// weights. Default: the ATT.
    pub estimand: Estimand,
    /// Rules every matched pair must satisfy: exact keys and calipers on
    /// columns. Default: none.
    pub constraints: Vec<Constraint>,
    /// The seed of the draws: required when the method draws at random
    /// ([`Order::Random`], [`RandomEligible`]) and refused otherwise.
    pub seed: Option<u64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            method: Method::default(),
            distance: Distance::default(),
            covariates: Covariates::All,
            estimand: Estimand::Att,
            constraints: Vec::new(),
            seed: None,
        }
    }
}

/// The matching method, each with the options it reads.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Method {
    /// Nearest neighbour matching, `matchit(method = "nearest")`.
    Nearest(Nearest),
    /// Pairs that minimise the total distance, `method = "optimal"`.
    Optimal(Optimal),
    /// Optimal full matching, `method = "full"`.
    Full(Full),
    /// Generalised full matching, `method = "quick"`.
    Quick(Quick),
    /// Subclasses of the score, `method = "subclass"`.
    Subclass(Subclass),
    /// Strata of the covariates' values, `method = "exact"`. Every covariate
    /// must be categorical.
    Exact,
    /// Coarsened exact matching, `method = "cem"`.
    Cem(Cem),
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
            Self::Subclass(_) => "subclass",
            Self::Exact => "exact",
            Self::Cem(_) => "cem",
            Self::RandomEligible(_) => "random_eligible",
        }
    }

    /// Whether the method draws at random with these options.
    #[must_use]
    pub const fn draws(&self) -> bool {
        match self {
            Self::Nearest(nearest) => matches!(nearest.m_order, Some(Order::Random)),
            Self::RandomEligible(_) => true,
            _ => false,
        }
    }

    /// The estimands the method targets.
    #[must_use]
    pub const fn estimands(&self) -> &'static [Estimand] {
        match self {
            Self::Nearest(_) | Self::Optimal(_) | Self::RandomEligible(_) => {
                &[Estimand::Att, Estimand::Atc]
            }
            Self::Full(_) | Self::Quick(_) | Self::Subclass(_) | Self::Exact | Self::Cem(_) => {
                &[Estimand::Att, Estimand::Atc, Estimand::Ate]
            }
        }
    }

    /// Whether the method matches units of one group to the other's (pairs,
    /// or full matching's subclasses), so that the untreated are passed as
    /// the first group under the ATC.
    const fn focal_first(&self) -> bool {
        matches!(
            self,
            Self::Nearest(_) | Self::Optimal(_) | Self::Full(_) | Self::RandomEligible(_)
        )
    }
}

/// `matchit(method = "nearest")`: each focal unit, in the order of
/// `m_order`, takes the nearest units of the other group.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Nearest {
    /// Units of the other group per focal unit, `ratio`. Default 1.
    pub ratio: usize,
    /// Let a unit of the other group serve several focal units, `replace`.
    /// Default false.
    pub replace: bool,
    /// The widest distance of a pair, `caliper` with its unit. Default none.
    pub caliper: Option<Caliper>,
    /// The order the focal units take their matches in, `m.order`. Default:
    /// the largest score first (the smallest under the ATC) for a score
    /// distance, the data order for a covariate distance.
    pub m_order: Option<Order>,
}

impl Default for Nearest {
    fn default() -> Self {
        Self {
            ratio: 1,
            replace: false,
            caliper: None,
            m_order: None,
        }
    }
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
}

impl Default for Optimal {
    fn default() -> Self {
        Self { ratio: 1 }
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
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Distance {
    /// The difference of propensity scores fitted from the covariates,
    /// `distance = "glm"`.
    Propensity(Propensity),
    /// The Mahalanobis distance of the covariates with the pooled
    /// within-group covariance, `distance = "mahalanobis"`.
    Mahalanobis,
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
    /// No distance: exact matching, coarsened exact matching and random
    /// choice among the eligible.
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
}

/// A propensity score fitted by a generalised linear model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Propensity {
    /// The link, `link`. Default logit.
    pub link: Link,
    /// The scale the score is compared on. Default the probability.
    pub scale: Scale,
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
    /// use epistat_core::Estimand;
    /// use epistat_matching::treatment::{Method, Nearest, Options, Order};
    ///
    /// assert!(Options::default().check().is_ok());
    /// // Nearest neighbour matching in the data order draws nothing.
    /// let seeded = Options { seed: Some(7), ..Options::default() };
    /// assert!(seeded.check().is_err());
    /// // A random order needs the seed.
    /// let random = Options {
    ///     method: Method::Nearest(Nearest { m_order: Some(Order::Random), ..Nearest::default() }),
    ///     ..Options::default()
    /// };
    /// assert!(random.check().is_err());
    /// assert!(Options { seed: Some(7), ..random }.check().is_ok());
    /// // Pairs have no weights for the ATE.
    /// assert!(Options { estimand: Estimand::Ate, ..Options::default() }.check().is_err());
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedEstimand`] for an estimand the method does not
    /// target; [`Error::Option`] naming the option for: a seed given to a
    /// method that draws nothing or missing from one that draws (`seed`); a
    /// ratio of 0 (`ratio`); a caliper that is negative or not finite, or in
    /// standard deviations on a covariate distance (`caliper`); `m_order`
    /// largest or smallest without a score, closest or farthest with
    /// replacement (`m_order`); a distance the method does not read, or no
    /// distance where one is needed (`distance`); covariates named for a
    /// distance that reads none (`covariates`); full matching's limits out
    /// of range (`full`); 0 subclasses (`subclass`); a constraint that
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
        match (method.draws(), self.seed) {
            (true, None) => {
                return Err(Error::option(
                    "seed",
                    format!(
                        "{} draws at random with these options; give the seed of the draws",
                        describe(method)
                    ),
                ));
            }
            (false, Some(_)) => {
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
        self.to_spec(self.spec_distance(std::collections::BTreeMap::new()))
            .validate()
    }

    /// The distance of the spec: the scores of a score distance, the
    /// covariates of a covariate distance, none otherwise.
    pub(crate) fn spec_distance(
        &self,
        scores: std::collections::BTreeMap<String, f64>,
    ) -> DistanceSpec {
        match &self.distance {
            Distance::Propensity(_) | Distance::Score { .. } => DistanceSpec::Scores {
                scores,
                caliper: None,
            },
            Distance::None => DistanceSpec::default(),
            Distance::Mahalanobis | Distance::Euclidean { .. } => {
                self.covariate_distance().unwrap_or_default()
            }
        }
    }

    fn check_distance(&self) -> Result<(), Error> {
        let reads_distance = !matches!(
            self.method,
            Method::Exact | Method::Cem(_) | Method::RandomEligible(_)
        );
        match (&self.distance, reads_distance) {
            (Distance::None, true) => {
                return Err(Error::option(
                    "distance",
                    format!(
                        "{} needs a distance; set one, such as Distance::Propensity",
                        describe(&self.method)
                    ),
                ));
            }
            (Distance::None, false) => {}
            (_, false) => {
                return Err(Error::option(
                    "distance",
                    format!(
                        "{} reads no distance; set distance to Distance::None",
                        describe(&self.method)
                    ),
                ));
            }
            (Distance::Score { column }, true) if column.is_empty() => {
                return Err(Error::option("distance", "the score column has no name"));
            }
            _ => {}
        }
        let reads_covariates = match self.method {
            Method::Exact | Method::Cem(_) => true,
            Method::RandomEligible(_) => false,
            _ => !matches!(self.distance, Distance::Score { .. }),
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
        let covariate_distance = matches!(
            self.distance,
            Distance::Mahalanobis | Distance::Euclidean { .. }
        );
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
                             Mahalanobis or Euclidean distance does not have; use data, random, \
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
                    _ => {}
                }
            }
            Method::Optimal(optimal) => ratio(optimal.ratio)?,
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
                Method::Exact | Method::Quick(_) => {
                    matches!(constraint.rule(), Rule::Exact { .. })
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

    /// The spec the options run as, with `distance` the distance of the
    /// spec (the scores once the data are read).
    pub(crate) fn to_spec(&self, distance: DistanceSpec) -> MatchSpec {
        let mut spec = MatchSpec {
            estimand: self.estimand,
            // The seed of a method that draws nothing is never read.
            seed: Some(self.seed.unwrap_or(0)),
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
        let units = |caliper: Option<Caliper>| caliper.map(Caliper::width);
        match &self.method {
            Method::Nearest(nearest) => {
                spec.method = MatchMethod::Nearest;
                spec.ratio = nearest.ratio;
                spec.replace = nearest.replace;
                spec.nearest = NearestSpec {
                    m_order: nearest.m_order.map(order_spec),
                    ..NearestSpec::default()
                };
                if matches!(nearest.caliper, Some(Caliper::Sd(_))) {
                    spec.std_caliper = StdCaliperSpec::All(true);
                }
                spec.distance = with_caliper(distance, units(nearest.caliper));
            }
            Method::Optimal(optimal) => {
                spec.method = MatchMethod::Optimal;
                spec.ratio = optimal.ratio;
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
            Method::Cem(_) => {
                spec.method = MatchMethod::Cem;
                spec.estimand = Estimand::Att;
                // Filled from the data's columns by the run.
                spec.cem.variables = vec![crate::spec::CemVariableSpec::Categorical {
                    name: String::new(),
                    groups: Vec::new(),
                }];
            }
            Method::RandomEligible(random) => {
                spec.method = MatchMethod::Random;
                spec.ratio = random.ratio;
                spec.replace = random.replace;
            }
        }
        spec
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
    pub(crate) fn covariate_distance(&self) -> Option<DistanceSpec> {
        match self.distance {
            Distance::Mahalanobis => Some(DistanceSpec::Mahalanobis {
                covariates: self.covariates_spec(),
                covariance: CovarianceSpec::default(),
                transform: TransformSpec::default(),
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
        Method::Subclass(subclass) => format!("subclassification into {}", subclass.n),
        Method::Exact => "exact matching".to_string(),
        Method::Cem(_) => "coarsened exact matching".to_string(),
        Method::RandomEligible(random) => format!(
            "{}:1 random choice among the eligible {} replacement",
            random.ratio,
            if random.replace { "with" } else { "without" }
        ),
    }
}

#[cfg(test)]
mod tests;
