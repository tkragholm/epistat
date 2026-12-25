//! Risk-set matching: cases matched to controls still at risk on each case's
//! index date, incidence-density sampling as `Epi::ccwc()` does it, with the
//! rules of a register study.
//!
//! [`match_cases`] takes a [`RiskSetCohort`] and [`Options`]. A person whose
//! index date is set and who may be a case is a case on that date, unless
//! the date is at or past the age limit. Everyone is a comparator from entry
//! up to but not including their own index date, their `comparator_until`
//! date and their death, on the days they are resident. A case is matched to
//! controls drawn at random among those at risk on its index date who pass
//! the exact keys of the pass and the constraints.
//!
//! The passes are a cascade: the cases a pass leaves unmatched go to the next
//! pass, which has other exact keys (municipality, then region). A case
//! matched in one pass is no case in a later one and stays a comparator
//! there for cases indexed before it. Under [`ControlReuse::Once`] a person
//! is drawn as a control at most once in the whole run. The draw does not
//! depend on row order: cases are taken by index date and then id, and each
//! pool is in id order.
//!
//! The defaults hold the rules every register study shares (alive and
//! resident on the index date, not yet a case, a control drawn once) and
//! leave out what differs from study to study: the seed and the ratio have no
//! default, and there is no birth window and no age limit unless the options
//! give them. Dates are ignored unless a constraint asks for them.
//!
//! | option | default | `Epi::ccwc()` |
//! |---|---|---|
//! | seed | none, required | `set.seed()` |
//! | ratio | none, required | `controls = 1` |
//! | passes | one, no exact keys | `match =`, one pass |
//! | constraints | none, so no birth window | none |
//! | alive | true | through `exit` |
//! | resident | true, refused without residence data | none |
//! | age limit | none | none |
//! | control reuse | drawn once across the passes | independent per risk set |
//! | pass seeds | `replicate_seed(seed, k)` for pass `k` | |
//!
//! The dates need not be calendar dates. Measured from each person's start
//! of a prior drug, with that start as the birth date, a risk set is an
//! exposure set of the prevalent new-user design of Suissa, Moodie and
//! Dell'Aniello: a patient who moves to a second drug is matched to patients
//! on the prior drug alone for as long. The `prevalent_new_user` example
//! builds that design, with a time-conditional propensity score as a
//! caliper and the calendar start of the prior drug as another.

mod run;
mod table;

pub use crate::views::SpellEnd;
pub use table::{OtherPeople, RiskSet, SpellColumns};

use std::num::NonZeroU32;

use epistat_core::Seed;
use serde::{Deserialize, Serialize};

use crate::named_constraints::Rule;
use crate::views::ExactMissing;
use crate::{CommonSupport, Constraint, Error, Matched, RiskSetCohort};

/// Matches the cases of `cohort` to controls at risk on their index dates.
///
/// Every case is in the result: the case of a matched set, or in
/// [`Matched::unmatched`] with a reason.
///
/// A register study's design on a small cohort: same sex and municipality,
/// birth within 30 days, both parents' birth years within 1, alive and
/// resident, not yet diagnosed, 4 controls with 3 and 2 accepted, then a second
/// pass on region for the cases the first pass left, without drawing a control
/// twice.
///
/// ```
/// use epistat_matching::risk_set::{self, AgeLimit, Pass, Ratio};
/// use epistat_matching::{CaliperMissing, Constraint, Seed};
/// use epistat_matching::engine::{DateCol, Residence, RiskSetCohort, SpellEnd};
///
/// // Two cases (c1, c2) and twelve others, born within a few days of each
/// // other; days since 1970-01-01.
/// let ids: Vec<String> = (0..14).map(|i| if i < 2 { format!("c{}", i + 1) } else { format!("p{i:02}") }).collect();
/// let birth: Vec<i64> = (0..14).map(|i| 14_610 + i % 5).collect();
/// let diagnosis: Vec<Option<i64>> = (0..14).map(|i| (i < 2).then_some(15_500)).collect();
/// let exposed = vec![true; 14];
/// let until: Vec<Option<i64>> = vec![None; 14];
/// let death: Vec<Option<i64>> = (0..14).map(|i| (i == 13).then_some(15_000)).collect();
/// let sex: Vec<&str> = vec!["F"; 14];
/// // c1's municipality has three others; c2's has none, so c2 is matched
/// // in its region.
/// let municipality: Vec<&str> = (0..14).map(|i| match i { 0 | 2..=4 => "101", 1 => "102", _ => "103" }).collect();
/// let region: Vec<&str> = vec!["R1"; 14];
/// let mother: Vec<Option<f64>> = (0..14).map(|i| Some(1975.0 + f64::from(i % 2))).collect();
/// let father: Vec<Option<f64>> = (0..14).map(|i| Some(1973.0 + f64::from(i % 3 == 0))).collect();
/// let spell_person = ["p05"];
/// let resident_from = [Some(14_615_i64)];
/// let resident_to = [Some(15_200_i64)];
///
/// let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth))
///     .index_date(DateCol::unix_days(&diagnosis))
///     .can_be_case(&exposed)
///     .comparator_until(DateCol::unix_days(&until))
///     .death_date(DateCol::unix_days(&death))
///     .residence(Residence::spells(
///         &spell_person,
///         DateCol::unix_days(&resident_from[..]),
///         DateCol::unix_days(&resident_to[..]),
///         SpellEnd::Exclusive,
///     ))
///     .categorical("sex", &sex)
///     .categorical("municipality", &municipality)
///     .categorical("region", &region)
///     .numeric("mother_birth_year", &mother)
///     .numeric("father_birth_year", &father)
///     .build()?;
///
/// let options = risk_set::Options {
///     passes: vec![
///         Pass::new("municipality", ["sex", "municipality"]),
///         Pass::new("region", ["sex", "region"]),
///     ],
///     constraints: vec![
///         Constraint::birth_window(30),
///         Constraint::within("mother_birth_year", 1.0).on_missing(CaliperMissing::Refuse),
///         Constraint::within("father_birth_year", 1.0).on_missing(CaliperMissing::Refuse),
///     ],
///     age_limit: Some(AgeLimit::civil_years(6)),
///     ..risk_set::Options::new(Seed(20_261_128), Ratio::tiers([4, 3, 2])?)
/// };
///
/// let matched = risk_set::match_cases(&cohort, &options)?;
/// println!("{matched}");
/// // c1 finds three controls in its municipality, c2 four in its region.
/// let sizes: Vec<usize> = matched.sets().map(|set| set.controls().len()).collect();
/// assert_eq!(sizes, [3, 4]);
/// assert!(matched.unmatched().is_empty());
/// # Ok::<(), epistat_matching::Error>(())
/// ```
///
/// # Errors
///
/// The refusals of [`Options::check`]; then, when the options meet the
/// cohort, a cohort without a case ([`Error::Input`]), a column the options
/// name that the cohort does not have ([`Error::UnknownColumn`]) or that is
/// of another kind ([`Error::WrongColumnKind`]), a null exact key that is
/// not a level of its own ([`Error::NullKey`]) and `resident` without
/// residence data (`Error::Option` for `resident`). A case without controls
/// is not an error. Nor is a caliper column that no case has a value in,
/// every value null or only controls': under [`CaliperMissing::Refuse`] it
/// refuses every pair, so every case is listed in
/// [`Matched::unmatched`](crate::Matched::unmatched) with its reason, as a
/// case whose own value is null is, and `Display` names the column. A
/// column the cohort does not have is still [`Error::UnknownColumn`].
///
/// [`CaliperMissing::Refuse`]: crate::CaliperMissing::Refuse
pub fn match_cases(cohort: &RiskSetCohort, options: &Options) -> Result<Matched, Error> {
    Plan::new(options.clone())?.run(cohort)
}

/// Options checked once, to be run on several cohorts.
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

    /// Matches the cases of `cohort`; see [`match_cases`].
    ///
    /// # Errors
    ///
    /// The refusals of [`match_cases`] that need the cohort.
    pub fn run(&self, cohort: &RiskSetCohort) -> Result<Matched, Error> {
        run::run(cohort, &self.options)
    }
}

/// The options of risk-set matching. Write the ones that differ from the
/// defaults and take the rest from [`Options::new`], which has no default
/// for the seed and the ratio.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    /// The seed of the draws. Risk-set matching draws its controls at
    /// random, so there is always a seed.
    pub seed: Seed,
    /// Controls per case.
    pub ratio: Ratio,
    /// The passes of the cascade, in order. Default: one pass without exact
    /// keys.
    #[serde(default = "one_pass")]
    pub passes: Vec<Pass>,
    /// Rules every pair of every pass must satisfy. Default: none, so no
    /// birth window.
    #[serde(default)]
    pub constraints: Vec<Constraint>,
    /// Controls must be alive on the index date. Default: true. A cohort
    /// without death dates has everyone alive.
    #[serde(default = "yes")]
    pub alive: bool,
    /// Controls must be resident on the index date. Default: true, refused
    /// when the cohort has no residence data.
    #[serde(default = "yes")]
    pub resident: bool,
    /// A person is a case only if the index date is before this age.
    /// Default: none.
    #[serde(default)]
    pub age_limit: Option<AgeLimit>,
    /// Whether a person may be drawn as a control more than once. Default:
    /// once in the whole run.
    #[serde(default)]
    pub control_reuse: ControlReuse,
    /// Trim the cases and controls outside the common support of the score.
    /// Needs `score`. Default: none.
    #[serde(default)]
    pub common_support: Option<CommonSupport>,
    /// A numeric column of the cohort holding a score, read by
    /// `common_support`. Default: none.
    #[serde(default)]
    pub score: Option<String>,
    /// The seed of each pass. Default: [`PassSeeds::Replicate`].
    #[serde(default)]
    pub pass_seeds: PassSeeds,
}

fn one_pass() -> Vec<Pass> {
    vec![Pass::new("all", [])]
}

const fn yes() -> bool {
    true
}

impl Options {
    /// The options with every default. The seed and the ratio have none.
    #[must_use]
    pub fn new(seed: Seed, ratio: Ratio) -> Self {
        Self {
            seed,
            ratio,
            passes: one_pass(),
            constraints: Vec::new(),
            alive: true,
            resident: true,
            age_limit: None,
            control_reuse: ControlReuse::Once,
            common_support: None,
            score: None,
            pass_seeds: PassSeeds::Replicate,
        }
    }

    /// Checks the options without the data, so a binding can check a
    /// configuration when it reads it.
    ///
    /// # Errors
    ///
    /// [`Error::Option`] naming the option: `ratio` for a ratio of 0 or tiers
    /// that are not strictly descending; `passes` for no pass, a pass without
    /// a name, two passes of one name, a key repeated in a pass or a pass
    /// whose keys are those of the pass before; `constraints` for a
    /// constraint that [`Constraint::check`] refuses or two birth windows;
    /// `age_limit` for an age limit of 0; `common_support` without `score`.
    pub fn check(&self) -> Result<(), Error> {
        self.ratio.check()?;
        check_passes(&self.passes)?;
        for constraint in &self.constraints {
            constraint.check()?;
        }
        let windows = self
            .constraints
            .iter()
            .filter(|c| matches!(c.rule(), Rule::BirthWindow { .. }))
            .count();
        if windows > 1 {
            return Err(Error::option(
                "constraints",
                format!("{windows} birth windows; give one"),
            ));
        }
        if self.age_limit.is_some_and(|limit| limit.years == 0) {
            return Err(Error::option(
                "age_limit",
                "an age limit of 0 years makes no one a case; give 1 or more, or none",
            ));
        }
        if self.common_support.is_some() && self.score.is_none() {
            return Err(Error::option(
                "common_support",
                "common support is taken on a score; name the score column in `score`",
            ));
        }
        Ok(())
    }
}

fn check_passes(passes: &[Pass]) -> Result<(), Error> {
    let refuse = |message: String| Err(Error::option("passes", message));
    if passes.is_empty() {
        return refuse("no pass; give at least one".to_string());
    }
    if u16::try_from(passes.len()).is_err() {
        return refuse(format!("{} passes; give at most 65535", passes.len()));
    }
    for (k, pass) in passes.iter().enumerate() {
        if pass.name.is_empty() {
            return refuse(format!("pass {k} has no name"));
        }
        if passes[..k].iter().any(|earlier| earlier.name == pass.name) {
            return refuse(format!("two passes are called {}", pass.name));
        }
        for (i, key) in pass.exact.iter().enumerate() {
            if pass.exact[..i].contains(key) {
                return refuse(format!("pass {} names the key {key} twice", pass.name));
            }
        }
        if k > 0 {
            let before = &passes[k - 1];
            let mut a = before.exact.clone();
            let mut b = pass.exact.clone();
            a.sort();
            b.sort();
            if a == b {
                return refuse(format!(
                    "pass {} has the keys of pass {}, so it would find nothing new",
                    pass.name, before.name
                ));
            }
        }
    }
    Ok(())
}

/// One pass of the cascade: its name and its exact keys. The cases a pass
/// leaves unmatched go to the next.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pass {
    /// The name, as the result prints it.
    pub name: String,
    /// Categorical columns on which a case and its controls agree.
    #[serde(default)]
    pub exact: Vec<String>,
    /// What a null in an exact key is. Default: refused.
    #[serde(default)]
    pub missing: ExactMissing,
}

impl Pass {
    /// A pass called `name` with the exact keys `exact`.
    #[must_use]
    pub fn new<const N: usize>(name: &str, exact: [&str; N]) -> Self {
        Self {
            name: name.to_string(),
            exact: exact.iter().map(ToString::to_string).collect(),
            missing: ExactMissing::Refuse,
        }
    }

    /// A null in an exact key of this pass is a level of its own, so a null
    /// matches a null.
    #[must_use]
    pub const fn missing_as_level(mut self) -> Self {
        self.missing = ExactMissing::OwnLevel;
        self
    }
}

/// Controls per case.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ratio {
    /// Up to `n`: a case takes the controls it finds, 1 to `n`.
    UpTo(NonZeroU32),
    /// The first tier a case can fill, in strictly descending order. A case
    /// with fewer eligible controls than the last tier is unmatched.
    Tiers(Vec<NonZeroU32>),
}

impl Ratio {
    /// Up to `n` controls per case.
    ///
    /// # Errors
    ///
    /// [`Error::Option`] for `ratio` when `n` is 0.
    pub fn up_to(n: u32) -> Result<Self, Error> {
        Ok(Self::UpTo(nonzero(n)?))
    }

    /// Exactly `n` controls per case: a case with fewer is unmatched.
    ///
    /// # Errors
    ///
    /// [`Error::Option`] for `ratio` when `n` is 0.
    pub fn exactly(n: u32) -> Result<Self, Error> {
        Ok(Self::Tiers(vec![nonzero(n)?]))
    }

    /// The first of `tiers` a case can fill, for example 4, then 3, then 2.
    ///
    /// The tiers are an array written in the code or a list read at run
    /// time, such as a configuration's ratio and its fallbacks.
    ///
    /// ```
    /// use epistat_matching::risk_set::Ratio;
    ///
    /// let study_i = Ratio::tiers([4, 3, 2])?;
    /// let configured: Vec<u32> = vec![4, 3, 2];
    /// assert_eq!(Ratio::tiers(&configured)?, study_i);
    /// assert_eq!(study_i.to_string(), "ratio 4 then 3 then 2");
    ///
    /// assert!(Ratio::tiers([2, 3]).is_err());
    /// assert!(Ratio::tiers(&configured[..0]).is_err());
    /// # Ok::<(), epistat_matching::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Option`] for `ratio` when a tier is 0, or the tiers are empty
    /// or not strictly descending. They are not sorted for the caller, so a
    /// list given out of order or with a tier twice is refused, not read as
    /// another design.
    pub fn tiers(tiers: impl AsRef<[u32]>) -> Result<Self, Error> {
        let tiers = tiers
            .as_ref()
            .iter()
            .map(|&n| nonzero(n))
            .collect::<Result<Vec<_>, _>>()?;
        let ratio = Self::Tiers(tiers);
        ratio.check()?;
        Ok(ratio)
    }

    fn check(&self) -> Result<(), Error> {
        let Self::Tiers(tiers) = self else {
            return Ok(());
        };
        if tiers.is_empty() {
            return Err(Error::option("ratio", "no tier; give at least one"));
        }
        if tiers.windows(2).any(|pair| pair[0] <= pair[1]) {
            return Err(Error::option(
                "ratio",
                format!(
                    "the tiers {} are not strictly descending; write them largest first, each once",
                    tiers
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            ));
        }
        Ok(())
    }

    /// The engine's primary ratio and fallbacks: up to `n` is `n` with no
    /// fallback, and tiers are strict, so exactly `n` is `n` with the
    /// fallback `n`.
    fn primary_and_fallbacks(&self) -> (usize, Vec<usize>) {
        let size = |n: NonZeroU32| n.get() as usize;
        match self {
            Self::UpTo(n) => (size(*n), Vec::new()),
            Self::Tiers(tiers) if tiers.len() == 1 => (size(tiers[0]), vec![size(tiers[0])]),
            Self::Tiers(tiers) => (
                size(tiers[0]),
                tiers[1..].iter().copied().map(size).collect(),
            ),
        }
    }
}

impl std::fmt::Display for Ratio {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UpTo(n) => write!(f, "ratio up to {n}"),
            Self::Tiers(tiers) => {
                let tiers: Vec<String> = tiers.iter().map(ToString::to_string).collect();
                write!(f, "ratio {}", tiers.join(" then "))
            }
        }
    }
}

fn nonzero(n: u32) -> Result<NonZeroU32, Error> {
    NonZeroU32::new(n)
        .ok_or_else(|| Error::option("ratio", "a ratio of 0 matches nothing; give 1 or more"))
}

/// A person is a case only if the index date falls before this age.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgeLimit {
    years: u8,
}

impl AgeLimit {
    /// An age in civil years: a person born on 29 February has a birthday
    /// on 28 February in a common year.
    #[must_use]
    pub const fn civil_years(years: u8) -> Self {
        Self { years }
    }

    /// The age in whole years.
    #[must_use]
    pub const fn years(self) -> u8 {
        self.years
    }
}

/// Whether a person may be drawn as a control more than once: in risk-set
/// matching across the cases and passes of a run, in sequential trials
/// across the trials.
///
/// The two designs have different defaults. Risk-set matching of a cohort
/// to its comparators, [`RiskSet`], draws each control
/// [`Once`](Self::Once), so the matched comparison cohort has no person
/// twice and its persons are independent. Sequential trials draw with
/// [`Replace`](Self::Replace), as the design of Danaei et al. does: a
/// person eligible in several trials may be a control in each.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ControlReuse {
    /// A control is drawn at most once in the whole run. In sequential
    /// trials a person drawn as a control is not a control in a later
    /// trial, though still an initiator.
    #[default]
    Once,
    /// A control may serve any number of cases, as independent risk-set
    /// samples do in `Epi::ccwc()`, or any number of trials, the sequential
    /// trial design of Danaei et al.
    Replace,
}

/// The seed each pass draws from.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassSeeds {
    /// Pass `k`, from 0, draws from `epistat_rng::replicate_seed(seed, k)`,
    /// as the workspace derives the seed of a replicate.
    #[default]
    Replicate,
    /// Pass `k` draws from `seed + k` (wrapping), the seed rule of releases
    /// before 0.3, kept so that analyses drawn with it reproduce their
    /// matched sets.
    Legacy,
}

impl PassSeeds {
    /// The seed of pass `k`.
    #[must_use]
    pub const fn seed(self, seed: Seed, k: u64) -> Seed {
        match self {
            Self::Replicate => epistat_rng::replicate_seed(seed, k),
            Self::Legacy => Seed(seed.0.wrapping_add(k)),
        }
    }
}

#[cfg(test)]
mod tests;
