//! [`run`]: the passes of risk-set matching on the role-transition engine.
//!
//! Each pass is one transition job over the rows of the cohort's columnar
//! `Cohort`, with the cohort's id order, so the cases are taken and the
//! pools listed in the order of the ids. A risk-set policy over bitsets of
//! the rows matched as cases and drawn as controls in earlier passes, and of
//! `can_be_case` and `comparator_until`, gives each control the span of days
//! it is at risk, so the engine keeps the risk sets by its sweep.

use std::collections::HashMap;

use chrono::{Datelike, NaiveDate};
use rapidhash::RapidHashMap;

use super::{ControlReuse, Options, PassSeeds};
use crate::cohort::CohortRow;
use crate::constraints::{MustBeAlive, MustBeResidentInSpells, ResidenceSpell, caliper_on_field};
use crate::matched::{
    DataKey, MatchKind, Matched, MatchedParts, PassSummary, Role, Unmatched, UnmatchedUnit,
};
use crate::named_constraints::Rule;
use crate::role_transition::RecordedOutcome;
use crate::role_transition::is_case_before_age_limit;
use crate::types::{BirthDateWindowDays, MatchRatio, RoleTransitionRecord};
use crate::views::ExactMissing;
use crate::{
    AgeLimitYears, AtRiskSpan, ColumnKind, DefaultRiskSetPolicy, DistanceConfig, Error, MatchJob,
    MatchingRecord, RiskSetCohort, RiskSetPolicy, RoleIndexedRecord,
};

type Rec<'c> = RoleTransitionRecord<CohortRow<'c>>;

/// A window wider than the distance between any two dates, for a match
/// without a birth window: the engine's index then takes the whole stratum.
const NO_BIRTH_WINDOW: i32 = i32::MAX;

/// Who may be a case and who is at risk as a control in one pass.
struct PassPolicy<'p> {
    can_be_case: &'p [bool],
    /// Rows matched as cases in an earlier pass.
    matched: &'p [bool],
    /// Rows drawn as controls in an earlier pass, under `ControlReuse::Once`.
    drawn: &'p [bool],
    comparator_until: Option<&'p [Option<NaiveDate>]>,
}

impl PassPolicy<'_> {
    fn until(&self, row: usize) -> Option<NaiveDate> {
        self.comparator_until.and_then(|until| until[row])
    }
}

impl<'c> RiskSetPolicy<Rec<'c>> for PassPolicy<'_> {
    fn is_case_eligible(&self, row: &Rec<'c>, age_limit_years: Option<u8>) -> bool {
        let index = row.record.index();
        self.can_be_case[index]
            && !self.matched[index]
            && DefaultRiskSetPolicy.is_case_eligible(row, age_limit_years)
    }

    fn is_control_at_risk(
        &self,
        case: &Rec<'c>,
        control: &Rec<'c>,
        case_event_date: NaiveDate,
    ) -> bool {
        let index = control.record.index();
        !self.drawn[index]
            && self
                .until(index)
                .is_none_or(|until| until > case_event_date)
            && DefaultRiskSetPolicy.is_control_at_risk(case, control, case_event_date)
    }

    fn control_at_risk_span(&self, control: &Rec<'c>) -> Option<AtRiskSpan> {
        let index = control.record.index();
        Some(if self.drawn[index] {
            AtRiskSpan::Never
        } else {
            AtRiskSpan::of_default_rule(control).ending_by(self.until(index))
        })
    }
}

fn death_date<R: RoleIndexedRecord>(record: &R) -> Option<NaiveDate> {
    record.death_date()
}

/// The days of a date since 1970-01-01.
fn unix_days(date: NaiveDate) -> i64 {
    i64::from(date.num_days_from_ce() - crate::UNIX_EPOCH_DAYS_FROM_CE)
}

/// The options read against the cohort: the columns they name checked, and
/// what each pass needs.
struct Prepared<'o> {
    options: &'o Options,
    /// The exact keys of every pass, the pass's own and then those of the
    /// exact constraints.
    keys: Vec<Vec<String>>,
    /// The calipers: column, width and missing-value policy.
    calipers: Vec<(&'o str, f64, crate::CaliperMissing)>,
    birth_window: i32,
}

fn prepare<'o>(
    cohort: &RiskSetCohort,
    options: &'o Options,
    cases: &[bool],
) -> Result<Prepared<'o>, Error> {
    let n_cases = cases.iter().filter(|&&case| case).count();
    epistat_core::check::non_empty(
        "the cases (rows with an index date that may be a case)",
        n_cases,
    )?;
    if options.resident && !cohort.has_residence() {
        return Err(Error::option(
            "resident",
            "the cohort has no residence spells or emigration dates; give them with \
             RiskSetCohortBuilder::residence, or set resident to false",
        ));
    }
    let mut exact_constraints = Vec::new();
    let mut calipers = Vec::new();
    let mut birth_window = NO_BIRTH_WINDOW;
    for constraint in &options.constraints {
        match constraint.rule() {
            Rule::Exact { column } => {
                cohort.check_exact_key(column, constraint.exact_missing())?;
                exact_constraints.push(column.clone());
            }
            Rule::Within { column, width } => {
                check_caliper(cohort, column, ColumnKind::Numeric, constraint, cases)?;
                calipers.push((column.as_str(), *width, constraint.caliper_missing()));
            }
            Rule::WithinDays { column, days } => {
                check_caliper(cohort, column, ColumnKind::Date, constraint, cases)?;
                calipers.push((
                    column.as_str(),
                    f64::from(*days),
                    constraint.caliper_missing(),
                ));
            }
            Rule::BirthWindow { days } => {
                birth_window = i32::try_from(*days).map_err(|_| {
                    Error::option(
                        "constraints",
                        format!("a birth window of {days} days is beyond any two dates"),
                    )
                })?;
            }
        }
    }
    let mut keys = Vec::with_capacity(options.passes.len());
    for pass in &options.passes {
        for key in &pass.exact {
            cohort.check_exact_key(key, pass.missing)?;
        }
        let mut pass_keys = pass.exact.clone();
        for key in &exact_constraints {
            if !pass_keys.contains(key) {
                pass_keys.push(key.clone());
            }
        }
        keys.push(pass_keys);
    }
    if let Some(score) = &options.score {
        expect_kind(cohort, score, ColumnKind::Numeric)?;
    }
    Ok(Prepared {
        options,
        keys,
        calipers,
        birth_window,
    })
}

fn expect_kind(cohort: &RiskSetCohort, column: &str, expected: ColumnKind) -> Result<(), Error> {
    let found = cohort.column_kind(column)?;
    if found == expected {
        Ok(())
    } else {
        Err(Error::WrongColumnKind {
            name: column.to_string(),
            expected,
            found,
        })
    }
}

/// Refuses a caliper on a column of another kind, and under
/// [`CaliperMissing::Refuse`](crate::CaliperMissing::Refuse) one that no case,
/// or no one, has a value in: it would refuse every pair.
fn check_caliper(
    cohort: &RiskSetCohort,
    column: &str,
    kind: ColumnKind,
    constraint: &crate::Constraint,
    cases: &[bool],
) -> Result<(), Error> {
    expect_kind(cohort, column, kind)?;
    if constraint.caliper_missing() != crate::CaliperMissing::Refuse {
        return Ok(());
    }
    let has = |row: usize| {
        cohort
            .cohort()
            .row(row)
            .and_then(|record| record.numeric(column))
            .is_some()
    };
    let group = if !(0..cases.len()).any(|row| cases[row] && has(row)) {
        Some("case")
    } else if !(0..cases.len()).any(has) {
        Some("control")
    } else {
        None
    };
    match group {
        Some(group) => Err(Error::option(
            "constraints",
            format!(
                "no {group} has a value of {column}, so the caliper refuses every pair; \
                 give the values or set on_missing(CaliperMissing::MatchMissing)"
            ),
        )),
        None => Ok(()),
    }
}

/// The state carried from one pass to the next.
struct Cascade {
    matched: Vec<bool>,
    drawn: Vec<bool>,
}

/// Runs one pass.
fn run_pass<'c>(
    cohort: &'c RiskSetCohort,
    records: &[Rec<'c>],
    prepared: &Prepared<'_>,
    pass: usize,
    seed: u64,
    cascade: &Cascade,
) -> Result<RecordedOutcome, Error> {
    let options = prepared.options;
    let (primary, fallbacks) = options.ratio.primary_and_fallbacks();
    let ratio = |n: usize| MatchRatio::new(n).expect("a ratio is not 0");
    let window =
        BirthDateWindowDays::new(prepared.birth_window).expect("a birth window is not negative");
    let alive: Vec<MustBeAlive<_>> = if options.alive {
        vec![MustBeAlive::at_index_date(death_date::<Rec<'c>>)]
    } else {
        Vec::new()
    };
    let residence = cohort.residence();
    let periods = move |record: &Rec<'c>| -> Option<&'c [ResidenceSpell]> {
        residence.and_then(|periods| periods[record.record.index()].as_deref())
    };
    let resident: Vec<MustBeResidentInSpells<'_, _>> = if options.resident {
        vec![MustBeResidentInSpells::at_index_date(periods)]
    } else {
        Vec::new()
    };
    let calipers: Vec<_> = prepared
        .calipers
        .iter()
        .map(|&(column, width, missing)| {
            caliper_on_field::<Rec<'c>>(column, width).on_missing(missing)
        })
        .collect();
    let policy = PassPolicy {
        can_be_case: cohort.can_be_case(),
        matched: &cascade.matched,
        drawn: &cascade.drawn,
        comparator_until: cohort.comparator_until(),
    };
    let mut job = MatchJob::new_transition(records, seed)
        .with_id_order(Some(cohort.id_order()))
        .with_ratio(ratio(primary))
        .with_ratio_fallback(fallbacks.into_iter().map(ratio).collect())
        .with_birth_window(window)
        .with_replacement(options.controls == ControlReuse::Replace)
        .with_exact_matches(prepared.keys[pass].iter().cloned())
        .with_common_support(options.common_support)
        .with_constraints(alive)
        .with_constraints(resident)
        .with_constraints(calipers)
        .with_risk_set_policy(policy);
    if let Some(limit) = options.age_limit {
        job = job.with_age_limit(AgeLimitYears::new(limit.years()).expect("checked: not 0"));
    }
    if let Some(score) = &options.score {
        let scores: RapidHashMap<String, f64> = records
            .iter()
            .filter_map(|record| Some((record.id().to_string(), record.numeric(score)?)))
            .collect();
        job = job.with_distance_config(DistanceConfig::propensity_score_map(scores, None));
    }
    job.run_recorded()
}

/// Matches the cases of `cohort` with checked `options`.
pub(super) fn run(cohort: &RiskSetCohort, options: &Options) -> Result<Matched, Error> {
    let records = cohort.cohort().risk_set_rows();
    let n = records.len();
    let can_be_case = cohort.can_be_case();
    let cases: Vec<bool> = records
        .iter()
        .zip(can_be_case)
        .map(|(record, &can)| can && record.transition_date.is_some())
        .collect();
    let prepared = prepare(cohort, options, &cases)?;
    let over_age: Vec<bool> = records
        .iter()
        .zip(&cases)
        .map(|(record, &case)| {
            case && options
                .age_limit
                .is_some_and(|limit| !is_case_before_age_limit(record, Some(limit.years())))
        })
        .collect();
    let row_of: HashMap<&str, u32> = records
        .iter()
        .enumerate()
        .map(|(row, record)| (record.id(), u32::try_from(row).expect("rows fit u32")))
        .collect();

    let mut cascade = Cascade {
        matched: vec![false; n],
        drawn: vec![false; n],
    };
    // The last pass that tried each case, and whether it discarded the case.
    let mut last_pass: Vec<Option<u16>> = vec![None; n];
    let mut discarded = vec![false; n];
    // The reason the last pass that tried each case gave it.
    let mut reason_of: Vec<Option<Unmatched>> = vec![None; n];
    let mut sets: Vec<(u32, u16, Vec<u32>)> = Vec::new();
    let mut passes = Vec::with_capacity(options.passes.len());
    let mut engine = Vec::with_capacity(options.passes.len());
    let mut left = true;
    for (k, pass) in options.passes.iter().enumerate() {
        let index = u16::try_from(k).expect("checked: at most u16::MAX passes");
        let seed = options.pass_seeds.seed(options.seed, k as u64);
        if !left {
            passes.push(PassSummary {
                name: pass.name.clone(),
                ran: false,
                seed: Some(seed),
                cases: 0,
                matched: 0,
                unmatched: 0,
                discarded: 0,
                set_sizes: Vec::new(),
            });
            engine.push(None);
            continue;
        }
        let RecordedOutcome {
            outcome,
            unmatched: reasons,
        } = run_pass(cohort, &records, &prepared, k, seed, &cascade)?;
        for row in 0..n {
            if cases[row] && !over_age[row] && !cascade.matched[row] {
                last_pass[row] = Some(index);
                discarded[row] = false;
                reason_of[row] = None;
            }
        }
        for (row, reason) in reasons {
            reason_of[row] = Some(reason);
        }
        for id in &outcome.diagnostics.common_support_trimmed_ids.cases {
            discarded[row_of[id.as_str()] as usize] = true;
        }
        for pair in &outcome.pairs {
            let case = row_of[pair.case_id.as_str()];
            let control = row_of[pair.control_id.as_str()];
            match sets.last_mut() {
                Some((focal, set_pass, controls)) if *focal == case && *set_pass == index => {
                    controls.push(control);
                }
                _ => sets.push((case, index, vec![control])),
            }
            cascade.matched[case as usize] = true;
            if options.controls == ControlReuse::Once {
                cascade.drawn[control as usize] = true;
            }
        }
        let trimmed = outcome.diagnostics.common_support_trimmed_cases;
        passes.push(PassSummary {
            name: pass.name.clone(),
            ran: true,
            seed: Some(seed),
            cases: outcome.diagnostics.total_cases_evaluated,
            matched: outcome.matched_cases,
            unmatched: outcome.unmatched_cases,
            discarded: trimmed,
            set_sizes: Vec::new(),
        });
        left = outcome.unmatched_cases + trimmed > 0;
        let mut kept = outcome;
        kept.pairs = Vec::new();
        engine.push(Some(kept));
    }

    let mut unmatched = Vec::new();
    let n_cases = cases.iter().filter(|&&case| case).count();
    for row in 0..n {
        if !cases[row] || cascade.matched[row] {
            continue;
        }
        let reason = if over_age[row] {
            Unmatched::OverAgeLimit
        } else if discarded[row] {
            Unmatched::Discarded
        } else if let Some(reason) = reason_of[row].take() {
            reason
        } else {
            return Err(Error::Unaccounted {
                cases: n_cases,
                accounted: sets.len() + unmatched.len(),
            });
        };
        unmatched.push(UnmatchedUnit {
            row: u32::try_from(row).expect("rows fit u32"),
            role: Role::Case,
            reason,
            pass: last_pass[row],
        });
    }
    if sets.len() + unmatched.len() != n_cases {
        return Err(Error::Unaccounted {
            cases: n_cases,
            accounted: sets.len() + unmatched.len(),
        });
    }
    let set_index_day = sets
        .iter()
        .map(|&(case, _, _)| {
            records[case as usize]
                .transition_date
                .map(unix_days)
                .expect("a case has an index date")
        })
        .collect();
    let case_day = records
        .iter()
        .zip(&cases)
        .map(|(record, &case)| record.transition_date.filter(|_| case).map(unix_days))
        .collect();
    let order = cohort.id_order();
    let rank = (0..n).map(|row| order.rank(row)).collect();
    let header = header(cohort, options, &cases, &records);
    Ok(Matched::from_parts(MatchedParts {
        n_rows: n,
        kind: MatchKind::Pairs,
        focal_role: Role::Case,
        other_role: Role::Control,
        n_focal: n_cases,
        n_other: n,
        estimand: None,
        header,
        sets,
        set_index_day: Some(set_index_day),
        case_day: Some(case_day),
        replacement: options.controls == ControlReuse::Replace,
        rank,
        unmatched,
        unlisted: 0,
        passes,
        engine,
        distance: None,
        propensity: None,
        strata: None,
        other_discarded: Vec::new(),
        sampling_weights: None,
        report: None,
        data_key: Some(DataKey::of_risk_set(cohort)),
        score_subclasses: false,
    }))
}

/// The lines `Display` prints above the passes: the design and what the
/// cohort lacked for it.
fn header(
    cohort: &RiskSetCohort,
    options: &Options,
    cases: &[bool],
    records: &[Rec<'_>],
) -> Vec<String> {
    let n_passes = options.passes.len();
    let reuse = match options.controls {
        ControlReuse::Once => "controls drawn once",
        ControlReuse::Replace => "controls drawn with replacement",
    };
    let seeds = match options.pass_seeds {
        PassSeeds::Replicate => "",
        PassSeeds::Legacy => " (legacy pass seeds)",
    };
    let ratio = &options.ratio;
    let mut lines = vec![format!(
        "Risk-set matching: {n_passes} pass{}, {ratio}, {reuse}, seed {}{seeds}",
        if n_passes == 1 { "" } else { "es" },
        options.seed
    )];
    let mut rules = Vec::new();
    let mut window = "no birth window".to_string();
    let mut constraints = Vec::new();
    for constraint in &options.constraints {
        match constraint.rule() {
            Rule::BirthWindow { days } => window = format!("birth window {days} days"),
            Rule::Exact { column } => constraints.push(format!("{column} exact")),
            Rule::Within { column, width } => constraints.push(format!("{column} within {width}")),
            Rule::WithinDays { column, days } => {
                constraints.push(format!("{column} within {days} days"));
            }
        }
    }
    rules.push(window);
    if options.alive {
        rules.push(if cohort.has_death_dates() {
            "alive".to_string()
        } else {
            "alive: no death dates given".to_string()
        });
    }
    if options.resident {
        rules.push("resident".to_string());
    }
    if let Some(limit) = options.age_limit {
        rules.push(format!("age limit {} civil years", limit.years()));
    }
    lines.push(format!("  {}", rules.join("; ")));
    if !constraints.is_empty() {
        lines.push(format!("  constraints  {}", constraints.join(", ")));
    }
    let not_cases = records
        .iter()
        .zip(cases)
        .filter(|(record, case)| !**case && record.transition_date.is_some())
        .count();
    if not_cases > 0 {
        lines.push(format!("  index dates that are not cases: {not_cases}"));
    }
    if options
        .passes
        .iter()
        .any(|pass| pass.missing == ExactMissing::OwnLevel)
    {
        lines.push("  a null exact key is a level of its own".to_string());
    }
    lines
}
