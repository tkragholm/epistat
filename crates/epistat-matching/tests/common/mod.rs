//! Synthetic cohort and risk-set policy shaped like a register-study caller.
//!
//! Shared by the golden tests and the benchmark, through the public API only.

#![allow(
    dead_code,
    reason = "each test binary uses only part of the shared module"
)]

use epistat_core::Seed;
use epistat_core::{Codes, Day};
use epistat_matching::constraints::caliper_on_field;
use epistat_matching::engine::{
    AgeLimitYears, BaseRecord, BirthDateWindowDays, MatchJob, MatchRatio, MatchedPair,
    MatchingRecord, PassOutcome, RoleTransitionRecord,
};
use epistat_matching::engine::{DateCol, Residence, RiskSetCohort};
use epistat_matching::engine::{DefaultRiskSetPolicy, RiskSetPolicy};
use epistat_matching::risk_set::{AgeLimit, Options, Pass, PassSeeds, Ratio};
use epistat_matching::{Constraint, Matched};
use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

pub struct Lcg(u64);

impl Lcg {
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Fast hasher for membership-only id sets.
#[derive(Default)]
pub struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(word))
                .wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
}

pub type IdSet = HashSet<u32, BuildHasherDefault<IdHasher>>;
pub type IdMap<V> = HashMap<u32, V, BuildHasherDefault<IdHasher>>;

pub struct Person {
    pub id: String,
    /// The code of `id`, its position among the cohort's ids in text order.
    pub code: u32,
    pub birth: Day,
    pub sex: &'static str,
    pub municipality: String,
    pub region: String,
    pub family: String,
    pub first_date: Option<Day>,
    pub death: Option<Day>,
    pub emigration: Option<Day>,
    pub exposed: bool,
    pub eligible_until: Option<Day>,
    pub parent_year: Option<f64>,
}

/// A cohort of `n` people of whom about `cases_per_mille` per thousand are exposed.
pub fn cohort(n: usize, cases_per_mille: u64, municipalities: u64, seed: u64) -> Vec<Person> {
    let mut rng = Lcg::new(seed);
    let base = Day::civil(2000, 1, 1).expect("valid date");
    let mut people: Vec<Person> = (0..n)
        .map(|i| {
            // Ids that do not sort in cohort order.
            let id = format!(
                "{:010}",
                (i as u64).wrapping_mul(2_654_435_761) % 9_999_999_967
            );
            let birth = base
                .checked_add_days(days(rng.below(5_800)))
                .expect("a day in range");
            let municipality = rng.below(municipalities);
            let exposed_draw = rng.below(1000);
            let exposed = exposed_draw < cases_per_mille;
            let other_date = rng.below(1000) < 50;
            let age_years = 1 + u32::try_from(rng.below(5)).unwrap();
            let first_date = if exposed || other_date {
                Some(
                    birth
                        .checked_add_months(i64::from(age_years * 12))
                        .unwrap()
                        .checked_add_days(days(rng.below(300)))
                        .expect("a day in range"),
                )
            } else {
                None
            };
            let death = (rng.below(1000) < 20).then(|| {
                birth
                    .checked_add_days(days(400 + rng.below(4_000)))
                    .expect("a day in range")
            });
            let emigration = (rng.below(1000) < 30).then(|| {
                birth
                    .checked_add_days(days(400 + rng.below(4_000)))
                    .expect("a day in range")
            });
            let eligible_until = (rng.below(1000) < 30).then(|| {
                birth
                    .checked_add_days(days(400 + rng.below(4_000)))
                    .expect("a day in range")
            });
            let parent_year = (rng.below(1000) >= 20).then(|| 1960.0 + rng.below(40) as f64);
            Person {
                id,
                code: 0,
                birth,
                sex: if rng.below(2) == 0 { "1" } else { "2" },
                municipality: format!("{:03}", 100 + municipality),
                region: format!("R{}", municipality % 5),
                family: format!("F{}", rng.below((n as u64 / 2).max(1))),
                first_date,
                death,
                emigration,
                exposed,
                eligible_until,
                parent_year,
            }
        })
        .collect();
    let codes = {
        let ids: Vec<&str> = people.iter().map(|p| p.id.as_str()).collect();
        Codes::from_labels(&ids)
            .expect("fewer than 2^32 people")
            .into_parts()
            .0
    };
    for (person, code) in people.iter_mut().zip(codes) {
        person.code = code;
    }
    people
}

/// The ids of `people` in text order, so that the id of code `c` is entry
/// `c`.
pub fn labels(people: &[Person]) -> Vec<String> {
    let mut labels: Vec<String> = people.iter().map(|p| p.id.clone()).collect();
    labels.sort_unstable();
    labels
}

#[derive(Clone, Copy)]
pub enum Level {
    Municipality,
    Region,
}

pub type Rec = RoleTransitionRecord<BaseRecord>;

pub fn records(people: &[Person], level: Level, with_family: bool, with_caliper: bool) -> Vec<Rec> {
    people
        .iter()
        .map(|p| {
            let mut r = BaseRecord::new(p.code, p.birth);
            r.strata.insert("sex".to_string(), p.sex.to_string());
            match level {
                Level::Municipality => {
                    r.strata
                        .insert("municipality".to_string(), p.municipality.clone());
                }
                Level::Region => {
                    r.strata.insert("region".to_string(), p.region.clone());
                }
            }
            if with_family {
                r.strata.insert("family".to_string(), p.family.clone());
            }
            if with_caliper && let Some(y) = p.parent_year {
                r = r.with_numeric("parent_year", y);
            }
            if let Some(d) = p.death {
                r = r.with_death_date(d);
            }
            if let Some(d) = p.emigration {
                r = r.with_emigration_date(d);
            }
            RoleTransitionRecord::from_record(r, p.first_date)
        })
        .collect()
}

pub struct PassPolicy<'a> {
    pub unexposed_ids: &'a IdSet,
    pub eligible_until: &'a IdMap<Day>,
    pub matched_case_ids: &'a IdSet,
    pub used_control_ids: &'a IdSet,
}

impl RiskSetPolicy<Rec> for PassPolicy<'_> {
    fn is_case_eligible(&self, row: &Rec, age_limit_years: Option<u8>) -> bool {
        !self.unexposed_ids.contains(&row.id())
            && !self.matched_case_ids.contains(&row.id())
            && DefaultRiskSetPolicy.is_case_eligible(row, age_limit_years)
    }

    fn is_control_at_risk(&self, case: &Rec, control: &Rec, case_event_date: Day) -> bool {
        !self.used_control_ids.contains(&control.id())
            && self
                .eligible_until
                .get(&control.id())
                .is_none_or(|until| *until > case_event_date)
            && DefaultRiskSetPolicy.is_control_at_risk(case, control, case_event_date)
    }
}

pub struct Sets {
    pub unexposed: IdSet,
    pub eligible_until: IdMap<Day>,
}

pub fn sets(people: &[Person]) -> Sets {
    Sets {
        unexposed: people
            .iter()
            .filter(|p| !p.exposed)
            .map(|p| p.code)
            .collect(),
        eligible_until: people
            .iter()
            .filter_map(|p| p.eligible_until.map(|d| (p.code, d)))
            .collect(),
    }
}

/// Two passes shaped like a register-study caller: municipality, then region
/// for the cases the first pass left unmatched.
pub fn two_pass(people: &[Person], seed: u64, with_caliper: bool) -> (PassOutcome, PassOutcome) {
    let s = sets(people);
    let none = IdSet::default();
    let ratio = MatchRatio::new(4).unwrap();
    let fallback = vec![MatchRatio::new(2).unwrap(), MatchRatio::new(1).unwrap()];
    let window = BirthDateWindowDays::new(30).unwrap();
    let age = AgeLimitYears::new(6).unwrap();
    let calipers = || {
        if with_caliper {
            vec![caliper_on_field::<Rec>("parent_year", 5.0)]
        } else {
            Vec::new()
        }
    };

    let muni_cohort = records(people, Level::Municipality, false, with_caliper);
    let pass1 = MatchJob::new_transition(&muni_cohort, Seed(seed))
        .with_ratio(ratio)
        .with_ratio_fallback(fallback.clone())
        .with_birth_window(window)
        .with_age_limit(age)
        .with_exact_matches(["sex", "municipality"])
        .with_alive_check()
        .with_resident_check()
        .with_constraints(calipers())
        .with_risk_set_policy(PassPolicy {
            unexposed_ids: &s.unexposed,
            eligible_until: &s.eligible_until,
            matched_case_ids: &none,
            used_control_ids: &none,
        })
        .run()
        .expect("a valid job");
    let matched: IdSet = pass1.pairs().iter().map(|p| p.case_id).collect();
    let used: IdSet = pass1.pairs().iter().map(|p| p.control_id).collect();

    let region_cohort = records(people, Level::Region, false, with_caliper);
    let pass2 = MatchJob::new_transition(&region_cohort, Seed(seed.wrapping_add(1)))
        .with_ratio(ratio)
        .with_ratio_fallback(fallback)
        .with_birth_window(window)
        .with_age_limit(age)
        .with_exact_matches(["sex", "region"])
        .with_alive_check()
        .with_resident_check()
        .with_constraints(calipers())
        .with_risk_set_policy(PassPolicy {
            unexposed_ids: &s.unexposed,
            eligible_until: &s.eligible_until,
            matched_case_ids: &matched,
            used_control_ids: &used,
        })
        .run()
        .expect("a valid job");
    (pass1, pass2)
}

/// A whole number of days from a small draw.
fn days(n: u64) -> i64 {
    i64::try_from(n).expect("draws are far below i64::MAX")
}

/// The debug rendering of an outcome with `avg_controls_per_case` written as
/// the plain number the golden hashes were taken with: `Some(x)` as `x`, and
/// `None` as `0.0`.
pub fn golden_debug(outcome: &PassOutcome, labels: &[String]) -> String {
    let text = recorded_names(&relabel(&format!("{outcome:?}"), labels));
    let marker = "avg_controls_per_case: ";
    let Some(start) = text.find(marker).map(|at| at + marker.len()) else {
        return text;
    };
    let rest = &text[start..];
    let (value, length) = match rest.strip_prefix("Some(") {
        Some(inner) => {
            let close = inner.find(')').expect("a closed Some");
            (inner[..close].to_string(), "Some(".len() + close + 1)
        }
        None => ("0.0".to_string(), "None".len()),
    };
    format!("{}{value}{}", &text[..start], &rest[length..])
}

/// The debug rendering in the type, field and variant names of 0.2, which
/// the golden hashes were recorded with: the outcome was `MatchOutcome`, and
/// the diagnostics of 0.3 say case and control where 0.2 said anchor and
/// candidate. The values are untouched.
fn recorded_names(text: &str) -> String {
    let renamed;
    let text = match text.strip_prefix("PassOutcome {") {
        Some(rest) => {
            renamed = format!("MatchOutcome {{{rest}");
            renamed.as_str()
        }
        None => text,
    };
    let Some(at) = text.find("diagnostics: MatchDiagnostics {") else {
        return text.to_string();
    };
    let (outcome, diagnostics) = text.split_at(at);
    let mut diagnostics = diagnostics.to_string();
    for (new, old) in [
        ("total_cases_evaluated", "total_anchors_evaluated"),
        ("cases_with_no_controls", "anchors_with_no_candidates"),
        ("cases_below_required_ratio", "anchors_below_required_ratio"),
        ("cases_on_lower_tier", "anchors_on_lower_tier"),
        ("matched_cases", "matched_anchors"),
        (
            "common_support_trimmed_cases",
            "common_support_trimmed_anchors",
        ),
        (
            "common_support_trimmed_controls",
            "common_support_trimmed_candidates",
        ),
        (
            "common_support_case_score_bounds",
            "common_support_anchor_score_bounds",
        ),
        (
            "common_support_control_score_bounds",
            "common_support_candidate_score_bounds",
        ),
        ("UnmatchedCases", "UnmatchedAnchors"),
    ] {
        diagnostics = diagnostics.replace(new, old);
    }
    format!("{outcome}{diagnostics}")
}

/// The debug rendering of the unit and pair weight tables in the names of
/// 0.2, as [`golden_debug`] does for the outcome.
pub fn golden_weights_debug(unit: &str, pair: &str, labels: &[String]) -> String {
    let (unit, pair) = (relabel(unit, labels), relabel(pair, labels));
    let unit = unit
        .replace("role: Case", "role: Anchor")
        .replace("role: Control", "role: Candidate");
    let pair = pair
        .replace("case_id: ", "anchor_id: ")
        .replace("control_id: ", "candidate_id: ");
    format!("{unit}{pair}")
}

/// The people as the risk-set door's cohort: the same ids, dates, strata and
/// parent years as [`records`] gives the transition jobs. With `register`,
/// the exposure is `can_be_case`, the eligibility end `comparator_until` and
/// residence lasts until emigration, as [`PassPolicy`] and [`two_pass`] have
/// them; without it every index date makes a case, as under the default
/// policy. With `strip_keys`, the rows on which the golden test of missing
/// keys removes sex or municipality have a null there.
pub fn door_cohort(people: &[Person], register: bool, strip_keys: bool) -> RiskSetCohort {
    let ids: Vec<&str> = people.iter().map(|p| p.id.as_str()).collect();
    let birth: Vec<Day> = people.iter().map(|p| p.birth).collect();
    let index: Vec<Option<Day>> = people.iter().map(|p| p.first_date).collect();
    let death: Vec<Option<Day>> = people.iter().map(|p| p.death).collect();
    let emigration: Vec<Option<Day>> = people.iter().map(|p| p.emigration).collect();
    let until: Vec<Option<Day>> = people.iter().map(|p| p.eligible_until).collect();
    let exposed: Vec<bool> = people.iter().map(|p| p.exposed).collect();
    let sex: Vec<Option<&str>> = people
        .iter()
        .enumerate()
        .map(|(i, p)| (!strip_keys || i % 7 != 0).then_some(p.sex))
        .collect();
    let municipality: Vec<Option<&str>> = people
        .iter()
        .enumerate()
        .map(|(i, p)| (!strip_keys || i % 3 != 0).then_some(p.municipality.as_str()))
        .collect();
    let region: Vec<&str> = people.iter().map(|p| p.region.as_str()).collect();
    let parent_year: Vec<Option<f64>> = people.iter().map(|p| p.parent_year).collect();
    let mut builder = RiskSetCohort::builder(&ids, DateCol::days(&birth))
        .index_date(DateCol::days(&index))
        .death_date(DateCol::days(&death));
    if register {
        builder = builder
            .can_be_case(&exposed)
            .comparator_until(DateCol::days(&until))
            .residence(Residence::until_emigration(DateCol::days(&emigration)));
    }
    builder
        .categorical("sex", &sex)
        .categorical("municipality", &municipality)
        .categorical("region", &region)
        .numeric("parent_year", &parent_year)
        .build()
        .expect("a valid cohort")
}

/// The options of [`two_pass`] for the risk-set door: municipality, then
/// region, 4 controls with 2 and 1 accepted, a 30-day birth window, an age
/// limit of 6 and, with `with_caliper`, parent years within 5.
pub fn two_pass_options(seed: u64, with_caliper: bool, pass_seeds: PassSeeds) -> Options {
    let mut constraints = vec![Constraint::birth_window(30)];
    if with_caliper {
        constraints.push(Constraint::within("parent_year", 5.0));
    }
    Options {
        passes: vec![
            Pass::new("municipality", ["sex", "municipality"]),
            Pass::new("region", ["sex", "region"]),
        ],
        constraints,
        age_limit: Some(AgeLimit::civil_years(6)),
        pass_seeds,
        ..Options::new(Seed(seed), Ratio::tiers([4, 2, 1]).expect("valid tiers"))
    }
}

/// The pairs of `pass` of a door's result, as the transition jobs give them.
pub fn door_pairs(matched: &Matched, people: &[Person], pass: u16) -> Vec<MatchedPair> {
    let table = matched.pair_table().expect("risk sets are pairs");
    let code = |row: u32| people[row as usize].code;
    (0..table.len())
        .filter(|&i| table.pass()[i] == pass)
        .map(|i| MatchedPair::new(code(table.focal()[i]), code(table.control()[i])))
        .collect()
}

/// `text` with the codes after `case_id: `, `control_id: ` and `unit_id: `
/// written as the debug rendering of their labels, so that the text and its
/// hash name units by label.
pub fn relabel(text: &str, labels: &[String]) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    loop {
        let next = ["case_id: ", "control_id: ", "unit_id: "]
            .iter()
            .filter_map(|key| rest.find(key).map(|at| (at, key.len())))
            .min();
        let Some((at, key)) = next else {
            out.push_str(rest);
            return out;
        };
        out.push_str(&rest[..at + key]);
        rest = &rest[at + key..];
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits == 0 {
            continue;
        }
        let code: usize = rest[..digits].parse().expect("a code");
        write!(out, "{:?}", labels[code]).expect("writing to a string");
        rest = &rest[digits..];
    }
}
