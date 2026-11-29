//! The newcomer's fifth task: risk-set matching of an adult cohort, 1:4 on
//! sex and a birth window of a year. On the engine of epistat-matching 0.2
//! it returned `Ok` with no case matched twice over: a default age limit of 6
//! years removed every adult case without a count, and with sex stored under
//! `"gender"` the gender match refused every control. Both are now refused
//! or reported, on the door and on the engine.

#[path = "common/codes.rs"]
mod codes;

use epistat_core::Day;
use epistat_core::Seed;
use epistat_matching::risk_set::{self, Options, Pass, Ratio};
use epistat_matching::{
    BaseRecord, Constraint, DateCol, Error, MatchJob, MatchRatio, Residence, RiskSetCohort,
    RoleTransitionRecord,
};
use epistat_rng::Stream;

struct People {
    ids: Vec<String>,
    birth: Vec<i64>,
    index: Vec<Option<i64>>,
    sex: Vec<&'static str>,
}

fn epoch() -> Day {
    Day::from_civil(1970, 1, 1).expect("a date")
}

fn days(n: usize) -> i64 {
    i64::try_from(n).expect("a day count")
}

/// 5,000 people born 1950 to 1990, about 6% of whom become cases between
/// 2000 and 2020, as in the newcomer's program.
fn people() -> People {
    let mut rng = Stream::seeded(5);
    let unix = |date: Day| date - epoch();
    let origin = Day::from_civil(1950, 1, 1).expect("a date");
    let start = Day::from_civil(2000, 1, 1).expect("a date");
    let mut p = People {
        ids: Vec::new(),
        birth: Vec::new(),
        index: Vec::new(),
        sex: Vec::new(),
    };
    for i in 0..5000 {
        let birth = origin
            .checked_add_days(days(rng.below(40 * 365)))
            .expect("a day in range");
        let sex = if rng.uniform() < 0.5 { "F" } else { "M" };
        let index = (rng.uniform() < 0.06).then(|| {
            start
                .checked_add_days(days(rng.below(20 * 365)))
                .expect("a day in range")
        });
        p.ids.push(format!("p{i:05}"));
        p.birth.push(unix(birth));
        p.index.push(index.map(unix));
        p.sex.push(sex);
    }
    p
}

fn cohort(p: &People, sex_column: &str) -> RiskSetCohort {
    let emigration = vec![None::<i64>; p.ids.len()];
    RiskSetCohort::builder(&p.ids, DateCol::unix_days(&p.birth))
        .index_date(DateCol::unix_days(&p.index))
        .residence(Residence::until_emigration(DateCol::unix_days(&emigration)))
        .categorical(sex_column, &p.sex)
        .build()
        .expect("a valid cohort")
}

fn options() -> Options {
    Options {
        passes: vec![Pass::new("all", ["sex"])],
        constraints: vec![Constraint::birth_window(365)],
        ..Options::new(Seed(2026), Ratio::up_to(4).expect("a ratio"))
    }
}

#[test]
fn the_door_matches_every_adult_case_and_counts_any_left() {
    let p = people();
    let n_cases = p.index.iter().filter(|day| day.is_some()).count();
    assert!(n_cases > 250);
    let matched = risk_set::match_cases(&cohort(&p, "sex"), &options()).expect("a match");
    // No age limit unless one is set: every case is in a set or listed.
    assert_eq!(matched.n_focal(), n_cases);
    assert_eq!(matched.n_sets() + matched.unmatched().len(), n_cases);
    assert!(matched.n_sets() > n_cases * 9 / 10);
}

#[test]
fn the_door_refuses_a_key_the_cohort_does_not_have() {
    let p = people();
    let error = risk_set::match_cases(&cohort(&p, "gender"), &options()).unwrap_err();
    assert!(
        matches!(&error, Error::UnknownColumn { name, .. } if name == "sex"),
        "{error:?}"
    );
    assert!(error.to_string().contains("gender"), "{error}");
}

fn records(p: &People, key: &str) -> Vec<RoleTransitionRecord<BaseRecord>> {
    let day = |unix: i64| epoch().checked_add_days(unix).expect("a day in range");
    (0..p.ids.len())
        .map(|i| {
            let mut base = BaseRecord::new(
                codes::numbered(b'p', p.ids[i][1..].parse::<usize>().expect("a number")),
                day(p.birth[i]),
            );
            base.strata.insert(key.to_string(), p.sex[i].to_string());
            RoleTransitionRecord::from_record(base, p.index[i].map(day))
        })
        .collect()
}

#[test]
#[expect(
    deprecated,
    reason = "the newcomer's program called the deprecated gender match"
)]
fn the_engine_evaluates_every_adult_case_and_refuses_a_missing_sex_key() {
    let p = people();
    let n_cases = p.index.iter().filter(|day| day.is_some()).count();
    let ratio = MatchRatio::new(4).expect("a ratio");

    let out = MatchJob::new_transition(&records(&p, "sex"), Seed(2026))
        .with_ratio(ratio)
        .with_gender_match()
        .run()
        .expect("a match");
    assert_eq!(out.diagnostics.total_cases_evaluated, n_cases);
    assert_eq!(out.matched_cases + out.unmatched_cases, n_cases);

    let refused = MatchJob::new_transition(&records(&p, "gender"), Seed(2026))
        .with_ratio(ratio)
        .with_gender_match()
        .run();
    assert!(
        matches!(refused, Err(Error::MissingStratum { .. })),
        "{refused:?}"
    );
}
