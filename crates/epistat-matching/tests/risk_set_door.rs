//! `risk_set::match_cases`: what it refuses when the options meet the
//! cohort, that every case is matched or listed with a reason, and what its
//! `Display` says.

mod common;

use chrono::NaiveDate;
use common::{cohort, door_cohort, two_pass_options};
use epistat_core::Classify;
use epistat_matching::risk_set::{self, AgeLimit, ControlReuse, Options, Pass, PassSeeds, Ratio};
use epistat_matching::{
    CaliperMissing, Col, ColumnKind, Constraint, Error, Matched, RiskSetCohort, Unmatched,
    UnmatchedUnit,
};

/// Ten people born in 2010: two cases indexed in 2012 and eight others, all
/// in municipality 101, with a parent year that p08 and p09 lack.
fn small(sex: &[Option<&str>]) -> RiskSetCohort {
    let ids = [
        "c1", "c2", "p03", "p04", "p05", "p06", "p07", "p08", "p09", "p10",
    ];
    let birth: Vec<NaiveDate> = (0..10)
        .map(|i| NaiveDate::from_ymd_opt(2010, 1, 1 + i).expect("valid date"))
        .collect();
    let index: Vec<Option<NaiveDate>> = (0..10)
        .map(|i| (i < 2).then(|| NaiveDate::from_ymd_opt(2012, 6, 1).expect("valid date")))
        .collect();
    let municipality = ["101"; 10];
    let parent: Vec<Option<f64>> = (0..10).map(|i| (i < 7).then_some(1980.0)).collect();
    RiskSetCohort::builder(&ids, Col::dates(&birth))
        .index_date(Col::dates_nullable(&index))
        .categorical("sex", sex)
        .categorical("municipality", &municipality[..])
        .numeric("parent_year", &parent)
        .build()
        .expect("a valid cohort")
}

const SEX: [Option<&str>; 10] = [Some("F"); 10];

fn base() -> Options {
    Options {
        resident: false,
        ..Options::new(11, Ratio::up_to(2).expect("valid ratio"))
    }
}

fn run(cohort: &RiskSetCohort, options: &Options) -> Result<Matched, Error> {
    risk_set::match_cases(cohort, options)
}

#[test]
fn a_column_the_cohort_lacks_is_refused_with_the_names_it_has() {
    let options = Options {
        passes: vec![Pass::new("all", ["gender"])],
        ..base()
    };
    let error = run(&small(&SEX), &options).expect_err("no column gender");
    assert_eq!(
        error,
        Error::UnknownColumn {
            name: "gender".to_string(),
            known: vec![
                "sex".to_string(),
                "municipality".to_string(),
                "parent_year".to_string()
            ],
        }
    );
    assert_eq!(error.code(), "matching.unknown_column");
    let caliper = Options {
        constraints: vec![Constraint::within("father_year", 1.0)],
        ..base()
    };
    assert!(matches!(
        run(&small(&SEX), &caliper),
        Err(Error::UnknownColumn { .. })
    ));
}

#[test]
fn a_null_exact_key_is_refused_unless_it_is_a_level() {
    let mut sex = SEX;
    sex[4] = None;
    let cohort = small(&sex);
    let pass = Options {
        passes: vec![Pass::new("all", ["sex"])],
        ..base()
    };
    let error = run(&cohort, &pass).expect_err("a null sex");
    assert_eq!(
        error,
        Error::NullKey {
            column: "sex".to_string(),
            row: 4,
            id: "p05".to_string(),
        }
    );
    let constraint = Options {
        constraints: vec![Constraint::exact("sex")],
        ..base()
    };
    assert!(matches!(
        run(&cohort, &constraint),
        Err(Error::NullKey { .. })
    ));
    let level = Options {
        passes: vec![Pass::new("all", ["sex"]).missing_as_level()],
        ..base()
    };
    assert!(run(&cohort, &level).is_ok());
    let level = Options {
        constraints: vec![Constraint::exact("sex").missing_as_level()],
        ..base()
    };
    assert!(run(&cohort, &level).is_ok());
}

#[test]
fn a_ratio_of_zero_is_refused() {
    for ratio in [Ratio::up_to(0), Ratio::exactly(0), Ratio::tiers([3, 0])] {
        let error = ratio.expect_err("a ratio of 0");
        assert!(matches!(
            error,
            Error::Option {
                option: "ratio",
                ..
            }
        ));
        assert_eq!(error.code(), "matching.option");
    }
}

#[test]
fn a_missing_value_policy_on_the_wrong_rule_is_refused() {
    for constraint in [
        Constraint::exact("sex").on_missing(CaliperMissing::MatchMissing),
        Constraint::within("parent_year", 1.0).missing_as_level(),
        Constraint::birth_window(30).on_missing(CaliperMissing::Refuse),
    ] {
        let options = Options {
            constraints: vec![constraint],
            ..base()
        };
        assert!(matches!(
            run(&small(&SEX), &options),
            Err(Error::Option {
                option: "constraints",
                ..
            })
        ));
        assert!(matches!(
            risk_set::Plan::new(options),
            Err(Error::Option {
                option: "constraints",
                ..
            })
        ));
    }
}

#[test]
fn a_column_of_another_kind_is_refused() {
    let options = Options {
        constraints: vec![Constraint::within("sex", 1.0)],
        ..base()
    };
    assert_eq!(
        run(&small(&SEX), &options).expect_err("sex is categorical"),
        Error::WrongColumnKind {
            name: "sex".to_string(),
            expected: ColumnKind::Numeric,
            found: ColumnKind::Categorical,
        }
    );
    let options = Options {
        passes: vec![Pass::new("all", ["parent_year"])],
        ..base()
    };
    assert!(matches!(
        run(&small(&SEX), &options),
        Err(Error::WrongColumnKind { .. })
    ));
    let options = Options {
        constraints: vec![Constraint::within_days("parent_year", 3)],
        ..base()
    };
    assert!(matches!(
        run(&small(&SEX), &options),
        Err(Error::WrongColumnKind { .. })
    ));
}

#[test]
fn residence_is_required_unless_resident_is_off() {
    let options = Options::new(11, Ratio::up_to(2).expect("valid ratio"));
    assert!(matches!(
        run(&small(&SEX), &options),
        Err(Error::Option {
            option: "resident",
            ..
        })
    ));
}

#[test]
fn a_cohort_without_a_case_is_refused() {
    let ids = ["a", "b"];
    let birth = [0_i64, 1];
    let cohort = RiskSetCohort::builder(&ids, Col::unix_days(&birth[..]))
        .build()
        .expect("a valid cohort");
    assert!(matches!(run(&cohort, &base()), Err(Error::Input(_))));
}

#[test]
fn a_caliper_no_case_has_a_value_of_is_refused_under_refuse() {
    let ids = ["c1", "p2", "p3"];
    let birth = [0_i64, 1, 2];
    let index = [Some(800_i64), None, None];
    let parent = [None, Some(1.0), Some(2.0)];
    let cohort = RiskSetCohort::builder(&ids, Col::unix_days(&birth[..]))
        .index_date(Col::unix_days_nullable(&index[..]))
        .numeric("parent_year", &parent[..])
        .build()
        .expect("a valid cohort");
    let refuse = Options {
        constraints: vec![Constraint::within("parent_year", 1.0)],
        ..base()
    };
    assert!(matches!(
        run(&cohort, &refuse),
        Err(Error::Option {
            option: "constraints",
            ..
        })
    ));
    let match_missing = Options {
        constraints: vec![
            Constraint::within("parent_year", 1.0).on_missing(CaliperMissing::MatchMissing),
        ],
        ..base()
    };
    let matched = run(&cohort, &match_missing).expect("a valid match");
    assert_eq!(matched.unmatched().len(), 1);
    assert_eq!(matched.unmatched()[0].reason, Unmatched::TooFewControls);
}

#[test]
fn the_defaults_ignore_dates_and_ages() {
    // Controls born years from the case: no birth window by default.
    let ids = ["c1", "p2", "p3"];
    let birth = [0_i64, 3_000, 9_000];
    let index = [Some(20_000_i64), None, None];
    let cohort = RiskSetCohort::builder(&ids, Col::unix_days(&birth[..]))
        .index_date(Col::unix_days_nullable(&index[..]))
        .build()
        .expect("a valid cohort");
    let matched = run(&cohort, &base()).expect("a valid match");
    assert_eq!(matched.sets().next().map(|set| set.controls.len()), Some(2));
    let window = Options {
        constraints: vec![Constraint::birth_window(30)],
        ..base()
    };
    let matched = run(&cohort, &window).expect("a valid match");
    assert_eq!(matched.n_sets(), 0);
    assert_eq!(matched.unmatched()[0].reason, Unmatched::TooFewControls);
}

#[test]
fn a_run_with_no_case_attempted_says_so_first() {
    let options = Options {
        age_limit: Some(AgeLimit::civil_years(1)),
        ..base()
    };
    let matched = run(&small(&SEX), &options).expect("a valid match");
    assert_eq!(matched.n_sets(), 0);
    assert_eq!(matched.unmatched().len(), 2);
    assert!(
        matched
            .unmatched()
            .iter()
            .all(|unit| unit.reason == Unmatched::OverAgeLimit && unit.pass.is_none())
    );
    let text = matched.to_string();
    assert!(
        text.starts_with("0 of 2 cases attempted: 2 over the age limit\n"),
        "{text}"
    );
}

#[test]
fn every_case_is_matched_or_listed_with_its_pass() {
    let people = cohort(4_000, 120, 40, 41);
    let cohort = door_cohort(&people, true, false);
    // The cases are indexed between ages 1 and 6, so a limit of 4 removes some.
    let options = Options {
        age_limit: Some(AgeLimit::civil_years(4)),
        ..two_pass_options(5, true, PassSeeds::Replicate)
    };
    let matched = run(&cohort, &options).expect("a valid match");
    let n_cases = people
        .iter()
        .filter(|p| p.exposed && p.first_date.is_some())
        .count();
    assert_eq!(matched.n_focal(), n_cases);
    assert_eq!(matched.n_sets() + matched.unmatched().len(), n_cases);
    assert!(
        matched
            .unmatched()
            .iter()
            .any(|unit| unit.reason == Unmatched::OverAgeLimit)
    );
    assert!(
        matched
            .unmatched()
            .iter()
            .any(|unit| unit.reason == Unmatched::TooFewControls && unit.pass == Some(1))
    );
    let [first, second] = matched.passes() else {
        panic!("two passes");
    };
    assert!(first.ran && second.ran);
    assert_eq!(second.cases, first.unmatched);
    assert_eq!(first.seed, epistat_rng::replicate_seed(5, 0));
    assert_eq!(second.seed, epistat_rng::replicate_seed(5, 1));
    // A control is drawn once across both passes.
    let table = matched.pair_table();
    let mut controls = table.control.clone();
    controls.sort_unstable();
    controls.dedup();
    assert_eq!(controls.len(), table.len());
    for set in matched.sets() {
        assert!((1..=4).contains(&set.controls.len()) && set.controls.len() != 3);
    }
    let days = table
        .index_day
        .as_ref()
        .expect("risk-set pairs carry a day");
    let text = matched.to_string();
    assert!(
        text.starts_with("Risk-set matching: 2 passes, ratio 4 then 2 then 1, controls drawn once"),
        "{text}"
    );
    assert!(text.contains("birth window 30 days; alive; resident; age limit 4 civil years"));
    assert!(text.contains("index dates that are not cases:"));
    assert!(text.contains("Unmatched cases by reason:"));
    assert_eq!(days.len(), table.len());
}

#[test]
fn controls_may_repeat_with_replacement() {
    let people = cohort(2_000, 150, 4, 42);
    let cohort = door_cohort(&people, true, false);
    let options = Options {
        controls: ControlReuse::Replace,
        ..two_pass_options(9, false, PassSeeds::Replicate)
    };
    let matched = run(&cohort, &options).expect("a valid match");
    let table = matched.pair_table();
    let mut controls = table.control.clone();
    controls.sort_unstable();
    controls.dedup();
    assert!(controls.len() < table.len(), "no control was drawn twice");
}

#[test]
fn the_second_pass_does_not_run_when_the_first_matches_every_case() {
    let options = Options {
        passes: vec![
            Pass::new("municipality", ["municipality"]),
            Pass::new("sex", ["sex"]),
        ],
        ..base()
    };
    let matched = run(&small(&SEX), &options).expect("a valid match");
    assert_eq!(matched.unmatched(), &[] as &[UnmatchedUnit]);
    let [first, second] = matched.passes() else {
        panic!("two passes");
    };
    assert!(first.ran && !second.ran);
    assert!(matched.to_string().contains("not run, no case left"));
}

#[test]
fn a_case_outside_common_support_is_listed_as_discarded() {
    // c1's score is far above everyone at risk on its date; c2's is among
    // theirs.
    let ids = ["c1", "c2", "p3", "p4", "p5", "p6"];
    let birth = [0_i64, 1, 2, 3, 4, 5];
    let index = [Some(800_i64), Some(800), None, None, None, None];
    let score = [
        Some(9.0),
        Some(0.4),
        Some(0.2),
        Some(0.3),
        Some(0.5),
        Some(0.6),
    ];
    let cohort = RiskSetCohort::builder(&ids, Col::unix_days(&birth[..]))
        .index_date(Col::unix_days_nullable(&index[..]))
        .numeric("score", &score[..])
        .build()
        .expect("a valid cohort");
    let options = Options {
        score: Some("score".to_string()),
        common_support: Some(epistat_matching::CommonSupport::Treated),
        ..base()
    };
    let matched = run(&cohort, &options).expect("a valid match");
    assert_eq!(matched.n_sets(), 1);
    assert_eq!(matched.sets().next().map(|set| set.focal), Some(1));
    let [unit] = matched.unmatched() else {
        panic!("one case unmatched");
    };
    assert_eq!(
        (unit.row, &unit.reason, unit.pass),
        (0, &Unmatched::Discarded, Some(0))
    );
    assert_eq!(matched.passes()[0].discarded, 1);
    let score_kind = Options {
        score: Some("missing".to_string()),
        ..options
    };
    assert!(matches!(
        run(&cohort, &score_kind),
        Err(Error::UnknownColumn { .. })
    ));
}
