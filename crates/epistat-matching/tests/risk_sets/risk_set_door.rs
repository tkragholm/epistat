//! `risk_set::match_cases`: what it refuses when the options meet the
//! cohort, that every case is matched or listed with a reason, and what its
//! `Display` says.

use crate::common;

use common::{cohort, door_cohort, two_pass_options};
use epistat_core::{Classify, Concept, Day, Estimator, Seed, Table};
use epistat_matching::engine::{ColumnKind, DateCol, RiskSetCohort};
use epistat_matching::risk_set::{
    self, AgeLimit, ControlReuse, Options, OtherPeople, Pass, PassSeeds, Ratio, SpellColumns,
    SpellEnd,
};
use epistat_matching::{
    CaliperMissing, Constraint, Error, Matched, RiskSet, Unmatched, UnmatchedUnit,
};

/// Ten people born in 2010: two cases indexed in 2012 and eight others, all
/// in municipality 101, with a parent year that p08 and p09 lack.
fn small(sex: &[Option<&str>]) -> RiskSetCohort {
    let ids = [
        "c1", "c2", "p03", "p04", "p05", "p06", "p07", "p08", "p09", "p10",
    ];
    let birth: Vec<Day> = (0..10)
        .map(|i| Day::civil(2010, 1, 1 + i).expect("valid date"))
        .collect();
    let index: Vec<Option<Day>> = (0..10)
        .map(|i| (i < 2).then(|| Day::civil(2012, 6, 1).expect("valid date")))
        .collect();
    let municipality = ["101"; 10];
    let parent: Vec<Option<f64>> = (0..10).map(|i| (i < 7).then_some(1980.0)).collect();
    RiskSetCohort::builder(&ids, DateCol::days(&birth))
        .index_date(DateCol::days(&index))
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
        ..Options::new(Seed(11), Ratio::up_to(2).expect("valid ratio"))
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
    assert_eq!(error.code(), Concept::NoColumn);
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
        assert_eq!(error.code(), Concept::Domain);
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
    let options = Options::new(Seed(11), Ratio::up_to(2).expect("valid ratio"));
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
    let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
        .build()
        .expect("a valid cohort");
    assert!(matches!(run(&cohort, &base()), Err(Error::Input(_))));
}

#[test]
fn a_caliper_no_case_has_a_value_of_leaves_every_case_unmatched() {
    // The case's value is null and the controls' are known, or every value
    // is null: under Refuse each pair is refused, as for any case with a
    // null value, and the result says why.
    let ids = ["c1", "p2", "p3"];
    let birth = [0_i64, 1, 2];
    let index = [Some(800_i64), None, None];
    let refused = Unmatched::Refused(epistat_matching::engine::ConstraintReason::CaliperExceeded);
    for parent in [[None, Some(1.0), Some(2.0)], [None; 3]] {
        let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
            .index_date(DateCol::unix_days(&index[..]))
            .numeric("parent_year", &parent[..])
            .build()
            .expect("a valid cohort");
        for (on_missing, said) in [
            (CaliperMissing::Refuse, true),
            (CaliperMissing::MatchMissing, false),
        ] {
            let options = Options {
                constraints: vec![Constraint::within("parent_year", 1.0).on_missing(on_missing)],
                ..base()
            };
            let matched = run(&cohort, &options).expect("a valid match");
            let shown = matched.to_string();
            assert_eq!(
                shown.contains("no case has a value of parent_year"),
                said,
                "{shown}"
            );
            if parent[1].is_some() || on_missing == CaliperMissing::Refuse {
                assert_eq!(matched.unmatched().len(), 1);
                assert_eq!(matched.unmatched()[0].reason(), &refused);
                assert_eq!(matched.unmatched()[0].pass(), Some(0));
                assert_eq!(matched.passes()[0].unmatched(), 1);
            } else {
                // Two nulls agree under MatchMissing.
                assert_eq!(matched.unmatched(), []);
            }
        }
    }
}

#[test]
fn a_caliper_on_a_column_the_cohort_lacks_is_refused() {
    let options = Options {
        constraints: vec![Constraint::within("parent_yr", 1.0)],
        ..base()
    };
    assert!(matches!(
        run(&small(&SEX), &options),
        Err(Error::UnknownColumn { .. })
    ));
}

#[test]
fn the_defaults_ignore_dates_and_ages() {
    // Controls born years from the case: no birth window by default.
    let ids = ["c1", "p2", "p3"];
    let birth = [0_i64, 3_000, 9_000];
    let index = [Some(20_000_i64), None, None];
    let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
        .index_date(DateCol::unix_days(&index[..]))
        .build()
        .expect("a valid cohort");
    let matched = run(&cohort, &base()).expect("a valid match");
    assert_eq!(
        matched.sets().next().map(|set| set.controls().len()),
        Some(2)
    );
    let window = Options {
        constraints: vec![Constraint::birth_window(30)],
        ..base()
    };
    let matched = run(&cohort, &window).expect("a valid match");
    assert_eq!(matched.n_sets(), 0);
    assert_eq!(
        matched.unmatched()[0].reason(),
        &Unmatched::NoCandidateInBirthWindow
    );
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
            .all(|unit| *unit.reason() == Unmatched::OverAgeLimit && unit.pass().is_none())
    );
    let text = matched.to_string();
    assert!(
        text.starts_with("0 of 2 cases attempted: over the age limit 2\n"),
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
            .any(|unit| *unit.reason() == Unmatched::OverAgeLimit)
    );
    assert!(
        matched
            .unmatched()
            .iter()
            .any(|unit| *unit.reason() != Unmatched::OverAgeLimit && unit.pass() == Some(1))
    );
    let [first, second] = matched.passes() else {
        panic!("two passes");
    };
    assert!(first.ran() && second.ran());
    assert_eq!(second.cases(), first.unmatched());
    assert_eq!(first.seed(), Some(epistat_rng::replicate_seed(Seed(5), 0)));
    assert_eq!(second.seed(), Some(epistat_rng::replicate_seed(Seed(5), 1)));
    // A control is drawn once across both passes.
    let table = matched.pair_table().expect("risk sets are pairs");
    let mut controls = table.control().to_vec();
    controls.sort_unstable();
    controls.dedup();
    assert_eq!(controls.len(), table.len());
    for set in matched.sets() {
        assert!((1..=4).contains(&set.controls().len()) && set.controls().len() != 3);
    }
    let days = table.index_day().expect("risk-set pairs carry a day");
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
        control_reuse: ControlReuse::Replace,
        ..two_pass_options(9, false, PassSeeds::Replicate)
    };
    let matched = run(&cohort, &options).expect("a valid match");
    let table = matched.pair_table().expect("risk sets are pairs");
    let mut controls = table.control().to_vec();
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
    assert!(first.ran() && !second.ran());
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
    let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
        .index_date(DateCol::unix_days(&index[..]))
        .numeric("score", &score[..])
        .build()
        .expect("a valid cohort");
    let options = Options {
        score: Some("score".to_string()),
        common_support: Some(epistat_matching::engine::CommonSupport::Treated),
        ..base()
    };
    let matched = run(&cohort, &options).expect("a valid match");
    assert_eq!(matched.n_sets(), 1);
    assert_eq!(matched.sets().next().map(|set| set.focal()), Some(1));
    let [unit] = matched.unmatched() else {
        panic!("one case unmatched");
    };
    assert_eq!(
        (unit.row(), unit.reason(), unit.pass()),
        (0, &Unmatched::Discarded, Some(0))
    );
    assert_eq!(matched.passes()[0].discarded(), 1);
    let score_kind = Options {
        score: Some("missing".to_string()),
        ..options
    };
    assert!(matches!(
        run(&cohort, &score_kind),
        Err(Error::UnknownColumn { .. })
    ));
}

/// Two cases indexed on day 800 and four others: `muni` and `death` give each
/// row's municipality and death day, `score` adds a score column that sends
/// the match through the scan instead of the sweep.
fn reasons_cohort(muni: [&str; 6], death: [Option<i64>; 6], birth: [i64; 6]) -> RiskSetCohort {
    let ids = ["c1", "c2", "p3", "p4", "p5", "p6"];
    let index = [Some(800_i64), Some(800), None, None, None, None];
    let score = [Some(0.5); 6];
    RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
        .index_date(DateCol::unix_days(&index[..]))
        .death_date(DateCol::unix_days(&death[..]))
        .categorical("municipality", &muni[..])
        .numeric("score", &score[..])
        .build()
        .expect("a valid cohort")
}

/// The reason of each unmatched case, by row, through the sweep and, with a
/// score, through the scan.
fn reasons(cohort: &RiskSetCohort, options: &Options) -> [Vec<(u32, Unmatched)>; 2] {
    let scanned = Options {
        score: Some("score".to_string()),
        ..options.clone()
    };
    [options, &scanned].map(|options| {
        run(cohort, options)
            .expect("a valid match")
            .unmatched()
            .iter()
            .map(|unit| (unit.row(), unit.reason().clone()))
            .collect()
    })
}

#[test]
fn each_unmatched_case_says_at_which_stage_its_pool_emptied() {
    let by_muni = Options {
        passes: vec![Pass::new("all", ["municipality"])],
        ..base()
    };
    let alive = [None; 6];
    let born = [0, 1, 2, 3, 4, 5];

    // c1 is alone in its municipality; c2 has p3 and p4.
    let cohort = reasons_cohort(["9", "1", "1", "1", "2", "2"], alive, born);
    for got in reasons(&cohort, &by_muni) {
        assert_eq!(got, [(0, Unmatched::NoCandidateInStratum)]);
    }

    // The cases are born 100 days apart and everyone else a year later.
    let late = [0, 100, 400, 400, 400, 400];
    let window = Options {
        constraints: vec![Constraint::birth_window(30)],
        ..base()
    };
    let cohort = reasons_cohort(["1"; 6], alive, late);
    for got in reasons(&cohort, &window) {
        assert_eq!(
            got,
            [
                (0, Unmatched::NoCandidateInBirthWindow),
                (1, Unmatched::NoCandidateInBirthWindow)
            ]
        );
    }

    // Everyone in municipality 1 but c1 died before day 800.
    let dead = [None, None, Some(700), Some(700), None, None];
    let cohort = reasons_cohort(["1", "2", "1", "1", "2", "2"], dead, born);
    for got in reasons(&cohort, &by_muni) {
        assert_eq!(got, [(0, Unmatched::NoneAtRisk)]);
    }

    // One control for two cases: the second case finds it drawn.
    let once = Options {
        passes: vec![Pass::new("all", ["municipality"])],
        ..Options {
            resident: false,
            ..Options::new(Seed(11), Ratio::exactly(1).expect("valid ratio"))
        }
    };
    let cohort = reasons_cohort(["1", "1", "1", "2", "2", "2"], alive, born);
    for got in reasons(&cohort, &once) {
        let [(row, reason)] = got.as_slice() else {
            panic!("one case unmatched: {got:?}");
        };
        assert!(*row < 2);
        assert_eq!(*reason, Unmatched::UsedUp);
    }

    // Two controls each where three are needed.
    let three = Options {
        passes: vec![Pass::new("all", ["municipality"])],
        ..Options {
            resident: false,
            ..Options::new(Seed(11), Ratio::exactly(3).expect("valid ratio"))
        }
    };
    let cohort = reasons_cohort(["1", "2", "1", "1", "2", "2"], alive, born);
    for got in reasons(&cohort, &three) {
        assert_eq!(
            got,
            [
                (0, Unmatched::BelowRatio { available: 2 }),
                (1, Unmatched::BelowRatio { available: 2 })
            ]
        );
    }
}

#[test]
fn the_summary_tallies_the_unmatched_by_reason_in_words() {
    let cohort = reasons_cohort(
        ["9", "1", "1", "1", "2", "2"],
        [None; 6],
        [0, 1, 2, 3, 4, 5],
    );
    let options = Options {
        passes: vec![Pass::new("all", ["municipality"])],
        ..base()
    };
    let text = run(&cohort, &options).expect("a valid match").to_string();
    assert!(
        text.contains("Unmatched cases by reason: no candidate in stratum 1"),
        "{text}"
    );
    assert_eq!(
        Unmatched::Refused(epistat_matching::engine::ConstraintReason::CaliperExceeded).to_string(),
        "refused by a caliper"
    );
    assert_eq!(
        Unmatched::BelowRatio { available: 2 }.as_str(),
        "below_ratio"
    );
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(48))]

    /// Every case is the case of one set or listed once with a reason, over
    /// random cohorts, with and without an age limit, a second pass, a
    /// caliper, a score (which scans instead of sweeping) and replacement.
    #[test]
    fn every_case_is_in_a_set_or_listed_once(
        seed in 0_u64..1_000,
        municipalities in 1_u64..40,
        age_limit in proptest::option::of(2_u8..6),
        two_passes: bool,
        caliper: bool,
        score: bool,
        replace: bool,
    ) {
        let people = cohort(600, 120, municipalities, seed);
        let cohort = door_cohort(&people, true, false);
        let mut options = two_pass_options(seed, caliper, PassSeeds::Replicate);
        if !two_passes {
            options.passes.truncate(1);
        }
        options.age_limit = age_limit.map(AgeLimit::civil_years);
        options.score = score.then(|| "parent_year".to_string());
        if replace {
            options.control_reuse = ControlReuse::Replace;
        }
        let matched = run(&cohort, &options);
        proptest::prop_assert!(matched.is_ok(), "{:?}", matched.err());
        let matched = matched.expect("checked");
        let n_cases = people
            .iter()
            .filter(|p| p.exposed && p.first_date.is_some())
            .count();
        proptest::prop_assert_eq!(matched.n_focal(), n_cases);
        proptest::prop_assert_eq!(matched.n_sets() + matched.unmatched().len(), n_cases);
        let mut seen = vec![false; people.len()];
        for row in matched
            .sets()
            .map(|set| set.focal())
            .chain(matched.unmatched().iter().map(epistat_matching::UnmatchedUnit::row))
        {
            proptest::prop_assert!(!seen[row as usize], "row {} twice", row);
            seen[row as usize] = true;
        }
    }
}

/// Two cases in two passes, a case that no pass can match and four others,
/// with text ids in no order.
fn persons() -> Table<'static> {
    Table::builder()
        .col("person", vec!["z", "c", "b", "a", "e", "lone", "f"])
        .unix_days("birth", vec![0_i64, 1, 2, 3, 4, 5, 6])
        .unix_days(
            "diagnosis",
            &[Some(800_i64), None, None, Some(900), None, Some(700), None][..],
        )
        .col("town", vec!["1", "1", "1", "2", "3", "4", "3"])
        .col("region", vec!["N", "N", "N", "S", "S", "W", "S"])
        .build()
        .expect("a valid table")
}

fn by_town_then_region() -> RiskSet {
    RiskSet::new(Seed(4), Ratio::up_to(2).expect("two"))
        .id("person")
        .birth_date("birth")
        .index_date("diagnosis")
        .resident(false)
        .passes([Pass::new("town", ["town"]), Pass::new("region", ["region"])])
}

fn texts(table: &Table<'_>, name: &str) -> Vec<Option<String>> {
    let column = table.text(name).expect("a text column");
    column.iter().map(|v| v.map(str::to_owned)).collect()
}

#[test]
fn the_members_carry_the_ids_the_set_and_its_pass() {
    let persons = persons();
    let matched = by_town_then_region().fit(&persons).expect("a match");
    let members = matched.members(&persons).expect("a table of members");
    let long = matched.long_table();
    let ids = ["z", "c", "b", "a", "e", "lone", "f"];
    let own: Vec<Option<String>> = long
        .row()
        .iter()
        .map(|&row| Some(ids[row as usize].to_owned()))
        .collect();
    assert_eq!(texts(&members, "id"), own);
    assert_eq!(members.u32("set").expect("sets").values(), long.set());
    assert_eq!(
        members.f64("weight").expect("weights").values(),
        [1.0, 0.5, 0.5, 1.0, 0.5, 0.5]
    );
    assert_eq!(members.u32("set_size").expect("sizes").values(), [2; 6]);
    let of = |name: &str| -> Vec<String> { texts(&members, name).into_iter().flatten().collect() };
    assert_eq!(of("focal"), ["z", "z", "z", "a", "a", "a"]);
    assert_eq!(
        of("role"),
        ["case", "control", "control", "case", "control", "control"]
    );
    assert_eq!(
        of("pass"),
        ["town", "town", "town", "region", "region", "region"]
    );
    let day = members.date("index_date").expect("dates");
    assert_eq!(day.unix_days().values(), [800, 800, 800, 900, 900, 900]);
}

#[test]
fn members_need_the_table_the_match_was_made_from() {
    let matched = run(&small(&SEX), &base()).expect("a match on a view");
    assert!(matches!(
        matched.members(&persons()),
        Err(Error::Option { option: "id", .. })
    ));
}

#[test]
fn spells_of_people_outside_the_cohort_are_refused_or_left_out() {
    let persons = persons();
    // `c` was abroad on day 800, and `stranger` is in no cohort.
    let spells = Table::builder()
        .col("id", ["stranger", "c"])
        .unix_days("from", &[0_i64, 0][..])
        .unix_days("to", &[10_i64, 700][..])
        .build()
        .expect("a valid table");
    let columns = SpellColumns::new("id", "from", "to", SpellEnd::Exclusive);
    let spec = by_town_then_region().resident(true);
    assert!(matches!(
        spec.clone()
            .spells(columns.clone())
            .fit_spells(&persons, &spells),
        Err(Error::UnknownSpellPerson { row: 0, .. })
    ));
    let matched = spec
        .spells(columns.other_people(OtherPeople::Ignore))
        .fit_spells(&persons, &spells)
        .expect("a match");
    let members = matched.members(&persons).expect("a table of members");
    assert_eq!(
        texts(&members, "id")[..2],
        [Some("z".to_owned()), Some("b".to_owned())]
    );
}
