use super::*;
use crate::risk_set::{self, ControlReuse, Ratio};
use crate::treatment::{self, Distance, Mahalanobis, Method, Options};
use crate::{DateCol, MatchedPair, Seed};
use epistat_kernels::math;

fn close(got: Option<f64>, want: f64) -> bool {
    got.is_some_and(|got| (got - want).abs() < 1e-12)
}

fn treatment_data(ids: &[&str], treated: &[bool], age: &[f64], sex: &[&str]) -> TreatmentData {
    TreatmentData::builder(ids, treated)
        .numeric("age", age)
        .categorical("sex", sex)
        .build()
        .expect("a valid view")
}

fn mahalanobis() -> Options {
    Options {
        distance: Distance::Mahalanobis(Mahalanobis::default()),
        covariates: Covariates::Named(vec!["age".into()]),
        ..Options::new(Estimand::Att)
    }
}

const IDS: [&str; 6] = ["a", "b", "c", "d", "e", "f"];
const TREATED: [bool; 6] = [true, true, false, false, false, false];
const AGE: [f64; 6] = [30.0, 40.0, 31.0, 52.0, 39.0, 60.0];
const SEX: [&str; 6] = ["f", "m", "f", "m", "m", "f"];

#[test]
fn balance_refuses_other_data() {
    let data = treatment_data(&IDS, &TREATED, &AGE, &SEX);
    let matched = treatment::match_groups(&data, &mahalanobis()).expect("a match");
    let options = BalanceOptions::default();
    assert!(matched.balance_data(&data, &options).is_ok());

    // The same rows built again, with another column, are the same data.
    let again = TreatmentData::builder(&IDS, &TREATED)
        .numeric("age", &AGE[..])
        .numeric("height", &[1.6, 1.8, 1.7, 1.9, 1.75, 1.65][..])
        .build()
        .expect("a valid view");
    let balance = matched
        .balance_data(&again, &options)
        .expect("the same rows");
    assert_eq!(balance.rows().len(), 2);

    let other_ids = ["a", "b", "c", "d", "e", "g"];
    let other_treated = [true, false, true, false, false, false];
    for (ids, treated) in [(&other_ids, &TREATED), (&IDS, &other_treated)] {
        let other = treatment_data(ids, treated, &AGE, &SEX);
        let error = matched.balance_data(&other, &options).unwrap_err();
        assert!(
            matches!(&error, Error::DataMismatch { reason } if reason.contains("treatment column")),
            "{error}"
        );
        assert_eq!(
            epistat_core::Classify::code(&error),
            epistat_core::Concept::Domain
        );
    }
    let fewer = treatment_data(&IDS[..4], &TREATED[..4], &AGE[..4], &SEX[..4]);
    assert_eq!(
        matched.balance_data(&fewer, &options).unwrap_err(),
        Error::DataMismatch {
            reason: "the match had 6 rows and these data 4".into()
        }
    );

    let outcome = crate::PassOutcome::from_pairs(
        // The codes of the ids a to f are their positions.
        vec![MatchedPair::new(0, 2), MatchedPair::new(1, 4)],
        Estimand::Att,
    );
    let bridged = Matched::from_outcome(&outcome, &IDS).expect("a result");
    assert!(matches!(
        bridged.balance_data(&data, &options),
        Err(Error::DataMismatch { .. })
    ));
}

#[test]
fn balance_reads_the_named_columns_and_checks_its_options() {
    let data = treatment_data(&IDS, &TREATED, &AGE, &SEX);
    let matched = treatment::match_groups(&data, &mahalanobis()).expect("a match");
    let named = BalanceOptions {
        covariates: Covariates::Named(vec!["sex".into()]),
        ..BalanceOptions::default()
    };
    let balance = matched.balance_data(&data, &named).expect("balance");
    let terms: Vec<&str> = balance.rows().iter().map(|row| row.term.as_str()).collect();
    assert_eq!(terms, ["sexf", "sexm"]);
    assert_eq!(balance.rows()[0].kind, TermKind::Binary);
    assert_eq!(balance.rows()[0].level.as_deref(), Some("f"));
    assert_eq!(balance.rows()[0].covariate.as_deref(), Some("sex"));

    let unknown = BalanceOptions {
        covariates: Covariates::Named(vec!["height".into()]),
        ..BalanceOptions::default()
    };
    assert!(matches!(
        matched.balance_data(&data, &unknown),
        Err(Error::UnknownColumn { .. })
    ));
    for thresholds in [
        Thresholds {
            mean_diff: Some(0.0),
            ..Thresholds::default()
        },
        Thresholds {
            variance_ratio: Some(1.0),
            ..Thresholds::default()
        },
        Thresholds {
            ks: Some(f64::NAN),
            ..Thresholds::default()
        },
    ] {
        let options = BalanceOptions {
            thresholds,
            ..BalanceOptions::default()
        };
        assert!(matches!(
            matched.balance_data(&data, &options),
            Err(Error::Option {
                option: "thresholds",
                ..
            })
        ));
    }
}

#[test]
fn a_column_called_distance_is_refused_beside_the_score() {
    let distance = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let data = TreatmentData::builder(&IDS, &TREATED)
        .numeric("age", &AGE[..])
        .numeric("distance", &distance[..])
        .build()
        .expect("a valid view");
    let options = Options {
        covariates: Covariates::Named(vec!["age".into()]),
        ..Options::new(Estimand::Att)
    };
    let matched = treatment::match_groups(&data, &options).expect("a match");
    assert!(matches!(
        matched.balance_data(&data, &BalanceOptions::default()),
        Err(Error::Option {
            option: "covariates",
            ..
        })
    ));
    let without = BalanceOptions {
        distance: false,
        ..BalanceOptions::default()
    };
    let balance = matched.balance_data(&data, &without).expect("balance");
    assert_eq!(balance.rows()[1].term, "distance");
    assert_eq!(balance.rows()[1].kind, TermKind::Continuous);
}

/// The weights by hand: `a` (age 30) is paired with `c` (31) and `b` (40)
/// with `e` (39), so the matched means are 35 in both groups.
#[test]
fn the_statistics_are_those_of_the_matched_weights() {
    let data = treatment_data(&IDS, &TREATED, &AGE, &SEX);
    let matched = treatment::match_groups(&data, &mahalanobis()).expect("a match");
    let options = BalanceOptions {
        binary: BinaryDifference::Raw,
        thresholds: Thresholds {
            mean_diff: Some(0.1),
            ..Thresholds::default()
        },
        ..BalanceOptions::default()
    };
    let balance = matched.balance_data(&data, &options).expect("balance");
    let age = balance.row("age").expect("age");
    assert_eq!(age.kind, TermKind::Continuous);
    assert!(close(age.before.mean_case, 35.0));
    assert!(close(age.before.mean_control, 45.5));
    assert!(close(age.after.mean_case, 35.0));
    assert!(close(age.after.mean_control, 35.0));
    assert!(close(age.after.smd, 0.0));
    // Age differs by 1 in each pair; the treated group's SD is sqrt(50).
    assert!(close(age.raw_pair_distance, 1.0));
    assert!(close(age.pair_distance, 1.0 / 50.0_f64.sqrt()));
    // sex: the treated are f and m, and so are their controls c and e.
    let f = balance.row("sexf").expect("a level");
    assert!(close(f.after.mean_case, 0.5));
    assert!(close(f.after.mean_control, 0.5));
    assert!(close(f.before.mean_control, 0.5));
    assert!(close(f.before.ecdf_max, 0.0));
    let checks = balance.threshold_checks();
    assert_eq!(checks.len(), 3);
    assert!(checks.iter().all(|check| check.mean_diff == Some(true)));
    let sizes = balance.sample_sizes();
    assert_eq!((sizes.cases.matched, sizes.controls.matched), (2, 2));
    assert_eq!(sizes.controls.unmatched, 2);
    let text = balance.to_string();
    assert!(
        text.starts_with("Summary of Balance for All Data:\n"),
        "{text}"
    );
    assert!(
        text.contains("Balance tally for mean differences"),
        "{text}"
    );
    assert!(text.contains("Balanced, <0.1         3"), "{text}");
    assert!(!text.contains("Percent Balance Improvement"), "{text}");

    let tidy = balance.tidy();
    assert_eq!(tidy.len(), tidy.value.len());
    let mut csv = Vec::new();
    tidy.write_csv(&mut csv).expect("writes");
    let csv = String::from_utf8(csv).expect("text");
    assert!(csv.contains("age,Contin.,matched,pair_distance,"), "{csv}");
}

/// A risk set where `b`, a case at day 1000, is also a control of `a`,
/// indexed at day 800. Every person is a control before matching.
#[test]
fn a_person_in_both_roles_counts_in_both_groups() {
    let ids = ["a", "b", "p1", "p2"];
    let birth = [0_i64, 1, 2, 3];
    let index = [Some(800_i64), Some(1000), None, None];
    let x = [1.0, 2.0, 3.0, 4.0];
    let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
        .index_date(DateCol::unix_days(&index[..]))
        .numeric("x", &x[..])
        .build()
        .expect("a cohort");
    let options = risk_set::Options {
        resident: false,
        control_reuse: ControlReuse::Replace,
        ..risk_set::Options::new(Seed(7), Ratio::up_to(3).expect("a ratio"))
    };
    let matched = risk_set::match_cases(&cohort, &options).expect("a match");
    assert_eq!(matched.n_sets(), 2);
    let balance = matched
        .balance_data(&cohort, &BalanceOptions::default())
        .expect("balance");
    assert_eq!(balance.estimand(), Estimand::Att);
    let row = balance.row("x").expect("x");
    assert!(close(row.before.mean_case, 1.5));
    assert!(close(row.before.mean_control, 2.5));
    // a's controls b, p1 and p2 weigh 1/3 each, b's p1 and p2 1/2 each.
    assert!(close(row.after.mean_case, 1.5));
    let control = (2.0 / 3.0 + 3.0 * 5.0 / 6.0 + 4.0 * 5.0 / 6.0) / 2.0;
    assert!(close(row.after.mean_control, control));
    let sizes = balance.sample_sizes();
    assert_eq!((sizes.cases.all, sizes.controls.all), (2, 4));
    assert_eq!((sizes.cases.matched, sizes.controls.matched), (2, 3));
    let text = balance.to_string();
    assert!(text.contains("Means Cases Means Control"), "{text}");

    let moved = [Some(800_i64), Some(1001), None, None];
    let other = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
        .index_date(DateCol::unix_days(&moved[..]))
        .build()
        .expect("a cohort");
    assert!(matches!(
        matched.balance_data(&other, &BalanceOptions::default()),
        Err(Error::DataMismatch { reason }) if reason.contains("index dates")
    ));
}

#[test]
fn strata_pair_every_case_with_every_control() {
    let data = treatment_data(&IDS, &TREATED, &AGE, &SEX);
    let options = Options {
        method: Method::Exact,
        distance: Distance::None,
        covariates: Covariates::Named(vec!["sex".into()]),
        ..Options::new(Estimand::Att)
    };
    let matched = treatment::match_groups(&data, &options).expect("a match");
    assert_eq!(matched.kind(), MatchKind::Strata);
    let balance = matched
        .balance_data(&data, &BalanceOptions::default())
        .expect("balance");
    // Stratum f: a (30) with c (31) and f (60); stratum m: b (40) with d
    // (52) and e (39). The four pairs differ by 1, 30, 12 and 1.
    let age = balance.row("age").expect("age");
    assert!(close(age.raw_pair_distance, 44.0 / 4.0));
    let never = BalanceOptions {
        pair_distance: Some(false),
        ..BalanceOptions::default()
    };
    let balance = matched.balance_data(&data, &never).expect("balance");
    assert_eq!(balance.row("age").expect("age").pair_distance, None);
    assert!(!balance.to_string().contains("Std. Pair Dist."));
}

/// A balance of continuous terms with the given statistics before and after
/// matching, checked against `thresholds`.
fn balance_of(rows: Vec<(&str, Stats, Stats)>, thresholds: Thresholds) -> Balance {
    Balance {
        rows: rows
            .into_iter()
            .map(|(term, before, after)| BalanceRow {
                term: term.to_string(),
                covariate: Some(term.to_string()),
                level: None,
                kind: TermKind::Continuous,
                before,
                after,
                pair_distance: None,
                raw_pair_distance: None,
            })
            .collect(),
        sample_sizes: SampleSizeTable::default(),
        estimand: Estimand::Att,
        risk_set: false,
        sampled: false,
        pair_distances: false,
        across_subclasses: false,
        options: BalanceOptions {
            thresholds,
            ..BalanceOptions::default()
        },
    }
}

#[test]
fn improvement_is_none_where_the_statistic_is_zero_before_matching() {
    let balance = balance_of(
        vec![
            (
                "a",
                Stats {
                    smd: Some(0.4),
                    var_ratio: Some(2.0),
                    ecdf_mean: Some(0.0),
                    ecdf_max: Some(0.2),
                    ..Stats::default()
                },
                Stats {
                    smd: Some(-0.1),
                    var_ratio: Some(1.0),
                    ecdf_mean: Some(0.0),
                    ecdf_max: None,
                    ..Stats::default()
                },
            ),
            (
                "b",
                Stats {
                    var_ratio: Some(0.5),
                    ..Stats::default()
                },
                Stats {
                    var_ratio: Some(1.25),
                    ..Stats::default()
                },
            ),
        ],
        Thresholds::default(),
    );
    let improvement = balance.improvement();
    let a = &improvement[0];
    assert!((a.smd.unwrap() - 75.0).abs() < 1e-12);
    assert!((a.var_ratio.unwrap() - 100.0).abs() < 1e-12);
    assert_eq!(a.ecdf_mean, None);
    assert_eq!(a.ecdf_max, None);
    // A ratio of 0.5 is as far from 1 as a ratio of 2, so 1.25 is closer.
    let expected =
        100.0 * (math::ln(0.5_f64).abs() - math::ln(1.25_f64).abs()) / math::ln(0.5_f64).abs();
    assert!((improvement[1].var_ratio.unwrap() - expected).abs() < 1e-12);
}

#[test]
fn threshold_checks_report_pass_and_fail() {
    let after = Stats {
        smd: Some(0.05),
        var_ratio: Some(1.0),
        ecdf_max: Some(0.06),
        ..Stats::default()
    };
    let rows = || vec![("x", Stats::default(), after)];
    let passing = balance_of(
        rows(),
        Thresholds {
            mean_diff: Some(0.1),
            variance_ratio: Some(2.0),
            ks: Some(0.1),
        },
    );
    let check = &passing.threshold_checks()[0];
    assert_eq!(check.term(), "x");
    assert_eq!(check.mean_diff(), Some(true));
    assert_eq!(check.variance_ratio(), Some(true));
    assert_eq!(check.ks(), Some(true));

    let failing = balance_of(
        rows(),
        Thresholds {
            mean_diff: Some(0.01),
            variance_ratio: None,
            ks: Some(0.05),
        },
    );
    let check = &failing.threshold_checks()[0];
    assert_eq!(check.mean_diff(), Some(false));
    assert_eq!(check.variance_ratio(), None);
    assert_eq!(check.ks(), Some(false));
}

#[test]
fn a_threshold_that_is_not_set_is_not_checked() {
    let after = Stats {
        smd: Some(5.0),
        var_ratio: Some(5.0),
        ecdf_max: Some(5.0),
        ..Stats::default()
    };
    let balance = balance_of(vec![("x", Stats::default(), after)], Thresholds::default());
    let check = &balance.threshold_checks()[0];
    assert_eq!(
        (check.mean_diff(), check.variance_ratio(), check.ks()),
        (None, None, None)
    );
}
