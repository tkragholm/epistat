//! The options' refusals, the checks against the data, the reasons for
//! unmatched units, and the door against `run_spec` on the same data.

use super::*;
use crate::matched::{MatchKind, Role, Unmatched};
use crate::spec::{SpecInput, SpecOutput, run_spec};
use crate::types::ConstraintReason;
use crate::{ColumnKind, MatchingRecord};

/// A data set of `n` units, a third of them treated, with two numeric
/// covariates, a categorical one and a date, from a fixed generator.
fn data(n: usize) -> TreatmentData {
    let mut state: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        #[expect(clippy::cast_precision_loss, reason = "53 bits of a u64")]
        let unit = (state >> 11) as f64 / (1_u64 << 53) as f64;
        unit
    };
    let ids: Vec<String> = (0..n).map(|i| format!("u{i:03}")).collect();
    let mut treated = Vec::with_capacity(n);
    let mut age = Vec::with_capacity(n);
    let mut income = Vec::with_capacity(n);
    let mut region = Vec::with_capacity(n);
    let mut day = Vec::with_capacity(n);
    for i in 0..n {
        let x = next();
        treated.push(i % 3 == 0);
        age.push(30.0 + 20.0 * x + if i % 3 == 0 { 5.0 } else { 0.0 });
        income.push(10.0 * next());
        region.push(if next() < 0.5 { "north" } else { "south" });
        #[expect(clippy::cast_possible_truncation, reason = "a day below 100")]
        day.push(Some(10_000_i64 + (next() * 100.0) as i64));
    }
    TreatmentData::builder(&ids, &treated)
        .numeric("age", &age)
        .numeric("income", &income)
        .categorical("region", &region)
        .date("visit", crate::Col::unix_days_nullable(&day))
        .build()
        .expect("a valid view")
}

/// The records of the treated and of the untreated, each in row order.
fn groups(data: &TreatmentData) -> (Vec<crate::CohortRow<'_>>, Vec<crate::CohortRow<'_>>) {
    let (treated, untreated): (Vec<_>, Vec<_>) = data
        .cohort()
        .rows()
        .zip(data.treated())
        .partition(|(_, is_treated)| **is_treated);
    (
        treated.into_iter().map(|(record, _)| record).collect(),
        untreated.into_iter().map(|(record, _)| record).collect(),
    )
}

fn with_method(method: Method) -> Options {
    Options {
        method,
        ..Options::default()
    }
}

fn option_of(error: &Error) -> &'static str {
    match error {
        Error::Option { option, .. } => option,
        other => panic!("not an option error: {other}"),
    }
}

#[test]
fn the_defaults_are_matchit_s() {
    let options = Options::default();
    assert_eq!(options.method, Method::Nearest(Nearest::default()));
    assert_eq!(
        Nearest::default(),
        Nearest {
            ratio: 1,
            replace: false,
            caliper: None,
            m_order: None
        }
    );
    assert_eq!(
        options.distance,
        Distance::Propensity(Propensity {
            link: Link::Logit,
            scale: Scale::Probability
        })
    );
    assert_eq!(options.covariates, Covariates::All);
    assert_eq!(options.estimand, Estimand::Att);
    assert!(options.constraints.is_empty() && options.seed.is_none());
    assert_eq!(Subclass::default().n, 6);
    assert_eq!(Full::default().min_controls.to_bits(), 0.0_f64.to_bits());
    assert!(options.check().is_ok());
}

#[test]
fn a_seed_is_required_exactly_when_the_method_draws() {
    let random_order = Options {
        method: Method::Nearest(Nearest {
            m_order: Some(Order::Random),
            ..Nearest::default()
        }),
        ..Options::default()
    };
    let random = Options {
        method: Method::RandomEligible(RandomEligible::default()),
        distance: Distance::None,
        ..Options::default()
    };
    for options in [random_order, random] {
        assert_eq!(option_of(&options.check().unwrap_err()), "seed");
        assert!(
            Options {
                seed: Some(3),
                ..options
            }
            .check()
            .is_ok()
        );
    }
    let quiet = [
        with_method(Method::Nearest(Nearest::default())),
        with_method(Method::Optimal(Optimal::default())),
        with_method(Method::Full(Full::default())),
        with_method(Method::Quick(Quick::default())),
        with_method(Method::Subclass(Subclass::default())),
        Options {
            distance: Distance::None,
            ..with_method(Method::Exact)
        },
        Options {
            distance: Distance::None,
            ..with_method(Method::Cem(Cem::default()))
        },
    ];
    for options in quiet {
        assert!(options.check().is_ok(), "{:?}", options.method);
        let error = Options {
            seed: Some(3),
            ..options
        }
        .check()
        .unwrap_err();
        assert_eq!(option_of(&error), "seed");
        assert!(error.to_string().contains("draws nothing"), "{error}");
    }
}

#[test]
fn each_method_takes_its_estimands() {
    for method in [
        Method::Nearest(Nearest::default()),
        Method::Optimal(Optimal::default()),
    ] {
        for estimand in [Estimand::Att, Estimand::Atc] {
            let options = Options {
                estimand,
                ..with_method(method.clone())
            };
            assert!(options.check().is_ok());
        }
        let options = Options {
            estimand: Estimand::Ate,
            ..with_method(method)
        };
        assert!(matches!(
            options.check(),
            Err(Error::UnsupportedEstimand {
                estimand: Estimand::Ate,
                ..
            })
        ));
    }
    for method in [
        Method::Full(Full::default()),
        Method::Quick(Quick::default()),
        Method::Subclass(Subclass::default()),
    ] {
        let options = Options {
            estimand: Estimand::Ate,
            ..with_method(method)
        };
        assert!(options.check().is_ok());
        for refused in [Estimand::Ato, Estimand::Atm] {
            let options = Options {
                estimand: refused,
                ..options.clone()
            };
            assert!(matches!(
                options.check(),
                Err(Error::UnsupportedEstimand { .. })
            ));
        }
    }
}

#[test]
fn options_that_do_not_fit_are_refused_before_the_data() {
    let refused = [
        (
            with_method(Method::Nearest(Nearest {
                ratio: 0,
                ..Nearest::default()
            })),
            "ratio",
        ),
        (
            Options {
                distance: Distance::Mahalanobis,
                ..with_method(Method::Nearest(Nearest {
                    caliper: Some(Caliper::Sd(0.2)),
                    ..Nearest::default()
                }))
            },
            "caliper",
        ),
        (
            with_method(Method::Nearest(Nearest {
                caliper: Some(Caliper::Units(-1.0)),
                ..Nearest::default()
            })),
            "caliper",
        ),
        (
            Options {
                distance: Distance::Euclidean { scaled: true },
                ..with_method(Method::Nearest(Nearest {
                    m_order: Some(Order::Largest),
                    ..Nearest::default()
                }))
            },
            "m_order",
        ),
        (
            with_method(Method::Nearest(Nearest {
                replace: true,
                m_order: Some(Order::Closest),
                ..Nearest::default()
            })),
            "m_order",
        ),
        (
            Options {
                distance: Distance::None,
                ..Options::default()
            },
            "distance",
        ),
        (with_method(Method::Exact), "distance"),
        (
            Options {
                distance: Distance::Mahalanobis,
                ..with_method(Method::Subclass(Subclass::default()))
            },
            "distance",
        ),
        (
            Options {
                distance: Distance::Score {
                    column: "age".to_string(),
                },
                covariates: Covariates::Named(vec!["income".to_string()]),
                ..Options::default()
            },
            "covariates",
        ),
        (
            with_method(Method::Full(Full {
                omit_fraction: Some(0.1),
                mean_controls: Some(2.0),
                ..Full::default()
            })),
            "full",
        ),
        (
            with_method(Method::Subclass(Subclass {
                n: 0,
                ..Subclass::default()
            })),
            "subclass",
        ),
        (
            Options {
                constraints: vec![Constraint::birth_window(30)],
                ..Options::default()
            },
            "constraints",
        ),
        (
            Options {
                constraints: vec![
                    Constraint::within("age", 1.0).on_missing(CaliperMissing::MatchMissing),
                ],
                ..Options::default()
            },
            "constraints",
        ),
        (
            Options {
                constraints: vec![Constraint::exact("region").missing_as_level()],
                ..Options::default()
            },
            "constraints",
        ),
        (
            Options {
                constraints: vec![Constraint::exact("region")],
                ..with_method(Method::Subclass(Subclass::default()))
            },
            "constraints",
        ),
        (
            Options {
                constraints: vec![Constraint::within("age", 1.0)],
                ..with_method(Method::Quick(Quick::default()))
            },
            "constraints",
        ),
    ];
    for (options, option) in refused {
        let error = options.check().unwrap_err();
        assert_eq!(option_of(&error), option, "{options:?}: {error}");
        assert!(Plan::new(options).is_err());
    }
}

#[test]
fn options_read_back_from_their_serde_form() {
    let options = Options {
        method: Method::Nearest(Nearest {
            ratio: 2,
            replace: true,
            caliper: Some(Caliper::Sd(0.2)),
            m_order: Some(Order::Smallest),
        }),
        estimand: Estimand::Atc,
        constraints: vec![Constraint::exact("region")],
        ..Options::default()
    };
    let text = serde_json::to_string(&options).expect("serialises");
    let back: Options = serde_json::from_str(&text).expect("reads back");
    assert_eq!(back, options);
    let full: Options =
        serde_json::from_str(r#"{"method": {"kind": "full", "max_controls": 3.0}}"#)
            .expect("a partial form takes the defaults");
    assert_eq!(
        full.method,
        Method::Full(Full {
            max_controls: Some(3.0),
            ..Full::default()
        })
    );
    // An option of another method is not read.
    assert!(
        serde_json::from_str::<Options>(r#"{"method": {"kind": "full", "ratio": 2}}"#).is_err()
    );
    assert!(serde_json::from_str::<Options>(r#"{"ratio": 2}"#).is_err());
}

#[test]
fn columns_the_data_lack_or_hold_otherwise_are_refused() {
    let data = data(60);
    let unknown = Options {
        covariates: Covariates::Named(vec!["age".to_string(), "sex".to_string()]),
        ..Options::default()
    };
    match match_groups(&data, &unknown) {
        Err(Error::UnknownColumn { name, known }) => {
            assert_eq!(name, "sex");
            assert_eq!(known, ["age", "income", "region", "visit"]);
        }
        other => panic!("{other:?}"),
    }
    let within_on_category = Options {
        constraints: vec![Constraint::within("region", 1.0)],
        ..Options::default()
    };
    assert!(matches!(
        match_groups(&data, &within_on_category),
        Err(Error::WrongColumnKind {
            expected: ColumnKind::Numeric,
            found: ColumnKind::Categorical,
            ..
        })
    ));
    // Exact matching on every covariate needs every covariate categorical.
    let exact = Options {
        distance: Distance::None,
        ..with_method(Method::Exact)
    };
    assert!(matches!(
        match_groups(&data, &exact),
        Err(Error::WrongColumnKind { .. })
    ));
    let one_group = TreatmentData::builder(&["a", "b"], &[true, true])
        .numeric("x", &[1.0, 2.0][..])
        .build()
        .expect("a valid view");
    assert_eq!(
        match_groups(&one_group, &Options::default()).unwrap_err(),
        Error::EmptyGroup
    );
}

#[test]
fn the_door_gives_the_pairs_weights_and_diagnostics_of_run_spec() {
    let data = data(90);
    let (cases, controls) = groups(&data);
    let ids: Vec<String> = data
        .cohort()
        .rows()
        .map(|record| record.id().to_string())
        .collect();
    for (method, spec_method, ratio) in [
        (
            Method::Nearest(Nearest {
                ratio: 2,
                ..Nearest::default()
            }),
            MatchMethod::Nearest,
            2,
        ),
        (Method::Optimal(Optimal::default()), MatchMethod::Optimal, 1),
    ] {
        let matched = match_groups(&data, &with_method(method.clone())).expect("matches");
        let spec = MatchSpec {
            method: spec_method,
            ratio,
            distance: DistanceSpec::Propensity {
                covariates: CovariatesSpec::default(),
                link: LinkSpec::Logit,
                estimator: crate::spec::EstimatorSpec::Glm,
                scale: ScaleSpec::Probability,
                sampling_weights: None,
                caliper: None,
            },
            seed: Some(1),
            ..MatchSpec::default()
        };
        let SpecOutput::Pairs {
            outcome,
            propensity,
        } = run_spec(
            &spec,
            SpecInput::Standard {
                cases: &cases,
                controls: &controls,
            },
        )
        .expect("runs")
        else {
            panic!("pairs");
        };
        let through_door = matched.to_outcome(0, &ids).expect("labels").expect("ran");
        assert_eq!(
            format!("{:?}", through_door.pairs),
            format!("{:?}", outcome.pairs),
            "{method:?}"
        );
        assert_eq!(
            format!("{:?}", through_door.diagnostics),
            format!("{:?}", outcome.diagnostics),
            "{method:?}"
        );
        let propensity = propensity.expect("a fitted score");
        assert_eq!(
            matched
                .propensity()
                .expect("a fitted score")
                .distance_scores,
            propensity.distance_scores
        );
        let weights = matched.to_unit_weight_table(&ids).expect("labels");
        let engine = crate::match_weights_from_pairs(
            &outcome.pairs,
            crate::MatchWeightMethod::CaseUnitControlFractional,
        )
        .to_table();
        assert_eq!(format!("{weights:?}"), format!("{engine:?}"), "{method:?}");
    }
}

#[test]
fn a_method_that_draws_nothing_gives_the_same_bits_for_any_seed() {
    let data = data(90);
    let (cases, controls) = groups(&data);
    for method in [
        Method::Nearest(Nearest::default()),
        Method::Optimal(Optimal::default()),
        Method::Full(Full::default()),
        Method::Subclass(Subclass::default()),
        Method::Quick(Quick::default()),
    ] {
        let options = with_method(method.clone());
        let scores = match_groups(&data, &options)
            .expect("matches")
            .distance()
            .expect("scores")
            .to_vec();
        let map: std::collections::BTreeMap<String, f64> = data
            .cohort()
            .rows()
            .zip(&scores)
            .map(|(record, &score)| (record.id().to_string(), score))
            .collect();
        let run = |seed| {
            let spec = MatchSpec {
                seed: Some(seed),
                ..options.to_spec(options.spec_distance(map.clone()))
            };
            let output = run_spec(
                &spec,
                SpecInput::Standard {
                    cases: &cases,
                    controls: &controls,
                },
            )
            .expect("runs");
            format!("{output:?}")
        };
        assert_eq!(run(0), run(20_261_128), "{method:?}");
    }
}

#[test]
fn random_choice_among_the_eligible_follows_its_seed() {
    let data = data(60);
    let options = |seed| Options {
        method: Method::RandomEligible(RandomEligible::default()),
        distance: Distance::None,
        constraints: vec![
            Constraint::exact("region"),
            Constraint::within_days("visit", 30),
        ],
        seed: Some(seed),
        ..Options::default()
    };
    let pairs = |seed| {
        match_groups(&data, &options(seed))
            .expect("matches")
            .pair_table()
            .expect("pairs")
    };
    assert_eq!(pairs(5), pairs(5));
    assert_ne!(pairs(5), pairs(6));
    let matched = match_groups(&data, &options(5)).expect("matches");
    assert_eq!(
        matched.n_sets() + matched.unmatched().len(),
        data.n_treated()
    );
    let rows: Vec<_> = data.cohort().rows().collect();
    for set in matched.sets() {
        let focal = rows[set.focal as usize];
        for &control in set.controls {
            let control = rows[control as usize];
            assert_eq!(focal.stratum("region"), control.stratum("region"));
            let days = |record: crate::CohortRow<'_>| record.numeric("visit").expect("a day");
            assert!((days(focal) - days(control)).abs() <= 30.0);
        }
    }
}

#[test]
fn every_focal_unit_is_matched_or_has_a_reason() {
    // Six treated, two untreated: a stratum with no untreated unit, a caliper
    // on a column that refuses some, a distance caliper, and more treated
    // than untreated.
    let ids = ["t1", "t2", "t3", "t4", "t5", "t6", "c1", "c2"];
    let treated = [true, true, true, true, true, true, false, false];
    let site = ["a", "a", "a", "a", "a", "b", "a", "a"];
    let income = [1.0, 1.1, 1.2, 9.0, 1.05, 1.0, 1.0, 1.1];
    let score = [0.50, 0.51, 0.52, 0.53, 0.99, 0.5, 0.50, 0.51];
    let data = TreatmentData::builder(&ids, &treated)
        .categorical("site", &site[..])
        .numeric("income", &income[..])
        .numeric("score", &score[..])
        .build()
        .expect("a valid view");
    let options = Options {
        method: Method::Nearest(Nearest {
            caliper: Some(Caliper::Units(0.1)),
            m_order: Some(Order::Data),
            ..Nearest::default()
        }),
        distance: Distance::Score {
            column: "score".to_string(),
        },
        constraints: vec![Constraint::exact("site"), Constraint::within("income", 0.5)],
        ..Options::default()
    };
    let matched = match_groups(&data, &options).expect("matches");
    assert_eq!(matched.n_sets(), 2);
    let reasons: Vec<(u32, Unmatched)> = matched
        .unmatched()
        .iter()
        .map(|unit| (unit.row, unit.reason.clone()))
        .collect();
    assert_eq!(
        reasons,
        [
            (2, Unmatched::UsedUp),
            (3, Unmatched::Refused(ConstraintReason::CaliperExceeded)),
            (4, Unmatched::BeyondCaliper),
            (5, Unmatched::NoCandidateInStratum),
        ]
    );
    assert!(
        matched
            .unmatched()
            .iter()
            .all(|unit| unit.role == Role::Treated)
    );
    let text = matched.to_string();
    assert!(
        text.starts_with("Treatment-group matching: 1:1 nearest neighbour"),
        "{text}"
    );
    assert!(text.contains("estimand  ATT (realised ATM)"), "{text}");
}

#[test]
fn exact_and_coarsened_matching_give_strata_with_weights() {
    let data = data(90);
    let exact = Options {
        method: Method::Exact,
        distance: Distance::None,
        covariates: Covariates::Named(vec!["region".to_string()]),
        ..Options::default()
    };
    let matched = match_groups(&data, &exact).expect("matches");
    assert_eq!(matched.kind(), MatchKind::Strata);
    assert_eq!(matched.n_sets(), 2);
    assert!(matched.pair_table().is_none() && matched.match_matrix().is_none());
    assert_eq!(matched.sets().len(), 0);
    let rows: Vec<_> = data.cohort().rows().collect();
    for subclass in matched.subclasses() {
        let region = rows[subclass.focal[0] as usize].stratum("region");
        assert!(
            subclass
                .focal
                .iter()
                .chain(&subclass.others)
                .all(|&row| rows[row as usize].stratum("region") == region)
        );
        for &row in &subclass.focal {
            assert_eq!(matched.sets_of(row, Role::Treated), [subclass.set]);
            assert_eq!(matched.sets_of(row, Role::Control), [0_u32; 0]);
        }
    }
    // Under the ATT the treated weigh 1.
    let table = matched.unit_table();
    for (at, role) in table.role.iter().enumerate() {
        if *role == Role::Treated {
            assert_eq!(table.weight[at].to_bits(), 1.0_f64.to_bits());
        }
    }
    let cem = Options {
        method: Method::Cem(Cem {
            cutpoints: vec![("age".to_string(), Bins::Count(3))],
            ..Cem::default()
        }),
        distance: Distance::None,
        covariates: Covariates::Named(vec!["age".to_string(), "region".to_string()]),
        estimand: Estimand::Ate,
        ..Options::default()
    };
    let matched = match_groups(&data, &cem).expect("matches");
    assert_eq!(matched.kind(), MatchKind::Strata);
    assert!(matched.n_sets() > 1, "coarsened strata of age and region");
    assert_eq!(matched.estimand().requested, Estimand::Ate);
}

#[test]
fn the_untreated_are_focal_under_the_atc() {
    let data = data(90);
    let options = Options {
        estimand: Estimand::Atc,
        method: Method::Nearest(Nearest {
            replace: true,
            ..Nearest::default()
        }),
        ..Options::default()
    };
    let matched = match_groups(&data, &options).expect("matches");
    assert_eq!(
        (matched.focal_role(), matched.other_role()),
        (Role::Control, Role::Treated)
    );
    assert_eq!(matched.n_focal(), data.len() - data.n_treated());
    let treated = data.treated();
    for set in matched.sets() {
        assert!(!treated[set.focal as usize]);
        assert!(set.controls.iter().all(|&row| treated[row as usize]));
    }
    let sizes = matched.sample_sizes();
    assert_eq!(sizes.focal_role, Role::Control);
    assert_eq!(sizes.other.all, data.n_treated());
    assert_eq!(matched.estimand().requested, Estimand::Atc);
}
