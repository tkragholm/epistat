//! The options' refusals, the checks against the data, the reasons for
//! unmatched units, and the door against `run_spec` on the same data.

use super::*;
use crate::matched::{MatchKind, MatchRole as Role, Unmatched};
use crate::spec::{SpecOutput, run_spec};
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
        .date("visit", crate::DateCol::unix_days(&day))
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
        ..Options::new(Estimand::Att)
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
    let options = Options::new(Estimand::Att);
    assert_eq!(options.method, Method::Nearest(Nearest::default()));
    assert_eq!(
        Nearest::default(),
        Nearest {
            ratio: 1,
            replace: false,
            caliper: None,
            m_order: None,
            variable_ratio: None,
            mahvars: None,
            assignment: None,
        }
    );
    assert_eq!(
        options.distance,
        Distance::Propensity(Propensity {
            model: PsModel::Glm,
            link: Link::Logit,
            scale: Scale::Probability
        })
    );
    assert_eq!(options.covariates, Covariates::All);
    assert_eq!(options.estimand, Estimand::Att);
    assert!(options.constraints.is_empty() && options.seed.is_none());
    assert!(options.discard.is_none());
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
        ..Options::new(Estimand::Att)
    };
    let random = Options {
        method: Method::RandomEligible(RandomEligible::default()),
        distance: Distance::None,
        ..Options::new(Estimand::Att)
    };
    for options in [random_order, random] {
        assert_eq!(option_of(&options.check().unwrap_err()), "seed");
        assert!(
            Options {
                seed: Some(Seed(3)),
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
            seed: Some(Seed(3)),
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
                distance: Distance::Mahalanobis(Mahalanobis::default()),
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
                ..Options::new(Estimand::Att)
            },
            "distance",
        ),
        (with_method(Method::Exact), "distance"),
        (
            Options {
                distance: Distance::Mahalanobis(Mahalanobis::default()),
                ..with_method(Method::Subclass(Subclass::default()))
            },
            "distance",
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
                ..Options::new(Estimand::Att)
            },
            "constraints",
        ),
        (
            Options {
                constraints: vec![
                    Constraint::within("age", 1.0).on_missing(CaliperMissing::MatchMissing),
                ],
                ..Options::new(Estimand::Att)
            },
            "constraints",
        ),
        (
            Options {
                constraints: vec![Constraint::exact("region").missing_as_level()],
                ..Options::new(Estimand::Att)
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
        let error = options
            .check()
            .expect_err(&format!("{options:?} is refused"));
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
            ..Nearest::default()
        }),
        estimand: Estimand::Atc,
        constraints: vec![Constraint::exact("region")],
        ..Options::new(Estimand::Att)
    };
    let text = serde_json::to_string(&options).expect("serialises");
    let back: Options = serde_json::from_str(&text).expect("reads back");
    assert_eq!(back, options);
    let full: Options =
        serde_json::from_str(
            r#"{"method": {"kind": "full", "max_controls": 3.0}, "estimand": "att"}"#,
        )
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
    // The estimand has no default.
    let missing = serde_json::from_str::<Options>(r#"{"method": {"kind": "full"}}"#)
        .expect_err("no estimand");
    assert!(missing.to_string().contains("estimand"), "{missing}");
}

#[test]
fn columns_the_data_lack_or_hold_otherwise_are_refused() {
    let data = data(60);
    let unknown = Options {
        covariates: Covariates::Named(vec!["age".to_string(), "sex".to_string()]),
        ..Options::new(Estimand::Att)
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
        ..Options::new(Estimand::Att)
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
        match_groups(&one_group, &Options::new(Estimand::Att)).unwrap_err(),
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
        .map(|record| {
            data.cohort()
                .label(record.id())
                .expect("a label")
                .to_string()
        })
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
        } = run_spec(&spec, &cases, &controls)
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
                .distance_scores(),
            propensity.distance_scores()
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
        let map: std::collections::BTreeMap<u32, f64> = data
            .cohort()
            .rows()
            .zip(&scores)
            .map(|(record, &score)| (record.id(), score))
            .collect();
        let run = |seed| {
            let spec = MatchSpec {
                seed: Some(seed),
                ..options.to_spec(options.spec_distance(map.clone(), None))
            };
            let output = run_spec(&spec, &cases, &controls)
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
        ..Options::new(Estimand::Att)
    };
    let pairs = |seed| {
        match_groups(&data, &options(seed))
            .expect("matches")
            .pair_table()
            .expect("pairs")
    };
    assert_eq!(pairs(Seed(5)), pairs(Seed(5)));
    assert_ne!(pairs(Seed(5)), pairs(Seed(6)));
    let matched = match_groups(&data, &options(Seed(5))).expect("matches");
    assert_eq!(
        matched.n_sets() + matched.unmatched().len(),
        data.n_treated()
    );
    let rows: Vec<_> = data.cohort().rows().collect();
    for set in matched.sets() {
        let focal = rows[set.focal() as usize];
        for &control in set.controls() {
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
        ..Options::new(Estimand::Att)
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
        ..Options::new(Estimand::Att)
    };
    let matched = match_groups(&data, &exact).expect("matches");
    assert_eq!(matched.kind(), MatchKind::Strata);
    assert_eq!(matched.n_sets(), 2);
    assert!(matched.pair_table().is_none() && matched.match_matrix().is_none());
    assert_eq!(matched.sets().len(), 0);
    let rows: Vec<_> = data.cohort().rows().collect();
    for subclass in matched.subclasses() {
        let region = rows[subclass.focal()[0] as usize].stratum("region");
        assert!(
            subclass
                .focal()
                .iter()
                .chain(subclass.others())
                .all(|&row| rows[row as usize].stratum("region") == region)
        );
        for &row in subclass.focal() {
            assert_eq!(matched.sets_of(row, Role::Treated), [subclass.set()]);
            assert_eq!(matched.sets_of(row, Role::Control), [0_u32; 0]);
        }
    }
    // Under the ATT the treated weigh 1.
    let table = matched.unit_table();
    for (at, role) in table.role().iter().enumerate() {
        if *role == Role::Treated {
            assert_eq!(table.weight()[at].to_bits(), 1.0_f64.to_bits());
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
        ..Options::new(Estimand::Att)
    };
    let matched = match_groups(&data, &cem).expect("matches");
    assert_eq!(matched.kind(), MatchKind::Strata);
    assert!(matched.n_sets() > 1, "coarsened strata of age and region");
    assert_eq!(matched.estimand().requested(), Estimand::Ate);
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
        ..Options::new(Estimand::Att)
    };
    let matched = match_groups(&data, &options).expect("matches");
    assert_eq!(
        (matched.focal_role(), matched.other_role()),
        (Role::Control, Role::Treated)
    );
    assert_eq!(matched.n_focal(), data.len() - data.n_treated());
    let treated = data.treated();
    for set in matched.sets() {
        assert!(!treated[set.focal() as usize]);
        assert!(set.controls().iter().all(|&row| treated[row as usize]));
    }
    let sizes = matched.sample_sizes();
    assert_eq!(sizes.focal_role(), Role::Control);
    assert_eq!(sizes.other().all(), data.n_treated());
    assert_eq!(matched.estimand().requested(), Estimand::Atc);
}

#[test]
fn the_further_methods_draw_only_as_their_options_say() {
    let genetic = |population, nboots| Options {
        method: Method::Genetic(Genetic {
            population,
            loss: Loss::PValues(PValues {
                nboots,
                ..PValues::default()
            }),
            ..Genetic::default()
        }),
        ..Options::new(Estimand::Att)
    };
    let cv = Options {
        distance: Distance::Propensity(Propensity {
            model: PsModel::ElasticNetCv {
                mixing: 1.0,
                folds: 5,
                rule: PenaltyRule::OneStandardError,
            },
            ..Propensity::default()
        }),
        ..Options::new(Estimand::Att)
    };
    let k2k = |distance| Options {
        method: Method::Cem(Cem {
            k2k: Some(K2k {
                distance,
                ..K2k::default()
            }),
            ..Cem::default()
        }),
        distance: Distance::None,
        ..Options::new(Estimand::Att)
    };
    let drawing = [genetic(100, 0), genetic(0, 50), cv, k2k(Distance::None)];
    for options in drawing {
        assert!(options.draws(), "{:?}", options.method);
        assert_eq!(option_of(&options.check().unwrap_err()), "seed");
        assert!(
            Options {
                seed: Some(Seed(3)),
                ..options
            }
            .check()
            .is_ok()
        );
    }
    let quiet = [
        genetic(0, 0),
        k2k(Distance::Mahalanobis(Mahalanobis::default())),
        Options {
            method: Method::Cardinality(Cardinality::default()),
            distance: Distance::None,
            ..Options::new(Estimand::Att)
        },
    ];
    for options in quiet {
        assert!(!options.draws(), "{:?}", options.method);
        assert!(options.check().is_ok(), "{:?}", options.method);
        let seeded = Options {
            seed: Some(Seed(3)),
            ..options
        };
        assert_eq!(option_of(&seeded.check().unwrap_err()), "seed");
    }
}

#[test]
fn the_further_options_refuse_what_they_cannot_read() {
    let cbps_atc = Options {
        distance: Distance::Propensity(Propensity {
            model: PsModel::Cbps { over: true },
            ..Propensity::default()
        }),
        estimand: Estimand::Atc,
        ..Options::new(Estimand::Att)
    };
    assert!(matches!(
        cbps_atc.check(),
        Err(Error::UnsupportedEstimand { method: "cbps", .. })
    ));
    let genetic_atc = Options {
        method: Method::Genetic(Genetic {
            population: 0,
            ..Genetic::default()
        }),
        estimand: Estimand::Atc,
        ..Options::new(Estimand::Att)
    };
    assert!(matches!(
        genetic_atc.check(),
        Err(Error::UnsupportedEstimand { .. })
    ));
    let refused = [
        (
            "discard",
            Options {
                distance: Distance::None,
                discard: Some(Discard::group(DiscardGroup::Both)),
                ..with_method(Method::Exact)
            },
        ),
        (
            "discard",
            Options {
                distance: Distance::Score {
                    column: "age".to_string(),
                },
                discard: Some(Discard::group(DiscardGroup::Both).reestimated()),
                ..Options::new(Estimand::Att)
            },
        ),
        (
            "discard",
            Options {
                distance: Distance::Mahalanobis(Mahalanobis::default()),
                discard: Some(Discard::group(DiscardGroup::Treated)),
                ..Options::new(Estimand::Att)
            },
        ),
        (
            "variable_ratio",
            with_method(Method::Nearest(Nearest {
                ratio: 2,
                variable_ratio: Some(VariableRatio {
                    mean: 2.0,
                    min: 1,
                    max: 3,
                }),
                ..Nearest::default()
            })),
        ),
        (
            "variable_ratio",
            with_method(Method::Nearest(Nearest {
                variable_ratio: Some(VariableRatio {
                    mean: 2.0,
                    min: 2,
                    max: 3,
                }),
                ..Nearest::default()
            })),
        ),
        (
            "mahvars",
            Options {
                distance: Distance::Mahalanobis(Mahalanobis::default()),
                ..with_method(Method::Nearest(Nearest {
                    mahvars: Some(vec!["age".to_string()]),
                    ..Nearest::default()
                }))
            },
        ),
        (
            "m_order",
            with_method(Method::Nearest(Nearest {
                m_order: Some(Order::Closest),
                assignment: Some(Assignment::Sequential),
                ..Nearest::default()
            })),
        ),
        (
            "distance",
            Options {
                distance: Distance::Matrix(PairDistances { rows: Vec::new() }),
                ..with_method(Method::Quick(Quick::default()))
            },
        ),
        (
            "distance",
            Options {
                distance: Distance::Mahalanobis(Mahalanobis::default()),
                ..with_method(Method::Genetic(Genetic {
                    population: 0,
                    ..Genetic::default()
                }))
            },
        ),
        (
            "distance",
            Options {
                distance: Distance::Propensity(Propensity {
                    model: PsModel::ElasticNet {
                        mixing: 1.5,
                        lambda: 0.1,
                        standardise: true,
                    },
                    ..Propensity::default()
                }),
                ..Options::new(Estimand::Att)
            },
        ),
        (
            "distance",
            Options {
                distance: Distance::Propensity(Propensity {
                    model: PsModel::Cbps { over: true },
                    link: Link::Probit,
                    ..Propensity::default()
                }),
                ..Options::new(Estimand::Att)
            },
        ),
        (
            "genetic",
            Options {
                seed: Some(Seed(1)),
                ..with_method(Method::Genetic(Genetic {
                    population: 1,
                    ..Genetic::default()
                }))
            },
        ),
        (
            "mahvars",
            Options {
                distance: Distance::None,
                ..with_method(Method::Cardinality(Cardinality {
                    ratio: Some(1.5),
                    mahvars: Some(vec!["age".to_string()]),
                    ..Cardinality::default()
                }))
            },
        ),
        (
            "cardinality",
            Options {
                distance: Distance::None,
                ..with_method(Method::Cardinality(Cardinality {
                    tols: vec![Tolerance::Sd(-0.1)],
                    ..Cardinality::default()
                }))
            },
        ),
        (
            "k2k",
            Options {
                distance: Distance::None,
                ..with_method(Method::Cem(Cem {
                    k2k: Some(K2k {
                        m_order: Some(Order::Largest),
                        ..K2k::default()
                    }),
                    ..Cem::default()
                }))
            },
        ),
        (
            "fine_balance",
            with_method(Method::Optimal(Optimal {
                fine_balance: Some(FineBalance {
                    levels: vec![Vec::new()],
                    mode: BalanceMode::Near,
                }),
                ..Optimal::default()
            })),
        ),
    ];
    for (option, options) in refused {
        let error = options.check().unwrap_err();
        assert_eq!(option_of(&error), option, "{error}");
    }
}

#[test]
fn sampling_weights_are_checked_where_they_enter_and_refused_where_unread() {
    let ids = ["a", "b", "c", "d"];
    let treated = [true, true, false, false];
    let x = [1.0, 2.0, 1.5, 3.0];
    let prior = epistat_core::CaseWeights::new(&[1.0, 1.0, 2.0, 1.0]).expect("weights");
    let error = TreatmentData::builder(&ids, &treated)
        .numeric("x", &x[..])
        .weights(prior)
        .build()
        .unwrap_err();
    assert_eq!(option_of(&error), "sampling_weights");
    let short = epistat_core::CaseWeights::sampling(&[1.0, 2.0]).expect("weights");
    assert!(matches!(
        TreatmentData::builder(&ids, &treated)
            .numeric("x", &x[..])
            .weights(short)
            .build(),
        Err(Error::ColumnLength { .. })
    ));

    let weights: Vec<f64> = (0..90).map(|i| 0.5 + f64::from(i % 5) / 2.0).collect();
    let plain = data(90);
    let ids: Vec<String> = plain
        .cohort()
        .rows()
        .map(|record| {
            plain
                .cohort()
                .label(record.id())
                .expect("a label")
                .to_string()
        })
        .collect();
    let weighted = rebuild_with_weights(&plain, &ids, &weights);
    assert_eq!(weighted.weights(), Some(&weights[..]));
    let mahalanobis = Options {
        distance: Distance::Mahalanobis(Mahalanobis::default()),
        ..Options::new(Estimand::Att)
    };
    assert!(match_groups(&plain, &mahalanobis).is_ok());
    assert_eq!(
        option_of(&match_groups(&weighted, &mahalanobis).unwrap_err()),
        "sampling_weights"
    );
    // The weights enter the propensity model and are given with the result,
    // apart from the matching weights.
    let unweighted = match_groups(&plain, &Options::new(Estimand::Att)).expect("matches");
    let matched = match_groups(&weighted, &Options::new(Estimand::Att)).expect("matches");
    assert_ne!(matched.distance(), unweighted.distance());
    assert_eq!(matched.sampling_weights(), Some(&weights[..]));
    assert!(unweighted.sampling_weights().is_none());
    assert!(
        matched
            .unit_table()
            .weight()
            .iter()
            .all(|&weight| weight.to_bits() == 1.0_f64.to_bits())
    );
}

/// The view of `data()`, with sampling weights.
fn rebuild_with_weights(plain: &TreatmentData, ids: &[String], weights: &[f64]) -> TreatmentData {
    let rows: Vec<crate::CohortRow<'_>> = plain.cohort().rows().collect();
    let column = |name: &str| -> Vec<f64> {
        rows.iter()
            .map(|record| record.numeric(name).expect("a value"))
            .collect()
    };
    let region: Vec<String> = rows
        .iter()
        .map(|record| record.stratum("region").expect("a value").to_string())
        .collect();
    let (age, income) = (column("age"), column("income"));
    TreatmentData::builder(ids, plain.treated())
        .numeric("age", &age)
        .numeric("income", &income)
        .categorical("region", &region)
        .weights(epistat_core::CaseWeights::sampling(weights).expect("weights"))
        .build()
        .expect("a valid view")
}

#[test]
fn fine_balance_and_k2k_through_the_door_are_those_of_run_spec() {
    let data = data(90);
    let (cases, controls) = groups(&data);
    let ids: Vec<String> = data
        .cohort()
        .rows()
        .map(|record| {
            data.cohort()
                .label(record.id())
                .expect("a label")
                .to_string()
        })
        .collect();
    let options = with_method(Method::Optimal(Optimal {
        fine_balance: Some(FineBalance::on_keys(["region"])),
        ..Optimal::default()
    }));
    let matched = match_groups(&data, &options).expect("matches");
    let scores: std::collections::BTreeMap<u32, f64> = data
        .cohort()
        .rows()
        .map(|record| record.id())
        .zip(matched.distance().expect("scores").iter().copied())
        .collect();
    let spec = options.to_spec(options.spec_distance(scores, None));
    let SpecOutput::Pairs { outcome, .. } = run_spec(&spec, &cases, &controls)
    .expect("runs") else {
        panic!("pairs");
    };
    let through_door = matched.to_outcome(0, &ids).expect("labels").expect("ran");
    assert_eq!(
        format!("{:?}", through_door.pairs),
        format!("{:?}", outcome.pairs)
    );
    // Fine balance: the matched controls have the treated units' counts in
    // each region, since the controls of each region outnumber its treated.
    let count = |rows: &mut dyn Iterator<Item = u32>, region: &str| {
        rows.filter(|&row| {
            data.cohort()
                .rows()
                .nth(row as usize)
                .expect("a row")
                .stratum("region")
                == Some(region)
        })
        .count()
    };
    for region in ["north", "south"] {
        let focal = count(&mut matched.sets().map(|set| set.focal()), region);
        let others = count(
            &mut matched.sets().flat_map(|set| set.controls().iter().copied()),
            region,
        );
        assert_eq!(focal, others, "{region}");
    }

    let k2k = Options {
        method: Method::Cem(Cem {
            k2k: Some(K2k::default()),
            ..Cem::default()
        }),
        distance: Distance::None,
        covariates: Covariates::Named(vec!["region".to_string(), "income".to_string()]),
        ..Options::new(Estimand::Att)
    };
    let matched = match_groups(&data, &k2k).expect("matches");
    assert_eq!(matched.kind(), MatchKind::Pairs);
    assert!(matched.sets().all(|set| set.controls().len() == 1));
    assert_eq!(
        matched.n_sets() + matched.unmatched().len(),
        data.n_treated()
    );
    assert!(
        matched
            .unmatched()
            .iter()
            .all(|unit| matches!(unit.reason, Unmatched::EmptyStratum | Unmatched::UsedUp))
    );
}

#[test]
fn discarded_units_are_listed_and_counted_by_group() {
    let data = data(90);
    let options = Options {
        discard: Some(Discard::group(DiscardGroup::Both)),
        ..Options::new(Estimand::Att)
    };
    let matched = match_groups(&data, &options).expect("matches");
    let scores = matched.distance().expect("scores");
    let (mut low, mut high) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for (row, &score) in scores.iter().enumerate() {
        let group = usize::from(data.treated()[row]);
        low[group] = low[group].min(score);
        high[group] = high[group].max(score);
    }
    let outside = |row: usize| {
        let other = usize::from(!data.treated()[row]);
        scores[row] < low[other] || scores[row] > high[other]
    };
    let want: Vec<u32> = (0..data.len())
        .filter(|&row| data.treated()[row] && outside(row))
        .map(|row| u32::try_from(row).expect("rows fit u32"))
        .collect();
    assert_eq!(matched.discarded(), want);
    let sizes = matched.sample_sizes();
    assert_eq!(
        sizes.other().discarded(),
        (0..data.len())
            .filter(|&row| !data.treated()[row] && outside(row))
            .count()
    );
    assert_eq!(
        sizes.focal().matched() + sizes.focal().unmatched() + sizes.focal().discarded(),
        sizes.focal().all()
    );
    assert_eq!(matched.passes()[0].discarded, want.len());
    assert!(matched.to_string().contains("outside common support"));
}

#[test]
fn the_further_options_read_back_from_their_serde_form() {
    let options = Options {
        method: Method::Nearest(Nearest {
            variable_ratio: Some(VariableRatio {
                mean: 2.5,
                min: 1,
                max: 4,
            }),
            mahvars: Some(vec!["age".to_string()]),
            assignment: Some(Assignment::Sequential),
            ..Nearest::default()
        }),
        distance: Distance::Propensity(Propensity {
            model: PsModel::ElasticNetCv {
                mixing: 0.5,
                folds: 5,
                rule: PenaltyRule::Min,
            },
            ..Propensity::default()
        }),
        discard: Some(Discard::group(DiscardGroup::Control).reestimated()),
        seed: Some(Seed(11)),
        ..Options::new(Estimand::Att)
    };
    let text = serde_json::to_string(&options).expect("serialises");
    let back: Options = serde_json::from_str(&text).expect("reads back");
    assert_eq!(back, options);
    let genetic: Options = serde_json::from_str(
        r#"{"method": {"kind": "genetic", "population": 0, "loss": {"kind": "qq_mean_max"}},
            "distance": {"kind": "none"}, "estimand": "att"}"#,
    )
    .expect("reads");
    assert_eq!(
        genetic.method,
        Method::Genetic(Genetic {
            population: 0,
            loss: Loss::QqMeanMax,
            ..Genetic::default()
        })
    );
    assert!(genetic.check().is_ok());
    let mahalanobis: Distance = serde_json::from_str(r#"{"kind": "mahalanobis"}"#).expect("reads");
    assert_eq!(mahalanobis, Distance::Mahalanobis(Mahalanobis::default()));
}

#[test]
fn the_penalised_and_balancing_models_are_those_of_run_spec() {
    let data = data(90);
    let (cases, controls) = groups(&data);
    let models = [
        (
            PsModel::ElasticNet {
                mixing: 0.5,
                lambda: 0.02,
                standardise: true,
            },
            None,
        ),
        (
            PsModel::ElasticNetCv {
                mixing: 1.0,
                folds: 5,
                rule: PenaltyRule::OneStandardError,
            },
            Some(Seed(17)),
        ),
        (PsModel::Cbps { over: true }, None),
    ];
    for (model, seed) in models {
        let propensity = Propensity {
            model,
            ..Propensity::default()
        };
        let options = Options {
            distance: Distance::Propensity(propensity),
            seed,
            ..Options::new(Estimand::Att)
        };
        let matched = match_groups(&data, &options).expect("matches");
        let spec = MatchSpec {
            method: MatchMethod::Nearest,
            distance: options.propensity_spec(propensity, None),
            seed: Some(seed.map_or(0, Seed::value)),
            ..MatchSpec::default()
        };
        let SpecOutput::Pairs {
            outcome,
            propensity,
        } = run_spec(&spec, &cases, &controls)
        .expect("runs")
        else {
            panic!("pairs");
        };
        let propensity = propensity.expect("a fitted score");
        assert_eq!(
            matched
                .propensity()
                .expect("a fitted score")
                .distance_scores(),
            propensity.distance_scores(),
            "{model:?}"
        );
        let ids: Vec<String> = data
            .cohort()
            .rows()
            .map(|record| {
                data.cohort()
                    .label(record.id())
                    .expect("a label")
                    .to_string()
            })
            .collect();
        let through_door = matched.to_outcome(0, &ids).expect("labels").expect("ran");
        assert_eq!(
            format!("{:?}", through_door.pairs),
            format!("{:?}", outcome.pairs),
            "{model:?}"
        );
    }
}

/// With a given score the terms are not matched on: the pairs are those of
/// the score alone, and the terms are covariates of the balance table.
#[test]
fn a_given_score_with_terms_matches_on_the_score_and_balances_the_terms() {
    use epistat_core::Table;
    use epistat_linalg::design::Terms;

    let treat = [true, true, true, false, false, false, false, false];
    let score = [0.30, 0.50, 0.70, 0.29, 0.52, 0.69, 0.10, 0.90];
    let age = [30.0, 42.0, 25.0, 60.0, 33.0, 45.0, 22.0, 39.0];
    let income = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let table = Table::builder()
        .col("treat", &treat[..])
        .col("score", &score[..])
        .col("age", &age[..])
        .col("income", &income[..])
        .build()
        .expect("a table");
    let on_score = crate::MatchGroups::new(Estimand::Att)
        .treatment("treat")
        .distance(Distance::Score {
            column: "score".to_string(),
        });
    let with_terms = on_score
        .clone()
        .terms(Terms::new().numeric("age"))
        .fit(&table)
        .expect("a score with terms is accepted");
    let alone = on_score.fit(&table).expect("a match");
    let pairs = |m: &crate::Matched| {
        let table = m.pair_table().expect("pairs");
        table
            .focal()
            .iter()
            .copied()
            .zip(table.control().iter().copied())
            .collect::<Vec<_>>()
    };
    // The largest score is matched first, as MatchIt's default order.
    assert_eq!(pairs(&with_terms), [(2, 5), (1, 4), (0, 3)]);
    assert_eq!(pairs(&with_terms), pairs(&alone));
    let balance = with_terms.balance(&table).expect("a balance table");
    // The default covariates are every column the view reads, the score
    // column with the terms; income is not read.
    let terms: Vec<&str> = balance.rows().iter().map(crate::BalanceRow::term).collect();
    assert_eq!(terms, ["distance", "score", "age"]);
}
