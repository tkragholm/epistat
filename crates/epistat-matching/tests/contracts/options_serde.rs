//! The serde form of the door's options, which the R and Python bindings
//! read: every option round-trips through JSON, a key the options do not
//! have is refused at every level, and the hidden `_extensible` field is
//! neither written nor read.

use std::time::Duration;
use epistat_core::{Estimand, Seed};
use epistat_matching::risk_set::{self, AgeLimit, ControlReuse, Pass, PassSeeds, Ratio};
use epistat_matching::treatment::{
    self, Assignment, Bins, Cardinality, Cem, Covariance, Covariates, Discard, DiscardGroup,
    Distance, Full, Genetic, K2k, Link, Loss, Mahalanobis, Method, Nearest, Optimal, Order,
    PValues, PairDistances, PenaltyRule, Propensity, PsModel, Quick, RandomEligible, Reference,
    Scale, SolverLimits, Subclass, Tolerance, VariableRatio,
};
use epistat_matching::{BalanceOptions, BinaryDifference, Caliper, CaliperMissing, Constraint, Thresholds};
use epistat_matching::engine::{CommonSupport, FineBalance, NumericBalanceTransform};
use serde::Serialize;
use serde::de::DeserializeOwned;

#[track_caller]
fn round_trip<T>(value: &T)
where
    T: Serialize + DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let text = serde_json::to_string(value).expect("serialises");
    assert!(!text.contains("_extensible"), "{text}");
    let back: T = serde_json::from_str(&text).expect("reads back");
    assert_eq!(&back, value, "{text}");
}

#[track_caller]
fn refuses<T: DeserializeOwned + std::fmt::Debug>(text: &str) {
    let read = serde_json::from_str::<T>(text);
    assert!(read.is_err(), "{text} was read as {read:?}");
}

fn every_method() -> Vec<Method> {
    vec![
        Method::Nearest(
            Nearest::new()
                .ratio(3)
                .replace(true)
                .caliper(Caliper::Sd(0.2))
                .m_order(Order::Random)
                .variable_ratio(VariableRatio {
                    mean: 2.0,
                    min: 1,
                    max: 4,
                })
                .mahvars(["age", "educ"])
                .assignment(Assignment::Rounds),
        ),
        Method::Optimal(Optimal {
            ratio: 2,
            fine_balance: Some(FineBalance::default()),
            ..Optimal::default()
        }),
        Method::Full(Full {
            min_controls: 0.5,
            max_controls: Some(4.0),
            omit_fraction: Some(0.1),
            mean_controls: None,
            caliper: Some(Caliper::Units(0.05)),
            ..Full::default()
        }),
        Method::Quick(Quick {
            size: Some(4),
            ..Quick::default()
        }),
        Method::Genetic(Genetic {
            population: 50,
            loss: Loss::PValues(PValues {
                smallest_only: true,
                ks: false,
                paired: true,
                nboots: 100,
            }),
            ..Genetic::default()
        }),
        Method::Genetic(Genetic {
            loss: Loss::QqMedianMax,
            ..Genetic::default()
        }),
        Method::Subclass(Subclass {
            n: 8,
            min_n: 2,
            reference: Some(Reference::Pooled),
            ..Subclass::default()
        }),
        Method::Exact,
        Method::Cem(Cem {
            cutpoints: vec![
                ("age".into(), Bins::Count(4)),
                ("educ".into(), Bins::Cutpoints(vec![8.5, 12.5])),
                ("re74".into(), Bins::Quantiles(5)),
                ("re75".into(), Bins::FreedmanDiaconis),
            ],
            grouping: vec![(
                "race".into(),
                vec![vec!["black".into()], vec!["hispan".into(), "white".into()]],
            )],
            k2k: Some(K2k {
                distance: Distance::Euclidean { scaled: true },
                m_order: Some(Order::Data),
                ..K2k::default()
            }),
            ..Cem::default()
        }),
        Method::Cardinality(Cardinality {
            ratio: None,
            tols: vec![Tolerance::Sd(0.1), Tolerance::Units(2.0)],
            mahvars: None,
            limits: SolverLimits {
                time_limit: Some(Duration::from_secs(30)),
                node_limit: Some(10_000),
            },
            ..Cardinality::default()
        }),
        Method::RandomEligible(RandomEligible {
            ratio: 4,
            replace: true,
            ..RandomEligible::default()
        }),
    ]
}

fn every_distance() -> Vec<Distance> {
    vec![
        Distance::Propensity(Propensity::default()),
        Distance::Propensity(Propensity {
            model: PsModel::ElasticNet {
                mixing: 0.5,
                lambda: 0.01,
                standardise: false,
            },
            link: Link::Probit,
            scale: Scale::Linear,
        }),
        Distance::Propensity(Propensity {
            model: PsModel::ElasticNetCv {
                mixing: 1.0,
                folds: 5,
                rule: PenaltyRule::Min,
            },
            link: Link::Cloglog,
            scale: Scale::Probability,
        }),
        Distance::Propensity(Propensity {
            model: PsModel::Cbps { over: false },
            ..Propensity::default()
        }),
        Distance::Mahalanobis(Mahalanobis {
            covariance: Covariance::GroupMean,
        }),
        Distance::RobustMahalanobis,
        Distance::Euclidean { scaled: false },
        Distance::Score {
            column: "ps".into(),
        },
        Distance::Matrix(PairDistances {
            rows: vec![vec![Some(1.0), None], vec![Some(0.5), Some(2.0)]],
        }),
        Distance::None,
    ]
}

#[test]
fn every_treatment_option_round_trips() {
    for method in every_method() {
        round_trip(&treatment::Options {
            method,
            seed: Some(Seed(42)),
            ..treatment::Options::new(Estimand::Att)
        });
    }
    for distance in every_distance() {
        round_trip(&treatment::Options {
            distance,
            ..treatment::Options::new(Estimand::Att)
        });
    }
    round_trip(&treatment::Options {
        covariates: Covariates::Named(vec!["age".into(), "race".into()]),
        estimand: Estimand::Atc,
        constraints: vec![
            Constraint::exact("race"),
            Constraint::exact("region").missing_as_level(),
            Constraint::within("age", 5.0).on_missing(CaliperMissing::Refuse),
            Constraint::within_days("diagnosis", 30),
            Constraint::birth_window(30),
        ],
        discard: Some(Discard::group(DiscardGroup::Both).reestimated()),
        ..treatment::Options::new(Estimand::Att)
    });
    round_trip(&treatment::Options::new(Estimand::Att));
}

#[test]
fn the_defaults_are_read_from_an_object_with_only_the_estimand() {
    // The estimand has no default; everything else does.
    let read: treatment::Options = serde_json::from_str(r#"{"estimand": "att"}"#).expect("reads");
    assert_eq!(read, treatment::Options::new(Estimand::Att));
    let nearest: treatment::Options =
        serde_json::from_str(r#"{"estimand": "att", "method": {"kind": "nearest"}}"#)
            .expect("reads");
    assert_eq!(nearest, treatment::Options::new(Estimand::Att));
    let without = serde_json::from_str::<treatment::Options>("{}").expect_err("no estimand");
    assert!(without.to_string().contains("estimand"), "{without}");
    let balance: BalanceOptions = serde_json::from_str("{}").expect("reads");
    assert_eq!(balance, BalanceOptions::default());
}

#[test]
fn every_risk_set_option_round_trips() {
    let options = risk_set::Options {
        passes: vec![
            Pass::new("municipality", ["sex", "municipality"]),
            Pass::new("region", ["sex", "region"]).missing_as_level(),
        ],
        constraints: vec![
            Constraint::birth_window(30),
            Constraint::within("mother_birth_year", 1.0).on_missing(CaliperMissing::Refuse),
        ],
        alive: false,
        resident: false,
        age_limit: Some(AgeLimit::civil_years(6)),
        control_reuse: ControlReuse::Replace,
        common_support: Some(CommonSupport::Both),
        score: Some("ps".into()),
        pass_seeds: PassSeeds::Legacy,
        ..risk_set::Options::new(Seed(20_261_128), Ratio::tiers([4, 3, 2]).expect("tiers"))
    };
    round_trip(&options);
    round_trip(&risk_set::Options::new(
        Seed(1),
        Ratio::up_to(4).expect("a ratio"),
    ));
    round_trip(&risk_set::Options::new(
        Seed(1),
        Ratio::exactly(2).expect("a ratio"),
    ));
}

/// A seed is written as the bare integer, so options written while the seeds
/// were integers read as they did.
#[test]
fn a_seed_is_read_and_written_as_the_bare_integer() {
    let risk_set: risk_set::Options =
        serde_json::from_str(r#"{"seed": 20261128, "ratio": {"up_to": 4}}"#).expect("reads");
    assert_eq!(
        risk_set,
        risk_set::Options::new(Seed(20_261_128), Ratio::up_to(4).expect("a ratio"))
    );
    let text = serde_json::to_value(&risk_set).expect("writes");
    assert_eq!(text["seed"], serde_json::json!(20_261_128));

    let treatment: treatment::Options =
        serde_json::from_str(r#"{"estimand": "att", "method": {"kind": "random_eligible"}, "seed": 42}"#)
            .expect("reads");
    assert_eq!(treatment.seed, Some(Seed(42)));
    let text = serde_json::to_value(&treatment).expect("writes");
    assert_eq!(text["seed"], serde_json::json!(42));
    refuses::<risk_set::Options>(r#"{"seed": "42", "ratio": {"up_to": 4}}"#);
}

#[test]
fn every_balance_option_round_trips() {
    round_trip(&BalanceOptions {
        covariates: Covariates::Named(vec!["age".into()]),
        terms: NumericBalanceTransform::SquaresAndPairwiseInteractions,
        distance: false,
        pair_distance: Some(true),
        improvement: true,
        binary: BinaryDifference::Raw,
        thresholds: Thresholds {
            mean_diff: Some(0.1),
            variance_ratio: Some(2.0),
            ks: Some(0.05),
            ..Thresholds::default()
        },
        ..BalanceOptions::default()
    });
}

#[test]
fn a_key_the_options_do_not_have_is_refused_at_every_level() {
    type T = treatment::Options;
    type R = risk_set::Options;
    refuses::<T>(r#"{"ratio": 2}"#);
    refuses::<T>(r#"{"_extensible": null}"#);
    refuses::<T>(r#"{"method": {"kind": "nearest", "min_controls": 1}}"#);
    refuses::<T>(
        r#"{"method": {"kind": "nearest", "variable_ratio": {"mean": 2, "min": 1, "max": 3, "x": 1}}}"#,
    );
    refuses::<T>(r#"{"method": {"kind": "optimal", "replace": true}}"#);
    refuses::<T>(r#"{"method": {"kind": "optimal", "fine_balance": {"x": 1}}}"#);
    refuses::<T>(r#"{"method": {"kind": "full", "ratio": 2}}"#);
    refuses::<T>(r#"{"method": {"kind": "quick", "ratio": 2}}"#);
    refuses::<T>(r#"{"method": {"kind": "genetic", "tols": []}}"#);
    refuses::<T>(r#"{"method": {"kind": "genetic", "loss": {"kind": "p_values", "x": 1}}}"#);
    refuses::<T>(r#"{"method": {"kind": "genetic", "loss": {"kind": "qq_mean_max", "x": 1}}}"#);
    refuses::<T>(r#"{"method": {"kind": "subclass", "ratio": 2}}"#);
    refuses::<T>(r#"{"method": {"kind": "exact", "ratio": 2}}"#);
    refuses::<T>(r#"{"method": {"kind": "cem", "ratio": 2}}"#);
    refuses::<T>(r#"{"method": {"kind": "cem", "k2k": {"ratio": 2}}}"#);
    refuses::<T>(r#"{"method": {"kind": "cardinality", "replace": true}}"#);
    refuses::<T>(r#"{"method": {"kind": "cardinality", "solver": {"gap": 0.1}}}"#);
    refuses::<T>(r#"{"method": {"kind": "random_eligible", "caliper": {"sd": 0.2}}}"#);
    refuses::<T>(r#"{"method": {"kind": "nearest_neighbour"}}"#);
    refuses::<T>(r#"{"distance": {"kind": "propensity", "x": 1}}"#);
    refuses::<T>(r#"{"distance": {"kind": "propensity", "model": {"kind": "glm", "x": 1}}}"#);
    refuses::<T>(r#"{"distance": {"kind": "propensity", "model": {"kind": "cbps", "x": 1}}}"#);
    refuses::<T>(r#"{"distance": {"kind": "mahalanobis", "x": 1}}"#);
    refuses::<T>(r#"{"distance": {"kind": "robust_mahalanobis", "x": 1}}"#);
    refuses::<T>(r#"{"distance": {"kind": "euclidean", "scaled": true, "x": 1}}"#);
    refuses::<T>(r#"{"distance": {"kind": "score", "column": "ps", "x": 1}}"#);
    refuses::<T>(r#"{"distance": {"kind": "matrix", "rows": [], "x": 1}}"#);
    refuses::<T>(r#"{"distance": {"kind": "none", "x": 1}}"#);
    refuses::<T>(r#"{"discard": {"group": "both", "x": 1}}"#);
    refuses::<T>(r#"{"constraints": [{"rule": {"exact": {"column": "a", "x": 1}}}]}"#);
    refuses::<T>(r#"{"constraints": [{"rule": {"exact": {"column": "a"}}, "x": 1}]}"#);

    let base = r#""seed": 1, "ratio": {"up_to": 1}"#;
    refuses::<R>(&format!(r#"{{{base}, "birth_window": 30}}"#));
    refuses::<R>(&format!(r#"{{{base}, "_extensible": null}}"#));
    refuses::<R>(&format!(
        r#"{{{base}, "passes": [{{"name": "a", "x": 1}}]}}"#
    ));
    refuses::<R>(&format!(
        r#"{{{base}, "age_limit": {{"years": 6, "x": 1}}}}"#
    ));
    refuses::<R>(r#"{"ratio": {"up_to": 1}}"#);
    refuses::<R>(r#"{"seed": 1}"#);

    refuses::<BalanceOptions>(r#"{"x": 1}"#);
    refuses::<BalanceOptions>(r#"{"thresholds": {"x": 1}}"#);
}
