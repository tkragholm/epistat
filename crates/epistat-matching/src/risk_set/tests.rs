//! The data-free checks of the risk-set options.

use super::*;

fn refused_option(result: Result<(), Error>) -> &'static str {
    match result {
        Err(Error::Option { option, .. }) => option,
        other => panic!("expected an option error, got {other:?}"),
    }
}

fn options() -> Options {
    Options::new(Seed(1), Ratio::up_to(2).expect("valid ratio"))
}

#[test]
fn a_ratio_of_zero_or_tiers_out_of_order_are_refused() {
    for ratio in [
        Ratio::up_to(0),
        Ratio::exactly(0),
        Ratio::tiers([4, 0]),
        Ratio::tiers([2, 3]),
        Ratio::tiers([3, 3]),
        Ratio::tiers([]),
    ] {
        assert_eq!(refused_option(ratio.map(|_| ())), "ratio");
    }
    let unsorted = Options {
        ratio: Ratio::Tiers(vec![NonZeroU32::MIN, NonZeroU32::MAX]),
        ..options()
    };
    assert_eq!(refused_option(unsorted.check()), "ratio");
}

#[test]
fn tiers_read_at_run_time_are_checked_as_tiers_in_the_code() {
    let read: Vec<u32> = "4,3,2".split(',').map(|n| n.parse().unwrap()).collect();
    assert_eq!(Ratio::tiers(&read), Ratio::tiers([4, 3, 2]));
    assert_eq!(Ratio::tiers(read.clone()), Ratio::tiers(&read[..]));
    for refused in [vec![], vec![3, 0], vec![2, 3], vec![3, 3]] {
        assert_eq!(refused_option(Ratio::tiers(&refused).map(|_| ())), "ratio");
    }
}

#[test]
fn exactly_n_is_one_strict_tier() {
    let exactly = Ratio::exactly(3).expect("valid ratio");
    assert_eq!(exactly.primary_and_fallbacks(), (3, vec![3]));
    let up_to = Ratio::up_to(3).expect("valid ratio");
    assert_eq!(up_to.primary_and_fallbacks(), (3, vec![]));
    let tiers = Ratio::tiers([4, 3, 2]).expect("valid tiers");
    assert_eq!(tiers.primary_and_fallbacks(), (4, vec![3, 2]));
}

#[test]
fn passes_without_names_or_with_nothing_new_are_refused() {
    let refused = [
        vec![],
        vec![Pass::new("", ["sex"])],
        vec![Pass::new("a", ["sex"]), Pass::new("a", ["region"])],
        vec![Pass::new("a", ["sex", "sex"])],
        vec![
            Pass::new("a", ["sex", "region"]),
            Pass::new("b", ["region", "sex"]),
        ],
    ];
    for passes in refused {
        let options = Options {
            passes,
            ..options()
        };
        assert_eq!(refused_option(options.check()), "passes");
    }
}

#[test]
fn misused_constraints_and_options_are_refused_before_any_data() {
    let cases = [
        (
            Options {
                constraints: vec![
                    Constraint::exact("sex").on_missing(crate::CaliperMissing::MatchMissing),
                ],
                ..options()
            },
            "constraints",
        ),
        (
            Options {
                constraints: vec![Constraint::birth_window(30), Constraint::birth_window(10)],
                ..options()
            },
            "constraints",
        ),
        (
            Options {
                age_limit: Some(AgeLimit::civil_years(0)),
                ..options()
            },
            "age_limit",
        ),
        (
            Options {
                common_support: Some(CommonSupport::Both),
                ..options()
            },
            "common_support",
        ),
    ];
    for (options, option) in cases {
        assert_eq!(refused_option(options.check()), option);
    }
    assert!(options().check().is_ok());
}

#[test]
fn the_defaults_have_no_birth_window_and_no_age_limit() {
    let options = options();
    assert_eq!(options.constraints, Vec::<Constraint>::new());
    assert_eq!(options.age_limit, None);
    assert!(options.alive && options.resident);
    assert_eq!(options.control_reuse, ControlReuse::Once);
    assert_eq!(options.pass_seeds, PassSeeds::Replicate);
    assert_eq!(options.passes, vec![Pass::new("all", [])]);
}

#[test]
fn pass_seeds_derive_or_add() {
    assert_eq!(PassSeeds::Legacy.seed(Seed(41), 0), Seed(41));
    assert_eq!(PassSeeds::Legacy.seed(Seed(41), 1), Seed(42));
    assert_eq!(PassSeeds::Legacy.seed(Seed(u64::MAX), 1), Seed(0));
    assert_eq!(
        PassSeeds::Replicate.seed(Seed(41), 1),
        epistat_rng::replicate_seed(Seed(41), 1)
    );
    assert_ne!(PassSeeds::Replicate.seed(Seed(41), 0), Seed(41));
}

#[test]
fn options_read_back_from_their_serde_form_with_the_defaults_filled_in() {
    let text = r#"{"seed": 7, "ratio": {"tiers": [4, 3, 2]}, "age_limit": {"years": 6},
                   "pass_seeds": "legacy"}"#;
    let read: Options = serde_json::from_str(text).expect("deserialises");
    let expected = Options {
        age_limit: Some(AgeLimit::civil_years(6)),
        pass_seeds: PassSeeds::Legacy,
        ..Options::new(Seed(7), Ratio::tiers([4, 3, 2]).expect("valid tiers"))
    };
    assert_eq!(read, expected);
    let round: Options =
        serde_json::from_str(&serde_json::to_string(&read).expect("serialises")).expect("reads");
    assert_eq!(round, read);
    assert!(serde_json::from_str::<Options>(r#"{"seed": 7, "ratio": {"up_to": 0}}"#).is_err());
    let unknown = r#"{"seed": 7, "ratio": {"up_to": 1}, "birth_window": 30}"#;
    assert!(serde_json::from_str::<Options>(unknown).is_err());
}
