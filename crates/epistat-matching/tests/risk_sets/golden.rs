//! Pins the outputs of representative matchings: pairs in order, counts,
//! diagnostics and weights, each reduced to a 64-bit FNV-1a hash of the debug
//! rendering. A change to the engine that moves any pair, weight, drop count or
//! the order of the output changes a hash.

#![expect(
    clippy::unreadable_literal,
    reason = "the hashes are pasted as the test prints them"
)]

use crate::common;

use common::{
    Level, Person, Rec, cohort, door_cohort, door_pairs, records, two_pass, two_pass_options,
};
use epistat_core::Day;
use epistat_core::Estimand;
use epistat_core::Seed;
use epistat_matching::engine::PassOutcome;
use epistat_matching::engine::UnitRole;
use epistat_matching::engine::{
    AgeLimitYears, BaseRecord, BirthDateWindowDays, MatchJob, MatchRatio, MatchedPair,
};
use epistat_matching::engine::{DeterministicSelection, NearestBirthDateSelection};
use epistat_matching::engine::{
    MatchWeightMethod, match_weights_from_pairs, pair_weights_from_pairs,
};
use epistat_matching::risk_set::{self, AgeLimit, Pass, PassSeeds, Ratio};
use epistat_matching::{Constraint, MatchRole as Role, Matched};
use std::collections::HashMap;

fn fnv(text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

fn outcome_hash(outcome: &PassOutcome, labels: &[String]) -> u64 {
    fnv(&common::golden_debug(outcome, labels))
}

fn weights_hash(outcome: &PassOutcome, labels: &[String]) -> u64 {
    pairs_hash(outcome.pairs(), labels)
}

/// The hash of the unit and pair weights of `pairs`, which reads the pairs in
/// order.
fn pairs_hash(pairs: &[MatchedPair], labels: &[String]) -> u64 {
    let unit =
        match_weights_from_pairs(pairs, MatchWeightMethod::CaseUnitControlFractional).to_table();
    let pair =
        pair_weights_from_pairs(pairs, MatchWeightMethod::CaseUnitControlFractional).to_table();
    fnv(&common::golden_weights_debug(
        &format!("{unit:?}"),
        &format!("{pair:?}"),
        labels,
    ))
}

fn check(
    name: &str,
    outcome: &PassOutcome,
    labels: &[String],
    expected: (u64, u64),
    nonempty: bool,
) {
    let got = (outcome_hash(outcome, labels), weights_hash(outcome, labels));
    if nonempty {
        assert!(
            !outcome.pairs().is_empty(),
            "{name}: no pairs, test is vacuous"
        );
    }
    println!(
        "GOLDEN {name} pairs={} matched={} unmatched={} => ({:#018x}, {:#018x})",
        outcome.pairs().len(),
        outcome.matched_cases(),
        outcome.unmatched_cases(),
        got.0,
        got.1
    );
    epistat_testkit::hash_out(&format!("{name}/outcome"), got.0);
    epistat_testkit::hash_out(&format!("{name}/weights"), got.1);
    if std::env::var_os("GOLDEN_RECORD").is_none() {
        assert_eq!(got, expected, "{name}");
    }
}

#[test]
fn two_pass_municipality_then_region() {
    let people = cohort(6_000, 90, 12, 11);
    let labels = common::labels(&people);
    let (p1, p2) = two_pass(&people, 7, false);
    assert!(p2.matched_cases() > 0, "region pass must do work");
    check("tp_pass1", &p1, &labels, E_TP_PASS1, true);
    check("tp_pass2", &p2, &labels, E_TP_PASS2, true);
}

#[test]
fn two_pass_with_numeric_caliper() {
    let people = cohort(6_000, 90, 12, 12);
    let labels = common::labels(&people);
    let (p1, p2) = two_pass(&people, 21, true);
    check("tpc_pass1", &p1, &labels, E_TPC_PASS1, true);
    check("tpc_pass2", &p2, &labels, E_TPC_PASS2, true);
}

#[test]
fn sparse_strata_many_municipalities() {
    // Few people per stratum: many cases find no comparator.
    let people = cohort(3_000, 120, 90, 13);
    let labels = common::labels(&people);
    let (p1, p2) = two_pass(&people, 3, false);
    assert!(p1.unmatched_cases() > 0);
    check("sparse_pass1", &p1, &labels, E_SPARSE_PASS1, true);
    check("sparse_pass2", &p2, &labels, E_SPARSE_PASS2, true);
}

/// The door's passes against the hashes recorded for the transition jobs:
/// the same pairs in the same order (the weight hashes) and the same counts
/// and diagnostics (the outcome hashes). The door's unit weights, summed
/// over every pass's sets, are the engine's tables of all the pairs, and
/// its effective sample sizes those a caller summed from them; for one
/// pass the door's own weight tables give the recorded weight hash.
fn check_door(name: &str, matched: &Matched, people: &[Person], expected: &[(u64, u64)]) {
    let ids: Vec<&str> = people.iter().map(|p| p.id.as_str()).collect();
    let labels = common::labels(people);
    let mut all = Vec::new();
    for (pass, expected) in expected.iter().enumerate() {
        let number = u16::try_from(pass).expect("two passes");
        let pairs = door_pairs(matched, people, number);
        assert!(!pairs.is_empty(), "{name}: no pairs in pass {pass}");
        assert_eq!(
            pairs_hash(&pairs, &labels),
            expected.1,
            "{name}, pass {pass}"
        );
        let outcome = matched
            .to_outcome(pass, &ids)
            .expect("a label per row")
            .expect("the pass ran");
        assert_eq!(outcome.pairs(), pairs, "{name}, pass {pass}");
        assert_eq!(
            outcome_hash(&outcome, &labels),
            expected.0,
            "{name}, outcome of pass {pass}"
        );
        all.extend(pairs);
    }
    let method = MatchWeightMethod::CaseUnitControlFractional;
    let unit = match_weights_from_pairs(&all, method).to_table();
    let pair = pair_weights_from_pairs(&all, method).to_table();
    let door_unit = matched.to_unit_weight_table(&ids).expect("a label per row");
    let door_pair = matched.to_pair_weight_table(&ids).expect("a label per row");
    assert_eq!(door_unit, unit, "{name}");
    assert_eq!(door_pair, pair, "{name}");
    if let [(_, weights)] = expected {
        let debug = common::golden_weights_debug(
            &format!("{door_unit:?}"),
            &format!("{door_pair:?}"),
            &labels,
        );
        assert_eq!(fnv(&debug), *weights, "{name}, the door's weight tables");
    }
    let ess = |role: Option<UnitRole>| {
        epistat_stats::weighted::effective_sample_size(
            &unit
                .rows()
                .iter()
                .filter(|row| role.is_none_or(|role| row.role() == role))
                .map(epistat_matching::engine::UnitWeightRow::match_weight)
                .collect::<Vec<_>>(),
        )
        .expect("weights from the matcher")
        .map(f64::to_bits)
    };
    let bits = |ess: Option<f64>| ess.map(f64::to_bits);
    assert_eq!(
        bits(matched.effective_sample_size(Role::Case)),
        ess(Some(UnitRole::Case)),
        "{name}"
    );
    assert_eq!(
        bits(matched.effective_sample_size(Role::Control)),
        ess(Some(UnitRole::Control)),
        "{name}"
    );
    assert_eq!(
        bits(matched.total_effective_sample_size()),
        ess(None),
        "{name}"
    );
    let total: f64 = unit
        .rows()
        .iter()
        .map(epistat_matching::engine::UnitWeightRow::match_weight)
        .sum();
    let door_total: f64 = matched.unit_table().weight().iter().sum();
    assert_eq!(door_total.to_bits(), total.to_bits(), "{name}");
}

/// The risk-set door with legacy pass seeds draws the matched sets of the
/// two-pass jobs above, pair for pair.
#[test]
fn the_door_with_legacy_seeds_draws_the_recorded_two_pass_sets() {
    for (name, people, seed, caliper, expected) in [
        (
            "tp",
            cohort(6_000, 90, 12, 11),
            7,
            false,
            [E_TP_PASS1, E_TP_PASS2],
        ),
        (
            "tpc",
            cohort(6_000, 90, 12, 12),
            21,
            true,
            [E_TPC_PASS1, E_TPC_PASS2],
        ),
        (
            "sparse",
            cohort(3_000, 120, 90, 13),
            3,
            false,
            [E_SPARSE_PASS1, E_SPARSE_PASS2],
        ),
    ] {
        let options = two_pass_options(seed, caliper, PassSeeds::Legacy);
        let matched = risk_set::match_cases(&door_cohort(&people, true, false), &options)
            .expect("a valid match");
        check_door(name, &matched, &people, &expected);
    }
}

/// The door with legacy pass seeds also draws the recorded single-pass sets:
/// one pass without exact keys under the default policy, and keys that some
/// rows lack, with a null as a level of its own.
#[test]
fn the_door_with_legacy_seeds_draws_the_recorded_single_pass_sets() {
    let people = cohort(2_000, 100, 10, 16);
    let options = risk_set::Options {
        constraints: vec![Constraint::birth_window(60)],
        resident: false,
        age_limit: Some(AgeLimit::civil_years(6)),
        pass_seeds: PassSeeds::Legacy,
        ..risk_set::Options::new(Seed(99), Ratio::up_to(3).expect("valid ratio"))
    };
    let matched = risk_set::match_cases(&door_cohort(&people, false, false), &options)
        .expect("a valid match");
    check_door("no_strata", &matched, &people, &[E_NO_STRATA]);

    let people = cohort(4_000, 100, 10, 17);
    let options = risk_set::Options {
        passes: vec![Pass::new("all", ["sex", "municipality"]).missing_as_level()],
        constraints: vec![Constraint::birth_window(45)],
        alive: false,
        resident: false,
        age_limit: Some(AgeLimit::civil_years(6)),
        pass_seeds: PassSeeds::Legacy,
        ..risk_set::Options::new(Seed(5), Ratio::up_to(2).expect("valid ratio"))
    };
    let matched =
        risk_set::match_cases(&door_cohort(&people, false, true), &options).expect("a valid match");
    check_door("missing_key", &matched, &people, &[E_MISSING_KEY]);
}

fn transition(
    people: &[Person],
    level: Level,
    keys: &[&str],
    with_family: bool,
    unique: Option<&str>,
    nearest: bool,
) -> PassOutcome {
    let cohort_records = records(people, level, with_family, false);
    let job = MatchJob::new_transition(&cohort_records, Seed(99))
        .with_ratio(MatchRatio::new(3).unwrap())
        .with_birth_window(BirthDateWindowDays::new(60).unwrap())
        .with_age_limit(AgeLimitYears::new(6).unwrap())
        .with_exact_matches(keys.iter().copied())
        .with_unique_by_key(unique.map(str::to_string))
        .with_alive_check();
    if nearest {
        job.with_strategy(NearestBirthDateSelection)
            .run()
            .expect("a valid job")
    } else {
        job.run().expect("a valid job")
    }
}

#[test]
fn default_policy_nearest_selection() {
    let people = cohort(4_000, 100, 10, 14);
    let labels = common::labels(&people);
    let out = transition(
        &people,
        Level::Municipality,
        &["sex", "municipality"],
        false,
        None,
        true,
    );
    check("nearest", &out, &labels, E_NEAREST, true);
}

#[test]
fn unique_by_strata_key() {
    let people = cohort(4_000, 100, 10, 15);
    let labels = common::labels(&people);
    let out = transition(
        &people,
        Level::Municipality,
        &["sex", "municipality"],
        true,
        Some("family"),
        false,
    );
    check("unique_family", &out, &labels, E_UNIQUE_FAMILY, true);
}

#[test]
fn no_strata_at_all() {
    let people = cohort(2_000, 100, 10, 16);
    let labels = common::labels(&people);
    let out = transition(&people, Level::Region, &[], false, None, false);
    check("no_strata", &out, &labels, E_NO_STRATA, true);
}

#[test]
fn required_key_missing_on_some_records() {
    // Half the records carry no "municipality" at all, and "absent" must not
    // equal "absent" differently than before.
    let people = cohort(4_000, 100, 10, 17);
    let labels = common::labels(&people);
    let mut recs: Vec<Rec> = records(&people, Level::Municipality, false, false);
    for (i, r) in recs.iter_mut().enumerate() {
        if i % 3 == 0 {
            r.record.strata.remove("municipality");
        }
        if i % 7 == 0 {
            r.record.strata.remove("sex");
        }
    }
    let out = MatchJob::new_transition(&recs, Seed(5))
        .with_ratio(MatchRatio::new(2).unwrap())
        .with_birth_window(BirthDateWindowDays::new(45).unwrap())
        .with_age_limit(AgeLimitYears::new(6).unwrap())
        .with_exact_matches(["sex", "municipality"])
        .run()
        .expect("a valid job");
    check("missing_key", &out, &labels, E_MISSING_KEY, true);
}

fn standard_inputs(seed: u64) -> (Vec<BaseRecord>, Vec<BaseRecord>, Vec<String>) {
    let people = cohort(5_000, 200, 8, seed);
    let mut anchors = Vec::new();
    let mut candidates = Vec::new();
    for p in &people {
        let mut r = BaseRecord::new(p.code, p.birth);
        r.strata.insert("sex".to_string(), p.sex.to_string());
        r.strata
            .insert("municipality".to_string(), p.municipality.clone());
        r.strata.insert("family".to_string(), p.family.clone());
        if p.exposed {
            anchors.push(r);
        } else {
            candidates.push(r);
        }
    }
    // Candidate ids that also appear as anchor ids exercise the self-match rule.
    for a in anchors.iter().take(20) {
        let mut twin = a.clone();
        twin.birth_date = twin.birth_date.checked_add_days(1).expect("a day in range");
        candidates.push(twin);
    }
    (anchors, candidates, common::labels(&people))
}

#[test]
fn standard_without_replacement_with_fallback() {
    let (anchors, candidates, labels) = standard_inputs(18);
    let out = MatchJob::new_standard(&anchors, &candidates, Seed(4))
        .with_ratio(MatchRatio::new(5).unwrap())
        .with_ratio_fallback(vec![
            MatchRatio::new(3).unwrap(),
            MatchRatio::new(1).unwrap(),
        ])
        .with_birth_window(BirthDateWindowDays::new(20).unwrap())
        .with_exact_matches(["sex", "municipality"])
        .run()
        .expect("a valid job");
    check("std_norepl", &out, &labels, E_STD_NOREPL, true);
}

#[test]
fn standard_with_replacement() {
    let (anchors, candidates, labels) = standard_inputs(19);
    let out = MatchJob::new_standard(&anchors, &candidates, Seed(8))
        .with_ratio(MatchRatio::new(2).unwrap())
        .with_birth_window(BirthDateWindowDays::new(30).unwrap())
        .with_exact_matches(["sex", "municipality"])
        .with_replacement(true)
        .run()
        .expect("a valid job");
    check("std_repl", &out, &labels, E_STD_REPL, true);
}

#[test]
fn standard_unique_by_key() {
    let (anchors, candidates, labels) = standard_inputs(20);
    let out = MatchJob::new_standard(&anchors, &candidates, Seed(6))
        .with_ratio(MatchRatio::new(3).unwrap())
        .with_birth_window(BirthDateWindowDays::new(40).unwrap())
        .with_exact_matches(["sex"])
        .with_unique_by_key(Some("family".to_string()))
        .run()
        .expect("a valid job");
    check("std_unique", &out, &labels, E_STD_UNIQUE, true);
}

#[test]
fn standard_no_strata_deterministic() {
    let (anchors, candidates, labels) = standard_inputs(21);
    let out = MatchJob::new_standard(&anchors, &candidates, Seed(6))
        .with_ratio(MatchRatio::new(2).unwrap())
        .with_birth_window(BirthDateWindowDays::new(10).unwrap())
        .with_strategy(DeterministicSelection)
        .run()
        .expect("a valid job");
    check("std_nostrata", &out, &labels, E_STD_NOSTRATA, true);
}

#[test]
fn hash_is_sensitive_to_order() {
    // The golden hashes see pair order: swapping two pairs changes them.
    let people = cohort(1_000, 100, 4, 22);
    let labels = common::labels(&people);
    let (p1, _) = two_pass(&people, 1, false);
    // Two outcomes that differ only in the order of their first two pairs.
    let pairs = p1.pairs().to_vec();
    let mut swapped = pairs.clone();
    swapped.swap(0, 1);
    let before = PassOutcome::from_pairs(pairs, Estimand::Att);
    let after = PassOutcome::from_pairs(swapped, Estimand::Att);
    assert_ne!(
        outcome_hash(&before, &labels),
        outcome_hash(&after, &labels)
    );
    let _: HashMap<u8, Day> = HashMap::new();
}

const E_TP_PASS1: (u64, u64) = (0x15e2a97a8d69ee7e, 0xdd3cae180802aa97);
const E_TP_PASS2: (u64, u64) = (0x16f669ea1886b27a, 0x5b75e8704106f046);
const E_TPC_PASS1: (u64, u64) = (0xc91b4e69c91901f0, 0x5f8f31fa3dec24a2);
const E_TPC_PASS2: (u64, u64) = (0xfb58ee843d306870, 0xe45d7368193b77b4);
const E_SPARSE_PASS1: (u64, u64) = (0xc42b726953ea7ac5, 0x575f103ff72776a8);
const E_SPARSE_PASS2: (u64, u64) = (0x0e96bab138f1a3af, 0x823bcd921dd1d19f);
const E_NEAREST: (u64, u64) = (0x2c4ad6fd67c312f7, 0x585c1833c1e022cf);
const E_UNIQUE_FAMILY: (u64, u64) = (0x2bbae3fb40e82c17, 0x790c1ec42bf6ecb7);
const E_NO_STRATA: (u64, u64) = (0x221a44141ea81811, 0x1107c990cf13157d);
const E_MISSING_KEY: (u64, u64) = (0x36455d19a2015f43, 0x03f832b6063ce40b);
const E_STD_NOREPL: (u64, u64) = (0x1520dffbb17aef3e, 0x08198f3ecb4ed043);
const E_STD_REPL: (u64, u64) = (0xc088ea6cbef91878, 0x74d78bbc0371530c);
const E_STD_UNIQUE: (u64, u64) = (0x0182c20be256ce19, 0x4a4e53faf807cda6);
const E_STD_NOSTRATA: (u64, u64) = (0xd72f85f8c74df990, 0x1a8b1221f7c395a3);

#[test]
fn the_golden_rendering_writes_the_average_as_the_plain_number() {
    let pair = MatchedPair::new(0, 1);
    let labels = ["a", "c"].map(String::from);
    // One pair gives an average of 1, no pair no average.
    let matched = PassOutcome::from_pairs(vec![pair], Estimand::Att);
    let unmatched = PassOutcome::from_pairs(Vec::new(), Estimand::Att);
    assert!(
        common::golden_debug(&matched, &labels).contains("avg_controls_per_case: 1.0, diagnostics")
    );
    assert!(
        common::golden_debug(&unmatched, &labels)
            .contains("avg_controls_per_case: 0.0, diagnostics")
    );
}
