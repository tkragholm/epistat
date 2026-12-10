//! The record in force at a date checked against rolling joins of
//! `data.table` (`tests/data/asof_reference.R`): on or before, before, on or
//! after and after, by day and by calendar year, with a maximum gap, both tie
//! rules, nearest, and on or before else after. The answers are row numbers,
//! so agreement is exact.

use crate::days::*;
use epistat_register::asof::{AsofTies, Granularity, Roll};
use epistat_register::engine::{AsOfRule, Records, as_of_with};
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    policy: String,
    ties: String,
    year: bool,
    gap: Option<i64>,
    row: Vec<Option<u32>>,
}

#[derive(Deserialize)]
struct Reference {
    data_table_version: String,
    keys: usize,
    record_key: Vec<usize>,
    record_day: Vec<i64>,
    query_key: Vec<u32>,
    query_day: Vec<Option<i64>>,
    cases: Vec<Case>,
}

fn policy(name: &str) -> Roll {
    match name {
        "before" => Roll::Before,
        "on_or_before" => Roll::OnOrBefore,
        "after" => Roll::After,
        "on_or_after" => Roll::OnOrAfter,
        "nearest" => Roll::Nearest,
        "on_or_before_else_after" => Roll::OnOrBeforeElseAfter,
        other => panic!("unknown policy {other}"),
    }
}

#[test]
fn records_in_force_agree_with_rolling_joins() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/asof_reference.json"
    ));
    assert_eq!(r.data_table_version, "1.18.6.1");
    let mut offsets = vec![0_usize; r.keys + 1];
    for &k in &r.record_key {
        offsets[k + 1] += 1;
    }
    for k in 0..r.keys {
        offsets[k + 1] += offsets[k];
    }
    let day: Vec<Option<i64>> = r.record_day.iter().copied().map(Some).collect();
    let records = Records {
        key_offsets: &offsets,
        day: uocol(&day),
    };
    let query_day = uocol(&r.query_day);
    let mut fp = Fingerprint::new();
    for case in &r.cases {
        let rule = AsOfRule::new()
            .roll(policy(&case.policy))
            .ties(if case.ties == "first" {
                AsofTies::First
            } else {
                AsofTies::Last
            });
        let gap = case
            .gap
            .map(|gap| u32::try_from(gap).expect("a gap of at least 0"));
        let rule = match (case.year, gap) {
            (false, None) => rule,
            (false, Some(gap)) => rule.max_gap_days(gap),
            (true, None) => rule.granularity(Granularity::Year),
            (true, Some(gap)) => rule.granularity(Granularity::Year).max_gap_years(gap),
        };
        let got = as_of_with(&records, &r.query_key, &query_day, &rule).unwrap();
        let label = format!(
            "{} ties {} year {} gap {:?}",
            case.policy, case.ties, case.year, case.gap
        );
        assert!(case.row.iter().any(Option::is_some), "{label}");
        assert_eq!(got, case.row, "{label}");
        for row in got {
            fp = fp.u64(row.map_or(u64::MAX, u64::from));
        }
    }
    assert_eq!(fp.finish(), 3_829_971_509_367_097_519, "golden hash");
}

/// A million records of 200 000 keys and a million queries. Run with
/// `--ignored`.
#[test]
#[ignore = "a scale check at 10^6 rows"]
fn a_million_records() {
    let keys = 200_000_usize;
    let mut state = 20_261_204_u64;
    let mut next = |m: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % m
    };
    let (mut day, mut offsets) = (vec![], vec![0]);
    for _ in 0..keys {
        let mut d = next(1_000).cast_signed();
        for _ in 0..5 {
            d += next(400).cast_signed();
            day.push(Some(d));
        }
        offsets.push(day.len());
    }
    let query_key: Vec<u32> = (0..1_000_000_u32).map(|i| i % 200_000).collect();
    let query_day: Vec<Option<i64>> = (0..1_000_000)
        .map(|_| Some(next(3_000).cast_signed()))
        .collect();
    let records = Records {
        key_offsets: &offsets,
        day: uocol(&day),
    };
    let rule = AsOfRule::new().roll(Roll::Nearest).max_gap_days(365);
    let got = as_of_with(&records, &query_key, &uocol(&query_day), &rule).unwrap();
    assert_eq!(got.len(), 1_000_000);
    assert!(got.iter().any(Option::is_some));
}
