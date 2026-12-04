//! Wall time of hospital stays from contacts and the as-of lookup, set
//! against `data.table` (`bench/tier3/register.R`), and of calendar-year
//! apportioning with a floor and a cap, which runs alone. The driver and the
//! environment are those of `bench/tier1/common.rs`; `bench/run.sh` is the
//! driver.
//!
//! `N` is the number of persons. Methods: `stays` (about five contacts a
//! person joined with a transfer gap of one day, against a cumulative maximum
//! by person in `data.table`), `asof` (the nearest record within 365 days for
//! one query a person among about five dated records, against a rolling join)
//! and `apportion` (each person's first 365 days after entry split over
//! calendar years).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "a benchmark program: sizes and days are small whole numbers"
)]

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_register::asof::{AsOf, Policy, Records, as_of};
use epistat_register::person_time::{YearOverlapOptions, calendar_year_overlaps_with};
use epistat_register::stays::{Contacts, stays};

const SEED: u64 = 20_261_204;

/// Rows `person,start,end`: up to nine contacts a person in start order,
/// overlapping, touching or apart.
fn generate_contacts(n: usize) {
    let mut rng = Rng(SEED);
    let mut out = Writer::create(&common::data_path("st", n), "person,start,end");
    for person in 0..n {
        let mut day = 10_000 + rng.below(3_000) as i64;
        for _ in 0..rng.below(10) {
            day += rng.below(12) as i64;
            let end = day + rng.below(8) as i64;
            out.row(&[person as f64, day as f64, end as f64]);
        }
    }
}

fn offsets(person: &[usize], n: usize) -> Vec<usize> {
    let mut offsets = vec![0_usize; n + 1];
    for &p in person {
        offsets[p + 1] += 1;
    }
    for p in 0..n {
        offsets[p + 1] += offsets[p];
    }
    offsets
}

fn main() {
    let (method, n) = (common::method(), common::size());
    if method == "gen_st" {
        return generate_contacts(n);
    }
    let t = Table::read(&common::data_path("st", n));
    let person: Vec<usize> = t.ints("person");
    let (start, end): (Vec<i64>, Vec<i64>) = (t.ints("start"), t.ints("end"));
    let key_offsets = offsets(&person, n);
    let mut lines = Lines::default();
    let times = match method.as_str() {
        "stays" => {
            let end: Vec<Option<i64>> = end.iter().copied().map(Some).collect();
            let (times, s) = common::timed(common::reps(), || {
                stays(
                    &Contacts {
                        key_offsets: &key_offsets,
                        start: &start,
                        end: &end,
                    },
                    1,
                )
                .expect("stays")
            });
            lines.push("stays", s.len() as f64);
            lines.push("days", s.length().iter().flatten().map(|&d| d as f64).sum());
            times
        }
        "asof" => {
            // The contact starts are the records; each person asks at day 11 500.
            let day: Vec<Option<i64>> = start.iter().copied().map(Some).collect();
            let query_key: Vec<u32> = (0..n as u32).collect();
            let query_day = vec![Some(11_500_i64); n];
            let rule = AsOf {
                policy: Policy::Nearest,
                max_gap: Some(365),
                ..AsOf::default()
            };
            let (times, rows) = common::timed(common::reps(), || {
                as_of(
                    &Records {
                        key_offsets: &key_offsets,
                        day: &day,
                    },
                    &query_key,
                    &query_day,
                    &rule,
                )
                .expect("as of")
            });
            lines.push("found", rows.iter().flatten().count() as f64);
            lines.push(
                "day_sum",
                rows.iter()
                    .flatten()
                    .map(|&r| start[r as usize] as f64)
                    .sum(),
            );
            times
        }
        "apportion" => {
            let (times, total) = common::timed(common::reps(), || {
                let mut out = Vec::new();
                let mut total = 0_i64;
                for &s in &start {
                    let options = YearOverlapOptions {
                        floor: Some(s),
                        cap: Some(s + 364),
                        ..YearOverlapOptions::default()
                    };
                    out.clear();
                    calendar_year_overlaps_with(s, s + 1_000, &options, &mut out);
                    total += out.iter().map(|y| y.overlap_days).sum::<i64>();
                }
                total
            });
            lines.push("days", total as f64);
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
