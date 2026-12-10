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
//! calendar years). Three more run alone on the same contacts:
//! `merge_spans` (the contacts merged into spans with a grace of one day),
//! and `at_index` and `in_force` (one person's contact starts read as
//! snapshots out of date order, about one in twenty undated, at day 11 500
//! and in its calendar year).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    reason = "a benchmark program: sizes and days are small whole numbers"
)]

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng, Table, Writer};
use epistat_core::{DateCol, Day};
use epistat_register::asof::Roll;
use epistat_register::engine::{AsOfRule, Records, as_of_with, merge_sorted_spans};
use epistat_register::person_time::{
    YearOverlapOptions, calendar_year_overlaps_with, year_from_days,
};
use epistat_register::snapshots::{at_index, in_force};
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

/// Each person's contact starts as snapshots, rotated within the person so
/// that they are out of date order, with about one in twenty undated.
fn snapshot_days(key_offsets: &[usize], start: &[i64], end: &[i64]) -> Vec<Option<i64>> {
    let mut days = Vec::with_capacity(start.len());
    for w in key_offsets.windows(2) {
        let k = w[1] - w[0];
        for i in 0..k {
            let row = w[0] + (i + k / 2) % k;
            let undated = (start[row] + end[row]) % 20 == 0;
            days.push((!undated).then_some(start[row]));
        }
    }
    days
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
            let query_day = DateCol::unix(vec![11_500_i64; n]).expect("days");
            let day = DateCol::of_optional_days(
                &day.iter()
                    .map(|d| d.and_then(Day::from_unix_days))
                    .collect::<Vec<_>>(),
            );
            let rule = AsOfRule::new().roll(Roll::Nearest).max_gap_days(365);
            let (times, rows) = common::timed(common::reps(), || {
                as_of_with(
                    &Records {
                        key_offsets: &key_offsets,
                        day: day.clone(),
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
                let day = |d: i64| Day::from_unix_days(d).expect("a day");
                for &s in &start {
                    let options = YearOverlapOptions::new().floor(day(s)).cap(day(s + 364));
                    out.clear();
                    calendar_year_overlaps_with(day(s), day(s + 1_000), &options, &mut out);
                    total += out.iter().map(|y| y.overlap_days).sum::<i64>();
                }
                total
            });
            lines.push("days", total as f64);
            times
        }
        "merge_spans" => {
            let new_key: Vec<bool> = (0..person.len())
                .map(|row| row == 0 || person[row] != person[row - 1])
                .collect();
            let (times, m) = common::timed(common::reps(), || {
                merge_sorted_spans(&new_key, &start, &end, 1).expect("spans")
            });
            let days = |values: &[i64]| DateCol::unix(values.to_vec()).expect("days");
            let (first, last) = m.bounds(&days(&start), &days(&end)).expect("bounds");
            lines.push("spans", m.first_row.len() as f64);
            lines.push(
                "days",
                first
                    .iter()
                    .zip(&last)
                    .map(|(s, e)| e.days_since(*s) as f64)
                    .sum(),
            );
            times
        }
        "at_index" | "in_force" => {
            let days: Vec<Option<Day>> = snapshot_days(&key_offsets, &start, &end)
                .into_iter()
                .map(|d| d.map(|d| Day::from_unix_days(d).expect("a day")))
                .collect();
            let index = 11_500_i64;
            let year = year_from_days(index);
            let index = Day::from_unix_days(index).expect("a day");
            let (times, (found, row_sum)) = common::timed(common::reps(), || {
                let (mut found, mut row_sum) = (0_usize, 0_usize);
                for w in key_offsets.windows(2) {
                    let person = &days[w[0]..w[1]];
                    let chosen = if method == "at_index" {
                        at_index(person, Some(index))
                    } else {
                        in_force(person, year)
                    };
                    if let Some(row) = chosen {
                        found += 1;
                        row_sum += row;
                    }
                }
                (found, row_sum)
            });
            lines.push("found", found as f64);
            lines.push("row_sum", row_sum as f64);
            times
        }
        other => panic!("unknown method {other}"),
    };
    common::finish(&method, n, &times, &lines);
}
