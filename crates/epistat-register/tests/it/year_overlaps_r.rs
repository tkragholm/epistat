//! Calendar-year overlaps with a floor and a cap checked against days
//! tabulated by year in base R (`tests/data/year_overlaps_reference.R`). The
//! counts are integers, so agreement is exact.

#[allow(unused_imports)]
use crate::days::*;
use epistat_register::person_time::{EmptyYears, YearOverlapOptions, calendar_year_overlaps_with};
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    start: Vec<i64>,
    end: Vec<i64>,
    floor: Vec<Option<i64>>,
    cap: Vec<Option<i64>>,
    year: Vec<Vec<i64>>,
    overlap: Vec<Vec<i64>>,
    length: Vec<Vec<i64>>,
}

#[test]
fn overlaps_agree_with_days_counted_by_year() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/year_overlaps_reference.json"
    ));
    let mut fp = Fingerprint::new();
    for i in 0..r.start.len() {
        let mut options = YearOverlapOptions::new().empty_years(EmptyYears::Keep);
        if let Some(floor) = r.floor[i] {
            options = options.floor(uday(floor));
        }
        if let Some(cap) = r.cap[i] {
            options = options.cap(uday(cap));
        }
        let mut out = Vec::new();
        calendar_year_overlaps_with(uday(r.start[i]), uday(r.end[i]), &options, &mut out);
        let years: Vec<i64> = out.iter().map(|y| y.calendar_year).collect();
        let days: Vec<i64> = out.iter().map(|y| y.overlap_days).collect();
        let lengths: Vec<i64> = out.iter().map(|y| y.calendar_days).collect();
        assert_eq!(years, r.year[i], "row {i}");
        assert_eq!(days, r.overlap[i], "row {i}");
        assert_eq!(lengths, r.length[i], "row {i}");
        for d in days {
            fp = fp.u64(d.cast_unsigned());
        }
    }
    assert!(r.cap.iter().any(Option::is_some) && r.floor.iter().any(Option::is_some));
    assert_eq!(fp.finish(), 13_151_586_043_487_824_165, "golden hash");
}
