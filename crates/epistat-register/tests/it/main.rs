//! The integration tests of epistat-register, one module per test file, built
//! as one binary.

mod adherer_r;
mod asof_r;
mod bad_input;
mod codes_r;
mod comorbidity_denmark_r;
mod comorbidity_r;
mod events_r;
mod exposure_r;
mod heaven_r;
mod intervals_r;
mod lexis_r;
mod pedigree_r;
mod pre2dup_r;
mod residence_r;
mod stays_r;
mod study_path;
mod wtd_r;
mod year_overlaps_r;

/// Day counts since 1970-01-01 as the date types the functions take.
#[allow(dead_code, reason = "each test file uses some of the helpers")]
mod days {
    use epistat_core::{DateCol, Day};

    pub fn uday(days: i64) -> Day {
        Day::from_unix_days(days).expect("a day")
    }

    pub fn udays(days: &[i64]) -> Vec<Day> {
        days.iter().copied().map(uday).collect()
    }

    pub fn uodays(days: &[Option<i64>]) -> Vec<Option<Day>> {
        days.iter().map(|d| d.map(uday)).collect()
    }

    pub fn ucol(days: impl AsRef<[i64]>) -> DateCol<'static> {
        DateCol::unix(days.as_ref().to_vec()).expect("days")
    }

    pub fn uocol(days: impl AsRef<[Option<i64>]>) -> DateCol<'static> {
        DateCol::of_optional_days(&uodays(days.as_ref()))
    }
}
