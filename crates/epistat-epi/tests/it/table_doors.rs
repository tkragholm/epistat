//! The table doors: each reads the same numbers from named columns of a
//! `Table` as its slice form does from the slices, and refuses a column that
//! is missing, of the wrong kind or null.

use epistat_core::{Classify, Col, Concept, Table};
use epistat_epi::agreement::Classification;
use epistat_epi::decomposition::{LevelRates, LevelTotals, Populations, RateVariances};
use epistat_epi::engine::ExactData;
use epistat_epi::exact_logistic::ExactLogistic;
use epistat_epi::fisher::Fisher;
use epistat_epi::mantel_haenszel::{tables_from_records, tables_from_table};
use epistat_epi::rates::{Strata, StrataPair};
use epistat_epi::sir::{ObservedExpected, SirStrata};
use epistat_epi::{Counts2x2, PersonTime, PersonTime2};

const A: [f64; 4] = [3.0, 5.0, 0.0, 7.0];
const B: [f64; 4] = [120.5, 80.0, 40.25, 300.0];
const C: [f64; 4] = [0.1, 0.2, 0.3, 0.4];
const D: [f64; 4] = [0.4, 0.3, 0.2, 0.1];
const FLAGS: [bool; 6] = [true, false, true, true, false, false];
const CASES: [bool; 6] = [true, true, false, true, false, true];

fn four() -> Table<'static> {
    Table::builder()
        .col("a", A)
        .col("b", B)
        .col("c", C)
        .col("d", D)
        .col("text", ["w", "x", "y", "z"].map(String::from))
        .col(
            "gap",
            Col::from_options(&[Some(1.0), None, Some(2.0), Some(3.0)]),
        )
        .build()
        .unwrap()
}

fn concept<T: core::fmt::Debug>(result: Result<T, epistat_epi::Error>) -> Concept {
    result.unwrap_err().code()
}

#[test]
fn classification_reads_two_binary_columns() {
    let ones: Vec<f64> = FLAGS.iter().map(|&f| f64::from(u8::from(f))).collect();
    let table = Table::builder()
        .col("classified", FLAGS)
        .col("classified_01", ones)
        .col("reference", CASES)
        .col(
            "gap",
            epistat_core::BoolCol::from_options(&[Some(true), None, None, None, None, None]),
        )
        .build()
        .unwrap();
    let want = Classification::from_records(&FLAGS, &CASES).unwrap();
    assert_eq!(
        Classification::from_table(&table, "classified", "reference").unwrap(),
        want
    );
    assert_eq!(
        Classification::from_table(&table, "classified_01", "reference").unwrap(),
        want
    );
    assert_eq!(
        concept(Classification::from_table(&table, "none", "reference")),
        Concept::NoColumn
    );
    assert_eq!(
        concept(Classification::from_table(&table, "gap", "reference")),
        Concept::Missing
    );
}

#[test]
fn rate_strata_borrow_their_columns() {
    let table = four();
    let strata = Strata::from_table(&table, "a", "b").unwrap();
    assert_eq!(
        strata,
        Strata {
            events: &A,
            time: &B
        }
    );
    let pair = StrataPair::from_table(&table, "a", "b", "c", "d").unwrap();
    assert_eq!(
        pair,
        StrataPair {
            group: Strata {
                events: &A,
                time: &B
            },
            reference: Strata {
                events: &C,
                time: &D
            },
        }
    );
    assert_eq!(
        concept(Strata::from_table(&table, "a", "none")),
        Concept::NoColumn
    );
    assert_eq!(
        concept(Strata::from_table(&table, "text", "b")),
        Concept::ColumnKind
    );
    assert_eq!(
        concept(Strata::from_table(&table, "a", "gap")),
        Concept::Missing
    );
}

#[test]
fn sir_doors_read_observed_and_expected() {
    let table = four();
    let sums = ObservedExpected::from_table(&table, "a", "b").unwrap();
    assert_eq!(
        sums,
        ObservedExpected {
            observed: 15.0,
            expected: 540.75,
        }
    );
    let strata = SirStrata::from_table(&table, "a", "b").unwrap();
    assert_eq!(
        strata,
        SirStrata {
            observed: &A,
            expected: &B
        }
    );
    assert_eq!(
        concept(ObservedExpected::from_table(&table, "gap", "b")),
        Concept::Missing
    );
    assert_eq!(
        concept(SirStrata::from_table(&table, "a", "text")),
        Concept::ColumnKind
    );
    let negative = Table::builder()
        .col("o", [1.0, -1.0])
        .col("e", [1.0, 1.0])
        .build()
        .unwrap();
    assert_eq!(
        concept(ObservedExpected::from_table(&negative, "o", "e")),
        Concept::Domain
    );
}

#[test]
fn decomposition_doors_borrow_their_columns() {
    let table = four();
    assert_eq!(
        Populations::from_table(&table, "a", "b", "c", "d").unwrap(),
        Populations {
            shares: &A,
            rates: &B,
            reference_shares: &C,
            reference_rates: &D,
        }
    );
    assert_eq!(
        LevelRates::from_table(&table, "a", "b", "c", "d").unwrap(),
        LevelRates {
            weights: &A,
            rates: &B,
            reference_weights: &C,
            reference_rates: &D,
        }
    );
    assert_eq!(
        RateVariances::from_table(&table, "a", "b", "c", "d").unwrap(),
        RateVariances {
            shares: &A,
            variances: &B,
            reference_shares: &C,
            reference_variances: &D,
        }
    );
    let totals = LevelTotals::from_table(&table, "a", "b", "c", "d").unwrap();
    assert_eq!(
        [
            totals.weights,
            totals.weighted_sums,
            totals.reference_weights,
            totals.reference_weighted_sums
        ],
        [&A[..], &B[..], &C[..], &D[..]]
    );
    assert_eq!(
        concept(Populations::from_table(&table, "a", "b", "c", "none")),
        Concept::NoColumn
    );
    assert_eq!(
        concept(LevelRates::from_table(&table, "a", "gap", "c", "d")),
        Concept::Missing
    );
    assert_eq!(
        concept(RateVariances::from_table(&table, "text", "b", "c", "d")),
        Concept::ColumnKind
    );
    assert_eq!(
        concept(LevelTotals::from_table(&table, "a", "b", "gap", "d").map(|t| t.weights.len())),
        Concept::Missing
    );
}

#[test]
fn two_by_two_and_person_time_doors_match_the_records() {
    let events = [1.0, 0.0, 2.0, 1.0, 0.0, 3.0];
    let time = [1.5, 2.0, 0.5, 1.0, 4.0, 2.5];
    let table = Table::builder()
        .col("exposed", FLAGS)
        .col("case", CASES)
        .col("events", events)
        .col("time", time)
        .build()
        .unwrap();
    let counts = Counts2x2::from_table(&table, "exposed", "case").unwrap();
    assert_eq!(
        counts,
        Counts2x2 {
            exposed_cases: 2.0,
            exposed_noncases: 1.0,
            unexposed_cases: 2.0,
            unexposed_noncases: 1.0,
        }
    );
    assert_eq!(
        PersonTime::from_table(&table, "events", "time").unwrap(),
        PersonTime::from_records(&events, &time).unwrap()
    );
    assert_eq!(
        PersonTime2::from_table(&table, "exposed", "events", "time").unwrap(),
        PersonTime2::from_records(&FLAGS, &events, &time).unwrap()
    );
    assert_eq!(
        concept(Counts2x2::from_table(&table, "exposed", "none")),
        Concept::NoColumn
    );
    assert_eq!(
        concept(PersonTime2::from_table(&table, "events", "events", "time")),
        Concept::Domain
    );
}

#[test]
fn fisher_reads_a_table_of_persons() {
    let table = Table::builder()
        .col("exposed", FLAGS)
        .col("case", CASES)
        .build()
        .unwrap();
    let counts = Counts2x2::from_table(&table, "exposed", "case").unwrap();
    let from_table = Fisher::new().test_table(&table, "exposed", "case").unwrap();
    let from_counts = Fisher::new().test(&counts).unwrap();
    assert_eq!(
        from_table.p_value().to_bits(),
        from_counts.p_value().to_bits()
    );
    assert_eq!(from_table.interval(), from_counts.interval());
    assert_eq!(
        concept(Fisher::new().test_table(&table, "exposed", "none")),
        Concept::NoColumn
    );
}

#[test]
fn mantel_haenszel_tables_match_the_records() {
    let stratum = [0_u32, 1, 0, 2, 1, 2];
    let table = Table::builder()
        .col("stratum", stratum)
        .col("exposed", FLAGS)
        .col("case", CASES)
        .build()
        .unwrap();
    assert_eq!(
        tables_from_table(&table, "stratum", "exposed", "case").unwrap(),
        tables_from_records(&stratum, &FLAGS, &CASES).unwrap()
    );
    assert_eq!(
        concept(tables_from_table(&table, "none", "exposed", "case")),
        Concept::NoColumn
    );
}

#[test]
fn exact_data_reads_events_terms_trials_and_strata() {
    let events = [1.0, 2.0, 4.0, 4.0, 1.0, 2.0];
    let trials = [1.0, 2.0, 7.0, 12.0, 3.0, 7.0];
    let x = [0.0, 1.0, 0.0, 1.0, 2.0, 1.0];
    let z = [2.0, 2.0, 0.0, 1.0, 2.0, 0.0];
    let set = [0_u32, 0, 0, 1, 1, 1];
    let table = Table::builder()
        .col("events", events)
        .col("trials", trials)
        .col("x", x)
        .col("z", z)
        .col("set", set)
        .col("set_f64", [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
        .col(
            "gap",
            Col::from_options(&[Some(0_u32), None, Some(0), Some(1), Some(1), Some(1)]),
        )
        .build()
        .unwrap();
    let from_table = ExactData::from_table(&table, "events", &["x"], &["z"])
        .unwrap()
        .trials_from(&table, "trials")
        .unwrap()
        .strata_from(&table, "set")
        .unwrap();
    let from_slices = ExactData::new(&events)
        .trials(&trials)
        .term("x", &x)
        .nuisance("z", &z)
        .strata(&set);
    let spec = ExactLogistic::new();
    assert_eq!(
        spec.fit_data(&from_table).unwrap(),
        spec.fit_data(&from_slices).unwrap()
    );
    let refuse = |result: Result<ExactData<'_>, epistat_epi::Error>| result.err().map(|e| e.code());
    assert_eq!(
        refuse(ExactData::from_table(&table, "events", &["none"], &[])),
        Some(Concept::NoColumn)
    );
    let data = || ExactData::from_table(&table, "events", &["x"], &[]).unwrap();
    assert_eq!(
        refuse(data().trials_from(&table, "none")),
        Some(Concept::NoColumn)
    );
    assert_eq!(
        refuse(data().strata_from(&table, "set_f64")),
        Some(Concept::ColumnKind)
    );
    assert_eq!(
        refuse(data().strata_from(&table, "gap")),
        Some(Concept::Missing)
    );
}
