//! The list of severe chronic disease against the category of every code.

use std::fmt::Write as _;

use epistat_register::phenotype::severe_chronic_disease::{
    CONDITIONS, DiseaseCategory, category_of, condition_of,
};

/// Every string of a letter and up to three more letters and digits, by length
/// and then in order, as the runs of neighbours that have one category: the
/// first and the last of each run and the category. The rule reads a code's first four
/// characters, so these are all the answers it can give.
fn runs() -> String {
    const ALPHABET: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
    let mut out = String::from("first,last,category\n");
    let mut level: Vec<String> = ('A'..='Z').map(String::from).collect();
    for length in 1..=4 {
        let mut run: Option<(&str, &str, &str)> = None;
        for code in &level {
            let category = category_of(code).map(DiseaseCategory::as_str);
            match (&mut run, category) {
                (Some((_, last, held)), Some(category)) if *held == category => *last = code,
                _ => {
                    if let Some((first, last, held)) = run.take() {
                        writeln!(out, "{first},{last},{held}").unwrap();
                    }
                    run = category.map(|category| (code.as_str(), code.as_str(), category));
                }
            }
        }
        if let Some((first, last, held)) = run {
            writeln!(out, "{first},{last},{held}").unwrap();
        }
        if length < 4 {
            level = level
                .iter()
                .flat_map(|code| {
                    ALPHABET
                        .iter()
                        .map(move |&next| format!("{code}{}", char::from(next)))
                })
                .collect();
        }
    }
    out
}

/// `tests/data/severe_chronic_disease.csv` holds what a predicate written out
/// category by category answered before the list became data.
#[test]
fn every_code_has_the_category_recorded_for_it() {
    let recorded = include_str!("../data/severe_chronic_disease.csv");
    assert_eq!(runs(), recorded);
}

/// The register writes a code with a leading `D`, and with blanks, dots, lower
/// case and further characters that say nothing more here.
#[test]
fn a_code_has_one_condition_however_it_is_written() {
    let mut found = [false; CONDITIONS.len()];
    for letter in 'A'..='Z' {
        for number in 0..10_000 {
            let code = format!("{letter}{number:04}");
            let condition = condition_of(&code[..4]);
            for written in [
                code.clone(),
                format!("D{code}1"),
                format!("  d{} ", code.to_lowercase()),
                format!("D{}.{}", &code[..3], &code[3..]),
                format!("{} {}", &code[..2], &code[2..]),
            ] {
                assert_eq!(condition_of(&written), condition, "{written}");
            }
            if let Some(at) = CONDITIONS.iter().position(|c| Some(c) == condition) {
                found[at] = true;
            }
        }
    }
    assert!(found.iter().all(|&found| found));
}
