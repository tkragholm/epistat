#![expect(
    clippy::cast_possible_truncation,
    reason = "test sizes are small draws from a generator"
)]

use super::*;
use crate::test_days::*;

fn draw_state(seed: u64) -> impl FnMut(u32) -> u32 {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    move |bound: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % u64::from(bound)) as u32
    }
}

/// A random string over characters that stress the rule: letters and digits
/// that make overlapping prefixes, lower case, punctuation, whitespace and
/// characters outside ASCII.
fn random_code(draw: &mut impl FnMut(u32) -> u32) -> String {
    const CHARS: [&str; 16] = [
        "E", "1", "0", "D", "Z", "9", "e", ".", "+", " ", "é", "Ä", "ß", "-", "X", "A",
    ];
    (0..draw(9))
        .map(|_| CHARS[draw(CHARS.len() as u32) as usize])
        .collect()
}

fn random_prefix(draw: &mut impl FnMut(u32) -> u32) -> String {
    const CHARS: [&str; 7] = ["E", "1", "0", "D", "9", "Z", "A"];
    loop {
        let prefix: String = (0..=draw(4))
            .map(|_| CHARS[draw(CHARS.len() as u32) as usize])
            .collect();
        if strip_register_prefix(&prefix) == prefix {
            return prefix;
        }
    }
}

/// The rule written out: the first declared category with a prefix the code
/// starts with.
fn naive_category(categories: &[Category], normalised: &str) -> Option<u32> {
    categories
        .iter()
        .position(|c| {
            c.prefixes
                .iter()
                .any(|p| normalised.starts_with(p.as_str()))
        })
        .map(|k| k as u32)
}

#[test]
fn the_first_declared_matching_category_wins() {
    for seed in 1..=3_000 {
        let mut draw = draw_state(seed);
        let categories: Vec<Category> = (0..=draw(5))
            .map(|k| Category {
                name: format!("c{k}"),
                prefixes: (0..=draw(3)).map(|_| random_prefix(&mut draw)).collect(),
                chapter: None,
            })
            .collect();
        let list = CodeList::new(categories.clone()).expect("valid categories");
        for _ in 0..50 {
            let code = strip_register_prefix(&random_code(&mut draw));
            assert_eq!(
                list.category_of(&code),
                naive_category(&categories, &code),
                "seed {seed}, code {code:?}"
            );
        }
    }
}

#[test]
fn overlapping_prefixes_follow_the_declared_order() {
    let general_first = CodeList::new(vec![
        Category::new("general", ["E1"], None),
        Category::new("specific", ["E10"], None),
    ])
    .expect("valid categories");
    assert_eq!(general_first.category_of("E109"), Some(0));
    let specific_first = CodeList::new(vec![
        Category::new("specific", ["E10"], None),
        Category::new("general", ["E1"], None),
    ])
    .expect("valid categories");
    assert_eq!(specific_first.category_of("E109"), Some(0));
    assert_eq!(specific_first.category_of("E119"), Some(1));
}

#[test]
fn a_character_after_the_prefix_does_not_stop_the_match() {
    let list = CodeList::new(vec![Category::new("e10", ["E10"], None)]).expect("valid");
    assert_eq!(list.category_of("E10+"), Some(0));
    assert_eq!(list.category_of("E10é"), Some(0));
    assert_eq!(list.category_of("E1+0"), None);
    assert_eq!(list.category_of("E1"), None);
    assert_eq!(list.category_of(""), None);
    assert_eq!(list.category_of("E1000000000"), Some(0));
}

#[test]
fn prefixes_that_are_not_normalised_codes_are_refused() {
    for prefix in [
        "",
        "e10",
        "E10.2",
        "E 10",
        "DE10",
        "DD57",
        "E10+",
        "É1",
        "E12345678",
    ] {
        let refused = CodeList::new(vec![Category::new("c", [prefix], None)]);
        assert!(
            matches!(refused, Err(Error::CodeItem { .. })),
            "{prefix:?} gave {refused:?}"
        );
    }
    let problem = |prefix: &str| match CodeList::new(vec![Category::new("c", [prefix], None)]) {
        Err(Error::CodeItem { problem, .. }) => Some(problem),
        _ => None,
    };
    assert_eq!(problem("E10.2"), Some(CodeItemProblem::NotNormalised));
    assert_eq!(problem(" E10"), Some(CodeItemProblem::NotNormalised));
    assert_eq!(problem("E10+"), Some(CodeItemProblem::Character('+')));
    assert!(CodeList::new(vec![Category::new("c", ["D57", "Z03", "E1234567"], None)]).is_ok());
}

#[test]
fn malformed_lists_are_refused() {
    assert!(CodeList::new(vec![]).is_err());
    assert!(CodeList::new(vec![Category::new("", ["E10"], None)]).is_err());
    assert!(CodeList::new(vec![Category::new("c", [], None)]).is_err());
    assert!(matches!(
        CodeList::new(vec![
            Category::new("c", ["E10"], None),
            Category::new("c", ["E11"], None),
        ]),
        Err(Error::DuplicateName { .. })
    ));
    let many: Vec<Category> = (0..65)
        .map(|k| Category::new(&format!("c{k}"), ["E10"], None))
        .collect();
    assert!(CodeList::new(many).is_err());
}

/// The summary written out: each person's events sorted by date with the
/// undated first, then rank, then row.
fn naive_first(
    person: &[u32],
    date: &[Option<i64>],
    rank: &[u32],
    persons: usize,
) -> Vec<FirstEvent> {
    (0..persons as u32)
        .map(|who| {
            let mut rows: Vec<usize> = (0..person.len()).filter(|&r| person[r] == who).collect();
            rows.sort_by_key(|&r| (date[r].is_some(), date[r], rank[r], r));
            FirstEvent {
                row: rows.first().copied(),
                date: rows.first().and_then(|&r| date[r]).map(uday),
                categories: rows.iter().fold(0, |mask, &r| mask | (1 << rank[r])),
            }
        })
        .collect()
}

#[test]
fn first_events_match_the_rule_written_out() {
    for seed in 1..=3_000 {
        let mut draw = draw_state(seed);
        let persons = draw(8) as usize;
        let n = if persons == 0 { 0 } else { draw(40) as usize };
        let person: Vec<u32> = (0..n).map(|_| draw(persons as u32)).collect();
        // Few dates and ranks, so ties on both are frequent.
        let date: Vec<Option<i64>> = (0..n)
            .map(|_| (draw(6) != 0).then(|| i64::from(draw(4)) - 2))
            .collect();
        let rank: Vec<u32> = (0..n).map(|_| [0, 1, 2, 63][draw(4) as usize]).collect();
        assert_eq!(
            first_events(&person, &uocol(&date), &rank, persons).expect("valid events"),
            naive_first(&person, &date, &rank, persons),
            "seed {seed}"
        );
    }
}

#[test]
fn first_events_refuse_bad_input() {
    assert!(first_events(&[0], &uocol([None, None]), &[0], 1).is_err());
    assert!(first_events(&[0], &uocol([None]), &[], 1).is_err());
    assert!(matches!(
        first_events(&[1], &uocol([None]), &[0], 1),
        Err(Error::OutOfRange { what: "person", .. })
    ));
    assert!(matches!(
        first_events(&[0], &uocol([None]), &[64], 1),
        Err(Error::OutOfRange { what: "rank", .. })
    ));
    assert_eq!(
        first_events(&[], &ucol([]), &[], 2)
            .expect("no events")
            .len(),
        2
    );
}
