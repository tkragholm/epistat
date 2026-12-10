//! Hospital stays checked against the connected components of an overlap
//! graph built with `data.table::foverlaps` and igraph
//! (`tests/data/stays_reference.R`), for transfer gaps of 0, 1 and 4 days.
//! The results are integers, so agreement is exact.

#[allow(unused_imports)]
use crate::days::*;
use epistat_register::stays::{Contacts, stays};
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    gap: i64,
    stay_of_row: Vec<u32>,
    start: Vec<i64>,
    end: Vec<Option<i64>>,
}

#[derive(Deserialize)]
struct Reference {
    data_table_version: String,
    persons: usize,
    id: Vec<usize>,
    start: Vec<i64>,
    end: Vec<Option<i64>>,
    cases: Vec<Case>,
}

#[test]
fn stays_agree_with_the_overlap_graph() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/stays_reference.json"
    ));
    assert_eq!(r.data_table_version, "1.18.6.1");
    let mut offsets = vec![0_usize; r.persons + 1];
    for &p in &r.id {
        offsets[p + 1] += 1;
    }
    for p in 0..r.persons {
        offsets[p + 1] += offsets[p];
    }
    let contacts = Contacts {
        key_offsets: &offsets,
        start: &r.start,
        end: &r.end,
    };
    assert!(r.end.iter().any(Option::is_none));
    let mut fp = Fingerprint::new();
    for case in &r.cases {
        let got = stays(&contacts, case.gap).unwrap();
        assert_eq!(got.stay_of_row, case.stay_of_row, "gap {}", case.gap);
        assert_eq!(got.start, case.start, "gap {}", case.gap);
        assert_eq!(got.end, case.end, "gap {}", case.gap);
        // Every contact lies inside its stay.
        for (row, &stay) in got.stay_of_row.iter().enumerate() {
            let j = stay as usize;
            assert!(got.members(j).contains(&row));
            assert!(got.start[j] <= r.start[row]);
            if let (Some(stay_end), Some(end)) = (got.end[j], r.end[row]) {
                assert!(end <= stay_end);
            }
        }
        for (s, e) in got.start.iter().zip(&got.end) {
            fp = fp
                .u64(s.cast_unsigned())
                .u64(e.map_or(u64::MAX, i64::cast_unsigned));
        }
        for &stay in &got.stay_of_row {
            fp = fp.u64(u64::from(stay));
        }
    }
    assert_eq!(fp.finish(), 4_695_503_246_320_186_545, "golden hash");
}

/// A million contacts of 200 000 persons in one sweep, checked against the
/// merge of the same rows. Run with `--ignored`.
#[test]
#[ignore = "a scale check at 10^6 rows"]
fn a_million_contacts() {
    let persons = 200_000_usize;
    let mut state = 20_261_204_u64;
    let mut next = |m: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) % m
    };
    let (mut start, mut end, mut new_key, mut offsets) = (vec![], vec![], vec![], vec![0]);
    for _ in 0..persons {
        let mut day = next(10_000).cast_signed();
        for i in 0..5 {
            day += next(20).cast_signed();
            start.push(day);
            end.push(day + next(15).cast_signed());
            new_key.push(i == 0);
        }
        offsets.push(start.len());
    }
    let open: Vec<Option<i64>> = end.iter().copied().map(Some).collect();
    let got = stays(
        &Contacts {
            key_offsets: &offsets,
            start: &start,
            end: &open,
        },
        1,
    )
    .unwrap();
    let merged = epistat_register::engine::merge_sorted_spans(&new_key, &start, &end, 1).unwrap();
    assert_eq!(got.len(), merged.first_row.len());
    assert_eq!(got.last_row, merged.last_row);
    assert_eq!(got.stay_of_row.len(), 1_000_000);
}
