//! Reading one value per person from repeated register rows.
//!
//! Many registers are delivered as one file per year. A population register
//! holds a snapshot of each person per year, and a study needs one value per
//! person: [`at_index`] picks the snapshot that describes a person on an index
//! date. An annual register should hold one row per person and year but can
//! repeat a few; [`agreed`] keeps a value only when the repeats agree, so that
//! an arbitrary choice between conflicting records does not pass for a
//! measurement.
//!
//! Both are rules over one person's rows, so a pipeline that aggregates in its
//! own engine, over columns of any type, can test its aggregation against
//! them.

/// The position of the snapshot that describes a person on `index`: the
/// latest snapshot dated on or before it, or, when there is none, the
/// earliest after it. Among snapshots of the chosen date the last in input
/// order is taken. A snapshot without a date is never taken, and without an
/// index day there is no snapshot.
#[must_use]
pub fn at_index(days: &[Option<i64>], index: Option<i64>) -> Option<usize> {
    let index = index?;
    // Snapshots on or before the index rank above every later one; within
    // each side the one nearest the index ranks highest. On a tie the later
    // position wins.
    days.iter()
        .enumerate()
        .filter_map(|(row, day)| {
            let day = (*day)?;
            let before = day <= index;
            let nearness = if before { day } else { -day };
            Some(((before, nearness), row))
        })
        .max()
        .map(|(_, row)| row)
}

/// The value the non-missing values agree on, or `None` when they disagree
/// or are all missing.
#[must_use]
pub fn agreed<T: PartialEq>(values: impl IntoIterator<Item = Option<T>>) -> Option<T> {
    let mut found: Option<T> = None;
    for value in values.into_iter().flatten() {
        match &found {
            None => found = Some(value),
            Some(seen) if *seen == value => {}
            Some(_) => return None,
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_snapshot_at_the_index_is_the_latest_before_it() {
        let days = [Some(10), Some(20), None, Some(30)];
        assert_eq!(at_index(&days, Some(25)), Some(1));
        assert_eq!(at_index(&days, Some(20)), Some(1));
        assert_eq!(at_index(&days, Some(5)), Some(0));
        assert_eq!(at_index(&days, Some(99)), Some(3));
        assert_eq!(at_index(&days, None), None);
        assert_eq!(at_index(&[None, None], Some(1)), None);
        assert_eq!(at_index(&[Some(10), Some(10)], Some(12)), Some(1));
    }

    #[test]
    fn repeats_keep_a_value_only_when_they_agree() {
        assert_eq!(agreed([Some(1), None, Some(1)]), Some(1));
        assert_eq!(agreed([Some(1), Some(2)]), None);
        assert_eq!(agreed::<i32>([None, None]), None);
        assert_eq!(agreed(["a", "a"].map(Some)), Some("a"));
    }
}
