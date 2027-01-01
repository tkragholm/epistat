//! Dense `u32` codes for a column of labels, and the labels back.
//!
//! Estimators take units, clusters and strata as `u32` codes. A caller holds
//! them as labels: personal ids, county numbers, strings. [`Codes`] turns a
//! label column into codes once and keeps the distinct labels, so a result
//! indexed by code can be reported by label.
//!
//! # Algorithm
//!
//! The distinct labels are sorted, and a row's code is the position, from 0,
//! of its label in that sorted list. [`Codes`] finds it by binary search. A
//! column of a table is numbered in the order its labels are first met, by
//! hashing, and the distinct labels are sorted and renumbered after, in
//! $O(n + k \log k)$ time for $n$ rows and $k$ distinct labels.
//! Sorted order makes the codes depend on the set of labels alone, not on the
//! row order, so a sort by code is a sort by label: for string ids the order
//! of `str::cmp`, for integer ids the numeric order. An estimator that orders
//! its units by code therefore orders them as a sort of the caller's ids
//! would.
//!
//! # The code order rule
//!
//! Every code role of a [`Table`](crate::Table) (cluster, stratum, id,
//! group, unit) codes its column by one rule, [`CodeOrder::Natural`]:
//! numbers by value, text by its bytes, and a factor's levels in the
//! factor's own order. The codes then depend neither on the row order nor
//! on a locale. Two other orders are kept as named options:
//! [`CodeOrder::FirstSeen`] numbers labels as they first appear, and
//! [`CodeOrder::Text`] orders numbers by their decimal text, so that 10
//! comes before 9. [`Coded`] is a coded column with its labels.

use core::cmp::Ordering;
use core::fmt;
use core::hash::Hash;
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::check::InputError;
use crate::col::Col;

/// A label column as dense codes `0..k`, with the `k` distinct labels in
/// sorted order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Codes<L> {
    codes: Vec<u32>,
    labels: Vec<L>,
}

impl<L: Ord + Clone> Codes<L> {
    /// The codes of `column`, in the sorted order of its distinct labels.
    ///
    /// # Errors
    ///
    /// [`InputError::TooLarge`] for more distinct labels than `u32` codes can
    /// number, $2^{32}$.
    pub fn from_labels(column: &[L]) -> Result<Self, InputError> {
        let mut labels = column.to_vec();
        labels.sort_unstable();
        labels.dedup();
        let limit = u64::from(u32::MAX) + 1;
        if labels.len() as u64 > limit {
            return Err(InputError::TooLarge {
                what: "labels",
                limit,
                found: labels.len() as u64,
            });
        }
        let codes = column.iter().map(|label| code_in(&labels, label)).collect();
        Ok(Self { codes, labels })
    }
}

impl<L: Ord> Codes<L> {
    /// The code of `label`, `None` when the column did not contain it.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "positions are below the count of labels, checked to fit a u32 code"
    )]
    pub fn code_of(&self, label: &L) -> Option<u32> {
        self.labels
            .binary_search(label)
            .ok()
            .map(|position| position as u32)
    }
}

impl<L> Codes<L> {
    /// The code of each row, in row order.
    #[must_use]
    pub fn codes(&self) -> &[u32] {
        &self.codes
    }

    /// The distinct labels, sorted; the label of code `c` is `labels()[c]`.
    #[must_use]
    pub fn labels(&self) -> &[L] {
        &self.labels
    }

    /// The label of code `code`, `None` for a code that does not occur.
    #[must_use]
    pub fn label(&self, code: u32) -> Option<&L> {
        self.labels.get(usize::try_from(code).ok()?)
    }

    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        self.codes.len()
    }

    /// Whether the column had no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    /// The number of distinct labels, one more than the largest code.
    #[must_use]
    pub fn n_codes(&self) -> usize {
        self.labels.len()
    }

    /// The codes and the sorted labels, consuming the coding.
    #[must_use]
    pub fn into_parts(self) -> (Vec<u32>, Vec<L>) {
        (self.codes, self.labels)
    }
}

/// The order in which a code role numbers the distinct labels of a column.
///
/// ```
/// use epistat_core::{CodeOrder, Table};
/// use epistat_core::role::Role;
///
/// let ids = [10_i64, 9, 10, 2];
/// let table = Table::builder().col("id", &ids).build()?;
/// let id = Role::new("id", "id");
/// assert_eq!(id.code(&table, CodeOrder::Natural)?.codes().values(), [2, 1, 2, 0]);
/// assert_eq!(id.code(&table, CodeOrder::FirstSeen)?.codes().values(), [0, 1, 0, 2]);
/// assert_eq!(id.code(&table, CodeOrder::Text)?.codes().values(), [0, 2, 0, 1]);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CodeOrder {
    /// Numbers by value, text by its bytes, a factor's levels in their
    /// order. The codes do not depend on the row order.
    #[default]
    Natural,
    /// The order in which the labels first appear in the rows.
    FirstSeen,
    /// The bytes of each label's text, numbers written in decimal with a
    /// leading `-` when negative, so that 10 comes before 9. For text and
    /// factors this is the order of the labels' bytes.
    Text,
}

/// The distinct labels of a coded column, in code order.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Labels {
    /// Signed integers, from an integer column or whole `f64`s.
    Integers(Vec<i64>),
    /// Unsigned 64-bit integers.
    Unsigned(Vec<u64>),
    /// Text, from a text column or a factor's levels.
    Text(Vec<String>),
    /// `false` and `true`, from a bool column.
    Bool(Vec<bool>),
}

impl Labels {
    /// The number of labels.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Integers(labels) => labels.len(),
            Self::Unsigned(labels) => labels.len(),
            Self::Text(labels) => labels.len(),
            Self::Bool(labels) => labels.len(),
        }
    }

    /// Whether there are no labels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The label of code `code`, `None` for a code that does not occur.
    #[must_use]
    pub fn get(&self, code: u32) -> Option<Label<'_>> {
        let at = usize::try_from(code).ok()?;
        match self {
            Self::Integers(labels) => labels.get(at).copied().map(Label::Integer),
            Self::Unsigned(labels) => labels.get(at).copied().map(Label::Unsigned),
            Self::Text(labels) => labels.get(at).map(|label| Label::Text(label)),
            Self::Bool(labels) => labels.get(at).copied().map(Label::Bool),
        }
    }
}

/// One label of [`Labels`], printed as the caller wrote it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Label<'l> {
    /// A signed integer.
    Integer(i64),
    /// An unsigned integer.
    Unsigned(u64),
    /// Text.
    Text(&'l str),
    /// A bool.
    Bool(bool),
}

impl fmt::Display for Label<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Integer(label) => write!(f, "{label}"),
            Self::Unsigned(label) => write!(f, "{label}"),
            Self::Text(label) => f.write_str(label),
            Self::Bool(label) => write!(f, "{label}"),
        }
    }
}

/// A column coded by a code role: `u32` codes `0..k` with the `k` labels.
///
/// Rows a role reads as null keep their nulls, and hold code 0 among the
/// values. The codes are borrowed from the table when its column already
/// holds them: a `u32` column with no null whose values are `0..k`, each
/// present, in the order asked for, or a factor of `u32` codes with no null
/// whose levels are all used.
#[derive(Clone, Debug)]
pub struct Coded<'a> {
    codes: Col<'a, u32>,
    labels: Labels,
}

impl<'a> Coded<'a> {
    pub(crate) const fn new(codes: Col<'a, u32>, labels: Labels) -> Self {
        Self { codes, labels }
    }

    /// The code of each row, in row order.
    #[must_use]
    pub const fn codes(&self) -> &Col<'a, u32> {
        &self.codes
    }

    /// The distinct labels, in code order.
    #[must_use]
    pub const fn labels(&self) -> &Labels {
        &self.labels
    }

    /// The label of code `code`, `None` for a code that does not occur.
    #[must_use]
    pub fn label(&self, code: u32) -> Option<Label<'_>> {
        self.labels.get(code)
    }

    /// The number of distinct labels, one more than the largest code.
    #[must_use]
    pub fn n_codes(&self) -> usize {
        self.labels.len()
    }

    /// The codes and the labels, consuming the coding.
    #[must_use]
    pub fn into_parts(self) -> (Col<'a, u32>, Labels) {
        (self.codes, self.labels)
    }
}

/// Codes the valid rows of a column of `len` rows, whose row `row` has the
/// label `key(row)` where `valid(row)`, in `order`. `text_key` gives the
/// key [`CodeOrder::Text`] sorts by. Returns each row's code, one without
/// meaning for a null row, and the distinct labels in code order.
pub(crate) fn code_by<K, T>(
    what: &'static str,
    len: usize,
    valid: impl Fn(usize) -> bool,
    key: impl Fn(usize) -> K,
    order: CodeOrder,
    text_key: impl Fn(&K) -> T,
) -> Result<(Vec<u32>, Vec<K>), InputError>
where
    K: Ord + Hash + Clone,
    T: Ord,
{
    let mut number: HashMap<K, u32> = HashMap::new();
    let mut distinct = Vec::new();
    let mut codes = Vec::with_capacity(len);
    // Rows of one id mostly follow each other, so the label before is tried
    // ahead of the map.
    let mut last: Option<(K, u32)> = None;
    for row in 0..len {
        if !valid(row) {
            codes.push(0);
            continue;
        }
        let label = key(row);
        if let Some((_, code)) = last.as_ref().filter(|(held, _)| *held == label) {
            codes.push(*code);
            continue;
        }
        let held = label.clone();
        let code = match number.entry(label) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                let next = u32::try_from(distinct.len()).map_err(|_| InputError::TooLarge {
                    what,
                    limit: u64::from(u32::MAX) + 1,
                    found: distinct.len() as u64 + 1,
                })?;
                distinct.push(entry.key().clone());
                *entry.insert(next)
            }
        };
        codes.push(code);
        last = Some((held, code));
    }
    match order {
        CodeOrder::FirstSeen => {}
        CodeOrder::Natural => reorder(&mut codes, &mut distinct, K::cmp),
        CodeOrder::Text => reorder(&mut codes, &mut distinct, |a, b| {
            text_key(a).cmp(&text_key(b)).then_with(|| a.cmp(b))
        }),
    }
    Ok((codes, distinct))
}

/// Renumbers `codes` so that `distinct`, sorted by `compare`, is in code
/// order.
pub(crate) fn reorder<K>(
    codes: &mut [u32],
    distinct: &mut Vec<K>,
    compare: impl Fn(&K, &K) -> Ordering,
) {
    let mut by: Vec<usize> = (0..distinct.len()).collect();
    by.sort_by(|&a, &b| compare(&distinct[a], &distinct[b]));
    let mut new_code = vec![0_u32; distinct.len()];
    for (code, &old) in by.iter().enumerate() {
        new_code[old] = u32::try_from(code).unwrap_or(u32::MAX);
    }
    for code in codes.iter_mut() {
        if let Some(&new) = new_code.get(*code as usize) {
            *code = new;
        }
    }
    let mut old: Vec<Option<K>> = core::mem::take(distinct).into_iter().map(Some).collect();
    *distinct = by.iter().filter_map(|&at| old[at].take()).collect();
}

/// `count` labels fit `u32` codes; returns the count as `u32`.
pub(crate) fn check_count(what: &'static str, count: usize) -> Result<u32, InputError> {
    let limit = u64::from(u32::MAX) + 1;
    if count as u64 > limit {
        return Err(InputError::TooLarge {
            what,
            limit,
            found: count as u64,
        });
    }
    Ok(u32::try_from(count).unwrap_or(u32::MAX))
}

/// The position of `value` in `sorted`, the increasing distinct values of a
/// column that holds it.
///
/// For a lookup that cannot fail because the list was made from the values
/// looked up. Where a value may be absent, use `binary_search`.
///
/// # Panics
///
/// When `sorted` does not hold `value`, or is not increasing.
///
/// ```
/// use epistat_core::codes::position_of;
///
/// let period = [2003, 2001, 2003];
/// let mut periods = period.to_vec();
/// periods.sort_unstable();
/// periods.dedup();
/// assert_eq!(period.map(|t| position_of(&periods, &t)), [1, 0, 1]);
/// ```
#[must_use]
#[track_caller]
pub fn position_of<T: Ord>(sorted: &[T], value: &T) -> usize {
    sorted
        .binary_search(value)
        .expect("the value is one of those the sorted list was made from")
}

/// [`position_of`] as a `u32` code.
///
/// # Panics
///
/// As [`position_of`], and when the position is above `u32::MAX`, which takes
/// more distinct values than `u32` codes can number.
#[must_use]
#[track_caller]
pub fn code_in<T: Ord>(sorted: &[T], value: &T) -> u32 {
    u32::try_from(position_of(sorted, value)).expect("the distinct values fit u32 codes")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "the value is one of those the sorted list was made from")]
    fn a_value_the_list_lacks_is_a_broken_invariant() {
        let _ = position_of(&[1, 3], &2);
    }

    #[test]
    fn codes_follow_the_sorted_order_of_the_labels() {
        let column = ["dk-17", "dk-03", "dk-17", "dk-10"];
        let codes = Codes::from_labels(&column).unwrap();
        assert_eq!(codes.labels(), &["dk-03", "dk-10", "dk-17"]);
        assert_eq!(codes.codes(), &[2, 0, 2, 1]);
        assert_eq!(codes.label(1), Some(&"dk-10"));
        assert_eq!(codes.label(3), None);
        assert_eq!(codes.code_of(&"dk-17"), Some(2));
        assert_eq!(codes.code_of(&"dk-99"), None);
        assert_eq!((codes.len(), codes.n_codes()), (4, 3));
        assert!(!codes.is_empty());
    }

    /// The hashed coding of a table's column has the codes of the sorted
    /// coding, whatever the rows' order and repeats.
    #[test]
    fn a_hashed_column_has_the_codes_of_the_sorted_labels() {
        let mut state = 9_u64;
        let mut labels: Vec<String> = Vec::new();
        for _ in 0..5_000 {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            labels.push(format!("p{}", (state >> 33) % 700));
        }
        let sorted = Codes::from_labels(&labels).unwrap();
        for order in [CodeOrder::Natural, CodeOrder::Text] {
            let (codes, distinct) = code_by(
                "id",
                labels.len(),
                |_| true,
                |row| labels[row].as_str(),
                order,
                |label| *label,
            )
            .unwrap();
            assert_eq!(codes, sorted.codes());
            assert_eq!(distinct, sorted.labels());
        }
    }

    /// A label that repeats keeps its code across other labels and nulls.
    #[test]
    fn repeated_rows_share_a_code_across_nulls() {
        let rows = [Some(7), Some(7), None, Some(7), Some(2), Some(2), Some(7)];
        let (codes, distinct) = code_by(
            "id",
            rows.len(),
            |row| rows[row].is_some(),
            |row| rows[row].unwrap(),
            CodeOrder::Natural,
            |&label| label,
        )
        .unwrap();
        assert_eq!(distinct, [2, 7]);
        for (row, label) in rows.iter().enumerate() {
            if let Some(label) = label {
                assert_eq!(distinct[codes[row] as usize], *label);
            }
        }
    }

    #[test]
    fn integer_labels_code_in_numeric_order_and_row_order_does_not_matter() {
        let a = Codes::from_labels(&[905_i64, -3, 17, 905]).unwrap();
        let b = Codes::from_labels(&[17_i64, 905, -3]).unwrap();
        assert_eq!(a.labels(), b.labels());
        assert_eq!(a.codes(), &[2, 0, 1, 2]);
        assert_eq!(b.codes(), &[1, 2, 0]);
        let (codes, labels) = a.into_parts();
        let back: Vec<i64> = codes.iter().map(|&c| labels[c as usize]).collect();
        assert_eq!(back, [905, -3, 17, 905]);
    }

    #[test]
    fn owned_strings_and_an_empty_column() {
        let column: Vec<String> = ["b", "a"].iter().map(|s| (*s).to_owned()).collect();
        let codes = Codes::from_labels(&column).unwrap();
        assert_eq!(codes.codes(), &[1, 0]);
        let empty = Codes::<u64>::from_labels(&[]).unwrap();
        assert!(empty.is_empty());
        assert_eq!(empty.n_codes(), 0);
    }
}
