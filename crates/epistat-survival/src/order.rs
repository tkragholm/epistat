//! Orderings by a float key with ties broken by position, and the dense
//! recoding of integer codes by the sorted codes present.
//!
//! The order of every sort here is strict, so an unstable or parallel sort
//! gives the same permutation as a stable sequential one. Dense recoding by
//! sorted code differs from `epistat_inference::Clusters`, which numbers
//! groups in order of first appearance: the order of a sum over groups
//! follows the numbering, so the two are not interchangeable.

use std::borrow::Cow;

use rayon::prelude::*;

/// Sorts `items` by `key(item)` under `f64::total_cmp`, ties by the item.
pub(crate) fn sort_by_key<T: Ord + Copy>(items: &mut [T], key: impl Fn(T) -> f64) {
    items.sort_unstable_by(|&a, &b| key(a).total_cmp(&key(b)).then(a.cmp(&b)));
}

/// [`sort_by_key`] on the rayon pool.
pub(crate) fn par_sort_by_key<T: Ord + Copy + Send>(
    items: &mut [T],
    key: impl Fn(T) -> f64 + Sync,
) {
    items.par_sort_unstable_by(|&a, &b| key(a).total_cmp(&key(b)).then(a.cmp(&b)));
}

/// A key whose ascending order as an unsigned integer is the order of
/// `f64::total_cmp`: negative values with every bit flipped, the others with
/// the sign bit set.
pub(crate) fn ascending_key(value: f64) -> u64 {
    let bits = value.to_bits();
    if bits >> 63 == 1 {
        !bits
    } else {
        bits | 1 << 63
    }
}

/// The values of a column at `index`, the rows used, or the column itself when
/// `index` is `None` because every row is used.
pub(crate) fn pick_used<'a, T: Copy>(column: &'a [T], index: Option<&[u32]>) -> Cow<'a, [T]> {
    match index {
        None => Cow::Borrowed(column),
        Some(index) => Cow::Owned(index.iter().map(|&i| column[i as usize]).collect()),
    }
}

/// The row indices `0..keys.len()` ordered by `keys`, ties by index.
///
/// Many rows are sorted together with their keys, on the rayon pool: a sort
/// of indices alone reads the keys in random order, which for more rows than
/// the cache holds takes most of the time.
pub(crate) fn by_key(keys: &[f64]) -> Vec<u32> {
    const FEW: usize = 1 << 14;
    let rows = u32::try_from(keys.len()).expect("rows fit u32");
    let mut index: Vec<u32> = (0..rows).collect();
    if keys.len() <= FEW {
        sort_by_key(&mut index, |row| keys[row as usize]);
        return index;
    }
    let mut keyed: Vec<(u64, u32)> = index
        .par_iter()
        .map(|&row| (ascending_key(keys[row as usize]), row))
        .collect();
    keyed.par_sort_unstable();
    index
        .par_iter_mut()
        .zip(&keyed)
        .for_each(|(row, &(_, sorted))| *row = sorted);
    index
}

/// The distinct values of `codes`, ascending. A code's dense number is its
/// position here, which [`dense_index`] finds.
pub(crate) fn dense_of_present(codes: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut present: Vec<u32> = codes.into_iter().collect();
    present.sort_unstable();
    present.dedup();
    present
}

/// The position of `code` among the ascending `present` codes, or the number
/// of codes below it when it is absent.
pub(crate) fn dense_index(present: &[u32], code: u32) -> usize {
    present.partition_point(|&p| p < code)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ties_keep_the_order_of_the_rows_and_nan_sorts_last() {
        assert_eq!(by_key(&[2.0, 1.0, 2.0, f64::NAN, 1.0]), [1, 4, 0, 2, 3]);
        let mut items = [3_usize, 0, 2, 1];
        let key = [1.0, 0.0, 0.0, 0.0];
        sort_by_key(&mut items, |i| key[i]);
        assert_eq!(items, [1, 2, 3, 0]);
        let mut parallel = [3_usize, 0, 2, 1];
        par_sort_by_key(&mut parallel, |i| key[i]);
        assert_eq!(parallel, items);
    }

    #[test]
    fn many_rows_have_the_order_of_a_stable_sort() {
        let keys: Vec<f64> = (0..40_000_u64)
            .map(|i| ((i * 7919) % 1009) as f64 - 500.0)
            .collect();
        let mut stable: Vec<u32> = (0..40_000).collect();
        stable.sort_by(|&a, &b| keys[a as usize].total_cmp(&keys[b as usize]));
        assert_eq!(by_key(&keys), stable);
    }

    #[test]
    fn the_ascending_key_orders_as_total_cmp() {
        let values = [
            f64::NEG_INFINITY,
            -2.5,
            -f64::MIN_POSITIVE,
            -0.0,
            0.0,
            5e-324,
            1.0,
            f64::INFINITY,
            f64::NAN,
        ];
        for a in values {
            for b in values {
                assert_eq!(ascending_key(a).cmp(&ascending_key(b)), a.total_cmp(&b));
            }
        }
    }

    #[test]
    fn dense_numbers_follow_the_sorted_codes() {
        let present = dense_of_present([30, 7, 30, 12]);
        assert_eq!(present, [7, 12, 30]);
        assert_eq!(dense_index(&present, 12), 1);
        assert_eq!(dense_index(&present, 30), 2);
    }
}
