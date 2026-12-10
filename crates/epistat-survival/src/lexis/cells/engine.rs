//! The engine forms of [`cells`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// A categorical key: the level of every piece.
#[derive(Debug, Clone, Copy)]
pub struct CellKey<'a> {
    /// The level of each piece, in `0..levels`.
    pub codes: &'a [u32],
    /// The number of levels, at least 1.
    pub levels: usize,
}

/// Sum `length` and `events` over the cells of `keys`.
///
/// # Errors
///
/// An input error when a key or a column has the wrong length, a key has no
/// levels or a code outside its levels, a length or an event count is not
/// finite or is negative, or the number of possible cells does not fit a
/// `u64`.
pub fn aggregate(keys: &[CellKey<'_>], length: &[f64], events: &[f64]) -> Result<Cells> {
    let n = length.len();
    check::same_length("events", n, events.len())?;
    check::weights("length", length)?;
    check::weights("events", events)?;
    let mut strides = Vec::with_capacity(keys.len());
    let mut possible = 1_usize;
    for (k, key) in keys.iter().enumerate() {
        if key.codes.len() != n {
            return Err(InputError::Length {
                what: "keys",
                expected: n,
                found: key.codes.len(),
            }
            .into());
        }
        if key.levels == 0 {
            return Err(Error::value(format!("key {k} has no levels")));
        }
        if let Some(i) = key
            .codes
            .iter()
            .position(|&c| usize::try_from(c).map_or(true, |c| c >= key.levels))
        {
            return Err(Error::out_of_range(format!(
                "key {k}: the code {} of piece {i} is not below its {} levels",
                key.codes[i], key.levels
            )));
        }
        strides.push(possible);
        possible = possible.checked_mul(key.levels).ok_or_else(|| {
            Error::out_of_range("the number of possible cells does not fit a usize")
        })?;
    }
    let combined = |i: usize| -> usize {
        keys.iter()
            .zip(&strides)
            .map(|(key, &stride)| key.codes[i] as usize * stride)
            .sum()
    };

    let mut ids: Vec<usize> = Vec::new();
    let mut sum_length: Vec<f64> = Vec::new();
    let mut sum_events: Vec<f64> = Vec::new();
    let mut count: Vec<u64> = Vec::new();
    if possible <= n {
        let size = possible;
        let mut l = vec![0.0; size];
        let mut e = vec![0.0; size];
        let mut c = vec![0_u64; size];
        for i in 0..n {
            let cell = combined(i);
            l[cell] += length[i];
            e[cell] += events[i];
            c[cell] += 1;
        }
        for cell in 0..size {
            if c[cell] > 0 {
                ids.push(cell);
                sum_length.push(l[cell]);
                sum_events.push(e[cell]);
                count.push(c[cell]);
            }
        }
    } else {
        let mut order: Vec<(usize, usize)> = (0..n).map(|i| (combined(i), i)).collect();
        order.par_sort_unstable();
        let mut at = 0;
        while at < order.len() {
            let id = order[at].0;
            let (mut l, mut e, mut c) = (0.0, 0.0, 0_u64);
            while at < order.len() && order[at].0 == id {
                let i = order[at].1;
                l += length[i];
                e += events[i];
                c += 1;
                at += 1;
            }
            ids.push(id);
            sum_length.push(l);
            sum_events.push(e);
            count.push(c);
        }
    }
    let levels: Vec<usize> = keys.iter().map(|k| k.levels).collect();
    Ok(finish(
        &levels, &strides, &ids, sum_length, sum_events, count, n,
    ))
}
