//! The engine forms of [`condense`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Settings of [`apply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CondenseOptions {
    /// Merge a row that ended in an event into the next row, as R does. When
    /// `false`, only rows without an event are merged into their successor.
    pub merge_over_events: bool,
}

/// Merge the adjacent rows of one subject that have the same key.
///
/// `data` needs a start column and an id column. `key` has one value per row.
///
/// # Errors
///
/// An input error when `data` has no start column or no id, or `key` has
/// the wrong length.
#[expect(
    clippy::float_cmp,
    reason = "a row continues the one before only at exactly its stop"
)]
pub fn apply(data: &SurvData<'_>, key: &[u64], options: &CondenseOptions) -> Result<Condensed> {
    let id = data
        .id()
        .ok_or_else(|| Error::missing("condense needs an id column"))?;
    let data = data.followup();
    let n = data.len();
    check_lengths(&[("status", n), ("key", key.len())])?;
    let start = data
        .start()
        .ok_or_else(|| Error::missing("condense needs a start column"))?;
    let stop = data.stop();
    let status = data.status();

    check_row_count(n)?;
    let mut order: Vec<u32> = (0..n).map(order_index).collect();
    order.par_sort_unstable_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        id[a]
            .cmp(&id[b])
            .then(stop[a].total_cmp(&stop[b]))
            .then(a.cmp(&b))
    });

    let mut new_start = start.to_vec();
    let mut dropped = vec![false; n];
    for w in order.windows(2) {
        let (i, j) = (w[0] as usize, w[1] as usize);
        if id[i] == id[j]
            && key[i] == key[j]
            && start[j] == stop[i]
            && (options.merge_over_events || status[i] == 0)
        {
            dropped[i] = true;
            new_start[j] = new_start[i];
        }
    }
    let kept = n - dropped.iter().filter(|&&d| d).count();
    let mut out = Condensed {
        start: Vec::with_capacity(kept),
        stop: Vec::with_capacity(kept),
        status: Vec::with_capacity(kept),
        row: Vec::with_capacity(kept),
    };
    for i in (0..n).filter(|&i| !dropped[i]) {
        out.start.push(new_start[i]);
        out.stop.push(stop[i]);
        out.status.push(status[i]);
        out.row.push(order_index(i));
    }
    Ok(out)
}
