//! The engine forms of [`split`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Settings of [`expand`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitOptions {
    /// The start of every row when the data has no start column, finite and
    /// below every stop. Not used when the data has a start column.
    pub zero: f64,
    /// The tie rule applied to the times and the cut points together.
    pub timefix: TimeFix,
}

/// Cut the follow-up of `data` at the times in `cuts`.
///
/// The cut points may be in any order and may repeat. An empty `cuts` returns
/// the rows unchanged.
///
/// # Errors
///
/// An input error when a cut point is not finite, when the tie rule fails
/// (see [`crate::timefix::fix_times`]), when `zero` is not finite, or when the
/// data has no start column and a stop is not above `zero`.
pub fn expand(data: &SurvData<'_>, cuts: &[f64], options: &SplitOptions) -> Result<Split> {
    let data = data.followup();
    refuse_non_finite(cuts, "cuts")?;
    if !options.zero.is_finite() {
        return Err(Error::options("zero must be finite"));
    }
    let n = data.len();
    let mut cut = cuts.to_vec();
    cut.sort_unstable_by(f64::total_cmp);
    cut.dedup();

    let mut start: Vec<f64>;
    let stop: Vec<f64>;
    let fixed = pooled_fix(data, &cut, options.timefix)?;
    if let Some((cut_fixed, start_fixed, stop_fixed)) = fixed {
        cut = cut_fixed;
        cut.sort_unstable_by(f64::total_cmp);
        cut.dedup();
        start = start_fixed;
        stop = stop_fixed;
    } else {
        start = data.start().map_or_default(<[f64]>::to_vec);
        stop = data.stop().to_vec();
    }
    if data.start().is_none() {
        if let Some(i) = stop.iter().position(|&s| s <= options.zero) {
            return Err(Error::value(format!(
                "zero must be less than every stop, but row {i} stops at {}",
                stop[i]
            )));
        }
        start = vec![options.zero; n];
    }
    let status = data.status();

    // Cuts at or before the start, cuts before the stop.
    let before = |t: f64, strict: bool| {
        if strict {
            cut.partition_point(|&c| c < t)
        } else {
            cut.partition_point(|&c| c <= t)
        }
    };
    let mut total = n;
    for i in 0..n {
        total += before(stop[i], true) - before(start[i], false);
    }
    let mut out = Split {
        start: Vec::with_capacity(total),
        stop: Vec::with_capacity(total),
        status: Vec::with_capacity(total),
        row: Vec::with_capacity(total),
        episode: Vec::with_capacity(total),
        ends_at_cut: Vec::with_capacity(total),
        cuts: Vec::new(),
    };
    for i in 0..n {
        let lo = before(start[i], false);
        let hi = before(stop[i], true);
        let row = u32::try_from(i).map_err(|_| too_large("rows", n))?;
        for p in lo..=hi {
            let last = p == hi;
            out.start.push(if p == lo { start[i] } else { cut[p - 1] });
            out.stop.push(if last { stop[i] } else { cut[p] });
            out.status.push(if last { status[i] } else { 0 });
            out.row.push(row);
            // `p` cuts are at or before the start of this piece.
            out.episode
                .push(u32::try_from(p + 1).map_err(|_| too_large("cuts", cut.len()))?);
            out.ends_at_cut.push(!last);
        }
    }
    debug_assert_eq!(out.stop.len(), total);
    out.cuts = cut;
    Ok(out)
}
