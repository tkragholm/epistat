//! The engine forms of [`timefix`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Apply the tie policy to the times of one data set.
///
/// `start` is `None` for right-censored data, where only `stop` is compared.
/// The result is `None` when nothing is tied, or when the policy changes
/// nothing, and the input stands. Otherwise it holds the full columns.
///
/// # Errors
///
/// An input error when the columns differ in length, a value is not finite,
/// the tolerance is negative or not finite, the sum of the absolute values
/// overflows, or a row whose start and stop differed ends with equal values.
#[expect(
    clippy::float_cmp,
    reason = "a row collapses when its two times become the same number"
)]
pub fn fix_times(
    start: Option<&[f64]>,
    stop: &[f64],
    policy: TimeFix,
) -> Result<Option<FixedTimes>> {
    let tolerance = match policy {
        TimeFix::Exact => 0.0,
        TimeFix::Aeq { tolerance } => {
            if !tolerance.is_finite() || tolerance < 0.0 {
                return Err(Error::options(format!(
                    "time tolerance must be finite and not negative, got {tolerance}"
                )));
            }
            tolerance
        }
    };
    if let Some(start) = start {
        check_lengths(&[("stop", stop.len()), ("start", start.len())])?;
        refuse_non_finite(start, "start")?;
    }
    refuse_non_finite(stop, "stop")?;
    if tolerance == 0.0 || cannot_tie(start, stop, tolerance) {
        return Ok(None);
    }

    let mut pooled: Vec<f64> = Vec::with_capacity(stop.len() * (1 + usize::from(start.is_some())));
    pooled.extend_from_slice(stop);
    if let Some(start) = start {
        pooled.extend_from_slice(start);
    }
    // `total_cmp` orders -0.0 before 0.0, and `dedup` then keeps -0.0, so the
    // sign of a zero in the output does not depend on the input order.
    pooled.sort_by(f64::total_cmp);
    pooled.dedup();
    let unique = pooled;
    if unique.len() < 2 {
        return Ok(None);
    }

    let total = epistat_stats::sum::exact(unique.iter().map(|v| v.abs()));
    if !total.is_finite() {
        return Err(Error::value(
            "times are too large to average; rescale them before estimating",
        ));
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "the count of unique times is far below 2^53"
    )]
    let mean = total / unique.len() as f64;

    let mut cuts: Vec<f64> = vec![unique[0]];
    let mut any_tied = false;
    for pair in unique.windows(2) {
        let dy = pair[1] - pair[0];
        if dy <= tolerance || dy / mean <= tolerance {
            any_tied = true;
        } else {
            cuts.push(pair[1]);
        }
    }
    if !any_tied {
        return Ok(None);
    }

    let map = |values: &[f64]| -> Vec<f64> {
        values
            .par_iter()
            .map(|&v| cuts[cuts.partition_point(|&c| c <= v) - 1])
            .collect()
    };
    let new_stop = map(stop);
    let new_start = start.map(map);
    if let (Some(old), Some(new)) = (start, new_start.as_deref()) {
        let collapsed = old
            .iter()
            .zip(stop)
            .zip(new.iter().zip(&new_stop))
            .any(|((&a, &b), (&na, &nb))| na == nb && a != b);
        if collapsed {
            return Err(Error::value(
                "an interval has effective length 0 after times equal up to rounding \
                 error are made equal",
            ));
        }
    }
    Ok(Some(FixedTimes {
        start: new_start,
        stop: new_stop,
    }))
}
