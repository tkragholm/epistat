//! The engine forms of [`pyears`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`estimate`] does besides the data and the table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PyearsOptions {
    /// Person-time and the time off the table are divided by this, for
    /// instance 365.25 for follow-up in days and a table in years. Finite and
    /// positive. The default is 1, no rescaling. R's default is 365.25.
    pub scale: f64,
    /// The status code that counts as an event. `None` is allowed only when
    /// `n_codes` is 1, which makes status 1 the event.
    pub cause: Option<u32>,
    /// How near-equal times are treated. The default is exact times, as R's
    /// `pyears` has no tie rule; [`TimeFix::default`] gives `survival`'s
    /// `aeqSurv` rule for callers who want near-ties merged.
    pub timefix: TimeFix,
}

/// Person-time, counts and events for the cells of `dims`.
///
/// Every dimension is as long as `data` has rows. Rows of weight 0 are not
/// used. The tie rule of `opts` is applied to the times first.
///
/// # Errors
///
/// An input error when a dimension has the wrong length, a factor code is
/// not below its number of levels, the cuts are fewer than two, not finite or
/// decreasing, a value used is not finite, the table has too many cells to
/// index, the scale is not finite and positive, the cause is missing with
/// several event codes or outside them, a row has a negative stop with no
/// start column, or the tie rule fails, see [`SurvData::with_timefix`].
pub fn estimate(
    data: &SurvData<'_>,
    dims: &[Dimension<'_>],
    opts: &PyearsOptions,
) -> Result<PyearsTable> {
    let Layout {
        data,
        code,
        sizes,
        cells,
        mut cursor,
    } = Layout::new(data, dims, opts, true)?;
    let mut person_time = vec![0.0; cells];
    let mut count = vec![0_u64; cells];
    let mut events = vec![0.0; cells];
    let mut offtable = 0.0;
    let n_rows = data.n_rows();
    {
        let surv = data.followup();
        let status = surv.status();
        let weight = data.weight();
        let weight_of = |i: usize| weight.map_or(1.0, |w| w[i]);
        cursor.walk(
            &data,
            &mut |i, cell, length| {
                let w = weight_of(i);
                match cell {
                    Some(cell) => {
                        person_time[cell] += length * w;
                        count[cell] += 1;
                    }
                    None => offtable += length * w,
                }
            },
            &mut |i, last| {
                if status[i] == code
                    && let Some(cell) = last
                {
                    events[cell] += weight_of(i);
                }
            },
        );
    }
    for value in &mut person_time {
        *value /= opts.scale;
    }
    Ok(PyearsTable {
        dims: sizes,
        person_time,
        n: count,
        events,
        offtable: offtable / opts.scale,
        n_rows,
        n_used: data.n_used(),
        labels: Vec::new(),
    })
}
