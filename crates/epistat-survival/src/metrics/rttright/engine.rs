//! The engine forms of [`rttright`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`estimate`] takes besides the data and the times.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RttrightOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the data first. The default is that of `survival::aeqSurv`,
    /// which `rttright` applies (`timefix = TRUE`).
    pub timefix: TimeFix,
    /// Divide the case weights of each stratum by their total, so that the
    /// weights of a stratum sum to 1 (`renorm = TRUE`, as in `rttright`).
    pub renorm: bool,
}

/// Redistribute-to-the-right weights at `times`, or at the end of follow-up
/// when `times` is `None`, as `rttright(times = )`. See the module
/// documentation for the definition.
///
/// # Errors
///
/// An input error when the data is interval-censored, when a time is not
/// finite, when `timefix` is refused as for [`SurvData::with_timefix`], or when
/// a stratum with positive weights has a total weight that overflows. With a
/// start column also when there is no id column or an `istate` column, when the
/// rows of a subject overlap, have a gap, or have an event before the last row,
/// when subjects do not start at one time, when a subject has several case
/// weights or strata, or when a reporting time is not after the start.
pub fn estimate(
    data: &SurvData<'_>,
    times: Option<&[f64]>,
    opts: &RttrightOptions,
) -> Result<RttrightWeights> {
    if let Some(position) = times.and_then(|t| t.iter().position(|v| !v.is_finite())) {
        return Err(Error::from(InputError::NotFinite {
            what: "times",
            row: position,
            column: None,
        }));
    }
    if times.is_some_and(<[f64]>::is_empty) {
        return Err(Error::from(InputError::Empty { what: "times" }));
    }
    let data = data.clone().with_timefix(opts.timefix)?;
    let surv = data.followup();
    if surv.start().is_some() {
        return counting(&data, times, opts);
    }
    let n = data.n_rows();
    let stop = surv.stop();
    let status = surv.status();
    let case_weight = data.weight();
    let n_columns = times.map_or(1, <[f64]>::len);
    let mut weights = Mat::<f64>::zeros(n, n_columns);

    let n_strata = data.n_strata().max(1);
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); n_strata];
    for row in data.used_rows() {
        let s = data.stratum().map_or(0, |s| s[row as usize] as usize);
        members[s].push(row);
    }
    for rows in &mut members {
        rows.sort_unstable_by(|&a, &b| {
            stop[a as usize]
                .total_cmp(&stop[b as usize])
                .then(a.cmp(&b))
        });
    }
    for rows in &members {
        if rows.is_empty() {
            continue;
        }
        let time: Vec<f64> = rows.iter().map(|&r| stop[r as usize]).collect();
        let censored: Vec<bool> = rows.iter().map(|&r| status[r as usize] == 0).collect();
        let mut w: Vec<f64> = rows
            .iter()
            .map(|&r| case_weight.map_or(1.0, |c| c[r as usize]))
            .collect();
        if opts.renorm {
            let total: f64 = w.iter().sum();
            if !total.is_finite() {
                return Err(Error::value(
                    "the case weights of a stratum sum to more than a double can hold",
                ));
            }
            for value in &mut w {
                *value /= total;
            }
        }
        let g = CensoringKm::new(&time, &censored, &w, true);
        for (position, &row) in rows.iter().enumerate() {
            let r = row as usize;
            let event = !censored[position];
            let g_row = g.before(time[position]);
            match times {
                None => {
                    if event {
                        weights[(r, 0)] = w[position] / g_row;
                    }
                }
                Some(times) => {
                    for (j, &t) in times.iter().enumerate() {
                        let g_t = g.before(t);
                        weights[(r, j)] = if event {
                            w[position] / g_row.max(g_t)
                        } else if time[position] >= t {
                            w[position] / g_t
                        } else {
                            0.0
                        };
                    }
                }
            }
        }
    }
    Ok(RttrightWeights {
        weights: epistat_linalg::convert::to_matrix(weights.as_ref())?,
        n_rows: n,
        n_used: data.n_used(),
    })
}
