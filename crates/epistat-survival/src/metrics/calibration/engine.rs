//! The engine forms of [`calibration`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`estimate`] takes besides the data, the predictions and the time.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the data first. `Exact`: `plotCalibration` applies none.
    pub timefix: TimeFix,
    /// The event of interest, a code of the status. It may be left `None`
    /// only when the status has one event code; with several the choice is
    /// the caller's, where `Score` takes the first cause.
    pub cause: Option<u32>,
    /// How the groups are formed. Without a default: the number of groups has
    /// no principled value.
    pub groups: Groups,
}

/// Predicted and observed risk by `horizon` in groups of `risk`.
///
/// `risk` has one value per row of the data: the predicted probability of the
/// event of interest by the horizon.
///
/// # Errors
///
/// An input error when the data is interval-censored, has a start column or
/// a weight other than 0 and 1, has no row of positive weight, or `cause` is
/// outside the event codes; when the horizon is given in a unit; when `risk` has another
/// length than the data or a value outside $[0, 1]$; when the number of
/// groups is 0, or the breaks are not finite or do not cover every prediction.
pub fn estimate(
    data: &SurvData<'_>,
    risk: &[f64],
    horizon: impl Into<Horizon>,
    opts: &CalibrationOptions,
) -> Result<CalibrationGroups> {
    let sorted = sort_rows(data, opts.timefix, opts.cause)?;
    let time = crate::check::horizon_time(horizon.into(), None)?;
    if risk.len() != sorted.n_rows {
        if risk.is_empty() {
            return Err(Error::from(InputError::Empty { what: "risk" }));
        }
        return Err(Error::from(InputError::Length {
            what: "risk",
            expected: sorted.n_rows,
            found: risk.len(),
        }));
    }
    if let Some(position) = risk.iter().position(|p| !(0.0..=1.0).contains(p)) {
        if !risk[position].is_finite() {
            return Err(Error::from(InputError::NotFinite {
                what: "risk",
                row: position,
                column: None,
            }));
        }
        return Err(Error::value(format!(
            "risk: row {position} is {}, which is not a probability",
            risk[position]
        )));
    }
    let n = sorted.n();
    let p: Vec<f64> = sorted.row.iter().map(|&r| risk[r as usize]).collect();

    let cut = match &opts.groups {
        &Groups::Quantiles(q) => {
            if q == 0 {
                return Err(Error::options("the number of groups must be at least 1"));
            }
            Cut::at_quantiles(&p, q)
                .ok_or_else(|| Error::no_information("no predicted risk to cut into groups"))?
        }
        Groups::Breaks(b) => {
            if let Some(position) = b.iter().position(|v| !v.is_finite()) {
                return Err(Error::from(InputError::NotFinite {
                    what: "breaks",
                    row: position,
                    column: None,
                }));
            }
            let cut = Cut::at_points(&p, b);
            if !cut.covers() || cut.points().is_empty() {
                return Err(Error::options(
                    "the breaks must cover every predicted risk, from the smallest to the largest",
                ));
            }
            cut
        }
    };
    let n_groups = cut.len();
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); n_groups];
    for (pos, &value) in p.iter().enumerate() {
        // The cut points cover every risk: those of the quantiles by
        // construction, the breaks by the check above.
        let g = cut.group(value).ok_or_else(|| {
            Error::value(format!("risk: row {pos} is {value}, outside the groups"))
        })?;
        members[g].push(pos);
    }
    let mut groups = Vec::new();
    for (g, rows) in members.iter().enumerate() {
        if rows.is_empty() {
            continue;
        }
        let predicted =
            epistat_stats::sum::compensated(rows.iter().map(|&pos| p[pos])) / rows.len() as f64;
        let time_g: Vec<f64> = rows.iter().map(|&pos| sorted.time[pos]).collect();
        let kind_g: Vec<_> = rows.iter().map(|&pos| sorted.kind[pos]).collect();
        let observed =
            (time <= time_g[time_g.len() - 1]).then(|| marginal_risk(&time_g, &kind_g, &[time])[0]);
        let (lower, upper) = cut.bounds(g);
        groups.push(RiskGroup {
            lower,
            upper,
            n: rows.len(),
            predicted,
            observed,
        });
    }
    Ok(CalibrationGroups {
        time,
        breaks: if cut.by_value() {
            Vec::new()
        } else {
            cut.points().to_vec()
        },
        groups,
        n_rows: sorted.n_rows,
        n_used: n,
        diagnostics: epistat_core::Diagnostics::default(),
    })
}
