//! The engine forms of [`recalibration`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;
use epistat_kernels::math;

/// What [`smoothed_curve`] takes besides the data, the predictions and the
/// time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmoothOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the data first. `Exact`: `Score` applies none.
    pub timefix: TimeFix,
    /// The event of interest, a code of the status. It may be left `None`
    /// only when the status has one event code; with several the choice is
    /// the caller's, where `Score` takes the first cause.
    pub cause: Option<u32>,
    /// The size of the neighbourhoods. It has no default.
    pub bandwidth: Bandwidth,
    /// Round the predictions to this many decimals before smoothing, as
    /// `round` of `plotCalibration`, which is 2. `None` leaves them as they
    /// are. Not used when the bandwidth is at least 1.
    pub rounding: Option<i32>,
}

/// The calibration curve of predicted risk by nearest-neighbour smoothing of
/// pseudo-values, as `plotCalibration(method = "nne")` with pseudo-values.
///
/// `risk` has one value per row of the data: the predicted probability of the
/// event of interest by the horizon.
///
/// # Errors
///
/// An input error when the data is interval-censored, has a start column, a
/// cluster, id or stratum column or a weight other than 0 and 1, has no row of
/// positive weight, or `cause` is outside the event codes; when the horizon
/// is given in a unit or is after the last observed time; when `risk` has another length than
/// the data or a value outside `[0, 1]`; when the bandwidth is not positive
/// and finite; and when fewer than two rows are used.
pub fn smoothed_curve(
    data: &SurvData<'_>,
    risk: &[f64],
    horizon: impl Into<Horizon>,
    opts: &SmoothOptions,
) -> Result<SmoothedCurve> {
    let time = crate::check::horizon_time(horizon.into(), None)?;
    let (rows, y) = pseudo_risk(data, time, opts.timefix, opts.cause)?;
    let n = rows.len();
    if n < 2 {
        return Err(Error::no_information(
            "at least two rows are needed to smooth",
        ));
    }
    check_risk(risk, data.n_rows(), false)?;
    let nf = n as f64;
    let bandwidth = match opts.bandwidth {
        Bandwidth::Fixed(b) => b,
        Bandwidth::Smooth => math::pow(nf, -0.25),
    };
    if !(bandwidth.is_finite() && bandwidth > 0.0) {
        return Err(Error::options("the bandwidth must be positive and finite"));
    }
    let mut p: Vec<f64> = rows.iter().map(|&r| risk[r as usize]).collect();
    if bandwidth >= 1.0 {
        let mean_p = epistat_stats::sum::compensated(p.iter().copied()) / nf;
        let mean_y = epistat_stats::sum::compensated(y.iter().copied()) / nf;
        return Ok(SmoothedCurve {
            time,
            bandwidth,
            points: vec![SmoothedPoint {
                predicted: mean_p,
                observed: mean_y,
                n_neighbours: n,
            }],
            n_rows: data.n_rows(),
            n_used: n,
        });
    }
    if let Some(digits) = opts.rounding {
        for v in &mut p {
            *v = round_like_r(*v, digits);
        }
    }
    // Positions in ascending order of the prediction, ties by row.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]).then(a.cmp(&b)));
    // Per sorted position: the end (1-based count) and size of its tie group.
    let mut group_end = vec![0usize; n];
    let mut group_size = vec![0usize; n];
    let mut ends: Vec<usize> = Vec::new();
    let mut start = 0;
    while start < n {
        let mut end = start;
        while end < n && p[order[end]] == p[order[start]] {
            end += 1;
        }
        for k in start..end {
            group_end[k] = end;
            group_size[k] = end - start;
        }
        ends.push(end);
        start = end;
    }
    let radius = floor_to_usize(bandwidth * nf);
    let mut points = Vec::with_capacity(ends.len());
    for &c in &ends {
        // Positions are 1-based, as in the definition.
        let first = match c.saturating_sub(radius) {
            0 => 1,
            from => group_end[from - 1] - group_size[from - 1] + 1,
        };
        let last = if c + radius > n {
            n
        } else if group_end[c + radius - 1] > c + radius {
            group_end[c + radius - 1] - group_size[c + radius - 1]
        } else {
            c + radius
        };
        if last < first {
            return Err(Error::internal("an empty neighbourhood"));
        }
        let mut members: Vec<usize> = order[first - 1..last].to_vec();
        members.sort_unstable();
        let mean =
            epistat_stats::sum::compensated(members.iter().map(|&i| y[i])) / members.len() as f64;
        points.push(SmoothedPoint {
            predicted: p[order[c - 1]],
            observed: mean,
            n_neighbours: members.len(),
        });
    }
    Ok(SmoothedCurve {
        time,
        bandwidth,
        points,
        n_rows: data.n_rows(),
        n_used: n,
    })
}

/// What [`slope_intercept`] takes besides the data, the predictions and the
/// time.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecalibrationOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the data first. `Exact`.
    pub timefix: TimeFix,
    /// The event of interest, a code of the status. It may be left `None`
    /// only when the status has one event code; with several the choice is
    /// the caller's, where `Score` takes the first cause.
    pub cause: Option<u32>,
    /// The scale. It has no default.
    pub scale: RecalibrationScale,
    /// A step of Fisher scoring smaller than this, relative to the larger of 1
    /// and the largest coefficient, ends the iteration: `1e-8`, the tolerance of
    /// `glm.control`.
    pub tolerance: f64,
    /// The most steps taken: 25.
    pub max_iterations: usize,
}

/// The calibration intercept and slope of the predicted risks by `time`, by
/// regression of their pseudo-values on the predictions. See the module
/// documentation.
///
/// # Errors
///
/// As [`smoothed_curve`], except that `risk` must lie strictly between 0 and 1,
/// and in addition when the mean of the pseudo-values is outside the range of
/// the link so that there is no start, the predictions are all equal, or the
/// iteration leaves the range of the link.
pub fn slope_intercept(
    data: &SurvData<'_>,
    risk: &[f64],
    horizon: impl Into<Horizon>,
    opts: &RecalibrationOptions,
) -> Result<Recalibration> {
    let time = crate::check::horizon_time(horizon.into(), None)?;
    let (rows, y) = pseudo_risk(data, time, opts.timefix, opts.cause)?;
    let n = rows.len();
    check_risk(risk, data.n_rows(), true)?;
    if !(opts.tolerance.is_finite() && opts.tolerance > 0.0) {
        return Err(Error::options("the tolerance must be positive and finite"));
    }
    if opts.max_iterations == 0 {
        return Err(Error::options("at least one iteration must be allowed"));
    }
    let link = opts.scale.link();
    let x = Mat::from_fn(n, 2, |i, j| {
        if j == 0 {
            1.0
        } else {
            link.link(risk[rows[i] as usize])
        }
    });
    let fit = gee(&x, &y, link, opts)?;
    Ok(Recalibration {
        time,
        intercept: fit.beta[0],
        slope: fit.beta[1],
        covariance: fit.covariance,
        information: fit.information,
        information_condition: fit.condition,
        scale: opts.scale,
        n_rows: data.n_rows(),
        n_used: n,
        converged: fit.converged,
        iterations: fit.iterations,
    })
}
