//! The engine forms of [`brier`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`estimate`] takes besides the data, the predictions and the times.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BrierOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the data first. The default is that of `survival::aeqSurv`.
    pub timefix: TimeFix,
    /// How a censoring time tied with an event time is ordered, `ties` of
    /// `brier`.
    pub ties: CensoringTies,
}

/// The distinct event times of the rows of positive weight after the tie rule,
/// ascending: the times `brier` reports at when none are given.
///
/// # Errors
///
/// An input error as for [`SurvData::with_timefix`] and
/// [`SurvData::followup`].
pub fn event_times(data: &SurvData<'_>, timefix: TimeFix) -> Result<Vec<f64>> {
    let data = data.clone().with_timefix(timefix)?;
    let surv = data.followup();
    let mut times: Vec<f64> = data
        .used_rows()
        .filter(|&r| surv.status()[r as usize] != 0)
        .map(|r| surv.stop()[r as usize])
        .collect();
    times.sort_by(f64::total_cmp);
    times.dedup();
    Ok(times)
}

/// The Brier score at `times`. `predicted` has one row per row of the data and
/// one column per time, the probability of the event by that time.
///
/// # Errors
///
/// An input error when the data is interval-censored, has more than one
/// event code, has fewer than two distinct times, or has a start column without
/// an id column, with a subject on several rows or with subjects starting at
/// different times; when
/// `times` is empty or has a value that is not finite; when `predicted` has
/// another shape than rows by times or a value outside `[0, 1]`; or when
/// `timefix` is refused as for [`SurvData::with_timefix`].
pub fn estimate(
    data: &SurvData<'_>,
    predicted: MatRef<'_, f64>,
    times: &[f64],
    opts: &BrierOptions,
) -> Result<BrierScore> {
    if times.is_empty() {
        return Err(Error::from(InputError::Empty { what: "times" }));
    }
    if let Some(position) = times.iter().position(|t| !t.is_finite()) {
        return Err(Error::from(InputError::NotFinite {
            what: "times",
            row: position,
            column: None,
        }));
    }
    let data = data.clone().with_timefix(opts.timefix)?;
    let surv = data.followup();
    check_common_start(&data)?;
    if surv.n_codes() != 1 {
        return Err(Error::not_applicable(format!(
            "status has {} event codes, and the Brier score takes one; pass one cause as 0 and 1",
            surv.n_codes()
        )));
    }
    let n = data.n_rows();
    check_shape("predicted", predicted, n, times.len())?;
    for j in 0..times.len() {
        for i in 0..n {
            let p = predicted[(i, j)];
            if !p.is_finite() {
                return Err(Error::from(InputError::NotFinite {
                    what: "predicted",
                    row: i,
                    column: Some(j),
                }));
            }
            if !(0.0..=1.0).contains(&p) {
                return Err(Error::value(format!(
                    "predicted: row {i}, column {j} is {p}, which is not a probability"
                )));
            }
        }
    }

    let stop = surv.stop();
    let status = surv.status();
    let mut unique = stop.to_vec();
    unique.sort_by(f64::total_cmp);
    unique.dedup();
    if unique.len() < 2 {
        return Err(Error::no_information(
            "the follow-up times take one value, so no gap between them exists",
        ));
    }
    let min_gap = unique
        .windows(2)
        .map(|w| w[1] - w[0])
        .fold(f64::INFINITY, f64::min);

    let rows: Vec<u32> = data.used_rows().collect();
    let case_weight: Vec<f64> = rows
        .iter()
        .map(|&r| data.weight().map_or(1.0, |w| w[r as usize]))
        .collect();
    let total: f64 = case_weight.iter().sum();
    if !total.is_finite() {
        return Err(Error::value(
            "the case weights sum to more than a double can hold",
        ));
    }
    let w: Vec<f64> = case_weight.iter().map(|&c| c / total).collect();
    // The times the censoring distribution sees.
    let dtime: Vec<f64> = rows
        .iter()
        .map(|&r| {
            let t = stop[r as usize];
            if opts.ties == CensoringTies::Shift && status[r as usize] == 0 {
                t + min_gap / 2.0
            } else {
                t
            }
        })
        .collect();
    let event: Vec<bool> = rows.iter().map(|&r| status[r as usize] != 0).collect();

    let mut order: Vec<usize> = (0..rows.len()).collect();
    sort_by_key(&mut order, |i| dtime[i]);
    let s_time: Vec<f64> = order.iter().map(|&i| dtime[i]).collect();
    let s_cens: Vec<bool> = order.iter().map(|&i| !event[i]).collect();
    let s_weight: Vec<f64> = order.iter().map(|&i| w[i]).collect();
    let g = CensoringKm::new(&s_time, &s_cens, &s_weight, false);

    // The Kaplan-Meier model is estimated on the times as they are.
    let mut by_stop: Vec<usize> = (0..rows.len()).collect();
    by_stop.sort_unstable_by(|&a, &b| {
        stop[rows[a] as usize]
            .total_cmp(&stop[rows[b] as usize])
            .then(a.cmp(&b))
    });
    let k_time: Vec<f64> = by_stop.iter().map(|&i| stop[rows[i] as usize]).collect();
    let k_event: Vec<bool> = by_stop.iter().map(|&i| event[i]).collect();
    let k_weight: Vec<f64> = by_stop.iter().map(|&i| w[i]).collect();
    let p0 = km_risk(&k_time, &k_event, &k_weight, times);

    let columns: Vec<(f64, f64, f64)> = times
        .par_iter()
        .enumerate()
        .map(|(j, &t)| {
            let (mut sum_v, mut sum_v2, mut sum0, mut sum1) = (0.0, 0.0, 0.0, 0.0);
            for (i, &row) in rows.iter().enumerate() {
                let d = if event[i] { 1.0 } else { 0.0 };
                let v = if dtime[i] < t && !event[i] {
                    0.0
                } else {
                    w[i] / g.at(dtime[i].min(t))
                };
                let p1 = predicted[(row as usize, j)];
                let (e0, e1) = if dtime[i] > t {
                    (p0[j] * p0[j], p1 * p1)
                } else {
                    ((d - p0[j]) * (d - p0[j]), (d - p1) * (d - p1))
                };
                sum_v += v;
                sum_v2 += v * v;
                sum0 += v * e0;
                sum1 += v * e1;
            }
            (sum0 / sum_v, sum1 / sum_v, 1.0 / sum_v2)
        })
        .collect();

    let null_brier: Vec<f64> = columns.iter().map(|c| c.0).collect();
    let brier: Vec<f64> = columns.iter().map(|c| c.1).collect();
    let rsquared = brier
        .iter()
        .zip(&null_brier)
        .map(|(&b, &b0)| (b0 > 0.0).then(|| 1.0 - b / b0))
        .collect();
    Ok(BrierScore {
        times: times.to_vec(),
        brier,
        null_brier,
        rsquared,
        p0,
        eff_n: columns.iter().map(|c| c.2).collect(),
        n_rows: n,
        n_used: data.n_used(),
        diagnostics: epistat_core::Diagnostics::default(),
    })
}
