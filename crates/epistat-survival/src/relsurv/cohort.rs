//! The expected survival of a cohort: Ederer I, Hakulinen and the conditional
//! (Ederer II) curve.

#![expect(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "times are compared with the values they were copied from, and counts of rows are far below 2^53"
)]

use epistat_core::{InputError, check};

use super::ExpectedHazard;
use super::expected::Pieces;
use crate::check::{check_ascending, refuse_non_finite};
use crate::error::{Error, Result};
use crate::par;
use crate::surv::SurvData;

pub(crate) mod engine;
pub(crate) use engine::*;
use epistat_kernels::math;

const BLOCK: usize = 1024;
const WAVE: usize = 64;
/// The most pairs of a person in the set and a time point a sweep visits.
pub(crate) const SWEEP_LIMIT: f64 = 3e8;

/// The expected survival of one stratum at the times asked for.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ExpectedCurve {
    pub(crate) stratum: u32,
    pub(crate) times: Vec<f64>,
    pub(crate) survival: Vec<Option<f64>>,
    pub(crate) n: Vec<usize>,
}

impl ExpectedCurve {
    /// The caller's code of the stratum, 0 when the data has no strata.
    #[must_use]
    pub const fn stratum(&self) -> u32 {
        self.stratum
    }

    /// The times asked for.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The expected survival at each time, `None` when no row is in the set
    /// that defines it: no one at risk for the conditional curve, no one with
    /// that much potential follow-up for Hakulinen's.
    #[must_use]
    pub fn survival(&self) -> &[Option<f64>] {
        &self.survival
    }

    /// The number of rows in the set at each time: every row for Ederer I,
    /// the rows with at least that much potential follow-up for Hakulinen,
    /// the rows at risk for the conditional curve.
    #[must_use]
    pub fn n(&self) -> &[usize] {
        &self.n
    }
}

/// The caller's code of dense stratum `dense` of `data`, 0 without strata.
#[expect(
    clippy::cast_possible_truncation,
    reason = "dense strata are counted in u32"
)]
pub(crate) fn stratum_code(data: &SurvData<'_>, dense: usize) -> u32 {
    data.stratum_levels()
        .and_then(|levels| levels.code(dense))
        .unwrap_or(dense as u32)
}

/// The rows of `data` that are used, by stratum, with the checks shared by
/// the estimators of the cohort.
pub(crate) fn rows_by_stratum(
    data: &SurvData<'_>,
    expected: &ExpectedHazard,
) -> Result<Vec<Vec<usize>>> {
    if expected.n_rows() != data.n_rows() {
        return Err(Error::mismatch(format!(
            "the expected hazards are for {} rows and the data has {}",
            expected.n_rows(),
            data.n_rows()
        )));
    }
    if let Some(w) = data.weight()
        && w.iter().any(|&v| v != 0.0 && v != 1.0)
    {
        return Err(Error::value(
            "the expected survival takes weights of 0 and 1 only, which select rows",
        ));
    }
    let surv = data.followup();
    let (start, stop) = (surv.start(), surv.stop());
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); data.n_strata().max(1)];
    for row in data.used_rows() {
        let i = row as usize;
        if start.is_some_and(|s| s[i] < 0.0) {
            return Err(Error::value(format!("row {i} has a negative entry time")));
        }
        if expected.horizon(i) < stop[i] {
            return Err(Error::value(format!(
                "the expected hazard of row {i} ends at {} before its follow-up at {}",
                expected.horizon(i),
                stop[i]
            )));
        }
        let g = data.stratum().map_or(0, |s| s[i] as usize);
        groups[g].push(i);
    }
    Ok(groups)
}

/// Ederer I: the mean of $\exp(-H_i^{\ast}(t))$ over the rows, each walked to the
/// last time.
pub(crate) fn ederer_one(
    rows: &[usize],
    expected: &ExpectedHazard,
    times: &[f64],
) -> Result<(Vec<Option<f64>>, Vec<usize>)> {
    let t_max = times.last().copied().unwrap_or(0.0);
    let sums = par::try_ordered_reduce(
        rows.len(),
        BLOCK,
        WAVE,
        |range| {
            let mut sums = vec![0.0_f64; times.len()];
            let mut reader = expected.reader();
            for &i in &rows[range] {
                let end = t_max.max(expected.horizon(i));
                let pieces = reader.row_until(i, end).ok_or_else(|| {
                    Error::out_of_range(format!(
                        "row {i} leaves the rate table before time {t_max}, which has no expected hazard"
                    ))
                })?;
                for (s, &t) in sums.iter_mut().zip(times) {
                    *s += math::exp(-pieces.cumulative_within(t));
                }
            }
            Ok::<_, Error>(sums)
        },
        |total: &mut Vec<f64>, part| {
            for (t, p) in total.iter_mut().zip(part) {
                *t += p;
            }
        },
    )?;
    let n = rows.len();
    let survival = sums
        .iter()
        .map(|&s| (n > 0).then(|| s / n as f64))
        .collect();
    Ok((survival, vec![n; times.len()]))
}

/// How the rows of the set are averaged in [`sweep`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Weighting {
    /// Each row by its expected survival, Hakulinen's hazard.
    Survival,
    /// Each row equally, the conditional hazard.
    Equal,
}

/// The expected survival of a set of rows that changes at the entry and exit
/// times given, evaluated at `times`: a row is in the set on
/// `(entry(i), exit(i)]`.
pub(crate) fn sweep(
    rows: &[usize],
    expected: &ExpectedHazard,
    times: &[f64],
    entry: &dyn Fn(usize) -> f64,
    exit: &dyn Fn(usize) -> f64,
    weighting: Weighting,
) -> Result<(Vec<Option<f64>>, Vec<usize>)> {
    let mut points: Vec<f64> = rows.iter().map(|&i| exit(i)).collect();
    points.extend(rows.iter().map(|&i| entry(i)).filter(|&s| s > 0.0));
    points.extend(times.iter().copied().filter(|&t| t > 0.0));
    points.sort_by(f64::total_cmp);
    points.dedup();
    let work: f64 = rows
        .iter()
        .map(|&i| {
            let lo = points.partition_point(|&p| p <= entry(i));
            let hi = points.partition_point(|&p| p <= exit(i));
            (hi - lo) as f64
        })
        .sum();
    if work > SWEEP_LIMIT {
        return Err(Error::options(format!(
            "the expected survival would visit {work:.3e} pairs of a person and a time point, \
             above the limit of {SWEEP_LIMIT:.0e}: round the times"
        )));
    }
    let mut by_entry: Vec<usize> = rows.to_vec();
    by_entry.sort_by(|&a, &b| entry(a).total_cmp(&entry(b)).then(a.cmp(&b)));
    let mut next_entrant = 0;
    let mut active: Vec<(usize, f64, (usize, usize), usize)> = Vec::new();
    let mut reader = expected.reader();
    let mut pieces = Pieces::default();
    let mut log_survival = 0.0_f64;
    let mut previous = 0.0_f64;
    let mut survival = Vec::with_capacity(times.len());
    let mut counts = Vec::with_capacity(times.len());
    let mut next_time = 0;
    // A time asked for at 0: everyone has survived, and the set is the rows
    // with an exit after 0 that enter at 0.
    while next_time < times.len() && times[next_time] == 0.0 {
        let n = rows
            .iter()
            .filter(|&&i| entry(i) == 0.0 && exit(i) >= 0.0)
            .count();
        survival.push((n > 0).then_some(1.0));
        counts.push(n);
        next_time += 1;
    }
    for &b in &points {
        while next_entrant < by_entry.len() && entry(by_entry[next_entrant]) < b {
            let i = by_entry[next_entrant];
            next_entrant += 1;
            if exit(i) < b {
                continue;
            }
            let at = reader.append_until(i, exit(i).max(expected.horizon(i)), &mut pieces).ok_or_else(|| {
                Error::out_of_range(format!(
                    "row {i} leaves the rate table before time {}, which has no expected hazard",
                    exit(i)
                ))
            })?;
            let mut cursor = 0;
            let h = pieces
                .slice(at.clone())
                .cumulative_rising(previous.max(entry(i)), &mut cursor);
            active.push((i, h, (at.start, at.end), cursor));
        }
        let n = active.len();
        if n > 0 {
            let (mut w_a, mut w_step, mut dh) = (0.0_f64, 0.0_f64, 0.0_f64);
            for (_, h_a, at, cursor) in &mut active {
                let h_b = pieces.slice(at.0..at.1).cumulative_rising(b, cursor);
                match weighting {
                    Weighting::Survival => {
                        let s_a = math::exp(-*h_a);
                        w_a += s_a;
                        w_step += s_a * math::exp_m1(-(h_b - *h_a));
                    }
                    Weighting::Equal => dh += h_b - *h_a,
                }
                *h_a = h_b;
            }
            log_survival += match weighting {
                Weighting::Survival => math::ln_1p(w_step / w_a),
                Weighting::Equal => -dh / n as f64,
            };
        }
        if next_time < times.len() && times[next_time] == b {
            survival.push((n > 0).then(|| math::exp(log_survival)));
            counts.push(n);
            next_time += 1;
        }
        active.retain(|&(i, _, _, _)| exit(i) > b);
        previous = b;
    }
    Ok((survival, counts))
}
