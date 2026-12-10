//! The engine forms of [`concordance`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`estimate`] takes besides the data and the score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConcordanceOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the data first. The default is that of `survival::aeqSurv`,
    /// which `concordance` applies.
    pub timefix: TimeFix,
    /// The weight of each event time. `N`, as in `concordance`.
    pub time_weight: TimeWeight,
    /// What a larger score predicts: a longer survival, as in
    /// `concordance` by default, or a shorter one, as a Cox linear predictor.
    pub reverse: ScoreDirection,
    /// Raise every stop time below this to it, as `ymin` does.
    pub ymin: Option<f64>,
    /// Give weight 0 to the event times above this, as `ymax` does.
    pub ymax: Option<f64>,
    /// Whether to compute the two variances and the standard error. Costs
    /// 24 bytes per used row.
    pub se: StandardErrors,
    /// Whether to keep the influence of each row on the concordance,
    /// `dfbeta` of `concordance`. Needs the standard errors.
    pub influence: RowInfluence,
}

/// Concordance of `score` with the outcome of `data`.
///
/// `score` has one value per row of `data`. Rows of weight 0 are left out.
/// See the module documentation for the pairs, the weights and the variance.
///
/// # Errors
///
/// An input error when `score` has another length than the data or holds a
/// NaN or an infinity, when the status has more than one event code, when
/// `ymin` or `ymax` is not finite, when `influence` is asked for without
/// `variance`, when `S/G` or `N/G2` is asked for with a start column, when a
/// time weight is not finite, and as [`SurvData::with_timefix`] for the tie
/// rule.
pub fn estimate(
    data: &SurvData<'_>,
    score: &[f64],
    opts: &ConcordanceOptions,
) -> Result<ConcordanceFit> {
    check_lengths(&[("data", data.n_rows()), ("score", score.len())])?;
    refuse_non_finite(score, "score")?;
    for (name, value) in [("ymin", opts.ymin), ("ymax", opts.ymax)] {
        if value.is_some_and(|v| !v.is_finite()) {
            return Err(Error::options(format!("{name} must be a finite number")));
        }
    }
    if opts.influence == RowInfluence::Keep && !opts.se.computed() {
        return Err(Error::options(
            "influence: the influence of the rows is part of the variance, which is off",
        ));
    }
    let data = data.clone().with_timefix(opts.timefix)?;
    let surv = data.followup();
    if surv.n_codes() != 1 {
        return Err(Error::not_applicable(format!(
            "status has {} event codes, and concordance takes one; pass one cause as 0 and 1",
            surv.n_codes()
        )));
    }
    let counting = surv.start().is_some();
    if counting && matches!(opts.time_weight, TimeWeight::SOverG | TimeWeight::NOverG2) {
        return Err(Error::not_applicable(
            "time weight S/G and N/G2 need a censoring distribution, which data with delayed entry does not have",
        ));
    }

    let stop_cow;
    let stop: &[f64] = match opts.ymin {
        Some(ymin) => {
            stop_cow = surv.stop().iter().map(|&t| t.max(ymin)).collect::<Vec<_>>();
            &stop_cow
        }
        None => surv.stop(),
    };

    let tasks = stratum_rows(&data);
    let swept: Vec<Result<Swept>> = tasks
        .par_iter()
        .map(|(_, rows)| {
            let local = gather(&data, stop, score, rows);
            sweep(&local, opts)
        })
        .collect();
    let mut sweeps = Vec::with_capacity(swept.len());
    for result in swept {
        sweeps.push(result?);
    }

    let mut total = [0.0_f64; 6];
    for s in &sweeps {
        for (t, c) in total.iter_mut().zip(&s.counts) {
            *t += c;
        }
    }
    let strata = data.stratum_levels().map_or_else(Vec::new, |levels| {
        tasks
            .iter()
            .zip(&sweeps)
            .filter_map(|((level, _), s)| {
                Some(StratumCounts {
                    code: levels.code(*level)?,
                    counts: counts_of(&s.counts, opts.reverse.reversed()),
                })
            })
            .collect()
    });

    let pairs = total[0] + total[1] + total[2];
    let defined = pairs > 0.0;
    let somer = (total[0] - total[1]) / pairs;
    let mut concordance = defined.then(|| f64::midpoint(somer, 1.0));
    if opts.reverse.reversed() {
        concordance = concordance.map(|c| 1.0 - c);
    }
    let cox_variance = (defined && opts.se.computed()).then(|| total[5] / (4.0 * pairs * pairs));

    let mut variance = None;
    let mut influence = None;
    if defined && opts.se.computed() {
        let mut dfbeta = vec![0.0_f64; data.n_rows()];
        let c = [
            (1.0 - somer) / (2.0 * pairs),
            -(1.0 + somer) / (2.0 * pairs),
            -somer / (2.0 * pairs),
        ];
        for ((_, rows), s) in tasks.iter().zip(&mut sweeps) {
            let Some(partners) = s.partners.take() else {
                continue;
            };
            for (&row, p) in rows.iter().zip(&partners) {
                let w = data.weight().map_or(1.0, |w| w[row as usize]);
                dfbeta[row as usize] = w * (c[0] * p[0] + c[1] * p[1] + c[2] * p[2]);
            }
        }
        if opts.reverse.reversed() {
            for d in &mut dfbeta {
                *d = -*d;
            }
        }
        let n_rows = u32::try_from(data.n_rows()).map_err(|_| {
            Error::from(InputError::TooLarge {
                what: "data",
                limit: u64::from(u32::MAX),
                found: data.n_rows() as u64,
            })
        })?;
        let rows = Influence::from_values(
            dfbeta,
            Keys::Rows((0..n_rows).collect()),
            1,
            InfluenceScale::Dfbeta,
            ClusterRule::NoSmallSample,
        )?;
        let clusters = data.cluster().map(Clusters::from_codes);
        variance = rows.variance(clusters.as_ref())?.get(0, 0);
        if opts.influence == RowInfluence::Keep {
            influence = Some(rows);
        }
    }

    Ok(ConcordanceFit {
        counts: counts_of(&total, opts.reverse.reversed()),
        concordance,
        variance,
        cox_variance,
        strata,
        influence,
        n_rows: data.n_rows(),
        n_used: data.n_used(),
    })
}
