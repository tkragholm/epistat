//! The engine forms of [`pseudo`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`estimate`] does besides the data and the times.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PseudoOptions {
    /// What is estimated. It has no default.
    pub target: Target,
    /// How the pseudo-values are made. The default is `survival::pseudo`'s.
    pub method: PseudoMethod,
    /// How near-equal times are treated. The default is `survival`'s rule,
    /// see [`TimeFix`].
    pub timefix: TimeFix,
    /// The most values of influence the incidence and time-lost targets may
    /// hold at once under the infinitesimal jackknife. The influence at one
    /// time is subjects times states values, so a bound below that is an error;
    /// above it the influence is read a chunk of times at a time, one run of
    /// the recursion for each, and the values do not change. `None`, the
    /// default, sets no bound and takes one run.
    pub max_influence_values: Option<usize>,
}

/// The pseudo-observations of the subjects of every group at `times`.
///
/// See the [module documentation](crate::pseudo) for the targets, the methods and what
/// the options mean.
///
/// # Errors
///
/// An input error when `times` is empty, not finite or not strictly
/// ascending, or a time of a restricted mean is before the origin of the
/// curves; the data have no row of positive weight, a subject has rows in more
/// than one stratum, the tie rule fails (see [`SurvData::with_timefix`]), a
/// cause is outside `1..=n_codes`, the exact jackknife meets a group of fewer
/// than two subjects, or the bound on influence values is exceeded.
pub fn estimate(data: &SurvData<'_>, times: &[f64], opts: &PseudoOptions) -> Result<PseudoValues> {
    if times.is_empty() {
        return Err(Error::from(InputError::Empty { what: "times" }));
    }
    check_ascending(times, "times", true)?;
    let data = data.clone().with_timefix(opts.timefix)?;
    if let Some(cause) = opts.target.cause() {
        data.cause(cause)?;
    }
    let groups = table::build(&data, opts.target.cause())?;
    let origin = groups[0].origin;
    if matches!(
        opts.target,
        Target::RestrictedMean | Target::RestrictedTimeLost { .. }
    ) && times[0] < origin
    {
        return Err(Error::value(format!(
            "the time {} of a restricted mean is before the start of the curves, {origin}",
            times[0]
        )));
    }
    let k = times.len();
    let mut reads = Vec::with_capacity(groups.len());
    let mut estimates = Vec::with_capacity(groups.len());
    for group in &groups {
        let read: Vec<usize> = times
            .iter()
            .map(|&t| group.times.partition_point(|&x| x <= t))
            .collect();
        let mut estimate = vec![0.0; k];
        table::evaluate(
            &table::Columns {
                times: &group.times,
                risk: &group.risk,
                events: &group.events,
                cause_events: &group.cause_events,
            },
            group.origin,
            &table::Reading {
                target: opts.target,
                at: times,
                reads: &read,
            },
            &mut estimate,
        );
        reads.push(read);
        estimates.push(estimate);
    }

    // The influence of every subject, for each group, when that is the method.
    let influences: Vec<Vec<f64>> = match opts.method {
        PseudoMethod::Jackknife => Vec::new(),
        PseudoMethod::InfinitesimalJackknife => match opts.target {
            Target::Survival | Target::RestrictedMean => groups
                .iter()
                .zip(&reads)
                .map(|(g, read)| {
                    infinitesimal::run(
                        g,
                        &table::Reading {
                            target: opts.target,
                            at: times,
                            reads: read,
                        },
                    )
                })
                .collect(),
            Target::CumulativeHazard | Target::CauseHazard { .. } => groups
                .iter()
                .zip(&reads)
                .map(|(g, read)| {
                    hazard::run(
                        g,
                        &table::Reading {
                            target: opts.target,
                            at: times,
                            reads: read,
                        },
                    )
                })
                .collect(),
            _ => chunked::run(
                &data,
                &groups,
                &table::Reading {
                    target: opts.target,
                    at: times,
                    reads: &reads[0],
                },
                opts.max_influence_values,
            )?,
        },
    };

    let mut out = PseudoValues {
        times: times.to_vec(),
        group: Vec::new(),
        subject: Vec::new(),
        values: Vec::new(),
        groups: Vec::new(),
        n_rows: data.n_rows(),
        n_used: data.n_used(),
        labels: None,
    };
    for (gi, group) in groups.iter().enumerate() {
        let n = group.n_clusters();
        let reading = table::Reading {
            target: opts.target,
            at: times,
            reads: &reads[gi],
        };
        match opts.method {
            PseudoMethod::Jackknife => {
                if n < 2 {
                    return Err(Error::no_information(format!(
                        "the jackknife needs two subjects in a group, and group {} has {n}",
                        group.code
                    )));
                }
                out.values
                    .extend(jackknife::run(group, &reading, &estimates[gi]));
            }
            PseudoMethod::InfinitesimalJackknife => {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "a subject count is far below 2^53"
                )]
                let n_f = n as f64;
                for c in 0..n {
                    for slot in 0..k {
                        out.values
                            .push(estimates[gi][slot] + n_f * influences[gi][c * k + slot]);
                    }
                }
            }
        }
        out.group.extend(std::iter::repeat_n(group.code, n));
        out.subject.extend_from_slice(&group.labels);
        out.groups.push(GroupEstimate {
            group: group.code,
            n_subjects: n,
            estimate: estimates[gi].clone(),
            beyond: times
                .iter()
                .map(|&t| t > group.times[group.times.len() - 1])
                .collect(),
        });
    }
    Ok(out)
}
