//! The engine forms of [`states`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`pseudo_states`] does besides the data and the times.
#[derive(Debug, Clone, PartialEq)]
pub struct StateOptions {
    /// What is estimated. It has no default.
    pub target: StateTarget,
    /// The starting time of the curves, `fit$t0` of `survfit`. It has no
    /// default, see [`multistate::OccupationVarianceOptions::origin`]. The first exit time
    /// must not be before it, and a time of a time-in-state target must not be.
    pub origin: f64,
    /// The distribution over the states before the first time, as in
    /// [`multistate::MultistateOptions::initial`]. `None` forms it from the opening rows.
    pub initial: Option<Vec<f64>>,
    /// How near-equal times are treated, `survival`'s rule by default.
    pub timefix: TimeFix,
    /// The most values of influence held at once for the time in state, see
    /// [`PseudoOptions::max_influence_values`](crate::engine::pseudo::PseudoOptions). `None`
    /// sets no bound.
    pub max_influence_values: Option<usize>,
}

/// The pseudo-observations of the subjects of every stratum at `times`.
///
/// See [multi-state processes](crate::pseudo#multi-state-processes) for the
/// targets and the influence they come from.
///
/// # Errors
///
/// An input error when `times` is empty, not finite or not strictly
/// ascending, the origin is not finite, a time in state is asked for before the
/// origin, the first exit time is before the origin, the data are not valid
/// multi-state data (see [`multistate::estimate`]), a cluster has rows in more
/// than one stratum, or the bound on influence values is below the influence at
/// one time.
///
/// # Panics
///
/// Only when a [`SurvData`] invariant is broken: a stop time of a row used that is
/// not among the exit times.
pub fn pseudo_states(
    data: &SurvData<'_>,
    times: &[f64],
    opts: &StateOptions,
) -> Result<StatePseudo> {
    if times.is_empty() {
        return Err(Error::from(InputError::Empty { what: "times" }));
    }
    check_ascending(times, "times", true)?;
    if !opts.origin.is_finite() {
        return Err(Error::from(InputError::Domain {
            what: "origin",
            value: opts.origin,
            domain: "(-inf, inf)",
            row: None,
        }));
    }
    if opts.target == StateTarget::TimeInState && times[0] < opts.origin {
        return Err(Error::value(format!(
            "the time {} of a time in state is before the origin, {}",
            times[0], opts.origin
        )));
    }
    let data = data.clone().with_timefix(opts.timefix)?;
    let n_states = data.followup().n_codes() as usize;
    let mut out = StatePseudo {
        times: times.to_vec(),
        width: 0,
        transitions: Vec::new(),
        group: Vec::new(),
        subject: Vec::new(),
        values: Vec::new(),
        groups: Vec::new(),
        n_rows: data.n_rows(),
        n_used: data.n_used(),
    };
    let width_of = |transitions: &[(u32, u32)]| match opts.target {
        StateTarget::CumulativeHazard => transitions.len(),
        _ => n_states,
    };

    // One fit for each stratum, on the rows of that stratum.
    let parts: Vec<(u32, Option<SurvBuf>)> = match data.stratum() {
        None => vec![(0, None)],
        Some(codes) => {
            let levels = data
                .stratum_levels()
                .ok_or_else(|| Error::missing("a stratum column has no levels"))?;
            let cluster_codes = data.cluster().or_else(|| data.id());
            if let Some(subjects) = cluster_codes {
                let mut owner = vec![u32::MAX; data.n_ids().max(data.n_clusters())];
                for row in data.used_rows() {
                    let slot = &mut owner[subjects[row as usize] as usize];
                    if *slot == u32::MAX {
                        *slot = codes[row as usize];
                    } else if *slot != codes[row as usize] {
                        return Err(Error::inconsistent(
                            "a cluster has rows in more than one stratum, so its \
                             pseudo-values cannot be collapsed",
                        ));
                    }
                }
            }
            (0..levels.len())
                .filter_map(|level| {
                    let rows: Vec<u32> = (0..data.n_rows() as u32)
                        .filter(|&r| codes[r as usize] as usize == level)
                        .collect();
                    // A stratum with no row of positive weight has no curve.
                    let used = data
                        .weight()
                        .is_none_or(|w| rows.iter().any(|&r| w[r as usize] > 0.0));
                    used.then(|| (levels.code(level).unwrap_or(0), Some((level, rows))))
                })
                .map(|(code, part)| {
                    Ok((
                        code,
                        part.map(|(_, rows)| subset(&data, &rows)).transpose()?,
                    ))
                })
                .collect::<Result<_>>()?
        }
    };
    if parts.is_empty() {
        return Err(Error::no_information("no row has positive weight"));
    }

    let mut results = Vec::new();
    for (code, buffer) in &parts {
        let view = buffer.as_ref().map(SurvBuf::as_data);
        let part = view.as_ref().unwrap_or(&data);
        results.push((*code, one_stratum(part, times, opts)?));
    }
    // The transitions of the strata, in the order of `to` and then `from`.
    if opts.target == StateTarget::CumulativeHazard {
        let mut all: Vec<(u32, u32)> = results
            .iter()
            .flat_map(|(_, r)| r.transitions.iter().copied())
            .collect();
        all.sort_by_key(|&(from, to)| (to, from));
        all.dedup();
        out.transitions = all;
    }
    out.width = width_of(&out.transitions);
    let k = times.len();
    for (code, r) in results {
        let columns: Vec<usize> = if opts.target == StateTarget::CumulativeHazard {
            r.transitions
                .iter()
                .map(|t| out.transitions.iter().position(|a| a == t).expect("listed"))
                .collect()
        } else {
            (0..n_states).collect()
        };
        let place = |source: &[f64], rows: usize| -> Vec<f64> {
            let mut wide = vec![0.0f64; rows * out.width];
            for row in 0..rows {
                for (c, &dest) in columns.iter().enumerate() {
                    wide[row * out.width + dest] = source[row * columns.len() + c];
                }
            }
            wide
        };
        let n = r.labels.len();
        out.values.extend(place(&r.values, n * k));
        out.group.extend(std::iter::repeat_n(code, n));
        out.subject.extend_from_slice(&r.labels);
        out.groups.push(StateEstimate {
            group: code,
            n_subjects: n,
            estimate: place(&r.estimate, k),
            beyond: r.beyond,
        });
    }
    Ok(out)
}
