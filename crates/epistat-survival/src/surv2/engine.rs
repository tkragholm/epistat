//! The engine forms of [`surv2`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Settings of [`counting`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimelineOptions {
    /// The meaning of the status column.
    pub status: StatusKind,
    /// How a repeated status is treated. `Surv2`'s default is
    /// [`Repeated::Collapse`].
    pub repeated: Repeated,
    /// Carry the last value of a covariate forward over missing values.
    /// `fromtimeline`'s default is `true`.
    pub lvcf: bool,
}

/// The observations of a timeline data set, one entry per row in each column.
#[derive(Debug, Clone)]
pub struct Timeline<'a> {
    /// The subject of each row.
    pub id: &'a [u32],
    /// The time of the observation, finite.
    pub time: &'a [f64],
    /// What was observed, `None` when missing.
    pub status: epistat_core::Col<'a, u32>,
    /// Covariate columns, with NaN for a missing value.
    pub covariates: &'a [&'a [f64]],
}

/// Turn timeline data into counting-process intervals.
///
/// See the [module documentation](crate::surv2) for the rules.
///
/// # Errors
///
/// An input error when the columns differ in length, there are more rows
/// than `u32::MAX`, a time is not finite, a status is outside its range, a
/// subject has two observations at one time, the subjects disagree on having
/// an initial state, or a binary status has one.
///
/// # Panics
///
/// Never on checked input. The `expect`s mark invariants.
#[expect(
    clippy::float_cmp,
    reason = "two observations are at the same time only when the times are equal"
)]
pub fn counting(timeline: &Timeline<'_>, opts: &TimelineOptions) -> Result<Counting> {
    let n = timeline.id.len();
    check_lengths(&[
        ("id", n),
        ("time", timeline.time.len()),
        ("status", timeline.status.len()),
    ])?;
    for (k, c) in timeline.covariates.iter().enumerate() {
        if c.len() != n {
            return Err(Error::mismatch(format!(
                "columns differ in length: covariate {k} has {} values against {n} in id",
                c.len()
            )));
        }
    }
    check_row_count(n)?;
    let n_states = match opts.status {
        StatusKind::Binary => 1,
        StatusKind::States(0) => {
            return Err(Error::options(
                "a status of states needs at least one state",
            ));
        }
        StatusKind::States(m) => m,
    };
    if let Some(i) = timeline.time.iter().position(|t| !t.is_finite()) {
        return Err(InputError::NotFinite {
            what: "time",
            row: i,
            column: None,
        }
        .into());
    }
    if let Some(i) = timeline
        .status
        .iter()
        .position(|s| s.is_some_and(|v| v > n_states))
    {
        return Err(Error::out_of_range(format!(
            "the status of row {i} is above {n_states}"
        )));
    }

    let (id, time) = (timeline.id, timeline.time);
    let mut order: Vec<u32> = (0..n).map(index_u32).collect();
    order.par_sort_unstable_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        id[a]
            .cmp(&id[b])
            .then(time[a].total_cmp(&time[b]))
            .then(a.cmp(&b))
    });
    for w in order.windows(2) {
        let (a, b) = (w[0] as usize, w[1] as usize);
        if id[a] == id[b] && time[a] == time[b] {
            return Err(Error::inconsistent(format!(
                "subject {} has two observations at time {}",
                id[a], time[a]
            )));
        }
    }

    // Status in sorted order: missing is 0 for states (rule 4), and only the
    // first appearance of each state stays with `First` (rule 5).
    let mut status: Vec<Option<u32>> = order
        .iter()
        .map(|&r| match (timeline.status.get(r as usize), opts.status) {
            (None, StatusKind::States(_)) => Some(0),
            (s, _) => s,
        })
        .collect();
    let bounds = subject_bounds(&order, id);
    if opts.repeated == Repeated::First {
        let mut seen = vec![usize::MAX; n_states as usize + 1];
        for (g, &(a, b)) in bounds.iter().enumerate() {
            for s in &mut status[a..b] {
                if let Some(v) = *s
                    && v != 0
                {
                    if seen[v as usize] == g {
                        *s = Some(0);
                    } else {
                        seen[v as usize] = g;
                    }
                }
            }
        }
    }

    // The initial state (rule 6).
    let censored_first = bounds
        .iter()
        .filter(|&&(a, _)| status[a].is_none_or(|v| v == 0))
        .count();
    let has_istate = if censored_first == bounds.len() {
        false
    } else if censored_first > 0 {
        return Err(Error::inconsistent(
            "everyone or no one should have an initial state: \
             some subjects have a status at their first observation and some do not",
        ));
    } else if opts.status == StatusKind::Binary {
        return Err(Error::not_applicable(
            "a binary status cannot have an initial state, \
             but every subject has an event at its first observation",
        ));
    } else {
        true
    };

    // The intervals, in the order of the sorted observations.
    let m = n - bounds.len();
    let mut out = Counting {
        id: Vec::with_capacity(m),
        start: None,
        stop: Vec::with_capacity(m),
        status: Vec::with_capacity(m),
        istate: has_istate.then(|| Vec::with_capacity(m)),
        covariates: Vec::new(),
        row: Vec::with_capacity(m),
        stop_row: Vec::with_capacity(m),
    };
    let mut start = Vec::with_capacity(m);
    for &(a, b) in &bounds {
        let mut current = 0;
        for p in a..b - 1 {
            if let Some(v) = status[p]
                && v != 0
            {
                current = v;
            }
            let mut s = status[p + 1];
            if opts.repeated == Repeated::Collapse && has_istate && s == Some(current) {
                s = Some(0);
            }
            out.id.push(id[order[p] as usize]);
            start.push(time[order[p] as usize]);
            out.stop.push(time[order[p + 1] as usize]);
            out.status.push(s);
            if let Some(istate) = &mut out.istate {
                istate.push(current);
            }
            out.row.push(order[p]);
            out.stop_row.push(order[p + 1]);
        }
    }
    let multiple = bounds.iter().any(|&(a, b)| b - a > 2);

    // Covariates, with the last value carried forward (rule 3).
    for column in timeline.covariates {
        let mut values = Vec::with_capacity(m);
        for &(a, b) in &bounds {
            let mut carry = f64::NAN;
            for p in a..b - 1 {
                let v = column[order[p] as usize];
                if v.is_nan() {
                    values.push((opts.lvcf && !carry.is_nan()).then_some(carry));
                } else {
                    carry = v;
                    values.push(Some(v));
                }
            }
        }
        out.covariates.push(values);
    }

    // Back to the order of the input rows.
    let mut perm: Vec<u32> = (0..m).map(index_u32).collect();
    perm.par_sort_unstable_by_key(|&i| out.row[i as usize]);
    out.id = take(&out.id, &perm);
    out.stop = take(&out.stop, &perm);
    out.status = take(&out.status, &perm);
    out.row = take(&out.row, &perm);
    out.stop_row = take(&out.stop_row, &perm);
    if let Some(istate) = &out.istate {
        out.istate = Some(take(istate, &perm));
    }
    for c in &mut out.covariates {
        *c = take(c, &perm);
    }
    if multiple {
        out.start = Some(take(&start, &perm));
    }
    Ok(out)
}
