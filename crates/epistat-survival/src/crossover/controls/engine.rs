//! The engine forms of [`controls`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The case events at whose dates controls are sampled.
#[derive(Debug, Clone, Copy)]
pub struct CaseEvents<'a> {
    /// The day of each case event.
    pub day: &'a [Day],
    /// The id of the person of each case event.
    pub id: &'a [u32],
    /// The matching key of each case event, such as a code of sex and birth
    /// year; `None` matches every candidate.
    pub key: Option<&'a [u64]>,
}

/// The people who may be drawn as controls, one entry per person.
#[derive(Debug, Clone)]
pub struct Candidates<'a> {
    /// The id of the person, as in the exposure data.
    pub id: &'a [u32],
    /// The first observed day.
    pub start: &'a [Day],
    /// The last observed day.
    pub end: &'a [Day],
    /// The day of the person's first event, `None` without one.
    pub first_event: Col<'a, Day>,
    /// The matching key, compared with that of the case; `None` when the
    /// cases have none.
    pub key: Option<&'a [u64]>,
}

/// Samples `per_case` control persons for each case event under `rule`. See
/// the module documentation.
///
/// # Errors
///
/// An input error when the columns of the cases or the candidates differ in
/// length, one side has a key and the other not, an observation period ends
/// before it starts, `per_case` is 0, a gap is negative, or there are more
/// cases than a `u32` addresses.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the number of cases is checked against u32 first"
)]
pub fn sample_controls(
    cases: &CaseEvents<'_>,
    candidates: &Candidates<'_>,
    rule: ControlRule,
    per_case: usize,
    seed: Seed,
) -> Result<Controls> {
    let n = cases.day.len();
    let m = candidates.id.len();
    check_lengths(&[("cases day", n), ("cases id", cases.id.len())])?;
    if let Some(k) = cases.key {
        check_lengths(&[("cases day", n), ("cases key", k.len())])?;
    }
    check_lengths(&[
        ("candidates id", m),
        ("candidates start", candidates.start.len()),
        ("candidates end", candidates.end.len()),
        ("candidates first_event", candidates.first_event.len()),
    ])?;
    if let Some(k) = candidates.key {
        check_lengths(&[("candidates id", m), ("candidates key", k.len())])?;
    }
    if cases.key.is_some() != candidates.key.is_some() {
        return Err(Error::missing(
            "the cases and the candidates must both have a key or both have none",
        ));
    }
    if let Some(i) = (0..m).find(|&i| candidates.end[i] < candidates.start[i]) {
        return Err(Error::value(format!(
            "candidate {i} has an observation period that ends before it starts"
        )));
    }
    if per_case == 0 {
        return Err(Error::options("per_case must be at least 1"));
    }
    let gap = match rule {
        ControlRule::EventFree => 0,
        ControlRule::FutureCases { gap } if gap >= 0 => gap,
        ControlRule::FutureCases { gap } => {
            return Err(Error::options(format!(
                "the gap is {gap}, which is negative"
            )));
        }
    };
    if u32::try_from(n).is_err() {
        return Err(InputError::TooLarge {
            what: "cases day",
            limit: u64::from(u32::MAX),
            found: n as u64,
        }
        .into());
    }
    let key_of = |i: usize| candidates.key.map_or(0, |k| k[i]);
    let first_of = |i: usize| {
        candidates
            .first_event
            .get(i)
            .map_or(i64::MAX, Day::unix_days)
    };
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by_key(|&i| (key_of(i), first_of(i), i));
    let mut groups: Vec<Group> = Vec::new();
    for &i in &order {
        let k = key_of(i);
        if groups.last().is_none_or(|g| g.key != k) {
            groups.push(Group {
                key: k,
                members: Vec::new(),
                first: Vec::new(),
            });
        }
        let last = groups.len() - 1;
        groups[last].members.push(i);
        groups[last].first.push(first_of(i));
    }
    let per: Vec<Vec<usize>> = (0..n)
        .into_par_iter()
        .map(|c| {
            let day = cases.day[c];
            let t = day.unix_days();
            let key = cases.key.map_or(0, |k| k[c]);
            let Ok(g) = groups.binary_search_by_key(&key, |g| g.key) else {
                return Vec::new();
            };
            let g = &groups[g];
            // Eligible by the rule: first event after t (event-free) or after
            // t + gap, and for future cases an event at all.
            let from = g.first.partition_point(|&f| f <= t.saturating_add(gap));
            let to = match rule {
                ControlRule::EventFree => g.members.len(),
                ControlRule::FutureCases { .. } => g.first.partition_point(|&f| f < i64::MAX),
            };
            let pool = &g.members[from..to.max(from)];
            let ok = |i: usize| {
                candidates.start[i] <= day
                    && day <= candidates.end[i]
                    && candidates.id[i] != cases.id[c]
            };
            draw(pool, per_case, &ok, replicate_seed(seed, c as u64))
        })
        .collect();
    let mut out = Controls::default();
    for (c, chosen) in per.into_iter().enumerate() {
        if chosen.len() < per_case {
            out.cases_short.push(c as u32);
        }
        for i in chosen {
            out.case.push(c as u32);
            out.id.push(candidates.id[i]);
            out.day.push(cases.day[c]);
            out.start.push(candidates.start[i]);
            out.end.push(candidates.end[i]);
        }
    }
    Ok(out)
}

/// Builds the windows of the case events and of their controls with one
/// hazard window, lag and referent, as [`build_windows`] does for each.
///
/// `case_observation`, when given, has one entry per case event; the controls'
/// observation is their own, from [`Controls`].
///
/// # Errors
///
/// As [`build_windows`], and when the cases' columns differ in length.
pub fn case_time_control_windows(
    case_day: &[Day],
    case_person: &[u32],
    case_observation: Option<Observation<'_>>,
    controls: &Controls,
    hazard_days: i64,
    lag: i64,
    referent: Referent,
) -> Result<CaseTimeControlWindows> {
    let n = case_day.len();
    check_lengths(&[("case_day", n), ("case_person", case_person.len())])?;
    if let Some(o) = case_observation {
        check_lengths(&[
            ("case_day", n),
            ("case_observation start", o.start.len()),
            ("case_observation end", o.end.len()),
        ])?;
    }
    let day: Vec<Day> = case_day.iter().chain(&controls.day).copied().collect();
    let person: Vec<u32> = case_person.iter().chain(&controls.id).copied().collect();
    let (start, end): (Vec<Day>, Vec<Day>) = match case_observation {
        Some(o) => (
            o.start.iter().chain(&controls.start).copied().collect(),
            o.end.iter().chain(&controls.end).copied().collect(),
        ),
        None => (
            std::iter::repeat_n(Day::MIN, n)
                .chain(controls.start.iter().copied())
                .collect(),
            std::iter::repeat_n(Day::MAX, n)
                .chain(controls.end.iter().copied())
                .collect(),
        ),
    };
    let windows = build_windows(
        &day,
        &person,
        hazard_days,
        lag,
        referent,
        Some(Observation {
            start: &start,
            end: &end,
        }),
    )?;
    let case_group = windows.set.iter().map(|&s| (s as usize) < n).collect();
    Ok(CaseTimeControlWindows {
        windows,
        case_group,
    })
}
