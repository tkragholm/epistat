//! The engine forms of [`semiparametric`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Builds the pieces of the semiparametric case series from the observation,
/// events and exposure series of `spec`, which may not have age cuts or a
/// calendar, since the age effect is free. See the module documentation.
///
/// # Errors
///
/// An input error for the input [`build`](crate::engine::sccs::build) refuses, and when
/// `spec` has age cuts or a calendar.
#[expect(
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    reason = "people are checked against u32, windows and event times are fewer; an event is at a distinct event time or not"
)]
pub fn semiparametric_pieces(spec: &PieceSpec<'_>) -> Result<SemiparametricPieces> {
    let n = check_spec(spec)?;
    if !spec.age_cuts.is_empty() || spec.calendar.is_some() {
        return Err(Error::not_applicable(
            "the semiparametric case series has a free age effect and takes no age cuts or calendar",
        ));
    }
    for i in 0..n {
        let (a, b) = (spec.start[i], spec.end[i]);
        if let Some(&t) = spec.events[spec.event_offsets[i]..spec.event_offsets[i + 1]]
            .iter()
            .find(|&&t| !(t >= a && t < b))
        {
            return Err(Error::value(format!(
                "person {i} has an event at {t} outside the observation period [{a}, {b})"
            )));
        }
    }
    let mut times = spec.events.to_vec();
    times.sort_by(f64::total_cmp);
    times.dedup();
    let mut out = SemiparametricPieces {
        person: Vec::new(),
        time: Vec::new(),
        length: Vec::new(),
        events: Vec::new(),
        age_level: Vec::new(),
        window: vec![Vec::new(); spec.exposures.len()],
        n_windows: spec.exposures.iter().map(|s| s.windows.len()).collect(),
        event_times: Vec::new(),
    };
    for i in 0..n {
        let (a, b) = (spec.start[i], spec.end[i]);
        let events = &spec.events[spec.event_offsets[i]..spec.event_offsets[i + 1]];
        let first = times.partition_point(|&t| t < a);
        let last = times.partition_point(|&t| t < b);
        for (k, &u) in times.iter().enumerate().take(last).skip(first) {
            out.person.push(i as u32);
            out.time.push(u);
            out.length.push(1.0);
            out.events
                .push(events.iter().filter(|&&t| t == u).count() as f64);
            out.age_level.push(k as u32);
            for (series, label) in spec.exposures.iter().zip(&mut out.window) {
                let dates = &series.dates[series.offsets[i]..series.offsets[i + 1]];
                let mut best: Option<(f64, u32)> = None;
                for &d in dates {
                    for (w, win) in series.windows.iter().enumerate() {
                        if d + win.from <= u
                            && u < d + win.to
                            && best.is_none_or(|(top, _)| d > top)
                        {
                            best = Some((d, w as u32));
                        }
                    }
                }
                label.push(best.map(|(_, w)| w));
            }
        }
    }
    out.event_times = times;
    Ok(out)
}
