//! The engine forms of [`markov`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Settings of [`fn@test`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MarkovOptions {
    /// How times that differ by rounding error are treated before the test.
    /// `survival::aeqSurv` by default.
    pub timefix: TimeFix,
}

/// The Titman-Putter test of the transition from `qualifying[0]` to `target`,
/// for follow-up data with several states.
///
/// `qualifying` lists the states a person may have occupied at a landmark, the
/// origin of the transition first, as status codes in `1..=n_codes` without
/// repeats. `target` is the status code that the transition ends in. `grid` holds
/// the landmarks, and `bootstrap` gives the wild-bootstrap replicates: the
/// multipliers of replicate `r` come from `replicate_seed(bootstrap.seed, r)`.
/// See [`MarkovTest`] for what comes back and the module documentation for the method and for what the data
/// supply.
///
/// A landmark and state whose variance is not positive adds 0 to the statistic
/// and to every replicate, which drops the slot from the sum. The mean is still
/// taken over all landmarks. A state whose variance is not positive at any
/// landmark has no test, and its statistic and p-value are `None`.
///
/// # Errors
///
/// An input error when the data have no id or start column, when a row has no
/// starting state, when the rows of a subject overlap or jump or teleport
/// between states, when the tie rule fails, when a weight is neither 0 nor 1,
/// when no row has weight 1, when `qualifying` is empty, has a repeat or a code
/// outside `1..=n_codes`, when `target` is outside `1..=n_codes`, or when the
/// grid is empty or has a value that is not finite.
#[expect(clippy::float_cmp, reason = "a weight of 0 or 1 is exact")]
pub fn test(
    data: &SurvData<'_>,
    qualifying: &[u32],
    target: u32,
    grid: &[f64],
    bootstrap: Bootstrap,
    opts: &MarkovOptions,
) -> Result<MarkovTest> {
    let data = data.clone().with_timefix(opts.timefix)?;
    let check = crate::survcheck::check(&data)?;
    check.enforce(Policy::for_data(&data))?;
    let surv = data.followup();
    let n_codes = surv.n_codes();
    if qualifying.is_empty() || grid.is_empty() {
        return Err(Error::options(
            "the test needs at least one qualifying state and one landmark",
        ));
    }
    refuse_non_finite(grid, "grid")?;
    if let Some(&code) = qualifying.iter().find(|&&code| code == 0 || code > n_codes) {
        return Err(Error::out_of_range(format!(
            "qualifying state {code} is outside 1..={n_codes}"
        )));
    }
    if target == 0 || target > n_codes {
        return Err(Error::out_of_range(format!(
            "the target state {target} is outside 1..={n_codes}"
        )));
    }
    // Each code with its position among the qualifying states, by code.
    let mut positions: Vec<(u32, u32)> = qualifying.iter().copied().zip(0_u32..).collect();
    positions.sort_unstable();
    if positions.windows(2).any(|pair| pair[0].0 == pair[1].0) {
        return Err(Error::options("the qualifying states must be distinct"));
    }
    let start = surv.start().ok_or_else(|| {
        Error::missing("the test needs the start of each interval, the start column")
    })?;
    let ids = data.id().ok_or_else(|| {
        Error::missing("the test needs an id column to know which rows belong together")
    })?;
    if let Some(weight) = data.weight()
        && weight.iter().any(|&w| w != 0.0 && w != 1.0)
    {
        return Err(Error::not_applicable(
            "the test is unweighted: a weight is 0, to leave the row out, or 1",
        ));
    }
    if data.n_used() == 0 {
        return Err(Error::no_information(
            "no row has weight 1, so there is nothing to test",
        ));
    }

    let status = surv.status();
    let used = data.n_used();
    let mut person = Vec::with_capacity(used);
    let mut starts = Vec::with_capacity(used);
    let mut stops = Vec::with_capacity(used);
    let mut state = Vec::with_capacity(used);
    let mut event = Vec::with_capacity(used);
    for row in data.used_rows() {
        let row = row as usize;
        let code = check.istate[row];
        if code == 0 {
            return Err(Error::missing(format!(
                "row {row} has no starting state: give istate, or drop the row"
            )));
        }
        person.push(ids[row]);
        starts.push(start[row]);
        stops.push(surv.stop()[row]);
        state.push(
            positions
                .binary_search_by_key(&code, |&(code, _)| code)
                .map_or(NOT_QUALIFYING, |at| positions[at].1),
        );
        event.push(f64::from(u8::from(
            u32::try_from(status[row]).is_ok_and(|reached| reached == target),
        )));
    }
    let stays = Rows {
        person: &person,
        start: &starts,
        stop: &stops,
        state: &state,
        event: &event,
    };
    let seeds: Vec<Seed> = (0..bootstrap.replicates as u64)
        .map(|r| replicate_seed(bootstrap.seed, r))
        .collect();
    let done = run(&stays, grid, qualifying.len(), &seeds)?;
    let width = qualifying.len();
    let defined: Vec<bool> = (0..width)
        .map(|state| (0..grid.len()).any(|landmark| done.variance[landmark * width + state] > 0.0))
        .collect();
    let statistic = done
        .statistic
        .iter()
        .zip(&defined)
        .map(|(&value, &ok)| ok.then_some(value))
        .collect();
    let p_value = done
        .p_value
        .iter()
        .zip(&defined)
        .map(|(&value, &ok)| if ok { value } else { None })
        .collect();
    let normalised_trace = done
        .normalised
        .iter()
        .zip(&done.variance)
        .map(|(&z, &v)| (v > 0.0).then_some(z))
        .collect();
    Ok(MarkovTest {
        trace: done.trace,
        variance: done.variance,
        normalised_trace,
        n_occupied: done.n_occupied,
        n_events_after: done.n_events_after,
        statistic,
        p_value,
        qualifying: qualifying.to_vec(),
        n_rows: data.n_rows(),
        n_used: data.n_used(),
    })
}
