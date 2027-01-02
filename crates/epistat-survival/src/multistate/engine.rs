//! The engine forms of [`multistate`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Settings of [`estimate`] and [`bootstrap`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MultistateOptions {
    /// How times that differ by rounding error are treated before the
    /// estimate. `survival::aeqSurv` by default, as `survfit` applies it.
    pub timefix: TimeFix,
    /// How far the summed leaving rate of a state may exceed 1 before the
    /// data is refused as malformed. It bounds a check, not a result. `None`,
    /// the default, derives it from the rounding of well-formed data: the
    /// weight at risk and the weight moving are plain sums over at most $m$
    /// rows, each within $m$ units of rounding of its exact value, and the
    /// leaving rate adds one division per state, so it exceeds 1 by at most
    /// $(2m + S)\varepsilon$ for $S$ states. $m$ is taken as the number of rows used.
    /// A given value must be finite and not negative.
    pub rate_tolerance: Option<f64>,
    /// The time the curve starts at, `start.time` of `survfit`. The subjects
    /// under observation then give the distribution over the states it starts
    /// from, and those who enter later do not. `None`, the default, is the
    /// time `survfit` chooses: when all subjects enter together or in one
    /// state the time they enter, and else the first event time.
    pub start_time: Option<f64>,
    /// The distribution over the states before the first time, `n_codes`
    /// entries that are not negative and sum to 1. `None`, the default, takes
    /// it from the subjects under observation at the start, weighted. [`bootstrap`]
    /// forms it in each replicate from the replicate's weights, so it refuses
    /// a distribution given here.
    pub initial: Option<Vec<f64>>,
}

/// The occupation probabilities and the weight at risk at each of `times`, for
/// follow-up data with several states.
///
/// The states are the status codes `1..=n_codes`, entered at the ends of the
/// rows. See the module documentation for what the data supply, which rows
/// count, and the checks that run first. `times` are the event times, usually
/// ascending.
///
/// # Errors
///
/// An input error when the data have no id or start column, a row has no
/// starting state, no row has positive weight, the rows of a subject overlap or
/// jump or teleport between states, the tie rule fails, a time is not finite,
/// `opts.initial` has the
/// wrong length, a negative or non-finite entry or a sum that is not 1, no
/// weight is in the opening states when the distribution is formed from the
/// data, or more weight leaves a state than was at risk in it.
pub fn estimate(
    data: &SurvData<'_>,
    times: &[f64],
    opts: &MultistateOptions,
) -> Result<OccupationEstimate> {
    refuse_non_finite(times, "times")?;
    let prepared = Prepared::new(data, opts, false)?;
    let Columns {
        starts,
        stops,
        weights,
    } = prepared.columns()?;
    let rows = Rows {
        starts: &starts,
        stops: &stops,
        from_states: &prepared.from_states,
        to_states: &prepared.to_states,
    };
    let states = prepared.n_states;
    let initial = match &opts.initial {
        Some(given) => {
            check_distribution(given, states)?;
            given.clone()
        }
        None => initial_distribution(
            &prepared.first_states,
            &prepared.first_positions,
            &weights,
            states,
        )?,
    };
    let tolerance = rate_tolerance(opts, rows.len(), states)?;
    let occupation = occupation(rows, &weights, times, &initial, states, tolerance)?;
    Ok(OccupationEstimate {
        probabilities: occupation.probabilities,
        at_risk: occupation.at_risk,
        at_risk_by_state: occupation.at_risk_by_state,
        initial,
        n_states: states,
        n_rows: prepared.data.n_rows(),
        n_used: prepared.data.n_used(),
    })
}

/// The clustered bootstrap of the occupation probabilities or of the restricted
/// expected times, for follow-up data with several states.
///
/// `bootstrap` gives the number of replicates and the root seed. Replicate `r`
/// draws one weight per cluster from `replicate_seed(bootstrap.seed, r)`,
/// multiplies the
/// weight of each row used by the weight of its cluster, forms the opening
/// distribution from the subjects at the start with those weights and repeats the
/// estimate of [`estimate`]. The cluster column is required, and `n_clusters`
/// of the data is the number of weights drawn, so a cluster whose rows all have
/// weight 0 draws a weight that is not used. The estimate depends on the
/// weights through ratios only, so this changes no result in distribution.
///
/// `horizons` selects what comes back. Empty returns the occupation
/// probabilities at `times`. Non-empty returns the restricted expected times
/// from `origin` to each horizon. See [`Replicates::values`] for the layout.
///
/// # Errors
///
/// As [`estimate`], and an input error when the data have no cluster column,
/// when `opts.initial` is given, when a horizon or the origin is not finite,
/// or when in some replicate the subjects at the start carry no weight.
pub fn bootstrap(
    data: &SurvData<'_>,
    times: &[f64],
    horizons: &[f64],
    origin: f64,
    bootstrap: epistat_core::Bootstrap,
    opts: &MultistateOptions,
) -> Result<Replicates> {
    if opts.initial.is_some() {
        return Err(Error::options(
            "the bootstrap forms the initial distribution in each replicate, so none can be given",
        ));
    }
    refuse_non_finite(times, "times")?;
    refuse_non_finite(horizons, "horizons")?;
    refuse_non_finite(&[origin], "origin")?;
    let prepared = Prepared::new(data, opts, true)?;
    let Columns {
        starts,
        stops,
        weights,
    } = prepared.columns()?;
    let rows = Rows {
        starts: &starts,
        stops: &stops,
        from_states: &prepared.from_states,
        to_states: &prepared.to_states,
    };
    let clusters = prepared
        .clusters
        .as_deref()
        .ok_or_else(|| Error::missing("the bootstrap needs a cluster column"))?;
    let seeds: Vec<Seed> = (0..bootstrap.replicates as u64)
        .map(|r| replicate_seed(bootstrap.seed, r))
        .collect();
    let values = bootstrap_rows(
        rows,
        &weights,
        clusters,
        &prepared.first_positions,
        &prepared.first_states,
        times,
        horizons,
        origin,
        &seeds,
        prepared.data.n_clusters(),
        prepared.n_states,
        rate_tolerance(opts, rows.len(), prepared.n_states)?,
    )?;
    Ok(Replicates {
        values,
        n_replicates: seeds.len(),
        n_states: prepared.n_states,
        n_rows: prepared.data.n_rows(),
        n_used: prepared.data.n_used(),
    })
}

/// What [`variance`] reports besides the standard errors at each time.
#[derive(Debug, Clone, PartialEq)]
pub struct OccupationVarianceOptions {
    /// The starting time of the curve, `fit$t0` of `survfit`: where the
    /// restricted time in state begins. It has no default, since `survfit` takes
    /// it from the data in ways that depend on the initial states. No time of
    /// `times` may be before it.
    pub origin: f64,
    /// Horizons at which the standard error of the restricted time in each
    /// state, from `origin`, is wanted. Ascending. A horizon not after `origin`
    /// has a standard error of 0. In the data's unit.
    pub horizons: Vec<Horizon>,
    /// Times at which the influence of every cluster is returned. Ascending. The
    /// influence at a time is that after the last of `times` not after it, and
    /// that of the initial distribution before the first. The influence of all
    /// clusters at all times is not kept, see [`OccupationVariance::influence`].
    pub influence_times: Vec<f64>,
}

/// The standard errors of the occupation probabilities, the cumulative hazards
/// and the restricted time in each state, by the infinitesimal jackknife that
/// `survfit` reports.
///
/// `times` are the event times, strictly ascending and not before
/// `v.origin`, as for [`estimate`], and every event time must be among them,
/// since an event at another time is not counted. The influence of each cluster
/// is collapsed over its rows, the cluster column or else the id column, and the
/// standard error at a time is the square root of the sum of squares over the
/// clusters. Weights enter as case weights: the influence of a row is the weight
/// times the derivative of the estimate with respect to it. The initial
/// distribution is given in `opts.initial`, and then it carries no variance, or
/// formed from the opening rows, and then its estimation adds to the variance,
/// as in `survfit` without `p0`. See the module `influence` for the recursion
/// and for how memory is bounded: the influence of every cluster at every time is
/// never held, only that at [`OccupationVarianceOptions::influence_times`].
///
/// # Errors
///
/// As [`estimate`], and an input error when `times`, `v.horizons` or
/// `v.influence_times` is not ascending or has a value that is not finite, or a
/// time is before `v.origin`.
pub fn variance(
    data: &SurvData<'_>,
    times: &[f64],
    opts: &MultistateOptions,
    v: &OccupationVarianceOptions,
) -> Result<OccupationVariance> {
    let (mut out, dfbeta) = variance_dfbeta(data, times, opts, v)?;
    out.influence = influence::per_cluster(
        &dfbeta,
        &out.clusters,
        v.influence_times.len() * out.n_states,
    )?;
    Ok(out)
}
