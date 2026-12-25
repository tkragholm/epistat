//! The engine forms of [`aalen_johansen`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`bootstrap`], [`variance`] and the cell estimators take besides
/// the data.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct AalenJohansenOptions {
    /// How near-equal times are treated. The default is `survival`'s rule,
    /// see [`TimeFix`].
    pub timefix: TimeFix,
}

/// The curves of [`AalenJohansen::fit_data`] with the tie rule of `opts`,
/// one group per code of `groups`, as the raw columns that [`variance`] lines
/// up with. Data without a used row give curves without rows.
///
/// # Errors
///
/// An input error as for [`AalenJohansen::fit_data`].
pub fn estimate(
    data: &SurvData<'_>,
    groups: Option<&[u32]>,
    opts: &AalenJohansenOptions,
) -> Result<Curves> {
    by_strata(&data.with_groups(groups, "aalen_johansen", "groups")?, opts)
}

/// What [`variance`] reports besides the standard errors at each time.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AalenJohansenVarianceOptions {
    /// Horizons at which the standard error of the restricted time in each
    /// state, from the start of the curves, is wanted. Ascending, in the
    /// data's unit. Empty, the default, asks for none.
    pub horizons: Vec<Horizon>,
    /// Times at which the influence of every cluster is returned. Ascending.
    /// The influence at a time is that after the last exit time not after it,
    /// and zero before the first. Empty, the default, asks for none: the
    /// influence of all clusters at all times is not kept.
    pub influence_times: Vec<f64>,
}

/// The standard errors of the incidence, the event-free probability, the
/// cumulative hazards and the restricted times of the Aalen-Johansen
/// estimate, by the infinitesimal jackknife that `survfit` reports.
///
/// The influence of each row on the estimate is summed within its cluster, and
/// the standard error at a time is the square root of the sum of squares over
/// the clusters. A cluster is a value of the cluster column, else of the id
/// column, and without either every row is its own. A weight enters as a case
/// weight, and the influence of a row is its weight times the derivative of the
/// estimate with respect to it. A start time is the delayed-entry time, as in
/// [`AalenJohansen::fit_data`]. The rows and times are those of [`AalenJohansen::fit_data`], so the result
/// lines up with [`Curves`] row by row. See the module `multistate::influence`
/// for the recursion, and for how memory is bounded: the influence of every
/// cluster at every time is never held, only that at
/// [`AalenJohansenVarianceOptions::influence_times`], and the time is
/// $O(\text{clusters} \cdot \text{times} \cdot \text{causes})$.
///
/// `survfit` starts the restricted times at the earliest start time over
/// every stratum together, and so does this. Its `start.time` argument, which
/// drops data before a time, has no counterpart.
///
/// # Errors
///
/// An input error as for [`AalenJohansen::fit_data`], and when `horizons` or
/// `influence_times` is not ascending or holds a value that is not finite.
pub fn variance(
    data: &SurvData<'_>,
    groups: Option<&[u32]>,
    opts: &AalenJohansenOptions,
    v: &AalenJohansenVarianceOptions,
) -> Result<AalenJohansenVariance> {
    let data = data.with_groups(groups, "aalen_johansen", "groups")?;
    let (mut out, dfbeta) = variance_dfbeta(&data, opts, v)?;
    let columns = v.influence_times.len() * (out.causes.len() + 1);
    for (group, values) in out.groups.iter_mut().zip(dfbeta) {
        group.influence = influence::per_cluster(&values, &group.clusters, columns)?;
    }
    Ok(out)
}

/// Which rows each of several windows reads, as a CSR list.
///
/// Window `w` reads `rows[offsets[w]..offsets[w + 1]]`, and a row may belong
/// to several windows. Built only from offsets that are non-decreasing and
/// within `rows`, and from rows within the frame, so reading a window cannot
/// go out of bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowWindows {
    pub(crate) rows: Vec<u32>,
    pub(crate) offsets: Vec<u32>,
    pub(crate) n_rows: usize,
}

/// What [`bootstrap`] does besides the data and the replicates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BootstrapOptions {
    /// How the cluster weights are drawn for the cells.
    pub draw: Draw,
    /// How near-equal times are treated. The default is `survival`'s rule,
    /// see [`TimeFix`].
    pub timefix: TimeFix,
}

/// Bootstrap each arm's cumulative incidence at each age, for every cell.
///
/// The clusters are the cluster column of `data`, which is required, and the
/// arm of each row is `exposed`. Cell `c` owns the rows `cells.get(c)`, indexed
/// in `data`. A row may appear in several cells, for example when the cells
/// are several partitions of the same cohort. `bootstrap` gives the number of
/// replicates and the root seed: cell `c` has the seed
/// `replicate_seed(bootstrap.seed, c)`, and the weights of its replicate `r`
/// are drawn from `replicate_seed` of that seed and `r`. Under
/// [`Draw::Shared`] every cell takes the seed of cell 0. The event is status
/// `cause`, and every other nonzero status is a competing event.
///
/// Returns `(exposed, comparator, estimable)`. The two arms are of shape
/// `(cells, ages, replicates)`, row-major, with the ages sorted.
/// `estimable[c]` is false for a cell with an empty arm, which has no draws:
/// its block is zero and is not an estimate. `opts.draw` selects how the
/// cluster weights are drawn; see [`Draw`].
///
/// The tie rule of `opts` is applied to the times first. Rows of weight 0 are
/// not used, and a cluster that only they belong to is not a cluster of a
/// cell. Under [`Draw::Shared`] the weight vector still covers every cluster of
/// `data`. The bootstrap takes no delayed entry, since everyone is at risk from
/// a common origin, so `data` must have no start column.
///
/// # Errors
///
/// An input error when the tie rule fails, `data` has no cluster column or
/// has a start column, `cause` is outside `1..=n_codes`, `exposed` does not
/// have one value per row, or `cells` was built for a frame of another size than `data`.
pub fn bootstrap(
    data: &SurvData<'_>,
    exposed: &[bool],
    cells: &RowWindows,
    bootstrap: Bootstrap,
    ages: &[f64],
    cause: u32,
    opts: &BootstrapOptions,
) -> Result<ArmDraws> {
    let replicates = Replicates::of(bootstrap, cells);
    draws(data, exposed, cells, &replicates, ages, cause, opts)
}

/// Why a start column is refused.
const NO_ENTRY: &str =
    "the arm incidences take no start times, everyone is at risk from a common origin";

/// The replicates of each cell: how many, and the seed each cell's are
/// derived from. Under [`Draw::Shared`] every cell takes the first.
pub(crate) struct Replicates {
    pub(crate) count: usize,
    pub(crate) seeds: Vec<Seed>,
}

impl Replicates {
    fn of(bootstrap: Bootstrap, cells: &RowWindows) -> Self {
        Self {
            count: bootstrap.replicates,
            seeds: window_seeds(bootstrap.seed, cells.len()),
        }
    }
}

/// The seed of each of `n` cells under the root seed `root`.
pub(crate) fn window_seeds(root: Seed, n: usize) -> Vec<Seed> {
    (0..n as u64)
        .map(|cell| replicate_seed(root, cell))
        .collect()
}

/// [`bootstrap`] with the seed of each cell given.
fn draws(
    data: &SurvData<'_>,
    exposed: &[bool],
    cells: &RowWindows,
    replicates: &Replicates,
    ages: &[f64],
    cause: u32,
    opts: &BootstrapOptions,
) -> Result<ArmDraws> {
    let data = data.clone().with_timefix(opts.timefix)?;
    let code = i32::try_from(data.cause(cause)?.code())
        .map_err(|_| Error::out_of_range("the cause must fit an i32 status"))?;
    let surv = data.followup();
    if surv.start().is_some() {
        return Err(Error::not_applicable(NO_ENTRY));
    }
    let Some(cluster) = data.cluster() else {
        return Err(Error::missing("the bootstrap needs a cluster column"));
    };
    check_lengths(&[("stop", data.n_rows()), ("exposed", exposed.len())])?;
    let weight = data
        .weight()
        .map_or_else(|| Cow::Owned(vec![1.0; data.n_rows()]), Cow::Borrowed);
    bootstrap_core(
        &Frame {
            time: surv.stop(),
            event: surv.status(),
            weight: &weight,
            family: cluster,
            exposed,
        },
        data.n_clusters(),
        cells,
        &replicates.seeds,
        ages.to_vec(),
        code,
        replicates.count,
        opts.draw,
    )
}

/// The Aalen-Johansen cumulative incidence of `cause` in each arm of each
/// cell at each of `ages`, with the cell's horizon and the [`bootstrap`]
/// draws of both arms.
///
/// The point estimate of a cell uses its rows, the weights of `data` and the
/// tie rule of `opts`; the horizon reads the times and statuses as given, all
/// rows of the cell included. The draws are those of [`bootstrap`] with
/// `data`, `exposed`, `cells`, `bootstrap` and `opts`. `ages` may come in any
/// order. [`cell_risk_differences`] is the difference of the two arms.
///
/// # Errors
///
/// As [`bootstrap`] and [`AalenJohansen::fit_data`].
pub fn cell_incidences(
    data: &SurvData<'_>,
    exposed: &[bool],
    cells: &RowWindows,
    bootstrap: Bootstrap,
    ages: &[f64],
    cause: u32,
    opts: &BootstrapOptions,
) -> Result<Vec<CellIncidence>> {
    let replicates = Replicates::of(bootstrap, cells);
    incidences(data, exposed, cells, Some(&replicates), ages, cause, opts)
}

/// [`cell_incidences`] with the seed of each cell given, and without draws
/// when there are no replicates, which need no clusters.
pub(crate) fn incidences(
    data: &SurvData<'_>,
    exposed: &[bool],
    cells: &RowWindows,
    replicates: Option<&Replicates>,
    ages: &[f64],
    cause: u32,
    opts: &BootstrapOptions,
) -> Result<Vec<CellIncidence>> {
    if data.followup().start().is_some() {
        return Err(Error::not_applicable(NO_ENTRY));
    }
    let mut sorted = ages.to_vec();
    sorted.sort_by(f64::total_cmp);
    let (on, off, estimable) = match replicates {
        Some(replicates) => draws(data, exposed, cells, replicates, &sorted, cause, opts)?,
        None => (Vec::new(), Vec::new(), vec![false; cells.len()]),
    };
    let at: Vec<usize> = ages
        .iter()
        .map(|age| sorted.partition_point(|a| a.total_cmp(age).is_lt()))
        .collect();
    let n = replicates.map_or(0, |replicates| replicates.count);
    let curve_opts = AalenJohansenOptions {
        timefix: opts.timefix,
    };
    (0..cells.len())
        .into_par_iter()
        .map(|cell| {
            let rows = cells.get(cell)?;
            let arm_draws = |arm: &[f64]| -> Vec<Vec<f64>> {
                if !estimable[cell] {
                    return Vec::new();
                }
                at.iter()
                    .map(|&a| {
                        let start = (cell * sorted.len() + a) * n;
                        arm[start..start + n].to_vec()
                    })
                    .collect()
            };
            let horizon = arm_horizon(data, exposed, rows, true)
                .zip(arm_horizon(data, exposed, rows, false))
                .map(|(a, b)| a.min(b));
            let arms = match horizon {
                Some(_) => cell_arms(data, exposed, rows, ages, cause, &curve_opts)?,
                None => vec![None; ages.len()],
            };
            Ok(CellIncidence {
                arms,
                horizon,
                draws: [arm_draws(&on), arm_draws(&off)],
            })
        })
        .collect()
}

/// The Aalen-Johansen risk difference of `cause`, exposed arm minus
/// comparator, of each cell at each of `ages`, with its [`bootstrap`] draws.
///
/// The point estimate of a cell uses its rows, the weights of `data` and the
/// tie rule of `opts`; the horizon reads the times and statuses as given, all
/// rows of the cell included. The draws are those of [`bootstrap`] with
/// `data`, `exposed`, `cells`, `bootstrap` and `opts`, exposed minus
/// comparator. `ages` may come in any order. The arms are those of
/// [`cell_incidences`].
///
/// # Errors
///
/// As [`bootstrap`] and [`AalenJohansen::fit_data`].
pub fn cell_risk_differences(
    data: &SurvData<'_>,
    exposed: &[bool],
    cells: &RowWindows,
    bootstrap: Bootstrap,
    ages: &[f64],
    cause: u32,
    opts: &BootstrapOptions,
) -> Result<Vec<CellRiskDifference>> {
    Ok(
        cell_incidences(data, exposed, cells, bootstrap, ages, cause, opts)?
            .into_iter()
            .map(|cell| {
                let [on, off] = &cell.draws;
                let draws = on
                    .iter()
                    .zip(off)
                    .map(|(on, off)| on.iter().zip(off).map(|(e, c)| e - c).collect())
                    .collect();
                let estimates = cell
                    .arms
                    .iter()
                    .zip(ages)
                    .map(|(arms, &age)| {
                        let [e, c] = (*arms)?;
                        cell.horizon
                            .filter(|&horizon| age <= horizon)
                            .map(|_| e - c)
                    })
                    .collect();
                CellRiskDifference {
                    estimates,
                    horizon: cell.horizon,
                    draws,
                }
            })
            .collect(),
    )
}
