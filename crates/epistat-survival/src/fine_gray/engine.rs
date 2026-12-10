//! The engine forms of [`fine_gray`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The options of [`rows`] and [`risk_rows`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RowsOptions {
    /// How times that differ by rounding error are treated. The default is the
    /// rule of `survival::aeqSurv`, which `finegray` applies.
    pub timefix: TimeFix,
    /// Whether the stratum column of the data is the censoring stratum.
    pub censoring_strata: CensoringStrata,
}

/// The counting-process rows of the Fine-Gray model for `cause`, one row per
/// individual and interval, as `survival::finegray` writes them.
///
/// The cause is a status code of `data`, a code other than 0 and another
/// cause is a competing event. Under [`CensoringStrata::ByStratum`] the
/// stratum of `data` is the censoring stratum: a competing event's rows are split at the censoring
/// times of its stratum and weighted by its censoring distribution. The tie
/// rule of `opts` is applied to the times first, and rows of weight 0 are left
/// out of the data, of the censoring distribution and of the rows.
/// [`FineGrayRows::row`] is the row of `data` each row comes from.
///
/// # Errors
///
/// An input error when `data` has a start column, or a stratum column under
/// [`CensoringStrata::Pooled`], when `cause` is not a status code of `data`, or as for [`SurvData::with_timefix`].
pub fn rows(data: &SurvData<'_>, cause: u32, opts: &RowsOptions) -> Result<FineGrayRows> {
    with_expansion(
        data,
        cause,
        opts.timefix,
        opts.censoring_strata,
        |expansion, index| Ok(original_rows(expansion.expand(), index)),
    )
}

/// The expansion of [`rows`] with the competing-event rows summed per
/// interval, covariate level and censoring stratum.
///
/// `level` holds one code per row of `data`, the covariate level of the row.
/// The rows have the risk sets of [`rows`] for a covariate with those levels.
/// [`FineGrayRows::row`] is the first row of `data` of the level and stratum that has
/// a competing event, and levels are emitted in order of that first row.
///
/// # Errors
///
/// An input error as for [`rows`], and when `level` does not hold one code
/// per row of `data`.
pub fn risk_rows(
    data: &SurvData<'_>,
    cause: u32,
    level: &[u32],
    opts: &RowsOptions,
) -> Result<FineGrayRows> {
    check_lengths(&[("stop", data.n_rows()), ("level", level.len())])?;
    with_expansion(
        data,
        cause,
        opts.timefix,
        opts.censoring_strata,
        |expansion, index| {
            let level = pick_used(level, index);
            Ok(original_rows(expansion.risk_rows(&level)?, index))
        },
    )
}
