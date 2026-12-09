//! Splitting follow-up at cut points: the row logic of R's
//! `survival::survSplit`.
//!
//! [`expand`] cuts every follow-up interval at the given times and returns the
//! pieces as columns, with the row of the input each piece came from, so a
//! caller carries any other column along with one indexed copy. The caller
//! owns the rows of its own data frame, and nothing here knows about it.
//!
//! # What a split does
//!
//! Row `i` is the interval `(start, stop]`, or `(zero, stop]` when the data
//! has no start column. With the cut points sorted and unique, the row is cut
//! at each cut `c` with `start < c < stop`. A cut equal to the start or to the
//! stop of the row cuts nothing, a cut outside the row cuts nothing, and a row
//! with no cut inside it comes out unchanged. A row cut at `m` points gives
//! `m + 1` pieces, in time order.
//!
//! The status of the row is on its last piece. Every earlier piece ends at a
//! cut and has status 0, as a piece that is censored there.
//!
//! The episode of a piece is one more than the number of cut points at or
//! before its start. The first episode is the time before the first cut, so a
//! piece starting at a cut belongs to the episode that begins at that cut.
//! [`Split::ends_at_cut`] is true for the pieces that end at a cut, that is,
//! every piece but the last of a row. R names this variable `added`.
//!
//! # Time without a start column
//!
//! Without a start column, every row starts at [`SplitOptions::zero`]. Every
//! stop must then be larger than `zero`, as `survSplit` requires.
//!
//! # Ties
//!
//! Times and cut points that differ by rounding error are made equal by the
//! tie rule of [`crate::timefix`] before the split, with the cut points in the
//! same pool as the start and stop times, as `survSplit` does with its default
//! `timefix = TRUE`. The cut points are put in order and made unique after the
//! rule has been applied. R keeps two cuts that the rule made equal, which
//! gives a piece of length zero, and this function keeps one. A start or stop
//! that the rule moves is returned moved. [`TimeFix::Exact`] compares exactly.
//!
//! # Rows and weights
//!
//! Every row of the data is split, whatever its weight, because the output is
//! data and a row with weight 0 may be wanted later. The weights, strata and
//! clusters of the data are not read. A caller that carries them uses
//! [`Split::row`].
//!
//! # Algorithm
//!
//! The cuts are sorted once. For a row, two binary searches find the number
//! of cuts at or before the start and the number before the stop, and their
//! difference is the number of cuts inside the row. One pass sizes the output
//! exactly, a second fills it, so the memory is the output and nothing more.
//! The result does not depend on the number of threads, since nothing is
//! parallel.
//!
//! # References
//!
//! Therneau TM, Grambsch PM. Modeling Survival Data: Extending the Cox
//! Model. Springer, 2000, section 6.2 on time-dependent covariates by
//! splitting follow-up. The `survSplit` help page of the `survival` package.

use core::fmt;

use epistat_core::{InputError, Missing, Table};

use crate::bind::{self, Kept, Roles};
use crate::check::refuse_non_finite;
use crate::error::{Error, Result};
use crate::surv::{FollowupSurv, Surv, SurvData};
use crate::timefix::{TimeFix, fix_times};

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// Follow-up cut at fixed times, R's `survSplit(Surv(time, status) ~ .,
    /// data, cut)`: the outcome by column name and the cut points.
    ///
    /// [`apply`](Self::apply) gives the pieces as a [`Split`], with the row
    /// of the table each piece came from, so any other column is carried
    /// along with [`Table::select`] on [`Split::row`]. See the
    /// [module documentation](self) for the pieces, the episodes and ties.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::split::SplitTimes;
    ///
    /// let data = Table::builder()
    ///     .col("time", [3.0, 7.0])
    ///     .col("status", [1, 0])
    ///     .build()?;
    /// let split = SplitTimes::new(Surv::right("time", "status"), [5.0]).apply(&data)?;
    /// assert_eq!(split.row, [0, 1, 1]);
    /// assert_eq!(split.stop, [3.0, 5.0, 7.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct SplitTimes {
        required {
            /// The outcome: the exit time, the entry time when the rows
            /// start later than [`zero`](Self::zero), and the status.
            surv / get_surv: Surv, r "formula";
            /// The cut points, in any order; repeats are dropped.
            cut / get_cut: Vec<f64> as list, r "cut";
        }
        optional {
            /// The start of every row when the outcome has no entry column.
            zero / get_zero: f64 = 0.0, r "zero";
            /// The rule that makes times and cut points equal when they
            /// differ by rounding error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What a null in a column a role reads does. A row left out
            /// has no piece.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
    }
}

impl SplitTimes {
    /// The pieces of every row of `data`, whose [`row`](Split::row) is a
    /// row of `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, and the errors of [`fit_data`](Self::fit_data).
    pub fn apply(&self, data: &Table<'_>) -> Result<Split> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let bound = bind::bind(&roles, kept.table(data), None)?;
        let mut split = self.fit_data(&bound.data()?)?;
        kept.to_source(&mut split.row);
        Ok(split)
    }

    /// The pieces on bound data, the engine of [`apply`](Self::apply). The
    /// specification's outcome is not read.
    ///
    /// # Errors
    ///
    /// An input error when a cut point is not finite, when the tie rule
    /// fails (see [`crate::timefix`]), when `zero` is not finite, or when
    /// the data has no start column and a stop is not above `zero`.
    pub fn fit_data(&self, data: &SurvData<'_>) -> Result<Split> {
        expand(
            data,
            self.get_cut(),
            &SplitOptions {
                zero: *self.get_zero(),
                timefix: *self.get_timefix(),
            },
        )
    }
}


impl Default for SplitOptions {
    /// `survSplit`'s defaults: `zero = 0` and the `aeqSurv` tie rule.
    fn default() -> Self {
        Self {
            zero: 0.0,
            timefix: TimeFix::default(),
        }
    }
}

/// The pieces of a split, as columns of equal length.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Split {
    pub(crate) start: Vec<f64>,
    pub(crate) stop: Vec<f64>,
    pub(crate) status: Vec<i32>,
    pub(crate) row: Vec<u32>,
    pub(crate) episode: Vec<u32>,
    pub(crate) ends_at_cut: Vec<bool>,
    pub(crate) cuts: Vec<f64>,
}

impl Split {
    /// The start of each piece.
    #[must_use]
    pub fn start(&self) -> &[f64] {
        &self.start
    }

    /// The stop of each piece.
    #[must_use]
    pub fn stop(&self) -> &[f64] {
        &self.stop
    }

    /// The status of each piece: the status of the row on its last piece and
    /// 0 on the others.
    #[must_use]
    pub fn status(&self) -> &[i32] {
        &self.status
    }

    /// The row of the input each piece came from, counted from 0.
    #[must_use]
    pub fn row(&self) -> &[u32] {
        &self.row
    }

    /// The episode of each piece, counted from 1, see the module
    /// documentation.
    #[must_use]
    pub fn episode(&self) -> &[u32] {
        &self.episode
    }

    /// Whether each piece ends at a cut point and not at the stop of its row.
    #[must_use]
    pub fn ends_at_cut(&self) -> &[bool] {
        &self.ends_at_cut
    }

    /// The cut points used: sorted, unique, after the tie rule.
    #[must_use]
    pub fn cuts(&self) -> &[f64] {
        &self.cuts
    }
}

impl Split {
    /// The value of `column`, one value per row of the input, at the input row
    /// of each row here.
    ///
    /// # Errors
    ///
    /// An input error when `column` has no value at some input row.
    pub fn gather<T: Copy>(&self, column: &[T]) -> Result<Vec<T>> {
        crate::expanded::gather(&self.row, column, "column")
    }

    /// The rows as follow-up data, with the largest status as the number of
    /// codes, at least 1, for a fit on them.
    ///
    /// # Errors
    ///
    /// The errors of building a [`SurvBuf`](crate::engine::SurvBuf) from the columns.
    pub fn to_surv_buf(&self) -> Result<crate::engine::SurvBuf> {
        crate::expanded::surv_buf(Some(&self.start), &self.stop, &self.status, None)
    }
}

impl fmt::Display for Split {
    /// The number of pieces, of rows and of cut points.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let rows = self.row.last().map_or(0, |&last| last as usize + 1);
        write!(
            f,
            "{} pieces of {rows} rows, cut at {} points",
            self.len(),
            self.cuts.len()
        )
    }
}

impl Split {
    /// One row per piece: `row`, the row of the input, `start`, `stop`,
    /// `status`, `episode` and `ends_at_cut`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("row", self.row.clone())
            .col("start", self.start.clone())
            .col("stop", self.stop.clone())
            .col("status", self.status.clone())
            .col("episode", self.episode.clone())
            .col("ends_at_cut", self.ends_at_cut.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }

    /// The number of pieces.
    #[must_use]
    pub fn len(&self) -> usize {
        self.stop.len()
    }

    /// Whether there are no pieces, which is the case when the input has no
    /// rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.stop.is_empty()
    }
}


/// The refusal of `found` entries of `what`, more than a `u32` numbers.
fn too_large(what: &'static str, found: usize) -> Error {
    InputError::TooLarge {
        what,
        limit: u64::from(u32::MAX),
        found: found as u64,
    }
    .into()
}

type Fixed = (Vec<f64>, Vec<f64>, Vec<f64>);

/// The tie rule on start, stop and cuts pooled. Returns the cuts, start and
/// stop after the rule, or `None` when nothing is tied. The start is empty for
/// data without a start column.
fn pooled_fix(data: &FollowupSurv<'_>, cuts: &[f64], policy: TimeFix) -> Result<Option<Fixed>> {
    let m = cuts.len();
    let n = data.len();
    if m == 0 || n == 0 {
        return Ok(None);
    }
    let (pool_start, mut pool_stop) = match data.start() {
        Some(start) => {
            let first = start.iter().copied().fold(f64::INFINITY, f64::min);
            let mut s = vec![first; m];
            s.extend_from_slice(start);
            (Some(s), cuts.to_vec())
        }
        None => (None, cuts.to_vec()),
    };
    pool_stop.extend_from_slice(data.stop());
    let Some(fixed) = fix_times(pool_start.as_deref(), &pool_stop, policy)? else {
        return Ok(None);
    };
    let cut = fixed.stop[..m].to_vec();
    let stop = fixed.stop[m..].to_vec();
    let start = fixed.start.map_or_default(|s| s[m..].to_vec());
    Ok(Some((cut, start, stop)))
}
