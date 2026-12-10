//! The engine view of [`clogit`](super), public in [`crate::engine`].

/// The rows of matched sets: whether each row is a case, its set, and the
/// optional columns of an offset, case weights and clusters, one value per
/// row. [`Clogit::fit_data`](crate::Clogit::fit_data) checks them.
#[derive(Debug, Clone, Copy)]
pub struct MatchedSets<'a> {
    /// Whether the row is a case.
    pub case: &'a [bool],
    /// The matched set of the row. The codes may be any `u32` values.
    pub set: &'a [u32],
    /// A term added to the linear predictor of every row.
    pub offset: Option<&'a [f64]>,
    /// Case weights. An error with [`ClogitMethod::Exact`](crate::clogit::ClogitMethod::Exact), which has no
    /// weights.
    pub weight: Option<&'a [f64]>,
    /// Cluster codes for a robust variance. An error with
    /// [`ClogitMethod::Exact`](crate::clogit::ClogitMethod::Exact).
    pub cluster: Option<&'a [u32]>,
}
