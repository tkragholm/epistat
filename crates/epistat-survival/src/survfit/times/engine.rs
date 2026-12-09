//! The engine forms of [`times`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[allow(unused_imports)]
use super::*;

/// How a read behaves where `summary.survfit` has arguments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReadOptions {
    /// Keep chosen times after the last time of the curve, `extend` in
    /// `summary.survfit`. The default drops them.
    pub extend: bool,
    /// Sum events and censorings between chosen times, `dosum`. `None` sums
    /// when the chosen times are strictly increasing and looks up otherwise,
    /// which is `summary.survfit`'s default. `Some(true)` is an error for
    /// times that are not strictly increasing.
    pub sum: Option<bool>,
}
