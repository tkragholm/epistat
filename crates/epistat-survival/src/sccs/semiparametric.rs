//! The semiparametric self-controlled case series of Farrington and Whitaker
//! \[1\], whose age effect is left unspecified, as the data of [`super::fit`].
//!
//! # Algorithm
//!
//! The age effect is a step function with one level at each distinct time at
//! which any case has an event, $u_1 < u_2 < \dots < u_m$. A case observed on
//! $[\text{start}_ i, \text{end}_ i)$ contributes the event times that fall in it, and the
//! probability that its event lies at $u_k$ is
//!
//! $$
//! \frac{\exp\bigl(\alpha_k + x_i(u_k)^\top \beta\bigr)}
//! {\sum_{l \thinspace : \thinspace u_l \in [\text{start}_ i, \text{end}_ i)} \exp\bigl(\alpha_l + x_i(u_l)^\top \beta\bigr)}
//! $$
//!
//! with $x_i(u)$ the risk-window indicators of the case at $u$ and
//! $\alpha_1 = 0$. This is the conditional likelihood of [`super::fit`] on pieces of unit
//! length, one per case and event time in its observation, with a column for
//! each event time after the first. [`semiparametric_pieces`] builds those
//! pieces and their design, so the fit, its covariance, robust variance and
//! intervals are those of the parametric case series. The relative incidence
//! is free of any assumption on the shape of the age effect, at the cost of
//! $m - 1$ nuisance columns.
//!
//! # Scale
//!
//! The design has one row per case and event time in its observation and
//! $m - 1$ age columns, and a Newton step of the fit costs $O(P p^2)$ for $P$
//! rows and $p$ columns. With a few hundred distinct event times and a few
//! thousand cases that is seconds; with event times in days over many years it
//! is not, and age bands or a smooth age effect are the practical choice.
//!
//! # Agreement with R
//!
//! The rows and the likelihood are those of `SCCS::semisccs` (SCCS 1.8), which
//! fits them with `survival::clogit` and `factor(age)`. `semisccs` keeps one
//! event when a person has two at the same time and these pieces keep both, as
//! for `standardsccs`.
//!
//! # References
//!
//! 1. Farrington CP, Whitaker HJ. Semiparametric analysis of case series data.
//!    J R Stat Soc Ser C Appl Stat 2006;55(5):553-94.

use epistat_linalg::Mat;

use super::{PieceSpec, SccsData, check_spec};
use crate::error::{Error, Result};

pub(crate) mod engine;

/// The pieces of the semiparametric case series: one of unit length per case
/// and distinct event time in its observation, built by
/// [`semiparametric_pieces`](crate::engine::sccs::semiparametric_pieces). The columns are read through the methods of the
/// same names.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SemiparametricPieces {
    /// The position of each piece's person in the input.
    person: Vec<u32>,
    /// The event time of each piece.
    time: Vec<f64>,
    /// The length of each piece, 1.
    length: Vec<f64>,
    /// The person's events at the time of each piece.
    events: Vec<f64>,
    /// The index of each piece's time in `event_times`.
    age_level: Vec<u32>,
    /// The risk window of each piece in each exposure series, `window[s][k]`.
    window: Vec<Vec<Option<u32>>>,
    /// The number of risk windows of each exposure series.
    n_windows: Vec<usize>,
    /// The distinct event times in increasing order. The first is the
    /// reference of the age effect.
    event_times: Vec<f64>,
}

impl SemiparametricPieces {
    /// The id of each piece's person: its position in the input.
    #[must_use]
    pub fn id(&self) -> &[u32] {
        &self.person
    }

    /// The event time of each piece.
    #[must_use]
    pub fn time(&self) -> &[f64] {
        &self.time
    }

    /// The length of each piece, 1.
    #[must_use]
    pub fn length(&self) -> &[f64] {
        &self.length
    }

    /// The person's events at the time of each piece.
    #[must_use]
    pub fn events(&self) -> &[f64] {
        &self.events
    }

    /// The index of each piece's time in `event_times`.
    #[must_use]
    pub fn age_level(&self) -> &[u32] {
        &self.age_level
    }

    /// The risk window of each piece in each exposure series, `window[s][k]`.
    #[must_use]
    pub fn window(&self) -> &[Vec<Option<u32>>] {
        &self.window
    }

    /// The number of risk windows of each exposure series.
    #[must_use]
    pub fn n_windows(&self) -> &[usize] {
        &self.n_windows
    }

    /// The distinct event times in increasing order. The first is the
    /// reference of the age effect.
    #[must_use]
    pub fn event_times(&self) -> &[f64] {
        &self.event_times
    }

    /// The pieces as the input of [`Sccs::fit_data`](crate::Sccs::fit_data).
    #[must_use]
    pub fn data(&self) -> SccsData<'_> {
        SccsData {
            id: &self.person,
            length: &self.length,
            events: &self.events,
        }
    }

    /// The design: one indicator column per risk window of each exposure
    /// series in turn, then one per event time after the first.
    #[must_use]
    pub fn design(&self) -> Mat<f64> {
        let w: usize = self.n_windows.iter().sum();
        let columns: Vec<(usize, usize)> = self
            .n_windows
            .iter()
            .enumerate()
            .flat_map(|(s, &n)| (0..n).map(move |k| (s, k)))
            .collect();
        let m = self.event_times.len().saturating_sub(1);
        Mat::from_fn(self.person.len(), w + m, |i, j| {
            let on = if j < w {
                let (s, k) = columns[j];
                self.window[s][i] == u32::try_from(k).ok()
            } else {
                self.age_level[i] as usize == j - w + 1
            };
            f64::from(u8::from(on))
        })
    }
}
