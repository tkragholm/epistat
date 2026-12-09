//! Summing the pieces of a Lexis split into cells.
//!
//! When the design of a rate model depends on categorical cells only, such as
//! age band, period band and sex, the Poisson likelihood of the pieces is
//! the likelihood of the cells: the log-likelihood of a piece with exposure
//! $y$ and $e$ events is $e \log \mu - \mu$ up to a constant, with
//! $\mu = y \exp(x \beta)$, and pieces with the same $x$ add up to a cell with
//! exposure $\sum y$ and $\sum e$. The estimates and the covariance are those
//! of the pieces, and the work is one pass over the pieces and a fit over the
//! cells, which at register scale are thousands where the pieces are tens of
//! millions. The equality is shown in the tests, and the deviance differs only
//! by a constant that the saturated model of a piece and of a cell do not
//! share, see [`crate::lexis::rates`].
//!
//! # What is summed
//!
//! [`aggregate`] takes one or more categorical keys, each a code per piece
//! below its number of levels, and returns the cells that have at least one
//! piece, in the order of their combined key: the first key varies fastest.
//! The person-time and the events of a cell are the sums over its pieces in
//! the order of the pieces, so the sums do not depend on the strategy below
//! or on the number of threads. Neither [`crate::lexis::Lexis::interval`]
//! nor a column made from [`crate::lexis::Lexis::row`] needs a copy: both are
//! keys.
//!
//! # Algorithm
//!
//! With `K` the number of possible cells, the product of the levels, a table
//! of `K` sums is filled in one pass over the pieces when `K` is at most the
//! number of pieces. Otherwise the pieces are sorted by key and piece number,
//! which is a total order, and each run is summed in order. Both visit the
//! pieces of a cell in piece order and give the same bits. The first takes
//! `24 K` bytes and the second `16` bytes per piece.

use epistat_core::{InputError, check};
use rayon::prelude::*;

use crate::error::{Error, Result};

pub(crate) mod engine;
pub(crate) use engine::*;

/// The cells of an aggregation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Cells {
    pub(crate) codes: Vec<Vec<u32>>,
    pub(crate) length: Vec<f64>,
    pub(crate) events: Vec<f64>,
    pub(crate) pieces: Vec<u64>,
    pub(crate) n_input: usize,
}

impl Cells {
    /// For each key, the level of each cell.
    #[must_use]
    pub fn codes(&self) -> &[Vec<u32>] {
        &self.codes
    }

    /// The person-time of each cell.
    #[must_use]
    pub fn length(&self) -> &[f64] {
        &self.length
    }

    /// The events of each cell.
    #[must_use]
    pub fn events(&self) -> &[f64] {
        &self.events
    }

    /// The number of pieces in each cell, at least 1.
    #[must_use]
    pub fn pieces(&self) -> &[u64] {
        &self.pieces
    }

    /// The number of pieces that went in.
    #[must_use]
    pub const fn n_input(&self) -> usize {
        self.n_input
    }
}

impl Cells {
    /// The number of cells.
    #[must_use]
    pub fn len(&self) -> usize {
        self.length.len()
    }

    /// Whether there are no cells, which is the case without pieces.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.length.is_empty()
    }
}

/// The cells with the given combined keys, their codes decoded.
pub(crate) fn finish(
    levels: &[usize],
    strides: &[usize],
    ids: &[usize],
    length: Vec<f64>,
    events: Vec<f64>,
    pieces: Vec<u64>,
    n_input: usize,
) -> Cells {
    let codes = levels
        .iter()
        .zip(strides)
        .map(|(&l, &stride)| {
            ids.iter()
                .map(|&id| u32::try_from((id / stride) % l).unwrap_or(u32::MAX))
                .collect()
        })
        .collect();
    Cells {
        codes,
        length,
        events,
        pieces,
        n_input,
    }
}
