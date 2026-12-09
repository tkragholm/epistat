//! Net survival standardised by age: a weighted mean of the curves of age
//! groups.

use super::{NetSurvival, NetTransform};
use crate::error::{Error, Result};
use epistat_core::{Level, check};
use epistat_stats::dist::normal;

pub(crate) mod engine;
pub(crate) use engine::*;

/// The weights of the International Cancer Survival Standards 1, 2 and 3 for
/// the age groups 15 to 44, 45 to 54, 55 to 64, 65 to 74 and 75 and over at
/// diagnosis (Corazziari et al. 2004), in that order. Standard 1 is for
/// cancers whose incidence rises with age, 2 for those with little change by
/// age, and 3 for those of young adults. They are the shares of the five
/// groups in `popEpi::ICSS`.
pub const ICSS: [[f64; 5]; 3] = [
    [0.07, 0.12, 0.23, 0.29, 0.29],
    [0.28, 0.17, 0.21, 0.20, 0.14],
    [0.60, 0.10, 0.10, 0.10, 0.10],
];

/// A net survival curve standardised by age.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct StandardisedNet {
    pub(crate) times: Vec<f64>,
    pub(crate) survival: Vec<Option<f64>>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) lower: Vec<Option<f64>>,
    pub(crate) upper: Vec<Option<f64>>,
}

impl StandardisedNet {
    /// The times asked for.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The standardised net survival, `None` beyond the last reported time of
    /// a group with a positive weight.
    #[must_use]
    pub fn survival(&self) -> &[Option<f64>] {
        &self.survival
    }

    /// Its standard error.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The lower limit, `None` where the transform is undefined.
    #[must_use]
    pub fn lower(&self) -> &[Option<f64>] {
        &self.lower
    }

    /// The upper limit.
    #[must_use]
    pub fn upper(&self) -> &[Option<f64>] {
        &self.upper
    }
}


