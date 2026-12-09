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
    /// The times asked for.
    pub times: Vec<f64>,
    /// The standardised net survival, `None` beyond the last reported time of
    /// a group with a positive weight.
    pub survival: Vec<Option<f64>>,
    /// Its standard error.
    pub se: Vec<Option<f64>>,
    /// The lower limit, `None` where the transform is undefined.
    pub lower: Vec<Option<f64>>,
    /// The upper limit.
    pub upper: Vec<Option<f64>>,
}


