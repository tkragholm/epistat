//! The log-rank type test of Grafféo et al. that the net survival is the same
//! in several groups.

#![expect(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "times are compared with the values they were copied from, counts of rows are far below 2^53, and the number of grid steps is a floor of a non-negative quotient"
)]

use epistat_core::{Covariance, check};
use epistat_linalg::cholesky::{Pivot, cholesky_lower};
use epistat_stats::dist::chi_square::sf as chi_square_sf;

use super::ExpectedHazard;
use super::cohort::{SWEEP_LIMIT, rows_by_stratum};
use crate::covariance;
use crate::error::{Error, Result};
use crate::par;
use crate::surv::SurvData;

pub(crate) mod engine;
pub(crate) use engine::*;

const BLOCK: usize = 1024;
const WAVE: usize = 64;

/// The test of equal net survival in several groups.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct NetSurvivalTest {
    /// The chi-square statistic `z' V^-1 z` on the first `G - 1` groups.
    pub statistic: f64,
    /// The degrees of freedom, the number of groups less one.
    pub df: usize,
    /// The upper tail probability.
    pub p_value: f64,
    /// The weighted observed minus expected excess deaths of every group,
    /// summed over the strata; they sum to 0.
    pub z: Vec<f64>,
    /// The covariance of `z` over all `G` groups, `G` by `G`.
    pub covariance: Covariance,
}


