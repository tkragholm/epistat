//! The log-rank type test of Grafféo et al. that the net survival is the same
//! in several groups.

#![expect(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "times are compared with the values they were copied from, counts of rows are far below 2^53, and the number of grid steps is a floor of a non-negative quotient"
)]

use epistat_core::{Covariance, Test, check};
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
pub struct NetSurvivalTest {
    test: Test,
    z: Vec<f64>,
    covariance: Covariance,
}

impl NetSurvivalTest {
    /// The chi-square test: the statistic $z^\top V^{-1} z$ on the first $G - 1$
    /// groups, on $G - 1$ degrees of freedom.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The weighted observed minus expected excess deaths of every group,
    /// summed over the strata; they sum to 0.
    #[must_use]
    pub fn z(&self) -> &[f64] {
        &self.z
    }

    /// The covariance of $z$ over all $G$ groups, $G$ by $G$.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }
}

impl core::fmt::Display for NetSurvivalTest {
    /// The test, as a core [`Test`] prints.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.test)
    }
}
