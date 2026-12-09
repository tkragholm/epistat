//! The balance of the covariates by period.

use epistat_core::CaseWeights;
use epistat_linalg::MatRef;

use super::PeriodWeights;
use crate::balancing::{GroupSummary, summarise};
use crate::error::Result;
use crate::gps::CovariateBalance;
use crate::shared::{check_len, compensated, finite_design, is_binary};

/// Which weight of a unit a row's balance takes.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WeightsAt {
    /// The weight of the row, the product through its period: the weights of
    /// an outcome model over the person-period rows.
    #[default]
    Row,
    /// The weight of the unit's last row, the weights of an outcome model at
    /// the end of follow-up, as `cobalt::bal.tab` takes them for a
    /// `weightitMSM` object.
    Last,
}

/// The balance of one covariate in one period.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CovariateDifference {
    binary: bool,
    difference: CovariateBalance,
    standardised: CovariateBalance,
}

impl CovariateDifference {
    /// Whether every value of the covariate in the period's rows is 0 or 1.
    #[must_use]
    pub const fn binary(&self) -> bool {
        self.binary
    }

    /// The mean among the treated less that among the untreated.
    #[must_use]
    pub const fn difference(&self) -> &CovariateBalance {
        &self.difference
    }

    /// The difference over the pooled standard deviation with the sample
    /// weights alone; `None` when that is 0.
    #[must_use]
    pub const fn standardised(&self) -> &CovariateBalance {
        &self.standardised
    }
}

/// The balance of the covariates in one period.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PeriodBalance {
    period: i64,
    treated: GroupSummary,
    untreated: GroupSummary,
    covariates: Vec<CovariateDifference>,
}

impl PeriodBalance {
    /// The period.
    #[must_use]
    pub const fn period(&self) -> i64 {
        self.period
    }

    /// The weights of the treated rows of the period's fit.
    #[must_use]
    pub const fn treated(&self) -> &GroupSummary {
        &self.treated
    }

    /// The weights of its untreated rows.
    #[must_use]
    pub const fn untreated(&self) -> &GroupSummary {
        &self.untreated
    }

    /// One entry per covariate column.
    #[must_use]
    pub fn covariates(&self) -> &[CovariateDifference] {
        &self.covariates
    }
}

/// The weighted mean of `x`, `None` without weight.
fn mean(x: &[f64], w: &[f64]) -> Option<f64> {
    let total = compensated(w.iter().copied());
    (total > 0.0).then(|| compensated(x.iter().zip(w).map(|(x, w)| x * w)) / total)
}

/// The variance of `x` with the reliability weights `w`, or `p (1 - p)` of a
/// binary covariate.
fn spread(x: &[f64], w: &[f64], binary: bool) -> Option<f64> {
    if binary {
        return mean(x, w).map(|p| p * (1.0 - p));
    }
    let w = CaseWeights::new(w).ok()?;
    epistat_stats::weighted::try_variance(x, Some(w)).ok()
}

impl PeriodWeights {
    /// The balance of each column of `covariates`, one row per row of the
    /// table, between the treated and untreated rows of each period's fit,
    /// as the module documentation describes, in the order of
    /// [`PeriodWeights::periods`]. A period without a fit has no entry.
    ///
    /// # Errors
    ///
    /// [`crate::Error::Input`] for covariates of another number of rows than
    /// the table and a value that is not finite.
    pub fn balance(
        &self,
        covariates: MatRef<'_, f64>,
        at: WeightsAt,
    ) -> Result<Vec<PeriodBalance>> {
        let n = self.len();
        check_len("covariates", covariates.nrows(), n)?;
        finite_design("covariates", covariates)?;
        let last = self.last_rows();
        let weight = |r: usize| {
            let u = self.unit_of_row[r];
            match at {
                WeightsAt::Row => self.weights[r],
                WeightsAt::Last => self.weights[last[u]],
            }
        };
        let mut out = Vec::new();
        for (p, &period) in self.periods.iter().enumerate() {
            let rows: Vec<usize> = (0..n)
                .filter(|&r| self.period_of_row[r] == p && self.in_fit[r])
                .collect();
            if rows.is_empty() {
                continue;
            }
            let treated: Vec<bool> = rows.iter().map(|&r| self.treatment[r]).collect();
            let s: Vec<f64> = rows
                .iter()
                .map(|&r| self.sample_weight[self.unit_of_row[r]])
                .collect();
            let w: Vec<f64> = rows.iter().map(|&r| weight(r)).collect();
            let sw: Vec<f64> = s.iter().zip(&w).map(|(s, w)| s * w).collect();
            let arm = |values: &[f64], arm: bool| -> Vec<f64> {
                values
                    .iter()
                    .zip(&treated)
                    .filter(|(_, t)| **t == arm)
                    .map(|(v, _)| *v)
                    .collect()
            };
            let (s1, s0, sw1, sw0) = (
                arm(&s, true),
                arm(&s, false),
                arm(&sw, true),
                arm(&sw, false),
            );
            let covariates = (0..covariates.ncols())
                .map(|j| {
                    let x: Vec<f64> = rows.iter().map(|&r| covariates[(r, j)]).collect();
                    let binary = is_binary(&x);
                    let (x1, x0) = (arm(&x, true), arm(&x, false));
                    let difference = |w1: &[f64], w0: &[f64]| Some(mean(&x1, w1)? - mean(&x0, w0)?);
                    let before = difference(&s1, &s0);
                    let after = difference(&sw1, &sw0);
                    let sd = spread(&x1, &s1, binary)
                        .zip(spread(&x0, &s0, binary))
                        .map(|(v1, v0)| f64::midpoint(v1, v0).sqrt())
                        .filter(|&sd| sd > 0.0);
                    let scaled = |d: Option<f64>| d.zip(sd).map(|(d, sd)| d / sd);
                    CovariateDifference {
                        binary,
                        difference: CovariateBalance { before, after },
                        standardised: CovariateBalance {
                            before: scaled(before),
                            after: scaled(after),
                        },
                    }
                })
                .collect();
            out.push(PeriodBalance {
                period,
                treated: summarise(true, true, &treated, &s, &w),
                untreated: summarise(true, false, &treated, &s, &w),
                covariates,
            });
        }
        Ok(out)
    }
}
