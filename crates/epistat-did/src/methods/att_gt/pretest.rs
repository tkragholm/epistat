//! The Wald pre-test of parallel trends that `did::att_gt` reports.
//!
//! # Method
//!
//! The pre-treatment cells are the $\mathrm{ATT}(g,t)$ with $t \lt g$. Under
//! parallel trends their estimates $b$ are jointly zero, and with $V$ their
//! covariance matrix from the influence functions the statistic is
//!
//! $$
//! W = b^\top V^{-1} b \sim \chi^2_q,
//! $$
//!
//! with $q$ the number of cells used. `did` forms $V$ as
//! $\psi^\top \psi / n^2$ and, when `att_gt` was clustered and not
//! bootstrapped, from the cluster sums of $\psi$; here the covariance is
//! [`did_covariance`](crate::engine::did_covariance), which
//! centres the influence functions. The two agree to rounding for influence
//! functions that average to zero.
//!
//! Cells whose standard error is at most $10 \sqrt{\epsilon}$, with
//! $\epsilon$ the machine epsilon, are left out, as `did`
//! leaves out cells with a missing standard error, and so is the base cell of a
//! universal base period, which has no estimate here. `did` returns no
//! statistic when the matrix is singular, judged by its reciprocal condition
//! number against machine epsilon; this function returns
//! [`Error::Singular`] by the same rule, with the 1-norm
//! condition number. The p-value is the chi-square survival function, not
//! rounded to five decimals as `did` rounds it.
//!
//! # References
//!
//! Callaway B, Sant'Anna PHC. Difference-in-differences with multiple time
//! periods. J Econom 2021;225(2):200-30. R package `did` 2.5.1, `att_gt`.

use core::fmt;

use epistat_core::{NullDistribution, Test};
use epistat_inference::wald::test as wald;
use epistat_linalg::{Attempt, Mat, Method, solve};

use super::AttGtFit;
use crate::error::Error;
use crate::inference::did_clusters::standard_error;
use crate::inference::did_variance;
use epistat_inference::Clusters;

/// The result of [`AttGtFit::pretest`]: a chi-square [`Test`] and the
/// cells it used.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct PretrendWald {
    test: Test,
    statistic: f64,
    df: usize,
    p_value: f64,
    cells: Vec<(i64, i64)>,
}

impl PretrendWald {
    /// The chi-square test.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The Wald statistic.
    #[must_use]
    pub const fn statistic(&self) -> f64 {
        self.statistic
    }

    /// Degrees of freedom, the number of pre-treatment cells used.
    #[must_use]
    pub const fn df(&self) -> usize {
        self.df
    }

    /// Upper tail probability of the statistic under chi-square with
    /// [`df`](Self::df) degrees of freedom.
    #[must_use]
    pub const fn p_value(&self) -> f64 {
        self.p_value
    }

    /// The cohort and period of each cell used, in the order of the cells.
    #[must_use]
    pub fn cells(&self) -> &[(i64, i64)] {
        &self.cells
    }
}

impl AsRef<Test> for PretrendWald {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for PretrendWald {
    /// The test with the number of cells it used.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Wald pre-test of parallel trends")?;
        write!(f, "{}", self.test)
    }
}

/// [`AttGtFit::pretest`].
pub(super) fn pretest(fit: &AttGtFit) -> Result<PretrendWald, Error> {
    let influence = fit.kept_influence()?;
    let clusters = match fit.clusters.as_deref() {
        Some(codes) => Clusters::from_codes(codes),
        None => Clusters::singletons(influence.n_units())?,
    };
    let estimated: Vec<_> = fit.estimated().collect();
    let floor = 10.0 * f64::EPSILON.sqrt();
    let used = (0..estimated.len())
        .filter(|&i| estimated[i].0.time < estimated[i].0.group)
        .filter(|&i| standard_error(influence.column(i), &clusters) > floor)
        .collect::<Vec<_>>();
    if used.is_empty() {
        return Err(Error::NoPreTreatmentCells);
    }
    let atts = used
        .iter()
        .map(|&i| estimated[i].1.estimate)
        .collect::<Vec<_>>();
    let k = atts.len();
    let cov = did_variance(&influence.select(&used)?, Some(&clusters)).ok_or(Error::Singular)?;
    let matrix = Mat::from_fn(k, k, |i, j| cov.get(i, j).unwrap_or(f64::NAN));
    if reciprocal_condition(&matrix).is_none_or(|rcond| rcond <= f64::EPSILON) {
        return Err(Error::Singular);
    }
    let test = wald(&atts, matrix.as_ref()).map_err(|_| Error::NotFinite)?;
    let (Some(statistic), Some(p_value)) = (test.statistic(), test.p_value()) else {
        return Err(Error::NotFinite);
    };
    #[expect(clippy::cast_precision_loss, reason = "a count of cells")]
    let degrees = k as f64;
    Ok(PretrendWald {
        test: Test::new(
            Some(statistic),
            Some(degrees),
            Some(p_value),
            NullDistribution::ChiSquare,
        ),
        statistic,
        df: k,
        p_value,
        cells: used
            .iter()
            .map(|&i| (estimated[i].0.group, estimated[i].0.time))
            .collect(),
    })
}

fn reciprocal_condition(matrix: &Mat<f64>) -> Option<f64> {
    let k = matrix.nrows();
    let identity = Mat::from_fn(k, k, |i, j| if i == j { 1.0 } else { 0.0 });
    let inverse = solve(
        matrix.as_ref(),
        identity.as_ref(),
        &[Attempt::plain(Method::FullPivLu)],
    )
    .ok()?
    .x;
    let norm = |m: &Mat<f64>| {
        (0..k)
            .map(|j| epistat_stats::sum::compensated((0..k).map(|i| m[(i, j)].abs())))
            .fold(0.0, f64::max)
    };
    let condition = norm(matrix) * norm(&inverse);
    (condition.is_finite() && condition > 0.0).then(|| 1.0 / condition)
}
