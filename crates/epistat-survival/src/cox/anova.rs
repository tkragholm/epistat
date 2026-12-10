//! Likelihood-ratio tests between nested Cox models, as `anova.coxph` and
//! `anova.coxphlist` of `survival`.
//!
//! # Method
//!
//! For models $1, \dots, m$ fitted to the same rows, with maximised log partial
//! likelihoods $l_k$ and ranks $r_k$ (the number of coefficients that are not
//! aliased), row $k > 1$ of the table tests model $k$ against model $k - 1$:
//!
//! $$
//! \chi^2_k = 2 (l_k - l_{k-1}), \qquad \nu_k = r_k - r_{k-1}, \qquad p_k = \Pr(\chi^2_{\nu_k} > \chi^2_k).
//! $$
//!
//! The first row has the log likelihood only. This is the large-sample test of
//! the model with the extra terms against the one without \[1\]. [`anova`](crate::engine::cox::anova)
//! takes the fits and tests them in the order given. [`anova_terms`](crate::engine::cox::anova_terms) is the form
//! of `anova.coxph` for one model: it fits the design with its term groups added
//! one at a time, in order, with [`Cox::fit`](crate::cox::Cox::fit), and the first row is the
//! null model, the log partial likelihood at zero coefficients.
//!
//! # What is checked
//!
//! A fit carries no copy of its data, so what [`anova`](crate::engine::cox::anova) can check from the fits
//! is that they agree in the number of rows, the number of rows used and the
//! summed weight of the events, that every one has an estimate and has
//! converged, that the ranks strictly increase, and that the log likelihood
//! does not fall by more than the iteration's own tolerance, a relative change
//! of `1e-9`, the stopping rule of `coxph`. A fall beyond that means the models
//! are not nested or one fit is not at its maximum. What cannot be checked is
//! that the rows are the same rows in the same order, that the strata, weights,
//! offset and tie rule are the same, and that the columns of one model span
//! those of the previous. `survival` checks the number of rows and events too,
//! and warns of the rest in the same way. The caller is responsible for them.
//! [`anova_terms`](crate::engine::cox::anova_terms) fits every model itself on one data set and design, so it
//! has none of these gaps.
//!
//! `survival` takes the absolute value of the differences and so accepts the
//! models in any order. Here the models must be given from the smallest to the
//! largest, because the sign of a difference is what shows that the models are
//! not nested.
//!
//! # References
//!
//! 1. Therneau TM, Grambsch PM. Modeling Survival Data: Extending the Cox
//!    Model. Springer, 2000, section 3.4.

use epistat_core::InputError;
use epistat_linalg::{Mat, MatRef};
use epistat_stats::dist::chi_square::sf as chi_square_sf;

use super::{Cox, CoxModelFit, fit};
use crate::error::{Error, Result};
use crate::surv::SurvData;

pub(crate) mod engine;

/// The relative change of the log likelihood at which `coxph` stops.
const EPS: f64 = 1e-9;

/// One row of an analysis of deviance table.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct AnovaRow {
    pub(crate) log_likelihood: Option<f64>,
    pub(crate) rank: usize,
    pub(crate) chisq: Option<f64>,
    pub(crate) df: Option<usize>,
    pub(crate) p_value: Option<f64>,
}

impl AnovaRow {
    /// The maximised log partial likelihood, `None` when the model has none.
    #[must_use]
    pub const fn log_likelihood(&self) -> Option<f64> {
        self.log_likelihood
    }

    /// The rank of the model, the number of coefficients that are not aliased.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// $2 (l_k - l_{k-1})$, `None` in the first row and where either log
    /// likelihood is `None`.
    #[must_use]
    pub const fn chisq(&self) -> Option<f64> {
        self.chisq
    }

    /// $r_k - r_{k-1}$, `None` in the first row.
    #[must_use]
    pub const fn df(&self) -> Option<usize> {
        self.df
    }

    /// The upper tail of the chi-square distribution at the statistic, `None`
    /// where the statistic is or the degrees of freedom are 0.
    #[must_use]
    pub const fn p_value(&self) -> Option<f64> {
        self.p_value
    }
}

/// An analysis of deviance table, the result of [`anova`](crate::engine::cox::anova) and [`anova_terms`](crate::engine::cox::anova_terms).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct AnovaTable {
    pub(crate) rows: Vec<AnovaRow>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
    pub(crate) n_events: f64,
}

impl AnovaTable {
    /// One row per model. For [`anova_terms`](crate::engine::cox::anova_terms) the first row is the null model
    /// and row `k` adds term `k - 1`.
    #[must_use]
    pub fn rows(&self) -> &[AnovaRow] {
        &self.rows
    }

    /// The rows of the data.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The rows with a weight above zero.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// The summed weight of the events.
    #[must_use]
    pub const fn n_events(&self) -> f64 {
        self.n_events
    }
}

fn tolerance(a: f64, b: f64) -> f64 {
    EPS * a.abs().max(b.abs())
}

/// The statistic, the degrees of freedom and the p-value between two models.
fn compare(smaller: (f64, usize), larger: (f64, usize)) -> Result<(f64, usize, Option<f64>)> {
    let diff = larger.0 - smaller.0;
    if diff < -tolerance(larger.0, smaller.0) {
        return Err(Error::inconsistent(
            "a model has a lower log likelihood than the smaller model it contains, so the \
             models are not nested or one fit is not at its maximum",
        ));
    }
    let chisq = 2.0 * diff.max(0.0);
    let df = larger.1 - smaller.1;
    let p = (df > 0).then(|| chi_square_sf(chisq, df as f64));
    Ok((chisq, df, p))
}

#[cfg(test)]
mod tests {
    use super::engine::anova;
    use crate::cox::{Cox, fit};
    use crate::engine::SurvData;
    use epistat_linalg::Mat;

    /// A larger model whose log likelihood is below the smaller one's is not
    /// nested in it, which no fit gives and an edited one can.
    #[test]
    fn a_larger_model_with_a_lower_log_likelihood_is_refused() {
        let stop: Vec<f64> = (0..40).map(|i| 1.0 + f64::from(i) * 0.37).collect();
        let status: Vec<i32> = (0..40).map(|i| i32::from(i % 3 != 0)).collect();
        let data = SurvData::builder(&stop, &status).build().unwrap();
        let x = Mat::from_fn(40, 2, |i, j| ((i * (7 - 2 * j)) % 11) as f64);
        let one = Mat::from_fn(40, 1, |i, _| x[(i, 0)]);
        let f1 = fit(&data, one.as_ref(), &Cox::engine()).unwrap();
        let mut lower = fit(&data, x.as_ref(), &Cox::engine()).unwrap();
        lower.log_partial_likelihood = f1.log_partial_likelihood.map(|l| l - 1.0);
        assert!(anova(&[&f1, &lower]).is_err());
    }
}
