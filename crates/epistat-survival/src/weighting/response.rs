//! A Cox model of the complete cases weighted by the inverse of their
//! probability of being complete, for a covariate that is missing at random,
//! with the variance that accounts for the estimation of that probability.
//!
//! # Algorithm
//!
//! The response model is a logistic regression of being complete on
//! variables observed on everyone, fitted by
//! [`epistat_glm::response::ResponseModel`], which gives each person $i$ the
//! weight $w_i = R_i / p_i$ (or $R_i \pi / p_i$, stabilised, with $\pi$ the
//! marginal probability of being complete), 0 for an
//! incomplete person, and a sample weight $s_i$. [`cox_fit`] gives every row
//! of the data the weight $s_i w_i$ of its person and fits the weighted Cox
//! model with [`Cox::fit`](crate::cox::Cox::fit). The rows of incomplete persons have
//! weight 0 and leave the fit, so their covariates may hold any finite
//! value.
//!
//! The variance is that of the stacked estimating equations of the response
//! model and the Cox model (Shu, Young, Toh and Wang \[1\]), formed as the
//! [module documentation of `weighting`](super) sets out: the influence of a
//! unit $u$ is
//!
//! $$
//! V \Bigl( s_u + \sum_k r_k \Bigl( \frac{\partial \log w_k}{\partial \theta} \Bigr)^{\top}
//! \operatorname{IF} _u(\theta) \Bigr),
//! $$
//!
//! with the sum over rows $k$, $V$ the inverse of the information, $r_k$ the score residuals of the
//! rows (which contain the weight), $s_u$ their sum over the rows of the
//! unit, and $\operatorname{IF} _u(\theta)$ the influence of the parameters of the weights,
//! summed over the persons of the unit. $r_k / w_k$ is the derivative of the
//! Cox score with respect to the weight of row $k$, so $r_k \thinspace \partial \log w_k$ is
//! $(\partial U / \partial w_k)(\partial w_k / \partial \theta)$ without forming the quotient, which for
//! an incomplete person is $0 / 0$. An incomplete person has no row in the fit
//! and adds to the variance only through $\operatorname{IF} _u(\theta)$.
//!
//! The units are the clusters of the data, or else the persons of the
//! response model. A person without rows, such as an incomplete person left
//! out of the data, is a unit of its own, so with clusters the rows of the
//! incomplete persons are kept in the data, where their weight of 0 leaves
//! them out of the fit.
//!
//! # Memory
//!
//! The terms are accumulated into one matrix of units by coefficients, and
//! the influence of the response model is held as one row per person and one
//! column per parameter.
//!
//! # References
//!
//! 1. Shu D, Young JG, Toh S, Wang R. Variance estimation in inverse
//!    probability weighted Cox models. Biometrics. 2021;77(3):1101-12.
//! 2. Seaman SR, White IR. Review of inverse probability weighting for
//!    dealing with missing data. Stat Methods Med Res. 2013;22(3):278-95.

use epistat_core::FitError;
use epistat_glm::response::ResponseModel;
use epistat_linalg::{Mat, MatRef};

use super::adjust::Nuisance;
use super::cox::{EstimatedCox, fit_prepared};
use super::estimated::Prepared;
use super::stack::{check_subjects, units};
use crate::cox::Cox;
use crate::error::{Error, Result};
use crate::surv::SurvData;

pub(crate) mod engine;
#[allow(unused_imports)]
pub(crate) use engine::*;

/// The response model of missing-data weights, as a term of the variance.
struct ResponseNuisance<'a> {
    model: &'a ResponseModel,
    subject_of_row: Vec<usize>,
    unit_of_subject: Vec<usize>,
}

impl Nuisance for ResponseNuisance<'_> {
    fn add(&self, a: MatRef<'_, f64>, total: &mut Mat<f64>) -> Result<()> {
        let (gradient, influence) = (self.model.log_weight_gradient(), self.model.influence());
        let (q, m) = (influence.ncols(), a.ncols());
        // K = sum over rows k of (d log w_k / d theta) a_k', skipping the rows
        // of incomplete persons, whose log weight has no derivative.
        let mut big_k = Mat::<f64>::zeros(q, m);
        for (row, &i) in self.subject_of_row.iter().enumerate() {
            if !self.model.complete()[i] {
                continue;
            }
            for c in 0..m {
                let v = a[(row, c)];
                for j in 0..q {
                    big_k[(j, c)] += gradient[(i, j)] * v;
                }
            }
        }
        for (i, &unit) in self.unit_of_subject.iter().enumerate() {
            for c in 0..m {
                let mut s = 0.0;
                for j in 0..q {
                    s += influence[(i, j)] * big_k[(j, c)];
                }
                total[(unit, c)] += s;
            }
        }
        Ok(())
    }
}
