//! The estimating equations of the propensity model, stacked under those of an
//! outcome model.
//!
//! The parameters are the coefficients of the propensity model and, for
//! stabilised weights, the proportion treated $\pi$. With $w_i$ the weight,
//! $\eta_i$ the linear predictor, $z_i$ the covariates, $a_i$ the treatment, $p_i$ the propensity score and
//! $c_i = \partial \log w_i / \partial \eta_i$,
//!
//! $$
//! \begin{aligned}
//! \psi_i(\alpha) &= z_i (a_i - p_i), &
//! \frac{\partial \psi_i}{\partial \alpha} &= -p_i (1 - p_i) z_i z_i^\top, \cr
//! \psi_i(\pi) &= a_i - \pi, &
//! \frac{\partial \psi_i}{\partial \pi} &= -1, \cr
//! \frac{\partial w_i}{\partial \alpha} &= w_i c_i z_i, &
//! \frac{\partial w_i}{\partial \pi} &= w_i \Bigl( \frac{a_i}{\pi} - \frac{1 - a_i}{1 - \pi} \Bigr),
//! \end{aligned}
//! $$
//!
//! and $c_i$ is [`PropensityWeights::kappa`]: $-(1 - p_i)$ for a treated and
//! $p_i$ for a control subject under the average treatment effect, 1 for a
//! control subject under the effect on the treated, $-1$ for a treated subject
//! under the effect on the controls, $-p_i$ for a treated and $1 - p_i$ for a
//! control subject under overlap weights, $-1$ for a treated subject with
//! $p_i > 1/2$ and 1 for a control subject with $p_i < 1/2$ under matching
//! weights, as the average treatment effect inside the optimal subset and 0
//! outside it, and 0 otherwise.
//!
//! The equations are those of propensity weights without case weights, which
//! [`stackable`] checks.

use epistat_core::InputError;
use epistat_glm::PropensityWeights;
use epistat_glm::propensity::Stabilisation;
use epistat_linalg::{Attempt, Mat, Method, weighted_gram};

use crate::error::{Error, Result};
use crate::surv::{SurvBuf, SurvData};

/// The attempts for the stacked matrices, which are not symmetric.
pub(super) const GENERAL: [Attempt; 2] = [
    Attempt::plain(Method::PartialPivLu),
    Attempt::plain(Method::FullPivLu),
];

/// Refuses propensity weights fitted with case weights, whose estimating
/// equations the stacked variance does not hold.
pub(super) fn stackable(iptw: &PropensityWeights) -> Result<()> {
    if iptw.case_weights().is_some() {
        return Err(Error::not_applicable(
            "weights: the stacked variance takes propensity weights fitted without case weights",
        ));
    }
    Ok(())
}

/// The estimating equations of propensity weights, stacked under those of an
/// outcome model.
pub(super) trait Stacked {
    /// The number of subjects.
    fn n_subjects(&self) -> usize;

    /// The number of parameters of the weights.
    fn n_params(&self) -> usize;

    /// The estimating function of subject `i`, `n_params` values.
    fn score_into(&self, i: usize, out: &mut [f64]);

    /// The derivative of the weight of subject `i` with respect to the
    /// parameters, `n_params` values.
    fn weight_gradient_into(&self, i: usize, out: &mut [f64]);

    /// The derivative of the log weight of subject `i` with respect to the
    /// parameters, `n_params` values.
    fn log_weight_gradient_into(&self, i: usize, out: &mut [f64]);

    /// The derivative of the summed estimating functions, block diagonal.
    fn bread(&self) -> Result<Mat<f64>>;
}

impl Stacked for PropensityWeights {
    fn n_subjects(&self) -> usize {
        self.weights().len()
    }

    fn n_params(&self) -> usize {
        self.design().ncols() + usize::from(self.stabilisation() == Stabilisation::Marginal)
    }

    fn score_into(&self, i: usize, out: &mut [f64]) {
        let design = self.design();
        let p = design.ncols();
        let a = self.treatment()[i];
        let r = f64::from(u8::from(a)) - self.propensity()[i];
        for (j, o) in out.iter_mut().enumerate().take(p) {
            *o = design[(i, j)] * r;
        }
        if let Some(pi) = self.marginal() {
            out[p] = f64::from(u8::from(a)) - pi;
        }
    }

    fn weight_gradient_into(&self, i: usize, out: &mut [f64]) {
        let design = self.design();
        let p = design.ncols();
        let w = self.weights()[i];
        let f = w * self.kappa()[i];
        for (j, o) in out.iter_mut().enumerate().take(p) {
            *o = f * design[(i, j)];
        }
        if let Some(pi) = self.marginal() {
            out[p] = if self.treatment()[i] {
                w / pi
            } else {
                -w / (1.0 - pi)
            };
        }
    }

    fn log_weight_gradient_into(&self, i: usize, out: &mut [f64]) {
        let design = self.design();
        let p = design.ncols();
        let f = self.kappa()[i];
        for (j, o) in out.iter_mut().enumerate().take(p) {
            *o = f * design[(i, j)];
        }
        if let Some(pi) = self.marginal() {
            out[p] = if self.treatment()[i] {
                1.0 / pi
            } else {
                -1.0 / (1.0 - pi)
            };
        }
    }

    fn bread(&self) -> Result<Mat<f64>> {
        let (n, p) = (self.n_subjects(), self.design().ncols());
        let var: Vec<f64> = self.propensity().iter().map(|&q| q * (1.0 - q)).collect();
        let gram = weighted_gram(self.design(), &var)?;
        let k = self.n_params();
        Ok(Mat::from_fn(k, k, |i, j| {
            if i < p && j < p {
                -gram[(i, j)]
            } else if i == p && j == p {
                -(n as f64)
            } else {
                0.0
            }
        }))
    }
}

/// The units that estimating functions are summed over: the cluster of the
/// rows of each subject when there are clusters, otherwise the subject.
///
/// Returns the unit of each subject and the number of units. A subject
/// without rows is a unit of its own when there are clusters.
pub(super) fn units(
    n_subjects: usize,
    subject_of_row: &dyn Fn(usize) -> usize,
    cluster: Option<&[u32]>,
    n_clusters: usize,
) -> Result<(Vec<usize>, usize)> {
    let Some(cluster) = cluster else {
        return Ok(((0..n_subjects).collect(), n_subjects));
    };
    let mut unit = vec![usize::MAX; n_subjects];
    for (row, &c) in cluster.iter().enumerate() {
        let s = subject_of_row(row);
        let c = c as usize;
        if unit[s] == usize::MAX {
            unit[s] = c;
        } else if unit[s] != c {
            return Err(Error::inconsistent(format!(
                "cluster: the rows of subject {s} are in more than one cluster"
            )));
        }
    }
    let mut next = n_clusters;
    for u in &mut unit {
        if *u == usize::MAX {
            *u = next;
            next += 1;
        }
    }
    Ok((unit, next))
}

/// Check that every row names a subject of the weights, and that without a
/// map the rows are the subjects.
pub(super) fn check_subjects(
    n_rows: usize,
    n_subjects: usize,
    subject: Option<&[u32]>,
) -> Result<()> {
    match subject {
        None if n_rows != n_subjects => Err(Error::missing(format!(
            "subject: the data has {n_rows} rows and the weights {n_subjects} subjects, \
             so a subject for each row is needed"
        ))),
        None => Ok(()),
        Some(s) if s.len() != n_rows => Err(Error::from(InputError::Length {
            what: "subject",
            expected: n_rows,
            found: s.len(),
        })),
        Some(s) => match s.iter().position(|&v| v as usize >= n_subjects) {
            Some(row) => Err(Error::out_of_range(format!(
                "subject: row {row} names subject {} of {n_subjects}",
                s[row]
            ))),
            None => Ok(()),
        },
    }
}

/// A copy of the follow-up columns of `data` with the case weights `weight`,
/// refusing data that already has weights.
pub(super) fn with_weights(data: &SurvData<'_>, weight: Vec<f64>) -> Result<SurvBuf> {
    if data.weight().is_some() {
        return Err(Error::not_applicable(
            "data: carries case weights, but the weights come from the weighting",
        ));
    }
    let surv = data.followup();
    let mut builder = SurvBuf::builder(surv.stop().to_vec(), surv.status().to_vec())
        .n_codes(surv.n_codes())
        .weights(weight);
    if let Some(start) = surv.start() {
        builder = builder.entry(start.to_vec());
    }
    if let Some(s) = data.stratum() {
        builder = builder.strata(s.to_vec());
    }
    if let Some(s) = data.cluster() {
        builder = builder.cluster(s.to_vec());
    }
    if let Some(s) = data.id() {
        builder = builder.id(s.to_vec());
    }
    if let Some(s) = data.istate() {
        builder = builder.istate(s.to_vec());
    }
    builder.build()
}
