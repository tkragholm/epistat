//! The difference between two prediction models in the Brier score or the area
//! under the curve, with the standard error from the paired influence
//! functions, as the contrasts of `riskRegression::Score` (`contrasts = TRUE`).
//!
//! Two models scored on the same rows have influence functions $\mathrm{IF}_ a$ and
//! $\mathrm{IF}_ b$ for the same metric, each with the first-order error of the estimate
//! as its mean. The estimand is the difference $\theta_a - \theta_b$ of the two metrics, estimated by $\hat\theta_a - \hat\theta_b$. It has the influence function $\mathrm{IF}_ a -
//! \mathrm{IF}_ b$, and its standard error is
//!
//! $$
//! \mathrm{se} = \mathrm{sd}(\mathrm{IF}_ a - \mathrm{IF}_ b) / \sqrt{N},
//! $$
//!
//! with $\mathrm{sd}$ taking the
//! divisor $N - 1$, which allows for the two estimates being computed on the
//! same rows and, when the censoring distribution is estimated, from the same
//! weights. The limits are $\text{difference} \pm z \thinspace \mathrm{se}$ with $z$ the $1 - (1 - \text{level}) / 2$
//! quantile of the normal distribution, and the p-value is
//!
//! $$
//! 2 \bigl(1 - \Phi(\lvert \text{difference} / \mathrm{se} \rvert)\bigr),
//! $$
//!
//! the Wald test that the two scores are equal.
//!
//! Compare a model with the null model by scoring both with
//! [`ScoreOptions::influence`](super::score::ScoreOptions::influence)
//! and passing [`null_brier`](super::score::null_brier)'s score as the
//! reference, as `Score` does with `null.model = TRUE`. The influence of the
//! scores is that of the options they were made with, so a Cox censoring model
//! or the Kaplan-Meier estimate enters as it did there, and a conservative
//! standard error stays conservative.
//!
//! # Differences from `Score`
//!
//! - The difference is `None` where either metric is undefined, and the
//!   standard error and the p-value are `None` where the influence function of
//!   the difference is constant, so that its variance is 0.
//! - Both scores must come from the same data, rows and times. `Score` always
//!   scores its models together.
//! - The difference of the index of prediction accuracy is not computed;
//!   `Score` gives no contrast for it.
//!
//! # References
//!
//! 1. Gerds TA, Kattan MW. Medical Risk Prediction Models: With Ties to
//!    Machine Learning. Chapman and Hall/CRC, 2021.
//! 2. Ozenne B, Sorensen AL, Scheike T, Torp-Pedersen C, Gerds TA.
//!    riskRegression: predicting the risk of an event using Cox regression
//!    models. R J 2017;9(2):440-60. doi:10.32614/RJ-2017-062

use epistat_core::Level;
use epistat_inference::Influence;

use super::score::{Auc, ScoreBrier, se_of};
use crate::error::{Error, Result};

pub(crate) mod engine;
pub(crate) use engine::*;

/// The difference between two models at each time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ScoreContrast {
    pub(crate) times: Vec<f64>,
    pub(crate) difference: Vec<Option<f64>>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) lower: Vec<Option<f64>>,
    pub(crate) upper: Vec<Option<f64>>,
    pub(crate) p_value: Vec<Option<f64>>,
    pub(crate) n_used: usize,
}

impl ScoreContrast {
    /// The times.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The model minus the reference.
    #[must_use]
    pub fn difference(&self) -> &[Option<f64>] {
        &self.difference
    }

    /// The standard error of the difference.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The lower confidence limit.
    #[must_use]
    pub fn lower(&self) -> &[Option<f64>] {
        &self.lower
    }

    /// The upper confidence limit.
    #[must_use]
    pub fn upper(&self) -> &[Option<f64>] {
        &self.upper
    }

    /// The p-value of the Wald test of a difference of 0.
    #[must_use]
    pub fn p_value(&self) -> &[Option<f64>] {
        &self.p_value
    }

    /// The number of rows of positive weight.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

fn contrast(
    times: &[f64],
    n_used: usize,
    model: &[Option<f64>],
    reference: &[Option<f64>],
    model_influence: Option<&Influence>,
    reference_influence: Option<&Influence>,
    opts: ContrastOptions,
) -> Result<ScoreContrast> {
    let (Some(a), Some(b)) = (model_influence, reference_influence) else {
        return Err(Error::fit(
            "the scores need their influence functions: compute them with standard errors \
             and RowInfluence::Keep",
        ));
    };
    if a.keys() != b.keys() {
        return Err(Error::fit(
            "the two influence functions must be of the same rows",
        ));
    }
    if model.len() != times.len() || reference.len() != times.len() {
        return Err(Error::fit("a score must have one value per time"));
    }
    if a.n_columns() != times.len() || b.n_columns() != times.len() {
        return Err(Error::fit(
            "the influence function of a score must have one column per time",
        ));
    }
    let z = epistat_stats::dist::normal::quantile(opts.level.upper_probability());
    let mut out = ScoreContrast {
        times: times.to_vec(),
        difference: Vec::new(),
        se: Vec::new(),
        lower: Vec::new(),
        upper: Vec::new(),
        p_value: Vec::new(),
        n_used,
    };
    for j in 0..times.len() {
        let (Some(x), Some(y)) = (model[j], reference[j]) else {
            for v in [
                &mut out.difference,
                &mut out.se,
                &mut out.lower,
                &mut out.upper,
                &mut out.p_value,
            ] {
                v.push(None);
            }
            continue;
        };
        let delta = x - y;
        let diff: Vec<f64> = a
            .column(j)
            .iter()
            .zip(b.column(j))
            .map(|(x, y)| x - y)
            .collect();
        let se = se_of(&diff, a.keys())?.filter(|&s| s > 0.0);
        out.difference.push(Some(delta));
        out.se.push(se);
        out.lower.push(se.map(|s| delta - z * s));
        out.upper.push(se.map(|s| delta + z * s));
        out.p_value
            .push(se.map(|s| epistat_stats::dist::normal::two_sided_p(delta / s)));
    }
    Ok(out)
}
