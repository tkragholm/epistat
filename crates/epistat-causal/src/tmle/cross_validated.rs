//! Cross-validated targeted maximum likelihood estimation (CV-TMLE) of the
//! effect in the population.
//!
//! # What it estimates
//!
//! The means $\mathbb{E}[Y(1)]$ and $\mathbb{E}[Y(0)]$ and their difference and ratio, as
//! [`super::tmle`], from out-of-fold predictions such as
//! [`crate::crossfit::cross_fit`] gives. Zheng and van der Laan (2010) fit
//! the initial models on the training sample of each fold, target them on
//! the validation sample, and average the plug-in estimates of the
//! validation samples. The estimator keeps the efficient influence function
//! of the targeted estimator when the learners are flexible enough to
//! overfit, where the targeted estimator on predictions from models fitted
//! to every person can be biased and its variance too small.
//!
//! # Algorithm
//!
//! With the folds $v = 1, \dots, V$, the persons $I_v$ of fold $v$ and their
//! weight $W_v = \sum_{I_v} w$, and the predictions $Q_a$ and $g$ of each
//! person from the models fitted outside its fold, mapped to $[0, 1]$ and
//! bounded as [`super::tmle`] maps and bounds them:
//!
//! $$
//! \begin{aligned}
//! \operatorname{logit} Q^\ast_a &= \operatorname{logit} Q_a + \epsilon_a H_a \quad \text{(or } {}+ \epsilon_a \text{, the weighted form)} \cr
//! &\text{with } \epsilon_a \text{ solving } \textstyle\sum_i w_i H_{a,i} (Y^\ast_i - Q^\ast_{a,i}) = 0 \text{ over every person} \cr
//! \psi_{a,v} &= \textstyle\sum_{I_v} w Q^\ast_a / W_v \cr
//! \hat\theta_a &= V^{-1} \textstyle\sum_v \psi_{a,v} \cr
//! \mathrm{IF}_ {a,i} &= w_i \bigl[ \mathbf{1}(A_i = a) / g_{a,i} \thinspace (Y_i - Q^\ast_{a,i}) + Q^\ast_{a,i} - \psi_{a,v(i)} \bigr] / (V W_{v(i)})
//! \end{aligned}
//! $$
//!
//! The fluctuation is fitted once, to the pooled out-of-fold predictions,
//! which minimises the cross-validated risk of the fluctuated models, the
//! choice of $\epsilon$ in Zheng and van der Laan; [`super::Fluctuation`]
//! chooses its form and the solver is that of [`super::tmle`]. The estimate is
//! the mean of the validation plug-ins. The influence function is that of the
//! mean of the fold estimates, centred within each fold, so its variance
//! without clusters, $\sum_i \mathrm{IF}_ {a,i}^2$, is the cross-validated
//! variance
//!
//! $$
//! \frac{1}{V^2} \sum_v \frac{1}{n_v} P_v \mathrm{IF}_ v^2
//! $$
//!
//! of the fold estimates, which with folds of equal size is $\sigma^2 / n$
//! with Zheng and van der Laan's
//! $\sigma^2 = V^{-1} \sum_v P_v \mathrm{IF}_ v^2$. With clusters the cluster
//! sums are centred and multiplied by $G / (G - 1)$
//! (`ClusterRule::SmallSample`); without them every person is a unit and
//! there is no factor (`ClusterRule::NoSmallSample`), where [`super::tmle`]
//! has `tmle`'s $n - 1$ divisor.
//!
//! With folds of equal weight the estimate is the plug-in of
//! [`super::tmle`] on the same predictions, and the two differ in the
//! variance: the centring within folds and the divisor. With folds of
//! unequal weight the pooled fluctuation solves the score equation of every
//! person and the fold means weigh the folds equally, so [`super::TmleFit::score`]
//! of the fold-averaged estimator is not 0 but of the order of the
//! differences in fold weight times the fold scores.
//!
//! The variance treats the predictions as given, which is right for
//! out-of-fold predictions. [`super::TmleFit::initial`] is the fold-averaged
//! plug-in of the predictions before targeting.
//!
//! The reference is the estimator written out in R from the same folds and
//! out-of-fold predictions; `tmle3`, which has CV-TMLE, is not on CRAN.
//!
//! # References
//!
//! 1. Zheng W, van der Laan MJ. Asymptotic theory for cross-validated
//!    targeted maximum likelihood estimation. U.C. Berkeley Division of
//!    Biostatistics Working Paper Series. 2010;Working Paper 273.
//! 2. Zheng W, van der Laan MJ. Cross-validated targeted minimum-loss-based
//!    estimation. In: van der Laan MJ, Rose S. Targeted learning: causal
//!    inference for observational and experimental data. New York: Springer;
//!    2011. p. 459-74.

use epistat_core::Estimand;

use super::{
    Fluctuation, PlugIn, Settings, Targeting, TmleFit, TmleInput, check_propensity, finish,
    fluctuate, prepare,
};
use crate::error::{Error, Result};
use crate::shared::{binary_predictions, check_finite, check_len, compensated, rule};
use crate::superlearner::check_given;

/// The cross-validated targeted estimator of the effect in the population on
/// out-of-fold predictions, `fold` the fold of each person numbered from 0,
/// as the module documentation describes.
///
/// The options are those of [`super::Tmle::fit_predictions`] for the effect
/// in the population.
/// The weights of the input are the case weights of the fluctuation and of
/// the fold means. [`crate::crossfit::cross_fit`] gives predictions and folds
/// for it:
///
/// ```
/// use epistat_causal::Family;
/// use epistat_causal::prelude::*;
/// use epistat_linalg::Mat;
/// use epistat_causal::crossfit::{CrossFitInput, CrossFitOptions, cross_fit};
/// use epistat_causal::superlearner::{FoldAssignment, GlmLearner};
///
/// let n = 200;
/// let x = Mat::from_fn(n, 2, |i, j| ((i * (j + 3)) % 17) as f64 / 17.0);
/// // The treatment and the outcome depend on the first covariate.
/// let treatment: Vec<bool> = (0..n)
///     .map(|i| (i * 7) % 10 < if x[(i, 0)] > 0.5 { 7 } else { 3 })
///     .collect();
/// let outcome: Vec<f64> = (0..n)
///     .map(|i| {
///         let base = if x[(i, 0)] > 0.3 { 5 } else { 3 };
///         f64::from(u8::from((i * 13) % 10 < base + usize::from(treatment[i]) * 2))
///     })
///     .collect();
/// let data = CrossFitInput {
///     outcome: &outcome,
///     treatment: &treatment,
///     covariates: x.as_ref(),
///     weight: None,
///     cluster: None,
/// };
/// let glm = GlmLearner::default();
/// let options = CrossFitOptions::new(FoldAssignment::seeded(5, Seed(2)), Family::Binomial);
/// let fitted = cross_fit(&data, &glm, &glm, &options)?;
/// let fit = Tmle::new(Estimand::Ate, Family::Binomial)
///     .fit_cross_validated(&fitted.input(&data), &fitted.fold)?;
/// assert!(fit.difference().se.is_some());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// The errors of [`super::tmle`] for the effect in the population;
/// [`Error::Input`] for `fold` without one entry per person;
/// [`Error::Invalid`] for an estimand other than the ATE, fewer than two
/// folds, a fold number without persons and a fold without persons of
/// positive weight.
pub(super) fn cv_tmle(input: &TmleInput<'_>, fold: &[usize], opts: &Settings) -> Result<TmleFit> {
    if opts.estimand != Estimand::Ate {
        return Err(Error::invalid(
            "estimand",
            "cross-validated TMLE estimates the effect in the population",
        ));
    }
    let p = prepare(
        input.outcome,
        input.treatment,
        input.weight,
        input.cluster,
        opts,
    )?;
    let n = p.w.len();
    check_len("mu1", input.predictions.treated.len(), n)?;
    check_len("mu0", input.predictions.control.len(), n)?;
    check_len("propensity", input.propensity.len(), n)?;
    check_len("fold", fold.len(), n)?;
    check_finite("mu1", input.predictions.treated)?;
    check_finite("mu0", input.predictions.control)?;
    let count = check_given(fold)?;
    let ([mu1, mu0], n_clamped) = binary_predictions(
        input.outcome,
        [
            ("mu1", input.predictions.treated),
            ("mu0", input.predictions.control),
        ],
        opts.clamp_predictions,
    )?;
    check_propensity(input.propensity)?;
    let scale = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .map(|&x| ((x - p.lower) / p.width).clamp(p.delta, 1.0 - p.delta))
            .collect()
    };
    let (q1, q0) = (scale(&mu1), scale(&mu0));
    let g = input.propensity;
    let weight_of = |v: usize| compensated((0..n).filter(|&i| fold[i] == v).map(|i| p.w[i]));
    let fold_weight: Vec<f64> = (0..count).map(weight_of).collect();
    if let Some(v) = fold_weight.iter().position(|&s| s <= 0.0) {
        return Err(Error::invalid_at(
            "fold",
            v,
            "has no person of positive weight",
        ));
    }
    let f = fluctuate(&p, &q1, &q0, g, opts)?;
    let back = |x: f64| x * p.width + p.lower;
    #[expect(clippy::cast_precision_loss, reason = "a count of folds")]
    let folds = count as f64;
    // The mean over the folds of each fold's weighted mean of `values`, and
    // each fold's mean.
    let fold_means = |values: &[f64]| -> (f64, Vec<f64>) {
        let means: Vec<f64> = (0..count)
            .map(|v| {
                compensated((0..n).filter(|&i| fold[i] == v).map(|i| p.w[i] * values[i]))
                    / fold_weight[v]
            })
            .collect();
        (compensated(means.iter().copied()) / folds, means)
    };
    let initial = {
        let b1: Vec<f64> = q1.iter().map(|&q| back(q)).collect();
        let b0: Vec<f64> = q0.iter().map(|&q| back(q)).collect();
        PlugIn::new(fold_means(&b1).0, fold_means(&b0).0)
    };
    let [s0, s1] = [0, 1].map(|j| f.targeted[j].iter().map(|&q| back(q)).collect::<Vec<f64>>());
    let y = p.outcome;
    let [(mean1, if1), (mean0, if0)] = [(1, &s1), (0, &s0)].map(|(j, s)| {
        let (mean, per_fold) = fold_means(s);
        let ga = &f.g[j];
        let influence: Vec<f64> = (0..n)
            .map(|i| {
                let v = fold[i];
                let own = f64::from(u8::from(p.treatment[i] == (j == 1)));
                p.w[i] * (own / ga[i] * (y[i] - s[i]) + s[i] - per_fold[v])
                    / (folds * fold_weight[v])
            })
            .collect();
        (mean, influence)
    });
    let n_truncated = g
        .iter()
        .filter(|&&x| x < p.bound || 1.0 - x < p.bound0)
        .count();
    let targeting = if opts.fluctuation == Fluctuation::Weighted {
        Targeting::Weighted { epsilon: f.epsilon }
    } else {
        Targeting::Fluctuation {
            epsilon: f.epsilon,
            iterations: f.iterations,
        }
    };
    let result = finish(
        &p,
        [mean1, mean0],
        initial,
        [&if1, &if0],
        None,
        (
            s1.into_iter().map(Some).collect(),
            s0.into_iter().map(Some).collect(),
        ),
        targeting,
        n_truncated,
        rule(p.cluster.is_some()),
        opts,
    )?;
    Ok(TmleFit {
        fluctuation_root: f.root,
        n_clamped,
        ..result
    })
}
