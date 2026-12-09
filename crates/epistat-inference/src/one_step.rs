//! The one-step correction of a plug-in estimate by its influence function.
//!
//! # Method
//!
//! A plug-in estimate $\hat\theta = \Psi(\hat P)$ evaluates the target at
//! fitted nuisance models (an outcome regression, a propensity score). Its
//! first-order bias is minus the mean of the efficient influence function
//! $D(O; \hat P)$ evaluated at those fits, so the one-step estimator \[1, 2\]
//! adds that mean back:
//!
//! $$
//! \hat\theta_1 = \hat\theta + \frac{1}{n} \sum_{i=1}^{n} D_i, \qquad D_i = D(O_i; \hat P).
//! $$
//!
//! Under the conditions that make $\hat\theta_1$ asymptotically linear, its
//! influence function is $D$ centred at its mean, and its variance is that
//! of [`Influence::variance`], which centres the values, with or without
//! clusters. [`one_step`] takes the plug-in estimates and the values $D_i$
//! uncentred, on the per-unit scale of [`crate::influence`], and returns the
//! corrected estimates with their covariance.
//!
//! # A mean with missing outcomes
//!
//! For the mean of an outcome $Y$ observed when $R = 1$, missing at random
//! given covariates $X$, with an outcome regression $m(X) = \mathbb{E}(Y \mid X, R = 1)$
//! and a response probability $\pi(X) = \Pr(R = 1 \mid X)$, the plug-in estimate is
//! the mean of the predictions and the efficient influence function is
//!
//! $$
//! \begin{aligned}
//! \hat\theta &= \frac{1}{n} \sum_{i=1}^{n} m(X_i), \cr
//! D_i &= \frac{R_i \bigl(Y_i - m(X_i)\bigr)}{\pi(X_i)} + m(X_i) - \hat\theta,
//! \end{aligned}
//! $$
//!
//! with $R_i (Y_i - m(X_i))$ taken as 0 when $Y_i$ is missing. The one-step
//! estimate is then the augmented inverse probability weighted estimator
//! \[3\], and its standard error the influence-function one. The variance
//! leaves out the uncertainty of $m$ and $\pi$ only to second order, which is
//! the property that makes the correction worth making; it is valid when
//! both are estimated well enough, and either may be misspecified for
//! consistency when the other is right.
//!
//! The same form serves a treatment effect, with $D$ the difference of the
//! two arms' terms, or any target whose efficient influence function the
//! caller can evaluate.
//!
//! # Edge cases
//!
//! Plug-in estimates that do not match the influence function's columns, or
//! are not finite, are errors. The covariance entries are `None` with fewer
//! than two clusters, as in [`Influence::variance`].
//!
//! # References
//!
//! 1. Bickel PJ, Klaassen CAJ, Ritov Y, Wellner JA. Efficient and Adaptive
//!    Estimation for Semiparametric Models. Baltimore: Johns Hopkins
//!    University Press; 1993.
//! 2. Fisher A, Kennedy EH. Visually communicating and teaching intuition for
//!    influence functions. Am Stat. 2021;75(2):162-72.
//! 3. Robins JM, Rotnitzky A, Zhao LP. Estimation of regression coefficients
//!    when some regressors are not always observed. J Am Stat Assoc.
//!    1994;89(427):846-66.

use epistat_core::{Covariance, check};

use crate::{Clusters, Error, Influence};
use epistat_stats::sum::lanes;

/// One-step corrected estimates; see the [module](self).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct OneStep {
    /// The plug-in estimates.
    pub plug_in: Vec<f64>,
    /// The mean of each column of the influence function, added to the
    /// plug-in estimate.
    pub correction: Vec<f64>,
    /// The corrected estimates, plug-in plus correction.
    pub estimate: Vec<f64>,
    /// The covariance of the corrected estimates, from the centred influence
    /// function under its own rule.
    pub covariance: Covariance,
}

impl OneStep {
    /// The standard errors, the roots of the diagonal of the covariance.
    #[must_use]
    pub fn standard_errors(&self) -> Vec<Option<f64>> {
        self.covariance.standard_errors()
    }
}

/// The one-step corrections of `plug_in`, one estimate per column of
/// `influence`, whose values are those of the efficient influence function
/// at the plug-in fits, uncentred, with the covariance clustered by
/// `clusters` or with every key its own cluster; see the [module](self).
///
/// ```
/// use epistat_inference::one_step::one_step;
/// use epistat_inference::{ClusterRule, Influence, InfluenceScale, Keys};
///
/// // The mean of y with two outcomes missing (r = 0), a constant response
/// // probability of 3/5 and an outcome model predicting 2 for everyone.
/// let y = [3.0, 1.0, 0.0, 4.0, 0.0];
/// let r = [1.0, 1.0, 0.0, 1.0, 0.0];
/// let (m, pi) = (2.0, 0.6);
/// let d: Vec<f64> = (0..5).map(|i| r[i] * (y[i] - m) / pi + m - m).collect();
/// let influence = Influence::from_values(
///     d,
///     Keys::Rows((0..5).collect()),
///     1,
///     InfluenceScale::PerUnit,
///     ClusterRule::SmallSample,
/// )?;
/// let corrected = one_step(&[m], &influence, None)?;
/// // The inverse probability weighted mean of the observed outcomes.
/// assert!((corrected.estimate[0] - (3.0 + 1.0 + 4.0) / 0.6 / 5.0).abs() < 1e-15);
/// assert!(corrected.standard_errors()[0].is_some());
/// # Ok::<(), epistat_inference::Error>(())
/// ```
///
/// # Errors
///
/// [`epistat_core::InputError::Length`] unless there is one plug-in estimate
/// per column, [`epistat_core::InputError::NotFinite`] for one that is not
/// finite, and the errors of [`Influence::variance`].
pub fn one_step(
    plug_in: &[f64],
    influence: &Influence,
    clusters: Option<&Clusters>,
) -> Result<OneStep, Error> {
    check::same_length("plug-in estimates", influence.n_columns(), plug_in.len())?;
    check::finite("plug-in estimates", plug_in)?;
    let n = influence.n_units() as f64;
    let correction: Vec<f64> = (0..influence.n_columns())
        .map(|j| lanes::sum(influence.column(j)) / n)
        .collect();
    let estimate = plug_in
        .iter()
        .zip(&correction)
        .map(|(t, c)| t + c)
        .collect();
    let covariance = influence.variance(clusters)?;
    Ok(OneStep {
        plug_in: plug_in.to_vec(),
        correction,
        estimate,
        covariance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ClusterRule, InfluenceScale, Keys};

    fn influence(values: Vec<f64>, columns: usize) -> Influence {
        let n = values.len() / columns;
        let keys = (0..u32::try_from(n).unwrap()).collect();
        Influence::from_values(
            values,
            Keys::Rows(keys),
            columns,
            InfluenceScale::PerUnit,
            ClusterRule::SmallSample,
        )
        .unwrap()
    }

    #[test]
    fn a_centred_influence_leaves_the_estimate() {
        let psi = influence(vec![1.0, -2.0, 0.5, 0.5], 1);
        let corrected = one_step(&[3.0], &psi, None).unwrap();
        assert_eq!(corrected.correction, vec![0.0]);
        assert_eq!(corrected.estimate, vec![3.0]);
        assert_eq!(corrected.covariance, psi.variance(None).unwrap());
    }

    #[test]
    fn each_column_is_corrected_by_its_mean() {
        let psi = influence(vec![1.0, 2.0, 3.0, 0.0, 0.0, 4.0], 2);
        let corrected = one_step(&[10.0, 20.0], &psi, None).unwrap();
        assert_eq!(corrected.estimate, vec![12.0, 20.0 + 4.0 / 3.0]);
        // Shifting the values by a constant changes the correction, not the
        // covariance.
        let shifted = influence(vec![2.0, 3.0, 4.0, 0.0, 0.0, 4.0], 2);
        let other = one_step(&[10.0, 20.0], &shifted, None).unwrap();
        assert_eq!(other.estimate[0], 13.0);
        let (a, b) = (corrected.standard_errors(), other.standard_errors());
        assert!((a[0].unwrap() - b[0].unwrap()).abs() < 1e-15);
    }

    #[test]
    fn refuses_bad_input() {
        let psi = influence(vec![1.0, 2.0, 3.0], 1);
        assert!(one_step(&[1.0, 2.0], &psi, None).is_err());
        assert!(one_step(&[f64::NAN], &psi, None).is_err());
        let clusters = Clusters::from_codes(&[0, 1]);
        assert!(one_step(&[1.0], &psi, Some(&clusters)).is_err());
    }
}
