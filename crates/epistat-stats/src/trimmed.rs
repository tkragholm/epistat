//! The trimmed mean, its standard error from the winsorised variance, and
//! its influence function.
//!
//! # Method
//!
//! With $n$ values, order statistics $x_{(1)} \le \dots \le x_{(n)}$, a share $t$ in
//! $[0, 1/2)$ trimmed from each end and $g = \lfloor n t \rfloor$, the trimmed mean
//! is the mean of the values left after dropping the $g$ smallest and the
//! $g$ largest, R's `mean(x, trim = t)`:
//!
//! $$
//! \bar x_t = \frac{1}{n - 2 g} \sum_{i=g+1}^{n-g} x_{(i)}.
//! $$
//!
//! It estimates the trimmed mean $\mu_t$ of the distribution, the mean of its
//! middle $1 - 2t$ share.
//!
//! Winsorising replaces each value below $x_{(g+1)}$ by $x_{(g+1)}$ and each above
//! $x_{(n-g)}$ by $x_{(n-g)}$. With $w_i$ the winsorised values, $\bar w$ their
//! mean and $s_w^2$ their variance with the $n - 1$ divisor, the standard
//! error is that of Tukey and McLaughlin \[1\], R's `WRS2::trimse` \[3\]:
//!
//! $$
//! \mathrm{se} = \frac{s_w}{(1 - 2 t) \sqrt{n}}.
//! $$
//!
//! The influence function of the trimmed mean at a distribution is the
//! winsorised value, centred and divided by $1 - 2 t$ \[2\]. Evaluated at
//! the sample, per unit in the order of the input,
//!
//! $$
//! \psi_i = \frac{w_i - \bar w}{1 - 2 t}
//! $$
//!
//! on the scale $\bar x_t - \mu_t \approx \frac{1}{n} \sum_i \psi_i$ of
//! `epistat_inference::influence`, whose variance with the $n - 1$ divisor
//! (`ClusterRule::SmallSample` there) is $\mathrm{se}^2$ above.
//!
//! The sums run over the fixed lanes of [`crate::sum::lanes`], so the
//! results do not depend on the platform or the number of threads.
//!
//! # Edge cases
//!
//! No values, a value that is not finite and a share outside $[0, 1/2)$ are
//! errors. With one value the standard error is `None`. With $t = 0$ the
//! trimmed mean is the mean, and the standard error that of the mean.
//!
//! # References
//!
//! 1. Tukey JW, McLaughlin DH. Less vulnerable confidence and significance
//!    procedures for location based on a single sample: trimming /
//!    winsorization 1. Sankhya A. 1963;25(3):331-52.
//! 2. Hampel FR, Ronchetti EM, Rousseeuw PJ, Stahel WA. Robust Statistics:
//!    The Approach Based on Influence Functions. New York: Wiley; 1986.
//!    Section 2.3.
//! 3. Wilcox RR. Introduction to Robust Estimation and Hypothesis Testing.
//!    4th ed. London: Academic Press; 2017. Section 3.5.

use epistat_core::{InputError, check};

use crate::Error;
use crate::sum::lanes;

/// A trimmed mean with its standard error and influence values; see the
/// [module](self).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct TrimmedMean {
    /// The trimmed mean.
    pub estimate: f64,
    /// The share $t$ trimmed from each end.
    pub share: f64,
    /// The number of values $g = \lfloor n t \rfloor$ dropped from each end.
    pub trimmed: usize,
    /// The variance of the winsorised values, with the $n - 1$ divisor;
    /// `None` for one value.
    pub winsorised_variance: Option<f64>,
    /// The standard error $s_w / ((1 - 2 t) \sqrt{n})$; `None` for one value.
    pub se: Option<f64>,
    /// The influence function, one value per input value in its order, on
    /// the per-unit scale.
    pub influence: Vec<f64>,
}

/// The mean of `values` with the share `share` trimmed from each end, its
/// standard error and influence values; see the [module](self).
///
/// ```
/// use epistat_stats::trimmed::trimmed_mean;
///
/// let x = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 35.0];
/// // R: mean(x, trim = 0.1) is the mean of the eight middle values.
/// let t = trimmed_mean(&x, 0.1)?;
/// assert_eq!(t.trimmed, 1);
/// assert!((t.estimate - 4.375).abs() < 1e-15);
/// assert_eq!(t.influence.len(), 10);
/// # Ok::<(), epistat_stats::Error>(())
/// ```
///
/// # Errors
///
/// [`InputError::Empty`] for no values, [`InputError::NotFinite`] for a value
/// that is not finite, and [`InputError::Domain`] for a share outside
/// $[0, 1/2)$.
pub fn trimmed_mean(values: &[f64], share: f64) -> Result<TrimmedMean, Error> {
    check::non_empty("values", values.len())?;
    check::finite("values", values)?;
    if !(0.0..0.5).contains(&share) {
        return Err(InputError::Domain {
            what: "share",
            value: share,
            domain: "[0, 0.5)",
            row: None,
        }
        .into());
    }
    let n = values.len();
    let nf = n as f64;
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "n t lies in [0, n / 2), a whole number of values after floor"
    )]
    let g = (nf * share).floor() as usize;
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let kept = &sorted[g..n - g];
    let estimate = lanes::sum(kept) / kept.len() as f64;
    let (low, high) = (sorted[g], sorted[n - 1 - g]);
    let winsorised: Vec<f64> = values.iter().map(|v| v.clamp(low, high)).collect();
    let centre = lanes::sum(&winsorised) / nf;
    let scale = 1.0 - 2.0 * share;
    let influence = winsorised.iter().map(|w| (w - centre) / scale).collect();
    let winsorised_variance =
        (n > 1).then(|| lanes::centred_squares(&winsorised, centre) / (nf - 1.0));
    let se = winsorised_variance.map(|v| v.sqrt() / (scale * nf.sqrt()));
    Ok(TrimmedMean {
        estimate,
        share,
        trimmed: g,
        winsorised_variance,
        se,
        influence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_trimming_is_the_mean_and_its_standard_error() {
        let x = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
        let t = trimmed_mean(&x, 0.0).unwrap();
        assert_eq!(t.estimate, 5.0);
        assert_eq!(t.trimmed, 0);
        // var(x) = 32 / 7.
        let se = (32.0_f64 / 7.0 / 8.0).sqrt();
        assert!((t.se.unwrap() - se).abs() < 1e-15);
        let psi: Vec<f64> = x.iter().map(|v| v - 5.0).collect();
        assert_eq!(t.influence, psi);
    }

    #[test]
    fn the_influence_gives_the_standard_error() {
        let x = [0.3, -1.2, 4.0, 2.2, 0.9, 7.5, -0.4, 1.1, 1.9, 0.2, 3.3];
        let t = trimmed_mean(&x, 0.2).unwrap();
        let n = x.len() as f64;
        let variance = t.influence.iter().map(|p| p * p).sum::<f64>() / (n * (n - 1.0));
        assert!((variance.sqrt() - t.se.unwrap()).abs() < 1e-15);
        assert!(t.influence.iter().sum::<f64>().abs() < 1e-14);
    }

    #[test]
    fn edges() {
        let one = trimmed_mean(&[3.0], 0.2).unwrap();
        assert_eq!(
            (one.estimate, one.se, one.influence),
            (3.0, None, vec![0.0])
        );
        assert!(trimmed_mean(&[], 0.1).is_err());
        assert!(trimmed_mean(&[1.0, f64::NAN], 0.1).is_err());
        assert!(trimmed_mean(&[1.0, 2.0], 0.5).is_err());
        assert!(trimmed_mean(&[1.0, 2.0], -0.1).is_err());
        assert!(trimmed_mean(&[1.0, 2.0], f64::NAN).is_err());
    }
}
