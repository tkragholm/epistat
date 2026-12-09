//! The positions and lines of a normal quantile plot, as R's `ppoints`,
//! `qqnorm` and `qqline`.
//!
//! # Plotting positions
//!
//! The $i$-th of $n$ ordered values is plotted against the normal quantile
//! of the probability
//!
//! $$
//! p_i = \frac{i - a}{n + 1 - 2a}, \qquad i = 1, \dots, n,
//! $$
//!
//! with $a = 3/8$ for $n \le 10$ and $a = 1/2$ above, R's default rule
//! ([`ppoints`]). $a = 3/8$ is Blom's position, which makes the normal
//! quantile of $p_i$ nearly the expected $i$-th order statistic of a normal
//! sample \[1\]; $a = 1/2$ is Hazen's. [`ppoints_with`] takes any $a$ in
//! $[0, 1]$.
//!
//! # The plot and its line
//!
//! [`qqnorm`] pairs each value, in the order given, with the normal quantile
//! $\Phi^{-1}(p_r)$ of its rank $r$ among the values, ties ranked by their order,
//! as R's `qnorm(ppoints(n))[order(order(y))]`. [`qqline`] gives the line
//! through the pairs of the first and third quartiles: with $q_1$, $q_3$ the
//! type 7 sample quartiles and $z_p = \Phi^{-1}(p)$,
//!
//! $$
//! \text{slope} = \frac{q_3 - q_1}{z_{0.75} - z_{0.25}}, \qquad
//! \text{intercept} = q_1 - \text{slope} \cdot z_{0.25},
//! $$
//!
//! which is R's `qqline(y)`; the intercept is formed as R forms it, from the
//! first quartile.
//!
//! # References
//!
//! 1. Blom G. Statistical Estimates and Transformed Beta-Variables. New York:
//!    Wiley; 1958.
//! 2. Chambers JM, Cleveland WS, Kleiner B, Tukey PA. Graphical Methods for
//!    Data Analysis. Belmont: Wadsworth; 1983. Chapter 6.

use epistat_core::{InputError, check};

use crate::Error;
use crate::dist::normal;
use crate::quantile::type7;

/// The plotting positions $(i - a) / (n + 1 - 2a)$ of $n$ ordered values
/// with R's default $a$: $3/8$ for $n \le 10$, $1/2$ above. Empty for
/// $n = 0$.
///
/// ```
/// use epistat_stats::quantile_plot::ppoints;
///
/// // (i - 3/8) / (4 + 1/4): 5/34, 13/34, 21/34, 29/34.
/// let p = ppoints(4);
/// assert!((p[0] - 5.0 / 34.0).abs() < 1e-16 && (p[3] - 29.0 / 34.0).abs() < 1e-16);
/// assert_eq!(ppoints(12)[0], 0.5 / 12.0);
/// ```
#[must_use]
pub fn ppoints(n: usize) -> Vec<f64> {
    let a = if n <= 10 { 3.0 / 8.0 } else { 0.5 };
    positions(n, a)
}

/// The plotting positions $(i - a) / (n + 1 - 2a)$ of $n$ ordered values.
///
/// # Errors
///
/// [`InputError::Domain`] for $a$ outside $[0, 1]$ or not finite.
pub fn ppoints_with(n: usize, a: f64) -> Result<Vec<f64>, Error> {
    if !(0.0..=1.0).contains(&a) {
        return Err(InputError::Domain {
            what: "a",
            value: a,
            domain: "[0, 1]",
            row: None,
        }
        .into());
    }
    Ok(positions(n, a))
}

fn positions(n: usize, a: f64) -> Vec<f64> {
    let denominator = n as f64 + 1.0 - 2.0 * a;
    (1..=n).map(|i| (i as f64 - a) / denominator).collect()
}

/// The points of a normal quantile plot of [`qqnorm`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct NormalQq {
    /// The normal quantile of each value's plotting position, R's `x`.
    pub theoretical: Vec<f64>,
    /// The values in the order given, R's `y`.
    pub sample: Vec<f64>,
}

/// The line of [`qqline`], $y = \text{intercept} + \text{slope} \cdot x$.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QqLine {
    /// The value of the line at the theoretical quantile 0.
    pub intercept: f64,
    /// The rise per theoretical quantile.
    pub slope: f64,
}

/// The normal quantile plot of `values`, each paired with the normal
/// quantile of its rank's plotting position, as R's `qqnorm(values)`.
///
/// ```
/// use epistat_stats::quantile_plot::{ppoints, qqnorm};
/// use epistat_stats::dist::normal;
///
/// let qq = qqnorm(&[2.0, -1.0, 0.5])?;
/// let p = ppoints(3);
/// assert_eq!(qq.theoretical, [normal::quantile(p[2]), normal::quantile(p[0]), normal::quantile(p[1])]);
/// # Ok::<(), epistat_stats::Error>(())
/// ```
///
/// # Errors
///
/// [`InputError::Empty`] for no values and [`InputError::NotFinite`] for a
/// value that is NaN or infinite.
pub fn qqnorm(values: &[f64]) -> Result<NormalQq, Error> {
    check::non_empty("values", values.len())?;
    check::finite("values", values)?;
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[a].total_cmp(&values[b]));
    let p = ppoints(values.len());
    let mut theoretical = vec![0.0; values.len()];
    for (rank, &i) in order.iter().enumerate() {
        theoretical[i] = normal::quantile(p[rank]);
    }
    Ok(NormalQq {
        theoretical,
        sample: values.to_vec(),
    })
}

/// The line through the first and third quartiles of `values` and of the
/// standard normal, as R's `qqline(values)`.
///
/// ```
/// use epistat_stats::quantile_plot::qqline;
///
/// let line = qqline(&[1.0, 2.0, 3.0, 4.0, 5.0])?;
/// assert!((line.intercept - 3.0).abs() < 1e-15);
/// # Ok::<(), epistat_stats::Error>(())
/// ```
///
/// # Errors
///
/// As [`qqnorm`].
pub fn qqline(values: &[f64]) -> Result<QqLine, Error> {
    check::non_empty("values", values.len())?;
    check::finite("values", values)?;
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let quartile = |p: f64| type7(&sorted, p).ok_or(InputError::Empty { what: "values" });
    let (q1, q3) = (quartile(0.25)?, quartile(0.75)?);
    let (x1, x3) = (normal::quantile(0.25), normal::quantile(0.75));
    let slope = (q3 - q1) / (x3 - x1);
    Ok(QqLine {
        intercept: q1 - slope * x1,
        slope,
    })
}
