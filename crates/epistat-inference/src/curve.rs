//! The contrast curve of a spline term against a reference value.
//!
//! # Method
//!
//! A model with a spline term has $g(\mathbb{E} y) = \dots + B(x)^\top b$, with $B$ a
//! [`Basis`] and $b$ the coefficients of its functions, and a covariance $V$
//! of $b$ from the fit (model-based or robust, as the caller prefers). The
//! contrast of $x$ against the reference value $x_0$ is
//!
//! $$
//! \begin{aligned}
//! l(x) &= d(x)^\top b, \qquad d(x) = B(x) - B(x_0), \cr
//! \mathrm{se}(x) &= \sqrt{d(x)^\top V d(x)}.
//! \end{aligned}
//! $$
//!
//! The intercept and every other term of the model cancel, so the curve is 0
//! with a standard error of 0 at $x_0$. This is `rms::Predict` with
//! `ref.zero = TRUE`, and `Epi::ci.lin` with a contrast matrix of the rows
//! $d(x)$. On a log or logit link, the exponential of the curve and its limits
//! is a ratio.
//!
//! The confidence level is a [`Level`] of confidence $1 - \alpha$.
//! [`Band::Pointwise`] gives the limits $l(x) \mp z \thinspace \mathrm{se}(x)$ with
//! $z = \Phi^{-1}(1 - \alpha / 2)$, the level's upper probability, each
//! covering its own $l(x)$ with probability $1 - \alpha$. [`Band::SupT`]
//! gives limits with the sup-t critical value $c$
//! of [`crate::simultaneous::sup_t_from_covariance`], the $1 - \alpha$ quantile
//! of the largest absolute standardised deviation over the grid, so that the
//! band covers the whole curve over the grid with probability $1 - \alpha$. The
//! covariance of the curve over the grid is $D V D^\top$, with $D$ the stacked rows
//! $d(x)$. The reference point has no variance and no deviation, so it does not
//! enter the maximum, and a curve with no other point has $c = z$. The
//! covariance over a grid has at most the rank of $V$, so the replicates are
//! drawn for the coefficients, $b = \operatorname{diag}(s) L z$ with $L L^\top$ the correlation
//! of $V$ and $s$ its standard deviations, and mapped to the curve, which gives
//! the same distribution as the $G \times G$ covariance without factoring it. The
//! coefficients must have positive variances for the band.
//!
//! # Accuracy
//!
//! The values are sums of a few products, so they agree with R to the rounding
//! of the basis and of the covariance that R prints, about $10^{-13}$ relative.
//! The curve takes the basis as it is, outside the knots too: a restricted
//! cubic or natural spline is linear there, which is a modelling assumption
//! and not a result. The uncertainty from choosing the knots by the data is
//! not part of $V$, as in R.
//!
//! # References
//!
//! 1. Harrell FE. Regression Modeling Strategies. 2nd ed. Springer; 2015.
//!    Section 2.4.
//! 2. Montiel Olea JL, Plagborg-Moller M. Simultaneous confidence bands:
//!    theory, implementation, and an application to SVARs. J Appl Econom.
//!    2019;34(1):1-17.

use epistat_core::{Bootstrap, Coverage, Estimate, InputError, Interval, Level, check};
use epistat_linalg::MatRef;
use epistat_linalg::basis::Basis;
use epistat_rng::{Stream, replicate_seed};
use epistat_stats::dist::normal;
use epistat_stats::quantile;
use epistat_stats::sum::lanes;
use rayon::prelude::*;

use crate::simultaneous::{correlation, lower_cholesky};
use crate::{Error, check_length, empty};

/// How far a covariance matrix may be from symmetric, relative to the
/// geometric mean of its two diagonal entries (see `pooling`).
const SYMMETRY: f64 = 1e-8;

/// The kind of confidence limits of a curve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Band {
    /// Each point has its own interval of coverage $1 - \alpha$.
    Pointwise,
    /// The band covers the curve over the whole grid at once, with a sup-t
    /// critical value from the simulated replicates of the [`Bootstrap`].
    SupT(Bootstrap),
}

/// One grid point of a [`ContrastCurve`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CurvePoint {
    /// The grid value.
    pub x: f64,
    /// The contrast of `x` against the reference, with its standard error
    /// and the limits $\text{estimate} \mp c \thinspace \mathrm{se}$, $c$ the
    /// critical value, at the curve's level. Under
    /// [`Band::SupT`] the interval's coverage is
    /// [`Coverage::Simultaneous`] with
    /// the sup-t value. There is no p-value.
    pub estimate: Estimate,
}

/// A contrast curve and its limits, one [`CurvePoint`] per grid value in the
/// order of the grid.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ContrastCurve {
    /// The points of the curve.
    pub points: Vec<CurvePoint>,
    /// The critical value that multiplies the standard errors: the normal
    /// quantile for [`Band::Pointwise`], the sup-t value for [`Band::SupT`].
    pub critical: f64,
    /// The level of the limits.
    pub level: Level,
}

/// The contrast curve of `basis` on `grid` against `reference`, with the
/// spline coefficients `coefficients` and their covariance block `covariance`
/// in the order of the basis, and limits at `level`.
///
/// # Errors
///
/// [`InputError::Empty`] for an empty grid or basis or no replicates,
/// [`InputError::Length`] when the coefficients or the covariance do not
/// match the basis, [`InputError::NotFinite`] for a grid point, the reference,
/// a coefficient or a covariance entry that is not finite,
/// [`InputError::Domain`] for a negative variance, or with a sup-t band a
/// variance of 0, [`Error::NotSymmetric`]
/// for a covariance that is not symmetric, and [`Error::NotFinite`] for a
/// curve value or variance that is not finite or a curve variance that is
/// negative.
pub fn contrast_curve<B: Basis + ?Sized>(
    basis: &B,
    grid: &[f64],
    reference: f64,
    coefficients: &[f64],
    covariance: MatRef<'_, f64>,
    level: Level,
    band: Band,
) -> Result<ContrastCurve, Error> {
    let p = basis.len();
    check::non_empty("grid", grid.len())?;
    check::non_empty("basis", p)?;
    check_length("coefficients", p, coefficients.len())?;
    check_length("covariance rows", p, covariance.nrows())?;
    check_length("covariance columns", p, covariance.ncols())?;
    check::finite("reference", &[reference])?;
    check::finite("grid", grid)?;
    check::finite("coefficients", coefficients)?;
    // The symmetrised covariance, row-major.
    let mut v = vec![0.0; p * p];
    for i in 0..p {
        for j in 0..p {
            let (a, b) = (covariance[(i, j)], covariance[(j, i)]);
            if !a.is_finite() || !b.is_finite() {
                let row = if a.is_finite() { j * p + i } else { i * p + j };
                return Err(InputError::NotFinite {
                    what: "covariance",
                    row,
                    column: None,
                }
                .into());
            }
            v[i * p + j] = a.midpoint(b);
        }
    }
    for i in 0..p {
        if v[i * p + i] < 0.0 {
            return Err(InputError::Domain {
                what: "covariance diagonal",
                value: v[i * p + i],
                domain: "[0, inf)",
                row: None,
            }
            .into());
        }
        for j in 0..i {
            let scale = (v[i * p + i] * v[j * p + j]).sqrt();
            if (covariance[(i, j)] - covariance[(j, i)]).abs() > SYMMETRY * scale {
                return Err(Error::NotSymmetric);
            }
        }
    }

    let at_reference = basis.values(reference);
    let g = grid.len();
    let mut rows = vec![0.0; g * p];
    let mut estimate = Vec::with_capacity(g);
    let mut vd = vec![0.0; p];
    let mut variance = Vec::with_capacity(g);
    for (r, &x) in grid.iter().enumerate() {
        let row = &mut rows[r * p..(r + 1) * p];
        basis.values_into(x, row);
        for (d, b0) in row.iter_mut().zip(&at_reference) {
            *d -= b0;
        }
        let mut e = 0.0;
        for (d, b) in row.iter().zip(coefficients) {
            e += d * b;
        }
        for (i, slot) in vd.iter_mut().enumerate() {
            let mut s = 0.0;
            for (j, d) in row.iter().enumerate() {
                s += v[i * p + j] * d;
            }
            *slot = s;
        }
        let mut var = 0.0;
        for (d, w) in row.iter().zip(&vd) {
            var += d * w;
        }
        if !(e.is_finite() && var.is_finite()) || var < 0.0 {
            return Err(Error::NotFinite);
        }
        estimate.push(e);
        variance.push(var);
    }
    let se: Vec<f64> = variance.iter().map(|v| v.sqrt()).collect();

    let z = normal::quantile(level.upper_probability());
    let critical = match band {
        Band::Pointwise => z,
        Band::SupT(draws) => {
            // The points with a variance; the reference has none.
            let free: Vec<usize> = (0..g).filter(|&r| variance[r] > 0.0).collect();
            if free.is_empty() {
                z
            } else {
                let a = scaled_rows(&rows, &free, &se, &v, p)?;
                sup_t(&a, p, level, draws)?
            }
        }
    };
    let points = grid
        .iter()
        .zip(estimate.iter().zip(&se))
        .map(|(&x, (&e, &s))| {
            let interval = Interval::new(Some(e - critical * s), Some(e + critical * s), level);
            let interval = match band {
                Band::Pointwise => interval,
                Band::SupT(_) => interval.with_coverage(Coverage::simultaneous(critical)?),
            };
            Ok(CurvePoint {
                x,
                estimate: Estimate::point(e)
                    .with_se(Some(s))
                    .with_interval(Some(interval)),
            })
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Ok(ContrastCurve {
        points,
        critical,
        level,
    })
}

/// The matrix $A = \operatorname{diag}(1 / \mathrm{se}) D \operatorname{diag}(s) L$ of the points `free`, row-major
/// with $p$ columns, where $D$ holds the contrast rows, $s$ the standard
/// deviations of the coefficients (covariance `v`, $p \times p$) and $L L^\top$ their
/// correlation. With $z$ standard normal in $p$ dimensions the standardised
/// deviations of the curve are $A z$, since the coefficients are
/// $\operatorname{diag}(s) L z$. The curve has at most rank $p$, which a factor of its own
/// covariance over the grid could not express.
fn scaled_rows(
    rows: &[f64],
    free: &[usize],
    se: &[f64],
    v: &[f64],
    p: usize,
) -> Result<Vec<f64>, Error> {
    let covariance = epistat_linalg::Mat::from_fn(p, p, |i, j| v[i * p + j]);
    let lower = lower_cholesky(correlation(covariance.as_ref())?, p)?;
    let sd: Vec<f64> = (0..p).map(|i| v[i * p + i].sqrt()).collect();
    let mut a = vec![0.0; free.len() * p];
    for (k, &r) in free.iter().enumerate() {
        let d = &rows[r * p..(r + 1) * p];
        for c in 0..p {
            let mut s = 0.0;
            for i in c..p {
                s += d[i] * sd[i] * lower[i * p + c];
            }
            a[k * p + c] = s / se[r];
        }
    }
    Ok(a)
}

/// The quantile at the confidence of `level` of the largest $\lvert A z \rvert$ over the
/// replicates of `draws`, standard normal vectors $z$ of length $p$, replicate
/// $r$ drawn from `replicate_seed(seed, r)`.
fn sup_t(a: &[f64], p: usize, level: Level, draws: Bootstrap) -> Result<f64, Error> {
    let Bootstrap {
        replicates: draws,
        seed,
    } = draws;
    if draws == 0 {
        return Err(empty("replicates"));
    }
    let m = a.len() / p;
    let mut maxima: Vec<f64> = (0..draws as u64)
        .into_par_iter()
        .map_init(
            || vec![0.0; p],
            |z, r| {
                Stream::seeded(replicate_seed(seed, r)).fill_normals(z);
                (0..m)
                    .map(|k| lanes::dot(&a[k * p..(k + 1) * p], z).abs())
                    .fold(0.0, f64::max)
            },
        )
        .collect();
    quantile::type7_unsorted(&mut maxima, level.confidence_value()).ok_or(Error::NotFinite)
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_linalg::basis::Polynomial;
    use epistat_linalg::mat;

    /// A straight line $b_1 x$ through a basis $1, x$: the contrast is
    /// $b_1 (x - x_0)$ with the standard error $\lvert x - x_0 \rvert \sqrt{v_{11}}$, where the
    /// intercept and its covariances cancel.
    #[test]
    fn a_line_has_the_contrast_of_its_slope() {
        let basis = Polynomial { degree: 1 };
        let cov = mat![[4.0, 0.5], [0.5, 0.25]];
        let curve = contrast_curve(
            &basis,
            &[1.0, 3.0, 5.0],
            3.0,
            &[7.0, 2.0],
            cov.as_ref(),
            Level::alpha(0.05).unwrap(),
            Band::Pointwise,
        )
        .unwrap();
        let estimate: Vec<f64> = curve.points.iter().map(|p| p.estimate.estimate).collect();
        let se: Vec<Option<f64>> = curve.points.iter().map(|p| p.estimate.se).collect();
        assert_eq!(estimate, vec![-4.0, 0.0, 4.0]);
        assert_eq!(se, vec![Some(1.0), Some(0.0), Some(1.0)]);
        let reference = curve.points[1].estimate;
        assert_eq!(
            (reference.lower(), reference.upper()),
            (Some(0.0), Some(0.0))
        );
        assert_eq!(curve.points[2].x, 5.0);
        assert!((curve.critical - 1.959_963_984_540_054).abs() < 1e-14);
    }
}
