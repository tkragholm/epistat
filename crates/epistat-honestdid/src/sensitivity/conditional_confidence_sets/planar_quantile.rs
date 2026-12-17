//! Quantiles of the largest of several linear functions of two independent
//! standard normals.
//!
//! The least-favourable critical value of Andrews, Roth and Pakes is the
//! $1 - \kappa$ quantile of $\max_k v_k^\top \xi$ over the vertices $v_k$ of
//! the dual set, with $\xi \sim N(0, \Sigma)$. They and `HonestDiD` simulate
//! it. On paired moments the vertex values span a plane (see
//! [`super::paired_moments`]), where the quantile is the root of a
//! one-dimensional integral and needs no draws.
//!
//! # Formulas
//!
//! Let $g_k = a_k^\top z$ with $a_k \in \mathbb{R}^2$ and $z \sim N(0, I_2)$,
//! and let $h(\varphi) = \max_k a_k^\top (\cos \varphi, \sin \varphi)$. In polar
//! coordinates $\max_k g_k = r h(\varphi)$, with the angle uniform and
//! $\Pr(r > t) = e^{-t^2/2}$, so that
//!
//! $$
//! \begin{aligned}
//! \Pr(\max_k g_k > c) &= \frac{1}{2\pi} \int_{h(\varphi) > 0} e^{-c^2 / 2 h(\varphi)^2} \thinspace d\varphi, \quad c > 0, \cr
//! \Pr(\max_k g_k \le c) &= \frac{1}{2\pi} \int_{h(\varphi) \lt 0} e^{-c^2 / 2 h(\varphi)^2} \thinspace d\varphi, \quad c \lt 0.
//! \end{aligned}
//! $$
//!
//! # Algorithm
//!
//! 1. Cut the circle where two functions are equal, where one is zero and
//!    where one has its extremes. Between two cuts $h$ is one cosine.
//! 2. Split each arc into parts of at most 30 degrees, put the 16 nodes of a
//!    Gauss-Legendre rule on each part and keep $1 / 2h^2$ and the weight of
//!    each node. On a quarter circle, whose integral is a normal probability,
//!    the relative error at $\kappa = 0.005$ is 2e-15. It grows towards a
//!    quantile of zero, where the integrand falls steeply at the ends of the
//!    arcs, and stays below 1e-5 for $\kappa$ up to 0.4.
//! 3. Solve for $c$ by Newton's method on the logarithm of the probability,
//!    from $\max_k \lVert a_k \rVert \sqrt{-2 \ln p}$, which is at or above the
//!    root, with bisection when a step leaves the bracket.
//!
//! # References
//!
//! 1. Andrews I, Roth J, Pakes A. Inference for linear conditional moment
//!    inequalities. Rev Econ Stud 2023;90(6):2763-91.
//!    doi:10.1093/restud/rdad004
//! 2. Rambachan A, Roth J. A more credible approach to parallel trends. Rev
//!    Econ Stud 2023;90(5):2555-91. doi:10.1093/restud/rdad018

use std::f64::consts::{FRAC_PI_2, FRAC_PI_6, PI, TAU};

use epistat_kernels::math;

use crate::sensitivity::EngineError;

/// The positive nodes and their weights of the 16-point Gauss-Legendre rule.
const GAUSS_LEGENDRE: [(f64, f64); 8] = [
    (0.095_012_509_837_637_44, 0.189_450_610_455_068_6),
    (0.281_603_550_779_258_9, 0.182_603_415_044_923_6),
    (0.458_016_777_657_227_37, 0.169_156_519_395_002_62),
    (0.617_876_244_402_643_8, 0.149_595_988_816_576_65),
    (0.755_404_408_355_003_1, 0.124_628_971_255_533_94),
    (0.865_631_202_387_831_6, 0.095_158_511_682_493),
    (0.944_575_023_073_232_6, 0.062_253_523_938_647_61),
    (0.989_400_934_991_649_9, 0.027_152_459_411_754_055),
];

/// Newton's method stops after a step below this share of the root. It
/// converges quadratically, so the error left is far below the rounding.
const STEP_TOLERANCE: f64 = 1e-9;
const MAX_STEPS: usize = 100;

/// The $1 - \kappa$ quantile of $\max_k a_k^\top z$, $z \sim N(0, I_2)$, over
/// the `points` $a_k$. Infinite at $\kappa = 0$.
///
/// # Errors
/// Returns an error for a point that is not finite, no points, or a $\kappa$
/// outside $\lbrack 0, 1)$.
pub(super) fn upper_quantile(points: &[(f64, f64)], kappa: f64) -> Result<f64, EngineError> {
    let reach = points
        .iter()
        .map(|(x, y)| math::hypot(*x, *y))
        .fold(f64::NEG_INFINITY, f64::max);
    if points
        .iter()
        .any(|(x, y)| !(x.is_finite() && y.is_finite()))
        || points.is_empty()
        || !(0.0..1.0).contains(&kappa)
    {
        return Err(FAILED);
    }
    if kappa == 0.0 {
        return Ok(f64::INFINITY);
    }
    let (above, below) = nodes(points);
    if kappa < mass(&above) {
        root(&above, kappa, reach)
    } else if 1.0 - kappa < mass(&below) {
        root(&below, 1.0 - kappa, reach).map(|c| -c)
    } else {
        // The probability the maximum has at zero.
        Ok(0.0)
    }
}

const FAILED: EngineError = EngineError::CriticalValue("least-favourable critical value");

/// A node of the integral: $1 / 2h^2$ and its share of the circle.
type Node = (f64, f64);

fn mass(nodes: &[Node]) -> f64 {
    nodes.iter().map(|(_, weight)| weight).sum()
}

/// The nodes where the largest function is positive and where it is negative.
fn nodes(points: &[(f64, f64)]) -> (Vec<Node>, Vec<Node>) {
    let mut cuts = vec![0.0, TAU];
    let mut cut = |angle: f64| {
        cuts.extend([angle.rem_euclid(TAU), (angle + PI).rem_euclid(TAU)]);
    };
    for (j, &(x, y)) in points.iter().enumerate() {
        let angle = math::atan2(y, x);
        cut(angle);
        cut(angle + FRAC_PI_2);
        for &(other_x, other_y) in &points[..j] {
            cut(math::atan2(y - other_y, x - other_x) + FRAC_PI_2);
        }
    }
    cuts.sort_by(f64::total_cmp);
    let (mut above, mut below) = (Vec::new(), Vec::new());
    for arc in cuts.windows(2) {
        let (start, width) = (arc[0], arc[1] - arc[0]);
        if width <= 0.0 {
            continue;
        }
        let centre = start + 0.5 * width;
        let (cos, sin) = (math::cos(centre), math::sin(centre));
        let value = |point: &(f64, f64)| point.0 * cos + point.1 * sin;
        let Some(&(x, y)) = points
            .iter()
            .max_by(|left, right| value(left).total_cmp(&value(right)))
        else {
            continue;
        };
        let parts = (width / FRAC_PI_6).ceil().max(1.0);
        let half = 0.5 * width / parts;
        let mut part = 0.0;
        while part < parts {
            let centre = start + (2.0 * part + 1.0) * half;
            for (node, weight) in GAUSS_LEGENDRE {
                for side in [-node, node] {
                    let angle = centre + side * half;
                    let h = x * math::cos(angle) + y * math::sin(angle);
                    let entry = (0.5 / (h * h), weight * half / TAU);
                    if h > 0.0 {
                        above.push(entry);
                    } else if h < 0.0 {
                        below.push(entry);
                    }
                }
            }
            part += 1.0;
        }
    }
    (above, below)
}

/// The $c > 0$ with $\sum_i w_i e^{-c^2 q_i} = p$ over the nodes $(q_i, w_i)$,
/// whose $q_i$ are at least $1 / 2 R^2$ for $R$ `reach`.
fn root(nodes: &[Node], p: f64, reach: f64) -> Result<f64, EngineError> {
    let (mut low, mut high) = (0.0, reach * (-2.0 * math::ln(p)).sqrt());
    let mut c = high;
    for _ in 0..MAX_STEPS {
        let (mut total, mut slope) = (0.0, 0.0);
        for &(q, weight) in nodes {
            let term = weight * math::exp(-c * c * q);
            total += term;
            slope -= 2.0 * c * q * term;
        }
        if total > p {
            low = c;
        } else {
            high = c;
        }
        let newton = c - (math::ln(total) - math::ln(p)) * total / slope;
        if (newton - c).abs() <= STEP_TOLERANCE * c {
            return Ok(newton);
        }
        c = if newton > low && newton < high {
            newton
        } else {
            f64::midpoint(low, high)
        };
    }
    Err(FAILED)
}

#[cfg(test)]
mod tests {
    use epistat_core::Seed;
    use epistat_rng::Stream;

    use super::*;

    fn close(left: f64, right: f64, tolerance: f64) {
        assert!(
            (left - right).abs() <= tolerance * right.abs().max(1.0),
            "{left} and {right}"
        );
    }

    #[test]
    fn one_direction_gives_the_normal_quantiles() {
        // z(0.995), z(0.9975) and z(0.9995).
        for (kappa, one_sided, two_sided) in [
            (0.005, 2.575_829_303_548_900_4, 2.807_033_768_343_811),
            (0.001, 3.090_232_306_167_813, 3.290_526_731_491_926),
        ] {
            for (x, y) in [(1.0, 0.0), (0.6, -0.8), (-0.28, 0.96)] {
                let one = upper_quantile(&[(x, y)], kappa).expect("quantile");
                close(one, one_sided, 1e-10);
                let two = upper_quantile(&[(x, y), (-x, -y)], kappa).expect("quantile");
                close(two, two_sided, 1e-10);
            }
        }
    }

    #[test]
    fn levels_on_either_side_of_zero_are_symmetric() {
        let points = [(1.3, 0.2)];
        for kappa in [0.01, 0.2, 0.4] {
            let upper = upper_quantile(&points, kappa).expect("quantile");
            let lower = upper_quantile(&points, 1.0 - kappa).expect("quantile");
            close(lower, -upper, 1e-5);
        }
        // A function that is zero everywhere holds the maximum at zero or above.
        let with_zero = [(1.0, 0.0), (0.0, 0.0)];
        close(upper_quantile(&with_zero, 0.7).expect("quantile"), 0.0, 0.0);
        close(
            upper_quantile(&with_zero, 0.005).expect("quantile"),
            2.575_829_303_548_900_4,
            1e-10,
        );
        assert!(
            upper_quantile(&points, 0.0)
                .expect("quantile")
                .is_infinite()
        );
    }

    #[test]
    fn two_independent_directions_give_the_product_of_their_probabilities() {
        // Pr(max(z1, z2) <= c) is the square of the normal probability.
        // c = z(0.995), so kappa = 1 - 0.995^2.
        let c = upper_quantile(&[(1.0, 0.0), (0.0, 1.0)], 1.0 - 0.995 * 0.995);
        close(c.expect("quantile"), 2.575_829_303_548_900_4, 1e-10);
        let square = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)];
        let c = upper_quantile(&square, 1.0 - 0.99 * 0.99);
        close(c.expect("quantile"), 2.575_829_303_548_900_4, 1e-10);
    }

    #[test]
    fn simulated_shares_above_the_quantile_are_kappa() {
        let mut rng = Stream::seeded(Seed(31));
        let draws = 400_000;
        let mut z = vec![0.0; 2 * draws];
        rng.fill_normals(&mut z);
        for points in [
            [(0.4, 0.0), (0.1, 0.0), (0.3, 0.9), (0.2, -0.8)],
            [(0.9, 0.0), (0.7, 0.0), (0.5, 0.05), (0.4, -0.06)],
            [(0.02, 0.0), (0.0, 0.0), (-0.5, 0.2), (0.6, -0.1)],
        ] {
            for kappa in [0.005, 0.05, 0.4, 0.8] {
                let c = upper_quantile(&points, kappa).expect("quantile");
                let above = z
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .filter(|z| points.iter().any(|(x, y)| x * z[0] + y * z[1] > c))
                    .count();
                let share = above as f64 / draws as f64;
                let se = (kappa * (1.0 - kappa) / draws as f64).sqrt();
                assert!(
                    (share - kappa).abs() < 4.0 * se,
                    "{share} above {c} for {kappa}"
                );
            }
        }
    }

    #[test]
    fn undefined_input_has_no_quantile() {
        assert!(upper_quantile(&[], 0.1).is_err());
        assert!(upper_quantile(&[(f64::NAN, 0.0)], 0.1).is_err());
        assert!(upper_quantile(&[(1.0, 0.0)], 1.0).is_err());
        assert!(upper_quantile(&[(1.0, 0.0)], f64::NAN).is_err());
    }
}
