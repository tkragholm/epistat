//! Sharp bounds on the causal risk ratio $\mathbb{E}[Y(1)] / \mathbb{E}[Y(0)]$, reported with
//! every set of bounds as [`Bounds::risk_ratio`](crate::bounds::Bounds).
//!
//! # The bounds
//!
//! A model of [`crate::bounds`] allows a set of pairs
//! $(\mathbb{E}[Y(1)], \mathbb{E}[Y(0)])$, and the sharp bounds on the ratio
//! are its smallest and largest value over that set. With $[l_1, u_1]$ and
//! $[l_0, u_0]$ the sharp bounds of the two risks, the ratio is at least
//! $l_1 / u_0$ and at most $u_1 / l_0$ for every pair, and these ends are
//! sharp when the model allows the corner $(l_1, u_0)$ and the corner
//! $(u_1, l_0)$. Then
//!
//! $$
//! \frac{l_1}{u_0} \le \frac{\mathbb{E}[Y(1)]}{\mathbb{E}[Y(0)]} \le \frac{u_1}{l_0},
//! $$
//!
//! the ratio of the opposite ends of the risks, with no upper end when $l_0$
//! is 0 and $u_1$ is not, and no bounds when $u_0$ is 0. The corners are
//! allowed in each model here, so the ratio of the risk ends is sharp in
//! every case:
//!
//! - without an instrument, under every assumption set of
//!   [`ate_bounds`](crate::bounds::ate_bounds) and in
//!   [`sensitivity_bounds`](crate::bounds::sensitivity::sensitivity_bounds):
//!   the risk with the treatment is unknown only through the untreated, the
//!   risk without it only through the treated, and each assumption confines
//!   one of the two unobserved means alone, in each stratum. The pairs form
//!   the rectangle of the two risks' bounds;
//! - the natural bounds of an instrument: mean independence confines the
//!   mean of each potential outcome separately, and the pairs again form a
//!   rectangle;
//! - the sharp bounds without defiers: the risk with the treatment is
//!   unknown only through the never takers' $Y(1)$, the risk without it only
//!   through the always takers' $Y(0)$, two groups whose shares the data
//!   fix, and the pairs form a rectangle;
//! - the sharp bounds of Balke and Pearl, where a response type adds to both
//!   risks and the pairs need not fill the rectangle. Each of the eight
//!   vertices of the effect's lower end in [`crate::bounds::instrument`] is
//!   a vertex of the lower end of $\mathbb{E}[Y(1)]$ minus one of the upper
//!   end of $\mathbb{E}[Y(0)]$, once each row of shares is taken to sum to 1,
//!   and the same holds for the upper end. So the sharp lower end of the
//!   effect, the largest of its vertices, is at most $l_1 - u_0$; it is at
//!   least that for every model, so it equals it, and the type shares that
//!   reach it give $\mathbb{E}[Y(1)] = l_1$ and $\mathbb{E}[Y(0)] = u_0$
//!   together. The corner $(u_1, l_0)$ follows in the same way.
//!
//! The ratios that `bpbounds` reports as `crrlb` and `crrub`, and as
//! `monocrrlb` and `monocrrub` without defiers, are these ratios of the
//! ends. The tests solve the linear-fractional programme over the shares of
//! the response types,
//!
//! $$
//! \max \text{ (or } \min\text{)} \quad \frac{c_1^\top \lambda}{c_0^\top \lambda}
//! \quad \text{subject to} \quad A \lambda = q, \quad \lambda \ge 0,
//! $$
//!
//! with $c_1$ and $c_0$ the types' $Y(1)$ and $Y(0)$, by the transform of
//! Charnes and Cooper (1962), $t = 1 / c_0^\top \lambda$ and $\mu = t \lambda$,
//! which makes it the linear programme of $c_1^\top \mu$ subject to
//! $A \mu - q t = 0$, $c_0^\top \mu = 1$, $\mu \ge 0$ and $t \ge 0$, with
//! `epistat_optim::simplex::DenseSimplex`, and find these ends in every case.
//!
//! # References
//!
//! 1. Charnes A, Cooper WW. Programming with linear fractional functionals.
//!    Nav Res Logist Q. 1962;9(3-4):181-6.
//! 2. Balke A, Pearl J. Bounds on treatment effects from studies with
//!    imperfect compliance. J Am Stat Assoc. 1997;92(439):1171-6.

use crate::bounds::Ends;

/// Bounds on the causal risk ratio $\mathbb{E}[Y(1)] / \mathbb{E}[Y(0)]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RiskRatio {
    /// The lower end.
    pub lower: f64,
    /// The upper end, `None` when the ratio is unbounded above: the model
    /// allows a risk without the treatment of 0 with a risk with it above 0.
    pub upper: Option<f64>,
}

/// The ratio of the opposite ends of the two risks; `None` when the risk
/// without the treatment is 0 throughout. See the [module](self).
pub(crate) fn of_ends(risk1: &Ends, risk0: &Ends) -> Option<RiskRatio> {
    let (l1, u1) = (risk1.lower.value, risk1.upper.value);
    let (l0, u0) = (risk0.lower.value, risk0.upper.value);
    if u0 <= 0.0 {
        return None;
    }
    let upper = if u1 <= 0.0 {
        Some(0.0)
    } else if l0 <= 0.0 {
        None
    } else {
        Some(u1 / l0)
    };
    Some(RiskRatio {
        lower: l1 / u0,
        upper,
    })
}
