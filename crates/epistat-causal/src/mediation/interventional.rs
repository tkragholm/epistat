//! Interventional direct and indirect effects with a confounder of the
//! mediator and the outcome that the exposure affects, by g-computation.
//!
//! When the exposure `A` affects a confounder `L` of the mediator `M` and
//! the outcome `Y`, the natural effects are not identified. Their
//! interventional (randomised) analogues are (VanderWeele, Vansteelandt and
//! Robins 2014): the mean of `Y` with the exposure set to `a` and the mediator
//! set to a random draw `G(a')` from its distribution under `a'` given the
//! covariates `C`, marginal over `L`,
//!
//! ```text
//! y(a, a') = E[Y(a, G(a'))] = E_C sum_m Q(a, m, C) P(M(a') = m | C)
//! Q(a, m, C)          = E_{l ~ L | a, C} E[Y | a, m, l, C]
//! P(M(a') = m | C)    = E_{l ~ L | a', C} P(M = m | a', l, C)
//! ```
//!
//! with sums over a binary variable and integrals over a continuous one.
//! The direct and indirect effects are the differences of these means as for
//! the natural effects, with `y(1, 1) - y(0, 0)` the overall effect, which
//! is the total effect only without the confounder. The controlled direct
//! effect is `E_C [Q(a, m*, C) - Q(a*, m*, C)]`.
//!
//! # Models
//!
//! ```text
//! confounder  L on (1, A, C)
//! mediator    M on (1, A, L, C)
//! outcome     Y on (1, A, M, A M, L, C)       A M when the interaction is asked for
//! ```
//!
//! each a logistic model of a variable of 0 and 1 or a normal linear model
//! with variance `s^2 = sum w r^2 / sum w`, fitted with the case weights.
//! The means average over the persons with their weights.
//!
//! # Algorithm
//!
//! A binary variable is summed over its two values. A normal variable enters
//! through its mean where the function of it is linear, as the outcome's
//! mean is in `l` and `m` for a linear outcome. Otherwise its integral is a
//! Gauss-Hermite rule of `K` nodes `z_k` with weights `w_k`
//! (`epistat_mixed::quadrature`):
//!
//! ```text
//! int f(x) N(x; mu, s^2) dx = sum_k w_k f(mu + s z_k)
//! ```
//!
//! A linear mediator with a linear confounder is normal marginal over `L`,
//! with mean `b0 + b_A a' + b_L E[L | a', C] + b_C' C` and variance `s_M^2 +
//! b_L^2 s_L^2`. The rule is exact for polynomials of degree `2K - 1`; for
//! the logistic function of a normal variable of standard deviation 2 its
//! error is about `1e-9` with the default 32 nodes. Every quantity is
//! computed with its exact gradient in the models' parameters by
//! forward-mode differentiation.
//!
//! # Variance
//!
//! The means are solutions of `sum_i w_i (y_i(phi) - y) = 0` stacked with the
//! score equations of the three models and of their residual variances, with
//! `phi` the models' parameters. On the dfbeta scale the influence of person
//! `i` on `y(a, a')` is
//!
//! ```text
//! IF_i = w_i (y_i - y) / S + G' phi_i,   G = sum_j w_j d y_j / d phi / S,   S = sum w
//! ```
//!
//! with `phi_i` the influences of the models' coefficients (`sandwich`'s
//! estfun times bread) and `w_i (r_i^2 - s^2) / sum w` of a residual
//! variance. The stacked variance is chosen over a bootstrap of persons:
//! the means are smooth functions of the parameters and of the covariates'
//! distribution, so the influence function is exact, costs one pass, gives
//! the same numbers on every run and takes clusters as the other
//! estimators of the crate do. The variances are those of
//! `Influence::variance` with the crate's rule.
//!
//! # Edge cases
//!
//! A logistic model needs a variable of 0 and 1. A model that does not
//! converge or has an aliased column is an error. The number of nodes is 1
//! to 100.
//!
//! # References
//!
//! 1. VanderWeele TJ, Vansteelandt S, Robins JM. Effect decomposition in the
//!    presence of an exposure-induced mediator-outcome confounder.
//!    Epidemiology. 2014;25(2):300-6.
//! 2. VanderWeele TJ, Tchetgen Tchetgen EJ. Mediation analysis with time
//!    varying exposures and mediators. J R Stat Soc Series B Stat Methodol.
//!    2017;79(3):917-38.
//! 3. Vansteelandt S, Daniel RM. Interventional effects for mediation
//!    analysis with multiple mediators. Epidemiology. 2017;28(2):258-65.
//! 4. Liu Q, Pierce DA. A note on Gauss-Hermite quadrature. Biometrika.
//!    1994;81(3):624-9.

use epistat_core::{CaseWeights, Level};
use epistat_glm::{Family, Link};
use epistat_linalg::{Mat, MatRef};

use super::marginal::{FittedModel, MarginalMediation, NestedMeans, finish};
use super::{Regression, residual_variance_influence};
use crate::dual::Dual;
use crate::error::{Error, Model, Result, domain, empty};
use crate::shared::{
    case_weights, check_finite, check_len, compensated, finite_design, fit_glm, glm_data, is_binary,
};
use crate::stack::{Correction, corrected_influence, fit_influence, root_glm};

/// The data of [`mediate_interventional`].
#[derive(Debug, Clone, Copy)]
pub struct InterventionalInput<'a> {
    /// The outcome.
    pub outcome: &'a [f64],
    /// The exposure, binary or continuous.
    pub exposure: &'a [f64],
    /// The mediator.
    pub mediator: &'a [f64],
    /// The confounder of the mediator and the outcome that the exposure
    /// affects.
    pub confounder: &'a [f64],
    /// The covariates of the three models, one row per person, without an
    /// intercept column; no columns for none.
    pub covariates: MatRef<'a, f64>,
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, for the variance.
    pub cluster: Option<&'a [u32]>,
}

/// What [`mediate_interventional`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InterventionalOptions {
    /// The model of the confounder, linear by default.
    pub confounder_model: Regression,
    /// The model of the mediator, linear by default.
    pub mediator_model: Regression,
    /// The model of the outcome, linear by default.
    pub outcome_model: Regression,
    /// Whether the outcome model has the exposure-mediator product, by
    /// default true.
    pub interaction: bool,
    /// The exposed level `a`, by default 1.
    pub exposed: f64,
    /// The reference level `a*`, by default 0.
    pub reference: f64,
    /// The mediator level of the controlled direct effect, by default 0.
    pub mediator_level: f64,
    /// The nodes of the Gauss-Hermite rule over a normal variable, 1 to 100,
    /// by default 32.
    pub nodes: usize,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

impl Default for InterventionalOptions {
    fn default() -> Self {
        Self {
            _extensible: epistat_core::Extensible::NEW,
            confounder_model: Regression::Linear,
            mediator_model: Regression::Linear,
            outcome_model: Regression::Linear,
            interaction: true,
            exposed: 1.0,
            reference: 0.0,
            mediator_level: 0.0,
            nodes: 32,
            level: Level::default(),
        }
    }
}

/// Where each model's parameters sit in `phi`: the coefficients from
/// `start`, `p` of them, and the residual variance after them for a linear
/// model.
#[derive(Debug, Clone, Copy)]
struct Block {
    start: usize,
    p: usize,
    linear: bool,
}

impl Block {
    fn variance(self) -> usize {
        self.start + self.p
    }
}

/// The parameters and what the means of one person need.
struct Parameters<'a> {
    phi: &'a [f64],
    k: usize,
    confounder: Block,
    mediator: Block,
    outcome: Block,
    interaction: bool,
    nodes: &'a (Vec<f64>, Vec<f64>),
}

impl Parameters<'_> {
    fn var(&self, j: usize) -> Dual {
        Dual::variable(self.phi[j], j, self.k)
    }

    fn constant(&self, v: f64) -> Dual {
        Dual::constant(v, self.k)
    }

    /// `x' b` over the coefficients of `block` from its column `from`, with
    /// the constant values `x`.
    fn linear(&self, block: Block, from: usize, x: &[f64]) -> Dual {
        let mut gradient = vec![0.0; self.k];
        let mut value = 0.0;
        for (j, &xj) in x.iter().enumerate() {
            let at = block.start + from + j;
            value += self.phi[at] * xj;
            gradient[at] = xj;
        }
        Dual { value, gradient }
    }

    /// The standard deviation of a linear model.
    fn sd(&self, block: Block) -> Dual {
        let v = self.phi[block.variance()];
        let s = v.sqrt();
        self.var(block.variance()).map(s, 0.5 / s)
    }

    /// The linear predictor of the confounder at exposure `a`.
    fn confounder_eta(&self, a: f64, c: &[f64]) -> Dual {
        self.linear(self.confounder, 0, &[1.0, a]) + self.linear(self.confounder, 2, c)
    }

    /// The linear predictor of the mediator at exposure `a` and confounder
    /// `l`.
    fn mediator_eta(&self, a: f64, l: &Dual, c: &[f64]) -> Dual {
        let b = self.mediator;
        self.linear(b, 0, &[1.0, a]) + self.var(b.start + 2) * l.clone() + self.linear(b, 3, c)
    }

    /// The linear predictor of the outcome at exposure `a`, mediator `m` and
    /// confounder `l`.
    fn outcome_eta(&self, a: f64, m: &Dual, l: &Dual, c: &[f64]) -> Dual {
        let b = self.outcome;
        let mut eta = self.linear(b, 0, &[1.0, a]) + self.var(b.start + 2) * m.clone();
        let mut next = 3;
        if self.interaction {
            eta = eta + self.var(b.start + 3) * (m.clone() * a);
            next = 4;
        }
        eta + self.var(b.start + next) * l.clone() + self.linear(b, next + 1, c)
    }

    /// The expectation of `f(l)` over the confounder under exposure `a`:
    /// over its two values, through its mean when `f` is affine, or by the
    /// quadrature rule.
    fn over_confounder(&self, a: f64, c: &[f64], affine: bool, f: &dyn Fn(&Dual) -> Dual) -> Dual {
        let eta = self.confounder_eta(a, c);
        if !self.confounder.linear {
            let p = eta.expit();
            let (one, zero) = (f(&self.constant(1.0)), f(&self.constant(0.0)));
            return zero.clone() + p * (one - zero);
        }
        if affine {
            return f(&eta);
        }
        let sd = self.sd(self.confounder);
        let (z, w) = self.nodes;
        let mut total = self.constant(0.0);
        for (&zk, &wk) in z.iter().zip(w) {
            total = total + f(&(eta.clone() + sd.clone() * zk)) * wk;
        }
        total
    }

    /// `Q(a, m) = E_{l ~ L | a} E[Y | a, m, l]`.
    fn q(&self, a: f64, m: &Dual, c: &[f64]) -> Dual {
        let linear = self.outcome.linear;
        self.over_confounder(a, c, linear, &|l: &Dual| {
            let eta = self.outcome_eta(a, m, l, c);
            if linear { eta } else { eta.expit() }
        })
    }

    /// `y_i(a, a')`: `Q(a, m)` averaged over the mediator's distribution
    /// under `a'`, marginal over the confounder.
    fn nested(&self, a: f64, a2: f64, c: &[f64]) -> Dual {
        if !self.mediator.linear {
            let p = self.over_confounder(a2, c, false, &|l: &Dual| {
                self.mediator_eta(a2, l, c).expit()
            });
            let (one, zero) = (
                self.q(a, &self.constant(1.0), c),
                self.q(a, &self.constant(0.0), c),
            );
            return zero.clone() + p * (one - zero);
        }
        if self.outcome.linear {
            // Q is affine in m, and the mediator's mean affine in l.
            let mean = self.over_confounder(a2, c, true, &|l: &Dual| self.mediator_eta(a2, l, c));
            return self.q(a, &mean, c);
        }
        let (z, w) = self.nodes;
        let sm = self.sd(self.mediator);
        let mut total = self.constant(0.0);
        if self.confounder.linear {
            // The mediator is normal marginal over the confounder.
            let mean = self.mediator_eta(a2, &self.confounder_eta(a2, c), c);
            let bl = self.var(self.mediator.start + 2);
            let sl = self.sd(self.confounder);
            let spread = sm.clone() * sm + bl.clone() * bl * (sl.clone() * sl);
            let sd = spread.map(spread.value.sqrt(), 0.5 / spread.value.sqrt());
            for (&zk, &wk) in z.iter().zip(w) {
                total = total + self.q(a, &(mean.clone() + sd.clone() * zk), c) * wk;
            }
            return total;
        }
        // A mixture of two normals over the confounder's two values.
        let p = self.confounder_eta(a2, c).expit();
        for (l, pl) in [(1.0, p.clone()), (0.0, self.constant(1.0) - p)] {
            let mean = self.mediator_eta(a2, &self.constant(l), c);
            let mut part = self.constant(0.0);
            for (&zk, &wk) in z.iter().zip(w) {
                part = part + self.q(a, &(mean.clone() + sm.clone() * zk), c) * wk;
            }
            total = total + pl * part;
        }
        total
    }
}

/// Interventional direct and indirect effects with an exposure-induced
/// confounder of the mediator and the outcome, by g-computation with models
/// of the confounder, the mediator and the outcome, and the variance of the
/// stacked estimating equations.
///
/// The models' coefficients are in [`MarginalMediation::models`]: the
/// confounder's on `(1, A, C)`, the mediator's on `(1, A, L, C)` and the
/// outcome's on `(1, A, M, A M, L, C)`, without `A M` when the interaction is
/// left out.
///
/// ```
/// use epistat_causal::mediation::{
///     InterventionalInput, InterventionalOptions, Regression, mediate_interventional,
/// };
/// use epistat_linalg::Mat;
///
/// let n = 400;
/// let c = Mat::from_fn(n, 1, |i, _| ((i * 7) % 10) as f64 / 10.0);
/// let a: Vec<f64> = (0..n).map(|i| f64::from(u8::from((i * 13) % 10 < 3 + (i % 4)))).collect();
/// let l: Vec<f64> = (0..n).map(|i| f64::from(u8::from((i * 11 + 3) % 7 < 2 + 2 * a[i] as usize))).collect();
/// let m: Vec<f64> = (0..n).map(|i| 0.5 * a[i] + l[i] + ((i * 17) % 7) as f64 / 7.0).collect();
/// let y: Vec<f64> = (0..n).map(|i| a[i] + 2.0 * m[i] + l[i] + ((i * 5) % 11) as f64 / 11.0).collect();
/// let input = InterventionalInput {
///     outcome: &y,
///     exposure: &a,
///     mediator: &m,
///     confounder: &l,
///     covariates: c.as_ref(),
///     weight: None,
///     cluster: None,
/// };
/// let options = InterventionalOptions {
///     confounder_model: Regression::Logistic,
///     ..InterventionalOptions::default()
/// };
/// let fit = mediate_interventional(&input, &options)?;
/// assert!(fit.total_indirect.se.is_some());
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value
/// that is not finite and a number of nodes outside 1 to 100;
/// [`Error::Invalid`] for a logistic model of a variable that is not 0 and
/// 1, equal or not finite levels, and too few clusters; [`Error::Aliased`],
/// [`Error::NotConverged`] and [`Error::Fit`] for a model that has an
/// aliased column, does not converge or does not fit.
pub fn mediate_interventional(
    input: &InterventionalInput<'_>,
    opts: &InterventionalOptions,
) -> Result<MarginalMediation> {
    let n = input.outcome.len();
    if n == 0 {
        return Err(empty("outcome"));
    }
    for (name, values) in [
        ("exposure", input.exposure),
        ("mediator", input.mediator),
        ("confounder", input.confounder),
    ] {
        check_len(name, values.len(), n)?;
    }
    check_len("covariates", input.covariates.nrows(), n)?;
    for (name, values) in [
        ("outcome", input.outcome),
        ("exposure", input.exposure),
        ("mediator", input.mediator),
        ("confounder", input.confounder),
    ] {
        check_finite(name, values)?;
    }
    finite_design("covariates", input.covariates)?;
    if let Some(cl) = input.cluster {
        check_len("cluster", cl.len(), n)?;
    }
    let omega = case_weights("weight", input.weight, n)?;
    if !(opts.exposed.is_finite() && opts.reference.is_finite() && opts.mediator_level.is_finite())
    {
        return Err(Error::invalid(
            "options",
            "the exposure and mediator levels must be finite",
        ));
    }
    #[expect(clippy::float_cmp, reason = "two equal levels give no contrast")]
    if opts.exposed == opts.reference {
        return Err(Error::invalid(
            "options",
            "the exposed and reference levels are equal",
        ));
    }
    for (what, model, values) in [
        ("confounder", opts.confounder_model, input.confounder),
        ("mediator", opts.mediator_model, input.mediator),
        ("outcome", opts.outcome_model, input.outcome),
    ] {
        if model == Regression::Logistic && !is_binary(values) {
            return Err(Error::invalid(
                what,
                "a logistic model needs values of 0 and 1",
            ));
        }
    }
    let c = input.covariates;
    let q = c.ncols();
    let (a, l, m) = (input.exposure, input.confounder, input.mediator);
    let extra = usize::from(opts.interaction);
    let designs = [
        Mat::from_fn(n, 2 + q, |i, j| match j {
            0 => 1.0,
            1 => a[i],
            _ => c[(i, j - 2)],
        }),
        Mat::from_fn(n, 3 + q, |i, j| match j {
            0 => 1.0,
            1 => a[i],
            2 => l[i],
            _ => c[(i, j - 3)],
        }),
        Mat::from_fn(n, 4 + extra + q, |i, j| match j {
            0 => 1.0,
            1 => a[i],
            2 => m[i],
            3 if opts.interaction => a[i] * m[i],
            j if j == 3 + extra => l[i],
            _ => c[(i, j - 4 - extra)],
        }),
    ];
    let fits = [
        (Model::Confounder, opts.confounder_model, l),
        (Model::Mediator, opts.mediator_model, m),
        (Model::Outcome, opts.outcome_model, input.outcome),
    ];
    let mut phi = Vec::new();
    let mut blocks = Vec::with_capacity(3);
    let mut influences: Vec<(Mat<f64>, Option<Vec<f64>>)> = Vec::with_capacity(3);
    let mut models = Vec::with_capacity(3);
    for (design, (model, regression, y)) in designs.iter().zip(fits) {
        let linear = regression == Regression::Linear;
        let glm = if linear {
            root_glm(Family::Gaussian, Link::Identity)
        } else {
            root_glm(Family::Binomial, Link::Logit)
        };
        let data = glm_data(design.as_ref(), y, Some(&omega), None, model)?;
        let (fit, beta) = fit_glm(&glm, &data, model)?;
        let influence = fit_influence(&fit, &data, model)?;
        let block = Block {
            start: phi.len(),
            p: beta.len(),
            linear,
        };
        phi.extend(&beta);
        let variance = linear.then(|| {
            let mut column = vec![0.0; n];
            let s2 = residual_variance_influence(y, &fit.fitted, &omega, &mut column);
            phi.push(s2);
            column
        });
        models.push(FittedModel {
            model,
            coefficients: beta,
            residual_variance: linear.then(|| phi[block.variance()]),
        });
        blocks.push(block);
        influences.push((influence, variance));
    }
    let k = phi.len();
    #[expect(clippy::cast_precision_loss, reason = "the value is reported only")]
    let nodes = epistat_mixed::quadrature::gauss_hermite(opts.nodes)
        .map_err(|_| domain("nodes", opts.nodes as f64, "1 to 100"))?;
    let parameters = Parameters {
        phi: &phi,
        k,
        confounder: blocks[0],
        mediator: blocks[1],
        outcome: blocks[2],
        interaction: opts.interaction,
        nodes: &nodes,
    };

    // Each person's five values, y(a, a') in the order 11, 10, 01, 00 and the
    // controlled direct effect, and the weighted sums of their gradients.
    let (a1, a0) = (opts.exposed, opts.reference);
    let mut values = vec![[0.0; 5]; n];
    let mut gradient = vec![vec![0.0; k]; 5];
    let mut row = vec![0.0; q];
    let level = parameters.constant(opts.mediator_level);
    for i in 0..n {
        if omega[i] <= 0.0 {
            continue;
        }
        for (j, x) in row.iter_mut().enumerate() {
            *x = c[(i, j)];
        }
        let cde = parameters.q(a1, &level, &row) - parameters.q(a0, &level, &row);
        let person = [
            parameters.nested(a1, a1, &row),
            parameters.nested(a1, a0, &row),
            parameters.nested(a0, a1, &row),
            parameters.nested(a0, a0, &row),
            cde,
        ];
        for (j, d) in person.iter().enumerate() {
            values[i][j] = d.value;
            for (g, &dg) in gradient[j].iter_mut().zip(&d.gradient) {
                *g += omega[i] * dg;
            }
        }
    }
    let total = compensated(omega.iter().copied());
    let theta: [f64; 5] =
        core::array::from_fn(|j| compensated((0..n).map(|i| omega[i] * values[i][j])) / total);
    let terms = Mat::from_fn(n, 5, |i, j| omega[i] * (values[i][j] - theta[j]) / total);
    let derivative = Mat::from_fn(5, k, |j, e| gradient[j][e] / total);
    let mut stacked = Mat::<f64>::zeros(n, k);
    for (b, (influence, variance)) in blocks.iter().zip(&influences) {
        for i in 0..n {
            for j in 0..b.p {
                stacked[(i, b.start + j)] = influence[(i, j)];
            }
            if let Some(column) = variance {
                stacked[(i, b.variance())] = column[i];
            }
        }
    }
    let columns = corrected_influence(
        Mat::<f64>::identity(5, 5).as_ref(),
        terms.as_ref(),
        &[Correction::new(derivative.as_ref(), stacked.as_ref())],
    );
    let used = omega.iter().filter(|&&w| w > 0.0).count();
    finish(
        NestedMeans {
            theta: [theta[0], theta[1], theta[2], theta[3]],
            cde: Some(theta[4]),
            values: columns.values,
        },
        n,
        used,
        input.cluster,
        opts.level,
        models,
    )
}
