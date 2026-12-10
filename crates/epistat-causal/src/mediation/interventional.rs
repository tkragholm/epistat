//! Interventional direct and indirect effects with a confounder of the
//! mediator and the outcome that the exposure affects, by g-computation.
//!
//! When the exposure $A$ affects a confounder $L$ of the mediator $M$ and
//! the outcome $Y$, the natural effects are not identified. Their
//! interventional (randomised) analogues are (VanderWeele, Vansteelandt and
//! Robins 2014): the mean of $Y$ with the exposure set to $a$ and the mediator
//! set to a random draw $G(a^{\prime})$ from its distribution under
//! $a^{\prime}$ given the covariates $C$, marginal over $L$,
//!
//! $$
//! \begin{aligned}
//! y(a, a^{\prime}) &= \mathbb{E}[Y(a, G(a^{\prime}))] = \mathbb{E}_ C \textstyle\sum_m Q(a, m, C) \Pr(M(a^{\prime}) = m \mid C) \cr
//! Q(a, m, C) &= \mathbb{E}_ {l \sim L \mid a, C} \thinspace \mathbb{E}[Y \mid a, m, l, C] \cr
//! \Pr(M(a^{\prime}) = m \mid C) &= \mathbb{E}_ {l \sim L \mid a^{\prime}, C} \Pr(M = m \mid a^{\prime}, l, C)
//! \end{aligned}
//! $$
//!
//! with sums over a binary variable and integrals over a continuous one.
//! The direct and indirect effects are the differences of these means as for
//! the natural effects, with $y(1, 1) - y(0, 0)$ the overall effect, which
//! is the total effect only without the confounder. The controlled direct
//! effect is $\mathbb{E}_ C [Q(a, m^\ast, C) - Q(a^\ast, m^\ast, C)]$.
//!
//! # Models
//!
//! | Model | Response | Columns |
//! | --- | --- | --- |
//! | confounder | $L$ | $(1, A, C)$ |
//! | mediator | $M$ | $(1, A, L, C)$ |
//! | outcome | $Y$ | $(1, A, M, A M, L, C)$, with $A M$ when the interaction is asked for |
//!
//! each a logistic model of a variable of 0 and 1 or a normal linear model
//! with variance $s^2 = \sum w r^2 / \sum w$, fitted with the case weights.
//! The means average over the persons with their weights.
//!
//! # Algorithm
//!
//! A binary variable is summed over its two values. A normal variable enters
//! through its mean where the function of it is linear, as the outcome's
//! mean is in $l$ and $m$ for a linear outcome. Otherwise its integral is a
//! Gauss-Hermite rule of $K$ nodes $z_k$ with weights $w_k$
//! (`epistat_mixed::quadrature`):
//!
//! $$
//! \int f(x) \thinspace N(x; \mu, s^2) \thinspace dx = \sum_k w_k f(\mu + s z_k)
//! $$
//!
//! A linear mediator with a linear confounder is normal marginal over $L$,
//! with mean
//! $b_0 + b_A a^{\prime} + b_L \mathbb{E}[L \mid a^{\prime}, C] + b_C^\top C$
//! and variance $s_M^2 + b_L^2 s_L^2$. The rule is exact for polynomials of
//! degree $2K - 1$; for the logistic function of a normal variable of
//! standard deviation 2 its error is about $10^{-9}$ with the default 32
//! nodes. Every quantity is
//! computed with its exact gradient in the models' parameters by
//! forward-mode differentiation.
//!
//! # Variance
//!
//! The means are solutions of $\sum_i w_i (y_i(\phi) - y) = 0$ stacked with
//! the score equations of the three models and of their residual variances,
//! with $\phi$ the models' parameters. On the dfbeta scale the influence of
//! person $i$ on $y(a, a^{\prime})$ is
//!
//! $$
//! \mathrm{IF}_ i = w_i (y_i - y) / S + G^\top \phi_i, \qquad
//! G = \sum_j w_j \thinspace \partial y_j / \partial \phi \thinspace / S, \qquad
//! S = \sum_j w_j
//! $$
//!
//! with $\phi_i$ the influences of the models' coefficients (`sandwich`'s
//! estfun times bread) and $w_i (r_i^2 - s^2) / \sum w$ of a residual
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

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Diagnostics, Estimator, FitError, FitPolicy, Level,
    Missing, Table, Weights,
};
use epistat_glm::{Family, Link};
use epistat_linalg::design::Terms;
use epistat_linalg::{Mat, MatRef};

use super::marginal::{FittedModel, MarginalMediation, NestedMeans, finish};
use super::{ExposureLevels, Regression, mediation_roles, residual_variance_influence};
use crate::dual::Dual;
use crate::error::{Error, Model, Result, domain, empty};
use crate::shared::{
    case_weights, check_finite, check_len, compensated, finite_design, fit_glm, glm_data, is_binary,
};
use crate::stack::{Correction, corrected_influence, fit_influence, root_glm};

/// The data of [`MediateInterventional::fit_data`].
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

/// What the interventional estimator does besides the data, as the
/// specification gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct InterventionalOptions {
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
    /// The reference level $a^\ast$, by default 0.
    pub reference: f64,
    /// The mediator level of the controlled direct effect, by default 0.
    pub mediator_level: f64,
    /// The quadrature nodes of the Gauss-Hermite rule over a normal variable, 1 to 100,
    /// by default 32.
    pub quadrature_nodes: usize,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    /// What the models accept of a fit they flag.
    pub policy: FitPolicy,
}

/// Where each model's parameters sit in $\phi$: the coefficients from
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

    /// $x^\top b$ over the coefficients of `block` from its column `from`, with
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

    /// $Q(a, m) = \mathbb{E}_ {l \sim L \mid a} \thinspace \mathbb{E}[Y \mid a, m, l]$.
    fn q(&self, a: f64, m: &Dual, c: &[f64]) -> Dual {
        let linear = self.outcome.linear;
        self.over_confounder(a, c, linear, &|l: &Dual| {
            let eta = self.outcome_eta(a, m, l, c);
            if linear { eta } else { eta.expit() }
        })
    }

    /// $y_i(a, a^{\prime})$: $Q(a, m)$ averaged over the mediator's distribution
    /// under $a^{\prime}$, marginal over the confounder.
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
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value
/// that is not finite and a number of nodes outside 1 to 100;
/// [`Error::Invalid`] for a logistic model of a variable that is not 0 and
/// 1, equal or not finite levels, and too few clusters; [`Error::Aliased`] and
/// [`Error::Fit`] for a model that has an aliased column or does not fit, and
/// a refusal of the nuisance policy for one that does not converge.
pub(crate) fn mediate_interventional(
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
        }
        .policy(opts.policy);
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
            let s2 = residual_variance_influence(y, &fit.fitted(), &omega, &mut column);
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
    let nodes = epistat_mixed::quadrature::gauss_hermite(opts.quadrature_nodes)
        .map_err(|_| domain("quadrature_nodes", opts.quadrature_nodes as f64, "1 to 100"))?;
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

epistat_core::spec! {
    /// Interventional direct and indirect effects by g-computation when the
    /// exposure affects a confounder of the mediator and the outcome, as
    /// `CMAverse::cmest(model = "gformula", postc = "l")`: the outcome,
    /// exposure, mediator, that confounder, case weights and clusters by
    /// name, the covariates of the three models, and the two levels of the
    /// exposure contrasted, with the variance of the stacked estimating
    /// equations.
    ///
    /// ```
    /// use epistat_causal::mediation::{ExposureLevels, MediateInterventional, Regression};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 400;
    /// let c: Vec<f64> = (0..n).map(|i| ((i * 7) % 10) as f64 / 10.0).collect();
    /// let a: Vec<f64> = (0..n).map(|i| f64::from(u8::from((i * 13) % 10 < 3 + (i % 4)))).collect();
    /// let l: Vec<f64> = (0..n).map(|i| f64::from(u8::from((i * 11 + 3) % 7 < 2 + 2 * a[i] as usize))).collect();
    /// let m: Vec<f64> = (0..n).map(|i| 0.5 * a[i] + l[i] + ((i * 17) % 7) as f64 / 7.0).collect();
    /// let y: Vec<f64> = (0..n).map(|i| a[i] + 2.0 * m[i] + l[i] + ((i * 5) % 11) as f64 / 11.0).collect();
    /// let data = Table::builder()
    ///     .col("y", &y).col("a", &a).col("m", &m).col("l", &l).col("c", &c)
    ///     .build()?;
    /// let fit = MediateInterventional::new(ExposureLevels { exposed: 1.0, reference: 0.0 })
    ///     .outcome("y")
    ///     .exposure("a")
    ///     .mediator("m")
    ///     .confounder("l")
    ///     .confounder_model(Regression::Logistic)
    ///     .terms(Terms::new().numeric("c"))
    ///     .fit(&data)?;
    /// assert!(fit.total_indirect().se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct MediateInterventional {
        required {
            /// The exposed and reference levels of the exposure.
            levels / get_levels: ExposureLevels, r "astar";
        }
        optional {
            /// The covariates of the three models.
            terms / get_terms: Terms as into = Terms::new(), r "basec";
            /// The model of the confounder, linear by default.
            confounder_model / get_confounder_model: Regression = Regression::Linear, r "postcreg";
            /// The model of the mediator, linear by default.
            mediator_model / get_mediator_model: Regression = Regression::Linear, r "mreg";
            /// The model of the outcome, linear by default.
            outcome_model / get_outcome_model: Regression = Regression::Linear, r "yreg";
            /// Whether the outcome model has the exposure-mediator product.
            interaction / get_interaction: bool = true, r "EMint";
            /// The mediator level of the controlled direct effect.
            mediator_level / get_mediator_level: f64 = 0.0, r "mval";
            /// The quadrature nodes of the Gauss-Hermite rule over a normal variable, 1
            /// to 100.
            quadrature_nodes / get_quadrature_nodes: usize = 32, r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r _;
            /// What the confounder, mediator and outcome models accept of a
            /// fit they flag: non-convergence and separation are refused
            /// unless accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "outcome";
            /// The column of the exposure: a number, or a bool or 0 and 1.
            exposure / get_exposure: String as into, r "exposure";
            /// The column of the mediator: a number, or a bool or 0 and 1.
            mediator / get_mediator: String as into, r "mediator";
            /// The column of the confounder of the mediator and the outcome
            /// that the exposure affects: a number, or a bool or 0 and 1.
            confounder / get_confounder: String as into, r "postc";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r _;
            /// The column of the clusters.
            cluster / get_cluster: String as into, r _;
        }
    }
}

impl MediateInterventional {
    /// The effects from `data`, the roles read from the columns the
    /// specification names and the covariates' design built from its terms
    /// with each factor and bool coded against its reference level and no
    /// column of ones, since the models add their own intercept.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Unsupported`] for frequency weights; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        let confounder = crate::bind::required("confounder", self.confounder.as_deref())?;
        let roles = mediation_roles!(self, Some(confounder));
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let input = InterventionalInput {
            outcome: bound.outcome.values(),
            exposure: bound.exposure.values(),
            mediator: bound.mediator.values(),
            confounder: bound
                .confounder
                .as_ref()
                .map(|c| c.values())
                .unwrap_or_default(),
            covariates: bound.covariates.x(),
            weight: bound.case_weights()?,
            cluster: bound.cluster(),
        };
        let mut fit = self.fit_data(&input)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The effects on the columns of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles and terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons, a value that is not finite and a number of nodes
    /// outside 1 to 100; [`Error::Invalid`] for a logistic model of a
    /// variable that is not 0 and 1, equal or not finite levels, and too few
    /// clusters; [`Error::Aliased`] and [`Error::Fit`] for a model that has an
    /// aliased column or does not fit, and a refusal of the nuisance policy
    /// for one that does not converge.
    pub fn fit_data(
        &self,
        input: &InterventionalInput<'_>,
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        let opts = InterventionalOptions {
            confounder_model: self.confounder_model,
            mediator_model: self.mediator_model,
            outcome_model: self.outcome_model,
            interaction: self.interaction,
            exposed: self.levels.exposed,
            reference: self.levels.reference,
            mediator_level: self.mediator_level,
            quadrature_nodes: self.quadrature_nodes,
            level: self.level,
            policy: self.nuisance_policy,
        };
        let mut fit = mediate_interventional(input, &opts)?;
        fit.diagnostics = Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy));
        Ok(fit)
    }
}

impl Estimator for MediateInterventional {
    type Fit = MarginalMediation;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<MarginalMediation, FitError<MarginalMediation, Error>> {
        self.fit_counted(data, Some(counts))
    }
}
