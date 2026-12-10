//! Efficient one-step and targeted estimators of the interventional direct
//! and indirect effects with a binary confounder of the mediator and the
//! outcome that the exposure affects, and of the natural effects without
//! one (Díaz, Hejazi, Rudolph and van der Laan 2021), from nuisance models
//! fitted by any [`Learner`] and cross-fitted.
//!
//! # What it estimates
//!
//! With covariates $W$, a binary exposure $A$, a binary confounder $Z$ of the
//! mediators and the outcome that $A$ affects, mediators $M$ (one or more
//! columns) and an outcome $Y$, the interventional mean with the exposure at
//! $a^{\prime}$ and the mediators drawn from their distribution under
//! $a^\ast$ given $W$ is
//!
//! $$
//! \begin{aligned}
//! \theta(a^{\prime}, a^\ast) &= \mathbb{E}_ W \sum_z \int b(a^{\prime}, z, m, W) \thinspace q(z \mid a^{\prime}, W) \thinspace p(m \mid a^\ast, W) \thinspace dm \cr
//! b(a, z, m, w) &= \mathbb{E}[Y \mid A = a, Z = z, M = m, W = w] \cr
//! q(z \mid a, w) &= \Pr(Z = z \mid A = a, W = w) \cr
//! p(m \mid a, w) &= \text{the density of } M \text{ given } A = a, W = w \text{, marginal over } Z
//! \end{aligned}
//! $$
//!
//! the same mean $y(a^{\prime}, a^\ast)$ that [`super::MediateInterventional`]
//! gives by parametric g-computation, and the effects are its differences as
//! in [`MarginalMediation`]. Without the confounder $Z$ drops out and
//! $\theta(a^{\prime}, a^\ast)$ is the mean
//! $\mathbb{E}[Y(a^{\prime}, M(a^\ast))]$ of the natural effects (Tchetgen
//! Tchetgen and Shpitser 2012).
//!
//! # The efficient influence function
//!
//! With $g(a \mid w) = \Pr(A = a \mid W = w)$,
//! $h(a \mid m, w) = \Pr(A = a \mid M = m, W = w)$ and
//! $r(z \mid a, m, w) = \Pr(Z = z \mid A = a, M = m, W = w)$, the ratio of
//! mediator densities is written without a density of $M$ (Lemma 1 of
//! Díaz et al.):
//!
//! $$
//! \begin{aligned}
//! c(z, m, w) &= \frac{p(m \mid a^\ast, w)}{p(m \mid a^{\prime}, z, w)}
//! = \frac{g(a^{\prime} \mid w)}{g(a^\ast \mid w)} \cdot \frac{q(z \mid a^{\prime}, w)}{r(z \mid a^{\prime}, m, w)} \cdot \frac{h(a^\ast \mid m, w)}{h(a^{\prime} \mid m, w)} \cr
//! u(z, w) &= \mathbb{E}\bigl[ b(a^{\prime}, z, M, W) \thinspace c(z, M, W) \bigm| Z = z, A = a^{\prime}, W = w \bigr] \cr
//! v(w) &= \mathbb{E}\bigl[ \bar Q(M, W) \bigm| A = a^\ast, W = w \bigr], \qquad \bar Q(m, w) = \textstyle\sum_z b(a^{\prime}, z, m, w) \thinspace q(z \mid a^{\prime}, w)
//! \end{aligned}
//! $$
//!
//! and the efficient influence function of $\theta(a^{\prime}, a^\ast)$ is
//! $D - \theta$ with $D = D_Y + D_Z + D_M + v(W)$,
//!
//! $$
//! \begin{aligned}
//! D_Y &= \frac{\mathbf{1}(A = a^{\prime})}{g(a^{\prime} \mid W)} \thinspace c(Z, M, W) \bigl(Y - b(a^{\prime}, Z, M, W)\bigr) \cr
//! D_Z &= \frac{\mathbf{1}(A = a^{\prime})}{g(a^{\prime} \mid W)} \bigl(u(1, W) - u(0, W)\bigr) \bigl(Z - q(1 \mid a^{\prime}, W)\bigr) \cr
//! D_M &= \frac{\mathbf{1}(A = a^\ast)}{g(a^\ast \mid W)} \bigl(\bar Q(M, W) - v(W)\bigr)
//! \end{aligned}
//! $$
//!
//! For the natural effects $q = r = 1$, $D_Z = 0$ and
//! $c = g(a^{\prime}) h(a^\ast) / (g(a^\ast) h(a^{\prime}))$, the efficient
//! influence function of Tchetgen Tchetgen and Shpitser.
//!
//! # Nuisance models
//!
//! Each is fitted by its learner of [`EfficientLearners`], with the case
//! weights, to the columns
//!
//! | Model | Response | Covariates | Family |
//! | --- | --- | --- | --- |
//! | $g$ | $A$ | $W$ | binomial |
//! | $h$ | $A$ | $(M, W)$ | binomial |
//! | $b$ | $Y$ | $(M, Z, A, W)$ | binomial for a binary outcome, Gaussian otherwise |
//! | $q$ | $Z$ | $(A, W)$ | binomial |
//! | $r$ | $Z$ | $(A, M, W)$ | binomial |
//! | $u$ | $b(a^{\prime}, Z, M, W) \thinspace c(Z, M, W)$ | $(Z, A, W)$ | Gaussian, predicted at $A = a^{\prime}$ |
//! | $v$ | $\bar Q(M, W)$ | $(A, W)$ | Gaussian, predicted at $A = a^\ast$ |
//!
//! without $Z$ for the natural effects. The pseudo-outcomes of $u$ and $v$
//! are computed on the rows the models are fitted to, from $b$, $g$, $h$,
//! $q$ and $r$ fitted to those rows, for every row with the exposure set to
//! $a^{\prime}$ in $b$, $q$ and $r$, as `medoutcon` builds them. $u$ is fitted
//! for each $(a^{\prime}, a^\ast)$ and $v$ for each $a^{\prime}$. The outcome
//! is mapped to $[0, 1]$ by its observed range $[l, u]$ first,
//! $Y^\ast = (Y - l) / (u - l)$, as `medoutcon` maps it, and the estimates and
//! influences are mapped back.
//!
//! With [`EfficientOptions::folds`] the persons are divided into folds
//! ([`FoldAssignment`], stratified by the exposure, clusters whole) and each person's
//! predictions come from the models fitted to the other folds (cross-fitting,
//! Chernozhukov et al. 2018); without them every model is fitted to every
//! person. The folds are fitted in parallel and the predictions gathered by
//! person, so they do not depend on the number of threads.
//!
//! [`EfficientOptions::propensity_rule`] keeps $g(a \mid W)$ and
//! $h(a \mid M, W)$ for each $a$ within its bounds; `medoutcon`'s are
//! $[0.005, 0.995]$.
//!
//! # The one-step estimator
//!
//! $\hat\theta_{\text{os}} = \sum_i w_i D_i / \sum_i w_i$, with each $D_i$ from
//! the models of its fold. Stabilised ([`EfficientOptions::stabilisation`],
//! the default, as `medoutcon`), $D_Y$, $D_Z$ and $D_M$ are divided by the
//! weighted means in the person's fold of
//! $\mathbf{1}(A = a^{\prime}) c / g(a^{\prime})$,
//! $\mathbf{1}(A = a^{\prime}) / g(a^{\prime})$ and
//! $\mathbf{1}(A = a^\ast) / g(a^\ast)$, which keeps the limit distribution
//! (Díaz et al., section 4).
//!
//! # The targeted estimator
//!
//! On the scale of $Y^\ast$, with the predictions bounded to
//! $[\delta, 1 - \delta]$ before their logits are taken ($\delta$ =
//! [`EfficientOptions::outcome_bound`]), the cross-fitted predictions are
//! moved along logistic paths whose scores are the three terms of $D$. With
//! the weights $w \mathbf{1}(A = a^{\prime}) / g(a^{\prime})$, the two
//! updates
//!
//! $$
//! \begin{aligned}
//! \operatorname{logit} \tilde b(a^{\prime}, z) &= \operatorname{logit} b(a^{\prime}, z) + \epsilon_Y c(z, M, W) \cr
//! \operatorname{logit} \tilde q(1) &= \operatorname{logit} q(1 \mid a^{\prime}) + \epsilon_Z \bigl(u(1) - u(0)\bigr)
//! \end{aligned}
//! $$
//!
//! are repeated until both
//! $\lvert \sum w \mathbf{1}(A = a^{\prime}) / g(a^{\prime}) \thinspace \tilde c \thinspace (Y^\ast - \tilde b(a^{\prime}, Z)) \rvert / \sum w$
//! and
//! $\lvert \sum w \mathbf{1}(A = a^{\prime}) / g(a^{\prime}) \thinspace (u(1) - u(0)) (Z - \tilde q(1)) \rvert / \sum w$
//! are below $\mathrm{se}(\hat\theta_{\text{os}}) / \log n$. Then
//! $\tilde Q = \sum_z \tilde b(a^{\prime}, z) \tilde q(z)$, and with the
//! weights $w \mathbf{1}(A = a^\ast) / g(a^\ast)$
//!
//! $$
//! \operatorname{logit} \tilde v = \operatorname{logit} v + \epsilon_M,
//! \qquad
//! \hat\theta_{\text{tmle}} = \textstyle\sum w \tilde v / \sum w,
//! $$
//!
//! with $\tilde c$ from $\tilde q$, each $\epsilon$ the root of its score
//! equation (`crate::tmle`'s bracketed root), $Y^\ast$ the response of the
//! first, $Z$ of the second and $\tilde Q$ of the last, and $n$ the persons of
//! positive weight. This is the algorithm of section 4 of Díaz et al. as
//! `medoutcon` runs it: $u$ is kept from the initial fits, and $v$ is moved
//! by an intercept with the weights $\mathbf{1}(A = a^\ast) / g(a^\ast)$
//! rather than refitted to $\tilde Q$, the same score equation. More than
//! [`EfficientOptions::max_iterations`] rounds is an error.
//!
//! # Variance
//!
//! The influence of person $i$ on $\theta$ is
//! $w_i (D_i - \hat\theta_{\text{os}}) / \sum w$ on the scale of $Y$, for both
//! estimators: the targeted estimator has the influence function of the
//! one-step estimator, as in `medoutcon`. The variances are those of
//! `Influence::variance` with the crate's rule, the $n$ divisor without
//! clusters and $G / (G - 1)$ with $G$ clusters, where `medoutcon` divides by
//! $n - 1$.
//!
//! # How it relates to g-computation
//!
//! [`super::MediateInterventional`] estimates the same means by
//! substitution into parametric models of the confounder, the mediator and
//! the outcome. When those models are right it is consistent and efficient
//! within them; when any is wrong it is not. The estimators here are
//! consistent when one of the combinations of Lemma 2 of Díaz et al. is
//! right ($v$ or $g$ together with $(q, h, r)$, $(b, q)$ or $(b, u)$), and
//! efficient in the nonparametric model when all converge fast enough.
//! With generalised linear models as learners and no cross-fitting, both are
//! consistent where the models of [`super::MediateInterventional`] are right
//! and those here contain the truth, and the two then differ by
//! $O(n^{-1/2})$, as two regular estimators of one mean.
//!
//! # Edge cases
//!
//! The exposure needs persons of positive weight at both levels, the
//! confounder values 0 and 1, and the outcome two values. A prediction of
//! $g$, $h$, $q$ or $r$ that is not strictly between 0 and 1 after the
//! bounds is an error, as is a fold without persons of positive weight at
//! an exposure level when the weights are stabilised. A learner that fails
//! is [`Error::Learner`] with its fold.
//!
//! # References
//!
//! 1. Díaz I, Hejazi NS, Rudolph KE, van der Laan MJ. Nonparametric efficient
//!    causal mediation with intermediate confounders. Biometrika.
//!    2021;108(3):627-41.
//! 2. Hejazi NS, Rudolph KE, Díaz I. medoutcon: Nonparametric efficient
//!    causal mediation analysis with machine learning in R. J Open Source
//!    Softw. 2022;7(69):3979.
//! 3. Tchetgen Tchetgen EJ, Shpitser I. Semiparametric theory for causal
//!    mediation analysis: efficiency bounds, multiple robustness and
//!    sensitivity analysis. Ann Stat. 2012;40(3):1816-45.
//! 4. VanderWeele TJ, Vansteelandt S, Robins JM. Effect decomposition in the
//!    presence of an exposure-induced mediator-outcome confounder.
//!    Epidemiology. 2014;25(2):300-6.
//! 5. Chernozhukov V, Chetverikov D, Demirer M, Duflo E, Hansen C, Newey W,
//!    Robins J. Double/debiased machine learning for treatment and structural
//!    parameters. Econom J. 2018;21(1):C1-68.

use epistat_core::{CaseWeights, Level, PropensityRule, Stabilisation};
use epistat_glm::Family;
use epistat_kernels::math;
use epistat_linalg::{Mat, MatRef};
use epistat_stats::weighted::ProbabilityBounds;
use rayon::prelude::*;

use super::marginal::{MarginalMediation, NestedMeans, finish};
use crate::error::{Error, Model, Result, domain, domain_at, empty};
use crate::shared::{
    case_weights, check_arms, check_finite, check_len, compensated, finite_design, is_binary,
};
use crate::superlearner::{FoldAssignment, Learner, LearnerData, Predictor, Rows};
use crate::tmle::fluctuation::{Logistic, root};
use crate::tmle::{expits, flag, logits};

/// The data of [`mediate_efficient`].
#[derive(Debug, Clone, Copy)]
pub struct EfficientInput<'a> {
    /// The outcome, binary (every value 0 or 1) or continuous.
    pub outcome: &'a [f64],
    /// The exposure of each person.
    pub exposure: &'a [bool],
    /// The mediators, one row per person and one column per mediator.
    pub mediator: MatRef<'a, f64>,
    /// The confounder of the mediators and the outcome that the exposure
    /// affects, 0 or 1; `None` for the natural effects.
    pub confounder: Option<&'a [f64]>,
    /// The covariates, one row per person, without a constant column; no
    /// columns for none.
    pub covariates: MatRef<'a, f64>,
    /// Case weights, 1 for each person when `None`, given to every fit; a
    /// person of weight 0 leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, for the variance, kept in one fold.
    pub cluster: Option<&'a [u32]>,
}

/// The learners of the nuisance models of [`mediate_efficient`], which the
/// module documentation lists with their columns.
#[derive(Debug, Clone, Copy)]
pub struct EfficientLearners<'a> {
    /// `g`, the exposure on the covariates.
    pub propensity: &'a dyn Learner,
    /// `h`, the exposure on the mediators and the covariates.
    pub mediator_propensity: &'a dyn Learner,
    /// `b`, the outcome on the mediators, the confounder, the exposure and
    /// the covariates.
    pub outcome: &'a dyn Learner,
    /// `q`, the confounder on the exposure and the covariates.
    pub confounder: &'a dyn Learner,
    /// `r`, the confounder on the exposure, the mediators and the covariates.
    pub confounder_given_mediator: &'a dyn Learner,
    /// `u`, the outcome model integrated over the mediators, on the
    /// confounder, the exposure and the covariates.
    pub mediator_integral: &'a dyn Learner,
    /// `v`, the outcome model integrated over the confounder and the
    /// mediators, on the exposure and the covariates.
    pub nested_integral: &'a dyn Learner,
}

impl<'a> EfficientLearners<'a> {
    /// `learner` for every model.
    #[must_use]
    pub fn all(learner: &'a dyn Learner) -> Self {
        Self {
            propensity: learner,
            mediator_propensity: learner,
            outcome: learner,
            confounder: learner,
            confounder_given_mediator: learner,
            mediator_integral: learner,
            nested_integral: learner,
        }
    }
}

/// The estimator of [`mediate_efficient`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EfficientEstimator {
    /// The one-step estimator, the mean of the efficient influence function.
    OneStep,
    /// The targeted minimum loss estimator, `medoutcon`'s default.
    #[default]
    Tmle,
}

/// What [`mediate_efficient`] does besides the data and the learners.
#[derive(Debug, Clone, PartialEq)]
pub struct EfficientOptions {
    /// The family of the outcome model `b`, fitted to the outcome scaled to
    /// `[0, 1]`: binomial for a binary outcome (quasi-binomial for one in
    /// between), Gaussian otherwise. No default: the choice changes the
    /// estimate.
    pub family: Family,
    /// The estimator, by default the targeted one.
    pub estimator: EfficientEstimator,
    /// The folds of the cross-fitting, `None` to fit every model to every
    /// person.
    pub folds: Option<FoldAssignment>,
    /// The bounds of `g(a | W)` and `h(a | M, W)` for each level `a`, by
    /// default none; `medoutcon`'s are `[0.005, 0.995]`.
    pub propensity_rule: PropensityRule,
    /// Whether the terms of the influence function are divided by the means
    /// of their weights in each fold, by default true, as `medoutcon`.
    pub stabilisation: Stabilisation,
    /// The bound $\delta$ of the scaled predictions of the targeted estimator,
    /// kept in $[\delta, 1 - \delta]$ before their logits are taken, with
    /// $0 \lt \delta \lt 0.5$. The default is `1e-5`, as `medoutcon`.
    pub outcome_bound: f64,
    /// The most rounds of the targeted estimator's fluctuations of `b` and
    /// `q`, at least 1, by default 10.
    pub max_iterations: usize,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
}

impl EfficientOptions {
    /// The options with the outcome `family`, `folds` and the defaults
    /// otherwise.
    #[must_use]
    pub fn new(family: Family, folds: Option<FoldAssignment>) -> Self {
        Self {
            family,
            estimator: EfficientEstimator::Tmle,
            folds,
            propensity_rule: PropensityRule::None,
            stabilisation: Stabilisation::Marginal,
            outcome_bound: 1e-5,
            max_iterations: 10,
            level: Level::default(),
        }
    }
}

/// The nuisance predictions of some persons, indexed by exposure level $a$,
/// confounder level $z$ and, for $u$ and $v$, by $a^{\prime}$ and $a^\ast$.
#[derive(Default)]
struct Nuisance {
    /// $g(a \mid W)$, bounded.
    g: [Vec<f64>; 2],
    /// $h(a \mid M, W)$, bounded.
    h: [Vec<f64>; 2],
    /// $q(1 \mid a, W)$, 1 without a confounder.
    q1: [Vec<f64>; 2],
    /// $r(1 \mid a, M, W)$, 1 without a confounder.
    r1: [Vec<f64>; 2],
    /// $b(a, z, M, W)$.
    b: [[Vec<f64>; 2]; 2],
    /// $u(1, a^{\prime}, W) - u(0, a^{\prime}, W)$ for $(a^{\prime}, a^\ast)$, 0 without a confounder.
    u_diff: [[Vec<f64>; 2]; 2],
    /// $v(a^\ast, W)$ of the pseudo-outcome of $a^{\prime}$.
    v: [[Vec<f64>; 2]; 2],
}

impl Nuisance {
    /// `f` applied to every field, in a fixed order.
    fn each(&mut self, mut f: impl FnMut(&mut Vec<f64>)) {
        let Self {
            g,
            h,
            q1,
            r1,
            b,
            u_diff,
            v,
        } = self;
        for x in g.iter_mut().chain(h).chain(q1).chain(r1) {
            f(x);
        }
        for x in b.iter_mut().chain(u_diff).chain(v).flatten() {
            f(x);
        }
    }
}

/// `P(Z = z)` from `P(Z = 1)`.
fn at_level(z: f64, p1: f64) -> f64 {
    z * p1 + (1.0 - z) * (1.0 - p1)
}

/// The columns of the full data that the nuisance models are fitted to, with
/// where the exposure and the confounder sit in each.
struct Designs {
    /// `[M, W]`.
    h: Mat<f64>,
    /// `[M, Z, A, W]`, without `Z` for the natural effects.
    b: Mat<f64>,
    /// The column of `Z` in `b`, and of `A`.
    b_z: Option<usize>,
    b_a: usize,
    /// `[A, W]`, of `q` and `v`, `A` in column 0.
    aw: Mat<f64>,
    /// `[A, M, W]`, `A` in column 0.
    r: Mat<f64>,
    /// `[Z, A, W]`, `Z` in column 0 and `A` in column 1.
    u: Mat<f64>,
}

/// The columns `blocks` side by side, each with `n` rows.
fn columns(n: usize, blocks: &[MatRef<'_, f64>]) -> Mat<f64> {
    let width = blocks.iter().map(MatRef::ncols).sum();
    let mut out = Mat::zeros(n, width);
    let mut at = 0;
    for block in blocks {
        for j in 0..block.ncols() {
            for i in 0..n {
                out[(i, at + j)] = block[(i, j)];
            }
        }
        at += block.ncols();
    }
    out
}

/// The rows `rows` of `x` with the columns of `set` replaced by constants.
fn rows_set(x: MatRef<'_, f64>, rows: &[usize], set: &[(usize, f64)]) -> Mat<f64> {
    let mut out = Mat::from_fn(rows.len(), x.ncols(), |r, j| x[(rows[r], j)]);
    for &(j, value) in set {
        for r in 0..rows.len() {
            out[(r, j)] = value;
        }
    }
    out
}

/// The data of everything [`fold`] fits, for every person.
struct Data<'a> {
    input: &'a EfficientInput<'a>,
    learners: &'a EfficientLearners<'a>,
    /// The outcome on `[0, 1]`.
    scaled: &'a [f64],
    family: Family,
    /// The exposure as 0 and 1.
    a: &'a [f64],
    designs: &'a Designs,
    bound: Option<ProbabilityBounds>,
}

impl Data<'_> {
    fn learner_data<'b>(
        &'b self,
        x: MatRef<'b, f64>,
        y: &'b [f64],
        family: Family,
        model: Model,
    ) -> LearnerData<'b> {
        LearnerData {
            x,
            y,
            weight: self.input.weight,
            cluster: self.input.cluster,
            family,
            model,
        }
    }
}

/// `learner` fitted to the rows `train` of `data`.
fn fit_rows(
    learner: &dyn Learner,
    data: &LearnerData<'_>,
    train: &[usize],
    fold: Option<usize>,
) -> Result<Box<dyn Predictor>> {
    let rows = Rows::of(data, train);
    learner
        .fit(&rows.data(data)?)
        .map_err(|e| Error::learner(0, fold, e))
}

/// The predictions of `fit` at the rows `rows` of `x` with the columns `set`
/// replaced, one finite value per row.
fn predict_at(
    fit: &dyn Predictor,
    x: MatRef<'_, f64>,
    rows: &[usize],
    set: &[(usize, f64)],
    fold: Option<usize>,
) -> Result<Vec<f64>> {
    let at = rows_set(x, rows, set);
    let p = fit
        .predict(at.as_ref())
        .map_err(|e| Error::learner(0, fold, e))?;
    check_len("predictions", p.len(), rows.len())?;
    check_finite("predictions", &p)?;
    Ok(p)
}

/// $\Pr(A = a)$ for $a = 0, 1$ from $\Pr(A = 1)$, within the bounds and strictly
/// between 0 and 1.
fn arms(p1: &[f64], bound: Option<ProbabilityBounds>, name: &'static str) -> Result<[Vec<f64>; 2]> {
    let out = [0.0, 1.0].map(|a| {
        p1.iter()
            .map(|&p| {
                let pa = at_level(a, p);
                bound.map_or(pa, |b| b.apply(pa))
            })
            .collect::<Vec<f64>>()
    });
    for arm in &out {
        open_unit(arm, name)?;
    }
    Ok(out)
}

/// Every value strictly between 0 and 1.
fn open_unit(values: &[f64], name: &'static str) -> Result<()> {
    match values.iter().position(|&p| !(p > 0.0 && p < 1.0)) {
        Some(i) => Err(domain_at(name, values[i], "(0, 1)", i)),
        None => Ok(()),
    }
}

/// The nuisance predictions of the persons `valid` from the models fitted to
/// the persons `train`, `fold` naming the fold in errors.
fn fold(d: &Data<'_>, train: &[usize], valid: &[usize], fold: Option<usize>) -> Result<Nuisance> {
    let input = d.input;
    let z = input.confounder;
    let designs = d.designs;
    // The persons predicted: the training rows, then the validation rows
    // when they differ.
    let crossed = fold.is_some();
    let targets: Vec<usize> = if crossed {
        train.iter().chain(valid).copied().collect()
    } else {
        train.to_vec()
    };
    let t = train.len();
    let tv = if crossed { t..targets.len() } else { 0..t };

    let g_data = d.learner_data(input.covariates, d.a, Family::Binomial, Model::Propensity);
    let g_fit = fit_rows(d.learners.propensity, &g_data, train, fold)?;
    let g = arms(
        &predict_at(&*g_fit, input.covariates, &targets, &[], fold)?,
        d.bound,
        "propensity predictions",
    )?;
    let h_data = d.learner_data(
        designs.h.as_ref(),
        d.a,
        Family::Binomial,
        Model::MediatorPropensity,
    );
    let h_fit = fit_rows(d.learners.mediator_propensity, &h_data, train, fold)?;
    let h = arms(
        &predict_at(&*h_fit, designs.h.as_ref(), &targets, &[], fold)?,
        d.bound,
        "mediator propensity predictions",
    )?;
    let b_data = d.learner_data(designs.b.as_ref(), d.scaled, d.family, Model::Outcome);
    let b_fit = fit_rows(d.learners.outcome, &b_data, train, fold)?;
    let mut b: [[Vec<f64>; 2]; 2] = Default::default();
    for (a, row) in b.iter_mut().enumerate() {
        let a_value = flag(a == 1);
        if let Some(zc) = designs.b_z {
            for (zl, cell) in row.iter_mut().enumerate() {
                *cell = predict_at(
                    &*b_fit,
                    designs.b.as_ref(),
                    &targets,
                    &[(zc, flag(zl == 1)), (designs.b_a, a_value)],
                    fold,
                )?;
            }
        } else {
            let set = [(designs.b_a, a_value)];
            let p = predict_at(&*b_fit, designs.b.as_ref(), &targets, &set, fold)?;
            row[0].clone_from(&p);
            row[1] = p;
        }
    }
    let (q1, r1) = match z {
        Some(zv) => {
            let q_data =
                d.learner_data(designs.aw.as_ref(), zv, Family::Binomial, Model::Confounder);
            let q_fit = fit_rows(d.learners.confounder, &q_data, train, fold)?;
            let r_data = d.learner_data(
                designs.r.as_ref(),
                zv,
                Family::Binomial,
                Model::ConfounderGivenMediator,
            );
            let r_fit = fit_rows(d.learners.confounder_given_mediator, &r_data, train, fold)?;
            let mut q1: [Vec<f64>; 2] = Default::default();
            let mut r1: [Vec<f64>; 2] = Default::default();
            for a in 0..2 {
                let set = [(0, flag(a == 1))];
                q1[a] = predict_at(&*q_fit, designs.aw.as_ref(), &targets, &set, fold)?;
                open_unit(&q1[a], "confounder predictions")?;
                r1[a] = predict_at(&*r_fit, designs.r.as_ref(), &targets, &set, fold)?;
                open_unit(&r1[a], "confounder predictions given the mediator")?;
            }
            (q1, r1)
        }
        None => (
            [vec![1.0; targets.len()], vec![1.0; targets.len()]],
            [vec![1.0; targets.len()], vec![1.0; targets.len()]],
        ),
    };

    // The pseudo-outcome regressions, fitted to the training rows.
    let zt = |k: usize| z.map_or(1.0, |zv| zv[targets[k]]);
    let mut u_diff: [[Vec<f64>; 2]; 2] = Default::default();
    let mut v: [[Vec<f64>; 2]; 2] = Default::default();
    for ap in 0..2 {
        let qbar: Vec<f64> = (0..t)
            .map(|k| b[ap][1][k] * q1[ap][k] + b[ap][0][k] * (1.0 - q1[ap][k]))
            .collect();
        let pseudo = full_column(input.outcome.len(), train, &qbar);
        let v_data = d.learner_data(
            designs.aw.as_ref(),
            &pseudo,
            Family::Gaussian,
            Model::NestedIntegral,
        );
        let v_fit = fit_rows(d.learners.nested_integral, &v_data, train, fold)?;
        for (astar, cell) in v[ap].iter_mut().enumerate() {
            *cell = predict_at(
                &*v_fit,
                designs.aw.as_ref(),
                valid,
                &[(0, flag(astar == 1))],
                fold,
            )?;
        }
        if z.is_none() {
            for cell in &mut u_diff[ap] {
                *cell = vec![0.0; valid.len()];
            }
            continue;
        }
        for astar in 0..2 {
            let values: Vec<f64> = (0..t)
                .map(|k| {
                    let zk = zt(k);
                    let c = g[ap][k] / g[astar][k] * at_level(zk, q1[ap][k])
                        / at_level(zk, r1[ap][k])
                        * h[astar][k]
                        / h[ap][k];
                    b[ap][usize::from(zk > 0.5)][k] * c
                })
                .collect();
            let pseudo = full_column(input.outcome.len(), train, &values);
            let u_data = d.learner_data(
                designs.u.as_ref(),
                &pseudo,
                Family::Gaussian,
                Model::MediatorIntegral,
            );
            let u_fit = fit_rows(d.learners.mediator_integral, &u_data, train, fold)?;
            let a_value = flag(ap == 1);
            let one = predict_at(
                &*u_fit,
                designs.u.as_ref(),
                valid,
                &[(0, 1.0), (1, a_value)],
                fold,
            )?;
            let zero = predict_at(
                &*u_fit,
                designs.u.as_ref(),
                valid,
                &[(0, 0.0), (1, a_value)],
                fold,
            )?;
            u_diff[ap][astar] = one.iter().zip(&zero).map(|(x, y)| x - y).collect();
        }
    }
    let keep = |x: &[f64]| x[tv.clone()].to_vec();
    Ok(Nuisance {
        g: g.each_ref().map(|x| keep(x)),
        h: h.each_ref().map(|x| keep(x)),
        q1: q1.each_ref().map(|x| keep(x)),
        r1: r1.each_ref().map(|x| keep(x)),
        b: b.each_ref().map(|r| r.each_ref().map(|x| keep(x))),
        u_diff,
        v,
    })
}

/// A column of `n` values with `values` at the rows `rows` and 0 elsewhere,
/// for a pseudo-outcome known on the training rows only.
fn full_column(n: usize, rows: &[usize], values: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; n];
    for (&i, &x) in rows.iter().zip(values) {
        out[i] = x;
    }
    out
}

/// Each person's efficient influence function $D$ of $\theta(a^{\prime}, a^\ast)$ on the
/// scale of $Y^\ast$.
#[expect(clippy::too_many_arguments, reason = "the pieces of one contrast")]
fn influence_terms(
    nu: &Nuisance,
    scaled: &[f64],
    z: Option<&[f64]>,
    a: &[f64],
    w: &[f64],
    fold: &[usize],
    count: usize,
    (ap, astar): (usize, usize),
    stabilise: bool,
) -> Result<Vec<f64>> {
    let n = scaled.len();
    let zi = |i: usize| z.map_or(1.0, |zv| zv[i]);
    let mut y_term = vec![0.0; n];
    let mut z_term = vec![0.0; n];
    let mut m_term = vec![0.0; n];
    // The weights of the three terms, and their weighted sums by fold.
    let mut sums = vec![[0.0; 4]; count];
    let (lp, ls) = (flag(ap == 1), flag(astar == 1));
    #[expect(clippy::float_cmp, reason = "the exposure is exactly 0 or 1")]
    for i in 0..n {
        let ipw_p = flag(a[i] == lp) / nu.g[ap][i];
        let ipw_s = flag(a[i] == ls) / nu.g[astar][i];
        let zv = zi(i);
        let c = nu.g[ap][i] / nu.g[astar][i] * at_level(zv, nu.q1[ap][i])
            / at_level(zv, nu.r1[ap][i])
            * nu.h[astar][i]
            / nu.h[ap][i];
        let b_nat = nu.b[ap][usize::from(zv > 0.5)][i];
        let qbar = nu.b[ap][1][i] * nu.q1[ap][i] + nu.b[ap][0][i] * (1.0 - nu.q1[ap][i]);
        y_term[i] = ipw_p * c * (scaled[i] - b_nat);
        z_term[i] = if z.is_some() {
            ipw_p * nu.u_diff[ap][astar][i] * (zv - nu.q1[ap][i])
        } else {
            0.0
        };
        m_term[i] = ipw_s * (qbar - nu.v[ap][astar][i]);
        let s = &mut sums[fold[i]];
        s[0] += w[i] * ipw_p * c;
        s[1] += w[i] * ipw_p;
        s[2] += w[i] * ipw_s;
        s[3] += w[i];
    }
    let mut scale = vec![[1.0; 3]; count];
    if stabilise {
        for (f, s) in sums.iter().enumerate() {
            for j in 0..3 {
                if s[j] <= 0.0 {
                    return Err(Error::invalid_at(
                        "fold",
                        f,
                        "has no persons of positive weight at an exposure level of the contrast",
                    ));
                }
                scale[f][j] = s[j] / s[3];
            }
        }
    }
    Ok((0..n)
        .map(|i| {
            let s = scale[fold[i]];
            y_term[i] / s[0] + z_term[i] / s[1] + m_term[i] / s[2] + nu.v[ap][astar][i]
        })
        .collect())
}

/// The targeted estimate of $\theta(a^{\prime}, a^\ast)$ on the scale of $Y^\ast$, with the
/// scaled influence values `d` of the one-step estimator.
#[expect(clippy::too_many_arguments, reason = "the pieces of one contrast")]
fn targeted(
    nu: &Nuisance,
    scaled: &[f64],
    z: Option<&[f64]>,
    a: &[f64],
    w: &[f64],
    (ap, astar): (usize, usize),
    criterion: f64,
    opts: &EfficientOptions,
) -> Result<f64> {
    let n = scaled.len();
    let delta = opts.outcome_bound;
    let bounded = |p: f64| p.clamp(delta, 1.0 - delta);
    let total = compensated(w.iter().copied());
    let (lp, ls) = (flag(ap == 1), flag(astar == 1));
    #[expect(clippy::float_cmp, reason = "the exposure is exactly 0 or 1")]
    let tilt_p: Vec<f64> = (0..n)
        .map(|i| w[i] * flag(a[i] == lp) / nu.g[ap][i])
        .collect();
    #[expect(clippy::float_cmp, reason = "the exposure is exactly 0 or 1")]
    let tilt_s: Vec<f64> = (0..n)
        .map(|i| w[i] * flag(a[i] == ls) / nu.g[astar][i])
        .collect();
    let multiplier: Vec<f64> = (0..n)
        .map(|i| nu.g[ap][i] / nu.g[astar][i] * nu.h[astar][i] / nu.h[ap][i])
        .collect();
    let zi = |i: usize| z.map_or(1.0, |zv| zv[i]);
    let r1 = &nu.r1[ap];
    let mut q1 = nu.q1[ap].clone();
    let mut b1 = nu.b[ap][1].clone();
    let mut b0 = nu.b[ap][0].clone();
    let natural_of = |b1: &[f64], b0: &[f64]| -> Vec<f64> {
        (0..n)
            .map(|i| if zi(i) > 0.5 { b1[i] } else { b0[i] })
            .collect()
    };
    let covariates = |q1: &[f64]| -> [Vec<f64>; 3] {
        let c1: Vec<f64> = (0..n).map(|i| q1[i] / r1[i] * multiplier[i]).collect();
        let c0: Vec<f64> = (0..n)
            .map(|i| {
                if z.is_some() {
                    (1.0 - q1[i]) / (1.0 - r1[i]) * multiplier[i]
                } else {
                    c1[i]
                }
            })
            .collect();
        let natural = (0..n)
            .map(|i| if zi(i) > 0.5 { c1[i] } else { c0[i] })
            .collect();
        [natural, c1, c0]
    };
    let u_diff = &nu.u_diff[ap][astar];
    let mut buffer = Vec::with_capacity(n);
    let mut rounds = 0;
    loop {
        rounds += 1;
        let [c_nat, c1, c0] = covariates(&q1);
        let b_nat = natural_of(&b1, &b0);
        let offset_nat = logits(b_nat.iter().map(|&p| bounded(p)));
        let (e_y, _) = root(
            &Logistic {
                weight: &tilt_p,
                covariate: &c_nat,
                offset: &offset_nat,
                response: scaled,
            },
            Model::Fluctuation,
        )?;
        let moved = |b: &[f64], c: &[f64]| -> Vec<f64> {
            let o = logits(b.iter().map(|&p| bounded(p)));
            expits((0..n).map(|i| o[i] + e_y * c[i]).collect())
        };
        b1 = moved(&b1, &c1);
        b0 = moved(&b0, &c0);
        if let Some(zv) = z {
            let offset = logits(q1.iter().map(|&p| bounded(p)));
            let (e_z, _) = root(
                &Logistic {
                    weight: &tilt_p,
                    covariate: u_diff,
                    offset: &offset,
                    response: zv,
                },
                Model::Fluctuation,
            )?;
            q1 = expits((0..n).map(|i| offset[i] + e_z * u_diff[i]).collect());
        }
        let [c_nat, _, _] = covariates(&q1);
        let b_nat = natural_of(&b1, &b0);
        let score_y =
            compensated((0..n).map(|i| tilt_p[i] * c_nat[i] * (scaled[i] - b_nat[i]))) / total;
        let score_z = z.map_or(0.0, |zv| {
            compensated((0..n).map(|i| tilt_p[i] * u_diff[i] * (zv[i] - q1[i]))) / total
        });
        if score_y.abs() <= criterion && score_z.abs() <= criterion {
            break;
        }
        if rounds >= opts.max_iterations {
            return Err(Error::SearchFailed {
                model: Model::Fluctuation,
                iterations: Some(rounds),
            });
        }
    }
    let qbar: Vec<f64> = (0..n)
        .map(|i| bounded(b1[i] * q1[i] + b0[i] * (1.0 - q1[i])))
        .collect();
    let offset = logits(nu.v[ap][astar].iter().map(|&p| bounded(p)));
    let ones = vec![1.0; n];
    let (e_m, _) = root(
        &Logistic {
            weight: &tilt_s,
            covariate: &ones,
            offset: &offset,
            response: &qbar,
        },
        Model::Fluctuation,
    )?;
    buffer.extend(offset.iter().map(|&o| o + e_m));
    math::expit_in_place(&mut buffer);
    Ok(compensated((0..n).map(|i| w[i] * buffer[i])) / total)
}

/// The truncation bounds of `rule`; trimming is refused.
fn efficient_bounds(rule: PropensityRule) -> Result<Option<ProbabilityBounds>> {
    if crate::choices::trimming(rule)?.is_some() {
        return Err(Error::Unsupported {
            what: "trimming the propensity; truncate it instead",
        });
    }
    crate::choices::truncation(rule)
}

/// Efficient one-step or targeted estimates of the interventional direct and
/// indirect effects with a binary exposure-induced confounder of the
/// mediators and the outcome, or of the natural effects without one, from
/// nuisance models fitted by `learners` and cross-fitted on the folds of
/// the options, as the module documentation describes.
///
/// [`MarginalMediation::models`] is empty, and the controlled direct effect
/// is not estimated.
///
/// ```
/// use epistat_causal::engine::{
///     EfficientEstimator, EfficientInput, EfficientLearners, EfficientOptions, mediate_efficient,
/// };
/// use epistat_causal::superlearner::{FoldAssignment, GlmLearner};
/// use epistat_causal::{Family, Seed};
/// use epistat_linalg::Mat;
///
/// let n = 400;
/// let w = Mat::from_fn(n, 1, |i, _| ((i * 7) % 10) as f64 / 10.0);
/// let a: Vec<bool> = (0..n).map(|i| (i * 13) % 10 < 3 + (i % 4)).collect();
/// let z: Vec<f64> = (0..n)
///     .map(|i| f64::from(u8::from((i * 11 + 3) % 7 < 2 + 2 * usize::from(a[i]))))
///     .collect();
/// let m = Mat::from_fn(n, 1, |i, _| {
///     0.5 * f64::from(u8::from(a[i])) + 0.4 * z[i] + ((i * 17) % 13) as f64 / 6.0
/// });
/// let y: Vec<f64> = (0..n)
///     .map(|i| f64::from(u8::from(a[i])) + 2.0 * m[(i, 0)] + z[i] + ((i * 5) % 11) as f64 / 11.0)
///     .collect();
/// let input = EfficientInput {
///     outcome: &y,
///     exposure: &a,
///     mediator: m.as_ref(),
///     confounder: Some(&z),
///     covariates: w.as_ref(),
///     weight: None,
///     cluster: None,
/// };
/// let glm = GlmLearner::default();
/// let options = EfficientOptions {
///     estimator: EfficientEstimator::OneStep,
///     ..EfficientOptions::new(Family::Gaussian, Some(FoldAssignment::seeded(5, Seed(1))))
/// };
/// let fit = mediate_efficient(&input, &EfficientLearners::all(&glm), &options)?;
/// assert!(fit.total_indirect().se.is_some());
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value
/// that is not finite, a mediator without columns, an outcome bound outside
/// `(0, 0.5)`, no rounds, and a prediction of `g`, `h`, `q` or `r` outside
/// `(0, 1)`; [`Error::Invalid`] for an exposure level without persons of
/// positive weight, a confounder not of 0 and 1, an outcome of one value, a
/// family other than binomial and Gaussian,
/// folds that do not fit the data, a fold without persons at an exposure
/// level when the weights are stabilised, and too few clusters;
/// [`Error::Learner`] for a learner that fails, with its fold;
/// [`Error::Infeasible`] for a fluctuation without a finite root and
/// [`Error::SearchFailed`] for a targeted estimator whose scores are not
/// solved within the rounds.
pub fn mediate_efficient(
    input: &EfficientInput<'_>,
    learners: &EfficientLearners<'_>,
    opts: &EfficientOptions,
) -> Result<MarginalMediation> {
    let n = input.exposure.len();
    if n == 0 {
        return Err(empty("exposure"));
    }
    check_len("outcome", input.outcome.len(), n)?;
    check_finite("outcome", input.outcome)?;
    check_len("mediator", input.mediator.nrows(), n)?;
    epistat_core::check::non_empty("mediator", input.mediator.ncols())?;
    finite_design("mediator", input.mediator)?;
    check_len("covariates", input.covariates.nrows(), n)?;
    finite_design("covariates", input.covariates)?;
    if let Some(z) = input.confounder {
        check_len("confounder", z.len(), n)?;
        check_finite("confounder", z)?;
        if !is_binary(z) {
            return Err(Error::invalid("confounder", "needs values of 0 and 1"));
        }
    }
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    let w = case_weights("weight", input.weight, n)?;
    check_arms(&w, input.exposure)?;
    if !(opts.outcome_bound > 0.0 && opts.outcome_bound < 0.5) {
        return Err(domain("outcome_bound", opts.outcome_bound, "(0, 0.5)"));
    }
    if opts.max_iterations == 0 {
        return Err(domain("max_iterations", 0.0, "1, 2, ..."));
    }
    let (lo, hi) = input
        .outcome
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), &y| {
            (l.min(y), h.max(y))
        });
    if hi <= lo {
        return Err(Error::invalid("outcome", "needs at least two values"));
    }
    let range = hi - lo;
    let scaled: Vec<f64> = input.outcome.iter().map(|&y| (y - lo) / range).collect();
    let family = match opts.family {
        Family::Binomial | Family::Gaussian => opts.family,
        _ => {
            return Err(Error::invalid(
                "family",
                "the outcome model is binomial or Gaussian",
            ));
        }
    };
    let a: Vec<f64> = input.exposure.iter().map(|&t| flag(t)).collect();
    let a_col = Mat::from_fn(n, 1, |i, _| a[i]);
    let z_col = input.confounder.map(|z| Mat::from_fn(n, 1, |i, _| z[i]));
    let (m, wc) = (input.mediator, input.covariates);
    let pm = m.ncols();
    let designs = Designs {
        h: columns(n, &[m, wc]),
        b: match &z_col {
            Some(zc) => columns(n, &[m, zc.as_ref(), a_col.as_ref(), wc]),
            None => columns(n, &[m, a_col.as_ref(), wc]),
        },
        b_z: z_col.as_ref().map(|_| pm),
        b_a: pm + usize::from(z_col.is_some()),
        aw: columns(n, &[a_col.as_ref(), wc]),
        r: columns(n, &[a_col.as_ref(), m, wc]),
        u: match &z_col {
            Some(zc) => columns(n, &[zc.as_ref(), a_col.as_ref(), wc]),
            None => Mat::zeros(n, 0),
        },
    };
    let data = Data {
        input,
        learners,
        scaled: &scaled,
        family,
        a: &a,
        designs: &designs,
        bound: efficient_bounds(opts.propensity_rule)?,
    };
    let (fold_of, count) = match &opts.folds {
        Some(folds) => folds.assign(n, Some(input.exposure), input.cluster)?,
        None => (vec![0; n], 1),
    };
    let nuisance = if opts.folds.is_some() {
        let per_fold: Vec<Nuisance> = (0..count)
            .into_par_iter()
            .map(|v| {
                let train: Vec<usize> = (0..n).filter(|&i| fold_of[i] != v).collect();
                let valid: Vec<usize> = (0..n).filter(|&i| fold_of[i] == v).collect();
                fold(&data, &train, &valid, Some(v))
            })
            .collect::<Result<_>>()?;
        gather(&per_fold, &fold_of)
    } else {
        let all: Vec<usize> = (0..n).collect();
        fold(&data, &all, &all, None)?
    };

    let contrasts = [(1, 1), (1, 0), (0, 1), (0, 0)];
    let total = compensated(w.iter().copied());
    let used = w.iter().filter(|&&x| x > 0.0).count();
    let mut theta = [0.0; 4];
    let mut values = Vec::with_capacity(4 * n);
    for (k, &contrast) in contrasts.iter().enumerate() {
        let d = influence_terms(
            &nuisance,
            &scaled,
            input.confounder,
            &a,
            &w,
            &fold_of,
            count,
            contrast,
            matches!(opts.stabilisation, Stabilisation::Marginal),
        )?;
        let one_step = compensated((0..n).map(|i| w[i] * d[i])) / total;
        let column: Vec<f64> = (0..n).map(|i| w[i] * (d[i] - one_step) / total).collect();
        let estimate = match opts.estimator {
            EfficientEstimator::OneStep => one_step,
            EfficientEstimator::Tmle => {
                let se = compensated(column.iter().map(|x| x * x)).sqrt();
                #[expect(clippy::cast_precision_loss, reason = "a count of persons")]
                let criterion = se / math::ln(used as f64);
                targeted(
                    &nuisance,
                    &scaled,
                    input.confounder,
                    &a,
                    &w,
                    contrast,
                    criterion,
                    opts,
                )?
            }
        };
        theta[k] = lo + range * estimate;
        values.extend(column.iter().map(|x| x * range));
    }
    finish(
        NestedMeans {
            theta,
            cde: None,
            values,
        },
        n,
        used,
        input.cluster,
        opts.level,
        Vec::new(),
    )
}

/// The predictions of each fold's validation persons gathered into one per
/// person.
fn gather(per_fold: &[Nuisance], fold_of: &[usize]) -> Nuisance {
    let n = fold_of.len();
    let mut seen = vec![0; per_fold.len()];
    let rank: Vec<usize> = fold_of
        .iter()
        .map(|&v| {
            seen[v] += 1;
            seen[v] - 1
        })
        .collect();
    let mut out = Nuisance::default();
    // Visit the fields of the output and of every fold in the same order.
    let mut fields: Vec<Vec<&Vec<f64>>> = Vec::new();
    for f in per_fold {
        let mut list = Vec::new();
        let Nuisance {
            g,
            h,
            q1,
            r1,
            b,
            u_diff,
            v,
        } = f;
        list.extend(g.iter().chain(h).chain(q1).chain(r1));
        list.extend(b.iter().chain(u_diff).chain(v).flatten());
        fields.push(list);
    }
    let mut field = 0;
    out.each(|x| {
        *x = (0..n).map(|i| fields[fold_of[i]][field][rank[i]]).collect();
        field += 1;
    });
    out
}
