//! The conditional Poisson model: a Poisson regression with one intercept per
//! group (a family, a person) conditioned out, as `gnm(eliminate = )` and
//! `fixest::fepois` fit it.
//!
//! # Model
//!
//! Row $i$ of group $g$ has a count $y_i$, prior weight $w_i$, offset $o_i$
//! and mean $\mu_i = \exp(\alpha_g + x_i^\top \beta + o_i)$. Conditioning on
//! the group totals $Y_g = \sum_{i \in g} w_i y_i$ removes $\alpha_g$: the
//! counts of a group are then multinomial with probabilities
//!
//! $$
//! \pi_i = \frac{w_i e^{\eta_i}}{\sum_{j \in g} w_j e^{\eta_j}}, \qquad
//! \eta_i = x_i^\top \beta + o_i,
//! $$
//!
//! and the conditional log likelihood, up to a constant, is
//!
//! $$
//! \ell(\beta) = \sum_g \Big(\sum_{i \in g} w_i y_i \eta_i - Y_g \log \sum_{j \in g} w_j e^{\eta_j}\Big).
//! $$
//!
//! It is also the profile likelihood of the Poisson model with a free
//! intercept per group, whose intercepts solve
//! $e^{\alpha_g} = Y_g / \sum_{i \in g} w_i e^{\eta_i}$, so $\hat\beta$ and its
//! covariance are those of the unconditional fit with group dummies, without
//! the dummies. The estimand is $\beta$, the log rate ratios within a group.
//! The estimate is consistent under the mean model alone, whatever the
//! distribution of the counts within a group.
//!
//! # Algorithm
//!
//! Newton's method on $\ell$, from $\beta = 0$, with gradient and information
//!
//! $$
//! \begin{aligned}
//! U(\beta) &= \sum_g \sum_{i \in g} (w_i y_i - Y_g \pi_i) x_i, \cr
//! I(\beta) &= \sum_g Y_g \sum_{i \in g} \pi_i (x_i - \bar x_g)(x_i - \bar x_g)^\top,
//! \qquad \bar x_g = \sum_{i \in g} \pi_i x_i,
//! \end{aligned}
//! $$
//!
//! halved where a step lowers $\ell$, until the Newton decrement is below the
//! tolerance. Groups with $Y_g = 0$, or a single row of positive weight, add
//! nothing to either and are not used, as `fixest` removes them. A column
//! with no variation within the groups that are used is aliased: it is left
//! out, with a coefficient of `None`, when its pivot in the information at
//! $\beta = 0$ is below $10^{-10}$ of its uncentred second moment, that is
//! when its within-group spread is below about $10^{-5}$ of its size.
//!
//! The sums over groups are taken over blocks of consecutive groups in
//! parallel, a block closed once it holds 4096 rows or more, each block's
//! groups in order, and the block sums are added in block order, so the
//! results do not depend on the number of threads. The step halving reads
//! the log likelihood alone.
//!
//! # Covariances
//!
//! The model-based covariance is the inverse information,
//! $I(\hat\beta)^{-1}$, as `gnm`'s. The cluster-robust covariance takes the
//! groups as clusters, with group scores
//! $s_g = \sum_{i \in g} (w_i y_i - Y_g \pi_i) x_i$, and is
//!
//! $$
//! V = c \thinspace A^{-1} \Big(\sum_g s_g s_g^\top\Big) A^{-1}, \qquad
//! c = \frac{G}{G - 1} \cdot \frac{N - 1}{N - K - 1},
//! $$
//!
//! with $A = I(\hat\beta)$, $N$ and $G$ the rows and groups used and $K$ the
//! coefficients not aliased, the nested rule of `fixest` for a fixed effect
//! nested in the cluster.
//!
//! # References
//!
//! 1. Hausman J, Hall BH, Griliches Z. Econometric models for count data with
//!    an application to the patents-R&D relationship. Econometrica.
//!    1984;52(4):909-38.
//! 2. Wooldridge JM. Distribution-free estimation of some nonlinear panel data
//!    models. J Econom. 1999;90(1):77-97.
//! 3. Armstrong BG, Gasparrini A, Tobias A. Conditional Poisson models: a
//!    flexible alternative to conditional logistic case cross-over analysis.
//!    BMC Med Res Methodol. 2014;14:122.

use epistat_core::{
    CodeOrder, Coefficients, Covariance, EffectScale, Estimator, FitError, FitPolicy, Glance,
    InputError, Level, Missing, Table, Tidy, VarianceKind, WeightKind, Weights,
};
use epistat_inference::Clusters;
use epistat_kernels::math;
use std::ops::Range;

use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{MatRef, ROW_BLOCK};
use rayon::prelude::*;

use crate::bind::{self, Roles, Settle, settle};
use crate::columns::{column_slices, contiguous_copy};
use crate::maximise::{Derivatives, newton, sum_rounding};
use crate::{Error, GlmData};

/// The pivot, relative to a column's uncentred second moment, below which
/// it is aliased.
const ALIASED: f64 = 1e-10;

settle!(ConditionalPoissonFit);

/// The data of a conditional Poisson model: a GLM view and the stratum of
/// each row, whose intercepts are conditioned out.
#[derive(Clone, Copy, Debug)]
pub struct ConditionalPoissonData<'a> {
    glm: GlmData<'a>,
    strata: &'a Clusters,
}

impl<'a> ConditionalPoissonData<'a> {
    /// The design, counts, prior weights and offset of `glm`, within the
    /// strata `strata`, one code per row.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for strata of another length than the rows of `glm`.
    pub fn new(glm: GlmData<'a>, strata: &'a Clusters) -> Result<Self, Error> {
        crate::error::length("strata", glm.n_rows(), strata.len())?;
        Ok(Self { glm, strata })
    }

    /// The design, counts, prior weights and offset.
    #[must_use]
    pub const fn glm(&self) -> &GlmData<'a> {
        &self.glm
    }

    /// The stratum of each row.
    #[must_use]
    pub const fn strata(&self) -> &'a Clusters {
        self.strata
    }
}

epistat_core::spec! {
    /// A conditional Poisson model, as `gnm(eliminate = )` and
    /// `fixest::fepois`: the counts, weights, offset and the strata whose
    /// intercepts are conditioned out by name, the terms, and the controls
    /// of the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ConditionalPoisson {
        optional {
            /// The covariates, built into the design without a column of
            /// ones, which the groups condition out.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The Newton decrement below which the fit has converged.
            tolerance / get_tolerance: f64 = 1e-10, r _;
            /// The most Newton steps.
            max_iterations / get_max_iterations: usize = 100, r _;
            /// What the fit accepts of a result it flags: non-convergence is
            /// refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the strata role numbers its labels, which
            /// is the order the strata's sums are added in.
            strata_order / get_strata_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the counts.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the strata whose intercepts are conditioned
            /// out, required.
            strata / get_strata: String as into, r "eliminate";
            /// The column of the prior weights.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl Default for ConditionalPoisson {
    fn default() -> Self {
        Self::new()
    }
}

/// A fitted conditional Poisson model.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ConditionalPoissonFit {
    /// The coefficients, log rate ratios within a group; `None` for an
    /// aliased column.
    pub(crate) coefficients: Vec<Option<f64>>,
    /// The inverse information.
    pub(crate) covariance: Covariance,
    /// The covariance clustered by group, with `fixest`'s nested correction;
    /// every entry undefined with fewer than two groups or $N \le K + 1$.
    pub(crate) robust_covariance: Covariance,
    /// The conditional log likelihood at the estimate, without the constant
    /// of the multinomial coefficients.
    pub(crate) log_likelihood: f64,
    /// The groups.
    pub(crate) n_groups: usize,
    /// The groups used: a positive total and two rows or more.
    pub(crate) n_informative_groups: usize,
    /// The rows of the groups used.
    pub(crate) n_used: usize,
    /// The Newton steps.
    pub(crate) iterations: usize,
    /// Whether the Newton decrement fell below the tolerance.
    pub(crate) converged: bool,
    n_rows: usize,
    names: Vec<String>,
    /// How the fit was reached and what it accepts.
    pub(crate) diagnostics: epistat_core::Diagnostics,
    level: Level,
}

impl ConditionalPoissonFit {
    /// The coefficients, log rate ratios within a group; `None` for an
    /// aliased column.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The inverse information.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The covariance clustered by group, with `fixest`'s nested correction;
    /// every entry undefined with fewer than two groups or $N \le K + 1$.
    #[must_use]
    pub const fn robust_covariance(&self) -> &Covariance {
        &self.robust_covariance
    }

    /// The conditional log likelihood at the estimate, without the constant
    /// of the multinomial coefficients.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The groups.
    #[must_use]
    pub const fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// The groups used: a positive total and two rows or more.
    #[must_use]
    pub const fn n_informative_groups(&self) -> usize {
        self.n_informative_groups
    }

    /// The rows of the groups used.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// The Newton steps.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the Newton decrement fell below the tolerance.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
}

/// The rows of the used groups, grouped, with the kept columns.
struct Problem<'a> {
    x: MatRef<'a, f64>,
    x_columns: Vec<&'a [f64]>,
    y: &'a [f64],
    w: Vec<f64>,
    offset: Option<&'a [f64]>,
    groups: Vec<Vec<usize>>,
    /// Consecutive groups of about [`ROW_BLOCK`] rows, whose sums are
    /// formed in parallel and added in block order.
    blocks: Vec<Range<usize>>,
    columns: Vec<usize>,
}

/// The sums of a block of groups.
struct Sums {
    value: f64,
    size: f64,
    terms: usize,
    gradient: Vec<f64>,
    /// The upper triangle, row-major.
    information: Vec<f64>,
    scores: Vec<Vec<f64>>,
}

/// The totals of one group's softmax: $\sum_i w_i e^{\eta_i - t}$, with $t$ =
/// `top` the largest $\eta_i$, and $Y_g$.
struct Softmax {
    total_mu: f64,
    total_y: f64,
}

impl Problem<'_> {
    /// Fills `eta` and `pi`, unnormalised, for the rows of a group, adds the
    /// group's terms $w_i y_i \eta_i$ and
    /// $-Y_g (t + \log \sum_i w_i e^{\eta_i - t})$, with $t$ the largest
    /// $\eta_i$, to `value` and their absolute values to `size`, and returns
    /// the softmax.
    fn softmax(
        &self,
        beta: &[f64],
        rows: &[usize],
        eta: &mut Vec<f64>,
        pi: &mut Vec<f64>,
        value: &mut f64,
        size: &mut f64,
    ) -> Softmax {
        eta.clear();
        for &i in rows {
            let mut e = self.offset.map_or(0.0, |o| o[i]);
            for (b, &j) in beta.iter().zip(&self.columns) {
                e += self.x_columns[j][i] * b;
            }
            eta.push(e);
        }
        let top = eta.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        pi.clear();
        let mut total_mu = 0.0;
        let mut total_y = 0.0;
        for (r, &i) in rows.iter().enumerate() {
            let m = self.w[i] * math::exp(eta[r] - top);
            pi.push(m);
            total_mu += m;
            total_y += self.w[i] * self.y[i];
            *value += self.w[i] * self.y[i] * eta[r];
            *size += (self.w[i] * self.y[i] * eta[r]).abs();
        }
        *value -= total_y * (top + math::ln(total_mu));
        *size += (total_y * (top + math::ln(total_mu))).abs();
        Softmax { total_mu, total_y }
    }

    /// The conditional log likelihood at `beta`, block by block as
    /// [`Problem::evaluate`] forms it, so with its bits.
    fn value(&self, beta: &[f64]) -> Option<f64> {
        let sums: Vec<f64> = self
            .blocks
            .par_iter()
            .map(|block| {
                let (mut eta, mut pi) = (Vec::new(), Vec::new());
                let (mut value, mut size) = (0.0, 0.0);
                for rows in &self.groups[block.clone()] {
                    self.softmax(beta, rows, &mut eta, &mut pi, &mut value, &mut size);
                }
                value
            })
            .collect();
        let value = sums.into_iter().reduce(|a, b| a + b)?;
        value.is_finite().then_some(value)
    }

    /// The sums of the groups of one block.
    fn block(&self, beta: &[f64], groups: &[Vec<usize>], scores: bool) -> Sums {
        let k = self.columns.len();
        let mut sums = Sums {
            value: 0.0,
            size: 0.0,
            terms: 0,
            gradient: vec![0.0; k],
            information: vec![0.0; k * k],
            scores: Vec::new(),
        };
        let (mut eta, mut pi) = (Vec::new(), Vec::new());
        let mut centre = vec![0.0; k];
        let mut score = vec![0.0; k];
        for rows in groups {
            let group = self.softmax(
                beta,
                rows,
                &mut eta,
                &mut pi,
                &mut sums.value,
                &mut sums.size,
            );
            sums.terms += rows.len() + 1;
            for p in &mut pi {
                *p /= group.total_mu;
            }
            centre.fill(0.0);
            for (r, &i) in rows.iter().enumerate() {
                for (c, &j) in centre.iter_mut().zip(&self.columns) {
                    *c += pi[r] * self.x_columns[j][i];
                }
            }
            score.fill(0.0);
            for (r, &i) in rows.iter().enumerate() {
                let residual = self.w[i] * self.y[i] - group.total_y * pi[r];
                for a in 0..k {
                    let xa = self.x_columns[self.columns[a]][i];
                    let da = xa - centre[a];
                    score[a] += residual * xa;
                    for b in a..k {
                        let db = self.x_columns[self.columns[b]][i] - centre[b];
                        sums.information[a * k + b] += group.total_y * pi[r] * da * db;
                    }
                }
            }
            for (g, s) in sums.gradient.iter_mut().zip(&score) {
                *g += s;
            }
            if scores {
                sums.scores.push(score.clone());
            }
        }
        sums
    }

    /// The value, gradient, information and group scores at `beta` over the
    /// kept columns.
    fn evaluate(&self, beta: &[f64], scores: bool) -> Option<(Derivatives, Vec<Vec<f64>>)> {
        let k = self.columns.len();
        let blocks: Vec<Sums> = self
            .blocks
            .par_iter()
            .map(|block| self.block(beta, &self.groups[block.clone()], scores))
            .collect();
        let mut blocks = blocks.into_iter();
        let mut total = blocks.next()?;
        for block in blocks {
            total.value += block.value;
            total.size += block.size;
            total.terms += block.terms;
            for (a, b) in total.gradient.iter_mut().zip(&block.gradient) {
                *a += b;
            }
            for (a, b) in total.information.iter_mut().zip(&block.information) {
                *a += b;
            }
            total.scores.extend(block.scores);
        }
        let mut information = total.information;
        for a in 0..k {
            for b in 0..a {
                information[a * k + b] = information[b * k + a];
            }
        }
        total.value.is_finite().then_some((
            Derivatives {
                value: total.value,
                rounding: sum_rounding(total.terms, total.size),
                gradient: total.gradient,
                information,
            },
            total.scores,
        ))
    }
}

/// Consecutive runs of `groups`, each closed once it holds [`ROW_BLOCK`]
/// rows or more.
fn group_blocks(groups: &[Vec<usize>]) -> Vec<Range<usize>> {
    let mut blocks = Vec::new();
    let (mut start, mut rows) = (0, 0);
    for (g, members) in groups.iter().enumerate() {
        rows += members.len();
        if rows >= ROW_BLOCK {
            blocks.push(start..g + 1);
            (start, rows) = (g + 1, 0);
        }
    }
    if start < groups.len() {
        blocks.push(start..groups.len());
    }
    blocks
}

impl ConditionalPoisson {
    /// Fits the model to `data`: the counts, prior weights and offset read
    /// from the columns the specification names, the groups from the group
    /// column, and the design built from the terms without a column of ones.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it; [`FitError::Failed`] with
    /// [`Error::Input`] for an outcome or group role that is not set, a
    /// column that is missing, of the wrong kind or null; [`Error::Design`]
    /// when the design cannot be built, such as for a constant column; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> Result<ConditionalPoissonFit, FitError<ConditionalPoissonFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<ConditionalPoissonFit, FitError<ConditionalPoissonFit, Error>> {
        let strata = self
            .strata
            .as_deref()
            .ok_or(Error::from(InputError::RoleNotSet { role: "strata" }))?;
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            offset: self.offset.as_deref(),
            exposure: None,
            cluster: Some(strata),
            cluster_order: self.strata_order,
            terms: &self.terms,
            intercept: Intercept::Absorbed,
        };
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let mut bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        // Resample counts multiply prior weights and give the same
        // likelihood, so they enter as prior weights.
        if counts.is_some() && self.weights.is_none() {
            bound.weight_kind = WeightKind::Prior;
        }
        let strata = bound
            .clusters
            .take()
            .ok_or(Error::from(InputError::RoleNotSet { role: "strata" }))?;
        let names = bound.names();
        let view = bind::view(&bound, &names, None)?;
        let view = ConditionalPoissonData::new(view, &strata)?;
        bind::finish(self.fit_data(&view), |mut fit| {
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model to the counts of `data` on its design, with its prior
    /// weights and offset, within its strata: the engine of
    /// [`fit`](Self::fit). The specification's roles and terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it. [`FitError::Failed`] with
    /// [`Error::Input`] for a control out of range,
    /// [`Error::Unsupported`] for weights that are not prior weights,
    /// [`Error::Response`] for a negative count, [`Error::Undefined`] when
    /// no stratum has a positive total and two rows, and [`Error::Singular`]
    /// when the information cannot be factored.
    pub fn fit_data(
        &self,
        data: &ConditionalPoissonData<'_>,
    ) -> Result<ConditionalPoissonFit, FitError<ConditionalPoissonFit, Error>> {
        let mut fit = self.fit_unchecked(&data.glm, data.strata)?;
        fit.level = self.level;
        fit.settle(self.policy)
    }

    /// The fit of [`fit_data`](Self::fit_data) before the policy is applied.
    fn fit_unchecked(
        &self,
        data: &GlmData<'_>,
        groups: &Clusters,
    ) -> Result<ConditionalPoissonFit, Error> {
        crate::error::tolerance("tolerance", self.tolerance)?;
        crate::error::iterations("max_iterations", self.max_iterations)?;
        data.prior_weights_only("frequency or sampling weights for a conditional Poisson fit")?;
        let (x, y) = (data.x(), data.y());
        let (n, p) = (x.nrows(), x.ncols());
        crate::error::length("groups", n, groups.len())?;
        if let Some((row, &value)) = y.iter().enumerate().find(|&(_, &v)| v < 0.0) {
            return Err(Error::Response { row, value });
        }
        let w: Vec<f64> = data.weights().map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
        let mut members = vec![Vec::new(); groups.count()];
        for (i, &g) in groups.of().iter().enumerate() {
            if w[i] > 0.0 {
                members[g as usize].push(i);
            }
        }
        let used: Vec<Vec<usize>> = members
            .into_iter()
            .filter(|rows| rows.len() >= 2 && rows.iter().any(|&i| y[i] > 0.0))
            .collect();
        if used.is_empty() {
            return Err(Error::Undefined(
                "a conditional Poisson fit without a group of two rows and a positive total",
            ));
        }
        let copy = contiguous_copy(x);
        let mut problem = Problem {
            x,
            x_columns: column_slices(x, &copy),
            y,
            w,
            offset: data.offset(),
            blocks: group_blocks(&used),
            groups: used,
            columns: (0..p).collect(),
        };
        problem.columns = kept_columns(&problem)?;
        let k = problem.columns.len();
        let max = newton(
            |b| problem.value(b),
            |b| problem.evaluate(b, false).map(|(d, _)| d),
            vec![0.0; k],
            self.tolerance,
            self.max_iterations,
        )?;
        let (_, scores) = problem
            .evaluate(&max.parameters, true)
            .ok_or(Error::Undefined("the scores at the estimate"))?;
        let inverse = max.covariance.ok_or(Error::Singular)?;
        let n_used: usize = problem.groups.iter().map(Vec::len).sum();
        let g = problem.groups.len();
        let full = |values: &dyn Fn(usize, usize) -> f64| -> Result<Covariance, Error> {
            let mut out = vec![None; p * p];
            for (a, &i) in problem.columns.iter().enumerate() {
                for (b, &j) in problem.columns.iter().enumerate() {
                    out[i * p + j] = Some(values(a, b));
                }
            }
            crate::fit::covariance(p, out)
        };
        let covariance = full(&|a, b| inverse[a * k + b])?;
        let robust_covariance = if g >= 2 && n_used > k + 1 {
            let mut meat = vec![0.0; k * k];
            for s in &scores {
                for a in 0..k {
                    for b in 0..k {
                        meat[a * k + b] += s[a] * s[b];
                    }
                }
            }
            let (gf, nf, kf) = (g as f64, n_used as f64, k as f64);
            let c = gf / (gf - 1.0) * (nf - 1.0) / (nf - kf - 1.0);
            full(&|a, b| {
                let mut total = 0.0;
                for l in 0..k {
                    for m in 0..k {
                        total += inverse[a * k + l] * meat[l * k + m] * inverse[m * k + b];
                    }
                }
                c * total
            })?
        } else {
            Covariance::new(p, vec![None; p * p])?
        };
        let mut coefficients = vec![None; p];
        for (&j, &b) in problem.columns.iter().zip(&max.parameters) {
            coefficients[j] = Some(b);
        }
        Ok(ConditionalPoissonFit {
            coefficients,
            covariance,
            robust_covariance,
            log_likelihood: max.value,
            n_groups: groups.count(),
            n_informative_groups: g,
            n_used,
            iterations: max.iterations,
            converged: max.converged,
            n_rows: n,
            names: crate::tidy::names_of(data.names(), p),
            diagnostics: crate::fitted::iterative(max.converged, max.iterations),
            level: Level::P95,
        })
    }
}

/// The columns with variation within the used groups, by a Cholesky of the
/// information at $\beta = 0$ that leaves out a column whose pivot is below
/// [`ALIASED`] of its uncentred second moment.
fn kept_columns(problem: &Problem<'_>) -> Result<Vec<usize>, Error> {
    let p = problem.x.ncols();
    let (start, _) = problem
        .evaluate(&vec![0.0; p], false)
        .ok_or(Error::Undefined("the information at zero"))?;
    let a = &start.information;
    let mut moment = vec![0.0; p];
    for rows in &problem.groups {
        let total_w: f64 = rows.iter().map(|&i| problem.w[i]).sum();
        let total_y: f64 = rows.iter().map(|&i| problem.w[i] * problem.y[i]).sum();
        for &i in rows {
            for (j, m) in moment.iter_mut().enumerate() {
                let v = problem.x[(i, j)];
                *m += total_y * problem.w[i] / total_w * v * v;
            }
        }
    }
    let mut kept: Vec<usize> = Vec::new();
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for i in 0..p {
        let mut row = Vec::with_capacity(kept.len() + 1);
        for (m, &j) in kept.iter().enumerate() {
            let mut s = a[i * p + j];
            for (n, value) in row.iter().enumerate() {
                s -= value * rows[m][n];
            }
            row.push(s / rows[m][m]);
        }
        let mut pivot = a[i * p + i];
        for value in &row {
            pivot -= value * value;
        }
        if pivot > ALIASED * moment[i] && moment[i] > 0.0 {
            row.push(pivot.sqrt());
            rows.push(row);
            kept.push(i);
        }
    }
    Ok(kept)
}

/// Log rate ratios within groups, with the model-based or the clustered
/// covariance; the model-based by default, as `gnm`'s summary.
impl Tidy for ConditionalPoissonFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let covariance = match variance {
            VarianceKind::ModelBased => self.covariance.clone(),
            _ => self.robust_covariance.clone(),
        };
        epistat_stats::coefficients(
            self.names.clone(),
            &self.coefficients,
            covariance,
            level,
            variance,
            EffectScale::LogRateRatio,
            None,
        )
        .map_err(Error::Table)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Estimator for ConditionalPoisson {
    type Fit = ConditionalPoissonFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> Result<ConditionalPoissonFit, FitError<ConditionalPoissonFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<ConditionalPoissonFit, FitError<ConditionalPoissonFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl epistat_core::Fitted for ConditionalPoissonFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
            .with_log_likelihood(Some(self.log_likelihood), None)
            .with_iterations(Some(self.iterations))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for ConditionalPoissonFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "ConditionalPoissonFit", f)
    }
}
