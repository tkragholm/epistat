//! Elastic-net regression for the Gaussian and binomial families, by cyclic
//! coordinate descent as in glmnet.
//!
//! [`ElasticNet::fit`] takes a [`GlmData`]: a design matrix, a response, and
//! optional prior weights, offset and starting coefficients. The per-column
//! penalty factors are a setting of the model, [`ElasticNet::penalty_factor`].
//! It returns an [`ElasticNetFit`] with the coefficients, whether the iteration
//! converged, and the number of IRLS steps and coordinate passes it took.
//!
//! # Objective
//!
//! Let $\bar w$ be the prior weights scaled to mean 1, so that $\sum_i \bar w_i = n$,
//! $x_j$ the columns of the design, $o$ the offset and $\eta = X\beta + o$. The
//! estimate is the minimiser of
//!
//! $$
//! \frac{1}{n} \sum_i \bar w_i \ell(y_i, \eta_i) + \lambda \sum_j f_j \Big(\alpha \lvert \beta_j \rvert + \frac{1 - \alpha}{2} \beta_j^2\Big)
//! $$
//!
//! with the loss $\ell = (y - \eta)^2 / 2$ for the Gaussian family and the log-loss
//! $\log(1 + e^\eta) - y \eta$ for the binomial \[1, 2\]. $\lambda$ is per observation, $\alpha$ is the
//! [`mixing`](ElasticNet::mixing) (0 is ridge, 1 is lasso) and $f_j$ is the penalty factor of
//! column $j$, 1 by default. The fit reports no covariance or standard
//! errors of the penalised coefficients. The design is used as given and is not
//! standardised, which is glmnet's `standardize = FALSE`. There is no implicit
//! intercept: a constant column in the design is the intercept, and a column
//! with penalty factor 0 is not penalised. A column with no weighted variation
//! is skipped.
//!
//! # Algorithm
//!
//! For the Gaussian family the loss is quadratic, and the working response is
//! $z = y - o$. For the binomial family each IRLS step takes the quadratic
//! approximation of the log-loss at the current $\eta$, with $p = 1/(1 + e^{-\eta})$
//! clipped to $\lbrack c, 1 - c \rbrack$, $c$ the
//! [`probability_clip`](ElasticNet::probability_clip),
//!
//! $$
//! V = \max\big(p (1 - p), c\big), \qquad z - (\eta - o) = (y - p) / V, \qquad W = \bar w V
//! $$
//!
//! and solves the penalised weighted least-squares problem
//! $\frac{1}{2n} \sum_i W_i (z_i - x_i^\top \beta)^2 + \text{penalty}$ by cyclic
//! coordinate descent. With $v_j = \frac{1}{n} \sum_i W_i x_{ij}^2$, the residual
//! $r = z - X\beta$ and the soft-threshold
//! $S(a, t) = \operatorname{sign}(a) \max(\lvert a \rvert - t, 0)$, coordinate $j$ is updated to
//!
//! $$
//! \beta_j \leftarrow \frac{S\big(v_j \beta_j + \frac{1}{n} \sum_i W_i x_{ij} r_i, \thickspace \lambda \alpha f_j\big)}{v_j + \lambda (1 - \alpha) f_j}
//! $$
//!
//! and the residual is updated in place, so a pass costs $O(n p)$. This is the
//! form used for designs with more than 32 columns. With
//! 32 or fewer, the fit works from the weighted Gram matrix, see below. The binomial
//! step is halved towards the previous coefficients, up to 30 times, until the
//! penalised objective does not rise, which glmnet does not do and which
//! makes the step safe far from the solution. If no halving helps, the fit
//! returns the coefficients of the previous step, not converged. Passes, steps
//! and halvings run in a fixed order on one thread, so a fit does not depend on
//! the number of threads.
//!
//! # Covariance updates
//!
//! With at most 32 columns, glmnet's covariance
//! updating is used. One pass over the rows at the current coefficients
//! computes $\eta$, the probability, the log-loss, the working weights and
//! response, and from them the weighted moments $\sum_i W_i x_{ij}$,
//! $\sum_i W_i x_{ij} x_{ik}$ and $\sum_i W_i x_{ij} r_i$. Coordinate descent then
//! runs on those $p \times p$ moments alone. The
//! gradient $g_j = \frac{1}{n} \sum_i W_i x_{ij} r_i$ is kept up to date by
//! subtracting $C_{kj} \Delta\beta_j$ from every $g_k$ after each change, with $C$ the
//! weighted covariance of the columns, so a pass of coordinate descent costs $O(p^2)$
//! whatever $n$ is. The
//! same row pass at the next coefficients, which the objective check of the
//! step needs anyway, produces the moments of the next IRLS step, so an IRLS
//! step costs one pass over the rows, $O(n p^2)$ for the moments and $O(n)$
//! exponentials and logarithms, plus $O(p^2)$ per coordinate pass. The rows are
//! read once per step, in order, and nothing of size `n` is allocated besides
//! the outputs.
//!
//! The columns are shifted by their prior-weighted mean once, before any pass,
//! and the moments are taken about the shift, so that centring at the
//! working-weighted means, $C_{jk} = M_{jk} - S_j S_k / T$, does not subtract two
//! nearly equal large numbers when a column has a large mean and a small spread.
//! A column whose variance is no more than $16 \varepsilon$ times its second moment about
//! the shift has no variation that the arithmetic can resolve and is skipped.
//!
//! glmnet also keeps an active set of the coordinates that are not zero and
//! screens the others with strong rules, which saves passes over the rows when
//! $p$ is large. With the moments in hand a pass costs $O(p^2)$ with $p$ at most
//! 32, which is below the cost of one row, so neither is
//! used here. With more columns the moments would cost more than the passes they
//! replace, and the residual form above is used.
//!
//! # Convergence
//!
//! A pass stops the coordinate descent when
//!
//! $$
//! \max_j v_j (\Delta\beta_j)^2 \le \text{tolerance}
//! $$
//!
//! which is glmnet's `thresh`, with a column's change weighted by its
//! variance, so that the rule does not depend on the scale of a column. The
//! default is glmnet's `1e-7`. A binomial fit stops when the same quantity,
//! measured over a whole IRLS step, is at most `tolerance` and the last
//! coordinate descent converged. `converged` is `false` when the pass limit or
//! the IRLS limit is reached first, and [`ElasticNetFit::passes`] and
//! [`ElasticNetFit::iterations`] report what was used. Nothing is capped
//! silently.
//!
//! With an unpenalised constant column in the design, the other columns are
//! centred at their working-weighted means for each solve and the constant
//! column's coefficient is recovered afterwards, as glmnet does with its
//! implicit intercept. The objective is unchanged, and a column with a large
//! mean and a small spread does not compete with the intercept. $v_j$ is then the
//! weighted variance of the column. Without such a column nothing is centred
//! and $v_j$ is the weighted second moment. Near the solution the coefficient
//! error is at most about $\sqrt{\text{tolerance} / v_j} / (1 - \rho)$ for column $j$,
//! where $\rho \lt 1$ is the contraction of a pass and grows with the correlation of
//! the columns.
//!
//! # Agreement with glmnet
//!
//! For the binomial family the objective is glmnet's. For the Gaussian family
//! glmnet standardises the response to unit weighted standard deviation $s$,
//! about its weighted mean with weights summing to 1, and solves for the same
//! $\lambda$ on that scale. In the original units this leaves the lasso term alone
//! and divides the ridge term by $s$:
//!
//! $$
//! \frac{1}{n} \sum_i \bar w_i (y_i - \eta_i)^2 / 2 + \lambda \sum_j f_j \Big(\alpha \lvert \beta_j \rvert + \frac{1 - \alpha}{2 s} \beta_j^2\Big)
//! $$
//!
//! [`ResponseScaling::Glmnet`], the default, does this, and the fit then
//! agrees with `glmnet(family = "gaussian", standardize = FALSE)` to the
//! tolerance of the stopping rule. [`ResponseScaling::None`] uses the
//! objective above without $s$, so that $\lambda$ means the same in both families
//! and does not change with the units of $y$. With ridge only, the two differ
//! by a factor $s$ in $\lambda$.
//!
//! glmnet also rescales `penalty.factor` so that the factors sum to the
//! number of columns of its design, which has no intercept column: a factor
//! of 0 counts as a column and stays 0. [`PenaltyFactors::Glmnet`], the
//! default, does the same here. The unpenalised constant column, if there is
//! one, plays the part of glmnet's intercept and is left out of the count and
//! the sum, so with $m$ other columns each factor becomes
//! $f_j m / \sum_k f_k$. Factors that already sum to $m$ are unchanged, and so
//! are factors that are all 0. [`PenaltyFactors::AsGiven`] uses the factors
//! as they are, so that $\lambda$ multiplies them directly.
//!
//! | glmnet | here |
//! |---|---|
//! | `standardize = FALSE` | always, the design is used as given |
//! | the Gaussian response scaled by its standard deviation | [`ResponseScaling::Glmnet`], the default; [`ResponseScaling::None`] leaves it |
//! | `penalty.factor` rescaled to sum to `nvars` | [`PenaltyFactors::Glmnet`], the default; [`PenaltyFactors::AsGiven`] uses them as given |
//! | `intercept = TRUE` | a constant column with penalty factor 0 |
//!
//! # Warm starts
//!
//! `start` gives the coefficients to begin from, for a path of decreasing $\lambda$
//! where each fit starts from the last. The default is 0.
//!
//! # References
//!
//! 1. Friedman J, Hastie T, Tibshirani R. Regularization paths for generalized
//!    linear models via coordinate descent. J Stat Softw. 2010;33(1):1-22.
//!    doi:10.18637/jss.v033.i01
//! 2. Zou H, Hastie T. Regularization and variable selection via the elastic
//!    net. J R Stat Soc Ser B. 2005;67(2):301-20.
//!    doi:10.1111/j.1467-9868.2005.00503.x

use epistat_core::Missing;
use epistat_core::{CodeOrder, Estimator, FitError, FitPolicy, InputError, Level, Table, Weights};
use epistat_linalg::MatRef;
use epistat_linalg::design::{Intercept, Terms};
use epistat_stats::sum::lanes;

use crate::{Error, Family, GlmData};

use crate::bind::{self, Roles, Settle, settle};
use crate::columns::{column_slices, contiguous_copy};

/// The largest number of columns for which the fit works from the weighted
/// moments of the design. A pass over the rows then costs about $p^2/2$
/// multiply-adds per row for the moments, against $2 p$ per coordinate pass for
/// the residual form, which needs about ten passes: the two break even near 32.
const COVARIANCE_MAX_COLUMNS: usize = 32;
/// Passes of coordinate descent allowed per IRLS step, by default.
const DEFAULT_MAX_PASSES: usize = 10_000;
/// Step halvings allowed when an IRLS step raises the penalised objective.
const MAX_HALVINGS: usize = 30;

/// How the Gaussian fit treats the spread of the response, see the module
/// documentation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ResponseScaling {
    /// The objective as written, whatever the units of the response.
    None,
    /// glmnet's: the ridge term divided by the weighted standard deviation of
    /// the response. A response that does not vary is refused with
    /// [`Error::ConstantResponse`], as glmnet refuses it.
    #[default]
    Glmnet,
}

/// How the penalty factors are applied, see the module documentation.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum PenaltyFactors {
    /// glmnet's: rescaled to sum to the number of columns other than an
    /// unpenalised constant column.
    #[default]
    Glmnet,
    /// As given in [`ElasticNet::penalty_factor`].
    AsGiven,
}

epistat_core::spec! {
    /// An elastic-net model and its fitting controls: the family, the
    /// penalty and its mixing, the outcome, weights and offset by name, and
    /// the terms.
    ///
    /// One default differs from `glmnet`: the design is not standardised
    /// (`standardize = FALSE`). The Gaussian response is scaled and the
    /// penalty factors are rescaled as glmnet does them, unless
    /// [`scaling`](Self::scaling) and [`penalty_scaling`](Self::penalty_scaling)
    /// say otherwise. `lambda` is per observation, glmnet's scale: the loss
    /// is a weighted mean over the rows, so the same `lambda` penalises the
    /// same amount whatever the number of rows. Fitted from a table with an
    /// intercept and no penalty factors, the intercept is not penalised, as
    /// glmnet's.
    ///
    /// ```
    /// use epistat_core::{Table, Tidy};
    /// use epistat_glm::{ElasticNet, Family};
    /// use epistat_linalg::design::Terms;
    ///
    /// let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    /// let y = [0.0, 1.0, 0.0, 1.0, 1.0, 1.0];
    /// let data = Table::builder().col("x", &x).col("y", &y).build()?;
    /// let fit = ElasticNet::new(Family::Binomial, 0.05, 0.5)
    ///     .outcome("y")
    ///     .terms(Terms::new().numeric("x"))
    ///     .fit(&data)?;
    /// assert_eq!(fit.coefficients.len(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct ElasticNet {
        required {
            /// [`Family::Gaussian`] or [`Family::Binomial`].
            family / get_family: Family, r "family";
            /// The penalty per observation, $\lambda$.
            lambda / get_lambda: f64, r "lambda";
            /// The mixing in $[0, 1]$, 0 for ridge and 1 for lasso.
            mixing / get_mixing: f64, r "alpha";
        }
        optional {
            /// The covariates, built into the design.
            terms / get_terms: Terms as into = Terms::new(), r "x";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "intercept";
            /// The bound on the largest variance-weighted squared coefficient
            /// change.
            tolerance / get_tolerance: f64 = 1e-7, r "thresh";
            /// Passes of coordinate descent allowed in one IRLS step, or in
            /// the one solve of the Gaussian family. glmnet's `maxit` bounds
            /// the passes over all values of lambda and all IRLS steps
            /// together; this bound is per step.
            max_passes_per_step / get_max_passes_per_step: usize = DEFAULT_MAX_PASSES, r _;
            /// IRLS steps allowed for the binomial family, glmnet's
            /// `glmnet.control(mxitnr = )`, whose default is 25.
            max_iterations / get_max_iterations: usize = 100, r "mxitnr";
            /// The binomial probabilities are kept within $[c, 1 - c]$, and
            /// the working weight is at least $c$.
            probability_clip / get_probability_clip: f64 = 1e-8, r _;
            /// The treatment of the response's spread, for the Gaussian
            /// family.
            scaling / get_scaling: ResponseScaling = ResponseScaling::Glmnet, r _;
            /// Whether the penalty factors are rescaled as glmnet rescales
            /// them.
            penalty_scaling / get_penalty_scaling: PenaltyFactors = PenaltyFactors::Glmnet, r _;
            /// What the fit accepts of a result it flags: non-convergence is
            /// refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The factor that multiplies the penalty of each column of the
            /// design: 1 for every column when not set, 0 for an
            /// unpenalised column such as the intercept.
            penalty_factor / get_penalty_factor: Vec<f64> as into, r "penalty.factor";
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "y";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl ElasticNet {
    /// The lasso, mixing 1, of `family` with the penalty `lambda` per
    /// observation.
    #[must_use]
    pub fn lasso(family: Family, lambda: f64) -> Self {
        Self::new(family, lambda, 1.0)
    }

    /// Ridge regression, mixing 0, of `family` with the penalty `lambda` per
    /// observation.
    #[must_use]
    pub fn ridge(family: Family, lambda: f64) -> Self {
        Self::new(family, lambda, 0.0)
    }

    /// Fits the model to `data`, the outcome, weights and offset read from
    /// the columns the specification names and the design built from its
    /// terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it; [`FitError::Failed`] with the errors of
    /// reading the roles and building the design, as in
    /// [`Glm::fit`](crate::Glm::fit), and of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<ElasticNetFit, FitError<ElasticNetFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<ElasticNetFit, FitError<ElasticNetFit, Error>> {
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            offset: self.offset.as_deref(),
            exposure: None,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            terms: &self.terms,
            intercept: self.intercept,
        };
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let view = bind::view(&bound, &names, None)?;
        let fit = if self.penalty_factor.is_none() && self.intercept == Intercept::Included {
            let mut factors = vec![1.0; names.len()];
            factors[0] = 0.0;
            self.clone().penalty_factor(factors).fit_data(&view)
        } else {
            self.fit_data(&view)
        };
        bind::finish(fit, |mut fit| {
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }
}

impl Estimator for ElasticNet {
    type Fit = ElasticNetFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<ElasticNetFit, FitError<ElasticNetFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<ElasticNetFit, FitError<ElasticNetFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

settle!(ElasticNetFit);

/// A fitted elastic net.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct ElasticNetFit {
    coefficients: Vec<f64>,
    linear_predictor: Vec<f64>,
    fitted: Vec<f64>,
    objective: f64,
    iterations: usize,
    passes: usize,
    converged: bool,
    pub(crate) names: Vec<String>,
    pub(crate) diagnostics: epistat_core::Diagnostics,
    pub(crate) level: Level,
}

impl ElasticNetFit {
    /// The coefficients, one per column of the design.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The linear predictor, offset included.
    #[must_use]
    pub fn linear_predictor(&self) -> &[f64] {
        &self.linear_predictor
    }

    /// The fitted means: the linear predictor for the Gaussian family, the
    /// clipped probabilities for the binomial.
    #[must_use]
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// The penalised objective at the coefficients, as in the module
    /// documentation.
    #[must_use]
    pub const fn objective(&self) -> f64 {
        self.objective
    }

    /// The IRLS steps taken, 1 for the Gaussian family.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// The passes of coordinate descent over all steps.
    #[must_use]
    pub const fn passes(&self) -> usize {
        self.passes
    }

    /// Whether the stopping rule was met within the limits.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }
    /// The linear predictor and the fitted means, taken out of the fit
    /// without a copy.
    #[must_use]
    pub fn into_predictions(self) -> (Vec<f64>, Vec<f64>) {
        (self.linear_predictor, self.fitted)
    }
}

/// Soft-thresholding, $S(a, t)$.
fn soft_threshold(value: f64, threshold: f64) -> f64 {
    if value > threshold {
        value - threshold
    } else if value < -threshold {
        value + threshold
    } else {
        0.0
    }
}

/// The penalty factor of each of the `p` columns: 1 without factors, the
/// factors as given under [`PenaltyFactors::AsGiven`], and otherwise
/// $f_j m / \sum_k f_k$ over the $m$ columns other than `intercept`, unless
/// that sum is 0.
fn penalty_factors(
    given: Option<&[f64]>,
    p: usize,
    intercept: Option<usize>,
    scaling: PenaltyFactors,
) -> Vec<f64> {
    let Some(given) = given else {
        return vec![1.0; p];
    };
    if scaling == PenaltyFactors::AsGiven {
        return given.to_vec();
    }
    let others: Vec<f64> = (0..p)
        .filter(|&j| Some(j) != intercept)
        .map(|j| given[j])
        .collect();
    let total = lanes::sum(&others);
    if total <= 0.0 {
        return given.to_vec();
    }
    let m = others.len() as f64;
    given.iter().map(|f| f * m / total).collect()
}

/// The probability at `eta`, kept within $\lbrack c, 1 - c \rbrack$, $c$ = `clip`.
fn sigmoid_clipped(eta: f64, clip: f64) -> f64 {
    crate::expit(eta).clamp(clip, 1.0 - clip)
}

/// The penalty $\sum_j (l_{1j} \lvert \beta_j \rvert + l_{2j} \beta_j^2 / 2)$.
fn penalty(l1: &[f64], l2: &[f64], beta: &[f64]) -> f64 {
    lanes::sum_indexed(beta.len(), |j| {
        l1[j] * beta[j].abs() + 0.5 * l2[j] * beta[j] * beta[j]
    })
}

/// What stays fixed across the passes: the design by columns, the scaled
/// prior weights and the per-column penalties.
struct Problem<'a> {
    columns: Vec<f64>,
    x: MatRef<'a, f64>,
    n: usize,
    p: usize,
    n_inv: f64,
    prior: Vec<f64>,
    offset: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
    /// The first unpenalised constant column and its value.
    intercept: Option<(usize, f64)>,
}

impl Problem<'_> {
    /// $\eta = X\beta + o$ and the probabilities clipped at `clip`.
    fn predict(&self, beta: &[f64], clip: f64, eta: &mut [f64], probability: &mut [f64]) {
        for i in 0..self.n {
            let linear = lanes::sum_indexed(self.p, |j| self.x[(i, j)] * beta[j]);
            eta[i] = linear + self.offset[i];
            probability[i] = sigmoid_clipped(eta[i], clip);
        }
    }

    /// The penalty $\sum_j (l_{1j} \lvert \beta_j \rvert + l_{2j} \beta_j^2 / 2)$.
    fn penalty(&self, beta: &[f64]) -> f64 {
        penalty(&self.l1, &self.l2, beta)
    }

    /// The prior-weighted mean log-loss plus the penalty.
    fn binomial_objective(&self, eta: &[f64], y: &[f64], beta: &[f64]) -> f64 {
        let loss = lanes::sum_map3(&self.prior, eta, y, |prior, eta, y| {
            prior * (eta.max(0.0) + (-eta.abs()).exp().ln_1p() - y * eta)
        }) * self.n_inv;
        loss + self.penalty(beta)
    }

    /// Cyclic coordinate descent on weights `w` and residual $r = z - X\beta$,
    /// updating `beta` and `r`. Returns whether it converged and the passes.
    fn descend(
        &self,
        columns: &[f64],
        w: &[f64],
        variances: &[f64],
        r: &mut [f64],
        beta: &mut [f64],
        tolerance: f64,
        max_passes: usize,
    ) -> (bool, usize) {
        for pass in 1..=max_passes {
            let mut max_change = 0.0_f64;
            for j in 0..self.p {
                let variance = variances[j];
                if variance <= 0.0 {
                    continue;
                }
                let column = &columns[j * self.n..(j + 1) * self.n];
                let previous = beta[j];
                let gradient = lanes::sum_map3(column, w, r, |x, w, r| w * x * r) * self.n_inv;
                let target = variance * previous + gradient;
                let updated = soft_threshold(target, self.l1[j]) / (variance + self.l2[j]);
                let change = updated - previous;
                if change != 0.0 {
                    for (r, x) in r.iter_mut().zip(column) {
                        *r -= change * x;
                    }
                    beta[j] = updated;
                }
                max_change = max_change.max(variance * change * change);
            }
            if max_change <= tolerance {
                return (true, pass);
            }
        }
        (false, max_passes)
    }

    /// $v_j = \frac{1}{n} \sum_i W_i x_{ij}^2$ over `columns`.
    fn variances(&self, columns: &[f64], w: &[f64]) -> Vec<f64> {
        (0..self.p)
            .map(|j| {
                lanes::sum_map2(&columns[j * self.n..(j + 1) * self.n], w, |x, w| w * x * x)
                    * self.n_inv
            })
            .collect()
    }

    /// One penalised weighted least-squares solve at weights `w` and residual
    /// $r = z - X\beta$, updating `beta` and `r`. With an unpenalised constant
    /// column the other columns are centred at their `w`-weighted means, which
    /// leaves the objective unchanged, and the constant column's coefficient is
    /// recovered afterwards. Returns whether it converged, the passes, and the
    /// largest $v_j (\Delta\beta_j)^2$.
    fn solve(
        &self,
        w: &[f64],
        r: &mut [f64],
        beta: &mut [f64],
        tolerance: f64,
        max_passes: usize,
    ) -> (bool, usize, f64) {
        let Some((k, constant)) = self.intercept else {
            let variances = self.variances(&self.columns, w);
            let before = beta.to_vec();
            let (converged, passes) =
                self.descend(&self.columns, w, &variances, r, beta, tolerance, max_passes);
            let change = (0..self.p)
                .map(|j| {
                    let d = beta[j] - before[j];
                    variances[j] * d * d
                })
                .fold(0.0_f64, f64::max);
            return (converged, passes, change);
        };
        let n = self.n;
        let total = lanes::sum(w);
        let mut centred = self.columns.clone();
        let means: Vec<f64> = (0..self.p)
            .map(|j| {
                if j == k {
                    return 0.0;
                }
                let m = lanes::sum_map2(&centred[j * n..(j + 1) * n], w, |x, w| w * x) / total;
                for x in &mut centred[j * n..(j + 1) * n] {
                    *x -= m;
                }
                m
            })
            .collect();
        let shift = |beta: &[f64]| -> f64 { lanes::dot(&means, beta) / constant };
        let variances = self.variances(&centred, w);
        let mut moved = beta.to_vec();
        moved[k] += shift(beta);
        let before = moved.clone();
        let (converged, passes) = self.descend(
            &centred, w, &variances, r, &mut moved, tolerance, max_passes,
        );
        let change = (0..self.p)
            .map(|j| {
                let d = moved[j] - before[j];
                variances[j] * d * d
            })
            .fold(0.0_f64, f64::max);
        moved[k] -= shift(&moved);
        beta.copy_from_slice(&moved);
        (converged, passes, change)
    }
}

/// The weighted moments of the design at one set of IRLS weights, all divided by
/// $n$ and taken about the column shift: `total` $= \sum_i W_i$, `residual`
/// $= \sum_i W_i r_i$, `first[j]` $= \sum_i W_i x_{ij}$, `cross[j]`
/// $= \sum_i W_i x_{ij} r_i$ and `second[j][k]` $= \sum_i W_i x_{ij} x_{ik}$ for
/// $j \le k$.
struct Moments {
    total: f64,
    residual: f64,
    first: Vec<f64>,
    cross: Vec<f64>,
    second: Vec<f64>,
}

/// The loss at a set of coefficients, and the moments there when asked for.
struct Evaluation {
    loss: f64,
    moments: Option<Moments>,
}

/// The fit from the weighted moments of the design, for few columns.
struct Covariance<'a> {
    x: MatRef<'a, f64>,
    n: usize,
    p: usize,
    n_inv: f64,
    y: &'a [f64],
    prior: &'a [f64],
    offset: &'a [f64],
    l1: Vec<f64>,
    l2: Vec<f64>,
    binomial: bool,
    clip: f64,
    /// The first unpenalised constant column and its value.
    intercept: Option<(usize, f64)>,
    /// What is taken off each column before the moments: its prior-weighted
    /// mean when there is an intercept, and 0 otherwise.
    shift: Vec<f64>,
    /// The design as columns when it is not column-major, empty otherwise.
    copy: Vec<f64>,
}

impl Covariance<'_> {
    /// Coefficients of the shifted design that give the same $\eta$ as `beta` on
    /// the design as given.
    fn shifted(&self, beta: &[f64]) -> Vec<f64> {
        let mut u = beta.to_vec();
        if let Some((k, constant)) = self.intercept {
            u[k] += self.dot_excluding(k, &self.shift, beta) / constant;
        }
        u
    }

    /// The inverse of [`Covariance::shifted`].
    fn unshifted(&self, u: &[f64]) -> Vec<f64> {
        let mut beta = u.to_vec();
        if let Some((k, constant)) = self.intercept {
            beta[k] -= self.dot_excluding(k, &self.shift, u) / constant;
        }
        beta
    }

    /// $\sum_{j \ne k} a_j b_j$, with term $k$ taken as 0.
    fn dot_excluding(&self, k: usize, a: &[f64], b: &[f64]) -> f64 {
        lanes::sum_indexed(self.p, |j| if j == k { 0.0 } else { a[j] * b[j] })
    }

    /// The penalty $\sum_j (l_{1j} \lvert u_j \rvert + l_{2j} u_j^2 / 2)$. The unpenalised constant
    /// column is the only one whose coefficient differs between the shifted
    /// and the given design, so the penalty is the same on both.
    fn penalty(&self, u: &[f64]) -> f64 {
        penalty(&self.l1, &self.l2, u)
    }

    /// One pass over the rows at the shifted coefficients `u`. It writes the
    /// linear predictor and the fitted mean of every row, and returns the
    /// prior-weighted mean loss and, when `want`, the moments at the working
    /// weights and response there. The rows are visited, and the sums formed,
    /// in order.
    fn evaluate(
        &self,
        u: &[f64],
        want: bool,
        eta_out: &mut [f64],
        fitted_out: &mut [f64],
    ) -> Evaluation {
        let (loss, moments) = self.pass(u, want, eta_out, fitted_out);
        self.scaled(loss, moments)
    }

    /// The sums of the pass over the rows, before the division by `n`.
    fn pass(
        &self,
        u: &[f64],
        want: bool,
        eta_out: &mut [f64],
        fitted_out: &mut [f64],
    ) -> (f64, Option<Moments>) {
        macro_rules! fixed {
            ($($p:literal => $lanes:literal),* $(,)?) => {
                match self.p {
                    $($p => self.pass_blocked::<$p, $lanes>(u, want, eta_out, fitted_out),)*
                    _ => self.pass_rows(u, want, eta_out, fitted_out),
                }
            };
        }
        fixed!(
            1 => 4, 2 => 4, 3 => 4, 4 => 4, 5 => 4, 6 => 4, 7 => 4, 8 => 4,
            9 => 4, 10 => 4, 11 => 4, 12 => 4, 13 => 4, 14 => 4, 15 => 4, 16 => 4,
            17 => 8, 18 => 8, 19 => 8, 20 => 8, 21 => 8, 22 => 8, 23 => 8, 24 => 8,
            25 => 8, 26 => 8, 27 => 8, 28 => 8, 29 => 8, 30 => 8, 31 => 8, 32 => 8,
        )
    }

    /// The loss, divided by `n`, and the moments divided by `n`.
    fn scaled(&self, loss: f64, mut moments: Option<Moments>) -> Evaluation {
        let loss = if self.binomial {
            loss * self.n_inv
        } else {
            loss * (0.5 * self.n_inv)
        };
        if let Some(m) = moments.as_mut() {
            m.total *= self.n_inv;
            m.residual *= self.n_inv;
            for v in m
                .first
                .iter_mut()
                .chain(m.cross.iter_mut())
                .chain(m.second.iter_mut())
            {
                *v *= self.n_inv;
            }
        }
        Evaluation { loss, moments }
    }

    /// The working weight and residual of one row at `eta`, adding the row's
    /// loss to `loss` and writing its fitted mean.
    #[expect(
        clippy::inline_always,
        reason = "the block kernels are fast only with the link inlined into their lane loop"
    )]
    #[inline(always)]
    fn row_link(
        &self,
        eta: f64,
        prior: f64,
        y: f64,
        loss: &mut f64,
        fitted: &mut f64,
    ) -> (f64, f64) {
        if self.binomial {
            let decay = (-eta.abs()).exp();
            let probability = if eta >= 0.0 {
                1.0 / (1.0 + decay)
            } else {
                decay / (1.0 + decay)
            }
            .clamp(self.clip, 1.0 - self.clip);
            *loss += prior * (eta.max(0.0) + decay.ln_1p() - y * eta);
            *fitted = probability;
            let variance = (probability * (1.0 - probability)).max(self.clip);
            (prior * variance, (y - probability) / variance)
        } else {
            let d = y - eta;
            *loss += prior * d * d;
            *fitted = eta;
            (prior, d)
        }
    }

    /// The pass for any number of columns, one row at a time.
    fn pass_rows(
        &self,
        u: &[f64],
        want: bool,
        eta_out: &mut [f64],
        fitted_out: &mut [f64],
    ) -> (f64, Option<Moments>) {
        let (n, p) = (self.n, self.p);
        let mut xs = [0.0_f64; COVARIANCE_MAX_COLUMNS];
        let xs = &mut xs[..p];
        let mut loss = 0.0_f64;
        let mut moments = want.then(|| Moments {
            total: 0.0,
            residual: 0.0,
            first: vec![0.0; p],
            cross: vec![0.0; p],
            second: vec![0.0; p * p],
        });
        for i in 0..n {
            for (j, (cell, shift)) in xs.iter_mut().zip(&self.shift).enumerate() {
                *cell = self.x[(i, j)] - shift;
            }
            // Added column by column from -0.0, the order of the blocked pass.
            let mut linear = -0.0_f64;
            for (x, b) in xs.iter().zip(u) {
                linear += x * b;
            }
            let eta = linear + self.offset[i];
            let (weight, residual) =
                self.row_link(eta, self.prior[i], self.y[i], &mut loss, &mut fitted_out[i]);
            eta_out[i] = eta;
            if let Some(m) = moments.as_mut() {
                if weight == 0.0 {
                    continue;
                }
                m.total += weight;
                let weighted_residual = weight * residual;
                m.residual += weighted_residual;
                for a in 0..p {
                    let wa = weight * xs[a];
                    m.first[a] += wa;
                    m.cross[a] += weighted_residual * xs[a];
                    let row = &mut m.second[a * p + a..(a + 1) * p];
                    for (cell, xb) in row.iter_mut().zip(&xs[a..p]) {
                        *cell += wa * xb;
                    }
                }
            }
        }
        (loss, moments)
    }

    /// The pass for `P` columns, in blocks of `L` rows. The shifted values,
    /// the linear predictor and every product are formed for the `L` rows at
    /// once, and each sum then takes its `L` terms one row after another, so
    /// every sum adds the same numbers in the same order as
    /// [`Covariance::pass_rows`] and gives the same bits.
    fn pass_blocked<const P: usize, const L: usize>(
        &self,
        u: &[f64],
        want: bool,
        eta_out: &mut [f64],
        fitted_out: &mut [f64],
    ) -> (f64, Option<Moments>) {
        assert_eq!(P, self.p);
        let n = self.n;
        let u: [f64; P] = u.try_into().expect("one coefficient per column");
        let shift: [f64; P] = self.shift[..].try_into().expect("one shift per column");
        let columns = column_slices(self.x, &self.copy);
        let cols: [&[f64]; P] = std::array::from_fn(|j| &columns[j][..n]);
        let mut loss = 0.0_f64;
        let (mut total, mut residual_sum) = (0.0_f64, 0.0_f64);
        let mut first = [0.0_f64; P];
        let mut cross = [0.0_f64; P];
        let mut second = vec![0.0_f64; P * P];
        let blocks = n / L;
        for block in 0..blocks {
            let at = block * L;
            let mut xs = [[0.0_f64; L]; P];
            for j in 0..P {
                let column: &[f64; L] = cols[j][at..at + L].try_into().expect("a block of L rows");
                for l in 0..L {
                    xs[j][l] = column[l] - shift[j];
                }
            }
            let mut linear = [-0.0_f64; L];
            for j in 0..P {
                for l in 0..L {
                    linear[l] += xs[j][l] * u[j];
                }
            }
            let mut weight = [0.0_f64; L];
            let mut weighted_residual = [0.0_f64; L];
            for l in 0..L {
                let eta = linear[l] + self.offset[at + l];
                eta_out[at + l] = eta;
                let (w, r) = self.row_link(
                    eta,
                    self.prior[at + l],
                    self.y[at + l],
                    &mut loss,
                    &mut fitted_out[at + l],
                );
                weight[l] = w;
                weighted_residual[l] = w * r;
            }
            if !want {
                continue;
            }
            let mut wx = [[0.0_f64; L]; P];
            let mut rx = [[0.0_f64; L]; P];
            for a in 0..P {
                for l in 0..L {
                    wx[a][l] = weight[l] * xs[a][l];
                    rx[a][l] = weighted_residual[l] * xs[a][l];
                }
            }
            for l in 0..L {
                if weight[l] == 0.0 {
                    continue;
                }
                total += weight[l];
                residual_sum += weighted_residual[l];
                for a in 0..P {
                    first[a] += wx[a][l];
                    cross[a] += rx[a][l];
                }
            }
            for a in 0..P {
                for b in a..P {
                    let mut product = [0.0_f64; L];
                    for l in 0..L {
                        product[l] = wx[a][l] * xs[b][l];
                    }
                    let mut cell = second[a * P + b];
                    for l in 0..L {
                        if weight[l] != 0.0 {
                            cell += product[l];
                        }
                    }
                    second[a * P + b] = cell;
                }
            }
        }
        for i in blocks * L..n {
            let xs: [f64; P] = std::array::from_fn(|j| cols[j][i] - shift[j]);
            let mut linear = -0.0_f64;
            for j in 0..P {
                linear += xs[j] * u[j];
            }
            let eta = linear + self.offset[i];
            let (weight, residual) =
                self.row_link(eta, self.prior[i], self.y[i], &mut loss, &mut fitted_out[i]);
            eta_out[i] = eta;
            if !want || weight == 0.0 {
                continue;
            }
            total += weight;
            let weighted_residual = weight * residual;
            residual_sum += weighted_residual;
            for a in 0..P {
                let wa = weight * xs[a];
                first[a] += wa;
                cross[a] += weighted_residual * xs[a];
                for b in a..P {
                    second[a * P + b] += wa * xs[b];
                }
            }
        }
        let moments = want.then(|| Moments {
            total,
            residual: residual_sum,
            first: first.to_vec(),
            cross: cross.to_vec(),
            second,
        });
        (loss, moments)
    }

    /// One penalised weighted least-squares solve on the moments `m`,
    /// updating the shifted coefficients `u`. With an unpenalised constant
    /// column the other columns are centred at their working-weighted means,
    /// which leaves the objective unchanged and is done on the moments. Returns
    /// whether it converged, the passes, and the largest $v_j (\Delta\beta_j)^2$ over the
    /// solve.
    fn solve(
        &self,
        m: &Moments,
        u: &mut [f64],
        tolerance: f64,
        max_passes: usize,
    ) -> (bool, usize, f64) {
        let p = self.p;
        // The covariance C, the gradient g at the current coefficients, the
        // second moments about the shift, and the coordinates of the solve.
        let mut c = vec![0.0_f64; p * p];
        let mut g = vec![0.0_f64; p];
        let mut raw = vec![0.0_f64; p];
        let mut b = u.to_vec();
        let mut means = vec![0.0_f64; p];
        for a in 0..p {
            for k in a..p {
                c[a * p + k] = m.second[a * p + k];
            }
            raw[a] = m.second[a * p + a];
            g[a] = m.cross[a];
        }
        if let Some((k, constant)) = self.intercept {
            for (j, mean) in means.iter_mut().enumerate() {
                if j != k {
                    *mean = m.first[j] / m.total;
                }
            }
            for a in 0..p {
                for l in a..p {
                    c[a * p + l] = if a == k || l == k {
                        0.0
                    } else {
                        m.second[a * p + l] - m.first[a] * m.first[l] / m.total
                    };
                }
                g[a] = if a == k {
                    constant * m.residual
                } else {
                    m.cross[a] - means[a] * m.residual
                };
            }
            c[k * p + k] = constant * constant * m.total;
            raw[k] = c[k * p + k];
            b[k] += self.dot_excluding(k, &means, u) / constant;
        }
        for a in 0..p {
            for l in 0..a {
                c[a * p + l] = c[l * p + a];
            }
        }
        let before = b.clone();
        let usable: Vec<bool> = (0..p)
            .map(|j| c[j * p + j] > 0.0 && c[j * p + j] > 16.0 * f64::EPSILON * raw[j])
            .collect();
        let mut converged = false;
        let mut passes = max_passes;
        for pass in 1..=max_passes {
            let mut max_change = 0.0_f64;
            for j in 0..p {
                if !usable[j] {
                    continue;
                }
                let variance = c[j * p + j];
                let previous = b[j];
                let target = variance * previous + g[j];
                let updated = soft_threshold(target, self.l1[j]) / (variance + self.l2[j]);
                let change = updated - previous;
                if change != 0.0 {
                    for (gi, cij) in g.iter_mut().zip(&c[j * p..(j + 1) * p]) {
                        *gi -= cij * change;
                    }
                    b[j] = updated;
                }
                max_change = max_change.max(variance * change * change);
            }
            if max_change <= tolerance {
                converged = true;
                passes = pass;
                break;
            }
        }
        let change = (0..p)
            .map(|j| {
                let d = b[j] - before[j];
                c[j * p + j] * d * d
            })
            .fold(0.0_f64, f64::max);
        u.copy_from_slice(&b);
        if let Some((k, constant)) = self.intercept {
            u[k] -= self.dot_excluding(k, &means, &b) / constant;
        }
        (converged, passes, change)
    }

    /// The fit, from the coefficients `start` on the design as given.
    fn run(mut self, model: &ElasticNet, start: Option<&[f64]>) -> ElasticNetFit {
        let (n, p) = (self.n, self.p);
        if self.intercept.is_some() {
            let total = lanes::sum(self.prior);
            self.shift = (0..p)
                .map(|j| {
                    if self.intercept.is_some_and(|(k, _)| k == j) {
                        0.0
                    } else {
                        lanes::sum_indexed(n, |i| self.prior[i] * self.x[(i, j)]) / total
                    }
                })
                .collect();
        } else {
            self.shift = vec![0.0; p];
        }
        let mut u = self.shifted(&start.map_or_else(|| vec![0.0; p], <[f64]>::to_vec));
        let mut eta = vec![0.0; n];
        let mut fitted = vec![0.0; n];
        let mut evaluation = self.evaluate(&u, true, &mut eta, &mut fitted);

        if !self.binomial {
            let moments = evaluation.moments.take().expect("moments were asked for");
            let (converged, passes, _) =
                self.solve(&moments, &mut u, model.tolerance, model.max_passes_per_step);
            let last = self.evaluate(&u, false, &mut eta, &mut fitted);
            return ElasticNetFit {
                objective: last.loss + self.penalty(&u),
                coefficients: self.unshifted(&u),
                linear_predictor: eta,
                fitted,
                iterations: 1,
                passes,
                converged,
                names: Vec::new(),
                diagnostics: crate::fitted::iterative(converged, 1),
                level: Level::P95,
            };
        }

        // The objective is a sum of `n` terms, and a recursive sum of `n` terms
        // has a relative error of at most `n ε`. A candidate that is higher by no
        // more than that is a tie, not a rise.
        let noise = n as f64 * f64::EPSILON;
        let mut current = evaluation.loss + self.penalty(&u);
        let (mut converged, mut iterations, mut passes) = (false, 0, 0);
        for step in 1..=model.max_iterations {
            iterations = step;
            let moments = match evaluation.moments.take() {
                Some(moments) => moments,
                None => self
                    .evaluate(&u, true, &mut eta, &mut fitted)
                    .moments
                    .expect("moments were asked for"),
            };
            let before = u.clone();
            let (inner_converged, used, change) =
                self.solve(&moments, &mut u, model.tolerance, model.max_passes_per_step);
            passes += used;
            let done = change <= model.tolerance && inner_converged;

            // Halve towards the previous coefficients until the penalised
            // objective does not rise. The moments for the next step come with
            // the evaluation, unless the fit has converged.
            let full = u.clone();
            let mut accepted = false;
            let mut scale = 1.0_f64;
            for _ in 0..=MAX_HALVINGS {
                for j in 0..p {
                    u[j] = before[j] + scale * (full[j] - before[j]);
                }
                let candidate = self.evaluate(&u, !done, &mut eta, &mut fitted);
                let objective = candidate.loss + self.penalty(&u);
                if objective <= current + noise * current.abs().max(1.0) {
                    current = objective;
                    evaluation = candidate;
                    accepted = true;
                    break;
                }
                scale *= 0.5;
            }
            if !accepted {
                u.copy_from_slice(&before);
                self.evaluate(&u, false, &mut eta, &mut fitted);
                break;
            }
            if done {
                converged = true;
                break;
            }
        }
        ElasticNetFit {
            objective: current,
            coefficients: self.unshifted(&u),
            linear_predictor: eta,
            fitted,
            iterations,
            passes,
            converged,
            names: Vec::new(),
            diagnostics: crate::fitted::iterative(converged, iterations),
            level: Level::P95,
        }
    }
}

impl ElasticNet {
    /// Fits the model to the response of `data` on the columns of its
    /// design, the engine of [`fit`](Self::fit); the specification's roles
    /// and terms are not read.
    ///
    /// The prior weights are 1 and the offset 0 when the data have none, and
    /// the starting coefficients are 0 unless given.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it does not meet the stopping
    /// rule within its limits and the policy does not accept it.
    /// [`FitError::Failed`] with [`Error::Unsupported`] for a family other than Gaussian and binomial,
    /// [`Error::Input`] for a `lambda` that is negative or not finite, a
    /// mixing outside $[0, 1]$, a control out of range, penalty factors of
    /// the wrong length or negative, or no row of positive weight,
    /// [`Error::Response`] for a response outside the family's support, and
    /// [`Error::ConstantResponse`] when glmnet's scaling has no spread to
    /// scale by.
    pub fn fit_data(
        &self,
        data: &GlmData<'_>,
    ) -> Result<ElasticNetFit, FitError<ElasticNetFit, Error>> {
        let mut fit = self.fit_unchecked(data)?;
        fit.level = self.level;
        fit.settle(self.policy)
    }

    fn fit_unchecked(&self, data: &GlmData<'_>) -> Result<ElasticNetFit, Error> {
        data.prior_weights_only("frequency or sampling weights for an elastic net")?;
        let covariance = data.n_columns() <= COVARIANCE_MAX_COLUMNS;
        let mut fit = self.fit_with(covariance, data)?;
        fit.names = crate::tidy::names_of(data.names(), data.n_columns());
        Ok(fit)
    }

    /// [`ElasticNet::fit`] with the solver named: the weighted moments of the
    /// design when `covariance`, the residual form otherwise.
    fn fit_with(&self, covariance: bool, data: &GlmData<'_>) -> Result<ElasticNetFit, Error> {
        let (x, y) = (data.x(), data.y());
        let (weights, offset, start) = (data.weights(), data.offset(), data.start());
        let penalty_factor = self.penalty_factor.as_deref();
        let (n, p) = (x.nrows(), x.ncols());
        let binomial = match self.family {
            Family::Gaussian => false,
            Family::Binomial => true,
            _ => {
                return Err(Error::Unsupported {
                    what: "an elastic net family other than Gaussian and binomial",
                });
            }
        };
        let domain = |what, value, domain| -> Error {
            InputError::Domain {
                what,
                value,
                domain,
                row: None,
            }
            .into()
        };
        if !(self.lambda.is_finite() && self.lambda >= 0.0) {
            return Err(domain("lambda", self.lambda, "[0, inf)"));
        }
        if !(0.0..=1.0).contains(&self.mixing) {
            return Err(domain("mixing", self.mixing, "[0, 1]"));
        }
        crate::error::tolerance("tolerance", self.tolerance)?;
        crate::error::iterations("max_passes_per_step", self.max_passes_per_step)?;
        crate::error::iterations("max_iterations", self.max_iterations)?;
        if !(self.probability_clip > 0.0 && self.probability_clip < 0.5) {
            return Err(domain(
                "probability_clip",
                self.probability_clip,
                "(0, 0.5)",
            ));
        }
        if let Some(f) = penalty_factor {
            crate::error::length("penalty_factor", p, f.len())?;
            crate::error::weights("penalty_factor", f)?;
        }
        if let Some((row, &value)) = y
            .iter()
            .enumerate()
            .find(|&(_, &v)| !self.family.valid_response(v))
        {
            return Err(Error::Response { row, value });
        }
        let no_weight = || -> Error {
            InputError::Empty {
                what: "rows with positive weight",
            }
            .into()
        };

        // Prior weights scaled to mean 1. Unit weights stay exactly 1.
        let prior: Vec<f64> = match weights {
            None => vec![1.0; n],
            Some(w) => {
                let total = lanes::sum(w);
                if total <= 0.0 || !total.is_finite() {
                    return Err(no_weight());
                }
                let scale = n as f64 / total;
                w.iter().map(|v| v * scale).collect()
            }
        };
        let offset: Vec<f64> = offset.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
        let n_inv = 1.0 / n as f64;

        let mut l2_scale = 1.0;
        if !binomial && self.scaling == ResponseScaling::Glmnet {
            // Weighted standard deviation of y - o, weights summing to 1.
            let total = lanes::sum(&prior);
            let mean = lanes::sum_map3(&prior, y, &offset, |w, y, o| w * (y - o)) / total;
            let variance = lanes::sum_map3(&prior, y, &offset, |w, y, o| {
                let d = y - o - mean;
                w * d * d
            }) / total;
            let scale = variance.sqrt();
            if !(scale > 0.0 && scale.is_finite()) {
                return Err(Error::ConstantResponse);
            }
            l2_scale = 1.0 / scale;
        }
        let l1_base = self.lambda * self.mixing;
        let l2_base = self.lambda * (1.0 - self.mixing) * l2_scale;
        let given = |j: usize| penalty_factor.map_or(1.0, |f| f[j]);
        // The unpenalised constant column, which stands for the intercept.
        // A factor of 0 stays 0 under the rescaling, so it is found the same
        // way before and after it.
        let intercept = (0..p).find(|&j| {
            given(j) == 0.0
                && x[(0, j)] != 0.0
                && (1..n).all(|i| x[(i, j)].to_bits() == x[(0, j)].to_bits())
        });
        let factors = penalty_factors(penalty_factor, p, intercept, self.penalty_scaling);
        let factor = |j: usize| factors[j];

        if covariance {
            assert!(p <= COVARIANCE_MAX_COLUMNS);
            let moments = Covariance {
                x,
                n,
                p,
                n_inv,
                y,
                prior: &prior,
                offset: &offset,
                l1: (0..p).map(|j| l1_base * factor(j)).collect(),
                l2: (0..p).map(|j| l2_base * factor(j)).collect(),
                binomial,
                clip: self.probability_clip,
                intercept: intercept.map(|j| (j, x[(0, j)])),
                shift: Vec::new(),
                copy: contiguous_copy(x),
            };
            return Ok(moments.run(self, start));
        }

        let mut columns = vec![0.0_f64; n * p];
        for j in 0..p {
            for i in 0..n {
                columns[j * n + i] = x[(i, j)];
            }
        }
        let problem = Problem {
            columns,
            x,
            n,
            p,
            n_inv,
            prior,
            offset,
            l1: (0..p).map(|j| l1_base * factor(j)).collect(),
            l2: (0..p).map(|j| l2_base * factor(j)).collect(),
            intercept: None,
        };
        let problem = Problem {
            intercept: intercept.map(|j| (j, x[(0, j)])),
            ..problem
        };
        let mut beta = start.map_or_else(|| vec![0.0; p], <[f64]>::to_vec);
        let mut eta = vec![0.0; n];
        let mut probability = vec![0.0; n];
        problem.predict(&beta, self.probability_clip, &mut eta, &mut probability);

        if !binomial {
            let mut r: Vec<f64> = (0..n).map(|i| y[i] - eta[i]).collect();
            let (converged, passes, _) = problem.solve(
                &problem.prior,
                &mut r,
                &mut beta,
                self.tolerance,
                self.max_passes_per_step,
            );
            problem.predict(&beta, self.probability_clip, &mut eta, &mut probability);
            let loss = lanes::sum_map3(&problem.prior, y, &eta, |w, y, eta| {
                let d = y - eta;
                w * d * d
            }) * (0.5 * n_inv);
            return Ok(ElasticNetFit {
                objective: loss + problem.penalty(&beta),
                coefficients: beta,
                fitted: eta.clone(),
                linear_predictor: eta,
                iterations: 1,
                passes,
                converged,
                names: Vec::new(),
                diagnostics: crate::fitted::iterative(converged, 1),
                level: Level::P95,
            });
        }

        let clip = self.probability_clip;
        let mut current = problem.binomial_objective(&eta, y, &beta);
        let mut w = vec![0.0; n];
        let mut r = vec![0.0; n];
        let (mut converged, mut iterations, mut passes) = (false, 0, 0);
        for step in 1..=self.max_iterations {
            iterations = step;
            for i in 0..n {
                let variance = (probability[i] * (1.0 - probability[i])).max(clip);
                w[i] = problem.prior[i] * variance;
                r[i] = (y[i] - probability[i]) / variance;
            }
            let before = beta.clone();
            let (inner_converged, used, change) = problem.solve(
                &w,
                &mut r,
                &mut beta,
                self.tolerance,
                self.max_passes_per_step,
            );
            passes += used;

            // Halve towards the previous coefficients until the penalised
            // objective does not rise.
            let full = beta.clone();
            let mut accepted = false;
            let mut scale = 1.0_f64;
            for _ in 0..=MAX_HALVINGS {
                for j in 0..p {
                    beta[j] = before[j] + scale * (full[j] - before[j]);
                }
                problem.predict(&beta, clip, &mut eta, &mut probability);
                let candidate = problem.binomial_objective(&eta, y, &beta);
                if candidate <= current + 1e-14 * current.abs().max(1.0) {
                    current = candidate;
                    accepted = true;
                    break;
                }
                scale *= 0.5;
            }
            if !accepted {
                beta.copy_from_slice(&before);
                problem.predict(&beta, clip, &mut eta, &mut probability);
                break;
            }
            if change <= self.tolerance && inner_converged {
                converged = true;
                break;
            }
        }
        Ok(ElasticNetFit {
            objective: problem.binomial_objective(&eta, y, &beta),
            coefficients: beta,
            linear_predictor: eta,
            fitted: probability,
            iterations,
            passes,
            converged,
            names: Vec::new(),
            diagnostics: crate::fitted::iterative(converged, iterations),
            level: Level::P95,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_linalg::Mat;

    fn data(n: usize) -> (Mat<f64>, Vec<f64>) {
        let x = Mat::from_fn(n, 3, |i, j| {
            let t = i as f64;
            match j {
                0 => 1.0,
                1 => (t * 0.7).sin() * 2.0,
                _ => (t * 0.3).cos() + 0.5 * (t * 0.7).sin(),
            }
        });
        let y = (0..n)
            .map(|i| 1.0 + 0.8 * x[(i, 1)] - 0.5 * x[(i, 2)] + (i as f64 * 1.3).sin() * 0.4)
            .collect();
        (x, y)
    }

    #[test]
    fn no_penalty_is_least_squares() {
        let (x, y) = data(50);
        let enet = ElasticNet {
            tolerance: 1e-24,
            ..ElasticNet::with_controls(Family::Gaussian, 0.0, 0.5)
        };
        let fit = enet.fit6(x.as_ref(), &y, None, None, None, None).unwrap();
        let glm = crate::Glm::new(Family::Gaussian, crate::Link::Identity)
            .fit5(x.as_ref(), &y, None, None, None)
            .unwrap();
        assert!(fit.converged);
        for (a, b) in fit.coefficients.iter().zip(&glm.coefficients) {
            assert!((a - b.unwrap()).abs() < 1e-10, "{a} {b:?}");
        }
    }

    #[test]
    fn ridge_has_a_closed_form() {
        // (X'WX / n + lambda D) b = X'W y / n with D zero for the intercept,
        // the objective without glmnet's scaling of the response.
        let (x, y) = data(40);
        let lambda = 0.3;
        let enet = ElasticNet {
            tolerance: 1e-26,
            scaling: ResponseScaling::None,
            ..ElasticNet::with_controls(Family::Gaussian, lambda, 0.0)
        };
        let factors = [0.0, 1.0, 1.0];
        let fit = enet
            .fit6(x.as_ref(), &y, None, None, Some(&factors), None)
            .unwrap();
        let mut a = Mat::from_fn(3, 3, |j, k| {
            (0..40).map(|i| x[(i, j)] * x[(i, k)]).sum::<f64>() / 40.0
        });
        for j in 0..3 {
            a[(j, j)] += lambda * factors[j];
        }
        let b = Mat::from_fn(3, 1, |j, _| {
            (0..40).map(|i| x[(i, j)] * y[i]).sum::<f64>() / 40.0
        });
        let solved =
            epistat_linalg::solve(a.as_ref(), b.as_ref(), &epistat_linalg::Attempt::SYMMETRIC)
                .unwrap();
        for j in 0..3 {
            assert!((fit.coefficients[j] - solved.x[(j, 0)]).abs() < 1e-11);
        }
    }

    /// glmnet's rescaling divides the factors by their mean over the columns
    /// other than the intercept, so factors given in other units fit the same
    /// model, and `AsGiven` with the rescaled factors is the same fit to the
    /// bit. A factor of 0 stays 0 and counts as a column.
    #[test]
    fn penalty_factors_are_rescaled_as_glmnet_rescales_them() {
        let (x, y) = data(40);
        let fit = |factors: &[f64], penalty_scaling| {
            ElasticNet {
                tolerance: 1e-24,
                penalty_factor: Some(factors.to_vec()),
                penalty_scaling,
                ..ElasticNet::with_controls(Family::Gaussian, 0.05, 0.5)
            }
            .fit6(x.as_ref(), &y, None, None, None, None)
            .unwrap()
            .coefficients
        };
        let bits = |v: Vec<f64>| v.iter().map(|c| c.to_bits()).collect::<Vec<_>>();
        let raw = [0.0, 3.0, 0.0];
        let rescaled = [0.0, 3.0 * 2.0 / 3.0, 0.0];
        assert_eq!(
            penalty_factors(Some(&raw), 3, Some(0), PenaltyFactors::Glmnet),
            rescaled
        );
        assert_eq!(
            bits(fit(&raw, PenaltyFactors::Glmnet)),
            bits(fit(&rescaled, PenaltyFactors::AsGiven))
        );
        let doubled = [0.0, 6.0, 0.0];
        let a = fit(&doubled, PenaltyFactors::Glmnet);
        for (u, v) in a.iter().zip(fit(&raw, PenaltyFactors::Glmnet)) {
            assert!((u - v).abs() <= 1e-12, "{u} {v}");
        }
        // Without an unpenalised constant column every column counts.
        assert_eq!(
            penalty_factors(Some(&[1.0, 2.0, 0.0]), 3, None, PenaltyFactors::Glmnet),
            [1.0, 2.0, 0.0]
        );
        assert_eq!(
            penalty_factors(Some(&[0.0; 3]), 3, Some(0), PenaltyFactors::Glmnet),
            [0.0; 3]
        );
    }

    #[test]
    fn a_large_lasso_penalty_zeroes_the_penalised_columns() {
        let (x, y) = data(50);
        let factors = [0.0, 1.0, 1.0];
        let fit = ElasticNet::with_controls(Family::Gaussian, 100.0, 1.0)
            .fit6(x.as_ref(), &y, None, None, Some(&factors), None)
            .unwrap();
        assert_eq!(fit.coefficients[1].to_bits(), 0.0_f64.to_bits());
        assert_eq!(fit.coefficients[2].to_bits(), 0.0_f64.to_bits());
        let mean = y.iter().sum::<f64>() / 50.0;
        assert!((fit.coefficients[0] - mean).abs() < 1e-12);
    }

    #[test]
    fn a_pass_limit_is_reported() {
        let (x, y) = data(50);
        let enet = ElasticNet {
            max_passes: 1,
            tolerance: 1e-30,
            ..ElasticNet::with_controls(Family::Gaussian, 0.1, 0.5)
        };
        let fit = enet.fit6(x.as_ref(), &y, None, None, None, None).unwrap();
        assert!(!fit.converged);
        assert_eq!(fit.passes, 1);
    }

    #[test]
    fn a_warm_start_at_the_solution_takes_one_pass() {
        let (x, y) = data(50);
        let enet = ElasticNet::with_controls(Family::Gaussian, 0.05, 0.5);
        let cold = enet.fit6(x.as_ref(), &y, None, None, None, None).unwrap();
        let warm = enet
            .fit6(x.as_ref(), &y, None, None, None, Some(&cold.coefficients))
            .unwrap();
        assert!(warm.converged && warm.passes <= 2 && warm.passes < cold.passes);
    }

    #[test]
    fn binomial_without_penalty_is_the_logistic_fit() {
        let (x, _) = data(80);
        let y: Vec<f64> = (0..80)
            .map(|i| {
                f64::from(u8::from(
                    x[(i, 1)] * 0.8 + (i as f64 * 2.1).sin() * 3.0 > 0.3,
                ))
            })
            .collect();
        let enet = ElasticNet {
            tolerance: 1e-18,
            ..ElasticNet::with_controls(Family::Binomial, 0.0, 0.5)
        };
        let fit = enet.fit6(x.as_ref(), &y, None, None, None, None).unwrap();
        let glm = crate::Glm::new(Family::Binomial, crate::Link::Logit)
            .fit5(x.as_ref(), &y, None, None, None)
            .unwrap();
        assert!(fit.converged);
        for (a, b) in fit.coefficients.iter().zip(&glm.coefficients) {
            assert!((a - b.unwrap()).abs() < 1e-7, "{a} {b:?}");
        }
    }

    #[test]
    fn zero_prior_weights_drop_rows() {
        let (x, y) = data(50);
        let mut weights = vec![1.0; 50];
        for w in &mut weights[40..] {
            *w = 0.0;
        }
        let enet = ElasticNet {
            tolerance: 1e-24,
            ..ElasticNet::with_controls(Family::Gaussian, 0.05, 0.5)
        };
        let weighted = enet
            .fit6(x.as_ref(), &y, Some(&weights), None, None, None)
            .unwrap();
        let head = Mat::from_fn(40, 3, |i, j| x[(i, j)]);
        let dropped = enet
            .fit6(head.as_ref(), &y[..40], None, None, None, None)
            .unwrap();
        for (a, b) in weighted.coefficients.iter().zip(&dropped.coefficients) {
            assert!((a - b).abs() < 1e-10);
        }
    }

    /// A small deterministic generator, so the cases do not depend on a crate.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 11) as f64) / ((1_u64 << 53) as f64)
        }
    }

    struct Case {
        x: Mat<f64>,
        y: Vec<f64>,
        weights: Vec<f64>,
        offset: Vec<f64>,
        factors: Vec<f64>,
    }

    /// `n` rows and `p` columns: an unpenalised constant, one column with a mean
    /// of 1000 and a spread of 1, one with a spread of 1e-3, one with a spread of
    /// 1e2, and correlated noise columns.
    fn case(seed: u64, n: usize, p: usize, binomial: bool, intercept: bool) -> Case {
        let mut rng = Lcg(seed);
        let mut x = Mat::from_fn(n, p, |_, _| 0.0);
        for i in 0..n {
            let common = rng.next() - 0.5;
            for j in 0..p {
                let noise = rng.next() - 0.5;
                x[(i, j)] = match j {
                    0 if intercept => 1.0,
                    1 => 1000.0 + 3.0 * noise,
                    2 => 1e-3 * noise,
                    3 => 1e2 * noise,
                    _ => noise + 0.6 * common,
                };
            }
        }
        let y = (0..n)
            .map(|i| {
                let signal = 0.4 * x[(i, p - 1)] - 0.3 * x[(i, p.min(5) - 1)]
                    + 0.01 * (x[(i, 3.min(p - 1))]);
                let noise = rng.next() - 0.5;
                if binomial {
                    f64::from(u8::from(
                        rng.next() < 1.0 / (1.0 + (-(signal + noise)).exp()),
                    ))
                } else {
                    signal + noise
                }
            })
            .collect();
        let weights = (0..n).map(|_| 0.5 + 2.0 * rng.next()).collect();
        let offset = (0..n).map(|_| 0.3 * (rng.next() - 0.5)).collect();
        let factors = (0..p)
            .map(|j| if intercept && j == 0 { 0.0 } else { 1.0 })
            .collect();
        Case {
            x,
            y,
            weights,
            offset,
            factors,
        }
    }

    /// The solver on the moments of the design and the one on the residual
    /// agree on four sizes, both families, with and without an intercept, with
    /// and without prior weights, offset and starting coefficients, and from
    /// ridge to lasso. Both stop at `thresh = 1e-20` on $\max_j v_j (\Delta\beta_j)^2$, so
    /// a coefficient of a column with weighted variance $v$ is determined to
    /// about $\sqrt{\text{thresh} / v}$. The two differ by at most twice that, times 10
    /// for the correlation of the columns. The prior weights are at least 0.5
    /// and the linear predictors stay within 1.5 of 0, so the working weights
    /// are at least 0.1 and $v$ is at least 0.05 times the variance of the
    /// column, which the bound uses. The linear predictor
    /// differs by at most the sum over columns of the half-range times that
    /// bound. The columns have means from 0 to 1000 and ranges from 3e-3 to 100.
    #[test]
    fn the_moment_solver_agrees_with_the_residual_solver() {
        let mut worst = 0.0_f64;
        for (seed, n, p) in [(1, 60, 6), (2, 200, 8), (3, 500, 5), (4, 150, 12)] {
            for binomial in [false, true] {
                for intercept in [false, true] {
                    for (lambda, alpha) in [(0.0, 0.5), (0.01, 1.0), (0.05, 0.5), (0.3, 0.0)] {
                        for variant in 0..4 {
                            let c = case(seed, n, p, binomial, intercept);
                            let family = if binomial {
                                Family::Binomial
                            } else {
                                Family::Gaussian
                            };
                            let enet = ElasticNet {
                                tolerance: 1e-20,
                                max_iterations: 200,
                                scaling: if variant == 3 && !binomial {
                                    ResponseScaling::Glmnet
                                } else {
                                    ResponseScaling::None
                                },
                                ..ElasticNet::with_controls(family, lambda, alpha)
                            };
                            let weights = (variant % 2 == 1).then_some(c.weights.as_slice());
                            let offset = (variant >= 2).then_some(c.offset.as_slice());
                            let start: Vec<f64> = (0..p).map(|j| 0.01 * j as f64).collect();
                            let start = (variant == 1).then_some(start.as_slice());
                            let enet = ElasticNet {
                                penalty_factor: Some(c.factors.clone()),
                                ..enet
                            };
                            let data =
                                GlmData::from_parts(c.x.as_ref(), &c.y, weights, offset, start)
                                    .unwrap();
                            let run = |covariance: bool| enet.fit_with(covariance, &data).unwrap();
                            let (a, b) = (run(true), run(false));
                            let label = format!(
                                "seed {seed} binomial {binomial} intercept {intercept} lambda {lambda} variant {variant}"
                            );
                            assert_eq!(a.converged, b.converged, "{label}");
                            // Half the range of each column about its mean.
                            let half = |j: usize| match j {
                                1 => 1.5,
                                2 => 1.5e-3,
                                3 => 50.0,
                                _ => 0.8,
                            };
                            let mut eta_bound = 0.0;
                            for j in usize::from(intercept)..p {
                                let spread = half(j) / 3.0_f64.sqrt();
                                let bound = 10.0 * 2.0 * 1e-10 / (0.05 * spread * spread).sqrt();
                                eta_bound += half(j) * bound;
                                let dev = (a.coefficients[j] - b.coefficients[j]).abs();
                                worst = worst.max(dev / bound);
                                assert!(dev <= bound, "{label} column {j}: {dev} against {bound}");
                            }
                            for i in 0..n {
                                let dev = (a.linear_predictor[i] - b.linear_predictor[i]).abs();
                                assert!(
                                    dev <= eta_bound,
                                    "{label} eta {i}: {dev} against {eta_bound}"
                                );
                            }
                            assert!(
                                (a.objective - b.objective).abs()
                                    <= 1e-12 * b.objective.abs().max(1.0),
                                "{label} objective"
                            );
                        }
                    }
                }
            }
        }
        assert!(worst <= 1.0);
    }

    #[test]
    fn a_fit_repeats_to_the_bit() {
        let (x, y) = data(60);
        let enet = ElasticNet::with_controls(Family::Gaussian, 0.05, 0.3);
        let a = enet.fit6(x.as_ref(), &y, None, None, None, None).unwrap();
        let b = enet.fit6(x.as_ref(), &y, None, None, None, None).unwrap();
        let bits = |f: &ElasticNetFit| -> Vec<u64> {
            f.coefficients.iter().map(|v| v.to_bits()).collect()
        };
        assert_eq!(bits(&a), bits(&b));
    }

    #[test]
    fn invalid_input_is_an_error() {
        let (x, y) = data(20);
        let ok = ElasticNet::with_controls(Family::Gaussian, 0.1, 0.5);
        let run = |enet: &ElasticNet, y: &[f64], w: Option<&[f64]>, f: Option<&[f64]>| {
            enet.fit6(x.as_ref(), y, w, None, f, None).unwrap_err()
        };
        let domain = |error: Error, name: &str| matches!(error, Error::Input(InputError::Domain { what, .. }) if what == name);
        assert!(matches!(
            run(
                &ElasticNet::with_controls(Family::Poisson, 0.1, 0.5),
                &y,
                None,
                None
            ),
            Error::Unsupported { .. }
        ));
        assert!(domain(
            run(
                &ElasticNet::with_controls(Family::Gaussian, -1.0, 0.5),
                &y,
                None,
                None
            ),
            "lambda"
        ));
        assert!(domain(
            run(
                &ElasticNet::with_controls(Family::Gaussian, 1.0, 1.5),
                &y,
                None,
                None
            ),
            "alpha"
        ));
        assert!(matches!(
            run(&ok, &y[..5], None, None),
            Error::Input(InputError::Length { what: "y", .. })
        ));
        assert!(domain(
            run(&ok, &y, None, Some(&[1.0, -1.0, 1.0])),
            "penalty_factor"
        ));
        let mut weights = vec![1.0; 20];
        weights[2] = f64::NAN;
        assert!(matches!(
            run(&ok, &y, Some(&weights), None),
            Error::Input(InputError::NotFinite {
                what: "weights",
                row: 2,
                column: None
            })
        ));
        assert!(matches!(
            run(&ok, &y, Some(&[0.0; 20]), None),
            Error::Input(InputError::Empty { .. })
        ));
        assert!(matches!(
            run(
                &ElasticNet::with_controls(Family::Binomial, 0.1, 0.5),
                &y,
                None,
                None
            ),
            Error::Response { .. }
        ));
        let scaled = ElasticNet {
            scaling: ResponseScaling::Glmnet,
            ..ok
        };
        assert_eq!(
            run(&scaled, &[1.0; 20], None, None),
            Error::ConstantResponse
        );
    }

    fn moment_bits(e: &(f64, Option<Moments>)) -> Vec<u64> {
        let mut out = vec![e.0.to_bits()];
        if let Some(m) = &e.1 {
            out.push(m.total.to_bits());
            out.push(m.residual.to_bits());
            for v in m.first.iter().chain(&m.cross).chain(&m.second) {
                out.push(v.to_bits());
            }
        }
        out
    }

    /// The blocked pass of every column count has the bits of the row-by-row
    /// pass, in both families, with and without the moments, on row counts that
    /// are and are not a multiple of the block, with zero weights, signed zeros
    /// and a non-finite value.
    #[test]
    fn the_blocked_pass_has_the_bits_of_the_row_pass() {
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for p in 1..=COVARIANCE_MAX_COLUMNS {
            for n in [1, 3, 8, 9, 37] {
                let mut x = Mat::from_fn(n, p, |_, _| next() * 4.0 - 2.0);
                for i in (0..n).step_by(4) {
                    x[(i, p - 1)] = -0.0;
                }
                if n > 5 {
                    x[(5, 0)] = f64::INFINITY;
                }
                let y: Vec<f64> = (0..n).map(|_| f64::from(u8::from(next() < 0.4))).collect();
                let prior: Vec<f64> = (0..n)
                    .map(|i| if i % 6 == 2 { 0.0 } else { 0.5 + next() })
                    .collect();
                let offset: Vec<f64> = (0..n).map(|_| next() - 0.5).collect();
                let u: Vec<f64> = (0..p).map(|_| next() - 0.5).collect();
                for binomial in [true, false] {
                    for transposed in [false, true] {
                        let backing = Mat::from_fn(p, n, |j, i| x[(i, j)]);
                        let view = if transposed {
                            backing.as_ref().transpose()
                        } else {
                            x.as_ref()
                        };
                        let covariance = Covariance {
                            x: view,
                            n,
                            p,
                            n_inv: 1.0 / n as f64,
                            y: &y,
                            prior: &prior,
                            offset: &offset,
                            l1: vec![0.0; p],
                            l2: vec![0.0; p],
                            binomial,
                            clip: 1e-5,
                            intercept: None,
                            shift: (0..p).map(|j| 0.1 * j as f64).collect(),
                            copy: contiguous_copy(view),
                        };
                        for want in [true, false] {
                            let (mut eta_a, mut fit_a) = (vec![0.0; n], vec![0.0; n]);
                            let (mut eta_b, mut fit_b) = (vec![0.0; n], vec![0.0; n]);
                            let rows = covariance.pass_rows(&u, want, &mut eta_a, &mut fit_a);
                            let blocked = covariance.pass(&u, want, &mut eta_b, &mut fit_b);
                            let label = format!("p {p} n {n} binomial {binomial} want {want}");
                            assert_eq!(moment_bits(&rows), moment_bits(&blocked), "{label}");
                            let bits =
                                |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                            assert_eq!(bits(&eta_a), bits(&eta_b), "{label}");
                            assert_eq!(bits(&fit_a), bits(&fit_b), "{label}");
                        }
                    }
                }
            }
        }
    }
}
