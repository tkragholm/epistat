//! Multinomial logistic regression, the generalised propensity score model.
//!
//! [`Multinom::fit`] fits the model of R's `nnet::multinom()` without a
//! penalty from a table: the classes are read from the outcome column and
//! numbered in the specification's class order, whose first class is the
//! baseline. [`Multinom::fit_data`] fits the same model to a built design.
//! With classes $0, \dots, K - 1$, class 0 is the baseline, and the
//! probability of class $k$ for a row $x$ is
//!
//! $$
//! \Pr(k \mid x) = \frac{\exp(x^\top b_k)}{1 + \sum_{l=1}^{K-1} \exp(x^\top b_l)}, \quad k \ge 1,
//! \qquad
//! \Pr(0 \mid x) = \frac{1}{1 + \sum_{l=1}^{K-1} \exp(x^\top b_l)},
//! $$
//!
//! with one coefficient vector $b_k$ of length $p$ for each class but the
//! baseline, and $b_0 = 0$. The estimand is $b_k$, the log of the odds of
//! class $k$ against the baseline per unit of each covariate. The
//! log-likelihood with case weights $w_i$ is
//!
//! $$
//! \ell(b) = \sum_i w_i \Big(x_i^\top b_{y_i} - \log\Big(1 + \sum_{l=1}^{K-1} \exp(x_i^\top b_l)\Big)\Big).
//! $$
//!
//! It is concave, with gradient
//! $\sum_i w_i (\mathbf{1}(y_i = k) - \Pr(k \mid x_i)) x_i$ in block $k$ and
//! Hessian blocks
//! $-\sum_i w_i \Pr(k \mid x_i) (\mathbf{1}(k = l) - \Pr(l \mid x_i)) x_i x_i^\top$.
//! The covariance of $\hat b$ is the inverse of the information, the negative
//! Hessian at $\hat b$, as `summary()` of `nnet::multinom()` reports.
//!
//! # Algorithm
//!
//! Newton's method from $b = 0$, which solves the score equations with the
//! exact Hessian. A step that lowers the log-likelihood is halved, at most 30
//! times. The Hessian is factorised by Cholesky through `epistat_linalg`, so
//! a design that is collinear, or a class with no rows, is an error and not a
//! repaired fit. The fit has converged when the largest step is at most
//! $\text{tolerance} \cdot (1 + \max_j \lvert b_j \rvert)$, or when no
//! halved step keeps the log-likelihood from falling and the Newton step is
//! at most $\sqrt{\epsilon} (1 + \max_j \lvert b_j \rvert)$, with $\epsilon$
//! the machine epsilon. `nnet::multinom()` instead runs BFGS to a relative
//! change of $10^{-8}$ in its criterion, which stops with coefficients about
//! $10^{-4}$ from the maximum, so a comparison with its
//! default fit is limited by R's stopping rule and not by ours. The test runs
//! R with `reltol = 1e-14` to compare at the precision of the arithmetic.
//!
//! With complete or quasi-complete separation the likelihood has no maximum.
//! The Hessian then becomes singular and the fit is [`Error::Singular`], or
//! the iteration stops at its limit with
//! [`MultinomFit::converged`] false and [`MultinomFit::fitted_at_boundary`]
//! true, which is the case when a fitted probability lies within ten machine
//! epsilons of 0 or 1. Such a fit records both non-convergence and
//! separation in its diagnostics and is refused unless the specification's
//! policy accepts both; a fit that stopped at its limit without a fitted
//! probability at the boundary records non-convergence alone.
//!
//! Sums run over the rows in order, so results do not depend on the number of
//! threads.
//!
//! The fit is checked against `nnet::multinom()` 7.3-21: coefficients,
//! fitted probabilities, residual deviance and the standard errors of
//! `summary()`.
//!
//! # References
//!
//! 1. Venables WN, Ripley BD. Modern Applied Statistics with S. 4th ed. New
//!    York: Springer; 2002. The `nnet` function `multinom`.

use std::ops::Range;

use epistat_core::role::Role;
use epistat_core::{
    CaseWeights, CodeOrder, Covariance, Diagnostics, Estimator, FitError, FitPolicy, InputError,
    Level, Missing, Table, WeightKind, Weights,
};
use epistat_kernels::math;
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{Attempt, Factor, Mat, MatRef, Method};
use rayon::prelude::*;

use crate::bind::{self, Roles, Settle, settle};
use crate::{Error, MultinomData};

epistat_core::spec! {
    /// A multinomial logit, as `nnet::multinom`: the column of the classes
    /// and of the weights by name, the terms, and the controls of the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Multinom {
        optional {
            /// The covariates, built into the design.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// The largest Newton step, relative to $1 + \max_j |b_j|$, at
            /// which the fit has converged.
            tolerance / get_tolerance: f64 = 1e-10, r _;
            /// The most Newton iterations.
            max_iterations / get_max_iterations: usize = 100, r "maxit";
            /// What the fit accepts of a result it flags: non-convergence and
            /// separation are refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the classes are numbered; the first is the
            /// baseline. A factor's levels keep their order, as R's first
            /// level is the baseline.
            class_order / get_class_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the classes: integers, text or a factor.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the prior weights.
            weights / get_weights: Weights as into, r "weights";
        }
    }
}

impl Default for Multinom {
    fn default() -> Self {
        Self::new()
    }
}

settle!(MultinomFit);

/// A fitted multinomial logit.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct MultinomFit {
    classes: usize,
    columns: usize,
    coefficients: Vec<f64>,
    probabilities: Vec<f64>,
    log_likelihood: f64,
    deviance: f64,
    covariance: Covariance,
    iterations: usize,
    converged: bool,
    fitted_at_boundary: bool,
    pub(crate) names: Vec<String>,
    pub(crate) labels: Option<Vec<String>>,
    pub(crate) diagnostics: Diagnostics,
    pub(crate) level: Level,
}

impl MultinomFit {
    /// The number of classes $K$.
    #[must_use]
    pub const fn classes(&self) -> usize {
        self.classes
    }

    /// The number of columns of the design.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The coefficients $b_1, \dots, b_{K-1}$ of the classes after the
    /// baseline, class by class, $(K - 1) p$ values.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The fitted probabilities, row by row, $n K$ values.
    #[must_use]
    pub fn probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// The log-likelihood at the fit.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The residual deviance, $-2$ times the log-likelihood, as `nnet` reports.
    #[must_use]
    pub const fn deviance(&self) -> f64 {
        self.deviance
    }

    /// The covariance of the coefficients, the inverse of the information,
    /// $(K - 1) p$ square in the order of `coefficients`.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The number of Newton iterations.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the largest step fell below the tolerance.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// The fitted probabilities, $n K$ values, taken out of the fit
    /// without a copy.
    #[must_use]
    pub fn into_probabilities(self) -> Vec<f64> {
        self.probabilities
    }

    /// Whether a fitted probability lies within ten machine epsilons of 0 or
    /// 1, which marks separation.
    #[must_use]
    pub const fn fitted_at_boundary(&self) -> bool {
        self.fitted_at_boundary
    }
}

impl MultinomFit {
    /// The labels of the classes in the order of their numbers, the
    /// baseline first, for a fit from a table; `None` for a fit made by
    /// [`fit_data`](Multinom::fit_data), whose classes are their numbers.
    #[must_use]
    pub fn class_labels(&self) -> Option<&[String]> {
        self.labels.as_deref()
    }

    /// The coefficient of column `j` for class `k`, with `k` in
    /// `1..classes`; `None` for the baseline class 0 or outside the model.
    #[must_use]
    pub fn coefficient(&self, class: usize, column: usize) -> Option<f64> {
        if class == 0 || class >= self.classes || column >= self.columns {
            return None;
        }
        Some(self.coefficients[(class - 1) * self.columns + column])
    }

    /// The fitted probabilities of row `i`, one per class; `None` for a row
    /// outside the fit.
    #[must_use]
    pub fn row_probabilities(&self, row: usize) -> Option<&[f64]> {
        self.probabilities
            .get(row * self.classes..(row + 1) * self.classes)
    }

    /// The standard errors of the coefficients, in the order of
    /// `coefficients`, `None` for a negative variance.
    #[must_use]
    pub fn standard_errors(&self) -> Vec<Option<f64>> {
        self.covariance.standard_errors()
    }

    /// The log of the odds of class `class` against the baseline for a row of
    /// covariates, $x^\top b_k$ for $k$ = `class` in `1..classes`; `None` for the
    /// baseline class 0 or another class outside the model, or a row whose
    /// length is not the number of columns.
    #[must_use]
    pub fn linear_predictor(&self, class: usize, x: &[f64]) -> Option<f64> {
        if class == 0 || class >= self.classes || x.len() != self.columns {
            return None;
        }
        let b = &self.coefficients[(class - 1) * self.columns..class * self.columns];
        let mut s = 0.0;
        for (xi, bi) in x.iter().zip(b) {
            s += xi * bi;
        }
        Some(s)
    }
}

impl Multinom {
    /// Fits the model to `data`: the classes read from the outcome column,
    /// numbered in the specification's class order, the prior weights from
    /// the weights column, and the design built from the terms. Coefficients
    /// are named `{class}:{column}` by the class labels and the design's
    /// names.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or the
    /// classes are separated and the policy does not accept it;
    /// [`FitError::Failed`] with [`Error::Input`] for an outcome role that
    /// is not set, a column that is missing, of the wrong kind or null;
    /// [`Error::Unsupported`] for frequency or sampling weights;
    /// [`Error::Design`] when the design cannot be built; and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<MultinomFit, FitError<MultinomFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<MultinomFit, FitError<MultinomFit, Error>> {
        let name = self
            .outcome
            .as_deref()
            .ok_or(Error::from(InputError::RoleNotSet { role: "outcome" }))?;
        let roles = Roles {
            outcome: Some(name),
            weights: self.weights.as_ref(),
            offset: None,
            exposure: None,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            terms: &self.terms,
            intercept: self.intercept,
        };
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let (data, counts) = (kept.table(data), kept.counts(counts));
        let classes = Role::new("outcome", name)
            .code(data, self.class_order)
            .map_err(Error::from)?;
        let bound = bind::covariates(&roles, data, counts)?;
        // Resample counts multiply prior weights and give the same
        // likelihood, so they enter as prior weights.
        let kind = match (counts, self.weights.as_ref()) {
            (Some(_), None) => WeightKind::Prior,
            _ => bound.weight_kind,
        };
        let y: Vec<usize> = classes
            .codes()
            .values()
            .iter()
            .map(|&code| code as usize)
            .collect();
        let names = bound.names();
        let mut builder =
            MultinomData::builder(bound.design.x(), &y, classes.n_codes()).names(&names);
        if let Some(weights) = bound.weights() {
            builder = builder.weights(CaseWeights::of_kind(weights, kind).map_err(Error::from)?);
        }
        let labels: Vec<String> = (0..classes.n_codes())
            .map(|code| {
                let code = u32::try_from(code).expect("a class code is a u32");
                classes
                    .label(code)
                    .map_or_else(String::new, |label| label.to_string())
            })
            .collect();
        bind::finish(self.fit_data(&builder.build()?), |mut fit| {
            fit.labels = Some(labels);
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model to the class labels of `data` on the columns of its
    /// design, which holds the intercept if the model has one, the engine of
    /// [`fit`](Self::fit); the specification's roles and terms are not read.
    /// Case weights are 1 when the data have none; rows of weight 0 do not
    /// enter.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or the
    /// classes are separated and the policy does not accept it.
    /// [`FitError::Failed`] with [`Error::Input`] for a tolerance that is
    /// not positive and finite, [`Error::EmptyClass`] for a class without a
    /// row of positive weight, [`Error::Singular`] for a collinear design
    /// or covariates that separate the classes so that the information is
    /// singular, and [`Error::Solve`] when
    /// a Newton step cannot be solved.
    pub fn fit_data(
        &self,
        data: &MultinomData<'_>,
    ) -> Result<MultinomFit, FitError<MultinomFit, Error>> {
        let mut fit = self.fit_unchecked(data)?;
        fit.level = self.level;
        if !fit.converged && fit.fitted_at_boundary {
            fit.diagnostics = core::mem::take(&mut fit.diagnostics).with_separation(Vec::new());
        }
        fit.settle(self.policy)
    }

    /// The fit of [`fit_data`](Self::fit_data) before the policy is applied.
    fn fit_unchecked(&self, data: &MultinomData<'_>) -> Result<MultinomFit, Error> {
        let (x, y, classes) = (data.x(), data.y(), data.classes());
        let (n, p) = (x.nrows(), x.ncols());
        let ones = vec![1.0; n];
        let w = data.weights().unwrap_or(&ones);
        crate::error::tolerance("tolerance", self.tolerance)?;
        for class in 0..classes {
            if !(0..n).any(|i| y[i] == class && w[i] > 0.0) {
                return Err(Error::EmptyClass { class });
            }
        }

        let q = (classes - 1) * p;
        let mut beta = vec![0.0; q];
        let (mut loglik, mut probs) = evaluate(x, y, w, classes, &beta);
        let mut converged = false;
        let mut iterations = 0;
        for iteration in 1..=self.max_iterations {
            iterations = iteration;
            let (gradient, hessian) = derivatives(x, y, w, classes, &probs);
            let factor = Factor::new(hessian.as_ref(), &[Attempt::plain(Method::Cholesky)])
                .map_err(|_| Error::Singular)?;
            let rhs = Mat::from_fn(q, 1, |i, _| gradient[i]);
            let step = factor.solve(rhs.as_ref())?;
            let mut scale = 1.0;
            let mut accepted = None;
            for _ in 0..30 {
                let trial: Vec<f64> = (0..q).map(|i| beta[i] + scale * step[(i, 0)]).collect();
                let (l, pr) = evaluate(x, y, w, classes, &trial);
                if l.is_finite() && l >= loglik {
                    accepted = Some((trial, l, pr));
                    break;
                }
                scale /= 2.0;
            }
            let Some((trial, l, pr)) = accepted else {
                // No ascent along the step, even halved 30 times. That is the
                // maximum to rounding only when the full Newton step is itself
                // negligible, at the square root of the machine epsilon
                // relative to the coefficients, where the gain in the
                // log-likelihood is below the rounding error of the sum.
                let largest_step = (0..q).map(|i| step[(i, 0)].abs()).fold(0.0_f64, f64::max);
                let largest_beta = beta.iter().map(|b| b.abs()).fold(0.0_f64, f64::max);
                converged = largest_step <= f64::EPSILON.sqrt() * (1.0 + largest_beta);
                break;
            };
            let mut largest_step = 0.0_f64;
            let mut largest_beta = 0.0_f64;
            for i in 0..q {
                largest_step = largest_step.max((trial[i] - beta[i]).abs());
                largest_beta = largest_beta.max(trial[i].abs());
            }
            beta = trial;
            loglik = l;
            probs = pr;
            if largest_step <= self.tolerance * (1.0 + largest_beta) {
                converged = true;
                break;
            }
        }
        // The information at the final coefficients.
        let (_, hessian) = derivatives(x, y, w, classes, &probs);
        let covariance = Factor::new(hessian.as_ref(), &[Attempt::plain(Method::Cholesky)])
            .map_err(|_| Error::Singular)?
            .solve(Mat::<f64>::identity(q, q).as_ref())?;
        let values = (0..q * q)
            .map(|k| Some(covariance[(k / q, k % q)]))
            .collect();
        let covariance = crate::fit::covariance(q, values)?;
        let boundary = at_boundary(&probs);
        let rows_at_boundary = probs.chunks(classes).filter(|row| at_boundary(row)).count();
        Ok(MultinomFit {
            classes,
            columns: p,
            coefficients: beta,
            probabilities: probs,
            log_likelihood: loglik,
            deviance: -2.0 * loglik,
            covariance,
            iterations,
            converged,
            fitted_at_boundary: boundary,
            names: crate::tidy::names_of(data.names(), p),
            labels: None,
            diagnostics: crate::fitted::iterative(converged, iterations)
                .with_fitted_at_boundary(rows_at_boundary),
            level: Level::P95,
        })
    }
}

impl Estimator for Multinom {
    type Fit = MultinomFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<MultinomFit, FitError<MultinomFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<MultinomFit, FitError<MultinomFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

fn at_boundary(probs: &[f64]) -> bool {
    probs
        .iter()
        .any(|&v| v < 10.0 * f64::EPSILON || v > 1.0 - 10.0 * f64::EPSILON)
}

/// Rows from which the per-row work runs in parallel.
const PARALLEL_FROM: usize = 2048;

/// The log-likelihood and the fitted probabilities at `beta`.
///
/// The probabilities and each row's term are computed row by row, in
/// parallel for many rows, and the terms are added in the order of the rows.
fn evaluate(
    x: MatRef<'_, f64>,
    y: &[usize],
    w: &[f64],
    classes: usize,
    beta: &[f64],
) -> (f64, Vec<f64>) {
    let n = x.nrows();
    let p = x.ncols();
    let mut probs = vec![0.0; n * classes];
    let mut terms = vec![0.0; n];
    let row = |eta: &mut Vec<f64>, i: usize, probs: &mut [f64], term: &mut f64| {
        let mut top = 0.0_f64;
        for k in 1..classes {
            let mut s = 0.0;
            for j in 0..p {
                s += x[(i, j)] * beta[(k - 1) * p + j];
            }
            eta[k] = s;
            top = top.max(s);
        }
        eta[0] = 0.0;
        let mut sum = 0.0;
        for e in eta.iter() {
            sum += math::exp(e - top);
        }
        let log_sum = top + math::ln(sum);
        for k in 0..classes {
            probs[k] = math::exp(eta[k] - log_sum);
        }
        *term = w[i] * (eta[y[i]] - log_sum);
    };
    if n >= PARALLEL_FROM {
        probs
            .par_chunks_mut(classes)
            .zip(terms.par_iter_mut())
            .enumerate()
            .for_each_init(
                || vec![0.0; classes],
                |eta, (i, (probs, term))| row(eta, i, probs, term),
            );
    } else {
        let mut eta = vec![0.0; classes];
        for (i, (probs, term)) in probs.chunks_mut(classes).zip(&mut terms).enumerate() {
            row(&mut eta, i, probs, term);
        }
    }
    let mut loglik = 0.0;
    for term in terms {
        loglik += term;
    }
    (loglik, probs)
}

/// One pass over the rows of [`derivatives`]: the gradient of class `k`, or
/// the entries of the information in rows $(k - 1) p + a$ for $a$ in
/// `columns` and columns $(l - 1) p + b$ for every $b$.
#[derive(Clone)]
enum Pass {
    Gradient {
        k: usize,
    },
    Information {
        k: usize,
        l: usize,
        columns: Range<usize>,
    },
}

/// The gradient of the log-likelihood and the negative Hessian, which is the
/// information, at the fitted probabilities `probs`.
///
/// Every entry is a sum over the rows with nonzero weight, taken in the order
/// of the rows. The entries are formed in passes over the rows, each of which
/// adds one row's terms to a set of entries side by side before it reads the
/// next row, and the passes run in parallel. Each entry's sum is the same
/// whichever pass forms it, so the result does not depend on the number of
/// threads.
fn derivatives(
    x: MatRef<'_, f64>,
    y: &[usize],
    w: &[f64],
    classes: usize,
    probs: &[f64],
) -> (Vec<f64>, Mat<f64>) {
    let (n, p) = (x.nrows(), x.ncols());
    let q = (classes - 1) * p;
    let active: Vec<usize> = (0..n).filter(|&i| w[i] != 0.0).collect();
    let in_parallel = n >= PARALLEL_FROM;

    // The rows of a block of the information are split so that there are a
    // few passes per thread; how they are split changes no sum.
    let blocks = classes * (classes - 1) / 2;
    let threads = if in_parallel {
        rayon::current_num_threads()
    } else {
        1
    };
    let per_pass = (blocks * p).div_ceil(2 * threads).clamp(1, p.max(1));
    let mut passes: Vec<Pass> = (1..classes).map(|k| Pass::Gradient { k }).collect();
    for k in 1..classes {
        for l in 1..=k {
            for start in (0..p).step_by(per_pass) {
                passes.push(Pass::Information {
                    k,
                    l,
                    columns: start..(start + per_pass).min(p),
                });
            }
        }
    }

    // Each pass holds a row of the design and the sums of its entries, row
    // by row of the information, in its own stretch of one buffer. The
    // stretches are padded by a cache line, so that passes on different
    // threads never write to the same line.
    let stride = ((per_pass + 1) * p).next_multiple_of(8) + 8;
    let mut work = vec![0.0; passes.len() * stride];
    let run = |pass: &Pass, work: &mut [f64]| {
        let (row, sums) = work.split_at_mut(p);
        match *pass {
            Pass::Gradient { k } => {
                for &i in &active {
                    let r = w[i] * (f64::from(u8::from(y[i] == k)) - probs[i * classes + k]);
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = x[(i, j)];
                    }
                    for (sum, v) in sums.iter_mut().zip(&*row) {
                        *sum += r * v;
                    }
                }
            }
            Pass::Information { k, l, ref columns } => {
                for &i in &active {
                    let pi = &probs[i * classes..(i + 1) * classes];
                    let delta = if k == l { pi[k] } else { 0.0 };
                    let c = w[i] * (delta - pi[k] * pi[l]);
                    for (j, v) in row.iter_mut().enumerate() {
                        *v = x[(i, j)];
                    }
                    for (a, sums) in columns.clone().zip(sums.chunks_exact_mut(p)) {
                        let ca = c * row[a];
                        for (sum, v) in sums.iter_mut().zip(&*row) {
                            *sum += ca * v;
                        }
                    }
                }
            }
        }
    };
    if in_parallel {
        passes
            .par_iter()
            .zip(work.par_chunks_mut(stride))
            .for_each(|(pass, work)| run(pass, work));
    } else {
        for (pass, work) in passes.iter().zip(work.chunks_mut(stride)) {
            run(pass, work);
        }
    }

    let mut gradient = vec![0.0; q];
    let mut information = Mat::<f64>::zeros(q, q);
    for (pass, work) in passes.iter().zip(work.chunks(stride)) {
        let sums = &work[p..];
        match pass {
            Pass::Gradient { k } => {
                gradient[(k - 1) * p..k * p].copy_from_slice(&sums[..p]);
            }
            Pass::Information { k, l, columns } => {
                for (a, sums) in columns.clone().zip(sums.chunks_exact(p)) {
                    for (b, &value) in sums.iter().enumerate() {
                        information[((k - 1) * p + a, (l - 1) * p + b)] = value;
                    }
                }
            }
        }
    }
    // Mirror the lower block triangle into the upper.
    for k in 1..classes {
        for l in 1..k {
            for a in 0..p {
                for b in 0..p {
                    information[((l - 1) * p + b, (k - 1) * p + a)] =
                        information[((k - 1) * p + a, (l - 1) * p + b)];
                }
            }
        }
    }
    (gradient, information)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn evaluate_reference(
        x: MatRef<'_, f64>,
        y: &[usize],
        w: &[f64],
        classes: usize,
        beta: &[f64],
    ) -> (f64, Vec<f64>) {
        let (n, p) = (x.nrows(), x.ncols());
        let mut probs = vec![0.0; n * classes];
        let mut loglik = 0.0;
        let mut eta = vec![0.0; classes];
        for i in 0..n {
            let mut top = 0.0_f64;
            for k in 1..classes {
                let mut s = 0.0;
                for j in 0..p {
                    s += x[(i, j)] * beta[(k - 1) * p + j];
                }
                eta[k] = s;
                top = top.max(s);
            }
            eta[0] = 0.0;
            let mut sum = 0.0;
            for e in &eta {
                sum += math::exp(e - top);
            }
            let log_sum = top + math::ln(sum);
            for k in 0..classes {
                probs[i * classes + k] = math::exp(eta[k] - log_sum);
            }
            loglik += w[i] * (eta[y[i]] - log_sum);
        }
        (loglik, probs)
    }

    fn derivatives_reference(
        x: MatRef<'_, f64>,
        y: &[usize],
        w: &[f64],
        classes: usize,
        probs: &[f64],
    ) -> (Vec<f64>, Mat<f64>) {
        let (n, p) = (x.nrows(), x.ncols());
        let q = (classes - 1) * p;
        let mut gradient = vec![0.0; q];
        let mut information = Mat::<f64>::zeros(q, q);
        for i in 0..n {
            if w[i] == 0.0 {
                continue;
            }
            let pi = &probs[i * classes..(i + 1) * classes];
            for k in 1..classes {
                let r = w[i] * (f64::from(u8::from(y[i] == k)) - pi[k]);
                for j in 0..p {
                    gradient[(k - 1) * p + j] += r * x[(i, j)];
                }
                for l in 1..=k {
                    let delta = if k == l { pi[k] } else { 0.0 };
                    let c = w[i] * (delta - pi[k] * pi[l]);
                    for a in 0..p {
                        let ca = c * x[(i, a)];
                        for b in 0..p {
                            information[((k - 1) * p + a, (l - 1) * p + b)] += ca * x[(i, b)];
                        }
                    }
                }
            }
        }
        // Mirror the lower block triangle into the upper.
        for k in 1..classes {
            for l in 1..k {
                for a in 0..p {
                    for b in 0..p {
                        information[((l - 1) * p + b, (k - 1) * p + a)] =
                            information[((k - 1) * p + a, (l - 1) * p + b)];
                    }
                }
            }
        }
        (gradient, information)
    }

    /// The gradient and the information as they were formed one entry at a
    /// time, each entry a pass over the rows of its own.
    ///
    /// Every entry is a sum over the rows with nonzero weight, taken in the order
    /// of the rows, and the entries are computed in parallel, so the result does
    /// not depend on the number of threads.
    fn derivatives_by_entry(
        x: MatRef<'_, f64>,
        y: &[usize],
        w: &[f64],
        classes: usize,
        probs: &[f64],
    ) -> (Vec<f64>, Mat<f64>) {
        let (n, p) = (x.nrows(), x.ncols());
        let q = (classes - 1) * p;
        let active: Vec<usize> = (0..n).filter(|&i| w[i] != 0.0).collect();
        let in_parallel = n >= PARALLEL_FROM;

        let gradient_entry = |entry: usize| {
            let (k, j) = (entry / p + 1, entry % p);
            let mut sum = 0.0;
            for &i in &active {
                let r = w[i] * (f64::from(u8::from(y[i] == k)) - probs[i * classes + k]);
                sum += r * x[(i, j)];
            }
            sum
        };
        // The entry in row `(k - 1) p + a` and column `(l - 1) p + b` of the lower
        // block triangle, `l <= k`.
        let information_entry = |(k, l, a, b): (usize, usize, usize, usize)| {
            let mut sum = 0.0;
            for &i in &active {
                let pi = &probs[i * classes..(i + 1) * classes];
                let delta = if k == l { pi[k] } else { 0.0 };
                let c = w[i] * (delta - pi[k] * pi[l]);
                let ca = c * x[(i, a)];
                sum += ca * x[(i, b)];
            }
            sum
        };
        let entries: Vec<(usize, usize, usize, usize)> = (1..classes)
            .flat_map(|k| (1..=k).map(move |l| (k, l)))
            .flat_map(|(k, l)| (0..p).flat_map(move |a| (0..p).map(move |b| (k, l, a, b))))
            .collect();
        let (gradient, lower): (Vec<f64>, Vec<f64>) = if in_parallel {
            (
                (0..q).into_par_iter().map(gradient_entry).collect(),
                entries.par_iter().copied().map(information_entry).collect(),
            )
        } else {
            (
                (0..q).map(gradient_entry).collect(),
                entries.iter().copied().map(information_entry).collect(),
            )
        };
        let mut information = Mat::<f64>::zeros(q, q);
        for (&(k, l, a, b), value) in entries.iter().zip(lower) {
            information[((k - 1) * p + a, (l - 1) * p + b)] = value;
        }
        // Mirror the lower block triangle into the upper.
        for k in 1..classes {
            for l in 1..k {
                for a in 0..p {
                    for b in 0..p {
                        information[((l - 1) * p + b, (k - 1) * p + a)] =
                            information[((k - 1) * p + a, (l - 1) * p + b)];
                    }
                }
            }
        }
        (gradient, information)
    }

    /// A small deterministic generator.
    struct Lcg(u64);

    impl Lcg {
        fn unit(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn below(&mut self, bound: usize) -> usize {
            self.unit();
            usize::try_from((self.0 >> 33) % u64::try_from(bound).unwrap()).unwrap()
        }
    }

    /// The log-likelihood, probabilities, gradient and information equal those
    /// of the sequential reference and of the entry-by-entry sums bit for bit,
    /// with zero weights, for row counts below and above the one where the
    /// work runs in parallel, on 1 and 4 threads.
    #[test]
    fn parallel_evaluation_equals_the_sequential_reference() {
        let same = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(u, v)| u.to_bits() == v.to_bits());
        for (n, classes, p) in [
            (50, 3, 3),
            (5000, 3, 3),
            (4096, 4, 2),
            (2500, 2, 4),
            (3001, 5, 7),
            (2049, 3, 1),
        ] {
            let mut rng = Lcg(7 + n as u64);
            let x = Mat::from_fn(n, p, |i, j| {
                if j == 0 {
                    1.0
                } else {
                    rng.unit() * 2.0 - 1.0 + 0.01 * i as f64 % 1.0
                }
            });
            let y: Vec<usize> = (0..n).map(|_| rng.below(classes)).collect();
            let w: Vec<f64> = (0..n)
                .map(|i| if i % 11 == 0 { 0.0 } else { 0.3 + rng.unit() })
                .collect();
            let beta: Vec<f64> = (0..(classes - 1) * p).map(|_| rng.unit() - 0.5).collect();
            let (loglik, probs) = evaluate(x.as_ref(), &y, &w, classes, &beta);
            let (loglik_ref, probs_ref) = evaluate_reference(x.as_ref(), &y, &w, classes, &beta);
            assert_eq!(
                loglik.to_bits(),
                loglik_ref.to_bits(),
                "log-likelihood, n {n}"
            );
            assert!(same(&probs, &probs_ref));
            let (gradient_ref, information_ref) =
                derivatives_reference(x.as_ref(), &y, &w, classes, &probs);
            let (gradient_entry, information_entry) =
                derivatives_by_entry(x.as_ref(), &y, &w, classes, &probs);
            assert!(same(&gradient_entry, &gradient_ref));
            let runs = epistat_testkit::on_threads(&[1, 4], || {
                derivatives(x.as_ref(), &y, &w, classes, &probs)
            });
            let q = (classes - 1) * p;
            for (threads, (gradient, information)) in [1, 4].into_iter().zip(runs) {
                assert!(
                    same(&gradient, &gradient_ref),
                    "gradient, n {n}, {threads} threads"
                );
                for r in 0..q {
                    for c in 0..q {
                        for expected in [information_ref[(r, c)], information_entry[(r, c)]] {
                            assert_eq!(
                                information[(r, c)].to_bits(),
                                expected.to_bits(),
                                "information ({r}, {c}), n {n}, {threads} threads"
                            );
                        }
                    }
                }
            }
        }
    }

    /// A fit on 5000 rows is the same on pools of 1, 2, 4 and 12 threads.
    #[test]
    fn fit_is_the_same_on_every_pool_size() {
        let mut rng = Lcg(3);
        let n = 5000;
        let x = Mat::from_fn(
            n,
            3,
            |_, j| if j == 0 { 1.0 } else { rng.unit() * 2.0 - 1.0 },
        );
        let y: Vec<usize> = (0..n).map(|_| rng.below(3)).collect();
        epistat_testkit::assert_same_on_pools(&[1, 2, 4, 12], || {
            let data = MultinomData::builder(x.as_ref(), &y, 3).build().unwrap();
            let fit = Multinom::default().fit_data(&data).unwrap();
            fit.coefficients
                .into_iter()
                .chain(fit.probabilities)
                .collect()
        });
    }
}
