//! The super learner: a library of prediction models combined by the weights
//! that minimise their cross-validated risk, as the R package `SuperLearner`
//! fits it, for the outcome and propensity models of the doubly robust
//! estimators.
//!
//! # What it estimates
//!
//! The regression $\mathbb{E}[Y \mid X = x]$ of a binary or continuous outcome. Each
//! learner of the library is a way of fitting it, from the mean to a flexible
//! model. The super learner of van der Laan, Polley and Hubbard (2007) weighs
//! them by their performance on rows they were not fitted to, and its risk
//! is asymptotically that of the best convex combination of the library (the
//! oracle inequality), so that the analyst does not have to pick one model in
//! advance. [`engine::cross_fit`](crate::engine::cross_fit) uses a learner, a super learner or one model,
//! for the cross-fitted predictions that [`crate::aipw::Aipw::fit_predictions`] and
//! [`crate::tmle::Tmle::fit_predictions`] take.
//!
//! # Algorithm
//!
//! A learner is anything that fits on rows and predicts on rows, the
//! [`Learner`] and [`Predictor`] traits. The rows are divided into $V$ folds
//! ([`FoldAssignment`]). For each learner $k$ and fold $v$ the learner is fitted to the
//! rows outside $v$ and predicts the rows in $v$, which gives the matrix of
//! cross-validated predictions $Z$, one column per learner. With case weights
//! $w$, the risk of learner $k$ is
//! $\mathrm{risk}_ k = \sum_i w_i L(y_i, Z_{ik}) / \sum_i w_i$. For least
//! squares
//!
//! $$
//! L(y, z) = (y - z)^2, \qquad
//! b = \operatorname{argmin}_ {b \ge 0} \sum_i w_i \Bigl(y_i - \sum_k Z_{ik} b_k\Bigr)^2,
//! $$
//!
//! for the log-likelihood
//!
//! $$
//! \begin{aligned}
//! L(y, z) &= -\bigl(y \log z + (1 - y) \log(1 - z)\bigr), \cr
//! G_{ik} &= \operatorname{logit}\bigl(\min(\max(Z_{ik}, t), 1 - t)\bigr), \cr
//! b &= \operatorname{argmin}_ {b \ge 0} \textstyle\sum_i w_i L\bigl(y_i, \operatorname{expit}(\sum_k G_{ik} b_k)\bigr),
//! \end{aligned}
//! $$
//!
//! and in both $\alpha = b / \sum_k b_k$, with $t$ the bound
//! [`SuperLearner::trim`], `SuperLearner`'s `trimLogit`. The learners are then
//! fitted to every row, $f_k$, and the super learner predicts at $x$
//! $\sum_k \alpha_k f_k(x)$ for least squares and
//! $\operatorname{expit}\bigl(\sum_k \alpha_k \operatorname{logit}(\min(\max(f_k(x), t), 1 - t))\bigr)$
//! for the log-likelihood.
//!
//! These are `SuperLearner`'s `method.NNLS` and `method.NNloglik`. The
//! scaling of $b$ to sum to 1 is theirs too: for least squares it makes the
//! prediction a convex combination of the learners' predictions; for the
//! log-likelihood the scaled coefficients no longer minimise the loss unless
//! $b$ already sums to 1, and they are kept for agreement with `SuperLearner`.
//! The default is the least squares for a continuous outcome and the
//! log-likelihood for a binary one ([`Combination`]).
//!
//! The least squares are solved by the active-set method of Lawson and
//! Hanson (1974), R's `nnls`, which ends at the exact solution after finitely
//! many changes of the set of positive coefficients; each solve on that set is
//! a QR factorisation with column pivoting. The log-likelihood is minimised
//! from $b = 0$, `SuperLearner`'s start, by Newton's method: each step solves
//! the weighted non-negative least squares of the working response,
//!
//! $$
//! b^{\prime} = \operatorname{argmin}_ {b \ge 0} \sum_i w_i p_i (1 - p_i) \Bigl(\eta_i + \frac{y_i - p_i}{p_i (1 - p_i)} - \sum_k G_{ik} b_k\Bigr)^2,
//! $$
//!
//! with $\eta = G b$ and $p = \operatorname{expit}(\eta)$, and the step to
//! $b^{\prime}$ is halved until the loss does not rise. It stops when a step
//! moves no coefficient by more than
//! $10^{-12} \max(1, \max_k \lvert b_k \rvert)$. `SuperLearner` uses `optim`'s
//! L-BFGS-B with its default tolerance, whose solution is within about
//! $10^{-5}$ of the minimiser.
//!
//! # Folds
//!
//! [`FoldAssignment::Seeded`] deals the rows to the folds in a random order from a
//! seed ([`draw_folds`]), the rows with outcome 0 first and then the rows
//! with outcome 1 for a binary outcome, so that every fold holds its share of
//! each, as `SuperLearner`'s `stratifyCV = TRUE`. With
//! [`LearnerData::cluster`] the clusters are dealt whole, so that no cluster
//! is both fitted and predicted in one fold. [`FoldAssignment::Given`] takes the folds
//! of the caller, `SuperLearner`'s `validRows`.
//!
//! # Threads
//!
//! The folds are fitted in parallel, each fold's learners in the order of the
//! library, and the learners on every row in parallel; the results are
//! gathered in that order, so they do not depend on the number of threads.
//!
//! # Edge cases
//!
//! A learner that fails in a fold or on every row is an error,
//! [`Error::Learner`] with the learner's position and the fold, where
//! `SuperLearner` gives the learner a weight of 0 with a warning. A
//! combination with every coefficient 0, as when the outcome falls as every
//! learner's prediction rises, or for the log-likelihood, which has no
//! intercept, when no learner's logits improve on a probability of 1/2 for
//! everyone, is [`Error::Infeasible`], where
//! `SuperLearner` predicts 0 with a warning. The cross-validated risk of the
//! log-likelihood is infinite for a prediction of exactly 0 or 1 at an
//! outcome of the other value, and that learner then gets the weight its
//! bounded logits earn.
//!
//! # References
//!
//! 1. van der Laan MJ, Polley EC, Hubbard AE. Super learner. Stat Appl Genet
//!    Mol Biol. 2007;6(1):Article 25.
//! 2. Polley EC, van der Laan MJ. Super learner in prediction. U.C. Berkeley
//!    Division of Biostatistics Working Paper Series. 2010;Working Paper 266.
//! 3. Breiman L. Stacked regressions. Mach Learn. 1996;24(1):49-64.
//! 4. Lawson CL, Hanson RJ. Solving least squares problems. Englewood Cliffs:
//!    Prentice-Hall; 1974. Chapter 23.

mod combine;
mod folds;
mod learners;

pub use combine::{Combination, Combined, combine};
pub(crate) use folds::check_given;
pub use folds::{FoldAssignment, draw_folds};
pub use learners::{ElasticNetLearner, GlmLearner, MeanLearner, SplineLearner};

use std::fmt;

use epistat_core::{CaseWeights, Matrix};
use epistat_glm::Family;
use epistat_kernels::math;
use epistat_linalg::{Mat, MatRef};
use rayon::prelude::*;

use crate::error::{Error, Model, Result, domain_at};
use crate::shared::{check_finite, check_len, finite_design, is_binary};

/// The data a learner is fitted to.
#[derive(Debug, Clone, Copy)]
pub struct LearnerData<'a> {
    /// The covariates, one row per person, without a constant column: the
    /// learners that need an intercept add it.
    pub x: MatRef<'a, f64>,
    /// The outcome, in `[0, 1]` for [`Family::Binomial`].
    pub y: &'a [f64],
    /// The case weights, 1 for each person when `None`.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, which keeps a cluster in one fold of the
    /// super learner's cross-validation. Learners do not use it.
    pub cluster: Option<&'a [u32]>,
    /// [`Family::Binomial`] for a binary outcome, whose predictions are
    /// probabilities, or [`Family::Gaussian`] for a continuous one.
    pub family: Family,
    /// The model the learner fits, which names it in errors.
    pub model: Model,
}

impl LearnerData<'_> {
    /// The checks every learner makes of its data.
    pub(crate) fn check(&self) -> Result<()> {
        let n = self.x.nrows();
        epistat_core::check::non_empty("rows", n)?;
        check_len("outcome", self.y.len(), n)?;
        check_finite("outcome", self.y)?;
        finite_design("x", self.x)?;
        if let Some(w) = self.weight {
            check_len("weight", w.len(), n)?;
        }
        if let Some(c) = self.cluster {
            check_len("cluster", c.len(), n)?;
        }
        match self.family {
            Family::Gaussian => Ok(()),
            Family::Binomial => match self.y.iter().position(|&v| !(0.0..=1.0).contains(&v)) {
                Some(i) => Err(domain_at("outcome", self.y[i], "[0, 1]", i)),
                None => Ok(()),
            },
            _ => Err(Error::invalid(
                "family",
                "a learner fits a binomial or a Gaussian outcome",
            )),
        }
    }
}

/// A fitted learner, which predicts the outcome's mean on the rows of a
/// covariate matrix with the columns it was fitted to.
pub trait Predictor: Send + Sync + fmt::Debug {
    /// The predicted mean of each row of `x`: a probability for a binary
    /// outcome.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for `x` with another number of columns than the
    /// fit's.
    fn predict(&self, x: MatRef<'_, f64>) -> Result<Vec<f64>>;
}

/// A way of fitting the outcome's mean to rows of data, the members of a
/// super learner's library. A learner is fitted many times, so it holds
/// only its settings and returns the fit as a [`Predictor`].
///
/// A learner of the caller's, such as a random forest, implements the two
/// methods:
///
/// ```
/// use epistat_causal::superlearner::{Learner, LearnerData, Predictor};
/// use epistat_causal::Result;
/// use epistat_linalg::MatRef;
///
/// /// The outcome's midrange.
/// #[derive(Debug)]
/// struct Midrange;
///
/// #[derive(Debug)]
/// struct Fixed(f64);
///
/// impl Predictor for Fixed {
///     fn predict(&self, x: MatRef<'_, f64>) -> Result<Vec<f64>> {
///         Ok(vec![self.0; x.nrows()])
///     }
/// }
///
/// impl Learner for Midrange {
///     fn name(&self) -> String {
///         "midrange".to_owned()
///     }
///     fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>> {
///         let lo = data.y.iter().copied().fold(f64::INFINITY, f64::min);
///         let hi = data.y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
///         Ok(Box::new(Fixed((lo + hi) / 2.0)))
///     }
/// }
/// ```
pub trait Learner: Send + Sync + fmt::Debug {
    /// A short name, for tables of risks and weights.
    fn name(&self) -> String;

    /// The learner fitted to `data`.
    ///
    /// # Errors
    ///
    /// The learner's own: those of the data's checks and of its fit.
    fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>>;
}

/// A super learner: its library and how it is cross-validated and combined.
/// It is itself a [`Learner`], so it can be cross-fitted, its folds then drawn
/// within each training set.
#[derive(Debug)]
pub struct SuperLearner {
    /// The learners, at least one.
    pub library: Vec<Box<dyn Learner>>,
    /// The folds of the cross-validation.
    pub folds: FoldAssignment,
    /// The combination, `None` for the default of the outcome: the
    /// log-likelihood for a binary outcome and the least squares otherwise.
    pub combination: Option<Combination>,
    /// The bound `t` of the predictions before their logits are taken, in
    /// `(0, 0.5)`, `SuperLearner`'s `trimLogit`. The default is 0.001.
    pub trim: f64,
}

impl SuperLearner {
    /// The super learner of `library` with 10 folds drawn from `seed`, the
    /// default combination and bound.
    #[must_use]
    pub fn new(library: Vec<Box<dyn Learner>>, seed: epistat_core::Seed) -> Self {
        Self {
            library,
            folds: FoldAssignment::seeded(10, seed),
            combination: None,
            trim: 0.001,
        }
    }

    /// The super learner fitted to `data`: the cross-validated predictions and
    /// risks, the weights, and the learners fitted to every row.
    ///
    /// # Errors
    ///
    /// The errors of the data's checks; [`Error::Input`] for an empty library,
    /// a bound outside `(0, 0.5)` and a combination by the log-likelihood of
    /// an outcome outside `[0, 1]`; [`Error::Invalid`] for folds that do not
    /// fit the data; [`Error::Learner`] for a learner that fails; and the
    /// errors of [`combine`], with the model of the data.
    pub fn train(&self, data: &LearnerData<'_>) -> Result<Ensemble> {
        data.check()?;
        epistat_core::check::non_empty("library", self.library.len())?;
        let model = data.model;
        let n = data.y.len();
        let binary = data.family == Family::Binomial && is_binary(data.y);
        let combination = self
            .combination
            .unwrap_or_else(|| Combination::for_binary(binary));
        let strata: Option<Vec<bool>> = binary.then(|| data.y.iter().map(|&v| v > 0.5).collect());
        let (fold, count) = self.folds.assign(n, strata.as_deref(), data.cluster)?;
        let k = self.library.len();
        let per_fold: Vec<Vec<Vec<f64>>> = (0..count)
            .into_par_iter()
            .map(|v| {
                let train: Vec<usize> = (0..n).filter(|&i| fold[i] != v).collect();
                let valid: Vec<usize> = (0..n).filter(|&i| fold[i] == v).collect();
                let subset = Rows::of(data, &train);
                let fitted = subset.data(data)?;
                let x_valid = select_rows(data.x, &valid);
                self.library
                    .iter()
                    .enumerate()
                    .map(|(j, learner)| {
                        learner
                            .fit(&fitted)
                            .and_then(|p| p.predict(x_valid.as_ref()))
                            .and_then(|z| checked_predictions(z, valid.len(), model))
                            .map_err(|e| Error::learner(j, Some(v), e))
                    })
                    .collect()
            })
            .collect::<Result<_>>()?;
        let mut seen = vec![0; count];
        let rank: Vec<usize> = fold
            .iter()
            .map(|&v| {
                seen[v] += 1;
                seen[v] - 1
            })
            .collect();
        let z = Mat::from_fn(n, k, |i, j| per_fold[fold[i]][j][rank[i]]);
        let combined = combine(z.as_ref(), data.y, data.weight, combination, self.trim)
            .map_err(|e| e.with_model(model))?;
        let fits = self
            .library
            .par_iter()
            .enumerate()
            .map(|(j, learner)| learner.fit(data).map_err(|e| Error::learner(j, None, e)))
            .collect::<Result<Vec<_>>>()?;
        let risk = &combined.risk();
        let discrete = (0..k).fold(0, |best, j| if risk[j] < risk[best] { j } else { best });
        let out_of_fold = Matrix::from_fn(n, k, |i, j| z[(i, j)])?;
        Ok(Ensemble {
            names: self.library.iter().map(|l| l.name()).collect(),
            risk: combined.risk().to_vec(),
            coefficients: combined.estimates().to_vec(),
            combination,
            discrete,
            out_of_fold,
            fold,
            iterations: combined.iterations(),
            trim: self.trim,
            columns: data.x.ncols(),
            fits,
        })
    }
}

impl Learner for SuperLearner {
    fn name(&self) -> String {
        "super learner".to_owned()
    }

    fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>> {
        Ok(Box::new(self.train(data)?))
    }
}

/// A fitted super learner.
#[non_exhaustive]
#[derive(Debug)]
pub struct Ensemble {
    names: Vec<String>,
    risk: Vec<f64>,
    coefficients: Vec<f64>,
    combination: Combination,
    discrete: usize,
    out_of_fold: Matrix,
    fold: Vec<usize>,
    iterations: usize,
    trim: f64,
    columns: usize,
    fits: Vec<Box<dyn Predictor>>,
}

impl Ensemble {
    /// The names of the learners.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The cross-validated risk of each learner.
    #[must_use]
    pub fn risk(&self) -> &[f64] {
        &self.risk
    }

    /// The weight $\alpha_k$ of each learner, at least 0 and summing to 1.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// How the learners were combined.
    #[must_use]
    pub const fn combination(&self) -> &Combination {
        &self.combination
    }

    /// The learner of the smallest cross-validated risk, the first of them
    /// on a tie: the discrete super learner.
    #[must_use]
    pub const fn discrete(&self) -> usize {
        self.discrete
    }

    /// The cross-validated predictions `Z`, one row per person and one
    /// column per learner.
    #[must_use]
    pub const fn out_of_fold(&self) -> &Matrix {
        &self.out_of_fold
    }

    /// The fold of each person, from 0.
    #[must_use]
    pub fn fold(&self) -> &[usize] {
        &self.fold
    }

    /// The iterations of the combination's solver.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// The bound of the predictions before their logits are taken.
    #[must_use]
    pub const fn trim(&self) -> f64 {
        self.trim
    }
}

impl Ensemble {
    /// The predictions of each learner fitted to every row, one vector per
    /// learner, at the rows of `x`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for `x` with another number of columns than the
    /// data, or with a value that is not finite.
    pub fn predict_library(&self, x: MatRef<'_, f64>) -> Result<Vec<Vec<f64>>> {
        epistat_core::check::same_length("columns of x", self.columns, x.ncols())?;
        finite_design("x", x)?;
        self.fits
            .iter()
            .enumerate()
            .map(|(j, f)| f.predict(x).map_err(|e| Error::learner(j, None, e)))
            .collect()
    }
}

impl Predictor for Ensemble {
    /// The super learner's prediction at the rows of `x`.
    fn predict(&self, x: MatRef<'_, f64>) -> Result<Vec<f64>> {
        let library = self.predict_library(x)?;
        let n = x.nrows();
        let used: Vec<usize> = (0..library.len())
            .filter(|&j| self.coefficients[j] > 0.0)
            .collect();
        match self.combination {
            Combination::LeastSquares => Ok((0..n)
                .map(|i| {
                    used.iter()
                        .map(|&j| self.coefficients[j] * library[j][i])
                        .sum()
                })
                .collect()),
            Combination::LogLikelihood => {
                let t = self.trim;
                let mut eta = vec![0.0; n];
                let mut logit = Vec::with_capacity(n);
                for &j in &used {
                    logit.clear();
                    logit.extend(library[j].iter().map(|&p| {
                        let p = p.clamp(t, 1.0 - t);
                        p / (1.0 - p)
                    }));
                    math::ln_in_place(&mut logit);
                    for (e, &l) in eta.iter_mut().zip(&logit) {
                        *e += self.coefficients[j] * l;
                    }
                }
                math::expit_in_place(&mut eta);
                Ok(eta)
            }
        }
    }
}

/// Predictions of `rows` rows, every one finite.
fn checked_predictions(z: Vec<f64>, rows: usize, model: Model) -> Result<Vec<f64>> {
    if z.len() != rows {
        return Err(Error::Invalid {
            what: "predictions",
            index: None,
            rule: "a predictor gives one prediction per row",
        });
    }
    if let Some(i) = z.iter().position(|v| !v.is_finite()) {
        return Err(Error::Input(epistat_core::InputError::NotFinite {
            what: match model {
                Model::Propensity => "propensity predictions",
                _ => "predictions",
            },
            row: i,
            column: None,
        }));
    }
    Ok(z)
}

/// The rows `rows` of `x`.
pub(crate) fn select_rows(x: MatRef<'_, f64>, rows: &[usize]) -> Mat<f64> {
    Mat::from_fn(rows.len(), x.ncols(), |r, j| x[(rows[r], j)])
}

/// A copy of some rows of a learner's data.
pub(crate) struct Rows {
    x: Mat<f64>,
    y: Vec<f64>,
    weight: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
}

impl Rows {
    /// The rows `rows` of `data`.
    pub(crate) fn of(data: &LearnerData<'_>, rows: &[usize]) -> Self {
        Self {
            x: select_rows(data.x, rows),
            y: rows.iter().map(|&i| data.y[i]).collect(),
            weight: data
                .weight
                .map(|w| rows.iter().map(|&i| w.as_slice()[i]).collect()),
            cluster: data.cluster.map(|c| rows.iter().map(|&i| c[i]).collect()),
        }
    }

    /// The copy as data of the family and model of `like`.
    pub(crate) fn data(&self, like: &LearnerData<'_>) -> Result<LearnerData<'_>> {
        let weight = match &self.weight {
            Some(w) => Some(CaseWeights::new(w)?),
            None => None,
        };
        Ok(LearnerData {
            x: self.x.as_ref(),
            y: &self.y,
            weight,
            cluster: self.cluster.as_deref(),
            family: like.family,
            model: like.model,
        })
    }
}
