//! Cross-fitted predictions of the outcome and propensity models, from any
//! [`Learner`]: a super learner or one model.
//!
//! # What it computes
//!
//! [`crate::aipw::Aipw::fit_predictions`] and [`crate::tmle::Tmle::fit_predictions`] take the predictions
//! $\mu_1(x) = \mathbb{E}[Y \mid A = 1, X = x]$, $\mu_0(x)$ and the
//! propensity $e(x) = \Pr(A = 1 \mid X = x)$ and give a variance that treats them as fixed. That variance
//! is right when the models are fitted to data other than the person's own,
//! and cross-fitting makes it so without a second sample (Chernozhukov et al.
//! 2018; Zheng and van der Laan 2010): the persons are divided into $V$
//! folds, and the predictions of a person come from models fitted to the
//! other folds. A flexible learner then does not overfit the person's own
//! outcome into the estimate, and the estimators keep their influence
//! function without the Donsker condition on the learners.
//!
//! # Algorithm
//!
//! ```text
//! for each fold v:
//!     T = the persons outside v
//!     e      = propensity learner fitted to (X, A) on T          (binomial)
//!     pooled outcome model:
//!         Q  = outcome learner fitted to ([X, A], Y) on T
//!         mu1(x) = Q(x, 1),  mu0(x) = Q(x, 0)
//!     outcome model by arm:
//!         mu1 = outcome learner fitted to (X, Y) on the treated of T
//!         mu0 = outcome learner fitted to (X, Y) on the controls of T
//!     the persons in v get e(x), mu1(x), mu0(x)
//! ```
//!
//! The outcome learner fits the family the options name, binomial for an
//! outcome in $[0, 1]$ or Gaussian; the treatment is the last column of the
//! pooled model's covariates. Case weights go to every fit.
//!
//! [`FoldAssignment::Seeded`] deals the persons to the folds stratified by the
//! treatment, so that each fold holds its share of each arm, and with
//! clusters it deals the clusters whole, so that no cluster is both fitted
//! and predicted. A super learner as the learner draws its own folds within
//! each training set from its own seed; its [`FoldAssignment::Given`] does not fit a
//! training set and is refused.
//!
//! The folds are fitted in parallel and the predictions gathered by person,
//! so they do not depend on the number of threads.
//!
//! # References
//!
//! 1. Chernozhukov V, Chetverikov D, Demirer M, Duflo E, Hansen C, Newey W,
//!    Robins J. Double/debiased machine learning for treatment and structural
//!    parameters. Econom J. 2018;21(1):C1-68.
//! 2. Zheng W, van der Laan MJ. Asymptotic theory for cross-validated
//!    targeted maximum likelihood estimation. U.C. Berkeley Division of
//!    Biostatistics Working Paper Series. 2010;Working Paper 273.

use epistat_core::CaseWeights;
use epistat_glm::Family;
use epistat_linalg::{Mat, MatRef};
use rayon::prelude::*;

use crate::aipw::{AipwInput, ArmPredictions};
use crate::error::{Error, Model, Result, domain_at, empty};
use crate::shared::{case_weights, check_arms, check_design, check_finite, check_len};
use crate::superlearner::{FoldAssignment, Learner, LearnerData, Rows, select_rows};
use crate::tmle::OutcomeModel;

/// The data of [`cross_fit`].
#[derive(Debug, Clone, Copy)]
pub struct CrossFitInput<'a> {
    /// The outcome, binary (every value 0 or 1) or continuous.
    pub outcome: &'a [f64],
    /// The treatment of each person.
    pub treatment: &'a [bool],
    /// The covariates of both models, one row per person, without a constant
    /// column.
    pub covariates: MatRef<'a, f64>,
    /// The case weights, given to every fit.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, which keeps a cluster in one fold.
    pub cluster: Option<&'a [u32]>,
}

/// What [`cross_fit`] does besides the data.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossFitOptions {
    /// The folds.
    pub folds: FoldAssignment,
    /// The family of the outcome learner: [`Family::Binomial`] for an
    /// outcome in `[0, 1]`, whose predictions are probabilities, or
    /// [`Family::Gaussian`].
    pub family: Family,
    /// One outcome model with the treatment as a covariate
    /// ([`OutcomeModel::Pooled`], the default) or one in each arm.
    pub outcome_model: OutcomeModel,
}

impl CrossFitOptions {
    /// The options with `folds`, the outcome learner's `family` and the
    /// pooled outcome model.
    #[must_use]
    pub const fn new(folds: FoldAssignment, family: Family) -> Self {
        Self {
            folds,
            family,
            outcome_model: OutcomeModel::Pooled,
        }
    }
}

/// The cross-fitted predictions of each person.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CrossFitted {
    mu1: Vec<f64>,
    mu0: Vec<f64>,
    propensity: Vec<f64>,
    fold: Vec<usize>,
}

impl CrossFitted {
    /// `mu1`, the outcome's mean under treatment.
    #[must_use]
    pub fn mu1(&self) -> &[f64] {
        &self.mu1
    }

    /// `mu0`, the outcome's mean without treatment.
    #[must_use]
    pub fn mu0(&self) -> &[f64] {
        &self.mu0
    }

    /// The propensity `e`.
    #[must_use]
    pub fn propensity(&self) -> &[f64] {
        &self.propensity
    }

    /// The fold of each person, from 0.
    #[must_use]
    pub fn fold(&self) -> &[usize] {
        &self.fold
    }
}

impl CrossFitted {
    /// The input of [`crate::aipw::Aipw::fit_predictions`] and [`crate::tmle::Tmle::fit_predictions`] with these
    /// predictions and the outcome, treatment, weights and clusters of
    /// `data`.
    #[must_use]
    pub fn input<'a>(&'a self, data: &CrossFitInput<'a>) -> AipwInput<'a> {
        AipwInput {
            outcome: data.outcome,
            treatment: data.treatment,
            predictions: ArmPredictions {
                treated: &self.mu1,
                control: &self.mu0,
            },
            propensity: &self.propensity,
            weight: data.weight,
            cluster: data.cluster,
        }
    }
}

/// The predictions of the outcome and the propensity models for each person
/// from `outcome` and `propensity` fitted to the other folds, as the module
/// documentation describes.
///
/// ```
/// use epistat_causal::Family;
/// use epistat_causal::prelude::*;
/// use epistat_linalg::Mat;
/// use epistat_causal::crossfit::{CrossFitInput, CrossFitOptions, cross_fit};
/// use epistat_causal::superlearner::{FoldAssignment, GlmLearner, MeanLearner, SuperLearner};
///
/// let n = 200;
/// let x = Mat::from_fn(n, 2, |i, j| ((i * (j + 3)) % 17) as f64 / 17.0);
/// // The treatment and the outcome depend on the first covariate.
/// let treatment: Vec<bool> = (0..n)
///     .map(|i| (i * 7) % 10 < if x[(i, 0)] > 0.5 { 7 } else { 3 })
///     .collect();
/// let outcome: Vec<f64> = (0..n)
///     .map(|i| {
///         let base = if x[(i, 0)] > 0.3 { 5 } else { 3 };
///         f64::from(u8::from((i * 13) % 10 < base + usize::from(treatment[i]) * 2))
///     })
///     .collect();
/// let data = CrossFitInput {
///     outcome: &outcome,
///     treatment: &treatment,
///     covariates: x.as_ref(),
///     weight: None,
///     cluster: None,
/// };
/// let library = || -> Vec<Box<dyn epistat_causal::superlearner::Learner>> {
///     vec![Box::new(MeanLearner), Box::new(GlmLearner::default())]
/// };
/// let learner = SuperLearner::new(library(), Seed(1));
/// let options = CrossFitOptions::new(FoldAssignment::seeded(5, Seed(2)), Family::Binomial);
/// let fitted = cross_fit(&data, &learner, &learner, &options)?;
/// let fit = Aipw::new(Estimand::Ate, Family::Binomial).fit_predictions(&fitted.input(&data))?;
/// assert!(fit.difference().se.is_some());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a value that
/// is not finite, covariates without columns and an outcome outside `[0, 1]`
/// for the binomial family; [`Error::Invalid`] for a family other than the
/// binomial and the Gaussian, a group without persons of positive weight and
/// folds that do not fit the data; [`Error::Learner`] with the fold for a learner that fails, its source
/// naming the outcome or the propensity model.
pub fn cross_fit(
    input: &CrossFitInput<'_>,
    outcome: &dyn Learner,
    propensity: &dyn Learner,
    options: &CrossFitOptions,
) -> Result<CrossFitted> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_len("outcome", input.outcome.len(), n)?;
    check_finite("outcome", input.outcome)?;
    check_design("covariates", input.covariates, n)?;
    let w = case_weights("weight", input.weight, n)?;
    check_arms(&w, input.treatment)?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    let family = options.family;
    check_family(family, input.outcome)?;
    let (fold, count) = options
        .folds
        .assign(n, Some(input.treatment), input.cluster)?;
    let a: Vec<f64> = input
        .treatment
        .iter()
        .map(|&t| f64::from(u8::from(t)))
        .collect();
    let p = input.covariates.ncols();
    // The covariates with the treatment as the last column, for the pooled
    // outcome model.
    let pooled = (options.outcome_model == OutcomeModel::Pooled).then(|| {
        Mat::from_fn(n, p + 1, |i, j| {
            if j < p {
                input.covariates[(i, j)]
            } else {
                a[i]
            }
        })
    });
    let base = LearnerData {
        x: input.covariates,
        y: &a,
        weight: input.weight,
        cluster: input.cluster,
        family: Family::Binomial,
        model: Model::Propensity,
    };
    let per_fold: Vec<[Vec<f64>; 3]> = (0..count)
        .into_par_iter()
        .map(|v| {
            let at = |e: Error| Error::learner(0, Some(v), e);
            let train: Vec<usize> = (0..n).filter(|&i| fold[i] != v).collect();
            let valid: Vec<usize> = (0..n).filter(|&i| fold[i] == v).collect();
            let x_valid = select_rows(input.covariates, &valid);
            let rows = Rows::of(&base, &train);
            let e = propensity
                .fit(&rows.data(&base)?)
                .and_then(|f| f.predict(x_valid.as_ref()))
                .map_err(at)?;
            let (mu1, mu0) = if let Some(xa) = &pooled {
                let data = LearnerData {
                    x: xa.as_ref(),
                    y: input.outcome,
                    family,
                    model: Model::Outcome,
                    ..base
                };
                let rows = Rows::of(&data, &train);
                let fit = outcome.fit(&rows.data(&data)?).map_err(at)?;
                let set = |treated: f64| {
                    Mat::from_fn(valid.len(), p + 1, |r, j| {
                        if j < p { x_valid[(r, j)] } else { treated }
                    })
                };
                let mu1 = fit.predict(set(1.0).as_ref()).map_err(at)?;
                let mu0 = fit.predict(set(0.0).as_ref()).map_err(at)?;
                (mu1, mu0)
            } else {
                let data = LearnerData {
                    y: input.outcome,
                    family,
                    model: Model::Outcome,
                    ..base
                };
                let arm = |treated: bool| -> Result<Vec<f64>> {
                    let rows: Vec<usize> = train
                        .iter()
                        .copied()
                        .filter(|&i| input.treatment[i] == treated)
                        .collect();
                    if rows.is_empty() {
                        return Err(Error::invalid_at(
                            "fold",
                            v,
                            "leaves an arm without persons to fit the outcome model to",
                        ));
                    }
                    let copy = Rows::of(&data, &rows);
                    outcome
                        .fit(&copy.data(&data)?)
                        .and_then(|f| f.predict(x_valid.as_ref()))
                        .map_err(at)
                };
                (arm(true)?, arm(false)?)
            };
            for (name, values) in [("propensity", &e), ("mu1", &mu1), ("mu0", &mu0)] {
                check_len(name, values.len(), valid.len())?;
            }
            Ok([mu1, mu0, e])
        })
        .collect::<Result<_>>()?;
    let mut out = [vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    let mut seen = vec![0; count];
    for i in 0..n {
        let v = fold[i];
        for (m, values) in out.iter_mut().enumerate() {
            values[i] = per_fold[v][m][seen[v]];
        }
        seen[v] += 1;
    }
    let [mu1, mu0, propensity] = out;
    Ok(CrossFitted {
        mu1,
        mu0,
        propensity,
        fold,
    })
}

/// A family a learner fits, and an outcome in `[0, 1]` for the binomial, so
/// that a wrong family is refused before any fold is fitted.
fn check_family(family: Family, outcome: &[f64]) -> Result<()> {
    match family {
        Family::Gaussian => Ok(()),
        Family::Binomial => match outcome.iter().position(|y| !(0.0..=1.0).contains(y)) {
            Some(i) => Err(domain_at("outcome", outcome[i], "[0, 1]", i)),
            None => Ok(()),
        },
        _ => Err(Error::invalid(
            "family",
            "a learner fits a binomial or a Gaussian outcome",
        )),
    }
}
