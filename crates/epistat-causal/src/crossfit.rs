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

use epistat_core::role::Weights;
use epistat_core::{
    CaseWeights, CodeOrder, Diagnostics, FitError, Fitted, Glance, Missing, Table, WeightKind,
};
use epistat_glm::Family;
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{Mat, MatRef};
use rayon::prelude::*;

use crate::aipw::{AipwInput, ArmPredictions};
use crate::bind::{Roles, design};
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
/// use epistat_causal::engine::{CrossFitInput, CrossFitOptions, cross_fit};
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

epistat_core::spec! {
    /// Cross-fitted predictions of the outcome and propensity models from a
    /// table: the outcome, treatment, case weights and clusters by name and
    /// the covariates of both models as terms, fitted by the learners given
    /// to [`fit`](Self::fit), as the module documentation describes.
    ///
    /// The learners are values with code, not settings, so they are not
    /// part of the specification. The result's
    /// [`input`](CrossFitFit::input) is what
    /// [`Aipw::fit_predictions`](crate::aipw::Aipw::fit_predictions),
    /// [`Tmle::fit_predictions`](crate::tmle::Tmle::fit_predictions) and,
    /// with [`fold`](CrossFitFit::fold),
    /// [`Tmle::fit_cross_validated`](crate::tmle::Tmle::fit_cross_validated)
    /// take.
    ///
    /// ```
    /// use epistat_causal::prelude::*;
    /// use epistat_causal::superlearner::{FoldAssignment, GlmLearner};
    /// use epistat_causal::{CrossFit, Family};
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let x: Vec<f64> = (0..n).map(|i| ((i * 3) % 17) as f64 / 17.0).collect();
    /// let treatment: Vec<bool> = (0..n)
    ///     .map(|i| (i * 7) % 10 < if x[i] > 0.5 { 7 } else { 3 })
    ///     .collect();
    /// let outcome: Vec<bool> = (0..n)
    ///     .map(|i| (i * 13) % 10 < if x[i] > 0.3 { 5 } else { 3 } + usize::from(treatment[i]) * 2)
    ///     .collect();
    /// let data = Table::builder()
    ///     .col("y", &outcome).col("a", &treatment).col("x", &x)
    ///     .build()?;
    /// let glm = GlmLearner::default();
    /// let fitted = CrossFit::new(FoldAssignment::seeded(5, Seed(2)), Family::Binomial)
    ///     .outcome("y")
    ///     .treatment("a")
    ///     .terms(Terms::new().numeric("x"))
    ///     .fit(&data, &glm, &glm)?;
    /// let fit = Aipw::new(Estimand::Ate, Family::Binomial).fit_predictions(&fitted.input()?)?;
    /// assert!(fit.difference().se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct CrossFit {
        required {
            /// The folds: drawn from a seed, or given for each row of the
            /// table.
            folds / get_folds: FoldAssignment, r "V";
            /// The family of the outcome learner: binomial for an outcome
            /// in $[0, 1]$, whose predictions are probabilities, or
            /// Gaussian.
            family / get_family: Family, r "family";
        }
        optional {
            /// One outcome model with the treatment as a covariate, the
            /// default, or one in each arm.
            outcome_model / get_outcome_model: OutcomeModel = OutcomeModel::Pooled, r _;
            /// The covariates of both models. Each factor and bool is coded
            /// against its reference level and there is no column of ones:
            /// the learners that need an intercept add it.
            terms / get_terms: Terms as into = Terms::new(), r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics. Given folds then keep the folds
            /// of the rows kept.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool read as 0 and
            /// 1.
            outcome / get_outcome: String as into, r _;
            /// The column of the treatment: a bool, or 0 and 1.
            treatment / get_treatment: String as into, r _;
            /// The column of the case weights and what they mean, given to
            /// every fit; frequency weights are refused.
            weights / get_weights: Weights as into, r _;
            /// The column of the clusters, each kept whole in one fold.
            cluster / get_cluster: String as into, r _;
        }
    }
}

impl CrossFit {
    /// The cross-fitted predictions of `outcome` and `propensity` on
    /// `data`, the roles read from the columns the specification names and
    /// the covariates' design built from its terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Unsupported`] for frequency weights; and
    /// the errors of [`engine::cross_fit`](crate::engine::cross_fit).
    pub fn fit(
        &self,
        data: &Table<'_>,
        outcome: &dyn Learner,
        propensity: &dyn Learner,
    ) -> core::result::Result<CrossFitFit, FitError<CrossFitFit, Error>> {
        Ok(self.run(data, outcome, propensity)?)
    }

    fn run(
        &self,
        data: &Table<'_>,
        outcome: &dyn Learner,
        propensity: &dyn Learner,
    ) -> Result<CrossFitFit> {
        let mut roles = Roles {
            outcome: self.outcome.as_deref(),
            treatment: self.treatment.as_deref(),
            weights: self.weights.as_ref(),
            cluster: self.cluster.as_deref(),
            cluster_order: self.cluster_order,
            terms: vec![(&self.terms, Model::Outcome)],
            missing: self.missing,
        };
        let kept = roles.kept(data, None)?;
        let table = kept.table(data);
        roles.terms.clear();
        let bound = roles.bind(table, None)?;
        let covariates = design(table, &self.terms, Intercept::Absorbed, Model::Outcome)?;
        let folds = match (&self.folds, kept.rows()) {
            (FoldAssignment::Given(given), Some(rows)) => {
                check_len("folds", given.len(), data.n_rows())?;
                FoldAssignment::Given(rows.iter().map(|&r| given[r]).collect())
            }
            (folds, _) => folds.clone(),
        };
        let weight = bound.case_weights()?;
        let input = CrossFitInput {
            outcome: bound.outcome.values(),
            treatment: bound.treatment.values(),
            covariates: covariates.x(),
            weight,
            cluster: bound.cluster(),
        };
        let options = CrossFitOptions {
            folds,
            family: self.family,
            outcome_model: self.outcome_model,
        };
        let predictions = cross_fit(&input, outcome, propensity, &options)?;
        Ok(CrossFitFit {
            predictions,
            outcome: input.outcome.to_vec(),
            treatment: input.treatment.to_vec(),
            weights: weight.map(|w| (w.as_slice().to_vec(), w.kind())),
            cluster: input.cluster.map(<[u32]>::to_vec),
            diagnostics: kept.record(Diagnostics::default()),
            rows: kept.rows().map(<[usize]>::to_vec),
            spec: self.clone(),
        })
    }
}

/// The cross-fitted predictions of [`CrossFit`] with the roles of the rows
/// they were fitted to.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct CrossFitFit {
    predictions: CrossFitted,
    outcome: Vec<f64>,
    treatment: Vec<bool>,
    weights: Option<(Vec<f64>, WeightKind)>,
    cluster: Option<Vec<u32>>,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: CrossFit,
}

impl CrossFitFit {
    /// The predictions `mu1`, `mu0` and the propensity of each row, and its
    /// fold.
    #[must_use]
    pub const fn predictions(&self) -> &CrossFitted {
        &self.predictions
    }

    /// The fold of each row, from 0, as
    /// [`Tmle::fit_cross_validated`](crate::tmle::Tmle::fit_cross_validated)
    /// takes it.
    #[must_use]
    pub fn fold(&self) -> &[usize] {
        &self.predictions.fold
    }

    /// The input of
    /// [`Aipw::fit_predictions`](crate::aipw::Aipw::fit_predictions) and
    /// [`Tmle::fit_predictions`](crate::tmle::Tmle::fit_predictions): the
    /// predictions with the outcome, treatment, case weights and clusters of
    /// the rows.
    ///
    /// # Errors
    ///
    /// None for the weights of a fit; the type of the case weights checks
    /// them again.
    pub fn input(&self) -> Result<AipwInput<'_>> {
        let weight = self
            .weights
            .as_ref()
            .map(|(values, kind)| CaseWeights::of_kind(values, *kind))
            .transpose()?;
        Ok(AipwInput {
            outcome: &self.outcome,
            treatment: &self.treatment,
            predictions: ArmPredictions {
                treated: &self.predictions.mu1,
                control: &self.predictions.mu0,
            },
            propensity: &self.predictions.propensity,
            weight,
            cluster: self.cluster.as_deref(),
        })
    }

    /// The rows of the table the predictions are for, `None` when every row
    /// was read.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }

    /// The specification of the fit.
    #[must_use]
    pub const fn spec(&self) -> &CrossFit {
        &self.spec
    }
}

impl Fitted for CrossFitFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.treatment.len();
        Glance::new(n, n)
    }

    /// One row per row read: `row` (its row in the table), `fold`, `mu1`,
    /// `mu0` and `propensity`.
    fn to_table(&self) -> Table<'static> {
        let n = self.treatment.len();
        let row: Vec<u64> = match &self.rows {
            Some(rows) => rows.iter().map(|&r| r as u64).collect(),
            None => (0..n as u64).collect(),
        };
        let fold: Vec<u64> = self.predictions.fold.iter().map(|&v| v as u64).collect();
        Table::builder()
            .col("row", row)
            .col("fold", fold)
            .col("mu1", self.predictions.mu1.clone())
            .col("mu0", self.predictions.mu0.clone())
            .col("propensity", self.predictions.propensity.clone())
            .build()
            .expect("columns of one length with distinct names")
    }
}

impl core::fmt::Display for CrossFitFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let folds = self.predictions.fold.iter().max().map_or(0, |&v| v + 1);
        writeln!(
            f,
            "Cross-fitted predictions: {} rows in {folds} folds",
            self.treatment.len()
        )?;
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "{lines}")?;
        }
        Ok(())
    }
}
