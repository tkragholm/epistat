//! Conditional logistic regression for matched sets, as `survival::clogit`.
//!
//! [`Clogit`] reads the case indicator, the matched set of each row and the
//! terms from a table, and fits the conditional likelihood of the cases given
//! the sets.
//! Like `clogit`, it does so as a stratified Cox model: every row has the time
//! 1, a case is an event and a control is censored, the matched sets are the
//! strata, and the cases of a set are tied events at one time. The
//! entry point builds that data itself, so no one has to invent the times.
//!
//! # Likelihood
//!
//! The estimand is the log odds ratio $\beta$ of a case against a control per
//! unit of each covariate, within matched sets. A set $s$ with $n_s$ rows of
//! which $d_s$ are cases contributes the probability that the cases are the
//! $d_s$ that they are, out of all the subsets of $d_s$ rows from the $n_s$,
//! each subset weighted by the product of its risk scores
//! $\exp(\beta^\top x_j + o_j)$ with offset $o_j$:
//!
//! $$
//! L(\beta) = \prod_s \frac{\exp\bigl(\sum_{j \in D_s} \beta^\top x_j + o_j\bigr)}
//! {\sum_{R \subset s \text{ with } \lvert R \rvert = d_s} \exp\bigl(\sum_{j \in R} \beta^\top x_j + o_j\bigr)}
//! $$
//!
//! where $D_s$ is the set of cases of $s$. That is the exact partial
//! likelihood of [`CoxTies::Exact`], whose algorithm, cost and references are
//! in the [`cox::design`](crate::cox::design) module. With one case and
//! $n_s - 1$ controls it is the multinomial logit of the case among the $n_s$,
//! and with one control and one case the logistic regression of the
//! difference of their covariates. A set without a case or without a control
//! adds nothing to the likelihood, the score or the information.
//!
//! The variance is the inverse of the observed information of the log
//! likelihood at the estimate, or with a method other than `Exact` and
//! clusters given, the sandwich estimator over clusters of
//! [`Cox`](crate::cox::Cox).
//!
//! The other methods replace the exact likelihood by an approximation for tied
//! events. `Breslow`, which `clogit` also calls `approximate`, gives every case
//! the whole set as its denominator, and `Efron` removes $k / d_s$ of the
//! cases from the denominator of the $k$-th. They are faster for sets with
//! many cases and give a different estimate.
//!
//! # What is returned
//!
//! The fit is the [`CoxModelFit`] of the Cox fit, with the conventions of
//! `clogit`: `n_rows` counts every row, as `n` of a `clogit` fit does, whether
//! its set has a case or not, `n_events` is the number of cases (or their
//! weight), `log_partial_likelihood` is the conditional log likelihood at the
//! estimate and `null_log_partial_likelihood` the same at zero, which are the
//! two numbers of `loglik` of the fit. The tests, aliased columns and the
//! meaning of `None` are those of [`Cox`](crate::cox::Cox). Its
//! [`model`](CoxModelFit::model) is [`CoxModel::ConditionalLogit`], so that
//! its coefficient table is of log odds ratios and labels their exponents
//! OR.
//!
//! # Where it differs from clogit
//!
//! With `Exact`, `clogit` ignores case weights with a warning and refuses a
//! cluster-robust variance. Both are an error here. With another method the
//! weights and clusters are passed on to the Cox fit as in `coxph`. The
//! iteration is that of `coxph`: of `coxexact.fit` for the exact method and of
//! `coxph.fit` for the others, since the data have no entry times.
//!
//! # Agreement with R
//!
//! The tests compare coefficients, standard errors, both log likelihoods and
//! the iteration count with `survival::clogit` on the `infert` data and on a
//! simulated set of matched case-control data, for the four methods.
//!
//! # References
//!
//! 1. Breslow NE, Day NE. Statistical Methods in Cancer Research, volume I:
//!    The Analysis of Case-Control Studies. Lyon: IARC; 1980.
//! 2. Therneau T. `survival::clogit`, R package survival.

use epistat_core::role::{Role, Weights};
use epistat_core::{
    CaseWeights, CodeOrder, Coefficients, Estimator, FitError, FitPolicy, InputError, Level,
    Missing, Table, WeightKind,
};
use epistat_linalg::MatRef;
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::bind::{self, Kept};
use crate::check::check_lengths;
use crate::cox::{Cox, CoxModel, CoxModelFit, CoxTies};
use crate::error::{Error, Result};
use crate::surv::SurvData;

pub(crate) mod engine;
pub(crate) use engine::*;

/// How the cases of a matched set enter the likelihood.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ClogitMethod {
    /// The exact conditional likelihood, `method = "exact"`.
    #[default]
    Exact,
    /// Breslow's approximation, `method = "approximate"`.
    Approximate,
    /// Efron's approximation, `method = "efron"`.
    Efron,
    /// Breslow's approximation, `method = "breslow"`.
    Breslow,
}

epistat_core::spec! {
    /// Conditional logistic regression, R's `clogit(case ~ x + strata(set))`:
    /// the case indicator, the matched sets, the terms, and the offset,
    /// weights and clusters by column name.
    ///
    /// [`fit`](Self::fit) reads the roles from a [`Table`] and builds the
    /// design from [`terms`](Self::terms) without an intercept, which the
    /// sets absorb. A fit that did not converge, or whose likelihood is
    /// monotone in a column, is refused with the fit inside the error unless
    /// [`policy`](Self::policy) accepts it. [`fit_data`](Self::fit_data)
    /// fits a design built by the caller on [`MatchedSets`].
    ///
    /// ```
    /// use epistat_core::{Table, Tidy};
    /// use epistat_survival::clogit::Clogit;
    ///
    /// let data = Table::builder()
    ///     .col("case", [1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0])
    ///     .col("set", [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
    ///     .col("x", [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    ///     .build()?;
    /// let fit = Clogit::new()
    ///     .outcome("case")
    ///     .strata("set")
    ///     .terms("x")
    ///     .fit(&data)?;
    /// assert!(fit.ratio("x")?.estimate > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Clogit {
        optional {
            /// The covariates, built into the design without an intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The treatment of sets with more than one case.
            method / get_method: ClogitMethod = ClogitMethod::Exact, r "method";
            /// The largest number of trial points.
            max_iterations / get_max_iterations: usize = *Cox::engine().get_max_iterations(), r "iter.max";
            /// The relative change of the log likelihood at convergence;
            /// finite and positive.
            tolerance / get_tolerance: f64 = *Cox::engine().get_tolerance(), r "eps";
            /// What the fit accepts of a result it flags: non-convergence and
            /// a monotone likelihood are refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "conf.int";
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the strata and cluster roles number their
            /// labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the case indicator: `true` or 1 for a case,
            /// `false` or 0 for a control. Required.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the matched sets, R's `strata()` term. Required.
            strata / get_strata: String as into, r "strata";
            /// The coefficients the iteration starts from, one per column of
            /// the design.
            start / get_start: Vec<f64> as into, r "init";
            /// The column of the case weights and what they mean; refused with
            /// [`ClogitMethod::Exact`].
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of the robust variance; refused with
            /// [`ClogitMethod::Exact`].
            cluster / get_cluster: String as into, r "cluster";
            /// The column of the offset, added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

impl Clogit {
    /// The Cox specification the fit runs: time 1 for every row, the cases
    /// tied events within their set.
    fn cox(&self) -> Cox {
        Cox::engine()
            .ties(match self.get_method() {
                ClogitMethod::Exact => CoxTies::Exact,
                ClogitMethod::Approximate | ClogitMethod::Breslow => CoxTies::Breslow,
                ClogitMethod::Efron => CoxTies::Efron,
            })
            .with_start(self.get_start().cloned())
            .max_iterations(*self.get_max_iterations())
            .tolerance(*self.get_tolerance())
            .policy(*self.get_policy())
            .level(*self.get_level())
    }

    /// Fits the model to `data`: the cases, sets, clusters, weights and
    /// offset read from the columns the specification names, and the design
    /// built from its terms without an intercept. Rows of weight 0 are left
    /// out of the fit and counted in `n_rows`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or the
    /// likelihood is monotone in a column, unless the
    /// [`policy`](Self::policy) accepts it. [`FitError::Failed`] with an
    /// input error for a role that is not set, a column that is missing, of
    /// the wrong kind or null, an outcome other than 0 and 1, and the
    /// errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        let outcome = self
            .get_outcome()
            .ok_or(InputError::RoleNotSet { role: "outcome" })
            .map_err(Error::from)?;
        let strata = self
            .get_strata()
            .ok_or(InputError::RoleNotSet { role: "strata" })
            .map_err(Error::from)?;
        let mut columns: Vec<&str> = vec![outcome, strata];
        columns.extend(
            [self.get_cluster(), self.get_offset()]
                .into_iter()
                .flatten()
                .map(String::as_str),
        );
        if let Some(weights) = self.get_weights() {
            columns.push(weights.column());
        }
        columns.extend(self.get_terms().columns());
        let kept = Kept::rows(data, &columns, *self.get_missing(), counts)?;
        let table = kept.table(data);
        let counts = kept.counts(counts);
        let order = *self.get_code_order();
        let bound = (|| -> Result<_> {
            let case = Role::new("outcome", outcome).binary(table)?;
            let set = Role::new("strata", strata).code(table, order)?;
            let cluster = self
                .get_cluster()
                .map(|name| Role::new("cluster", name).code(table, order))
                .transpose()?;
            let offset = self
                .get_offset()
                .map(|name| Role::new("offset", name).numeric(table))
                .transpose()?;
            let weights = self.get_weights().map(|w| w.read(table)).transpose()?;
            let kind = match (&weights, counts) {
                (Some(w), _) => Some(w.kind()),
                (None, Some(_)) => Some(WeightKind::Frequency),
                (None, None) => None,
            };
            let weight: Option<Vec<f64>> = match (&weights, counts) {
                (Some(w), Some(c)) => Some(
                    w.values()
                        .iter()
                        .zip(c)
                        .map(|(&w, &c)| w * f64::from(c))
                        .collect(),
                ),
                (None, Some(c)) => Some(c.iter().map(|&c| f64::from(c)).collect()),
                (Some(w), None) => Some(w.values().to_vec()),
                (None, None) => None,
            };
            let design = Design::build(self.get_terms(), table, Intercept::Absorbed)?;
            Ok((case, set, cluster, offset, weight, kind, design))
        })()?;
        let (case, set, cluster, offset, weight, kind, design) = bound;
        let mut sets = MatchedSets::new(case.values(), set.codes().values());
        if let Some(cluster) = &cluster {
            sets = sets.cluster(cluster.codes().values());
        }
        if let Some(offset) = &offset {
            sets = sets.offset(offset.values());
        }
        if let Some(weight) = &weight {
            sets = sets.weight(weight);
        }
        let result = self.fit_sets(&sets, kind, design.x(), design.names());
        bind::finish(result, |mut fit| {
            fit.names = Some(design.names().to_vec());
            fit.groups = Some(design.coding().groups());
            fit.coding = Some(design.coding().clone());
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model to the design `x` on the matched sets `sets`, the
    /// engine of [`fit`](Self::fit). The specification's roles and terms are
    /// not read; its method, controls, starting values, policy and level
    /// are. The coefficients are named `x0, x1, ..` by position, and case
    /// weights are prior weights.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error when the columns differ in length, when `x` has a
    /// value that is not finite, for the invalid weights, offset, starting
    /// values and tolerance that [`Cox`] refuses, and with the exact method
    /// when case weights or clusters are given.
    pub fn fit_data(
        &self,
        sets: &MatchedSets<'_>,
        x: MatRef<'_, f64>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        let names = Coefficients::positional_names(x.ncols());
        self.fit_sets(sets, None, x, &names)
    }

    fn fit_sets(
        &self,
        sets: &MatchedSets<'_>,
        kind: Option<WeightKind>,
        x: MatRef<'_, f64>,
        names: &[String],
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        let (case, set) = (sets.case, sets.set);
        check_lengths(&[("case", case.len()), ("set", set.len()), ("x", x.nrows())])?;
        let time = vec![1.0f64; case.len()];
        let status: Vec<i32> = case.iter().map(|&c| i32::from(c)).collect();
        let mut builder = SurvData::builder(&time, &status).strata(set);
        if let Some(weight) = sets.weight {
            builder = match kind {
                None => builder.prior_weight(weight),
                Some(kind) => {
                    builder.weights(CaseWeights::of_kind(weight, kind).map_err(Error::from)?)
                }
            };
        }
        if let Some(cluster) = sets.cluster {
            builder = builder.cluster(cluster);
        }
        if let Some(offset) = sets.offset {
            builder = builder.offset(offset);
        }
        let data = builder.build()?;
        let result = self.cox().fit_named(&data, x, names);
        bind::finish(result, |mut fit| {
            fit.record.model = CoxModel::ConditionalLogit;
            Ok(fit)
        })
    }
}

impl Estimator for Clogit {
    type Fit = CoxModelFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl<'a> MatchedSets<'a> {
    /// The rows of `case` in the sets `set`, without offset, weights or
    /// clusters.
    #[must_use]
    pub const fn new(case: &'a [bool], set: &'a [u32]) -> Self {
        Self {
            case,
            set,
            offset: None,
            weight: None,
            cluster: None,
        }
    }

    /// These rows with an offset.
    #[must_use]
    pub const fn offset(self, offset: &'a [f64]) -> Self {
        Self {
            offset: Some(offset),
            ..self
        }
    }

    /// These rows with case weights.
    #[must_use]
    pub const fn weight(self, weight: &'a [f64]) -> Self {
        Self {
            weight: Some(weight),
            ..self
        }
    }

    /// These rows with clusters.
    #[must_use]
    pub const fn cluster(self, cluster: &'a [u32]) -> Self {
        Self {
            cluster: Some(cluster),
            ..self
        }
    }
}
