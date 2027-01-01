//! Inverse probability weighting for missing covariates: the complete cases,
//! each weighted by the inverse of its probability of being complete given
//! variables observed on everyone, with outcome models whose variance accounts
//! for the estimation of that probability (Robins, Rotnitzky and Zhao 1994;
//! Seaman and White 2013).
//!
//! If the data are missing at random given the variables of the response
//! model, the weighted complete-case estimating equations are unbiased, where
//! the unweighted ones are biased whenever being complete depends on the
//! outcome or on predictors of it outside the outcome model. The response
//! model may contain the outcome.
//!
//! # Algorithm
//!
//! The response model and its weights are those of
//! `epistat_glm::response`, which the weighted Cox model of
//! `epistat-survival` uses too. With $R_i = 1$ for a complete person, the
//! response model is a logistic regression of $R$ on the design $z$, fitted
//! to everyone with the sample weights $s$, and
//!
//! $$
//! \begin{aligned}
//! p_i &= \Pr(R_i = 1 \mid z_i) = \operatorname{expit}(z_i^\top \alpha) \cr
//! w_i &= R_i / p_i && \text{unstabilised} \cr
//! w_i &= R_i \pi / p_i, \quad \pi = \textstyle\sum s R / \sum s && \text{stabilised}
//! \end{aligned}
//! $$
//!
//! The outcome model, a weighted least squares or generalised linear model, is
//! fitted with the weights $s w$, so an incomplete person, whose weight is 0,
//! does not enter it and its covariates may hold any finite value. The variance
//! stacks the estimating equations of $\alpha$ (and $\pi$) and the outcome
//! model, as in [`crate::balancing`]:
//! $\mathrm{IF}_ i = H^{-1} (U_i + B \phi_i)$ with $B = \sum_j U_j d_j^\top$
//! and $d = \partial \log w / \partial (\alpha, \pi)$, where for a complete
//! person
//!
//! $$
//! \partial \log w / \partial \alpha = -(1 - p) z, \qquad
//! \partial \log w / \partial \pi = 1 / \pi
//! $$
//!
//! and an incomplete person has no outcome score, so no derivative is formed
//! for it. Its influence on $\alpha$ still enters through $\phi_i$. Without
//! clusters the rule is the $n$ divisor; with clusters the factor
//! $G / (G - 1)$, as the rest of the crate.
//!
//! # Edge cases
//!
//! No complete or no incomplete person, a design without an intercept, and a
//! complete person with a fitted probability numerically 0 (a violation of
//! positivity) are errors, as is a response model that does not fit. The
//! weights are not truncated.
//!
//! # References
//!
//! 1. Robins JM, Rotnitzky A, Zhao LP. Estimation of regression coefficients
//!    when some regressors are not always observed. J Am Stat Assoc.
//!    1994;89(427):846-66.
//! 2. Seaman SR, White IR. Review of inverse probability weighting for dealing
//!    with missing data. Stat Methods Med Res. 2013;22(3):278-95.
//! 3. Hernán MA, Hernández-Díaz S, Robins JM. A structural approach to
//!    selection bias. Epidemiology. 2004;15(5):615-25.
//! 4. Newey WK, McFadden D. Large sample estimation and hypothesis testing. In:
//!    Handbook of Econometrics, vol. 4. 1994. p. 2111-245.

pub(crate) mod forms;

use epistat_core::{
    Acceptances, CodeOrder, Diagnostics, Estimator, FitError, FitPolicy, Fitted, Glance, Level,
    Missing, Stabilisation, Table, Weights,
};
use epistat_glm::Family;
use epistat_glm::response::ResponseModel;
use epistat_linalg::MatRef;
use epistat_linalg::design::{Intercept, Terms};

use crate::balancing::{GroupSummary, WeightVariance, WeightedRegression};
use crate::bind::{Kept, WeightRole, binary, columns, design, outcome_column, required};
use crate::error::{Error, Model, Result};
use crate::stack::{NuisanceRef, weighted_glm, weighted_regression};
use forms::{ResponseInput, ResponseOptions, response_weights};

/// The weights of [`ResponseWeighting`] and what the variance of the
/// estimates that use them needs.
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct ResponseWeights {
    model: ResponseModel,
    complete: GroupSummary,
    level: Level,
    policy: FitPolicy,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<ResponseWeighting>,
}

impl ResponseWeights {
    /// The weight of each person, 0 for an incomplete one, to be multiplied
    /// with the sample weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        self.model.weights()
    }

    /// The sample weight of each person, 1 when none was given.
    #[must_use]
    pub fn sample_weight(&self) -> &[f64] {
        self.model.sample_weight()
    }

    /// The fitted probability of being complete of each person.
    #[must_use]
    pub fn probability(&self) -> &[f64] {
        self.model.probability()
    }

    /// The coefficients of the response model.
    #[must_use]
    pub fn response_coefficients(&self) -> &[f64] {
        self.model.coefficients()
    }

    /// The summary of the weights of the complete persons.
    #[must_use]
    pub const fn complete(&self) -> GroupSummary {
        self.complete
    }

    /// The influence of the parameters of the weights and the derivative of
    /// the log weights, as the response model holds them.
    fn nuisance(&self) -> NuisanceRef<'_> {
        NuisanceRef::Matrices {
            influence: self.model.influence(),
            dlog: self.model.log_weight_gradient(),
        }
    }

    /// A weighted least squares regression of `outcome` on `design` over the
    /// complete persons with the weights `s w`, and the covariance of its
    /// influence functions, clustered when clusters are given. The rows of
    /// incomplete persons may hold any finite value.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for values of different lengths, a design without
    /// columns and a value that is not finite; [`Error::Aliased`] for a design
    /// column that is aliased among the complete persons.
    pub fn weighted_regression_data(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        cluster: Option<&[u32]>,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        weighted_regression(
            self.sample_weight(),
            self.weights(),
            self.nuisance(),
            outcome,
            design,
            cluster,
            variance,
            self.level,
        )
    }

    /// A generalised linear model of `outcome` on `design` over the complete
    /// persons, `family` Gaussian, binomial or Poisson with its canonical
    /// link, fitted with the weights `s w`, and the covariance of its
    /// influence functions. The fit accepts what the weights' `policy`
    /// accepts.
    ///
    /// # Errors
    ///
    /// Those of [`ResponseWeights::weighted_regression_data`]; [`Error::Invalid`]
    /// for another family, and the errors of the fit, among them a fit the
    /// policy refuses.
    pub fn weighted_glm_data(
        &self,
        outcome: &[f64],
        design: MatRef<'_, f64>,
        family: Family,
        cluster: Option<&[u32]>,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        weighted_glm(
            self.sample_weight(),
            self.weights(),
            self.nuisance(),
            outcome,
            design,
            family,
            cluster,
            variance,
            self.level,
            self.policy,
        )
    }
}

epistat_core::spec! {
    /// Inverse probability of response weights for missing covariates, from
    /// a logistic model of being complete: the indicator of a complete
    /// person, the terms of the response model, which is fitted to everyone,
    /// and, for the outcome model fitted with the weights, the outcome and
    /// the clusters.
    ///
    /// ```
    /// use epistat_causal::missing_data::ResponseWeighting;
    /// use epistat_causal::{Family, Terms};
    /// use epistat_core::Table;
    ///
    /// let n = 200;
    /// let z: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
    /// let complete: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 6 + usize::from(z[i] > 0.0) * 2).collect();
    /// let y: Vec<f64> = (0..n).map(|i| 1.0 + z[i] + ((i * 13) % 7) as f64 / 7.0).collect();
    /// let data = Table::builder().col("z", &z).col("complete", &complete).col("y", &y).build()?;
    /// let w = ResponseWeighting::new()
    ///     .complete("complete")
    ///     .terms(Terms::new().numeric("z"))
    ///     .outcome("y")
    ///     .fit(&data)?;
    /// let mean = w.weighted_glm(&data, Terms::new(), Family::Gaussian)?;
    /// assert!(mean.se(0).is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct ResponseWeighting {
        required {}
        optional {
            /// The covariates of the response model, observed on everyone;
            /// the intercept is added.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the weights are multiplied by the weighted proportion
            /// of complete persons ([`Stabilisation::Marginal`]).
            stabilisation / get_stabilisation: Stabilisation = Stabilisation::None, r "stabilize";
            /// What the variance of the outcome model takes into account:
            /// the estimation of the response model by default.
            variance / get_variance: WeightVariance = WeightVariance::Estimated, r _;
            /// The level of the intervals of the outcome model.
            level / get_level: Level = Level::P95, r _;
            /// What the outcome model fitted with the weights accepts:
            /// non-convergence and separation are refused by default.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What the logistic model of being complete accepts:
            /// non-convergence and separation are refused unless
            /// accepted, with the weights inside the refusal.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column that is true for a person whose data are complete.
            complete / get_complete: String as into, r "complete";
            /// The column of the outcome of the outcome model.
            outcome / get_outcome: String as into, r "outcome";
            /// The column of the sample weights and what they mean;
            /// frequency weights are refused.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of the outcome model's variance.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl ResponseWeighting {
    /// The weights from `data`, the indicator and the weights read from the
    /// columns the specification names and the design built from its terms
    /// with an intercept.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Unsupported`] for frequency weights;
    /// [`Error::Invalid`] for no complete or no incomplete person of
    /// positive weight; [`Error::Separation`] for a complete person whose
    /// fitted probability is numerically 0; and the errors of the response
    /// model's fit. [`FitError::Refused`] with the weights for a response
    /// model the nuisance policy refuses.
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<ResponseWeights, FitError<ResponseWeights, Error>> {
        let complete = required("complete", self.complete.as_deref())?;
        let read = columns(&[Some(complete)], self.weights.as_ref(), &[&self.terms]);
        let kept = Kept::of(data, &read, self.missing, None)?;
        let table = kept.table(data);
        let indicator = binary(table, "complete", complete)?;
        let z = design(table, &self.terms, Intercept::Included, Model::Response)?;
        let weights = WeightRole::read(table, self.weights.as_ref(), None)?;
        let input = ResponseInput {
            complete: indicator.values(),
            design: z.x(),
            weight: weights.case_weights()?,
        };
        let opts = ResponseOptions {
            stabilisation: self.stabilisation,
            level: self.level,
            nuisance_policy: self.nuisance_policy,
            policy: self.policy,
        };
        let finish = |mut fit: ResponseWeights| {
            fit.diagnostics = kept.record(Diagnostics::new(
                Acceptances::none().with_policy(self.nuisance_policy),
            ));
            fit.rows = kept.rows().map(<[usize]>::to_vec);
            fit.spec = Some(self.clone());
            fit
        };
        match response_weights(&input, &opts) {
            Ok(fit) => Ok(finish(fit)),
            Err(FitError::Refused(refused)) => {
                let (fit, refusal) = refused.into_parts();
                Err(FitError::refused(finish(fit), refusal))
            }
            Err(failed) => Err(failed),
        }
    }
}

impl Estimator for ResponseWeighting {
    type Fit = ResponseWeights;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<ResponseWeights, FitError<ResponseWeights, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<ResponseWeights, FitError<ResponseWeights, Error>> {
        Err(FitError::Failed(Error::Unsupported {
            what: "refitting the response weights on a resample",
        }))
    }
}

impl ResponseWeights {
    /// The specification that was fitted.
    #[must_use]
    pub const fn spec(&self) -> Option<&ResponseWeighting> {
        self.spec.as_ref()
    }

    /// The rows of the table the persons are, when rows with a null were
    /// left out; `None` when every row was read.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }

    /// A generalised linear model of the specification's outcome on `terms`
    /// over the complete persons, `family` Gaussian, binomial or Poisson with
    /// its canonical link, fitted with the weights `s w` on `data`, the table
    /// the weights were fitted from, with an intercept added. The variance
    /// and clusters are the specification's. The rows the fit left out are
    /// left out here too.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a table of another number of rows than the fit
    /// read, a role not set, a column missing or of a kind its role cannot
    /// read and a value that is not finite; [`Error::Linalg`] for a design
    /// that cannot be built; [`Error::Aliased`] for a design column that is
    /// aliased among the complete persons; [`Error::Invalid`] for another
    /// family.
    pub fn weighted_glm(
        &self,
        data: &Table<'_>,
        terms: impl Into<Terms>,
        family: Family,
    ) -> Result<WeightedRegression> {
        let spec = self
            .spec
            .as_ref()
            .ok_or_else(|| Error::invalid("spec", "weights fitted through the table door"))?;
        let selected;
        let table = match self.rows() {
            Some(rows) => {
                selected = data.select_when_read(rows)?;
                &selected
            }
            None => data,
        };
        epistat_core::check::same_length("table", self.weights().len(), table.n_rows())?;
        let outcome = outcome_column(table, required("outcome", spec.outcome.as_deref())?)?;
        let x = design(table, &terms.into(), Intercept::Included, Model::Outcome)?;
        let cluster = crate::bind::clusters(table, spec.cluster.as_deref(), spec.cluster_order)?;
        let fit = self.weighted_glm_data(
            outcome.values(),
            x.x(),
            family,
            cluster.as_ref().map(|c| c.codes().values()),
            spec.variance,
        )?;
        Ok(fit.with_coding(x.coding().clone()))
    }
}

impl Fitted for ResponseWeights {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.weights().len();
        Glance::new(n, n)
    }

    /// One row per row of the data: `weight`, `sample_weight` and
    /// `propensity`, the fitted probability of being complete.
    fn to_table(&self) -> Table<'static> {
        crate::fitted::weights_table(
            self.weights(),
            self.sample_weight(),
            Some(self.probability()),
        )
    }
}

impl core::fmt::Display for ResponseWeights {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let group = self.complete();
        write!(
            f,
            "Inverse probability of response weights: {} complete persons, weights {:.4} to {:.4}",
            group.n(),
            group.min(),
            group.max()
        )?;
        match group.effective_sample_size() {
            Some(ess) => writeln!(f, ", effective sample size {ess:.1}")?,
            None => writeln!(f)?,
        }
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "{lines}")?;
        }
        Ok(())
    }
}
