//! The specifications of the cost models: the roles they read from a table,
//! the design, and the controls of the fit.

use epistat_core::role::Weights;
use epistat_core::{Estimator, FitError, FitPolicy, Level, Missing, Table};
use epistat_linalg::design::{Intercept, Terms};

use crate::Error;
use crate::bind::Roles;
use crate::data::CostData;
use crate::error::ORIGIN;
use crate::fit::Retry;
use crate::lognormal::{self, LogNormalFit, LogNormalOptions};
use crate::matrix_ops::DesignScratch;
use crate::tweedie::{self, TweedieFit, TweedieOptions};
use crate::two_part::{self, Regularisation, TwoPartFit, TwoPartOptions, TwoPartWarmStart};
use crate::variance::CostVariance;

epistat_core::spec! {
    /// A two-part model of a semicontinuous outcome such as a cost: a logit
    /// for a positive outcome on every row and a gamma regression with log
    /// link on the positive rows, as `glm(y > 0 ~ x, binomial)` with
    /// `glm(y ~ x, Gamma(link = "log"), subset = y > 0)`.
    ///
    /// The outcome, weights and clusters are columns of the table named by
    /// their setters, and the covariates of both parts one list of
    /// [`Terms`], with an intercept unless [`intercept`](Self::intercept)
    /// says otherwise. The controls are those of R's `glm.control`, except
    /// 50 iterations rather than 25, since a near-separated logit takes
    /// more steps.
    #[derive(Clone, Debug, PartialEq)]
    pub struct TwoPart {
        optional {
            /// The covariates of both parts.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// The level of the Wald intervals of the coefficient tables.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column the model reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The most IRLS iterations of each part.
            max_iterations / get_max_iterations: usize = 50, r "maxit";
            /// The relative change of the deviance below which a part has
            /// converged, $|D - D_{old}| / (|D| + 0.1)$; for the gamma part
            /// also the bound on the change of its coefficients.
            tolerance / get_tolerance: f64 = 1e-8, r "epsilon";
            /// The intercept-only prevalence that replaces a separated logit
            /// is kept in $[\epsilon, 1 - \epsilon]$ for this $\epsilon$.
            min_prevalence / get_min_prevalence: f64 = 1e-6, r _;
            /// The penalty of both parts.
            regularisation / get_regularisation: Regularisation = Regularisation::None, r _;
            /// The covariance of each part: by default the sandwich for
            /// clustered data or sampling weights and the model-based
            /// covariance otherwise.
            variance / get_variance: CostVariance = CostVariance::Auto, r "vcov";
            /// What the fit accepts of a result it flags. A logit without a
            /// finite estimate, separated classes or an outcome positive on
            /// every row, is replaced by the intercept-only prevalence model
            /// and the fit refused with [`FitError::Refused`] unless
            /// [`FitPolicy::accept_separation`] accepts it. A fit whose parts
            /// have not both converged after the retries of
            /// [`retry`](Self::retry) is refused in the same way unless
            /// [`FitPolicy::accept_non_convergence`] accepts it.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// Whether a logit whose smaller class has no more rows than the
            /// design has columns is replaced by the intercept-only
            /// prevalence model, whatever [`policy`](Self::policy) says.
            intercept_only_when_sparse / get_intercept_only_when_sparse: bool = false, r _;
            /// Whether a fit that fails is retried with a ridge.
            retry / get_retry: Retry = Retry::None, r _;
        }
        maybe {
            /// The column of the outcome, non-negative.
            outcome / get_outcome: String as into, r "formula";
            /// The weights of both parts, of their kind.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of a clustered sandwich.
            cluster / get_cluster: String as into, r "cluster";
            /// The starting coefficients of the two parts, such as the
            /// full-sample fit for a bootstrap replicate. Coefficients of
            /// the wrong length are not used, and that part starts cold.
            start / get_start: TwoPartWarmStart, r "start";
        }
    }
}

epistat_core::spec! {
    /// A Tweedie model with log link and variance power $p$ in $[1, 2]$,
    /// fitted by quasi-likelihood: `glm(y ~ x, statmod::tweedie(var.power =
    /// p, link.power = 0))`.
    ///
    /// The roles and the design are those of [`TwoPart`]. The controls are
    /// those of R's `glm.control`, with 50 iterations rather than 25.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Tweedie {
        required {
            /// The variance power $p$, the variance being $\phi \mu^p$.
            power / get_power: f64, r "var.power";
        }
        optional {
            /// The covariates.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// The level of the Wald intervals of the coefficient table.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column the model reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The most IRLS iterations.
            max_iterations / get_max_iterations: usize = 50, r "maxit";
            /// The fit has converged when the relative change of the
            /// deviance and the change of the coefficients are both below
            /// this, or when the first is in the last iteration.
            tolerance / get_tolerance: f64 = 1e-8, r "epsilon";
            /// The L2 penalty on the sum scale of the weights, on every
            /// coefficient but the intercept.
            ridge / get_ridge: f64 = 0.0, r _;
            /// The covariance: by default the sandwich for clustered data or
            /// sampling weights and the model-based covariance otherwise.
            variance / get_variance: CostVariance = CostVariance::Auto, r "vcov";
            /// Whether a fit that fails is retried with a ridge.
            retry / get_retry: Retry = Retry::None, r _;
            /// What the fit accepts of a result it flags: a fit that has not
            /// converged after the retries of [`retry`](Self::retry) is
            /// refused with [`FitError::Refused`] unless
            /// [`FitPolicy::accept_non_convergence`] accepts it.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
        }
        maybe {
            /// The column of the outcome, non-negative.
            outcome / get_outcome: String as into, r "formula";
            /// The weights, of their kind.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of a clustered sandwich.
            cluster / get_cluster: String as into, r "cluster";
            /// The starting coefficients, used when there is one per column
            /// of the design.
            start / get_start: Vec<f64> as into, r "start";
        }
    }
}

epistat_core::spec! {
    /// A log-normal regression of the positive outcomes with Duan's smearing
    /// factor: `lm(log(y) ~ x, subset = y > 0)`.
    ///
    /// The roles and the design are those of [`TwoPart`]; the weights are
    /// prior or frequency weights.
    #[derive(Clone, Debug, PartialEq)]
    pub struct LogNormal {
        optional {
            /// The covariates.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// The level of the Wald intervals of the coefficient table.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column the model reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The L2 penalty on every coefficient but the intercept.
            ridge / get_ridge: f64 = 0.0, r _;
            /// The covariance: by default the sandwich for clustered data or
            /// sampling weights and the model-based covariance otherwise.
            variance / get_variance: CostVariance = CostVariance::Auto, r "vcov";
            /// Whether a fit that fails is retried with a ridge.
            retry / get_retry: Retry = Retry::None, r _;
            /// What the fit accepts of a result it flags: a least-squares
            /// fit that has not converged, which glm's iteration reaches in
            /// one step, is refused with [`FitError::Refused`] unless
            /// [`FitPolicy::accept_non_convergence`] accepts it.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
        }
        maybe {
            /// The column of the outcome, non-negative.
            outcome / get_outcome: String as into, r "formula";
            /// The weights, of their kind.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of a clustered sandwich.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl Default for TwoPart {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for LogNormal {
    fn default() -> Self {
        Self::new()
    }
}

/// The retries of [`TwoPart::stable`] and [`LogNormal::stable`]: from a
/// ridge of `1e-3`, up to three retries.
const STABLE_RETRY: Retry = Retry::Ridge {
    lambda: 1e-3,
    max_retries: 3,
};

impl TwoPart {
    /// A ridge of `1e-4` on both parts, retried from a ridge of `1e-3` up
    /// to three times.
    #[must_use]
    pub fn stable() -> Self {
        Self::new()
            .regularisation(Regularisation::Ridge { lambda: 1e-4 })
            .retry(STABLE_RETRY)
    }

    /// The controls of the fit.
    pub(crate) const fn controls(&self) -> TwoPartOptions {
        TwoPartOptions {
            max_iterations: self.max_iterations,
            tolerance: self.tolerance,
            min_prevalence: self.min_prevalence,
            regularisation: self.regularisation,
            variance: self.variance,
            policy: self.policy,
            intercept_only_when_sparse: self.intercept_only_when_sparse,
            strategy: self.retry,
        }
    }

    const fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: match &self.outcome {
                Some(outcome) => Some(outcome.as_str()),
                None => None,
            },
            weights: self.weights.as_ref(),
            cluster: match &self.cluster {
                Some(cluster) => Some(cluster.as_str()),
                None => None,
            },
            terms: &self.terms,
            intercept: self.intercept,
            missing: self.missing,
        }
    }

    /// Fit the model to the columns of `data` its setters name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the error of [`fit_data`](Self::fit_data),
    /// or with [`Error::Input`] when the outcome is not set, a column is
    /// missing or of the wrong kind, or a null is met under
    /// [`Missing::Error`].
    pub fn fit(&self, data: &Table<'_>) -> Result<TwoPartFit, FitError<TwoPartFit, Error>> {
        self.fit_counted(data, None)
    }

    /// Fit the model to the data given as numbers, the engine's path.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a penalty outside its domain
    /// ([`Regularisation`]); [`Error::Unsupported`] for a model-based
    /// covariance with sampling weights; [`Error::NoPositiveOutcome`] when no
    /// outcome with a positive weight is positive; [`Error::Saturated`],
    /// [`Error::NotFinite`] or [`Error::Singular`] when a part fails and the
    /// retries do not recover it; all inside [`FitError::Failed`].
    /// [`FitError::Refused`] with the fit when the logit is separated or a
    /// part has not converged, and the policy does not accept it.
    pub fn fit_data(&self, data: &CostData<'_>) -> Result<TwoPartFit, FitError<TwoPartFit, Error>> {
        self.fit_data_with(data, &mut DesignScratch::default())
    }

    /// [`fit_data`](Self::fit_data), with the copies of the design that the
    /// fit forms held in `scratch`, which a caller that fits many times keeps
    /// from one fit to the next. The result is that of `fit_data`.
    ///
    /// # Errors
    ///
    /// As [`fit_data`](Self::fit_data).
    pub fn fit_data_with(
        &self,
        data: &CostData<'_>,
        scratch: &mut DesignScratch,
    ) -> Result<TwoPartFit, FitError<TwoPartFit, Error>> {
        FitError::check(self.fit_unchecked(data, scratch)?, ORIGIN)
    }

    fn fit_unchecked(
        &self,
        data: &CostData<'_>,
        scratch: &mut DesignScratch,
    ) -> Result<TwoPartFit, Error> {
        let fit = two_part::fit_in(data, &self.controls(), self.start.as_ref(), scratch)?;
        Ok(fit.with_level(self.level))
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<TwoPartFit, FitError<TwoPartFit, Error>> {
        let roles = self.roles();
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let mut fit = self
            .fit_unchecked(&bound.view(&names)?, &mut DesignScratch::default())?
            .with_coding(bound.coding().clone());
        fit.record_dropped(&kept);
        FitError::check(fit, ORIGIN)
    }
}

impl Tweedie {
    /// The controls of the fit.
    pub(crate) const fn controls(&self) -> TweedieOptions {
        TweedieOptions {
            max_iterations: self.max_iterations,
            tolerance: self.tolerance,
            l2_penalty: self.ridge,
            variance: self.variance,
            strategy: self.retry,
            policy: self.policy,
        }
    }

    const fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: match &self.outcome {
                Some(outcome) => Some(outcome.as_str()),
                None => None,
            },
            weights: self.weights.as_ref(),
            cluster: match &self.cluster {
                Some(cluster) => Some(cluster.as_str()),
                None => None,
            },
            terms: &self.terms,
            intercept: self.intercept,
            missing: self.missing,
        }
    }

    /// Fit the model to the columns of `data` its setters name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the error of [`fit_data`](Self::fit_data),
    /// or with [`Error::Input`] when the outcome is not set, a column is
    /// missing or of the wrong kind, or a null is met under
    /// [`Missing::Error`].
    pub fn fit(&self, data: &Table<'_>) -> Result<TweedieFit, FitError<TweedieFit, Error>> {
        self.fit_counted(data, None)
    }

    /// Fit the model to the data given as numbers, the engine's path.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a power outside $[1, 2]$; [`Error::Unsupported`]
    /// for a model-based covariance with sampling weights, and for a ridge on
    /// a design whose first column is not a constant intercept;
    /// [`Error::Saturated`], [`Error::NotFinite`] or [`Error::Singular`]
    /// when the fit fails and the retries do not recover it; all inside
    /// [`FitError::Failed`]. [`FitError::Refused`] with the fit when it has
    /// not converged and the policy does not accept it.
    pub fn fit_data(&self, data: &CostData<'_>) -> Result<TweedieFit, FitError<TweedieFit, Error>> {
        self.fit_data_with(data, &mut DesignScratch::default())
    }

    /// [`fit_data`](Self::fit_data), with the centred design held in
    /// `scratch`, which a caller that fits many times keeps from one fit to
    /// the next. The result is that of `fit_data`.
    ///
    /// # Errors
    ///
    /// As [`fit_data`](Self::fit_data).
    pub fn fit_data_with(
        &self,
        data: &CostData<'_>,
        scratch: &mut DesignScratch,
    ) -> Result<TweedieFit, FitError<TweedieFit, Error>> {
        FitError::check(self.fit_unchecked(data, scratch)?, ORIGIN)
    }

    fn fit_unchecked(
        &self,
        data: &CostData<'_>,
        scratch: &mut DesignScratch,
    ) -> Result<TweedieFit, Error> {
        let fit = tweedie::fit_in(
            data,
            self.power,
            &self.controls(),
            self.start.as_deref(),
            scratch,
        )?;
        Ok(fit.with_level(self.level))
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<TweedieFit, FitError<TweedieFit, Error>> {
        let roles = self.roles();
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let mut fit = self
            .fit_unchecked(&bound.view(&names)?, &mut DesignScratch::default())?
            .with_coding(bound.coding().clone());
        fit.record_dropped(&kept);
        FitError::check(fit, ORIGIN)
    }
}

impl LogNormal {
    /// A ridge of `1e-4`, retried from a ridge of `1e-3` up to three times.
    #[must_use]
    pub fn stable() -> Self {
        Self::new().ridge(1e-4).retry(STABLE_RETRY)
    }

    /// The controls of the fit.
    pub(crate) const fn controls(&self) -> LogNormalOptions {
        LogNormalOptions {
            l2_penalty: self.ridge,
            variance: self.variance,
            strategy: self.retry,
            policy: self.policy,
        }
    }

    const fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: match &self.outcome {
                Some(outcome) => Some(outcome.as_str()),
                None => None,
            },
            weights: self.weights.as_ref(),
            cluster: match &self.cluster {
                Some(cluster) => Some(cluster.as_str()),
                None => None,
            },
            terms: &self.terms,
            intercept: self.intercept,
            missing: self.missing,
        }
    }

    /// Fit the model to the columns of `data` its setters name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the error of [`fit_data`](Self::fit_data),
    /// or with [`Error::Input`] when the outcome is not set, a column is
    /// missing or of the wrong kind, or a null is met under
    /// [`Missing::Error`].
    pub fn fit(&self, data: &Table<'_>) -> Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        self.fit_counted(data, None)
    }

    /// Fit the model to the data given as numbers, the engine's path.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for sampling weights, for a model-based
    /// covariance with them, and for a ridge on a design whose first column
    /// is not a constant intercept; [`Error::NoPositiveOutcome`] without a
    /// positive outcome; [`Error::NotFinite`] or [`Error::Singular`] when the
    /// fit fails and the retries do not recover it; all inside
    /// [`FitError::Failed`]. [`FitError::Refused`] with the fit when it has
    /// not converged and the policy does not accept it.
    pub fn fit_data(
        &self,
        data: &CostData<'_>,
    ) -> Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        self.fit_data_with(data, &mut DesignScratch::default())
    }

    /// [`fit_data`](Self::fit_data), with the positive rows and their
    /// centred design held in `scratch`, which a caller that fits many times
    /// keeps from one fit to the next. The result is that of `fit_data`.
    ///
    /// # Errors
    ///
    /// As [`fit_data`](Self::fit_data).
    pub fn fit_data_with(
        &self,
        data: &CostData<'_>,
        scratch: &mut DesignScratch,
    ) -> Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        FitError::check(self.fit_unchecked(data, scratch)?, ORIGIN)
    }

    fn fit_unchecked(
        &self,
        data: &CostData<'_>,
        scratch: &mut DesignScratch,
    ) -> Result<LogNormalFit, Error> {
        let fit = lognormal::fit_in(data, &self.controls(), scratch)?;
        Ok(fit.with_level(self.level))
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<LogNormalFit, FitError<LogNormalFit, Error>> {
        let roles = self.roles();
        let kept = roles.kept(data, counts)?;
        let bound = roles.bind(kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let mut fit = self
            .fit_unchecked(&bound.view(&names)?, &mut DesignScratch::default())?
            .with_coding(bound.coding().clone());
        fit.record_dropped(&kept);
        FitError::check(fit, ORIGIN)
    }
}

/// The [`Estimator`] of each specification: [`fit`](Estimator::fit) is the
/// specification's own, and [`fit_resampled`](Estimator::fit_resampled)
/// multiplies the weights by the resample counts.
macro_rules! estimator {
    ($spec:ty, $fit:ty) => {
        impl Estimator for $spec {
            type Fit = $fit;
            type Error = Error;

            fn fit(&self, data: &Table<'_>) -> Result<$fit, FitError<$fit, Error>> {
                Self::fit(self, data)
            }

            fn fit_resampled(
                &self,
                data: &Table<'_>,
                counts: &[u32],
            ) -> Result<$fit, FitError<$fit, Error>> {
                self.fit_counted(data, Some(counts))
            }
        }
    };
}

estimator!(TwoPart, TwoPartFit);
estimator!(Tweedie, TweedieFit);
estimator!(LogNormal, LogNormalFit);
