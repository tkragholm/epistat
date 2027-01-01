//! The effect of a treatment on a mean cost, in the treated: their observed
//! mean against the mean a cost model of the untreated predicts for them,
//! with a clustered bootstrap.
//!
//! # Method
//!
//! With $D_i$ the treatment of row $i$, $X_i$ its covariates, $y_i$ its cost
//! and $w_i$ its weight, a cost model $\mu(x)$ is fitted to the untreated rows
//! alone, without a term for the treatment. The two means are
//!
//! $$
//! m_1 = \frac{\sum_{D_i = 1} w_i y_i}{\sum_{D_i = 1} w_i}, \qquad
//! m_0 = \frac{\sum_{D_i = 1} w_i \mu(X_i)}{\sum_{D_i = 1} w_i},
//! $$
//!
//! and $m_1 - m_0$ is the average effect of the treatment in the treated
//! under no unmeasured confounding: outcome regression, or the g-formula of
//! a point treatment, standardised to the covariates of the treated \[1\].
//! No homogeneity of the effect over the covariates is assumed.
//!
//! # Bootstrap
//!
//! Replicate $r$ gives each cluster a weight from a Dirichlet distribution
//! with parameters 1, scaled to mean 1, the fractional random weight or
//! Bayesian bootstrap \[2\]\[3\]. It multiplies the weights of the cluster's
//! rows both in the fit and in the two averages, so the interval carries the
//! uncertainty of the covariates of the treated as well. Every row keeps a
//! positive weight, so no replicate loses a level of a factor or every row
//! with a cost of 0, which are the resamples a pairs bootstrap cannot fit.
//! The seed of replicate $r$ is
//! `epistat_rng::replicate_seed` of the bootstrap's seed and $r$, and the
//! clusters are numbered in the order of their labels, so the draws depend
//! on neither the order of the rows nor the number of threads.
//!
//! A replicate starts its iterations from the coefficients of the fit. From
//! 5,000 untreated rows on, a gamma or two-part model of a design of
//! indicator columns is refitted in the compact form of
//! [`PreparedCovariates`], eight replicates at a time. Without covariates the
//! fit is a ratio of weighted sums, which are formed once per cluster. A
//! replicate for which either does not hold runs the model's own fit, and
//! the three agree up to rounding.
//!
//! # References
//!
//! 1. Snowden JM, Rose S, Mortimer KM. Implementation of G-computation on a
//!    simulated data set: demonstration of a causal inference technique. Am J
//!    Epidemiol. 2011;173(7):731-8. doi:10.1093/aje/kwq472
//! 2. Rubin DB. The Bayesian bootstrap. Ann Stat. 1981;9(1):130-4.
//!    doi:10.1214/aos/1176345338
//! 3. Xu L, Gotwalt C, Hong Y, King CB, Meeker WQ. Applications of the
//!    fractional-random-weight bootstrap. Am Stat. 2020;74(4):345-58.
//!    doi:10.1080/00031305.2020.1731599

mod replicates;

use core::fmt;
use std::sync::{Arc, OnceLock};

use epistat_core::role::{Role, Weights};
use epistat_core::{
    Bootstrap, CaseWeights, Codes, Col, Diagnostics, Estimator, FitError, Fitted, Glance,
    InputError, Interval, Level, Matrix, Missing, Seed, Table, check,
};
use epistat_inference::interval::percentile_limits;
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{Mat, MatRef};

use crate::bind::{Kept, Roles};
use crate::data::CostData;
use crate::lognormal::LogNormalFit;
use crate::prepared::{PreparedCovariates, PreparedPredictionDesign};
use crate::tweedie::TweedieFit;
use crate::two_part::{TwoPartFit, TwoPartWarmStart};
use crate::{CostVariance, Error, LogNormal, Tweedie, TwoPart};

/// The model of the cost in the untreated.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum OutcomeModel {
    /// A log-link GLM with the variance $\mu^p$: the gamma model at power 2.
    Tweedie(Tweedie),
    /// A logit for a positive cost and a gamma model of the positive costs.
    TwoPart(TwoPart),
    /// A regression of the log cost, smeared to the mean of a positive cost.
    LogNormal(LogNormal),
}

impl From<Tweedie> for OutcomeModel {
    fn from(model: Tweedie) -> Self {
        Self::Tweedie(model)
    }
}

impl From<TwoPart> for OutcomeModel {
    fn from(model: TwoPart) -> Self {
        Self::TwoPart(model)
    }
}

impl From<LogNormal> for OutcomeModel {
    fn from(model: LogNormal) -> Self {
        Self::LogNormal(model)
    }
}

impl OutcomeModel {
    fn fit_data(&self, data: &CostData<'_>) -> Result<FittedModel, Error> {
        Ok(match self {
            Self::Tweedie(model) => {
                FittedModel::Tweedie(model.fit_data(data).map_err(FitError::into_error)?)
            }
            Self::TwoPart(model) => FittedModel::TwoPart(Box::new(
                model.fit_data(data).map_err(FitError::into_error)?,
            )),
            Self::LogNormal(model) => {
                FittedModel::LogNormal(model.fit_data(data).map_err(FitError::into_error)?)
            }
        })
    }

    /// The model without a covariance, started from the coefficients of
    /// `fit`, for the replicates.
    fn started(&self, fit: &FittedModel) -> Self {
        match (self.clone(), fit) {
            (Self::Tweedie(model), FittedModel::Tweedie(fit)) => {
                let model = model.variance(CostVariance::None);
                Self::Tweedie(model.start(fit.coefficients.clone()))
            }
            (Self::TwoPart(model), FittedModel::TwoPart(fit)) => {
                let model = model.variance(CostVariance::None);
                Self::TwoPart(model.start(TwoPartWarmStart::from(&**fit)))
            }
            (Self::Tweedie(model), _) => Self::Tweedie(model.variance(CostVariance::None)),
            (Self::TwoPart(model), _) => Self::TwoPart(model.variance(CostVariance::None)),
            (Self::LogNormal(model), _) => Self::LogNormal(model.variance(CostVariance::None)),
        }
    }
}

/// The fit of an [`OutcomeModel`] to the untreated rows.
#[derive(Clone, Debug)]
pub enum FittedModel {
    /// Of [`OutcomeModel::Tweedie`].
    Tweedie(TweedieFit),
    /// Of [`OutcomeModel::TwoPart`].
    TwoPart(Box<TwoPartFit>),
    /// Of [`OutcomeModel::LogNormal`].
    LogNormal(LogNormalFit),
}

impl FittedModel {
    fn predict_mean(&self, x: MatRef<'_, f64>, weights: &[f64]) -> Result<f64, Error> {
        match self {
            Self::Tweedie(fit) => fit.predict_mean(x, Some(weights)),
            Self::TwoPart(fit) => fit.predict_mean(x, Some(weights)),
            Self::LogNormal(fit) => fit.predict_mean(x, Some(weights)),
        }
    }

    fn diagnostics(&self) -> &Diagnostics {
        match self {
            Self::Tweedie(fit) => Fitted::diagnostics(fit),
            Self::TwoPart(fit) => Fitted::diagnostics(&**fit),
            Self::LogNormal(fit) => Fitted::diagnostics(fit),
        }
    }
}

epistat_core::spec! {
    /// The mean cost of the treated against the mean predicted for them from
    /// the untreated; see the [module](self).
    ///
    /// ```
    /// use epistat_semicontinuous::contrast::CostContrast;
    /// use epistat_semicontinuous::prelude::*;
    ///
    /// // Costs that grow with age, and 1.5 times as high in the treated.
    /// let n = 60_u32;
    /// let treated: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    /// let age: Vec<f64> = (0..n).map(|i| f64::from(i % 7)).collect();
    /// let cost: Vec<f64> = age
    ///     .iter()
    ///     .zip(&treated)
    ///     .map(|(age, treated)| (0.2 * age).exp() * if *treated { 1.5 } else { 1.0 })
    ///     .collect();
    /// let data = Table::builder()
    ///     .col("treated", &treated)
    ///     .col("age", &age)
    ///     .col("cost", &cost)
    ///     .build()?;
    /// let fit = CostContrast::new(Tweedie::new(2.0))
    ///     .outcome("cost")
    ///     .treated("treated")
    ///     .terms("age")
    ///     .bootstrap(Bootstrap::new(200, Seed(1)))
    ///     .independent_rows(true)
    ///     .fit(&data)?;
    /// assert!((fit.ratio().expect("a ratio") - 1.5).abs() < 1e-6);
    /// assert!(fit.difference_interval().is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct CostContrast {
        required {
            /// The model fitted to the untreated. Its own roles are not read.
            model / get_model: OutcomeModel as into, r _;
        }
        optional {
            /// The covariates of the model, without the treatment.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// What a null in a column the contrast reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "conf.level";
            /// The fewest replicates an interval is formed from.
            min_draws / get_min_draws: usize = 3, r _;
            /// Whether the rows are independent, so that the bootstrap gives
            /// each row a weight of its own. It takes the place of
            /// [`cluster`](Self::cluster).
            independent_rows / get_independent_rows: bool = false, r _;
        }
        maybe {
            /// The column of the cost, non-negative.
            outcome / get_outcome: String as into, r "formula";
            /// The binary column of the treated.
            treated / get_treated: String as into, r _;
            /// The weights of the fit and of the two averages.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters, which a bootstrap needs unless
            /// the rows are [independent](Self::independent_rows).
            cluster / get_cluster: String as into, r "cluster";
            /// The replicates and the seed of a fractional random weight
            /// bootstrap: a replicate multiplies the weights of each cluster
            /// by one random weight above zero. Without it there are no
            /// intervals.
            bootstrap / get_bootstrap: Bootstrap, r _;
            /// The model of the replicates, such as the model without its
            /// retries, so that a replicate which does not converge counts
            /// as failed. The model itself unless set.
            replicate_model / get_replicate_model: OutcomeModel as into, r _;
        }
    }
}

/// The rows of one arm: their design, weights and clusters.
#[derive(Debug)]
struct Arm {
    /// The rows of the caller's data.
    rows: Vec<usize>,
    x: Arc<Mat<f64>>,
    weights: Vec<f64>,
    clusters: Vec<u32>,
}

impl Arm {
    fn of(x: MatRef<'_, f64>, rows: Vec<usize>, weights: Option<&[f64]>, clusters: &[u32]) -> Self {
        let mut own = Mat::zeros(rows.len(), x.ncols());
        for j in 0..x.ncols() {
            let to = own.col_as_slice_mut(j).iter_mut().zip(&rows);
            match x.col(j).try_as_col_major() {
                Some(from) => {
                    let from = from.as_slice();
                    to.for_each(|(to, &row)| *to = from[row]);
                }
                None => to.for_each(|(to, &row)| *to = x[(row, j)]),
            }
        }
        Self {
            x: Arc::new(own),
            weights: rows
                .iter()
                .map(|&row| weights.map_or(1.0, |weights| weights[row]))
                .collect(),
            clusters: rows.iter().map(|&row| clusters[row]).collect(),
            rows,
        }
    }

    fn gather(&self, values: &[f64]) -> Vec<f64> {
        self.rows.iter().map(|&row| values[row]).collect()
    }

    /// Write the weights of the replicate that gives cluster `g` the weight
    /// `draws[g]`.
    fn write_weights(&self, draws: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(
            self.weights
                .iter()
                .zip(&self.clusters)
                .map(|(&weight, &cluster)| weight * draws[cluster as usize]),
        );
    }
}

/// The design of a contrast with its rows by treatment, read once for the
/// costs of several outcomes on the same rows.
///
/// What a replicate computes from the design alone is kept for the next
/// outcome.
#[derive(Debug)]
pub struct ContrastDesign {
    treated: Arm,
    untreated: Arm,
    n_rows: usize,
    n_clusters: usize,
    clustered: bool,
    weights: Option<epistat_core::WeightKind>,
    names: Option<Vec<String>>,
    covariates: PreparedCovariates,
    /// The compact form of the design of the treated, `None` when it has
    /// none.
    prediction: OnceLock<Option<PreparedPredictionDesign>>,
}

impl ContrastDesign {
    /// The design `x` of the covariates, with its column of ones and without
    /// a column for the treatment. `clusters` holds a code per row, whose
    /// order is that of the bootstrap's draws.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] for a column with another number of rows, and
    /// [`Error::Invalid`] when a treatment group has no row of positive
    /// weight.
    pub fn new(
        x: MatRef<'_, f64>,
        treated: &[bool],
        weights: Option<CaseWeights<'_>>,
        clusters: Option<&[u32]>,
    ) -> Result<Self, Error> {
        let n = x.nrows();
        check::same_length("treated", n, treated.len())?;
        if let Some(weights) = weights {
            weights.check_rows(n)?;
        }
        let (codes, labels) = if let Some(clusters) = clusters {
            check::same_length("cluster", n, clusters.len())?;
            Codes::from_labels(clusters)?.into_parts()
        } else {
            let rows = u32::try_from(n).map_err(|_| Error::Invalid {
                what: "a design of more rows than there are codes",
            })?;
            ((0..rows).collect(), (0..rows).collect())
        };
        let values = weights.as_ref().map(CaseWeights::as_slice);
        let arm = |of: bool| {
            let rows = (0..n).filter(|&row| treated[row] == of).collect();
            Arm::of(x, rows, values, &codes)
        };
        let (treated, untreated) = (arm(true), arm(false));
        for (arm, what) in [
            (
                &treated,
                "a contrast without a treated row of positive weight",
            ),
            (
                &untreated,
                "a contrast without an untreated row of positive weight",
            ),
        ] {
            if !arm.weights.iter().any(|&weight| weight > 0.0) {
                return Err(Error::Invalid { what });
            }
        }
        Ok(Self {
            covariates: PreparedCovariates::new(Arc::clone(&untreated.x)),
            treated,
            untreated,
            n_rows: n,
            n_clusters: labels.len(),
            clustered: clusters.is_some(),
            weights: weights.map(|weights| weights.kind()),
            names: None,
            prediction: OnceLock::new(),
        })
    }

    /// The design with names for its columns, which the fits carry.
    #[must_use]
    pub fn with_names(mut self, names: Vec<String>) -> Self {
        self.names = Some(names);
        self
    }

    /// The number of rows.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of clusters, of rows without clusters.
    #[must_use]
    pub const fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    fn prediction(&self) -> Option<&PreparedPredictionDesign> {
        self.prediction
            .get_or_init(|| PreparedPredictionDesign::new(Mat::as_ref(&self.treated.x)))
            .as_ref()
    }
}

/// The two means of a contrast.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Means {
    /// The observed mean of the treated.
    pub treated: f64,
    /// The mean predicted for the treated from the untreated.
    pub untreated: f64,
}

impl Means {
    /// The first less the second.
    #[must_use]
    pub fn difference(self) -> f64 {
        self.treated - self.untreated
    }

    /// The first over the second, `None` when the second is not positive.
    #[must_use]
    pub fn ratio(self) -> Option<f64> {
        (self.untreated > 0.0).then(|| self.treated / self.untreated)
    }
}

/// One replicate of the bootstrap.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ContrastReplicate {
    /// The seed of its draws.
    pub seed: Seed,
    /// Its two means, `None` for a replicate whose fit failed.
    pub means: Option<Means>,
    /// The coefficients of a two-part model.
    pub coefficients: Option<TwoPartWarmStart>,
    /// Why its fit failed.
    pub failure: Option<Error>,
    /// Whether the intervals read it: its difference is finite and within
    /// the bound of [`CostContrastFit::bounded`].
    pub used: bool,
}

/// The result of a [`CostContrast`].
#[derive(Clone, Debug)]
pub struct CostContrastFit {
    model: FittedModel,
    means: Means,
    replicates: Vec<ContrastReplicate>,
    level: Level,
    min_draws: usize,
    n_rows: usize,
    n_clusters: usize,
    diagnostics: Diagnostics,
}

impl CostContrastFit {
    /// The model fitted to the untreated.
    #[must_use]
    pub const fn model(&self) -> &FittedModel {
        &self.model
    }

    /// The two means.
    #[must_use]
    pub const fn means(&self) -> Means {
        self.means
    }

    /// The effect in the treated on the scale of the cost.
    #[must_use]
    pub fn difference(&self) -> f64 {
        self.means.difference()
    }

    /// The effect in the treated as a ratio of means.
    #[must_use]
    pub fn ratio(&self) -> Option<f64> {
        self.means.ratio()
    }

    /// The replicates in their order, empty without a bootstrap.
    #[must_use]
    pub fn replicates(&self) -> &[ContrastReplicate] {
        &self.replicates
    }

    /// The rows of both groups.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The clusters the bootstrap weighted, rows without a cluster column.
    #[must_use]
    pub const fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// The level of the intervals.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }

    /// The fit whose intervals leave out the replicates with a difference
    /// above `bound` in absolute value. A log link fitted to a replicate that
    /// puts nearly all the weight of a small group on a few rows can predict
    /// a mean many orders of magnitude from any cost, and one such replicate
    /// decides the upper limit.
    #[must_use]
    pub fn bounded(mut self, bound: f64) -> Self {
        for replicate in &mut self.replicates {
            replicate.used = replicate.used
                && replicate
                    .means
                    .is_some_and(|means| means.difference().abs() <= bound);
        }
        self
    }

    /// The means of the replicates the intervals read.
    pub fn used(&self) -> impl Iterator<Item = Means> + '_ {
        self.replicates
            .iter()
            .filter(|replicate| replicate.used)
            .filter_map(|replicate| replicate.means)
    }

    /// The percentile interval of the difference over the replicates
    /// [`used`](Self::used), `None` with fewer of them than
    /// [`min_draws`](CostContrast::min_draws).
    #[must_use]
    pub fn difference_interval(&self) -> Option<Interval> {
        self.interval(self.used().map(Means::difference).collect())
    }

    /// The percentile interval of the ratio over the replicates
    /// [`used`](Self::used) that have one, `None` with fewer of them than
    /// [`min_draws`](CostContrast::min_draws).
    #[must_use]
    pub fn ratio_interval(&self) -> Option<Interval> {
        self.ratio()?;
        self.interval(self.used().filter_map(Means::ratio).collect())
    }

    #[expect(clippy::needless_pass_by_value, reason = "collected for this call")]
    fn interval(&self, draws: Vec<f64>) -> Option<Interval> {
        let (lower, upper) = percentile_limits(&draws, self.level, self.min_draws)?;
        Some(Interval::new(Some(lower), Some(upper), self.level))
    }

    /// The coefficients of the two parts in the replicates the intervals
    /// read, a row per replicate, for
    /// [`two_part::summary`](crate::two_part::summary). `None` for another
    /// model.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when a coefficient is not finite.
    pub fn two_part_draws(&self) -> Result<Option<(Matrix, Matrix)>, Error> {
        if !matches!(self.model, FittedModel::TwoPart(_)) {
            return Ok(None);
        }
        let (logit, gamma): (Vec<Vec<f64>>, Vec<Vec<f64>>) = self
            .replicates
            .iter()
            .filter(|replicate| replicate.used)
            .filter_map(|replicate| replicate.coefficients.as_ref())
            .map(|part| (part.logit.clone(), part.gamma.clone()))
            .unzip();
        Ok(Some((
            Matrix::from_rows(&logit)?,
            Matrix::from_rows(&gamma)?,
        )))
    }
}

impl Fitted for CostContrastFit {
    type Error = Error;

    /// Those of the model of the untreated, with the rows left out.
    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows + self.diagnostics.rows_dropped(), self.n_rows)
    }

    /// A row per estimand, `mean_treated`, `mean_untreated`, `difference`
    /// and `ratio`, with its `estimate` and the limits `lower` and `upper` of
    /// its interval, null for the means.
    fn to_table(&self) -> Table<'static> {
        let rows = [
            ("mean_treated", Some(self.means.treated), None),
            ("mean_untreated", Some(self.means.untreated), None),
            (
                "difference",
                Some(self.difference()),
                self.difference_interval(),
            ),
            ("ratio", self.ratio(), self.ratio_interval()),
        ];
        let column = |of: &dyn Fn(usize) -> Option<f64>| -> Col<'static, f64> {
            Col::from_options(&(0..rows.len()).map(of).collect::<Vec<_>>())
        };
        Table::builder()
            .col("estimand", rows.map(|row| row.0.to_owned()).to_vec())
            .col("estimate", column(&|i| rows[i].1))
            .col(
                "lower",
                column(&|i| rows[i].2.and_then(|interval| interval.lower)),
            )
            .col(
                "upper",
                column(&|i| rows[i].2.and_then(|interval| interval.upper)),
            )
            .build()
            .expect("columns of one length")
    }
}

impl fmt::Display for CostContrastFit {
    /// The two means, their difference and their ratio with the intervals,
    /// and the number of replicates the intervals read.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let show = |v: Option<f64>| v.map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}"));
        write!(
            f,
            "Mean cost of the treated, observed and predicted from the untreated, cluster bootstrap, {} intervals",
            self.level
        )?;
        write!(
            f,
            "\n  means: {} and {}",
            show(Some(self.means.treated)),
            show(Some(self.means.untreated)),
        )?;
        for (name, estimate, interval) in [
            (
                "difference",
                Some(self.difference()),
                self.difference_interval(),
            ),
            ("ratio", self.ratio(), self.ratio_interval()),
        ] {
            write!(
                f,
                "\n  {name}: {} ({}, {})",
                show(estimate),
                show(interval.and_then(|i| i.lower)),
                show(interval.and_then(|i| i.upper)),
            )?;
        }
        write!(
            f,
            "\n  replicates: {} of {}",
            self.used().count(),
            self.replicates.len()
        )?;
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl Estimator for CostContrast {
    type Fit = CostContrastFit;
    type Error = Error;

    /// The contrast of the table's rows; see the [type](Self).
    ///
    /// # Errors
    ///
    /// Inside [`FitError::Failed`]: [`InputError::RoleNotSet`] without an
    /// `outcome` or a `treated`, and for a bootstrap without a cluster of
    /// rows that are not said to be independent; the errors of the role
    /// readers, of the design's terms and of the model's fit; and
    /// [`Error::Invalid`] when a treatment group has no row of positive
    /// weight. A replicate that fails is kept in the result with its error.
    fn fit(&self, data: &Table<'_>) -> Result<CostContrastFit, FitError<CostContrastFit, Error>> {
        Ok(self.fit_table(data)?)
    }

    /// Refused: the fit is a bootstrap already.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<CostContrastFit, FitError<CostContrastFit, Error>> {
        Err(FitError::Failed(Error::Unsupported {
            what: "fit_resampled of a cost contrast, which carries its own bootstrap",
        }))
    }
}

impl CostContrast {
    fn fit_table(&self, data: &Table<'_>) -> Result<CostContrastFit, Error> {
        let treated = self
            .treated
            .as_deref()
            .ok_or(InputError::RoleNotSet { role: "treated" })?;
        let roles = Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            cluster: self.cluster.as_deref(),
            terms: &self.terms,
            intercept: self.intercept,
            missing: self.missing,
        };
        let mut columns = roles.columns();
        columns.push(treated);
        let kept = Kept::of(data, &columns, self.missing, None)?;
        let table = kept.table(data);
        let treated = Role::new("treated", treated).binary(table)?;
        let bound = roles.bind(table, None)?;
        let names = bound.names();
        let rows = bound.view(&names)?;
        let design =
            ContrastDesign::new(rows.x(), treated.values(), rows.weights(), rows.clusters())?
                .with_names(names.iter().map(|&name| name.to_owned()).collect());
        let mut fit = self.fit_design(&design, rows.y())?;
        fit.diagnostics = kept.record(fit.diagnostics);
        let coding = bound.coding().clone();
        fit.model = match fit.model {
            FittedModel::Tweedie(fit) => FittedModel::Tweedie(fit.with_coding(coding)),
            FittedModel::TwoPart(fit) => FittedModel::TwoPart(Box::new(fit.with_coding(coding))),
            FittedModel::LogNormal(fit) => FittedModel::LogNormal(fit.with_coding(coding)),
        };
        Ok(fit)
    }

    /// The contrast of the costs `outcome` of the rows of `design`; the roles
    /// of the specification are not read.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for costs of another length than the design, that are
    /// not finite or negative, for a bootstrap of a design without clusters
    /// whose rows are not said to be [independent](Self::independent_rows),
    /// and for independent rows of a design with clusters; and the errors of
    /// the model's fit.
    pub fn fit_design(
        &self,
        design: &ContrastDesign,
        outcome: &[f64],
    ) -> Result<CostContrastFit, Error> {
        if self.bootstrap.is_some() && !design.clustered && !self.independent_rows {
            return Err(InputError::RoleNotSet { role: "cluster" }.into());
        }
        if design.clustered && self.independent_rows {
            return Err(InputError::Domain {
                what: "independent_rows",
                value: 1.0,
                domain: "false, as a cluster is set",
                row: None,
            }
            .into());
        }
        check::same_length("outcome", design.n_rows, outcome.len())?;
        check::finite("outcome", outcome)?;
        if let Some(row) = outcome.iter().position(|&cost| cost < 0.0) {
            return Err(InputError::Domain {
                what: "outcome",
                value: outcome[row],
                domain: "[0, inf)",
                row: Some(row),
            }
            .into());
        }
        let treated = design.treated.gather(outcome);
        let untreated = design.untreated.gather(outcome);

        let arm = &design.untreated;
        let names: Option<Vec<&str>> = design
            .names
            .as_ref()
            .map(|names| names.iter().map(String::as_str).collect());
        let mut data = CostData::builder(Mat::as_ref(&arm.x), &untreated);
        if let Some(names) = &names {
            data = data.names(names);
        }
        if let Some(kind) = design.weights {
            data = data.weights(CaseWeights::of_kind(&arm.weights, kind)?);
        }
        if design.clustered {
            data = data.cluster(&arm.clusters);
        }
        let model = self.model.fit_data(&data.build()?)?;
        let means = Means {
            treated: mean(&treated, &design.treated.weights),
            untreated: model
                .predict_mean(Mat::as_ref(&design.treated.x), &design.treated.weights)?,
        };
        let replicates = match self.bootstrap {
            Some(bootstrap) if bootstrap.replicates > 0 => {
                let refit = self.replicate_model.as_ref().unwrap_or(&self.model);
                replicates::run(
                    design,
                    &treated,
                    &untreated,
                    &refit.started(&model),
                    bootstrap,
                )
            }
            _ => Vec::new(),
        };
        Ok(CostContrastFit {
            diagnostics: model.diagnostics().clone(),
            model,
            means,
            replicates,
            level: self.level,
            min_draws: self.min_draws,
            n_rows: design.n_rows,
            n_clusters: design.n_clusters,
        })
    }
}

/// The mean of `values` under `weights`, summed in order.
fn mean(values: &[f64], weights: &[f64]) -> f64 {
    let (sum, total) = values
        .iter()
        .zip(weights)
        .fold((0.0, 0.0), |(sum, total), (&value, &weight)| {
            (sum + weight * value, total + weight)
        });
    sum / total
}
