//! Regression on pseudo-observations: generalised estimating equations with
//! independence working correlation and a clustered sandwich variance.
//!
//! # Algorithm
//!
//! The pseudo-values $y_{ij}$ of subject $i$ at time $j$ are modelled by
//! $\mu_{ij} = g^{-1}(x_{ij}^\top \beta + o_{ij})$, with the link $g$ identity, log or
//! complementary log-log. The estimand is the coefficient vector $\beta$.
//! With independence between and within the
//! pseudo-values of a subject and a constant variance, the estimating
//! equation of $\beta$ is
//!
//! $$
//! \sum_{i, j} w_{ij}\thinspace \mu^{\prime}_ {ij}\thinspace x_{ij}\thinspace (y_{ij} - \mu_{ij}) = 0,
//! $$
//!
//! with $\mu^{\prime} = d\mu / d\eta$ and $w$ a prior weight \[1\]\[2\]. This is the
//! equation `geese` solves with `corstr = "independence"`, and the one of a
//! generalised linear model with constant variance, which is how `eventglm`
//! starts. Each iteration is one step of [`epistat_glm::Glm`] with the Gaussian
//! family, whose variance is constant, and the link: `glm.fit`'s iteratively
//! reweighted least squares, which is Fisher scoring. The iteration starts from
//! the mean of the pseudo-values as `glm.fit` starts: the first working response
//! is formed at the mean, and one weighted least squares step gives the starting
//! coefficients. Under the identity link this is least squares and one step
//! solves it. A step smaller than `tolerance` times the larger of 1 and the
//! largest coefficient ends the iteration, after it is applied. Away from the
//! identity link the iteration converges linearly, at a rate that grows with the
//! size of the residuals, so the coefficients are within about the tolerance,
//! times the rate over one less the rate, of the solution of the equation. The
//! stopping rule is on the step and not on the change of the deviance, as in
//! `glm.control`, because the deviance changes with the square of the step near
//! the solution and so stops the iteration at a step of about the square root of
//! its tolerance.
//!
//! The covariance is the sandwich of Liang and Zeger \[3\],
//!
//! $$
//! \begin{aligned}
//! \widehat{\operatorname{Var}}(\hat\beta) &= A^{-1} M A^{-1}, \qquad
//!   A = \sum w\thinspace (\mu^{\prime})^2 x x^\top, \qquad M = \sum_{\text{subjects}} s_i s_i^\top, \cr
//! s_i &= \sum_j w_{ij}\thinspace \mu^{\prime}_ {ij}\thinspace x_{ij}\thinspace (y_{ij} - \mu_{ij}),
//! \end{aligned}
//! $$
//!
//! with the subject as the cluster, so the several times of one subject are
//! allowed to be correlated. No small-sample correction is made, as
//! `geese` does none unless `jack` is asked for. The variance of the constant
//! cancels, so it is not estimated. $M$ is formed by
//! [`epistat_inference::sandwich::meat`].
//!
//! With [`SandwichType::Hc3`] each score is divided by one less the leverage of
//! its observation, $h_i = w_i\thinspace (\mu^{\prime}_ i)^2\thinspace x_i^\top A^{-1} x_i$, so that
//!
//! $$
//! \widehat{\operatorname{Var}}(\hat\beta) = A^{-1} \Bigl( \sum_i \frac{s_i s_i^\top}{(1 - h_i)^2} \Bigr) A^{-1},
//! $$
//!
//! which is `sandwich::vcovHC(type = "HC3")` of the `glm` fit \[4\], and what
//! `eventglm` reports for a single time. It is defined for one observation in
//! each cluster, as `vcovHC` is, and is an error otherwise.
//!
//! The pseudo-values are estimated, and a variance that treats them as data is
//! the one `geese` gives and `eventglm` gives for pseudo-values made by
//! the jackknife. It is consistent when the pseudo-values come from
//! the jackknife \[1\].
//!
//! # Differences from R
//!
//! - A design that is rank deficient is an error. `glm.fit` reports `NA` for the
//!   aliased coefficients, and `geese` fails.
//! - A mean of the pseudo-values outside the range of the link, which is
//!   not positive for the log link and not in $(0, 1)$ for complementary
//!   log-log, has no start and is an error.
//! - `eventglm` reports for one time the covariance of `sandwich::vcovHC` at
//!   its default type, HC3, and for several times that of `geese`, which has no
//!   leverage correction. The default here is HC0, which is what `geese` gives
//!   and `vcovHC(type = "HC0")` gives for a `glm`, so that one time and several
//!   are the same estimator. [`SandwichType::Hc3`] is `eventglm`'s for one time.
//!
//! # References
//!
//! 1. Andersen P. K., Perme M. P. (2010) Pseudo-observations in survival
//!    analysis, Stat Methods Med Res 19: 71-99.
//! 2. Overgaard M., Parner E. T., Pedersen J. (2017) Asymptotic theory of
//!    generalized estimating equations based on jack-knife pseudo-observations,
//!    Ann Stat 45: 1988-2015.
//! 3. Liang K.-Y., Zeger S. L. (1986) Longitudinal data analysis using
//!    generalized linear models, Biometrika 73: 13-22.
//! 4. MacKinnon J. G., White H. (1985) Some heteroskedasticity-consistent
//!    covariance matrix estimators with improved finite sample properties,
//!    J Econometrics 29: 305-325.

use epistat_core::{
    Diagnostics, Estimator, FitError, FitPolicy, Horizon, Level, Missing, Table, check,
};
use epistat_glm::robust::SandwichType;
use epistat_glm::{Family, Glm, Link};
use epistat_inference::Clusters;
use epistat_inference::sandwich::{meat, sandwich};
use epistat_linalg::design::Terms;
use epistat_linalg::{Attempt, Mat, MatRef, inverse, weighted_gram};

use crate::bind::{self, Roles};
use crate::check::{refuse_non_finite, refuse_non_finite_matrix};
use crate::covariance;
use crate::error::{Error, Result};
use crate::fitted::Naming;
use crate::surv::Surv;
use crate::timefix::TimeFix;

use super::{PseudoMethod, PseudoOptions, Target};

/// Whether the mean `mu` lies in the range of `link`, for the links the
/// regression takes: identity, log, logit and complementary log-log.
fn admits(link: Link, mu: f64) -> Option<bool> {
    match link {
        Link::Identity => Some(mu.is_finite()),
        Link::Log => Some(mu > 0.0 && mu.is_finite()),
        Link::Logit | Link::Cloglog => Some(mu > 0.0 && mu < 1.0),
        _ => None,
    }
}

/// How the times of a regression on pseudo-observations enter its design.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum TimeEffects {
    /// An indicator of each time after the first, as `eventglm`'s
    /// `factor(time)`.
    Factor,
    /// One intercept shared by every time.
    Shared,
}

epistat_core::spec! {
    /// A regression on pseudo-observations, as `eventglm::cumincglm` and
    /// `rmeanglm`: the pseudo-values of the target at each time, one per
    /// person, regressed on the terms by generalised estimating equations
    /// with the person as the cluster.
    ///
    /// [`fit`](Self::fit) reads one row per person from a [`Table`], makes
    /// the pseudo-values at the [`horizons`](Self::horizons) by
    /// [`estimate`](super::estimate), and fits them on an intercept, an
    /// effect of each time and the design of [`terms`](Self::terms). The
    /// coefficients are named `(Intercept)`, `time[2]` and so on for the
    /// second and later times, and by the design. A fit that did not
    /// converge is refused with the fit inside the error unless
    /// [`policy`](Self::policy) accepts it. [`fit_data`](Self::fit_data)
    /// fits stacked pseudo-values the caller has made.
    #[derive(Clone, Debug, PartialEq)]
    pub struct PseudoGlm {
        required {
            /// The outcome: the exit time, the entry time and the event
            /// status.
            surv / get_surv: Surv, r "formula";
            /// What is estimated at each time.
            quantity / get_quantity: Target, r "type";
            /// The link: identity, log, logit or complementary log-log.
            link / get_link: Link, r "link";
            /// The horizons of the pseudo-values, ascending, in the data's unit
            /// or in a unit of their own when the outcome has one.
            horizons / get_horizons: Vec<Horizon> as list, r "time";
        }
        optional {
            /// The covariates, built into the design after the intercept and
            /// the time effects.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// How the times enter the design.
            time_effects / get_time_effects: TimeEffects = TimeEffects::Factor, r _;
            /// How the pseudo-values are made.
            method / get_method: PseudoMethod = PseudoMethod::InfinitesimalJackknife, r "model.censoring";
            /// How near-equal times are treated.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// The sandwich: [`SandwichType::Unadjusted`], Liang and Zeger's
            /// with no small-sample correction, the one of `geese`, or
            /// [`SandwichType::Hc3`], each score divided by one less the
            /// leverage of its observation, which needs one observation in
            /// each cluster.
            sandwich / get_sandwich: SandwichType = SandwichType::Unadjusted, r _;
            /// A step of Fisher scoring smaller than this, relative to the
            /// larger of 1 and the largest coefficient, ends the iteration.
            tolerance / get_tolerance: f64 = 1e-8, r "epsilon";
            /// The most steps taken.
            max_iterations / get_max_iterations: usize = 25, r "maxit";
            /// What the fit accepts of a result it flags.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The coefficients the iteration starts from, one per column of
            /// the design, in place of the start from the mean.
            start / get_start: Vec<f64> as into, r "start";
        }
    }
}

/// The settings of the estimating equations.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Settings {
    pub link: Link,
    pub covariance: SandwichType,
    pub tolerance: f64,
    pub max_iterations: usize,
}

impl Settings {
    /// The settings of a link with the tolerance of `glm.control`, `1e-8`,
    /// and its 25 iterations, and the unadjusted sandwich.
    pub(crate) const fn new(link: Link) -> Self {
        Self {
            link,
            covariance: SandwichType::Unadjusted,
            tolerance: 1e-8,
            max_iterations: 25,
        }
    }

    fn of(spec: &PseudoGlm) -> Self {
        Self {
            link: *spec.get_link(),
            covariance: *spec.get_sandwich(),
            tolerance: *spec.get_tolerance(),
            max_iterations: *spec.get_max_iterations(),
        }
    }
}

impl PseudoGlm {
    /// Fits the regression to `data`, one row per person. See the
    /// [module documentation](self) for the equations and the covariance.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge, unless
    /// the [`policy`](Self::policy) accepts it. [`FitError::Failed`] for a
    /// role that is not set, a column that is missing, of the wrong kind or
    /// null, a design that cannot be built, a time given in a unit when the
    /// outcome has none, the errors of [`estimate`](super::estimate), and
    /// those of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<PseudoRegression, FitError<PseudoRegression, Error>> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            terms: Some(self.get_terms()),
            ..Roles::default()
        };
        bind::fit_table(
            &roles,
            *self.get_missing(),
            data,
            None,
            |bound, surv, design| {
                let times = self
                    .get_horizons()
                    .iter()
                    .map(|&h| crate::check::horizon_time(h, bound.unit()))
                    .collect::<Result<Vec<f64>>>()?;
                let pseudo = super::estimate(
                    surv,
                    &times,
                    &PseudoOptions {
                        method: *self.get_method(),
                        timefix: *self.get_timefix(),
                        ..PseudoOptions::new(*self.get_quantity())
                    },
                )?;
                let time_effects = *self.get_time_effects() == TimeEffects::Factor;
                let stacked = pseudo.stacked(Some(design.x()), time_effects)?;
                let x = epistat_linalg::convert::to_mat(&stacked.x);
                let rows = PseudoData::builder(x.as_ref(), &stacked.y, &stacked.cluster).build()?;
                let mut names = vec!["(Intercept)".to_owned()];
                if time_effects {
                    names.extend((2..=times.len()).map(|k| format!("time[{k}]")));
                }
                names.extend(design.names().iter().cloned());
                self.fit_named(&rows, Naming::of(design).with_names(names))
            },
            |fit| &mut fit.diagnostics,
        )
    }

    /// Fits the regression of the response of `data` on the rows of its
    /// design, the rows of one cluster being the observations of one
    /// subject: the engine of [`fit`](Self::fit). The prior weights and
    /// offset of `data` enter the fit, and [`start`](Self::start) replaces
    /// the start from the mean. The coefficients are named `x0, x1, ..`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] as for [`fit`](Self::fit). [`FitError::Failed`]
    /// with an input error when the start has another length than the
    /// design has columns, there are fewer rows than columns, the tolerance
    /// is not positive and finite, no iteration is allowed, the mean of `y`
    /// is outside the range of the link and no start is given, the design is
    /// rank deficient, the iteration leaves the range of the link and cannot
    /// return, or [`SandwichType::Hc3`] is asked with a cluster of more than
    /// one observation or an observation of leverage 1;
    /// [`Error::Unsupported`] for a link other than identity, log, logit and
    /// complementary log-log, or a sandwich other than `Hc0` and `Hc3`.
    pub fn fit_data(
        &self,
        data: &PseudoData<'_>,
    ) -> core::result::Result<PseudoRegression, FitError<PseudoRegression, Error>> {
        self.fit_named(data, Naming::default())
    }

    fn fit_named(
        &self,
        data: &PseudoData<'_>,
        naming: Naming,
    ) -> core::result::Result<PseudoRegression, FitError<PseudoRegression, Error>> {
        let mut fit = fit(
            data,
            self.get_start().map(Vec::as_slice),
            &Settings::of(self),
        )?;
        fit.naming = naming;
        fit.level = *self.get_level();
        bind::settle(fit, |fit| &mut fit.diagnostics, *self.get_policy())
    }
}

impl Estimator for PseudoGlm {
    type Fit = PseudoRegression;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<PseudoRegression, FitError<PseudoRegression, Error>> {
        Self::fit(self, data)
    }

    /// Refused: the pseudo-values of a resample are not those of the
    /// persons resampled, so the regression is not refitted by counts.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<PseudoRegression, FitError<PseudoRegression, Error>> {
        Err(Error::unsupported(
            "fit_resampled",
            "a regression on pseudo-observations is not refitted by resample counts: the \
             pseudo-values depend on every person in the sample",
        )
        .into())
    }
}

/// The columns of a regression on pseudo-observations, checked once: the
/// design, the response, the cluster of each row and, where given, prior
/// weights and an offset. Built by [`PseudoData::builder`].
#[derive(Debug, Clone, Copy)]
pub struct PseudoData<'a> {
    x: MatRef<'a, f64>,
    y: &'a [f64],
    cluster: &'a [u32],
    weights: Option<&'a [f64]>,
    offset: Option<&'a [f64]>,
}

/// Collects the columns of a [`PseudoData`] and checks them in
/// [`build`](Self::build).
#[derive(Debug, Clone, Copy)]
#[must_use]
pub struct PseudoDataBuilder<'a> {
    data: PseudoData<'a>,
}

impl<'a> PseudoData<'a> {
    /// Start from the design `x`, with the intercept as a column if there is
    /// one, the response `y` and the cluster of each row, the subject whose
    /// observation the row is.
    pub fn builder(x: MatRef<'a, f64>, y: &'a [f64], cluster: &'a [u32]) -> PseudoDataBuilder<'a> {
        PseudoDataBuilder {
            data: PseudoData {
                x,
                y,
                cluster,
                weights: None,
                offset: None,
            },
        }
    }
}

impl<'a> PseudoDataBuilder<'a> {
    /// Prior weights, 1 for every row when left out.
    pub fn weights(mut self, weights: &'a [f64]) -> Self {
        self.data.weights = Some(weights);
        self
    }

    /// A term added to the linear predictor of every row.
    pub fn offset(mut self, offset: &'a [f64]) -> Self {
        self.data.offset = Some(offset);
        self
    }

    /// Check the columns.
    ///
    /// # Errors
    ///
    /// An input error when the columns differ in length or are empty, a value
    /// is not finite, or a weight is negative.
    pub fn build(self) -> Result<PseudoData<'a>> {
        let d = self.data;
        let n = d.x.nrows();
        check::non_empty("x", n)?;
        for (name, length) in [("y", d.y.len()), ("cluster", d.cluster.len())]
            .into_iter()
            .chain(d.weights.map(|w| ("weights", w.len())))
            .chain(d.offset.map(|o| ("offset", o.len())))
        {
            check::non_empty(name, length)?;
            check::same_length(name, n, length)?;
        }
        refuse_non_finite(d.y, "y")?;
        refuse_non_finite_matrix(d.x, "x")?;
        if let Some(w) = d.weights {
            refuse_non_finite(w, "weights")?;
            check::weights("weights", w)?;
        }
        if let Some(o) = d.offset {
            refuse_non_finite(o, "offset")?;
        }
        Ok(d)
    }
}

/// A fitted regression.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PseudoRegression {
    pub(crate) coefficients: Vec<f64>,
    pub(crate) covariance: epistat_core::Covariance,
    pub(crate) fitted: Vec<f64>,
    pub(crate) n_obs: usize,
    pub(crate) n_clusters: usize,
    pub(crate) link: Link,
    pub(crate) information: Vec<f64>,
    pub(crate) information_condition: f64,
    pub(crate) leverage: Option<Vec<f64>>,
    pub(crate) naming: Naming,
    pub(crate) level: Level,
    /// Whether the iteration stopped on its tolerance, and its steps.
    pub(crate) diagnostics: Diagnostics,
}

impl PseudoRegression {
    /// The estimated coefficients, on the scale of the linear predictor.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// The sandwich covariance, `p` by `p`.
    #[must_use]
    pub const fn covariance(&self) -> &epistat_core::Covariance {
        &self.covariance
    }

    /// The fitted means.
    #[must_use]
    pub fn fitted(&self) -> &[f64] {
        &self.fitted
    }

    /// The number of observations, which are the rows of the design.
    #[must_use]
    pub const fn n_obs(&self) -> usize {
        self.n_obs
    }

    /// The number of clusters.
    #[must_use]
    pub const fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// The link.
    #[must_use]
    pub const fn link(&self) -> Link {
        self.link
    }

    /// The information matrix `A`, row-major, `p` by `p`.
    #[must_use]
    pub fn information(&self) -> &[f64] {
        &self.information
    }

    /// The condition number of the information matrix $A$ in the 1-norm.
    /// Coefficients lose about this many times the rounding unit to the
    /// solve.
    #[must_use]
    pub const fn information_condition(&self) -> f64 {
        self.information_condition
    }

    /// The leverage of each observation, $w\thinspace (\mu^{\prime})^2 x^\top A^{-1} x$, when the
    /// covariance is [`SandwichType::Hc3`], which divides each score by one less it.
    #[must_use]
    pub fn leverage(&self) -> Option<&[f64]> {
        self.leverage.as_deref()
    }
}

impl PseudoRegression {
    /// The standard errors, the square roots of the diagonal of the
    /// covariance, `None` where a variance is undefined.
    #[must_use]
    pub fn se(&self) -> Vec<Option<f64>> {
        self.covariance
            .variances()
            .into_iter()
            .map(|v| v.map(|v| v.max(0.0).sqrt()))
            .collect()
    }
}

/// Fits the regression of the response of `data` on the rows of its design
/// with no refusal, the engine of [`PseudoGlm::fit_data`].
///
/// # Errors
///
/// An input error when `start` has another length than the design has
/// columns, there are fewer rows than columns, the tolerance is not positive and finite, no iteration is allowed, the mean of `y` is
/// outside the range of the link and no start is given, the design is rank
/// deficient, the iteration leaves the range of the link and cannot return, or
/// [`SandwichType::Hc3`] is asked with a cluster of more than one observation or an
/// observation of leverage 1; [`Error::Unsupported`] for a link other than
/// identity, log, logit and complementary log-log, or a sandwich other than
/// `Hc0` and `Hc3`.
pub(crate) fn fit(
    data: &PseudoData<'_>,
    start: Option<&[f64]>,
    opts: &Settings,
) -> Result<PseudoRegression> {
    fit_parts(
        data.x,
        data.y,
        data.cluster,
        data.weights,
        data.offset,
        start,
        opts,
    )
}

/// [`fit`] on its parts.
fn fit_parts(
    x: MatRef<'_, f64>,
    y: &[f64],
    cluster: &[u32],
    weights: Option<&[f64]>,
    offset: Option<&[f64]>,
    start: Option<&[f64]>,
    opts: &Settings,
) -> Result<PseudoRegression> {
    let (n, p) = (x.nrows(), x.ncols());
    check::non_empty("x", n)?;
    for (name, length) in [("y", y.len()), ("cluster", cluster.len())]
        .into_iter()
        .chain(weights.map(|w| ("weights", w.len())))
        .chain(offset.map(|o| ("offset", o.len())))
    {
        check::non_empty(name, length)?;
        check::same_length(name, n, length)?;
    }
    if let Some(start) = start {
        check::same_length("start", p, start.len())?;
    }
    if p == 0 || n < p {
        return Err(Error::no_information(format!(
            "a design of {n} rows and {p} columns cannot be fitted"
        )));
    }
    if !(opts.tolerance.is_finite() && opts.tolerance > 0.0) {
        return Err(Error::options("the tolerance must be positive and finite"));
    }
    if opts.max_iterations == 0 {
        return Err(Error::options("at least one iteration must be allowed"));
    }
    refuse_non_finite(y, "y")?;
    refuse_non_finite_matrix(x, "x")?;
    if let Some(w) = weights {
        refuse_non_finite(w, "weights")?;
    }
    if let Some(o) = offset {
        refuse_non_finite(o, "offset")?;
    }
    if let Some(w) = weights {
        check::weights("weights", w)?;
    }
    let w: Vec<f64> = weights.map_or_else(|| vec![1.0; n], <[f64]>::to_vec);
    let o: Vec<f64> = offset.map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
    let link = opts.link;
    let glm_link = link;
    if admits(link, 0.5).is_none() {
        return Err(Error::unsupported(
            "link",
            format!("link: {link:?}; the regression takes identity, log, logit and cloglog"),
        ));
    }
    if !matches!(
        opts.covariance,
        SandwichType::Unadjusted | SandwichType::Hc3
    ) {
        return Err(Error::unsupported(
            "covariance",
            format!(
                "covariance: {:?}; the regression has Hc0 and Hc3",
                opts.covariance
            ),
        ));
    }
    let total_weight: f64 = w.iter().sum();
    if total_weight <= 0.0 {
        return Err(Error::no_information("the weights sum to zero"));
    }
    let rank_deficient = || {
        Error::no_information(
            "the design is rank deficient, a column is a combination of the others",
        )
    };

    let beta0: Vec<f64> = if let Some(start) = start {
        start.to_vec()
    } else {
        // The working response of the first iteration at the mean of the
        // pseudo-values, and one weighted least squares step on it.
        let mean =
            epistat_stats::sum::compensated(y.iter().zip(&w).map(|(v, wi)| v * wi)) / total_weight;
        if admits(link, mean) != Some(true) {
            return Err(Error::value(format!(
                "the mean {mean} of the pseudo-values is outside the range of the link, \
                 so there is no start; supply one"
            )));
        }
        let eta0 = glm_link.link(mean);
        let derivative = glm_link.derivative(eta0);
        let z: Vec<f64> = (0..n)
            .map(|i| eta0 - o[i] + (y[i] - mean) / derivative)
            .collect();
        let step =
            crate::logistic::accept_all(Glm::new(Family::Gaussian, epistat_glm::Link::Identity))
                .fit_data(&crate::logistic::data(x, &z, Some(&w), None, None)?)
                .map_err(Error::model("the starting regression"))?;
        step.estimates()
            .iter()
            .copied()
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(rank_deficient)?
    };

    // One step of Fisher scoring is one iteration of the model, which also
    // detects an aliased column and halves a step that leaves the range of
    // the link. The stopping rule on the step is applied here.
    let model =
        crate::logistic::accept_all(Glm::new(Family::Gaussian, glm_link).max_iterations(1_usize));
    let mut beta = beta0;
    let mut solved = None;
    let (mut converged, mut iterations) = (false, 0);
    for _ in 0..opts.max_iterations {
        iterations += 1;
        let step = model
            .fit_data(&crate::logistic::data(
                x,
                y,
                Some(&w),
                Some(&o),
                Some(&beta),
            )?)
            .map_err(Error::model("the regression"))?;
        let next = step
            .estimates()
            .iter()
            .copied()
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(rank_deficient)?;
        let largest = beta.iter().fold(1.0f64, |m, b| m.max(b.abs()));
        converged = next
            .iter()
            .zip(&beta)
            .all(|(a, b)| (a - b).abs() <= opts.tolerance * largest);
        beta = next;
        solved = Some(step);
        if converged {
            break;
        }
    }
    let solved = solved.ok_or_else(|| Error::internal("no iteration ran"))?;
    let fitted = solved.fitted().to_vec();
    let derivative: Vec<f64> = solved
        .linear_predictor()
        .iter()
        .map(|&e| glm_link.derivative(e))
        .collect();
    let weight: Vec<f64> = (0..n)
        .map(|i| w[i] * derivative[i] * derivative[i])
        .collect();
    let a = weighted_gram(x, &weight)?;
    let scored = Mat::from_fn(n, p, |i, j| w[i] * derivative[i] * x[(i, j)]);
    let clusters = Clusters::from_sorted_labels(cluster)?;
    let a_inverse = inverse(a.as_ref(), &Attempt::SYMMETRIC)?.x;
    // The factor of each score: 1, or 1 / (1 - h) with h the leverage.
    let (factor, leverage): (Vec<f64>, Option<Vec<f64>>) = match opts.covariance {
        SandwichType::Hc3 => {
            if clusters.count() != n {
                return Err(Error::not_applicable(
                    "HC3 is defined for one observation in each cluster",
                ));
            }
            let leverage: Vec<f64> = (0..n)
                .map(|i| {
                    let mut quad = 0.0f64;
                    for r in 0..p {
                        let mut inner = 0.0f64;
                        for c in 0..p {
                            inner += a_inverse[(r, c)] * x[(i, c)];
                        }
                        quad += x[(i, r)] * inner;
                    }
                    weight[i] * quad
                })
                .collect();
            let factor = leverage
                .iter()
                .enumerate()
                .map(|(i, &h)| {
                    if h < 1.0 {
                        Ok(1.0 / (1.0 - h))
                    } else {
                        Err(Error::value(format!("observation {i} has leverage 1")))
                    }
                })
                .collect::<Result<_>>()?;
            (factor, Some(leverage))
        }
        // Hc0, the one other sandwich the options were checked to hold.
        _ => (vec![1.0; n], None),
    };
    let m = meat(
        scored.as_ref(),
        |i| factor[i] * (y[i] - fitted[i]),
        Some(&clusters),
    )?;
    let covariance = sandwich(a.as_ref(), m.as_ref(), &Attempt::SYMMETRIC)?;
    let one_norm = |m: &Mat<f64>| {
        (0..p)
            .map(|j| epistat_stats::sum::compensated((0..p).map(|i| m[(i, j)].abs())))
            .fold(0.0f64, f64::max)
    };
    let row_major = |m: &Mat<f64>| -> Vec<f64> {
        (0..p)
            .flat_map(|i| (0..p).map(move |j| (i, j)))
            .map(|(i, j)| m[(i, j)])
            .collect()
    };
    Ok(PseudoRegression {
        coefficients: beta,
        covariance: covariance::from_values(p, &row_major(&covariance))?,
        fitted,
        n_obs: n,
        n_clusters: clusters.count(),
        link,
        information_condition: one_norm(&a) * one_norm(&a_inverse),
        leverage,
        information: row_major(&a),
        naming: Naming::default(),
        level: Level::P95,
        diagnostics: Diagnostics::default().with_convergence(converged, iterations),
    })
}
