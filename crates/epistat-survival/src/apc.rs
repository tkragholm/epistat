//! Age-period-cohort models for rates, as `Epi::apc.fit` with natural spline
//! effects (Carstensen \[1\]).
//!
//! # The model
//!
//! Cells of a Lexis diagram, each with an age $a$, a period $p$, events $d$
//! and person-time $y$, have the birth cohort $c = p - a$. The rate model is
//! the Poisson regression
//!
//! $$
//! \log \mathbb{E}(d) = \log y + f(a) + g(p) + h(c)
//! $$
//!
//! with $f$, $g$ and $h$ natural cubic splines. Since $c = p - a$, any linear
//! function $t a$ can be moved into $g$ as $t p$ and out of $h$ as $-t c$
//! without changing the fitted rates: the model has one direction that the
//! data cannot identify \[2, 3\]. What the data do identify is the curvature
//! of each effect, what is left after removing a linear trend, and the drift,
//! the sum of the linear trends of period and cohort, a common annual change
//! of the rates \[2\].
//!
//! # Identification
//!
//! The effects are reported under a stated parametrisation \[1\]. The period
//! and cohort curvatures are the spline functions of period and cohort made
//! orthogonal to a constant and a linear trend, under the inner product with
//! weights $w$ over the cells ([`DriftWeights`]):
//!
//! $$
//! \tilde g = g - X (X^\top W X)^{-1} X^\top W g, \qquad X = (1, p), \quad W = \operatorname{diag}(w)
//! $$
//!
//! and the same for cohort with $X = (1, c)$. Each curvature therefore has
//! zero weighted mean and zero weighted slope. With a reference period $p_0$
//! given, $\tilde g(p_0)$ is subtracted, so the curvature is 0 at $p_0$; without one
//! it is not, and the period default $p_0$, the median period of the events,
//! is used only for the drift term. The same holds for the cohort and $c_0$.
//! The linear trend is the drift term $\delta (p - p_0)$ or $\delta (c - c_0)$,
//! and the parametrisation says where it is reported:
//!
//! - [`Parametrisation::Acp`]: the age effect is the rate in the reference
//!   cohort $c_0$, the cohort effect is the rate ratio
//!   $\exp(\delta (c - c_0) + \tilde h(c))$ and carries the drift, and the period
//!   effect is the rate ratio $\exp(\tilde g(p))$, with no trend.
//! - [`Parametrisation::Apc`]: as `Acp` with period and cohort exchanged:
//!   the age effect is the rate in period $p_0$, and the period effect carries
//!   the drift.
//! - [`Parametrisation::AdCp`]: the drift $\delta (c - c_0)$ is part of the age
//!   effect, which is the longitudinal rate of the cohort $c_0$, and both
//!   rate ratios are curvatures.
//! - [`Parametrisation::AdPc`]: the drift $\delta (p - p_0)$ is part of the age
//!   effect, which is the cross-sectional rate in period $p_0$.
//!
//! The four share one fitted model and differ only in how its predictions
//! are reported. The age effect is a rate per unit of person-time.
//!
//! # Fitting
//!
//! The $k$ knots of each spline are at the quantiles $(j - 0.5) / k$,
//! $j = 1, \dots, k$, of the
//! variable over the events, the variable repeated $d$ times per cell
//! (R's `quantile` of type 7), the outer two as boundary knots. The spline
//! bases are those of `splines::ns` without intercept, so the age block has
//! $1 + (k_A - 1)$ columns, the intercept and $k_A - 1$ spline columns for
//! $k_A$ age knots. After the projection, one column of each of
//! the period and cohort bases is a combination of the others (the linear
//! function the projection removes) and is dropped, so the design is of full
//! rank. The fit is [`crate::lexis::rates::fit_rates`]. The covariance of the
//! coefficients $\hat\beta$ is the model-based inverse of the Poisson
//! information, $\hat V = (X^\top \operatorname{diag}(\hat\mu) X)^{-1}$, and an
//! effect with contrast row $l$ is $\exp(l \hat\beta)$ with the Wald interval
//! $\exp(l \hat\beta \pm z \sqrt{l \hat V l^\top})$ on the log scale, as
//! `Epi::ci.exp`.
//!
//! The sub-models of the table of deviances are fitted with the same columns:
//! age alone, age and drift, age-cohort, age-period and the full model, and
//! the tests are those of `apc.fit`: the drift given age, the cohort effect
//! given the drift, the period effect given the cohort, the cohort effect
//! given the period and the period effect given the drift, as likelihood
//! ratio tests against the chi-square distribution. The five fits run in two
//! lanes on the rayon pool, the full and the age-drift model in one and the
//! other three in the other, so that at most two hold their copies of the
//! design at once; a fit's numbers do not depend on the threads it runs on.
//!
//! # Not covered
//!
//! The sequential parametrisations of `apc.fit` (`Ad-P-C`, `Ad-C-P`, `AC-P`,
//! `AP-C`), which fit effects one after the other rather than jointly, the
//! binomial model, and bases other than natural splines.
//!
//! # References
//!
//! 1. Carstensen B. Age-period-cohort models for the Lexis diagram. Stat Med.
//!    2007;26(15):3018-45.
//! 2. Clayton D, Schifflers E. Models for temporal variation in cancer rates.
//!    II: age-period-cohort models. Stat Med. 1987;6(4):469-81.
//! 3. Holford TR. The estimation of age, period and cohort effects for vital
//!    rates. Biometrics. 1983;39(2):311-24.

use epistat_core::{Estimate, Interval, Level, check};
use epistat_linalg::Mat;
use epistat_linalg::basis::{Basis, NaturalSpline};
use epistat_linalg::design::independent_columns;
use epistat_stats::dist::chi_square;
use epistat_stats::quantile::type7_counts;

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{Diagnostics, FitError, FitPolicy, Fitted, Glance, Missing, Table};

use crate::bind::Kept;
use crate::error::{Error, Result};
use crate::lexis::rates::{RateOptions, Rates, fit_rates};

pub(crate) mod engine;
pub(crate) use engine::*;

epistat_core::spec! {
    /// The age-period-cohort model of rates with natural spline effects,
    /// R's `Epi::apc.fit(data, A, P, D, Y, npar, ref.p, ref.c, dr.extr,
    /// parm)`: the cells' age, period, events and person-time by column
    /// name and the choices of `apc.fit`.
    ///
    /// [`fit`](Self::fit) gives an [`ApcFit`], refused with the fit inside
    /// when one of the five Poisson fits did not converge and the policy
    /// does not accept it. See the [module documentation](self) for the
    /// model, its identification and the parametrisations.
    ///
    /// ```no_run
    /// use epistat_core::Table;
    /// use epistat_survival::apc::Apc;
    ///
    /// # let data = Table::builder().build()?;
    /// let fit = Apc::new("age", "period", "deaths", "person_years").fit(&data)?;
    /// println!("{fit}");
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Apc {
        required {
            /// The column of the age of each cell.
            age / get_age: String as into, r "A";
            /// The column of the period of each cell.
            period / get_period: String as into, r "P";
            /// The column of the events of each cell, whole numbers.
            event / get_event: String as into, r "D";
            /// The column of the person-time of each cell.
            time / get_time: String as into, r "Y";
        }
        optional {
            /// The number of knots of the age, period and cohort splines,
            /// each at least 2.
            npar / get_npar: [usize; 3] = [5, 5, 5], r "npar";
            /// The weights of the inner product that defines the
            /// curvatures.
            dr_extr / get_dr_extr: DriftWeights = DriftWeights::PersonTime, r "dr.extr";
            /// Where the drift is reported.
            parm / get_parm: Parametrisation = Parametrisation::Acp, r "parm";
            /// The level of the intervals.
            level / get_level: epistat_core::Level = epistat_core::Level::P95, r "alpha";
            /// The relative change of the deviance that stops the Poisson
            /// fits.
            tolerance / get_tolerance: f64 = RateOptions::default().tolerance, r _;
            /// The iteration limit of each Poisson fit.
            max_iterations / get_max_iterations: usize = RateOptions::default().max_iterations, r _;
            /// What the fit accepts: a Poisson fit that did not converge.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The reference period; the median period of the events
            /// without it.
            ref_p / get_ref_p: f64, r "ref.p";
            /// The reference cohort; the median cohort of the events
            /// without it.
            ref_c / get_ref_c: f64, r "ref.c";
        }
    }
}

impl Apc {
    fn options(&self) -> ApcOptions {
        ApcOptions {
            knots: *self.get_npar(),
            reference_period: self.get_ref_p().copied(),
            reference_cohort: self.get_ref_c().copied(),
            drift_weights: *self.get_dr_extr(),
            parametrisation: *self.get_parm(),
            fit: RateOptions {
                tolerance: *self.get_tolerance(),
                max_iterations: *self.get_max_iterations(),
            },
        }
    }

    /// The model of the cells in `data`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when a Poisson fit did not
    /// converge and the policy does not accept it. [`FitError::Failed`] for
    /// a column that is missing, of the wrong kind or null, and the errors
    /// of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<ApcFit, FitError<ApcFit, Error>> {
        let columns = [
            self.get_age().as_str(),
            self.get_period(),
            self.get_event(),
            self.get_time(),
        ];
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let read = |role: &'static str, name: &str| {
            Role::new(role, name).numeric(table).map_err(Error::from)
        };
        let age = read("age", self.get_age())?;
        let period = read("period", self.get_period())?;
        let events = read("event", self.get_event())?;
        let time = read("time", self.get_time())?;
        let fit = apc_fit(
            age.values(),
            period.values(),
            events.values(),
            time.values(),
            &self.options(),
            *self.get_level(),
        )?;
        let result = crate::bind::settle(fit, |f| &mut f.diagnostics, *self.get_policy());
        crate::bind::finish(result, |mut fit| {
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// The model of cells given as slices, the engine of
    /// [`fit`](Self::fit). The specification's columns are not read.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), and as
    /// [`engine::apc::apc_fit`](crate::engine::apc::apc_fit) for the cells.
    pub fn fit_data(
        &self,
        age: &[f64],
        period: &[f64],
        events: &[f64],
        time: &[f64],
    ) -> core::result::Result<ApcFit, FitError<ApcFit, Error>> {
        let fit = apc_fit(
            age,
            period,
            events,
            time,
            &self.options(),
            *self.get_level(),
        )?;
        crate::bind::settle(fit, |f| &mut f.diagnostics, *self.get_policy())
    }
}

/// Where the drift is reported; see the module documentation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Parametrisation {
    /// Age at the reference cohort, cohort with the drift, period curvature:
    /// `apc.fit`'s `"ACP"`.
    #[default]
    Acp,
    /// Age at the reference period, period with the drift, cohort curvature:
    /// `"APC"`.
    Apc,
    /// The longitudinal age effect with the drift along cohorts, both
    /// curvatures: `"AdCP"`.
    AdCp,
    /// The cross-sectional age effect with the drift along periods, both
    /// curvatures: `"AdPC"`.
    AdPc,
}

/// The weights of the inner product that defines the curvatures, `dr.extr`
/// of `apc.fit`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum DriftWeights {
    /// Person-time, `"Y"`.
    #[default]
    PersonTime,
    /// Events, `"D"`.
    Events,
    /// $y^2 / d$, the inverse variance of the rate, `"R"`. Every cell needs an
    /// event.
    InverseVariance,
    /// The same weight for every cell.
    Equal,
}

impl Default for ApcOptions {
    /// Five knots on each scale, references at the medians, person-time
    /// weights and [`Parametrisation::Acp`], as `apc.fit`.
    fn default() -> Self {
        Self {
            knots: [5, 5, 5],
            reference_period: None,
            reference_cohort: None,
            drift_weights: DriftWeights::PersonTime,
            parametrisation: Parametrisation::Acp,
            fit: RateOptions::default(),
        }
    }
}

/// An effect at the distinct values of its variable in the data.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ApcCurve {
    pub(crate) at: Vec<f64>,
    pub(crate) values: Vec<Option<Estimate>>,
}

impl ApcCurve {
    /// The distinct values, ascending.
    #[must_use]
    pub fn at(&self) -> &[f64] {
        &self.at
    }

    /// The rate or rate ratio at each, with its interval; `None` when the
    /// fit leaves it not estimable.
    #[must_use]
    pub fn values(&self) -> &[Option<Estimate>] {
        &self.values
    }
}

/// The deviance of one model and its residual degrees of freedom.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ModelDeviance {
    pub(crate) deviance: f64,
    pub(crate) residual_df: usize,
}

impl ModelDeviance {
    /// The deviance.
    #[must_use]
    pub const fn deviance(&self) -> f64 {
        self.deviance
    }

    /// The cells used less the parameters.
    #[must_use]
    pub const fn residual_df(&self) -> usize {
        self.residual_df
    }
}

/// A likelihood ratio test of two nested models.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct DevianceTest {
    pub(crate) df: usize,
    pub(crate) deviance: f64,
    pub(crate) p_value: f64,
}

impl DevianceTest {
    /// The difference of the residual degrees of freedom.
    #[must_use]
    pub const fn df(&self) -> usize {
        self.df
    }

    /// The difference of the deviances, not negative.
    #[must_use]
    pub const fn deviance(&self) -> f64 {
        self.deviance
    }

    /// The upper tail of the chi-square distribution at `deviance`.
    #[must_use]
    pub const fn p_value(&self) -> f64 {
        self.p_value
    }
}

/// The analysis of deviance of the sub-models, as the table of `apc.fit`.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct Deviances {
    pub(crate) age: ModelDeviance,
    pub(crate) age_drift: ModelDeviance,
    pub(crate) age_cohort: ModelDeviance,
    pub(crate) age_period: ModelDeviance,
    pub(crate) age_period_cohort: ModelDeviance,
    pub(crate) drift: DevianceTest,
    pub(crate) cohort_given_drift: DevianceTest,
    pub(crate) period_given_cohort: DevianceTest,
    pub(crate) cohort_given_period: DevianceTest,
    pub(crate) period_given_drift: DevianceTest,
}

impl Deviances {
    /// Age alone.
    #[must_use]
    pub const fn age(&self) -> ModelDeviance {
        self.age
    }

    /// Age and drift.
    #[must_use]
    pub const fn age_drift(&self) -> ModelDeviance {
        self.age_drift
    }

    /// Age and cohort.
    #[must_use]
    pub const fn age_cohort(&self) -> ModelDeviance {
        self.age_cohort
    }

    /// Age and period.
    #[must_use]
    pub const fn age_period(&self) -> ModelDeviance {
        self.age_period
    }

    /// Age, period and cohort.
    #[must_use]
    pub const fn age_period_cohort(&self) -> ModelDeviance {
        self.age_period_cohort
    }

    /// The drift, age and drift against age.
    #[must_use]
    pub const fn drift(&self) -> DevianceTest {
        self.drift
    }

    /// The cohort given the drift, age-cohort against age and drift.
    #[must_use]
    pub const fn cohort_given_drift(&self) -> DevianceTest {
        self.cohort_given_drift
    }

    /// The period given the cohort, the full model against age-cohort.
    #[must_use]
    pub const fn period_given_cohort(&self) -> DevianceTest {
        self.period_given_cohort
    }

    /// The cohort given the period, the full model against age-period.
    #[must_use]
    pub const fn cohort_given_period(&self) -> DevianceTest {
        self.cohort_given_period
    }

    /// The period given the drift, age-period against age and drift.
    #[must_use]
    pub const fn period_given_drift(&self) -> DevianceTest {
        self.period_given_drift
    }
}

/// A fitted age-period-cohort model.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ApcFit {
    /// Whether the Poisson fits converged, the acceptances in force and the
    /// rows left out.
    diagnostics: Diagnostics,
    /// The number of cells given.
    n_cells: usize,
    /// The number of cells the full model used.
    n_used: usize,
    /// The events of the cells.
    n_events: f64,
    pub(crate) parametrisation: Parametrisation,
    pub(crate) age: ApcCurve,
    pub(crate) period: ApcCurve,
    pub(crate) cohort: ApcCurve,
    pub(crate) drift: Option<Estimate>,
    pub(crate) age_drift: Option<Estimate>,
    pub(crate) reference_period: f64,
    pub(crate) reference_cohort: f64,
    pub(crate) knots: [Vec<f64>; 3],
    pub(crate) deviances: Deviances,
}

impl ApcFit {
    /// The parametrisation of the effects.
    #[must_use]
    pub const fn parametrisation(&self) -> Parametrisation {
        self.parametrisation
    }

    /// The age effect, a rate per unit of person-time.
    #[must_use]
    pub const fn age(&self) -> &ApcCurve {
        &self.age
    }

    /// The period effect, a rate ratio.
    #[must_use]
    pub const fn period(&self) -> &ApcCurve {
        &self.period
    }

    /// The cohort effect, a rate ratio.
    #[must_use]
    pub const fn cohort(&self) -> &ApcCurve {
        &self.cohort
    }

    /// The drift of the full model, the rate ratio per unit of period, with
    /// its interval.
    #[must_use]
    pub const fn drift(&self) -> Option<Estimate> {
        self.drift
    }

    /// The drift of the age-drift model.
    #[must_use]
    pub const fn age_drift(&self) -> Option<Estimate> {
        self.age_drift
    }

    /// The reference period used.
    #[must_use]
    pub const fn reference_period(&self) -> f64 {
        self.reference_period
    }

    /// The reference cohort used.
    #[must_use]
    pub const fn reference_cohort(&self) -> f64 {
        self.reference_cohort
    }

    /// The knots of the age, period and cohort splines, boundary knots
    /// included, ascending.
    #[must_use]
    pub const fn knots(&self) -> &[Vec<f64>; 3] {
        &self.knots
    }

    /// The table of deviances.
    #[must_use]
    pub const fn deviances(&self) -> Deviances {
        self.deviances
    }
}

impl Fitted for ApcFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let mut glance = Glance::new(self.n_cells, self.n_used)
            .with_deviance(
                Some(self.deviances.age_period_cohort.deviance),
                Some(self.deviances.age_period_cohort.residual_df as f64),
            )
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations));
        if self.n_events.fract() == 0.0 && self.n_events >= 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a whole, non-negative count of events"
            )]
            let count = self.n_events as usize;
            glance = glance.with_events(Some(count));
        }
        glance
    }

    /// One row per value of each effect: `effect` (age, period or cohort),
    /// `at`, `estimate`, `lower` and `upper`, null where not estimable.
    fn to_table(&self) -> Table<'static> {
        let mut effect = Vec::new();
        let mut at = Vec::new();
        let mut estimate = Vec::new();
        let mut lower = Vec::new();
        let mut upper = Vec::new();
        for (name, curve) in [
            ("age", &self.age),
            ("period", &self.period),
            ("cohort", &self.cohort),
        ] {
            for (&x, value) in curve.at.iter().zip(&curve.values) {
                effect.push(name);
                at.push(x);
                estimate.push(value.as_ref().map(|e| e.estimate));
                lower.push(
                    value
                        .as_ref()
                        .and_then(|e| e.interval)
                        .and_then(|i| i.lower),
                );
                upper.push(
                    value
                        .as_ref()
                        .and_then(|e| e.interval)
                        .and_then(|i| i.upper),
                );
            }
        }
        Table::builder()
            .col("effect", effect)
            .col("at", at)
            .col("estimate", epistat_core::Col::from_options(&estimate))
            .col("lower", epistat_core::Col::from_options(&lower))
            .col("upper", epistat_core::Col::from_options(&upper))
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for ApcFit {
    /// The drift and the analysis of deviance.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Age-period-cohort model, {:?}", self.parametrisation)?;
        match &self.drift {
            Some(drift) => writeln!(f, "Drift: {drift}")?,
            None => writeln!(f, "Drift: not estimable")?,
        }
        let d = &self.deviances;
        for (name, m) in [
            ("Age", d.age),
            ("Age-drift", d.age_drift),
            ("Age-cohort", d.age_cohort),
            ("Age-period", d.age_period),
            ("Age-period-cohort", d.age_period_cohort),
        ] {
            writeln!(
                f,
                "{name}: deviance {:.3} on {} df",
                m.deviance, m.residual_df
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "{}", self.diagnostics)?;
        }
        Ok(())
    }
}

/// The likelihood ratio test of `smaller` within `larger`.
fn test(larger: &ModelDeviance, smaller: &ModelDeviance) -> DevianceTest {
    let df = smaller.residual_df.abs_diff(larger.residual_df);
    let deviance = (smaller.deviance - larger.deviance).abs();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of parameters, far below 2^53"
    )]
    let p_value = chi_square::sf(deviance, df as f64);
    DevianceTest {
        df,
        deviance,
        p_value,
    }
}

/// The exponentiated contrasts of a fit with their intervals.
fn estimates(fit: &Rates, rows: &[Vec<f64>], level: Level) -> Result<Vec<Option<Estimate>>> {
    let rows: Vec<&[f64]> = rows.iter().map(Vec::as_slice).collect();
    Ok(fit
        .ci_exp(&rows, level)?
        .into_iter()
        .map(|c| {
            c.estimate.map(|e| {
                Estimate::point(e).with_interval(Some(Interval::new(c.lower, c.upper, level)))
            })
        })
        .collect())
}

/// The cells in ascending order of `x`, cells of equal `x` in cell order.
/// The medians, the knots and the distinct values of a scale all read this
/// one order.
fn ascending(x: &[f64]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..x.len()).collect();
    order.sort_by(|&i, &j| x[i].total_cmp(&x[j]));
    order
}

/// The distinct values of `x`, ascending, and the contrast row of the first
/// cell with each; `order` is [`ascending`] of `x`.
fn distinct_rows(
    x: &[f64],
    mut order: Vec<usize>,
    row: impl Fn(usize) -> Vec<f64>,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    order.dedup_by(|j, i| x[*i].total_cmp(&x[*j]).is_eq());
    (
        order.iter().map(|&i| x[i]).collect(),
        order.into_iter().map(row).collect(),
    )
}

/// The first value of `x`, in ascending order, at which the share of the
/// events at or below it exceeds one half; `order` is [`ascending`] of `x`.
fn event_median(x: &[f64], events: &[f64], order: &[usize]) -> Result<f64> {
    let total: f64 = events.iter().sum();
    if total == 0.0 {
        return Err(Error::no_information(
            "no cell has an event, so no rate has an estimate",
        ));
    }
    let mut sum = 0.0;
    for &i in order {
        sum += events[i];
        if sum / total > 0.5 {
            return Ok(x[i]);
        }
    }
    Err(Error::internal("the shares of the events end at 1"))
}

/// The sorted distinct quantiles $(j - 0.5) / k$, $j = 1, \dots, k$, of `x`
/// repeated `events` times, of type 7; `order` is [`ascending`] of `x`.
fn event_knots(x: &[f64], events: &[f64], order: &[usize], k: usize) -> Result<Vec<f64>> {
    let order: Vec<usize> = order.iter().copied().filter(|&i| events[i] > 0.0).collect();
    let sorted: Vec<f64> = order.iter().map(|&i| x[i]).collect();
    let counts: Vec<f64> = order.iter().map(|&i| events[i]).collect();
    #[expect(
        clippy::cast_precision_loss,
        reason = "a count of knots, far below 2^53"
    )]
    let probabilities: Vec<f64> = (1..=k).map(|j| (j as f64 - 0.5) / k as f64).collect();
    let mut knots = type7_counts(&sorted, &counts, &probabilities)
        .ok_or_else(|| Error::value("the events give no sample to place the knots in"))?;
    knots.sort_by(f64::total_cmp);
    knots.dedup();
    if knots.len() < 2 {
        return Err(Error::value(
            "the events give fewer than two distinct knots on a scale",
        ));
    }
    Ok(knots)
}

/// The natural spline without intercept on the knots, the outer two as
/// boundary.
fn spline(knots: &[f64]) -> Result<NaturalSpline> {
    let last = knots.len() - 1;
    Ok(NaturalSpline::new(
        &knots[1..last],
        (knots[0], knots[last]),
        false,
    )?)
}

/// The columns of `basis` at `x`.
fn evaluate(basis: &NaturalSpline, x: &[f64]) -> Vec<Vec<f64>> {
    let mut columns = vec![vec![0.0; x.len()]; basis.len()];
    let mut row = vec![0.0; basis.len()];
    for (i, &v) in x.iter().enumerate() {
        basis.values_into(v, &mut row);
        for (column, &value) in columns.iter_mut().zip(&row) {
            column[i] = value;
        }
    }
    columns
}

/// The columns of `basis` at `x` made orthogonal to `(1, x)` under the
/// weights, less their value at `reference` when `anchored`, with the column
/// that the projection makes dependent dropped.
fn curvature(
    basis: &NaturalSpline,
    x: &[f64],
    weights: &[f64],
    reference: f64,
    anchored: bool,
) -> Result<Vec<Vec<f64>>> {
    let total: f64 = weights.iter().sum();
    let mean = weights.iter().zip(x).map(|(w, v)| w * v).sum::<f64>() / total;
    let centred: Vec<f64> = x.iter().map(|v| v - mean).collect();
    let spread: f64 = weights.iter().zip(&centred).map(|(w, s)| w * s * s).sum();
    if !(total > 0.0 && spread > 0.0) {
        return Err(Error::value(
            "the periods and the cohorts must vary over cells with weight",
        ));
    }
    let at_reference = basis.values(reference);
    let mut columns = evaluate(basis, x);
    for (column, at) in columns.iter_mut().zip(at_reference) {
        let level = weights
            .iter()
            .zip(column.iter())
            .map(|(w, m)| w * m)
            .sum::<f64>()
            / total;
        let slope = weights
            .iter()
            .zip(&centred)
            .zip(column.iter())
            .map(|((w, s), m)| w * s * m)
            .sum::<f64>()
            / spread;
        let shift = if anchored {
            at - level - slope * (reference - mean)
        } else {
            0.0
        };
        for (m, s) in column.iter_mut().zip(&centred) {
            *m -= level + slope * s + shift;
        }
    }
    let design = Mat::from_fn(x.len(), columns.len() + 1, |i, j| {
        if j == 0 { 1.0 } else { columns[j - 1][i] }
    });
    let keep = independent_columns(design.as_ref(), weights, None, 1e-8)?;
    Ok(columns
        .into_iter()
        .zip(&keep[1..])
        .filter_map(|(column, &kept)| kept.then_some(column))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knots_and_medians_follow_the_events() {
        // x repeated by events: 1, 2, 2, 3, 3, 3, 4.
        let x = [1.0, 2.0, 3.0, 4.0, 5.0];
        let d = [1.0, 2.0, 3.0, 1.0, 0.0];
        let order = ascending(&x);
        assert_eq!(event_median(&x, &d, &order).unwrap(), 3.0);
        // Type 7 at 0.25 and 0.75 of 7 values: ranks 2.5 and 5.5.
        assert_eq!(event_knots(&x, &d, &order, 2).unwrap(), vec![2.0, 3.0]);
        assert!(event_knots(&[1.0, 2.0], &[3.0, 0.0], &[0, 1], 3).is_err());
    }

    #[test]
    fn refusals() {
        let cells = [1.0, 2.0];
        let bad = |events: &[f64], options: &ApcOptions| {
            apc_fit(&cells, &cells, events, &cells, options, Level::P95).is_err()
        };
        assert!(bad(&[1.5, 1.0], &ApcOptions::default()));
        assert!(bad(
            &[1.0, 1.0],
            &ApcOptions {
                knots: [1, 5, 5],
                ..ApcOptions::default()
            }
        ));
        assert!(bad(
            &[0.0, 1.0],
            &ApcOptions {
                drift_weights: DriftWeights::InverseVariance,
                ..ApcOptions::default()
            }
        ));
    }
}
