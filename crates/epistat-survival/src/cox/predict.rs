//! The baseline hazard, predictions and predicted survival curves of a Cox fit,
//! as `basehaz`, `predict.coxph` and `survfit.coxph` of `survival`.
//!
//! All three read the fit of [`fit`](super::fit) together with the data and the
//! design matrix it was fitted on, which a [`FittedModel`] holds. None of them
//! changes the fit. The tie rule of `Cox::timefix`, the event code, the
//! offset and the weights are those of the fit. Rows of weight zero are left
//! out of the baseline, as they are left out of the fit, and are still given a
//! prediction.
//!
//! # The baseline hazard
//!
//! With `theta_j = exp((x_j - c)' beta + o_j - o_c)`, the weighted sums over the
//! risk set `R(t)` of a stratum, at an event time `t`, are
//!
//! ```text
//! S_0(t) = sum over R(t) of w_j theta_j,    S_1(t) = sum over R(t) of w_j theta_j (x_j - c),
//! ```
//!
//! and `E_0, E_1` the same sums over the events at `t` only. `W(t)` is the sum
//! of the case weights of the events and `d(t)` their number. The reference
//! `c` is the vector of means (see below), and `o_c` the weighted mean of the
//! offsets, so that `theta` is the risk relative to a subject at the means. The
//! increment of the cumulative hazard of that subject is
//!
//! ```text
//! Breslow:  h(t) = W / S_0
//! Efron:    h(t) = W (1 / d) sum over j = 0..d-1 of 1 / (S_0 - (j / d) E_0).
//! ```
//!
//! The Breslow estimate \[1\] is the Nelson-Aalen estimate with the risk scores
//! as weights. The Efron form is the Fleming-Harrington estimate \[2\] for tied
//! events, which `survfit.coxph` uses when the model was fitted with Efron
//! ties. [`CoxHazardType`] chooses, and the default follows the ties of the fit as
//! `survfit.coxph` does. The survival curve is `exp(-H)` (`stype = 2`), the
//! Kalbfleisch-Prentice product limit (`stype = 1`) is not provided.
//!
//! The variance of the curve has two parts \[3\]. With `beta` fixed, the
//! cumulative hazard has the variance `sum of v(s)` over the event times
//! `s <= t`, with `v = W / S_0^2` for Breslow and
//! `v = W (1 / d) sum of 1 / (S_0 - (j / d) E_0)^2` for Efron. The second part
//! is the variance of `beta` carried through the hazard. With
//! `xbar(s) = W (1 / d) sum of (S_1 - (j / d) E_1) / (S_0 - (j / d) E_0)^2`,
//! which is `h(s)` times the weighted mean of `x - c` over the risk set for
//! Breslow, and for a subject with `z = x - c` and `theta = exp(z' beta)`,
//!
//! ```text
//! var(theta H(t)) = theta^2 ( sum of v(s)  +  g(t)' V g(t) ),
//! g(t) = H(t) z - sum over s <= t of xbar(s).
//! ```
//!
//! `V` is the covariance of the coefficients that the fit holds, the
//! cluster-robust one when there are clusters, as in `coxph`'s `var`. The
//! standard error `se` of a curve is that of the cumulative hazard, which
//! is that of `log S`. The confidence limits are the transforms of `survfit`'s
//! `conf.type`, with the normal quantile of `conf.int`.
//!
//! [`basehaz`] returns the baseline at the event times of each stratum, with
//! these partial sums, and its `centered = FALSE` form is the hazard
//! multiplied by `exp(-c' beta)`. A stratum with no event has no time and a
//! hazard of zero everywhere. The curves are by default at every distinct exit
//! time, as `survfit` with `censor = TRUE`, and `n_censor` is the sum of the
//! case weights of the rows that leave at the time without the event.
//! `censor_times: false` gives the event times only, as `censor = FALSE`.
//!
//! # The product-limit curve
//!
//! `survfit.coxph` with `stype = 1` is the Kalbfleisch-Prentice estimate \[5\].
//! At each event time its factor `a` solves
//!
//! ```text
//! sum over the events j of  w_j theta_j / (1 - a^theta_j)  =  S_0(t),
//! ```
//!
//! the risk-set sum, which for one event is `a = (1 - w theta / S_0)^(1/theta)`
//! and for zero coefficients with unit weights is Kaplan-Meier. The curve of a
//! subject with relative risk `theta` is `S(t) = prod a(s)^theta`, here formed
//! as `exp(theta sum of ln a(s))`. `survfit` finds the root of tied events by
//! bisection on `ln a` to the spacing of doubles, where it stops after 35
//! steps from 0.5, which leaves up to `2^-36` in `a`. A time at which the risk
//! set is the set of events has the factor 0 and the curve is 0 from there.
//!
//! The cumulative hazard reported with this curve is the Breslow one, and the
//! standard error is that of `ln S`, from the delta method of the Breslow
//! hazard with the coefficient term as for the other curve. The increment of
//! the variance of the hazard at an event time is
//!
//! ```text
//! v = W / (S_0 (S_0 - E_0))      (E_0 < S_0),        v = W / S_0^2   (E_0 = S_0),
//! ```
//!
//! with `W` the case weights of the events and `E_0` the sum of case weight
//! times risk over them, so that `E_0` and `S_0` are in the same unit. The
//! second form is taken when `S_0 - E_0` is no more than `8 eps S_0`, a risk
//! set that is the set of events up to rounding. The first form is Greenwood's
//! `d / (n (n - d))` when every risk is 1, and it is
//! `W / S_0^2 (1 + E_0 / S_0 + ...)`, so that it agrees to first order in
//! `E_0 / S_0` with the variance of `ln S` of the other curve, to which
//! `ln S_KP = -H + O(increments^2)` is equivalent. `survfit.coxph` has
//! `W / (S_0 (S_0 - W))`, which compares the case weights `W` with the
//! risk-weighted `S_0` and is right only when the risks are 1. That is not
//! copied. The two agree when every risk is 1, which the tests use for the
//! comparison with `survival`, and the tests compare the rest with the
//! variance formed from direct sums. The choice of hazard form does not apply
//! and is refused.
//!
//! # Curves from a start time
//!
//! With `start_time`, as `start.time` of `survfit`, the rows that leave before
//! it are left out and the curve begins at 1 at that time, with the counts,
//! the variance and the covariance of the coefficients part restarted. Rows
//! that leave at the time itself are kept. It is an error when no event is at
//! or after it.
//!
//! # The means
//!
//! `predict.coxph` and `basehaz` measure from the means of the covariates that
//! `coxph` stores, and which are not one rule. Without entry times they are the
//! case-weighted means. With entry times they are the unweighted means of every
//! row, the case weights ignored. A column whose values are all in
//! `{-1, 0, 1}` has the mean 0. [`Centring::Coxph`] is that, and the default.
//! [`Centring::Weighted`] is the weighted mean of the rows of positive weight
//! for every column. [`Centring::Given`] takes the vector. The survival curve
//! of a subject does not depend on the choice, only the baseline `centered` or
//! not, `lp`, `risk` and `terms` do.
//!
//! # Predictions
//!
//! [`predict`] gives for every row, of the fitted data or of new data, the
//! linear predictor `(x - r)' beta + o - o_bar`, the risk `exp` of it, the
//! expected number of events, and the survival `exp(-expected)`. `r` is the
//! reference: [`Reference::Zero`] is 0, [`Reference::Sample`] the means, and
//! [`Reference::Strata`] the case-weighted mean of the row's own stratum, as in
//! `predict.coxph`, where it is the default for `lp` and `risk`. `o_bar` is the
//! mean offset over the rows of the fit. The expected number of events is
//! `(H(stop) - H(start)) theta` of the baseline above, and a right-censored fit
//! has `start = 0`. Aliased coefficients count as 0.
//!
//! `se` of the linear predictor is `sqrt(z' V z)` with `z = x - r`. `se` of the
//! risk is that times the risk. `survival` gives the standard error of
//! `exp(-expected)` as that of the expected number times the survival. The
//! standard error of the expected number is
//!
//! ```text
//! theta sqrt( v(stop) - v(start) + (g(stop) - g(start))' V (g(stop) - g(start)) ),
//! ```
//!
//! where `v` is the cumulative `sum of v(s)` and `g` is as above.
//!
//! [`predict_terms`] gives the part of the linear predictor from each group of
//! columns, which is `type = "terms"` and takes the groups as column indices.
//! Its constant is `sum of beta_a mean_a`.
//!
//! # Where this differs from `survival`
//!
//! Three results of `predict.coxph` do not follow from their definition, and
//! are not copied. `survival` 3.8-12 returns for the standard error of the risk
//! `se(lp) sqrt(risk)` where the delta method gives `se(lp) risk`. For the
//! expected number with entry times it returns `sqrt(v2 - v1)` with
//! `v = varh + g' V g` at each end, which is the difference of two variances,
//! where the variance of the increment has the difference inside the quadratic
//! form, as above. It can be negative. With no entry time the two agree. And
//! `predict(fit)` without `se.fit` or `newdata` returns the linear predictor
//! with the raw offset, where with `se.fit` the mean offset is taken out. The
//! mean offset is always taken out here. `predict(type = "expected")` for new
//! data adds the offset of the new data to the risk where it multiplies, and
//! here it multiplies. The tests compare each with the value `survival`
//! computes from its own pieces.
//!
//! For the fitted data, `predict(type = "expected")` is the event indicator
//! less the martingale residual. For a row with an event at a time shared with
//! other events, under Efron ties, that is the hazard before the time plus the
//! part `1 - j / d` of the hazard at it, where the expected number here is the
//! cumulative hazard at the time, as `survival` computes it for new data and
//! for `survival` and the standard errors of the fitted data. The two agree for
//! every other row. The tests show both.
//!
//! Rows of weight zero are dropped from the baseline, where `survival` keeps
//! them in the count of events at a time and in the times of the curve.
//! Curves for a covariate path are in [`survfit_paths`].
//!
//! # Agreement with R
//!
//! The tests give [`basehaz`], [`predict`], [`predict_terms`] and [`survfit`]
//! the coefficients and the covariance matrix that `coxph` returned, so that the
//! differences are those of these functions. The sums over `T` event times
//! carry an error of about `T` times the machine epsilon, and the products
//! with `p` coefficients add `p` more. The bounds are in the test.
//!
//! # References
//!
//! 1. Breslow N. Covariance analysis of censored survival data. Biometrics
//!    1974;30(1):89-99. doi:10.2307/2529620
//! 2. Fleming TR, Harrington DP. Nonparametric estimation of the survival
//!    distribution in censored data. Commun Stat Theory Methods
//!    1984;13(20):2469-86. doi:10.1080/03610928408828837
//! 3. Tsiatis AA. A large sample study of Cox's regression model. Ann Stat
//!    1981;9(1):93-108. doi:10.1214/aos/1176345335
//! 4. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000.
//! 5. Kalbfleisch JD, Prentice RL. The statistical analysis of failure time
//!    data. New York: Wiley; 1980.

// Rows and strata are counted in `u32`; `FittedModel` refuses more rows than
// that.
#![expect(
    clippy::cast_possible_truncation,
    reason = "the entry points check that the row count fits in u32"
)]

use epistat_core::{InputError, Level};
use std::borrow::Cow;

use epistat_linalg::MatRef;
use epistat_stats::dist::normal;
use epistat_stats::sum::compensated;

use super::{Cox, CoxModelFit, CoxTies};
use crate::check::{check_lengths, check_row_count, refuse_non_finite};
use crate::error::{Error, Result};
use crate::surv::SurvData;
use crate::survfit::confint::{self, Scale};

/// The fit with the data and the design it was fitted on.
///
/// Built by [`FittedModel::new`], which checks that the data and the design
/// are those the fit was made on, and takes the event code, the tie rule for
/// the times and the ties from the fit, so that a prediction cannot pair a
/// fit with other data or other options.
#[derive(Debug, Clone)]
pub struct FittedModel<'a> {
    pub(crate) data: &'a SurvData<'a>,
    pub(crate) x: MatRef<'a, f64>,
    pub(crate) fit: &'a CoxModelFit,
    pub(crate) options: Cox,
}

impl<'a> FittedModel<'a> {
    /// The fit `fit` of [`fit`](super::fit) with the data and the design it
    /// was made on.
    ///
    /// # Errors
    ///
    /// An input error when `data` or `x` are not those the fit was made on,
    /// compared by a fingerprint of every column the fit reads, and for a
    /// Fine-Gray fit, which has no cause-specific baseline hazard to predict
    /// from.
    pub fn new(fit: &'a CoxModelFit, data: &'a SurvData<'a>, x: MatRef<'a, f64>) -> Result<Self> {
        fit.check_input(data, x, None)?;
        Ok(Self {
            data,
            x,
            fit,
            options: fit.recorded_options()?,
        })
    }

    /// The model of a fit a step of the crate made, on data it may have
    /// rebuilt, with the options it used.
    pub(crate) fn trusted(
        data: &'a SurvData<'a>,
        x: MatRef<'a, f64>,
        fit: &'a CoxModelFit,
        options: Cox,
    ) -> Self {
        Self {
            data,
            x,
            fit,
            options,
        }
    }

    /// The data of the fit.
    #[must_use]
    pub fn data(&self) -> &'a SurvData<'a> {
        self.data
    }

    /// The design matrix of the fit.
    #[must_use]
    pub fn x(&self) -> MatRef<'a, f64> {
        self.x
    }

    /// The fit.
    #[must_use]
    pub fn fit(&self) -> &'a CoxModelFit {
        self.fit
    }
}

/// The point the covariates are measured from. See the module documentation.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub enum Centring {
    /// The means `coxph` stores: weighted without entry times, unweighted with
    /// them, and 0 for a column with all values in `{-1, 0, 1}`.
    #[default]
    Coxph,
    /// The case-weighted mean of every column over the rows of positive weight.
    Weighted,
    /// One value per column.
    Given(Vec<f64>),
}

/// How the cumulative hazard handles tied events.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoxHazardType {
    /// `W / S_0` at each time, `ctype = 1`.
    Breslow,
    /// The Fleming-Harrington form for tied events, `ctype = 2`.
    Efron,
}

/// Which covariance matrix of the coefficients the standard errors use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CoxVariance {
    /// The cluster-robust matrix when the fit has one, otherwise the
    /// model-based one, as `var` of a `coxph` fit.
    #[default]
    Auto,
    /// The model-based matrix.
    Model,
    /// The cluster-robust matrix, an error without clusters.
    Robust,
}

/// What a prediction is measured from, as `reference` of `predict.coxph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Reference {
    /// The case-weighted mean of the covariates in the row's own stratum.
    /// Without strata it is the means.
    Strata,
    /// The means of the fit, see [`Centring`].
    Sample,
    /// Zero.
    Zero,
}

/// What [`predict`] returns for a row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoxPredictType {
    /// `(x - reference)' beta + offset - mean offset`.
    LinearPredictor,
    /// The exponential of the linear predictor.
    Risk,
    /// The expected number of events between the start and the stop of the row.
    Expected,
    /// `exp(-expected)`.
    Survival,
}

/// New rows to predict for. The columns follow the design of the fit.
#[derive(Debug, Clone, Copy)]
pub struct NewData<'a> {
    /// The covariates, one row per new row.
    pub x: MatRef<'a, f64>,
    /// The caller's stratum code of each row, required when the data of the
    /// fit has strata, and not read otherwise.
    pub stratum: Option<&'a [u32]>,
    /// The start of the interval of each row, for `Expected` and `Survival`.
    /// Required when the fit has entry times, and refused otherwise.
    pub start: Option<&'a [f64]>,
    /// The stop of each row, for `Expected` and `Survival`.
    pub stop: Option<&'a [f64]>,
    /// The offset of each row, zero by default.
    pub offset: Option<&'a [f64]>,
}

impl<'a> NewData<'a> {
    /// Rows with covariates only.
    #[must_use]
    pub fn new(x: MatRef<'a, f64>) -> Self {
        Self {
            x,
            stratum: None,
            start: None,
            stop: None,
            offset: None,
        }
    }
}

/// The options of [`basehaz`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BaselineOptions {
    /// The reference the hazard is for.
    pub centring: Centring,
    /// The form of the hazard. `None` follows the ties of the fit: Efron for
    /// Efron ties and Breslow otherwise.
    pub hazard: Option<CoxHazardType>,
    /// The covariance used for the variance parts.
    pub variance: CoxVariance,
}

/// The options of [`predict`] and [`predict_terms`].
#[derive(Debug, Clone, PartialEq)]
pub struct CoxPredictOptions {
    /// The reference. `None` is the default of `predict.coxph`: `Strata` for
    /// the linear predictor and the risk and for terms `Sample`; the expected
    /// number and the survival are always from `Sample`.
    pub reference: Option<Reference>,
    /// The means.
    pub centring: Centring,
    /// The covariance of the standard errors.
    pub variance: CoxVariance,
    /// Whether to give standard errors, `se.fit`.
    pub se_fit: bool,
    /// The hazard form of the expected number, `None` as in [`BaselineOptions`].
    pub hazard: Option<CoxHazardType>,
}

impl Default for CoxPredictOptions {
    fn default() -> Self {
        Self {
            reference: None,
            centring: Centring::Coxph,
            variance: CoxVariance::Auto,
            se_fit: false,
            hazard: None,
        }
    }
}

pub use crate::survfit::ConfType;

/// The survival estimate of a curve, `stype` of `survfit.coxph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CurveType {
    /// `exp(-H(t))` of the cumulative hazard, `stype = 2`.
    #[default]
    ExpCumulativeHazard,
    /// The Kalbfleisch-Prentice product-limit estimate, `stype = 1`. It takes
    /// the Breslow hazard for the cumulative hazard and for the variance, so
    /// `hazard` must be `None`.
    KalbfleischPrentice,
}

/// The options of [`survfit`].
#[derive(Debug, Clone, PartialEq)]
pub struct CoxSurvfitOptions {
    /// The means the baseline is formed with. The curves do not depend on it.
    pub centring: Centring,
    /// The form of the hazard, as in [`BaselineOptions`], `ctype` of `survfit`.
    pub hazard: Option<CoxHazardType>,
    /// The covariance of the standard error.
    pub variance: CoxVariance,
    /// Whether to give the standard error, `se.fit`. Without it there are no
    /// confidence limits.
    pub se_fit: bool,
    /// The kind of confidence limit.
    pub conf_type: ConfType,
    /// The confidence level, `conf.int`.
    pub level: Level,
    /// The survival estimate, `stype`.
    pub curve_type: CurveType,
    /// Curves conditional on survival to this time, `start.time`: the rows
    /// that leave before it are not used, so the curves start at 1 at this time.
    /// An error when no event is at or after it. Rows that leave at the time
    /// itself are kept.
    pub start_time: Option<f64>,
    /// Whether the curves are given at every distinct exit time of the
    /// stratum, `censor = TRUE` of `survfit` and its default, with `n_censor`
    /// at the times without an event. Otherwise at the event times only.
    pub censor_times: bool,
}

impl Default for CoxSurvfitOptions {
    fn default() -> Self {
        Self {
            centring: Centring::Coxph,
            hazard: None,
            variance: CoxVariance::Auto,
            se_fit: true,
            conf_type: ConfType::Log,
            level: Level::default(),
            curve_type: CurveType::ExpCumulativeHazard,
            start_time: None,
            censor_times: true,
        }
    }
}

/// The baseline of one stratum at its event times, in ascending order.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct StratumBaseline {
    /// The caller's code of the stratum, `None` without strata.
    pub code: Option<u32>,
    /// The distinct event times.
    pub time: Vec<f64>,
    /// The sum of the case weights of the events at each time.
    pub n_events: Vec<f64>,
    /// The sum of the case weights of the rows at risk at each time.
    pub n_risk: Vec<f64>,
    /// The increment of the cumulative hazard at each time.
    pub hazard: Vec<f64>,
    /// The cumulative hazard `H(t)` at each time.
    pub cumulative_hazard: Vec<f64>,
    /// The sum of `v(s)` up to each time: the variance of the cumulative
    /// hazard if the coefficients were known.
    pub cumulative_variance: Vec<f64>,
    /// The sum of `xbar(s)` up to each time, `p` values per time.
    pub cumulative_xbar: Vec<f64>,
    /// The sum of the case weights of the rows that leave the risk set at each
    /// time without the event, the rows of other causes included.
    pub n_censor: Vec<f64>,
    // The increments behind the cumulative sums, for curves that add them
    // over a covariate path, and the Kalbfleisch-Prentice log increments
    // (empty unless that curve was asked for).
    variance_increment: Vec<f64>,
    xbar_increment: Vec<f64>,
    log_km: Vec<f64>,
    cumulative_log_km: Vec<f64>,
}

impl StratumBaseline {
    /// The number of event times `s <= t`.
    fn count_up_to(&self, t: f64) -> usize {
        self.time.partition_point(|&s| s <= t)
    }
}

/// The baseline hazard of every stratum, the result of [`basehaz`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BaselineHazard {
    /// One entry per stratum in the order of the codes, one entry without strata.
    pub strata: Vec<StratumBaseline>,
    /// The reference `c` of the covariates.
    pub centre: Vec<f64>,
    /// The weighted mean of the offsets `o_c`, 0 without an offset.
    pub offset_centre: f64,
    /// The form of the hazard.
    pub hazard_type: CoxHazardType,
    /// `exp(-c' beta)`, the factor from the centred baseline to the baseline
    /// of a subject with every covariate 0 (`centered = FALSE`).
    pub uncentring_factor: f64,
    /// The weighted rows used, `n_used` of the data.
    pub n_used: usize,
    beta: Vec<f64>,
    variance: Vec<f64>,
}

impl BaselineHazard {
    /// The cumulative hazard $\hat H(t \mid x) = \hat H_0(t)\, e^{(x - c)^\top \hat\beta + o - o_c}$
    /// at `t` of a row with covariates `x` and offset `offset` in the stratum
    /// at `slot` of [`strata`](Self::strata), with its standard error, as
    /// [`survfit`] gives them at its last event time not after `t`. Before
    /// the first event time both are 0.
    ///
    /// # Errors
    ///
    /// [`Error::Undefined`] when the risk score of the row is not finite.
    pub(crate) fn cumulative_hazard_at(
        &self,
        slot: usize,
        x: &[f64],
        offset: f64,
        t: f64,
    ) -> Result<(f64, f64)> {
        let p = self.centre.len();
        let z: Vec<f64> = x.iter().zip(&self.centre).map(|(v, c)| v - c).collect();
        let eta = z.iter().zip(&self.beta).map(|(v, b)| v * b).sum::<f64>() + offset
            - self.offset_centre;
        let theta = eta.exp();
        if !theta.is_finite() {
            return Err(Error::undefined(
                "risk score",
                "the risk score of a row is not finite",
            ));
        }
        let base = &self.strata[slot];
        let k = base.count_up_to(t);
        if k == 0 {
            return Ok((0.0, 0.0));
        }
        let h0 = base.cumulative_hazard[k - 1];
        let g: Vec<f64> = (0..p)
            .map(|a| h0 * z[a] - base.cumulative_xbar[(k - 1) * p + a])
            .collect();
        let variance = (base.cumulative_variance[k - 1] + quad(&self.variance, p, &g)) * theta * theta;
        Ok((h0 * theta, variance.max(0.0).sqrt()))
    }
}

/// The result of [`predict`]: a value per row, and its standard error when
/// requested.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CoxPrediction {
    /// The predicted value of each row.
    pub fit: Vec<f64>,
    /// The standard error of each row when `se_fit` was set.
    pub se: Option<Vec<f64>>,
}

/// The result of [`predict_terms`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct TermsPrediction {
    /// Row-major, one row per row and one column per group.
    pub fit: Vec<f64>,
    /// The standard errors laid out as `fit`, when requested.
    pub se: Option<Vec<f64>>,
    /// The number of groups.
    pub n_terms: usize,
    /// `sum of beta_a mean_a`, the constant `predict.coxph` returns as an
    /// attribute: the linear predictor is the sum of the terms plus this
    /// plus the offset, less the reference.
    pub constant: f64,
}

/// The times of the curves of one stratum.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CurveTimes {
    /// The caller's code of the stratum, `None` without strata.
    pub code: Option<u32>,
    /// The distinct event times, ascending.
    pub time: Vec<f64>,
    /// The sum of the case weights of the rows at risk.
    pub n_risk: Vec<f64>,
    /// The sum of the case weights of the events.
    pub n_event: Vec<f64>,
    /// The sum of the case weights of the rows that leave without the event.
    pub n_censor: Vec<f64>,
}

/// The curve of one row of new data.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Curve {
    /// The caller's code of the stratum of the row, `None` without strata.
    /// [`SurvCurves::times_of`] gives the times of the curve.
    pub stratum: Option<u32>,
    /// The cumulative hazard `theta H(t)` at the times of the stratum.
    pub cumulative_hazard: Vec<f64>,
    /// `exp(-cumulative_hazard)`, or the Kalbfleisch-Prentice estimate
    /// `exp(theta sum of l)` of [`CurveType::KalbfleischPrentice`].
    pub survival: Vec<f64>,
    /// The standard error of the cumulative hazard, that is of `log S`.
    pub se: Option<Vec<f64>>,
    /// The lower confidence limit, `None` where it is undefined.
    pub lower: Option<Vec<Option<f64>>>,
    /// The upper confidence limit.
    pub upper: Option<Vec<Option<f64>>>,
    /// The position of the stratum in [`SurvCurves::strata`].
    slot: usize,
}

/// The curves of [`survfit`], one per row of the new data.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SurvCurves {
    /// The times of every stratum.
    pub strata: Vec<CurveTimes>,
    /// One curve per row of new data, in order.
    pub curves: Vec<Curve>,
}

impl SurvCurves {
    /// The times of the curve of row `row` of the new data, those of its
    /// stratum; `None` for a row beyond the new data.
    #[must_use]
    pub fn times_of(&self, row: usize) -> Option<&CurveTimes> {
        self.curves.get(row).map(|curve| &self.strata[curve.slot])
    }
}

mod paths;
pub use paths::{PathCurve, PathCurves, PathData, survfit_paths};

// -- sums

/// A running sum with a compensation term, so that adding and removing rows
/// from a risk set loses no more than a rounding error of the result.
#[derive(Clone, Copy, Default)]
struct Sum {
    sum: f64,
    carry: f64,
}

impl Sum {
    fn add(&mut self, value: f64) {
        let t = self.sum + value;
        if self.sum.abs() >= value.abs() {
            self.carry += (self.sum - t) + value;
        } else {
            self.carry += (value - t) + self.sum;
        }
        self.sum = t;
    }

    fn value(self) -> f64 {
        self.sum + self.carry
    }
}

fn quad(v: &[f64], p: usize, a: &[f64]) -> f64 {
    let mut total = 0.0;
    for i in 0..p {
        let mut row = 0.0;
        for j in 0..p {
            row += v[i * p + j] * a[j];
        }
        total += a[i] * row;
    }
    total
}

/// `x_i - centre` for a row of a matrix.
fn centred_row(x: MatRef<'_, f64>, i: usize, centre: &[f64], out: &mut [f64]) {
    for (a, (o, c)) in out.iter_mut().zip(centre).enumerate() {
        *o = x[(i, a)] - c;
    }
}

// -- the model, read once

/// The model's coefficients and the columns of the data an entry point reads.
struct Model<'a> {
    p: usize,
    rows: usize,
    x: MatRef<'a, f64>,
    beta: Vec<f64>,
    variance: Vec<f64>,
    data: SurvData<'a>,
    is_event: Vec<bool>,
    weight: Cow<'a, [f64]>,
    stratum: Cow<'a, [u32]>,
    n_strata: usize,
    has_start: bool,
    offset: Option<&'a [f64]>,
    ties: CoxTies,
}

impl<'a> Model<'a> {
    fn new(m: &FittedModel<'a>, variance: CoxVariance) -> Result<Self> {
        let rows = m.data.n_rows();
        check_row_count(rows)?;
        check_lengths(&[("data", rows), ("x", m.x.nrows())])?;
        let p = m.x.ncols();
        check_lengths(&[("x columns", p), ("coefficients", m.fit.coefficients.len())])?;
        for i in 0..rows {
            for j in 0..p {
                if !m.x[(i, j)].is_finite() {
                    return Err(InputError::NotFinite {
                        what: "x",
                        row: i,
                        column: Some(j),
                    }
                    .into());
                }
            }
        }
        if p > 0 && m.fit.coefficients.iter().all(Option::is_none) {
            return Err(Error::fit(
                "fit: the model has no estimate, so there is nothing to predict from",
            ));
        }
        let beta: Vec<f64> = m
            .fit
            .coefficients
            .iter()
            .map(|c| c.unwrap_or(0.0))
            .collect();
        let chosen =
            match variance {
                CoxVariance::Auto => m
                    .fit
                    .robust_covariance
                    .as_ref()
                    .unwrap_or(&m.fit.covariance),
                CoxVariance::Model => &m.fit.covariance,
                CoxVariance::Robust => m.fit.robust_covariance.as_ref().ok_or_else(|| {
                    Error::fit("variance: the fit has no cluster-robust covariance")
                })?,
            };
        if chosen.dim() != p {
            return Err(Error::mismatch("fit: the covariance is not p by p"));
        }
        let variance: Vec<f64> = chosen.as_slice().iter().map(|v| v.unwrap_or(0.0)).collect();
        let data = m.data.clone().with_timefix(*m.options.get_timefix())?;
        let surv = data.followup();
        let code = match (m.options.get_cause().copied(), surv.n_codes()) {
            (None, 1) => 1,
            (Some(code), _) => code,
            (None, _) => {
                return Err(Error::missing(
                    "cause: the status has several codes, so the event code is required",
                ));
            }
        };
        let is_event: Vec<bool> = data.cause(code)?.iter().collect();
        let has_start = surv.start().is_some();
        let weight = m
            .data
            .weight()
            .map_or_else(|| Cow::Owned(vec![1.0; rows]), Cow::Borrowed);
        let stratum = m
            .data
            .stratum()
            .map_or_else(|| Cow::Owned(vec![0; rows]), Cow::Borrowed);
        let n_strata = data.n_strata().max(1);
        Ok(Self {
            p,
            rows,
            x: m.x,
            beta,
            variance,
            data,
            is_event,
            weight,
            stratum,
            n_strata,
            has_start,
            offset: m.data.offset(),
            ties: *m.options.get_ties(),
        })
    }

    fn has_strata(&self) -> bool {
        self.data.stratum().is_some()
    }

    fn stop(&self) -> &[f64] {
        self.data.followup().stop()
    }

    fn start(&self) -> Option<&[f64]> {
        self.data.followup().start()
    }

    /// The default hazard form follows the ties of the fit. Any rule other
    /// than Efron is Breslow, as `survfit.coxph` has it.
    fn hazard_type(&self, chosen: Option<CoxHazardType>) -> CoxHazardType {
        chosen.unwrap_or(if self.ties == CoxTies::Efron {
            CoxHazardType::Efron
        } else {
            CoxHazardType::Breslow
        })
    }

    fn means(&self, centring: &Centring) -> Result<Vec<f64>> {
        let (p, rows) = (self.p, self.rows);
        match centring {
            Centring::Given(values) => {
                check_lengths(&[("x columns", p), ("centring", values.len())])?;
                refuse_non_finite(values, "centring")?;
                Ok(values.clone())
            }
            Centring::Weighted | Centring::Coxph => {
                let coxph = *centring == Centring::Coxph;
                let weighted = !(coxph && self.has_start);
                let total = compensated(self.weight.iter().copied());
                let mut means = vec![0.0; p];
                for (a, mean) in means.iter_mut().enumerate() {
                    if coxph && (0..rows).all(|i| matches!(self.x[(i, a)], -1.0 | 0.0 | 1.0)) {
                        continue;
                    }
                    *mean = if weighted {
                        compensated((0..rows).map(|i| self.weight[i] * self.x[(i, a)])) / total
                    } else {
                        compensated((0..rows).map(|i| self.x[(i, a)])) / rows as f64
                    };
                }
                Ok(means)
            }
        }
    }

    /// The weighted mean of the offsets, 0 without an offset.
    fn weighted_offset_mean(&self) -> f64 {
        self.offset.map_or(0.0, |o| {
            let total = compensated(self.weight.iter().copied());
            compensated((0..self.rows).map(|i| self.weight[i] * o[i])) / total
        })
    }

    /// The unweighted mean of the offsets over every row, as `predict.coxph`
    /// has it.
    fn plain_offset_mean(&self) -> f64 {
        self.offset
            .map_or(0.0, |o| compensated(o.iter().copied()) / self.rows as f64)
    }

    fn dot_beta(&self, z: &[f64]) -> f64 {
        let mut total = 0.0;
        for (value, b) in z.iter().zip(&self.beta) {
            total += value * b;
        }
        total
    }

    fn levels(&self) -> Option<Vec<u32>> {
        self.data.stratum_levels().map(|l| l.to_vec())
    }

    /// The dense stratum of each row of new data.
    fn new_strata(&self, new: &NewData<'_>) -> Result<Vec<usize>> {
        let rows = new.x.nrows();
        let Some(levels) = self.levels() else {
            return Ok(vec![0; rows]);
        };
        let Some(codes) = new.stratum else {
            return Err(Error::missing(
                "newdata: the stratum is required, the fit has strata",
            ));
        };
        check_lengths(&[("newdata x", rows), ("newdata stratum", codes.len())])?;
        codes
            .iter()
            .map(|code| {
                levels.binary_search(code).map_err(|_| {
                    Error::out_of_range(format!(
                        "newdata: stratum {code} is not a stratum of the fit"
                    ))
                })
            })
            .collect()
    }

    fn check_new(&self, new: &NewData<'_>) -> Result<()> {
        let rows = new.x.nrows();
        if new.x.ncols() != self.p {
            return Err(Error::mismatch(format!(
                "newdata x has {} columns, the fit has {}",
                new.x.ncols(),
                self.p
            )));
        }
        for i in 0..rows {
            for j in 0..self.p {
                if !new.x[(i, j)].is_finite() {
                    return Err(InputError::NotFinite {
                        what: "newdata x",
                        row: i,
                        column: Some(j),
                    }
                    .into());
                }
            }
        }
        if let Some(offset) = new.offset {
            check_lengths(&[("newdata x", rows), ("newdata offset", offset.len())])?;
            refuse_non_finite(offset, "newdata offset")?;
        }
        Ok(())
    }

    /// The case-weighted mean of the covariates of every stratum, `p` per
    /// stratum.
    fn stratum_means(&self) -> Result<Vec<f64>> {
        let p = self.p;
        let mut sums = vec![Sum::default(); self.n_strata * p];
        let mut totals = vec![Sum::default(); self.n_strata];
        for i in 0..self.rows {
            let s = self.stratum[i] as usize;
            totals[s].add(self.weight[i]);
            for a in 0..p {
                sums[s * p + a].add(self.weight[i] * self.x[(i, a)]);
            }
        }
        let mut out = vec![0.0; self.n_strata * p];
        for s in 0..self.n_strata {
            let total = totals[s].value();
            if total <= 0.0 {
                return Err(Error::no_information(format!(
                    "reference: stratum level {s} has no weight, so its mean is undefined"
                )));
            }
            for a in 0..p {
                out[s * p + a] = sums[s * p + a].value() / total;
            }
        }
        Ok(out)
    }
}

// -- the baseline

/// The sums at one event time, and the increments they give.
struct Increment {
    hazard: f64,
    variance: f64,
    xbar: Vec<f64>,
}

fn increment(
    kind: CoxHazardType,
    weight: f64,
    count: usize,
    s0: f64,
    s1: &[f64],
    e0: f64,
    e1: &[f64],
) -> Result<Increment> {
    let p = s1.len();
    let bad = || {
        Error::undefined(
            "risk set",
            "the sum of the risk scores of a risk set is not positive",
        )
    };
    match kind {
        CoxHazardType::Breslow => {
            if !(s0 > 0.0 && s0.is_finite()) {
                return Err(bad());
            }
            let hazard = weight / s0;
            Ok(Increment {
                hazard,
                variance: weight / (s0 * s0),
                xbar: s1.iter().map(|&s| (s / s0) * hazard).collect(),
            })
        }
        CoxHazardType::Efron => {
            let d = count as f64;
            let (mut sum1, mut sum2) = (0.0, 0.0);
            let mut xbar = vec![0.0; p];
            for j in 0..count {
                let fraction = j as f64 / d;
                let denominator = s0 - e0 * fraction;
                if !(denominator > 0.0 && denominator.is_finite()) {
                    return Err(bad());
                }
                let t = 1.0 / denominator;
                sum1 += t / d;
                sum2 += t * t / d;
                for a in 0..p {
                    xbar[a] += ((s1[a] - e1[a] * fraction) * t * t) / d;
                }
            }
            Ok(Increment {
                hazard: weight * sum1,
                variance: weight * sum2,
                xbar: xbar.iter().map(|v| weight * v).collect(),
            })
        }
    }
}

/// What a baseline is built for.
#[derive(Clone, Copy)]
struct BuildSpec {
    kind: CoxHazardType,
    /// The Kalbfleisch-Prentice increments are formed besides the hazard, and
    /// the variance increments are those of that curve.
    product_limit: bool,
    /// Every distinct exit time is a time of the baseline, not only the
    /// event times.
    all_times: bool,
    /// Rows that leave before this time are not used.
    start_time: Option<f64>,
}

impl BuildSpec {
    fn events_only(kind: CoxHazardType) -> Self {
        Self {
            kind,
            product_limit: false,
            all_times: false,
            start_time: None,
        }
    }
}

/// The log of the Kalbfleisch-Prentice survival increment at one time: the
/// `l` with `sum over the events of w_j theta_j / (1 - exp(theta_j l)) = s0`.
///
/// `w` and `theta` are the case weight and the relative risk of each event and
/// `s0` the risk-set sum `sum of w theta`. One event has the closed form
/// `ln(1 - w theta / s0) / theta`. With ties the left side increases from
/// `sum of w theta` at `l = -infinity` to infinity at 0, and the root is found
/// by bisection down to the spacing of doubles. When `s0` is no more than the
/// sum of `w theta` of the events the root is `-infinity`.
fn log_product_limit(w: &[f64], theta: &[f64], s0: f64) -> f64 {
    if let ([w], [theta]) = (w, theta) {
        return (-(w * theta) / s0).ln_1p() / theta;
    }
    let mut floor = 0.0;
    for (w, t) in w.iter().zip(theta) {
        floor += w * t;
    }
    if s0 <= floor {
        return f64::NEG_INFINITY;
    }
    let g = |l: f64| {
        let mut total = 0.0;
        for (w, t) in w.iter().zip(theta) {
            total += w * t / -(t * l).exp_m1();
        }
        total
    };
    // Bracket: g(lo) < s0 <= g(hi) with hi close to 0.
    let mut hi = -f64::MIN_POSITIVE;
    let mut lo = -1.0;
    let mut width = 1.0;
    while g(lo) >= s0 {
        hi = lo;
        width *= 2.0;
        lo -= width;
        if lo < -1.0e6 {
            return f64::NEG_INFINITY;
        }
    }
    for _ in 0..2200 {
        let mid = lo + (hi - lo) / 2.0;
        if mid <= lo || mid >= hi {
            break;
        }
        if g(mid) < s0 {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 2.0 * f64::EPSILON * mid.abs() {
            break;
        }
    }
    lo + (hi - lo) / 2.0
}

/// The baseline of every stratum with `centre` and `offset_centre`.
#[expect(
    clippy::too_many_lines,
    reason = "one sweep over the risk sets with the options of every curve"
)]
fn build_baseline(
    model: &Model<'_>,
    centre: Vec<f64>,
    offset_centre: f64,
    spec: BuildSpec,
) -> Result<BaselineHazard> {
    let kind = spec.kind;
    let p = model.p;
    let rows = model.rows;
    let stop = model.stop();
    let start = model.start();
    // The risk score of every row of positive weight, w * theta.
    let mut z = vec![0.0; p];
    let mut risk = vec![0.0; rows];
    let mut relative = vec![0.0; if spec.product_limit { rows } else { 0 }];
    for i in 0..rows {
        if model.weight[i] > 0.0 {
            centred_row(model.x, i, &centre, &mut z);
            let eta = model.dot_beta(&z) + model.offset.map_or(0.0, |o| o[i] - offset_centre);
            let theta = eta.exp();
            if !theta.is_finite() {
                return Err(Error::undefined(
                    "risk score",
                    "the risk score of a row is not finite; the offset or the coefficients are too large",
                ));
            }
            risk[i] = model.weight[i] * theta;
            if spec.product_limit {
                relative[i] = theta;
            }
        }
    }
    if let Some(from) = spec.start_time {
        let any_event =
            (0..rows).any(|i| model.weight[i] > 0.0 && model.is_event[i] && stop[i] >= from);
        if !any_event {
            return Err(Error::no_information(
                "start_time: no event is at or after it, so there is no curve",
            ));
        }
    }
    let levels = model.levels();
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); model.n_strata];
    for i in 0..rows {
        if model.weight[i] > 0.0 && spec.start_time.is_none_or(|from| stop[i] >= from) {
            members[model.stratum[i] as usize].push(i as u32);
        }
    }
    let mut strata = Vec::with_capacity(model.n_strata);
    for (s, order) in members.iter_mut().enumerate() {
        let code = levels.as_ref().map(|l| l[s]);
        // Descending exit time, ties in input order.
        order.sort_by(|&a, &b| stop[b as usize].total_cmp(&stop[a as usize]));
        let len = order.len();
        let mut by_start: Vec<u32> = (0..len as u32).collect();
        if let Some(start) = start {
            by_start.sort_by(|&a, &b| {
                start[order[b as usize] as usize].total_cmp(&start[order[a as usize] as usize])
            });
        }
        let mut s0 = Sum::default();
        let mut s1 = vec![Sum::default(); p];
        let mut count = Sum::default();
        let (mut entering, mut leaving) = (0usize, 0usize);
        let mut time = Vec::new();
        let mut n_events = Vec::new();
        let mut n_risk = Vec::new();
        let mut n_censor = Vec::new();
        let mut hazard = Vec::new();
        let mut variance = Vec::new();
        let mut xbar: Vec<f64> = Vec::new();
        let mut log_km = Vec::new();
        let mut position = 0;
        while position < len {
            let t = stop[order[position] as usize];
            let mut end = position;
            while end < len && stop[order[end] as usize].total_cmp(&t).is_eq() {
                end += 1;
            }
            let (group_start, group_end) = (position, end);
            let events: Vec<usize> = (position..end)
                .filter(|&k| model.is_event[order[k] as usize])
                .collect();
            position = end;
            if events.is_empty() && !spec.all_times {
                continue;
            }
            while entering < len && stop[order[entering] as usize] >= t {
                let i = order[entering] as usize;
                centred_row(model.x, i, &centre, &mut z);
                s0.add(risk[i]);
                count.add(model.weight[i]);
                for a in 0..p {
                    s1[a].add(risk[i] * z[a]);
                }
                entering += 1;
            }
            if let Some(start) = start {
                while leaving < len && start[order[by_start[leaving] as usize] as usize] >= t {
                    let i = order[by_start[leaving] as usize] as usize;
                    centred_row(model.x, i, &centre, &mut z);
                    s0.add(-risk[i]);
                    count.add(-model.weight[i]);
                    for a in 0..p {
                        s1[a].add(-(risk[i] * z[a]));
                    }
                    leaving += 1;
                }
            }
            let mut weight = 0.0;
            let mut e0 = 0.0;
            let mut e1 = vec![0.0; p];
            for &k in &events {
                let i = order[k] as usize;
                centred_row(model.x, i, &centre, &mut z);
                weight += model.weight[i];
                e0 += risk[i];
                for a in 0..p {
                    e1[a] += risk[i] * z[a];
                }
            }
            let sums1: Vec<f64> = s1.iter().map(|v| v.value()).collect();
            let mut inc = if events.is_empty() {
                Increment {
                    hazard: 0.0,
                    variance: 0.0,
                    xbar: vec![0.0; p],
                }
            } else {
                increment(kind, weight, events.len(), s0.value(), &sums1, e0, &e1)?
            };
            if spec.product_limit && !events.is_empty() {
                // The product-limit curve takes the Breslow hazard and a
                // Greenwood-type variance.
                let at_risk = s0.value();
                inc.variance = if at_risk - e0 > 8.0 * f64::EPSILON * at_risk {
                    weight / (at_risk * (at_risk - e0))
                } else {
                    weight / (at_risk * at_risk)
                };
                let w: Vec<f64> = events
                    .iter()
                    .map(|&k| model.weight[order[k] as usize])
                    .collect();
                let theta: Vec<f64> = events
                    .iter()
                    .map(|&k| relative[order[k] as usize])
                    .collect();
                log_km.push(log_product_limit(&w, &theta, at_risk));
            } else if spec.product_limit {
                log_km.push(0.0);
            }
            let mut censored = 0.0;
            for &row in &order[group_start..group_end] {
                if !model.is_event[row as usize] {
                    censored += model.weight[row as usize];
                }
            }
            time.push(t);
            n_events.push(weight);
            n_risk.push(count.value());
            n_censor.push(censored);
            hazard.push(inc.hazard);
            variance.push(inc.variance);
            xbar.extend(inc.xbar);
        }
        // The sweep ran in descending time.
        time.reverse();
        n_events.reverse();
        n_risk.reverse();
        n_censor.reverse();
        hazard.reverse();
        variance.reverse();
        log_km.reverse();
        let events = time.len();
        let mut reversed = vec![0.0; xbar.len()];
        for k in 0..events {
            let from = (events - 1 - k) * p;
            reversed[k * p..(k + 1) * p].copy_from_slice(&xbar[from..from + p]);
        }
        let mut cumulative_hazard = Vec::with_capacity(events);
        let mut cumulative_variance = Vec::with_capacity(events);
        let mut cumulative_xbar = Vec::with_capacity(events * p);
        let mut cumulative_log_km = Vec::with_capacity(log_km.len());
        let (mut h, mut v, mut l) = (0.0, 0.0, 0.0);
        let mut x_sum = vec![0.0; p];
        for k in 0..events {
            h += hazard[k];
            v += variance[k];
            cumulative_hazard.push(h);
            cumulative_variance.push(v);
            for a in 0..p {
                x_sum[a] += reversed[k * p + a];
            }
            cumulative_xbar.extend_from_slice(&x_sum);
            if spec.product_limit {
                l += log_km[k];
                cumulative_log_km.push(l);
            }
        }
        strata.push(StratumBaseline {
            code,
            time,
            n_events,
            n_risk,
            hazard,
            cumulative_hazard,
            cumulative_variance,
            cumulative_xbar,
            n_censor,
            variance_increment: variance,
            xbar_increment: reversed,
            log_km,
            cumulative_log_km,
        });
    }
    let shift = model.dot_beta(&centre);
    Ok(BaselineHazard {
        strata,
        offset_centre,
        hazard_type: kind,
        uncentring_factor: (-shift).exp(),
        n_used: model.data.n_used(),
        beta: model.beta.clone(),
        variance: model.variance.clone(),
        centre,
    })
}

fn baseline_of(
    model: &Model<'_>,
    centring: &Centring,
    hazard: Option<CoxHazardType>,
) -> Result<BaselineHazard> {
    let centre = model.means(centring)?;
    build_baseline(
        model,
        centre,
        model.weighted_offset_mean(),
        BuildSpec::events_only(model.hazard_type(hazard)),
    )
}

/// The means of the covariates a baseline and a prediction are measured from,
/// for the rule `centring`.
///
/// A curve of "the average subject" is [`survfit`] at these values.
///
/// # Errors
///
/// An input error as for [`basehaz`].
pub fn reference_means(model: &FittedModel<'_>, centring: &Centring) -> Result<Vec<f64>> {
    Model::new(model, CoxVariance::Auto)?.means(centring)
}

/// The weighted mean of the offsets of the fit, 0 without an offset.
///
/// The curve of the average subject is [`survfit`] at [`reference_means`] with
/// this offset, as `survfit.coxph` without `newdata` gives it.
///
/// # Errors
///
/// An input error as for [`basehaz`].
pub fn reference_offset(model: &FittedModel<'_>) -> Result<f64> {
    Ok(Model::new(model, CoxVariance::Auto)?.weighted_offset_mean())
}

/// The baseline cumulative hazard of every stratum, as `basehaz` of
/// `survival`. See the module documentation for the definition and for how
/// it differs from `survival`.
///
/// # Errors
///
/// An input error when `x` has another number of rows than the data or a
/// value that is not finite, when the fit has no estimate or a covariance of
/// another size, when `variance` is `Robust` and the fit has no robust
/// covariance, when the offset has another length than the data, when the
/// event code is missing for a status with several codes or outside the
/// codes, when `Centring::Given` has another length than `x` has columns, and
/// when a risk score or a risk set sum is not finite or not positive.
pub fn basehaz(model: &FittedModel<'_>, opts: &BaselineOptions) -> Result<BaselineHazard> {
    let m = Model::new(model, opts.variance)?;
    baseline_of(&m, &opts.centring, opts.hazard)
}

// -- predict

fn expected_parts(
    baseline: &BaselineHazard,
    stratum: usize,
    start: f64,
    stop: f64,
) -> (f64, f64, usize, usize) {
    let s = &baseline.strata[stratum];
    let (k1, k2) = (s.count_up_to(start), s.count_up_to(stop));
    let at = |k: usize| {
        if k == 0 {
            0.0
        } else {
            s.cumulative_hazard[k - 1]
        }
    };
    let var = |k: usize| {
        if k == 0 {
            0.0
        } else {
            s.cumulative_variance[k - 1]
        }
    };
    (at(k2) - at(k1), var(k2) - var(k1), k1, k2)
}

/// Predictions for the rows of the fitted data (`newdata` `None`) or for new
/// rows. See the module documentation for the definitions, the standard errors
/// and where they differ from `predict.coxph`.
///
/// The result has one value for every row, including rows of weight zero.
///
/// # Errors
///
/// An input error as for [`basehaz`], and when `newdata` has another number
/// of columns than the fit or a value that is not finite, a stratum that is not
/// one of the fit or missing for a fit with strata, a start or stop of another
/// length, a start for a fit without entry times or a missing start for a fit
/// with them, a missing stop for `Expected` and `Survival`, or a stop not after
/// its start. Also when the reference is `Strata` and a stratum carries no
/// weight.
pub fn predict(
    model: &FittedModel<'_>,
    kind: CoxPredictType,
    newdata: Option<&NewData<'_>>,
    opts: &CoxPredictOptions,
) -> Result<CoxPrediction> {
    let m = Model::new(model, opts.variance)?;
    let p = m.p;
    let expected = matches!(kind, CoxPredictType::Expected | CoxPredictType::Survival);
    let reference = if expected {
        Reference::Sample
    } else {
        opts.reference.unwrap_or(Reference::Strata)
    };
    let (xm, rows, strata, offset): (MatRef<'_, f64>, usize, Vec<usize>, Option<&[f64]>) =
        match newdata {
            None => (
                m.x,
                m.rows,
                m.stratum.iter().map(|&s| s as usize).collect(),
                m.offset,
            ),
            Some(new) => {
                m.check_new(new)?;
                (new.x, new.x.nrows(), m.new_strata(new)?, new.offset)
            }
        };
    let means = m.means(&opts.centring)?;
    let stratum_means = if reference == Reference::Strata && m.has_strata() {
        Some(m.stratum_means()?)
    } else {
        None
    };
    let reference_of = |i: usize, out: &mut [f64]| match reference {
        Reference::Zero => out.fill(0.0),
        Reference::Sample => out.copy_from_slice(&means),
        Reference::Strata => match &stratum_means {
            Some(all) => out.copy_from_slice(&all[strata[i] * p..(strata[i] + 1) * p]),
            None => out.copy_from_slice(&means),
        },
    };
    let mut fit = Vec::with_capacity(rows);
    let mut se = opts.se_fit.then(|| Vec::with_capacity(rows));
    let mut centre = vec![0.0; p];
    let mut z = vec![0.0; p];
    match kind {
        CoxPredictType::LinearPredictor | CoxPredictType::Risk => {
            let mean_offset = m.plain_offset_mean();
            for i in 0..rows {
                reference_of(i, &mut centre);
                centred_row(xm, i, &centre, &mut z);
                let lp = m.dot_beta(&z) + (offset.map_or(0.0, |o| o[i]) - mean_offset);
                let value = if kind == CoxPredictType::Risk {
                    lp.exp()
                } else {
                    lp
                };
                fit.push(value);
                if let Some(se) = se.as_mut() {
                    let s = quad(&m.variance, p, &z).sqrt();
                    se.push(if kind == CoxPredictType::Risk {
                        s * value
                    } else {
                        s
                    });
                }
            }
        }
        CoxPredictType::Expected | CoxPredictType::Survival => {
            let (starts, stops) = match newdata {
                None => (m.start().map(<[f64]>::to_vec), m.stop().to_vec()),
                Some(new) => {
                    let Some(stop) = new.stop else {
                        return Err(Error::missing("newdata: the stop is required"));
                    };
                    check_lengths(&[("newdata x", rows), ("newdata stop", stop.len())])?;
                    refuse_non_finite(stop, "newdata stop")?;
                    match (m.has_start, new.start) {
                        (true, None) => {
                            return Err(Error::missing(
                                "newdata: the fit has entry times, so the start is required",
                            ));
                        }
                        (false, Some(_)) => {
                            return Err(Error::not_applicable(
                                "newdata: the fit has no entry times, so the start is refused",
                            ));
                        }
                        _ => {}
                    }
                    if let Some(start) = new.start {
                        check_lengths(&[("newdata x", rows), ("newdata start", start.len())])?;
                        refuse_non_finite(start, "newdata start")?;
                        if start.iter().zip(stop).any(|(a, b)| a >= b) {
                            return Err(Error::value("newdata: a start is not before its stop"));
                        }
                    }
                    (new.start.map(<[f64]>::to_vec), stop.to_vec())
                }
            };
            let baseline = baseline_of(&m, &opts.centring, opts.hazard)?;
            for i in 0..rows {
                centred_row(xm, i, &baseline.centre, &mut z);
                let eta = m.dot_beta(&z) + offset.map_or(0.0, |o| o[i] - baseline.offset_centre);
                let theta = eta.exp();
                if !theta.is_finite() {
                    return Err(Error::undefined(
                        "risk score",
                        "the risk score of a row is not finite",
                    ));
                }
                let begin = starts.as_ref().map_or(f64::NEG_INFINITY, |s| s[i]);
                let (increment, variance, k1, k2) =
                    expected_parts(&baseline, strata[i], begin, stops[i]);
                let value = increment * theta;
                let survival = (-value).exp();
                fit.push(if kind == CoxPredictType::Survival {
                    survival
                } else {
                    value
                });
                if let Some(se) = se.as_mut() {
                    let s = &baseline.strata[strata[i]];
                    let mut g = vec![0.0; p];
                    for a in 0..p {
                        let upto = |k: usize| {
                            if k == 0 {
                                0.0
                            } else {
                                s.cumulative_xbar[(k - 1) * p + a]
                            }
                        };
                        g[a] = increment * z[a] - (upto(k2) - upto(k1));
                    }
                    let var = variance + quad(&m.variance, p, &g);
                    let s = theta * var.sqrt();
                    se.push(if kind == CoxPredictType::Survival {
                        s * survival
                    } else {
                        s
                    });
                }
            }
        }
    }
    Ok(CoxPrediction { fit, se })
}

/// The part of the linear predictor from each group of columns, as
/// `predict(type = "terms")`.
///
/// `groups` lists the column indices of each term. Aliased columns are left
/// out of a group. The default reference is `Sample`, and the offset is not
/// part of a term.
///
/// # Errors
///
/// An input error as for [`predict`], and when an index is not a column.
pub fn predict_terms(
    model: &FittedModel<'_>,
    groups: &[&[usize]],
    newdata: Option<&NewData<'_>>,
    opts: &CoxPredictOptions,
) -> Result<TermsPrediction> {
    let m = Model::new(model, opts.variance)?;
    let p = m.p;
    if groups.iter().flat_map(|g| g.iter()).any(|&a| a >= p) {
        return Err(Error::out_of_range("groups: an index is not a column of x"));
    }
    let aliased: Vec<bool> = model.fit.coefficients.iter().map(Option::is_none).collect();
    let reference = opts.reference.unwrap_or(Reference::Sample);
    let (xm, rows, strata): (MatRef<'_, f64>, usize, Vec<usize>) = match newdata {
        None => (m.x, m.rows, m.stratum.iter().map(|&s| s as usize).collect()),
        Some(new) => {
            m.check_new(new)?;
            (new.x, new.x.nrows(), m.new_strata(new)?)
        }
    };
    let means = m.means(&opts.centring)?;
    let stratum_means = if reference == Reference::Strata && m.has_strata() {
        Some(m.stratum_means()?)
    } else {
        None
    };
    let k = groups.len();
    let mut fit = Vec::with_capacity(rows * k);
    let mut se = opts.se_fit.then(|| Vec::with_capacity(rows * k));
    let mut centre = vec![0.0; p];
    let mut z = vec![0.0; p];
    for i in 0..rows {
        match reference {
            Reference::Zero => centre.fill(0.0),
            Reference::Sample => centre.copy_from_slice(&means),
            Reference::Strata => match &stratum_means {
                Some(all) => centre.copy_from_slice(&all[strata[i] * p..(strata[i] + 1) * p]),
                None => centre.copy_from_slice(&means),
            },
        }
        centred_row(xm, i, &centre, &mut z);
        for group in groups {
            let columns: Vec<usize> = group.iter().copied().filter(|&a| !aliased[a]).collect();
            let mut value = 0.0;
            for &a in &columns {
                value += z[a] * m.beta[a];
            }
            fit.push(value);
            if let Some(se) = se.as_mut() {
                let mut total = 0.0;
                for &a in &columns {
                    let mut row = 0.0;
                    for &b in &columns {
                        row += m.variance[a * p + b] * z[b];
                    }
                    total += z[a] * row;
                }
                se.push(total.sqrt());
            }
        }
    }
    let constant = (0..p)
        .filter(|&a| !aliased[a])
        .fold(0.0, |acc, a| acc + m.beta[a] * means[a]);
    Ok(TermsPrediction {
        fit,
        se,
        n_terms: k,
        constant,
    })
}

// -- survival curves

/// The limits of one curve point, `None` where undefined. The standard error
/// is that of `log S`.
#[expect(
    clippy::float_cmp,
    reason = "exact one is a probability the curve reaches"
)]
fn limits(kind: ConfType, s: f64, se: f64, z: f64) -> (Option<f64>, Option<f64>) {
    let keep = |v: f64| v.is_finite().then_some(v);
    // An undefined standard error gives undefined limits. Without this the
    // clamps below would turn a NaN into a limit of exactly 0 or 1, since
    // `max` and `min` drop a NaN operand.
    if kind == ConfType::None || !se.is_finite() || !s.is_finite() {
        return (None, None);
    }
    if se == 0.0 && kind != ConfType::Arcsin && kind != ConfType::Plain {
        return (Some(s), Some(s));
    }
    if kind == ConfType::Arcsin && s == 1.0 && se == 0.0 {
        // The arcsin spread is 0 * infinity here, which is undefined, as
        // survfit's NaN shows; an interval of [0, 1] around a certain 1 would
        // be a number for it.
        return (None, None);
    }
    if s == 0.0 && matches!(kind, ConfType::Log | ConfType::Logit | ConfType::Arcsin) {
        return (None, None);
    }
    if (s <= 0.0 || s >= 1.0) && kind == ConfType::LogLog {
        return (None, None);
    }
    let (lower, upper) = confint::limits(kind, z, s, se, Scale::Log, None);
    (keep(lower), keep(upper))
}

type Band = Option<Vec<Option<f64>>>;

/// The lower and upper limits of a curve, `None` without a standard error or
/// with no limits asked for.
fn bands(kind: ConfType, survival: &[f64], se: Option<&[f64]>, z: f64) -> (Band, Band) {
    match se {
        Some(se) if kind != ConfType::None => {
            let pairs: Vec<(Option<f64>, Option<f64>)> = survival
                .iter()
                .zip(se)
                .map(|(&s, &e)| limits(kind, s, e, z))
                .collect();
            (
                Some(pairs.iter().map(|q| q.0).collect()),
                Some(pairs.iter().map(|q| q.1).collect()),
            )
        }
        _ => (None, None),
    }
}

/// The baseline a curve is read from, for the options of [`survfit`].
fn curve_baseline(m: &Model<'_>, opts: &CoxSurvfitOptions) -> Result<BaselineHazard> {
    let product_limit = opts.curve_type == CurveType::KalbfleischPrentice;
    if product_limit && opts.hazard.is_some() {
        return Err(Error::options(
            "hazard: the Kalbfleisch-Prentice curve has no choice of hazard form",
        ));
    }
    if let Some(from) = opts.start_time
        && !from.is_finite()
    {
        return Err(Error::options("start_time: must be finite"));
    }
    let centre = m.means(&opts.centring)?;
    build_baseline(
        m,
        centre,
        m.weighted_offset_mean(),
        BuildSpec {
            kind: if product_limit {
                CoxHazardType::Breslow
            } else {
                m.hazard_type(opts.hazard)
            },
            product_limit,
            all_times: opts.censor_times,
            start_time: opts.start_time,
        },
    )
}

/// Predicted survival curves for new covariate rows, as `survfit.coxph` with
/// `newdata`, at the event times of the stratum of each row.
///
/// `newdata.stratum` is required when the fit has strata, and the curve is
/// that of the row's stratum. For the curve of the average subject, pass the
/// row [`reference_means`] returns and the offset [`reference_offset`] returns.
/// `newdata.start` and `stop` are not read. The curve type, the start time and
/// the times of the curves are chosen in [`CoxSurvfitOptions`].
///
/// # Errors
///
/// An input error as for [`predict`], and when `start_time` is not finite or leaves no event, or `hazard` is
/// set for the Kalbfleisch-Prentice curve.
pub fn survfit(
    model: &FittedModel<'_>,
    newdata: &NewData<'_>,
    opts: &CoxSurvfitOptions,
) -> Result<SurvCurves> {
    let m = Model::new(model, opts.variance)?;
    m.check_new(newdata)?;
    let strata = m.new_strata(newdata)?;
    let baseline = curve_baseline(&m, opts)?;
    let product_limit = opts.curve_type == CurveType::KalbfleischPrentice;
    let p = m.p;
    let z_value = normal::quantile(opts.level.upper_probability());
    let mut z = vec![0.0; p];
    let mut g = vec![0.0; p];
    let mut curves = Vec::with_capacity(newdata.x.nrows());
    for (i, &s) in strata.iter().enumerate() {
        centred_row(newdata.x, i, &baseline.centre, &mut z);
        let eta = m.dot_beta(&z) + newdata.offset.map_or(0.0, |o| o[i]) - baseline.offset_centre;
        let theta = eta.exp();
        if !theta.is_finite() {
            return Err(Error::undefined(
                "risk score",
                "the risk score of a row is not finite",
            ));
        }
        let base = &baseline.strata[s];
        let n = base.time.len();
        let cumulative_hazard: Vec<f64> =
            base.cumulative_hazard.iter().map(|h| h * theta).collect();
        let survival: Vec<f64> = if product_limit {
            base.cumulative_log_km
                .iter()
                .map(|l| (theta * l).exp())
                .collect()
        } else {
            cumulative_hazard.iter().map(|h| (-h).exp()).collect()
        };
        let std_err = opts.se_fit.then(|| {
            (0..n)
                .map(|k| {
                    for a in 0..p {
                        g[a] = base.cumulative_hazard[k] * z[a] - base.cumulative_xbar[k * p + a];
                    }
                    ((base.cumulative_variance[k] + quad(&m.variance, p, &g)) * theta * theta)
                        .sqrt()
                })
                .collect::<Vec<f64>>()
        });
        let (lower, upper) = bands(opts.conf_type, &survival, std_err.as_deref(), z_value);
        curves.push(Curve {
            stratum: base.code,
            slot: s,
            cumulative_hazard,
            survival,
            se: std_err,
            lower,
            upper,
        });
    }
    Ok(SurvCurves {
        strata: baseline
            .strata
            .into_iter()
            .map(|s| CurveTimes {
                code: s.code,
                time: s.time,
                n_risk: s.n_risk,
                n_event: s.n_events,
                n_censor: s.n_censor,
            })
            .collect(),
        curves,
    })
}

/// The expected number of events of the fitted data in the form of
/// `predict.coxph(type = "expected")`: the status less the martingale residual.
///
/// [`predict`] gives `(H(stop) - H(start)) theta` for the fitted data, as it
/// does for new data, so that a row's expected number does not depend on
/// whether it is predicted as fitted or as new. For an event at a time shared
/// with other events under Efron ties the martingale form is the hazard before
/// the time plus the part `1 - j / d` of the hazard at it for the `j`-th of `d`
/// tied events, and the two forms differ there. They agree for every other row
/// and for Breslow ties. Choose this function when the numbers must be those
/// of `survival`, for instance to form `observed - expected` as
/// `residuals(type = "martingale")` does.
///
/// Rows of weight zero are not in the fit and have no martingale residual, so
/// they have the value [`predict`] gives. The case weights do not enter, as
/// they do not in `residuals.coxph`.
///
/// # Errors
///
/// An input error as for [`predict`] and [`residuals`](super::residuals::residuals).
pub fn predict_expected_martingale(model: &FittedModel<'_>) -> Result<Vec<f64>> {
    use super::residuals::{CoxResidualKind, ResidualOptions};
    let defined = predict(
        model,
        CoxPredictType::Expected,
        None,
        &CoxPredictOptions::default(),
    )?;
    let m = super::residuals::residuals_trusted(
        model.data,
        model.x,
        model.fit,
        &model.options,
        &ResidualOptions::new(CoxResidualKind::Martingale),
    )?;
    let data = model
        .data
        .clone()
        .with_timefix(*model.options.get_timefix())?;
    let code = match (
        model.options.get_cause().copied(),
        data.followup().n_codes(),
    ) {
        (None, 1) => 1,
        (Some(code), _) => code,
        (None, _) => {
            return Err(Error::missing(
                "cause: the status has several codes, so the event code is required",
            ));
        }
    };
    let is_event: Vec<bool> = data.cause(code)?.iter().collect();
    let column = m.columns[0]
        .as_ref()
        .ok_or_else(|| Error::fit("the fit has no estimate"))?;
    let mut out = defined.fit;
    for (value, &row) in column.iter().zip(&m.rows) {
        let i = row as usize;
        let weight = model.data.weight().map_or(1.0, |w| w[i]);
        if weight > 0.0 {
            out[i] = f64::from(u8::from(is_event[i])) - value;
        }
    }
    Ok(out)
}

#[cfg(test)]
#[expect(
    clippy::cast_possible_truncation,
    reason = "the inputs are a few hundred rows, far below the limits of the casts"
)]
mod checks;

#[cfg(test)]
mod tests {
    use super::{ConfType, limits, log_product_limit};

    #[test]
    fn a_curve_at_one_without_variance_has_no_arcsin_limits() {
        assert_eq!(limits(ConfType::Arcsin, 1.0, 0.0, 1.96), (None, None));
        for kind in [
            ConfType::Plain,
            ConfType::Log,
            ConfType::LogLog,
            ConfType::Logit,
        ] {
            let (lo, hi) = limits(kind, 0.5, 0.0, 1.96);
            assert_eq!((lo, hi), (Some(0.5), Some(0.5)), "{kind:?}");
        }
    }

    #[test]
    fn an_undefined_standard_error_has_no_limits() {
        for kind in [
            ConfType::Plain,
            ConfType::Log,
            ConfType::LogLog,
            ConfType::Logit,
            ConfType::Arcsin,
        ] {
            assert_eq!(limits(kind, 0.7, f64::NAN, 1.96), (None, None), "{kind:?}");
            assert_eq!(limits(kind, f64::NAN, 0.1, 1.96), (None, None), "{kind:?}");
        }
    }

    fn minus_infinity(x: f64) -> bool {
        x.is_infinite() && x < 0.0
    }

    #[test]
    fn single_event_is_closed_form() {
        let l = log_product_limit(&[2.0], &[0.5], 8.0);
        assert!((l - (1.0f64 - 0.125).ln() / 0.5).abs() < 1e-15);
        assert!(minus_infinity(log_product_limit(&[1.0], &[3.0], 3.0)));
    }

    #[test]
    fn tied_events_solve_the_equation() {
        let cases: [(&[f64], &[f64], f64); 4] = [
            (&[1.0, 1.0], &[1.0, 1.0], 10.0),
            (&[1.0, 2.5, 1.0], &[0.2, 3.0, 1.5], 12.0),
            (&[1.0, 1.0], &[1.0, 1.0], 2.000_001),
            (&[3.0, 1.0], &[4.0, 0.01], 1.0e6),
        ];
        for (w, r, s0) in cases {
            let l = log_product_limit(w, r, s0);
            assert!(l < 0.0 && l.is_finite());
            let f: f64 = w
                .iter()
                .zip(r)
                .map(|(w, r)| w * r / -(r * l).exp_m1())
                .sum();
            assert!((f - s0).abs() <= 1e-12 * s0, "{f} against {s0}");
        }
    }

    #[test]
    fn exhausted_risk_set_has_no_root() {
        assert!(minus_infinity(log_product_limit(
            &[1.0, 1.0],
            &[1.0, 2.0],
            3.0
        )));
        assert!(minus_infinity(log_product_limit(
            &[1.0, 1.0],
            &[1.0, 2.0],
            2.0
        )));
    }
}
