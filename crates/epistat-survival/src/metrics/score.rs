//! The inverse-probability-of-censoring weighted Brier score, the index of
//! prediction accuracy and the time-dependent area under the ROC curve, for
//! predicted risks of a survival or a competing-risks event, as
//! `riskRegression::Score` and `timeROC::timeROC`.
//!
//! The predictions are supplied, one column per evaluation time $t$: the
//! predicted absolute risk of the event by $t$ for every row, or for the AUC
//! any marker where a larger value means a higher risk. Nothing here fits a
//! model.
//!
//! # Weights
//!
//! Let $T_i$ be the time of row $i$ and $G$ the censoring distribution. A row
//! with the event of interest by $t$ has weight $1 / G(T_i-)$, a row with
//! another event by $t$ has weight $1 / G(T_i-)$, a row censored by $t$ has
//! weight 0, and a row still at risk after $t$ has weight $1 / G(t)$. The
//! default $G$ is the Kaplan-Meier estimate of the censoring times, in which a
//! death at a tied time leaves the risk set before the censoring does, as in
//! `prodlim` with `reverse = TRUE`, which `Score` calls. It is
//! [`ScoreCensoring::KaplanMeier`]. A Cox model for the censoring times, fitted here
//! by [`Cox::fit`](crate::cox::Cox::fit), is [`ScoreCensoring::Cox`], `cens.model =
//! "cox"`: $G_i(s) = \exp\bigl(-\exp(x_i^\top b) \Lambda_0(s)\bigr)$ with the Breslow baseline $\Lambda_0$.
//! Weights from any other model can be supplied with [`ScoreCensoring::Supplied`],
//! and then the standard errors are the conservative ones: they treat the
//! weights as known.
//!
//! # Brier score
//!
//! With $N$ the number of rows and $R_i(t)$ the predicted risk, the estimand is
//! the expected squared difference between the event indicator by $t$ and the
//! predicted risk, and the estimate is
//!
//! $$
//! B(t) = \frac{1}{N} \sum_{i=1}^{N} r_i, \qquad
//! r_i = \begin{cases}
//! (1 - R_i)^2 / G(T_i-) & \text{event of interest by } t \cr
//! R_i^2 / G(T_i-) & \text{competing event by } t \cr
//! 0 & \text{censored by } t \cr
//! R_i^2 / G(t) & T_i > t
//! \end{cases}
//! $$
//!
//! The null model predicts to everybody the marginal risk of the cause: one
//! minus the Kaplan-Meier estimate, or the Aalen-Johansen cumulative incidence
//! when there is a competing event ([`null_brier`]). The index of prediction
//! accuracy is $\mathrm{IPA}(t) = 1 - B(t) / B_0(t)$ ([`ipa`]), Kattan and Gerds'
//! R-squared.
//!
//! # Area under the curve
//!
//! The cases at $t$ are the rows with the event of interest at or before $t$,
//! with weights $a_i = 1 / (N G(T_i-))$, and the controls the rows still at
//! risk after $t$, with $b_j = 1 / (N G(t))$. For competing risks,
//! [`ControlSet`] chooses whether rows with a competing event by $t$ are also
//! controls, with $b_j = 1 / (N G(T_j-))$. The estimand is the probability
//! that a case has a higher marker than a control, and the estimate is
//!
//! $$
//! \mathrm{AUC}(t) = \frac{\sum_i \sum_j a_i b_j h(R_i, R_j)}{\sum_i a_i \sum_j b_j}, \qquad
//! h(R_i, R_j) = \begin{cases}
//! 1 & R_i > R_j \cr
//! 1/2 & R_i = R_j \cr
//! 0 & \text{otherwise,}
//! \end{cases}
//! $$
//!
//! with $i$ over the cases and $j$ over the controls, which is the area under the empirical ROC curve by the trapezoid rule.
//! [`ControlSet::EventFreeAndCompeting`] is the area `Score` reports and
//! $\mathrm{AUC}_ 2$ of `timeROC`, which `timeROC`'s paper writes with controls that
//! have not had the event of interest by $t$. [`ControlSet::EventFree`] is
//! $\mathrm{AUC}_ 1$ of `timeROC`: the controls are the rows that are still event-free.
//! For data without a competing event the two are the same. `timeROC` leaves
//! rows with $T_i = t$ out of the cases and the controls, where `Score` counts
//! the event as a case. [`HorizonRule`] chooses.
//!
//! # Standard errors
//!
//! The standard error of each metric is $\mathrm{sd}(\mathrm{IF}) / \sqrt{N}$, $\mathrm{sd}$ taking the
//! divisor $N - 1$, for an influence function $\mathrm{IF}$ with $\sum_i \mathrm{IF}_ i / N$ the
//! estimate's first-order error. It is the form `Score` reports as `se`. The
//! influence function has two parts. The first holds the weights fixed. For
//! the Brier score it is $r_i - \bar r$. For the area it is the
//! first-order term of a ratio of two weighted sums and a weighted U-statistic,
//!
//! $$
//! \mathrm{IF}_ k = \frac{N (a_k L_k + b_k U_k) - 2 \thinspace \mathrm{Num}}{D_c D_n} -
//! \mathrm{AUC} \left( \frac{N a_k - D_c}{D_c} + \frac{N b_k - D_n}{D_n} \right),
//! $$
//!
//! with $L_k = \sum_j b_j h(R_k, R_j)$, $U_k = \sum_i a_i h(R_i, R_k)$, $\mathrm{Num}$
//! the numerator and $D_c$, $D_n$ the two sums of weights. The second part is
//! the effect of having estimated $G$. If a metric is a function of weights
//! $1 / G(s_i)$ with derivative $g_i$ with respect to the relative size of
//! each weight, the Kaplan-Meier estimate of $G$ adds
//!
//! $$
//! \begin{aligned}
//! \mathrm{IF}_ k &\mathrel{+}= d_k \frac{A(T_k)}{Y(T_k)} - \sum_{u \le T_k} \frac{\mathrm{d}C(u) \thinspace A(u)}{Y(u)^2}, \cr
//! A(u) &= \sum_i g_i \mathbf{1}(u \le s_i),
//! \end{aligned}
//! $$
//!
//! where $d_k$ is 1 for a censored row, $\mathrm{d}C(u)$ the number censored at $u$,
//! $Y(u)$ the number of rows with a time at or after $u$, and $s_i$ is $T_i-$
//! for rows with an event by $t$ (so the sum runs over $u < T_i$) and $t$ for the
//! others. This is the influence function of the Kaplan-Meier estimate
//! substituted into the weights. $Y$ counts a death at a tied time as at risk of
//! censoring, which is how `Score` forms the function, while the weights
//! themselves have the death leave first. At a tie the function is therefore
//! that of the plain Kaplan-Meier estimate of the censoring times, applied to
//! weights from the other convention. This is reproduced so that the standard
//! errors equal `Score`'s; the difference from the consistent function is of the
//! order of the share of tied times. [`ScoreOptions::conservative`] leaves the
//! term out. As `Score` does, the area's censoring term is left out at $t$ at or
//! beyond the last time.
//!
//! With a Cox model for the censoring times $G_i(s) = \exp(-q_i \Lambda_0(s))$, with
//! $q_i = \exp(x_i^\top b)$ and $\Lambda_0$ the Breslow estimate whose jumps are $d_l /
//! S_0(u_l)$ at the distinct censoring times $u_l$, $S_0(u)$ the sum of $q_j$ over
//! the rows with a time at or after $u$ (a death at a censoring time stays in the
//! risk set), the term is $\mathrm{IF}_ k \mathrel{+}= \sum_i g_i f_{ik}(s_i)$, with $f_{ik}(s)$ the
//! influence of row $k$ on the cumulative hazard $q_i \Lambda_0(s)$ of row $i$:
//!
//! $$
//! \begin{aligned}
//! f_{ik}(s) &= q_i \bigl( c_k(s) + (\Lambda_0(s) x_i - H(s))^\top f_k \bigr), \cr
//! c_k(s) &= d_k \mathbf{1}(T_k \le s) / S_0(T_k) - q_k C(\min(T_k, s)), \cr
//! C(v) &= \sum_{l : u_l \le v} d_l / S_0(u_l)^2, \cr
//! H(s) &= \sum_{l : u_l \le s} d_l E(u_l) / S_0(u_l),
//! \end{aligned}
//! $$
//!
//! where $d_k$ is 1 for a row that was censored, $E$ the $q$-weighted mean of
//! $x$ in the risk set and $f_k = V u_k$ the influence of row $k$ on the
//! coefficients, with the model covariance $V$ and the Breslow score residual
//! $u_k$. The sum over $i$ is formed with cumulative sums over the censoring
//! times, $O(n + m p)$ for each time. `Score` takes the same function from
//! `iidCox`. With tied censoring times `iidCox` counts a tied time once, and the
//! function here is the exact derivative of the score with respect to the case
//! weights, which the tests check by numerical differences; without ties the
//! two are equal to rounding error.
//!
//! The standard error of the IPA uses the influence functions of the model and
//! the null model, $\mathrm{IF}_ {\mathrm{IPA}} = -\mathrm{IF}_ B / B_0 + B \thinspace \mathrm{IF}_ {B_0} / B_0^2$, as `Score` does,
//! and takes the null model's predictions as fixed.
//!
//! # Differences from `riskRegression` and `timeROC`
//!
//! - Weights other than 0 and 1 are an error, a row of weight 0 is dropped, and
//!   a start column is an error. `Score` has no case weights.
//! - Times that are not strictly increasing, or lie after the last observed
//!   time, are an error. `Score` sorts them and drops those after the end of
//!   follow-up.
//! - An undefined area, because no case or no control exists, is `None`, as is
//!   a standard error that needs more than one row.
//! - Predicted risks outside $[0, 1]$ are an error for the Brier score, where
//!   `Score` warns.
//! - The tie rule of `aeqSurv` is not applied by default, since neither
//!   function applies it.
//! - The Cox model for the censoring times is fitted by [`Cox::fit`](crate::cox::Cox::fit)
//!   with the options given, `Efron` ties by default as `coxph`; `Score` fits it
//!   with `rms::cph`, which stops at a relative change of $10^{-6}$ of the log
//!   partial likelihood, so `eps = 1e-6` reproduces its coefficients. The
//!   baseline is Breslow's and the survival is $\exp(-\Lambda)$, as `Score` has it, and
//!   the influence of the coefficients is $V u$ with the model covariance and
//!   the Breslow score residual. A model with strata, an offset or the exact
//!   ties method is not supported.
//!
//! # Errors of the computed numbers
//!
//! Every metric is a sum of $n$ terms bounded by the largest weight
//! $w_{\max} = 1 / \min G$, normalised by $N$ or by the sums of weights. A sum of
//! $n$ non-negative terms has a relative error of at most $n\varepsilon$, so $B$ has
//! an absolute error of at most $n \varepsilon \thinspace w_{\max} \max r$, doubled for a second
//! implementation. The area is a ratio of such sums, bounded by $3 n\varepsilon$
//! relative to each, and an influence function is a sum of the same kind, so
//! a standard error has a relative error of the order $n \varepsilon \thinspace w_{\max}$. The
//! tolerances of the tests are derived from this.
//!
//! # References
//!
//! 1. Gerds TA, Cai T, Schumacher M. The performance of risk prediction models.
//!    Biom J 2008;50(4):457-79. doi:10.1002/bimj.200810443
//! 2. Blanche P, Dartigues JF, Jacqmin-Gadda H. Estimating and comparing
//!    time-dependent areas under receiver operating characteristic curves for
//!    censored event times with competing risks. Stat Med 2013;32(30):5381-97.
//!    doi:10.1002/sim.5958
//! 3. Blanche P, Kattan MW, Gerds TA. The c-index is not proper for the
//!    evaluation of t-year predicted risks. Biostatistics 2019;20(2):347-57.
//!    doi:10.1093/biostatistics/kxy006
//! 4. Kattan MW, Gerds TA. The index of prediction accuracy: an intuitive
//!    measure useful for evaluating risk prediction models. Diagn Progn Res
//!    2018;2:7. doi:10.1186/s41512-018-0029-2
//! 5. Ozenne B, Sorensen AL, Scheike T, Torp-Pedersen C, Gerds TA.
//!    riskRegression: predicting the risk of an event using Cox regression
//!    models. R J 2017;9(2):440-60. doi:10.32614/RJ-2017-062
//! 6. Gerds TA, Kattan MW. Medical Risk Prediction Models: With Ties to
//!    Machine Learning. Chapman and Hall/CRC, 2021.

#![expect(
    clippy::float_cmp,
    reason = "times and markers tie when they are equal, which is the definition of a tie"
)]

use core::fmt;

use crate::bind::{self, Kept, Roles};
use crate::concordance::RowInfluence;
use crate::cox::Cox;
use crate::surv::Surv;
use epistat_core::{
    Diagnostics, Fitted, Glance, Horizon, InputError, Missing, StandardErrors, Table,
};
use epistat_inference::{ClusterRule, Influence, InfluenceScale, Keys};
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_linalg::{Mat, MatRef};
use rayon::prelude::*;

use super::censoring::CensoringKm;
use super::coxcens::CoxCens;
pub use super::coxcens::CoxCensoring;
use super::marginal::marginal_risk;
use super::prepare::{Kind, Sorted, check_matrix, check_times, sort_rows};
use crate::error::{Error, Result};
use crate::order::sort_by_key;
use crate::surv::SurvData;
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;

/// Whether the estimation of the censoring distribution enters the standard
/// errors, `conservative` of `Score`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum CensoringUncertainty {
    /// It does, `conservative = FALSE`.
    #[default]
    Included,
    /// It does not: the weights are taken as known, `conservative = TRUE`.
    Ignored,
}

/// The model of the censoring distribution of [`Score`], `cens.model`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum CensModel {
    /// The Kaplan-Meier estimate of the censoring times, `"km"`.
    #[default]
    KaplanMeier,
    /// A Cox model of the censoring times on
    /// [`censoring_terms`](Score::censoring_terms), `"cox"`.
    Cox,
}

epistat_core::spec! {
    /// The inverse probability of censoring weighted Brier score, the index
    /// of prediction accuracy and the time-dependent area under the ROC
    /// curve of predicted risks, R's `riskRegression::Score(list(risk),
    /// formula, data, times, cens.model, conservative, se.fit)`: the
    /// outcome and one column of predictions per horizon by name.
    ///
    /// [`fit`](Self::fit) gives a [`ScoreFit`]: the score of the
    /// predictions and of the null model, the index of prediction accuracy
    /// and the area. See the [module documentation](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::Surv;
    /// use epistat_survival::metrics::score::Score;
    ///
    /// let data = Table::builder()
    ///     .col("time", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    ///     .col("status", [1, 0, 1, 1, 0, 0])
    ///     .col("risk", [0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    ///     .build()?;
    /// let score = Score::new(Surv::right("time", "status"), [3.5], ["risk"]).fit(&data)?;
    /// assert_eq!(score.brier().brier().len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Score {
        required {
            /// The outcome: the exit time and the status.
            surv / get_surv: Surv, r "formula";
            /// The evaluation times, increasing.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
            /// The columns of predictions, one per horizon, in order.
            predictions / get_predictions: Vec<String> as list, r "object";
        }
        optional {
            /// What the predictions are: the risk of the event or the
            /// probability of being free of it.
            scale / get_scale: Predicted = Predicted::AbsoluteRisk, r _;
            /// The model of the censoring distribution.
            cens_model / get_cens_model: CensModel = CensModel::KaplanMeier, r "cens.model";
            /// Whether to compute the standard errors.
            se / get_se: StandardErrors = StandardErrors::Compute, r "se.fit";
            /// Whether the estimation of the censoring distribution enters
            /// the standard errors.
            conservative / get_conservative: CensoringUncertainty = CensoringUncertainty::Included, r "conservative";
            /// Which rows are the controls of the area under competing
            /// risks.
            comparison / get_comparison: ControlSet = ControlSet::EventFreeAndCompeting, r _;
            /// How a row at exactly an evaluation time is counted in the
            /// area.
            rule / get_rule: HorizonRule = HorizonRule::Inclusive, r _;
            /// The rule that makes times equal when they differ by rounding
            /// error; exact by default, as `Score`.
            timefix / get_timefix: TimeFix = TimeFix::Exact, r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The event of interest when the status has several codes.
            cause / get_cause: u32, r "cause";
            /// The covariates of the Cox model of the censoring times.
            censoring_terms / get_censoring_terms: Terms as into, r "formula";
        }
    }
}

impl Score {
    fn options(&self, influence: RowInfluence) -> ScoreOptions {
        ScoreOptions {
            timefix: *self.get_timefix(),
            cause: self.get_cause().copied(),
            se: *self.get_se(),
            conservative: *self.get_conservative(),
            influence,
            controls: *self.get_comparison(),
            horizon: *self.get_rule(),
        }
    }

    /// The scores of the predictions in `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, a number of prediction columns other than of horizons, a Cox
    /// censoring model without terms, a horizon in a unit the outcome does
    /// not state, and the errors of
    /// [`engine::metrics::score::brier`](crate::engine::metrics::score::brier)
    /// and [`auc`].
    pub fn fit(&self, data: &Table<'_>) -> Result<ScoreFit> {
        if self.get_predictions().len() != self.get_horizons().len() {
            return Err(InputError::Length {
                what: "predictions",
                expected: self.get_horizons().len(),
                found: self.get_predictions().len(),
            }
            .into());
        }
        let roles = Roles {
            surv: Some(self.get_surv()),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.extend(self.get_predictions().iter().map(String::as_str));
        if *self.get_cens_model() == CensModel::Cox {
            let terms = self.get_censoring_terms().ok_or(InputError::RoleNotSet {
                role: "censoring_terms",
            })?;
            columns.extend(terms.columns());
        }
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let predicted = bind::matrix(table, "predictions", self.get_predictions())?;
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let design = match self.get_cens_model() {
            CensModel::Cox => self
                .get_censoring_terms()
                .map(|terms| Design::build(terms, table, Intercept::Absorbed))
                .transpose()?,
            CensModel::KaplanMeier => None,
        };
        let censoring = match &design {
            Some(design) => ScoreCensoring::Cox(CoxCensoring {
                x: design.x(),
                options: Cox::new(Surv::engine()),
            }),
            None => ScoreCensoring::KaplanMeier,
        };
        let mut fit = self.fit_data(&bound.data()?, predicted.as_ref(), &times, &censoring)?;
        kept.record(&mut fit.diagnostics);
        Ok(fit)
    }

    /// The scores on bound data, the engine of [`fit`](Self::fit):
    /// `predicted` has one row per row of `data` and one column per time of
    /// `times`, in the unit of the data, and `censoring` is the model of
    /// the censoring distribution. The specification's columns, horizons
    /// and censoring model are not read.
    ///
    /// # Errors
    ///
    /// As [`engine::metrics::score::brier`](crate::engine::metrics::score::brier)
    /// and [`auc`].
    pub fn fit_data(
        &self,
        data: &SurvData<'_>,
        predicted: MatRef<'_, f64>,
        times: &[f64],
        censoring: &ScoreCensoring<'_>,
    ) -> Result<ScoreFit> {
        let influence = if self.get_se().computed() {
            RowInfluence::Keep
        } else {
            RowInfluence::None
        };
        let opts = self.options(influence);
        let predictions = match self.get_scale() {
            Predicted::AbsoluteRisk => Predictions::risk(predicted),
            Predicted::EventFreeProbability => Predictions::event_free(predicted),
        };
        let model = brier(data, predictions, times, censoring, &opts)?;
        let null = null_brier(data, times, censoring, &opts)?;
        let ipa = ipa(&model, &null)?;
        let marker = match self.get_scale() {
            Predicted::AbsoluteRisk => None,
            Predicted::EventFreeProbability => Some(Mat::from_fn(
                predicted.nrows(),
                predicted.ncols(),
                |i, j| 1.0 - predicted[(i, j)],
            )),
        };
        let auc = auc(
            data,
            marker.as_ref().map_or(predicted, Mat::as_ref),
            times,
            censoring,
            &self.options(RowInfluence::None),
        )?;
        Ok(ScoreFit {
            model,
            null,
            ipa,
            auc,
            diagnostics: Diagnostics::default(),
        })
    }
}

/// The scores of predictions, as `riskRegression::Score` reports them.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoreFit {
    model: ScoreBrier,
    null: ScoreBrier,
    ipa: Ipa,
    auc: Auc,
    diagnostics: Diagnostics,
}

impl ScoreFit {
    /// The Brier score of the predictions.
    #[must_use]
    pub const fn brier(&self) -> &ScoreBrier {
        &self.model
    }

    /// The Brier score of the null model, the marginal risk.
    #[must_use]
    pub const fn null_brier(&self) -> &ScoreBrier {
        &self.null
    }

    /// The index of prediction accuracy.
    #[must_use]
    pub const fn ipa(&self) -> &Ipa {
        &self.ipa
    }

    /// The area under the ROC curve.
    #[must_use]
    pub const fn auc(&self) -> &Auc {
        &self.auc
    }
}

impl Fitted for ScoreFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.model.n_rows, self.model.n_used)
    }

    /// One row per time: `time`, `brier`, `brier_se`, `null_brier`, `ipa`,
    /// `ipa_se`, `auc` and `auc_se`, null where undefined.
    fn to_table(&self) -> Table<'static> {
        let col = |v: &[Option<f64>]| epistat_core::Col::from_options(v);
        Table::builder()
            .col("time", self.model.times.clone())
            .col("brier", self.model.brier.clone())
            .col("brier_se", col(&self.model.se))
            .col("null_brier", self.null.brier.clone())
            .col("ipa", col(&self.ipa.ipa))
            .col("ipa_se", col(&self.ipa.se))
            .col("auc", col(&self.auc.auc))
            .col("auc_se", col(&self.auc.se))
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for ScoreFit {
    /// The Brier score, the index of prediction accuracy and the area at
    /// each time.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let na = |v: Option<f64>| v.map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}"));
        write!(
            f,
            "Scores, n = {} ({} used)",
            self.model.n_rows, self.model.n_used
        )?;
        for k in 0..self.model.times.len() {
            write!(
                f,
                "\ntime {}: Brier {:.4} (null {:.4}), IPA {}, AUC {}",
                self.model.times[k],
                self.model.brier[k],
                self.null.brier[k],
                na(self.ipa.ipa[k]),
                na(self.auc.auc[k])
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl<'a> Predictions<'a> {
    /// The probabilities of the event by each time, one row per row of the
    /// data and one column per time: `predictRisk` of `Score`.
    #[must_use]
    pub fn risk(values: MatRef<'a, f64>) -> Self {
        Self {
            values,
            scale: Predicted::AbsoluteRisk,
        }
    }

    /// The probabilities of being free of the event by each time, as a
    /// survival curve gives them. Only for data with one event code.
    #[must_use]
    pub fn event_free(values: MatRef<'a, f64>) -> Self {
        Self {
            values,
            scale: Predicted::EventFreeProbability,
        }
    }

    /// The matrix.
    #[must_use]
    pub fn values(&self) -> MatRef<'a, f64> {
        self.values
    }

    /// The scale.
    #[must_use]
    pub fn scale(&self) -> Predicted {
        self.scale
    }
}

/// The scale predictions are on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Predicted {
    /// The probability of the event by the time.
    AbsoluteRisk,
    /// The probability of being free of the event by the time. Only for data
    /// with one event code.
    EventFreeProbability,
}

/// Which rows are controls when there is a competing event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ControlSet {
    /// Rows still at risk after the time, and rows with a competing event by
    /// the time: `AUC_2` of `timeROC` and the area of `Score`.
    #[default]
    EventFreeAndCompeting,
    /// Rows still at risk after the time only: `AUC_1` of `timeROC`.
    EventFree,
}

/// How a row whose time is exactly the evaluation time is counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum HorizonRule {
    /// An event at the time is a case, `Score`.
    #[default]
    Inclusive,
    /// A row at exactly the time is neither a case nor a control, `timeROC`.
    Exclusive,
}

impl Default for ScoreOptions {
    fn default() -> Self {
        Self {
            timefix: TimeFix::Exact,
            cause: None,
            se: StandardErrors::Compute,
            conservative: CensoringUncertainty::Included,
            influence: RowInfluence::None,
            controls: ControlSet::EventFreeAndCompeting,
            horizon: HorizonRule::Inclusive,
        }
    }
}

/// The Brier score at each time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ScoreBrier {
    pub(crate) times: Vec<f64>,
    pub(crate) brier: Vec<f64>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) influence: Option<Influence>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl ScoreBrier {
    /// The times, as given.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The Brier score.
    #[must_use]
    pub fn brier(&self) -> &[f64] {
        &self.brier
    }

    /// Its standard error, `None` unless asked for and defined (at least two
    /// rows).
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The influence function at each time, one column per time, keyed by
    /// the rows of positive weight in the order of the data, on the scale
    /// $\sum_i \mathrm{IF}_ i / N$ of `Score`. Its rule has the $N - 1$ divisor of `se`, which
    /// the variance of a column reproduces. `None` unless asked for.
    #[must_use]
    pub const fn influence(&self) -> Option<&Influence> {
        self.influence.as_ref()
    }

    /// The number of rows given.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows of positive weight.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

/// The index of prediction accuracy at each time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[expect(
    clippy::struct_field_names,
    reason = "the field is the quantity the struct is named for, as its accessor is"
)]
pub struct Ipa {
    pub(crate) times: Vec<f64>,
    pub(crate) ipa: Vec<Option<f64>>,
    pub(crate) se: Vec<Option<f64>>,
}

impl Ipa {
    /// The times, as given.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// $1 - B / B_0$, `None` where the null model has score 0.
    #[must_use]
    pub fn ipa(&self) -> &[Option<f64>] {
        &self.ipa
    }

    /// Its standard error, `None` unless both scores kept their influence
    /// functions and it is defined.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }
}

/// The area under the ROC curve at each time.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[expect(
    clippy::struct_field_names,
    reason = "the field is the quantity the struct is named for, as its accessor is"
)]
pub struct Auc {
    pub(crate) times: Vec<f64>,
    pub(crate) auc: Vec<Option<f64>>,
    pub(crate) se: Vec<Option<f64>>,
    pub(crate) n_cases: Vec<usize>,
    pub(crate) n_survivors: Vec<usize>,
    pub(crate) n_competing: Vec<usize>,
    pub(crate) influence: Option<Influence>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl Auc {
    /// The times, as given.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The area, `None` where there is no case or no control.
    #[must_use]
    pub fn auc(&self) -> &[Option<f64>] {
        &self.auc
    }

    /// Its standard error, `None` unless asked for and defined.
    #[must_use]
    pub fn se(&self) -> &[Option<f64>] {
        &self.se
    }

    /// The number of cases at each time.
    #[must_use]
    pub fn n_cases(&self) -> &[usize] {
        &self.n_cases
    }

    /// The number of rows still at risk after each time.
    #[must_use]
    pub fn n_survivors(&self) -> &[usize] {
        &self.n_survivors
    }

    /// The number of rows with a competing event by each time.
    #[must_use]
    pub fn n_competing(&self) -> &[usize] {
        &self.n_competing
    }

    /// The influence function, as for [`ScoreBrier::influence`], with zeros at a
    /// time without a case or a control.
    #[must_use]
    pub const fn influence(&self) -> Option<&Influence> {
        self.influence.as_ref()
    }

    /// The number of rows given.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows of positive weight.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

/// The sorted rows and the censoring weights shared by every time.
struct Core<'a> {
    sorted: Sorted,
    km: CensoringKm,
    /// $G(T_i-)$ at each sorted position.
    g_own: Vec<f64>,
    supplied: Option<SuppliedCensoring<'a>>,
    cox: Option<CoxCens>,
    /// The baseline hazard of the censoring Cox model at each evaluation time.
    lam_times: Vec<f64>,
    n: usize,
    /// The row of the data of each used row, ascending: the units of the
    /// influence functions.
    units: Vec<u32>,
    /// The index in `units` of the row at each sorted position.
    rank: Vec<usize>,
}

impl<'a> Core<'a> {
    fn new(
        data: &SurvData<'_>,
        censoring: &ScoreCensoring<'a>,
        opts: &ScoreOptions,
        times: &[f64],
    ) -> Result<Self> {
        let n_times = times.len();
        let sorted = sort_rows(data, opts.timefix, opts.cause)?;
        let n = sorted.n();
        let w = vec![1.0; n];
        let km = CensoringKm::new(&sorted.time, &sorted.is_censored(), &w, true);
        let mut cox = None;
        let mut lam_times = Vec::new();
        let (supplied, g_own) = match censoring {
            ScoreCensoring::Cox(spec) => {
                let model = CoxCens::new(&sorted, spec)?;
                let g_own = (0..n)
                    .map(|pos| model.survival(pos, model.lambda_before(sorted.time[pos])))
                    .collect();
                lam_times = times.iter().map(|&t| model.lambda_through(t)).collect();
                cox = Some(model);
                (None, g_own)
            }
            ScoreCensoring::KaplanMeier => (
                None,
                sorted
                    .time
                    .iter()
                    .map(|&t| km.before(t))
                    .collect::<Vec<_>>(),
            ),
            ScoreCensoring::Supplied(s) => {
                if s.before_own_time.len() != sorted.n_rows {
                    return Err(Error::from(InputError::Length {
                        what: "before_own_time",
                        expected: sorted.n_rows,
                        found: s.before_own_time.len(),
                    }));
                }
                check_matrix("at_times", s.at_times, sorted.n_rows, n_times)?;
                let g_own: Vec<f64> = sorted
                    .row
                    .iter()
                    .map(|&r| s.before_own_time[r as usize])
                    .collect();
                let at = s.at_times;
                let at_values = sorted
                    .row
                    .iter()
                    .flat_map(|&r| (0..n_times).map(move |j| at[(r as usize, j)]));
                for g in g_own.iter().copied().chain(at_values) {
                    if !(g > 0.0 && g <= 1.0) {
                        return Err(Error::value(format!(
                            "censoring probabilities must be in (0, 1], got {g}"
                        )));
                    }
                }
                (Some(*s), g_own)
            }
        };
        let mut by_row: Vec<usize> = (0..n).collect();
        by_row.sort_unstable_by_key(|&p| sorted.row[p]);
        let mut rank = vec![0; n];
        for (k, &p) in by_row.iter().enumerate() {
            rank[p] = k;
        }
        let units = by_row.iter().map(|&p| sorted.row[p]).collect();
        Ok(Self {
            sorted,
            km,
            g_own,
            supplied,
            cox,
            lam_times,
            n,
            units,
            rank,
        })
    }

    /// $G(t)$ for the row at sorted position `pos`, evaluation time $t$ in
    /// column `j`.
    fn g_at(&self, pos: usize, j: usize, t: f64) -> f64 {
        if let Some(cox) = &self.cox {
            return cox.survival(pos, self.lam_times[j]);
        }
        match &self.supplied {
            None => self.km.at(t),
            Some(s) => s.at_times[(self.sorted.row[pos] as usize, j)],
        }
    }

    /// Whether the estimation of $G$ enters the standard error at time $t$.
    fn uses_censoring_term(&self, opts: &ScoreOptions, t: f64) -> bool {
        self.supplied.is_none()
            && opts.conservative == CensoringUncertainty::Included
            && opts.se.computed()
            && t < self.sorted.max_time
    }

    /// The influence of the Kaplan-Meier estimate of $G$ on a metric, for the
    /// derivative `g` with respect to each row's relative weight. See the
    /// module documentation.
    fn censoring_term(&self, t: f64, g: &[f64]) -> Vec<f64> {
        if let Some(cox) = &self.cox {
            return cox.term(&self.sorted, t, g);
        }
        let sorted = &self.sorted;
        let km = &self.km;
        let n = sorted.n();
        let through = sorted.count_through(t);
        // Sums over the rows at or before t from each position to the end of
        // that range, and the sum over the rows after t.
        let mut suffix = vec![0.0; through + 1];
        for i in (0..through).rev() {
            suffix[i] = suffix[i + 1] + g[i];
        }
        let tail: f64 = g[through..n].iter().sum();
        let m = km.curve.time.len();
        let mut a = Vec::with_capacity(m);
        let mut cumulative = vec![0.0; m + 1];
        for (index, &u) in km.curve.time.iter().enumerate() {
            let first_after = sorted.time.partition_point(|&x| x <= u);
            let before_t = if first_after < through {
                suffix[first_after]
            } else {
                0.0
            };
            let a_u = before_t + if u <= t { tail } else { 0.0 };
            a.push(a_u);
            let y = km.at_risk_plain[index];
            cumulative[index + 1] = cumulative[index] + km.n_censored[index] / (y * y) * a_u;
        }
        (0..n)
            .map(|k| {
                if sorted.kind[k] == Kind::Censored {
                    let index = km.curve.time.partition_point(|&u| u < sorted.time[k]);
                    a[index] / km.at_risk_plain[index] - cumulative[index + 1]
                } else {
                    let index = km.curve.time.partition_point(|&u| u <= sorted.time[k]);
                    -cumulative[index]
                }
            })
            .collect()
    }

    /// Values in sorted order put in the order of the data, of `units`.
    fn in_data_order(&self, values: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; values.len()];
        for (&k, &v) in self.rank.iter().zip(values) {
            out[k] = v;
        }
        out
    }

    /// The influence function of the used rows, one column per time, from
    /// columns in the order of the data, zeros for a column that is `None`.
    fn influence(&self, columns: &[Option<Vec<f64>>]) -> Result<Influence> {
        let n = self.n;
        let mut values = Vec::with_capacity(n * columns.len());
        for column in columns {
            match column {
                Some(column) => values.extend_from_slice(column),
                None => values.extend(std::iter::repeat_n(0.0, n)),
            }
        }
        Ok(Influence::from_values(
            values,
            Keys::Rows(self.units.clone()),
            columns.len(),
            InfluenceScale::PerUnit,
            ClusterRule::SmallSample,
        )?)
    }
}

/// The standard error $\mathrm{sd}(\mathrm{IF}) / \sqrt{N}$, $\mathrm{sd}$ with divisor $N - 1$, of the
/// influence function `influence` of the rows `units`: the square root of the
/// variance of [`Influence`] under [`ClusterRule::SmallSample`]. `None` for
/// fewer than two rows.
///
/// Each time is its own one-column influence function: the covariance of all
/// times at once would cost the square of the number of times.
pub(super) fn se_of(influence: &[f64], units: &[u32]) -> Result<Option<f64>> {
    if influence.len() < 2 {
        return Ok(None);
    }
    let one = Influence::from_values(
        influence.to_vec(),
        Keys::Rows(units.to_vec()),
        1,
        InfluenceScale::PerUnit,
        ClusterRule::SmallSample,
    )?;
    Ok(one.variance(None)?.get(0, 0).map(|v| v.max(0.0).sqrt()))
}

/// What one time of the Brier score returns.
struct BrierColumn {
    brier: f64,
    se: Option<f64>,
    influence: Option<Vec<f64>>,
}

/// The score at time $t$, column `j`, for the risk at each sorted position.
fn brier_column(
    core: &Core<'_>,
    opts: &ScoreOptions,
    j: usize,
    t: f64,
    risk: &dyn Fn(usize) -> f64,
) -> Result<BrierColumn> {
    let sorted = &core.sorted;
    let n = core.n;
    let mut residual = vec![0.0; n];
    for (pos, slot) in residual.iter_mut().enumerate() {
        let r = risk(pos);
        *slot = if sorted.time[pos] <= t {
            match sorted.kind[pos] {
                Kind::Cause => (1.0 - r) * (1.0 - r) / core.g_own[pos],
                Kind::Competing => r * r / core.g_own[pos],
                Kind::Censored => 0.0,
            }
        } else {
            r * r / core.g_at(pos, j, t)
        };
    }
    let nf = n as f64;
    let mean = epistat_stats::sum::compensated(residual.iter().copied()) / nf;
    let brier = mean;
    if !opts.se.computed() {
        return Ok(BrierColumn {
            brier,
            se: None,
            influence: None,
        });
    }
    let mut influence: Vec<f64> = residual.iter().map(|&r| r - mean).collect();
    if core.uses_censoring_term(opts, t) {
        let term = core.censoring_term(t, &residual);
        for (i, c) in influence.iter_mut().zip(&term) {
            *i += c;
        }
    }
    let influence = core.in_data_order(&influence);
    Ok(BrierColumn {
        brier,
        se: se_of(&influence, &core.units)?,
        influence: Some(influence),
    })
}

fn collect_score(
    core: &Core<'_>,
    opts: &ScoreOptions,
    times: &[f64],
    columns: &[BrierColumn],
) -> Result<ScoreBrier> {
    let influence = (opts.influence == RowInfluence::Keep && opts.se.computed())
        .then(|| {
            let cols: Vec<Option<Vec<f64>>> = columns.iter().map(|c| c.influence.clone()).collect();
            core.influence(&cols)
        })
        .transpose()?;
    Ok(ScoreBrier {
        times: times.to_vec(),
        brier: columns.iter().map(|c| c.brier).collect(),
        se: columns.iter().map(|c| c.se).collect(),
        influence,
        n_rows: core.sorted.n_rows,
        n_used: core.n,
    })
}

/// What one time of the area returns.
struct AucColumn {
    auc: Option<f64>,
    se: Option<f64>,
    influence: Option<Vec<f64>>,
    n_cases: usize,
    n_survivors: usize,
    n_competing: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Neither,
    Case,
    Control,
}

fn auc_column(
    core: &Core<'_>,
    opts: &ScoreOptions,
    j: usize,
    t: f64,
    marker: &dyn Fn(usize) -> f64,
) -> Result<AucColumn> {
    let sorted = &core.sorted;
    let n = core.n;
    let nf = n as f64;
    let inclusive = opts.horizon == HorizonRule::Inclusive;
    let mut role = vec![Role::Neither; n];
    let mut a = vec![0.0; n];
    let mut b = vec![0.0; n];
    let (mut n_cases, mut n_survivors, mut n_competing) = (0, 0, 0);
    for pos in 0..n {
        let time = sorted.time[pos];
        let before = if inclusive { time <= t } else { time < t };
        if time > t {
            n_survivors += 1;
            role[pos] = Role::Control;
            b[pos] = 1.0 / (nf * core.g_at(pos, j, t));
        } else if before {
            match sorted.kind[pos] {
                Kind::Cause => {
                    n_cases += 1;
                    role[pos] = Role::Case;
                    a[pos] = 1.0 / (nf * core.g_own[pos]);
                }
                Kind::Competing => {
                    n_competing += 1;
                    if opts.controls == ControlSet::EventFreeAndCompeting {
                        role[pos] = Role::Control;
                        b[pos] = 1.0 / (nf * core.g_own[pos]);
                    }
                }
                Kind::Censored => {}
            }
        }
    }
    let dc: f64 = a.iter().sum();
    let dn: f64 = b.iter().sum();
    let counts = |auc, std_err, influence| AucColumn {
        auc,
        se: std_err,
        influence,
        n_cases,
        n_survivors,
        n_competing,
    };
    if dc == 0.0 || dn == 0.0 {
        return Ok(counts(None, None, None));
    }

    let mut order: Vec<usize> = (0..n).collect();
    sort_by_key(&mut order, marker);
    // Weight of the controls below, or equal to, a case's marker, and of the
    // cases above, or equal to, a control's.
    let mut lc = vec![0.0; n];
    let mut uc = vec![0.0; n];
    let mut below = 0.0;
    let mut start = 0;
    while start < n {
        let mut end = start;
        let mut in_group = 0.0;
        while end < n && marker(order[end]) == marker(order[start]) {
            in_group += b[order[end]];
            end += 1;
        }
        for &p in &order[start..end] {
            if role[p] == Role::Case {
                lc[p] = below + 0.5 * in_group;
            }
        }
        below += in_group;
        start = end;
    }
    let mut above = 0.0;
    let mut end = n;
    while end > 0 {
        let mut start = end;
        let mut in_group = 0.0;
        while start > 0 && marker(order[start - 1]) == marker(order[end - 1]) {
            start -= 1;
            in_group += a[order[start]];
        }
        for &p in &order[start..end] {
            if role[p] == Role::Control {
                uc[p] = above + 0.5 * in_group;
            }
        }
        above += in_group;
        end = start;
    }
    let numerator: f64 = (0..n)
        .filter(|&p| role[p] == Role::Case)
        .map(|p| a[p] * lc[p])
        .sum();
    let denominator = dc * dn;
    let auc = numerator / denominator;
    if !opts.se.computed() {
        return Ok(counts(Some(auc), None, None));
    }
    let mut influence: Vec<f64> = (0..n)
        .map(|p| {
            (nf * (a[p] * lc[p] + b[p] * uc[p]) - 2.0 * numerator) / denominator
                - auc * ((nf * a[p] - dc) / dc + (nf * b[p] - dn) / dn)
        })
        .collect();
    if core.uses_censoring_term(opts, t) {
        let g: Vec<f64> = (0..n)
            .map(|p| match role[p] {
                Role::Case => nf * a[p] * (lc[p] / denominator - auc / dc),
                Role::Control => nf * b[p] * (uc[p] / denominator - auc / dn),
                Role::Neither => 0.0,
            })
            .collect();
        let term = core.censoring_term(t, &g);
        for (i, c) in influence.iter_mut().zip(&term) {
            *i += c;
        }
    }
    let influence = core.in_data_order(&influence);
    let se = se_of(&influence, &core.units)?;
    Ok(counts(Some(auc), se, Some(influence)))
}
