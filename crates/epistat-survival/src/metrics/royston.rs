//! Royston and Sauerbrei's D, with the explained-variation measures that
//! `survival::royston` reports beside it.
//!
//! [`estimate`] takes the linear predictor of a Cox model, one value per row,
//! and [`from_fit`] takes a fit of [`Cox::fit`](crate::cox::Cox::fit) and the design
//! it was fitted on. Both refit a Cox model on the normal scores of the
//! predictor, as `royston` does, and return D, its standard error, the
//! explained variation `R.D`, the measure `R.KO` of Kent and O'Quigley and the
//! concordance `C.GH` of Gonen and Heller. [`from_fit`] adds the Nagelkerke
//! `R.N`.
//!
//! # Method
//!
//! Let $\eta_i$ be the predictor of the $n$ rows used, ranked $1, \dots, n$ from
//! smallest to largest. The normal score of rank $k$ is
//!
//! $$
//! z_k = \Phi^{-1}\left(\frac{k - 3/8}{n + 1/4}\right)
//! $$
//!
//! (Blom's approximation to the expected normal order statistic). A group of
//! $m$ rows with equal $\eta$ takes the mean of the $m$ scores of its ranks
//! (`ties`, the default, as in `royston`). Without `ties` each row takes the
//! score of the mean rank of its group. Call the score of row $i$ $q_i$. It
//! has mean 0 and a variance close to 1. A Cox model with the single covariate
//! $q$ (Efron's ties, no weights, strata or clusters, the times and status of
//! `data`) has coefficient $b$ and variance $v$. Then
//!
//! $$
//! \begin{aligned}
//! D &= b \sqrt{8 / \pi} \cr
//! \mathrm{se}(D) &= \sqrt{8 v / \pi} \cr
//! R_D^2 &= \frac{b^2}{\pi^2 / 6 + b^2} \cr
//! R_{KO}^2 &= \frac{s^2}{\pi^2 / 6 + s^2}, \quad s^2 = \text{the variance of } \eta \text{ with divisor } n - 1 \cr
//! C_{GH} &= \frac{2}{n (n - 1)} \sum_{i < j} \frac{1}{1 + \exp(\eta_{(i)} - \eta_{(j)})}
//! \end{aligned}
//! $$
//!
//! with $\eta_{(1)} \le \dots \le \eta_{(n)}$ the sorted predictor. The constant $\kappa = \sqrt{8/\pi}$
//! is twice the mean of the absolute value of a standard normal variable,
//! which makes $D$ the log hazard ratio between the two halves of a normal
//! predictor. $R_D^2$ (`R.D`) is the $R^2$ of Royston and Sauerbrei with $b$ standing for
//! the standard deviation of the predictor on the log hazard scale. `R.KO`
//! and `C.GH` are $R_{KO}^2$ and $C_{GH}$.
//!
//! The Nagelkerke measure (`R.N`) is
//!
//! $$
//! \frac{1 - \exp(-\mathrm{LR} / n)}{1 - \exp(2 \ell_0 / n)}
//! $$
//!
//! with $\mathrm{LR}$ the likelihood-ratio
//! statistic of the fit, $\ell_0$ its log partial likelihood at the null and $n$
//! the number of rows given.
//!
//! The estimand of $D$ is the log hazard ratio between the halves of a
//! standard normal prognostic index, with variance $\mathrm{se}(D)^2$ from the
//! model-based variance $v$ of the refit coefficient. No variance is given
//! for the other measures.
//!
//! # Adjustment
//!
//! The adjustment of Royston and Sauerbrei for overfitting is off by default,
//! as in `royston` (`adjust = FALSE`). It is requested with
//! [`RoystonAdjustment`], the number of events $e$ and of coefficients $p$ of the
//! fitted model. With $r = e / (e - p)$ and $t = (1 + b^2 - r) / r$,
//!
//! $$
//! \begin{aligned}
//! D &= \operatorname{sign}(b) \operatorname{sign}(t) \sqrt{8 \lvert t \rvert / \pi} \cr
//! \mathrm{se}(D) &= \mathrm{se}_ 0(D) \lvert b \rvert / (r \sqrt{\lvert t \rvert}) \cr
//! R_D^2 &= 1 - r \left(1 - \frac{b^2}{1 + b^2}\right)
//! \end{aligned}
//! $$
//!
//! where $\mathrm{se}_ 0(D)$ is the unadjusted standard error. When $t$ is 0 the
//! adjusted standard error is `None`.
//! [`from_fit`] reads `e` and `p` from the fit: the events of the rows used
//! and the number of columns of the design, aliased ones included, as `royston`
//! counts `length(coef(fit))`.
//!
//! # What is used
//!
//! Only the rows of positive weight. The weights themselves, the strata and
//! the clusters of `data` are not used: as in `royston`, the refit and the
//! variance of the predictor are unweighted, and the weights and strata enter
//! only through the predictor of the fit that produced it. `R.KO` and `C.GH`
//! do not change when a constant is added to the predictor, so it need not be
//! centred.
//!
//! # Cost
//!
//! $C_{GH}$ is a sum over all pairs of rows, which is quadratic in the number
//! of rows used: about $10^9$ terms at 45 000 rows. It is computed in parallel
//! and is the same on any number of threads. Set
//! [`RoystonOptions::gonen_heller`] to [`GonenHeller::Skip`] to skip it;
//! `RoystonFit::c_gh` is then `None`.
//!
//! # Errors of the computed numbers
//!
//! The normal scores have the error of the quantile function, a few $\varepsilon$, and
//! a mean of a group of ties adds at most $m \varepsilon$. The Cox coefficient
//! inherits those through the solve and the sums of the likelihood, so the
//! tests compare it with a bound derived from the condition number of the
//! information. $R_{KO}^2$ is a variance, a sum of $n$ squares with relative error
//! at most $n \varepsilon$ per pass. $C_{GH}$ sums $n (n - 1) / 2$ terms in $(0, 1)$, each
//! with a relative error below $5 \varepsilon$, in row sums of at most $n$ terms and then
//! over rows, so its relative error is at most $(n + 5) \varepsilon$ per program.
//!
//! # References
//!
//! 1. Royston P, Sauerbrei W. A new measure of prognostic separation in
//!    survival data. Stat Med 2004;23(5):723-48. doi:10.1002/sim.1621
//! 2. Kent JT, O'Quigley J. Measures of dependence for censored survival data.
//!    Biometrika 1988;75(3):525-34. doi:10.1093/biomet/75.3.525
//! 3. Gonen M, Heller G. Concordance probability and discriminatory power in
//!    proportional hazards regression. Biometrika 2005;92(4):965-70.
//!    doi:10.1093/biomet/92.4.965
//! 4. Nagelkerke NJD. A note on a general definition of the coefficient of
//!    determination. Biometrika 1991;78(3):691-2. doi:10.1093/biomet/78.3.691
//! 5. Blom G. Statistical Estimates and Transformed Beta-Variables. Wiley, 1958.
//! 6. Therneau TM. A Package for Survival Analysis in R. R package `survival`
//!    3.8: `royston` and its help page.

use std::f64::consts::PI;

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{InputError, Missing, Table};
use epistat_linalg::{Mat, MatRef};
use rayon::prelude::*;

use crate::bind::{self, Kept, Roles};
use crate::check::{check_lengths, check_row_count, refuse_non_finite};
use crate::cox::predict::{CoxPredictOptions, CoxPredictType, FittedModel, predict};
use crate::cox::{Cox, CoxModelFit, CoxTies, fit};
use crate::error::{Error, Result};
use crate::order::par_sort_by_key;
use crate::surv::{Surv, SurvBuf, SurvData};
use crate::timefix::TimeFix;
use epistat_stats::dist::normal;
use epistat_stats::sum::compensated;

pub(crate) mod engine;

/// Whether `C.GH` of Gönen and Heller is computed, which costs time
/// quadratic in the rows used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum GonenHeller {
    /// Computed, as `royston` always does.
    #[default]
    Compute,
    /// Not computed: `RoystonFit::c_gh` is `None`.
    Skip,
}
pub(crate) use engine::*;
use epistat_kernels::math;

/// The normal score of a group of equal predictors, `ties` of `royston`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum RankTies {
    /// Each row of the group takes the mean of the normal scores of the
    /// group's ranks, as `ties = TRUE`.
    #[default]
    MeanScore,
    /// Each row takes the normal score of the group's mean rank, as
    /// `ties = FALSE`.
    MeanRank,
}

/// Whether the measures of a fit are corrected for overfitting with its
/// events and coefficients, `adjust` of `royston`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum Overfitting {
    /// No correction, as `adjust = FALSE`.
    #[default]
    None,
    /// The correction with the events of the rows used and the
    /// coefficients of the fit.
    Correct,
}

epistat_core::spec! {
    /// Royston and Sauerbrei's D and the explained variation beside it for
    /// a prognostic index, R's `survival::royston` on the linear predictor:
    /// the outcome and the column of the predictor by name.
    ///
    /// [`fit`](Self::fit) gives a [`RoystonFit`];
    /// [`fit_data`](Self::fit_data) is the engine path on bound data. See
    /// the [module documentation](self) for the method.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Royston {
        required {
            /// The outcome: the exit time, the entry time and the event
            /// status.
            surv / get_surv: Surv, r "fit";
            /// The column of the linear predictor, finite.
            predictor / get_predictor: String as into, r "fit";
        }
        optional {
            /// The normal score of a group of equal predictors.
            ties / get_ties: RankTies = RankTies::MeanScore, r "ties";
            /// Whether to compute `C.GH`, which costs time quadratic in the
            /// rows used.
            gonen_heller / get_gonen_heller: GonenHeller = GonenHeller::Compute, r _;
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The status code that is the event when the status has
            /// several.
            cause / get_cause: u32, r _;
            /// The correction for overfitting, by the events and
            /// coefficients of the model that made the predictor.
            adjust / get_adjust: RoystonAdjustment, r "adjust";
        }
    }
}

impl Royston {
    fn options(&self) -> RoystonOptions {
        RoystonOptions {
            timefix: *self.get_timefix(),
            cause: self.get_cause().copied(),
            ties: *self.get_ties(),
            adjust: self.get_adjust().copied(),
            gonen_heller: *self.get_gonen_heller(),
        }
    }

    /// D and the measures beside it for the predictor of `data`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, and the errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<RoystonFit> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.push(self.get_predictor());
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let predictor = Role::new("predictor", self.get_predictor()).numeric(table)?;
        self.fit_data(&bound.data()?, predictor.values())
    }

    /// D and the measures beside it for the predictor `eta`, one value per
    /// row of `data`. The specification's column names are not read.
    ///
    /// # Errors
    ///
    /// An input error when `eta` has another length than `data` or a value
    /// that is not finite, when the status has several codes and no cause
    /// or one outside them, when the rule for the times finds an interval
    /// of length zero, and when an adjustment has as many events as
    /// coefficients or more coefficients, or a number of events that is not
    /// finite.
    pub fn fit_data(&self, data: &SurvData<'_>, eta: &[f64]) -> Result<RoystonFit> {
        estimate(data, eta, &self.options())
    }
}

impl fmt::Display for RoystonFit {
    /// D with its standard error and the explained variations.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let show = |v: Option<f64>| v.map_or_else(|| "undefined".to_owned(), |v| format!("{v:.4}"));
        write!(
            f,
            "D = {} (se {}), R.D = {}, R.KO = {}, R.N = {}",
            show(self.d),
            show(self.se_d),
            show(self.r_d),
            show(self.r_ko),
            show(self.r_n)
        )
    }
}

/// The correction for overfitting of Royston and Sauerbrei: the number of
/// events and of coefficients of the model that produced the predictor.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RoystonAdjustment {
    pub(crate) n_events: f64,
    pub(crate) n_coef: usize,
}

impl RoystonAdjustment {
    /// The correction for a model fitted on `n_events` events with `n_coef`
    /// coefficients.
    #[must_use]
    pub const fn new(n_events: f64, n_coef: usize) -> Self {
        Self { n_events, n_coef }
    }

    /// The number of events the model was fitted on. It must exceed
    /// `n_coef`.
    #[must_use]
    pub const fn n_events(&self) -> f64 {
        self.n_events
    }

    /// The number of coefficients of the model.
    #[must_use]
    pub const fn n_coef(&self) -> usize {
        self.n_coef
    }
}

impl Default for RoystonOptions {
    fn default() -> Self {
        Self {
            timefix: TimeFix::default(),
            cause: None,
            ties: RankTies::MeanScore,
            adjust: None,
            gonen_heller: GonenHeller::Compute,
        }
    }
}

/// The result of [`estimate`] and [`from_fit`].
///
/// An entry is `None` where it is undefined: the Cox fit on the normal scores
/// has no estimate (no events, or a predictor that does not vary), or fewer
/// than two rows were used.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RoystonFit {
    pub(crate) d: Option<f64>,
    pub(crate) se_d: Option<f64>,
    pub(crate) r_d: Option<f64>,
    pub(crate) r_ko: Option<f64>,
    pub(crate) r_n: Option<f64>,
    pub(crate) c_gh: Option<f64>,
    pub(crate) beta: Option<f64>,
    pub(crate) n_rows: usize,
    pub(crate) n_used: usize,
}

impl RoystonFit {
    /// `D`, adjusted when an adjustment was asked for.
    #[must_use]
    pub const fn d(&self) -> Option<f64> {
        self.d
    }

    /// The standard error of `D`.
    #[must_use]
    pub const fn se_d(&self) -> Option<f64> {
        self.se_d
    }

    /// `R.D`, the explained variation of Royston and Sauerbrei, adjusted when
    /// an adjustment was asked for.
    #[must_use]
    pub const fn r_d(&self) -> Option<f64> {
        self.r_d
    }

    /// `R.KO`, the measure of Kent and O'Quigley, from the variance of the
    /// predictor. `None` for fewer than two rows.
    #[must_use]
    pub const fn r_ko(&self) -> Option<f64> {
        self.r_ko
    }

    /// `R.N`, the Nagelkerke measure of the fit. `None` from [`estimate`],
    /// which has no fit, and from [`from_fit`] when the fit has no log
    /// likelihood.
    #[must_use]
    pub const fn r_n(&self) -> Option<f64> {
        self.r_n
    }

    /// `C.GH`, the concordance of Gonen and Heller. `None` when it was not
    /// asked for or fewer than two rows were used.
    #[must_use]
    pub const fn c_gh(&self) -> Option<f64> {
        self.c_gh
    }

    /// The coefficient of the normal scores, `D` before scaling and
    /// adjustment.
    #[must_use]
    pub const fn beta(&self) -> Option<f64> {
        self.beta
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

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            ties: RankTies::MeanScore,
            adjust: Overfitting::None,
            gonen_heller: GonenHeller::Compute,
        }
    }
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// The normal score of each value, in the order given.
#[expect(
    clippy::float_cmp,
    reason = "values are tied when they are equal, as `duplicated` and `match` in R decide"
)]
fn normal_scores(eta: &[f64], ties: RankTies) -> Vec<f64> {
    let n = eta.len();
    let nf = n as f64;
    let mut order: Vec<usize> = (0..n).collect();
    par_sort_by_key(&mut order, |i| eta[i]);
    let score = |rank: f64| normal::quantile((rank - 0.375) / (nf + 0.25));
    let mut q = vec![0.0; n];
    let mut lo = 0;
    while lo < n {
        let mut hi = lo + 1;
        while hi < n && eta[order[hi]] == eta[order[lo]] {
            hi += 1;
        }
        let value = if hi - lo == 1 {
            score((lo + 1) as f64)
        } else if ties == RankTies::MeanScore {
            let mut sum = 0.0;
            for k in lo..hi {
                sum += score((k + 1) as f64);
            }
            sum / (hi - lo) as f64
        } else {
            score(((lo + 1) + hi) as f64 / 2.0)
        };
        for &i in &order[lo..hi] {
            q[i] = value;
        }
        lo = hi;
    }
    q
}

/// $s^2 / (\pi^2 / 6 + s^2)$ for the variance $s^2$ of the values, divisor
/// $n - 1$.
fn kent_oquigley(eta: &[f64]) -> f64 {
    let n = eta.len() as f64;
    let mean = compensated(eta.iter().copied()) / n;
    let v = compensated(eta.iter().map(|e| (e - mean) * (e - mean))) / (n - 1.0);
    v / (PI * PI / 6.0 + v)
}

/// The concordance of Gonen and Heller of the predictor.
fn gonen_heller(eta: &[f64]) -> f64 {
    let mut sorted = eta.to_vec();
    sorted.par_sort_unstable_by(f64::total_cmp);
    let n = sorted.len();
    let rows: Vec<f64> = (0..n - 1)
        .into_par_iter()
        .map(|i| {
            let mut s = 0.0;
            for &b in &sorted[i + 1..] {
                s += math::expit(b - sorted[i]);
            }
            s
        })
        .collect();
    let nf = n as f64;
    compensated(rows) * 2.0 / (nf * (nf - 1.0))
}
