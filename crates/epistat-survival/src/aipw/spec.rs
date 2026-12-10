//! The table form of [`aipw_cox`](super::engine::aipw_cox): the models named
//! by column, fitted inside, and the risks as a curve per arm.

use core::fmt;

use epistat_core::curve::{CurveRow, Measure};
use epistat_core::role::Role;
use epistat_core::{
    Curve, Diagnostics, Estimator, FitError, Fitted, Glance, Horizon, Level, Missing,
    PropensityRule, Table,
};
use epistat_linalg::Mat;
use epistat_linalg::design::{Design, Intercept, Terms};

use super::{AipwCensoring, AipwEstimator, AipwSurv, AipwSurvOptions, AipwSurvSpec, Nuisance};
use crate::absrisk::EventFree;
use crate::bind::{self, Kept, Roles};
use crate::cox::CoxTies;
use crate::error::{Error, Result};
use crate::standardise::Counterfactual;
use crate::surv::Surv;
use crate::timefix::TimeFix;

/// The model of the censoring hazard of [`AipwSurvival`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum CensoringModel {
    /// A Cox model of the censoring hazard on the censoring terms, or on the
    /// terms when none are set, riskRegression's
    /// `censor = Surv(time, status == 0) ~ x`.
    #[default]
    Cox,
    /// One Kaplan-Meier curve of the censoring times, censoring independent
    /// of the treatment and the covariates.
    KaplanMeier,
    /// A Kaplan-Meier curve of the censoring times in each arm.
    KaplanMeierByArm,
    /// No censoring before the horizons; a row with status 0 is an error.
    None,
}

epistat_core::spec! {
    /// The risk of an event by each horizon had everyone been untreated and
    /// had everyone been treated, by augmented inverse probability weighting
    /// or by inverse probability of treatment and censoring weighting, R's
    /// `riskRegression::ate(estimator = "AIPTW")` and `"IPTW"`.
    ///
    /// [`fit`](Self::fit) fits three models to the table: a Cox model of the
    /// event on the treatment and the terms, a logistic model of the
    /// treatment on the propensity terms, and the censoring model, and gives
    /// an [`AipwSurvivalFit`]. The data are one row per person, right
    /// censored, with status 0 for censoring and 1 for the event. See the
    /// [module documentation](super) for the estimators and their standard
    /// errors.
    ///
    /// By default the standard errors of the weighting estimator add the
    /// estimation of the propensity and censoring models, as `ate` with
    /// `known.nuisance = FALSE` ([`Nuisance::Estimated`]). Those of the
    /// augmented estimator are from its efficient influence function with
    /// the three models fixed at their estimates, as `ate` with
    /// `known.nuisance = TRUE`. That is the asymptotic variance when all three
    /// models are right. `ate` with `known.nuisance = FALSE` gives standard
    /// errors that differ from it by a few percent. A model of the event, the
    /// treatment or the censoring that does not converge fails the fit: there
    /// is no estimate to accept.
    #[derive(Clone, Debug, PartialEq)]
    pub struct AipwSurvival {
        required {
            /// The outcome: the exit time and the status, without an entry
            /// time.
            surv / get_surv: Surv, r "event";
            /// The column of the treatment, true or 1 for the treated.
            treatment / get_treatment: String as into, r "treatment";
            /// The horizons of the risks, ascending.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
        }
        optional {
            /// The covariates of the event model, built without an
            /// intercept beside the treatment, and of the propensity and
            /// censoring models where their own terms are not set.
            terms / get_terms: Terms as into = Terms::new(), r "event";
            /// The estimator.
            estimator / get_estimator: AipwEstimator = AipwEstimator::Aiptw, r "estimator";
            /// The model of the censoring hazard.
            censoring_model / get_censoring_model: CensoringModel = CensoringModel::Cox, r "censor";
            /// The ties of the Cox models.
            ties / get_ties: CoxTies = CoxTies::Efron, r _;
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// The level of the limits.
            level / get_level: Level = Level::P95, r "level";
            /// Whether the weight of an event takes a Kaplan-Meier censoring
            /// survival as the product limit or, as `ate` does by default,
            /// as the exponential of minus the cumulative hazard.
            product_limit / get_product_limit: EventFree = EventFree::Exponential, r "product.limit";
            /// What is done to the propensities. The default leaves them as
            /// they are.
            propensity_rule / get_propensity_rule: PropensityRule = PropensityRule::None, r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The covariates of the logistic model of the treatment, which
            /// has an intercept; the terms when not set.
            propensity_terms / get_propensity_terms: Terms as into, r "treatment";
            /// The covariates of a Cox censoring model; the terms when not
            /// set.
            censoring_terms / get_censoring_terms: Terms as into, r "censor";
            /// Whether the standard errors take the propensity and censoring
            /// models as known or add their estimation. Unset, it is
            /// [`Nuisance::Estimated`] for [`AipwEstimator::Iptw`] and
            /// [`Nuisance::Known`] for [`AipwEstimator::Aiptw`], which refuses
            /// [`Nuisance::Estimated`].
            nuisance / get_nuisance: Nuisance, r "known.nuisance";
            /// The number of cells the censoring times are pooled into for
            /// the integral of the augmentation; the exact sum over every
            /// censoring time when not set.
            grid / get_grid: usize, r _;
        }
    }
}

impl AipwSurvival {
    /// The fit to `data`: the three models and the risks under each arm at
    /// the horizons.
    fn fit_table(&self, data: &Table<'_>) -> Result<AipwSurvivalFit> {
        let treatment = self.get_treatment();
        let propensity_terms = self.get_propensity_terms().unwrap_or(self.get_terms());
        let censoring_terms = self.get_censoring_terms().unwrap_or(self.get_terms());
        let roles = Roles {
            surv: Some(self.get_surv()),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.push(treatment.as_str());
        columns.extend(self.get_terms().columns());
        columns.extend(propensity_terms.columns());
        if *self.get_censoring_model() == CensoringModel::Cox {
            columns.extend(censoring_terms.columns());
        }
        columns.sort_unstable();
        columns.dedup();
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let treated = Role::new("treatment", treatment)
            .binary(table)?
            .into_values();
        let covariates = Design::build(self.get_terms(), table, Intercept::Absorbed)?;
        let n = table.n_rows();
        let p = covariates.x().ncols();
        let outcome_x = Mat::from_fn(n, p + 1, |i, j| {
            if j == 0 {
                f64::from(u8::from(treated[i]))
            } else {
                covariates.x()[(i, j - 1)]
            }
        });
        let propensity = Design::build(propensity_terms, table, Intercept::Included)?;
        let censoring_design = match self.get_censoring_model() {
            CensoringModel::Cox if censoring_terms.is_empty() => {
                return Err(Error::options(
                    "a Cox censoring model needs terms: set censoring_terms, or censoring_model \
                     to KaplanMeier",
                ));
            }
            CensoringModel::Cox => {
                Some(Design::build(censoring_terms, table, Intercept::Absorbed)?)
            }
            _ => None,
        };
        let arm: Vec<u32> = treated.iter().map(|&t| u32::from(t)).collect();
        let censoring = match (self.get_censoring_model(), &censoring_design) {
            (CensoringModel::Cox, Some(design)) => AipwCensoring::Cox { x: design.x() },
            (CensoringModel::KaplanMeierByArm, _) => {
                AipwCensoring::KaplanMeier { groups: Some(&arm) }
            }
            (CensoringModel::KaplanMeier, _) => AipwCensoring::KaplanMeier { groups: None },
            _ => AipwCensoring::None,
        };
        let (untreated, treated_set) = ([(0, 0.0)], [(0, 1.0)]);
        let spec = AipwSurvSpec {
            treatment: &treated,
            outcome_x: outcome_x.as_ref(),
            levels: [
                Counterfactual::Columns(&untreated),
                Counterfactual::Columns(&treated_set),
            ],
            propensity_x: propensity.x(),
            censoring,
        };
        let options = AipwSurvOptions {
            estimator: *self.get_estimator(),
            ties: *self.get_ties(),
            timefix: *self.get_timefix(),
            level: *self.get_level(),
            product_limit: *self.get_product_limit(),
            grid: self.get_grid().copied(),
            propensity_rule: *self.get_propensity_rule(),
            nuisance: self
                .get_nuisance()
                .copied()
                .unwrap_or(match self.get_estimator() {
                    AipwEstimator::Iptw => Nuisance::Estimated,
                    _ => Nuisance::Known,
                }),
        };
        let estimate = super::engine::aipw_cox(&surv, &spec, &times, &options)?;
        let curve = risk_curve(&estimate, bound.unit(), *self.get_level())?;
        let mut diagnostics = Diagnostics::default();
        kept.record(&mut diagnostics);
        Ok(AipwSurvivalFit {
            estimate,
            curve,
            estimator: *self.get_estimator(),
            n_rows: data.n_rows(),
            n_used: n,
            n_events: surv.followup().status().iter().filter(|&&s| s == 1).count(),
            diagnostics,
        })
    }
}

/// The labels of the arms, in the order of the levels of [`AipwSurv::risks`].
const ARMS: [&str; 2] = ["untreated", "treated"];

/// The risks of `estimate` as one curve, a series per arm from the first
/// horizon to the last, with a row at each horizon.
fn risk_curve(
    estimate: &AipwSurv,
    unit: Option<epistat_core::TimeUnit>,
    level: Level,
) -> Result<Curve> {
    let risks = estimate.risks();
    let times = estimate.times();
    let t = times.len();
    let mut curve = Curve::builder(Measure::Risk, level);
    if let Some(unit) = unit {
        curve.unit(unit);
    }
    let Some(&last) = times.last() else {
        return Ok(curve.build()?);
    };
    for (a, label) in ARMS.iter().enumerate() {
        curve.series(label, "event", times[0], last)?;
        for (k, &time) in times.iter().enumerate() {
            let at = a * t + k;
            let Some(risk) = risks.risk()[at] else {
                continue;
            };
            let read = |v: Option<&[Option<f64>]>| v.and_then(|v| v[at]);
            curve.row(
                CurveRow::new(time, risk)
                    .with_se(read(risks.se()))
                    .with_interval(read(risks.lower()), read(risks.upper())),
            )?;
        }
    }
    Ok(curve.build()?)
}

impl Estimator for AipwSurvival {
    type Fit = AipwSurvivalFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<AipwSurvivalFit, FitError<AipwSurvivalFit, Error>> {
        Ok(self.fit_table(data)?)
    }

    /// Refused: the estimator takes no case weights, and its standard errors
    /// come from the influence function.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<AipwSurvivalFit, FitError<AipwSurvivalFit, Error>> {
        Err(Error::unsupported(
            "fit_resampled",
            "an AIPW survival fit takes no case weights; its standard errors come from the \
             influence function",
        )
        .into())
    }
}

/// The risks under each arm, made by [`AipwSurvival`].
#[derive(Clone, Debug)]
pub struct AipwSurvivalFit {
    estimate: AipwSurv,
    curve: Curve,
    estimator: AipwEstimator,
    n_rows: usize,
    n_used: usize,
    n_events: usize,
    diagnostics: Diagnostics,
}

impl AipwSurvivalFit {
    /// The risks, their contrasts, influence and weights, as the engine
    /// form gives them. Level 0 is untreated and level 1 treated, so that
    /// `estimate().risks().contrast(1, 0)` is the effect of treatment.
    #[must_use]
    pub const fn estimate(&self) -> &AipwSurv {
        &self.estimate
    }

    /// The risks as one [`Curve`] of the risk, a series per arm,
    /// `untreated` and `treated`, with a row at each horizon and normal
    /// limits. The series run from the first horizon to the last and hold
    /// the risks at the horizons only, so read them there.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }
}

impl AsRef<Curve> for AipwSurvivalFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}

impl Fitted for AipwSurvivalFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The rows given and used, and the events.
    fn glance(&self) -> Glance {
        let mut glance = Glance::new(self.n_rows, self.n_used);
        glance.n_events = Some(self.n_events);
        glance
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

impl fmt::Display for AipwSurvivalFit {
    /// The risk of each arm at the last horizon and their difference.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self.estimator {
            AipwEstimator::Iptw => "Inverse probability weighted risks",
            _ => "Augmented inverse probability weighted risks",
        };
        write!(f, "{name}")?;
        let times = self.estimate.times();
        if let Some(&last) = times.last() {
            let t = times.len();
            let risk = self.estimate.risks().risk();
            for (a, label) in ARMS.iter().enumerate() {
                if let Some(r) = risk[a * t + t - 1] {
                    write!(f, "\n  {label}: {r:.4} by {last}")?;
                }
            }
            if let Some(d) = self
                .estimate
                .risks()
                .contrast(1, 0)
                .ok()
                .and_then(|c| c.difference()[t - 1])
            {
                write!(f, "\n  difference: {d:.4}")?;
            }
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}
