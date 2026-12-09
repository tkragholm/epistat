//! The specifications of the outcome models on propensity weights: the
//! outcome, its terms and its groups by column name, on the table the
//! propensity model was fitted to.

use core::fmt;

use epistat_core::curve::{CurveRow, Measure};
use epistat_core::{
    CodeOrder, Curve, Diagnostics, FitError, FitPolicy, Fitted, Glance, Horizon, InputError, Level,
    Missing, Table,
};
use epistat_glm::PropensityWeights;
use epistat_glm::response::ResponseModel;
use epistat_linalg::design::Terms;

use super::cox::EstimatedCox;
use super::estimated::OutcomeWeights;
use super::km::{KmOptions, WeightedKm};
use crate::bind::{self, Kept, Roles};
use crate::cox::{Cox, CoxTies};
use crate::error::{Error, Result};
use crate::surv::Surv;
use crate::timefix::TimeFix;

/// The person of the propensity weights of each kept row: `None` when the
/// rows are the persons in order, otherwise the position of the row among
/// the rows the propensity model read.
fn persons(
    kept: &Kept<'_>,
    n_rows: usize,
    weights: &PropensityWeights,
) -> Result<Option<Vec<u32>>> {
    let n_persons = weights.weights().len();
    let identity = kept.dropped() == 0 && weights.rows().is_none() && n_rows == n_persons;
    if identity {
        return Ok(None);
    }
    let source: Vec<usize> = (0..n_rows).map(|i| kept.source_row(i)).collect();
    let person_rows: Vec<usize> = weights
        .rows()
        .map_or_else(|| (0..n_persons).collect(), <[usize]>::to_vec);
    let mut by_row: Vec<(usize, u32)> = person_rows
        .iter()
        .enumerate()
        .map(|(p, &r)| (r, u32::try_from(p).unwrap_or(u32::MAX)))
        .collect();
    by_row.sort_unstable();
    source
        .iter()
        .enumerate()
        .map(|(i, r)| {
            by_row
                .binary_search_by_key(r, |&(row, _)| row)
                .map(|at| by_row[at].1)
                .map_err(|_| {
                    Error::from(InputError::Domain {
                        what: "data",
                        value: *r as f64,
                        domain: "rows the propensity model read",
                        row: Some(i),
                    })
                })
        })
        .collect::<Result<Vec<u32>>>()
        .map(Some)
}

epistat_core::spec! {
    /// A Cox model weighted by estimated propensity weights, with the
    /// variance that accounts for the estimation of the weights, R's
    /// `WeightIt::coxph_weightit(Surv(time, status) ~ terms, data, weightit)`.
    ///
    /// [`fit`](Self::fit) takes the table the propensity model was fitted
    /// to and its [`PropensityWeights`], and gives an [`EstimatedCox`],
    /// refused with the fit inside when it did not converge and the policy
    /// does not accept it. See the [module documentation](super).
    #[derive(Clone, Debug, PartialEq)]
    pub struct CoxphWeightit {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "formula";
            /// The covariates, built without an intercept.
            terms / get_terms: Terms as into, r "formula";
        }
        optional {
            /// How tied events enter the partial likelihood.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What the fit accepts: non-convergence and a monotone
            /// likelihood.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata and clusters are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata of the baseline hazard.
            strata / get_strata: String as into, r "formula";
            /// The column of the clusters of the variance.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl CoxphWeightit {
    /// The weighted Cox model of `data` on `weights`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it. [`FitError::Failed`] for a column that is
    /// missing, of the wrong kind or null, a row the propensity model did
    /// not read, and the errors of
    /// [`engine::weighting::cox::fit`](crate::engine::weighting::cox::fit).
    pub fn fit(
        &self,
        data: &Table<'_>,
        weights: &PropensityWeights,
    ) -> core::result::Result<EstimatedCox, FitError<EstimatedCox, Error>> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            strata: self.get_strata().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("the specification has terms"))?;
        let subject = persons(&kept, table.n_rows(), weights)?;
        let cox = Cox::new(self.get_surv().clone())
            .ties(*self.get_ties())
            .timefix(*self.get_timefix())
            .policy(*self.get_policy());
        let result = super::cox::fit(
            &surv,
            design.x(),
            &cox,
            &OutcomeWeights::iptw(weights, subject.as_deref()),
        );
        bind::finish(result, |mut fit| {
            kept.record(&mut fit.fit.diagnostics);
            fit.fit.names = Some(design.names().to_vec());
            fit.fit.groups = Some(design.coding().groups());
            Ok(fit)
        })
    }
}

epistat_core::spec! {
    /// A Cox model of the complete cases weighted by the inverse of their
    /// probability of being complete, from a fitted [`ResponseModel`], with
    /// the variance that accounts for the estimation of that probability,
    /// for a covariate missing at random.
    ///
    /// [`fit`](Self::fit) takes the table of the persons, one row each in
    /// the order of the response model, and gives an [`EstimatedCox`],
    /// refused with the fit inside when it did not converge and the policy
    /// does not accept it. The rows of the persons the response model
    /// counts incomplete are not read, so their covariates may be null. See
    /// the [module documentation](super::response).
    #[derive(Clone, Debug, PartialEq)]
    pub struct CoxphResponse {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "formula";
            /// The covariates, built without an intercept.
            terms / get_terms: Terms as into, r "formula";
        }
        optional {
            /// How tied events enter the partial likelihood.
            ties / get_ties: CoxTies = CoxTies::Efron, r "ties";
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What the fit accepts: non-convergence and a monotone
            /// likelihood.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role reads does, in the rows of the
            /// complete persons.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata of the baseline hazard.
            strata / get_strata: String as into, r "formula";
        }
    }
}

impl CoxphResponse {
    /// The weighted Cox model of `data` on the weights of `response`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it. [`FitError::Failed`] for a table whose
    /// number of rows is not the number of persons of `response`, a column
    /// that is missing, of the wrong kind or null in the row of a complete
    /// person, and the errors of
    /// [`engine::weighting::response::cox_fit`](crate::engine::weighting::response::cox_fit).
    pub fn fit(
        &self,
        data: &Table<'_>,
        response: &ResponseModel,
    ) -> core::result::Result<EstimatedCox, FitError<EstimatedCox, Error>> {
        if data.n_rows() != response.len() {
            return Err(Error::mismatch(format!(
                "data: {} rows for the {} persons of the response model; give one row per \
                 person in its order",
                data.n_rows(),
                response.len()
            ))
            .into());
        }
        let complete: Vec<usize> = (0..data.n_rows())
            .filter(|&i| response.complete()[i])
            .collect();
        let persons = data.select(&complete).map_err(Error::from)?;
        let roles = Roles {
            surv: Some(self.get_surv()),
            strata: self.get_strata().map(String::as_str),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        };
        let kept = Kept::rows(&persons, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(&persons);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("the specification has terms"))?;
        let subject: Vec<u32> = (0..table.n_rows())
            .map(|i| u32::try_from(complete[kept.source_row(i)]).unwrap_or(u32::MAX))
            .collect();
        let cox = Cox::new(self.get_surv().clone())
            .ties(*self.get_ties())
            .timefix(*self.get_timefix())
            .policy(*self.get_policy());
        let result = super::response::cox_fit(&surv, design.x(), response, Some(&subject), &cox);
        bind::finish(result, |mut fit| {
            kept.record(&mut fit.fit.diagnostics);
            fit.fit.names = Some(design.names().to_vec());
            fit.fit.groups = Some(design.coding().groups());
            Ok(fit)
        })
    }
}

epistat_core::spec! {
    /// Kaplan-Meier curves weighted by estimated propensity weights, with
    /// the variance that accounts for the estimation of the weights, R's
    /// `adjustedCurves::adjustedsurv(method = "iptw_km")`.
    ///
    /// [`fit`](Self::fit) takes the table the propensity model was fitted
    /// to and its [`PropensityWeights`], and gives an [`IptwKmFit`], one
    /// curve per group at the horizons.
    #[derive(Clone, Debug, PartialEq)]
    pub struct IptwKm {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "event";
            /// The times of the curves.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
        }
        optional {
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// The level of the limits.
            level / get_level: Level = Level::P95, r "conf_level";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the groups are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the groups, normally the treatment arm.
            group / get_group: String as into, r "variable";
            /// The event of interest when the status has several codes.
            cause / get_cause: u32, r _;
        }
    }
}

impl IptwKm {
    /// The weighted curves of `data` on `weights`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, a row the propensity model did not read, a horizon in a unit
    /// the outcome does not state, and the errors of
    /// [`engine::weighting::km::estimate`](crate::engine::weighting::km::estimate).
    pub fn fit(&self, data: &Table<'_>, weights: &PropensityWeights) -> Result<IptwKmFit> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            strata: self.get_group().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let kept = Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let subject = persons(&kept, table.n_rows(), weights)?;
        let km = super::km::estimate(
            &surv,
            &times,
            &KmOptions {
                timefix: *self.get_timefix(),
                cause: self.get_cause().copied(),
            },
            &OutcomeWeights::iptw(weights, subject.as_deref()),
        )?;
        let labels: Vec<String> = km
            .groups
            .iter()
            .map(|&g| {
                bound
                    .strata()
                    .and_then(|coded| coded.label(g).map(|l| l.to_string()))
                    .unwrap_or_else(|| "all".to_owned())
            })
            .collect();
        let level = *self.get_level();
        let z = epistat_stats::dist::normal::quantile(level.upper_probability());
        let mut curve = Curve::builder(Measure::Survival, level);
        if let Some(unit) = bound.unit() {
            curve.unit(unit);
        }
        for (label, &g) in labels.iter().zip(&km.groups) {
            let Some(&last) = km.times.last() else {
                continue;
            };
            curve.series(label, "event-free", 0.0_f64.min(km.times[0]), last)?;
            for (t, &time) in km.times.iter().enumerate() {
                let Some(s) = km.survival(g, t) else {
                    continue;
                };
                let se = km.se(g, t);
                let (lower, upper) = se.map_or((None, None), |se| {
                    (Some((s - z * se).max(0.0)), Some((s + z * se).min(1.0)))
                });
                curve.row(
                    CurveRow::new(time, s)
                        .with_se(se)
                        .with_interval(lower, upper),
                )?;
            }
        }
        let mut diagnostics = Diagnostics::default();
        kept.record(&mut diagnostics);
        Ok(IptwKmFit {
            km,
            labels,
            curve: curve.build()?,
            n_rows: data.n_rows(),
            n_used: surv.n_used(),
            diagnostics,
        })
    }
}

/// Weighted Kaplan-Meier curves, made by [`IptwKm`].
#[derive(Clone, Debug, PartialEq)]
pub struct IptwKmFit {
    km: WeightedKm,
    labels: Vec<String>,
    curve: Curve,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

impl IptwKmFit {
    /// The curves with both covariances, as the engine form gives them.
    #[must_use]
    pub const fn curves(&self) -> &WeightedKm {
        &self.km
    }

    /// The label of each group, in the order of the curves.
    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The curves as one [`Curve`], a series per group, with normal limits
    /// from the standard error that accounts for the weights.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }
}

impl AsRef<Curve> for IptwKmFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}

impl Fitted for IptwKmFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

impl fmt::Display for IptwKmFit {
    /// Each group's curve at the last horizon.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Weighted Kaplan-Meier curves")?;
        let last = self.km.times.len().saturating_sub(1);
        for (label, &g) in self.labels.iter().zip(&self.km.groups) {
            if let Some(s) = self.km.survival(g, last) {
                write!(f, "\n  {label}: {s:.4} at {}", self.km.times[last])?;
            }
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}
