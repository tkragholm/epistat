//! Inverse probability of censoring weights from a Kaplan-Meier or Cox model of
//! the censoring hazard.
//!
//! # Algorithm
//!
//! Censoring is treated as the event of a second process. A row is a censoring
//! event when its status is 0 and, with an `id` column, it is the last row of its
//! subject, so that a row that ends at a change of covariates is not one. The
//! censoring survival of a subject at time $\tau$, given entry at $s_0$, is
//!
//! $$
//! G(\tau) = \exp\bigl(-\Lambda(\tau)\bigr), \qquad
//! \Lambda(\tau) = \sum_{k} \exp(x_k^\top b)
//! \bigl( H_0(\min(u_k, \tau)) - H_0(s_k) \bigr)
//! $$
//!
//! for the Cox model, with the sum over the rows $k$ of the subject that start
//! before $\tau$, and
//!
//! $$
//! G(\tau) = \frac{S_{\text{KM}}(\tau)}{S_{\text{KM}}(s_0)}
//! $$
//!
//! for the Kaplan-Meier model, with $H_0$ the Breslow or Efron baseline cumulative hazard of the censoring
//! process, from [`crate::cox::basehaz`], $S_{\text{KM}}$ the Kaplan-Meier curve of
//! censoring from [`Survfit::fit_data`](crate::survfit::Survfit::fit_data), and $(s_k, u_k]$ the rows. With
//! the Kaplan-Meier model the groups are the strata of the data. The Cox model
//! has the strata of the data and covariates $x$ that may change between rows,
//! which is the time-varying censoring model of Robins and Finkelstein \[1\].
//!
//! Two weights are returned for each row. At the stop of the row, $1 / G(u-)$
//! with $G(u-)$ the survival just before the stop: the weight of an event or
//! of an outcome observed at the stop, which requires being uncensored before it.
//! At the start, $1 / G(s)$: the weight that a row carries over its interval
//! when the follow-up is split at cut points with [`SplitTimes`](crate::SplitTimes), so that
//! the weight changes at each cut. It is the piecewise-constant form of the
//! time-varying weight and approaches it as the cut points become dense.
//!
//! Stabilised weights multiply by the Kaplan-Meier censoring survival of the
//! stratum in the same form, $G_0(u-) / G_0(s_0)$.
//!
//! # Edge cases
//!
//! A censoring survival of 0 before a row's time gives an infinite weight and
//! is an error. A coefficient of the censoring model that is `None` because
//! its column is aliased counts as 0, as in `predict.coxph`. Rows of one
//! subject are taken not to overlap and are ordered by their stops.
//!
//! # References
//!
//! 1. Robins JM, Finkelstein DM. Correcting for noncompliance and dependent
//!    censoring in an AIDS clinical trial with inverse probability of censoring
//!    weighted (IPCW) log-rank tests. Biometrics 2000;56(3):779-88.
//! 2. Robins JM, Rotnitzky A. Recovery of information and adjustment for
//!    dependent censoring using surrogate markers. In: AIDS Epidemiology,
//!    Birkhauser 1992:297-331.

use core::fmt;

use epistat_core::{
    CodeOrder, Coefficients, Covariance, Diagnostics, FitError, FitPolicy, Fitted, Glance,
    InputError, Missing, Stabilisation, Table,
};
use epistat_linalg::MatRef;
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::bind::{self, Kept, Roles};
use crate::surv::Surv;

use crate::cox::design::diagnostics_of;
use crate::cox::{
    BaselineOptions, Centring, Cox, CoxTies, CoxVariance, FittedModel, basehaz, fit as cox_fit,
};
use crate::error::{Error, Result};
use crate::step::Steps;
use crate::surv::{SurvBuf, SurvData};
use crate::survfit::{self, Survfit};
use crate::timefix::TimeFix;

pub(crate) mod engine;
pub(crate) use engine::*;
use epistat_kernels::math;

epistat_core::spec! {
    /// Inverse probability of censoring weights from a Kaplan-Meier or Cox
    /// model of the censoring hazard, R's `riskRegression::ipcw(formula,
    /// data, method = "marginal" | "cox")` with the counting-process rows of
    /// `ipw::ipwtm(type = "cens")`: the follow-up, the subject, the strata
    /// and the covariates of the censoring model by column name.
    ///
    /// [`fit`](Self::fit) gives the [`IpcwWeights`] of every row, refused
    /// with the weights inside when the Cox model of censoring did not
    /// converge and the policy does not accept it. Without
    /// [`terms`](Self::terms) the model is the Kaplan-Meier curve of
    /// censoring in each stratum. See the [module documentation](self).
    #[derive(Clone, Debug, PartialEq)]
    pub struct Ipcw {
        required {
            /// The follow-up: the exit time, the entry time of
            /// counting-process rows and the status, 0 for censored.
            surv / get_surv: Surv, r "formula";
        }
        optional {
            /// Whether the weights are multiplied by the Kaplan-Meier
            /// censoring survival of the stratum.
            stabilisation / get_stabilisation: Stabilisation = Stabilisation::None, r _;
            /// The ties of the Cox model of censoring.
            ties / get_ties: CoxTies = CoxTies::Efron, r _;
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r _;
            /// What the Cox model of censoring accepts of its fit.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The covariates of a Cox model of censoring, which may change
            /// between the rows of a subject.
            terms / get_terms: Terms as into, r "formula";
            /// The column of the subject of counting-process rows.
            id / get_id: String as into, r "id";
            /// The column of the strata.
            strata / get_strata: String as into, r "formula";
        }
    }
}

impl Ipcw {
    /// The censoring weights of the rows of `data`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the weights when the Cox model of
    /// censoring did not converge or its likelihood is monotone and the
    /// policy does not accept it. [`FitError::Failed`] for a column that is
    /// missing, of the wrong kind or null, and the errors of
    /// [`engine::weighting::ipcw::fit`](crate::engine::weighting::ipcw::fit).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<IpcwWeights, FitError<IpcwWeights, Error>> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            strata: self.get_strata().map(String::as_str),
            id: self.get_id().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        if let Some(terms) = self.get_terms() {
            columns.extend(terms.columns());
        }
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        let design = self
            .get_terms()
            .map(|terms| Design::build(terms, table, Intercept::Absorbed))
            .transpose()
            .map_err(Error::from)?;
        let model = match &design {
            Some(design) => CensoringModel::Cox { x: design.x() },
            None => CensoringModel::KaplanMeier,
        };
        let opts = IpcwOptions {
            stabilisation: *self.get_stabilisation(),
            ties: *self.get_ties(),
            timefix: *self.get_timefix(),
            policy: *self.get_policy(),
        };
        let rows =
            (kept.dropped() > 0).then(|| (0..table.n_rows()).map(|i| kept.source_row(i)).collect());
        bind::finish(fit(&surv, model, &opts), |mut weights| {
            kept.record(&mut weights.diagnostics);
            weights.rows = rows;
            Ok(weights)
        })
    }
}

impl IpcwWeights {
    /// One row per row of the data: `row`, the source row,
    /// `weight_at_stop`, `weight_at_start` and `censored`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let n = self.weight_at_stop.len();
        let row: Vec<u64> = (0..n)
            .map(|i| self.rows.as_ref().map_or(i, |r| r[i]) as u64)
            .collect();
        Table::builder()
            .col("row", row)
            .col("weight_at_stop", self.weight_at_stop.clone())
            .col("weight_at_start", self.weight_at_start.clone())
            .col("censored", self.censored.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl Fitted for IpcwWeights {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.weight_at_stop.len();
        Glance::new(n, n).with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }

    fn to_table(&self) -> Table<'static> {
        Self::to_table(self)
    }
}

impl fmt::Display for IpcwWeights {
    /// The number of rows, of censoring events, and the range of the
    /// weights.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (lo, hi) = self
            .weight_at_stop
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &w| {
                (lo.min(w), hi.max(w))
            });
        write!(
            f,
            "Censoring weights of {} rows, {} censored, weights from {lo:.4} to {hi:.4}",
            self.weight_at_stop.len(),
            self.censored.iter().filter(|&&c| c).count()
        )?;
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl Default for IpcwOptions {
    fn default() -> Self {
        Self {
            stabilisation: Stabilisation::None,
            ties: CoxTies::Efron,
            timefix: TimeFix::default(),
            policy: FitPolicy::strict(),
        }
    }
}

/// The censoring weights of every row.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct IpcwWeights {
    pub(crate) weight_at_stop: Vec<f64>,
    pub(crate) weight_at_start: Vec<f64>,
    pub(crate) censored: Vec<bool>,
    pub(crate) coefficients: Option<Vec<Option<f64>>>,
    pub(crate) diagnostics: Diagnostics,
    /// The source row of each row, when rows with a null were left out.
    rows: Option<Vec<usize>>,
}

impl IpcwWeights {
    /// `1 / G(stop-)` of each row, stabilised when asked.
    #[must_use]
    pub fn weight_at_stop(&self) -> &[f64] {
        &self.weight_at_stop
    }

    /// `1 / G(start)` of each row, stabilised when asked.
    #[must_use]
    pub fn weight_at_start(&self) -> &[f64] {
        &self.weight_at_start
    }

    /// Whether each row is a censoring event.
    #[must_use]
    pub fn censored(&self) -> &[bool] {
        &self.censored
    }

    /// The coefficients of the Cox model of censoring, `None` for the
    /// Kaplan-Meier model and for an aliased column.
    #[must_use]
    pub fn estimates(&self) -> Option<&[Option<f64>]> {
        self.coefficients.as_deref()
    }
}

/// What the variance of an outcome that uses the weights needs besides the
/// weights.
pub(super) struct Parts<'a> {
    /// The stops and starts of the censoring process, with the tie rule applied.
    pub stop: Vec<f64>,
    pub start: Option<Vec<f64>>,
    pub censored: Vec<bool>,
    /// The dense stratum of each row, and the number of strata.
    pub group: Vec<usize>,
    pub n_groups: usize,
    /// The design of the Cox model, its coefficients and covariance, `None` for
    /// the Kaplan-Meier model.
    pub x: Option<MatRef<'a, f64>>,
    pub coefficients: Option<Vec<Option<f64>>>,
    pub covariance: Option<Covariance>,
    pub ties: CoxTies,
    pub stabilise: bool,
    /// The first start of the subject of each row.
    pub entry: Vec<f64>,
    /// The rows in the order of their subject and stop, the rows of a subject
    /// next to each other, and the subject of each row.
    pub order: Vec<usize>,
    pub subject: Vec<usize>,
}

pub(super) fn fit_parts<'a>(
    data: &SurvData<'_>,
    model: CensoringModel<'a>,
    opts: &IpcwOptions,
) -> Result<(IpcwWeights, Parts<'a>)> {
    let surv = data.followup();
    let n = data.n_rows();
    let fixed = {
        let mut builder =
            SurvBuf::builder(surv.stop().to_vec(), surv.status().to_vec()).n_codes(surv.n_codes());
        if let Some(s) = surv.start() {
            builder = builder.entry(s.to_vec());
        }
        builder.build()?
    };
    let fixed = fixed.as_data().with_timefix(opts.timefix)?;
    let (start, stop) = (
        fixed.followup().start().map(<[f64]>::to_vec),
        fixed.followup().stop().to_vec(),
    );
    let status = surv.status();

    // The censoring events.
    let mut censored: Vec<bool> = status.iter().map(|&s| s == 0).collect();
    let id = data.id();
    if let Some(id) = id {
        let mut last = vec![(f64::NEG_INFINITY, usize::MAX, 0u32); data.n_ids()];
        for r in 0..n {
            let slot = &mut last[id[r] as usize];
            match stop[r].total_cmp(&slot.0) {
                std::cmp::Ordering::Greater => *slot = (stop[r], r, 1),
                std::cmp::Ordering::Equal => slot.2 += 1,
                std::cmp::Ordering::Less => {}
            }
        }
        if let Some(bad) = last.iter().find(|l| l.2 > 1) {
            return Err(Error::inconsistent(format!(
                "id: row {} has the same stop as another row of its subject",
                bad.1
            )));
        }
        for r in 0..n {
            censored[r] = censored[r] && last[id[r] as usize].1 == r;
        }
    }

    // The data of the censoring process, with the times as fixed.
    let flipped: Vec<i32> = censored.iter().map(|&c| i32::from(c)).collect();
    let mut builder = SurvBuf::builder(stop.clone(), flipped);
    if let Some(s) = &start {
        builder = builder.entry(s.clone());
    }
    if let Some(w) = data.weight() {
        builder = builder.weights(w.to_vec());
    }
    if let Some(s) = data.stratum() {
        builder = builder.strata(s.to_vec());
    }
    let buf = builder.build()?;
    let process = buf.as_data();
    let n_groups = data.n_strata().max(1);
    let group_of = |r: usize| data.stratum().map_or(0, |s| s[r] as usize);
    let label = |g: usize| data.stratum_levels().map_or(0, |l| l.code(g).unwrap_or(0));

    // The Kaplan-Meier censoring survival of each stratum, on the log scale.
    let km = survfit::by_strata(
        &process,
        &Survfit::engine()
            .timefix(TimeFix::Exact)
            .conf_type(survfit::ConfType::None),
    )?;
    let km_steps: Vec<Steps> = (0..n_groups)
        .map(|g| {
            km.group(label(g)).map_or(
                Steps {
                    time: Vec::new(),
                    first: 0.0,
                    value: Vec::new(),
                },
                |c| {
                    let mut value = vec![0.0; c.surv.len()];
                    math::ln_into(&c.surv, &mut value);
                    Steps {
                        time: c.time.clone(),
                        first: 0.0,
                        value,
                    }
                },
            )
        })
        .collect();

    // The cumulative hazard of the censoring model along each row, the part
    // of the earlier rows of the subject and the part of the row up to a time.
    let mut coefficients = None;
    let mut covariance = None;
    let mut diagnostics = Diagnostics::default();
    let mut risk = vec![1.0; n];
    let mut baseline: Vec<Steps> = Vec::new();
    if let CensoringModel::Cox { x } = model {
        if x.nrows() != n {
            return Err(Error::from(InputError::Length {
                what: "x",
                expected: n,
                found: x.nrows(),
            }));
        }
        let cox_opts = Cox::engine().ties(opts.ties).timefix(TimeFix::Exact);
        let model_fit = cox_fit(&process, x, &cox_opts)?;
        let names = Coefficients::positional_names(x.ncols());
        diagnostics = diagnostics_of(&model_fit, *cox_opts.get_max_iterations(), &names);
        let zero = vec![0.0; x.ncols()];
        let base = basehaz(
            &FittedModel::trusted(&process, x, &model_fit, cox_opts.clone()),
            &BaselineOptions {
                centring: Centring::Given(zero.clone()),
                hazard: None,
                variance: CoxVariance::Model,
            },
        )?;
        for r in 0..n {
            let eta: f64 = (0..x.ncols())
                .map(|j| x[(r, j)] * model_fit.coefficients[j].unwrap_or(0.0))
                .sum();
            risk[r] = math::exp(eta);
        }
        baseline = (0..n_groups)
            .map(|g| {
                base.strata.get(g).map_or(
                    Steps {
                        time: Vec::new(),
                        first: 0.0,
                        value: Vec::new(),
                    },
                    |s| Steps {
                        time: s.time.clone(),
                        first: 0.0,
                        value: s.cumulative_hazard.clone(),
                    },
                )
            })
            .collect();
        coefficients = Some(model_fit.coefficients.clone());
        covariance = Some(model_fit.covariance.clone());
    }
    let cox_model = matches!(model, CensoringModel::Cox { .. });

    // Entry of each subject and the hazard accumulated over earlier rows.
    let mut order: Vec<usize> = (0..n).collect();
    if let Some(id) = id {
        order.sort_by(|&a, &b| id[a].cmp(&id[b]).then(stop[a].total_cmp(&stop[b])));
    }
    let mut prior = vec![0.0; n];
    let mut entry = vec![0.0; n];
    {
        let mut previous: Option<usize> = None;
        let mut carried = 0.0;
        let mut first_start = 0.0;
        for &r in &order {
            let g = group_of(r);
            let same = id.is_some_and(|id| previous.is_some_and(|q| id[q] == id[r]));
            if same && cox_model {
                let q = previous.unwrap_or(r);
                let h = &baseline[g];
                carried += risk[q] * (h.at(stop[q]) - h.at(start.as_ref().map_or(0.0, |s| s[q])));
            } else if !same {
                carried = 0.0;
                first_start = start.as_ref().map_or(0.0, |s| s[r]);
            }
            if cox_model {
                prior[r] = carried;
            }
            entry[r] = first_start;
            previous = Some(r);
        }
    }

    let mut weight_at_stop = vec![0.0; n];
    let mut weight_at_start = vec![0.0; n];
    for r in 0..n {
        let g = group_of(r);
        let s = start.as_ref().map_or(0.0, |s| s[r]);
        let (lambda_stop, lambda_start) = if cox_model {
            let h = &baseline[g];
            (prior[r] + risk[r] * (h.before(stop[r]) - h.at(s)), prior[r])
        } else {
            let k = &km_steps[g];
            (
                -(k.before(stop[r]) - k.at(entry[r])),
                -(k.at(s) - k.at(entry[r])),
            )
        };
        let (num_stop, num_start) = if opts.stabilisation == Stabilisation::Marginal {
            let k = &km_steps[g];
            (
                -(k.before(stop[r]) - k.at(entry[r])),
                -(k.at(s) - k.at(entry[r])),
            )
        } else {
            (0.0, 0.0)
        };
        let (ws, w0) = (
            math::exp(lambda_stop - num_stop),
            math::exp(lambda_start - num_start),
        );
        if !(ws.is_finite() && w0.is_finite()) {
            return Err(Error::no_information(format!(
                "the censoring survival is 0 before row {r}, so its weight is infinite"
            )));
        }
        weight_at_stop[r] = ws;
        weight_at_start[r] = w0;
    }
    let cox_x = match model {
        CensoringModel::Cox { x } => Some(x),
        CensoringModel::KaplanMeier => None,
    };
    let parts = Parts {
        stop,
        start,
        censored: censored.clone(),
        group: (0..n).map(group_of).collect(),
        n_groups,
        x: cox_x,
        coefficients: coefficients.clone(),
        covariance,
        ties: opts.ties,
        stabilise: opts.stabilisation == Stabilisation::Marginal,
        entry,
        subject: (0..n).map(|r| id.map_or(r, |id| id[r] as usize)).collect(),
        order,
    };
    Ok((
        IpcwWeights {
            weight_at_stop,
            weight_at_start,
            censored,
            coefficients,
            diagnostics: {
                let accepted = diagnostics.accepted().with_policy(opts.policy);
                diagnostics.with_accepted(accepted)
            },
            rows: None,
        },
        parts,
    ))
}
