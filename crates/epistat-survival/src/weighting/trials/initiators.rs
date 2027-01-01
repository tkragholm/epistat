//! The specification of sequential trial emulation on a long person-period
//! table, R's `TrialEmulation::initiators`.
//!
//! [`Initiators::fit`] reads one row per person and period, starts a trial
//! at every eligible row, weights the rows by the inverse probability of
//! following the protocol (and of remaining uncensored), and fits the
//! weighted logistic outcome model of the stacked trials with its
//! covariance clustered by person. The trials are not built: the outcome
//! model reads them as spans of the person-period rows, as
//! [`TrialDesign`] does. See the [module documentation](super) for the
//! weights and the model.

use core::fmt;

use epistat_core::curve::{CurveRow, Measure};
use epistat_core::{
    Coefficients, Curve, Diagnostics, EffectScale, FitError, FitPolicy, Fitted, Glance, Level,
    Missing, Table, Tidy, VarianceKind,
};
use epistat_linalg::Mat;
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_stats::weighted::WeightSummary;

use super::{
    Msm, PersonPeriod, Population, ProtocolPanel, RowWeights, TrialDesign, TrialSpans,
    TrialWeightFit, WeightModel, WeightRows, censoring_weights, cumulative_incidence, fit_msm,
    protocol_rows, switch_weights,
};
use crate::bind::{self, Kept};
use crate::error::{Error, Result};
use crate::weighting::panel::{LongPanel, binary};

/// The analysis of the trials, R's `estimand_type`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum TrialEstimand {
    /// Intention to treat, R's `"ITT"`: a person is followed in each trial
    /// to the outcome or the last row, and the rows are not weighted.
    Itt,
    /// Per protocol, R's `"PP"`: the follow-up in a trial ends before the
    /// first switch of treatment, and the rows are weighted by the inverse
    /// probability of not switching, and of remaining uncensored when a
    /// censoring column is given.
    PerProtocol,
}

/// How a time enters the outcome model, R's `include_followup_time` and
/// `include_trial_period` formulas.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum TimeTrend {
    /// Not at all, R's `~0`.
    None,
    /// As a linear term, R's `~t`.
    Linear,
    /// As a linear and a squared term, $t$ and $t^2$.
    Quadratic,
}

impl TimeTrend {
    /// The number of columns the time takes in the design.
    pub(crate) const fn columns(self) -> usize {
        match self {
            Self::None => 0,
            Self::Linear => 1,
            Self::Quadratic => 2,
        }
    }

    /// Writes the columns of time `t` at the start of `out`.
    pub(crate) fn write(self, t: f64, out: &mut [f64]) {
        if self.columns() >= 1 {
            out[0] = t;
        }
        if self.columns() == 2 {
            out[1] = t * t;
        }
    }

    /// The names of the columns of the time `name`, as R prints them.
    pub(crate) fn names(self, name: &str) -> Vec<String> {
        [name.to_owned(), format!("I({name}^2)")]
            .into_iter()
            .take(self.columns())
            .collect()
    }

    /// Writes the columns of time `t` times `by` at the start of `out`, the
    /// terms of the time interacted with an indicator that is `by`.
    pub(crate) fn write_times(self, t: f64, by: f64, out: &mut [f64]) {
        self.write(t, out);
        for v in &mut out[..self.columns()] {
            *v *= by;
        }
    }
}

epistat_core::spec! {
    /// Sequential trials of treatment initiators on a long person-period
    /// table, R's `TrialEmulation::initiators(data, id, period, treatment,
    /// outcome, eligible, estimand_type, outcome_cov, switch_n_cov,
    /// switch_d_cov, cense, cense_n_cov, cense_d_cov, pool_cense,
    /// include_followup_time, include_trial_period, first_period,
    /// last_period)`.
    ///
    /// The table has one row per person and period, the rows of a person
    /// next to each other in increasing period. A trial starts at every row
    /// in which the person is eligible, between the first and the last
    /// period when they are set, assigned the treatment of that row, and
    /// follows the person from there; the rows before a person's first
    /// eligible row and after the first outcome are not used. The outcome
    /// model is a logistic model of the outcome on the assigned treatment,
    /// the trial period, the follow-up time, the follow-up time by the
    /// assigned treatment when [`interaction`](Self::interaction) sets it,
    /// and the outcome covariates at the start of the trial, in that order,
    /// weighted per protocol, with the covariance
    /// clustered by person (`sandwich::vcovCL` as `TrialEmulation` calls
    /// it). The models of the weights have an intercept and the terms
    /// given; an unset model is the intercept alone, R's `~1`.
    ///
    /// [`fit`](Self::fit) gives an [`InitiatorsFit`], refused with the fit
    /// inside when the outcome model did not converge and `policy` does not
    /// accept it. A model of the weights that did not converge fails the
    /// fit unless `nuisance_policy` accepts it.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Initiators {
        required {
            /// The column of the person.
            id / get_id: String as into, r "id";
            /// The column of the period, whole numbers.
            period / get_period: String as into, r "period";
            /// The binary column of the treatment in the period.
            treatment / get_treatment: String as into, r "treatment";
            /// The binary column of the outcome in the period.
            outcome / get_outcome: String as into, r "outcome";
            /// The binary column of eligibility for a trial that starts in
            /// the period.
            eligible / get_eligible: String as into, r "eligible";
        }
        optional {
            /// Intention to treat or per protocol.
            estimand_type / get_estimand_type: TrialEstimand = TrialEstimand::Itt, r "estimand_type";
            /// The covariates of the outcome model, read at the start of each
            /// trial.
            outcome_cov / get_outcome_cov: Terms as into = Terms::new(), r "outcome_cov";
            /// How the follow-up time enters the outcome model.
            include_followup_time / get_include_followup_time: TimeTrend = TimeTrend::Quadratic, r "include_followup_time";
            /// How the period of the start of the trial enters the outcome
            /// model.
            include_trial_period / get_include_trial_period: TimeTrend = TimeTrend::Quadratic, r "include_trial_period";
            /// The terms of the follow-up time interacted with the assigned
            /// treatment, R's `assigned_treatment:followup_time` in
            /// `include_followup_time`, so that the effect may change over
            /// follow-up; none by default.
            interaction / get_interaction: TimeTrend = TimeTrend::None, r "include_followup_time";
            /// Whether the censoring models are fitted by the previous
            /// treatment or on all rows; both models alike.
            pool_cense / get_pool_cense: TrialWeightFit = TrialWeightFit::ByPreviousTreatment, r "pool_cense";
            /// What the outcome model accepts of a fit it flags.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What the models of the weights accept of a fit they flag.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the intervals of the cumulative incidence.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The terms of the numerator model of the switch weights, per
            /// protocol.
            switch_n_cov / get_switch_n_cov: Terms as into, r "switch_n_cov";
            /// The terms of the denominator model of the switch weights, per
            /// protocol.
            switch_d_cov / get_switch_d_cov: Terms as into, r "switch_d_cov";
            /// The binary column of censoring in the period, for censoring
            /// weights per protocol.
            cense / get_cense: String as into, r "cense";
            /// The terms of the numerator model of the censoring weights.
            cense_n_cov / get_cense_n_cov: Terms as into, r "cense_n_cov";
            /// The terms of the denominator model of the censoring weights.
            cense_d_cov / get_cense_d_cov: Terms as into, r "cense_d_cov";
            /// The first period in which a trial starts; the first period of
            /// the data when not set.
            first_period / get_first_period: i64, r "first_period";
            /// The last period in which a trial starts; the last period of
            /// the data when not set.
            last_period / get_last_period: i64, r "last_period";
        }
    }
}

/// The trials of every person as spans of the rows: each eligible row of the
/// rows used whose period lies in `periods` starts one, which runs to the
/// outcome or the last row of the person, or per protocol to the row before
/// the first switch of treatment after its start.
fn trial_spans(
    panel: &LongPanel,
    eligible: &[bool],
    per_protocol: bool,
    periods: &core::ops::RangeInclusive<i64>,
) -> (Vec<usize>, Vec<usize>) {
    let (mut start, mut end) = (Vec::new(), Vec::new());
    for person in panel.person_starts().windows(2) {
        let (a, b) = (person[0], person[1]);
        let Some(first) = (a..b).find(|&i| eligible[i]) else {
            continue;
        };
        let stop = (first..b).find(|&i| panel.outcome[i]).map_or(b, |i| i + 1);
        // The first switch after each row of the rows used, `stop` for none.
        let mut next = vec![stop; stop - first];
        let mut after = stop;
        for i in (first..stop).rev() {
            next[i - first] = after;
            if i > first && panel.treatment[i] != panel.treatment[i - 1] {
                after = i;
            }
        }
        for s in (first..stop).filter(|&s| eligible[s] && periods.contains(&panel.period[s])) {
            start.push(s);
            end.push(if per_protocol { next[s - first] } else { stop });
        }
    }
    (start, end)
}

/// The summary of the weight of every row of the trials `start[k]..end[k]`:
/// the product of the row weights after the trial's first row through the
/// row, as the outcome model takes it.
fn trial_weight_summary(
    panel: &LongPanel,
    row_weight: &[f64],
    start: &[usize],
    end: &[usize],
) -> Option<WeightSummary> {
    let mut cumulative = vec![0.0; row_weight.len()];
    for person in panel.person_starts().windows(2) {
        let mut product = 1.0;
        for i in person[0]..person[1] {
            product *= row_weight[i];
            cumulative[i] = product;
        }
    }
    WeightSummary::new(
        start
            .iter()
            .zip(end)
            .flat_map(|(&a, &b)| (a..b).map(move |r| (a, r)))
            .map(|(a, r)| cumulative[r] / cumulative[a]),
    )
}

/// How the times enter the outcome model: the trial period, the follow-up
/// time, and the follow-up time by the assigned treatment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TimeTerms {
    trial: TimeTrend,
    follow: TimeTrend,
    interaction: TimeTrend,
}

impl TimeTerms {
    /// The number of columns the times take in the design.
    const fn columns(self) -> usize {
        self.trial.columns() + self.follow.columns() + self.interaction.columns()
    }
}

/// Writes the design of the outcome model into `out`: the intercept, the
/// assigned treatment, the trial period, the follow-up time, the follow-up
/// time by the assigned treatment and the baseline covariates.
#[expect(
    clippy::cast_precision_loss,
    reason = "periods and follow-up times are small whole numbers"
)]
fn write_row(
    terms: TimeTerms,
    assigned: bool,
    trial_period: i64,
    followup: i64,
    baseline: impl Iterator<Item = f64>,
    out: &mut [f64],
) {
    let a = f64::from(u8::from(assigned));
    out[0] = 1.0;
    out[1] = a;
    let mut at = 2;
    terms.trial.write(trial_period as f64, &mut out[at..]);
    at += terms.trial.columns();
    terms.follow.write(followup as f64, &mut out[at..]);
    at += terms.follow.columns();
    terms
        .interaction
        .write_times(followup as f64, a, &mut out[at..]);
    at += terms.interaction.columns();
    for (slot, v) in out[at..].iter_mut().zip(baseline) {
        *slot = v;
    }
}

impl Initiators {
    /// The sequential trials of `data` and their outcome model.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the outcome model did not
    /// converge and `policy` does not accept it. [`FitError::Failed`] for a
    /// column that is missing, of the wrong kind or null; rows of a person
    /// that are not next to each other in increasing period; switch or
    /// censoring settings in an intention-to-treat analysis and censoring
    /// terms without `cense`; no eligible row; a model of the weights that
    /// did not converge when `nuisance_policy` does not accept it; and the
    /// errors of [`switch_weights`], [`censoring_weights`] and [`fit_msm`].
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<InitiatorsFit, FitError<InitiatorsFit, Error>> {
        let per_protocol = *self.get_estimand_type() == TrialEstimand::PerProtocol;
        if !per_protocol {
            for (what, set) in [
                ("switch_n_cov", self.get_switch_n_cov().is_some()),
                ("switch_d_cov", self.get_switch_d_cov().is_some()),
                ("cense", self.get_cense().is_some()),
            ] {
                if set {
                    return Err(Error::unsupported(
                        what,
                        format!(
                            "{what} sets a model of the weights, which an intention-to-treat \
                             analysis does not fit; use TrialEstimand::PerProtocol"
                        ),
                    )
                    .into());
                }
            }
        }
        if self.get_cense().is_none()
            && (self.get_cense_n_cov().is_some() || self.get_cense_d_cov().is_some())
        {
            return Err(Error::options(
                "cense_n_cov, cense_d_cov: the censoring models need the cense column",
            )
            .into());
        }
        let mut columns: Vec<&str> = vec![
            self.get_id(),
            self.get_period(),
            self.get_treatment(),
            self.get_outcome(),
            self.get_eligible(),
        ];
        columns.extend(self.get_cense().map(String::as_str));
        columns.extend(self.get_outcome_cov().columns());
        for terms in [
            self.get_switch_n_cov(),
            self.get_switch_d_cov(),
            self.get_cense_n_cov(),
            self.get_cense_d_cov(),
        ]
        .into_iter()
        .flatten()
        {
            columns.extend(terms.columns());
        }
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let long = LongPanel::read(
            table,
            self.get_id(),
            self.get_period(),
            self.get_treatment(),
            self.get_outcome(),
        )?;
        let panel = long.panel()?;
        let eligible = binary(table, "eligible", self.get_eligible())?;
        let n = table.n_rows();
        let chosen = protocol_rows(&ProtocolPanel {
            panel,
            treatment: &long.treatment,
            eligible: &eligible,
            outcome: &long.outcome,
        })?;
        let person_period = PersonPeriod {
            panel,
            treatment: &long.treatment,
            previous: &chosen.previous,
        };
        let (switch, censoring, row_weight) = if per_protocol {
            let rows = WeightRows {
                fitted: Some(&chosen.fitted),
                case_weight: None,
                policy: *self.get_nuisance_policy(),
            };
            let intercept_only = Terms::new();
            let design = |terms: Option<&Terms>| {
                Design::build(terms.unwrap_or(&intercept_only), table, Intercept::Included)
                    .map_err(Error::from)
            };
            let (numerator, denominator) = (
                design(self.get_switch_n_cov())?,
                design(self.get_switch_d_cov())?,
            );
            let switch = switch_weights(
                &person_period,
                &WeightModel {
                    numerator: numerator.x(),
                    denominator: denominator.x(),
                },
                &rows,
            )?;
            let mut weight = switch.weight.clone();
            let censoring = match self.get_cense() {
                Some(column) => {
                    let censored = binary(table, "cense", column)?;
                    let (numerator, denominator) = (
                        design(self.get_cense_n_cov())?,
                        design(self.get_cense_d_cov())?,
                    );
                    let weights = censoring_weights(
                        &person_period,
                        &censored,
                        &WeightModel {
                            numerator: numerator.x(),
                            denominator: denominator.x(),
                        },
                        *self.get_pool_cense(),
                        &rows,
                    )?;
                    for (w, c) in weight.iter_mut().zip(&weights.weight) {
                        *w *= c;
                    }
                    Some(weights)
                }
                None => None,
            };
            (Some(switch), censoring, weight)
        } else {
            (None, None, vec![1.0; n])
        };
        let periods = self.get_first_period().copied().unwrap_or(i64::MIN)
            ..=self.get_last_period().copied().unwrap_or(i64::MAX);
        if periods.is_empty() {
            return Err(
                Error::options("first_period, last_period: the first is after the last").into(),
            );
        }
        let (start, end) = trial_spans(&long, &eligible, per_protocol, &periods);
        if start.is_empty() {
            return Err(Error::no_information(
                "eligible: no row starts a trial between the first and the last period",
            )
            .into());
        }
        let baseline = if self.get_outcome_cov().is_empty() {
            None
        } else {
            Some(
                Design::build(self.get_outcome_cov(), table, Intercept::Absorbed)
                    .map_err(Error::from)?,
            )
        };
        let q = baseline.as_ref().map_or(0, Design::ncols);
        let weights = trial_weight_summary(&long, &row_weight, &start, &end);
        let terms = TimeTerms {
            trial: *self.get_include_trial_period(),
            follow: *self.get_include_followup_time(),
            interaction: *self.get_interaction(),
        };
        let columns = 2 + terms.columns() + q;
        let period = &long.period;
        let treatment = &long.treatment;
        let fill = |first: usize, row: usize, out: &mut [f64]| {
            let covariates = baseline
                .as_ref()
                .map(epistat_linalg::design::Design::x)
                .into_iter()
                .flat_map(|x| (0..q).map(move |j| x[(first, j)]));
            write_row(
                terms,
                treatment[first],
                period[first],
                period[row] - period[first],
                covariates,
                out,
            );
        };
        let result = fit_msm(
            TrialDesign {
                data: person_period,
                row_weight: &row_weight,
                trials: TrialSpans {
                    start: &start,
                    end: &end,
                },
                outcome: &long.outcome,
                columns,
                design: &fill,
            },
            *self.get_policy(),
        );
        let mut names = vec!["(Intercept)".to_owned(), "assigned_treatment".to_owned()];
        names.extend(terms.trial.names("trial_period"));
        names.extend(terms.follow.names("followup_time"));
        names.extend(
            terms
                .interaction
                .names("followup_time")
                .into_iter()
                .map(|name| format!("assigned_treatment:{name}")),
        );
        if let Some(b) = &baseline {
            names.extend(b.names().iter().cloned());
        }
        let population = TrialStarts {
            trial_period: start.iter().map(|&s| period[s]).collect(),
            baseline: Mat::from_fn(start.len(), q, |k, j| {
                baseline.as_ref().map_or(0.0, |b| b.x()[(start[k], j)])
            }),
        };
        bind::finish(result, |msm| {
            let mut diagnostics = msm.diagnostics.clone();
            kept.record(&mut diagnostics);
            Ok(InitiatorsFit {
                msm,
                names,
                estimand: *self.get_estimand_type(),
                terms,
                switch,
                censoring,
                weights,
                population,
                level: *self.get_level(),
                n_rows: data.n_rows(),
                diagnostics,
            })
        })
    }
}

/// The trial starts, the population whose cumulative incidence
/// [`InitiatorsFit::cumulative_incidence`] gives, as R's `predict` takes it
/// by default.
#[derive(Clone, Debug, PartialEq)]
struct TrialStarts {
    trial_period: Vec<i64>,
    baseline: Mat<f64>,
}

/// Sequential trials and their outcome model, made by [`Initiators`].
#[derive(Clone, Debug, PartialEq)]
pub struct InitiatorsFit {
    msm: Msm,
    names: Vec<String>,
    estimand: TrialEstimand,
    terms: TimeTerms,
    switch: Option<RowWeights>,
    censoring: Option<RowWeights>,
    weights: Option<WeightSummary>,
    population: TrialStarts,
    level: Level,
    n_rows: usize,
    diagnostics: Diagnostics,
}

impl InitiatorsFit {
    /// The outcome model: its coefficients, in the order of
    /// [`names`](Self::names), and its covariance clustered by person.
    #[must_use]
    pub const fn msm(&self) -> &Msm {
        &self.msm
    }

    /// The name of each coefficient of the outcome model, as R prints them.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The switch weights of each person-period row and their models, per
    /// protocol.
    #[must_use]
    pub const fn switch_weights(&self) -> Option<&RowWeights> {
        self.switch.as_ref()
    }

    /// The censoring weights of each person-period row and their models,
    /// when a censoring column was given.
    #[must_use]
    pub const fn censoring_weights(&self) -> Option<&RowWeights> {
        self.censoring.as_ref()
    }

    /// The summary of the weights of the rows of the trials in the outcome
    /// model, each the product of the switch and censoring weights from the
    /// start of its trial through the row; all 1 for intention to treat
    /// without censoring weights.
    #[must_use]
    pub const fn weight_summary(&self) -> Option<&WeightSummary> {
        self.weights.as_ref()
    }

    /// The number of trials, one per eligible row used.
    #[must_use]
    pub fn n_trials(&self) -> usize {
        self.population.trial_period.len()
    }

    /// The cumulative incidence under each assigned treatment at the
    /// follow-up times `0` to `predict_times - 1`, R's `predict(fit,
    /// predict_times = 0:(predict_times - 1))`: the mean over the trial
    /// starts of one minus the product of the probabilities of no event,
    /// one series per assigned treatment, with the delta-method standard
    /// error and normal limits at the specification's level. The memory is
    /// one design row and the sums of each time.
    ///
    /// # Errors
    ///
    /// For `predict_times` of 0, and the errors of
    /// [`cumulative_incidence`](crate::engine::weighting::trials::cumulative_incidence).
    #[expect(
        clippy::cast_precision_loss,
        reason = "follow-up times are small whole numbers"
    )]
    pub fn cumulative_incidence(&self, predict_times: usize) -> Result<Curve> {
        if predict_times == 0 {
            return Err(Error::options("predict_times: at least one time is needed"));
        }
        let z = epistat_stats::dist::normal::quantile(self.level.upper_probability());
        let mut curve = Curve::builder(Measure::CumulativeIncidence, self.level);
        let last = (predict_times - 1) as f64;
        for assigned in [false, true] {
            let population = &self.population;
            let design = |k: usize, t: usize, out: &mut [f64]| {
                let followup = i64::try_from(t).unwrap_or(i64::MAX);
                let baseline =
                    (0..population.baseline.ncols()).map(|j| population.baseline[(k, j)]);
                write_row(
                    self.terms,
                    assigned,
                    population.trial_period[k],
                    followup,
                    baseline,
                    out,
                );
            };
            let risk = cumulative_incidence(
                &self.msm,
                &Population::Rows {
                    rows: self.n_trials(),
                    times: predict_times,
                    design: &design,
                },
            )?;
            let label = format!("assigned_treatment {}", u8::from(assigned));
            curve.series(&label, "outcome", 0.0, last)?;
            for (t, (&r, &se)) in risk.risk().iter().zip(risk.se()).enumerate() {
                let (lower, upper) = se.map_or((None, None), |se| {
                    (Some((r - z * se).max(0.0)), Some((r + z * se).min(1.0)))
                });
                curve.row(
                    CurveRow::new(t as f64, r)
                        .with_se(se)
                        .with_interval(lower, upper),
                )?;
            }
        }
        Ok(curve.build()?)
    }
}

impl Fitted for InitiatorsFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.msm.n_rows())
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }

    fn to_table(&self) -> Table<'static> {
        self.tidy_table()
    }
}

impl Tidy for InitiatorsFit {
    /// The log odds ratios of the outcome model. It has one covariance,
    /// clustered by person, which every kind gives.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let estimates: Vec<Option<f64>> = self.msm.estimates().iter().map(|&v| Some(v)).collect();
        Ok(epistat_stats::coefficients(
            self.names.clone(),
            &estimates,
            self.msm.covariance().clone(),
            level,
            variance,
            EffectScale::LogOddsRatio,
            None,
        )?)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl fmt::Display for InitiatorsFit {
    /// The analysis, the counts and the coefficients with their standard
    /// errors.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let analysis = match self.estimand {
            TrialEstimand::Itt => "intention to treat",
            TrialEstimand::PerProtocol => "per protocol",
        };
        write!(
            f,
            "Sequential trials, {analysis}: {} trials, {} rows, {} persons",
            self.n_trials(),
            self.msm.n_rows(),
            self.msm.n_persons()
        )?;
        for ((name, b), se) in self
            .names
            .iter()
            .zip(self.msm.estimates())
            .zip(self.msm.se())
        {
            match se {
                Some(se) => write!(f, "\n  {name}: {b:.4} (se {se:.4})")?,
                None => write!(f, "\n  {name}: {b:.4}")?,
            }
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}
