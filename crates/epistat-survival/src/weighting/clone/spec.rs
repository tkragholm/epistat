//! The specification of the clone-censor-weight analysis on a long
//! person-period table.

use core::fmt;

use epistat_core::curve::{CurveRow, Measure};
use epistat_core::role::Role;
use epistat_core::{
    Coefficients, Curve, Diagnostics, EffectScale, FitError, FitPolicy, Fitted, Glance, Level,
    Missing, Table, Tidy, VarianceKind,
};
use epistat_linalg::Mat;
use epistat_linalg::design::{Design, Intercept, Terms};

use super::{
    CloneDesign, CloneInput, Cloned, DeviationDesign, DeviationModel, DeviationWeights, Strategy,
    clone_censor, deviation_weights,
};
use crate::bind::{self, Kept};
use crate::error::{Error, Result};
use crate::weighting::panel::LongPanel;
use crate::weighting::trials::{Msm, Population, TimeTrend, cumulative_incidence, fit_msm};

epistat_core::spec! {
    /// The clone-censor-weight analysis of treatment strategies on a long
    /// person-period table: every person cloned under every strategy, each
    /// clone censored at its first deviation, the clones weighted by pooled
    /// logistic models of the deviation, and the weighted pooled logistic
    /// outcome model with its covariance clustered by person.
    ///
    /// The table has one row per person and period, the rows of a person
    /// next to each other and numbered 0, 1, 2, ... from time zero. The
    /// models of the deviation have an intercept and the terms given, one
    /// fit per strategy on its rows at risk; add the period to the terms
    /// (as a numeric term) for a model of the time, and give each strategy
    /// terms of its own with [`strategy_terms`](Self::strategy_terms) when
    /// its deviation follows other rules. The outcome model has an
    /// intercept, an indicator of each strategy after the first, the
    /// follow-up time, the follow-up time by each of those indicators when
    /// [`interaction`](Self::interaction) sets it, and the outcome terms
    /// read at time zero, in that order. See the
    /// [module documentation](super).
    ///
    /// [`fit`](Self::fit) gives a [`CloneCensorWeightFit`], refused with the
    /// fit inside when the outcome model did not converge and `policy` does
    /// not accept it. A model of the deviation that did not converge fails
    /// the fit unless `nuisance_policy` accepts it.
    #[derive(Clone, Debug, PartialEq)]
    pub struct CloneCensorWeight {
        required {
            /// The column of the person.
            id / get_id: String as into, r _;
            /// The column of the period, whole numbers from 0.
            period / get_period: String as into, r _;
            /// The binary column of the treatment at the start of the
            /// period.
            treatment / get_treatment: String as into, r _;
            /// The binary column of the outcome in the period.
            outcome / get_outcome: String as into, r _;
            /// The strategies, one clone of every person each.
            strategies / get_strategies: Vec<Strategy> as list, r _;
        }
        optional {
            /// The terms of the denominator model of the deviation.
            denominator_terms / get_denominator_terms: Terms as into = Terms::new(), r _;
            /// The covariates of the outcome model, read at time zero.
            outcome_terms / get_outcome_terms: Terms as into = Terms::new(), r _;
            /// How the follow-up time enters the outcome model.
            include_followup_time / get_include_followup_time: TimeTrend = TimeTrend::Quadratic, r _;
            /// The terms of the follow-up time interacted with the indicator
            /// of each strategy after the first, so that the effect may
            /// change over follow-up; none by default.
            interaction / get_interaction: TimeTrend = TimeTrend::None, r _;
            /// What the outcome model accepts of a fit it flags.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What the models of the deviation accept of a fit they flag.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the intervals of the cumulative incidence.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The terms of the numerator model of the deviation, for
            /// stabilised weights.
            numerator_terms / get_numerator_terms: Terms as into, r _;
            /// The numeric columns the triggers of dynamic strategies read,
            /// a trigger's covariate being a position in this list.
            triggers / get_triggers: Vec<String> as list, r _;
            /// The terms of the denominator model of the deviation of each
            /// strategy, one per strategy in their order, in place of
            /// [`denominator_terms`](Self::denominator_terms): a term that
            /// is constant on a strategy's rows at risk, such as the
            /// treatment of the period before under never treating, is
            /// left out of that strategy's terms.
            strategy_terms / get_strategy_terms: Vec<Terms> as list, r _;
        }
    }
}

/// Writes the design of the outcome model into `out`: the intercept, an
/// indicator of each strategy after the first, the follow-up time, the
/// follow-up time by each indicator and the baseline covariates.
#[expect(
    clippy::cast_precision_loss,
    reason = "follow-up times are small whole numbers"
)]
fn write_row(
    strategies: usize,
    (follow, interaction): (TimeTrend, TimeTrend),
    arm: usize,
    followup: i64,
    baseline: impl Iterator<Item = f64>,
    out: &mut [f64],
) {
    out[0] = 1.0;
    for (k, value) in out[..strategies].iter_mut().enumerate().skip(1) {
        *value = f64::from(u8::from(arm == k));
    }
    let mut at = strategies;
    follow.write(followup as f64, &mut out[at..]);
    at += follow.columns();
    for k in 1..strategies {
        let indicator = f64::from(u8::from(arm == k));
        interaction.write_times(followup as f64, indicator, &mut out[at..]);
        at += interaction.columns();
    }
    for (slot, v) in out[at..].iter_mut().zip(baseline) {
        *slot = v;
    }
}

/// The design row of the person-period row of each clone row, read from `x`
/// without a matrix of the clone rows.
fn clone_rows<'a>(
    row: &'a [u32],
    x: epistat_linalg::MatRef<'a, f64>,
) -> impl Fn(usize, &mut [f64]) + Sync + 'a {
    move |r, out| {
        let i = row[r] as usize;
        for (j, v) in out.iter_mut().enumerate() {
            *v = x[(i, j)];
        }
    }
}

impl CloneCensorWeight {
    /// The clones of `data`, their weights and the outcome model.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the outcome model did not
    /// converge and `policy` does not accept it. [`FitError::Failed`] for a
    /// column that is missing, of the wrong kind or null; rows of a person
    /// that are not next to each other or not numbered from 0; a model of
    /// the deviation that did not converge when `nuisance_policy` does not
    /// accept it; and the errors of
    /// [`clone_censor`](crate::engine::weighting::clone::clone_censor),
    /// [`deviation_weights`](crate::engine::weighting::clone::deviation_weights)
    /// and [`fit_msm`](crate::engine::weighting::trials::fit_msm).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CloneCensorWeightFit, FitError<CloneCensorWeightFit, Error>> {
        let mut columns: Vec<&str> = vec![
            self.get_id(),
            self.get_period(),
            self.get_treatment(),
            self.get_outcome(),
        ];
        if let Some(triggers) = self.get_triggers() {
            columns.extend(triggers.iter().map(String::as_str));
        }
        columns.extend(self.get_denominator_terms().columns());
        for terms in self.get_strategy_terms().map_or_default(Vec::as_slice) {
            columns.extend(terms.columns());
        }
        columns.extend(self.get_outcome_terms().columns());
        if let Some(terms) = self.get_numerator_terms() {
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
        let triggers = self
            .get_triggers()
            .map_or_default(Vec::as_slice)
            .iter()
            .map(|name| Role::new("triggers", name).numeric(table))
            .collect::<core::result::Result<Vec<_>, _>>()
            .map_err(Error::from)?;
        let covariates: Vec<&[f64]> = triggers.iter().map(epistat_core::Col::values).collect();
        let strategies = self.get_strategies();
        let cloned = clone_censor(
            &CloneInput {
                panel,
                treatment: &long.treatment,
                outcome: &long.outcome,
                covariates: &covariates,
            },
            strategies,
        )?;
        let denominators = match self.get_strategy_terms() {
            Some(terms) if terms.len() != strategies.len() => {
                return Err(Error::options(format!(
                    "strategy_terms: {} lists of terms for {} strategies",
                    terms.len(),
                    strategies.len()
                ))
                .into());
            }
            Some(terms) => terms.iter().collect::<Vec<&Terms>>(),
            None => vec![self.get_denominator_terms(); strategies.len()],
        }
        .into_iter()
        .map(|terms| Design::build(terms, table, Intercept::Included))
        .collect::<core::result::Result<Vec<Design>, _>>()
        .map_err(Error::from)?;
        let numerator = self
            .get_numerator_terms()
            .map(|terms| Design::build(terms, table, Intercept::Included))
            .transpose()
            .map_err(Error::from)?;
        // The closures that read the designs borrow the clones, so they end
        // here, before the clones move into the fit.
        let weights = {
            let row = cloned.row();
            let fill_denominators: Vec<_> = denominators
                .iter()
                .map(|design| clone_rows(row, design.x()))
                .collect();
            let fill_numerator = numerator.as_ref().map(|d| clone_rows(row, d.x()));
            let models: Vec<DeviationModel<'_>> = denominators
                .iter()
                .zip(&fill_denominators)
                .map(|(design, fill)| DeviationModel {
                    denominator: DeviationDesign::Rows {
                        columns: design.ncols(),
                        fill,
                    },
                    numerator: match (&numerator, &fill_numerator) {
                        (Some(design), Some(fill)) => Some(DeviationDesign::Rows {
                            columns: design.ncols(),
                            fill,
                        }),
                        _ => None,
                    },
                })
                .collect();
            deviation_weights(&cloned, &models, None, *self.get_nuisance_policy())?
        };
        let row = cloned.row();
        let baseline = if self.get_outcome_terms().is_empty() {
            None
        } else {
            Some(
                Design::build(self.get_outcome_terms(), table, Intercept::Absorbed)
                    .map_err(Error::from)?,
            )
        };
        let q = baseline.as_ref().map_or(0, Design::ncols);
        let first_rows = long.person_starts();
        let follow = (*self.get_include_followup_time(), *self.get_interaction());
        let n_strategies = strategies.len();
        let columns = n_strategies
            + follow.0.columns()
            + n_strategies.saturating_sub(1) * follow.1.columns()
            + q;
        let period = &long.period;
        let fill = |r: usize, out: &mut [f64]| {
            let first = first_rows[cloned.person()[r] as usize];
            let covariates = baseline
                .as_ref()
                .map(epistat_linalg::design::Design::x)
                .into_iter()
                .flat_map(|x| (0..q).map(move |j| x[(first, j)]));
            write_row(
                n_strategies,
                follow,
                cloned.arm()[r],
                period[row[r] as usize],
                covariates,
                out,
            );
        };
        let result = fit_msm(
            CloneDesign {
                cloned: &cloned,
                weight: weights.weight(),
                columns,
                design: &fill,
            },
            *self.get_policy(),
        );
        let mut names = vec!["(Intercept)".to_owned()];
        names.extend((1..n_strategies).map(|k| format!("strategy{k}")));
        names.extend(follow.0.names("followup_time"));
        for k in 1..n_strategies {
            names.extend(
                follow
                    .1
                    .names("followup_time")
                    .into_iter()
                    .map(|name| format!("strategy{k}:{name}")),
            );
        }
        if let Some(b) = &baseline {
            names.extend(b.names().iter().cloned());
        }
        let n_persons = first_rows.len() - 1;
        let baseline = Mat::from_fn(n_persons, q, |p, j| {
            baseline.as_ref().map_or(0.0, |b| b.x()[(first_rows[p], j)])
        });
        bind::finish(result, |msm| {
            let mut diagnostics = msm.diagnostics.clone();
            kept.record(&mut diagnostics);
            Ok(CloneCensorWeightFit {
                msm,
                names,
                cloned,
                weights,
                n_strategies,
                follow,
                baseline,
                level: *self.get_level(),
                n_rows: data.n_rows(),
                diagnostics,
            })
        })
    }
}

/// The clones, their weights and the outcome model, made by
/// [`CloneCensorWeight`].
#[derive(Clone, Debug, PartialEq)]
pub struct CloneCensorWeightFit {
    msm: Msm,
    names: Vec<String>,
    cloned: Cloned,
    weights: DeviationWeights,
    n_strategies: usize,
    follow: (TimeTrend, TimeTrend),
    baseline: Mat<f64>,
    level: Level,
    n_rows: usize,
    diagnostics: Diagnostics,
}

impl CloneCensorWeightFit {
    /// The outcome model: its coefficients, in the order of
    /// [`names`](Self::names), and its covariance clustered by person.
    #[must_use]
    pub const fn msm(&self) -> &Msm {
        &self.msm
    }

    /// The name of each coefficient of the outcome model.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The clone rows.
    #[must_use]
    pub const fn clones(&self) -> &Cloned {
        &self.cloned
    }

    /// The weight of each clone row and the models of the deviation.
    #[must_use]
    pub const fn deviation_weights(&self) -> &DeviationWeights {
        &self.weights
    }

    /// The weight of each clone row, the product of its factors through the
    /// row.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        self.weights.weight()
    }

    /// The cumulative incidence under each strategy at the follow-up times
    /// `0` to `predict_times - 1`: the mean over the persons, at their
    /// covariates at time zero, of one minus the product of the
    /// probabilities of no event, one series per strategy, with the
    /// delta-method standard error, which treats the weights as known, and
    /// normal limits at the specification's level.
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
        for arm in 0..self.n_strategies {
            let baseline = &self.baseline;
            let design = |p: usize, t: usize, out: &mut [f64]| {
                let followup = i64::try_from(t).unwrap_or(i64::MAX);
                let covariates = (0..baseline.ncols()).map(|j| baseline[(p, j)]);
                write_row(
                    self.n_strategies,
                    self.follow,
                    arm,
                    followup,
                    covariates,
                    out,
                );
            };
            let risk = cumulative_incidence(
                &self.msm,
                &Population::Rows {
                    rows: baseline.nrows(),
                    times: predict_times,
                    design: &design,
                },
            )?;
            curve.series(&format!("strategy {arm}"), "outcome", 0.0, last)?;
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

impl Fitted for CloneCensorWeightFit {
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

impl Tidy for CloneCensorWeightFit {
    /// The log odds ratios of the outcome model. It has one covariance,
    /// clustered by person and treating the weights as known, which every
    /// kind gives.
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

impl fmt::Display for CloneCensorWeightFit {
    /// The counts and the coefficients with their standard errors.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Clone-censor-weight analysis: {} strategies, {} persons, {} clone rows",
            self.n_strategies,
            self.cloned.n_persons(),
            self.cloned.len()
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
