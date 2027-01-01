//! The table form of [`fit_rates`](super::engine::fit_rates) on a Lexis
//! split: the follow-up and the time scales named by column, split, and the
//! Poisson rate model fitted on the pieces.

use epistat_core::role::Role;
use epistat_core::{
    Coefficients, Diagnostics, EffectScale, Estimator, FitError, FitPolicy, Fitted, Glance, Level,
    Missing, Table, Tidy, VarianceKind,
};
use epistat_linalg::design::{Design, Intercept, Terms};

use super::{RateOptions, Rates};
use crate::bind::{self, Kept, Roles};
use crate::error::{Error, Result};
use crate::lexis::engine::{LexisOptions, TimeScale, expand};
use crate::surv::Surv;

/// One time scale of a [`LexisRates`] split: the column of its value at the
/// start of each row's follow-up, such as age at entry, and its breaks.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Scale {
    entry: String,
    breaks: Vec<f64>,
}

impl Scale {
    /// The scale whose value at the start of follow-up is in `entry`, cut
    /// at `breaks`, in any order.
    pub fn new(entry: impl Into<String>, breaks: impl IntoIterator<Item = f64>) -> Self {
        Self {
            entry: entry.into(),
            breaks: breaks.into_iter().collect(),
        }
    }

    /// The column of the value at the start of follow-up.
    #[must_use]
    pub fn entry(&self) -> &str {
        &self.entry
    }

    /// The breaks, as given.
    #[must_use]
    pub fn breaks(&self) -> &[f64] {
        &self.breaks
    }
}

epistat_core::spec! {
    /// A Poisson model for rates on follow-up split at the breaks of one or
    /// more time scales, as `glm(d ~ x + factor(band), family = poisson,
    /// offset = log(y))` on the pieces of `Epi::splitLexis`.
    ///
    /// [`fit`](Self::fit) splits each row of the table as
    /// [`engine::lexis::expand`](crate::engine::lexis::expand) does, gives
    /// every piece the terms of its row, and fits the rate model with an
    /// intercept, the terms, and for each scale an indicator of each band
    /// between its breaks that holds a piece, the lowest such band the
    /// reference. The coefficients are log rates and log rate ratios per
    /// unit of the follow-up time. A band column is named by its scale's
    /// column and its limits, as `age[5,10)`.
    #[derive(Clone, Debug, PartialEq)]
    pub struct LexisRates {
        required {
            /// The outcome: the exit time, the entry time and the status.
            surv / get_surv: Surv, r "Lexis";
            /// The time scales the follow-up is split on.
            scales / get_scales: Vec<Scale> as list, r "breaks";
        }
        optional {
            /// The covariates of each row, given to each of its pieces.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Keep only the follow-up between the first and last break of
            /// every scale with at least two breaks, `splitMulti`'s
            /// `drop = TRUE`.
            crop / get_crop: bool = false, r "drop";
            /// The level of the limits.
            level / get_level: Level = Level::P95, r _;
            /// R's `epsilon` of `glm.control`.
            tolerance / get_tolerance: f64 = RateOptions::default().tolerance, r "epsilon";
            /// R's `maxit` of `glm.control`.
            max_iterations / get_max_iterations: usize = RateOptions::default().max_iterations, r "maxit";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// What a fit that did not converge does.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
        }
        maybe {
            /// The event counted when the status has several codes.
            cause / get_cause: u32, r _;
        }
    }
}

impl LexisRates {
    fn fit_table(&self, data: &Table<'_>) -> Result<LexisRatesFit> {
        let roles = Roles {
            surv: Some(self.get_surv()),
            cause: self.get_cause().copied(),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.extend(self.get_scales().iter().map(Scale::entry));
        columns.extend(self.get_terms().columns());
        columns.sort_unstable();
        columns.dedup();
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        if surv.followup().n_codes() > 1 {
            return Err(Error::options(
                "the status has several event codes: set cause to the one counted",
            ));
        }
        let entries = self
            .get_scales()
            .iter()
            .map(|s| Ok(Role::new("scales", s.entry()).numeric(table)?.into_values()))
            .collect::<Result<Vec<Vec<f64>>>>()?;
        let scales: Vec<TimeScale<'_>> = self
            .get_scales()
            .iter()
            .zip(&entries)
            .map(|(s, entry)| TimeScale {
                entry,
                breaks: s.breaks(),
            })
            .collect();
        let pieces = expand(
            &surv,
            &scales,
            &LexisOptions {
                crop: *self.get_crop(),
            },
        )?;
        let design = Design::build(self.get_terms(), table, Intercept::Included)?;
        let x = design.x();
        let mut names = design.names().to_vec();
        let mut columns: Vec<Vec<f64>> = (0..x.ncols())
            .map(|j| pieces.row().iter().map(|&r| x[(r as usize, j)]).collect())
            .collect();
        for (s, scale) in self.get_scales().iter().enumerate() {
            let interval = &pieces.interval()[s];
            let breaks = &pieces.breaks()[s];
            let mut present: Vec<u32> = interval.clone();
            present.sort_unstable();
            present.dedup();
            for &band in present.iter().skip(1) {
                names.push(band_name(scale.entry(), breaks, band));
                columns.push(interval.iter().map(|&b| f64::from(b == band)).collect());
            }
        }
        let refs: Vec<&[f64]> = columns.iter().map(Vec::as_slice).collect();
        let rates = super::engine::fit_rates(
            pieces.length(),
            &pieces.events(1),
            &refs,
            &RateOptions {
                tolerance: *self.get_tolerance(),
                max_iterations: *self.get_max_iterations(),
            },
        )?;
        let mut diagnostics = rates.fit.diagnostics().clone();
        kept.record(&mut diagnostics);
        Ok(LexisRatesFit {
            rates,
            names,
            level: *self.get_level(),
            n_rows: data.n_rows(),
            n_used: table.n_rows(),
            n_pieces: pieces.len(),
            diagnostics,
        })
    }
}

/// The name of band `band` of the scale in `column` with the sorted, unique
/// `breaks`: `column[lower,upper)`, with `-Inf` below the first break and
/// `Inf` above the last.
fn band_name(column: &str, breaks: &[f64], band: u32) -> String {
    let k = band as usize;
    let lower = k
        .checked_sub(1)
        .and_then(|i| breaks.get(i))
        .map_or_else(|| "-Inf".to_owned(), f64::to_string);
    let upper = breaks
        .get(k)
        .map_or_else(|| "Inf".to_owned(), f64::to_string);
    format!("{column}[{lower},{upper})")
}

impl Estimator for LexisRates {
    type Fit = LexisRatesFit;
    type Error = Error;

    /// The rate model of `data`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it. [`FitError::Failed`] for a column that is
    /// missing, of the wrong kind or null, a status of several codes without
    /// `cause`, and the errors of
    /// [`engine::lexis::expand`](crate::engine::lexis::expand) and
    /// [`engine::lexis::fit_rates`](crate::engine::lexis::fit_rates).
    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<LexisRatesFit, FitError<LexisRatesFit, Error>> {
        let fit = self.fit_table(data)?;
        bind::settle(fit, |f| &mut f.diagnostics, *self.get_policy())
    }

    /// Refused: the pieces of a row repeated are not the pieces of a
    /// resampled cohort the model can weight.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<LexisRatesFit, FitError<LexisRatesFit, Error>> {
        Err(Error::unsupported(
            "fit_resampled",
            "a Lexis rate model is not refitted on resampled rows",
        )
        .into())
    }
}

/// A rate model on split follow-up, made by [`LexisRates`].
#[derive(Clone, Debug)]
pub struct LexisRatesFit {
    rates: Rates,
    names: Vec<String>,
    level: Level,
    n_rows: usize,
    n_used: usize,
    n_pieces: usize,
    diagnostics: Diagnostics,
}

impl LexisRatesFit {
    /// The rate model as the engine form gives it, for
    /// [`Rates::ci_lin`] and [`Rates::ci_exp`] of contrasts of the columns
    /// in the order of [`names`](Self::names).
    #[must_use]
    pub const fn rates(&self) -> &Rates {
        &self.rates
    }

    /// The names of the columns of the design: `(Intercept)`, the terms,
    /// then the bands of each scale.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The number of pieces the split made.
    #[must_use]
    pub const fn n_pieces(&self) -> usize {
        self.n_pieces
    }

    fn summary(&self) -> Glance {
        let fit = self.rates.fit();
        let mut glance = Glance::new(self.n_rows, self.n_used)
            .with_deviance(Some(fit.deviance()), Some(fit.residual_df() as f64))
            .with_iterations(Some(fit.iterations()));
        let events = self.rates.events();
        if events.fract() == 0.0 && events >= 0.0 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a whole, non-negative count of events"
            )]
            let count = events as usize;
            glance = glance.with_events(Some(count));
        }
        glance
    }
}

impl Tidy for LexisRatesFit {
    /// The log rate of the reference and the log rate ratios, with the
    /// model-based variance, as `summary(glm(..))`; `None` for an aliased
    /// column and for a band without events, see the module documentation
    /// of [`rates`](super).
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        if variance == VarianceKind::Robust {
            return Err(Error::unsupported(
                "variance",
                "a Lexis rate model has the model-based variance only",
            ));
        }
        Ok(epistat_stats::coefficients(
            self.names.clone(),
            self.rates.fit().estimates(),
            self.rates.fit().covariance().clone(),
            level,
            variance,
            EffectScale::LogRateRatio,
            None,
        )?)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for LexisRatesFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The rows given and used, the events and the deviance of the Poisson
    /// fit.
    fn glance(&self) -> Glance {
        self.summary()
    }

    fn to_table(&self) -> Table<'static> {
        Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for LexisRatesFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "Poisson rate model on split follow-up", f)
    }
}
