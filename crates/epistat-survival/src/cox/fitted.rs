//! What a Cox or Fine-Gray fit hands out: its read-only parts, the
//! covariance of either kind, the coefficient table, and the record of the
//! data and options it was fitted on, which a call that takes the fit back
//! checks.

use epistat_core::role::Role;
use epistat_core::{
    Coefficients, Col, Covariance, Diagnostics, EffectScale, Fitted, Glance, Level, Predict,
    Prediction, Table, Tidy, VarianceKind, WeightKind,
};
use epistat_linalg::MatRef;
use epistat_stats::likelihood;
use rayon::prelude::*;

use super::design::{Cox, CoxModelFit, CoxTests};
use super::predict::{BaselineHazard, BaselineOptions, FittedModel, basehaz};
use super::{Baseline, CoxTies};
use crate::bind::Bound;
use crate::error::{Error, Result};
use crate::fitted::StrataLabels;
use crate::surv::SurvData;
use crate::timefix::TimeFix;
use epistat_core::TimeUnit;
use epistat_kernels::math;

/// The model a [`CoxModelFit`] is a fit of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoxModel {
    /// The Cox model of [`Cox::fit`](crate::cox::Cox::fit), for one event code or one cause.
    Cox,
    /// The Fine-Gray model of [`FineGray::fit`](crate::fine_gray::FineGray::fit) for a
    /// cause: its coefficients are log subdistribution hazard ratios, and it
    /// has no baseline hazard of the cause-specific kind.
    FineGray {
        /// The cause of interest.
        cause: u32,
    },
    /// The conditional logistic regression of
    /// [`Clogit`](crate::clogit::Clogit): a Cox fit of the matched sets as
    /// strata, whose coefficients are log odds ratios.
    ConditionalLogit,
}

/// What a fit records of its input, so that a later call that takes the fit
/// and the data again can check that they belong together.
///
/// Two fits compare equal, and print alike, whatever their records: the
/// record is about where a fit came from, and equal estimates from data that
/// differ only in a column the fit does not read are the same fit.
#[derive(Clone)]
pub(crate) struct Record {
    pub(crate) model: CoxModel,
    /// The options that decide the model besides the data: the ties, the
    /// tie rule of the times and the event code. `None` for a fit made by a
    /// step of another estimator, which no caller passes back.
    pub(crate) options: Option<RecordedOptions>,
    /// The fingerprint of the data columns and of the design.
    pub(crate) data: u64,
    pub(crate) design: u64,
    pub(crate) columns: usize,
    /// Whether the case weights were sampling weights, which have no
    /// model-based variance.
    pub(crate) sampling: bool,
    /// The specification of a fit made from a table, so that a later call
    /// given the table binds its columns again.
    pub(crate) table: Option<Box<Cox>>,
}

impl PartialEq for Record {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl std::fmt::Debug for Record {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Record")
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RecordedOptions {
    pub(crate) ties: CoxTies,
    pub(crate) timefix: TimeFix,
    pub(crate) cause: Option<u32>,
}

impl Record {
    /// The record of a fit no caller passes back, which every check refuses.
    pub(crate) const fn unrecorded() -> Self {
        Self {
            model: CoxModel::Cox,
            options: None,
            data: 0,
            design: 0,
            columns: 0,
            sampling: false,
            table: None,
        }
    }

    /// The record of a fit of `model` on `data` and `x` with `options`.
    pub(crate) fn of(
        model: CoxModel,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        options: RecordedOptions,
    ) -> Self {
        Self {
            model,
            options: Some(options),
            data: fingerprint_data(data),
            design: fingerprint_design(x),
            columns: x.ncols(),
            sampling: data.weight_kind() == WeightKind::Sampling,
            table: None,
        }
    }
}

/// The words a task of [`Fnv::words`] hashes.
const FINGERPRINT_BLOCK: usize = 1 << 16;

/// The lanes of [`Fnv::words`].
const FINGERPRINT_LANES: usize = 8;

/// FNV-1a over 64-bit words, in a fixed order.
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    #[inline]
    fn word(&mut self, w: u64) {
        for byte in w.to_le_bytes() {
            self.0 ^= u64::from(byte);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    /// Feeds `len` words, `word(i)` for each `i`. The words are cut into
    /// blocks of [`FINGERPRINT_BLOCK`], hashed in parallel; within a block,
    /// word `i` goes to lane `i % 8` of eight FNV-1a hashes, so the eight
    /// chains of multiplies run side by side. The lanes of every block are
    /// then fed to `self` in block order. The blocks and the order are fixed,
    /// so the value does not depend on the threads.
    fn words(&mut self, len: usize, word: impl Fn(usize) -> u64 + Sync) {
        let blocks: Vec<[Fnv; FINGERPRINT_LANES]> = (0..len.div_ceil(FINGERPRINT_BLOCK))
            .into_par_iter()
            .map(|block| {
                let begin = block * FINGERPRINT_BLOCK;
                let end = (begin + FINGERPRINT_BLOCK).min(len);
                let mut lanes = [Self::new(); FINGERPRINT_LANES];
                let mut at = begin;
                while at + FINGERPRINT_LANES <= end {
                    for (lane, hash) in lanes.iter_mut().enumerate() {
                        hash.word(word(at + lane));
                    }
                    at += FINGERPRINT_LANES;
                }
                for (hash, i) in lanes.iter_mut().zip(at..end) {
                    hash.word(word(i));
                }
                lanes
            })
            .collect();
        for lanes in blocks {
            for lane in lanes {
                self.word(lane.0);
            }
        }
    }

    fn floats(&mut self, values: Option<&[f64]>) {
        match values {
            None => self.word(u64::MAX),
            Some(values) => {
                self.word(values.len() as u64);
                self.words(values.len(), |i| values[i].to_bits());
            }
        }
    }

    fn codes(&mut self, values: Option<&[u32]>) {
        match values {
            None => self.word(u64::MAX),
            Some(values) => {
                self.word(values.len() as u64);
                self.words(values.len(), |i| u64::from(values[i]));
            }
        }
    }
}

/// The fingerprint of the columns of `data` that decide the estimate and the
/// baseline hazard, as given, before any tie rule: the times, the status, the
/// weights, the offset and the strata. The cluster and id columns decide only
/// a robust variance or how residuals are summed, and a call that takes the
/// fit back may add them.
fn fingerprint_data(data: &SurvData<'_>) -> u64 {
    let surv = data.followup();
    let mut h = Fnv::new();
    h.floats(surv.start());
    h.floats(Some(surv.stop()));
    let status = surv.status();
    h.word(status.len() as u64);
    h.words(status.len(), |i| u64::from(status[i].unsigned_abs()));
    h.word(u64::from(surv.n_codes()));
    h.floats(data.weight());
    h.floats(data.offset());
    h.codes(data.stratum());
    h.0
}

/// The fingerprint of a design matrix, column by column.
fn fingerprint_design(x: MatRef<'_, f64>) -> u64 {
    let mut h = Fnv::new();
    h.word(x.nrows() as u64);
    h.word(x.ncols() as u64);
    for j in 0..x.ncols() {
        h.words(x.nrows(), |i| x[(i, j)].to_bits());
    }
    h.0
}

impl CoxModelFit {
    /// One coefficient per column of the design, on the log scale, `None` for
    /// an aliased column and for every column when the fit is degenerate or
    /// a coefficient diverges.
    #[must_use]
    pub fn estimates(&self) -> &[Option<f64>] {
        &self.coefficients
    }

    /// The covariance of the coefficients of `kind`: the inverse
    /// information for [`VarianceKind::ModelBased`], `vcov(fit)` with
    /// `robust = FALSE`, and the cluster-robust sandwich for
    /// [`VarianceKind::Robust`]. An entry is `None` where its row or column
    /// is a coefficient that is `None`.
    ///
    /// # Errors
    ///
    /// An input error for the robust covariance of a fit that has none: a
    /// Cox fit without a cluster column, or a fit with exact ties; and for
    /// the model-based covariance of a fit on sampling weights.
    pub fn vcov(&self, kind: VarianceKind) -> Result<&Covariance> {
        if self.record.sampling && kind != VarianceKind::Robust {
            return Err(no_model_based());
        }
        match kind {
            VarianceKind::Robust => self.robust_covariance.as_ref().ok_or_else(no_robust),
            _ => Ok(&self.covariance),
        }
    }

    /// The standard errors of `kind`, the square roots of the diagonal of
    /// [`vcov`](Self::vcov), `None` where the coefficient is.
    ///
    /// # Errors
    ///
    /// As [`vcov`](Self::vcov).
    pub fn se(&self, kind: VarianceKind) -> Result<&[Option<f64>]> {
        if self.record.sampling && kind != VarianceKind::Robust {
            return Err(no_model_based());
        }
        match kind {
            VarianceKind::Robust => self.robust_se.as_deref().ok_or_else(no_robust),
            _ => Ok(&self.se),
        }
    }

    /// The coefficient table at `level` with the standard errors of
    /// `variance`, [`Tidy::coefficients`], which the getter
    /// [`coefficients`](Self::coefficients) of the estimates shadows in a
    /// method call. [`Tidy::tidy`] gives it at 95% with the default variance.
    ///
    /// # Errors
    ///
    /// As [`vcov`](Self::vcov).
    pub fn coefficient_table(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        Tidy::coefficients(self, level, variance)
    }

    /// Whether the fit has a robust covariance.
    #[must_use]
    pub fn has_robust(&self) -> bool {
        self.robust_covariance.is_some()
    }

    /// The variance this fit reports by default, the one R prints as
    /// `se(coef)`: the robust covariance for a Cox fit with clusters and for
    /// every Fine-Gray fit, as `coxph` with `cluster()` and `cmprsk::crr`, and
    /// the model-based covariance otherwise.
    #[must_use]
    pub fn variance_used(&self) -> VarianceKind {
        if self.has_robust() {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        }
    }

    /// The model this is a fit of.
    #[must_use]
    pub fn model(&self) -> CoxModel {
        self.record.model
    }

    /// The names of the columns of the design, `x0, x1, ..` unless
    /// [`with_names`](Self::with_names) gave others.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.names
            .clone()
            .unwrap_or_else(|| Coefficients::positional_names(self.coefficients.len()))
    }

    /// The same fit with names for the columns of the design, which the
    /// coefficient table reports.
    ///
    /// # Errors
    ///
    /// An input error when there is not one name per column.
    pub fn with_names<S: Into<String>>(
        mut self,
        names: impl IntoIterator<Item = S>,
    ) -> Result<Self> {
        let names: Vec<String> = names.into_iter().map(Into::into).collect();
        crate::check::check_lengths(&[
            ("coefficients", self.coefficients.len()),
            ("names", names.len()),
        ])?;
        self.names = Some(names);
        Ok(self)
    }

    /// The same fit with another estimate: `coefficients`, their model-based
    /// `covariance` and, where given, their `robust` covariance, as an
    /// external fit such as R's gives them,
    /// for comparing what follows from an estimate (predictions, curves,
    /// standardised risks) apart from the fit that found it.
    ///
    /// The fit keeps its record of the data and design. What belonged to its
    /// own estimate goes: the log likelihood at the estimate, the tests and
    /// the divergent columns; the rank is that of the coefficients given.
    ///
    /// # Errors
    ///
    /// An input error when there is not one coefficient per column of the
    /// design or a covariance is not of that dimension.
    pub fn with_estimate(
        mut self,
        coefficients: Vec<Option<f64>>,
        covariance: Covariance,
        robust: Option<Covariance>,
    ) -> Result<Self> {
        let p = self.coefficients.len();
        crate::check::check_lengths(&[
            ("design columns", p),
            ("coefficients", coefficients.len()),
            ("covariance", covariance.dim()),
        ])?;
        if let Some(robust) = &robust {
            crate::check::check_lengths(&[("design columns", p), ("robust", robust.dim())])?;
        }
        self.se = covariance.standard_errors();
        self.rank = coefficients.iter().filter(|b| b.is_some()).count();
        self.coefficients = coefficients;
        self.covariance = covariance;
        self.robust_se = robust.as_ref().map(Covariance::standard_errors);
        self.robust_covariance = robust;
        self.log_partial_likelihood = None;
        self.tests = CoxTests::default();
        self.monotone_columns.clear();
        Ok(self)
    }

    /// Whether the fit holds the baseline hazard that a prediction at a
    /// horizon needs. A table fit with [`Baseline::Keep`] holds it unless the
    /// baseline is undefined, as for a fit without an estimate or with a
    /// diverging coefficient; a resampled or cause-specific fit, and one
    /// made on bound data, hold none.
    #[must_use]
    pub fn has_baseline(&self) -> bool {
        self.horizon.is_some()
    }

    /// The log partial likelihood at the estimate, `None` when there is no
    /// estimate.
    #[must_use]
    pub fn log_likelihood(&self) -> Option<f64> {
        self.log_partial_likelihood
    }

    /// The log partial likelihood at zero, `None` when it is not finite or
    /// there are no events.
    #[must_use]
    pub fn null_log_likelihood(&self) -> Option<f64> {
        self.null_log_partial_likelihood
    }

    /// The tests that the coefficients equal the starting coefficients.
    #[must_use]
    pub fn tests(&self) -> &CoxTests {
        &self.tests
    }

    /// The summed weight of the events among the rows fitted.
    #[must_use]
    pub fn n_events(&self) -> f64 {
        self.n_events
    }

    /// The rows of the input, every row, as `n` of a `coxph` fit.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The rows fitted: those with a weight above zero.
    #[must_use]
    pub fn n_used(&self) -> usize {
        self.n_used
    }

    /// The columns that are not aliased, 0 when there is no estimate.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// The trial points computed, as `iter` of a `coxph` fit.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.iterations
    }

    /// Whether the fit reached a finite maximum: the log partial likelihood
    /// stopped changing within the iteration limit and no column diverges.
    /// A fit whose likelihood is monotone in a column is not converged here,
    /// while its [`Diagnostics`] record that the iteration converged and name
    /// the column as separated.
    #[must_use]
    pub fn converged(&self) -> bool {
        self.converged
    }

    /// The columns whose coefficient diverges, which `coxph` warns about as
    /// possibly infinite. Empty when none do.
    #[must_use]
    pub fn monotone_columns(&self) -> &[usize] {
        &self.monotone_columns
    }

    /// The options a Cox fit was made with, as the record holds them, for the
    /// calls that take the fit back.
    pub(crate) fn recorded_options(&self) -> Result<Cox> {
        let recorded = self.record.options.ok_or_else(|| {
            Error::not_applicable("this fit was made by a step of another estimator and keeps no record of its options")
        })?;
        Ok(Cox::engine()
            .ties(recorded.ties)
            .timefix(recorded.timefix)
            .with_cause(recorded.cause))
    }

    /// Check that `data` and `x` are those the fit was made on, and that
    /// `options`, where given, agree with the options it was made with.
    ///
    /// # Errors
    ///
    /// An input error naming what does not match.
    pub(crate) fn check_input(
        &self,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        options: Option<&Cox>,
    ) -> Result<()> {
        if let CoxModel::FineGray { .. } = self.record.model {
            return Err(Error::not_applicable(
                "this is a Fine-Gray fit, which has no cause-specific baseline hazard; the \
                 calls that take a fit back take a Cox fit",
            ));
        }
        let recorded = self.recorded_options()?;
        if let Some(options) = options
            && (*options.get_ties() != *recorded.get_ties()
                || *options.get_timefix() != *recorded.get_timefix()
                || options.get_cause().copied() != recorded.get_cause().copied())
        {
            return Err(Error::options(
                "the options differ from those the fit was made with in ties, timefix or cause",
            ));
        }
        if x.ncols() != self.record.columns || fingerprint_design(x) != self.record.design {
            return Err(Error::not_applicable(
                "the design is not the one the fit was made on",
            ));
        }
        if fingerprint_data(data) != self.record.data {
            return Err(Error::not_applicable(
                "the data are not those the fit was made on",
            ));
        }
        self.refuse_monotone("fit")
    }
}

impl CoxModelFit {
    /// Check that the fit is a Cox fit of `x` on one of `data`, with the
    /// event code `cause` and the ties `ties`, for a fit that stands in a
    /// slot of a set of models, as those of cause-specific Cox models.
    pub(crate) fn check_slot(
        &self,
        data: &[&SurvData<'_>],
        x: MatRef<'_, f64>,
        cause: Option<u32>,
        ties: CoxTies,
        slot: &str,
    ) -> Result<()> {
        let mut last = Ok(());
        for d in data {
            last = self.check_input(d, x, None);
            if last.is_ok() {
                break;
            }
        }
        last.map_err(|e| Error::not_applicable(format!("{slot}: {e}")))?;
        let recorded = self.recorded_options()?;
        if recorded.get_cause().copied() != cause || *recorded.get_ties() != ties {
            return Err(Error::not_applicable(format!(
                "{slot}: the fit is of cause {:?} with {:?} ties, and the slot holds cause {cause:?} \
                 with {ties:?} ties",
                recorded.get_cause().copied(),
                *recorded.get_ties()
            )));
        }
        Ok(())
    }
}

fn no_model_based() -> Error {
    Error::unsupported(
        "variance",
        "the fit has sampling weights, which have no model-based variance; use the robust one",
    )
}

fn no_robust() -> Error {
    Error::unsupported(
        "variance",
        "the fit has no robust covariance: a Cox fit has one with a cluster column, and a fit \
         with exact ties has none",
    )
}

impl Tidy for CoxModelFit {
    /// The table of log hazard ratios, log subdistribution hazard ratios for
    /// a Fine-Gray fit or log odds ratios for a conditional logistic fit,
    /// with Wald intervals and p-values from the covariance of `variance`, as
    /// `summary(coxph(..))$coefficients` and `$conf.int` on the log scale.
    /// [`Coefficients::exp`] gives the ratios.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        let effect = match self.record.model {
            CoxModel::FineGray { .. } => EffectScale::LogSubdistributionHazardRatio,
            CoxModel::Cox => EffectScale::LogHazardRatio,
            CoxModel::ConditionalLogit => EffectScale::LogOddsRatio,
        };
        let table = epistat_stats::coefficients(
            self.names(),
            &self.coefficients,
            self.vcov(variance)?.clone(),
            level,
            variance,
            effect,
            None,
        )?;
        Ok(match &self.groups {
            Some(groups) => table.with_groups(groups.clone())?,
            None => table,
        })
    }

    fn default_variance(&self) -> VarianceKind {
        self.variance_used()
    }

    /// The level of the specification the fit was made with, 95% for a fit
    /// made by a step of another estimator.
    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for CoxModelFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a count of events of unit weight is a whole number below the row count"
        )]
        let events = (self.n_events.fract() == 0.0 && self.n_events >= 0.0)
            .then_some(self.n_events as usize);
        Glance::new(self.n_rows, self.n_used)
            .with_events(events)
            .with_log_likelihood(
                self.log_partial_likelihood,
                self.null_log_partial_likelihood,
            )
            .with_information(
                self.log_partial_likelihood
                    .map(|ll| likelihood::aic(ll, self.rank)),
                None,
            )
            .with_iterations(Some(self.iterations))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl std::fmt::Display for CoxModelFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let title = match self.record.model {
            CoxModel::Cox => "Cox proportional hazards model",
            CoxModel::FineGray { .. } => "Fine-Gray model of the subdistribution hazard",
            CoxModel::ConditionalLogit => "Conditional logistic regression",
        };
        crate::fitted::display(self, title, f)
    }
}

#[cfg(test)]
mod tests {
    use super::{FINGERPRINT_BLOCK, fingerprint_design};
    use epistat_linalg::Mat;

    /// Changing one value in its last bit, or swapping two values that fall
    /// in different lanes or blocks, changes the fingerprint, and the value
    /// is the same on 1 and 4 threads.
    #[test]
    fn the_design_fingerprint_sees_every_value_and_its_position() {
        let n = FINGERPRINT_BLOCK + 13;
        let x = Mat::from_fn(n, 2, |i, j| (i * 3 + j) as f64 * 0.25 - 7.0);
        let base = fingerprint_design(x.as_ref());
        let on_threads = epistat_testkit::on_threads(&[1, 4], || fingerprint_design(x.as_ref()));
        assert!(on_threads.iter().all(|&h| h == base));
        for (i, j) in [
            (0, 0),
            (5, 0),
            (n - 1, 0),
            (FINGERPRINT_BLOCK, 1),
            (n - 1, 1),
        ] {
            let mut y = x.clone();
            y[(i, j)] = f64::from_bits(y[(i, j)].to_bits() ^ 1);
            assert_ne!(fingerprint_design(y.as_ref()), base, "value ({i}, {j})");
        }
        for (a, b) in [(0, 1), (3, 11), (2, FINGERPRINT_BLOCK + 2)] {
            let mut y = x.clone();
            y[(a, 0)] = x[(b, 0)];
            y[(b, 0)] = x[(a, 0)];
            assert_ne!(fingerprint_design(y.as_ref()), base, "rows {a} and {b}");
        }
    }
}

/// What a fit made from a table keeps for a prediction at a horizon: the
/// baseline hazard of [`basehaz`] with its default options, the unit of the
/// fit's time, and the strata column with its labels in code order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HorizonBasis {
    baseline: BaselineHazard,
    unit: Option<TimeUnit>,
    strata: Option<StrataLabels>,
}

impl HorizonBasis {
    /// The basis of `fit` on the data and design it was made on, `None`
    /// when the baseline is undefined, as for a fit without an estimate.
    pub(crate) fn of(
        fit: &CoxModelFit,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        bound: &Bound<'_>,
        spec: &Cox,
    ) -> Option<Self> {
        let model = FittedModel::new(fit, data, x).ok()?;
        let baseline = basehaz(&model, &BaselineOptions::default()).ok()?;
        let strata = match (spec.get_strata(), bound.strata()) {
            (Some(name), Some(coded)) => {
                Some(StrataLabels::of(name, *spec.get_code_order(), coded))
            }
            _ => None,
        };
        Some(Self {
            baseline,
            unit: bound.unit(),
            strata,
        })
    }

    /// The basis of the Fine-Gray `fit` on the data and design it was made
    /// on: the baseline subdistribution hazard of `cause`, the Cox baseline
    /// of the fit on the rows of `survival::finegray` with their weights, as
    /// `survfit` gives it for `coxph` on those rows. The competing-event rows
    /// are summed per covariate value with [`risk_rows`], which leaves the
    /// risk sets unchanged. `None` when the baseline is undefined.
    ///
    /// [`risk_rows`]: crate::fine_gray::risk_rows
    pub(crate) fn of_fine_gray(
        fit: &CoxModelFit,
        data: &SurvData<'_>,
        x: MatRef<'_, f64>,
        cause: u32,
        options: &crate::fine_gray::RowsOptions,
        ties: CoxTies,
        unit: Option<TimeUnit>,
    ) -> Option<Self> {
        let levels = distinct_rows(x);
        let rows = crate::fine_gray::risk_rows(data, cause, &levels, options).ok()?;
        let buf = rows.to_surv_buf().ok()?;
        let expanded = buf.as_data();
        let x_rows = epistat_linalg::Mat::from_fn(rows.row.len(), x.ncols(), |i, j| {
            x[(rows.row[i] as usize, j)]
        });
        let cox = Cox::engine().ties(ties).timefix(TimeFix::Exact);
        let model = FittedModel::trusted(&expanded, x_rows.as_ref(), fit, cox);
        let baseline = basehaz(&model, &BaselineOptions::default()).ok()?;
        Some(Self {
            baseline,
            unit,
            strata: None,
        })
    }

    /// The slot in the baseline of each row of `new`, `None` for a row whose
    /// stratum is null or has no event time.
    fn slots(&self, new: &Table<'_>) -> Result<Vec<Option<usize>>> {
        let slot_of = |code: Option<u32>| self.baseline.strata.iter().position(|s| s.code == code);
        let Some(strata) = &self.strata else {
            return Ok(vec![slot_of(None); new.n_rows()]);
        };
        Ok(strata
            .codes(new)?
            .into_iter()
            .map(|code| code.and_then(|c| slot_of(Some(c))))
            .collect())
    }
}

/// A code per row of `x` for its covariate values, the codes numbered in
/// the order the values first appear. Values are compared by their bits.
fn distinct_rows(x: MatRef<'_, f64>) -> Vec<u32> {
    let mut seen: std::collections::BTreeMap<Vec<u64>, u32> = std::collections::BTreeMap::new();
    (0..x.nrows())
        .map(|i| {
            let key: Vec<u64> = (0..x.ncols()).map(|j| x[(i, j)].to_bits()).collect();
            let next = u32::try_from(seen.len()).unwrap_or(u32::MAX);
            *seen.entry(key).or_insert(next)
        })
        .collect()
}

impl Predict for CoxModelFit {
    /// The linear predictor ([`Prediction::Link`]), the relative hazard, its
    /// exponential ([`Prediction::Response`]), or the probability of being
    /// event-free ([`Prediction::Survival`]) or of the event
    /// ([`Prediction::Risk`]) by a horizon, of each row of `new`, with its
    /// standard error and interval at the fit's level from the fit's default
    /// covariance. The design is rebuilt with the fit's coding, and the
    /// offset and the stratum read from `new` when the model has them.
    ///
    /// The linear predictor is $x^\top \hat\beta$ with no centring, R's
    /// `predict(fit, newdata, type = "lp", reference = "zero")`; an aliased
    /// coefficient counts as 0. The interval of the relative hazard is the
    /// exponential of that of the linear predictor, and its standard error
    /// the delta method's, $e^{\eta} \mathrm{se}(\eta)$.
    ///
    /// The survival at a horizon $t$ is $e^{-\hat H(t \mid x)}$ with the
    /// baseline hazard the fit kept, the curve of `survfit(fit, newdata)` at
    /// its last event time not after $t$; the risk is one less it. The
    /// interval is that of `conf.type = "log"`,
    /// $e^{-\hat H \pm z \mathrm{se}(\hat H)}$ with the upper limit at most 1,
    /// and the standard error the delta method's, $S \mathrm{se}(\hat H)$.
    /// A row in a stratum without an event time is null. The standard error
    /// and the interval are null where the fit's covariance is undefined, as
    /// the robust one of a fit on a single cluster is.
    ///
    /// A Fine-Gray fit made with [`Baseline::Keep`] gives the risk of its
    /// cause by the horizon, the cumulative incidence
    /// $1 - e^{-\hat H_k(t \mid x)}$ from its baseline subdistribution hazard, as `survfit` of `coxph` on the rows of
    /// `survival::finegray` gives it, with the interval and standard error
    /// formed as for the survival above. It gives no survival: one less the
    /// incidence of one cause is not the probability of being event-free.
    ///
    /// A row with a null in a column the model reads is null. The columns
    /// are `estimate`, `se`, `lower` and `upper`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table, which has no
    /// coding, and for a risk or survival prediction from a fit without a
    /// baseline hazard: one whose specification omitted it, as
    /// [`FineGray`](crate::fine_gray::FineGray) does by default (see
    /// [`Baseline`]), one made by resampling, one of a cause-specific
    /// hazard, and one whose baseline is undefined; and for a survival
    /// prediction from a Fine-Gray fit. [`Error::Linalg`] for a
    /// column that is missing or of another kind, or a level the fit did not
    /// see; [`Error::Missing`] for a horizon in a unit when the fit's time
    /// has none.
    fn predict(&self, new: &Table<'_>, what: Prediction) -> Result<Table<'static>> {
        let coding = self.coding.as_ref().ok_or_else(|| {
            Error::unsupported(
                "predict",
                "predict: a prediction from a table needs a fit made from a table",
            )
        })?;
        let horizon = match what {
            Prediction::Link | Prediction::Response => None,
            Prediction::Survival(_) if matches!(self.record.model, CoxModel::FineGray { .. }) => {
                return Err(Error::unsupported(
                    "predict",
                    "predict: a Fine-Gray fit gives the risk of its cause by a horizon; one \
                     less it is not the probability of being event-free",
                ));
            }
            Prediction::Risk(h) | Prediction::Survival(h) => {
                let basis = self.horizon.as_deref().ok_or_else(|| match self.baseline {
                    Baseline::None => Error::unsupported(
                        "predict",
                        "predict: a risk or survival prediction needs the baseline hazard, and \
                         this fit omitted it: fit with .baseline(Baseline::Keep) on the \
                         specification",
                    ),
                    Baseline::Keep => Error::unsupported(
                        "predict",
                        "predict: a risk or survival prediction needs the baseline hazard a fit \
                         from a table keeps; this fit has none, being resampled, of a \
                         cause-specific hazard, or without an estimate",
                    ),
                })?;
                Some((basis, crate::check::horizon_time(h, basis.unit)?))
            }
            _ => {
                return Err(Error::unsupported(
                    "predict",
                    "predict: the Cox model gives the linear predictor, the relative hazard, \
                     and the risk and survival at a horizon",
                ));
            }
        };
        let (x, mut complete) = coding.apply_with_nulls(new)?;
        let n = new.n_rows();
        let offset: Option<Vec<f64>> = match &self.offset_column {
            Some(name) => {
                let column = Role::new("offset", name).keep_nulls().numeric(new)?;
                Some(
                    (0..n)
                        .map(|i| {
                            complete[i] &= column.is_valid(i);
                            if complete[i] { column.values()[i] } else { 0.0 }
                        })
                        .collect(),
                )
            }
            None => None,
        };
        let slots = match horizon {
            Some((basis, _)) => Some(basis.slots(new)?),
            None => None,
        };
        let covariance = match self.variance_used() {
            VarianceKind::Robust => self.robust_covariance.as_ref(),
            _ => Some(&self.covariance),
        };
        let q = epistat_stats::dist::normal::quantile(self.level.upper_probability());
        self.refuse_monotone("predict")?;
        let beta: Vec<f64> = self.coefficients.iter().map(|b| b.unwrap_or(0.0)).collect();
        let mut estimate = Vec::with_capacity(n);
        let mut se = Vec::with_capacity(n);
        let mut lower = Vec::with_capacity(n);
        let mut upper = Vec::with_capacity(n);
        let mut row = vec![0.0; beta.len()];
        for i in 0..n {
            let slot = slots.as_ref().map(|s| s[i]);
            if !complete[i] || slot == Some(None) {
                estimate.push(None);
                se.push(None);
                lower.push(None);
                upper.push(None);
                continue;
            }
            for (j, value) in row.iter_mut().enumerate() {
                *value = if self.coefficients[j].is_some() {
                    x[(i, j)]
                } else {
                    0.0
                };
            }
            let o = offset.as_ref().map_or(0.0, |o| o[i]);
            if let (Some((basis, t)), Some(Some(slot))) = (horizon, slot) {
                let (h, h_se) = basis.baseline.cumulative_hazard_at(slot, &row, o, t)?;
                let survival = math::exp(-h);
                let lo = h_se.map(|s| math::exp(-h - q * s));
                let hi = h_se.map(|s| math::exp(-h + q * s).min(1.0));
                let risk = matches!(what, Prediction::Risk(_));
                estimate.push(Some(if risk { 1.0 - survival } else { survival }));
                se.push(h_se.map(|s| survival * s));
                lower.push(if risk { hi.map(|v| 1.0 - v) } else { lo });
                upper.push(if risk { lo.map(|v| 1.0 - v) } else { hi });
                continue;
            }
            let eta = row.iter().zip(&beta).map(|(v, b)| v * b).sum::<f64>() + o;
            let eta_se = covariance
                .and_then(|c| c.quadratic(&row))
                .filter(|v| *v >= 0.0)
                .map(f64::sqrt);
            let (lo, hi) = (eta_se.map(|s| eta - q * s), eta_se.map(|s| eta + q * s));
            if what == Prediction::Response {
                let hazard = math::exp(eta);
                estimate.push(Some(hazard));
                se.push(eta_se.map(|s| hazard * s));
                lower.push(lo.map(math::exp));
                upper.push(hi.map(math::exp));
            } else {
                estimate.push(Some(eta));
                se.push(eta_se);
                lower.push(lo);
                upper.push(hi);
            }
        }
        Ok(Table::builder()
            .col("estimate", Col::from_options(&estimate))
            .col("se", Col::from_options(&se))
            .col("lower", Col::from_options(&lower))
            .col("upper", Col::from_options(&upper))
            .build()?)
    }
}
