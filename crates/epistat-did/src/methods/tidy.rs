//! The coefficient tables of the fits, [`Tidy`] as every epistat fit
//! implements it.
//!
//! The fixed-effects fits hold their coefficients with the covariance the
//! fit reports: the clustered covariance, [`VarianceKind::Robust`], except
//! for `etwfe` with `vcov = "iid"`, [`VarianceKind::ModelBased`]. Their
//! intervals use the reference distribution of the fit's own intervals:
//! Student t with the degrees of freedom of `fixest` for the linear
//! regressions, the normal for the imputation estimator and the Poisson and
//! logit `etwfe` models. At the fit's level the table's intervals are those
//! of the fit. Terms are named `rel(e)` for relative period `e`, `treated`
//! for a static coefficient, `cohort(g):rel(e)` for a Sun and Abraham cell
//! and for the covariates the names of the panel's design, or `x0`, `x1`,
//! ... on a panel given without names.
//!
//! The estimators whose results are estimates with their own intervals
//! give a table on a normal reference with [`VarianceKind::Robust`], their
//! only kind:
//!
//! - [`AttGtFit`]: the cells `cohort(g):period(t)`, on the covariance of their
//!   influence functions, clustered as `did` clusters it when the panel has
//!   clusters. A cell without an estimate has none in the table.
//! - [`Aggte`]: the points `rel(e)`, `cohort(g)` or `period(t)` and the
//!   term `overall`, on the covariance of their influence functions.
//! - [`DcdhFit`]: `effect(l)`, `placebo(l)` for $l = 1, 2, \dots$ and `average`, on the fit's
//!   covariance of the effects and placebos; the average total effect has
//!   only its own variance.
//! - [`SynthDidFit`] and [`StaggeredSynthDidFit`]: `att` and the post
//!   periods or event times `rel(e)`, from $e = 0$, each
//!   with the variance of [`SynthDid::variance`](crate::SynthDid::variance)
//!   and no covariance between them. Its kind is
//!   [`VarianceKind::Replicate`], the variance over the jackknife,
//!   placebo or bootstrap replicates.
//! - [`TwoPeriodFit`], [`TripleDidFit`], [`DidCcFit`] and [`MissingDidFit`]:
//!   the term `att`, and [`ContDidFit`] the term `acrt`, on its
//!   influence-function variance.
//! - [`BaconDecomposition`]: each 2x2 estimate, named
//!   `treated(g):untreated(h)` or `treated(g):never`, and `within`, without
//!   standard errors.
//!
//! At the fit's level and without a bootstrap, the intervals of [`AttGtFit`],
//! [`Aggte`] and [`DcdhFit`] are those of the fit to rounding. With a
//! bootstrap or a uniform band the fit's own intervals are the bootstrap's;
//! the table's stay normal and pointwise.

use std::fmt;

use epistat_core::{
    Coefficients, Covariance, Diagnostics, EffectScale, Fitted, Glance, Level, Table, Tidy,
    VarianceKind,
};
use epistat_inference::{Clusters, Influence};

use crate::error::Error;
use crate::inference::did_variance;
use crate::methods::att_gt::{Aggte, AggteType, AttGtFit};
use crate::methods::bacon::BaconDecomposition;
use crate::methods::continuous::ContDidFit;
use crate::methods::dcdh::DcdhFit;
use crate::methods::did_cc::DidCcFit;
use crate::methods::etwfe::{EtwfeFit, EtwfeTerm};
use crate::methods::fe_output::relative_period_name;
use crate::methods::fitted::display;
use crate::methods::imputation::{ImputationFit, ImputationTerm};
use crate::methods::missing_did::MissingDidFit;
use crate::methods::sunab::SunabFit;
use crate::methods::synthdid::{StaggeredSynthDidFit, SynthDidFit};
use crate::methods::triple_did::TripleDidFit;
use crate::methods::twfe::TwfeFit;
use crate::methods::two_period::{TwoByTwoFit, TwoPeriodFit};
use crate::methods::two_stage::TwoStageFit;

fn value(estimate: Option<&epistat_core::Estimate>) -> Option<f64> {
    estimate.map(|e| e.estimate)
}

impl Tidy for TwfeFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .terms()
            .iter()
            .map(|term| relative_period_name(term.relative_period))
            .chain(self.covariate_names.iter().cloned())
            .collect();
        let estimates: Vec<Option<f64>> = self
            .terms()
            .iter()
            .map(|term| value(term.estimate.as_ref()))
            .chain(
                self.covariate_coefficients()
                    .iter()
                    .map(|e| value(e.as_ref())),
            )
            .collect();
        self.table
            .table(names, &estimates, self.covariance(), level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for TwfeFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows(), self.n_rows())
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for TwfeFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "Two-way fixed effects", f)
    }
}

impl Tidy for SunabFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .cells()
            .iter()
            .map(|cell| format!("cohort({}):rel({})", cell.cohort, cell.relative_period))
            .chain(self.covariate_names.iter().cloned())
            .collect();
        let estimates: Vec<Option<f64>> = self
            .cells()
            .iter()
            .map(|cell| value(cell.estimate.as_ref()))
            .chain(
                self.covariate_coefficients()
                    .iter()
                    .map(|e| value(e.as_ref())),
            )
            .collect();
        self.table
            .table(names, &estimates, self.covariance(), level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for SunabFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows() + self.excluded_rows(), self.n_rows())
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for SunabFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "Sun and Abraham event study", f)
    }
}

/// The name of an `etwfe` regression column.
fn etwfe_name(term: EtwfeTerm) -> String {
    match term {
        EtwfeTerm::Intercept => "(Intercept)".to_owned(),
        EtwfeTerm::Cohort(g) => format!("cohort({g})"),
        EtwfeTerm::Period(t) => format!("period({t})"),
        EtwfeTerm::Covariate(k) => format!("x{k}"),
        EtwfeTerm::CohortSlope { cohort, covariate } => format!("cohort({cohort}):x{covariate}"),
        EtwfeTerm::PeriodSlope { period, covariate } => format!("period({period}):x{covariate}"),
        EtwfeTerm::Cell { cohort, period } => format!("cohort({cohort}):period({period})"),
        EtwfeTerm::CellSlope {
            cohort,
            period,
            covariate,
        } => format!("cohort({cohort}):period({period}):x{covariate}"),
    }
}

impl Tidy for EtwfeFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .estimates()
            .iter()
            .map(|c| etwfe_name(c.term))
            .collect();
        let estimates: Vec<Option<f64>> = self
            .estimates()
            .iter()
            .map(|c| value(c.estimate.as_ref()))
            .collect();
        self.table
            .table(names, &estimates, self.covariance(), level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for EtwfeFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows() + self.excluded_rows(), self.n_rows())
            .with_deviance(self.deviance(), None)
            .with_iterations(self.iterations())
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for EtwfeFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "Extended two-way fixed effects", f)
    }
}

impl Tidy for ImputationFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .effects()
            .iter()
            .map(|effect| match effect.term() {
                ImputationTerm::Treated => "treated".to_owned(),
                ImputationTerm::Horizon(h) => relative_period_name(Some(h)),
                ImputationTerm::Weights(k) => format!("weights({k})"),
            })
            .collect();
        let estimates: Vec<Option<f64>> = self
            .effects()
            .iter()
            .map(|effect| value(effect.estimate()))
            .collect();
        self.table
            .table(names, &estimates, self.covariance(), level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for ImputationFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows(), self.n_rows())
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for ImputationFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(
            self,
            "Imputation estimator of Borusyak, Jaravel and Spiess",
            f,
        )
    }
}

impl Tidy for TwoStageFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .terms()
            .iter()
            .map(|term| relative_period_name(term.relative_period))
            .collect();
        let estimates: Vec<Option<f64>> = self
            .terms()
            .iter()
            .map(|term| value(term.estimate.as_ref()))
            .collect();
        self.table
            .table(names, &estimates, self.covariance(), level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for TwoStageFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows(), self.n_rows())
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for TwoStageFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "Two-stage difference-in-differences of Gardner", f)
    }
}

/// The variance kind of the tables built here, or [`Error::Unsupported`] for
/// another.
fn robust_only(variance: VarianceKind) -> Result<(), Error> {
    only(variance, VarianceKind::Robust)
}

/// `variance` when it is the fit's one kind `kind`, or [`Error::Unsupported`].
fn only(variance: VarianceKind, kind: VarianceKind) -> Result<(), Error> {
    if variance == kind {
        Ok(())
    } else {
        Err(Error::Unsupported {
            what: "a coefficient table with another covariance than the fit's; the fit \
                   has one covariance, its default_variance",
        })
    }
}

/// The table of `names` and `estimates` on `covariance`, normal intervals at
/// `level`.
fn normal_table(
    names: Vec<String>,
    estimates: &[Option<f64>],
    covariance: Covariance,
    level: Level,
    variance: VarianceKind,
) -> Result<Coefficients, Error> {
    Ok(epistat_stats::coefficients(
        names,
        estimates,
        covariance,
        level,
        variance,
        EffectScale::Identity,
        None,
    )?)
}

/// The covariance of `columns` terms, term `i` being column `column[i]` of
/// `influence` or no column, clustered by the cluster codes `clusters` as
/// `did` clusters it.
fn influence_covariance(
    influence: &Influence,
    column: &[Option<usize>],
    clusters: Option<&[u32]>,
) -> Result<Covariance, Error> {
    let clusters = clusters.map(Clusters::from_codes);
    let all = did_variance(influence, clusters.as_ref());
    let k = column.len();
    let mut values = vec![None; k * k];
    if let Some(all) = all {
        for (i, a) in column.iter().enumerate() {
            for (j, b) in column.iter().enumerate() {
                if let (Some(a), Some(b)) = (a, b) {
                    values[i * k + j] = all.get(*a, *b);
                }
            }
        }
    }
    Ok(Covariance::new(k, values)?)
}

/// A covariance with `variances` on its diagonal and nothing off it.
fn diagonal(variances: &[Option<f64>]) -> Result<Covariance, Error> {
    let k = variances.len();
    let mut values = vec![None; k * k];
    for (i, v) in variances.iter().enumerate() {
        values[i * k + i] = *v;
    }
    Ok(Covariance::new(k, values)?)
}

/// The columns of the terms that have an estimate, in order, and `None` for
/// the others.
fn columns_of(estimated: impl Iterator<Item = bool>) -> Vec<Option<usize>> {
    let mut next = 0;
    estimated
        .map(|has| {
            has.then(|| {
                next += 1;
                next - 1
            })
        })
        .collect()
}

impl Tidy for AttGtFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        robust_only(variance)?;
        let cells = self.cells();
        let names = cells
            .iter()
            .map(|c| format!("cohort({}):period({})", c.group, c.time))
            .collect();
        let estimates: Vec<Option<f64>> =
            cells.iter().map(|c| value(c.estimate.as_ref())).collect();
        let covariance = if let Some(influence) = self.influence() {
            let column = columns_of(cells.iter().map(|c| c.estimate.is_some()));
            influence_covariance(influence, &column, self.clusters())?
        } else {
            // The cells keep their standard errors.
            let se = cells.iter().map(|c| c.estimate.as_ref()?.se);
            let variances: Vec<Option<f64>> = se.map(|se| Some(se? * se?)).collect();
            diagonal(&variances)?
        };
        normal_table(names, &estimates, covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for AttGtFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let units = self.sample().units.len();
        Glance::new(units, units)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for AttGtFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(
            self,
            "Group-time average treatment effects of Callaway and Sant'Anna",
            f,
        )
    }
}

impl Tidy for Aggte {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        robust_only(variance)?;
        let name = |key: i64| match self.aggregation() {
            AggteType::Dynamic => relative_period_name(Some(key)),
            AggteType::Group => format!("cohort({key})"),
            _ => format!("period({key})"),
        };
        let mut names: Vec<String> = self.points().iter().map(|p| name(p.key)).collect();
        let mut estimates: Vec<Option<f64>> = self
            .points()
            .iter()
            .map(|p| Some(p.estimate.estimate))
            .collect();
        if let Some(overall) = &self.overall {
            names.push("overall".to_owned());
            estimates.push(Some(overall.estimate.estimate));
        }
        let column: Vec<Option<usize>> = (0..estimates.len()).map(Some).collect();
        let covariance = influence_covariance(self.influence(), &column, self.cluster_codes())?;
        normal_table(names, &estimates, covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for Aggte {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let units = self.influence().n_units();
        Glance::new(units, units)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for Aggte {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "Aggregated group-time average treatment effects", f)
    }
}

impl Tidy for DcdhFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        robust_only(variance)?;
        let terms = self
            .effects()
            .iter()
            .map(|t| (format!("effect({})", t.relative_period), t))
            .chain(
                self.placebos()
                    .iter()
                    .map(|t| (format!("placebo({})", -t.relative_period), t)),
            )
            .chain(std::iter::once((
                "average".to_owned(),
                self.average_total_effect(),
            )));
        let (names, estimates): (Vec<String>, Vec<Option<f64>>) = terms
            .map(|(name, term)| (name, value(term.estimate.as_ref())))
            .unzip();
        let k = estimates.len();
        let inner = self.covariance().dim();
        let mut values = vec![None; k * k];
        for i in 0..inner.min(k) {
            for j in 0..inner.min(k) {
                values[i * k + j] = self.covariance().get(i, j);
            }
        }
        values[k * k - 1] = self
            .average_total_effect()
            .estimate
            .and_then(|e| e.se)
            .map(|se| se * se);
        normal_table(
            names,
            &estimates,
            Covariance::new(k, values)?,
            level,
            variance,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for DcdhFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_units(), self.n_units())
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for DcdhFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "de Chaisemartin and D'Haultfoeuille", f)
    }
}

impl Tidy for SynthDidFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        only(variance, VarianceKind::Replicate)?;
        let all = std::iter::once(self.effect()).chain(self.effect_curve());
        let names = std::iter::once("att".to_owned())
            .chain(
                (0_i64..)
                    .zip(self.effect_curve())
                    .map(|(e, _)| relative_period_name(Some(e))),
            )
            .collect();
        let estimates: Vec<Option<f64>> = all.clone().map(|e| Some(e.estimate)).collect();
        let variances: Vec<Option<f64>> = all.map(|e| e.se.map(|se| se * se)).collect();
        normal_table(names, &estimates, diagonal(&variances)?, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Replicate
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for SynthDidFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let units = self.controls().len() + self.treated().len();
        Glance::new(units, units)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for SynthDidFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "Synthetic difference-in-differences", f)
    }
}

impl Tidy for StaggeredSynthDidFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        only(variance, VarianceKind::Replicate)?;
        let all = std::iter::once(self.effect()).chain(self.event_time());
        let names = std::iter::once("att".to_owned())
            .chain(
                (0_i64..)
                    .zip(self.event_time())
                    .map(|(e, _)| relative_period_name(Some(e))),
            )
            .collect();
        let estimates: Vec<Option<f64>> = all.clone().map(|e| Some(e.estimate)).collect();
        let variances: Vec<Option<f64>> = all.map(|e| e.se.map(|se| se * se)).collect();
        normal_table(names, &estimates, diagonal(&variances)?, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Replicate
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for StaggeredSynthDidFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let units = self.controls().len()
            + self
                .cohorts()
                .iter()
                .map(|c| c.treated.len())
                .sum::<usize>();
        Glance::new(units, units)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for StaggeredSynthDidFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "Staggered synthetic difference-in-differences", f)
    }
}

impl Tidy for BaconDecomposition {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        robust_only(variance)?;
        let mut names: Vec<String> = self
            .comparisons()
            .iter()
            .map(|c| match c.untreated {
                Some(h) => format!("treated({}):untreated({h})", c.treated),
                None => format!("treated({}):never", c.treated),
            })
            .collect();
        let mut estimates: Vec<Option<f64>> =
            self.comparisons().iter().map(|c| c.estimate).collect();
        if let Some(within) = self.within() {
            names.push("within".to_owned());
            estimates.push(Some(within.estimate));
        }
        let none = vec![None; estimates.len()];
        normal_table(names, &estimates, diagonal(&none)?, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for BaconDecomposition {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.comparisons().len();
        Glance::new(n, n)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl fmt::Display for BaconDecomposition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        display(self, "Goodman-Bacon decomposition", f)
    }
}

/// The one-term table `att` of an estimate with its own standard error.
fn att_table(
    term: &str,
    estimate: &epistat_core::Estimate,
    level: Level,
    variance: VarianceKind,
) -> Result<Coefficients, Error> {
    robust_only(variance)?;
    normal_table(
        vec![term.to_owned()],
        &[Some(estimate.estimate)],
        diagonal(&[estimate.se.map(|se| se * se)])?,
        level,
        variance,
    )
}

macro_rules! att_fit {
    ($fit:ty, $term:literal, $title:literal, |$this:ident| $n:expr) => {
        impl Tidy for $fit {
            fn coefficients(
                &self,
                level: Level,
                variance: VarianceKind,
            ) -> Result<Coefficients, Error> {
                att_table($term, self.effect(), level, variance)
            }

            fn default_variance(&self) -> VarianceKind {
                VarianceKind::Robust
            }

            fn level(&self) -> Level {
                self.level
            }
        }

        impl Fitted for $fit {
            type Error = Error;

            fn diagnostics(&self) -> &Diagnostics {
                &self.diagnostics
            }

            fn glance(&self) -> Glance {
                let $this = self;
                let n = $n;
                Glance::new(n, n)
            }

            fn to_table(&self) -> Table<'static> {
                epistat_core::Tidy::tidy_table(self)
            }
        }

        impl fmt::Display for $fit {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                display(self, $title, f)
            }
        }
    };
}

att_fit!(
    TwoPeriodFit,
    "att",
    "Two-period difference-in-differences",
    |fit| fit.n_treated() + fit.n_control()
);
att_fit!(
    TwoByTwoFit,
    "att",
    "Two-by-two difference in means",
    |fit| fit.n()
);
att_fit!(
    TripleDidFit,
    "att",
    "Triple difference-in-differences",
    |fit| fit.influence().n_units()
);
att_fit!(
    DidCcFit,
    "att",
    "Difference-in-differences under compositional changes",
    |fit| fit.n_treated_post() + fit.n_treated_pre() + fit.n_control_post() + fit.n_control_pre()
);
att_fit!(
    MissingDidFit,
    "att",
    "Difference-in-differences with the pre-treatment outcome missing at random",
    |fit| fit.n_treated() + fit.n_control()
);
att_fit!(
    ContDidFit,
    "acrt",
    "Average causal response on the treated",
    |fit| fit.n_treated() + fit.n_control()
);

#[cfg(test)]
mod tests {
    use epistat_core::{Classify, Concept, Estimate};

    use super::*;
    use crate::engine::StaggeredPanel;

    /// Thirty units over six periods in three cohorts and a never-treated
    /// group, with an effect that grows with event time and unit noise.
    /// Unit, period, cohort, outcome and cluster columns.
    type Columns = (Vec<u32>, Vec<i64>, Vec<Option<i64>>, Vec<f64>, Vec<u32>);

    fn panel_columns() -> Columns {
        let (mut unit, mut period, mut cohort, mut y, mut cluster) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for u in 0..40_u32 {
            let g = match u % 4 {
                0 => Some(3),
                1 => Some(4),
                2 => Some(5),
                _ => None,
            };
            for t in 1..=6_i64 {
                unit.push(u);
                period.push(t);
                cohort.push(g);
                cluster.push(u / 2);
                let effect = g
                    .filter(|&g| t >= g)
                    .map_or(0.0, |g| 1.0 + 0.5 * (t - g) as f64);
                let noise = f64::from((u * 7 + u32::try_from(t).unwrap() * 3) % 11) / 10.0;
                y.push(f64::from(u % 5) + 0.3 * t as f64 + effect + noise);
            }
        }
        (unit, period, cohort, y, cluster)
    }

    /// At the fit's own level the table repeats the fit's estimates.
    fn check(table: &Coefficients, estimates: &[Option<Estimate>]) {
        assert_eq!(table.terms().len(), estimates.len());
        for (term, estimate) in table.terms().iter().zip(estimates) {
            match (term.estimate, estimate) {
                (Some(a), Some(b)) => {
                    assert_eq!(a.estimate.to_bits(), b.estimate.to_bits(), "{}", term.name);
                    let (sa, sb) = (a.se.unwrap(), b.se.unwrap());
                    assert!((sa - sb).abs() <= 1e-14 * sb, "{}", term.name);
                    let (la, lb) = (a.lower().unwrap(), b.lower().unwrap());
                    assert!((la - lb).abs() <= 1e-12 * (1.0 + lb.abs()), "{}", term.name);
                }
                (None, None) => {}
                other => panic!("{}: {other:?}", term.name),
            }
        }
    }

    #[test]
    fn tables_repeat_the_fits_at_their_level() {
        let (unit, period, cohort, y, cluster) = panel_columns();
        let panel = StaggeredPanel::builder(&unit, &period, &cohort, &y)
            .cluster(&cluster)
            .build()
            .unwrap();

        let twfe = crate::twfe::Twfe::new().fit_data(&panel).unwrap();
        let table = twfe.tidy().unwrap();
        let mut own: Vec<Option<Estimate>> = twfe.terms().iter().map(|t| t.estimate).collect();
        own.extend(twfe.covariate_coefficients().iter().copied());
        check(&table, &own);
        assert_eq!(twfe.default_variance(), VarianceKind::Robust);
        assert_eq!(
            twfe.coefficients(Level::default(), VarianceKind::ModelBased)
                .unwrap_err()
                .code(),
            Concept::UnsupportedOption
        );
        assert_eq!(twfe.glance().n, panel.len());

        let sunab = crate::sunab::Sunab::new(crate::sunab::SunabComparison::NeverTreated)
            .fit_data(&panel)
            .unwrap();
        let own: Vec<Option<Estimate>> = sunab
            .cells()
            .iter()
            .map(|c| c.estimate)
            .chain(sunab.covariate_coefficients().iter().copied())
            .collect();
        check(&sunab.tidy().unwrap(), &own);

        let etwfe = crate::etwfe::Etwfe::new(crate::etwfe::EtwfeComparison::NotYetTreated)
            .fit_data(&panel)
            .unwrap();
        let own: Vec<Option<Estimate>> = etwfe.estimates().iter().map(|c| c.estimate).collect();
        check(&etwfe.tidy().unwrap(), &own);

        let two_stage = crate::two_stage::TwoStage::new().fit_data(&panel).unwrap();
        let own: Vec<Option<Estimate>> = two_stage.terms().iter().map(|t| t.estimate).collect();
        check(&two_stage.tidy().unwrap(), &own);

        let imputation = crate::imputation::Imputation::new()
            .fit_data(&panel)
            .unwrap();
        let own: Vec<Option<Estimate>> = imputation
            .effects()
            .iter()
            .map(|e| e.estimate().copied())
            .collect();
        check(&imputation.tidy().unwrap(), &own);
    }

    #[test]
    fn the_estimand_tables_repeat_the_fits_at_their_level() {
        let (unit, period, cohort, y, cluster) = panel_columns();
        for clustered in [false, true] {
            let builder = StaggeredPanel::builder(&unit, &period, &cohort, &y);
            let builder = if clustered {
                builder.cluster(&cluster)
            } else {
                builder
            };
            let panel = builder.build().unwrap();
            let fit = crate::att_gt::AttGt::new(crate::att_gt::Comparison::NeverTreated)
                .cells(epistat_core::CellFailure::Skip)
                .fit_data(&panel)
                .unwrap();
            let own: Vec<Option<Estimate>> = fit.cells().iter().map(|c| c.estimate).collect();
            let table = fit.tidy().unwrap();
            check(&table, &own);
            assert!(table.get("cohort(3):period(4)").is_some());
            assert_eq!(fit.default_variance(), VarianceKind::Robust);
            assert_eq!(
                fit.coefficients(Level::default(), VarianceKind::ModelBased)
                    .unwrap_err()
                    .code(),
                Concept::UnsupportedOption
            );
            for aggregation in [
                crate::att_gt::AggteType::Dynamic,
                crate::att_gt::AggteType::Group,
                crate::att_gt::AggteType::Calendar,
                crate::att_gt::AggteType::Simple,
            ] {
                let aggte = fit
                    .aggregate(&crate::att_gt::Aggregation::new(aggregation))
                    .unwrap();
                let own: Vec<Option<Estimate>> = aggte
                    .points()
                    .iter()
                    .map(|p| Some(p.estimate))
                    .chain(aggte.overall.as_ref().map(|o| Some(o.estimate)))
                    .collect();
                check(&aggte.tidy().unwrap(), &own);
            }
        }
    }

    #[test]
    fn the_other_estimators_have_tables() {
        let (unit, period, cohort, y, _) = panel_columns();
        let treatment: Vec<Option<f64>> = period
            .iter()
            .zip(&cohort)
            .map(|(&t, g)| Some(f64::from(u8::from(g.is_some_and(|g| t >= g)))))
            .collect();
        let outcome: Vec<Option<f64>> = y.iter().copied().map(Some).collect();
        let switching =
            crate::engine::SwitchingPanel::builder(&unit, &period, &outcome, &treatment)
                .build()
                .unwrap();
        let dcdh = crate::dcdh::Dcdh::new()
            .effects(2)
            .placebo(1)
            .fit_data(&switching)
            .unwrap();
        let own: Vec<Option<Estimate>> = dcdh
            .effects()
            .iter()
            .chain(dcdh.placebos())
            .chain(std::iter::once(dcdh.average_total_effect()))
            .map(|t| t.estimate)
            .collect();
        let table = dcdh.tidy().unwrap();
        check(&table, &own);
        assert!(table.get("placebo(1)").is_some() && table.get("average").is_some());

        // One adoption period for synthdid: the cohort first treated in 4.
        let keep: Vec<usize> = (0..unit.len())
            .filter(|&i| cohort[i].is_none_or(|g| g == 4))
            .collect();
        let pick =
            |column: &dyn Fn(usize) -> f64| keep.iter().map(|&i| column(i)).collect::<Vec<_>>();
        let (u, t): (Vec<u32>, Vec<i64>) = keep.iter().map(|&i| (unit[i], period[i])).unzip();
        let g: Vec<Option<i64>> = keep.iter().map(|&i| cohort[i]).collect();
        let yy = pick(&|i| y[i]);
        let panel = StaggeredPanel::builder(&u, &t, &g, &yy).build().unwrap();
        let synth = crate::synthdid::SynthDid::new().fit_data(&panel).unwrap();
        let table = synth.tidy().unwrap();
        assert_eq!(table.terms().len(), 1 + synth.effect_curve().len());
        assert_eq!(table.variance(), VarianceKind::Replicate);
        assert!(
            synth
                .coefficients(Level::default(), VarianceKind::Robust)
                .is_err()
        );
        assert_eq!(
            table
                .get("att")
                .unwrap()
                .estimate
                .unwrap()
                .estimate
                .to_bits(),
            synth.effect().estimate.to_bits()
        );

        let panel = StaggeredPanel::builder(&unit, &period, &cohort, &y)
            .build()
            .unwrap();
        let bacon = crate::bacon::Bacon::new().fit_data(&panel).unwrap();
        let table = bacon.tidy().unwrap();
        assert_eq!(table.terms().len(), bacon.comparisons().len());
        for (term, comparison) in table.terms().iter().zip(bacon.comparisons()) {
            assert_eq!(term.estimate.map(|e| e.estimate), comparison.estimate);
            assert_eq!(term.estimate.and_then(|e| e.se), None);
        }
    }
}
