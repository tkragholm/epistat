//! The coefficient tables of the fixed-effects fits, [`Tidy`] as every
//! epistat fit implements it.
//!
//! Each table holds the coefficients with the covariance the fit reports:
//! the clustered covariance, [`VarianceKind::Robust`], except for `etwfe`
//! with `vcov = "iid"`, [`VarianceKind::ModelBased`]. Its intervals use the
//! reference distribution of the fit's own intervals: Student t with the
//! degrees of freedom of `fixest` for the linear regressions, the normal for
//! the imputation estimator and the Poisson and logit `etwfe` models. At the
//! fit's level the table's intervals are those of the fit. Terms are named
//! `rel(e)` for relative period `e`, `treated` for a static coefficient,
//! `cohort(g):rel(e)` for a Sun and Abraham cell and `x0`, `x1`, ... for the
//! covariates.

use epistat_core::{Coefficients, Glance, Level, Tidy, VarianceKind};

use crate::error::Error;
use crate::methods::etwfe::{EtwfeFit, EtwfeTerm};
use crate::methods::fe_output::{covariate_names, relative_period_name};
use crate::methods::imputation::{Imputation, ImputationTerm};
use crate::methods::sunab::SunabFit;
use crate::methods::twfe::TwfeFit;
use crate::methods::two_stage::TwoStage;

fn value(estimate: Option<&epistat_core::Estimate>) -> Option<f64> {
    estimate.map(|e| e.estimate)
}

impl Tidy for TwfeFit {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .terms
            .iter()
            .map(|term| relative_period_name(term.relative_period))
            .chain(covariate_names(self.covariate_coefficients.len()))
            .collect();
        let estimates: Vec<Option<f64>> = self
            .terms
            .iter()
            .map(|term| value(term.estimate.as_ref()))
            .chain(
                self.covariate_coefficients
                    .iter()
                    .map(|e| value(e.as_ref())),
            )
            .collect();
        self.table
            .table(names, &estimates, &self.covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_rows, true)
    }
}

impl Tidy for SunabFit {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .cells
            .iter()
            .map(|cell| format!("cohort({}):rel({})", cell.cohort, cell.relative_period))
            .chain(covariate_names(self.covariate_coefficients.len()))
            .collect();
        let estimates: Vec<Option<f64>> = self
            .cells
            .iter()
            .map(|cell| value(cell.estimate.as_ref()))
            .chain(
                self.covariate_coefficients
                    .iter()
                    .map(|e| value(e.as_ref())),
            )
            .collect();
        self.table
            .table(names, &estimates, &self.covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows + self.excluded_rows, self.n_rows, true)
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
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .coefficients
            .iter()
            .map(|c| etwfe_name(c.term))
            .collect();
        let estimates: Vec<Option<f64>> = self
            .coefficients
            .iter()
            .map(|c| value(c.estimate.as_ref()))
            .collect();
        self.table
            .table(names, &estimates, &self.covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn glance(&self) -> Glance {
        Glance::new(
            self.n_rows + self.excluded_rows,
            self.n_rows,
            self.converged,
        )
        .with_deviance(self.deviance, None)
        .with_iterations(self.iterations)
    }
}

impl Tidy for Imputation {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .effects
            .iter()
            .map(|effect| match effect.term {
                ImputationTerm::Treated => "treated".to_owned(),
                ImputationTerm::Horizon(h) => relative_period_name(Some(h)),
                ImputationTerm::Weights(k) => format!("weights({k})"),
            })
            .collect();
        let estimates: Vec<Option<f64>> = self
            .effects
            .iter()
            .map(|effect| value(effect.estimate.as_ref()))
            .collect();
        self.table
            .table(names, &estimates, &self.covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_rows, true)
    }
}

impl Tidy for TwoStage {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let names = self
            .terms
            .iter()
            .map(|term| relative_period_name(term.relative_period))
            .collect();
        let estimates: Vec<Option<f64>> = self
            .terms
            .iter()
            .map(|term| value(term.estimate.as_ref()))
            .collect();
        self.table
            .table(names, &estimates, &self.covariance, level, variance)
    }

    fn default_variance(&self) -> VarianceKind {
        self.table.variance
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_rows, true)
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::{Classify, Estimate};

    use super::*;
    use crate::StaggeredPanel;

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
            .clusters(&cluster)
            .build()
            .unwrap();

        let twfe = crate::twfe::fit(&panel, &crate::twfe::TwfeOptions::default()).unwrap();
        let table = twfe.tidy().unwrap();
        let mut own: Vec<Option<Estimate>> = twfe.terms.iter().map(|t| t.estimate).collect();
        own.extend(twfe.covariate_coefficients.iter().copied());
        check(&table, &own);
        assert_eq!(twfe.default_variance(), VarianceKind::Robust);
        assert_eq!(
            twfe.coefficients(Level::default(), VarianceKind::ModelBased)
                .unwrap_err()
                .code(),
            "did.unsupported"
        );
        assert_eq!(twfe.glance().n, panel.len());

        let sunab = crate::sunab::fit(&panel, &crate::sunab::SunabOptions::default()).unwrap();
        let own: Vec<Option<Estimate>> = sunab
            .cells
            .iter()
            .map(|c| c.estimate)
            .chain(sunab.covariate_coefficients.iter().copied())
            .collect();
        check(&sunab.tidy().unwrap(), &own);

        let etwfe = crate::etwfe::fit(&panel, &crate::etwfe::EtwfeOptions::default()).unwrap();
        let own: Vec<Option<Estimate>> = etwfe.coefficients.iter().map(|c| c.estimate).collect();
        check(&etwfe.tidy().unwrap(), &own);

        let two_stage =
            crate::two_stage::estimate(&panel, &crate::two_stage::TwoStageOptions::default())
                .unwrap();
        let own: Vec<Option<Estimate>> = two_stage.terms.iter().map(|t| t.estimate).collect();
        check(&two_stage.tidy().unwrap(), &own);

        let imputation =
            crate::imputation::estimate(&panel, &crate::imputation::ImputationOptions::default())
                .unwrap();
        let own: Vec<Option<Estimate>> = imputation.effects.iter().map(|e| e.estimate).collect();
        check(&imputation.tidy().unwrap(), &own);
    }
}
