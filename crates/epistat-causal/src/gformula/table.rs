//! The person-period table of the g-formula read from a [`Table`] by the
//! names of its columns.

use epistat_core::{CodeOrder, Panel, Role, Table};

use super::{
    Covariate, GFormula, GFormulaMediation, GFormulaOptions, Intervention, NaturalEffects,
    Outcome, PersonPeriods, gformula, gformula_mediation,
};
use crate::error::{Error, Result};

/// The person-period table of [`gformula`] and [`gformula_mediation`] read
/// from a table: the person, the period and the baseline and time-varying
/// variables by name, with the position of each variable for the
/// [`Term`](super::Term)s of the models and the rules of the strategies.
///
/// Each person's rows lie together, in the periods `0, 1, 2, ...`; persons
/// are simulated in the order of their first rows. The models and the
/// strategies read the history through closures, so they stay engine
/// values built with the positions this table gives.
///
/// ```
/// use epistat_causal::gformula::{
///     Covariate, CovariateKind, GFormulaData, GFormulaOptions, Intervention, Outcome, Term,
/// };
/// use epistat_core::{Seed, Table};
///
/// let (persons, periods) = (200, 3);
/// let n = persons * periods;
/// let id: Vec<u32> = (0..n).map(|r| (r / periods) as u32).collect();
/// let t: Vec<i64> = (0..n).map(|r| (r % periods) as i64).collect();
/// let l: Vec<f64> = (0..n).map(|r| ((r * 7) % 11) as f64 / 10.0).collect();
/// let a: Vec<f64> = (0..n).map(|r| f64::from(u8::from((r * 13) % 10 < 4))).collect();
/// let y: Vec<bool> = (0..n).map(|r| (r * 17) % 23 == 0).collect();
/// let table = Table::builder()
///     .u32("id", &id).i64("t", &t).f64("l", &l).f64("a", &a).bool("y", &y)
///     .build()?;
/// let data = GFormulaData::read(&table, "id", "t", &[], &["l", "a"])?;
/// let (l, a) = (data.time_varying("l")?, data.time_varying("a")?);
/// let covariates = [
///     Covariate { kind: CovariateKind::Normal, terms: vec![Term::Intercept, Term::Lag(l, 1)], restriction: None },
///     Covariate { kind: CovariateKind::Binary, terms: vec![Term::Intercept, Term::Current(l)], restriction: None },
/// ];
/// let event = data.events("y")?;
/// let outcome = Outcome::Survival {
///     event: &event,
///     terms: vec![Term::Intercept, Term::Current(l), Term::Current(a)],
///     competing: None,
///     censoring: None,
/// };
/// let always = Intervention::set(a, 1.0);
/// let fit = data.gformula(&covariates, &outcome, &[always], &GFormulaOptions::new(Seed(1)))?;
/// assert_eq!(fit.strategies.len(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct GFormulaData<'d, 't> {
    table: &'d Table<'t>,
    unit: Vec<u32>,
    period: Vec<i64>,
    baseline_names: Vec<String>,
    baseline: Vec<Vec<f64>>,
    time_varying_names: Vec<String>,
    time_varying: Vec<Vec<f64>>,
}

/// The values of a numeric column, a null read as NaN, which the g-formula
/// refuses in a variable and takes as a missing outcome.
fn numbers(table: &Table<'_>, role: &'static str, name: &str) -> Result<Vec<f64>> {
    let col = Role::new(role, name).numeric(table)?;
    Ok(col.iter().map(|v| v.unwrap_or(f64::NAN)).collect())
}

impl<'d, 't> GFormulaData<'d, 't> {
    /// The person in the column `unit`, the period in the column `period`
    /// (an integer column, or whole numbers), and the variables, each a
    /// number, with a null read as NaN.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column missing or of a kind its role cannot
    /// read, a period that is not a whole number and rows not together by
    /// person and in increasing period.
    pub fn read(
        table: &'d Table<'t>,
        unit: &str,
        period: &str,
        baseline: &[&str],
        time_varying: &[&str],
    ) -> Result<Self> {
        let unit = Role::new("unit", unit).code(table, CodeOrder::FirstSeen)?;
        let unit = unit.codes().values().to_vec();
        let period = crate::bind::periods(table, period)?;
        Panel::new(&unit, &period)?;
        let read = |names: &[&str], role| -> Result<Vec<Vec<f64>>> {
            names.iter().map(|name| numbers(table, role, name)).collect()
        };
        Ok(Self {
            table,
            baseline: read(baseline, "baseline")?,
            time_varying: read(time_varying, "time_varying")?,
            baseline_names: baseline.iter().map(|&s| s.to_owned()).collect(),
            time_varying_names: time_varying.iter().map(|&s| s.to_owned()).collect(),
            unit,
            period,
        })
    }

    /// The position of the baseline variable `name`, for
    /// [`Term::Baseline`](super::Term::Baseline).
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a name not among the baseline variables.
    pub fn baseline(&self, name: &str) -> Result<usize> {
        self.baseline_names
            .iter()
            .position(|n| n == name)
            .ok_or_else(|| Error::invalid("baseline", "a name among the baseline variables read"))
    }

    /// The position of the time-varying variable `name`, for the terms that
    /// read it and the rules that set it.
    ///
    /// # Errors
    ///
    /// [`Error::Invalid`] for a name not among the time-varying variables.
    pub fn time_varying(&self, name: &str) -> Result<usize> {
        self.time_varying_names.iter().position(|n| n == name).ok_or_else(|| {
            Error::invalid("time_varying", "a name among the time-varying variables read")
        })
    }

    /// The column `name` of the table as an event indicator: a bool, or 0
    /// and 1.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column missing, of another kind or with a
    /// null.
    pub fn events(&self, name: &str) -> Result<Vec<bool>> {
        let col = Role::new("event", name).binary(self.table)?;
        Ok(col.values().to_vec())
    }

    /// The column `name` of the table as a numeric outcome, a null read as
    /// NaN, a missing outcome.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column missing or of a kind that is not a
    /// number.
    pub fn values(&self, name: &str) -> Result<Vec<f64>> {
        numbers(self.table, "outcome", name)
    }

    fn with_periods<R>(&self, f: impl FnOnce(&PersonPeriods<'_>) -> Result<R>) -> Result<R> {
        let baseline: Vec<&[f64]> = self.baseline.iter().map(Vec::as_slice).collect();
        let time_varying: Vec<&[f64]> = self.time_varying.iter().map(Vec::as_slice).collect();
        let data = PersonPeriods {
            key: Panel::new(&self.unit, &self.period)?,
            baseline: &baseline,
            time_varying: &time_varying,
        };
        f(&data)
    }

    /// [`gformula`] on the table.
    ///
    /// # Errors
    ///
    /// Those of [`gformula`].
    pub fn gformula(
        &self,
        covariates: &[Covariate],
        outcome: &Outcome<'_>,
        interventions: &[Intervention],
        options: &GFormulaOptions,
    ) -> Result<GFormula> {
        self.with_periods(|data| gformula(data, covariates, outcome, interventions, options))
    }

    /// [`gformula_mediation`] on the table.
    ///
    /// # Errors
    ///
    /// Those of [`gformula_mediation`].
    pub fn gformula_mediation(
        &self,
        covariates: &[Covariate],
        outcome: &Outcome<'_>,
        interventions: &[Intervention],
        effects: &NaturalEffects,
        options: &GFormulaOptions,
    ) -> Result<GFormulaMediation> {
        self.with_periods(|data| {
            gformula_mediation(data, covariates, outcome, interventions, effects, options)
        })
    }
}
