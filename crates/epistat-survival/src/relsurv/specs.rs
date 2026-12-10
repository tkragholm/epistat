//! The specifications of relative survival: the cohort, its follow-up and
//! the columns that map it onto a rate table by name, as `relsurv` and
//! `survival::survexp` take them with `ratetable` and `rmap`.
//!
//! Every door reads the follow-up in its own unit and puts it in the unit of
//! the rate table, and the times of the results are in the table's unit.

use core::fmt;

use epistat_core::curve::{CurveRow, Measure};
use epistat_core::role::Role;
use epistat_core::{
    CodeOrder, Curve, Diagnostics, FitError, FitPolicy, Fitted, Glance, Horizon, Level, Missing,
    Table, Test,
};
use epistat_linalg::Mat;
use epistat_linalg::design::{Design, Intercept, Terms};

use super::{
    CrudeMortality, ExcessFit, ExcessOptions, ExpectedCurve, ExpectedHazard, ExpectedMethod, Grid,
    NetMethod, NetOptions, NetSurvival, NetSurvivalTest, NetTransform, StandardisedNet,
    crude_mortality, excess_hazard, expected_survival, net_survival, net_survival_test,
    standardise_net,
};
use crate::error::{Error, Result};
use crate::ratetable::{OnTable, RateTable, on_table};
use crate::surv::{Surv, SurvData};

/// One pair of `rmap`: a dimension of the rate table and the cohort column
/// that gives it. A pair of strings converts, so `.rmap([("age", "age_days"),
/// ("year", "entry_date")])` names the map.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RmapEntry {
    dimension: String,
    column: String,
}

impl RmapEntry {
    /// The dimension `dimension` of the rate table, read from the cohort
    /// column `column`.
    pub fn new(dimension: impl Into<String>, column: impl Into<String>) -> Self {
        Self {
            dimension: dimension.into(),
            column: column.into(),
        }
    }

    /// The dimension of the rate table.
    #[must_use]
    pub fn dimension(&self) -> &str {
        &self.dimension
    }

    /// The cohort column that gives the dimension.
    #[must_use]
    pub fn column(&self) -> &str {
        &self.column
    }
}

impl<A: Into<String>, B: Into<String>> From<(A, B)> for RmapEntry {
    fn from((dimension, column): (A, B)) -> Self {
        Self::new(dimension, column)
    }
}

/// A cohort read onto a rate table: the rows kept, their strata or groups,
/// and the expected hazard of each row.
struct Cohort<'t> {
    on: OnTable<'t>,
    groups: Option<Vec<u32>>,
    labels: Vec<String>,
    potential: Option<Vec<f64>>,
}

/// What a door reads besides the follow-up and the map.
struct Read<'a> {
    groups: Option<&'a str>,
    potential: Option<&'a str>,
    extra: Vec<&'a str>,
    order: CodeOrder,
    missing: Missing,
}

impl<'t> Cohort<'t> {
    fn read(
        table: &RateTable,
        surv: &Surv,
        rmap: &[RmapEntry],
        read: &Read<'_>,
        data: &Table<'t>,
    ) -> Result<Self> {
        let mut extra: Vec<&str> = read.extra.clone();
        extra.extend(read.groups);
        extra.extend(read.potential);
        let map: Vec<(String, String)> = rmap
            .iter()
            .map(|e| (e.dimension.clone(), e.column.clone()))
            .collect();
        let on = on_table(table, surv, &map, None, read.missing, &extra, data)?;
        let cohort = on.kept.table(data);
        let (groups, labels) = match read.groups {
            Some(column) => {
                let coded = Role::new("strata", column)
                    .code(cohort, read.order)
                    .map_err(Error::Input)?;
                let labels = (0..coded.n_codes())
                    .map(|k| {
                        coded
                            .label(u32::try_from(k).unwrap_or(u32::MAX))
                            .map_or_else(String::new, |l| l.to_string())
                    })
                    .collect();
                (Some(coded.codes().values().to_vec()), labels)
            }
            None => (None, vec!["all".to_owned()]),
        };
        let potential = read
            .potential
            .map(|column| {
                Role::new("potential", column)
                    .numeric(cohort)
                    .map(|values| on.rescale(values.values()))
                    .map_err(Error::Input)
            })
            .transpose()?;
        Ok(Self {
            on,
            groups,
            labels,
            potential,
        })
    }

    fn data(&self, strata: bool) -> Result<SurvData<'_>> {
        self.on
            .data(if strata { self.groups.as_deref() } else { None })
    }

    fn hazard(&self, table: &RateTable, data: &SurvData<'_>) -> Result<ExpectedHazard> {
        ExpectedHazard::from_table(table, data, &self.on.origins(), &self.on.levels())
    }

    fn label(&self, code: u32) -> String {
        self.labels
            .get(code as usize)
            .cloned()
            .unwrap_or_else(|| code.to_string())
    }

    fn diagnostics(&self) -> Diagnostics {
        let mut diagnostics = Diagnostics::default();
        self.on.kept.record(&mut diagnostics);
        diagnostics
    }

    /// Horizons in the follow-up's unit or their own, in the table's unit.
    fn times(&self, horizons: &[Horizon]) -> Result<Vec<f64>> {
        let times = crate::bind::horizon_times(horizons, Some(self.on.unit))?;
        Ok(self.on.rescale(&times))
    }
}

/// One series of a curve: its group, its state and its rows.
struct Series {
    group: String,
    state: &'static str,
    rows: Vec<CurveRow>,
}

fn build_curve(
    measure: Measure,
    level: Level,
    unit: epistat_core::TimeUnit,
    series: Vec<Series>,
) -> Result<Curve> {
    let mut curve = Curve::builder(measure, level);
    curve.unit(unit);
    for s in series {
        let Some(last) = s.rows.last() else {
            continue;
        };
        let end = last.time;
        curve.series(&s.group, s.state, 0.0, end)?;
        if s.rows[0].time > 0.0 {
            // Every series starts at time 0 with nothing yet happened, as
            // survfit's curves start at their origin.
            let start = match measure {
                Measure::Survival => 1.0,
                _ => 0.0,
            };
            curve.row(
                CurveRow::new(0.0, start)
                    .with_se(Some(0.0))
                    .with_interval(Some(start), Some(start)),
            )?;
        }
        for row in s.rows {
            curve.row(row)?;
        }
    }
    Ok(curve.build()?)
}

epistat_core::spec! {
    /// Net survival by Pohar Perme or Ederer II, or relative survival by
    /// Ederer I or Hakulinen, R's `relsurv::rs.surv(Surv(time, status) ~
    /// strata, data, ratetable, rmap, method)`: the follow-up, the strata
    /// and the columns of the rate table's dimensions by name.
    ///
    /// [`fit`](Self::fit) takes the cohort and the rate table and gives an
    /// [`RsSurvFit`], one curve per stratum, in the table's unit of time.
    /// See the [module documentation](super).
    #[derive(Clone, Debug, PartialEq)]
    pub struct RsSurv {
        required {
            /// The follow-up, with its time unit: the exit time, the entry
            /// time and the status, 1 for death from any cause.
            surv / get_surv: Surv, r "formula";
            /// The cohort column of each dimension of the rate table, as
            /// pairs of the dimension and the column, such as
            /// `[("age", "age"), ("year", "year")]`.
            rmap / get_rmap: Vec<RmapEntry> as list, r "rmap";
        }
        optional {
            /// The estimator.
            method / get_method: NetMethod = NetMethod::PoharPerme, r "method";
            /// The time points: the distinct exit times, or intervals of a
            /// width in the table's unit.
            grid / get_grid: Grid = Grid::EventTimes, r "precision";
            /// The level of the limits.
            level / get_level: Level = Level::P95, r "conf.int";
            /// The scale of the limits.
            conf_type / get_conf_type: NetTransform = NetTransform::LogLog, r "conf.type";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata, one curve each.
            strata / get_strata: String as into, r "formula";
            /// The column of the potential follow-up, in the follow-up's
            /// unit, which Hakulinen's method needs.
            potential / get_potential: String as into, r "fin.date";
        }
    }
}

impl RsSurv {
    /// The curves of `data` under `ratetable`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, a map that does not match the table's dimensions, and the
    /// errors of [`engine::relsurv::net_survival`](crate::engine::relsurv::net_survival).
    pub fn fit(&self, data: &Table<'_>, ratetable: &RateTable) -> Result<RsSurvFit> {
        let cohort = Cohort::read(
            ratetable,
            self.get_surv(),
            self.get_rmap(),
            &Read {
                groups: self.get_strata().map(String::as_str),
                potential: self.get_potential().map(String::as_str),
                extra: Vec::new(),
                order: *self.get_code_order(),
                missing: *self.get_missing(),
            },
            data,
        )?;
        let surv = cohort.data(true)?;
        let mut hazard = cohort.hazard(ratetable, &surv)?;
        if let Some(potential) = &cohort.potential {
            hazard = hazard.with_potential(potential);
        }
        let opts = NetOptions {
            method: *self.get_method(),
            grid: *self.get_grid(),
            level: *self.get_level(),
            transform: *self.get_conf_type(),
        };
        let curves = net_survival(&surv, &hazard, &opts)?;
        let labels: Vec<String> = curves.iter().map(|c| cohort.label(c.stratum)).collect();
        let series = curves
            .iter()
            .zip(&labels)
            .map(|(c, label)| Series {
                group: label.clone(),
                state: "net",
                rows: (0..c.times.len())
                    .map(|i| {
                        CurveRow::new(c.times[i], c.survival[i])
                            .with_interval(c.lower[i], c.upper[i])
                            .with_n_at_risk(Some(c.n_at_risk[i]))
                    })
                    .collect(),
            })
            .collect();
        let curve = build_curve(Measure::Survival, opts.level, cohort.on.table_unit, series)?;
        Ok(RsSurvFit {
            curves,
            labels,
            curve,
            level: opts.level,
            transform: opts.transform,
            diagnostics: cohort.diagnostics(),
        })
    }
}

/// The net or relative survival of each stratum, made by [`RsSurv`].
#[derive(Clone, Debug, PartialEq)]
pub struct RsSurvFit {
    curves: Vec<NetSurvival>,
    labels: Vec<String>,
    curve: Curve,
    level: Level,
    transform: NetTransform,
    diagnostics: Diagnostics,
}

impl RsSurvFit {
    /// The curve of each stratum, with its label.
    pub fn groups(&self) -> impl ExactSizeIterator<Item = (&str, &NetSurvival)> + '_ {
        self.labels.iter().map(String::as_str).zip(&self.curves)
    }

    /// The curves as one [`Curve`], a series per stratum.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }

    /// The net survival standardised over the strata with `weights`, one
    /// per stratum in the order of [`groups`](Self::groups), such as a row
    /// of [`ICSS`](super::ICSS) for strata of age groups, at `times` in the
    /// table's unit.
    ///
    /// # Errors
    ///
    /// As [`engine::relsurv::standardise_net`](crate::engine::relsurv::standardise_net).
    pub fn standardise(&self, weights: &[f64], times: &[f64]) -> Result<StandardisedNet> {
        standardise_net(&self.curves, weights, times, self.level, self.transform)
    }
}

impl AsRef<Curve> for RsSurvFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}

impl Fitted for RsSurvFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the numbers at risk at the start are whole counts of persons"
    )]
    fn glance(&self) -> Glance {
        let n = self
            .curves
            .iter()
            .map(|c| c.n_at_risk.first().copied().unwrap_or(0.0))
            .sum::<f64>();
        Glance::new(n as usize, n as usize)
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

impl fmt::Display for RsSurvFit {
    /// The last value of each stratum's curve.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Net survival")?;
        for (label, c) in self.groups() {
            if let (Some(t), Some(s)) = (c.times.last(), c.survival.last()) {
                write!(f, "\n  {label}: {s:.4} at {t}")?;
            }
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

/// The method of [`Survexp`], `method` of `survexp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum SurvexpMethod {
    /// Ederer I, `"ederer"`.
    #[default]
    EdererI,
    /// Hakulinen, `"hakulinen"`, with the potential follow-up of
    /// [`Survexp::potential`].
    Hakulinen,
    /// The conditional curve of Ederer II, `"conditional"`.
    Conditional,
}

epistat_core::spec! {
    /// The expected survival of a cohort under a rate table, R's
    /// `survival::survexp(~ strata, data, ratetable, rmap, times, method)`.
    ///
    /// [`fit`](Self::fit) gives a [`SurvexpFit`], one curve per stratum at
    /// the horizons, in the table's unit of time.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Survexp {
        required {
            /// The follow-up, with its time unit.
            surv / get_surv: Surv, r "formula";
            /// The cohort column of each dimension of the rate table.
            rmap / get_rmap: Vec<RmapEntry> as list, r "rmap";
            /// The times of the curve.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
        }
        optional {
            /// The method.
            method / get_method: SurvexpMethod = SurvexpMethod::EdererI, r "method";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata, one curve each.
            strata / get_strata: String as into, r "formula";
            /// The column of the potential follow-up, in the follow-up's
            /// unit, for Hakulinen's method.
            potential / get_potential: String as into, r _;
        }
    }
}

impl Survexp {
    /// The expected survival of `data` under `ratetable`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, Hakulinen's method without the potential follow-up, and the
    /// errors of [`engine::relsurv::expected_survival`](crate::engine::relsurv::expected_survival).
    pub fn fit(&self, data: &Table<'_>, ratetable: &RateTable) -> Result<SurvexpFit> {
        let cohort = Cohort::read(
            ratetable,
            self.get_surv(),
            self.get_rmap(),
            &Read {
                groups: self.get_strata().map(String::as_str),
                potential: self.get_potential().map(String::as_str),
                extra: Vec::new(),
                order: *self.get_code_order(),
                missing: *self.get_missing(),
            },
            data,
        )?;
        let surv = cohort.data(true)?;
        let hazard = cohort.hazard(ratetable, &surv)?;
        let times = cohort.times(self.get_horizons())?;
        let method = match self.get_method() {
            SurvexpMethod::EdererI => ExpectedMethod::EdererI,
            SurvexpMethod::Conditional => ExpectedMethod::Conditional,
            SurvexpMethod::Hakulinen => ExpectedMethod::Hakulinen {
                potential: cohort
                    .potential
                    .as_deref()
                    .ok_or(epistat_core::InputError::RoleNotSet { role: "potential" })?,
            },
        };
        let curves = expected_survival(&surv, &hazard, &times, method)?;
        let labels: Vec<String> = curves.iter().map(|c| cohort.label(c.stratum)).collect();
        let series = curves
            .iter()
            .zip(&labels)
            .map(|(c, label)| Series {
                group: label.clone(),
                state: "expected",
                rows: (0..c.times.len())
                    .filter_map(|i| {
                        c.survival[i].map(|s| {
                            CurveRow::new(c.times[i], s).with_n_at_risk(Some(c.n[i] as f64))
                        })
                    })
                    .collect(),
            })
            .collect();
        let curve = build_curve(Measure::Survival, Level::P95, cohort.on.table_unit, series)?;
        Ok(SurvexpFit {
            curves,
            labels,
            curve,
            diagnostics: cohort.diagnostics(),
        })
    }
}

/// The expected survival of each stratum, made by [`Survexp`].
#[derive(Clone, Debug, PartialEq)]
pub struct SurvexpFit {
    curves: Vec<ExpectedCurve>,
    labels: Vec<String>,
    curve: Curve,
    diagnostics: Diagnostics,
}

impl SurvexpFit {
    /// The curve of each stratum, with its label.
    pub fn groups(&self) -> impl ExactSizeIterator<Item = (&str, &ExpectedCurve)> + '_ {
        self.labels.iter().map(String::as_str).zip(&self.curves)
    }

    /// The curves as one [`Curve`], a series per stratum, without the
    /// times at which a curve is undefined.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }
}

impl AsRef<Curve> for SurvexpFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}

impl Fitted for SurvexpFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self
            .curves
            .iter()
            .map(|c| c.n.first().copied().unwrap_or(0))
            .sum();
        Glance::new(n, n)
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

impl fmt::Display for SurvexpFit {
    /// The expected survival of each stratum at the last horizon.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Expected survival")?;
        for (label, c) in self.groups() {
            if let (Some(t), Some(Some(s))) = (c.times.last(), c.survival.last()) {
                write!(f, "\n  {label}: {s:.4} at {t}")?;
            }
        }
        Ok(())
    }
}

epistat_core::spec! {
    /// The test that the net survival of groups is the same, of Grafféo,
    /// Castell, Belot and Giorgi, R's `relsurv::rs.diff(Surv(time, status)
    /// ~ group + strata(s), data, ratetable, rmap, precision)`.
    ///
    /// [`test`](Self::test) gives a [`NetSurvivalTest`].
    #[derive(Clone, Debug, PartialEq)]
    pub struct RsDiff {
        required {
            /// The follow-up, with its time unit.
            surv / get_surv: Surv, r "formula";
            /// The cohort column of each dimension of the rate table.
            rmap / get_rmap: Vec<RmapEntry> as list, r "rmap";
            /// The column of the groups compared.
            group / get_group: String as into, r "formula";
        }
        optional {
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the groups and strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata of the test.
            strata / get_strata: String as into, r "formula";
            /// The step of the grid of points besides the entry and exit
            /// times, in the table's unit.
            precision / get_precision: f64, r "precision";
        }
    }
}

impl RsDiff {
    /// The test on `data` under `ratetable`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, and the errors of
    /// [`engine::relsurv::net_survival_test`](crate::engine::relsurv::net_survival_test).
    pub fn test(&self, data: &Table<'_>, ratetable: &RateTable) -> Result<NetSurvivalTest> {
        let mut extra = Vec::new();
        extra.extend(self.get_strata().map(String::as_str));
        let cohort = Cohort::read(
            ratetable,
            self.get_surv(),
            self.get_rmap(),
            &Read {
                groups: Some(self.get_group()),
                potential: None,
                extra,
                order: *self.get_code_order(),
                missing: *self.get_missing(),
            },
            data,
        )?;
        let table = cohort.on.kept.table(data);
        let strata = self
            .get_strata()
            .map(|column| {
                Role::new("strata", column)
                    .code(table, *self.get_code_order())
                    .map(|coded| coded.codes().values().to_vec())
                    .map_err(Error::Input)
            })
            .transpose()?;
        let surv = cohort.on.data(strata.as_deref())?;
        let hazard = cohort.hazard(ratetable, &surv)?;
        let groups = cohort.groups.as_deref().unwrap_or(&[]);
        net_survival_test(&surv, groups, &hazard, self.get_precision().copied())
    }
}

impl AsRef<Test> for NetSurvivalTest {
    fn as_ref(&self) -> &Test {
        self.test()
    }
}

epistat_core::spec! {
    /// The crude probabilities of death from the disease and from other
    /// causes of Cronin and Feuer, R's `relsurv::cmp.rel(Surv(time, status)
    /// ~ strata, data, ratetable, rmap, conf.int)`.
    ///
    /// [`fit`](Self::fit) gives a [`CmpRelFit`], two curves per stratum.
    #[derive(Clone, Debug, PartialEq)]
    pub struct CmpRel {
        required {
            /// The follow-up, with its time unit.
            surv / get_surv: Surv, r "formula";
            /// The cohort column of each dimension of the rate table.
            rmap / get_rmap: Vec<RmapEntry> as list, r "rmap";
        }
        optional {
            /// The level of the limits.
            level / get_level: Level = Level::P95, r "conf.int";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the strata, one pair of curves each.
            strata / get_strata: String as into, r "formula";
        }
    }
}

impl CmpRel {
    /// The crude probabilities of `data` under `ratetable`.
    ///
    /// # Errors
    ///
    /// An input error for a column that is missing, of the wrong kind or
    /// null, and the errors of
    /// [`engine::relsurv::crude_mortality`](crate::engine::relsurv::crude_mortality).
    pub fn fit(&self, data: &Table<'_>, ratetable: &RateTable) -> Result<CmpRelFit> {
        let cohort = Cohort::read(
            ratetable,
            self.get_surv(),
            self.get_rmap(),
            &Read {
                groups: self.get_strata().map(String::as_str),
                potential: None,
                extra: Vec::new(),
                order: *self.get_code_order(),
                missing: *self.get_missing(),
            },
            data,
        )?;
        let surv = cohort.data(true)?;
        let hazard = cohort.hazard(ratetable, &surv)?;
        let curves = crude_mortality(&surv, &hazard, *self.get_level())?;
        let labels: Vec<String> = curves.iter().map(|c| cohort.label(c.stratum)).collect();
        let mut series = Vec::new();
        for (c, label) in curves.iter().zip(&labels) {
            let rows = |value: &[f64], variance: &[f64], limits: &[(f64, f64)]| {
                (0..c.times.len())
                    .map(|i| {
                        CurveRow::new(c.times[i], value[i])
                            .with_se(Some(variance[i].sqrt()))
                            .with_interval(Some(limits[i].0), Some(limits[i].1))
                            .with_n_at_risk(Some(c.n_at_risk[i]))
                    })
                    .collect()
            };
            series.push(Series {
                group: label.clone(),
                state: "disease",
                rows: rows(&c.disease, &c.disease_variance, &c.disease_limits),
            });
            series.push(Series {
                group: label.clone(),
                state: "other",
                rows: rows(&c.other, &c.other_variance, &c.other_limits),
            });
        }
        let curve = build_curve(
            Measure::CumulativeIncidence,
            *self.get_level(),
            cohort.on.table_unit,
            series,
        )?;
        Ok(CmpRelFit {
            curves,
            labels,
            curve,
            diagnostics: cohort.diagnostics(),
        })
    }
}

/// The crude probabilities of death of each stratum, made by [`CmpRel`].
#[derive(Clone, Debug, PartialEq)]
pub struct CmpRelFit {
    curves: Vec<CrudeMortality>,
    labels: Vec<String>,
    curve: Curve,
    diagnostics: Diagnostics,
}

impl CmpRelFit {
    /// The probabilities of each stratum, with its label.
    pub fn groups(&self) -> impl ExactSizeIterator<Item = (&str, &CrudeMortality)> + '_ {
        self.labels.iter().map(String::as_str).zip(&self.curves)
    }

    /// The probabilities as one [`Curve`], the states `disease` and
    /// `other` in each stratum.
    #[must_use]
    pub const fn curve(&self) -> &Curve {
        &self.curve
    }
}

impl AsRef<Curve> for CmpRelFit {
    fn as_ref(&self) -> &Curve {
        &self.curve
    }
}

impl Fitted for CmpRelFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "the numbers at risk at the start are whole counts of persons"
    )]
    fn glance(&self) -> Glance {
        let n = self
            .curves
            .iter()
            .map(|c| c.n_at_risk.first().copied().unwrap_or(0.0))
            .sum::<f64>();
        Glance::new(n as usize, n as usize).with_events(Some(
            self.curves
                .iter()
                .map(|c| c.events.iter().sum::<f64>())
                .sum::<f64>() as usize,
        ))
    }

    fn to_table(&self) -> Table<'static> {
        self.curve.to_table()
    }
}

impl fmt::Display for CmpRelFit {
    /// The two probabilities of each stratum at its last time.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Crude probabilities of death")?;
        for (label, c) in self.groups() {
            if let (Some(t), Some(d), Some(o)) = (c.times.last(), c.disease.last(), c.other.last())
            {
                write!(f, "\n  {label}: disease {d:.4}, other causes {o:.4} at {t}")?;
            }
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

/// The cells of the likelihood of [`Rsadd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ExcessCells {
    /// Each record, a stretch of follow-up in one interval and one cell of
    /// the rate table, as `popEpi::relpois` fits split data.
    #[default]
    Records,
    /// The records summed into cells of one interval and one set of
    /// covariate values, as Dickman et al. fit grouped data.
    Aggregated,
}

epistat_core::spec! {
    /// The piecewise-constant excess hazard model of Dickman et al., R's
    /// `relsurv::rsadd(Surv(time, status) ~ terms, data, ratetable, rmap,
    /// method = "glm.poi", int)`.
    ///
    /// [`fit`](Self::fit) gives an [`ExcessFit`], refused with the fit
    /// inside when it did not converge and the policy does not accept it.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Rsadd {
        required {
            /// The follow-up, with its time unit.
            surv / get_surv: Surv, r "formula";
            /// The cohort column of each dimension of the rate table.
            rmap / get_rmap: Vec<RmapEntry> as list, r "rmap";
            /// The cut points of the follow-up intervals, from 0 and
            /// increasing, in the table's unit.
            int / get_int: Vec<f64> as list, r "int";
        }
        optional {
            /// The covariates, built without an intercept since each
            /// interval has its own.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The cells of the likelihood.
            aggregation / get_aggregation: ExcessCells = ExcessCells::Records, r _;
            /// The decrement of the log likelihood at which Newton's
            /// method stops, relative to `1 + |log likelihood|`, by default
            /// `1e-12`.
            tolerance / get_tolerance: f64 = super::excess::TOLERANCE, r _;
            /// The most iterations, by default 100.
            max_iterations / get_max_iterations: usize = super::excess::MAX_ITERATIONS, r _;
            /// What the fit accepts of a result it flags.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The level of the intervals of the coefficient table.
            level / get_level: Level = Level::P95, r _;
        }
    }
}

impl Rsadd {
    /// The excess hazard model of `data` under `ratetable`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it. [`FitError::Failed`] for a column that is
    /// missing, of the wrong kind or null, and the errors of
    /// [`engine::relsurv::excess_hazard`](crate::engine::relsurv::excess_hazard).
    pub fn fit(
        &self,
        data: &Table<'_>,
        ratetable: &RateTable,
    ) -> core::result::Result<ExcessFit, FitError<ExcessFit, Error>> {
        let cohort = Cohort::read(
            ratetable,
            self.get_surv(),
            self.get_rmap(),
            &Read {
                groups: None,
                potential: None,
                extra: self.get_terms().columns(),
                order: CodeOrder::Natural,
                missing: *self.get_missing(),
            },
            data,
        )?;
        let table = cohort.on.kept.table(data);
        let surv = cohort.data(false)?;
        let hazard = cohort.hazard(ratetable, &surv)?;
        let design =
            Design::build(self.get_terms(), table, Intercept::Absorbed).map_err(Error::from)?;
        let empty = Mat::<f64>::zeros(table.n_rows(), 0);
        let x = if design.x().ncols() == 0 {
            empty.as_ref()
        } else {
            design.x()
        };
        let opts = ExcessOptions {
            cuts: self.get_int().clone(),
            aggregate: *self.get_aggregation() == ExcessCells::Aggregated,
            tolerance: *self.get_tolerance(),
            max_iterations: *self.get_max_iterations(),
            policy: *self.get_policy(),
            level: *self.get_level(),
        };
        let result = excess_hazard(&surv, x, &hazard, &opts);
        crate::bind::finish(result, |mut fit| {
            cohort.on.kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }
}
