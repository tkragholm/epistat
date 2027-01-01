//! The table form of [`case_mix`](super::engine::case_mix): the columns, the
//! reference and the horizons by name.

use core::fmt;

use epistat_core::role::{Nulls, Role, joint_codes};
use epistat_core::{
    Bootstrap, CodeOrder, Coded, Diagnostics, Estimator, FitError, Fitted, Glance, Horizon,
    InputError, Level, Missing, Table,
};
use epistat_inference::bootstrap::Replicated;

use super::engine::{CaseMixData, CaseMixOptions, case_mix};
use super::{CaseMix, CaseMixRow, Standardisation};
use crate::bind::{self, Kept, Roles};
use crate::error::{Error, Result};
use crate::surv::Surv;

epistat_core::spec! {
    /// The effect of an exposure on a cumulative incidence at each level of
    /// a column, at the level's own case mix and at that of a reference
    /// level, with the gap between them split into a case-mix part and a part
    /// within groups.
    ///
    /// The method, its weights and its bootstrap are those of
    /// [`engine::aalen_johansen::case_mix`](crate::engine::aalen_johansen::case_mix).
    /// A row with a null in `by` is left out, and a null in `mix` is no
    /// group.
    ///
    /// ```
    /// use epistat_core::{Bootstrap, Estimator, Seed, Table};
    /// use epistat_survival::{CaseMixContrast, Surv};
    ///
    /// let n = 80_u32;
    /// let of = |f: fn(u32) -> bool| (0..n).map(f).collect::<Vec<bool>>();
    /// let text = |f: fn(u32) -> &'static str| {
    ///     (0..n).map(|i| f(i).to_owned()).collect::<Vec<String>>()
    /// };
    /// let table = Table::builder()
    ///     .col("ill", of(|i| i % 2 == 0))
    ///     .col("school", text(|i| if i < 40 { "long" } else { "short" }))
    ///     .col("kind", text(|i| if i % 3 == 0 { "a" } else { "b" }))
    ///     .col("sex", text(|i| if i % 4 < 2 { "f" } else { "m" }))
    ///     .col("family", (0..n).collect::<Vec<u32>>())
    ///     .col("age", (0..n).map(|i| f64::from(20 + i % 7)).collect::<Vec<f64>>())
    ///     .col("event", (0..n).map(|i| i32::from(i % 5 < 2)).collect::<Vec<i32>>())
    ///     .build()?;
    /// let fit = CaseMixContrast::new(Surv::right("age", "event"), [25.0])
    ///     .treated("ill")
    ///     .by("school")
    ///     .reference("long")
    ///     .mix("kind")
    ///     .standardised_within(["sex"])
    ///     .min_level_treated(10)
    ///     .min_group_treated(5)
    ///     .cluster("family")
    ///     .bootstrap(Bootstrap::new(50, Seed(1)))
    ///     .fit(&table)?;
    /// let short = &fit.rows()[1];
    /// assert_eq!(fit.label(short), "short");
    /// let gap = short.gap().point().unwrap();
    /// let parts = short.case_mix().point().unwrap() + short.within_group().point().unwrap();
    /// assert!((gap - parts).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct CaseMixContrast {
        required {
            /// The outcome: the exit time and the status.
            surv / get_surv: Surv, r "formula";
            /// The horizons, in any order; the rows are in ascending order.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
        }
        optional {
            /// The columns whose values together are the stratum a level's
            /// comparison rows are weighted to its treated rows within.
            /// Without any, a level is one stratum.
            standardised_within / get_standardised_within: Vec<String> as list = Vec::new(), r _;
            /// The event code whose incidence is estimated.
            cause / get_cause: u32 = 1, r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "conf.level";
            /// The fewest defined draws an interval is formed from.
            min_draws / get_min_draws: usize = 3, r _;
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The binary column of the treated arm.
            treated / get_treated: String as into, r _;
            /// The column of the levels compared.
            by / get_by: String as into, r _;
            /// The level the others are compared with.
            reference / get_reference: String as into, r _;
            /// The column of the groups whose mix differs between the
            /// levels, read among the treated rows.
            mix / get_mix: String as into, r _;
            /// The fewest treated rows, and comparison rows, a level needs
            /// to be standardised.
            min_level_treated / get_min_level_treated: usize, r _;
            /// The fewest treated rows a group needs in every standardised
            /// level to be kept rather than pooled.
            min_group_treated / get_min_group_treated: usize, r _;
            /// The column of the clusters the bootstrap draws.
            cluster / get_cluster: String as into, r "cluster";
            /// The replicates and the seed.
            bootstrap / get_bootstrap: Bootstrap, r _;
        }
    }
}

/// What the setter `role` set, or its absence as an error.
fn set<T>(role: &'static str, value: Option<T>) -> Result<T> {
    value.ok_or_else(|| InputError::RoleNotSet { role }.into())
}

fn labels(coded: &Coded<'_>) -> Vec<String> {
    let code = |code: usize| u32::try_from(code).ok().and_then(|code| coded.label(code));
    (0..coded.n_codes())
        .map(|at| code(at).map_or_else(String::new, |label| label.to_string()))
        .collect()
}

impl CaseMixContrast {
    fn fit_table(&self, data: &Table<'_>) -> Result<CaseMixFit> {
        let levels = set("by", self.get_by())?;
        let treated = set("treated", self.get_treated())?;
        let cluster = set("cluster", self.get_cluster())?;
        let level_of = Role::new("by", levels)
            .keep_nulls()
            .code(data, CodeOrder::Natural)?;
        let with_level: Vec<usize> = (0..data.n_rows())
            .filter(|&row| level_of.codes().get(row).is_some())
            .collect();
        let selected = (with_level.len() < data.n_rows())
            .then(|| data.select_when_read(&with_level))
            .transpose()?;
        let of_levels = selected.as_ref().unwrap_or(data);
        let roles = Roles {
            surv: Some(self.get_surv()),
            cluster: Some(cluster),
            order: CodeOrder::Natural,
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.push(treated);
        columns.extend(self.get_standardised_within().iter().map(String::as_str));
        columns.sort_unstable();
        columns.dedup();
        let kept = Kept::rows(of_levels, &columns, *self.get_missing(), None)?;
        let table = kept.table(of_levels);
        let bound = bind::bind(&roles, table, None)?;
        let surv = bound.data()?;
        if surv.followup().start().is_some() {
            return Err(Error::not_applicable(
                "a case-mix contrast takes no start times, everyone is at risk from a common origin",
            ));
        }
        let times = bind::horizon_times(self.get_horizons(), bound.unit())?;
        let arm = Role::new("treated", treated).binary(table)?.into_values();
        let code = |role, column| {
            Role::new(role, column)
                .keep_nulls()
                .code(table, CodeOrder::Natural)
        };
        let level = code("by", levels)?;
        let mix = code("mix", set("mix", self.get_mix())?)?;
        let within = self.get_standardised_within();
        let strata = joint_codes("standardised_within", within, table, Nulls::Error)?;
        let strata: Vec<u32> = strata.into_iter().flatten().collect();
        let labels = labels(&level);
        let reference = set("reference", self.get_reference())?;
        let at = labels.iter().position(|label| label == reference);
        let options = CaseMixOptions {
            reference: u32::try_from(at.unwrap_or(labels.len()))
                .map_err(|_| Error::out_of_range("more levels than u32 numbers"))?,
            cause: *self.get_cause(),
            min_level_exposed: *set("min_level_treated", self.get_min_level_treated())?,
            min_group_exposed: *set("min_group_treated", self.get_min_group_treated())?,
        };
        let coded = set("cluster", bound.cluster())?;
        let mix = case_mix(
            &CaseMixData {
                time: surv.followup().stop(),
                status: surv.followup().status(),
                exposed: &arm,
                level: &level.codes().iter().collect::<Vec<_>>(),
                mix: &mix.codes().iter().collect::<Vec<_>>(),
                stratum: &strata,
                cluster: coded.codes().values(),
            },
            &times,
            *set("bootstrap", self.get_bootstrap())?,
            &options,
        )?;
        let mut diagnostics = Diagnostics::default();
        kept.record(&mut diagnostics);
        Ok(CaseMixFit {
            mix,
            labels,
            level: *self.get_level(),
            min_draws: *self.get_min_draws(),
            n_rows: data.n_rows(),
            n_used: table.n_rows(),
            diagnostics,
        })
    }
}

impl Estimator for CaseMixContrast {
    type Fit = CaseMixFit;
    type Error = Error;

    /// The contrast of each level of `data`. No rows when the reference is
    /// not a level with a treated row.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] for a role that is not set, a column that is
    /// missing, of the wrong kind or null, an entry time, and the errors of
    /// the engine.
    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CaseMixFit, FitError<CaseMixFit, Error>> {
        Ok(self.fit_table(data)?)
    }

    /// Refused: the fit is a bootstrap already.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> core::result::Result<CaseMixFit, FitError<CaseMixFit, Error>> {
        Err(Error::unsupported(
            "fit_resampled",
            "a case-mix contrast carries its own cluster bootstrap and is not resampled again",
        )
        .into())
    }
}

/// The levels of a [`CaseMixContrast`].
#[derive(Clone, Debug)]
pub struct CaseMixFit {
    mix: CaseMix,
    labels: Vec<String>,
    level: Level,
    min_draws: usize,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

/// A quantity of a [`CaseMixRow`] and its name in a table.
type Quantity = (&'static str, fn(&CaseMixRow) -> &Replicated);

const QUANTITIES: [Quantity; 11] = [
    ("difference", CaseMixRow::difference),
    ("own_mix_difference", CaseMixRow::own_mix_difference),
    (
        "standardised_difference",
        CaseMixRow::standardised_difference,
    ),
    ("risk_ratio", CaseMixRow::risk_ratio),
    (
        "standardised_risk_ratio",
        CaseMixRow::standardised_risk_ratio,
    ),
    ("gap", CaseMixRow::gap),
    ("case_mix", CaseMixRow::case_mix),
    ("within_group", CaseMixRow::within_group),
    ("case_mix_share", CaseMixRow::case_mix_share),
    ("ratio_to_reference", CaseMixRow::ratio_to_reference),
    (
        "standardised_ratio_to_reference",
        CaseMixRow::standardised_ratio_to_reference,
    ),
];

impl CaseMixFit {
    /// The reference first and the other levels in their order, one row per
    /// horizon at which the level has an estimate.
    #[must_use]
    pub fn rows(&self) -> &[CaseMixRow] {
        self.mix.rows()
    }

    /// The label of the level of `row`.
    #[must_use]
    pub fn label(&self, row: &CaseMixRow) -> &str {
        self.labels
            .get(row.level() as usize)
            .map_or("", String::as_str)
    }

    /// The number of groups after pooling, 0 when no level is standardised.
    #[must_use]
    pub fn n_groups(&self) -> usize {
        self.mix.n_groups()
    }

    /// The level of the intervals of [`to_table`](Fitted::to_table).
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for CaseMixFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// One row per level, horizon and quantity: `level`, `time`, `status`,
    /// `quantity`, `estimate`, `lower` and `upper`.
    fn to_table(&self) -> Table<'static> {
        let rows = || {
            let of = |row| QUANTITIES.iter().map(move |quantity| (row, quantity));
            self.rows().iter().flat_map(of)
        };
        let bounds: Vec<_> = rows()
            .map(|(row, (_, read))| read(row).percentile_interval(self.level, self.min_draws))
            .collect();
        let text = |f: &dyn Fn(&CaseMixRow, &str) -> String| -> Vec<String> {
            rows().map(|(row, (name, _))| f(row, name)).collect()
        };
        let status = |row: &CaseMixRow| match row.status() {
            Standardisation::Reference => "reference",
            Standardisation::Standardised => "standardised",
            Standardisation::LevelTooSmall => "level_too_small",
            Standardisation::ReferenceTooSmall => "reference_too_small",
        };
        Table::builder()
            .col("level", text(&|row, _| self.label(row).to_owned()))
            .col("time", rows().map(|(row, _)| row.age()).collect::<Vec<_>>())
            .col("status", text(&|row, _| status(row).to_owned()))
            .col("quantity", text(&|_, name| name.to_owned()))
            .col(
                "estimate",
                rows()
                    .map(|(row, (_, read))| read(row).point())
                    .collect::<Vec<_>>(),
            )
            .col(
                "lower",
                bounds
                    .iter()
                    .map(|b| b.and_then(|b| b.lower))
                    .collect::<Vec<_>>(),
            )
            .col(
                "upper",
                bounds
                    .iter()
                    .map(|b| b.and_then(|b| b.upper))
                    .collect::<Vec<_>>(),
            )
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for CaseMixFit {
    /// The gap of each level at each horizon and its two parts.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Effect by level at a common case mix")?;
        let show = |v: &Replicated| {
            v.point()
                .map_or_else(|| "NA".to_owned(), |v| format!("{v:.4}"))
        };
        for row in self.rows() {
            write!(
                f,
                "\n  {} at {}: difference {}, gap {} = case mix {} + within {}",
                self.label(row),
                row.age(),
                show(row.difference()),
                show(row.gap()),
                show(row.case_mix()),
                show(row.within_group()),
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::Seed;

    use super::*;

    /// 120 people, the first without a level or a family.
    fn table() -> Table<'static> {
        let n = 120_u32;
        let pick = |i: u32, of: &[&str]| of[i as usize % of.len()].to_owned();
        let with = |i: u32, value: String| (i > 0).then_some(value);
        Table::builder()
            .col("ill", (0..n).map(|i| i % 2 == 0).collect::<Vec<bool>>())
            .col(
                "school",
                (0..n)
                    .map(|i| with(i, pick(i / 3, &["short", "long"])))
                    .collect::<Vec<_>>(),
            )
            .col(
                "kind",
                (0..n)
                    .map(|i| (i % 9 != 0).then(|| pick(i / 2, &["b", "a", "a"])))
                    .collect::<Vec<_>>(),
            )
            .col(
                "sex",
                (0..n).map(|i| pick(i / 5, &["f", "m"])).collect::<Vec<_>>(),
            )
            .col(
                "family",
                (0..n)
                    .map(|i| with(i, format!("{}", i / 2)))
                    .collect::<Vec<_>>(),
            )
            .col(
                "age",
                (0..n).map(|i| f64::from(20 + i % 11)).collect::<Vec<f64>>(),
            )
            .col(
                "event",
                (0..n)
                    .map(|i| [1, 0, 2, 1, 0][i as usize % 5])
                    .collect::<Vec<i32>>(),
            )
            .build()
            .unwrap()
    }

    fn contrast() -> CaseMixContrast {
        CaseMixContrast::new(Surv::right("age", "event"), [28.0, 25.0])
            .treated("ill")
            .by("school")
            .reference("long")
            .mix("kind")
            .standardised_within(["sex"])
            .min_level_treated(10)
            .min_group_treated(3)
            .cluster("family")
            .bootstrap(Bootstrap::new(10, Seed(5)))
    }

    #[test]
    fn a_table_gives_the_engine_of_its_codes() {
        let table = table();
        let fit = contrast().fit(&table).unwrap();
        let rows: Vec<usize> = (1..120).collect();
        let kept = table.select(&rows).unwrap();
        let codes = |name: &'static str| {
            let role = Role::new("by", name).keep_nulls();
            let coded = role.code(&kept, CodeOrder::Natural).unwrap();
            coded.codes().iter().collect::<Vec<Option<u32>>>()
        };
        let whole = |name| codes(name).into_iter().flatten().collect::<Vec<u32>>();
        let engine = case_mix(
            &CaseMixData {
                time: kept.f64("age").unwrap().values(),
                status: kept.i32("event").unwrap().values(),
                exposed: &rows.iter().map(|row| row % 2 == 0).collect::<Vec<_>>(),
                level: &codes("school"),
                mix: &codes("kind"),
                stratum: &whole("sex"),
                cluster: &whole("family"),
            },
            &[25.0, 28.0],
            Bootstrap::new(10, Seed(5)),
            &CaseMixOptions {
                reference: 0,
                cause: 1,
                min_level_exposed: 10,
                min_group_exposed: 3,
            },
        )
        .unwrap();
        assert_eq!(fit.rows(), engine.rows());
        assert_eq!(fit.n_groups(), engine.n_groups());
        let labels: Vec<&str> = fit.rows().iter().map(|row| fit.label(row)).collect();
        assert_eq!(labels, ["long", "long", "short", "short"]);
        assert_eq!(fit.to_table().n_rows(), 4 * QUANTITIES.len());
    }

    #[test]
    fn what_is_not_stated_is_refused_and_an_absent_reference_gives_no_rows() {
        let unset = CaseMixContrast::new(Surv::right("age", "event"), [25.0]);
        assert!(unset.fit(&table()).is_err());
        let absent = contrast().reference("none").fit(&table()).unwrap();
        assert_eq!(absent.rows(), []);
    }
}
