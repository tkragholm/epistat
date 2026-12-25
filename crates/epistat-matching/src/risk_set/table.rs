//! The table door of risk-set matching: [`RiskSet`] names the columns of a
//! person table and of a table of residence spells, reads them into the
//! engine's [`RiskSetCohort`] and runs [`match_cases`](super::match_cases).
//! The result keeps the specification, so its balance and effects read the
//! person table again by name.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::Arc;

use epistat_core::{CodeOrder, Column, Estimator, FitError, Missing, Role, Seed, Table};
use epistat_linalg::design::Terms;

use super::{AgeLimit, ControlReuse, Options, Pass, PassSeeds, Ratio, one_pass};
use crate::door::{Door, Labels, Uses, kept_rows, labels, record_dropped};
use crate::named_constraints::Rule;
use crate::views::{ColumnKind, DateCol, Label, Residence, RiskSetCohortBuilder, SpellEnd};
use crate::{CommonSupport, Constraint, Error, Matched, RiskSetCohort};

epistat_core::spec! {
    /// The columns of a table of residence spells, one row per spell, and
    /// what the end day of a spell is.
    ///
    /// A person with no spell is resident on every date; a person with
    /// spells, on the dates they cover. A null start is a spell that began
    /// before every date and a null end one that has not ended. The ids are
    /// matched to the person table's by their text, so the integer 10 here
    /// is the integer or the text 10 there.
    #[derive(Clone, Debug, PartialEq)]
    pub struct SpellColumns {
        required {
            /// The column of the person of each spell.
            id / get_id: String as into, r _;
            /// The column of the first day of each spell, a date.
            start / get_start: String as into, r _;
            /// The column of the end of each spell, a date read as `kind`
            /// says.
            end / get_end: String as into, r _;
            /// Whether the end day is a day of residence. Registers differ,
            /// so there is no default.
            kind / get_kind: SpellEnd, r _;
        }
        optional {
            /// What the spells of a person outside the person table do. A
            /// register's table of spells often covers more people than a
            /// cohort, and an id that was read wrong looks the same, so they
            /// are refused unless this is [`OtherPeople::Ignore`].
            other_people / get_other_people: OtherPeople = OtherPeople::Refuse, r _;
        }
    }
}

/// What the spells of a person outside the person table do.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OtherPeople {
    /// They are refused, with the first such person named.
    #[default]
    Refuse,
    /// They are left out.
    Ignore,
}

impl SpellColumns {
    /// The residence of the spells in `spells`, for the people of
    /// `persons`, whose ids are in its column `id`.
    fn residence(
        &self,
        spells: &Table<'_>,
        persons: &Table<'_>,
        id: Option<&str>,
    ) -> Result<Residence, Error> {
        let own;
        let spells = match (self.other_people, id) {
            (OtherPeople::Ignore, Some(id)) => {
                own = self.of_people(spells, persons, id)?;
                &own
            }
            _ => spells,
        };
        let start = DateCol::unix_days(
            Role::new("spell start", &self.start)
                .keep_nulls()
                .date(spells)?,
        );
        let end = DateCol::unix_days(
            Role::new("spell end", &self.end)
                .keep_nulls()
                .date(spells)?,
        );
        let residence = match Ids::read("spell id", &self.id, spells)? {
            Ids::Text(ids) => Residence::spells(&ids, start, end, self.kind),
            Ids::I32(ids) => Residence::spells(ids, start, end, self.kind),
            Ids::I64(ids) => Residence::spells(ids, start, end, self.kind),
            Ids::U32(ids) => Residence::spells(ids, start, end, self.kind),
            Ids::U64(ids) => Residence::spells(ids, start, end, self.kind),
        };
        Ok(residence)
    }

    /// The columns of the spells whose person is in `persons`.
    fn of_people<'t>(
        &self,
        spells: &Table<'t>,
        persons: &Table<'_>,
        id: &str,
    ) -> Result<Table<'t>, Error> {
        let people = Ids::read("id", id, persons)?;
        let known: HashSet<Cow<'_, str>> = (0..persons.n_rows()).map(|r| people.text(r)).collect();
        let of = Ids::read("spell id", &self.id, spells)?;
        let rows: Vec<usize> = (0..spells.n_rows())
            .filter(|&row| known.contains(&of.text(row)))
            .collect();
        let mut read = Table::builder();
        for name in [&self.id, &self.start, &self.end] {
            read = read.col(name.as_str(), spells.column("spells", name)?.clone());
        }
        Ok(read.build()?.select(&rows)?)
    }
}

epistat_core::spec! {
    /// Risk-set matching on the columns of a person table, with residence
    /// from a table of spells or from an emigration date, as `Epi::ccwc()`
    /// takes a data frame with the rules of a register study.
    ///
    /// The seed and the ratio have no default. Every other option takes the
    /// default of [`Options`]: one pass without exact keys, no constraints,
    /// controls alive and resident on the index date and drawn once.
    ///
    /// The person table has one row per person: the id, the birth date, the
    /// index date on which a person becomes a case, and the columns that the
    /// passes, the constraints, the score and the covariates name. A column
    /// named by an exact key is read as labels, by a caliper as numbers and
    /// by a caliper in days as dates. Dates are `Date` columns.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_matching::risk_set::{AgeLimit, Pass, Ratio, SpellColumns, SpellEnd};
    /// use epistat_matching::{Constraint, RiskSet, Seed};
    ///
    /// // Two cases (c1, c2) and twelve others; days since 1970-01-01.
    /// let ids: Vec<String> = (0..14)
    ///     .map(|i| if i < 2 { format!("c{}", i + 1) } else { format!("p{i:02}") })
    ///     .collect();
    /// let birth: Vec<i64> = (0..14).map(|i| 14_610 + i % 5).collect();
    /// let diagnosis: Vec<Option<i64>> = (0..14).map(|i| (i < 2).then_some(15_500)).collect();
    /// let sex: Vec<&str> = vec!["F"; 14];
    /// let municipality: Vec<&str> = (0..14)
    ///     .map(|i| match i { 0 | 2..=4 => "101", 1 => "102", _ => "103" })
    ///     .collect();
    /// let region: Vec<&str> = vec!["R1"; 14];
    /// let persons = Table::builder()
    ///     .col("id", &ids)
    ///     .unix_days("birth", &birth[..])
    ///     .unix_days("diagnosis", &diagnosis[..])
    ///     .col("sex", &sex)
    ///     .col("municipality", &municipality)
    ///     .col("region", &region)
    ///     .build()?;
    /// // p05 lived abroad before day 14_615 and from day 15_200.
    /// let spells = Table::builder()
    ///     .col("id", &["p05"])
    ///     .unix_days("from", &[14_615_i64][..])
    ///     .unix_days("to", &[15_200_i64][..])
    ///     .build()?;
    ///
    /// let matched = RiskSet::new(Seed(20_261_128), Ratio::tiers([4, 3, 2])?)
    ///     .id("id")
    ///     .birth_date("birth")
    ///     .index_date("diagnosis")
    ///     .passes(vec![
    ///         Pass::new("municipality", ["sex", "municipality"]),
    ///         Pass::new("region", ["sex", "region"]),
    ///     ])
    ///     .constraints(vec![Constraint::birth_window(30)])
    ///     .age_limit(AgeLimit::civil_years(6))
    ///     .spells(SpellColumns::new("id", "from", "to", SpellEnd::Exclusive))
    ///     .fit_spells(&persons, &spells)?;
    /// let sizes: Vec<usize> = matched.sets().map(|set| set.controls().len()).collect();
    /// assert_eq!(sizes, [3, 4]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct RiskSet {
        required {
            /// The seed of the draws. Risk-set matching draws its controls
            /// at random, so there is always a seed.
            seed / get_seed: Seed, r _;
            /// Controls per case.
            ratio / get_ratio: Ratio, r "controls";
        }
        optional {
            /// The passes of the cascade, in order, each with its exact
            /// keys.
            passes / get_passes: Vec<Pass> as list = one_pass(), r "match";
            /// Rules every pair of every pass must satisfy: a birth window,
            /// exact keys and calipers on columns.
            constraints / get_constraints: Vec<Constraint> as list = Vec::new(), r _;
            /// Controls must be alive on the index date. Without a death
            /// column everyone is alive.
            alive / get_alive: bool = true, r _;
            /// Controls must be resident on the index date, which needs
            /// spells or an emigration column.
            resident / get_resident: bool = true, r _;
            /// Whether a person may be drawn as a control more than once.
            control_reuse / get_control_reuse: ControlReuse = ControlReuse::Once, r _;
            /// The seed of each pass.
            pass_seeds / get_pass_seeds: PassSeeds = PassSeeds::Replicate, r _;
            /// The order of the ids, which sets the order cases are taken in
            /// and each pool is scanned in.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
            /// What a null id or birth date does: [`Missing::Error`], the
            /// default, refuses it, and [`Missing::DropRows`] leaves the
            /// person out of the cohort, of its balance and of its
            /// effects, and counts the row in the diagnostics. A null in
            /// another date column has its own meaning, given there.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// A person is a case only if the index date is before this age.
            age_limit / get_age_limit: AgeLimit, r _;
            /// Trim the cases and controls outside the common support of
            /// the score. Needs `score`.
            common_support / get_common_support: CommonSupport, r _;
            /// The numeric column of a score, read by `common_support`.
            score / get_score: String as into, r _;
            /// The column of the person ids: text, a factor or integers.
            id / get_id: String as into, r _;
            /// The column of the birth dates, without nulls.
            birth_date / get_birth_date: String as into, r _;
            /// The column of the date a person becomes a case. A null: never
            /// a case, at risk as a comparator throughout.
            index_date / get_index_date: String as into, r _;
            /// The column of whether an index date makes the person a case:
            /// `Bool`, or numbers that are 0 and 1. Where it is false the
            /// index date only ends the person's time as a comparator.
            /// Unset, every index date makes a case.
            can_be_case / get_can_be_case: String as into, r "fail";
            /// The column of the first day a person is no longer a
            /// comparator. A null: no such day.
            comparator_until / get_comparator_until: String as into, r _;
            /// The column of the day a person enters the cohort. A null: at
            /// risk from birth.
            entry_date / get_entry_date: String as into, r "entry";
            /// The column of the date of death. A null: alive throughout.
            death_date / get_death_date: String as into, r _;
            /// The column of the emigration date, the first day abroad, for
            /// residence without a spells table. A null: not emigrated.
            emigration_date / get_emigration_date: String as into, r _;
            /// The columns of the spells table that [`fit`](Self::fit)
            /// takes.
            spells / get_spells: SpellColumns, r _;
            /// Columns read for the balance only, main effects. The columns
            /// the passes, the constraints and the score name are read
            /// whether or not they are named here.
            terms / get_terms: Terms as into, r _;
        }
    }
}

impl RiskSet {
    /// Matches the cases of `persons`, with residence from `spells`. A
    /// person table alone, with residence from the emigration column or
    /// none, is matched by [`Estimator::fit`].
    ///
    /// # Errors
    ///
    /// Those of [`data`](Self::data) and of [`match_cases`](super::match_cases).
    pub fn fit_spells(&self, persons: &Table<'_>, spells: &Table<'_>) -> Result<Matched, Error> {
        let cohort = self.data(persons, Some(spells))?;
        let dropped = self.kept(persons)?.1;
        Ok(record_dropped(
            self.fit_data(&cohort)?,
            self.missing,
            dropped,
        ))
    }

    /// The table of the persons the cohort reads, when
    /// [`Missing::DropRows`] left one out, and the number left out.
    pub(crate) fn kept<'t>(
        &self,
        persons: &Table<'t>,
    ) -> Result<(Option<Table<'t>>, usize), Error> {
        let columns: Vec<&str> = [self.id.as_deref(), self.birth_date.as_deref()]
            .into_iter()
            .flatten()
            .collect();
        kept_rows(persons, &columns, self.missing)
    }

    /// Matches the cases of a cohort read before, by [`data`](Self::data)
    /// or by the engine's builder.
    ///
    /// # Errors
    ///
    /// Those of [`match_cases`](super::match_cases).
    pub fn fit_data(&self, cohort: &RiskSetCohort) -> Result<Matched, Error> {
        let matched = super::match_cases(cohort, &self.options())?;
        Ok(matched.with_door(Arc::new(Door::RiskSet(self.clone()))))
    }

    /// The engine's options of the specification, for
    /// [`match_cases`](super::match_cases).
    #[must_use]
    pub fn options(&self) -> Options {
        Options {
            seed: self.seed,
            ratio: self.ratio.clone(),
            passes: self.passes.clone(),
            constraints: self.constraints.clone(),
            alive: self.alive,
            resident: self.resident,
            age_limit: self.age_limit,
            control_reuse: self.control_reuse,
            common_support: self.common_support,
            score: self.score.clone(),
            pass_seeds: self.pass_seeds,
        }
    }

    /// The engine's cohort of `persons`, with residence from `spells` when
    /// it is given and from the emigration column otherwise.
    ///
    /// # Errors
    ///
    /// [`Error::Option`] for an unnamed id or birth column, a spells table
    /// without [`spells`](Self::spells), [`spells`](Self::spells) without a
    /// spells table, a spells table with an emigration column, or an
    /// interaction or spline among the covariates; [`Error::Input`] for a
    /// column the tables do not have, a null id or birth date, or a
    /// can-be-case column that is not binary; [`Error::WrongColumnKind`]
    /// for a column of a kind its use does not read; and those of
    /// [`RiskSetCohortBuilder::build`].
    pub fn data(
        &self,
        persons: &Table<'_>,
        spells: Option<&Table<'_>>,
    ) -> Result<RiskSetCohort, Error> {
        let kept = self.kept(persons)?.0;
        let persons = kept.as_ref().unwrap_or(persons);
        let residence = match (spells, &self.spells, self.emigration_date.as_deref()) {
            (Some(_), _, Some(_)) => {
                return Err(Error::option(
                    "emigration_date",
                    "residence is read from the spells table or from an emigration column; \
                     drop one",
                ));
            }
            (Some(spells), Some(columns), None) => {
                Some(columns.residence(spells, persons, self.id.as_deref())?)
            }
            (Some(_), None, None) => {
                return Err(Error::option(
                    "spells",
                    "name the columns of the spells table with SpellColumns::new",
                ));
            }
            (None, Some(_), _) => {
                return Err(Error::option(
                    "spells",
                    "the spell columns are named but no spells table is given; use fit_spells",
                ));
            }
            (None, None, Some(name)) => Some(Residence::until_emigration(DateCol::unix_days(
                Role::new("emigration", name).keep_nulls().date(persons)?,
            ))),
            (None, None, None) => None,
        };
        self.persons(persons, residence)
    }

    /// The cohort of `persons` with `residence`.
    pub(crate) fn persons(
        &self,
        persons: &Table<'_>,
        residence: Option<Residence>,
    ) -> Result<RiskSetCohort, Error> {
        let kept = self.kept(persons)?.0;
        let persons = kept.as_ref().unwrap_or(persons);
        let id = self
            .id
            .as_deref()
            .ok_or_else(|| Error::option("id", "name the column of the person ids"))?;
        let birth = self
            .birth_date
            .as_deref()
            .ok_or_else(|| Error::option("birth_date", "name the column of the birth dates"))?;
        let birth = DateCol::unix_days(Role::new("birth", birth).date(persons)?);
        let can_be_case = self
            .can_be_case
            .as_deref()
            .map(|name| Role::new("can be case", name).binary(persons))
            .transpose()?
            .map(epistat_core::Col::into_values);
        let columns = self.columns(persons)?;
        let ids = Ids::read("id", id, persons)?;
        let builder = match &ids {
            Ids::Text(ids) => RiskSetCohort::builder(ids, birth),
            Ids::I32(ids) => builder_of(ids, birth),
            Ids::I64(ids) => builder_of(ids, birth),
            Ids::U32(ids) => builder_of(ids, birth),
            Ids::U64(ids) => builder_of(ids, birth),
        };
        let mut builder = builder.code_order(self.code_order);
        let date = |role: &'static str, name: &str| -> Result<DateCol<'_>, Error> {
            Ok(DateCol::unix_days(
                Role::new(role, name).keep_nulls().date(persons)?,
            ))
        };
        if let Some(name) = self.index_date.as_deref() {
            builder = builder.index_date(date("index date", name)?);
        }
        if let Some(flags) = &can_be_case {
            builder = builder.can_be_case(flags);
        }
        if let Some(name) = self.comparator_until.as_deref() {
            builder = builder.comparator_until(date("comparator until", name)?);
        }
        if let Some(name) = self.entry_date.as_deref() {
            builder = builder.entry_date(date("entry", name)?);
        }
        if let Some(name) = self.death_date.as_deref() {
            builder = builder.death_date(date("death", name)?);
        }
        if let Some(residence) = residence {
            builder = builder.residence(residence);
        }
        for (name, kind) in &columns {
            let column = persons.column("covariate", name)?;
            builder = match kind {
                ColumnKind::Numeric => match column {
                    Column::Bool(_) => builder.numeric(
                        name,
                        Role::new("covariate", name)
                            .keep_nulls()
                            .binary_f64(persons)?,
                    ),
                    _ => builder.numeric(
                        name,
                        Role::new("covariate", name).keep_nulls().numeric(persons)?,
                    ),
                },
                ColumnKind::Categorical => match labels(name, column)? {
                    Labels::Text(labels) => builder.categorical(name, labels),
                    Labels::Integers(labels) => builder.categorical(name, labels),
                },
                ColumnKind::Date => builder.date(name, date("date", name)?),
            };
        }
        builder.build()
    }

    /// The columns the cohort reads besides its roles, with the kind each is
    /// read as, in the order of the table.
    fn columns(&self, persons: &Table<'_>) -> Result<Vec<(String, ColumnKind)>, Error> {
        let mut uses = Uses::default();
        if let Some(terms) = &self.terms {
            uses.terms(terms)?;
        }
        for pass in &self.passes {
            for key in &pass.exact {
                uses.declare(key, Some(ColumnKind::Categorical))?;
            }
        }
        for constraint in &self.constraints {
            match constraint.rule() {
                Rule::Exact { column } => uses.declare(column, Some(ColumnKind::Categorical))?,
                Rule::Within { column, .. } => uses.declare(column, Some(ColumnKind::Numeric))?,
                Rule::WithinDays { column, .. } => uses.declare(column, Some(ColumnKind::Date))?,
                Rule::BirthWindow { .. } => {}
            }
        }
        if let Some(score) = &self.score {
            uses.declare(score, Some(ColumnKind::Numeric))?;
        }
        uses.read(persons)
    }
}

/// The builder of a cohort whose ids are integers.
fn builder_of<'a, L: Label>(ids: &'a [L], birth: DateCol<'a>) -> RiskSetCohortBuilder<'a> {
    RiskSetCohort::builder(ids, birth)
}

/// The ids of a table, without nulls.
enum Ids<'t> {
    Text(Vec<&'t str>),
    I32(&'t [i32]),
    I64(&'t [i64]),
    U32(&'t [u32]),
    U64(&'t [u64]),
}

impl<'t> Ids<'t> {
    /// The text of the id of `row`, by which ids of two tables are matched.
    fn text(&self, row: usize) -> Cow<'t, str> {
        match self {
            Self::Text(ids) => Cow::Borrowed(ids[row]),
            Self::I32(ids) => Cow::Owned(ids[row].to_string()),
            Self::I64(ids) => Cow::Owned(ids[row].to_string()),
            Self::U32(ids) => Cow::Owned(ids[row].to_string()),
            Self::U64(ids) => Cow::Owned(ids[row].to_string()),
        }
    }

    fn read(role: &'static str, name: &str, table: &'t Table<'_>) -> Result<Self, Error> {
        Ok(match Role::new(role, name).column(table)? {
            Column::Text(text) => Self::Text(text.iter().map(Option::unwrap_or_default).collect()),
            Column::Factor(factor) => Self::Text(
                (0..factor.len())
                    .map(|row| factor.label(row).unwrap_or_default())
                    .collect(),
            ),
            Column::I32(col) => Self::I32(col.values()),
            Column::I64(col) => Self::I64(col.values()),
            Column::U32(col) => Self::U32(col.values()),
            Column::U64(col) => Self::U64(col.values()),
            _ => {
                return Err(Error::option(
                    role,
                    format!("{name} is not text, a factor or integers"),
                ));
            }
        })
    }
}

impl Estimator for RiskSet {
    type Fit = Matched;
    type Error = Error;

    /// Matches the cases of `data`, a person table, with residence from
    /// the emigration column, or none. A specification with
    /// [`spells`](Self::spells) is matched by [`fit_spells`](Self::fit_spells).
    fn fit(&self, data: &Table<'_>) -> Result<Matched, FitError<Matched, Error>> {
        let cohort = self.data(data, None)?;
        let dropped = self.kept(data)?.1;
        Ok(record_dropped(
            self.fit_data(&cohort)?,
            self.missing,
            dropped,
        ))
    }

    /// Refused: a person drawn twice would be two persons with one id, at
    /// risk at the same time, and a risk set is not resampled by person.
    /// Resample the matched sets of the match instead.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<Matched, FitError<Matched, Error>> {
        Err(FitError::Failed(Error::option(
            "resample",
            "a risk set is not resampled by person, since a person drawn twice repeats an id; \
             resample the matched sets instead",
        )))
    }
}
