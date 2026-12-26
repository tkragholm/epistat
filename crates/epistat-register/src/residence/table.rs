//! The table door of residence: where each row's person lived on the row's
//! day, from a table of spells.

use std::collections::HashMap;
use std::fmt;

use epistat_core::{Column, Day, InputError, Role, Table};

use super::SpellEnd;
use crate::Error;

epistat_core::spec! {
    /// Whether the person of each row lived in the country on the day of the
    /// row, since when, and when they next left, from a table of residence
    /// spells with one row per spell.
    ///
    /// The ids of the two tables are matched by value: text and factors by
    /// their text, integers of any width by the number. The spells of a
    /// person may be in any order but not overlap. Spells of persons who are
    /// not asked about, or without an id, are not read.
    ///
    /// # Rules
    ///
    /// Let the spells of a person be $[s_k, e_k]$ in order, a null $s_1$ an
    /// unknown start before every day and a null last $e_k$ an open end. On
    /// day $d$ the spell in force is the last with $s_k \le d$, provided
    /// that $d \le e_k$ under [`SpellEnd::Inclusive`] and $d \lt e_k$ under
    /// [`SpellEnd::Exclusive`].
    ///
    /// - The person is resident when a spell is in force, and
    ///   `resident_since` is its start.
    /// - The first departure is the first $e_k \ge d$, whether or not the
    ///   person is resident on $d$, so a person who leaves on $d$ leaves on
    ///   or after it. A later return is not looked for.
    /// - The person was resident before when $s_1 \le d$.
    /// - A person with no spell never moved: resident on every day, since an
    ///   unknown time, with no departure.
    /// - A row with a null id or a null day has no answer.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::residence::{ResidentAt, SpellEnd};
    ///
    /// // Anna left on day 10 and came back on day 20; Bo never moved.
    /// let spells = Table::builder()
    ///     .col("person", &["anna", "anna"])
    ///     .unix_days("from", &[None, Some(20_i64)][..])
    ///     .unix_days("to", &[Some(10_i64), None][..])
    ///     .build()?;
    /// let persons = Table::builder()
    ///     .col("person", &["anna", "anna", "bo"])
    ///     .unix_days("entry", vec![10_i64, 15, 15])
    ///     .build()?;
    /// let found = ResidentAt::new("person", "entry", "from", "to", SpellEnd::Inclusive)
    ///     .apply(&persons, &spells)?;
    /// assert_eq!(found.resident(), [Some(true), Some(false), Some(true)]);
    /// assert_eq!(found.first_departure()[0].map(|day| day.unix_days()), Some(10));
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ResidentAt {
        required {
            /// The column of the person, in both tables.
            id / get_id: String as into, r _;
            /// The column of the day asked about, in the persons table.
            day / get_day: String as into, r _;
            /// The column of the first day of each spell.
            start / get_start: String as into, r _;
            /// The column of the end of each spell, a date read as `kind`
            /// says.
            end / get_end: String as into, r _;
            /// Whether the end day is a day of residence. Registers differ,
            /// so there is no default.
            kind / get_kind: SpellEnd, r _;
        }
        maybe {
            /// The column of the person in the spells, when it has another
            /// name than in the persons table.
            spell_id / get_spell_id: String as into, r _;
        }
    }
}

/// An id by which the rows of two tables are matched.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Id<'a> {
    Text(&'a str),
    Integer(i128),
}

/// The id column of a table.
struct Ids<'t, 'a>(&'t Column<'a>);

impl<'t, 'a> Ids<'t, 'a> {
    fn read(role: &'static str, name: &str, table: &'t Table<'a>) -> Result<Self, Error> {
        let column = Role::new(role, name).keep_nulls().column(table)?;
        match column {
            Column::Text(_)
            | Column::Factor(_)
            | Column::I32(_)
            | Column::I64(_)
            | Column::U32(_)
            | Column::U64(_) => Ok(Self(column)),
            other => Err(InputError::ColumnKind {
                role,
                name: name.to_owned(),
                found: other.kind(),
                expected: "text, a factor or integers",
            }
            .into()),
        }
    }

    const fn is_text(&self) -> bool {
        matches!(self.0, Column::Text(_) | Column::Factor(_))
    }

    fn get(&self, row: usize) -> Option<Id<'t>> {
        match self.0 {
            Column::Text(col) => col.get(row).map(Id::Text),
            Column::Factor(col) => col.label(row).map(Id::Text),
            Column::I32(col) => col.get(row).map(|id| Id::Integer(id.into())),
            Column::I64(col) => col.get(row).map(|id| Id::Integer(id.into())),
            Column::U32(col) => col.get(row).map(|id| Id::Integer(id.into())),
            Column::U64(col) => col.get(row).map(|id| Id::Integer(id.into())),
            _ => None,
        }
    }
}

/// The spells of the persons asked about, each person's in order of start.
struct Layout {
    offsets: Vec<usize>,
    /// Start and end of each spell, days since 1970-01-01.
    spells: Vec<(Option<i64>, Option<i64>)>,
}

impl ResidentAt {
    /// The residence of the person of each row of `persons` on the row's
    /// day, from `spells`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, a column of a kind its role
    /// does not read, ids that are text in one table and integers in the
    /// other, and two spells of a person that overlap
    /// ([`InputError::Unsorted`] at the later one), and
    /// [`Error::EndBeforeStart`] for a spell that ends before it starts.
    pub fn apply(&self, persons: &Table<'_>, spells: &Table<'_>) -> Result<ResidenceRows, Error> {
        let ids = Ids::read("id", self.get_id(), persons)?;
        let days = Role::new("day", self.get_day())
            .keep_nulls()
            .date(persons)?;
        let mut position_of: HashMap<Id<'_>, usize> = HashMap::new();
        let person: Vec<Option<usize>> = (0..persons.n_rows())
            .map(|row| {
                let next = position_of.len();
                ids.get(row)
                    .map(|id| *position_of.entry(id).or_insert(next))
            })
            .collect();
        let layout = self.layout(spells, ids.is_text(), &position_of)?;

        let mut out = ResidenceRows::default();
        for (row, person) in person.iter().enumerate() {
            let answer = person
                .zip(days.get(row))
                .map(|(person, day)| self.on_day(layout.of(person), day));
            out.resident.push(answer.map(|answer| answer.resident));
            let as_day = |day: Option<i64>| day.and_then(Day::from_unix_days);
            out.resident_since
                .push(as_day(answer.and_then(|answer| answer.since)));
            out.first_departure
                .push(as_day(answer.and_then(|answer| answer.departure)));
            out.resident_before.push(answer.map(|answer| answer.before));
            out.recorded
                .push(person.is_some_and(|person| !layout.of(person).is_empty()));
        }
        Ok(out)
    }

    /// The spells of the persons of `position_of`, checked.
    fn layout(
        &self,
        spells: &Table<'_>,
        text: bool,
        position_of: &HashMap<Id<'_>, usize>,
    ) -> Result<Layout, Error> {
        let name = self.get_spell_id().unwrap_or(self.get_id());
        let ids = Ids::read("spell id", name, spells)?;
        if ids.is_text() != text {
            return Err(InputError::ColumnKind {
                role: "spell id",
                name: name.to_owned(),
                found: ids.0.kind(),
                expected: if text {
                    "text or a factor, as the id of the persons is"
                } else {
                    "integers, as the id of the persons is"
                },
            }
            .into());
        }
        let start = Role::new("start", self.get_start())
            .keep_nulls()
            .date(spells)?;
        let end = Role::new("end", self.get_end()).keep_nulls().date(spells)?;
        let mut rows: Vec<(usize, Option<i64>, usize)> = (0..spells.n_rows())
            .filter_map(|row| Some((*position_of.get(&ids.get(row)?)?, start.get(row), row)))
            .collect();
        rows.sort_unstable();
        let mut layout = Layout {
            offsets: vec![0; position_of.len() + 1],
            spells: Vec::with_capacity(rows.len()),
        };
        let mut before: Option<(usize, Option<i64>)> = None;
        for &(person, from, row) in &rows {
            let to = end.get(row);
            if matches!((from, to), (Some(from), Some(to)) if to < from) {
                return Err(Error::EndBeforeStart {
                    what: "spells",
                    row,
                });
            }
            if let Some((_, last)) = before.filter(|&(other, _)| other == person) {
                let after = matches!((last, from), (Some(last), Some(from)) if match self.kind {
                    SpellEnd::Inclusive => last < from,
                    SpellEnd::Exclusive => last <= from,
                });
                if !after {
                    return Err(InputError::Unsorted {
                        what: "spells",
                        row,
                    }
                    .into());
                }
            }
            before = Some((person, to));
            layout.offsets[person + 1] += 1;
            layout.spells.push((from, to));
        }
        for person in 0..position_of.len() {
            layout.offsets[person + 1] += layout.offsets[person];
        }
        Ok(layout)
    }

    /// The answer for a person with the spells `spells` on `day`.
    fn on_day(&self, spells: &[(Option<i64>, Option<i64>)], day: i64) -> Answer {
        if spells.is_empty() {
            return Answer {
                resident: true,
                since: None,
                departure: None,
                before: true,
            };
        }
        let started = spells.partition_point(|&(from, _)| from.is_none_or(|from| from <= day));
        let in_force = started
            .checked_sub(1)
            .map(|last| spells[last])
            .filter(|&(_, to)| {
                to.is_none_or(|to| match self.kind {
                    SpellEnd::Inclusive => day <= to,
                    SpellEnd::Exclusive => day < to,
                })
            });
        let ended = spells.partition_point(|&(_, to)| to.is_some_and(|to| to < day));
        Answer {
            resident: in_force.is_some(),
            since: in_force.and_then(|(from, _)| from),
            departure: spells.get(ended).and_then(|&(_, to)| to),
            before: started > 0,
        }
    }
}

impl Layout {
    fn of(&self, person: usize) -> &[(Option<i64>, Option<i64>)] {
        &self.spells[self.offsets[person]..self.offsets[person + 1]]
    }
}

/// Residence on one day.
#[derive(Clone, Copy)]
struct Answer {
    resident: bool,
    since: Option<i64>,
    departure: Option<i64>,
    before: bool,
}

/// The residence of each row of the persons table of a [`ResidentAt`], in
/// row order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResidenceRows {
    resident: Vec<Option<bool>>,
    resident_since: Vec<Option<Day>>,
    first_departure: Vec<Option<Day>>,
    resident_before: Vec<Option<bool>>,
    recorded: Vec<bool>,
}

impl ResidenceRows {
    /// Whether the person lived in the country on the day, [`None`] for a
    /// row without an id or a day.
    #[must_use]
    pub fn resident(&self) -> &[Option<bool>] {
        &self.resident
    }

    /// The first day of the spell in force on the day: [`None`] when the
    /// person was abroad, never moved, or has lived in the country since
    /// before the first record of a move.
    #[must_use]
    pub fn resident_since(&self) -> &[Option<Day>] {
        &self.resident_since
    }

    /// The end of the first spell that ends on or after the day, [`None`]
    /// when none does.
    #[must_use]
    pub fn first_departure(&self) -> &[Option<Day>] {
        &self.first_departure
    }

    /// Whether the person lived in the country at any time up to the day,
    /// which tells a person who has left from one who has not yet arrived.
    /// [`None`] for a row without an id or a day.
    #[must_use]
    pub fn resident_before(&self) -> &[Option<bool>] {
        &self.resident_before
    }

    /// Whether the person has a spell. A person without one counts as resident
    /// throughout, and this tells that answer from one that a spell gives.
    #[must_use]
    pub fn recorded(&self) -> &[bool] {
        &self.recorded
    }

    /// The number of rows.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.resident.len()
    }

    /// Whether there are no rows.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.resident.is_empty()
    }

    /// One row per row of the persons table: `resident`, `resident_since`,
    /// `first_departure` and `resident_before`. [`Self::recorded`] is not a
    /// column.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("resident", self.resident.clone())
            .col("resident_since", self.resident_since.clone())
            .col("first_departure", self.first_departure.clone())
            .col("resident_before", self.resident_before.clone())
            .build()
            .expect("the columns have one length and distinct names")
    }
}

impl fmt::Display for ResidenceRows {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.to_table(), f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::residence::{Direction, Events, SameDay};
    use crate::residence::{first_departure_on_or_after, residence_spells, resident_on};
    use crate::test_days::*;
    use epistat_core::Classify;

    type Days<'d> = &'d [Option<i64>];

    fn spells<'d>(id: &[&str], from: Days<'d>, to: Days<'d>) -> Table<'d> {
        let id: Vec<String> = id.iter().map(ToString::to_string).collect();
        Table::builder()
            .col("id", id)
            .unix_days("from", from)
            .unix_days("to", to)
            .build()
            .unwrap()
    }

    fn persons<'d>(id: &[Option<&str>], day: Days<'d>) -> Table<'d> {
        let id: Vec<Option<String>> = id.iter().map(|id| id.map(str::to_owned)).collect();
        Table::builder()
            .col("id", id)
            .unix_days("day", day)
            .build()
            .unwrap()
    }

    fn at(kind: SpellEnd) -> ResidentAt {
        ResidentAt::new("id", "day", "from", "to", kind)
    }

    #[test]
    fn a_person_without_a_spell_is_resident_and_not_recorded() {
        let spells = spells(&["a"], &[Some(5)], &[None]);
        let persons = persons(
            &[Some("a"), Some("b"), None, Some("a")],
            &[Some(7), Some(7), Some(7), None],
        );
        let rows = at(SpellEnd::Inclusive).apply(&persons, &spells).unwrap();
        assert_eq!(rows.resident(), [Some(true), Some(true), None, None]);
        assert_eq!(rows.recorded(), [true, false, false, true]);
    }

    #[test]
    fn the_end_day_is_read_as_the_kind_says() {
        // Rows out of order on purpose.
        let spells = spells(
            &["a", "a", "b"],
            &[Some(20), None, Some(5)],
            &[None, Some(10), Some(30)],
        );
        let days = [0, 10, 15, 20].map(Some);
        let persons = persons(&[Some("a"); 4], &days);
        let inclusive = at(SpellEnd::Inclusive).apply(&persons, &spells).unwrap();
        let exclusive = at(SpellEnd::Exclusive).apply(&persons, &spells).unwrap();
        assert_eq!(
            inclusive.resident(),
            [Some(true), Some(true), Some(false), Some(true)]
        );
        assert_eq!(
            exclusive.resident(),
            [Some(true), Some(false), Some(false), Some(true)]
        );
        let since = [None, None, None, Some(uday(20))];
        let departure = [Some(uday(10)), Some(uday(10)), None, None];
        for found in [&inclusive, &exclusive] {
            assert_eq!(found.resident_since(), since);
            assert_eq!(found.first_departure(), departure);
            assert_eq!(found.resident_before(), [Some(true); 4]);
        }
    }

    #[test]
    fn a_person_without_a_spell_never_moved_and_a_null_has_no_answer() {
        let spells = spells(&["b"], &[Some(5)], &[None]);
        let persons = persons(
            &[Some("z"), Some("b"), Some("b"), None, Some("b")],
            &[Some(1), Some(4), Some(5), Some(1), None],
        );
        let found = at(SpellEnd::Inclusive).apply(&persons, &spells).unwrap();
        assert_eq!(
            found.resident(),
            [Some(true), Some(false), Some(true), None, None]
        );
        assert_eq!(
            found.resident_before(),
            [Some(true), Some(false), Some(true), None, None]
        );
        assert_eq!(found.first_departure(), [None; 5]);
        assert_eq!(found.to_table().n_rows(), 5);
    }

    #[test]
    fn integer_ids_match_by_value_and_not_text() {
        let spells = Table::builder()
            .col("person", [7_i64, 8])
            .unix_days("from", vec![3_i64, 1])
            .unix_days("to", vec![9_i64, 2])
            .build()
            .unwrap();
        let persons = Table::builder()
            .col("id", [8_u32, 7])
            .unix_days("day", vec![5_i64, 5])
            .build()
            .unwrap();
        let spec = at(SpellEnd::Inclusive).spell_id("person");
        let found = spec.apply(&persons, &spells).unwrap();
        assert_eq!(found.resident(), [Some(false), Some(true)]);
        let text = self::persons(&[Some("7")], &[Some(5)]);
        assert_eq!(
            spec.apply(&text, &spells).unwrap_err().code(),
            epistat_core::Concept::ColumnKind
        );
    }

    #[test]
    fn overlapping_and_reversed_spells_are_refused() {
        let persons = persons(&[Some("a")], &[Some(1)]);
        let shared_day = spells(&["a", "a"], &[Some(1), Some(5)], &[Some(5), Some(9)]);
        assert!(matches!(
            at(SpellEnd::Inclusive).apply(&persons, &shared_day),
            Err(Error::Input(InputError::Unsorted { row: 1, .. }))
        ));
        assert!(at(SpellEnd::Exclusive).apply(&persons, &shared_day).is_ok());
        let reversed = spells(&["b", "a"], &[Some(1), Some(5)], &[Some(5), Some(4)]);
        assert_eq!(
            at(SpellEnd::Exclusive).apply(&persons, &reversed),
            Err(Error::EndBeforeStart {
                what: "spells",
                row: 1
            })
        );
    }

    /// Against the engine's own answers, on generated moves.
    #[test]
    fn the_door_agrees_with_the_engine() {
        let mut state = 7_u64;
        let mut below = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % m).cast_signed()
        };
        let (mut offsets, mut days, mut direction) = (vec![0], vec![], vec![]);
        for _ in 0..500 {
            let mut day = 0;
            for _ in 0..below(6) {
                day += below(4);
                days.push(day);
                direction.push(if below(2) == 0 {
                    Direction::Out
                } else {
                    Direction::In
                });
            }
            offsets.push(days.len());
        }
        let events = Events {
            person_offsets: &offsets,
            day: ucol(&days),
            direction: &direction,
        };
        let engine = residence_spells(&events, SameDay::Cancel).unwrap();
        let of: Vec<u32> = (0..500_u32)
            .flat_map(|p| {
                let p_at = p as usize;
                vec![p; engine.person_offsets[p_at + 1] - engine.person_offsets[p_at]]
            })
            .collect();
        let spells = Table::builder()
            .col("id", of)
            .col("from", engine.from.clone())
            .col("to", engine.to.clone())
            .build()
            .unwrap();
        let person: Vec<u32> = (0..500_u32).flat_map(|p| [p; 21]).collect();
        let query: Vec<i64> = person
            .iter()
            .enumerate()
            .map(|(row, _)| i64::try_from(row % 21).unwrap() - 1)
            .collect();
        let resident = resident_on(&engine, &person, &ucol(&query)).unwrap();
        let departure =
            first_departure_on_or_after(&events, SameDay::Cancel, &person, &ucol(&query)).unwrap();
        let persons = Table::builder()
            .col("id", person)
            .unix_days("day", query)
            .build()
            .unwrap();
        let found = at(SpellEnd::Inclusive).apply(&persons, &spells).unwrap();
        let resident: Vec<Option<bool>> = resident.into_iter().map(Some).collect();
        assert_eq!(found.resident(), resident);
        assert_eq!(found.first_departure(), departure);
    }
}
