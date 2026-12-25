//! Residence spells from dated emigrations and immigrations, and the end of
//! observation.
//!
//! Whether a person lived in the country on a date depends on the order of
//! their moves, not on the first or last. [`residence_spells`] turns each
//! person's dated events of two kinds into closed periods of residence, and
//! [`resident_on`] tests dates against them. It is general for any register
//! of arrivals and departures. The mapping of a register's own codes to
//! [`Direction`] is the caller's.
//!
//! # Rules
//!
//! 1. Events are read per person in order of day. Days must not decrease.
//! 2. A day with both an `Out` and an `In` is a trip that began and ended that
//!    day. Under [`SameDay::Cancel`] all events of that day are dropped and the
//!    person is in the state they had before it. [`SameDay::KeepOut`] and
//!    [`SameDay::KeepIn`] read the day as that one direction instead. The
//!    registers do not order events within a day, so no reading is the
//!    register's own, and the result of a change of reading is a change of who
//!    is censored; the caller names it.
//! 3. A run of events in the same direction is collapsed to its first, so
//!    directions alternate. Two departures with no return between them are
//!    one departure recorded twice.
//! 4. Every `In` opens a spell that the next event, an `Out`, closes, or that
//!    stays open. A first event that is an `Out` closes a spell that began at
//!    an unknown time, so a person who first emigrates was resident before.
//!    A person whose first event is an `In` was not resident before it.
//!
//! Spells are closed at both ends: the day of the emigration is a day of
//! residence, and the day of the immigration is too. A person with no usable
//! event has no spell and [`resident_on`] reads them as resident on every day,
//! the usual reading of the Civil Registration System. An unbounded start or
//! end is `None`, not a sentinel day.
//!
//! [`ResidentAt`] answers the same questions for the rows of a table, with
//! the spells in another, by column name.
//!
//! # Observation end
//!
//! [`observation_end`] is the earliest of death, emigration, a cut of the data
//! and the end of the study. A tie is reported by the fixed precedence
//! [`EndReason::Death`], [`EndReason::Emigration`], [`EndReason::DataCut`],
//! [`EndReason::Administrative`], so the same data always give the same reason.
//!
//! # Algorithm
//!
//! One pass per person over the events: `O(events)`. [`resident_on`] and
//! [`first_departure_on_or_after`] are lookups of [`crate::asof`] in the
//! person's spells and departures, a binary search per query.
//!
//! # References
//!
//! 1. Pedersen CB. The Danish Civil Registration System. Scand J Public Health.
//!    2011;39(7 Suppl):22-5.
//! 2. Schmidt M, Pedersen L, Sorensen HT. The Danish Civil Registration System
//!    as a tool in epidemiology. Eur J Epidemiol. 2014;29(8):541-9.

mod table;

pub use table::{ResidenceRows, ResidentAt};

use epistat_core::{Col, DateCol, Day, InputError, check};

use crate::Error;
use crate::asof::{AsOfRule, AsofTies, Granularity, Roll, Undated, choose_sorted};
use crate::dates;
use crate::error::{csr, length};
use crate::intervals::SpanSet;

/// The spell that started last by a day, an unknown start first.
fn latest_started() -> AsOfRule {
    AsOfRule::new()
        .roll(Roll::OnOrBefore)
        .ties(AsofTies::Last)
        .undated(Undated::Earliest)
        .granularity(Granularity::Day)
}

/// The first departure on or after a day.
fn first_on_or_after() -> AsOfRule {
    AsOfRule::new()
        .roll(Roll::OnOrAfter)
        .ties(AsofTies::First)
        .undated(Undated::Skip)
        .granularity(Granularity::Day)
}

/// The direction of a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Direction {
    /// Leaving.
    Out,
    /// Arriving.
    In,
}

/// Dated moves of persons, in CSR layout.
#[derive(Clone, Debug)]
pub struct Events<'a> {
    /// Event range of each person, of length persons plus one.
    pub person_offsets: &'a [usize],
    /// The day of each event, with no null; within a person it must not
    /// decrease.
    pub day: DateCol<'a>,
    /// The direction of each event.
    pub direction: &'a [Direction],
}

/// How a day with both an emigration and an immigration of one person is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SameDay {
    /// A trip that began and ended that day: every event of the day is dropped.
    Cancel,
    /// As one `Out`.
    KeepOut,
    /// As one `In`.
    KeepIn,
}

/// Whether the end day of a residence spell is a day of residence.
///
/// There is no default: registers differ, and a wrong reading moves every
/// spell end by a day.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SpellEnd {
    /// The end is the first day abroad, not a day of residence.
    Exclusive,
    /// The end is the last day of residence, as in [`Spells`].
    Inclusive,
}

/// Closed periods of residence per person, sorted by start with an unknown
/// start first.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Spells {
    /// Spell range of each person, of length persons plus one.
    pub person_offsets: Vec<usize>,
    /// First day of residence, or `None` for residence from an unknown time.
    pub from: Vec<Option<Day>>,
    /// Last day of residence, or `None` for residence that has not ended.
    pub to: Vec<Option<Day>>,
}

impl Spells {
    /// Spells read from columns, refused unless they are a layout that
    /// [`residence_spells`] could have given.
    ///
    /// Person `p` has the spells `person_offsets[p]..person_offsets[p + 1]`.
    /// Within a person the spells must be in order of start and disjoint: each
    /// spell after the first starts on a day after the last day of the one
    /// before it, so only the first spell may have an unknown start and only
    /// the last may be open. [`resident_on`] searches the spells on that
    /// assumption and does not check it again.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `from` and `to` differ in length, the offsets are
    /// not a layout over the spells, or a spell does not start after the last
    /// day of the spell before it ([`InputError::Unsorted`] at that spell),
    /// and [`Error::EndBeforeStart`] when a spell ends before it starts.
    pub fn new(
        person_offsets: Vec<usize>,
        from: Vec<Option<Day>>,
        to: Vec<Option<Day>>,
    ) -> Result<Self, Error> {
        length("to", from.len(), to.len())?;
        csr("person offsets", &person_offsets, from.len())?;
        for w in person_offsets.windows(2) {
            for row in w[0]..w[1] {
                if let (Some(start), Some(end)) = (from[row], to[row])
                    && end < start
                {
                    return Err(Error::EndBeforeStart {
                        what: "spells",
                        row,
                    });
                }
                if row > w[0] {
                    let after_previous = matches!(
                        (to[row - 1], from[row]),
                        (Some(previous_end), Some(start)) if start > previous_end
                    );
                    if !after_previous {
                        return Err(InputError::Unsorted {
                            what: "spells",
                            row,
                        }
                        .into());
                    }
                }
            }
        }
        Ok(Self {
            person_offsets,
            from,
            to,
        })
    }

    /// The days of residence of each person inside the window
    /// `[window_start[p], window_end[p])`, as a half-open [`SpanSet`].
    ///
    /// An unknown start is the start of the window, a spell that has not ended
    /// runs to the end of the window, and a closed last day $d$ becomes the
    /// half-open end $d + 1$. A person with no spell is resident in the whole
    /// window, as [`resident_on`] reads them, so their set is the window and
    /// not empty.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the window columns do not have one entry
    /// per person or hold a null, or the spells are not a layout of sorted,
    /// disjoint spells, which [`residence_spells`] always gives, and
    /// [`Error::EndBeforeStart`] when a window ends before it starts.
    pub fn span_set(
        &self,
        window_start: &DateCol<'_>,
        window_end: &DateCol<'_>,
    ) -> Result<SpanSet, Error> {
        let window_start = dates::required("window_start", window_start)?;
        let window_end = dates::required("window_end", window_end)?;
        let (window_start, window_end) = (window_start.values(), window_end.values());
        let persons = self.person_offsets.len().saturating_sub(1);
        length("window start", persons, window_start.len())?;
        length("window end", persons, window_end.len())?;
        length("to", self.from.len(), self.to.len())?;
        if !self.person_offsets.is_empty() {
            csr("person offsets", &self.person_offsets, self.from.len())?;
        }
        // A person with no spell is given one spell open at both ends.
        let mut from = Vec::with_capacity(self.from.len() + persons);
        let mut to = Vec::with_capacity(self.to.len() + persons);
        let mut offsets = Vec::with_capacity(persons + 1);
        offsets.push(0);
        for p in 0..persons {
            let (a, b) = (self.person_offsets[p], self.person_offsets[p + 1]);
            if a == b {
                from.push(None);
                to.push(None);
            } else {
                from.extend_from_slice(&self.from[a..b]);
                to.extend_from_slice(&self.to[a..b]);
            }
            offsets.push(from.len());
        }
        SpanSet::closed_within(&from[..], &to[..], &offsets, window_start, window_end)
    }
}

impl<'a> Events<'a> {
    /// The checked days of the events.
    fn check(&self) -> Result<Col<'a, i64>, Error> {
        let day = dates::required("day", &self.day)?;
        let n = day.len();
        length("direction", n, self.direction.len())?;
        csr("person offsets", self.person_offsets, n)?;
        for w in self.person_offsets.windows(2) {
            check::sorted_by("day", &day.values()[w[0]..w[1]], i64::cmp).map_err(|error| {
                match error {
                    InputError::Unsorted { what, row } => InputError::Unsorted {
                        what,
                        row: w[0] + row,
                    },
                    other => other,
                }
            })?;
        }
        Ok(day)
    }

    fn persons(&self) -> usize {
        self.person_offsets.len().saturating_sub(1)
    }
}

/// The usable events of one person, alternating in direction, in order of
/// day; `days` are the checked days of the events.
fn alternating(
    e: &Events<'_>,
    days: &[i64],
    person: usize,
    same_day: SameDay,
    out: &mut Vec<(i64, Direction)>,
) {
    out.clear();
    let (lo, hi) = (e.person_offsets[person], e.person_offsets[person + 1]);
    let mut i = lo;
    while i < hi {
        let day = days[i];
        let mut j = i;
        let (mut has_out, mut has_in) = (false, false);
        while j < hi && days[j] == day {
            match e.direction[j] {
                Direction::Out => has_out = true,
                Direction::In => has_in = true,
            }
            j += 1;
        }
        i = j;
        let direction = match (has_out, has_in, same_day) {
            (true, true, SameDay::Cancel) => continue,
            (true, true, SameDay::KeepOut) | (true, false, _) => Direction::Out,
            _ => Direction::In,
        };
        if out.last().is_none_or(|&(_, last)| last != direction) {
            out.push((day, direction));
        }
    }
}

/// The residence spells of every person.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length, the offsets are
/// not a layout over the events, a day is null, or a person's days decrease.
pub fn residence_spells(e: &Events<'_>, same_day: SameDay) -> Result<Spells, Error> {
    let days = e.check()?;
    let mut out = Spells {
        person_offsets: vec![0],
        ..Spells::default()
    };
    let mut events = Vec::new();
    let as_day = |d: i64| Day::from_unix_days(d).unwrap_or(Day::MIN);
    for person in 0..e.persons() {
        alternating(e, days.values(), person, same_day, &mut events);
        for (k, &(day, direction)) in events.iter().enumerate() {
            match direction {
                Direction::Out if k == 0 => {
                    out.from.push(None);
                    out.to.push(Some(as_day(day)));
                }
                Direction::Out => {}
                Direction::In => {
                    out.from.push(Some(as_day(day)));
                    out.to
                        .push(events.get(k + 1).map(|&(next, _)| as_day(next)));
                }
            }
        }
        out.person_offsets.push(out.from.len());
    }
    Ok(out)
}

/// Whether each `(person, day)` query falls in a spell of the person, ends
/// included. A person with no spell is resident on every day.
///
/// # Errors
///
/// [`Error::Input`] when the query columns differ in length or a query day
/// is null, and [`Error::OutOfRange`] when a person is not below the number
/// of persons of `spells`.
pub fn resident_on(spells: &Spells, person: &[u32], day: &DateCol<'_>) -> Result<Vec<bool>, Error> {
    let day = dates::required("day", day)?;
    let day = day.values();
    length("day", person.len(), day.len())?;
    let persons = spells.person_offsets.len().saturating_sub(1);
    person
        .iter()
        .zip(day)
        .enumerate()
        .map(|(row, (&p, &d))| {
            let p = person_in_range(row, p, persons)?;
            let range = spells.person_offsets[p]..spells.person_offsets[p + 1];
            if range.is_empty() {
                return Ok(true);
            }
            // Spells are sorted and disjoint, so only the last one that has
            // started by `d`, an unknown start counting as started, can hold
            // it.
            let started = choose_sorted(&spells.from[range.clone()], d, &latest_started());
            Ok(started
                .is_some_and(|i| spells.to[range.start + i].is_none_or(|to| d <= to.unix_days())))
        })
        .collect()
}

/// The person of query `row` as a position, or [`Error::OutOfRange`].
fn person_in_range(row: usize, person: u32, persons: usize) -> Result<usize, Error> {
    let p = person as usize;
    if p < persons {
        Ok(p)
    } else {
        Err(Error::OutOfRange {
            what: "person",
            row: Some(row),
            value: u64::from(person),
            limit: persons as u64,
        })
    }
}

/// The day of each person's first emigration on or after a day, among the
/// usable events of [`residence_spells`], or `None` when there is none. A
/// second departure with no return between is not counted.
///
/// # Errors
///
/// As [`residence_spells`], [`Error::OutOfRange`] when a person is not
/// below the number of persons, and [`Error::Input`] when the query columns
/// differ in length or a query day is null.
pub fn first_departure_on_or_after(
    e: &Events<'_>,
    same_day: SameDay,
    person: &[u32],
    day: &DateCol<'_>,
) -> Result<Vec<Option<Day>>, Error> {
    let days = e.check()?;
    let day = dates::required("day", day)?;
    let day = day.values();
    length("day", person.len(), day.len())?;
    let mut events = Vec::new();
    let mut departures: Vec<Option<i64>> = Vec::new();
    let rule = first_on_or_after();
    person
        .iter()
        .zip(day)
        .enumerate()
        .map(|(row, (&p, &d))| {
            let p = person_in_range(row, p, e.persons())?;
            alternating(e, days.values(), p, same_day, &mut events);
            departures.clear();
            departures.extend(
                events
                    .iter()
                    .filter(|&&(_, direction)| direction == Direction::Out)
                    .map(|&(day, _)| Some(day)),
            );
            Ok(choose_sorted(&departures[..], d, &rule)
                .and_then(|i| departures[i])
                .and_then(Day::from_unix_days))
        })
        .collect()
}

/// Why observation ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[non_exhaustive]
pub enum EndReason {
    /// Death.
    Death,
    /// Emigration.
    Emigration,
    /// A date on which the delivered data stop, earlier than the study end.
    DataCut,
    /// The end of the study period.
    Administrative,
}

impl EndReason {
    /// Every reason, in the order ties are resolved: the first reason whose
    /// day is the earliest is the one reported.
    pub const ALL: &'static [Self] = &[
        Self::Death,
        Self::Emigration,
        Self::DataCut,
        Self::Administrative,
    ];

    /// The stable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Death => "death",
            Self::Emigration => "emigration",
            Self::DataCut => "data_cut",
            Self::Administrative => "administrative",
        }
    }
}

/// The days on which observation of a person can end early, each `None`
/// when it did not happen. The fields are named so that no two dates can be
/// swapped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Exits {
    /// The day of death.
    pub death: Option<Day>,
    /// The day of emigration.
    pub emigration: Option<Day>,
    /// The day on which the delivered data stop.
    pub data_cut: Option<Day>,
}

/// The earliest of death, emigration, a data cut and the study end, with the
/// reason. On a tie the reason is the first of death, emigration, data cut,
/// administrative end that has the earliest day.
///
/// ```
/// use epistat_core::Day;
/// use epistat_register::residence::{EndReason, Exits, observation_end};
///
/// let study_end = Day::civil(2023, 12, 31).expect("a date");
/// let death = Day::civil(2021, 5, 2).expect("a date");
/// let exits = Exits { death: Some(death), ..Exits::default() };
/// assert_eq!(observation_end(study_end, exits), (death, EndReason::Death));
/// ```
#[must_use]
pub fn observation_end(study_end: Day, exits: Exits) -> (Day, EndReason) {
    let mut best = (study_end, EndReason::Administrative);
    for (day, reason) in [
        (exits.data_cut, EndReason::DataCut),
        (exits.emigration, EndReason::Emigration),
        (exits.death, EndReason::Death),
    ] {
        if let Some(day) = day
            && day <= best.0
        {
            best = (day, reason);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_days::*;
    use Direction::{In, Out};

    /// The search `resident_on` had before it called `asof`.
    fn resident_by_partition(spells: &Spells, p: usize, d: i64) -> bool {
        let range = spells.person_offsets[p]..spells.person_offsets[p + 1];
        if range.is_empty() {
            return true;
        }
        let from = &spells.from[range.clone()];
        let started = from.partition_point(|f| f.is_none_or(|f| f <= uday(d)));
        started > 0 && spells.to[range.start + started - 1].is_none_or(|to| uday(d) <= to)
    }

    /// The scan `first_departure_on_or_after` had before it called `asof`.
    fn departure_by_scan(
        e: &Events<'_>,
        days: &[i64],
        same_day: SameDay,
        p: usize,
        d: i64,
    ) -> Option<i64> {
        let mut events = Vec::new();
        alternating(e, days, p, same_day, &mut events);
        events
            .iter()
            .find(|&&(day, direction)| direction == Out && day >= d)
            .map(|&(day, _)| day)
    }

    #[test]
    fn the_lookups_agree_with_the_searches_they_replace() {
        let mut state = 17_u64;
        let mut below = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % m).cast_signed()
        };
        let (mut day, mut direction, mut offsets) = (vec![], vec![], vec![0]);
        for _ in 0..3_000 {
            let mut d = below(10);
            for _ in 0..below(7) {
                d += below(6);
                day.push(d);
                direction.push(if below(2) == 0 { Out } else { In });
            }
            offsets.push(day.len());
        }
        let e = Events {
            person_offsets: &offsets,
            day: ucol(&day),
            direction: &direction,
        };
        for same_day in [SameDay::Cancel, SameDay::KeepOut, SameDay::KeepIn] {
            let spells = residence_spells(&e, same_day).unwrap();
            let person: Vec<u32> = (0..3_000_u32).flat_map(|p| [p; 4]).collect();
            let query: Vec<i64> = person.iter().map(|_| below(45) - 2).collect();
            let resident = resident_on(&spells, &person, &ucol(&query)).unwrap();
            let departure =
                first_departure_on_or_after(&e, same_day, &person, &ucol(&query)).unwrap();
            for (i, (&p, &d)) in person.iter().zip(&query).enumerate() {
                assert_eq!(resident[i], resident_by_partition(&spells, p as usize, d));
                assert_eq!(
                    departure[i],
                    departure_by_scan(&e, &day, same_day, p as usize, d).map(uday)
                );
            }
        }
    }

    type Spell = (Option<i64>, Option<i64>);

    #[test]
    fn spells_become_a_span_set_in_the_window() {
        // Person 0 leaves on day 9 and returns on day 20; person 1 has no
        // move; person 2 arrives on day 50, after the window.
        let day = [9, 20, 50];
        let direction = [Out, In, In];
        let e = Events {
            person_offsets: &[0, 2, 2, 3],
            day: ucol(day),
            direction: &direction,
        };
        let spells = residence_spells(&e, SameDay::Cancel).unwrap();
        let set = spells.span_set(&ucol([0; 3]), &ucol([30; 3])).unwrap();
        assert_eq!(set.key_offsets, [0, 2, 3, 3]);
        assert_eq!(set.start, udays(&[0, 20, 0]));
        assert_eq!(set.end, udays(&[10, 30, 30]));
        // Every day in the window agrees with resident_on.
        for p in 0..3_u32 {
            for d in 0..30 {
                let rows = set.key_offsets[p as usize]..set.key_offsets[p as usize + 1];
                let in_set = rows
                    .clone()
                    .any(|r| set.start[r] <= uday(d) && uday(d) < set.end[r]);
                assert_eq!(in_set, resident_on(&spells, &[p], &ucol([d])).unwrap()[0]);
            }
        }
        assert!(spells.span_set(&ucol([0; 2]), &ucol([30; 2])).is_err());
    }

    fn run(events: &[&[(i64, Direction)]], same_day: SameDay) -> Vec<Vec<Spell>> {
        let mut offsets = vec![0];
        let (mut day, mut direction) = (Vec::new(), Vec::new());
        for person in events {
            for &(d, dir) in *person {
                day.push(d);
                direction.push(dir);
            }
            offsets.push(day.len());
        }
        let e = Events {
            person_offsets: &offsets,
            day: ucol(&day),
            direction: &direction,
        };
        let s = residence_spells(&e, same_day).unwrap();
        (0..events.len())
            .map(|p| {
                (s.person_offsets[p]..s.person_offsets[p + 1])
                    .map(|i| (s.from[i].map(Day::unix_days), s.to[i].map(Day::unix_days)))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn hand_cases() {
        let got = run(
            &[
                &[(10, Out), (20, In)],
                &[(10, Out), (15, Out), (20, In), (30, Out)],
                &[(10, Out), (10, In)],
                &[(10, In)],
                &[(10, Out)],
                &[],
                &[(5, In), (5, Out), (9, In)],
            ],
            SameDay::Cancel,
        );
        assert_eq!(got[0], [(None, Some(10)), (Some(20), None)]);
        assert_eq!(got[1], [(None, Some(10)), (Some(20), Some(30))]);
        assert_eq!(got[2], []);
        assert_eq!(got[3], [(Some(10), None)]);
        assert_eq!(got[4], [(None, Some(10))]);
        assert_eq!(got[5], []);
        assert_eq!(got[6], [(Some(9), None)]);
    }

    #[test]
    fn the_three_readings_of_a_same_day_pair() {
        let events: &[&[(i64, Direction)]] = &[&[(3, Out), (10, Out), (10, In)]];
        assert_eq!(run(events, SameDay::Cancel)[0], [(None, Some(3))]);
        assert_eq!(run(events, SameDay::KeepOut)[0], [(None, Some(3))]);
        assert_eq!(
            run(events, SameDay::KeepIn)[0],
            [(None, Some(3)), (Some(10), None)]
        );
    }

    #[test]
    fn residence_queries_include_both_ends() {
        let events: &[&[(i64, Direction)]] = &[&[(10, Out), (20, In), (30, Out)], &[], &[(5, In)]];
        let mut offsets = vec![0];
        let (mut day, mut direction) = (Vec::new(), Vec::new());
        for p in events {
            for &(d, dir) in *p {
                day.push(d);
                direction.push(dir);
            }
            offsets.push(day.len());
        }
        let e = Events {
            person_offsets: &offsets,
            day: ucol(&day),
            direction: &direction,
        };
        let s = residence_spells(&e, SameDay::Cancel).unwrap();
        let q: Vec<u32> = vec![0; 8];
        let d = [-100, 10, 11, 19, 20, 30, 31, 1000];
        assert_eq!(
            resident_on(&s, &q, &ucol(d)).unwrap(),
            [true, true, false, false, true, true, false, false]
        );
        assert_eq!(
            resident_on(&s, &[1, 1], &ucol([-5, 5])).unwrap(),
            [true, true]
        );
        assert_eq!(
            resident_on(&s, &[2, 2], &ucol([4, 5])).unwrap(),
            [false, true]
        );
        assert!(resident_on(&s, &[3], &ucol([0])).is_err());
        let f =
            first_departure_on_or_after(&e, SameDay::Cancel, &[0, 0, 0, 1], &ucol([0, 11, 31, 0]))
                .unwrap();
        assert_eq!(f, [Some(uday(10)), Some(uday(30)), None, None]);
    }

    #[test]
    fn observation_end_ties_follow_the_precedence() {
        let observation_end =
            |study_end, death: Option<i64>, emigration: Option<i64>, data_cut: Option<i64>| {
                let exits = Exits {
                    death: death.map(uday),
                    emigration: emigration.map(uday),
                    data_cut: data_cut.map(uday),
                };
                let (day, reason) = observation_end(uday(study_end), exits);
                (day.unix_days(), reason)
            };
        assert_eq!(
            observation_end(100, Some(50), Some(50), Some(50)),
            (50, EndReason::Death)
        );
        assert_eq!(
            observation_end(100, None, Some(50), Some(50)),
            (50, EndReason::Emigration)
        );
        assert_eq!(
            observation_end(100, None, None, Some(100)),
            (100, EndReason::DataCut)
        );
        assert_eq!(
            observation_end(100, Some(120), None, None),
            (100, EndReason::Administrative)
        );
    }

    #[test]
    fn refusals() {
        let bad = Events {
            person_offsets: &[0, 2],
            day: ucol([5, 3]),
            direction: &[Out, In],
        };
        assert!(residence_spells(&bad, SameDay::Cancel).is_err());
        let bad = Events {
            person_offsets: &[0, 1],
            day: ucol([5, 3]),
            direction: &[Out, In],
        };
        assert!(residence_spells(&bad, SameDay::Cancel).is_err());
    }

    #[test]
    fn spells_from_columns_must_be_sorted_and_disjoint() {
        let spells = |from: &[Option<i64>], to: &[Option<i64>]| {
            Spells::new(vec![0, from.len()], uodays(from), uodays(to))
        };
        // What residence_spells gives: an unknown start first, an open end last.
        let ok = spells(&[None, Some(20)], &[Some(10), None]).unwrap();
        assert_eq!(
            resident_on(&ok, &[0, 0, 0], &ucol([10, 15, 20])).unwrap(),
            [true, false, true]
        );
        // Spells that touch on consecutive days are disjoint.
        assert!(spells(&[Some(1), Some(4)], &[Some(3), Some(5)]).is_ok());
        let unsorted = Err(Error::Input(InputError::Unsorted {
            what: "spells",
            row: 1,
        }));
        // Overlapping, sharing a day, after an open end, and an unknown start
        // that is not the first.
        assert_eq!(spells(&[Some(1), Some(5)], &[Some(10), Some(12)]), unsorted);
        assert_eq!(
            spells(&[Some(1), Some(10)], &[Some(10), Some(12)]),
            unsorted
        );
        assert_eq!(spells(&[Some(1), Some(20)], &[None, None]), unsorted);
        assert_eq!(spells(&[Some(1), None], &[Some(3), Some(9)]), unsorted);
        assert_eq!(
            spells(&[Some(5)], &[Some(4)]),
            Err(Error::EndBeforeStart {
                what: "spells",
                row: 0
            })
        );
        // The first spell of the next person may start anywhere.
        assert!(
            Spells::new(
                vec![0, 1, 2],
                vec![Some(uday(5)), Some(uday(1))],
                vec![Some(uday(9)), Some(uday(2))]
            )
            .is_ok()
        );
        assert!(Spells::new(vec![0, 2], vec![Some(uday(1))], vec![Some(uday(2))]).is_err());
        assert!(Spells::new(vec![0, 1], vec![Some(uday(1))], vec![]).is_err());
    }
}
