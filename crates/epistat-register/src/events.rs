//! Event definitions: first event in a window, washout, prevalent status and
//! confirmation by a second record.
//!
//! A register case definition is a rule over the dated events of a person: the
//! day of the first qualifying event after the start of follow-up, whether the
//! person was already a case before it (prevalent, and excluded from an
//! incidence study), how far back the record reaches (the washout or
//! look-back), and whether one event is enough or a second one must confirm
//! it \[1, 2\]. Which rows are events, by code, contact type or diagnosis
//! position, is the caller's: each row carries a mask with bit $k$ set when it
//! is a qualifying event of definition $k$, for instance from
//! [`CodeMap::classify`](crate::codes::CodeMap::classify). This module does
//! the time logic, and one pass over a person serves up to 64 definitions.
//!
//! # Windows
//!
//! For a person with entry $e$, exit $x$ and history start $h$, and a rule
//! whose look-back starts on day $s$ (see below), the window start is
//! $w = e + 1$ when `entry_day` is [`IndexDay::Included`] and $w = e$
//! otherwise, the prior window is $[\max(s, h), w)$ and the follow-up window
//! is $[\max(w, h), x]$.
//!
//! An event on the entry day is therefore before entry when `entry_day` is
//! [`IndexDay::Included`] and in the follow-up window otherwise, never both.
//! The look-back start $s$ is by [`Lookback`]:
//!
//! - [`Lookback::None`]: there is no prior window and the status is
//!   [`PriorStatus::NotAssessed`].
//! - [`Lookback::Days`]: $s = e - d$ for `Days(d)`. `heaven` looks back
//!   $365.25 \thinspace \ell$ days, with $\ell$ its argument `look.back`, and
//!   keeps `data.date >= index - look.back * 365.25`, which for whole days is
//!   `Days(d)` with $d = \lfloor 365.25 \thinspace \ell \rfloor$.
//! - [`Lookback::Years`]: the date $n$ years before $e$, by civil years. For
//!   an entry on 29 February in a year $n$ years back that is not a leap year
//!   the [`LeapBirthday`] rule says whether it is 28 February or 1 March.
//! - [`Lookback::Unlimited`]: $s = h$, everything the register can have
//!   recorded.
//!
//! An event before $h$ lies before the register could have recorded it. It is
//! counted in [`Outcome::n_before_history`] and used for nothing else.
//!
//! # Prior status
//!
//! [`PriorStatus::Prevalent`] when an event lies in the prior window.
//! [`PriorStatus::NoneObserved`] when none does and the window lies inside the
//! recorded history, $s \ge h$. [`PriorStatus::HistoryTooShort`] when none
//! does and $s \lt h$: the person may have had an event before the register
//! began.
//! The caller decides how to treat the third state, as not prevalent, as
//! unknown or as an exclusion. A person with no event and a window that starts
//! before the register is not a person with a window and no event.
//!
//! # Confirmation
//!
//! With `require = 2` the case day is read from the events of the follow-up
//! window sorted by day. Let $i$ be the first event for which a later event
//! $j$ exists within $c$ days of it, $t_j - t_i \le c$, with $t$ the day of
//! an event and $c$ the setting `confirm_within_days` (no bound when it is
//! [`None`]). With [`ConfirmBy::Dates`], $j$ must be on a later day than $i$.
//! With [`ConfirmBy::Contacts`], $j$ must belong to a different contact, and
//! may be on the same day. The case day is the day of $i$ for
//! [`CaseDate::FirstEvent`] and of the earliest such $j$ for
//! [`CaseDate::ConfirmingEvent`]. Events outside the follow-up window confirm
//! nothing.
//!
//! # Algorithm
//!
//! Per person the rows are sorted by day. The prior and follow-up windows are
//! two binary searches. The events of a definition in a window are one scan
//! of the window's rows, and the confirmation is one pass over them with a
//! pointer to the next later day, or the next different contact. A person
//! with no row for a definition costs a bit test. The work is
//! $O(\text{rows} + \text{persons} \times \text{definitions} + \text{window rows})$,
//! and no result depends on a thread count: the function is serial.
//!
//! # References
//!
//! 1. Schmidt M, Schmidt SAJ, Sandegaard JL, Ehrenstein V, Pedersen L,
//!    Sorensen HT. The Danish National Patient Registry: a review of content,
//!    data quality, and research potential. Clin Epidemiol. 2015;7:449-90.
//! 2. Lund JL, Richardson DB, Sturmer T. The active comparator, new user
//!    study design in pharmacoepidemiology: historical foundations and
//!    contemporary application. Curr Epidemiol Rep. 2015;2(4):221-8.

use crate::comorbidity::IndexDay;
use crate::dates;
use crate::error::{csr, length};
use crate::person_time::add_years;
use crate::{Error, LeapBirthday};
use epistat_core::{DateCol, Day, InputError, check};
pub use crate::door::{CaseOutcomes, Cases, Definition};

/// How far back from the entry day the prior window reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Lookback {
    /// No prior window.
    None,
    /// A number of days.
    Days(u32),
    /// A number of civil years, with the rule for a 29 February entry.
    Years(u32, LeapBirthday),
    /// Back to the start of the recorded history.
    Unlimited,
}

impl Lookback {
    /// The first day of the prior window for an entry day and a history start,
    /// or [`None`] for [`Lookback::None`].
    ///
    /// # Errors
    ///
    /// [`Error::DayOverflow`] when the first day of the window is not a
    /// [`Day`].
    pub fn window_start(self, entry: Day, history_start: Day) -> Result<Option<Day>, Error> {
        self.start(entry.unix_days(), history_start.unix_days())
            .map(|start| dates::day("lookback", 0, start))
            .transpose()
    }

    /// [`window_start`](Self::window_start) on Unix days.
    pub(crate) fn start(self, entry: i64, history_start: i64) -> Option<i64> {
        match self {
            Self::None => None,
            Self::Days(days) => Some(entry.saturating_sub(i64::from(days))),
            Self::Years(years, leap) => Some(add_years(entry, -i64::from(years), leap)),
            Self::Unlimited => Some(history_start),
        }
    }
}

/// Which event of a confirmed pair gives the day of the case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum CaseDate {
    /// The first of the two events.
    FirstEvent,
    /// The confirming event.
    ConfirmingEvent,
}

/// What makes two events a confirmed pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ConfirmBy {
    /// The events are on different days.
    Dates,
    /// The events belong to different contacts, which needs
    /// [`EventRows::contact`].
    Contacts,
}

epistat_core::spec! {
    /// The rule of one definition. By default one event is a case and an
    /// event on the entry day is in the follow-up window.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Rule {
        required {
            /// The look-back of the prior window.
            lookback / get_lookback: Lookback, r _;
        }
        optional {
            /// 1 when one event is a case, 2 when a second event must
            /// confirm it.
            require / get_require: u32 = 1, r _;
            /// What makes the second event a confirmation. Used when
            /// `require` is 2.
            confirm_by / get_confirm_by: ConfirmBy = ConfirmBy::Dates, r _;
            /// Which of the two events dates the case. Used when `require` is
            /// 2.
            date_of_case / get_date_of_case: CaseDate = CaseDate::FirstEvent, r _;
            /// Whether an event on the entry day is before entry
            /// ([`IndexDay::Included`]) or in the follow-up window.
            entry_day / get_entry_day: IndexDay = IndexDay::Excluded, r _;
        }
        maybe {
            /// The longest time in days between the two events; no limit when
            /// unset. Used when `require` is 2.
            confirm_within_days / get_confirm_within_days: u32, r _;
        }
    }
}

/// The events of all persons, in CSR layout.
#[derive(Clone, Debug)]
pub struct EventRows<'a> {
    /// `person_offsets[p]..person_offsets[p + 1]` are the rows of person `p`.
    /// Its length is the number of persons plus one.
    pub person_offsets: &'a [usize],
    /// The day of each row, with no null. Rows are sorted by day within a
    /// person.
    pub day: DateCol<'a>,
    /// Bit `k` of a row's mask is set when the row is a qualifying event of
    /// definition `k`.
    pub mask: &'a [u64],
    /// The contact of each row, for [`ConfirmBy::Contacts`].
    pub contact: Option<&'a [u32]>,
}

/// The windows of each person, one value per person, with no null.
#[derive(Clone, Debug)]
pub struct PersonWindows<'a> {
    /// The start of follow-up, or the index date.
    pub entry: DateCol<'a>,
    /// The end of follow-up, at least the entry.
    pub exit: DateCol<'a>,
    /// The first day the register could have recorded the person.
    pub history_start: DateCol<'a>,
}

/// What the prior window shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PriorStatus {
    /// The rule has no look-back.
    NotAssessed,
    /// No event in a window that lies inside the recorded history.
    NoneObserved,
    /// An event in the prior window.
    Prevalent,
    /// No event found, but the window starts before the recorded history.
    HistoryTooShort,
}

/// The result for one person and one definition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Outcome {
    /// The day of the first event in the follow-up window.
    pub first_in_window: Option<Day>,
    /// The day of the case after the confirmation rule.
    pub case_day: Option<Day>,
    /// What the prior window shows.
    pub prior: PriorStatus,
    /// The number of events in the follow-up window.
    pub n_events_in_window: u32,
    /// The number of events before the start of the recorded history.
    pub n_before_history: u32,
}

/// The outcomes of every definition for every person, in one column ordered
/// by definition and then person.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Outcomes {
    persons: usize,
    definitions: usize,
    cells: Vec<Outcome>,
}

impl Outcomes {
    /// The number of persons.
    #[must_use]
    pub fn persons(&self) -> usize {
        self.persons
    }

    /// The number of definitions.
    #[must_use]
    pub fn definitions(&self) -> usize {
        self.definitions
    }

    /// All cells, definition by definition and person by person within it.
    #[must_use]
    pub fn as_slice(&self) -> &[Outcome] {
        &self.cells
    }

    /// The outcomes of definition `k` for every person, or [`None`] when there
    /// is no such definition.
    #[must_use]
    pub fn definition(&self, k: usize) -> Option<&[Outcome]> {
        if k >= self.definitions {
            return None;
        }
        let start = k * self.persons;
        Some(&self.cells[start..start + self.persons])
    }

    /// The outcomes of each definition in turn, each for every person.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[Outcome]> {
        (0..self.definitions).map(|k| &self[k])
    }

    /// The outcome of definition `k` for person `p`, or [`None`] when either
    /// is out of range.
    #[must_use]
    pub fn get(&self, k: usize, p: usize) -> Option<&Outcome> {
        self.definition(k)?.get(p)
    }
}

impl std::ops::Index<usize> for Outcomes {
    type Output = [Outcome];

    /// The outcomes of definition `k` for every person.
    ///
    /// # Panics
    ///
    /// If there is no definition `k`; [`Outcomes::definition`] returns
    /// [`None`] instead.
    fn index(&self, k: usize) -> &[Outcome] {
        self.definition(k).expect("definition out of range")
    }
}

/// [`EventRows`] and [`PersonWindows`] with the days read as Unix days.
struct Days<'a> {
    day: &'a [i64],
    entry: &'a [i64],
    exit: &'a [i64],
    history_start: &'a [i64],
}

fn validate(
    rows: &EventRows<'_>,
    days: &Days<'_>,
    rules: &[Rule],
) -> Result<usize, Error> {
    let offsets = rows.person_offsets;
    let persons = offsets.len().saturating_sub(1);
    csr("person_offsets", offsets, days.day.len())?;
    length("mask", days.day.len(), rows.mask.len())?;
    if let Some(contact) = rows.contact {
        length("contact", days.day.len(), contact.len())?;
    }
    length("entry", persons, days.entry.len())?;
    length("exit", persons, days.exit.len())?;
    length("history_start", persons, days.history_start.len())?;
    check::non_empty("rules", rules.len())?;
    if rules.len() > 64 {
        return Err(InputError::TooLarge {
            what: "rules",
            limit: 64,
            found: rules.len() as u64,
        }
        .into());
    }
    for (k, rule) in rules.iter().enumerate() {
        if rule.require != 1 && rule.require != 2 {
            return Err(InputError::Domain {
                what: "require",
                value: f64::from(rule.require),
                domain: "{1, 2}",
                row: Some(k),
            }
            .into());
        }
        if rule.require == 2 && rule.confirm_by == ConfirmBy::Contacts && rows.contact.is_none() {
            return Err(Error::Required {
                what: "the contact column",
                by: "a rule that confirms by contacts",
            });
        }
    }
    for p in 0..persons {
        let (a, b) = (offsets[p], offsets[p + 1]);
        check::sorted_by("day", &days.day[a..b], i64::cmp).map_err(|error| match error {
            InputError::Unsorted { what, row } => InputError::Unsorted { what, row: a + row },
            other => other,
        })?;
        if days.entry[p] > days.exit[p] {
            return Err(Error::EndBeforeStart {
                what: "exit",
                row: p,
            });
        }
    }
    Ok(persons)
}

/// Evaluate every definition for every person.
///
/// `rules[k]` is the rule of the definition with bit `k`. The result is one
/// column of [`Outcomes`] ordered by definition and then person.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or a day is null, the
/// offsets are not a CSR layout, the rows of a person are not sorted by day,
/// there are no rules or more than 64, or `require` is not 1 or 2,
/// [`Error::EndBeforeStart`] when a person's exit is before its entry,
/// [`Error::Required`] when a rule that confirms by contacts has no contact
/// column, and [`Error::DayOverflow`] when the day of a case is not a
/// [`Day`].
pub fn evaluate(
    rows: &EventRows<'_>,
    windows: &PersonWindows<'_>,
    rules: &[Rule],
) -> Result<Outcomes, Error> {
    let day = dates::required("day", &rows.day)?;
    let entry = dates::required("entry", &windows.entry)?;
    let exit = dates::required("exit", &windows.exit)?;
    let history_start = dates::required("history_start", &windows.history_start)?;
    let held = Days {
        day: day.values(),
        entry: entry.values(),
        exit: exit.values(),
        history_start: history_start.values(),
    };
    let persons = validate(rows, &held, rules)?;
    let windows = &held;
    let blank = Outcome {
        first_in_window: None,
        case_day: None,
        prior: PriorStatus::NotAssessed,
        n_events_in_window: 0,
        n_before_history: 0,
    };
    let mut out = Outcomes {
        persons,
        definitions: rules.len(),
        cells: vec![blank; persons * rules.len()],
    };
    let mut events: Vec<usize> = Vec::new();
    let mut next_other: Vec<usize> = Vec::new();
    for (p, span) in rows.person_offsets.windows(2).enumerate() {
        let (a, b) = (span[0], span[1]);
        let days = &held.day[a..b];
        let masks = &rows.mask[a..b];
        let present = masks.iter().fold(0_u64, |acc, m| acc | m);
        let (entry, exit, history) = (windows.entry[p], windows.exit[p], windows.history_start[p]);
        for (k, rule) in rules.iter().enumerate() {
            let bit = 1_u64 << k;
            let start = rule.lookback.start(entry, history);
            let outcome = &mut out.cells[k * persons + p];
            let first_real = days.partition_point(|&d| d < history);
            let boundary = entry + i64::from(rule.entry_day == IndexDay::Included);
            let prior_lo = start.map(|s| s.max(history));
            let prior_hits = |lo: i64| -> bool {
                let from = days.partition_point(|&d| d < lo);
                let to = days.partition_point(|&d| d < boundary);
                (from..to).any(|i| masks[i] & bit != 0)
            };
            outcome.prior = match start {
                None => PriorStatus::NotAssessed,
                Some(s) => {
                    let found = present & bit != 0 && prior_lo.is_some_and(prior_hits);
                    if found {
                        PriorStatus::Prevalent
                    } else if s < history {
                        PriorStatus::HistoryTooShort
                    } else {
                        PriorStatus::NoneObserved
                    }
                }
            };
            if present & bit == 0 {
                continue;
            }
            outcome.n_before_history =
                u32::try_from((0..first_real).filter(|&i| masks[i] & bit != 0).count())
                    .unwrap_or(u32::MAX);
            let lo = days.partition_point(|&d| d < boundary.max(history));
            let hi = days.partition_point(|&d| d <= exit);
            events.clear();
            events.extend((lo..hi).filter(|&i| masks[i] & bit != 0));
            outcome.n_events_in_window = u32::try_from(events.len()).unwrap_or(u32::MAX);
            let Some(&first) = events.first() else {
                continue;
            };
            outcome.first_in_window = Some(dates::day("day", a + first, days[first])?);
            let case_day = if rule.require == 1 {
                Some(days[first])
            } else {
                confirmed_case(
                    rule,
                    days,
                    rows.contact.map(|c| &c[a..b]),
                    &events,
                    &mut next_other,
                )
            };
            outcome.case_day = case_day.map(|d| dates::day("day", a, d)).transpose()?;
        }
    }
    Ok(out)
}

/// The case day of a rule that needs a second event, or [`None`].
fn confirmed_case(
    rule: &Rule,
    days: &[i64],
    contact: Option<&[u32]>,
    events: &[usize],
    next_other: &mut Vec<usize>,
) -> Option<i64> {
    let n = events.len();
    // For each event, the index among `events` of the first later event that
    // can confirm it, or `n`.
    next_other.clear();
    next_other.resize(n, n);
    match (rule.confirm_by, contact) {
        (ConfirmBy::Contacts, Some(contact)) => {
            for i in (0..n.saturating_sub(1)).rev() {
                next_other[i] = if contact[events[i + 1]] == contact[events[i]] {
                    next_other[i + 1]
                } else {
                    i + 1
                };
            }
        }
        _ => {
            for i in (0..n.saturating_sub(1)).rev() {
                next_other[i] = if days[events[i + 1]] == days[events[i]] {
                    next_other[i + 1]
                } else {
                    i + 1
                };
            }
        }
    }
    for i in 0..n {
        let j = next_other[i];
        if j == n {
            continue;
        }
        let gap = days[events[j]] - days[events[i]];
        if rule.confirm_within_days.is_none_or(|w| gap <= i64::from(w)) {
            return Some(match rule.date_of_case {
                CaseDate::FirstEvent => days[events[i]],
                CaseDate::ConfirmingEvent => days[events[j]],
            });
        }
    }
    None
}

#[cfg(test)]
mod tests;
