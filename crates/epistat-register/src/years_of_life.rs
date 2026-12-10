//! Follow-up split by year of life, with death and emigration as exits and
//! censoring at the end of a register's coverage.
//!
//! When everyone enters on a birthday, attained age and time since entry are
//! one time scale, and follow-up is counted per year of life. This module is
//! the rule for one person; a caller that builds the panel as a table can
//! check its rows against it.
//!
//! The same rule gives follow-up years counted from an index date: pass the
//! index date as `birth`, ages from 0, and the censoring date as the one exit.
//!
//! ```
//! use epistat_core::Day;
//! use epistat_register::LeapBirthday;
//! use epistat_register::years_of_life::{ExitDays, years_of_life};
//!
//! let date = |y, m, d| Day::civil(y, m, d).expect("a date");
//! let exits = ExitDays { death: Some(date(2020, 6, 1)), emigration: None };
//! let years = years_of_life(date(2000, 2, 29), exits, 18..=25, LeapBirthday::February28);
//! assert_eq!(years.len(), 3); // 18, 19 and 20, the year of the death
//! assert_eq!(years[0].start, date(2018, 2, 28));
//! assert_eq!(years[0].interval_days(), 365);
//! assert!(years[2].died);
//! ```
//!
//! # Rules
//!
//! Every interval is closed, its days counted at both ends.
//!
//! - Year of life $a$ runs from the $a$-th birthday to the day before the
//!   $(a + 1)$-th, so it has 365 or 366 days. [`LeapBirthday`] says where the
//!   birthday of a 29 February birth falls in a common year.
//! - Follow-up ends on the earlier of death and emigration, and that day is
//!   observed. Observed days are
//!   $\min(\text{end}, \text{exit}) - \text{start} + 1$, and a year of life
//!   with none gives no row.
//! - A death is an event of the year it falls in only on or before any
//!   emigration: a death after emigration is outside follow-up. An emigration
//!   is an event only before any death, so on the same day the death counts.
//! - Person-time is observed days over the interval's own length, so a full
//!   year is exactly 1.
//!
//! [`YearOfLife::censored_at`] ends the observation at the last day a register
//! covers. Days after it are not observed, a year of life that begins after it
//! is dropped, and an exit after it is not an event, since the register could
//! not have recorded it. [`YearOfLife::observed_through`] asks whether a whole
//! year of life is observed by a second, earlier coverage end, without
//! censoring at it.

use std::ops::RangeInclusive;

use epistat_core::Day;

use crate::age::birthday_days;
use crate::{AgeRule, LeapBirthday};

/// One year of life of one person and what was observed in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YearOfLife {
    /// Attained age in completed years.
    pub age: u32,
    /// The `age`-th birthday.
    pub start: Day,
    /// The day before the next birthday.
    pub end: Day,
    /// Days of the interval under observation, the exit day included.
    pub observed_days: i64,
    /// Death falls in the interval, on or before any emigration.
    pub died: bool,
    /// Emigration falls in the interval, before any death.
    pub emigrated: bool,
}

/// A year of life censored at a coverage end, from
/// [`YearOfLife::censored_at`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Censored {
    /// The year with its observed days capped at the coverage end and its
    /// exits cleared when they fall after it.
    pub year: YearOfLife,
    /// Neither an exit nor the coverage end cut the year short.
    pub fully_observed: bool,
    /// The coverage end falls before the last day of the year, whether or not
    /// an exit also falls in it.
    pub cut_by_coverage_end: bool,
}

impl YearOfLife {
    /// The length of the interval, 365 or 366 days.
    #[must_use]
    pub const fn interval_days(&self) -> i64 {
        self.end.days_since(self.start) + 1
    }

    /// Observed days over the interval's length.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "day counts of one year are far below 2^53"
    )]
    pub fn person_time(&self) -> f64 {
        self.observed_days as f64 / self.interval_days() as f64
    }

    /// Days from the start of the year to `through`, inclusive; negative for
    /// a year that begins after it.
    const fn days_to(&self, through: Day) -> i64 {
        through.days_since(self.start) + 1
    }

    /// The year censored at `through`, the last day a register covers.
    /// `None` when no day of it is observed by then.
    #[must_use]
    pub fn censored_at(&self, through: Day) -> Option<Censored> {
        let to_horizon = self.days_to(through);
        let observed_days = self.observed_days.min(to_horizon).max(0);
        if observed_days == 0 {
            return None;
        }
        let exit_seen = self.observed_days <= to_horizon;
        Some(Censored {
            year: Self {
                observed_days,
                died: self.died && exit_seen,
                emigrated: self.emigrated && exit_seen,
                ..*self
            },
            fully_observed: observed_days == self.interval_days(),
            cut_by_coverage_end: to_horizon < self.interval_days(),
        })
    }

    /// Whether the observed part of the year reaches its whole length by
    /// `through`, a coverage end earlier than the one the year was censored
    /// at.
    #[must_use]
    pub fn observed_through(&self, through: Day) -> bool {
        self.observed_days.min(self.days_to(through)).max(0) == self.interval_days()
    }
}

/// The days on which a person left observation, each `None` when it did
/// not happen. The fields are named so that the two cannot be swapped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExitDays {
    /// The day of death.
    pub death: Option<Day>,
    /// The day of emigration.
    pub emigration: Option<Day>,
}

/// The years of life `ages` of a person born on `birth`, with the exits of
/// `exits`, that have at least one observed day. See the [module](self).
#[must_use]
pub fn years_of_life(
    birth: Day,
    exits: ExitDays,
    ages: RangeInclusive<u32>,
    leap: LeapBirthday,
) -> Vec<YearOfLife> {
    let rule = AgeRule::CivilYears(leap);
    let birth = birth.unix_days();
    let death = exits.death.map(Day::unix_days);
    let emigration = exits.emigration.map(Day::unix_days);
    let exit = match (death, emigration) {
        (Some(d), Some(e)) => Some(d.min(e)),
        (one, other) => one.or(other),
    };
    let mut out = Vec::new();
    for age in ages {
        let (Some(start), Some(next)) = (
            birthday_days(birth, age, rule),
            age.checked_add(1)
                .and_then(|next| birthday_days(birth, next, rule)),
        ) else {
            break;
        };
        let end = next - 1;
        let (Some(start_day), Some(end_day)) = (Day::from_unix_days(start), Day::from_unix_days(end))
        else {
            break;
        };
        let observed_end = exit.map_or(end, |exit| end.min(exit));
        let observed_days = (observed_end - start + 1).max(0);
        if observed_days == 0 {
            continue;
        }
        let within = |day: i64| (start..=end).contains(&day);
        out.push(YearOfLife {
            age,
            start: start_day,
            end: end_day,
            observed_days,
            died: death.is_some_and(|d| within(d) && emigration.is_none_or(|e| d <= e)),
            emigrated: emigration.is_some_and(|e| within(e) && death.is_none_or(|d| e < d)),
        });
    }
    out
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::test_days::*;
    use super::*;
    use crate::person_time::days_from_civil;

    fn day(y: i64, m: i64, d: i64) -> Day {
        uday(days_from_civil(y, m, d))
    }

    fn years(
        birth: Day,
        death: Option<Day>,
        emigration: Option<Day>,
        ages: RangeInclusive<u32>,
        leap: LeapBirthday,
    ) -> Vec<YearOfLife> {
        years_of_life(birth, ExitDays { death, emigration }, ages, leap)
    }

    #[test]
    fn a_full_follow_up_has_one_whole_year_per_age() {
        let years = years(day(2001, 7, 4), None, None, 18..=20, LeapBirthday::March1);
        let got: Vec<(u32, i64, i64)> = years
            .iter()
            .map(|y| (y.age, y.interval_days(), y.observed_days))
            .collect();
        // Age 18 runs from 4 July 2019 and holds 29 February 2020.
        assert_eq!(got, vec![(18, 366, 366), (19, 365, 365), (20, 365, 365)]);
        assert!(
            years
                .iter()
                .all(|y| y.person_time().to_bits() == 1.0_f64.to_bits())
        );
    }

    #[test]
    fn a_leap_day_birth_follows_the_named_rule() {
        let birth = day(2000, 2, 29);
        let feb = years(birth, None, None, 18..=18, LeapBirthday::February28);
        let mar = years(birth, None, None, 18..=18, LeapBirthday::March1);
        assert_eq!(
            (feb[0].start, feb[0].end),
            (day(2018, 2, 28), day(2019, 2, 27))
        );
        assert_eq!(
            (mar[0].start, mar[0].end),
            (day(2018, 3, 1), day(2019, 2, 28))
        );
    }

    #[test]
    fn the_exit_day_is_observed_and_ends_follow_up() {
        let birth = day(2000, 1, 1);
        let years = years(
            birth,
            Some(day(2019, 1, 1)),
            None,
            18..=22,
            LeapBirthday::March1,
        );
        assert_eq!(years.len(), 2);
        assert_eq!(years[1].observed_days, 1);
        assert!(years[1].died && !years[0].died);
    }

    #[test]
    fn death_wins_a_tie_and_a_later_death_is_not_an_event() {
        let birth = day(2000, 1, 1);
        let same = day(2018, 5, 1);
        let tie = years(birth, Some(same), Some(same), 18..=18, LeapBirthday::March1);
        assert!(tie[0].died && !tie[0].emigrated);
        let later = years(
            birth,
            Some(day(2018, 9, 1)),
            Some(same),
            18..=18,
            LeapBirthday::March1,
        );
        assert!(!later[0].died && later[0].emigrated);
        assert_eq!(later[0].observed_days, same.days_since(day(2018, 1, 1)) + 1);
    }

    #[test]
    fn censoring_caps_days_and_clears_exits_after_the_end() {
        let birth = day(2000, 1, 1);
        let death = day(2018, 10, 1);
        let year = years(birth, Some(death), None, 18..=18, LeapBirthday::March1)[0];
        let cut = year.censored_at(day(2018, 6, 30)).unwrap();
        assert_eq!(cut.year.observed_days, 181);
        assert!(!cut.year.died && !cut.fully_observed && cut.cut_by_coverage_end);
        let after = year.censored_at(day(2019, 6, 30)).unwrap();
        assert_eq!(after.year, year);
        assert!(!after.fully_observed && !after.cut_by_coverage_end);
        assert_eq!(year.censored_at(day(2017, 12, 31)), None);
        let whole = years(birth, None, None, 18..=18, LeapBirthday::March1)[0];
        assert!(whole.observed_through(day(2018, 12, 31)));
        assert!(!whole.observed_through(day(2018, 12, 30)));
    }
}
