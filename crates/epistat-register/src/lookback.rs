//! Emulating the truncated history of an older birth cohort in a younger one.
//!
//! A register that starts on a given day sees all of childhood for people born
//! after it and only part of it for people born before. To measure what the
//! truncation does to a case definition, the history of people with complete
//! childhood is cut as an older cohort's would be, and the case definition is
//! run again on what remains.
//!
//! # Rule
//!
//! A person born on day $b$ is paired with a twin born on day $b^{\prime}$, the
//! same day and month in the emulated birth year, with 29 February moved to
//! 28 February in a common year. The twin's history starts on `history_start`,
//! day $s$, so the twin lost $h = s - b^{\prime}$ days of childhood. The same
//! number of days is hidden from the start of the person's life, and a record
//! on day $d$ is kept when
//!
//! $$
//! d \ge b + h.
//! $$
//!
//! Pairing on day and month gives each person the window of their own twin,
//! so the windows vary within a birth year as the real ones do: in a register
//! starting on 1 January 1994, from about seven years for a 31 December 1986
//! birth to eight years for a 1 January 1986 birth.
//!
//! ```
//! use epistat_core::Day;
//! use epistat_register::lookback::first_visible_day;
//!
//! let date = |y, m, d| Day::civil(y, m, d).expect("a date");
//! let birth = date(2000, 6, 15);
//! let start = date(1994, 1, 1);
//! let first = first_visible_day(birth, 1990, start).expect("a day");
//! // The 1990 twin lost the days from 15 June 1990 to 1 January 1994.
//! assert_eq!(first - birth, start - date(1990, 6, 15));
//! ```

use epistat_core::Day;

use crate::LeapBirthday;
use crate::person_time::{add_years, year_from_days};

/// The first day of a person's history that a twin born in
/// `emulated_birth_year`, whose history starts on `history_start`, would see,
/// counted as the same number of days from the person's own birth, or
/// `None` when that day is not a [`Day`]. See the [module](self).
#[must_use]
pub fn first_visible_day(birth: Day, emulated_birth_year: i32, history_start: Day) -> Option<Day> {
    let (birth, history_start) = (birth.unix_days(), history_start.unix_days());
    let shift = i64::from(emulated_birth_year) - year_from_days(birth);
    let twin = add_years(birth, shift, LeapBirthday::February28);
    Day::from_unix_days(birth + (history_start - twin))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person_time::days_from_civil;
    use crate::test_days::*;

    fn start() -> i64 {
        days_from_civil(1994, 1, 1)
    }

    #[test]
    fn the_window_varies_within_the_emulated_year() {
        let early = days_from_civil(2001, 1, 1);
        let late = days_from_civil(2001, 12, 31);
        let hidden = |birth: i64| {
            first_visible_day(uday(birth), 1986, uday(start()))
                .unwrap()
                .days_since(uday(birth))
        };
        assert_eq!(hidden(early), start() - days_from_civil(1986, 1, 1));
        assert_eq!(hidden(late), start() - days_from_civil(1986, 12, 31));
    }

    #[test]
    fn a_leap_day_birth_pairs_with_28_february() {
        let birth = days_from_civil(2000, 2, 29);
        let first = first_visible_day(uday(birth), 1990, uday(start())).unwrap();
        assert_eq!(
            first.days_since(uday(birth)),
            start() - days_from_civil(1990, 2, 28)
        );
        let leap = first_visible_day(uday(birth), 1992, uday(start())).unwrap();
        assert_eq!(
            leap.days_since(uday(birth)),
            start() - days_from_civil(1992, 2, 29)
        );
    }
}
