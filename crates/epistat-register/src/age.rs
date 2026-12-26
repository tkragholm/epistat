//! Age in whole years at a date, under a named rule.
//!
//! A date is an `epistat_core::Day`, which carries its epoch, so a SAS date
//! read as a Unix one cannot age a person by ten years. [`ages_at`] is the
//! same rule over columns of dates, each a [`DateCol`] with its epoch named.
//!
//! ```
//! use epistat_core::Day;
//! use epistat_register::{AgeRule, LeapBirthday, age_at, birthday_on_age};
//!
//! let birth = Day::civil(2000, 2, 29).unwrap();
//! let at = Day::civil(2019, 2, 28).unwrap();
//! assert_eq!(age_at(birth, at, AgeRule::CivilYears(LeapBirthday::March1)), Some(18));
//! assert_eq!(age_at(birth, at, AgeRule::CivilYears(LeapBirthday::February28)), Some(19));
//! let eighteen = birthday_on_age(birth, 18, AgeRule::CivilYears(LeapBirthday::March1));
//! assert_eq!(eighteen, Day::civil(2018, 3, 1).ok());
//! ```
//!
//! # Rules
//!
//! The rule is always named. There is no default, because two conventions for
//! a 29 February birthday are in use and a cohort's ages depend on which one
//! it uses.
//!
//! [`AgeRule::CivilYears`] counts the birthdays that have passed. With birth
//! date $(y_b, m_b, d_b)$ and reference date $(y, m, d)$, as year, month and
//! day,
//!
//! $$
//! \text{age} = \begin{cases} y - y_b - 1 & \text{if } (m, d) \lt (m_b, d_b), \cr y - y_b & \text{otherwise,} \end{cases}
//! $$
//!
//! with month and day compared in that order.
//!
//! This is exact except for a birth date of 29 February in a year that is not a
//! leap year, where there is no birthday to compare with. [`LeapBirthday`]
//! says where it falls.
//!
//! - [`LeapBirthday::March1`] compares month and day as they are, so the
//!   birthday of a 29 February birth falls on 1 March of a common year. This
//!   is the formula above applied unchanged.
//! - [`LeapBirthday::February28`] moves the birthday to 28 February of a
//!   common year, the date that adding whole years to 29 February gives in
//!   most date libraries.
//!
//! For a person born on 29 February 2000, the age on 28 February 2019 is 18
//! under `March1` and 19 under `February28`. On 1 March 2019 both give 19, and
//! in a leap year both change on 29 February.
//!
//! [`AgeRule::DaysOver365_25`] is $\lfloor n / 365.25 \rfloor$, with $n$ the
//! number of days from birth to the reference date. It agrees with the civil
//! rules for most dates and differs by one year on some days near a birthday,
//! because a civil year is 365 or 366 days.
//!
//! [`completed_months`] counts calendar months, for ages that a band in years is
//! too coarse for. A month is completed on the day of the month of the birth, or
//! on the last day of a month that has no such day, which is the convention of
//! [`add_months`](epistat_core::day::add_months). Twelve completed months are
//! one year under [`LeapBirthday::February28`].
//!
//! # Edge cases
//!
//! - A reference date before the birth date gives [`None`].
//! - On the birth date the age is 0 under both rules.

use epistat_core::day::{days_in_month, is_leap_year, to_civil as civil_from_days};
use epistat_core::{DateCol, Day};

use crate::Error;
use crate::dates;
use crate::error::length;

pub use crate::door::{Age, Ages};
pub use epistat_core::day::LeapBirthday;

/// The rule for counting whole years of age.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum AgeRule {
    /// Birthdays passed, with the given convention for a 29 February birth.
    CivilYears(LeapBirthday),
    /// Days elapsed since birth divided by 365.25, rounded down.
    DaysOver365_25,
}

/// Age in whole years on `at` for a person born on `birth`.
///
/// Returns [`None`] when `at` is before `birth`.
#[must_use]
pub fn age_at(birth: Day, at: Day, rule: AgeRule) -> Option<u32> {
    age_in_days(birth.unix_days(), at.unix_days(), rule)
}

/// The age in whole years of each row on its date `at` for a birth on
/// `birth`: [`age_at`] row by row. A row is [`None`] when either date is null
/// or `at` is before `birth`.
///
/// ```
/// use epistat_core::DateCol;
/// use epistat_register::age::ages_at;
/// use epistat_register::{AgeRule, LeapBirthday};
///
/// // A birth on 29 February 2000 in SAS days, and two dates in Unix days.
/// let birth = DateCol::sas(&[14_669_i64, 14_669])?;
/// let at = DateCol::unix(&[17_955_i64, 17_956])?;
/// let rule = AgeRule::CivilYears(LeapBirthday::March1);
/// assert_eq!(ages_at(&birth, &at, rule)?, [Some(18), Some(19)]);
/// # Ok::<(), epistat_register::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length.
pub fn ages_at(
    birth: &DateCol<'_>,
    at: &DateCol<'_>,
    rule: AgeRule,
) -> Result<Vec<Option<u32>>, Error> {
    let (birth, at) = (dates::nullable(birth), dates::nullable(at));
    length("at", birth.len(), at.len())?;
    Ok(birth
        .iter()
        .zip(at.iter())
        .map(|(b, a)| age_in_days(b?, a?, rule))
        .collect())
}

/// [`age_at`] on days since 1970-01-01.
pub(crate) fn age_in_days(birth_day: i64, at_day: i64, rule: AgeRule) -> Option<u32> {
    if at_day < birth_day {
        return None;
    }
    u32::try_from(years_in_days(birth_day, at_day, rule)).ok()
}

/// [`completed_years`] on days since 1970-01-01.
fn years_in_days(birth_day: i64, at_day: i64, rule: AgeRule) -> i64 {
    match rule {
        AgeRule::CivilYears(leap) => civil_years(birth_day, at_day, leap),
        // 4 * days / 1461 is floor(days / 365.25) in integers.
        AgeRule::DaysOver365_25 => (4 * (at_day - birth_day)).div_euclid(1461),
    }
}

/// The whole years from `birth` to `at`, negative when `at` is the earlier
/// day: [`age_at`] carried on to the days before the birth, where the years
/// are counted down.
///
/// The number is the largest $k$ whose birthday has come, so on every day of
/// the year before the birth it is -1. For days that are seen in relation to
/// a birth without being an age, such as a diagnosis dated before it.
///
/// ```
/// use epistat_core::Day;
/// use epistat_register::age::completed_years;
/// use epistat_register::{AgeRule, LeapBirthday};
///
/// let rule = AgeRule::CivilYears(LeapBirthday::February28);
/// let birth = Day::civil(2000, 5, 10)?;
/// assert_eq!(completed_years(birth, Day::civil(2010, 5, 9)?, rule), 9);
/// assert_eq!(completed_years(birth, Day::civil(2000, 5, 9)?, rule), -1);
/// assert_eq!(completed_years(birth, Day::civil(1999, 5, 10)?, rule), -1);
/// assert_eq!(completed_years(birth, Day::civil(1999, 5, 9)?, rule), -2);
/// # Ok::<(), epistat_register::InputError>(())
/// ```
#[must_use]
pub fn completed_years(birth: Day, at: Day, rule: AgeRule) -> i64 {
    years_in_days(birth.unix_days(), at.unix_days(), rule)
}

/// Completed calendar months of age on `at` for a person born on `birth`.
///
/// A birth on the 31st completes a month on the 30th of a month of 30 days and
/// on 28 or 29 February. Returns [`None`] when `at` is before `birth`.
///
/// ```
/// use epistat_core::Day;
/// use epistat_register::age::completed_months;
///
/// let birth = Day::civil(2019, 1, 31)?;
/// assert_eq!(completed_months(birth, Day::civil(2019, 2, 27)?), Some(0));
/// assert_eq!(completed_months(birth, Day::civil(2019, 2, 28)?), Some(1));
/// assert_eq!(completed_months(birth, Day::civil(2020, 1, 30)?), Some(11));
/// # Ok::<(), epistat_register::InputError>(())
/// ```
#[must_use]
pub fn completed_months(birth: Day, at: Day) -> Option<u32> {
    if at < birth {
        return None;
    }
    let (birth_year, birth_month, birth_dom) = birth.to_civil();
    let (year, month, dom) = at.to_civil();
    let anniversary = birth_dom.min(days_in_month(year, month));
    let months = 12 * (year - birth_year) + month - birth_month - i64::from(dom < anniversary);
    u32::try_from(months).ok()
}

/// The day on which a person born on `birth` reaches `age` whole years: the
/// first day on which [`age_at`] gives `age`.
///
/// Under [`AgeRule::CivilYears`] this is the birthday, with the convention of
/// the rule for a 29 February birth. Under [`AgeRule::DaysOver365_25`] it is
/// $\text{birth} + \lceil 1461 \cdot \text{age} / 4 \rceil$ days. Returns
/// [`None`] when the day is beyond `Day::MAX`.
#[must_use]
pub fn birthday_on_age(birth: Day, age: u32, rule: AgeRule) -> Option<Day> {
    birthday_days(birth.unix_days(), age, rule).and_then(Day::from_unix_days)
}

/// [`birthday_on_age`] on days since 1970-01-01, `None` when the day does not
/// fit in an `i64`.
pub(crate) fn birthday_days(birth_day: i64, age: u32, rule: AgeRule) -> Option<i64> {
    match rule {
        AgeRule::CivilYears(leap) => {
            // Years beyond this are not days an i64 can hold, and the civil
            // arithmetic below would overflow on its way to saying so.
            if age > 1_000_000_000 || birth_day.unsigned_abs() > 100_000_000_000 {
                return None;
            }
            Some(crate::person_time::add_years(
                birth_day,
                i64::from(age),
                leap,
            ))
        }
        AgeRule::DaysOver365_25 => {
            let days = (1461 * u64::from(age)).div_ceil(4);
            birth_day.checked_add(i64::try_from(days).ok()?)
        }
    }
}

fn civil_years(birth: i64, at: i64, leap: LeapBirthday) -> i64 {
    let (birth_year, birth_month, birth_dom) = civil_from_days(birth);
    let (year, month, dom) = civil_from_days(at);
    let anniversary = if leap == LeapBirthday::February28
        && birth_month == 2
        && birth_dom == 29
        && !is_leap_year(year)
    {
        (2, 28)
    } else {
        (birth_month, birth_dom)
    };
    let passed = (month, dom) >= anniversary;
    year - birth_year - i64::from(!passed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::person_time::days_from_civil;

    type Date = (i64, i64, i64);

    const MARCH1: AgeRule = AgeRule::CivilYears(LeapBirthday::March1);
    const FEB28: AgeRule = AgeRule::CivilYears(LeapBirthday::February28);

    fn age(rule: AgeRule, birth: Date, at: Date) -> Option<u32> {
        age_in_days(
            days_from_civil(birth.0, birth.1, birth.2),
            days_from_civil(at.0, at.1, at.2),
            rule,
        )
    }

    #[test]
    fn days_carry_the_rule_and_refuse_a_birthday_beyond_the_last_day() {
        let rule = AgeRule::CivilYears(LeapBirthday::March1);
        let birth = Day::civil(1990, 6, 15).unwrap();
        let at = Day::civil(2026, 6, 14).unwrap();
        assert_eq!(
            age_at(birth, at, rule),
            age_in_days(birth.unix_days(), at.unix_days(), rule)
        );
        assert_eq!(
            birthday_on_age(birth, 36, rule),
            Day::civil(2026, 6, 15).ok()
        );
        assert_eq!(birthday_on_age(Day::MAX, 1, rule), None);
        assert_eq!(birthday_on_age(Day::MAX, 1, AgeRule::DaysOver365_25), None);
    }

    #[test]
    fn a_month_is_completed_on_the_day_that_adding_months_gives() {
        for birth in days_from_civil(2019, 12, 1)..days_from_civil(2020, 6, 1) {
            let day = |days| Day::from_unix_days(days).unwrap();
            let completes = |months: u32| epistat_core::day::add_months(birth, i64::from(months));
            for at in birth..birth + 800 {
                let months = completed_months(day(birth), day(at)).unwrap();
                assert!(completes(months) <= at && at < completes(months + 1));
                let years = age_in_days(birth, at, FEB28).unwrap();
                assert_eq!(months / 12, years);
            }
            assert_eq!(completed_months(day(birth), day(birth - 1)), None);
        }
    }

    #[test]
    fn years_before_the_birth_are_counted_down() {
        let day = |days| Day::from_unix_days(days).unwrap();
        for birth in [(2000, 2, 29), (2001, 2, 28), (2001, 3, 1), (2000, 12, 31)] {
            let birth = days_from_civil(birth.0, birth.1, birth.2);
            for rule in [MARCH1, FEB28, AgeRule::DaysOver365_25] {
                let years = |at| completed_years(day(birth), day(at), rule);
                assert_eq!((years(birth - 1), years(birth)), (-1, 0));
                for at in birth - 3000..birth + 3000 {
                    // A year passes on one day at a time, and never comes back.
                    let step = years(at + 1) - years(at);
                    assert!(step == 0 || step == 1, "{rule:?} {at}");
                    if at >= birth {
                        assert_eq!(Some(years(at)), age_in_days(birth, at, rule).map(i64::from));
                    }
                }
            }
        }
    }

    #[test]
    fn birth_date_is_age_zero() {
        for rule in [MARCH1, FEB28, AgeRule::DaysOver365_25] {
            assert_eq!(age(rule, (2000, 5, 17), (2000, 5, 17)), Some(0));
            assert_eq!(age(rule, (2000, 2, 29), (2000, 2, 29)), Some(0));
        }
    }

    #[test]
    fn before_birth_is_none() {
        for rule in [MARCH1, FEB28, AgeRule::DaysOver365_25] {
            assert_eq!(age(rule, (2000, 5, 17), (2000, 5, 16)), None);
            assert_eq!(age(rule, (2000, 5, 17), (1990, 1, 1)), None);
        }
    }

    #[test]
    fn birthday_is_reached_on_the_day() {
        for rule in [MARCH1, FEB28] {
            assert_eq!(age(rule, (2000, 5, 17), (2010, 5, 16)), Some(9));
            assert_eq!(age(rule, (2000, 5, 17), (2010, 5, 17)), Some(10));
            assert_eq!(age(rule, (2000, 12, 31), (2001, 12, 30)), Some(0));
            assert_eq!(age(rule, (2000, 12, 31), (2001, 12, 31)), Some(1));
        }
    }

    #[test]
    fn march_1_matches_the_documented_examples_of_the_python_function() {
        // completed_years in a downstream Python package: 2019-02-28,
        // 2019-03-01 and 2020-02-29 for a birth on 2000-02-29 give 18, 19 and
        // 20.
        let birth = (2000, 2, 29);
        assert_eq!(age(MARCH1, birth, (2019, 2, 28)), Some(18));
        assert_eq!(age(MARCH1, birth, (2019, 3, 1)), Some(19));
        assert_eq!(age(MARCH1, birth, (2020, 2, 29)), Some(20));
    }

    #[test]
    fn february_28_completes_the_year_on_28_february_in_common_years() {
        assert_eq!(age(FEB28, (2000, 2, 29), (2001, 2, 27)), Some(0));
        assert_eq!(age(FEB28, (2000, 2, 29), (2001, 2, 28)), Some(1));
        assert_eq!(age(FEB28, (2000, 2, 29), (2001, 3, 1)), Some(1));
        assert_eq!(age(FEB28, (2000, 2, 29), (2004, 2, 28)), Some(3));
        assert_eq!(age(FEB28, (2000, 2, 29), (2004, 2, 29)), Some(4));
        assert_eq!(age(FEB28, (2000, 2, 29), (2019, 2, 28)), Some(19));
        // 1900 is not a leap year, 2000 is.
        assert_eq!(age(FEB28, (1896, 2, 29), (1900, 2, 28)), Some(4));
        assert_eq!(age(FEB28, (1996, 2, 29), (2100, 2, 28)), Some(104));
    }

    #[test]
    fn the_conventions_differ_only_on_28_february_of_a_common_year() {
        let birth = days_from_civil(2000, 2, 29);
        for at in birth..birth + 366 * 130 {
            let (_, month, dom) = civil_from_days(at);
            let (m, f) = (
                age_in_days(birth, at, MARCH1),
                age_in_days(birth, at, FEB28),
            );
            let year = civil_from_days(at).0;
            if (month, dom) == (2, 28) && !is_leap_year(year) {
                assert_eq!(f.unwrap(), m.unwrap() + 1);
            } else {
                assert_eq!(m, f);
            }
        }
    }

    #[test]
    fn days_rule_uses_365_25() {
        let rule = AgeRule::DaysOver365_25;
        // 365 days is not yet a year, 366 days is.
        assert_eq!(age(rule, (2001, 1, 1), (2001, 12, 31)), Some(0));
        assert_eq!(age(rule, (2001, 1, 1), (2002, 1, 1)), Some(0));
        assert_eq!(age(rule, (2001, 1, 1), (2002, 1, 2)), Some(1));
        // 4 * 365.25 = 1461 days.
        let birth = days_from_civil(2001, 1, 1);
        assert_eq!(age_in_days(birth, birth + 1460, rule), Some(3));
        assert_eq!(age_in_days(birth, birth + 1461, rule), Some(4));
    }

    #[test]
    fn days_rule_matches_floor_of_float_division() {
        for elapsed in 0..40_000_i64 {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "the quotient is small and not negative"
            )]
            let expected = (elapsed as f64 / 365.25).floor() as u32;
            assert_eq!(
                age_in_days(0, elapsed, AgeRule::DaysOver365_25),
                Some(expected)
            );
        }
    }

    /// Age by comparing year, month and day directly, with the birthday of a
    /// 29 February birth in a common year placed by `leap`.
    fn naive(birth: Date, at: Date, leap: LeapBirthday) -> i64 {
        let mut age = 0;
        loop {
            let year = birth.0 + age + 1;
            let birthday = if birth.1 == 2 && birth.2 == 29 && !is_leap_year(year) {
                match leap {
                    LeapBirthday::March1 => (year, 3, 1),
                    LeapBirthday::February28 => (year, 2, 28),
                    _ => unreachable!("the rules the tests cover"),
                }
            } else {
                (year, birth.1, birth.2)
            };
            if at >= birthday {
                age += 1;
            } else {
                return age;
            }
        }
    }

    fn check_against_naive(birth: i64, at: i64) {
        let b = civil_from_days(birth);
        let a = civil_from_days(at);
        for leap in [LeapBirthday::March1, LeapBirthday::February28] {
            let expected = if at < birth {
                None
            } else {
                Some(naive(b, a, leap))
            };
            let got = age_in_days(birth, at, AgeRule::CivilYears(leap));
            assert_eq!(got.map(i64::from), expected, "{leap:?} {b:?} -> {a:?}");
        }
    }

    #[test]
    fn civil_years_match_a_naive_comparison() {
        // Every birth date from 1999 to 2001, which includes a leap day,
        // against every reference date from 1998 to 2032, which includes eight.
        let start = days_from_civil(1998, 1, 1);
        let end = days_from_civil(2032, 12, 31);
        for birth in days_from_civil(1999, 1, 1)..=days_from_civil(2001, 12, 31) {
            for at in start..=end {
                check_against_naive(birth, at);
            }
        }
    }

    #[test]
    fn civil_years_match_a_naive_comparison_over_century_leap_rules() {
        let births = [
            (1896, 2, 29),
            (1900, 2, 28),
            (1900, 3, 1),
            (1999, 12, 31),
            (2000, 2, 29),
            (2096, 2, 29),
        ];
        for b in births {
            let birth = days_from_civil(b.0, b.1, b.2);
            for at in birth - 5..birth + 366 * 210 {
                check_against_naive(birth, at);
            }
        }
    }
}
