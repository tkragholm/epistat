//! The Danish school registers: school years, months and grades as the
//! deliveries write them, a pupil's absence and a pupil's marks.
//!
//! The absence register holds one row per pupil, school and month of a school year,
//! with the days in school and the days absent. A Danish school year starts in
//! August, so a month from August on belongs to the calendar year the school
//! year starts in and the other months to the year after.
//!
//! The deliveries spell these fields in several ways, and the functions here
//! read all of them.
//!
//! - A school year is `2015`, `2015/16` or `2015/2016`, all the school year
//!   that starts in August 2015: [`school_year_start`] reads the first four
//!   digits in a row.
//! - A month is `201008` or `2010-08`, which carries its own year; a number
//!   from 1 to 12, possibly as the text of a float such as `8.0`; or a Danish
//!   month name or its first three letters, in any case. [`school_month`]
//!   gives the calendar year and month a row belongs to.
//! - A grade is text such as `8. klasse` or `0`: [`grade_number`] reads the
//!   first number in it.
//!
//! A pupil with rows in two grades in one school year is counted in the grade
//! with the most days in school, and in the higher grade when the days are
//! equal: [`main_grade`].
//!
//! Digits are ASCII digits throughout. A pipeline that reads the same fields
//! with regular expressions whose digit class is Unicode can differ from these
//! functions on text with digits from other scripts, which the deliveries do
//! not contain.
//!
//! [`PupilYears`] puts these together into one row per pupil and school year,
//! and [`ClassMarks`] reads the marks of the leaving examination and other
//! marks at one class level.
//!
//! The rules are kept as data ([`MONTHS`], [`FIRST_MONTH`]) and as one function
//! each, so that a pipeline can build its own expressions from the data and
//! test them against the functions.

use std::collections::BTreeMap;

mod table;

pub use table::{ClassMarkRows, ClassMarks, PupilYearRows, PupilYears};

/// The Danish month names in lower case, January first.
pub const MONTHS: [&str; 12] = [
    "januar",
    "februar",
    "marts",
    "april",
    "maj",
    "juni",
    "juli",
    "august",
    "september",
    "oktober",
    "november",
    "december",
];

/// The month a school year starts in, August.
pub const FIRST_MONTH: u32 = 8;

/// The class level of the leaving examination of the Danish primary and lower
/// secondary school.
pub const NINTH_GRADE: i32 = 9;

/// The calendar year a school year starts in: the first four ASCII digits in a
/// row in `text`, or `None` when there are none.
///
/// ```
/// use epistat_register::school::school_year_start;
///
/// assert_eq!(school_year_start("2015/16"), Some(2015));
/// assert_eq!(school_year_start("2015/2016"), Some(2015));
/// assert_eq!(school_year_start("15/16"), None);
/// ```
#[must_use]
pub fn school_year_start(text: &str) -> Option<i32> {
    text.as_bytes()
        .windows(4)
        .find(|w| w.iter().all(u8::is_ascii_digit))
        .map(|w| w.iter().fold(0, |year, &d| year * 10 + i32::from(d - b'0')))
}

/// The calendar year and month a row of the register belongs to, from its
/// month and its school year as delivered, or `None` when either cannot be
/// read.
///
/// The month is read after surrounding whitespace is removed, letters are put
/// in lower case and the `.0` of a number stored as a float is dropped, in
/// the first of these ways that applies:
///
/// 1. Four digits and two, with or without a hyphen between (`201008`,
///    `2010-08`): the last two are the month and the first four its year.
/// 2. An integer, with an optional sign: the month.
/// 3. Otherwise the first three characters, compared with the first three
///    letters of [`MONTHS`].
///
/// A month that is not between 1 and 12 cannot be read. A month without its
/// own year takes the year [`school_year_start`] reads from `school_year`,
/// plus one when the month is before [`FIRST_MONTH`]. A month with its own
/// year needs no school year.
///
/// ```
/// use epistat_register::school::school_month;
///
/// assert_eq!(school_month("Oktober", "2015/16"), Some((2015, 10)));
/// assert_eq!(school_month("feb", "2015/16"), Some((2016, 2)));
/// assert_eq!(school_month("8.0", "2015"), Some((2015, 8)));
/// assert_eq!(school_month("201103", "2015"), Some((2011, 3)));
/// assert_eq!(school_month("13", "2015"), None);
/// ```
#[must_use]
pub fn school_month(month: &str, school_year: &str) -> Option<(i32, u32)> {
    let lower = month.trim().to_lowercase();
    let text = drop_float_zeros(&lower);
    let (own_year, number) = if let Some((year, number)) = year_and_month(text) {
        (Some(year), number)
    } else if let Ok(number) = text.parse::<i32>() {
        (None, number)
    } else {
        let prefix: String = text.chars().take(3).collect();
        let number = MONTHS.iter().position(|name| name[..3] == prefix)?;
        (None, i32::try_from(number).ok()? + 1)
    };
    let number = u32::try_from(number)
        .ok()
        .filter(|n| (1..=12).contains(n))?;
    let year = if let Some(year) = own_year {
        year
    } else {
        let start = school_year_start(school_year)?;
        if number >= FIRST_MONTH {
            start
        } else {
            start + 1
        }
    };
    Some((year, number))
}

/// The digits of `text` when it is digits, a point and one or more zeros.
fn drop_float_zeros(text: &str) -> &str {
    match text.split_once('.') {
        Some((digits, zeros))
            if !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && !zeros.is_empty()
                && zeros.bytes().all(|b| b == b'0') =>
        {
            digits
        }
        _ => text,
    }
}

/// The year and month of `YYYYMM` or `YYYY-MM`.
fn year_and_month(text: &str) -> Option<(i32, i32)> {
    let b = text.as_bytes();
    let (year, month) = match b.len() {
        6 => (&b[..4], &b[4..]),
        7 if b[4] == b'-' => (&b[..4], &b[5..]),
        _ => return None,
    };
    let number = |digits: &[u8]| {
        digits
            .iter()
            .all(u8::is_ascii_digit)
            .then(|| digits.iter().fold(0, |n, &d| n * 10 + i32::from(d - b'0')))
    };
    Some((number(year)?, number(month)?))
}

/// The first run of ASCII digits in `text` as a number, or `None` when there is
/// none or it does not fit in an `i32`.
///
/// ```
/// use epistat_register::school::grade_number;
///
/// assert_eq!(grade_number("8. klasse"), Some(8));
/// assert_eq!(grade_number("Bornehaveklasse"), None);
/// ```
#[must_use]
pub fn grade_number(text: &str) -> Option<i32> {
    let start = text.find(|c: char| c.is_ascii_digit())?;
    let digits = &text[start..];
    let end = digits
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(digits.len());
    digits[..end].parse().ok()
}

/// The grade a pupil is counted in for a school year, from the grade and the
/// days in school of each of the pupil's rows that year: the grade with the
/// most days in school summed over its rows, the higher grade on a tie. Rows
/// without a grade are left out and a row without days counts zero days.
/// `None` when no row has a grade.
///
/// Days are compared by [`f64::total_cmp`], so a NaN sum ranks above every
/// number.
#[must_use]
pub fn main_grade(rows: impl IntoIterator<Item = (Option<i32>, Option<f64>)>) -> Option<i32> {
    let mut days: BTreeMap<i32, f64> = BTreeMap::new();
    for (grade, active) in rows {
        if let Some(grade) = grade {
            *days.entry(grade).or_insert(0.0) += active.unwrap_or(0.0);
        }
    }
    days.into_iter()
        .max_by(|(ga, da), (gb, db)| da.total_cmp(db).then(ga.cmp(gb)))
        .map(|(grade, _)| grade)
}

/// The calendar year a school year such as `2011/2012` ends in: the last four
/// ASCII digits in a row in `text`, when no digit comes after them. `None`
/// for a short second year, which `2011/12` has.
///
/// ```
/// use epistat_register::school::school_year_end;
///
/// assert_eq!(school_year_end("2011/2012"), Some(2012));
/// assert_eq!(school_year_end("2012"), Some(2012));
/// assert_eq!(school_year_end("2011/12"), None);
/// ```
#[must_use]
pub fn school_year_end(text: &str) -> Option<i32> {
    let digits = text.trim_end_matches(|c: char| !c.is_ascii_digit());
    let year = digits.get(digits.len().checked_sub(4)?..)?;
    year.bytes()
        .all(|byte| byte.is_ascii_digit())
        .then(|| year.parse().ok())?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn school_years_in_every_spelling() {
        assert_eq!(school_year_start("2015"), Some(2015));
        assert_eq!(school_year_start(" 2015/16"), Some(2015));
        assert_eq!(school_year_start("SY2015"), Some(2015));
        assert_eq!(school_year_start("12345"), Some(1234));
        assert_eq!(school_year_start("201"), None);
        assert_eq!(school_year_start(""), None);
    }

    #[test]
    fn months_in_every_spelling() {
        let at = |m| school_month(m, "2015/16");
        assert_eq!(at("august"), Some((2015, 8)));
        assert_eq!(at("JULI"), Some((2016, 7)));
        assert_eq!(at("Mar"), Some((2016, 3)));
        assert_eq!(at("maj"), Some((2016, 5)));
        assert_eq!(at(" 09 "), Some((2015, 9)));
        assert_eq!(at("+1"), Some((2016, 1)));
        assert_eq!(at("12.00"), Some((2015, 12)));
        assert_eq!(at("2010-08"), Some((2010, 8)));
        assert_eq!(at("201008.0"), Some((2010, 8)));
        // Two digits after the year that are not a month.
        assert_eq!(at("201013"), None);
        assert_eq!(at("201000"), None);
        assert_eq!(at("0"), None);
        assert_eq!(at("-3"), None);
        assert_eq!(at("8.5"), None);
        assert_eq!(at("ma"), None);
        assert_eq!(at(""), None);
        // A month with its own year needs no school year.
        assert_eq!(school_month("201008", "unknown"), Some((2010, 8)));
        assert_eq!(school_month("august", "unknown"), None);
    }

    #[test]
    fn grades_read_the_first_number() {
        assert_eq!(grade_number("0. klasse"), Some(0));
        assert_eq!(grade_number("klasse 10"), Some(10));
        assert_eq!(grade_number("99999999999"), None);
        assert_eq!(grade_number(""), None);
    }

    #[test]
    fn the_main_grade_has_the_most_days_and_the_higher_on_a_tie() {
        let rows = [
            (Some(7), Some(10.0)),
            (Some(8), Some(6.0)),
            (Some(8), Some(5.0)),
        ];
        assert_eq!(main_grade(rows), Some(8));
        assert_eq!(
            main_grade([(Some(7), Some(5.0)), (Some(8), Some(5.0))]),
            Some(8)
        );
        assert_eq!(main_grade([(Some(7), None), (None, Some(9.0))]), Some(7));
        assert_eq!(main_grade([(None, Some(9.0))]), None);
    }
}
