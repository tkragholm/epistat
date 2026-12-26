//! Joining the tables of LPR2 by the record number.
//!
//! LPR2 holds a contact as a row of the contacts table with a record number
//! (`RECNUM`), and its diagnoses, operations and outpatient visits as rows of
//! other tables with the same number. The number is made anew for each year's
//! files: it is unique within a year, and the contact with the same number in
//! the files of another year is another contact, often another person's.
//! A join by the number alone would give a person the diagnoses of strangers.
//!
//! # Rule
//!
//! Every row carries the year of the file it was delivered in. A number that
//! the contacts of one year only hold joins every row that has it. A number
//! that the contacts of several years hold joins only rows of the same year,
//! and then a row without a year joins nothing. Asking for the same year only
//! where it is needed keeps the rows of a contact whose tables were filed in
//! different years, as a course that runs over a new year can be.
//!
//! Whether a number is held in several years is a question about all contacts
//! of the register ([`FileYears`]). Asked of the contacts of a
//! cohort, it would overlook the stranger's.
//!
//! [`RecordNumbers`] is the join, and [`contact_codes`] gives each contact a
//! code that is its own over the years, so that contacts can be counted.
//!
//! LPR3 has a contact id that is unique over the years, for which the join
//! is by the id alone.
//!
//! ```
//! use epistat_register::lpr::record_numbers::*;
//!
//! // Number 0 is held by a contact in the files of 2001 and one in 2005.
//! let mut years = FileYears::new(2);
//! for (number, year) in [(0, 2001), (0, 2005), (1, 2005)] {
//!     years.add(number, Some(year));
//! }
//! let several = years.several();
//! assert_eq!(several, [true, false]);
//!
//! let diagnoses = RecordNumbers::new(&[1, 0, 0], &[Some(2004), Some(2005), Some(2001)], several);
//! assert_eq!(diagnoses.joined(0, Some(2001)).collect::<Vec<_>>(), [2]);
//! assert_eq!(diagnoses.joined(1, Some(2005)).collect::<Vec<_>>(), [0]);
//! ```

use std::collections::HashMap;

/// Whether the contacts of more than one year hold each record number, told
/// contact by contact, so that a register can be read in parts. It must be
/// told of every contact with one of the numbers, whoever's it is.
#[derive(Clone, Debug)]
pub struct FileYears {
    seen: Vec<bool>,
    /// The year of the first contact of each number seen.
    first: Vec<Option<i32>>,
    several: Vec<bool>,
}

impl FileYears {
    /// No contact of `numbers` record numbers, which are codes below that
    /// count.
    #[must_use]
    pub fn new(numbers: usize) -> Self {
        Self {
            seen: vec![false; numbers],
            first: vec![None; numbers],
            several: vec![false; numbers],
        }
    }

    /// Tells of a contact with this number in the files of `year`. A missing
    /// year counts as a year of its own.
    ///
    /// # Panics
    ///
    /// When `number` is not one of the numbers.
    pub fn add(&mut self, number: u32, year: Option<i32>) {
        let number = number as usize;
        if std::mem::replace(&mut self.seen[number], true) {
            self.several[number] |= self.first[number] != year;
        } else {
            self.first[number] = year;
        }
    }

    /// For each number, whether contacts of more than one year hold it.
    #[must_use]
    pub fn several(self) -> Vec<bool> {
        self.several
    }
}

/// The file year of a row without one.
const NO_YEAR: i32 = i32::MIN;

/// The rows of a table by their record number, to join with the rows of
/// another.
#[derive(Clone, Debug)]
pub struct RecordNumbers {
    /// The rows of number `n` are `rows[start[n]..start[n + 1]]`, in order.
    start: Vec<usize>,
    rows: Vec<u32>,
    /// The file year of each of `rows`, [`NO_YEAR`] without one.
    year: Vec<i32>,
    several: Vec<bool>,
}

impl RecordNumbers {
    /// The rows with the record numbers `number` and file years `year`.
    /// `several_years` says of each number whether the contacts of more than
    /// one year hold it.
    ///
    /// # Panics
    ///
    /// When the columns differ in length, a number has no entry in
    /// `several_years`, or there are more rows than a `u32` numbers.
    #[must_use]
    pub fn new(number: &[u32], year: &[Option<i32>], several_years: Vec<bool>) -> Self {
        assert_eq!(number.len(), year.len(), "one year for each row");
        let mut start = vec![0; several_years.len() + 1];
        for &number in number {
            start[number as usize + 1] += 1;
        }
        for number in 0..several_years.len() {
            start[number + 1] += start[number];
        }
        let mut next = start.clone();
        let mut rows = vec![0; number.len()];
        let mut years = vec![NO_YEAR; number.len()];
        for (row, (&number, &year)) in number.iter().zip(year).enumerate() {
            let at = &mut next[number as usize];
            rows[*at] = u32::try_from(row).expect("the rows of a table fit a u32");
            years[*at] = year.unwrap_or(NO_YEAR);
            *at += 1;
        }
        Self {
            start,
            rows,
            year: years,
            several: several_years,
        }
    }

    /// The rows that a row of another table with this record number, filed in
    /// `year`, belongs with, in order.
    ///
    /// # Panics
    ///
    /// When `number` is not one of the numbers.
    pub fn joined(&self, number: u32, year: Option<i32>) -> impl Iterator<Item = usize> + '_ {
        let number = number as usize;
        let range = self.start[number]..self.start[number + 1];
        let any_year = !self.several[number];
        range
            .filter(move |&at| any_year || year == Some(self.year[at]))
            .map(|at| self.rows[at] as usize)
    }
}

/// A code for each contact, the same for two rows only when they are one
/// contact delivered twice: when they have one record number and, for a number
/// held in several years, one file year. The codes are counted from 0 in the
/// order of the first row of each contact. A contact without a number is of
/// its own.
///
/// # Panics
///
/// When the columns differ in length or a number has no entry in
/// `several_years`.
#[must_use]
pub fn contact_codes(
    number: &[Option<u32>],
    year: &[Option<i32>],
    several_years: &[bool],
) -> Vec<u32> {
    assert_eq!(number.len(), year.len(), "one year for each contact");
    let mut codes: HashMap<(u32, Option<i32>), u32> = HashMap::new();
    let mut next = 0;
    let mut new = || {
        next += 1;
        next - 1
    };
    number
        .iter()
        .zip(year)
        .map(|(&number, &year)| {
            let Some(number) = number else { return new() };
            let year = year.filter(|_| several_years[number as usize]);
            *codes.entry((number, year)).or_insert_with(&mut new)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_of_several_years_joins_within_the_year() {
        let mut years = FileYears::new(4);
        let contacts = [
            (0, 2001),
            (0, 2005),
            (1, 2001),
            (1, 2001),
            (2, 0),
            (2, 2001),
        ];
        for (number, year) in contacts {
            years.add(number, Some(year).filter(|&year| year > 0));
        }
        let several = years.several();
        assert_eq!(several, [true, false, true, false]);
        let number = [0, 1, 0, 0, 2, 1];
        let year = [Some(2005), None, Some(2001), None, None, Some(2009)];
        let rows = RecordNumbers::new(&number, &year, several);
        let joined = |number, year| rows.joined(number, year).collect::<Vec<_>>();
        assert_eq!(joined(0, Some(2001)), [2]);
        assert_eq!(joined(0, Some(2005)), [0]);
        assert_eq!(joined(0, Some(2003)), [0_usize; 0]);
        // Without a year on either side there is nothing to join by.
        assert_eq!(joined(0, None), [0_usize; 0]);
        assert_eq!(joined(2, None), [0_usize; 0]);
        assert_eq!(joined(1, None), [1, 5]);
        assert_eq!(joined(3, Some(2001)), [0_usize; 0]);
    }

    #[test]
    fn a_contact_delivered_twice_has_one_code() {
        let number = [Some(1), Some(0), Some(0), None, Some(0), Some(1), None];
        let year = [
            Some(2001),
            Some(2001),
            Some(2005),
            Some(2001),
            Some(2001),
            Some(2002),
            Some(2001),
        ];
        assert_eq!(
            contact_codes(&number, &year, &[true, false]),
            [0, 1, 2, 3, 1, 0, 4]
        );
    }
}
