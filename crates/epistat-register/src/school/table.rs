//! The school registers read by column name: a pupil's school years, and a
//! pupil's marks at a class level.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::RangeInclusive;

use epistat_core::{InputError, Table};

use super::{grade_number, main_grade, school_month, school_year_end, school_year_start};
use crate::Error;
use crate::texts::Texts;

epistat_core::spec! {
    /// The pupils' school years, from the monthly rows of the absence
    /// register.
    ///
    /// The columns are read as the deliveries spell them, as text: a school
    /// year by [`school_year_start`], a month by [`school_month`], a grade by
    /// [`grade_number`] and a count of days with a decimal point or a decimal
    /// comma. A row without a pupil, a readable school year or a readable
    /// month is not read, and a count that is no number is missing.
    ///
    /// The same month can be delivered in two files, so a row that repeats an
    /// earlier one in every named column counts once. The school is named for
    /// that ([`school`](Self::school)): a pupil who changes school within a
    /// month has two rows, which can hold the same counts.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::school::PupilYears;
    ///
    /// let months = Table::builder()
    ///     .col("pupil", &["a", "a", "a", "a"])
    ///     .col("year", &["2015/16", "2015/16", "2015/16", "2015/16"])
    ///     .col("month", &["august", "august", "september", "2016-01"])
    ///     .col("grade", &["8. klasse", "8. klasse", "8", "9"])
    ///     .col("present", &["15", "15", "20", "18,5"])
    ///     .build()?;
    /// let years = PupilYears::new("pupil", "year", "month", "grade", "present").apply(&months)?;
    /// assert_eq!(years.pupil(), ["a"]);
    /// assert_eq!(years.school_year(), [2015]);
    /// assert_eq!(years.months(), [3]);
    /// assert_eq!(years.grade(), [Some(8)]);
    /// assert_eq!(years.days()[0], [Some(53.5)]);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct PupilYears {
        required {
            /// The column of the pupil.
            id / get_id: String as into, r _;
            /// The column of the school year.
            school_year / get_school_year: String as into, r _;
            /// The column of the month.
            month / get_month: String as into, r _;
            /// The column of the grade.
            grade / get_grade: String as into, r _;
            /// The column of the days in school, which weigh the grades of a
            /// pupil with rows in two of them ([`main_grade`]).
            present / get_present: String as into, r _;
        }
        maybe {
            /// The columns of further counts of days to sum, such as the days
            /// absent and the days of sickness.
            day_counts / get_day_counts: Vec<String> as list, r _;
            /// The column of the school.
            school / get_school: String as into, r _;
            /// The grades read. A row of another grade, or without one, is
            /// left out before anything is counted.
            grades / get_grades: RangeInclusive<i32>, r _;
        }
    }
}

/// A count of days written as text, with a decimal point or a decimal comma.
fn day_count(text: &str) -> Option<f64> {
    text.trim()
        .replacen(',', ".", 1)
        .parse()
        .ok()
        .filter(|days: &f64| days.is_finite())
}

/// The rows of one pupil's school year.
#[derive(Default)]
struct Year {
    /// The rows counted, to find a repeated one among.
    rows: Vec<usize>,
    months: BTreeSet<(i32, u32)>,
    grades: Vec<(Option<i32>, Option<f64>)>,
    days: Vec<Option<f64>>,
}

impl PupilYears {
    /// One row per pupil and school year with a readable month in `months`,
    /// in order of both, the pupils in the order of their text.
    ///
    /// A sum of days is over the rows that have the count, in their order,
    /// and missing when none has.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column or one that is not text or a
    /// factor.
    pub fn apply(&self, months: &Table<'_>) -> Result<PupilYearRows, Error> {
        let pupil = Texts::read("id", self.get_id(), months)?;
        let school_year = Texts::read("school year", self.get_school_year(), months)?;
        let month = Texts::read("month", self.get_month(), months)?;
        let grade = Texts::read("grade", self.get_grade(), months)?;
        let names: Vec<&String> = std::iter::once(self.get_present())
            .chain(self.get_day_counts().into_iter().flatten())
            .collect();
        let days = names
            .iter()
            .map(|name| Texts::read("days", name, months))
            .collect::<Result<Vec<_>, _>>()?;
        let school = self
            .get_school()
            .map(|name| Texts::read("school", name, months))
            .transpose()?;
        let repeats = |a: usize, b: usize| {
            [&school_year, &month, &grade]
                .into_iter()
                .chain(&days)
                .chain(&school)
                .all(|column| column.get(a) == column.get(b))
        };
        let mut years: BTreeMap<(&str, i32), Year> = BTreeMap::new();
        for row in 0..months.n_rows() {
            let in_grade = grade.get(row).and_then(grade_number);
            if let Some(grades) = self.get_grades()
                && !in_grade.is_some_and(|grade| grades.contains(&grade))
            {
                continue;
            }
            let (Some(pupil), Some(year_text), Some(month_text)) =
                (pupil.get(row), school_year.get(row), month.get(row))
            else {
                continue;
            };
            let (Some(start), Some(month)) = (
                school_year_start(year_text),
                school_month(month_text, year_text),
            ) else {
                continue;
            };
            let year = years.entry((pupil, start)).or_insert_with(|| Year {
                days: vec![None; days.len()],
                ..Year::default()
            });
            if year.rows.iter().any(|&earlier| repeats(earlier, row)) {
                continue;
            }
            year.rows.push(row);
            year.months.insert(month);
            for (at, (sum, column)) in year.days.iter_mut().zip(&days).enumerate() {
                let count = column.get(row).and_then(day_count);
                if at == 0 {
                    year.grades.push((in_grade, count));
                }
                if let Some(count) = count {
                    *sum = Some(sum.unwrap_or(0.0) + count);
                }
            }
        }
        let mut found = PupilYearRows {
            names: [self.get_id().clone(), self.get_grade().clone()],
            day_names: names.into_iter().cloned().collect(),
            days: vec![Vec::with_capacity(years.len()); days.len()],
            ..PupilYearRows::default()
        };
        for ((pupil, start), year) in years {
            found.pupil.push(pupil.to_owned());
            found.school_year.push(start);
            found.grade.push(main_grade(year.grades));
            found
                .months
                .push(u32::try_from(year.months.len()).unwrap_or(u32::MAX));
            for (column, sum) in found.days.iter_mut().zip(year.days) {
                column.push(sum);
            }
        }
        Ok(found)
    }
}

/// The school years [`PupilYears`] finds, one row per pupil and school year.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PupilYearRows {
    /// The names of the pupil and the grade.
    names: [String; 2],
    day_names: Vec<String>,
    pupil: Vec<String>,
    school_year: Vec<i32>,
    grade: Vec<Option<i32>>,
    months: Vec<u32>,
    days: Vec<Vec<Option<f64>>>,
}

impl PupilYearRows {
    /// The pupil of each row.
    #[must_use]
    pub fn pupil(&self) -> &[String] {
        &self.pupil
    }

    /// The calendar year each school year starts in.
    #[must_use]
    pub fn school_year(&self) -> &[i32] {
        &self.school_year
    }

    /// The grade with the most days in school, the higher of two with the
    /// same days, and `None` when no row of the year has a grade.
    #[must_use]
    pub fn grade(&self) -> &[Option<i32>] {
        &self.grade
    }

    /// The number of months with a row.
    #[must_use]
    pub fn months(&self) -> &[u32] {
        &self.months
    }

    /// The sums of days, one column for the days in school and one for each
    /// of the other counts, in the order they were named.
    #[must_use]
    pub fn days(&self) -> &[Vec<Option<f64>>] {
        &self.days
    }

    /// One row per pupil and school year: the pupil, the grade and the sums
    /// of days under their own names, `school_year_start` and `months`.
    ///
    /// # Errors
    ///
    /// [`InputError`] when two columns have one name.
    pub fn to_table(&self) -> Result<Table<'static>, InputError> {
        let [pupil, grade] = self.names.clone();
        let mut table = Table::builder()
            .col(pupil, self.pupil.clone())
            .col("school_year_start", self.school_year.clone())
            .col(grade, self.grade.clone())
            .col("months", self.months.clone());
        for (name, days) in self.day_names.iter().zip(&self.days) {
            table = table.col(name.clone(), days.clone());
        }
        table.build()
    }
}

epistat_core::spec! {
    /// Each pupil's marks at one class level, from the rows of a marks
    /// register with one row per pupil and mark.
    ///
    /// The class level is a number written as text: `" 9"`, `"09"` and
    /// `"9.0"` are 9. A text that is no number, such as `9. klasse`, is at no
    /// level, and [`ClassMarkRows::unread`] counts those rows.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::school::{ClassMarks, NINTH_GRADE};
    ///
    /// let marks = Table::builder()
    ///     .col("pupil", &["a", "a", "b", "b"])
    ///     .col("mark", [7.0, 10.0, 4.0, 2.0])
    ///     .col("level", &["9", "09", "9.0", "10"])
    ///     .col("year", &["2011/2012", "2011/2012", "2010/2011", "2011/2012"])
    ///     .build()?;
    /// let ninth = ClassMarks::new("pupil", "mark", "level", "year", NINTH_GRADE).apply(&marks)?;
    /// assert_eq!(ninth.pupil(), ["a", "b"]);
    /// assert_eq!(ninth.mean(), [8.5, 4.0]);
    /// assert_eq!(ninth.first_year(), [Some(2012), Some(2011)]);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq, Hash)]
    pub struct ClassMarks {
        required {
            /// The column of the pupil, text or a factor.
            id / get_id: String as into, r _;
            /// The column of the mark, a number.
            mark / get_mark: String as into, r _;
            /// The column of the class level, text or a factor.
            class_level / get_class_level: String as into, r _;
            /// The column of the school year, text or a factor.
            school_year / get_school_year: String as into, r _;
            /// The class level whose marks count.
            at_level / get_at_level: i32, r _;
        }
    }
}

impl ClassMarks {
    /// One row per pupil with a mark at the class level, the pupils in the
    /// order of their text. Rows without a pupil or a mark do not count.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column or one of a kind its role does
    /// not read, and for a mark that is not finite.
    pub fn apply(&self, marks: &Table<'_>) -> Result<ClassMarkRows, Error> {
        #[derive(Default)]
        struct Marks {
            sum: f64,
            count: u32,
            first_year: Option<i32>,
        }
        let pupil = Texts::read("id", self.get_id(), marks)?;
        let mark = epistat_core::Role::new("mark", self.get_mark())
            .keep_nulls()
            .numeric(marks)?;
        let class_level = Texts::read("class level", self.get_class_level(), marks)?;
        let school_year = Texts::read("school year", self.get_school_year(), marks)?;
        let level = f64::from(*self.get_at_level());
        let mut pupils: BTreeMap<&str, Marks> = BTreeMap::new();
        let mut unread = 0;
        for row in 0..marks.n_rows() {
            let text = class_level.get(row).map(str::trim);
            let read = text.and_then(|text| text.parse::<f64>().ok());
            if read.is_none() && text.is_some_and(|text| !text.is_empty()) {
                unread += 1;
            }
            let (true, Some(mark), Some(pupil)) =
                (read == Some(level), mark.get(row), pupil.get(row))
            else {
                continue;
            };
            let year = school_year.get(row).and_then(school_year_end);
            let held = pupils.entry(pupil).or_default();
            held.sum += mark;
            held.count += 1;
            held.first_year = held.first_year.into_iter().chain(year).min();
        }
        let mut found = ClassMarkRows {
            id: self.get_id().clone(),
            unread,
            ..ClassMarkRows::default()
        };
        for (pupil, marks) in pupils {
            found.pupil.push(pupil.to_owned());
            found.count.push(marks.count);
            found.mean.push(marks.sum / f64::from(marks.count));
            found.first_year.push(marks.first_year);
        }
        Ok(found)
    }
}

/// The marks [`ClassMarks`] finds, one row per pupil.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClassMarkRows {
    /// The name of the pupil.
    id: String,
    pupil: Vec<String>,
    count: Vec<u32>,
    mean: Vec<f64>,
    first_year: Vec<Option<i32>>,
    unread: usize,
}

impl ClassMarkRows {
    /// The pupil of each row.
    #[must_use]
    pub fn pupil(&self) -> &[String] {
        &self.pupil
    }

    /// How many marks each pupil has at the level.
    #[must_use]
    pub fn count(&self) -> &[u32] {
        &self.count
    }

    /// The mean of each pupil's marks.
    #[must_use]
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The calendar year the first school year with a mark ends in, and
    /// `None` when no school year of the pupil's can be read
    /// ([`school_year_end`]).
    #[must_use]
    pub fn first_year(&self) -> &[Option<i32>] {
        &self.first_year
    }

    /// How many rows of the register have a class level that is text and no
    /// number.
    #[must_use]
    pub const fn unread(&self) -> usize {
        self.unread
    }

    /// One row per pupil: the pupil under its own name, `marks`, `mean_mark`
    /// and `first_year`.
    ///
    /// # Errors
    ///
    /// [`InputError`] when the pupil's column has one of the other names.
    pub fn to_table(&self) -> Result<Table<'static>, InputError> {
        Table::builder()
            .col(self.id.clone(), self.pupil.clone())
            .col("marks", self.count.clone())
            .col("mean_mark", self.mean.clone())
            .col("first_year", self.first_year.clone())
            .build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table of text columns, empty text for a null.
    fn table(names: &[&str], rows: &[&[&str]]) -> Table<'static> {
        let mut table = Table::builder();
        for (at, name) in names.iter().enumerate() {
            let cells: Vec<Option<String>> = rows
                .iter()
                .map(|row| Some(row[at].to_owned()).filter(|cell| !cell.is_empty()))
                .collect();
            table = table.col(*name, cells);
        }
        table.build().unwrap()
    }

    #[test]
    fn spellings_repeats_and_grades() {
        let months = table(
            &[
                "id", "year", "month", "grade", "in", "out", "sick", "school",
            ],
            &[
                &["1", "2015/16", "august", "8. klasse", "20", "1,5", "", "s"],
                &["1", "2015/16", "august", "8. klasse", "20", "1,5", "", "s"],
                &["1", "2015", "201601", "9", "10", "2", "1", "s"],
                &["1", "2015/2016", "sep", "9", "10", "0", "", "s"],
                &["1", "2015", "13", "9", "20", "0", "", "s"],
                &["1", "2015", "maj", "6", "20", "0", "", "s"],
                &["1", "ukendt", "maj", "9", "20", "0", "", "s"],
                &["", "2015", "maj", "9", "20", "0", "", "s"],
            ],
        );
        let spec = PupilYears::new("id", "year", "month", "grade", "in")
            .day_counts(["out", "sick"])
            .grades(7..=9);
        let years = spec.clone().school("school").apply(&months).unwrap();
        assert_eq!(years.pupil(), ["1"]);
        assert_eq!(years.school_year(), [2015]);
        assert_eq!(years.months(), [3]);
        // Twenty days in grade 8 and twenty in grade 9: the higher grade.
        assert_eq!(years.grade(), [Some(9)]);
        assert_eq!(
            years.days(),
            [[Some(40.0)], [Some(3.5)], [Some(1.0)]].map(Vec::from)
        );
        assert_eq!(
            years.to_table().unwrap().names().collect::<Vec<_>>(),
            [
                "id",
                "school_year_start",
                "grade",
                "months",
                "in",
                "out",
                "sick"
            ]
        );
        assert!(spec.school("none").apply(&months).is_err());
    }

    #[test]
    fn one_month_at_two_schools_counts_twice() {
        let months = table(
            &["id", "year", "month", "grade", "in", "school"],
            &[
                &["1", "2015", "maj", "9", "10", "s"],
                &["1", "2015", "maj", "9", "10", "t"],
            ],
        );
        let spec = PupilYears::new("id", "year", "month", "grade", "in");
        let days = |spec: &PupilYears| spec.apply(&months).unwrap().days()[0][0];
        assert_eq!(days(&spec), Some(10.0));
        assert_eq!(days(&spec.school("school")), Some(20.0));
    }

    #[test]
    fn marks_are_read_at_one_class_level() {
        let rows: [(&str, Option<f64>, &str, &str); 14] = [
            ("1", Some(7.0), "9", "2011/2012"),
            ("1", Some(10.0), " 9", "2010/2011"),
            ("1", Some(4.0), "09", "2011/12"),
            ("1", Some(12.0), "9.0 ", ""),
            ("1", Some(2.0), "-9", "2001/2002"),
            ("1", Some(2.0), "9. klasse", "2001/2002"),
            ("1", Some(2.0), "9,5", "2001/2002"),
            ("1", Some(2.0), "8", "2009/2010"),
            ("1", None, "9", "2008/2009"),
            ("", Some(7.0), "9", "2011/2012"),
            ("2", Some(2.0), "10", "2011/2012"),
            ("2", Some(2.0), "ukendt", "2011/2012"),
            ("2", Some(2.0), " ", "2011/2012"),
            ("3", Some(4.0), "9", "ukendt"),
        ];
        let text = |cell: &str| Some(cell.to_owned()).filter(|cell| !cell.is_empty());
        let marks = Table::builder()
            .col("id", rows.map(|row| text(row.0)).to_vec())
            .col("mark", rows.map(|row| row.1).to_vec())
            .col("level", rows.map(|row| text(row.2)).to_vec())
            .col("year", rows.map(|row| text(row.3)).to_vec())
            .build()
            .unwrap();
        let at = |level| {
            ClassMarks::new("id", "mark", "level", "year", level)
                .apply(&marks)
                .unwrap()
        };
        let ninth = at(9);
        assert_eq!(ninth.unread(), 3);
        assert_eq!(ninth.pupil(), ["1", "3"]);
        assert_eq!(ninth.count(), [4, 1]);
        assert_eq!(ninth.mean(), [8.25, 4.0]);
        assert_eq!(ninth.first_year(), [Some(2011), None]);
        assert_eq!(at(10).pupil(), ["2"]);
        assert_eq!(
            ninth.to_table().unwrap().names().collect::<Vec<_>>(),
            ["id", "marks", "mean_mark", "first_year"]
        );
    }
}
