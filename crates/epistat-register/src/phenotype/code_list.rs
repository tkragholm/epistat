//! Case definitions declared as ordered lists of code prefixes, and the
//! summary of each person's qualifying diagnoses.
//!
//! A [`CodeList`] is an ordered list of categories, each with a name, the code
//! prefixes that place a diagnosis in it and an optional chapter label, the
//! form in which a study writes a case definition of its own. The lists are
//! the caller's: this module holds the rule that reads them.
//!
//! ```
//! use epistat_register::phenotype::code_list::{Category, CodeList};
//!
//! let diabetes = CodeList::new(vec![
//!     Category::new("type_1", ["E10"], Some("IV Endocrine")),
//!     Category::new("other", ["E1"], Some("IV Endocrine")),
//! ])?;
//! assert_eq!(diabetes.category_of("E109"), Some(0));
//! assert_eq!(diabetes.category_of("E119"), Some(1));
//! assert_eq!(diabetes.category_of("J45"), None);
//! # Ok::<(), epistat_register::Error>(())
//! ```
//!
//! # Classification
//!
//! Let categories $0, \dots, K - 1$ be declared in order, category $k$ with
//! prefix set $P_k$. A code $c$ has the category
//!
//! $$
//! k(c) = \min \lbrace k : c \text{ starts with some } p \in P_k \rbrace
//! $$
//!
//! and none when no prefix matches. Declaration order is a priority: of two
//! categories whose prefixes overlap, the one declared first takes every code
//! both match, so a specific prefix (`E10`) is declared before a general one
//! (`E1`) for it to win.
//!
//! Codes are matched as [`strip_register_prefix`] leaves them: upper case,
//! without dots, whitespace or the register `D`. A code starts with a prefix
//! when its first characters are the prefix, character for character, so a
//! character after the prefix that is neither a letter nor a digit, as in
//! `E10+`, does not stop the match, and one within it does. A prefix is
//! refused unless it is a normalised code, one that [`strip_register_prefix`]
//! leaves unchanged, of at most eight ASCII letters and digits; a prefix that
//! keeps the register `D` before a letter (`DE10`) would match no normalised
//! code. `D57` is a normalised code, since a digit follows the `D`.
//!
//! The classification runs on a [`CodeMap`] of one set per category, and
//! [`CodeMap::first_match`] gives the first declared set that holds the code's
//! leading run of letters and digits. Since every prefix is such a run, a code
//! starts with a prefix exactly when its leading run does.
//!
//! # Summary
//!
//! [`first_events`] reduces the qualifying events of each person to one row.
//! An event has a person, a date that may be missing, and the rank of its
//! category, the category's position in the declared order. A person's events
//! are ordered by date, an undated event before every dated one, then by rank,
//! then by row, and the first is the person's first event. It gives:
//!
//! - the first date, the date of the first event, which is the earliest date
//!   when every event is dated and missing when one is not;
//! - the case flag, set when the first date is known;
//! - the first event's row, from which the caller reads its code or chapter;
//! - the categories of all the person's events, whatever their dates.
//!
//! A person with an undated qualifying event is therefore not a case, and the
//! categories still show the event. The rank decides the first event only
//! between events on the same first date, and the row only between events of
//! the same date and rank.
//!
//! [`strip_register_prefix`]: crate::icd10::strip_register_prefix
//! [`CodeMap`]: crate::codes::CodeMap
//! [`CodeMap::first_match`]: crate::codes::CodeMap::first_match

use epistat_core::{DateCol, Day, InputError};

use crate::Error;
use crate::codes::{CodeMap, CodeSet};
use crate::error::{CodeItemProblem, length, row_count};
use crate::icd10::strip_register_prefix;

/// One category of a [`CodeList`]: its name, its prefixes and its chapter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Category {
    /// The name, unique within the list.
    pub name: String,
    /// The prefixes, each a normalised code of at most eight letters and
    /// digits.
    pub prefixes: Vec<String>,
    /// A free-text chapter label for the category's codes, or [`None`].
    pub chapter: Option<String>,
}

impl Category {
    /// A category from its name, prefixes and chapter label.
    pub fn new<'a>(
        name: &str,
        prefixes: impl IntoIterator<Item = &'a str>,
        chapter: Option<&str>,
    ) -> Self {
        Self {
            name: name.to_owned(),
            prefixes: prefixes.into_iter().map(str::to_owned).collect(),
            chapter: chapter.map(str::to_owned),
        }
    }
}

/// An ordered list of categories of code prefixes. See the [module](self)
/// for the rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeList {
    categories: Vec<Category>,
    map: CodeMap,
}

impl CodeList {
    /// The list of `categories`, highest priority first.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no categories, more than 64, a category with an
    /// empty name or no prefixes; [`Error::DuplicateName`] for a name used
    /// twice; [`Error::CodeItem`] for a prefix that is empty, longer than eight
    /// characters, holds a character other than a letter or a digit, or is
    /// not a normalised code.
    pub fn new(categories: Vec<Category>) -> Result<Self, Error> {
        if categories.is_empty() {
            return Err(InputError::Empty { what: "categories" }.into());
        }
        let mut sets = Vec::with_capacity(categories.len());
        for (k, category) in categories.iter().enumerate() {
            if categories[..k]
                .iter()
                .any(|other| other.name == category.name)
            {
                return Err(Error::DuplicateName {
                    what: "category",
                    name: category.name.clone(),
                });
            }
            if category.name.is_empty() {
                return Err(InputError::Empty {
                    what: "category name",
                }
                .into());
            }
            if category.prefixes.is_empty() {
                return Err(InputError::Empty {
                    what: "category prefixes",
                }
                .into());
            }
            for prefix in &category.prefixes {
                check_prefix(prefix)?;
            }
            let set = CodeSet::from_prefixes(category.prefixes.iter().map(String::as_str))?;
            sets.push((category.name.clone(), set));
        }
        let map = CodeMap::new(sets)?;
        Ok(Self { categories, map })
    }

    /// The categories, in declared order.
    #[must_use]
    pub fn categories(&self) -> &[Category] {
        &self.categories
    }

    /// The number of categories.
    #[must_use]
    pub fn len(&self) -> usize {
        self.categories.len()
    }

    /// Whether the list has no categories, which [`new`](Self::new) refuses.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.categories.is_empty()
    }

    /// The category of a normalised code, as its position in the declared
    /// order, or [`None`] when no prefix matches.
    #[must_use]
    pub fn category_of(&self, normalised: &str) -> Option<u32> {
        let run = leading_run(normalised);
        self.map
            .first_match(run)
            .map(|k| u32::try_from(k).unwrap_or(u32::MAX))
    }

    /// The category of each normalised code, in the order given.
    #[must_use]
    pub fn classify(&self, normalised: &[&str]) -> Vec<Option<u32>> {
        normalised
            .iter()
            .map(|code| self.category_of(code))
            .collect()
    }
}

/// The code up to its first character that is neither an upper-case ASCII
/// letter nor a digit.
fn leading_run(code: &str) -> &str {
    let end = code
        .bytes()
        .position(|b| !(b.is_ascii_uppercase() || b.is_ascii_digit()))
        .unwrap_or(code.len());
    &code[..end]
}

fn check_prefix(prefix: &str) -> Result<(), Error> {
    let problem = if prefix.is_empty() {
        Some(CodeItemProblem::Empty)
    } else if strip_register_prefix(prefix) != prefix {
        Some(CodeItemProblem::NotNormalised)
    } else if let Some(ch) = prefix.chars().find(|c| !c.is_ascii_alphanumeric()) {
        Some(CodeItemProblem::Character(ch))
    } else if prefix.len() > 8 {
        Some(CodeItemProblem::TooLong)
    } else {
        None
    };
    match problem {
        Some(problem) => Err(Error::CodeItem {
            item: prefix.to_owned(),
            problem,
        }),
        None => Ok(()),
    }
}

/// A person's first qualifying event and the categories of all their events,
/// from [`first_events`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct FirstEvent {
    /// The row of the first event, or [`None`] for a person with no event.
    pub row: Option<usize>,
    /// The date of the first event, or [`None`] when the person has no event
    /// or an undated one.
    pub date: Option<Day>,
    /// Bit `r` set when an event of the person has rank `r`.
    pub categories: u64,
}

impl FirstEvent {
    /// Whether the person is a case: the first date is known.
    #[must_use]
    pub fn is_case(&self) -> bool {
        self.date.is_some()
    }

    /// Whether an event of the person has rank `rank`.
    #[must_use]
    pub fn has(&self, rank: u32) -> bool {
        rank < 64 && self.categories & (1 << rank) != 0
    }
}

/// The first event of each of `persons` persons, from rows of qualifying
/// events. See the [module](self#summary) for the rule.
///
/// `person` holds each row's person as a number below `persons`, `date` its
/// date or a null, and `rank` the position of its category in the
/// declared order, below 64. Returns one [`FirstEvent`] per person, in the
/// order of their numbers; a person with no row has no first event.
///
/// # Errors
///
/// [`Error::Input`] when the columns differ in length or there are more than
/// `u32::MAX` rows, and [`Error::OutOfRange`] for a person not below
/// `persons` or a rank not below 64.
///
/// # Examples
///
/// ```
/// use epistat_core::{Col, DateCol, Day};
/// use epistat_register::phenotype::code_list::first_events;
///
/// // Person 0: two events on day 10, the one of rank 0 first.
/// // Person 1: an undated event, so no first date.
/// let person = [0, 0, 1, 1];
/// let date = DateCol::unix(Col::from_options(&[Some(10), Some(10), None, Some(3)]))?;
/// let rank = [2, 0, 1, 1];
/// let first = first_events(&person, &date, &rank, 3)?;
/// assert_eq!((first[0].row, first[0].date), (Some(1), Day::from_unix_days(10)));
/// assert!(first[0].has(2));
/// assert_eq!((first[1].row, first[1].is_case()), (Some(2), false));
/// assert_eq!(first[2].row, None);
/// # Ok::<(), epistat_register::Error>(())
/// ```
pub fn first_events(
    person: &[u32],
    date: &DateCol<'_>,
    rank: &[u32],
    persons: usize,
) -> Result<Vec<FirstEvent>, Error> {
    let n = person.len();
    length("date", n, date.len())?;
    length("rank", n, rank.len())?;
    row_count("events", n)?;
    let mut out = vec![FirstEvent::default(); persons];
    for row in 0..n {
        let (who, when, r) = (person[row], date.day(row), rank[row]);
        let Some(first) = out.get_mut(who as usize) else {
            return Err(Error::OutOfRange {
                what: "person",
                row: Some(row),
                value: u64::from(who),
                limit: persons as u64,
            });
        };
        if r >= 64 {
            return Err(Error::OutOfRange {
                what: "rank",
                row: Some(row),
                value: u64::from(r),
                limit: 64,
            });
        }
        first.categories |= 1 << r;
        // `None` orders before every date, so an undated event comes first.
        let earlier = match first.row {
            None => true,
            Some(held) => (when, r) < (first.date, rank[held]),
        };
        if earlier {
            first.row = Some(row);
            first.date = when;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
