//! Joining two tables on columns they share.
//!
//! # Algorithm
//!
//! The right table's keys are indexed and each left row looks its key up. An
//! integer key, or several whose combinations fit an `i64`, is indexed by its
//! offset when its range is narrow (see [`crate::ints`]); any other key goes
//! to a chained hash map. The left rows are looked up by morsel across the
//! pool.
//!
//! A key with a null matches nothing. Float keys match by value: -0.0 matches
//! 0.0 and NaN matches NaN. Integer keys of different widths are compared as
//! integers, and a factor meets another factor or text by its labels, and
//! by its codes when the two factors have the same levels.
//!
//! When every left row is kept once, as in every [`Join::lookup`], the result
//! shares the left table's columns and only the right ones are written.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, UInt32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, ArrowPrimitiveType, Int64Array};
use arrow_schema::DataType;
use epistat_core::{Column, Table};
use rayon::prelude::*;

use crate::arrays;
use crate::error::{Error, Result, check_rows};
use crate::gather::{NO_ROW, Picks};
use crate::ints::{IntIndex, Ints, with_integers};
use crate::join_map::JoinMap;
use crate::keys::{Keys, Native};
use crate::parallel::{joined, map_rows, morsels, split};

/// Which left rows a join keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kept {
    /// Those with a match.
    Matched,
    /// All of them.
    All,
}

/// Which sides' keys must be unique.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unique {
    Neither,
    Right,
    Both,
}

/// How to join two tables on the columns named in both.
///
/// ```
/// use epistat_core::Table;
/// use epistat_frame::{Frame, Join};
///
/// let people = Table::builder()
///     .col("id", ["b", "a", "c"])
///     .build()?;
/// let ages = Table::builder()
///     .col("id", ["a", "b"])
///     .col("age", vec![40, 50])
///     .build()?;
/// let joined = people.join(&ages, &Join::lookup(&["id"]))?;
/// let age: Vec<Option<i32>> = joined.i32("age")?.iter().collect();
/// assert_eq!(age, [Some(50), Some(40), None]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Join {
    on: Vec<String>,
    kept: Kept,
    unique: Unique,
}

impl Join {
    fn new<S: AsRef<str>>(on: &[S], kept: Kept) -> Self {
        Self {
            on: on.iter().map(|name| name.as_ref().to_owned()).collect(),
            kept,
            unique: Unique::Neither,
        }
    }

    /// The pairs of a left row and a right row with the same key.
    #[must_use]
    pub fn inner<S: AsRef<str>>(on: &[S]) -> Self {
        Self::new(on, Kept::Matched)
    }

    /// Every left row, with each of its matches or once with nulls.
    #[must_use]
    pub fn left<S: AsRef<str>>(on: &[S]) -> Self {
        Self::new(on, Kept::All)
    }

    /// Every left row looked up in a right table with one row per key, so
    /// that the result has the left rows and no more: [`Join::left`] with
    /// [`unique_right`](Self::unique_right).
    #[must_use]
    pub fn lookup<S: AsRef<str>>(on: &[S]) -> Self {
        Self::left(on).unique_right()
    }

    /// Refuses a right key that repeats, matched or not. A key with a null
    /// counts for nothing.
    #[must_use]
    pub fn unique_right(mut self) -> Self {
        self.unique = Unique::Right;
        self
    }

    /// Refuses a key that repeats on either side.
    #[must_use]
    pub fn unique_both(mut self) -> Self {
        self.unique = Unique::Both;
        self
    }
}

/// The rows of both sides that a join keeps.
struct Pairs {
    /// The left rows, or `None` for each once in its place.
    left: Option<Vec<u32>>,
    /// The right row of each, or [`NO_ROW`].
    right: Vec<u32>,
}

/// The right table's index.
trait Index: Sync {
    /// The first right row that matches the left row, or [`NO_ROW`].
    fn first(&self, left: usize) -> u32;
    /// The next right row with the key of the one given, or [`NO_ROW`].
    fn following(&self, right: u32) -> u32;
    /// Whether no right key repeats.
    fn unique(&self) -> bool;
}

struct Offsets<'a, T> {
    index: IntIndex,
    left: &'a [T],
    nulls: Option<&'a arrow_buffer::NullBuffer>,
}

impl<T: crate::ints::Int> Index for Offsets<'_, T> {
    #[inline]
    fn first(&self, left: usize) -> u32 {
        if self.nulls.is_some_and(|nulls| nulls.is_null(left)) {
            return NO_ROW;
        }
        self.index.first(self.left[left].wide())
    }
    #[inline]
    fn following(&self, right: u32) -> u32 {
        self.index
            .next
            .get(right as usize)
            .copied()
            .unwrap_or(NO_ROW)
    }
    fn unique(&self) -> bool {
        self.index.next.is_empty()
    }
}

struct Hashed<'a> {
    map: JoinMap,
    left: &'a Keys,
    right: &'a Keys,
    /// Whether some left key holds a null.
    nulls: bool,
}

impl Index for Hashed<'_> {
    #[inline]
    fn first(&self, left: usize) -> u32 {
        if self.nulls && self.left.is_null(left) {
            return NO_ROW;
        }
        self.map.first(self.right, self.left, left)
    }
    #[inline]
    fn following(&self, right: u32) -> u32 {
        self.map.following(self.right, right)
    }
    fn unique(&self) -> bool {
        self.map.unique()
    }
}

/// Looks every one of `rows` left rows up in `index`.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a table has at most u32::MAX rows"
)]
fn look_up(index: &impl Index, rows: usize, kept: Kept) -> Result<Pairs> {
    if index.unique() && kept == Kept::All {
        return Ok(Pairs {
            left: None,
            right: map_rows(rows, |row| index.first(row)),
        });
    }
    let unique = index.unique();
    let part = |range: std::ops::Range<usize>| {
        let mut left = Vec::with_capacity(range.len());
        let mut right = Vec::with_capacity(range.len());
        for row in range {
            let mut found = index.first(row);
            if found == NO_ROW {
                if kept == Kept::All {
                    left.push(row as u32);
                    right.push(NO_ROW);
                }
                continue;
            }
            while found != NO_ROW {
                left.push(row as u32);
                right.push(found);
                found = if unique {
                    NO_ROW
                } else {
                    index.following(found)
                };
            }
        }
        (left, right)
    };
    let (left, right): (Vec<Vec<u32>>, Vec<Vec<u32>>) = match split(rows) {
        Some(morsel) => morsels(rows, morsel).into_par_iter().map(part).unzip(),
        None => std::iter::once(part(0..rows)).unzip(),
    };
    check_rows(left.iter().map(Vec::len).sum())?;
    Ok(Pairs {
        left: Some(joined(left)),
        right: joined(right),
    })
}

/// Integers as `i64`; a `u64` over `i64::MAX` is refused.
fn as_i64(array: &ArrayRef, name: &str) -> Result<ArrayRef> {
    fn widened<T: ArrowPrimitiveType>(array: &ArrayRef) -> ArrayRef
    where
        T::Native: Into<i64>,
    {
        let array = array.as_primitive::<T>();
        let values: Vec<i64> = array.values().iter().map(|&value| value.into()).collect();
        Arc::new(Int64Array::new(values.into(), array.nulls().cloned()))
    }
    Ok(match array.data_type() {
        DataType::Int32 => widened::<Int32Type>(array),
        DataType::UInt32 => widened::<UInt32Type>(array),
        DataType::UInt64 => {
            let array = array.as_primitive::<UInt64Type>();
            if let Some(value) = array.iter().flatten().find(|&v| i64::try_from(v).is_err()) {
                return Err(Error::OutOfRange(format!(
                    "the join key {name} holds {value}, which does not compare with a signed \
                     integer"
                )));
            }
            let values: Vec<i64> = array.values().iter().map(|v| v.cast_signed()).collect();
            Arc::new(Int64Array::new(values.into(), array.nulls().cloned()))
        }
        _ => array.clone(),
    })
}

fn integer(data_type: &DataType) -> bool {
    matches!(
        data_type,
        DataType::Int32 | DataType::Int64 | DataType::UInt32 | DataType::UInt64
    )
}

/// The two sides' columns of one key as arrays that compare: factors with the
/// same levels as codes, and otherwise by their labels.
fn comparable(name: &str, left: &Column<'_>, right: &Column<'_>) -> Result<(ArrayRef, ArrayRef)> {
    let refused = || {
        Error::Undefined(format!(
            "the join key {name} is {} on the left and {} on the right, which do not compare",
            left.kind(),
            right.kind()
        ))
    };
    match (left, right) {
        (Column::Factor(a), Column::Factor(b)) if a.same_levels(b) => {
            return Ok((arrays::key(name, left)?, arrays::key(name, right)?));
        }
        (Column::Factor(_) | Column::Text(_), Column::Factor(_) | Column::Text(_)) => {
            let text = |column: &Column<'_>| match column {
                Column::Factor(_) => arrays::labels(name, column),
                column => arrays::key(name, column),
            };
            let (left, right) = (text(left)?, text(right)?);
            return Ok(if left.data_type() == right.data_type() {
                (left, right)
            } else {
                (arrays::large(&left), arrays::large(&right))
            });
        }
        (Column::Factor(_), _) | (_, Column::Factor(_)) => return Err(refused()),
        (Column::Bool(_), other) | (other, Column::Bool(_))
            if !matches!(other, Column::Bool(_)) =>
        {
            return Err(refused());
        }
        _ => {}
    }
    let arrays = (arrays::key(name, left)?, arrays::key(name, right)?);
    let (a, b) = (arrays.0.data_type(), arrays.1.data_type());
    if a == b || (integer(a) && integer(b)) {
        return Ok(arrays);
    }
    Err(refused())
}

/// The first row of a table whose key repeats an earlier one.
fn repeated(columns: &[ArrayRef], rows: usize) -> Result<Option<usize>> {
    let keys = match Ints::encode(columns, rows) {
        // Several keys as one code count a null as a value, so they are
        // looked at by column.
        Some(ints) if columns.len() == 1 => Keys::direct(ints.values, ints.nulls, rows),
        _ => Keys::encode(columns, rows)?,
    };
    Ok(JoinMap::build(&keys).first_repeat(&keys))
}

/// The rows of `left` and `right` that `spec` keeps.
fn pairs(left: &Table<'_>, right: &Table<'_>, spec: &Join) -> Result<Pairs> {
    let (rows, right_rows) = (left.n_rows(), right.n_rows());
    let (mut lefts, mut rights) = (Vec::new(), Vec::new());
    for name in &spec.on {
        let (a, b) = comparable(
            name,
            arrays::column(left, name)?,
            arrays::column(right, name)?,
        )?;
        lefts.push(a);
        rights.push(b);
    }
    if lefts.is_empty() {
        return Err(Error::Input(epistat_core::InputError::Empty {
            what: "the join's key columns",
        }));
    }
    let not_unique = |side, row| Error::NotUnique {
        side,
        keys: spec.on.clone(),
        row,
    };
    if spec.unique == Unique::Both
        && let Some(row) = repeated(&lefts, rows)?
    {
        return Err(not_unique("left", row));
    }
    let checked = spec.unique != Unique::Neither;
    let ints = Ints::encode_pair(&lefts, rows, &rights, right_rows);
    let (left_keys, right_keys) = match ints {
        Some((a, b)) if b.narrow(right_rows) => {
            let index = b.index();
            if checked && !index.next.is_empty() {
                let row = repeated(&rights, right_rows)?.unwrap_or(0);
                return Err(not_unique("right", row));
            }
            return with_integers!(&a.values, slice => look_up(
                &Offsets { index, left: slice, nulls: a.nulls.as_ref() },
                rows,
                spec.kept,
            ));
        }
        Some((a, b)) => (
            Keys::direct(a.values, a.nulls, rows),
            Keys::direct(b.values, b.nulls, right_rows),
        ),
        None => {
            for ((name, a), b) in spec.on.iter().zip(&mut lefts).zip(&mut rights) {
                if a.data_type() != b.data_type() {
                    (*a, *b) = (as_i64(a, name)?, as_i64(b, name)?);
                }
            }
            Keys::encode_pair(&lefts, rows, &rights, right_rows)?
        }
    };
    let map = JoinMap::build(&right_keys);
    if checked
        && !map.unique()
        && let Some(row) = map.first_repeat(&right_keys)
    {
        return Err(not_unique("right", row));
    }
    let index = Hashed {
        map,
        nulls: left_keys.has_nulls(),
        left: &left_keys,
        right: &right_keys,
    };
    look_up(&index, rows, spec.kept)
}

/// `left` joined to `right`: the left columns, then the right ones that are
/// not keys.
pub(crate) fn join(left: &Table<'_>, right: &Table<'_>, spec: &Join) -> Result<Table<'static>> {
    let added: Vec<&str> = right
        .names()
        .filter(|name| !spec.on.iter().any(|on| on == name))
        .collect();
    if let Some(name) = added.iter().find(|name| left.contains(name)) {
        return Err(Error::Input(epistat_core::InputError::DuplicateColumn {
            name: (*name).to_owned(),
        }));
    }
    let Pairs {
        left: left_rows,
        right: right_rows,
    } = pairs(left, right, spec)?;
    let kept = left_rows
        .map(Picks::of)
        .filter(|picks| !picks.all_of(left.n_rows()));
    let found = Picks::or_null(right_rows);
    let columns: Vec<(&str, &Column<'_>, bool)> = left
        .iter()
        .map(|(name, column)| (name, column, false))
        .chain(
            right
                .iter()
                .filter(|(name, _)| added.contains(name))
                .map(|(name, column)| (name, column, true)),
        )
        .collect();
    let made = crate::parallel::map_all(&columns, found.len(), |&(name, column, right)| {
        Ok((
            name,
            match (right, &kept) {
                (true, _) => arrays::picked(name, column, &found)?,
                (false, Some(kept)) => arrays::picked(name, column, kept)?,
                (false, None) => column.clone().into_static(),
            },
        ))
    });
    let made: Vec<(&str, Column<'static>)> = made.into_iter().collect::<Result<_>>()?;
    Ok(Table::new(made)?)
}
