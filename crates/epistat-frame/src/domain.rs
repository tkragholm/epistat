//! Ids and their codes.
//!
//! Tables that name the same people by text ids can share one list of the ids
//! and hold a number for each: a [`Domain`] is that list, and a column of its
//! codes is a factor whose levels are the domain's ids, held once in memory
//! however many columns there are. A join or a grouping on such columns works
//! on the numbers.

use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayRef, StringArray, UInt32Array};
use arrow_buffer::BooleanBuffer;
use epistat_core::{BoolCol, Column, FactorCol, InputError, TextCol};
use foldhash::fast::FixedState;
use hashbrown::HashTable;
use hashbrown::hash_table::Entry;
use rayon::prelude::*;

use crate::convert::small_text;
use crate::error::{Error, Result, check_rows};
use crate::gather::bits;
use crate::parallel::{map_rows, morsels, split};

/// Bits of a hash that choose a part of an index.
const PART_BITS: u32 = 8;
const PARTS: usize = 1 << PART_BITS;

/// Rows of a column that a builder takes at a time, fewer in the tests so that
/// a small column is several.
const BUILD_ROWS: usize = if cfg!(test) { 1 << 14 } else { 1 << 20 };

#[inline]
fn hash_id(id: &str) -> u64 {
    let mut hasher = FixedState::default().build_hasher();
    hasher.write(id.as_bytes());
    hasher.finish()
}

/// The part of a hash: bits below the top seven, which a hash table keeps as
/// the tag of an entry, so that the entries of a part do not share a tag.
#[inline]
fn part_of(hash: u64) -> usize {
    usize::try_from((hash >> (64 - 7 - PART_BITS)) & (PARTS as u64 - 1)).unwrap_or(0)
}

/// A sorted list of distinct ids, each with its place as its code, so that
/// the order of the codes is that of the ids.
///
/// ```
/// use epistat_frame::Domain;
///
/// let people = Domain::from_ids(["c", "a", "b", "a"])?;
/// assert_eq!(people.len(), 3);
/// assert_eq!(people.code("b"), Some(1));
/// assert_eq!(people.id(2), Some("c"));
///
/// let parent = people.encode(&["c", "a"].into())?;
/// assert_eq!(parent.codes().values(), [2, 0]);
/// assert!(people.encode(&["d"].into()).is_err());
/// # Ok::<(), epistat_frame::Error>(())
/// ```
#[derive(Clone)]
pub struct Domain {
    ids: StringArray,
    /// A factor of no rows whose levels are the ids.
    factor: FactorCol<'static>,
    /// The codes by the hash of their id, in parts.
    index: Arc<Vec<HashTable<u32>>>,
}

impl fmt::Debug for Domain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Domain")
            .field("len", &self.ids.len())
            .finish_non_exhaustive()
    }
}

impl Domain {
    /// The domain of the distinct ids of `ids`, in any order.
    ///
    /// # Errors
    ///
    /// [`InputError::TooLarge`] for more than `u32::MAX` distinct ids, or
    /// for ids of more than 2 GiB in all.
    pub fn from_ids<S: AsRef<str>>(ids: impl IntoIterator<Item = S>) -> Result<Self> {
        let mut builder = DomainBuilder::new();
        let mut distinct = 0;
        for id in ids {
            let id = id.as_ref();
            let hash = hash_id(id);
            distinct += usize::from(builder.parts[part_of(hash)].insert(hash, id));
        }
        check_rows(distinct)?;
        builder.finish()
    }

    /// The domain of the distinct ids of `columns`, their nulls left out.
    ///
    /// # Errors
    ///
    /// As [`from_ids`](Self::from_ids).
    pub fn from_columns(columns: &[&TextCol<'_>]) -> Result<Self> {
        let mut builder = DomainBuilder::new();
        for column in columns {
            builder.add(column)?;
        }
        builder.finish()
    }

    /// The domain of ids in order and distinct.
    fn from_sorted(ids: &[&str]) -> Result<Self> {
        let bytes: usize = ids.iter().map(|id| id.len()).sum();
        if i32::try_from(bytes).is_err() {
            return Err(Error::Input(InputError::TooLarge {
                what: "the text of the ids of a domain, in bytes",
                limit: i32::MAX.unsigned_abs().into(),
                found: bytes as u64,
            }));
        }
        let ids = StringArray::from_iter_values(ids);
        let index = Arc::new(index_of(&ids));
        let array: ArrayRef = Arc::new(ids.clone());
        let Column::Text(levels) = epistat_arrow::column("ids", array.as_ref())? else {
            return Err(Error::Undefined("the ids of a domain are text".into()));
        };
        Ok(Self {
            factor: FactorCol::new(Vec::new(), levels)?,
            ids,
            index,
        })
    }

    /// The number of ids.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether the domain has no ids.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// The ids in the order of their codes.
    #[must_use]
    pub const fn ids(&self) -> &TextCol<'static> {
        self.factor.levels()
    }

    /// The code of `id`, `None` when it is not in the domain.
    #[must_use]
    pub fn code(&self, id: &str) -> Option<u32> {
        let hash = hash_id(id);
        self.index[part_of(hash)]
            .find(hash, |&code| self.ids.value(code as usize) == id)
            .copied()
    }

    /// The id of `code`, `None` when the domain has no such code.
    #[must_use]
    pub fn id(&self, code: u32) -> Option<&str> {
        ((code as usize) < self.ids.len()).then(|| self.ids.value(code as usize))
    }

    /// Whether the id of each row of `ids` is in the domain; a null is not.
    /// For the rows of some people of a file:
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_frame::{Domain, Frame};
    ///
    /// let visits = Table::builder()
    ///     .col("person", [Some("a"), None, Some("c")])
    ///     .build()?;
    /// let cohort = Domain::from_ids(["a", "b"])?;
    /// let kept = visits.filter(&cohort.mask(visits.text("person")?))?;
    /// assert_eq!(kept.n_rows(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[must_use]
    pub fn mask(&self, ids: &TextCol<'_>) -> BoolCol<'static> {
        ids.iter()
            .map(|id| id.is_some_and(|id| self.code(id).is_some()))
            .collect()
    }

    /// Whether `factor` holds codes of this domain.
    #[must_use]
    pub fn is_of(&self, factor: &FactorCol<'_>) -> bool {
        self.factor.same_levels(factor)
    }

    /// A column of ids as a factor whose levels are the domain's. A null
    /// stays null.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] for an id that is not in the domain. The message
    /// gives its row and not the id.
    pub fn encode(&self, ids: &TextCol<'_>) -> Result<FactorCol<'static>> {
        let array = epistat_arrow::array("ids", &Column::Text(ids.clone()))?;
        self.encode_array(&array)
    }

    /// As [`encode`](Self::encode), of a text array.
    pub(crate) fn encode_array(&self, array: &ArrayRef) -> Result<FactorCol<'static>> {
        let codes = crate::convert::by_morsel(array.len(), |range| {
            let part = small_text(&array.slice(range.start, range.len()));
            // Rows sorted by person repeat an id, so the last is tried first.
            let mut last: Option<(&str, u32)> = None;
            let codes: UInt32Array = part
                .as_string::<i32>()
                .iter()
                .enumerate()
                .map(|(row, id)| {
                    let Some(id) = id else {
                        return Ok(None);
                    };
                    if let Some((before, code)) = last
                        && before == id
                    {
                        return Ok(Some(code));
                    }
                    let code = self.code(id).ok_or_else(|| {
                        Error::OutOfRange(format!(
                            "the id at row {} is not in the domain",
                            range.start + row
                        ))
                    })?;
                    last = Some((id, code));
                    Ok(Some(code))
                })
                .collect::<Result<_>>()?;
            Ok(Arc::new(codes))
        })?;
        let Column::U32(codes) = epistat_arrow::column("ids", codes.as_ref())? else {
            return Err(Error::Undefined("the codes of a domain are numbers".into()));
        };
        Ok(self.factor.with_codes(codes)?)
    }

    /// A factor of `codes`, whose levels are the domain's ids.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] for a code the domain does not have.
    pub fn factor(
        &self,
        codes: impl Into<epistat_core::Col<'static, u32>>,
    ) -> Result<FactorCol<'static>> {
        Ok(self.factor.with_codes(codes)?)
    }
}

/// The codes of `ids` by their hashes, each part built on its own.
fn index_of(ids: &StringArray) -> Vec<HashTable<u32>> {
    let hashes = map_rows(ids.len(), |code| hash_id(ids.value(code)));
    let parts = by_part(hashes.len(), |row| part_of(hashes[row]));
    let build = |codes: &[u32]| {
        let mut table = HashTable::with_capacity(codes.len());
        for &code in codes {
            table.insert_unique(hashes[code as usize], code, |&code| hashes[code as usize]);
        }
        table
    };
    if split(ids.len()).is_some() {
        parts.par_iter().map(|codes| build(codes)).collect()
    } else {
        parts.iter().map(|codes| build(codes)).collect()
    }
}

/// The rows of each part, increasing.
#[expect(
    clippy::cast_possible_truncation,
    reason = "a domain and a chunk of a column have at most u32::MAX rows"
)]
fn by_part(rows: usize, part: impl Fn(usize) -> usize) -> Vec<Vec<u32>> {
    let mut sizes = vec![0usize; PARTS];
    for row in 0..rows {
        sizes[part(row)] += 1;
    }
    let mut parts: Vec<Vec<u32>> = sizes.into_iter().map(Vec::with_capacity).collect();
    for row in 0..rows {
        parts[part(row)].push(row as u32);
    }
    parts
}

/// Makes a [`Domain`] of columns of ids added one at a time, such as those of
/// the row groups of several files.
///
/// It holds each distinct id once, and never the columns. The domain does not
/// depend on the order the columns are added in.
///
/// ```
/// use epistat_frame::DomainBuilder;
///
/// let mut ids = DomainBuilder::new();
/// ids.add(&["b", "a"].into())?;
/// ids.add(&["c", "b"].into())?;
/// assert_eq!(ids.finish()?.code("c"), Some(2));
/// # Ok::<(), epistat_frame::Error>(())
/// ```
pub struct DomainBuilder {
    parts: Vec<Distinct>,
}

impl fmt::Debug for DomainBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DomainBuilder")
            .field("len", &self.len())
            .finish_non_exhaustive()
    }
}

impl Default for DomainBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Distinct ids end to end in one string, with their places by hash.
#[derive(Default)]
struct Distinct {
    text: String,
    /// Where each id ends.
    ends: Vec<usize>,
    places: HashTable<u32>,
}

fn held<'d>(text: &'d str, ends: &[usize], at: usize) -> &'d str {
    let start = if at == 0 { 0 } else { ends[at - 1] };
    &text[start..ends[at]]
}

impl Distinct {
    /// Adds `id` unless it is held; whether it was not.
    fn insert(&mut self, hash: u64, id: &str) -> bool {
        let Self { text, ends, places } = self;
        let entry = places.entry(
            hash,
            |&at| held(text, ends, at as usize) == id,
            |&at| hash_id(held(text, ends, at as usize)),
        );
        let Entry::Vacant(vacant) = entry else {
            return false;
        };
        // More than u32::MAX ids are refused after each column.
        vacant.insert(u32::try_from(ends.len()).unwrap_or(u32::MAX));
        text.push_str(id);
        ends.push(text.len());
        true
    }
}

impl DomainBuilder {
    /// A builder without ids.
    #[must_use]
    pub fn new() -> Self {
        Self {
            parts: (0..PARTS).map(|_| Distinct::default()).collect(),
        }
    }

    /// The number of distinct ids added so far.
    #[must_use]
    pub fn len(&self) -> usize {
        self.parts.iter().map(|part| part.ends.len()).sum()
    }

    /// Whether no id was added.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Adds the ids of a column, its nulls left out.
    ///
    /// # Errors
    ///
    /// [`InputError::TooLarge`] once there are more than `u32::MAX` distinct
    /// ids.
    pub fn add(&mut self, ids: &TextCol<'_>) -> Result<()> {
        for start in (0..ids.len()).step_by(BUILD_ROWS) {
            self.add_rows(ids, start..(start + BUILD_ROWS).min(ids.len()));
            check_rows(self.len())?;
        }
        Ok(())
    }

    fn add_rows(&mut self, ids: &TextCol<'_>, rows: std::ops::Range<usize>) {
        // The hash of each id that is not the one before it, and its row.
        let found = |range: std::ops::Range<usize>| {
            let mut found: Vec<(u64, usize)> = Vec::new();
            let mut last = None;
            for row in range {
                let row = rows.start + row;
                let id = ids.get(row);
                if id.is_some() && id != last {
                    found.push((hash_id(id.unwrap_or_default()), row));
                    last = id;
                }
            }
            found
        };
        let Some(morsel) = split(rows.len()) else {
            for (hash, row) in found(0..rows.len()) {
                self.parts[part_of(hash)].insert(hash, ids.value(row));
            }
            return;
        };
        let found: Vec<Vec<(u64, usize)>> = morsels(rows.len(), morsel)
            .into_par_iter()
            .map(found)
            .collect();
        let found: Vec<(u64, usize)> = found.concat();
        let members = by_part(found.len(), |at| part_of(found[at].0));
        self.parts
            .par_iter_mut()
            .zip(members)
            .for_each(|(part, members)| {
                for at in members {
                    let (hash, row) = found[at as usize];
                    part.insert(hash, ids.value(row));
                }
            });
    }

    /// The domain of every id added.
    ///
    /// # Errors
    ///
    /// [`InputError::TooLarge`] for ids of more than 2 GiB in all.
    pub fn finish(self) -> Result<Domain> {
        let mut ids: Vec<&str> = Vec::with_capacity(self.len());
        for part in &self.parts {
            ids.extend((0..part.ends.len()).map(|at| held(&part.text, &part.ends, at)));
        }
        // The ids are distinct, so an unstable sort gives one order.
        if split(ids.len()).is_some() {
            ids.par_sort_unstable();
        } else {
            ids.sort_unstable();
        }
        Domain::from_sorted(&ids)
    }
}

/// Some of the ids of a [`Domain`], such as a cohort, as a bit for each code.
///
/// ```
/// use epistat_frame::{Domain, Subset};
///
/// let people = Domain::from_ids(["a", "b", "c"])?;
/// let cohort = Subset::from_ids(&people, ["c", "a"])?;
/// assert_eq!(cohort.len(), 2);
/// assert!(cohort.contains(2) && !cohort.contains(1));
///
/// let visits = people.encode(&["b", "c", "c"].into())?;
/// let kept = cohort.mask(&visits)?;
/// assert_eq!(kept.iter().flatten().collect::<Vec<_>>(), [false, true, true]);
/// # Ok::<(), epistat_frame::Error>(())
/// ```
#[derive(Clone)]
pub struct Subset {
    /// A factor whose levels are the domain's ids.
    factor: FactorCol<'static>,
    codes: BooleanBuffer,
}

impl fmt::Debug for Subset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Subset")
            .field("len", &self.len())
            .field("of", &self.codes.len())
            .finish_non_exhaustive()
    }
}

impl Subset {
    /// The ids `ids` of `domain`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] with the place of the first id that is not in
    /// the domain, and not the id.
    pub fn from_ids<S: AsRef<str>>(
        domain: &Domain,
        ids: impl IntoIterator<Item = S>,
    ) -> Result<Self> {
        let codes: Vec<u32> = ids
            .into_iter()
            .enumerate()
            .map(|(at, id)| {
                domain.code(id.as_ref()).ok_or_else(|| {
                    Error::OutOfRange(format!("the id at place {at} is not in the domain"))
                })
            })
            .collect::<Result<_>>()?;
        Self::from_codes(domain, codes)
    }

    /// The ids of the codes `codes` of `domain`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfRange`] for a code the domain does not have.
    pub fn from_codes(domain: &Domain, codes: impl IntoIterator<Item = u32>) -> Result<Self> {
        let mut held = vec![false; domain.len()];
        for code in codes {
            *held.get_mut(code as usize).ok_or_else(|| {
                Error::OutOfRange(format!("the domain does not have the code {code}"))
            })? = true;
        }
        Ok(Self {
            factor: domain.factor.clone(),
            codes: BooleanBuffer::from(held),
        })
    }

    /// The number of ids in the subset.
    #[must_use]
    pub fn len(&self) -> usize {
        self.codes.count_set_bits()
    }

    /// Whether the subset has no ids.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the id of `code` is in the subset.
    #[inline]
    #[must_use]
    pub fn contains(&self, code: u32) -> bool {
        (code as usize) < self.codes.len() && self.codes.value(code as usize)
    }

    /// The ids in both subsets.
    ///
    /// # Errors
    ///
    /// [`Error::Undefined`] for subsets of different domains.
    pub fn intersection(&self, other: &Self) -> Result<Self> {
        self.with(other, |one, two| one & two)
    }

    /// The ids in either subset.
    ///
    /// # Errors
    ///
    /// [`Error::Undefined`] for subsets of different domains.
    pub fn union(&self, other: &Self) -> Result<Self> {
        self.with(other, |one, two| one | two)
    }

    /// Whether the id of each row of `ids` is in the subset; a null is not.
    ///
    /// # Errors
    ///
    /// [`Error::Undefined`] for a factor whose levels are not the domain's.
    pub fn mask(&self, ids: &FactorCol<'_>) -> Result<BoolCol<'static>> {
        self.check(ids)?;
        let codes = ids.codes();
        let kept = bits(codes.len(), |row| {
            codes.get(row).is_some_and(|code| self.contains(code))
        });
        let kept: ArrayRef = Arc::new(arrow_array::BooleanArray::new(kept, None));
        match epistat_arrow::column("the subset", kept.as_ref())? {
            Column::Bool(kept) => Ok(kept),
            _ => Err(Error::Undefined("a mask is of truth values".into())),
        }
    }

    fn with(
        &self,
        other: &Self,
        both: impl Fn(&BooleanBuffer, &BooleanBuffer) -> BooleanBuffer,
    ) -> Result<Self> {
        self.check(&other.factor)?;
        Ok(Self {
            factor: self.factor.clone(),
            codes: both(&self.codes, &other.codes),
        })
    }

    fn check(&self, factor: &FactorCol<'_>) -> Result<()> {
        if self.factor.same_levels(factor) {
            return Ok(());
        }
        Err(Error::Undefined(
            "the ids are codes of another domain than the subset is of".into(),
        ))
    }
}
