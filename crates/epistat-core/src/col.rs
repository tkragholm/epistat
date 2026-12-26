//! A column of values in which some rows may have none, held as Arrow holds
//! it: the values, and a validity bitmap with one bit per row.
//!
//! An Arrow or polars column lends its value buffer and its null buffer as
//! they are, so a [`Col`] over them copies nothing. A `&[Option<T>]` cannot
//! be lent by either, and takes 16 bytes a row for an `i64` where the bitmap
//! takes one bit.
//!
//! ```
//! use epistat_core::{Col, InputError};
//!
//! // A column without nulls borrows its values.
//! let ages = [34_i64, 51, 29];
//! let col = Col::new(&ages);
//! assert_eq!(col.null_count(), 0);
//! assert_eq!(col.get(1), Some(51));
//!
//! // Arrow's parts: the values, and bit i of the validity set where row i
//! // has a value, least significant bit first.
//! let first_treated = [2004_i64, 0, 2006, 0];
//! let validity = [0b0000_0101_u8];
//! let col = Col::from_arrow(&first_treated, Some(&validity[..]), 0, 4)?;
//! assert_eq!(col.null_count(), 2);
//! assert_eq!(col.iter().collect::<Vec<_>>(), [Some(2004), None, Some(2006), None]);
//!
//! // Options are copied once, for a caller that holds them.
//! let col = Col::from_options(&[Some(1.5), None]);
//! assert_eq!(col.get(1), None);
//! # Ok::<(), InputError>(())
//! ```
//!
//! A column can also share memory that another library allocated and counts
//! the references of: the owner implements [`SharedSlice`], and the column
//! is then `Col<'static, T>`, free of any borrow, cheap to clone and to send
//! to another thread. [`Memory`] says which of the three a column holds, so
//! that a writer can hand the memory on without a copy.

use core::any::Any;
use core::fmt;
use core::iter::FusedIterator;
use std::sync::Arc;

use crate::check::InputError;

/// A column of `len` rows, each a value or null, borrowed from the caller's
/// buffers where it can be.
///
/// The values are a slice with one entry per row; what a null row holds
/// there is unspecified. The validity is a bitmap in Arrow's layout: row `i`
/// has a value where bit `offset + i` is set, counting from the least
/// significant bit of the first byte. A column in which no row is null keeps
/// no bitmap.
///
/// [`get`](Self::get) and [`iter`](Self::iter) read a row as an
/// `Option<T>`. A loop that must go faster reads [`values`](Self::values)
/// and [`validity`](Self::validity) separately.
///
/// A column borrows its buffers, owns them behind a reference count, or
/// shares those of another library ([`SharedSlice`]), so a clone never copies
/// the values.
///
/// A view or an estimator takes a nullable column as `Col<'a, T>`, or as
/// `impl Into<Col<'a, T>>`, where it would take `&'a [Option<T>]`. A call
/// that passes `&[Option<T>]` or `&[T]` still compiles through `From`: the
/// options are copied once, the plain values are borrowed.
///
/// ```
/// use epistat_core::Col;
///
/// fn treated(first_treated: impl Into<Col<'static, i64>>) -> usize {
///     let col = first_treated.into();
///     col.len() - col.null_count()
/// }
///
/// assert_eq!(treated(&[Some(2004), None, Some(2006)][..]), 2);
/// assert_eq!(treated(&[2004, 2006][..]), 2);
/// ```
pub struct Col<'a, T> {
    values: Buf<'a, T>,
    validity: Validity<'a>,
    len: usize,
}

/// Memory that a column reads and did not allocate: the buffer of another
/// library, kept alive by the reference count the column holds on its owner.
///
/// The owner gives the same slice at every call; a column reads its length
/// once, when it is made. [`as_any`](Self::as_any) gives the owner back, so
/// the crate that wrapped a buffer can recognise it in a column and take it
/// out again without a copy.
///
/// ```
/// use std::any::Any;
/// use std::sync::Arc;
/// use epistat_core::{Col, SharedSlice};
///
/// /// A buffer that some other library allocated.
/// struct Foreign(Box<[f64]>);
///
/// impl SharedSlice<f64> for Foreign {
///     fn as_slice(&self) -> &[f64] {
///         &self.0
///     }
///     fn as_any(&self) -> &dyn Any {
///         self
///     }
/// }
///
/// let col: Col<'static, f64> = Col::shared(Arc::new(Foreign(Box::new([1.0, 2.0]))), None)?;
/// assert_eq!(col.get(1), Some(2.0));
/// # Ok::<(), epistat_core::InputError>(())
/// ```
pub trait SharedSlice<T>: Send + Sync {
    /// The values.
    fn as_slice(&self) -> &[T];

    /// The owner itself, to be recognised by its type.
    fn as_any(&self) -> &dyn Any;
}

/// The memory behind a column's values or behind a bitmap, for a writer that
/// hands it on: only [`Borrowed`](Self::Borrowed) memory has to be copied to
/// outlive the column.
pub enum Memory<'c, T> {
    /// The caller's slice.
    Borrowed(&'c [T]),
    /// A vector the column owns.
    Owned(Arc<Vec<T>>),
    /// Memory of another library.
    Shared(Arc<dyn SharedSlice<T>>),
}

impl<T> fmt::Debug for Memory<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Borrowed(_) => "Borrowed",
            Self::Owned(_) => "Owned",
            Self::Shared(_) => "Shared",
        })
    }
}

/// A slice borrowed from the caller, owned and shared by reference count, or
/// shared with its owner in another library.
pub(crate) enum Buf<'a, T> {
    Borrowed(&'a [T]),
    Owned(Arc<Vec<T>>),
    Shared(Arc<dyn SharedSlice<T>>),
}

impl<T> Buf<'_, T> {
    pub(crate) fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(values) => values,
            Self::Owned(values) => values,
            Self::Shared(values) => values.as_slice(),
        }
    }

    pub(crate) fn memory(&self) -> Memory<'_, T> {
        match self {
            Self::Borrowed(values) => Memory::Borrowed(values),
            Self::Owned(values) => Memory::Owned(Arc::clone(values)),
            Self::Shared(values) => Memory::Shared(Arc::clone(values)),
        }
    }
}

impl<T: Clone> Buf<'_, T> {
    /// The same values free of the borrow: copied when borrowed, shared
    /// otherwise.
    pub(crate) fn into_static(self) -> Buf<'static, T> {
        match self {
            Self::Borrowed(values) => Buf::Owned(Arc::new(values.to_vec())),
            Self::Owned(values) => Buf::Owned(values),
            Self::Shared(values) => Buf::Shared(values),
        }
    }
}

impl<T: Clone> Buf<'_, T> {
    /// The values as a vector: moved out when owned and not shared, copied
    /// otherwise.
    fn into_vec(self) -> Vec<T> {
        match self {
            Self::Borrowed(values) => values.to_vec(),
            Self::Owned(values) => {
                Arc::try_unwrap(values).unwrap_or_else(|shared| (*shared).clone())
            }
            Self::Shared(values) => values.as_slice().to_vec(),
        }
    }
}

impl<T> Clone for Buf<'_, T> {
    fn clone(&self) -> Self {
        match self {
            Self::Borrowed(values) => Self::Borrowed(values),
            Self::Owned(values) => Self::Owned(Arc::clone(values)),
            Self::Shared(values) => Self::Shared(Arc::clone(values)),
        }
    }
}

/// Validity bits from `offset` on, at least as many as the column has rows.
#[derive(Clone)]
pub(crate) struct Bitmap<'a> {
    bytes: Buf<'a, u8>,
    offset: usize,
}

impl<'a> Bitmap<'a> {
    /// The bits of `bytes` from bit `offset` on, checked to hold `len` bits.
    pub(crate) fn new(
        what: &'static str,
        bytes: Buf<'a, u8>,
        offset: usize,
        len: usize,
    ) -> Result<Self, InputError> {
        let end = offset.checked_add(len).ok_or(InputError::TooLarge {
            what,
            limit: (usize::MAX - len) as u64,
            found: offset as u64,
        })?;
        let needed = end.div_ceil(8);
        let found = bytes.as_slice().len();
        if found < needed {
            return Err(InputError::Length {
                what,
                expected: needed,
                found,
            });
        }
        Ok(Self { bytes, offset })
    }

    pub(crate) fn into_static(self) -> Bitmap<'static> {
        Bitmap {
            bytes: self.bytes.into_static(),
            offset: self.offset,
        }
    }

    pub(crate) fn memory(&self) -> (Memory<'_, u8>, usize) {
        (self.bytes.memory(), self.offset)
    }

    /// The bits of `flags`, packed into an owned bitmap.
    pub(crate) fn from_flags(flags: impl ExactSizeIterator<Item = bool>) -> Self {
        let mut bytes = vec![0_u8; flags.len().div_ceil(8)];
        for (i, flag) in flags.enumerate() {
            if flag {
                bytes[i / 8] |= 1 << (i % 8);
            }
        }
        Self {
            bytes: Buf::Owned(Arc::new(bytes)),
            offset: 0,
        }
    }

    pub(crate) fn is_set(&self, row: usize) -> bool {
        let bit = self.offset + row;
        self.bytes.as_slice()[bit / 8] >> (bit % 8) & 1 == 1
    }

    /// The bits of the rows from `row` on, that of `row` lowest, for as many
    /// rows as the bitmap has and at most 64; the bits above are not set.
    pub(crate) fn word(&self, row: usize) -> u64 {
        let start = self.offset + row;
        let bytes = self.bytes.as_slice().get(start / 8..).unwrap_or_default();
        let mut first = [0; 8];
        let read = bytes.len().min(8);
        first[..read].copy_from_slice(&bytes[..read]);
        let ninth = u64::from(bytes.get(8).copied().unwrap_or(0));
        let past = start % 8;
        u64::from_le_bytes(first) >> past | ninth << 1 << (63 - past)
    }

    /// The number of bits set among the first `len`.
    pub(crate) fn count_set(&self, len: usize) -> usize {
        count_set(self.bytes.as_slice(), self.offset, len)
    }

    pub(crate) fn parts(&self) -> (&[u8], usize) {
        (self.bytes.as_slice(), self.offset)
    }
}

/// A bitmap that another library owns, and the position of row 0's bit in it:
/// the validity [`Col::shared`] takes.
pub type SharedBits = (Arc<dyn SharedSlice<u8>>, usize);

/// Which of a column's rows have a value: no bitmap when every row does.
#[derive(Clone)]
pub(crate) struct Validity<'a> {
    bits: Option<Bitmap<'a>>,
    null_count: usize,
}

impl<'a> Validity<'a> {
    /// Every row has a value.
    pub(crate) const fn all() -> Self {
        Self {
            bits: None,
            null_count: 0,
        }
    }

    /// The validity of `len` rows read from Arrow's null buffer, `None` when
    /// the array has none. A bitmap with every bit set is dropped.
    pub(crate) fn from_arrow(
        bytes: Option<&'a [u8]>,
        offset: usize,
        len: usize,
    ) -> Result<Self, InputError> {
        let Some(bytes) = bytes else {
            return Ok(Self::all());
        };
        let bits = Bitmap::new("validity", Buf::Borrowed(bytes), offset, len)?;
        Ok(Self::from_bitmap(bits, len))
    }

    /// The validity of `len` rows read from a bitmap another library owns.
    pub(crate) fn shared(bits: Option<SharedBits>, len: usize) -> Result<Self, InputError> {
        let Some((bytes, offset)) = bits else {
            return Ok(Self::all());
        };
        let bits = Bitmap::new("validity", Buf::Shared(bytes), offset, len)?;
        Ok(Self::from_bitmap(bits, len))
    }

    pub(crate) fn into_static(self) -> Validity<'static> {
        Validity {
            bits: self.bits.map(Bitmap::into_static),
            null_count: self.null_count,
        }
    }

    pub(crate) fn memory(&self) -> Option<(Memory<'_, u8>, usize)> {
        self.bits.as_ref().map(Bitmap::memory)
    }

    /// The validity a bitmap of `len` rows gives.
    pub(crate) fn from_bitmap(bits: Bitmap<'a>, len: usize) -> Self {
        let null_count = len - bits.count_set(len);
        Self {
            bits: (null_count > 0).then_some(bits),
            null_count,
        }
    }

    /// The validity of rows whose flag is `true` where they have a value.
    pub(crate) fn from_flags(flags: impl ExactSizeIterator<Item = bool>) -> Self {
        let len = flags.len();
        Self::from_bitmap(Bitmap::from_flags(flags), len)
    }

    pub(crate) const fn null_count(&self) -> usize {
        self.null_count
    }

    /// Whether each row from `row` on has a value, as [`Bitmap::word`].
    pub(crate) fn word(&self, row: usize) -> u64 {
        self.bits.as_ref().map_or(u64::MAX, |bits| bits.word(row))
    }

    /// Whether `row` has a value; the caller checks `row` against the length.
    pub(crate) fn is_valid(&self, row: usize) -> bool {
        self.bits.as_ref().is_none_or(|bits| bits.is_set(row))
    }

    /// The first of `len` rows that is null.
    pub(crate) fn first_null(&self, len: usize) -> Option<usize> {
        let bits = self.bits.as_ref()?;
        (0..len).find(|&row| !bits.is_set(row))
    }

    pub(crate) fn parts(&self) -> Option<(&[u8], usize)> {
        self.bits.as_ref().map(Bitmap::parts)
    }
}

/// The number of bits set in `bytes` from bit `offset` for `len` bits; the
/// bytes hold them all.
fn count_set(bytes: &[u8], offset: usize, len: usize) -> usize {
    let end = offset + len;
    let first = offset.next_multiple_of(8).min(end);
    let bits = |from: usize, to: usize| {
        (from..to)
            .filter(|bit| bytes[bit / 8] >> (bit % 8) & 1 == 1)
            .count()
    };
    let last = first.max(end / 8 * 8);
    let whole: usize = bytes[first / 8..]
        .iter()
        .take((last - first) / 8)
        .map(|byte| byte.count_ones() as usize)
        .sum();
    bits(offset, first) + whole + bits(last, end)
}

impl<'a, T> Col<'a, T> {
    /// A column of `values` in which no row is null. Nothing is copied.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// let col = Col::new(&[3.0, 4.5]);
    /// assert_eq!(col.len(), 2);
    /// assert_eq!(col.null_count(), 0);
    /// ```
    #[must_use]
    pub const fn new(values: &'a [T]) -> Self {
        Self {
            values: Buf::Borrowed(values),
            validity: Validity::all(),
            len: values.len(),
        }
    }

    /// A column that owns `values`, in which no row is null. The vector is
    /// moved in, not copied, and clones of the column share it.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// let counts = Col::from_vec(vec![2_u32, 0, 1]);
    /// assert!(!counts.is_borrowed());
    /// assert_eq!(counts.clone().values(), [2, 0, 1]);
    /// ```
    #[must_use]
    pub fn from_vec(values: Vec<T>) -> Self {
        Self::owned_with(values, Validity::all())
    }

    /// A column over memory another library owns, with the nulls of a bitmap
    /// it owns, `None` when no row is null. Row `i` has a value where bit
    /// `offset + i` of the bitmap is set, `offset` being the bitmap's second
    /// part. Nothing is copied, and the column borrows nothing.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when the bitmap holds fewer bits than its
    /// offset and the values' length, and [`InputError::TooLarge`] when their
    /// sum overflows.
    pub fn shared(
        values: Arc<dyn SharedSlice<T>>,
        validity: Option<SharedBits>,
    ) -> Result<Self, InputError> {
        let len = values.as_slice().len();
        Ok(Self {
            values: Buf::Shared(values),
            validity: Validity::shared(validity, len)?,
            len,
        })
    }

    /// This column with the nulls of a bitmap another library owns, in place
    /// of its own, as [`shared`](Self::shared) takes it.
    ///
    /// # Errors
    ///
    /// As [`shared`](Self::shared).
    pub fn with_shared_validity(self, validity: Option<SharedBits>) -> Result<Self, InputError> {
        Ok(Self {
            validity: Validity::shared(validity, self.len)?,
            ..self
        })
    }

    pub(crate) fn from_parts(values: Buf<'a, T>, validity: Validity<'a>) -> Self {
        let len = values.as_slice().len();
        Self {
            values,
            validity,
            len,
        }
    }

    pub(crate) const fn validity_parts(&self) -> &Validity<'a> {
        &self.validity
    }

    /// A column that owns `values`, with the nulls of Arrow's validity
    /// bitmap: row `i` has a value where bit `offset + i` of `validity` is
    /// set. For values converted from another type whose nulls are kept as
    /// they are; the vector is moved in, and the bitmap borrowed.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// let widened: Vec<i32> = [3_i8, 0, 5].iter().map(|&v| i32::from(v)).collect();
    /// let col = Col::from_vec_with_validity(widened, Some(&[0b101_u8][..]), 0)?;
    /// assert_eq!(col.iter().collect::<Vec<_>>(), [Some(3), None, Some(5)]);
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when the bitmap holds fewer than `offset` and
    /// the values' length bits, and [`InputError::TooLarge`] when their sum
    /// overflows.
    pub fn from_vec_with_validity(
        values: Vec<T>,
        validity: Option<&'a [u8]>,
        offset: usize,
    ) -> Result<Self, InputError> {
        let validity = Validity::from_arrow(validity, offset, values.len())?;
        Ok(Self::owned_with(values, validity))
    }

    /// A column that owns `values`, with `validity`.
    pub(crate) fn owned_with(values: Vec<T>, validity: Validity<'a>) -> Self {
        Self {
            len: values.len(),
            values: Buf::Owned(Arc::new(values)),
            validity,
        }
    }

    pub(crate) fn into_buf(self) -> Buf<'a, T> {
        self.values
    }

    /// A column over an Arrow array's parts, checked once. Nothing is
    /// copied.
    ///
    /// `values` holds the column's `len` rows, as arrow-rs and polars give
    /// them with the array's offset already applied. `validity` is the null
    /// buffer, `None` when the array has none, and `offset` the position of
    /// row 0's bit in it, as arrow-rs's `NullBuffer::offset` and polars'
    /// `Bitmap::as_slice` give it. A bitmap longer than needed is accepted,
    /// as Arrow pads its buffers.
    ///
    /// ```
    /// use epistat_core::{Col, InputError};
    ///
    /// // The rows of a sliced array start at bit 3 of its null buffer.
    /// let values = [7_i32, 8, 9];
    /// let validity = [0b0010_1000_u8];
    /// let col = Col::from_arrow(&values, Some(&validity[..]), 3, 3)?;
    /// assert_eq!(col.iter().collect::<Vec<_>>(), [Some(7), None, Some(9)]);
    ///
    /// assert!(Col::from_arrow(&values, Some(&validity[..]), 6, 3).is_err());
    /// # Ok::<(), InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when `values` does not have `len` rows or the
    /// bitmap has fewer than `offset + len` bits, and
    /// [`InputError::TooLarge`] when `offset + len` overflows.
    pub fn from_arrow(
        values: &'a [T],
        validity: Option<&'a [u8]>,
        offset: usize,
        len: usize,
    ) -> Result<Self, InputError> {
        if values.len() != len {
            return Err(InputError::Length {
                what: "values",
                expected: len,
                found: values.len(),
            });
        }
        Ok(Self {
            values: Buf::Borrowed(values),
            validity: Validity::from_arrow(validity, offset, len)?,
            len,
        })
    }

    /// The number of rows.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the column has no rows.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The number of null rows, counted when the column was made.
    #[must_use]
    pub const fn null_count(&self) -> usize {
        self.validity.null_count()
    }

    /// The first null row, `None` when no row is null.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// assert_eq!(Col::from_options(&[Some(1), None, None]).first_null(), Some(1));
    /// assert_eq!(Col::new(&[1]).first_null(), None);
    /// ```
    #[must_use]
    pub fn first_null(&self) -> Option<usize> {
        self.validity.first_null(self.len())
    }

    /// Whether the values are borrowed from the caller's buffer rather than
    /// owned by the column.
    #[must_use]
    pub const fn is_borrowed(&self) -> bool {
        matches!(self.values, Buf::Borrowed(_))
    }

    /// Whether row `row` has a value.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        assert!(row < self.len, "row {row} of a column of {}", self.len);
        self.validity.is_valid(row)
    }

    /// Whether row `row` is null.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn is_null(&self, row: usize) -> bool {
        !self.is_valid(row)
    }

    /// The values, one per row. What a null row holds is unspecified: read
    /// [`validity`](Self::validity) or [`is_valid`](Self::is_valid) with it.
    #[must_use]
    pub fn values(&self) -> &[T] {
        self.values.as_slice()
    }

    /// The validity bitmap and the position of row 0's bit in it, `None`
    /// when no row is null. Row `i` has a value where bit `offset + i` is
    /// set, least significant bit first.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// let col = Col::from_options(&[Some(1_u32), None, Some(3)]);
    /// let (bits, offset) = col.validity().expect("a null row");
    /// assert_eq!((bits, offset), (&[0b101_u8][..], 0));
    /// assert_eq!(Col::new(&[1_u32]).validity(), None);
    /// ```
    #[must_use]
    pub fn validity(&self) -> Option<(&[u8], usize)> {
        self.validity.parts()
    }

    /// The memory behind the values, for a writer that hands it on.
    #[must_use]
    pub fn memory(&self) -> Memory<'_, T> {
        self.values.memory()
    }

    /// The memory behind the validity bitmap and the position of row 0's bit
    /// in it, `None` when no row is null.
    #[must_use]
    pub fn validity_memory(&self) -> Option<(Memory<'_, u8>, usize)> {
        self.validity.memory()
    }
}

impl<T: Clone> Col<'_, T> {
    /// The values as a vector, one per row, null rows holding what they
    /// hold. An owned column that no clone shares gives up its vector;
    /// any other column is copied.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// assert_eq!(Col::from_vec(vec![1.5, 2.0]).into_values(), [1.5, 2.0]);
    /// ```
    #[must_use]
    pub fn into_values(self) -> Vec<T> {
        self.values.into_vec()
    }

    /// The same column free of any borrow: borrowed values and bitmaps are
    /// copied, owned and shared ones kept.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// let kept: Col<'static, f64> = {
    ///     let local = vec![1.5, 2.0];
    ///     Col::new(&local).into_static()
    /// };
    /// assert_eq!(kept.values(), [1.5, 2.0]);
    /// ```
    #[must_use]
    pub fn into_static(self) -> Col<'static, T> {
        Col {
            values: self.values.into_static(),
            validity: self.validity.into_static(),
            len: self.len,
        }
    }
}

impl<'a, T: Copy> Col<'a, T> {
    /// A column of the same validity whose valid rows are `convert` of
    /// this column's, owned; a null row holds `U::default()`. The first
    /// error `convert` returns, in row order, is returned.
    pub(crate) fn try_convert<U: Default>(
        &self,
        mut convert: impl FnMut(usize, T) -> Result<U, InputError>,
    ) -> Result<Col<'a, U>, InputError> {
        let values = self
            .values()
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                if self.validity.is_valid(row) {
                    convert(row, value)
                } else {
                    Ok(U::default())
                }
            })
            .collect::<Result<Vec<U>, InputError>>()?;
        Ok(Col::owned_with(values, self.validity.clone()))
    }

    /// A column of the same validity whose valid rows are `convert` of
    /// this column's, owned; a null row holds `U::default()`.
    pub(crate) fn map_valid<U: Default>(&self, mut convert: impl FnMut(T) -> U) -> Col<'a, U> {
        let values = self
            .values()
            .iter()
            .enumerate()
            .map(|(row, &value)| {
                if self.validity.is_valid(row) {
                    convert(value)
                } else {
                    U::default()
                }
            })
            .collect();
        Col::owned_with(values, self.validity.clone())
    }

    /// The first valid row, in row order, for which `refuse` is true.
    pub(crate) fn find_valid(&self, mut refuse: impl FnMut(T) -> bool) -> Option<usize> {
        self.values()
            .iter()
            .enumerate()
            .find(|&(row, &value)| self.validity.is_valid(row) && refuse(value))
            .map(|(row, _)| row)
    }
}

impl<T: Copy> Col<'_, T> {
    /// The rows `rows`, in their order, copied into an owned column with
    /// their nulls. Every row must be below the length.
    pub(crate) fn take(&self, rows: &[usize]) -> Self {
        let values = self.values();
        let taken = rows.iter().map(|&row| values[row]).collect();
        let validity = if self.null_count() == 0 {
            Validity::all()
        } else {
            Validity::from_flags(rows.iter().map(|&row| self.validity.is_valid(row)))
        };
        Self::owned_with(taken, validity)
    }
}

impl<T: Copy> Col<'_, T> {
    /// Row `row`, `None` where it is null.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// let col = Col::from_options(&[Some(2.0), None]);
    /// assert_eq!(col.get(0), Some(2.0));
    /// assert_eq!(col.get(1), None);
    /// ```
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn get(&self, row: usize) -> Option<T> {
        self.is_valid(row).then(|| self.values.as_slice()[row])
    }

    /// The rows in order, each `None` where it is null.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// let col = Col::from_options(&[Some(1_i64), None, Some(3)]);
    /// let present: i64 = col.iter().flatten().sum();
    /// assert_eq!(present, 4);
    /// ```
    #[must_use]
    pub fn iter(&self) -> Iter<'_, T> {
        Iter {
            values: self.values.as_slice(),
            validity: self.validity.parts(),
            front: 0,
            back: self.len,
        }
    }
}

impl<'a, T> From<&'a [T]> for Col<'a, T> {
    fn from(values: &'a [T]) -> Self {
        Self::new(values)
    }
}

impl<'a, T> From<&'a Vec<T>> for Col<'a, T> {
    fn from(values: &'a Vec<T>) -> Self {
        Self::new(values)
    }
}

impl<'a, T, const N: usize> From<&'a [T; N]> for Col<'a, T> {
    fn from(values: &'a [T; N]) -> Self {
        Self::new(values)
    }
}

/// Moves the vector in, as [`Col::from_vec`].
impl<T> From<Vec<T>> for Col<'_, T> {
    fn from(values: Vec<T>) -> Self {
        Self::from_vec(values)
    }
}

impl<T: Copy + Default> Col<'_, T> {
    /// A column of `rows`, copied: the values into a vector, in which a null
    /// row holds `T::default()`, and the nulls into a bitmap. A caller with
    /// an Arrow column uses [`from_arrow`](Self::from_arrow), which copies
    /// nothing.
    ///
    /// ```
    /// use epistat_core::Col;
    ///
    /// let col = Col::from_options(&[Some(5_u32), None]);
    /// assert_eq!(col.null_count(), 1);
    /// assert_eq!(col.values(), [5, 0]);
    /// ```
    #[must_use]
    pub fn from_options(rows: &[Option<T>]) -> Self {
        let values: Vec<T> = rows.iter().map(|row| row.unwrap_or_default()).collect();
        Self::owned_with(
            values,
            Validity::from_flags(rows.iter().map(Option::is_some)),
        )
    }
}

/// Copies the rows, as [`Col::from_options`].
impl<T: Copy + Default> From<&[Option<T>]> for Col<'_, T> {
    fn from(rows: &[Option<T>]) -> Self {
        Self::from_options(rows)
    }
}

/// Copies the rows, as [`Col::from_options`].
impl<T: Copy + Default> From<&Vec<Option<T>>> for Col<'_, T> {
    fn from(rows: &Vec<Option<T>>) -> Self {
        Self::from_options(rows)
    }
}

/// Copies the rows, as [`Col::from_options`], so an array literal such as
/// `&[Some(1.0), None]` converts as a slice does.
///
/// ```
/// use epistat_core::Col;
///
/// fn nulls<'a>(column: impl Into<Col<'a, f64>>) -> usize {
///     column.into().null_count()
/// }
/// assert_eq!(nulls(&[Some(1.0), None, Some(3.0)]), 1);
/// assert_eq!(nulls(&[1.0, 2.0]), 0);
/// ```
impl<T: Copy + Default, const N: usize> From<&[Option<T>; N]> for Col<'_, T> {
    fn from(rows: &[Option<T>; N]) -> Self {
        Self::from_options(rows)
    }
}

/// Collects plain values into an owned column in which no row is null.
///
/// ```
/// use epistat_core::Col;
///
/// let doubled: Col<f64> = [1.0, 2.5].iter().map(|x| 2.0 * x).collect();
/// assert_eq!(doubled.values(), [2.0, 5.0]);
/// ```
impl<T> FromIterator<T> for Col<'_, T> {
    fn from_iter<I: IntoIterator<Item = T>>(rows: I) -> Self {
        Self::from_vec(rows.into_iter().collect())
    }
}

/// Collects options into an owned column, a null where a row is `None`. A
/// null row holds `T::default()` among the values.
///
/// ```
/// use epistat_core::Col;
///
/// let col: Col<i64> = [Some(4), None].into_iter().collect();
/// assert_eq!(col.null_count(), 1);
/// ```
impl<T: Default> FromIterator<Option<T>> for Col<'_, T> {
    fn from_iter<I: IntoIterator<Item = Option<T>>>(rows: I) -> Self {
        let rows = rows.into_iter();
        let mut bits = BitsBuilder::with_capacity(rows.size_hint().0);
        let values: Vec<T> = rows
            .map(|row| {
                bits.push(row.is_some());
                row.unwrap_or_default()
            })
            .collect();
        Self::owned_with(values, bits.finish())
    }
}

/// Flags pushed one at a time into a bitmap, allocated once a flag that is
/// not set has been pushed.
pub(crate) struct BitsBuilder {
    /// The flags of whole words, empty while all of them are set.
    bytes: Vec<u8>,
    capacity: usize,
    /// The flags after the last whole word.
    word: u64,
    len: usize,
    set: usize,
}

impl BitsBuilder {
    pub(crate) const fn with_capacity(rows: usize) -> Self {
        Self {
            bytes: Vec::new(),
            capacity: rows,
            word: 0,
            len: 0,
            set: 0,
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, set: bool) {
        self.word |= u64::from(set) << (self.len % 64);
        self.len += 1;
        if self.len.is_multiple_of(64) {
            self.end_word();
        }
    }

    /// Puts the word away after its last flag.
    fn end_word(&mut self) {
        let before = self.len - 64;
        self.set += self.word.count_ones() as usize;
        if self.bytes.is_empty() && self.set < self.len {
            self.bytes
                .reserve(self.capacity.max(self.len).div_ceil(64) * 8);
            self.bytes.resize(before / 8, 0xff);
        }
        if self.set < self.len {
            self.bytes.extend_from_slice(&self.word.to_le_bytes());
        }
        self.word = 0;
    }

    /// The flags in bytes, and how many are not set.
    fn into_bytes(mut self) -> (Vec<u8>, usize) {
        let rest = self.len % 64;
        self.set += self.word.count_ones() as usize;
        if self.bytes.is_empty() {
            self.bytes.reserve_exact(self.len.div_ceil(8));
            self.bytes.resize((self.len - rest) / 8, 0xff);
        }
        let last = self.word.to_le_bytes();
        self.bytes.extend_from_slice(&last[..rest.div_ceil(8)]);
        (self.bytes, self.len - self.set)
    }

    /// The flags as a bitmap, and their number.
    pub(crate) fn into_bitmap<'a>(self) -> (Bitmap<'a>, usize) {
        let len = self.len;
        let (bytes, _) = self.into_bytes();
        let bitmap = Bitmap {
            bytes: Buf::Owned(Arc::new(bytes)),
            offset: 0,
        };
        (bitmap, len)
    }

    pub(crate) fn finish<'a>(self) -> Validity<'a> {
        if self.set + self.word.count_ones() as usize == self.len {
            return Validity::all();
        }
        let (bytes, null_count) = self.into_bytes();
        Validity {
            bits: Some(Bitmap {
                bytes: Buf::Owned(Arc::new(bytes)),
                offset: 0,
            }),
            null_count,
        }
    }
}

impl<T> Clone for Col<'_, T> {
    fn clone(&self) -> Self {
        Self {
            values: self.values.clone(),
            validity: self.validity.clone(),
            len: self.len,
        }
    }
}

impl<T> fmt::Debug for Col<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Col")
            .field("len", &self.len())
            .field("null_count", &self.null_count())
            .finish_non_exhaustive()
    }
}

/// Two columns are equal when they have the same rows, whatever their null
/// rows hold among the values and however their bitmaps are offset.
impl<T: Copy + PartialEq> PartialEq for Col<'_, T> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

impl<'c, T: Copy> IntoIterator for &'c Col<'_, T> {
    type Item = Option<T>;
    type IntoIter = Iter<'c, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// The rows of a [`Col`] in order, from [`Col::iter`].
#[derive(Clone, Debug)]
pub struct Iter<'c, T> {
    values: &'c [T],
    validity: Option<(&'c [u8], usize)>,
    front: usize,
    back: usize,
}

impl<T: Copy> Iter<'_, T> {
    fn row(&self, row: usize) -> Option<T> {
        let valid = self.validity.is_none_or(|(bytes, offset)| {
            let bit = offset + row;
            bytes[bit / 8] >> (bit % 8) & 1 == 1
        });
        valid.then(|| self.values[row])
    }
}

impl<T: Copy> Iterator for Iter<'_, T> {
    type Item = Option<T>;

    fn next(&mut self) -> Option<Self::Item> {
        (self.front < self.back).then(|| {
            self.front += 1;
            self.row(self.front - 1)
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.back - self.front;
        (left, Some(left))
    }
}

impl<T: Copy> DoubleEndedIterator for Iter<'_, T> {
    fn next_back(&mut self) -> Option<Self::Item> {
        (self.front < self.back).then(|| {
            self.back -= 1;
            self.row(self.back)
        })
    }
}

impl<T: Copy> ExactSizeIterator for Iter<'_, T> {}

impl<T: Copy> FusedIterator for Iter<'_, T> {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::column::{BoolCol, TextCol};

    #[test]
    fn bits_are_counted_across_byte_edges() {
        let bytes = [0b1111_0000_u8, 0b1111_1111, 0b0000_0001];
        assert_eq!(count_set(&bytes, 0, 24), 13);
        assert_eq!(count_set(&bytes, 3, 7), 6);
        assert_eq!(count_set(&bytes, 4, 13), 13);
        assert_eq!(count_set(&bytes, 9, 0), 0);
        for offset in 0..24 {
            for len in 0..=24 - offset {
                let slow = (offset..offset + len)
                    .filter(|bit| bytes[bit / 8] >> (bit % 8) & 1 == 1)
                    .count();
                assert_eq!(count_set(&bytes, offset, len), slow, "{offset} {len}");
            }
        }
    }

    #[test]
    fn arrow_parts_read_as_their_options() {
        let rows = [
            Some(1_i64),
            None,
            Some(3),
            Some(4),
            None,
            None,
            Some(7),
            None,
            Some(9),
        ];
        let copied = Col::from_options(&rows[..]);
        let (bits, offset) = copied.validity().unwrap();
        assert_eq!(offset, 0);
        let values: Vec<i64> = rows.iter().map(|r| r.unwrap_or(-1)).collect();
        let lent = Col::from_arrow(&values, Some(bits), 0, rows.len()).unwrap();
        assert_eq!(lent, copied);
        assert_eq!(lent.null_count(), 4);
        assert_eq!(lent.iter().collect::<Vec<_>>(), rows);
        assert_eq!(
            lent.iter().rev().collect::<Vec<_>>(),
            rows.iter().rev().copied().collect::<Vec<_>>()
        );
        assert_eq!(lent.iter().len(), rows.len());
    }

    #[test]
    fn a_shifted_bitmap_reads_from_its_offset() {
        // Rows 0..3 are bits 5, 6 and 7 of the first byte, row 3 bit 0 of
        // the second.
        let bytes = [0b1010_0000_u8, 0b0000_0001];
        let col = Col::from_arrow(&[1, 2, 3, 4], Some(&bytes[..]), 5, 4).unwrap();
        assert_eq!(
            col.iter().collect::<Vec<_>>(),
            [Some(1), None, Some(3), Some(4)]
        );
    }

    #[test]
    fn flags_and_text_are_iterated_as_they_are_read() {
        let bytes: Vec<u8> = (0..40_u8).map(|byte| byte.wrapping_mul(151)).collect();
        let bits = |offset: usize, row: usize| {
            let bit = offset + row;
            bytes[bit / 8] >> (bit % 8) & 1 == 1
        };
        let text = "abcdefghij".repeat(20);
        let ends: Vec<i32> = (0..=200).collect();
        for (offset, nulls, len) in [(0, 0, 200), (3, 0, 64), (5, 9, 200), (7, 1, 65), (0, 2, 0)] {
            let flags = BoolCol::from_arrow(&bytes, offset, Some(&bytes), nulls, len).unwrap();
            let expected: Vec<Option<bool>> = (0..len)
                .map(|row| bits(nulls, row).then(|| bits(offset, row)))
                .collect();
            let of_bytes = BoolCol::from(&expected[..]);
            for flags in [flags, of_bytes] {
                assert_eq!(flags.iter().collect::<Vec<_>>(), expected);
                let one_by_one: Vec<_> = (0..len).map(|row| flags.get(row)).collect();
                assert_eq!(one_by_one, expected);
                let of_true = expected.iter().filter(|&&flag| flag == Some(true));
                assert_eq!(flags.count_true(), of_true.count());
            }
            let letters =
                TextCol::from_arrow(&ends[..=len], text.as_bytes(), Some(&bytes), nulls).unwrap();
            assert_eq!(letters.iter().len(), len);
            assert!(letters.iter().eq((0..len).map(|row| letters.get(row))));
            assert!(
                letters
                    .iter()
                    .skip(70)
                    .eq((70..len).map(|row| letters.get(row)))
            );
        }
    }

    #[test]
    fn collected_options_have_the_bitmap_of_the_flags() {
        for len in (0..40_usize).chain([63, 64, 65, 127, 128, 200]) {
            for first in 0..=len {
                let rows: Vec<Option<usize>> = (0..len)
                    .map(|row| (row < first || !row.is_multiple_of(3)).then_some(row))
                    .collect();
                let collected: Col<usize> = rows.iter().copied().collect();
                assert_eq!(collected.iter().collect::<Vec<_>>(), rows, "{len} {first}");
                let copied = Col::from_options(&rows);
                assert_eq!(collected.null_count(), copied.null_count());
                assert_eq!(collected.validity(), copied.validity(), "{len} {first}");
            }
        }
    }

    struct Foreign<T>(Box<[T]>);

    impl<T: Send + Sync + 'static> SharedSlice<T> for Foreign<T> {
        fn as_slice(&self) -> &[T] {
            &self.0
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    #[test]
    fn a_shared_column_reads_the_memory_of_its_owner_and_gives_it_back() {
        let owner = Foreign::<i32>(Box::new([1, 2, 3, 4]));
        let address = owner.0.as_ptr();
        let bits: SharedBits = (Arc::new(Foreign::<u8>(Box::new([0b0001_1010]))), 1);
        let col = Col::shared(Arc::new(owner), Some(bits)).unwrap();
        assert_eq!(
            col.iter().collect::<Vec<_>>(),
            [Some(1), None, Some(3), Some(4)]
        );
        assert_eq!((col.get(1), col.get(2)), (None, Some(3)));
        assert_eq!(col.first_null(), Some(1));
        let kept = std::thread::spawn({
            let col = col.clone();
            move || col.into_static()
        })
        .join()
        .unwrap();
        assert_eq!(kept.values().as_ptr(), address);
        let Memory::Shared(owner) = kept.memory() else {
            panic!("{:?}", kept.memory());
        };
        assert!(owner.as_any().is::<Foreign<i32>>());
        let short: SharedBits = (Arc::new(Foreign::<u8>(Box::new([0xff]))), 6);
        assert!(kept.with_shared_validity(Some(short)).is_err());
    }

    #[test]
    fn a_full_bitmap_is_dropped() {
        let col = Col::from_arrow(&[1, 2], Some(&[0b11][..]), 0, 2).unwrap();
        assert_eq!(col.validity(), None);
        assert_eq!(Col::from_options(&[Some(1), Some(2)]).validity(), None);
        assert_eq!(col, Col::new(&[1, 2]));
    }

    #[test]
    fn short_or_mismatched_parts_are_refused() {
        assert_eq!(
            Col::from_arrow(&[1, 2, 3], None, 0, 2),
            Err(InputError::Length {
                what: "values",
                expected: 2,
                found: 3
            })
        );
        assert_eq!(
            Col::from_arrow(&[0_u8; 9], Some(&[0xff][..]), 0, 9),
            Err(InputError::Length {
                what: "validity",
                expected: 2,
                found: 1
            })
        );
        assert!(matches!(
            Col::from_arrow(&[0_u8; 2], Some(&[0xff][..]), usize::MAX, 2),
            Err(InputError::TooLarge { .. })
        ));
    }

    #[test]
    #[should_panic(expected = "row 2 of a column of 2")]
    fn a_row_past_the_end_panics() {
        let _ = Col::from_options(&[Some(1), None]).get(2);
    }

    #[test]
    fn a_parameter_of_type_col_takes_either_slice() {
        fn total(col: impl Into<Col<'static, i64>>) -> i64 {
            col.into().iter().flatten().sum()
        }
        const PLAIN: [i64; 2] = [1, 2];
        assert_eq!(total(&PLAIN[..]), 3);
        assert_eq!(total(&[Some(1), None, Some(4)][..]), 5);
        assert_eq!(total(&vec![Some(2), None]), 2);
    }

    #[test]
    fn an_empty_column_has_no_rows() {
        let col = Col::<f64>::new(&[]);
        assert!(col.is_empty());
        assert_eq!(col.iter().next(), None);
        let empty: [Option<f64>; 0] = [];
        assert!(Col::from_options(&empty[..]).is_empty());
    }
}
