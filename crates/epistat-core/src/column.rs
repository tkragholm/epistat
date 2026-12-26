//! The kinds of column a [`Table`](crate::Table) holds.
//!
//! Each kind is one that Arrow, polars and R lend without a copy, and each
//! carries a validity as [`Col`] does:
//!
//! | kind | holds | lent by |
//! |---|---|---|
//! | `F64`, `I32`, `I64`, `U32`, `U64` | numbers, as [`Col`] | slices, Arrow primitive arrays |
//! | [`BoolCol`] | `true` or `false` | `&[bool]`, Arrow's bit-packed booleans |
//! | [`TextCol`] | UTF-8 text | `&[String]`, `&[&str]`, Arrow's offsets and bytes or string views |
//! | [`FactorCol`] | codes into a list of distinct labels | an R factor, a polars categorical, an Arrow dictionary |
//! | [`DateCol`] | day counts with a named [`Epoch`], or [`Day`]s | Unix days, SAS days, Arrow's `Date32`, `&[Day]` |
//!
//! A column made from parts that could be inconsistent, such as Arrow's
//! offsets or a factor's codes, is checked once when it is made, so reading
//! it later cannot fail.
//!
//! Every kind can also share memory another library allocated, through
//! [`SharedSlice`](crate::SharedSlice) and [`SharedText`]; such a column
//! borrows nothing. [`Column::into_static`] frees any other column of its
//! borrows, and copies only what is borrowed.

use core::any::Any;
use core::fmt;
use std::sync::Arc;

use crate::check::InputError;
use crate::col::{Bitmap, BitsBuilder, Buf, Col, Memory, SharedBits, Validity};
use crate::day::{Day, Epoch};
pub use crate::packed::{PackedOffsets, PackedText};

/// The kind of a column, as an error names it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ColumnKind {
    /// 64-bit floating point.
    F64,
    /// 32-bit signed integers.
    I32,
    /// 64-bit signed integers.
    I64,
    /// 32-bit unsigned integers.
    U32,
    /// 64-bit unsigned integers.
    U64,
    /// Booleans.
    Bool,
    /// Text.
    Text,
    /// Codes into a list of labels.
    Factor,
    /// Day counts with an epoch.
    Date,
}

impl ColumnKind {
    /// The kind as a lower-case word, such as `"f64"` or `"text"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::F64 => "f64",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Bool => "bool",
            Self::Text => "text",
            Self::Factor => "factor",
            Self::Date => "date",
        }
    }
}

impl fmt::Display for ColumnKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One column of a [`Table`](crate::Table).
///
/// A clone shares the column's buffers, borrowed or owned, and copies none.
///
/// Two columns are equal when they are of one kind and have the same rows,
/// however their buffers hold them. Values are compared as `==` compares
/// them, so a column with a NaN is not equal to itself, and a null is equal
/// to a null.
///
/// ```
/// use epistat_core::IntoColumn;
///
/// let doses = vec![Some(1.0), None].into_column();
/// assert_eq!(doses, vec![Some(1.0), None].into_column());
/// assert_ne!(doses, vec![Some(1_i64), None].into_column());
/// let undefined = vec![f64::NAN].into_column();
/// assert_ne!(undefined, undefined.clone());
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub enum Column<'a> {
    /// 64-bit floating point.
    F64(Col<'a, f64>),
    /// 32-bit signed integers.
    I32(Col<'a, i32>),
    /// 64-bit signed integers.
    I64(Col<'a, i64>),
    /// 32-bit unsigned integers.
    U32(Col<'a, u32>),
    /// 64-bit unsigned integers.
    U64(Col<'a, u64>),
    /// Booleans.
    Bool(BoolCol<'a>),
    /// Text.
    Text(TextCol<'a>),
    /// Codes into a list of labels.
    Factor(FactorCol<'a>),
    /// Day counts with an epoch.
    Date(DateCol<'a>),
}

impl Column<'_> {
    /// The rows `rows`, in their order, copied into an owned column with
    /// their nulls. A factor's levels are shared, not copied. Every row must
    /// be below the length.
    pub(crate) fn take(&self, rows: &[usize]) -> Self {
        match self {
            Self::F64(col) => Self::F64(col.take(rows)),
            Self::I32(col) => Self::I32(col.take(rows)),
            Self::I64(col) => Self::I64(col.take(rows)),
            Self::U32(col) => Self::U32(col.take(rows)),
            Self::U64(col) => Self::U64(col.take(rows)),
            Self::Bool(col) => Self::Bool(col.take(rows)),
            Self::Text(col) => Self::Text(col.take(rows)),
            Self::Factor(col) => Self::Factor(col.take(rows)),
            Self::Date(col) => Self::Date(col.take(rows)),
        }
    }

    /// The same column free of any borrow: borrowed memory is copied, owned
    /// and shared memory kept.
    #[must_use]
    pub fn into_static(self) -> Column<'static> {
        match self {
            Self::F64(col) => Column::F64(col.into_static()),
            Self::I32(col) => Column::I32(col.into_static()),
            Self::I64(col) => Column::I64(col.into_static()),
            Self::U32(col) => Column::U32(col.into_static()),
            Self::U64(col) => Column::U64(col.into_static()),
            Self::Bool(col) => Column::Bool(col.into_static()),
            Self::Text(col) => Column::Text(col.into_static()),
            Self::Factor(col) => Column::Factor(col.into_static()),
            Self::Date(col) => Column::Date(col.into_static()),
        }
    }

    /// The kind of the column.
    #[must_use]
    pub const fn kind(&self) -> ColumnKind {
        match self {
            Self::F64(_) => ColumnKind::F64,
            Self::I32(_) => ColumnKind::I32,
            Self::I64(_) => ColumnKind::I64,
            Self::U32(_) => ColumnKind::U32,
            Self::U64(_) => ColumnKind::U64,
            Self::Bool(_) => ColumnKind::Bool,
            Self::Text(_) => ColumnKind::Text,
            Self::Factor(_) => ColumnKind::Factor,
            Self::Date(_) => ColumnKind::Date,
        }
    }

    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(col) => col.len(),
            Self::I32(col) => col.len(),
            Self::I64(col) => col.len(),
            Self::U32(col) => col.len(),
            Self::U64(col) => col.len(),
            Self::Bool(col) => col.len(),
            Self::Text(col) => col.len(),
            Self::Factor(col) => col.len(),
            Self::Date(col) => col.len(),
        }
    }

    /// Whether the column has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of null rows.
    #[must_use]
    pub fn null_count(&self) -> usize {
        match self {
            Self::F64(col) => col.null_count(),
            Self::I32(col) => col.null_count(),
            Self::I64(col) => col.null_count(),
            Self::U32(col) => col.null_count(),
            Self::U64(col) => col.null_count(),
            Self::Bool(col) => col.null_count(),
            Self::Text(col) => col.null_count(),
            Self::Factor(col) => col.null_count(),
            Self::Date(col) => col.null_count(),
        }
    }

    /// The first null row, `None` when no row is null.
    #[must_use]
    pub fn first_null(&self) -> Option<usize> {
        match self {
            Self::F64(col) => col.first_null(),
            Self::I32(col) => col.first_null(),
            Self::I64(col) => col.first_null(),
            Self::U32(col) => col.first_null(),
            Self::U64(col) => col.first_null(),
            Self::Bool(col) => col.first_null(),
            Self::Text(col) => col.first_null(),
            Self::Factor(col) => col.first_null(),
            Self::Date(col) => col.first_null(),
        }
    }

    /// Whether row `row` has a value.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        match self {
            Self::F64(col) => col.is_valid(row),
            Self::I32(col) => col.is_valid(row),
            Self::I64(col) => col.is_valid(row),
            Self::U32(col) => col.is_valid(row),
            Self::U64(col) => col.is_valid(row),
            Self::Bool(col) => col.is_valid(row),
            Self::Text(col) => col.is_valid(row),
            Self::Factor(col) => col.is_valid(row),
            Self::Date(col) => col.is_valid(row),
        }
    }
}

macro_rules! column_from {
    ($($from:ty => $variant:ident),* $(,)?) => {
        $(
            impl<'a> From<$from> for Column<'a> {
                fn from(col: $from) -> Self {
                    Self::$variant(col)
                }
            }
        )*
    };
}

column_from! {
    Col<'a, f64> => F64,
    Col<'a, i32> => I32,
    Col<'a, i64> => I64,
    Col<'a, u32> => U32,
    Col<'a, u64> => U64,
    BoolCol<'a> => Bool,
    TextCol<'a> => Text,
    FactorCol<'a> => Factor,
    DateCol<'a> => Date,
}

fn row_assert(row: usize, len: usize) {
    assert!(row < len, "row {row} of a column of {len}");
}

// ---------------------------------------------------------------------------
// Booleans

/// A column of booleans: one byte a row, as `&[bool]` holds them, or one bit
/// a row, as Arrow packs them.
///
/// ```
/// use epistat_core::column::BoolCol;
///
/// let treated = BoolCol::new(&[true, false, true]);
/// assert_eq!(treated.get(2), Some(true));
///
/// // Arrow's bits for rows 0 to 3, least significant bit first.
/// let bits = [0b0000_0101_u8];
/// let col = BoolCol::from_arrow(&bits, 0, None, 0, 4)?;
/// assert_eq!(col.iter().collect::<Vec<_>>(), [Some(true), Some(false), Some(true), Some(false)]);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Clone)]
pub struct BoolCol<'a> {
    values: Bools<'a>,
    validity: Validity<'a>,
    len: usize,
}

#[derive(Clone)]
enum Bools<'a> {
    Bytes(Buf<'a, bool>),
    Bits(Bitmap<'a>),
}

impl<'a> BoolCol<'a> {
    /// A column of `values` with no null row. Nothing is copied.
    #[must_use]
    pub const fn new(values: &'a [bool]) -> Self {
        Self {
            values: Bools::Bytes(Buf::Borrowed(values)),
            validity: Validity::all(),
            len: values.len(),
        }
    }

    /// A column of the rows of `col`, with its nulls. Nothing is copied.
    #[must_use]
    pub fn from_col(col: Col<'a, bool>) -> Self {
        let len = col.len();
        let validity = col.validity_parts().clone();
        Self {
            values: Bools::Bytes(col.into_buf()),
            validity,
            len,
        }
    }

    /// A column of `rows`, copied, nulls where a row is `None`.
    #[must_use]
    pub fn from_options(rows: &[Option<bool>]) -> Self {
        Self::from_col(Col::from_options(rows))
    }

    /// A column over Arrow's bit-packed values: row `i` is bit
    /// `values_offset + i` of `values`, and has a value where bit
    /// `validity_offset + i` of `validity` is set. Nothing is copied.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when either bitmap holds fewer than its offset
    /// and `len` bits, and [`InputError::TooLarge`] when an offset and `len`
    /// overflow.
    pub fn from_arrow(
        values: &'a [u8],
        values_offset: usize,
        validity: Option<&'a [u8]>,
        validity_offset: usize,
        len: usize,
    ) -> Result<Self, InputError> {
        Ok(Self {
            values: Bools::Bits(Bitmap::new(
                "values",
                Buf::Borrowed(values),
                values_offset,
                len,
            )?),
            validity: Validity::from_arrow(validity, validity_offset, len)?,
            len,
        })
    }

    /// A column of `len` rows over bitmaps another library owns: row `i` is
    /// bit `i` of `values`, counted from its offset, and has a value where
    /// the bit of `validity` is set. Nothing is copied.
    ///
    /// # Errors
    ///
    /// As [`from_arrow`](Self::from_arrow).
    pub fn shared(
        values: SharedBits,
        validity: Option<SharedBits>,
        len: usize,
    ) -> Result<Self, InputError> {
        let (bytes, offset) = values;
        Ok(Self {
            values: Bools::Bits(Bitmap::new("values", Buf::Shared(bytes), offset, len)?),
            validity: Validity::shared(validity, len)?,
            len,
        })
    }

    /// The memory behind the values and the position of row 0's bit in it,
    /// when the column holds one bit a row, `None` when it holds bytes.
    #[must_use]
    pub fn bits_memory(&self) -> Option<(Memory<'_, u8>, usize)> {
        match &self.values {
            Bools::Bytes(_) => None,
            Bools::Bits(bits) => Some(bits.memory()),
        }
    }

    /// The memory behind the validity bitmap and the position of row 0's bit
    /// in it, `None` when no row is null.
    #[must_use]
    pub fn validity_memory(&self) -> Option<(Memory<'_, u8>, usize)> {
        self.validity.memory()
    }

    /// The same column free of any borrow, as [`Col::into_static`].
    #[must_use]
    pub fn into_static(self) -> BoolCol<'static> {
        BoolCol {
            values: match self.values {
                Bools::Bytes(values) => Bools::Bytes(values.into_static()),
                Bools::Bits(bits) => Bools::Bits(bits.into_static()),
            },
            validity: self.validity.into_static(),
            len: self.len,
        }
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

    /// The number of null rows.
    #[must_use]
    pub const fn null_count(&self) -> usize {
        self.validity.null_count()
    }

    /// The first null row, `None` when no row is null.
    #[must_use]
    pub fn first_null(&self) -> Option<usize> {
        self.validity.first_null(self.len)
    }

    /// Whether row `row` has a value.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        row_assert(row, self.len);
        self.validity.is_valid(row)
    }

    /// The value of row `row` whether or not it is null; what a null row
    /// holds is unspecified.
    fn raw(&self, row: usize) -> bool {
        match &self.values {
            Bools::Bytes(values) => values.as_slice()[row],
            Bools::Bits(bits) => bits.is_set(row),
        }
    }

    /// Whether row `row` is true: `false` where it is false or null, as a
    /// condition drops a row it does not hold for.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn is_true(&self, row: usize) -> bool {
        self.is_valid(row) && self.raw(row)
    }

    /// Row `row`, `None` where it is null.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn get(&self, row: usize) -> Option<bool> {
        self.is_valid(row).then(|| self.raw(row))
    }

    /// The rows in order, each `None` where it is null.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<bool>> + '_ {
        let (mut values, mut valid) = (0, 0);
        (0..self.len).map(move |row| {
            if row % 64 == 0 {
                (values, valid) = (self.word(row), self.validity.word(row));
            }
            let at = row % 64;
            (valid >> at & 1 == 1).then_some(values >> at & 1 == 1)
        })
    }

    /// The number of rows that are true.
    ///
    /// ```
    /// use epistat_core::BoolCol;
    ///
    /// let col: BoolCol = [Some(true), None, Some(false)].into_iter().collect();
    /// assert_eq!(col.count_true(), 1);
    /// ```
    #[must_use]
    pub fn count_true(&self) -> usize {
        (0..self.len)
            .step_by(64)
            .map(|row| {
                let past = (row + 64).saturating_sub(self.len);
                let word = self.word(row) & self.validity.word(row) & (u64::MAX >> past);
                word.count_ones() as usize
            })
            .sum()
    }

    /// The values of the rows from `row` on whether or not they are null, as
    /// [`Bitmap::word`].
    fn word(&self, row: usize) -> u64 {
        match &self.values {
            Bools::Bytes(values) => {
                let rows = values.as_slice()[row..].iter().take(64).enumerate();
                rows.fold(0, |word, (at, &value)| word | u64::from(value) << at)
            }
            Bools::Bits(bits) => bits.word(row),
        }
    }

    /// The rows `rows`, in their order, copied with their nulls.
    fn take(&self, rows: &[usize]) -> Self {
        let values: Vec<bool> = rows.iter().map(|&row| self.raw(row)).collect();
        let validity = if self.validity.null_count() == 0 {
            Validity::all()
        } else {
            Validity::from_flags(rows.iter().map(|&row| self.validity.is_valid(row)))
        };
        Self {
            values: Bools::Bytes(Buf::Owned(Arc::new(values))),
            validity,
            len: rows.len(),
        }
    }

    /// The column as one byte a row, with its nulls: borrowed when it holds
    /// bytes, unpacked once when it holds Arrow's bits.
    #[must_use]
    pub fn to_col(&self) -> Col<'a, bool> {
        match &self.values {
            Bools::Bytes(values) => Col::from_parts(values.clone(), self.validity.clone()),
            Bools::Bits(bits) => {
                let values: Vec<bool> = (0..self.len).map(|row| bits.is_set(row)).collect();
                Col::from_parts(Buf::Owned(Arc::new(values)), self.validity.clone())
            }
        }
    }
}

/// Two columns are equal when they have the same rows, whether each holds
/// bytes or bits.
impl PartialEq for BoolCol<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

impl<'a> From<&'a [bool]> for BoolCol<'a> {
    fn from(values: &'a [bool]) -> Self {
        Self::new(values)
    }
}

impl<'a> From<&'a Vec<bool>> for BoolCol<'a> {
    fn from(values: &'a Vec<bool>) -> Self {
        Self::new(values)
    }
}

impl<'a, const N: usize> From<&'a [bool; N]> for BoolCol<'a> {
    fn from(values: &'a [bool; N]) -> Self {
        Self::new(values)
    }
}

/// Collects flags into one bit a row.
impl FromIterator<bool> for BoolCol<'_> {
    fn from_iter<I: IntoIterator<Item = bool>>(rows: I) -> Self {
        let rows = rows.into_iter();
        let mut bits = BitsBuilder::with_capacity(rows.size_hint().0);
        rows.for_each(|row| bits.push(row));
        let (values, len) = bits.into_bitmap();
        Self {
            values: Bools::Bits(values),
            validity: Validity::all(),
            len,
        }
    }
}

/// Collects flags into one bit a row, a null where a row is `None`.
///
/// ```
/// use epistat_core::BoolCol;
///
/// let col: BoolCol = [Some(true), None, Some(false)].into_iter().collect();
/// assert_eq!((col.get(0), col.get(1), col.get(2)), (Some(true), None, Some(false)));
/// ```
impl FromIterator<Option<bool>> for BoolCol<'_> {
    fn from_iter<I: IntoIterator<Item = Option<bool>>>(rows: I) -> Self {
        let rows = rows.into_iter();
        let mut bits = BitsBuilder::with_capacity(rows.size_hint().0);
        let mut valid = BitsBuilder::with_capacity(rows.size_hint().0);
        rows.for_each(|row| {
            bits.push(row == Some(true));
            valid.push(row.is_some());
        });
        let (values, len) = bits.into_bitmap();
        Self {
            values: Bools::Bits(values),
            validity: valid.finish(),
            len,
        }
    }
}

impl From<Vec<bool>> for BoolCol<'_> {
    fn from(values: Vec<bool>) -> Self {
        Self::from_col(Col::from_vec(values))
    }
}

impl<'a> From<Col<'a, bool>> for BoolCol<'a> {
    fn from(col: Col<'a, bool>) -> Self {
        Self::from_col(col)
    }
}

impl From<&[Option<bool>]> for BoolCol<'_> {
    fn from(rows: &[Option<bool>]) -> Self {
        Self::from_options(rows)
    }
}

impl<const N: usize> From<&[Option<bool>; N]> for BoolCol<'_> {
    fn from(rows: &[Option<bool>; N]) -> Self {
        Self::from_options(rows)
    }
}

impl fmt::Debug for BoolCol<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoolCol")
            .field("len", &self.len)
            .field("null_count", &self.null_count())
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Text

/// A column of UTF-8 text.
///
/// It borrows `&[String]`, `&[&str]`, Arrow's offsets and bytes (`Utf8`,
/// `LargeUtf8`) or Arrow's string views (`Utf8View`). Text it owns lies in
/// one string with an offset per row ([`PackedText`]), so a column of short
/// ids takes their bytes and four more a row. Text another library owns is
/// shared through [`SharedText`]. Arrow's parts are checked when the column
/// is made: offsets in order and within the bytes, and every value UTF-8.
///
/// ```
/// use epistat_core::column::TextCol;
///
/// let sex = ["F", "M", "F"];
/// let col = TextCol::from(&sex);
/// assert_eq!(col.get(1), Some("M"));
///
/// // Arrow's parts: row i is bytes[offsets[i]..offsets[i + 1]].
/// let col = TextCol::from_arrow(&[0, 1, 1, 4], b"aDK1", None, 0)?;
/// assert_eq!(col.iter().collect::<Vec<_>>(), [Some("a"), Some(""), Some("DK1")]);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Clone)]
pub struct TextCol<'a> {
    text: Text<'a>,
    validity: Validity<'a>,
    len: usize,
}

#[derive(Clone)]
enum Text<'a> {
    Strings(&'a [String]),
    Strs(&'a [&'a str]),
    /// `text` is the text from the first offset to the last.
    Offsets32 {
        offsets: &'a [i32],
        text: &'a str,
    },
    /// As `Offsets32`.
    Offsets64 {
        offsets: &'a [i64],
        text: &'a str,
    },
    Views {
        views: &'a [u8],
        buffers: Arc<[&'a [u8]]>,
    },
    Owned(Arc<PackedText>),
    Shared(Arc<dyn SharedText>),
}

/// Text that a column reads and did not allocate: the string array of
/// another library, kept alive by the reference count the column holds.
///
/// The library vouches that every value is UTF-8 by giving it as a `&str`,
/// so a column over it checks nothing. The owner gives the same text at
/// every call; what it gives for a null row is unspecified.
/// [`as_any`](Self::as_any) gives the owner back, as
/// [`SharedSlice::as_any`](crate::SharedSlice::as_any) does.
///
/// ```
/// use std::any::Any;
/// use std::sync::Arc;
/// use epistat_core::column::{SharedText, TextCol};
///
/// struct Names(Vec<String>);
///
/// impl SharedText for Names {
///     fn len(&self) -> usize {
///         self.0.len()
///     }
///     fn value(&self, row: usize) -> &str {
///         &self.0[row]
///     }
///     fn as_any(&self) -> &dyn Any {
///         self
///     }
/// }
///
/// let col = TextCol::shared(Arc::new(Names(vec!["a".into(), "bc".into()])), None)?;
/// assert_eq!(col.get(1), Some("bc"));
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[expect(
    clippy::len_without_is_empty,
    reason = "a column asks for the length alone"
)]
pub trait SharedText: Send + Sync + 'static {
    /// The number of rows.
    fn len(&self) -> usize;

    /// The text of row `row`, which is below [`len`](Self::len).
    fn value(&self, row: usize) -> &str;

    /// Fills `values` with the text of the rows from `row` on, all of them
    /// below [`len`](Self::len). A loop over a column asks for its text so,
    /// in one call for many rows.
    fn values<'a>(&'a self, row: usize, values: &mut [&'a str]) {
        for (value, row) in values.iter_mut().zip(row..) {
            *value = self.value(row);
        }
    }

    /// The owner itself, to be recognised by its type.
    fn as_any(&self) -> &dyn Any;
}

/// The memory behind a text column, for a writer that hands it on, as
/// [`Memory`] is that of numbers.
pub enum TextMemory {
    /// Text borrowed from the caller, which a writer reads row by row.
    Borrowed,
    /// Text the column owns.
    Owned(Arc<PackedText>),
    /// Text of another library.
    Shared(Arc<dyn SharedText>),
}

impl fmt::Debug for TextMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Borrowed => "Borrowed",
            Self::Owned(_) => "Owned",
            Self::Shared(_) => "Shared",
        })
    }
}

/// The length of an Arrow string view, and the bytes of an inline value
/// start after it.
const VIEW_LEN: usize = 16;
const VIEW_INLINE: usize = 12;

fn view_u32(view: &[u8], at: usize) -> usize {
    u32::from_le_bytes([view[at], view[at + 1], view[at + 2], view[at + 3]]) as usize
}

impl<'a> TextCol<'a> {
    /// A column of `values` with no null row. Nothing is copied.
    #[must_use]
    pub const fn strings(values: &'a [String]) -> Self {
        Self {
            text: Text::Strings(values),
            validity: Validity::all(),
            len: values.len(),
        }
    }

    /// A column of `values` with no null row. Nothing is copied.
    #[must_use]
    pub const fn strs(values: &'a [&'a str]) -> Self {
        Self {
            text: Text::Strs(values),
            validity: Validity::all(),
            len: values.len(),
        }
    }

    /// A column that owns the text of `values`, with no null row, packed
    /// into one string.
    #[must_use]
    pub fn from_vec(values: Vec<String>) -> Self {
        Self::packed(values.into_iter().collect())
    }

    /// A column that owns `text`, with no null row.
    #[must_use]
    pub fn packed(text: PackedText) -> Self {
        Self::owned_with(text, Validity::all())
    }

    fn owned_with(text: PackedText, validity: Validity<'a>) -> Self {
        Self {
            len: text.len(),
            text: Text::Owned(Arc::new(text)),
            validity,
        }
    }

    /// A column over text another library owns, with the nulls of a bitmap it
    /// owns, `None` when no row is null, as [`Col::shared`] takes it. Nothing
    /// is copied or checked, and the column borrows nothing.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when the bitmap holds fewer bits than its
    /// offset and the number of rows.
    pub fn shared(
        text: Arc<dyn SharedText>,
        validity: Option<SharedBits>,
    ) -> Result<Self, InputError> {
        let len = text.len();
        Ok(Self {
            text: Text::Shared(text),
            validity: Validity::shared(validity, len)?,
            len,
        })
    }

    /// The memory behind the text, for a writer that hands it on.
    #[must_use]
    pub fn memory(&self) -> TextMemory {
        match &self.text {
            Text::Owned(text) => TextMemory::Owned(Arc::clone(text)),
            Text::Shared(text) => TextMemory::Shared(Arc::clone(text)),
            _ => TextMemory::Borrowed,
        }
    }

    /// The memory behind the validity bitmap and the position of row 0's bit
    /// in it, `None` when no row is null.
    #[must_use]
    pub fn validity_memory(&self) -> Option<(Memory<'_, u8>, usize)> {
        self.validity.memory()
    }

    /// The same column free of any borrow: borrowed text is packed into one
    /// string, owned and shared text kept.
    #[must_use]
    pub fn into_static(self) -> TextCol<'static> {
        let text = match self.text {
            Text::Owned(text) => Text::Owned(text),
            Text::Shared(text) => Text::Shared(text),
            _ => Text::Owned(Arc::new(
                self.iter().map(Option::unwrap_or_default).collect(),
            )),
        };
        TextCol {
            text,
            validity: self.validity.into_static(),
            len: self.len,
        }
    }

    /// A column of `rows`, copied, nulls where a row is `None`.
    #[must_use]
    pub fn from_options<S: AsRef<str>>(rows: &[Option<S>]) -> Self {
        let text = rows
            .iter()
            .map(|row| row.as_ref().map_or("", AsRef::as_ref))
            .collect();
        Self::owned_with(text, Validity::from_flags(rows.iter().map(Option::is_some)))
    }

    /// The same text with the nulls of Arrow's validity bitmap: row `i` has
    /// a value where bit `offset + i` is set.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when the bitmap holds fewer than `offset` and
    /// the column's length bits.
    pub fn with_validity(self, validity: &'a [u8], offset: usize) -> Result<Self, InputError> {
        Ok(Self {
            validity: Validity::from_arrow(Some(validity), offset, self.len)?,
            ..self
        })
    }

    /// A column over Arrow's `Utf8` parts: row `i` is
    /// `bytes[offsets[i]..offsets[i + 1]]`, and has a value where bit
    /// `validity_offset + i` of `validity` is set. `offsets` has one more
    /// entry than the column has rows, as arrow-rs's `value_offsets` gives
    /// it. Nothing is copied.
    ///
    /// # Errors
    ///
    /// [`InputError::Empty`] for no offsets, [`InputError::Unsorted`] for an
    /// offset below the one before it, [`InputError::Domain`] for an offset
    /// outside the bytes, [`InputError::NotUtf8`] for a value that is not
    /// UTF-8, and the errors of a validity bitmap that is too short.
    pub fn from_arrow(
        offsets: &'a [i32],
        bytes: &'a [u8],
        validity: Option<&'a [u8]>,
        validity_offset: usize,
    ) -> Result<Self, InputError> {
        let (len, text) = check_offsets(offsets, bytes)?;
        Ok(Self {
            text: Text::Offsets32 { offsets, text },
            validity: Validity::from_arrow(validity, validity_offset, len)?,
            len,
        })
    }

    /// A column over Arrow's `LargeUtf8` parts, as
    /// [`from_arrow`](Self::from_arrow) with 64-bit offsets.
    ///
    /// # Errors
    ///
    /// As [`from_arrow`](Self::from_arrow).
    pub fn from_arrow_large(
        offsets: &'a [i64],
        bytes: &'a [u8],
        validity: Option<&'a [u8]>,
        validity_offset: usize,
    ) -> Result<Self, InputError> {
        let (len, text) = check_offsets(offsets, bytes)?;
        Ok(Self {
            text: Text::Offsets64 { offsets, text },
            validity: Validity::from_arrow(validity, validity_offset, len)?,
            len,
        })
    }

    /// A column over Arrow's `Utf8View` parts: `views` holds 16 bytes a row
    /// as arrow-rs's `views().inner()` gives them, and `buffers` the data
    /// buffers the views point into. The views of rows with a value are
    /// checked to point inside the buffers at UTF-8 text. Nothing is copied.
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] when `views` is not a whole number of views,
    /// [`InputError::Domain`] for a view that points outside the buffers,
    /// [`InputError::NotUtf8`] for a value that is not UTF-8, and the errors
    /// of a validity bitmap that is too short.
    pub fn from_arrow_views(
        views: &'a [u8],
        buffers: Vec<&'a [u8]>,
        validity: Option<&'a [u8]>,
        validity_offset: usize,
    ) -> Result<Self, InputError> {
        if !views.len().is_multiple_of(VIEW_LEN) {
            return Err(InputError::Length {
                what: "text views",
                expected: views.len().next_multiple_of(VIEW_LEN),
                found: views.len(),
            });
        }
        let len = views.len() / VIEW_LEN;
        let validity = Validity::from_arrow(validity, validity_offset, len)?;
        let col = Self {
            text: Text::Views {
                views,
                buffers: buffers.into(),
            },
            validity,
            len,
        };
        for row in 0..len {
            if col.validity.is_valid(row) {
                let bytes = col.view_bytes(row).ok_or(InputError::Domain {
                    what: "text views",
                    value: row as f64,
                    domain: "views that point inside the data buffers",
                    row: Some(row),
                })?;
                if core::str::from_utf8(bytes).is_err() {
                    return Err(InputError::NotUtf8 {
                        what: "text views",
                        row,
                    });
                }
            }
        }
        Ok(col)
    }

    /// The bytes a view points at, `None` when it points outside the data
    /// buffers.
    fn view_bytes(&self, row: usize) -> Option<&[u8]> {
        let Text::Views { views, buffers } = &self.text else {
            return None;
        };
        let view = &views[row * VIEW_LEN..(row + 1) * VIEW_LEN];
        let len = view_u32(view, 0);
        if len <= VIEW_INLINE {
            return Some(&view[4..4 + len]);
        }
        let buffer = buffers.get(view_u32(view, 8))?;
        let start = view_u32(view, 12);
        buffer.get(start..start.checked_add(len)?)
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

    /// The number of null rows.
    #[must_use]
    pub const fn null_count(&self) -> usize {
        self.validity.null_count()
    }

    /// The first null row, `None` when no row is null.
    #[must_use]
    pub fn first_null(&self) -> Option<usize> {
        self.validity.first_null(self.len)
    }

    /// Whether row `row` has a value.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        row_assert(row, self.len);
        self.validity.is_valid(row)
    }

    pub(crate) const fn validity_parts(&self) -> &Validity<'a> {
        &self.validity
    }

    /// The bytes of row `row` whether or not it is null.
    pub(crate) fn raw_bytes(&self, row: usize) -> &[u8] {
        match &self.text {
            Text::Views { .. } => self.view_bytes(row).unwrap_or_default(),
            _ => self.text_of(row).as_bytes(),
        }
    }

    /// The bytes of row `row`, `None` where it is null.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn get_bytes(&self, row: usize) -> Option<&[u8]> {
        self.is_valid(row).then(|| self.raw_bytes(row))
    }

    /// Row `row`, `None` where it is null.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn get(&self, row: usize) -> Option<&str> {
        self.is_valid(row).then(|| self.text_of(row))
    }

    /// The text of row `row` whether or not it is null; what a null row
    /// holds is unspecified. For a loop that knows which rows are null.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn value(&self, row: usize) -> &str {
        row_assert(row, self.len);
        self.text_of(row)
    }

    fn text_of(&self, row: usize) -> &str {
        match &self.text {
            Text::Strings(values) => &values[row],
            Text::Strs(values) => values[row],
            Text::Offsets32 { offsets, text } => {
                let first = offset_usize(offsets[0]);
                &text[offset_usize(offsets[row]) - first..offset_usize(offsets[row + 1]) - first]
            }
            Text::Offsets64 { offsets, text } => {
                let first = offset_usize(offsets[0]);
                &text[offset_usize(offsets[row]) - first..offset_usize(offsets[row + 1]) - first]
            }
            // Checked to be UTF-8 when the column was made.
            Text::Views { .. } => core::str::from_utf8(self.raw_bytes(row)).unwrap_or_default(),
            Text::Owned(text) => text.get(row),
            Text::Shared(text) => text.value(row),
        }
    }

    /// The rows in order, each `None` where it is null.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<&str>> + '_ {
        let mut held = [""; 64];
        let mut valid = 0;
        (0..self.len).map(move |row| {
            let at = row % 64;
            if at == 0 {
                self.texts_of(row, &mut held[..(self.len - row).min(64)]);
                valid = self.validity.word(row);
            }
            (valid >> at & 1 == 1).then_some(held[at])
        })
    }

    /// Fills `texts` with the text of the rows from `row` on, as
    /// [`text_of`](Self::text_of) gives it, the kind of column told once.
    fn texts_of<'s>(&'s self, row: usize, texts: &mut [&'s str]) {
        if let Text::Shared(text) = &self.text {
            return text.values(row, texts);
        }
        for (text, row) in texts.iter_mut().zip(row..) {
            *text = self.text_of(row);
        }
    }

    /// The rows `rows`, in their order, copied with their nulls.
    fn take(&self, rows: &[usize]) -> Self {
        let valid = |row: usize| self.validity.is_valid(row);
        let text = rows
            .iter()
            .map(|&row| if valid(row) { self.text_of(row) } else { "" })
            .collect();
        let validity = if self.validity.null_count() == 0 {
            Validity::all()
        } else {
            Validity::from_flags(rows.iter().map(|&row| valid(row)))
        };
        Self::owned_with(text, validity)
    }
}

/// Two columns are equal when they have the same rows, however each holds
/// its text and whatever their null rows hold.
impl PartialEq for TextCol<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other.iter())
    }
}

/// An offset already checked to lie within the bytes, as a position.
fn offset_usize<O: TryInto<usize>>(offset: O) -> usize {
    offset.try_into().unwrap_or(0)
}

/// Checks Arrow offsets against their bytes and returns the number of rows
/// and the text from the first offset to the last.
fn check_offsets<'a, O>(offsets: &[O], bytes: &'a [u8]) -> Result<(usize, &'a str), InputError>
where
    O: Copy + TryInto<usize> + Into<i64>,
{
    const WHAT: &str = "text offsets";
    let Some(rows) = offsets.len().checked_sub(1) else {
        return Err(InputError::Empty { what: WHAT });
    };
    let position = |row: usize| -> Result<usize, InputError> {
        let offset = offsets[row];
        offset
            .try_into()
            .ok()
            .filter(|&at| at <= bytes.len())
            .ok_or(InputError::Domain {
                what: WHAT,
                value: offset.into() as f64,
                domain: "0 to the length of the bytes",
                row: Some(row),
            })
    };
    let first = position(0)?;
    let mut last = first;
    for row in 1..=rows {
        let at = position(row)?;
        if at < last {
            return Err(InputError::Unsorted { what: WHAT, row });
        }
        last = at;
    }
    // The offsets are now in order and within the bytes.
    let row_at = |byte: usize| {
        (1..=rows)
            .find(|&row| offset_usize(offsets[row]) > byte)
            .map_or(0, |row| row - 1)
    };
    let text = core::str::from_utf8(&bytes[first..last]).map_err(|error| InputError::NotUtf8 {
        what: WHAT,
        row: row_at(first + error.valid_up_to()),
    })?;
    if let Some(row) =
        (1..rows).find(|&row| !text.is_char_boundary(offset_usize(offsets[row]) - first))
    {
        return Err(InputError::NotUtf8 { what: WHAT, row });
    }
    Ok((rows, text))
}

impl<'a> From<&'a [String]> for TextCol<'a> {
    fn from(values: &'a [String]) -> Self {
        Self::strings(values)
    }
}

impl<'a> From<&'a Vec<String>> for TextCol<'a> {
    fn from(values: &'a Vec<String>) -> Self {
        Self::strings(values)
    }
}

impl<'a, const N: usize> From<&'a [String; N]> for TextCol<'a> {
    fn from(values: &'a [String; N]) -> Self {
        Self::strings(values)
    }
}

impl<'a> From<&'a [&'a str]> for TextCol<'a> {
    fn from(values: &'a [&'a str]) -> Self {
        Self::strs(values)
    }
}

impl<'a> From<&'a Vec<&'a str>> for TextCol<'a> {
    fn from(values: &'a Vec<&'a str>) -> Self {
        Self::strs(values)
    }
}

impl<'a, const N: usize> From<&'a [&'a str; N]> for TextCol<'a> {
    fn from(values: &'a [&'a str; N]) -> Self {
        Self::strs(values)
    }
}

impl From<Vec<String>> for TextCol<'_> {
    fn from(values: Vec<String>) -> Self {
        Self::from_vec(values)
    }
}

macro_rules! collect_text {
    ($($text:ty),*) => {
        $(
            /// Collects text into one string, with no null row.
            impl<'s> FromIterator<$text> for TextCol<'_> {
                fn from_iter<I: IntoIterator<Item = $text>>(rows: I) -> Self {
                    Self::packed(rows.into_iter().collect())
                }
            }

            /// Collects text into one string, a null where a row is `None`.
            impl<'s> FromIterator<Option<$text>> for TextCol<'_> {
                fn from_iter<I: IntoIterator<Item = Option<$text>>>(rows: I) -> Self {
                    let rows = rows.into_iter();
                    let mut valid = BitsBuilder::with_capacity(rows.size_hint().0);
                    let text = rows
                        .map(|row| {
                            valid.push(row.is_some());
                            row.unwrap_or_default()
                        })
                        .collect();
                    Self::owned_with(text, valid.finish())
                }
            }
        )*
    };
}

collect_text!(&'s str, String);

impl From<&[Option<&str>]> for TextCol<'_> {
    fn from(rows: &[Option<&str>]) -> Self {
        Self::from_options(rows)
    }
}

impl<const N: usize> From<&[Option<&str>; N]> for TextCol<'_> {
    fn from(rows: &[Option<&str>; N]) -> Self {
        Self::from_options(rows)
    }
}

impl From<&[Option<String>]> for TextCol<'_> {
    fn from(rows: &[Option<String>]) -> Self {
        Self::from_options(rows)
    }
}

impl fmt::Debug for TextCol<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextCol")
            .field("len", &self.len)
            .field("null_count", &self.null_count())
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Factors

/// A column of codes into a list of distinct labels, the levels: an R
/// factor, a polars categorical, an Arrow dictionary.
///
/// Code `c` of a row stands for level `c`, counted from 0. The levels keep
/// their order, which a code role reads as the factor's natural order. When
/// the column is made, every code of a row with a value is checked to name a
/// level, the levels to have no null, and the levels to be distinct.
///
/// ```
/// use epistat_core::column::FactorCol;
///
/// let levels = ["low", "high"];
/// let dose = FactorCol::new(&[1_u32, 0, 1], &levels)?;
/// assert_eq!(dose.label(0), Some("high"));
/// assert_eq!(dose.n_levels(), 2);
///
/// assert!(FactorCol::new(&[2_u32], &levels).is_err());
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Clone, Debug)]
pub struct FactorCol<'a> {
    codes: Codes<'a>,
    levels: TextCol<'a>,
}

#[derive(Clone, Debug)]
enum Codes<'a> {
    U32(Col<'a, u32>),
    I32(Col<'a, i32>),
}

impl<'a> FactorCol<'a> {
    /// A factor of `codes` into `levels`. Nothing is copied.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] at the first row whose code names no level,
    /// [`InputError::Missing`] for a null level, and
    /// [`InputError::DuplicateOf`] for a level given twice, with both
    /// positions.
    pub fn new(
        codes: impl Into<Col<'a, u32>>,
        levels: impl Into<TextCol<'a>>,
    ) -> Result<Self, InputError> {
        let codes = codes.into();
        let levels = levels.into();
        check_levels(&levels)?;
        check_codes(&codes, levels.len())?;
        Ok(Self {
            codes: Codes::U32(codes),
            levels,
        })
    }

    /// A factor of the text `values` with the levels `levels`, in that
    /// order: R's `factor(values, levels = levels)`. The first level is the
    /// reference of a design. A null value is a null row; the codes are
    /// computed once and owned, the levels borrowed.
    ///
    /// ```
    /// use epistat_core::column::FactorCol;
    ///
    /// let arm = ["high", "placebo", "low", "high"];
    /// let factor = FactorCol::from_labels(&arm, ["placebo", "low", "high"])?;
    /// assert_eq!(factor.codes().values(), [2, 0, 1, 2]);
    /// assert_eq!(factor.label(0), Some("high"));
    ///
    /// let error = FactorCol::from_labels(&["hgh"], ["placebo", "low", "high"]).unwrap_err();
    /// assert_eq!(
    ///     error.to_string(),
    ///     "factor: \"hgh\" at row 0 is not one of the levels placebo, low, high"
    /// );
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::NotALevel`] at the first value that is not a level,
    /// and those of [`new`](Self::new) for the levels.
    pub fn from_labels<'v>(
        values: impl Into<TextCol<'v>>,
        levels: impl Into<TextCol<'a>>,
    ) -> Result<Self, InputError> {
        let values = values.into();
        let levels = levels.into();
        check_levels(&levels)?;
        let mut sorted: Vec<(&[u8], u32)> = (0..levels.len())
            .map(|level| {
                (
                    levels.raw_bytes(level),
                    u32::try_from(level).unwrap_or(u32::MAX),
                )
            })
            .collect();
        sorted.sort_unstable();
        let mut codes: Vec<Option<u32>> = Vec::with_capacity(values.len());
        for row in 0..values.len() {
            if !values.is_valid(row) {
                codes.push(None);
                continue;
            }
            let label = values.raw_bytes(row);
            match sorted.binary_search_by(|(level, _)| (*level).cmp(label)) {
                Ok(at) => codes.push(Some(sorted[at].1)),
                Err(_) => {
                    return Err(InputError::NotALevel {
                        what: "factor",
                        label: String::from_utf8_lossy(label).into_owned(),
                        row,
                        levels: levels
                            .iter()
                            .map(|level| level.unwrap_or_default().to_owned())
                            .collect(),
                    });
                }
            }
        }
        Ok(Self {
            codes: Codes::U32(if values.null_count() == 0 {
                Col::from_vec(codes.into_iter().flatten().collect())
            } else {
                Col::from_options(&codes)
            }),
            levels,
        })
    }

    /// A factor of `i32` codes, counted from 0, into `levels`, as an Arrow
    /// dictionary with `Int32` keys holds it. Nothing is copied.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new), and [`InputError::Domain`] for a negative
    /// code.
    pub fn from_i32(
        codes: impl Into<Col<'a, i32>>,
        levels: impl Into<TextCol<'a>>,
    ) -> Result<Self, InputError> {
        let codes = codes.into();
        let levels = levels.into();
        check_levels(&levels)?;
        let k = levels.len();
        if let Some(row) = codes.find_valid(|code| usize::try_from(code).map_or(true, |c| c >= k)) {
            return Err(code_error(f64::from(codes.values()[row]), row));
        }
        Ok(Self {
            codes: Codes::I32(codes),
            levels,
        })
    }

    /// A factor of `codes` into the levels of this one, which are shared and
    /// not checked again.
    ///
    /// ```
    /// use epistat_core::column::FactorCol;
    ///
    /// let person = FactorCol::new(&[0_u32, 1, 1], ["a1", "b2"])?;
    /// let parent = person.with_codes(&[1_u32, 0])?;
    /// assert_eq!(parent.label(0), Some("b2"));
    /// assert!(parent.same_levels(&person));
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] at the first row whose code names no level.
    pub fn with_codes(&self, codes: impl Into<Col<'a, u32>>) -> Result<Self, InputError> {
        let codes = codes.into();
        check_codes(&codes, self.levels.len())?;
        Ok(Self {
            codes: Codes::U32(codes),
            levels: self.levels.clone(),
        })
    }

    /// Whether the two factors have the same levels in the same order, so
    /// that equal codes are equal labels. Levels held in the same memory are
    /// not compared.
    #[must_use]
    pub fn same_levels(&self, other: &FactorCol<'_>) -> bool {
        let same_memory = match (self.levels.memory(), other.levels.memory()) {
            (TextMemory::Owned(a), TextMemory::Owned(b)) => Arc::ptr_eq(&a, &b),
            (TextMemory::Shared(a), TextMemory::Shared(b)) => Arc::ptr_eq(&a, &b),
            _ => false,
        };
        same_memory || self.levels == other.levels
    }

    /// The codes when the factor holds them as `i32`.
    #[must_use]
    pub const fn raw_i32(&self) -> Option<&Col<'a, i32>> {
        match &self.codes {
            Codes::U32(_) => None,
            Codes::I32(codes) => Some(codes),
        }
    }

    /// The same factor free of any borrow.
    #[must_use]
    pub fn into_static(self) -> FactorCol<'static> {
        FactorCol {
            codes: match self.codes {
                Codes::U32(codes) => Codes::U32(codes.into_static()),
                Codes::I32(codes) => Codes::I32(codes.into_static()),
            },
            levels: self.levels.into_static(),
        }
    }

    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.codes {
            Codes::U32(codes) => codes.len(),
            Codes::I32(codes) => codes.len(),
        }
    }

    /// Whether the column has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of null rows.
    #[must_use]
    pub fn null_count(&self) -> usize {
        match &self.codes {
            Codes::U32(codes) => codes.null_count(),
            Codes::I32(codes) => codes.null_count(),
        }
    }

    /// The first null row, `None` when no row is null.
    #[must_use]
    pub fn first_null(&self) -> Option<usize> {
        match &self.codes {
            Codes::U32(codes) => codes.first_null(),
            Codes::I32(codes) => codes.first_null(),
        }
    }

    /// Whether row `row` has a value.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        match &self.codes {
            Codes::U32(codes) => codes.is_valid(row),
            Codes::I32(codes) => codes.is_valid(row),
        }
    }

    /// The code of row `row`, `None` where it is null.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn code(&self, row: usize) -> Option<u32> {
        match &self.codes {
            Codes::U32(codes) => codes.get(row),
            // Checked not negative when the factor was made.
            Codes::I32(codes) => codes.get(row).map(i32::unsigned_abs),
        }
    }

    /// The label of row `row`, `None` where it is null.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn label(&self, row: usize) -> Option<&str> {
        self.code(row)
            .and_then(|code| self.levels.get(code as usize))
    }

    /// The rows `rows`, in their order: the codes copied, the levels shared.
    fn take(&self, rows: &[usize]) -> Self {
        let codes = match &self.codes {
            Codes::U32(codes) => Codes::U32(codes.take(rows)),
            Codes::I32(codes) => Codes::I32(codes.take(rows)),
        };
        Self {
            codes,
            levels: self.levels.clone(),
        }
    }

    /// The levels, in their order.
    #[must_use]
    pub const fn levels(&self) -> &TextCol<'a> {
        &self.levels
    }

    /// The number of levels, used or not.
    #[must_use]
    pub const fn n_levels(&self) -> usize {
        self.levels.len()
    }

    /// The codes as `u32`, with their nulls: borrowed when the factor holds
    /// `u32` codes, converted once when it holds `i32`.
    #[must_use]
    pub fn codes(&self) -> Col<'a, u32> {
        match &self.codes {
            Codes::U32(codes) => codes.clone(),
            // Checked not negative when the factor was made.
            Codes::I32(codes) => codes.map_valid(i32::unsigned_abs),
        }
    }
}

/// Two factors are equal when they have the same levels in the same order and
/// the same level on every row. The order counts, since the first level is
/// what a model compares the others with.
impl PartialEq for FactorCol<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self.levels == other.levels
            && (0..self.len()).all(|row| self.code(row) == other.code(row))
    }
}

/// Every code of a row with a value is below `k`. The greatest code is
/// looked at first, which settles a column that is right.
fn check_codes(codes: &Col<'_, u32>, k: usize) -> Result<(), InputError> {
    let in_range = |code: u32| (code as usize) < k;
    if codes
        .values()
        .iter()
        .max()
        .is_none_or(|&code| in_range(code))
    {
        return Ok(());
    }
    match codes.find_valid(|code| !in_range(code)) {
        None => Ok(()),
        Some(row) => Err(code_error(f64::from(codes.values()[row]), row)),
    }
}

fn code_error(value: f64, row: usize) -> InputError {
    InputError::Domain {
        what: "factor codes",
        value,
        domain: "0 to one less than the number of levels",
        row: Some(row),
    }
}

/// The levels have no null and no repeat.
fn check_levels(levels: &TextCol<'_>) -> Result<(), InputError> {
    if let Some(row) = levels.first_null() {
        return Err(InputError::Missing {
            role: "levels",
            name: String::from("levels"),
            row,
        });
    }
    let mut sorted: Vec<(&[u8], usize)> = (0..levels.len())
        .map(|row| (levels.raw_bytes(row), row))
        .collect();
    sorted.sort_unstable();
    if let Some(pair) = sorted.windows(2).find(|pair| pair[0].0 == pair[1].0) {
        return Err(InputError::DuplicateOf {
            what: "levels",
            row: pair[1].1,
            first: pair[0].1,
        });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Dates

/// A column of day counts with their epoch named, or of [`Day`]s.
///
/// It is made from Unix days (`i64`, or `i32` as Arrow's `Date32`) or SAS
/// days, and every day with a value is checked, when the column is made, to
/// be a [`Day`]. A column of [`Day`]s, as epistat's functions return them,
/// is borrowed as it is. A date role reads it as `i64` days since
/// 1970-01-01.
///
/// ```
/// use epistat_core::column::DateCol;
/// use epistat_core::day::{Day, Epoch};
///
/// let entry = DateCol::sas(&[23_435_i64, 3_653])?;
/// assert_eq!(entry.epoch(), Epoch::Sas);
/// assert_eq!(entry.day(1).map(|d| d.to_string()), Some("1970-01-01".into()));
/// assert_eq!(entry.unix_days().values(), [19_782, 0]);
///
/// let days = [Day::civil(2024, 2, 29)?];
/// let exit = DateCol::of_days(&days);
/// assert_eq!(exit.day(0), Some(days[0]));
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Clone, Debug)]
pub struct DateCol<'a> {
    days: Days<'a>,
    epoch: Epoch,
}

#[derive(Clone, Debug)]
enum Days<'a> {
    I32(Col<'a, i32>),
    I64(Col<'a, i64>),
    Day(Col<'a, Day>),
}

impl<'a> DateCol<'a> {
    /// A column of days since 1970-01-01. Nothing is copied.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] at the first count that is not a [`Day`].
    pub fn unix(days: impl Into<Col<'a, i64>>) -> Result<Self, InputError> {
        Self::of_epoch(days.into(), Epoch::Unix)
    }

    /// A column of SAS dates, days since 1960-01-01. Nothing is copied.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] at the first count that is not a [`Day`].
    pub fn sas(days: impl Into<Col<'a, i64>>) -> Result<Self, InputError> {
        Self::of_epoch(days.into(), Epoch::Sas)
    }

    /// A column of Arrow `Date32` values, days since 1970-01-01. Every such
    /// value is a [`Day`]. Nothing is copied.
    #[must_use]
    pub fn unix_i32(days: impl Into<Col<'a, i32>>) -> Self {
        Self {
            days: Days::I32(days.into()),
            epoch: Epoch::Unix,
        }
    }

    /// A column of [`Day`]s, as epistat's functions return them. Every
    /// value is a day, so nothing is checked, and nothing is copied.
    #[must_use]
    pub fn of_days(days: impl Into<Col<'a, Day>>) -> Self {
        Self {
            days: Days::Day(days.into()),
            epoch: Epoch::Unix,
        }
    }

    /// A column of [`Day`]s with nulls, copied once into Unix days.
    #[must_use]
    pub fn of_optional_days(days: &[Option<Day>]) -> Self {
        let unix: Vec<Option<i64>> = days.iter().map(|d| d.map(Day::unix_days)).collect();
        Self {
            days: Days::I64(Col::from_options(&unix)),
            epoch: Epoch::Unix,
        }
    }

    /// A column of days counted from `epoch`. Nothing is copied.
    ///
    /// # Errors
    ///
    /// [`InputError::Domain`] at the first count that is not a [`Day`].
    pub fn of_epoch(days: Col<'a, i64>, epoch: Epoch) -> Result<Self, InputError> {
        if let Some(row) = days.find_valid(|d| Day::from_days(d, epoch).is_none()) {
            return Err(InputError::Domain {
                what: "days",
                value: days.values()[row] as f64,
                domain: "the days of the years of an i32",
                row: Some(row),
            });
        }
        Ok(Self {
            days: Days::I64(days),
            epoch,
        })
    }

    /// The counts as given when the column holds them as `i32`, which are
    /// days since 1970-01-01.
    #[must_use]
    pub const fn raw_i32(&self) -> Option<&Col<'a, i32>> {
        match &self.days {
            Days::I32(days) => Some(days),
            Days::I64(_) | Days::Day(_) => None,
        }
    }

    /// The same column free of any borrow.
    #[must_use]
    pub fn into_static(self) -> DateCol<'static> {
        DateCol {
            days: match self.days {
                Days::I32(days) => Days::I32(days.into_static()),
                Days::I64(days) => Days::I64(days.into_static()),
                Days::Day(days) => Days::Day(days.into_static()),
            },
            epoch: self.epoch,
        }
    }

    /// The rows `rows`, in their order, copied with their nulls.
    fn take(&self, rows: &[usize]) -> Self {
        let days = match &self.days {
            Days::I32(days) => Days::I32(days.take(rows)),
            Days::I64(days) => Days::I64(days.take(rows)),
            Days::Day(days) => Days::Day(days.take(rows)),
        };
        Self {
            days,
            epoch: self.epoch,
        }
    }

    /// The epoch the counts start from.
    #[must_use]
    pub const fn epoch(&self) -> Epoch {
        self.epoch
    }

    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.days {
            Days::I32(days) => days.len(),
            Days::I64(days) => days.len(),
            Days::Day(days) => days.len(),
        }
    }

    /// Whether the column has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The number of null rows.
    #[must_use]
    pub fn null_count(&self) -> usize {
        match &self.days {
            Days::I32(days) => days.null_count(),
            Days::I64(days) => days.null_count(),
            Days::Day(days) => days.null_count(),
        }
    }

    /// The first null row, `None` when no row is null.
    #[must_use]
    pub fn first_null(&self) -> Option<usize> {
        match &self.days {
            Days::I32(days) => days.first_null(),
            Days::I64(days) => days.first_null(),
            Days::Day(days) => days.first_null(),
        }
    }

    /// Whether row `row` has a value.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn is_valid(&self, row: usize) -> bool {
        match &self.days {
            Days::I32(days) => days.is_valid(row),
            Days::I64(days) => days.is_valid(row),
            Days::Day(days) => days.is_valid(row),
        }
    }

    /// The day of row `row`, `None` where it is null.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn day(&self, row: usize) -> Option<Day> {
        match &self.days {
            Days::I32(days) => days.get(row).map(Day::from_unix_days_i32),
            Days::I64(days) => days.get(row).and_then(|d| Day::from_days(d, self.epoch)),
            Days::Day(days) => days.get(row),
        }
    }

    /// The days in order, each `None` where it is null.
    ///
    /// ```
    /// use epistat_core::Day;
    /// use epistat_core::column::DateCol;
    ///
    /// let exit = DateCol::sas(&[3_653_i64, 3_654])?;
    /// let days: Vec<Day> = exit.iter().flatten().collect();
    /// assert_eq!(days, [Day::civil(1970, 1, 1)?, Day::civil(1970, 1, 2)?]);
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Option<Day>> + '_ {
        (0..self.len()).map(|row| self.day(row))
    }

    /// The counts as given, in the column's epoch, when they are `i64`.
    #[must_use]
    pub const fn raw_i64(&self) -> Option<&Col<'a, i64>> {
        match &self.days {
            Days::I64(days) => Some(days),
            Days::I32(_) | Days::Day(_) => None,
        }
    }

    /// The days as given, when the column holds [`Day`]s.
    #[must_use]
    pub const fn raw_days(&self) -> Option<&Col<'a, Day>> {
        match &self.days {
            Days::Day(days) => Some(days),
            Days::I32(_) | Days::I64(_) => None,
        }
    }

    /// The days since 1970-01-01, with the column's nulls: borrowed when the
    /// column holds `i64` Unix days, converted once otherwise.
    #[must_use]
    pub fn unix_days(&self) -> Col<'a, i64> {
        let offset = self.epoch.unix_offset();
        match &self.days {
            Days::I64(days) if offset == 0 => days.clone(),
            // Every count was checked to be a Day, so the shift cannot
            // overflow.
            Days::I64(days) => days.map_valid(|d| d - offset),
            Days::I32(days) => days.map_valid(|d| i64::from(d) - offset),
            Days::Day(days) => days.map_valid(Day::unix_days),
        }
    }
}

/// Two columns are equal when they have the same days, whichever epoch each
/// counts them from.
impl PartialEq for DateCol<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().eq(other.iter())
    }
}

// ---------------------------------------------------------------------------
// Conversions

/// Copies the labels, so an array literal such as `["low", "high"]` gives
/// the levels of a factor.
impl<const N: usize> From<[&str; N]> for TextCol<'_> {
    fn from(values: [&str; N]) -> Self {
        values.into_iter().collect()
    }
}

mod sealed {
    pub trait Sealed {}
}

/// A type of value a column holds, for [`IntoColumn`]: a number, a bool, a
/// [`Day`], text, or any of these as an `Option` with `None` for a null.
///
/// | value | column |
/// |---|---|
/// | `f64`, `i32`, `i64`, `u32`, `u64` | that kind |
/// | `bool` | [`BoolCol`] |
/// | `&str`, `String` | [`TextCol`] |
/// | [`Day`] | [`DateCol`] |
///
/// An `i64` is a number, not a date: a column of raw day counts names its
/// epoch with [`TableBuilder::unix_days`](crate::TableBuilder::unix_days)
/// or [`sas_days`](crate::TableBuilder::sas_days).
pub trait ColumnValue: Sized + sealed::Sealed {
    /// A column of `values`, borrowed where the kind holds them as they are
    /// and copied otherwise.
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a;

    /// A column that owns `values`, moved in where the kind holds them as
    /// they are and copied otherwise.
    fn owned<'a>(values: Vec<Self>) -> Column<'a>;
}

macro_rules! numeric_value {
    ($($ty:ty => $variant:ident),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl ColumnValue for $ty {
                fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
                    Column::$variant(Col::new(values))
                }

                fn owned<'a>(values: Vec<Self>) -> Column<'a> {
                    Column::$variant(Col::from_vec(values))
                }
            }

            impl sealed::Sealed for Option<$ty> {}

            impl ColumnValue for Option<$ty> {
                fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
                    Column::$variant(Col::from_options(values))
                }

                fn owned<'a>(values: Vec<Self>) -> Column<'a> {
                    Column::$variant(Col::from_options(&values))
                }
            }
        )*
    };
}

numeric_value! {
    f64 => F64,
    i32 => I32,
    i64 => I64,
    u32 => U32,
    u64 => U64,
}

impl sealed::Sealed for bool {}

impl ColumnValue for bool {
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
        Column::Bool(BoolCol::new(values))
    }

    fn owned<'a>(values: Vec<Self>) -> Column<'a> {
        Column::Bool(BoolCol::from(values))
    }
}

impl sealed::Sealed for Option<bool> {}

impl ColumnValue for Option<bool> {
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
        Column::Bool(BoolCol::from_options(values))
    }

    fn owned<'a>(values: Vec<Self>) -> Column<'a> {
        Column::Bool(BoolCol::from_options(&values))
    }
}

impl sealed::Sealed for Day {}

impl ColumnValue for Day {
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
        Column::Date(DateCol::of_days(values))
    }

    fn owned<'a>(values: Vec<Self>) -> Column<'a> {
        Column::Date(DateCol::of_days(Col::from_vec(values)))
    }
}

impl sealed::Sealed for Option<Day> {}

impl ColumnValue for Option<Day> {
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
        Column::Date(DateCol::of_optional_days(values))
    }

    fn owned<'a>(values: Vec<Self>) -> Column<'a> {
        Column::Date(DateCol::of_optional_days(&values))
    }
}

impl sealed::Sealed for String {}

impl ColumnValue for String {
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
        Column::Text(TextCol::strings(values))
    }

    fn owned<'a>(values: Vec<Self>) -> Column<'a> {
        Column::Text(TextCol::from_vec(values))
    }
}

impl sealed::Sealed for &str {}

impl ColumnValue for &str {
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
        Column::Text(TextCol::strs(values))
    }

    fn owned<'a>(values: Vec<Self>) -> Column<'a> {
        Column::Text(values.into_iter().collect())
    }
}

impl sealed::Sealed for Option<String> {}

impl ColumnValue for Option<String> {
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
        Column::Text(TextCol::from_options(values))
    }

    fn owned<'a>(values: Vec<Self>) -> Column<'a> {
        Column::Text(TextCol::from_options(&values))
    }
}

impl sealed::Sealed for Option<&str> {}

impl ColumnValue for Option<&str> {
    fn borrowed<'a>(values: &'a [Self]) -> Column<'a>
    where
        Self: 'a,
    {
        Column::Text(TextCol::from_options(values))
    }

    fn owned<'a>(values: Vec<Self>) -> Column<'a> {
        Column::Text(TextCol::from_options(&values))
    }
}

/// Values that make a column of a [`Table`](crate::Table), for
/// [`TableBuilder::col`](crate::TableBuilder::col) and
/// [`Table::with_column`](crate::Table::with_column).
///
/// A slice, a borrowed vector or a borrowed array of a [`ColumnValue`] is
/// borrowed; an owned vector or array is moved in, its text packed into one
/// string; a column already made
/// ([`Col`], [`BoolCol`], [`TextCol`], [`FactorCol`], [`DateCol`],
/// [`Column`]) is taken as it is.
///
/// ```
/// use epistat_core::Table;
/// use epistat_core::column::FactorCol;
///
/// let age = vec![61.0, 54.0, 70.0];
/// let arm = ["high", "placebo", "low"];
/// let data = Table::builder()
///     .col("age", &age)
///     .col("status", &[1, 0, 2])
///     .col("sex", &["F", "M", "F"])
///     .col("bmi", &[Some(24.1), None, Some(31.0)])
///     .col("arm", FactorCol::from_labels(&arm, ["placebo", "low", "high"])?)
///     .build()?;
/// assert_eq!(data.i32("status")?.values(), [1, 0, 2]);
/// let doubled: Vec<f64> = age.iter().map(|a| 2.0 * a).collect();
/// let more = data.with_column("age2", doubled)?;
/// assert_eq!(more.f64("age2")?.values(), [122.0, 108.0, 140.0]);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
pub trait IntoColumn<'a> {
    /// The column.
    fn into_column(self) -> Column<'a>;
}

impl<'a, T: ColumnValue> IntoColumn<'a> for &'a [T] {
    fn into_column(self) -> Column<'a> {
        T::borrowed(self)
    }
}

impl<'a, T: ColumnValue> IntoColumn<'a> for &'a Vec<T> {
    fn into_column(self) -> Column<'a> {
        T::borrowed(self)
    }
}

impl<'a, T: ColumnValue, const N: usize> IntoColumn<'a> for &'a [T; N] {
    fn into_column(self) -> Column<'a> {
        T::borrowed(self)
    }
}

impl<'a, T: ColumnValue> IntoColumn<'a> for Vec<T> {
    fn into_column(self) -> Column<'a> {
        T::owned(self)
    }
}

impl<'a, T: ColumnValue, const N: usize> IntoColumn<'a> for [T; N] {
    fn into_column(self) -> Column<'a> {
        T::owned(Vec::from(self))
    }
}

impl<'a> IntoColumn<'a> for Column<'a> {
    fn into_column(self) -> Column<'a> {
        self
    }
}

macro_rules! column_into {
    ($($from:ty),* $(,)?) => {
        $(
            impl<'a> IntoColumn<'a> for $from {
                fn into_column(self) -> Column<'a> {
                    Column::from(self)
                }
            }
        )*
    };
}

column_into! {
    Col<'a, f64>,
    Col<'a, i32>,
    Col<'a, i64>,
    Col<'a, u32>,
    Col<'a, u64>,
    BoolCol<'a>,
    TextCol<'a>,
    FactorCol<'a>,
    DateCol<'a>,
}
