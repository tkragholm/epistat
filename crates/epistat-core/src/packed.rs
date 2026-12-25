//! Text of many rows in one string, with an offset per row.

use core::fmt;

/// The text of a column in one string: row `i` lies between offsets `i` and
/// `i + 1`, as Arrow's `Utf8` and `LargeUtf8` hold it. The offsets take four
/// bytes a row, and eight once the text is longer than `i32::MAX` bytes.
///
/// ```
/// use epistat_core::column::{PackedOffsets, PackedText, TextCol};
///
/// let mut text = PackedText::with_capacity(2, 8);
/// text.push("DK01");
/// text.push("DK2");
/// assert_eq!((text.len(), text.get(1)), (2, "DK2"));
/// assert_eq!(text.as_str(), "DK01DK2");
/// assert!(matches!(text.offsets(), PackedOffsets::I32([0, 4, 7])));
/// assert_eq!(TextCol::packed(text).get(0), Some("DK01"));
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct PackedText {
    text: String,
    offsets: Offsets,
}

/// One entry more than there are rows, the first of them 0.
#[derive(Clone, PartialEq, Eq)]
enum Offsets {
    I32(Vec<i32>),
    I64(Vec<i64>),
}

/// The offsets of a [`PackedText`]: one entry more than it has rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedOffsets<'a> {
    /// Offsets into text of at most `i32::MAX` bytes.
    I32(&'a [i32]),
    /// Offsets into longer text.
    I64(&'a [i64]),
}

impl PackedText {
    /// No rows.
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(0, 0)
    }

    /// No rows, with room for `rows` rows of `bytes` bytes in all.
    #[must_use]
    pub fn with_capacity(rows: usize, bytes: usize) -> Self {
        let mut offsets = Vec::with_capacity(rows + 1);
        offsets.push(0);
        Self {
            text: String::with_capacity(bytes),
            offsets: Offsets::I32(offsets),
        }
    }

    /// Adds the row `value` after the last.
    pub fn push(&mut self, value: &str) {
        self.text.push_str(value);
        let end = self.text.len();
        match &mut self.offsets {
            Offsets::I32(offsets) => match i32::try_from(end) {
                Ok(end) => offsets.push(end),
                Err(_) => self.widen(end),
            },
            Offsets::I64(offsets) => offsets.push(offset(end)),
        }
    }

    #[cold]
    fn widen(&mut self, end: usize) {
        if let Offsets::I32(narrow) = &self.offsets {
            let mut wide = Vec::with_capacity(narrow.capacity().max(narrow.len() + 1));
            wide.extend(narrow.iter().map(|&at| i64::from(at)));
            wide.push(offset(end));
            self.offsets = Offsets::I64(wide);
        }
    }

    /// The number of rows.
    #[must_use]
    pub const fn len(&self) -> usize {
        match &self.offsets {
            Offsets::I32(offsets) => offsets.len() - 1,
            Offsets::I64(offsets) => offsets.len() - 1,
        }
    }

    /// Whether there are no rows.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The text of row `row`.
    ///
    /// # Panics
    ///
    /// When `row` is not below [`len`](Self::len).
    #[must_use]
    pub fn get(&self, row: usize) -> &str {
        let (from, to) = match &self.offsets {
            Offsets::I32(offsets) => (position(offsets[row]), position(offsets[row + 1])),
            Offsets::I64(offsets) => (position(offsets[row]), position(offsets[row + 1])),
        };
        &self.text[from..to]
    }

    /// The text of all rows, one after another.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// The offsets of the rows in [`as_str`](Self::as_str).
    #[must_use]
    pub fn offsets(&self) -> PackedOffsets<'_> {
        match &self.offsets {
            Offsets::I32(offsets) => PackedOffsets::I32(offsets),
            Offsets::I64(offsets) => PackedOffsets::I64(offsets),
        }
    }
}

impl Default for PackedText {
    fn default() -> Self {
        Self::new()
    }
}

/// An offset as a position; every offset stored came from one.
fn position<O: TryInto<usize>>(offset: O) -> usize {
    offset.try_into().unwrap_or(0)
}

/// A position as an offset; a string is never longer than `isize::MAX`.
fn offset(position: usize) -> i64 {
    i64::try_from(position).unwrap_or(i64::MAX)
}

impl<S: AsRef<str>> FromIterator<S> for PackedText {
    fn from_iter<I: IntoIterator<Item = S>>(rows: I) -> Self {
        let rows = rows.into_iter();
        let mut packed = Self::with_capacity(rows.size_hint().0, 0);
        for row in rows {
            packed.push(row.as_ref());
        }
        packed
    }
}

impl fmt::Debug for PackedText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackedText")
            .field("len", &self.len())
            .field("bytes", &self.text.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_read_back_as_they_were_pushed() {
        let rows = ["", "æø", "a", "", "long enough to need the heap"];
        let packed: PackedText = rows.iter().collect();
        assert_eq!(packed.len(), rows.len());
        assert!((0..rows.len()).all(|row| packed.get(row) == rows[row]));
        assert!(PackedText::new().is_empty());
    }

    #[test]
    fn widened_offsets_read_the_same() {
        let mut packed: PackedText = ["ab", "c"].iter().collect();
        packed.text.push_str("de");
        packed.widen(5);
        assert_eq!(packed.offsets(), PackedOffsets::I64(&[0, 2, 3, 5]));
        packed.push("f");
        assert_eq!((packed.len(), packed.get(2), packed.get(3)), (4, "de", "f"));
    }
}
