//! The column orders of a parquet footer.
//!
//! From version 60 the parquet crate declares the column order of a float or
//! double column as IEEE 754 total order, a variant of the footer's
//! `ColumnOrder` union that the parquet reader of polars (Python 1.41 and
//! Rust 0.54) does not know and rejects with "ColumnOrder union has no
//! variant set". [`declare_type_defined_orders`] rewrites those entries in
//! place to the type-defined order every reader knows. The footer ends with
//! the list of column orders, one three-byte union per leaf column, so the
//! rewrite changes one byte per entry and nothing moves. The statistics of a
//! float column are unaffected: they hold the same minimum and maximum
//! except that `-0.0` and `0.0` may compare as different values.

use std::fs::File;
use std::path::Path;

/// The compact-protocol field header of the type-defined order variant.
pub const TYPE_DEFINED_ORDER: u8 = 0x1C;
const TOTAL_ORDER: u8 = 0x2C;
const LIST_FIELD: u8 = 0x19;
const STRUCT_ELEMENT: u8 = 0x0C;

fn list_header(leaves: usize) -> Vec<u8> {
    if let Ok(small @ 0..=14) = u8::try_from(leaves) {
        vec![LIST_FIELD, (small << 4) | STRUCT_ELEMENT]
    } else {
        let mut header = vec![LIST_FIELD, 0xF0 | STRUCT_ELEMENT];
        let mut size = leaves;
        while size >= 0x80 {
            header.push(u8::try_from(size & 0x7F).unwrap_or(0) | 0x80);
            size >>= 7;
        }
        header.push(u8::try_from(size).unwrap_or(0));
        header
    }
}

/// Where the column order list of a footer starts, and its length in bytes,
/// for a file of `length` bytes whose last eight bytes are `tail`; `None`
/// when the file is no parquet file or too short.
fn order_list(length: u64, tail: [u8; 8], leaves: usize) -> Option<(u64, usize)> {
    if length < 12 || &tail[4..] != b"PAR1" {
        return None;
    }
    let footer = u64::from(u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]));
    let end = length - 8;
    let header = list_header(leaves).len();
    let entries = (leaves * 3) as u64;
    let start = end.saturating_sub(1 + entries + header as u64);
    if end < footer || start < end - footer {
        return None;
    }
    Some((start, header + leaves * 3 + 1))
}

/// Rewrite the total order entries of `block`, a column order list and the
/// stop byte after it. Whether an entry changed; `false` for a block that is
/// not such a list.
fn rewrite_list(block: &mut [u8], leaves: usize) -> bool {
    let header = list_header(leaves);
    if block.len() != header.len() + leaves * 3 + 1
        || block[..header.len()] != header[..]
        || block[block.len() - 1] != 0
    {
        return false;
    }
    let mut changed = false;
    let (first, last) = (header.len(), block.len() - 1);
    for entry in block[first..last].as_chunks_mut::<3>().0 {
        if *entry == [TOTAL_ORDER, 0, 0] {
            entry[0] = TYPE_DEFINED_ORDER;
            changed = true;
        }
    }
    changed
}

/// [`declare_type_defined_orders`] and [`declares_total_order`] on the last
/// bytes of a file still in memory, before they are written. `tail` ends
/// where the file ends. `None` when `tail` does not hold the whole footer, so
/// that the file is to be checked on disk once written.
///
/// # Errors
///
/// When the footer in `tail` cannot be decoded.
pub fn settle_in_memory(
    tail: &mut [u8],
    leaves: usize,
) -> Option<Result<bool, parquet::errors::ParquetError>> {
    let length = tail.len();
    let last: [u8; 8] = tail.get(length.checked_sub(8)?..)?.try_into().ok()?;
    let footer = usize::try_from(u32::from_le_bytes([last[0], last[1], last[2], last[3]])).ok()?;
    if footer + 8 > length {
        return None;
    }
    if let Some((start, len)) = order_list(length as u64, last, leaves) {
        let start = usize::try_from(start).ok()?;
        rewrite_list(&mut tail[start..start + len], leaves);
    }
    let metadata = &tail[length - 8 - footer..length - 8];
    Some(
        parquet::file::metadata::ParquetMetaDataReader::decode_metadata(metadata)
            .map(|metadata| total_order(&metadata)),
    )
}

fn total_order(metadata: &parquet::file::metadata::ParquetMetaData) -> bool {
    use parquet::basic::ColumnOrder;
    metadata
        .file_metadata()
        .column_orders()
        .is_some_and(|orders| {
            orders
                .iter()
                .any(|order| matches!(order, ColumnOrder::IEEE_754_TOTAL_ORDER))
        })
}

/// Rewrite the IEEE total order entries of a finished file's column order
/// list to the type-defined order; see the module documentation.
///
/// The footer is Thrift compact protocol and ends with field 7 of the file
/// metadata: the field header `0x19`, the list header, `leaves` unions of
/// three bytes each (a field header, the empty struct's stop byte and the
/// union's stop byte), and the stop byte of the file metadata. A footer that
/// does not end so is left as it is.
///
/// # Errors
///
/// When the file cannot be read or written.
pub fn declare_type_defined_orders(path: &Path, leaves: usize) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom, Write};
    crate::files::chunked::forget(path);
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)?;
    let length = file.metadata()?.len();
    if length < 12 {
        return Ok(());
    }
    let mut tail = [0u8; 8];
    file.seek(SeekFrom::Start(length - 8))?;
    file.read_exact(&mut tail)?;
    let Some((start, len)) = order_list(length, tail, leaves) else {
        return Ok(());
    };
    let mut block = vec![0u8; len];
    file.seek(SeekFrom::Start(start))?;
    file.read_exact(&mut block)?;
    if rewrite_list(&mut block, leaves) {
        file.seek(SeekFrom::Start(start))?;
        file.write_all(&block)?;
    }
    Ok(())
}

/// Whether the footer of `path` declares an IEEE total order for a column.
///
/// # Errors
///
/// When the file is not a parquet file that can be read.
pub fn declares_total_order(path: &Path) -> Result<bool, parquet::errors::ParquetError> {
    use parquet::file::reader::{FileReader, SerializedFileReader};
    let reader = SerializedFileReader::new(File::open(path)?)?;
    Ok(total_order(reader.metadata()))
}
