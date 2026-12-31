//! Reading parquet files in a few large reads.
//!
//! parquet's reader of a `File` reads one page at a time: a page header
//! through a buffer of 8 KB, then the page body, each a read of its own, and
//! the footer in two more. A row group of ten columns in pages of 100 KB is
//! hundreds of reads under 64 KB. On a network share each read is a round
//! trip, and the reads bound how fast a file is read.
//!
//! [`ChunkedFile`] is a [`ChunkReader`] that reads what the reader will ask
//! for in pieces of a row group at a time. Given the file's metadata and the
//! columns read, it plans each row group's column chunks as spans, merging
//! neighbours that lie close together, and reads a span whole the first time
//! the reader touches it. A column chunk larger than [`MAX_SPAN_BYTES`] is
//! read in windows of [`WINDOW_BYTES`]. The footer, the page index and the
//! metadata come from one read of the file's tail.
//!
//! parquet's reader decodes a batch of rows column by column, so a batch that
//! crosses into the next row group asks for each column's bytes in the new
//! row group before the next column's bytes in the old. The spans of a row
//! group are therefore held until two later row groups have been read and the
//! spans held come to more than [`MAX_SPAN_BYTES`]: the memory held is about
//! two row groups of the columns read, or more row groups of together at most
//! [`MAX_SPAN_BYTES`], and every span is read once.
//!
//! The bytes handed to the reader are the file's bytes, so what is decoded is
//! what the reader of a `File` decodes.
//!
//! # Files read again
//!
//! A process keeps whole the files it reads again and again, up to
//! [`HELD_BYTES`] in all and [`HELD_FILE_BYTES`] a file, and serves every
//! later read of them from memory. Each file's reads are counted, and a
//! reader that opens a file with [`ChunkedFile::open_for_reading`] once the
//! bytes read from it reach its length reads it whole and keeps it: a file
//! is never read more than twice over, and a file read once, or read again
//! in a few narrow columns, is never read whole. The handles a reader takes
//! for its row groups ([`ChunkedFile::open`]) are served from what is kept
//! and are counted, but do not read a file whole. A file is known by its
//! path, length, time of last change and its inode on Unix or time of
//! creation on Windows, and one that changed in any of them is read afresh;
//! one this process writes is dropped when it is created ([`forget`]). When
//! a file would not fit, the files least recently used are dropped first.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use bytes::{Buf, Bytes};
use parquet::arrow::ProjectionMask;
use parquet::errors::{ParquetError, Result};
use parquet::file::metadata::ParquetMetaData;
use parquet::file::reader::{ChunkReader, Length};

/// Column chunks closer than this are read together, the bytes between them
/// read and dropped. On a share a round trip costs about what a few hundred
/// KB take to transfer.
pub const MERGE_GAP_BYTES: u64 = 256 << 10;

/// The largest span read whole. A larger column chunk is read in windows.
pub const MAX_SPAN_BYTES: u64 = 64 << 20;

/// The size of a window of a column chunk larger than [`MAX_SPAN_BYTES`].
pub const WINDOW_BYTES: u64 = 16 << 20;

/// The bytes read from the end of the file for its footer and metadata.
pub const TAIL_BYTES: u64 = 1 << 20;

/// A read of bytes no span covers, for a page header read before the plan
/// is known.
const LOOSE_BYTES: u64 = 1 << 20;

/// The bytes of the files a process keeps whole for its later reads.
pub const HELD_BYTES: u64 = 4 << 30;

/// The largest file a process keeps whole.
pub const HELD_FILE_BYTES: u64 = 1 << 30;

/// A file as it is on disk now: its path, length, time of last change, and
/// its inode on Unix or time of creation on Windows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Version {
    path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
    identity: u64,
}

impl Version {
    fn of(path: &Path, meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        let identity = std::os::unix::fs::MetadataExt::ino(meta);
        #[cfg(windows)]
        let identity = std::os::windows::fs::MetadataExt::creation_time(meta);
        #[cfg(not(any(unix, windows)))]
        let identity = 0;
        Self {
            path: path.to_path_buf(),
            len: meta.len(),
            modified: meta.modified().ok(),
            identity,
        }
    }
}

/// A file read whole, and when it was last opened.
struct Whole {
    bytes: Bytes,
    used: u64,
}

/// The files kept whole, and the bytes read from each other file.
#[derive(Default)]
struct Kept {
    files: HashMap<Version, Whole>,
    read: HashMap<Version, Arc<AtomicU64>>,
    held: u64,
    clock: u64,
}

impl Kept {
    /// The file's bytes when they are kept, marked as used now.
    fn get(&mut self, version: &Version) -> Option<Bytes> {
        self.clock += 1;
        let clock = self.clock;
        self.files.get_mut(version).map(|whole| {
            whole.used = clock;
            whole.bytes.clone()
        })
    }

    /// The count of bytes read from `version`.
    fn tally(&mut self, version: &Version) -> Arc<AtomicU64> {
        Arc::clone(self.read.entry(version.clone()).or_default())
    }

    /// Whether an opening of `version` for reading is to read it whole: it
    /// fits, and as many bytes as it holds were read from it already.
    fn wants(&self, version: &Version) -> bool {
        version.len <= HELD_FILE_BYTES.min(HELD_BYTES)
            && self
                .read
                .get(version)
                .is_some_and(|read| read.load(Ordering::Relaxed) >= version.len)
    }

    /// Keep `bytes` as `version`, dropping every other version of its path
    /// and the files least recently used until it fits.
    fn insert(&mut self, version: Version, bytes: Bytes) {
        self.forget(&version.path);
        while self.held + version.len > HELD_BYTES {
            let Some(oldest) = self
                .files
                .iter()
                .min_by_key(|(_, whole)| whole.used)
                .map(|(version, _)| version.clone())
            else {
                break;
            };
            if let Some(whole) = self.files.remove(&oldest) {
                self.held -= whole.bytes.len() as u64;
            }
        }
        self.clock += 1;
        self.held += bytes.len() as u64;
        self.files.insert(
            version,
            Whole {
                bytes,
                used: self.clock,
            },
        );
    }

    /// Drop every version of `path`.
    fn forget(&mut self, path: &Path) {
        let held = &mut self.held;
        self.files.retain(|version, whole| {
            let keep = version.path != path;
            if !keep {
                *held -= whole.bytes.len() as u64;
            }
            keep
        });
        self.read.retain(|version, _| version.path != path);
    }
}

static KEPT: Mutex<Option<Kept>> = Mutex::new(None);

fn kept<T>(work: impl FnOnce(&mut Kept) -> T) -> T {
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    work(kept.get_or_insert_with(Kept::default))
}

/// Drop what this process keeps of the file at `path`, which is about to be
/// written.
pub fn forget(path: &Path) {
    kept(|kept| kept.forget(path));
}

/// The bytes of the files this process keeps whole now, at most
/// [`HELD_BYTES`].
#[must_use]
pub fn held_bytes() -> u64 {
    kept(|kept| kept.held)
}

/// Whether this process keeps the file at `path` whole, as it is now.
#[cfg(test)]
pub(crate) fn is_kept(path: &Path) -> bool {
    std::fs::metadata(path).is_ok_and(|meta| {
        let version = Version::of(path, &meta);
        kept(|kept| kept.files.contains_key(&version))
    })
}

/// The bytes this process has read from the file at `path`, as it is now.
#[cfg(test)]
pub(crate) fn bytes_read(path: &Path) -> u64 {
    std::fs::metadata(path).map_or(0, |meta| {
        let version = Version::of(path, &meta);
        kept(|kept| kept.tally(&version).load(Ordering::Relaxed))
    })
}

#[derive(Debug, Clone, Copy)]
struct Span {
    start: u64,
    end: u64,
    row_group: usize,
}

/// Bytes read from the file at an offset, for one row group.
#[derive(Debug)]
struct Piece {
    from: u64,
    bytes: Bytes,
    row_group: usize,
}

#[derive(Debug, Default)]
struct Held {
    /// Bytes read, sorted by their offset in the file.
    pieces: Vec<Piece>,
    tail: Option<(u64, Bytes)>,
    /// The row groups whose spans are held, in the order they were first read.
    row_groups: VecDeque<usize>,
}

/// The fewest row groups whose spans are held.
const HELD_ROW_GROUPS: usize = 2;

impl Held {
    /// Makes `row_group` the latest row group held, dropping the spans of the
    /// earliest while more than [`HELD_ROW_GROUPS`] are held and their bytes
    /// come to more than [`MAX_SPAN_BYTES`].
    fn enter(&mut self, row_group: usize) {
        if self.row_groups.contains(&row_group) {
            return;
        }
        self.row_groups.push_back(row_group);
        let mut bytes: u64 = self
            .pieces
            .iter()
            .map(|piece| piece.bytes.len() as u64)
            .sum();
        while self.row_groups.len() > HELD_ROW_GROUPS && bytes > MAX_SPAN_BYTES {
            let Some(earliest) = self.row_groups.pop_front() else {
                break;
            };
            self.pieces.retain(|piece| {
                let keep = piece.row_group != earliest;
                if !keep {
                    bytes -= piece.bytes.len() as u64;
                }
                keep
            });
        }
    }

    /// The bytes held from `start` to the end of the piece that holds both
    /// `start` and `end`.
    fn covered(&self, start: u64, end: u64) -> Option<Bytes> {
        let at = self.pieces.partition_point(|piece| piece.from <= start);
        let piece = self.pieces.get(at.checked_sub(1)?)?;
        let stop = piece.from + piece.bytes.len() as u64;
        (end <= stop).then(|| {
            piece
                .bytes
                .slice(usize::try_from(start - piece.from).unwrap_or(0)..)
        })
    }

    fn insert(&mut self, from: u64, bytes: Bytes, row_group: usize) {
        let at = self.pieces.partition_point(|piece| piece.from < from);
        self.pieces.insert(
            at,
            Piece {
                from,
                bytes,
                row_group,
            },
        );
    }
}

/// A parquet file read in large reads, for parquet's reader.
#[derive(Debug, Clone)]
pub struct ChunkedFile {
    file: Arc<File>,
    len: u64,
    spans: Arc<[Span]>,
    held: Arc<Mutex<Held>>,
    reads: Arc<AtomicUsize>,
    /// The bytes read from this version of the file in the process.
    tally: Arc<AtomicU64>,
    /// The whole file, when the process keeps it.
    whole: Option<Bytes>,
}

impl ChunkedFile {
    /// Opens `path`. Until [`ChunkedFile::plan`] is given the metadata, a read
    /// near the end of the file reads the whole tail and any other read
    /// reads a megabyte ahead.
    ///
    /// # Errors
    ///
    /// When the file cannot be opened or its length read.
    pub fn open(path: &Path) -> std::io::Result<Self> {
        Self::opened(path, false)
    }

    /// [`ChunkedFile::open`] for a reader that opens the file to read it:
    /// once as many bytes as the file holds were read from it, it is read
    /// whole, and the process keeps it for later reads when it fits (see the
    /// module).
    ///
    /// # Errors
    ///
    /// As [`ChunkedFile::open`].
    pub fn open_for_reading(path: &Path) -> std::io::Result<Self> {
        Self::opened(path, true)
    }

    fn opened(path: &Path, reading: bool) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let meta = file.metadata()?;
        let len = meta.len();
        let version = Version::of(path, &meta);
        let (mut whole, wanted, tally) = kept(|kept| {
            let whole = kept.get(&version);
            let wanted = whole.is_none() && reading && kept.wants(&version);
            (whole, wanted, kept.tally(&version))
        });
        let reads = Arc::new(AtomicUsize::new(0));
        if wanted {
            reads.fetch_add(1, Ordering::Relaxed);
            tally.fetch_add(len, Ordering::Relaxed);
            let mut buffer = vec![0_u8; usize::try_from(len).unwrap_or(usize::MAX)];
            read_exact_at(&file, &mut buffer, 0)?;
            let bytes = Bytes::from(buffer);
            kept(|kept| kept.insert(version, bytes.clone()));
            whole = Some(bytes);
        }
        Ok(Self {
            file: Arc::new(file),
            len,
            spans: Arc::from(Vec::new()),
            held: Arc::new(Mutex::new(Held::default())),
            reads,
            tally,
            whole,
        })
    }

    /// The same file with its reads planned for the column chunks of
    /// `metadata` that `mask` includes, every column for `None`. The tail
    /// already read is kept.
    #[must_use]
    pub fn plan(&self, metadata: &ParquetMetaData, mask: Option<&ProjectionMask>) -> Self {
        let mut spans: Vec<Span> = Vec::new();
        for (row_group, group) in metadata.row_groups().iter().enumerate() {
            let mut chunks: Vec<(u64, u64)> = group
                .columns()
                .iter()
                .enumerate()
                .filter(|(leaf, _)| mask.is_none_or(|mask| mask.leaf_included(*leaf)))
                .filter_map(|(_, column)| {
                    let start = column
                        .dictionary_page_offset()
                        .unwrap_or_else(|| column.data_page_offset());
                    let start = u64::try_from(start).ok()?;
                    let len = u64::try_from(column.compressed_size()).ok()?;
                    Some((start, start.checked_add(len)?))
                })
                .collect();
            chunks.sort_unstable();
            for (start, end) in chunks {
                if let Some(last) = spans.last_mut()
                    && last.row_group == row_group
                    && start >= last.end
                    && start - last.end <= MERGE_GAP_BYTES
                    && end - last.start <= MAX_SPAN_BYTES
                {
                    last.end = end;
                    continue;
                }
                spans.push(Span {
                    start,
                    end,
                    row_group,
                });
            }
        }
        let held = {
            let held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
            Held {
                pieces: Vec::new(),
                tail: held.tail.clone(),
                row_groups: VecDeque::new(),
            }
        };
        Self {
            file: Arc::clone(&self.file),
            len: self.len,
            spans: Arc::from(spans),
            held: Arc::new(Mutex::new(held)),
            reads: Arc::clone(&self.reads),
            tally: Arc::clone(&self.tally),
            whole: self.whole.clone(),
        }
    }

    /// Reads now the spans of row group `row_group`, so that copies of this
    /// file made with [`Clone`] share them. A reader of the row group on
    /// another thread then reads no bytes from the file.
    ///
    /// # Errors
    ///
    /// When the file cannot be read.
    pub fn load_row_group(&self, row_group: usize) -> Result<()> {
        if self.whole.is_some() {
            return Ok(());
        }
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        let spans: Vec<Span> = self
            .spans
            .iter()
            .filter(|span| span.row_group == row_group)
            .copied()
            .collect();
        held.enter(row_group);
        for span in spans {
            if span.end - span.start > MAX_SPAN_BYTES {
                let mut at = span.start;
                while at < span.end {
                    let end = (at + WINDOW_BYTES).min(span.end);
                    if held.covered(at, end).is_none() {
                        let bytes = self.read_at(at, end)?;
                        held.insert(at, bytes, row_group);
                    }
                    at = end;
                }
            } else if held.covered(span.start, span.end).is_none() {
                let bytes = self.read_at(span.start, span.end)?;
                held.insert(span.start, bytes, row_group);
            }
        }
        Ok(())
    }

    /// The reads this file and the plans made from it have made.
    #[cfg(test)]
    pub(crate) fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }

    fn read_at(&self, start: u64, end: u64) -> Result<Bytes> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.tally.fetch_add(end - start, Ordering::Relaxed);
        let len = usize::try_from(end - start)
            .map_err(|_| ParquetError::General(format!("a read of {} bytes", end - start)))?;
        let mut buffer = vec![0_u8; len];
        read_exact_at(&self.file, &mut buffer, start)?;
        Ok(Bytes::from(buffer))
    }

    /// The bytes from `start` to at least `end`, from what is held or read
    /// now: the span that holds `start`, the tail, or a read ahead.
    fn bytes_from(&self, start: u64, end: u64) -> Result<Bytes> {
        if end > self.len {
            return Err(ParquetError::EOF(format!(
                "a read to byte {end} of a file of {} bytes",
                self.len
            )));
        }
        if let Some(whole) = &self.whole {
            return Ok(whole.slice(usize::try_from(start).unwrap_or(usize::MAX)..));
        }
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(bytes) = held.covered(start, end) {
            return Ok(bytes);
        }
        if let Some((at, tail)) = &held.tail
            && start >= *at
        {
            return Ok(tail.slice(usize::try_from(start - at).unwrap_or(0)..));
        }
        let at = self.spans.partition_point(|span| span.start <= start);
        if at > 0 {
            let span = self.spans[at - 1];
            if start < span.end && end <= span.end {
                held.enter(span.row_group);
                let (from, to) = if span.end - span.start > MAX_SPAN_BYTES {
                    (start, (start + WINDOW_BYTES).max(end).min(span.end))
                } else {
                    (span.start, span.end)
                };
                let bytes = self.read_at(from, to)?;
                held.insert(from, bytes.clone(), span.row_group);
                return Ok(bytes.slice(usize::try_from(start - from).unwrap_or(0)..));
            }
        }
        if end.saturating_add(TAIL_BYTES) >= self.len {
            let from = start.min(self.len.saturating_sub(TAIL_BYTES));
            let tail = self.read_at(from, self.len)?;
            held.tail = Some((from, tail.clone()));
            return Ok(tail.slice(usize::try_from(start - from).unwrap_or(0)..));
        }
        let to = (start + LOOSE_BYTES).max(end).min(self.len);
        let bytes = self.read_at(start, to)?;
        Ok(bytes)
    }
}

#[cfg(unix)]
fn read_exact_at(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buffer, offset)
}

#[cfg(windows)]
fn read_exact_at(file: &File, mut buffer: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buffer.is_empty() {
        match file.seek_read(buffer, offset) {
            Ok(0) => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "failed to fill whole buffer",
                ));
            }
            Ok(n) => {
                buffer = &mut buffer[n..];
                offset += n as u64;
            }
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

impl Length for ChunkedFile {
    fn len(&self) -> u64 {
        self.len
    }
}

impl ChunkReader for ChunkedFile {
    type T = bytes::buf::Reader<Bytes>;

    fn get_read(&self, start: u64) -> Result<Self::T> {
        let end = (start + 1).min(self.len);
        Ok(self.bytes_from(start, end.max(start))?.reader())
    }

    fn get_bytes(&self, start: u64, length: usize) -> Result<Bytes> {
        let end = start + length as u64;
        let bytes = self.bytes_from(start, end)?;
        Ok(bytes.slice(..length))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn version(path: &str, len: u64) -> Version {
        Version {
            path: PathBuf::from(path),
            len,
            modified: None,
            identity: 0,
        }
    }

    #[test]
    fn a_file_is_read_whole_once_its_length_was_read() {
        let mut kept = Kept::default();
        let file = version("a", 100);
        assert!(!kept.wants(&file));
        kept.tally(&file).fetch_add(60, Ordering::Relaxed);
        assert!(!kept.wants(&file), "a narrow read is not reason enough");
        kept.tally(&file).fetch_add(40, Ordering::Relaxed);
        assert!(kept.wants(&file));
        assert!(!kept.wants(&version("a", 101)), "another version is new");
        let huge = version("b", HELD_FILE_BYTES + 1);
        kept.tally(&huge)
            .fetch_add(HELD_FILE_BYTES + 1, Ordering::Relaxed);
        assert!(!kept.wants(&huge));
    }

    #[test]
    fn the_least_recently_used_file_goes_first_and_a_new_version_replaces_the_old() {
        let mut kept = Kept::default();
        let third = HELD_BYTES / 3;
        let bytes = || Bytes::from(vec![0_u8; usize::try_from(third).unwrap()]);
        kept.insert(version("a", third), bytes());
        kept.insert(version("b", third), bytes());
        kept.insert(version("c", third), bytes());
        assert!(kept.get(&version("a", third)).is_some());
        kept.insert(version("d", third), bytes());
        assert!(
            kept.get(&version("b", third)).is_none(),
            "b was used least lately"
        );
        assert!(kept.get(&version("a", third)).is_some());
        kept.insert(version("a", third - 1), Bytes::from(vec![0_u8; 1]));
        assert!(kept.get(&version("a", third)).is_none());
        assert_eq!(kept.held, 2 * third + 1);
        kept.forget(Path::new("c"));
        assert_eq!(kept.held, third + 1);
    }
}
