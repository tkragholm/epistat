//! Writing parquet files with their columns encoded in parallel and the bytes
//! reaching the file in large writes.
//!
//! [`ParquetSink`] writes the same bytes as parquet's `ArrowWriter` with the
//! same properties and batches. It cuts row groups where `ArrowWriter` cuts
//! them, at the properties' row count, and hands each column writer the same
//! slices in the same order, so every page and every row group is the one
//! `ArrowWriter` would write. What differs is where the work runs: the column
//! writers of a batch encode and compress on the rayon pool instead of one
//! after another on the calling thread.
//!
//! The bytes go through [`create_buffered`]'s buffer of
//! [`WRITE_BUFFER_BYTES`]. parquet's own buffer is 8 KB, so without it a
//! column chunk reaches the file as one write per page and page header, tens
//! of thousands of writes for a large file. On a network share each write can
//! be a round trip, and the writes then bound how fast a file is written.

use std::cell::Cell;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{FieldRef, SchemaRef};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_writer::{
    ArrowColumnChunk, ArrowColumnWriter, ArrowRowGroupWriterFactory, compute_leaves,
};
use parquet::errors::{ParquetError, Result};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;
use parquet::file::writer::SerializedFileWriter;
use rayon::prelude::*;

/// Bytes a written file collects before they go to the operating system.
pub const WRITE_BUFFER_BYTES: usize = 16 << 20;

/// Rows a batch must have before its columns are encoded in parallel. Below
/// it the column writers run one after another on the calling thread, since
/// handing a few thousand rows to the pool costs more than it saves.
const PARALLEL_MIN_ROWS: usize = 8_192;

thread_local! {
    static ON_CALLING_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// Run `f` with the parquet writes it makes on this thread encoded here, one
/// column after another, and not on the rayon pool. For a thread outside the
/// pool while the pool runs long tasks: its writes would wait for them. The
/// bytes written are the same.
pub fn on_calling_thread<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            ON_CALLING_THREAD.set(self.0);
        }
    }
    let _restore = Restore(ON_CALLING_THREAD.replace(true));
    f()
}

/// A file written through a buffer of at most [`WRITE_BUFFER_BYTES`], which
/// grows with what is written, so a small file holds no more memory than its
/// size while many are written at once.
pub struct BufferedFile {
    file: File,
    buffer: Vec<u8>,
}

impl BufferedFile {
    fn drain(&mut self) -> std::io::Result<()> {
        if !self.buffer.is_empty() {
            self.file.write_all(&self.buffer)?;
            self.buffer.clear();
        }
        Ok(())
    }
}

impl Write for BufferedFile {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if self.buffer.len() + bytes.len() > WRITE_BUFFER_BYTES {
            self.drain()?;
        }
        if bytes.len() >= WRITE_BUFFER_BYTES {
            self.file.write_all(bytes)?;
        } else {
            self.buffer.extend_from_slice(bytes);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.drain()?;
        self.file.flush()
    }
}

/// Create `path` for writing, behind a buffer of at most
/// [`WRITE_BUFFER_BYTES`].
///
/// # Errors
///
/// When the file cannot be created.
pub fn create_buffered(path: &Path) -> std::io::Result<BufferedFile> {
    crate::files::chunked::forget(path);
    Ok(BufferedFile {
        file: File::create(path)?,
        buffer: Vec::new(),
    })
}

/// The file of a [`BufferedFile`], with the bytes still in the buffer
/// written.
///
/// # Errors
///
/// When the buffered bytes cannot be written.
pub fn finish_buffered(mut writer: BufferedFile) -> std::io::Result<File> {
    writer.drain()?;
    Ok(writer.file)
}

/// Writes the bytes still buffered of the parquet file at `path` and declares
/// the order of its float columns type-defined, as [`crate::files::footer`]
/// describes. The footer is rewritten in the buffer when the buffer holds it
/// whole, which it does unless the file's last write was of
/// [`WRITE_BUFFER_BYTES`] or more, and otherwise in the file once written.
/// Returns whether the footer still declares an IEEE total order.
///
/// # Errors
///
/// When the bytes cannot be written or the footer cannot be read.
pub fn finish_parquet(mut writer: BufferedFile, path: &Path, leaves: usize) -> Result<bool> {
    let settled = crate::files::footer::settle_in_memory(&mut writer.buffer, leaves);
    writer.drain()?;
    drop(writer.file);
    if let Some(total) = settled {
        return total;
    }
    crate::files::footer::declare_type_defined_orders(path, leaves)?;
    crate::files::footer::declares_total_order(path)
}

/// A parquet file written a batch at a time, its columns encoded in parallel.
pub struct ParquetSink<W: Write + Send> {
    file: SerializedFileWriter<W>,
    factory: ArrowRowGroupWriterFactory,
    schema: SchemaRef,
    max_rows: Option<usize>,
    writers: Option<Vec<ArrowColumnWriter>>,
    buffered_rows: usize,
}

impl<W: Write + Send> ParquetSink<W> {
    /// A sink writing `schema` to `writer` under `properties`.
    ///
    /// # Errors
    ///
    /// When the schema cannot be written as parquet, or the properties ask
    /// for a byte limit on row groups or content-defined chunking, which the
    /// sink does not reproduce.
    pub fn try_new(writer: W, schema: SchemaRef, properties: WriterProperties) -> Result<Self> {
        if properties.max_row_group_bytes().is_some()
            || properties.content_defined_chunking().is_some()
        {
            return Err(ParquetError::General(
                "ParquetSink cuts row groups by row count only".to_owned(),
            ));
        }
        let max_rows = properties.max_row_group_row_count();
        let (file, factory) = ArrowWriter::try_new(writer, schema.clone(), Some(properties))?
            .into_serialized_writer()?;
        Ok(Self {
            file,
            factory,
            schema,
            max_rows,
            writers: None,
            buffered_rows: 0,
        })
    }

    /// Append `batch`, cutting a row group wherever the row count reaches
    /// the limit, as `ArrowWriter::write` does.
    ///
    /// # Errors
    ///
    /// When the batch does not have the sink's schema, or a write fails.
    pub fn write(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let mut remaining = batch.clone();
        loop {
            if self.writers.is_none() {
                let index = self.file.flushed_row_groups().len();
                self.writers = Some(self.factory.create_column_writers(index)?);
            }
            let split_at = match self.max_rows {
                Some(max) if self.buffered_rows + remaining.num_rows() > max => {
                    Some(max - self.buffered_rows)
                }
                _ => None,
            };
            let rest = split_at.map(|at| {
                let rest = remaining.slice(at, remaining.num_rows() - at);
                remaining = remaining.slice(0, at);
                rest
            });
            self.encode(&remaining)?;
            self.buffered_rows += remaining.num_rows();
            if self.max_rows.is_some_and(|max| self.buffered_rows >= max) {
                self.flush()?;
            }
            match rest {
                Some(rest) => remaining = rest,
                None => return Ok(()),
            }
        }
    }

    /// Hand every column of `batch` to its writer.
    fn encode(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.num_columns() != self.schema.fields().len() {
            return Err(ParquetError::ArrowError(format!(
                "Incompatible schema: writer has {} top-level fields but batch has {} columns",
                self.schema.fields().len(),
                batch.num_columns()
            )));
        }
        let leaves = |index: usize| compute_leaves(self.schema.field(index), batch.column(index));
        let parallel = batch.num_rows() >= PARALLEL_MIN_ROWS
            && batch.num_columns() > 1
            && !ON_CALLING_THREAD.get();
        let leaves: Vec<_> = if parallel {
            (0..batch.num_columns())
                .into_par_iter()
                .map(leaves)
                .collect::<Result<Vec<_>>>()?
        } else {
            (0..batch.num_columns())
                .map(leaves)
                .collect::<Result<Vec<_>>>()?
        };
        let leaves: Vec<_> = leaves.into_iter().flatten().collect();
        let writers = self.writers.as_mut().expect("created above");
        if writers.len() != leaves.len() {
            return Err(ParquetError::General(format!(
                "{} column writers for {} leaves",
                writers.len(),
                leaves.len()
            )));
        }
        if parallel {
            writers
                .par_iter_mut()
                .zip(leaves.par_iter())
                .try_for_each(|(writer, leaf)| writer.write(leaf))
        } else {
            writers
                .iter_mut()
                .zip(&leaves)
                .try_for_each(|(writer, leaf)| writer.write(leaf))
        }
    }

    /// Close the row group in progress, if any.
    ///
    /// # Errors
    ///
    /// When a column cannot be closed or written.
    pub fn flush(&mut self) -> Result<()> {
        let Some(writers) = self.writers.take() else {
            return Ok(());
        };
        self.buffered_rows = 0;
        let chunks = if ON_CALLING_THREAD.get() {
            writers
                .into_iter()
                .map(ArrowColumnWriter::close)
                .collect::<Result<Vec<_>>>()?
        } else {
            writers
                .into_par_iter()
                .map(ArrowColumnWriter::close)
                .collect::<Result<Vec<_>>>()?
        };
        let mut row_group = self.file.next_row_group()?;
        for chunk in chunks {
            chunk.append_to_row_group(&mut row_group)?;
        }
        row_group.close()?;
        Ok(())
    }

    /// Append each of `groups`, the columns of the schema, as a row group of
    /// its own, after the one in progress. As many row groups are encoded at
    /// once as the pool has threads for their columns.
    ///
    /// # Errors
    ///
    /// As [`write`](Self::write) and [`flush`](Self::flush).
    pub fn write_row_groups(&mut self, groups: &[Vec<ArrayRef>]) -> Result<()> {
        self.flush()?;
        let columns = self.schema.fields().len().max(1);
        let threads = if ON_CALLING_THREAD.get() {
            1
        } else {
            rayon::current_num_threads()
        };
        for window in groups.chunks(threads.div_ceil(columns)) {
            let first = self.file.flushed_row_groups().len();
            let mut tasks = Vec::with_capacity(window.len() * columns);
            for (index, arrays) in window.iter().enumerate() {
                let writers = self.factory.create_column_writers(first + index)?;
                if arrays.len() != writers.len() {
                    return Err(ParquetError::General(format!(
                        "{} columns for a schema of {}",
                        arrays.len(),
                        writers.len()
                    )));
                }
                tasks.extend(writers.into_iter().zip(self.schema.fields()).zip(arrays));
            }
            let encode =
                |((mut writer, field), array): ((ArrowColumnWriter, &FieldRef), &ArrayRef)| {
                    for leaf in compute_leaves(field, array)? {
                        writer.write(&leaf)?;
                    }
                    writer.close()
                };
            let mut chunks: std::vec::IntoIter<ArrowColumnChunk> = if threads > 1 {
                tasks
                    .into_par_iter()
                    .map(encode)
                    .collect::<Result<Vec<_>>>()
            } else {
                tasks.into_iter().map(encode).collect()
            }?
            .into_iter();
            for _ in window {
                let mut row_group = self.file.next_row_group()?;
                for chunk in chunks.by_ref().take(self.schema.fields().len()) {
                    chunk.append_to_row_group(&mut row_group)?;
                }
                row_group.close()?;
            }
        }
        Ok(())
    }

    /// Put `value` in the file's metadata.
    pub fn append_key_value_metadata(&mut self, value: KeyValue) {
        self.file.append_key_value_metadata(value);
    }

    /// Write the last row group and the footer, and return the writer.
    ///
    /// # Errors
    ///
    /// When a row group or the footer cannot be written.
    pub fn into_inner(mut self) -> Result<W> {
        self.flush()?;
        self.file.into_inner()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::{ArrayRef, Float64Array, Int64Array, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::basic::{Compression, ZstdLevel};

    use super::*;

    fn schema() -> SchemaRef {
        Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, true),
            Field::new("n", DataType::Int64, true),
            Field::new("x", DataType::Float64, true),
        ]))
    }

    fn batch(start: usize, rows: usize) -> RecordBatch {
        let ids: ArrayRef = Arc::new(StringArray::from_iter(
            (start..start + rows).map(|i| (i % 7 != 0).then(|| format!("unit{:05}", i % 9_000))),
        ));
        let n: ArrayRef =
            Arc::new(Int64Array::from_iter((start..start + rows).map(|i| {
                (i % 5 != 0).then_some(i64::try_from(i * 31 % 1_000).unwrap())
            })));
        let x: ArrayRef =
            Arc::new(Float64Array::from_iter((start..start + rows).map(|i| {
                (i % 3 != 0).then_some(f64::from(u32::try_from(i).unwrap()) / 7.0)
            })));
        RecordBatch::try_new(schema(), vec![ids, n, x]).unwrap()
    }

    fn properties(rows: Option<usize>) -> WriterProperties {
        WriterProperties::builder()
            .set_compression(Compression::ZSTD(ZstdLevel::default()))
            .set_max_row_group_row_count(rows)
            .build()
    }

    /// The batches of the test, of sizes on both sides of the parallel
    /// threshold and of the row group limit.
    fn batches() -> Vec<RecordBatch> {
        let mut start = 0;
        [5_000, 65_536, 1, 120_000, 8_192, 70_000, 0, 33_333]
            .iter()
            .map(|&rows| {
                let made = batch(start, rows);
                start += rows;
                made
            })
            .collect()
    }

    #[test]
    fn the_sink_writes_the_bytes_of_arrow_writer() {
        for rows in [Some(100_000), Some(65_536), None] {
            let mut expected =
                ArrowWriter::try_new(Vec::new(), schema(), Some(properties(rows))).unwrap();
            let mut sink = ParquetSink::try_new(Vec::new(), schema(), properties(rows)).unwrap();
            for batch in batches() {
                expected.write(&batch).unwrap();
                sink.write(&batch).unwrap();
            }
            expected.append_key_value_metadata(KeyValue::new("k".into(), "v".to_owned()));
            sink.append_key_value_metadata(KeyValue::new("k".into(), "v".to_owned()));
            let expected = expected.into_inner().unwrap();
            let written = sink.into_inner().unwrap();
            assert!(expected.len() > 1_000);
            assert!(
                expected == written,
                "bytes differ at row group limit {rows:?}"
            );
        }
    }

    #[test]
    fn a_write_on_the_calling_thread_has_the_bytes_of_one_on_the_pool() {
        let write = || {
            let mut sink =
                ParquetSink::try_new(Vec::new(), schema(), properties(Some(65_536))).unwrap();
            for batch in batches() {
                sink.write(&batch).unwrap();
            }
            sink.into_inner().unwrap()
        };
        let pooled = write();
        let here = on_calling_thread(|| {
            assert!(ON_CALLING_THREAD.get());
            write()
        });
        assert!(!ON_CALLING_THREAD.get());
        assert!(pooled == here);
    }

    #[test]
    fn a_flush_cuts_a_row_group_as_arrow_writer_does() {
        let mut expected =
            ArrowWriter::try_new(Vec::new(), schema(), Some(properties(None))).unwrap();
        let mut sink = ParquetSink::try_new(Vec::new(), schema(), properties(None)).unwrap();
        for batch in batches() {
            expected.write(&batch).unwrap();
            expected.flush().unwrap();
            sink.write(&batch).unwrap();
            sink.flush().unwrap();
        }
        assert!(expected.into_inner().unwrap() == sink.into_inner().unwrap());
    }

    #[test]
    fn a_byte_limit_is_refused() {
        let properties = WriterProperties::builder()
            .set_max_row_group_bytes(Some(1 << 20))
            .build();
        assert!(ParquetSink::try_new(Vec::new(), schema(), properties).is_err());
    }
}
