//! Files read in a few large reads, and Parquet read and written as tables.

use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use epistat_core::column::FactorCol;
use epistat_core::{BoolCol, Col, Column, DateCol, Table, TextCol};
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder, RowSelection,
    RowSelector,
};
use parquet::arrow::{ArrowWriter, ProjectionMask};
use parquet::basic::Encoding;
use parquet::file::metadata::PageIndexPolicy;
use parquet::file::properties::WriterProperties;

use super::chunked::{ChunkedFile, is_kept};
use super::footer::declares_total_order;
use crate::tests::held;
use crate::{
    Domain, Error, Frame, ParquetFile, ParquetWriter, ReadSpec, Rows, read_parquet, stack,
    write_parquet,
};

const ROWS: usize = 50_000;
const GROUP_ROWS: usize = 12_000;

/// A file of four columns in row groups of [`GROUP_ROWS`] rows and pages of
/// 1,000 rows, so a row group of a column is a dozen pages.
fn written() -> (tempfile::TempDir, std::path::PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("table.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Utf8, true),
        Field::new("c", DataType::Int64, true),
        Field::new("d", DataType::Utf8, false),
    ]));
    let a: ArrayRef = Arc::new(Int64Array::from_iter_values(
        0..i64::try_from(ROWS).unwrap(),
    ));
    let b: ArrayRef = Arc::new(StringArray::from_iter(
        (0..ROWS).map(|i| (i % 7 != 0).then(|| format!("value {}", i % 113))),
    ));
    let c: ArrayRef = Arc::new(Int64Array::from_iter(
        (0..i64::try_from(ROWS).unwrap()).map(|i| (i % 5 != 0).then_some(i * 31 % 1_000_003)),
    ));
    let d: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..ROWS).map(|i| format!("{i:08x}{}", "x".repeat(i % 40))),
    ));
    let batch = RecordBatch::try_new(schema.clone(), vec![a, b, c, d]).unwrap();
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(GROUP_ROWS))
        .set_data_page_row_count_limit(1_000)
        .set_write_batch_size(1_000)
        .build();
    let mut writer =
        ArrowWriter::try_new(File::create(&path).unwrap(), schema, Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    (dir, path)
}

fn batches<T: parquet::file::reader::ChunkReader + 'static>(
    builder: ParquetRecordBatchReaderBuilder<T>,
) -> Vec<RecordBatch> {
    builder.build().unwrap().map(Result::unwrap).collect()
}

#[test]
fn whole_file_reads_the_same_in_one_read_per_row_group() {
    let (_dir, path) = written();
    let file = File::open(&path).unwrap();
    let expected = batches(ParquetRecordBatchReaderBuilder::try_new(file).unwrap());

    let chunked = ChunkedFile::open(&path).unwrap();
    let metadata = ArrowReaderMetadata::load(&chunked, ArrowReaderOptions::new()).unwrap();
    assert_eq!(
        chunked.reads(),
        1,
        "the footer and metadata come from one read of the tail"
    );
    let planned = chunked.plan(metadata.metadata(), None);
    let read = batches(ParquetRecordBatchReaderBuilder::new_with_metadata(
        planned.clone(),
        metadata.clone(),
    ));
    assert_eq!(read, expected);
    // Row groups in the last megabyte come with the tail.
    let groups = metadata.metadata().num_row_groups();
    assert!(planned.reads() <= 1 + groups, "{} reads", planned.reads());
}

#[test]
fn projections_and_selections_read_the_same() {
    let (_dir, path) = written();
    let options = ArrowReaderOptions::new().with_offset_index_policy(PageIndexPolicy::Optional);
    for leaves in [vec![0], vec![1, 3], vec![0, 2], vec![2]] {
        for (skip, take) in [(0, 10), (5_000, 3_000), (11_999, 2), (30_000, 20_000)] {
            let selection =
                RowSelection::from(vec![RowSelector::skip(skip), RowSelector::select(take)]);
            let file = File::open(&path).unwrap();
            let metadata = ArrowReaderMetadata::load(&file, options.clone()).unwrap();
            let mask = ProjectionMask::leaves(metadata.parquet_schema(), leaves.clone());
            let expected = batches(
                ParquetRecordBatchReaderBuilder::new_with_metadata(file, metadata.clone())
                    .with_projection(mask.clone())
                    .with_row_selection(selection.clone()),
            );

            let chunked = ChunkedFile::open(&path).unwrap();
            let metadata = ArrowReaderMetadata::load(&chunked, options.clone()).unwrap();
            let planned = chunked.plan(metadata.metadata(), Some(&mask));
            let read = batches(
                ParquetRecordBatchReaderBuilder::new_with_metadata(
                    planned.clone(),
                    metadata.clone(),
                )
                .with_projection(mask.clone())
                .with_row_selection(selection),
            );
            assert_eq!(
                read,
                expected,
                "leaves {leaves:?}, rows {skip}..{}",
                skip + take
            );
            // Adjacent columns are one read; columns 0 and 2 lie a column apart.
            let groups_touched = (skip / GROUP_ROWS..=(skip + take - 1) / GROUP_ROWS).count();
            assert!(
                planned.reads() <= 1 + 2 * groups_touched,
                "{} reads",
                planned.reads()
            );
        }
    }
}

#[test]
fn a_loaded_row_group_is_shared_by_copies() {
    let (_dir, path) = written();
    let chunked = ChunkedFile::open(&path).unwrap();
    let metadata = ArrowReaderMetadata::load(&chunked, ArrowReaderOptions::new()).unwrap();
    let planned = chunked.plan(metadata.metadata(), None);
    planned.load_row_group(2).unwrap();
    let before = planned.reads();
    for _ in 0..3 {
        let read = batches(
            ParquetRecordBatchReaderBuilder::new_with_metadata(planned.clone(), metadata.clone())
                .with_row_groups(vec![2]),
        );
        assert_eq!(
            read.iter().map(RecordBatch::num_rows).sum::<usize>(),
            GROUP_ROWS
        );
    }
    assert_eq!(planned.reads(), before);
}

/// A file of several megabytes in row groups of 50,000 rows, read in batches
/// of 30,000, so that most batches cross into the next row group.
#[test]
fn a_batch_across_row_groups_reads_each_row_group_once() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("wide.parquet");
    let rows: u64 = 200_000;
    let fields: Vec<Field> = (0..6)
        .map(|i| Field::new(format!("c{i}"), DataType::Utf8, false))
        .collect();
    let schema = Arc::new(Schema::new(fields));
    let columns: Vec<ArrayRef> = (0..6_u64)
        .map(|column| {
            Arc::new(StringArray::from_iter_values((0..rows).map(|row| {
                format!(
                    "{:016x}",
                    (row * 6 + column).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                )
            }))) as ArrayRef
        })
        .collect();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(50_000))
        .set_dictionary_enabled(false)
        .build();
    let mut writer =
        ArrowWriter::try_new(File::create(&path).unwrap(), schema, Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() > 8 << 20);

    let file = File::open(&path).unwrap();
    let expected = batches(
        ParquetRecordBatchReaderBuilder::try_new(file)
            .unwrap()
            .with_batch_size(30_000),
    );
    let chunked = ChunkedFile::open(&path).unwrap();
    let metadata = ArrowReaderMetadata::load(&chunked, ArrowReaderOptions::new()).unwrap();
    let planned = chunked.plan(metadata.metadata(), None);
    let read = batches(
        ParquetRecordBatchReaderBuilder::new_with_metadata(planned.clone(), metadata.clone())
            .with_batch_size(30_000),
    );
    assert_eq!(read, expected);
    let groups = metadata.metadata().num_row_groups();
    assert_eq!(groups, 4);
    assert!(planned.reads() <= 1 + groups, "{} reads", planned.reads());
}

#[test]
fn a_large_file_of_many_row_groups_is_read_once() {
    // More bytes than the row groups of one handle may hold, in columns of
    // several pages, so that the readers of the row groups come back for more.
    const PER_GROUP: usize = 800_000;
    const GROUPS: usize = 12;
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("large.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
    ]));
    let column = |salt: i64| -> ArrayRef {
        let rows = i64::try_from(PER_GROUP * GROUPS).unwrap();
        Arc::new(Int64Array::from_iter_values(
            (0..rows).map(|row| (row * 2 + salt).wrapping_mul(0x1e37_79b9_7f4a_7c15)),
        ))
    };
    let batch = RecordBatch::try_new(schema.clone(), vec![column(0), column(1)]).unwrap();
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(PER_GROUP))
        .set_dictionary_enabled(false)
        .build();
    let mut writer =
        ArrowWriter::try_new(File::create(&path).unwrap(), schema, Some(properties)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let size = std::fs::metadata(&path).unwrap().len();
    assert!(size > super::chunked::MAX_SPAN_BYTES);

    let read = read_parquet(&path, &ReadSpec::new()).unwrap();
    assert_eq!(read.n_rows(), PER_GROUP * GROUPS);
    // The file once, and its tail for the metadata.
    let bytes = super::chunked::bytes_read(&path);
    assert!(
        bytes <= size + 2 * super::chunked::TAIL_BYTES,
        "{bytes} bytes read of a file of {size}"
    );
}

fn small(rows: i32) -> Table<'static> {
    Table::builder()
        .col("n", (0..rows).collect::<Vec<_>>())
        .col("x", (0..rows).map(f64::from).collect::<Vec<_>>())
        .build()
        .unwrap()
}

#[test]
fn a_file_read_over_once_is_kept_and_a_changed_one_read_afresh() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("table.parquet");
    let table = small(5_000);
    write_parquet(&table, &path, 1_000).unwrap();
    assert!(!declares_total_order(&path).unwrap());
    // The first opening reads what it asks for.
    assert_eq!(
        held(&read_parquet(&path, &ReadSpec::new()).unwrap()),
        held(&table)
    );
    assert!(!is_kept(&path));
    // The file read once over, the next opening reads it whole and keeps it.
    let narrow = ReadSpec::new().columns(&["n"]);
    assert_eq!(
        held(&read_parquet(&path, &narrow).unwrap()),
        held(&table.project(&["n"]).unwrap())
    );
    assert!(is_kept(&path));
    let file = ChunkedFile::open(&path).unwrap();
    ArrowReaderMetadata::load(&file, ArrowReaderOptions::new()).unwrap();
    assert_eq!(file.reads(), 0, "a kept file is served from memory");
    assert_eq!(
        held(&read_parquet(&path, &ReadSpec::new()).unwrap()),
        held(&table)
    );
    // Written again, the file is read from disk.
    write_parquet(&small(10), &path, 1_000).unwrap();
    assert!(!is_kept(&path));
    assert_eq!(
        held(&read_parquet(&path, &ReadSpec::new()).unwrap()),
        held(&small(10))
    );
}

/// A table of every kind, with nulls, whose `person` rises through the rows.
fn every_kind(rows: usize) -> Table<'static> {
    let one_in = |every: usize| (0..rows).map(move |row| (row % every != 0).then_some(row));
    let whole = |row: usize| i32::try_from(row).unwrap();
    let person: Vec<String> = (0..rows).map(|row| format!("p{:04}", row / 5)).collect();
    let days = one_in(4).map(|row| row.map(|row| whole(row) - 40));
    let texts: Vec<Option<String>> = one_in(6)
        .map(|row| row.map(|row| format!("t{}", row % 9)))
        .collect();
    let codes: Vec<Option<u32>> = one_in(8)
        .map(|row| row.map(|row| u32::try_from(row % 2).unwrap()))
        .collect();
    Table::new([
        ("person", Column::Text(TextCol::from_vec(person))),
        (
            "f64",
            Column::F64(
                one_in(3)
                    .map(|row| row.map(|row| f64::from(whole(row)) / 7.0))
                    .collect(),
            ),
        ),
        (
            "i32",
            Column::I32(one_in(5).map(|row| row.map(whole)).collect()),
        ),
        (
            "i64",
            Column::I64(
                one_in(7)
                    .map(|row| row.map(|row| i64::from(whole(row)) << 33))
                    .collect(),
            ),
        ),
        (
            "u32",
            Column::U32(
                one_in(9)
                    .map(|row| row.map(|row| u32::MAX - u32::try_from(row).unwrap()))
                    .collect(),
            ),
        ),
        (
            "u64",
            Column::U64(
                one_in(9)
                    .map(|row| row.map(|row| u64::MAX - row as u64))
                    .collect(),
            ),
        ),
        (
            "bool",
            Column::Bool(one_in(11).map(|row| row.map(|row| row % 3 == 0)).collect()),
        ),
        (
            "day",
            Column::Date(DateCol::unix_i32(days.collect::<Col<_>>())),
        ),
        ("text", Column::Text(TextCol::from_options(&texts))),
        (
            "factor",
            Column::Factor(FactorCol::new(Col::from_options(&codes), ["no", "yes"]).unwrap()),
        ),
    ])
    .unwrap()
}

fn write_kinds(rows: usize, group_rows: usize) -> (tempfile::TempDir, PathBuf, Table<'static>) {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("kinds.parquet");
    let table = every_kind(rows);
    write_parquet(&table, &path, group_rows).unwrap();
    // A factor is stored as text.
    let factor = table.factor("factor").unwrap();
    let text: TextCol = (0..rows).map(|row| factor.label(row)).collect();
    let stored = table.put("factor", Column::Text(text)).unwrap();
    (folder, path, stored)
}

#[test]
fn every_kind_is_read_as_it_was_written() {
    for (rows, group_rows) in [
        (0, 10),
        (1, 10),
        (1_000, 1_000),
        (1_000, 77),
        (70_000, 70_000),
    ] {
        let (_folder, path, stored) = write_kinds(rows, group_rows);
        let read = read_parquet(&path, &ReadSpec::new()).unwrap();
        assert_eq!(
            held(&read),
            held(&stored),
            "{rows} rows in groups of {group_rows}"
        );
        let file = ParquetFile::open(&path).unwrap();
        assert_eq!(file.n_rows(), rows);
        assert_eq!(file.n_row_groups(), rows.div_ceil(group_rows));
        // The columns asked for, in the order asked for, a repeat refused.
        let some = ReadSpec::new().columns(&["text", "i32"]);
        assert_eq!(
            held(&file.read(&some).unwrap()),
            held(&stored.project(&["text", "i32"]).unwrap())
        );
        assert!(
            file.read(&ReadSpec::new().columns(&["i32", "i32"]))
                .is_err()
        );
        let missing = file.read(&ReadSpec::new().columns(&["none"]));
        assert!(matches!(missing, Err(Error::NoColumn { .. })));
    }
}

#[test]
fn row_groups_are_read_in_the_order_asked_for() {
    let (_folder, path, stored) = write_kinds(300, 100);
    let file = ParquetFile::open(&path).unwrap();
    let read = file.read_row_groups(&[2, 0], &ReadSpec::new()).unwrap();
    let rows: Vec<u32> = (200..300).chain(0..100).collect();
    assert_eq!(held(&read), held(&stored.take(&rows).unwrap()));
    assert_eq!(
        held(&file.read_row_groups(&[], &ReadSpec::new()).unwrap()),
        held(&stored.take(&[]).unwrap())
    );
}

/// Whether a row is kept, by its number.
type Keep = fn(i32) -> Option<bool>;

#[test]
fn the_rows_kept_are_those_of_the_filter() {
    let (_folder, path, stored) = write_kinds(1_000, 500);
    let file = ParquetFile::open(&path).unwrap();
    let keeps: [Keep; 6] = [
        |_| Some(false),
        |_| Some(true),
        |row| Some(row % 100 < 3),
        |row| Some(row % 3 != 0),
        |row| (row % 2 == 0).then_some(row % 5 == 0),
        |row| Some(row == 499),
    ];
    for keep in keeps {
        for spec in [
            ReadSpec::new(),
            ReadSpec::new().columns(&["text", "i32", "person", "factor"]),
            ReadSpec::new().columns(&["person", "i32"]),
        ] {
            for group in 0..2 {
                let read = file
                    .read_row_group_where(group, &spec, &["person", "i32"], |keys| {
                        assert_eq!(keys.names().collect::<Vec<_>>(), ["person", "i32"]);
                        assert_eq!(keys.n_rows(), 500);
                        Ok::<BoolCol<'_>, Error>((0..500).map(keep).collect())
                    })
                    .unwrap();
                let first = u32::try_from(500 * group).unwrap();
                let rows: Vec<u32> = (0..500)
                    .filter(|&row| keep(row) == Some(true))
                    .map(|row| first + u32::try_from(row).unwrap())
                    .collect();
                let whole = file.read_row_groups(&[0, 1], &spec).unwrap();
                assert_eq!(held(&read), held(&whole.take(&rows).unwrap()));
                assert_eq!(
                    held(&whole),
                    held(&stored.project(&whole.names().collect::<Vec<_>>()).unwrap())
                );
            }
        }
    }
}

#[test]
fn the_rows_kept_of_a_large_row_group_are_those_of_the_filter() {
    let rows: Vec<i32> = (0..200_000).collect();
    let stored = Rows::of(&rows)
        .col("row", |&row| row)
        .col("text", |&row| (row % 7 > 0).then(|| format!("t{row}")))
        .table()
        .unwrap();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("large.parquet");
    write_parquet(&stored, &path, rows.len()).unwrap();
    let file = ParquetFile::open(&path).unwrap();
    // More than half of the rows, and fewer.
    for every in [1, 3] {
        let keep = |row: i32| row % 4 < 4 - every;
        let read = file
            .read_row_group_where(0, &ReadSpec::new(), &["row"], |keys| {
                let rows = keys.i32("row")?.values().iter();
                Ok::<_, Error>(rows.map(|&row| keep(row)).collect())
            })
            .unwrap();
        let kept: BoolCol<'_> = rows.iter().map(|&row| keep(row)).collect();
        assert_eq!(held(&read), held(&stored.filter(&kept).unwrap()));
    }
}

/// Row groups of [`GROUP_ROWS`] rows whose columns begin in pages of dictionary
/// codes and go on in plain ones, with nulls in the ids and text on both sides
/// of what a view holds itself.
fn mixed_pages() -> (tempfile::TempDir, PathBuf, RecordBatch) {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("mixed.parquet");
    let rows = 0..i32::try_from(4 * GROUP_ROWS).unwrap();
    let one_in = |of: i32| rows.clone().map(move |row| (row % of != 1).then_some(row));
    let id = one_in(23).map(|row| row.map(|row| format!("p{:06}", row * 7919 % 100_003)));
    let long = one_in(4).map(|row| row.map(|row| "xy".repeat(usize::try_from(row % 9).unwrap())));
    let columns: Vec<(&str, ArrayRef)> = vec![
        ("id", Arc::new(id.collect::<StringArray>())),
        ("row", Arc::new(rows.clone().collect::<Int32Array>())),
        ("long", Arc::new(long.collect::<StringArray>())),
        ("none", Arc::new(StringArray::new_null(rows.len()))),
        (
            "cost",
            Arc::new(
                one_in(5)
                    .map(|row| row.map(f64::from))
                    .collect::<Float64Array>(),
            ),
        ),
        (
            "flag",
            Arc::new(
                one_in(6)
                    .map(|row| row.map(|row| row % 4 == 0))
                    .collect::<BooleanArray>(),
            ),
        ),
    ];
    let batch = RecordBatch::try_from_iter_with_nullable(
        columns
            .into_iter()
            .map(|(name, column)| (name, column, true)),
    )
    .unwrap();
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(GROUP_ROWS))
        .set_data_page_row_count_limit(700)
        .set_write_batch_size(100)
        .set_dictionary_page_size_limit(8_000)
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(&path).unwrap(),
        batch.schema(),
        Some(properties),
    )
    .unwrap();
    writer.write(&batch).unwrap();
    let footer = writer.close().unwrap();
    let encodings: Vec<_> = footer.row_group(0).column(0).encodings().collect();
    assert!(encodings.contains(&Encoding::PLAIN) && encodings.contains(&Encoding::RLE_DICTIONARY));
    (folder, path, batch)
}

/// Whether a row is kept, by its number and whether it has an id.
type KeepRow = fn(usize, bool) -> bool;

#[test]
fn the_rows_kept_do_not_depend_on_how_they_are_reached() {
    let (_folder, path, stored) = mixed_pages();
    let file = ParquetFile::open(&path).unwrap();
    assert_eq!(file.n_row_groups(), 4);
    let keeps: [(&str, KeepRow); 10] = [
        ("no row", |_, _| false),
        ("every row", |_, _| true),
        ("one row", |row, _| row == 11_999),
        ("the last row of each row group", |row, _| {
            row % GROUP_ROWS == GROUP_ROWS - 1
        }),
        ("one row group whole and none of the rest", |row, _| {
            row / GROUP_ROWS == 2
        }),
        ("one run", |row, _| (3_000..3_900).contains(&row)),
        ("runs far apart", |row, _| row % 1_500 < 40),
        ("few rows", |row, _| row * 31 % 97 < 3),
        ("most rows", |row, _| row * 31 % 97 > 3),
        ("the rows without an id", |_, id| !id),
    ];
    let whole = file.read(&ReadSpec::new()).unwrap();
    for (what, keep) in keeps {
        let kept: Vec<bool> = (0..whole.n_rows())
            .map(|row| keep(row, whole.text("id").unwrap().is_valid(row)))
            .collect();
        // By the ids and the row, which are then read before the rest.
        let read: Vec<Table<'_>> = (0..4)
            .map(|group| {
                let first = group * GROUP_ROWS;
                file.read_row_group_where(group, &ReadSpec::new(), &["id", "row"], |keys| {
                    let id = keys.text("id")?;
                    let mask = (0..id.len()).map(|row| keep(first + row, id.is_valid(row)));
                    Ok::<_, Error>(mask.collect())
                })
                .unwrap()
            })
            .collect();
        let expected = whole.filter(&BoolCol::new(&kept)).unwrap();
        assert_eq!(held(&stack(&read).unwrap()), held(&expected), "{what}");
        // The arrays are those of the writer, of its types.
        let arrow = arrow_select::filter::filter_record_batch(&stored, &kept.clone().into());
        let (arrow, mut from) = (arrow.unwrap(), 0);
        for group in 0..4 {
            let of = GROUP_ROWS * group..GROUP_ROWS * (group + 1);
            let mask: BoolCol<'_> = kept[of].iter().copied().collect();
            let columns = file
                .kept_rows(group, &[5, 0, 2, 3, 4], &[0], |_| Ok::<_, Error>(mask))
                .unwrap();
            for (column, at) in columns.iter().zip([5, 0, 2, 3, 4]) {
                let expected = arrow.column(at).slice(from, column.len());
                assert_eq!(column.as_ref(), expected.as_ref(), "{what}");
            }
            from += columns[0].len();
        }
        assert_eq!(from, arrow.num_rows());
    }
}

#[test]
fn an_answer_that_does_not_fit_the_row_group_is_refused() {
    let (_folder, path, _) = write_kinds(100, 50);
    let file = ParquetFile::open(&path).unwrap();
    let spec = ReadSpec::new().columns(&["i32"]);
    let short = file.read_row_group_where(0, &spec, &["i32"], |_| {
        Ok::<_, Error>(BoolCol::from(&[true]).into_static())
    });
    assert!(matches!(short, Err(Error::Input(_))));
    let absent = file.read_row_group_where(0, &spec, &["person"], |_| -> Result<_, Error> {
        unreachable!("the key is not read")
    });
    assert!(matches!(absent, Err(Error::NoColumn { .. })));
    // What the caller's rule returns comes back as it is.
    let stopped = file.read_row_group_where(0, &spec, &["i32"], |_| {
        Err(Error::Undefined("stop".to_owned()))
    });
    assert!(matches!(stopped, Err(Error::Undefined(message)) if message == "stop"));
}

#[test]
fn ids_are_read_as_codes_of_their_domain() {
    let (_folder, path, stored) = write_kinds(1_000, 300);
    let people = Domain::from_columns(&[stored.text("person").unwrap()]).unwrap();
    let spec = ReadSpec::new()
        .columns(&["i32", "person"])
        .ids("person", &people);
    let read = read_parquet(&path, &spec).unwrap();
    let person = read.factor("person").unwrap();
    assert!(people.is_of(person));
    let coded = people.encode(stored.text("person").unwrap()).unwrap();
    assert_eq!(person.codes(), coded.codes());
    let file = ParquetFile::open(&path).unwrap();
    let kept = file
        .read_row_group_where(1, &spec, &["person"], |keys| {
            Ok::<_, Error>(
                keys.factor("person")?
                    .codes()
                    .iter()
                    .map(|code| Some(code? % 20 == 0))
                    .collect(),
            )
        })
        .unwrap();
    assert_eq!(kept.n_rows(), 15);
    assert!(people.is_of(kept.factor("person").unwrap()));
    // An id the domain lacks is an error that names the column.
    let some = Domain::from_ids(["p0001"]).unwrap();
    let unknown = read_parquet(&path, &ReadSpec::new().ids("person", &some)).unwrap_err();
    assert!(unknown.to_string().contains("person"), "{unknown}");
    // So is a domain for a column that is not text.
    assert!(read_parquet(&path, &ReadSpec::new().ids("i32", &some)).is_err());
}

#[test]
fn the_footer_tells_an_empty_column_and_the_size_in_memory() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("nulls.parquet");
    let nulls = |some: usize| {
        (0..100)
            .map(|row| (row < some).then_some(1.5))
            .collect::<Vec<Option<f64>>>()
    };
    let table = Table::builder()
        .col("none", nulls(0))
        .col("one", nulls(1))
        .col("text", vec!["abc"; 100])
        .col("bool", vec![true; 100])
        .build()
        .unwrap();
    write_parquet(&table, &path, 40).unwrap();
    let file = ParquetFile::open(&path).unwrap();
    assert!(file.all_null("none").unwrap());
    assert!(!file.all_null("one").unwrap());
    assert!(file.all_null("other").is_err());
    let sizes: Vec<usize> = (0..4).map(|column| file.decoded_size(0, column)).collect();
    assert_eq!(sizes, [325, 325, 285, 10]);
    write_parquet(&table.take(&[]).unwrap(), &path, 40).unwrap();
    assert!(!ParquetFile::open(&path).unwrap().all_null("none").unwrap());
}

#[test]
fn a_file_that_cannot_be_read_is_named() {
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("not-parquet");
    assert!(read_parquet(&path, &ReadSpec::new()).is_err());
    std::fs::write(&path, "id,x\n1,2\n").unwrap();
    let error = read_parquet(&path, &ReadSpec::new()).unwrap_err();
    assert!(error.to_string().contains("not-parquet"), "{error}");
    assert!(write_parquet(&small(1), Path::new("/no/such/folder/x"), 10).is_err());
    assert!(write_parquet(&small(1), &path, 0).is_err());
}

/// Tables written one after another are the rows of one file, a factor as
/// text, cut into row groups wherever the tables end.
#[test]
fn a_file_is_written_a_table_at_a_time() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parts.parquet");
    let sexes = Domain::from_ids(["f", "m"]).unwrap();
    let part = |codes: Vec<u32>, cost: Vec<Option<f64>>| {
        Table::builder()
            .col("sex", Column::Factor(sexes.factor(codes).unwrap()))
            .col("cost", cost)
            .build()
            .unwrap()
    };
    let mut file = ParquetWriter::create(&path, 4).unwrap();
    file.write(&part(vec![], vec![])).unwrap();
    file.write(&part(vec![0, 1, 1], vec![Some(1.0), Some(2.0), Some(3.0)]))
        .unwrap();
    file.write(&part(vec![1, 0], vec![None, Some(5.0)]))
        .unwrap();
    file.finish().unwrap();
    let file = ParquetFile::open(&path).unwrap();
    assert_eq!((file.n_row_groups(), file.row_group_rows(0)), (2, 4));
    let read = file.read(&ReadSpec::new()).unwrap();
    let sex: Vec<_> = read.text("sex").unwrap().iter().collect();
    assert_eq!(sex, [Some("f"), Some("m"), Some("m"), Some("m"), Some("f")]);
    let cost: Vec<_> = read.f64("cost").unwrap().iter().collect();
    assert_eq!(cost, [Some(1.0), Some(2.0), Some(3.0), None, Some(5.0)]);
    assert!(!declares_total_order(&path).unwrap());
}

/// A table with other columns ends the file, and a file without a table is
/// refused.
#[test]
fn a_file_written_in_parts_keeps_its_columns() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("parts.parquet");
    let mut file = ParquetWriter::create(&path, 4).unwrap();
    file.write(&Table::builder().col("year", vec![2020]).build().unwrap())
        .unwrap();
    let other = Table::builder().col("year", vec![2020.5]).build().unwrap();
    let message = file.write(&other).unwrap_err().to_string();
    assert!(
        message.contains("year (Float64) follows one of year (Int32)"),
        "{message}"
    );
    assert!(file.finish().is_err());
    let empty = ParquetWriter::create(&path, 4).unwrap();
    assert!(empty.finish().is_err());
    assert!(ParquetWriter::create(&path, 0).is_err());
}

#[test]
fn the_columns_a_file_has_are_read_in_the_order_named() {
    let (_dir, path) = written();
    let names = ["d", "z", "a"];
    let spec = ReadSpec::new().present(&names);
    let read = read_parquet(&path, &spec).unwrap();
    assert_eq!(read.names().collect::<Vec<_>>(), ["d", "a"]);
    assert_eq!(read.n_rows(), ROWS);
    assert!(read_parquet(&path, &spec.columns(&names)).is_err());
}

/// The kept rows of every row group in file order, as the file read whole
/// and filtered; a file without rows has its columns.
#[test]
fn the_rows_kept_of_a_whole_file_are_those_of_a_filter() {
    let (dir, path) = written();
    let file = ParquetFile::open(&path).unwrap();
    let spec = ReadSpec::new().columns(&["d", "b", "a"]);
    let keep = |found: &Table<'static>| {
        let kept = found.text("b")?.iter().map(|text| text == Some("value 3"));
        Ok::<_, Error>(kept.collect::<BoolCol<'static>>())
    };
    let whole = file.read(&spec).unwrap();
    let mask = keep(&whole).unwrap();
    let kept = file.read_where(&spec, &["b"], keep).unwrap();
    assert!(kept.n_rows() > 100);
    assert_eq!(held(&kept), held(&whole.filter(&mask).unwrap()));
    assert!(file.read_where(&spec, &["c"], keep).is_err());

    let empty = dir.path().join("empty.parquet");
    write_parquet(&whole.take(&[]).unwrap(), &empty, 4).unwrap();
    let empty = ParquetFile::open(&empty).unwrap();
    let none = empty.read_where(&spec, &["b"], keep).unwrap();
    assert!(none.names().eq(["d", "b", "a"]));
    assert_eq!(none.n_rows(), 0);
}
