//! Record batches read as tables and written back: each Arrow type of the
//! crate's table to its column, nulls and slices kept, the refusals, and the
//! round trip.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int8Type, Int32Type, UInt32Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Date64Array, DictionaryArray,
    DurationMicrosecondArray, DurationMillisecondArray, DurationNanosecondArray,
    DurationSecondArray, Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeStringArray, RecordBatch, StringArray, StringViewArray, Time32MillisecondArray,
    Time32SecondArray, Time64MicrosecondArray, Time64NanosecondArray, TimestampSecondArray,
    UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::Buffer;
use arrow_schema::DataType;
use epistat_arrow::{Error, column, record_batch, table};
use epistat_core::{
    BoolCol, Classify, Col, Column, ColumnKind, Concept, Day, InputError, PackedText, Table,
    TextCol,
};

fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
    RecordBatch::try_from_iter(columns).expect("a batch")
}

/// The array as a column, which shares its buffers.
fn read(array: impl Array + 'static) -> Column<'static> {
    column("x", &array).expect("a column")
}

/// The addresses of an array's value and offset buffers.
fn addresses(array: &dyn Array) -> Vec<*const u8> {
    let data = array.to_data();
    data.buffers().iter().map(Buffer::as_ptr).collect()
}

#[test]
fn each_type_reads_into_its_column_and_the_wide_ones_share_its_memory() {
    let cases: Vec<(ArrayRef, ColumnKind)> = vec![
        (Arc::new(Float64Array::from(vec![1.5])), ColumnKind::F64),
        (Arc::new(Int32Array::from(vec![1])), ColumnKind::I32),
        (Arc::new(Int64Array::from(vec![1])), ColumnKind::I64),
        (Arc::new(UInt32Array::from(vec![1])), ColumnKind::U32),
        (Arc::new(UInt64Array::from(vec![1])), ColumnKind::U64),
        (Arc::new(Float32Array::from(vec![1.5])), ColumnKind::F64),
        (Arc::new(Int8Array::from(vec![1])), ColumnKind::I32),
        (Arc::new(Int16Array::from(vec![1])), ColumnKind::I32),
        (Arc::new(UInt8Array::from(vec![1])), ColumnKind::U32),
        (Arc::new(UInt16Array::from(vec![1])), ColumnKind::U32),
        (Arc::new(BooleanArray::from(vec![true])), ColumnKind::Bool),
        (Arc::new(StringArray::from(vec!["a"])), ColumnKind::Text),
        (
            Arc::new(LargeStringArray::from(vec!["a"])),
            ColumnKind::Text,
        ),
        (Arc::new(StringViewArray::from(vec!["a"])), ColumnKind::Text),
        (Arc::new(Date32Array::from(vec![1])), ColumnKind::Date),
    ];
    for (array, kind) in cases {
        let data_type = array.data_type().clone();
        let col = read(array.clone());
        assert_eq!(col.kind(), kind, "{data_type}");
        let copied = matches!(
            data_type,
            DataType::Float32
                | DataType::Int8
                | DataType::Int16
                | DataType::UInt8
                | DataType::UInt16
        );
        let back = epistat_arrow::array("x", &col).expect("an array");
        let shares = addresses(&back) == addresses(&array);
        assert_eq!(shares, !copied, "{data_type}");
        if !copied {
            assert_eq!(back.data_type(), &data_type);
        }
    }
}

#[test]
fn widened_values_are_exact_and_keep_their_nulls() {
    let Column::F64(f) = read(Float32Array::from(vec![Some(0.1_f32), None])) else {
        panic!("a number column");
    };
    assert_eq!(f.get(0), Some(f64::from(0.1_f32)));
    assert_eq!(f.get(1), None);
    let Column::I32(i) = read(Int8Array::from(vec![None, Some(-128_i8)])) else {
        panic!("an integer column");
    };
    assert_eq!((i.get(0), i.get(1)), (None, Some(-128)));
    let Column::U32(u) = read(UInt16Array::from(vec![Some(65_535_u16)])) else {
        panic!("an integer column");
    };
    assert_eq!(u.get(0), Some(65_535));
}

#[test]
fn a_slice_of_an_array_reads_its_own_rows_and_nulls() {
    let ints = Int64Array::from(vec![Some(1), None, Some(3), Some(4), None]);
    let Column::I64(c) = read(ints.slice(1, 3)) else {
        panic!("an integer column");
    };
    assert_eq!(c.iter().collect::<Vec<_>>(), [None, Some(3), Some(4)]);
    let flags = BooleanArray::from(vec![Some(true), None, Some(false), Some(true)]);
    let Column::Bool(b) = read(flags.slice(1, 3)) else {
        panic!("a flag column");
    };
    assert_eq!(
        b.iter().collect::<Vec<_>>(),
        [None, Some(false), Some(true)]
    );
    let words = StringArray::from(vec![Some("a"), None, Some("cc"), Some("d")]);
    let Column::Text(t) = read(words.slice(1, 2)) else {
        panic!("a text column");
    };
    assert_eq!(t.iter().collect::<Vec<_>>(), [None, Some("cc")]);
}

#[test]
fn text_of_every_layout_reads_the_same() {
    let values = vec![
        Some("alpha"),
        None,
        Some(""),
        Some("a longer value than twelve bytes"),
    ];
    let layouts: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(values.clone())),
        Arc::new(LargeStringArray::from(values.clone())),
        Arc::new(StringViewArray::from(values.clone())),
    ];
    for array in layouts {
        let data_type = array.data_type().clone();
        let Column::Text(t) = read(array) else {
            panic!("a text column");
        };
        assert_eq!(t.iter().collect::<Vec<_>>(), values, "{data_type}");
    }
}

#[test]
fn dictionaries_become_factors_with_their_levels() {
    let levels = Arc::new(StringArray::from(vec!["low", "high"]));
    let int32 = DictionaryArray::<Int32Type>::try_new(
        Int32Array::from(vec![Some(1), None, Some(0)]),
        levels.clone(),
    )
    .expect("a dictionary");
    let int8 =
        DictionaryArray::<Int8Type>::try_new(Int8Array::from(vec![Some(1), None, Some(0)]), levels)
            .expect("a dictionary");
    for array in [Arc::new(int32) as ArrayRef, Arc::new(int8)] {
        let data_type = array.data_type().clone();
        let Column::Factor(f) = read(array) else {
            panic!("a factor column");
        };
        assert_eq!(
            f.codes().iter().collect::<Vec<_>>(),
            [Some(1), None, Some(0)],
            "{data_type}"
        );
        assert_eq!(
            f.levels().iter().collect::<Vec<_>>(),
            [Some("low"), Some("high")]
        );
    }
}

#[test]
fn a_dictionary_with_repeated_or_null_levels_is_refused() {
    for levels in [vec![Some("a"), Some("a")], vec![Some("a"), None]] {
        let dictionary = DictionaryArray::<Int32Type>::try_new(
            Int32Array::from(vec![0, 1]),
            Arc::new(StringArray::from(levels.clone())),
        )
        .expect("a dictionary");
        let data = batch(vec![("group", Arc::new(dictionary))]);
        let error = table(&data).expect_err("bad levels");
        assert!(
            matches!(&error, Error::Input(InputError::InColumn { name, .. }) if name == "group"),
            "{levels:?}: {error:?}"
        );
    }
}

#[test]
fn dates_are_unix_days_and_instants_are_refused() {
    let Column::Date(d) = read(Date32Array::from(vec![Some(19_000), None])) else {
        panic!("a date column");
    };
    assert_eq!(d.day(0), Day::from_unix_days(19_000));
    assert_eq!(d.day(1), None);
    let refused: Vec<(&str, ArrayRef)> = vec![
        ("when", Arc::new(Date64Array::from(vec![0]))),
        ("stamp", Arc::new(TimestampSecondArray::from(vec![0]))),
        (
            "coded",
            Arc::new(
                DictionaryArray::<Int32Type>::try_new(
                    Int32Array::from(vec![0]),
                    Arc::new(Int64Array::from(vec![7])),
                )
                .expect("a dictionary"),
            ),
        ),
    ];
    for (name, array) in refused {
        let data = batch(vec![(name, array)]);
        let error = table(&data).expect_err("an unsupported type");
        assert!(
            matches!(&error, Error::ColumnType { column, .. } if column == name),
            "{error:?}"
        );
        assert_eq!(error.code(), Concept::ColumnKind);
        assert_eq!(error.origin(), "epistat-arrow");
        assert!(error.to_string().contains(name));
    }
}

#[test]
fn times_of_day_and_lengths_of_time_are_the_numbers_held() {
    let number = [Some(49_500), None];
    let narrow: Vec<ArrayRef> = vec![
        Arc::new(Time32SecondArray::from(number.to_vec())),
        Arc::new(Time32MillisecondArray::from(number.to_vec())),
    ];
    for array in narrow {
        let data = table(&batch(vec![("at", array)])).expect("a table");
        assert_eq!(data.i32("at").unwrap().iter().collect::<Vec<_>>(), number);
    }
    let number = number.map(|number| number.map(i64::from));
    let wide: Vec<ArrayRef> = vec![
        Arc::new(Time64MicrosecondArray::from(number.to_vec())),
        Arc::new(Time64NanosecondArray::from(number.to_vec())),
        Arc::new(DurationSecondArray::from(number.to_vec())),
        Arc::new(DurationMillisecondArray::from(number.to_vec())),
        Arc::new(DurationMicrosecondArray::from(number.to_vec())),
        Arc::new(DurationNanosecondArray::from(number.to_vec())),
    ];
    for array in wide {
        let data = table(&batch(vec![("at", array)])).expect("a table");
        assert_eq!(data.i64("at").unwrap().iter().collect::<Vec<_>>(), number);
    }
}

#[test]
fn two_columns_of_one_name_are_refused() {
    let data = batch(vec![
        ("x", Arc::new(Int32Array::from(vec![1])) as ArrayRef),
        ("x", Arc::new(Int32Array::from(vec![2])) as ArrayRef),
    ]);
    let error = table(&data).expect_err("a repeated name");
    assert_eq!(error.code(), Concept::Duplicate);
}

#[test]
fn a_batch_survives_the_round_trip() {
    let levels = Arc::new(StringArray::from(vec!["a", "b"]));
    let factor = DictionaryArray::<UInt32Type>::try_new(
        UInt32Array::from(vec![Some(1), None, Some(0)]),
        levels,
    )
    .expect("a dictionary");
    let columns: Vec<(&str, ArrayRef)> = vec![
        (
            "f64",
            Arc::new(Float64Array::from(vec![Some(1.5), None, Some(-0.0)])),
        ),
        (
            "i32",
            Arc::new(Int32Array::from(vec![Some(1), Some(-2), None])),
        ),
        (
            "i64",
            Arc::new(Int64Array::from(vec![None, Some(i64::MAX), Some(0)])),
        ),
        (
            "u32",
            Arc::new(UInt32Array::from(vec![Some(1), Some(2), Some(3)])),
        ),
        (
            "u64",
            Arc::new(UInt64Array::from(vec![Some(u64::MAX), None, Some(0)])),
        ),
        (
            "bool",
            Arc::new(BooleanArray::from(vec![Some(true), None, Some(false)])),
        ),
        (
            "text",
            Arc::new(StringArray::from(vec![Some("x"), None, Some("")])),
        ),
        ("factor", Arc::new(factor)),
        (
            "date",
            Arc::new(Date32Array::from(vec![Some(-1), None, Some(20_000)])),
        ),
    ];
    let data = batch(columns);
    let back = record_batch(&table(&data).expect("a table")).expect("a batch");
    assert_eq!(back.schema().fields().len(), data.num_columns());
    for (i, field) in data.schema().fields().iter().enumerate() {
        let (want, got) = (data.column(i), back.column(i));
        assert_eq!(got.data_type(), want.data_type(), "{}", field.name());
        assert_eq!(got.to_data(), want.to_data(), "{}", field.name());
        assert_eq!(
            back.schema().field(i).is_nullable(),
            want.null_count() > 0,
            "{}",
            field.name()
        );
    }
}

#[test]
fn an_owned_column_lends_its_memory_to_the_batch() {
    let values = vec![1.0_f64, 2.0, 3.0];
    let address = values.as_ptr();
    let data = Table::new(vec![("x", Column::F64(Col::from_vec(values)))]).expect("a table");
    let back = record_batch(&data).expect("a batch");
    let written = back
        .column(0)
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("f64");
    assert_eq!(written.values().as_ptr(), address);
    assert_eq!(written.values().as_ref(), [1.0, 2.0, 3.0]);
    drop(data);
    assert_eq!(written.value(2), 3.0);

    let packed: PackedText = ["ab", "", "c"].into_iter().collect();
    let text = Arc::new(TextCol::packed(packed));
    let address = text.value(0).as_ptr();
    let array = epistat_arrow::array("t", &Column::Text((*text).clone())).expect("an array");
    assert_eq!(array.data_type(), &DataType::Utf8);
    assert_eq!(addresses(&array)[1], address);
    let read: Vec<Option<&str>> = array.as_string::<i32>().iter().collect();
    assert_eq!(read, [Some("ab"), Some(""), Some("c")]);
}

#[test]
fn borrowed_collected_and_empty_columns_write_their_rows() {
    let days = [Day::from_unix_days(3), None];
    let data = Table::builder()
        .col("x", [1.5, 2.5])
        .col("flag", [true, false])
        .col("bits", [Some(true), None].into_iter().collect::<BoolCol>())
        .col("name", ["a", "bc"])
        .col("some", [None, Some("z")].into_iter().collect::<TextCol>())
        .col("n", [Some(4_i64), None].into_iter().collect::<Col<i64>>())
        .col("day", &days[..])
        .build()
        .expect("a table");
    let back = table(&record_batch(&data).expect("a batch")).expect("a table");
    assert_eq!(back.to_string(), data.to_string());
    let empty = Table::builder()
        .col("x", Vec::<f64>::new())
        .col("name", Vec::<String>::new())
        .col("bits", Vec::<bool>::new().into_iter().collect::<BoolCol>())
        .build()
        .expect("a table");
    assert_eq!(record_batch(&empty).expect("a batch").num_rows(), 0);
}

#[test]
fn text_given_other_nulls_is_written_with_them() {
    let words = StringArray::from(vec![Some("a"), None, Some("c")]);
    let Column::Text(text) = read(words) else {
        panic!("a text column");
    };
    let bits = [0b011_u8];
    let text = Column::Text(text.with_validity(&bits, 0).expect("nulls"));
    let array = epistat_arrow::array("t", &text).expect("an array");
    let read: Vec<Option<&str>> = array.as_string::<i32>().iter().collect();
    assert_eq!(read, [Some("a"), Some(""), None]);
}

#[test]
fn a_date_beyond_date32_is_refused() {
    let far = epistat_core::DateCol::of_days(vec![Day::MAX]);
    let data = Table::new(vec![("when", Column::Date(far))]).expect("a table");
    let error = record_batch(&data).expect_err("too far");
    let Error::Input(InputError::InColumn { name, error: inner }) = &error else {
        panic!("{error:?}");
    };
    assert_eq!(name, "when");
    assert!(
        matches!(**inner, InputError::Domain { row: Some(0), .. }),
        "{inner:?}"
    );
    assert_eq!(error.code(), Concept::Domain);
}

/// Crates that wrap this error stay under clippy's 128-byte
/// `result_large_err` threshold.
#[test]
fn the_error_stays_small() {
    assert!(size_of::<Error>() <= 80, "{}", size_of::<Error>());
}
