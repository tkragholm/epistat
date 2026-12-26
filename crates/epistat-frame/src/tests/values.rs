//! Values read as another kind, written as CSV, and coded in a domain.

use epistat_core::column::{ColumnKind, FactorCol};
use epistat_core::{Col, Column, DateCol, Table, TextCol};

use super::{Cell, cells, everywhere, float};
use crate::{
    Columns, Domain, DomainBuilder, Error, Frame, Losses, Rows, Subset, col, csv, float_text, lit,
};

/// The values of `column` as `kind`, and the message of the strict reading.
fn read(column: &Column<'static>, kind: ColumnKind) -> (Vec<Cell>, Option<String>) {
    let table = Table::new([("x", column.clone())]).unwrap();
    let losses = Losses::new();
    let lenient = everywhere(|| {
        let columns = Columns::lenient("t", &table, &losses);
        cells(&columns.read("x", kind).unwrap())
    });
    let strict = Columns::strict("t", &table).read("x", kind);
    if let Ok(strict) = &strict {
        assert_eq!(cells(strict), lenient);
    }
    // A cast of an expression follows the same rules.
    let tried = table.evaluate(&col("x").try_cast(kind)).unwrap();
    assert_eq!(cells(&tried), lenient);
    assert_eq!(table.evaluate(&col("x").cast(kind)).is_ok(), strict.is_ok());
    (lenient, strict.err().map(|error| error.to_string()))
}

fn text<const N: usize>(values: [&str; N]) -> Column<'static> {
    Column::Text(TextCol::from_vec(values.map(str::to_owned).to_vec()))
}

fn floats<const N: usize>(values: [f64; N]) -> Column<'static> {
    Column::F64(values.map(Some).into_iter().collect())
}

fn days<const N: usize>(days: [Option<i32>; N]) -> Column<'static> {
    Column::Date(DateCol::unix_i32(Col::from_options(&days)))
}

fn int(value: i64) -> Cell {
    Cell::Int(value.into())
}

fn lost(values: usize, of: usize, from: &str, to: &str) -> String {
    format!("t: {values} of {of} values of x ({from}) do not convert to {to}")
}

#[test]
fn text_with_spaces_around_a_number_is_no_number() {
    let column = text([" 9", "9 ", "9", "+2"]);
    let (floats, message) = read(&column, ColumnKind::F64);
    assert_eq!(floats, [Cell::Null, Cell::Null, float(9.0), float(2.0)]);
    assert_eq!(message, Some(lost(2, 4, "text", "f64")));
    for kind in [ColumnKind::I32, ColumnKind::I64] {
        let (whole, _) = read(&column, kind);
        assert_eq!(whole, [Cell::Null, Cell::Null, int(9), int(2)]);
    }
}

#[test]
fn text_that_is_no_number_is_null_or_an_error() {
    let column = text(["1,5", "abc", "", "1e3", "9.0", ".5", "NaN", "inf"]);
    let (found, message) = read(&column, ColumnKind::F64);
    let numbers = [1000.0, 9.0, 0.5, f64::NAN, f64::INFINITY].map(float);
    assert_eq!(found[..3], [Cell::Null, Cell::Null, Cell::Null]);
    assert_eq!(found[3..], numbers);
    assert_eq!(message, Some(lost(3, 8, "text", "f64")));
    // Text with a fraction or an exponent is no integer.
    let (found, message) = read(&column, ColumnKind::I64);
    assert_eq!(found, vec![Cell::Null; 8]);
    assert_eq!(message, Some(lost(8, 8, "text", "i64")));
}

#[test]
fn a_date_is_a_real_day_written_year_month_day() {
    let column = text([
        "2020-01-05",
        "2020-1-5",
        "20200105",
        " 2020-01-05",
        "2020-01-05T10:00:00",
        "05-01-2020",
        "2020/01/05",
        "2020-02-30",
        "",
    ]);
    let (found, message) = read(&column, ColumnKind::Date);
    assert_eq!(found[0], int(18_266));
    assert_eq!(found[1..], vec![Cell::Null; 8]);
    assert_eq!(message, Some(lost(8, 9, "text", "date")));
}

#[test]
fn a_float_is_an_integer_when_whole_and_in_range() {
    let column = floats([1.5, 2.0, -0.0, 1e15, 1e20, f64::NAN, f64::INFINITY]);
    let null = || Cell::Null;
    let (found, message) = read(&column, ColumnKind::I32);
    assert_eq!(
        found,
        [null(), int(2), int(0), null(), null(), null(), null()]
    );
    assert_eq!(message, Some(lost(5, 7, "f64", "i32")));
    let (found, _) = read(&column, ColumnKind::I64);
    let wide = int(1_000_000_000_000_000);
    assert_eq!(
        found,
        [null(), int(2), int(0), wide, null(), null(), null()]
    );
    let whole = read(&floats([2.0, -3.0]), ColumnKind::I32);
    assert_eq!(whole, (vec![int(2), int(-3)], None));
}

#[test]
fn an_integer_is_another_when_in_range() {
    let wide = [Some(1_i64), Some(3_000_000_000), Some(-1), None];
    let wide = Column::I64(wide.into_iter().collect());
    for (kind, name) in [(ColumnKind::I32, "i32"), (ColumnKind::Date, "date")] {
        let (found, message) = read(&wide, kind);
        assert_eq!(found, [int(1), Cell::Null, int(-1), Cell::Null]);
        assert_eq!(message, Some(lost(1, 3, "i64", name)));
    }
    let (found, _) = read(&wide, ColumnKind::U32);
    assert_eq!(found, [int(1), int(3_000_000_000), Cell::Null, Cell::Null]);
}

#[test]
fn conversions_that_lose_nothing() {
    let truths = Column::Bool([Some(true), Some(false), None].into_iter().collect());
    let days = days([Some(0), Some(19_000), None]);
    let labels = |values: [Option<&str>; 3]| {
        values.map(|value| value.map_or(Cell::Null, |value| Cell::Text(value.to_owned())))
    };
    let kind = ColumnKind::Text;
    assert_eq!(
        read(&truths, kind).0,
        labels([Some("true"), Some("false"), None])
    );
    let written = labels([Some("1970-01-01"), Some("2022-01-08"), None]);
    assert_eq!(read(&days, kind).0, written);
    assert_eq!(
        read(&truths, ColumnKind::I32).0,
        [int(1), int(0), Cell::Null]
    );
    assert_eq!(
        read(&days, ColumnKind::I64).0,
        [int(0), int(19_000), Cell::Null]
    );
    // Any number but zero is true, and NaN is neither.
    let (found, _) = read(&floats([2.5, -0.0, f64::NAN]), ColumnKind::Bool);
    assert_eq!(found, [int(1), int(0), Cell::Null]);
}

#[test]
fn kinds_without_a_conversion_are_errors() {
    let days = days([Some(1)]);
    for (column, kind) in [
        (text(["true"]), ColumnKind::Bool),
        (days.clone(), ColumnKind::F64),
        (days, ColumnKind::Bool),
        (floats([1.0]), ColumnKind::Date),
        (floats([1.0]), ColumnKind::Factor),
    ] {
        let table = Table::new([("x", column)]).unwrap();
        let losses = Losses::new();
        for columns in [
            Columns::strict("t", &table),
            Columns::lenient("t", &table, &losses),
        ] {
            assert!(matches!(columns.read("x", kind), Err(Error::Undefined(_))));
        }
    }
}

#[test]
fn a_float_is_written_in_its_fewest_digits() {
    for (x, text) in [
        (1.0, "1.0"),
        (1.5, "1.5"),
        (0.1, "0.1"),
        (3e9, "3000000000.0"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (1e20, "1e+20"),
        (1e-7, "1e-7"),
        (f64::NAN, "NaN"),
        (-0.0, "-0.0"),
    ] {
        assert_eq!(float_text(x), text);
        let (found, _) = read(&floats([x]), ColumnKind::Text);
        assert_eq!(found, [Cell::Text(text.to_owned())]);
    }
}

#[test]
fn a_column_of_the_kind_asked_for_shares_its_memory() {
    let table = Table::new([("x", floats([1.0, 2.0]))]).unwrap();
    let read = Columns::strict("t", &table).f64("x").unwrap();
    assert!(std::ptr::eq(
        read.values(),
        table.f64("x").unwrap().values()
    ));
}

#[test]
fn a_missing_column_is_named_with_its_table() {
    let table = Table::new([("a", floats([1.0])), ("b", floats([1.0]))]).unwrap();
    let columns = Columns::strict("people", &table);
    let error = columns.f64("c").unwrap_err();
    assert_eq!(error.to_string(), "people has no column c; it has a, b");
    assert!(columns.has("a") && columns.optional("c").is_none());
    assert!(columns.if_present("c", Columns::f64).unwrap().is_none());
    let whole = columns.if_present("a", Columns::i32).unwrap().unwrap();
    assert_eq!(whole.values(), [1]);
}

#[test]
fn what_is_read_as_null_is_counted_without_the_blanks() {
    static LOSSES: Losses = Losses::new();
    let table = Table::new([
        ("age", text(["1", "x", "", "  ", "2,5"])),
        ("n", floats([1.5, 2.0, 3.0, 4.0, 5.5])),
    ])
    .unwrap();
    let columns = Columns::lenient("people", &table, &LOSSES);
    columns.i32("age").unwrap();
    columns.i32("age").unwrap();
    columns.i64("n").unwrap();
    columns.f64("n").unwrap();
    let lost: Vec<String> = LOSSES.take().iter().map(ToString::to_string).collect();
    assert_eq!(
        lost,
        [
            "people: 4 of 10 values of age (text) do not convert to i32 and are null",
            "people: 2 of 5 values of n (f64) do not convert to i64 and are null",
        ]
    );
    assert_eq!(LOSSES.take(), []);
}

#[test]
fn an_absent_column_is_nulls_of_any_kind_only_when_asked_for() {
    let losses = Losses::new();
    let table = Table::new([("age", text(["1", "x"]))]).unwrap();
    let columns = Columns::lenient("people", &table, &losses);
    assert!(columns.i32("n").is_err());
    let columns = columns.absent_as_null();
    assert_eq!(columns.i32("n").unwrap().null_count(), 2);
    assert_eq!(columns.days("n").unwrap().null_count(), 2);
    assert!(columns.text("n").unwrap().iter().all(|text| text.is_none()));
    assert!(
        columns
            .bool("n")
            .unwrap()
            .iter()
            .all(|value| value.is_none())
    );
    assert_eq!(losses.take(), []);
    assert_eq!(columns.i32("age").unwrap().get(0), Some(1));
    assert_eq!(losses.take().len(), 1);
}

#[test]
fn a_loss_is_of_every_value_read_also_in_parts_that_lost_none() {
    let count = |parts: &[&[f64]]| {
        let losses = Losses::new();
        for part in parts {
            let table = Table::builder().col("n", part.to_vec()).build().unwrap();
            let columns = Columns::lenient("people", &table, &losses);
            columns.i32("n").unwrap();
        }
        losses.take()
    };
    let whole = count(&[&[1.0, 2.0, 2.5, 3.0]]);
    assert_eq!((whole[0].values, whole[0].of), (1, 4));
    assert_eq!(count(&[&[1.0, 2.0], &[2.5], &[3.0]]), whole);
    assert_eq!(count(&[&[1.0, 2.0]]), []);
}

#[test]
fn a_row_gives_a_value_to_each_column() {
    let rows = [("a", Some(2_usize)), ("b", None)];
    let table = Rows::of(&rows)
        .col("name", |row| row.0)
        .count("n", |row| row.1)
        .count("length", |row| row.0.len())
        .same("of", 7)
        .table()
        .unwrap();
    assert_eq!(cells(table.get("n").unwrap()), [int(2), Cell::Null]);
    assert_eq!(table.get("length").unwrap().kind(), ColumnKind::I64);
    assert_eq!(table.i32("of").unwrap().values(), [7, 7]);
    let failed = Rows::of(&rows).try_col("n", |row| row.1.map(|_| 1).ok_or("none"));
    assert_eq!(failed.unwrap_err(), "none");
    assert!(Rows::of(&rows).same("x", 1).same("x", 2).table().is_err());
}

#[test]
fn a_table_is_written_as_csv() {
    let arms = FactorCol::new(&[0_u32, 1, 0, 0, 0], ["low, or none", "high"]).unwrap();
    let days = days([Some(18_263), None, Some(-25_505), Some(-719_162), Some(0)]);
    let table = Table::builder()
        .col(
            "s",
            vec![Some("a"), Some(""), None, Some("a,b"), Some("q\"x\nm")],
        )
        .col(
            "b",
            vec![Some(true), Some(false), None, Some(true), Some(true)],
        )
        .col("x", vec![1e-7, 1.0, f64::NAN, 0.25, 1e16])
        .col("a,b", vec![1, 2, 3, 4, 5])
        .build()
        .unwrap()
        .put("d", days)
        .unwrap()
        .put("arm", Column::Factor(arms.into_static()))
        .unwrap();
    let expected = "s,b,x,\"a,b\",d,arm\n\
        a,true,1e-7,1,2020-01-02,\"low, or none\"\n\
        \"\",false,1.0,2,,high\n\
        ,,NaN,3,1900-03-04,\"low, or none\"\n\
        \"a,b\",true,0.25,4,0001-01-01,\"low, or none\"\n\
        \"q\"\"x\nm\",true,1e+16,5,1970-01-01,\"low, or none\"\n";
    assert_eq!(everywhere(|| csv(&table).unwrap()), expected);
    let empty = Table::builder()
        .col("x", Vec::<i64>::new())
        .build()
        .unwrap();
    assert_eq!(csv(&empty).unwrap(), "x\n");
}

#[test]
fn codes_follow_the_order_of_the_ids() {
    let domain = Domain::from_ids(["c", "a", "b", "a"]).unwrap();
    assert_eq!(domain.ids(), &TextCol::from(["a", "b", "c"]));
    let ids = TextCol::from_options(&[Some("c"), None, Some("a")]);
    let coded = domain.encode(&ids).unwrap();
    let numbers: Vec<Option<u32>> = coded.codes().iter().collect();
    assert_eq!(numbers, [Some(2), None, Some(0)]);
    assert_eq!((coded.label(0), coded.label(1)), (Some("c"), None));
    assert!(domain.is_of(&coded));
    assert!(domain.encode(&["d"].into()).is_err());
}

#[test]
fn subsets_test_codes_and_combine() {
    let domain = Domain::from_ids(["a", "b", "c", "d"]).unwrap();
    let some = Subset::from_ids(&domain, ["a", "c", "d"]).unwrap();
    let arm = Subset::from_codes(&domain, [2, 1]).unwrap();
    assert_eq!(some.len(), 3);
    assert!(some.contains(0) && !some.contains(1) && !some.contains(9));
    assert_eq!(some.intersection(&arm).unwrap().len(), 1);
    assert_eq!(some.union(&arm).unwrap().len(), 4);
    let ids = TextCol::from_options(&[Some("a"), None, Some("b")]);
    let mask = some.mask(&domain.encode(&ids).unwrap()).unwrap();
    let kept: Vec<bool> = mask.iter().map(|kept| kept == Some(true)).collect();
    assert_eq!(kept, [true, false, false]);
    assert!(Subset::from_ids(&domain, ["e"]).is_err());
    let other = Domain::from_ids(["a"]).unwrap();
    assert!(
        some.union(&Subset::from_codes(&other, [0]).unwrap())
            .is_err()
    );
    assert!(some.mask(&other.encode(&["a"].into()).unwrap()).is_err());
}

#[test]
fn a_builder_gives_the_domain_of_all_its_columns() {
    let one = TextCol::from_options(&[Some("b"), Some("b"), None, Some("a")]);
    let two = TextCol::from_options(&[None, Some("c"), Some("a"), Some(""), Some("ab")]);
    let mut builder = DomainBuilder::new();
    for column in [&one, &TextCol::from_vec(Vec::new()), &two] {
        builder.add(column).unwrap();
    }
    assert_eq!(builder.len(), 5);
    let built = builder.finish().unwrap();
    assert_eq!(built.ids(), &TextCol::from(["", "a", "ab", "b", "c"]));
    assert!(DomainBuilder::new().finish().unwrap().is_empty());
    // Many ids, some in runs and some far apart, in two pieces.
    let ids = |rows: std::ops::Range<usize>| -> TextCol<'static> {
        rows.map(|row| (row % 97 != 0).then(|| format!("{:05}", row / 3 * 7919 % 20_011)))
            .collect()
    };
    let mut sorted: Vec<String> = ids(0..60_000).iter().flatten().map(str::to_owned).collect();
    sorted.sort_unstable();
    sorted.dedup();
    let built = everywhere(|| {
        let mut builder = DomainBuilder::new();
        builder.add(&ids(0..25_000)).unwrap();
        builder.add(&ids(25_000..60_000)).unwrap();
        let built = builder.finish().unwrap();
        let ids = built.ids().iter().flatten().map(str::to_owned);
        ids.collect::<Vec<_>>()
    });
    assert_eq!(built, sorted);
}

#[test]
fn the_logarithm_is_null_where_there_is_none() {
    let table = Table::builder()
        .col("x", [Some(1.0), Some(0.0), Some(-2.0), None])
        .col("n", [1_i32, 2, 3, 0])
        .col("name", ["a", "b", "c", "d"])
        .build()
        .unwrap();
    let logs = |name: &str| table.select_columns(&[col(name).ln().alias("ln")]);
    let of = |name: &str| -> Vec<Option<f64>> {
        logs(name).unwrap().f64("ln").unwrap().iter().collect()
    };
    assert_eq!(of("x"), [Some(0.0), None, None, None]);
    let two = std::f64::consts::LN_2;
    assert_eq!(of("n")[..2], [Some(0.0), Some(two)]);
    assert_eq!(of("n")[3], None);
    assert!(logs("name").is_err());
}

#[test]
fn a_number_of_rows_is_an_integer_literal() {
    let table = Table::builder().col("x", [1.0, 2.0]).build().unwrap();
    let counted = table
        .with_columns(&[lit(table.n_rows()).alias("n")])
        .unwrap();
    assert_eq!(counted.i32("n").unwrap().get(1), Some(2));
}
