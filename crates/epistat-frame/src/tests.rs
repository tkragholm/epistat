//! The operators against their definitions, on small random tables cut into
//! morsels of a few rows, on one thread and on several.

mod values;

use std::cmp::Ordering;
use std::sync::LazyLock;

use epistat_core::column::FactorCol;
use epistat_core::{Col, Column, DateCol, InputError, Table, TextCol};
use proptest::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::canon::canon;
use crate::parallel::with_morsel;
use crate::{
    Agg, Error, Expr, Frame, Interpolation, Join, SortKey, col, least, len, lit, null, stack,
    stack_union, when,
};

/// `f` on one thread, and on four with morsels of a few rows, which must give
/// the same.
fn everywhere<T: PartialEq + std::fmt::Debug + Send>(f: impl Fn() -> T + Sync) -> T {
    static POOLS: LazyLock<[ThreadPool; 2]> = LazyLock::new(|| {
        [1, 4].map(|threads| {
            let pool = ThreadPoolBuilder::new().num_threads(threads);
            pool.build().unwrap()
        })
    });
    let [one, four] = &*POOLS;
    let one = one.install(&f);
    for morsel in [2, 7] {
        let many = four.install(|| with_morsel(morsel, &f));
        assert_eq!(one, many, "morsels of {morsel}");
    }
    one
}

/// A value of a table, floats by their bits but for the one NaN.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Cell {
    Null,
    Int(i128),
    Float(u64),
    Text(String),
}

fn float(x: f64) -> Cell {
    Cell::Float(if x.is_nan() { f64::NAN } else { x }.to_bits())
}

fn cells(column: &Column<'_>) -> Vec<Cell> {
    fn all<T>(values: impl Iterator<Item = Option<T>>, cell: impl Fn(T) -> Cell) -> Vec<Cell> {
        values
            .map(|value| value.map_or(Cell::Null, &cell))
            .collect()
    }
    match column {
        Column::F64(col) => all(col.iter(), float),
        Column::I32(col) => all(col.iter(), |x| Cell::Int(x.into())),
        Column::I64(col) => all(col.iter(), |x| Cell::Int(x.into())),
        Column::U32(col) => all(col.iter(), |x| Cell::Int(x.into())),
        Column::U64(col) => all(col.iter(), |x| Cell::Int(x.into())),
        Column::Bool(col) => all(col.iter(), |x| Cell::Int(x.into())),
        Column::Date(col) => all(col.unix_days().iter(), |x| Cell::Int(x.into())),
        Column::Text(col) => all(col.iter(), |x| Cell::Text(x.to_owned())),
        Column::Factor(factor) => all((0..factor.len()).map(|row| factor.label(row)), |x| {
            Cell::Text(x.to_owned())
        }),
        _ => unreachable!("a new kind of column"),
    }
}

/// The columns of a table with their names, kinds and values.
pub(crate) fn held(table: &Table<'_>) -> Vec<(String, String, Vec<Cell>)> {
    table
        .iter()
        .map(|(name, column)| (name.to_owned(), column.kind().to_string(), cells(column)))
        .collect()
}

fn held_of(table: crate::Result<Table<'_>>) -> Result<Vec<(String, String, Vec<Cell>)>, String> {
    table
        .map(|table| held(&table))
        .map_err(|error| error.to_string())
}

/// The order of two keys: a null first, floats by value with NaN greatest.
fn compare(a: &Cell, b: &Cell) -> Ordering {
    match (a, b) {
        (Cell::Null, Cell::Null) => Ordering::Equal,
        (Cell::Null, _) => Ordering::Less,
        (_, Cell::Null) => Ordering::Greater,
        (Cell::Int(a), Cell::Int(b)) => a.cmp(b),
        (Cell::Text(a), Cell::Text(b)) => a.cmp(b),
        (Cell::Float(a), Cell::Float(b)) => {
            canon(f64::from_bits(*a)).total_cmp(&canon(f64::from_bits(*b)))
        }
        _ => unreachable!("keys of two kinds"),
    }
}

const LEVELS: [&str; 4] = ["d", "a", "b", "c"];

/// The small values a key takes, as a column of the kind `kind` says.
fn key_column(kind: usize, values: &[Option<u32>]) -> Column<'static> {
    let of = |value: u32| f64::from(value) - 1.0;
    match kind {
        0 => Column::I32(Col::from_options(
            &values
                .iter()
                .map(|v| v.map(|v| i32::try_from(v).unwrap() - 2))
                .collect::<Vec<_>>(),
        )),
        1 => Column::I64(Col::from_options(
            &values
                .iter()
                .map(|v| v.map(|v| i64::from(v) * (i64::MAX / 3) - (i64::MAX / 2)))
                .collect::<Vec<_>>(),
        )),
        2 => Column::U32(Col::from_options(values)),
        3 => Column::F64(Col::from_options(
            &values
                .iter()
                .map(|v| {
                    v.map(|v| match v {
                        0 => f64::NAN,
                        1 => 0.0,
                        2 => -0.0,
                        v => of(v),
                    })
                })
                .collect::<Vec<_>>(),
        )),
        4 => Column::Text(TextCol::from_options(
            &values
                .iter()
                .map(|v| v.map(|v| "x".repeat(v as usize)))
                .collect::<Vec<_>>(),
        )),
        5 => Column::Factor(FactorCol::new(Col::from_options(values), LEVELS).unwrap()),
        6 => Column::Date(DateCol::unix_i32(Col::from_options(
            &values
                .iter()
                .map(|v| v.map(|v| i32::try_from(v).unwrap() - 700_000))
                .collect::<Vec<_>>(),
        ))),
        _ => Column::Bool(values.iter().map(|v| v.map(|v| v % 2 == 0)).collect()),
    }
}

fn key(rows: usize) -> impl Strategy<Value = Vec<Option<u32>>> {
    prop::collection::vec(prop::option::weighted(0.85, 0u32..4), rows)
}

fn measured() -> impl Strategy<Value = Option<f64>> {
    prop::option::weighted(
        0.85,
        prop_oneof![
            8 => -1e6..1e6f64,
            1 => Just(-0.0),
            1 => Just(0.0),
            1 => Just(f64::NAN),
            1 => Just(1e300),
            1 => Just(-1e300),
        ],
    )
}

/// A table of two key columns, a float, an integer and the row number.
fn table(rows: std::ops::Range<usize>) -> impl Strategy<Value = Table<'static>> {
    (rows, 0usize..8, 0usize..8).prop_flat_map(|(rows, one, two)| {
        (
            key(rows),
            key(rows),
            prop::collection::vec(measured(), rows),
            prop::collection::vec(prop::option::weighted(0.85, -50i32..50), rows),
        )
            .prop_map(move |(a, b, x, n)| {
                let rows: Vec<u32> = (0..u32::try_from(rows).unwrap()).collect();
                Table::new([
                    ("a", key_column(one, &a)),
                    ("b", key_column(two, &b)),
                    ("x", Column::F64(Col::from_options(&x))),
                    ("n", Column::I32(Col::from_options(&n))),
                    ("row", Column::U32(Col::from_vec(rows))),
                ])
                .unwrap()
            })
    })
}

fn rows_of(table: &Table<'_>) -> Vec<usize> {
    let rows = table.u32("row").unwrap();
    rows.values().iter().map(|&row| row as usize).collect()
}

fn keys_of(table: &Table<'_>, names: &[&str]) -> Vec<Vec<Cell>> {
    let columns: Vec<Vec<Cell>> = names
        .iter()
        .map(|name| cells(table.get(name).unwrap()))
        .collect();
    (0..table.n_rows())
        .map(|row| columns.iter().map(|column| column[row].clone()).collect())
        .collect()
}

fn same_key(a: &[Cell], b: &[Cell]) -> bool {
    a.iter().zip(b).all(|(a, b)| compare(a, b).is_eq())
}

/// The rows of each group, in order of first appearance.
fn groups_of(keys: &[Vec<Cell>]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (row, key) in keys.iter().enumerate() {
        match groups
            .iter_mut()
            .find(|group| same_key(&keys[group[0]], key))
        {
            Some(group) => group.push(row),
            None => groups.push(vec![row]),
        }
    }
    groups
}

/// The rows of a table picked by the definition.
fn picked(table: &Table<'_>, rows: &[usize]) -> Vec<(String, String, Vec<Cell>)> {
    held(table)
        .into_iter()
        .map(|(name, kind, cells)| {
            let cells = rows.iter().map(|&row| cells[row].clone()).collect();
            (name, kind, cells)
        })
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(150))]

    #[test]
    fn a_sort_is_a_stable_sort(
        table in table(0..40),
        descending in any::<[bool; 2]>(),
        last in any::<[bool; 2]>(),
    ) {
        let keys: Vec<SortKey> = ["a", "b"].iter().zip(descending).zip(last)
            .map(|((name, descending), last)| {
                let key = if descending { SortKey::desc(*name) } else { SortKey::asc(*name) };
                if last { key.nulls_last() } else { key }
            })
            .collect();
        // A factor sorts by its codes, and so in the order of its levels.
        let codes = |name: &str| match table.get(name).unwrap() {
            Column::Factor(factor) => cells(&Column::U32(factor.codes())),
            column => cells(column),
        };
        let columns = [codes("a"), codes("b")];
        let mut expected: Vec<usize> = (0..table.n_rows()).collect();
        expected.sort_by(|&one, &two| {
            for (at, column) in columns.iter().enumerate() {
                let (one, two) = (&column[one], &column[two]);
                let order = match (one == &Cell::Null, two == &Cell::Null) {
                    (true, true) => Ordering::Equal,
                    (true, false) => if last[at] { Ordering::Greater } else { Ordering::Less },
                    (false, true) => if last[at] { Ordering::Less } else { Ordering::Greater },
                    _ if descending[at] => compare(two, one),
                    _ => compare(one, two),
                };
                if order.is_ne() {
                    return order;
                }
            }
            Ordering::Equal
        });
        let sorted = everywhere(|| held(&table.sort(&keys).unwrap()));
        prop_assert_eq!(&sorted, &picked(&table, &expected));
        // A table in order is left as it is.
        let again = table.sort(&keys).unwrap();
        prop_assert_eq!(held(&again.sort(&keys).unwrap()), sorted);
    }

    #[test]
    fn groups_are_the_distinct_keys_in_order(table in table(0..50), sorted in any::<bool>()) {
        let table = if sorted {
            table.sort(&[SortKey::asc("a"), SortKey::asc("b")]).unwrap()
        } else {
            table
        };
        for by in [&["a"][..], &["b"], &["a", "b"], &["b", "row"]] {
            let expected = groups_of(&keys_of(&table, by));
            let groups = everywhere(|| table.groups(by).unwrap());
            let members = everywhere(|| groups.members());
            let found: Vec<Vec<usize>> = (0..groups.len())
                .map(|group| members.rows(group).collect())
                .collect();
            prop_assert_eq!(&found, &expected);
            let first: Vec<usize> = expected.iter().map(|rows| rows[0]).collect();
            let unique = everywhere(|| held(&table.unique(by).unwrap()));
            prop_assert_eq!(unique, picked(&table, &first));
        }
    }

    #[test]
    fn a_join_is_a_nested_loop(
        left in table(0..25),
        right in table(0..25),
        kind in 0usize..8,
        keys in (key(25), key(25)),
    ) {
        let part = |table: &Table<'static>, values: &[Option<u32>], other: &str| {
            let key = key_column(kind, &values[..table.n_rows()]);
            Table::new([
                ("a", key),
                ("b", Column::I32(Col::from_vec(
                    (0..table.n_rows()).map(|row| i32::try_from(row % 3).unwrap()).collect(),
                ))),
                (other, table.get("x").unwrap().clone()),
                (if other == "l" { "row" } else { "from" }, table.get("row").unwrap().clone()),
            ]).unwrap()
        };
        let (left, right) = (part(&left, &keys.0, "l"), part(&right, &keys.1, "r"));
        for by in [&["a"][..], &["a", "b"]] {
            let right = if by.len() == 1 { right.without("b") } else { right.clone() };
            let (one, two) = (keys_of(&left, by), keys_of(&right, by));
            let matched = |row: usize| -> Vec<usize> {
                (0..right.n_rows())
                    .filter(|&other| {
                        !one[row].contains(&Cell::Null) && same_key(&one[row], &two[other])
                    })
                    .collect()
            };
            let mut pairs: Vec<(usize, Option<usize>)> = Vec::new();
            for row in 0..left.n_rows() {
                pairs.extend(matched(row).into_iter().map(|other| (row, Some(other))));
            }
            let mut kept = Vec::new();
            for row in 0..left.n_rows() {
                let matched = matched(row);
                if matched.is_empty() {
                    kept.push((row, None));
                }
                kept.extend(matched.into_iter().map(|other| (row, Some(other))));
            }
            let expected = |pairs: &[(usize, Option<usize>)]| {
                let rows: Vec<usize> = pairs.iter().map(|&(row, _)| row).collect();
                let mut columns = picked(&left, &rows);
                for (name, kind, cells) in held(&right) {
                    if by.contains(&name.as_str()) {
                        continue;
                    }
                    let cells = pairs
                        .iter()
                        .map(|&(_, other)| other.map_or(Cell::Null, |row| cells[row].clone()))
                        .collect();
                    columns.push((name, kind, cells));
                }
                columns
            };
            let inner = everywhere(|| held(&left.join(&right, &Join::inner(by)).unwrap()));
            prop_assert_eq!(inner, expected(&pairs));
            let all = everywhere(|| held(&left.join(&right, &Join::left(by)).unwrap()));
            prop_assert_eq!(all, expected(&kept));
            // A lookup refuses a key the right table repeats, a null not one.
            let repeats = (0..right.n_rows()).find(|&row| {
                !two[row].contains(&Cell::Null)
                    && (0..row).any(|before| same_key(&two[row], &two[before]))
            });
            let lookup = everywhere(|| held_of(left.join(&right, &Join::lookup(by))));
            match repeats {
                None => prop_assert_eq!(lookup.unwrap(), expected(&kept)),
                Some(row) => {
                    let message = lookup.unwrap_err();
                    prop_assert!(message.contains(&format!("row {row} ")), "{}", message);
                }
            }
        }
    }

    #[test]
    fn a_filter_and_a_take_pick_rows(
        table in table(0..60),
        mask in prop::collection::vec(prop::option::of(any::<bool>()), 60),
        picks in prop::collection::vec(any::<prop::sample::Index>(), 0..70),
    ) {
        let mask = &mask[..table.n_rows()];
        let kept: Vec<usize> = (0..table.n_rows()).filter(|&row| mask[row] == Some(true)).collect();
        let column = mask.iter().copied().collect();
        let filtered = everywhere(|| held(&table.filter(&column).unwrap()));
        prop_assert_eq!(filtered, picked(&table, &kept));
        if table.n_rows() > 0 {
            let rows: Vec<usize> = picks.iter().map(|at| at.index(table.n_rows())).collect();
            let wanted: Vec<u32> = rows.iter().map(|&row| u32::try_from(row).unwrap()).collect();
            let taken = everywhere(|| held(&table.take(&wanted).unwrap()));
            prop_assert_eq!(taken, picked(&table, &rows));
        }
    }

    #[test]
    fn aggregates_are_their_definitions(table in table(0..50), many in any::<bool>()) {
        let by: &[&str] = if many { &["a", "b"] } else { &["a"] };
        let quantile = |q| Agg::Quantile { q, interpolation: Interpolation::Nearest };
        let of = |name: &str, agg: Agg, to: &str| col(name).agg(agg).alias(to);
        let values = [
            len(),
            of("x", Agg::Sum, "sum"),
            of("x", Agg::Mean, "mean"),
            of("x", Agg::Min, "min"),
            of("x", Agg::Max, "max"),
            of("x", Agg::Median, "median"),
            of("x", quantile(0.8), "high"),
            of("x", Agg::NUnique, "distinct"),
            of("x", Agg::First, "first"),
            of("x", Agg::Last, "last"),
            of("n", Agg::Sum, "total"),
            of("n", Agg::Mean, "average"),
            of("n", Agg::Max, "most"),
            of("n", Agg::Std { ddof: 1 }, "std"),
            col("n").gt(40).agg(Agg::Any).alias("any"),
            col("x").filter(col("n").gt(0)).agg(Agg::Sum).alias("part"),
            col("n").filter(col("n").is_not_null()).agg(Agg::First).alias("known"),
        ];
        let made = everywhere(|| held(&table.group_by(by, &values).unwrap()));
        let answers = |name: &str| &made.iter().find(|column| column.0 == name).unwrap().2;
        let x: Vec<Option<f64>> = table.f64("x").unwrap().iter().collect();
        let n: Vec<Option<i32>> = table.i32("n").unwrap().iter().collect();
        for (at, rows) in groups_of(&keys_of(&table, by)).into_iter().enumerate() {
            let floats: Vec<f64> = rows.iter().filter_map(|&row| x[row]).collect();
            let ints: Vec<f64> = rows.iter().filter_map(|&row| n[row]).map(f64::from).collect();
            let sum = epistat_stats::sum::exact(floats.iter().copied());
            let or_null = |x: Option<f64>| x.map_or(Cell::Null, float);
            let int = |x: Option<i32>| x.map_or(Cell::Null, |x| Cell::Int(x.into()));
            prop_assert_eq!(&answers("len")[at], &Cell::Int(rows.len() as i128));
            prop_assert_eq!(&answers("sum")[at], &float(sum));
            let mean = (!floats.is_empty()).then(|| sum / floats.len() as f64);
            prop_assert_eq!(&answers("mean")[at], &or_null(mean));
            let numbers = floats.iter().copied().filter(|x| !x.is_nan());
            let nan = (!floats.is_empty()).then_some(f64::NAN);
            let min = numbers.clone().min_by(f64::total_cmp).or(nan);
            prop_assert_eq!(&answers("min")[at], &or_null(min));
            let max = numbers.max_by(f64::total_cmp).or(nan);
            prop_assert_eq!(&answers("max")[at], &or_null(max));
            let mut sorted: Vec<f64> = floats.iter().copied().map(canon).collect();
            sorted.sort_by(f64::total_cmp);
            let last = sorted.len().saturating_sub(1);
            let median = (!sorted.is_empty()).then(|| {
                let (low, high) = (sorted[last / 2], sorted[last.div_ceil(2)]);
                if last.is_multiple_of(2) { low } else { low + (high - low) * 0.5 }
            });
            prop_assert_eq!(&answers("median")[at], &or_null(median));
            #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss, reason = "a place")]
            let high = (!sorted.is_empty()).then(|| sorted[(0.8 * last as f64).round() as usize]);
            prop_assert_eq!(&answers("high")[at], &or_null(high));
            let mut distinct: Vec<Option<u64>> =
                rows.iter().map(|&row| x[row].map(|x| canon(x).to_bits())).collect();
            distinct.sort_unstable();
            distinct.dedup();
            prop_assert_eq!(&answers("distinct")[at], &Cell::Int(distinct.len() as i128));
            prop_assert_eq!(&answers("first")[at], &or_null(x[rows[0]]));
            prop_assert_eq!(&answers("last")[at], &or_null(x[*rows.last().unwrap()]));
            let total: f64 = ints.iter().sum();
            #[expect(clippy::cast_possible_truncation, reason = "a small whole number")]
            let whole = Cell::Int(total as i128);
            prop_assert_eq!(&answers("total")[at], &whole);
            let average = (!ints.is_empty()).then(|| total / ints.len() as f64);
            prop_assert_eq!(&answers("average")[at], &or_null(average));
            prop_assert_eq!(&answers("most")[at], &int(rows.iter().filter_map(|&row| n[row]).max()));
            let std = (ints.len() > 1).then(|| {
                let mean = total / ints.len() as f64;
                let squares = epistat_stats::sum::exact(ints.iter().map(|x| (x - mean) * (x - mean)));
                (squares / (ints.len() - 1) as f64).sqrt()
            });
            prop_assert_eq!(&answers("std")[at], &or_null(std));
            let any = rows.iter().any(|&row| n[row].is_some_and(|n| n > 40));
            prop_assert_eq!(&answers("any")[at], &Cell::Int(any.into()));
            let part = rows.iter().filter(|&&row| n[row].is_some_and(|n| n > 0));
            let part = epistat_stats::sum::exact(part.filter_map(|&row| x[row]));
            prop_assert_eq!(&answers("part")[at], &float(part));
            prop_assert_eq!(&answers("known")[at], &int(rows.iter().find_map(|&row| n[row])));
        }
    }

    #[test]
    fn a_window_is_its_group_on_every_row(table in table(0..50)) {
        let mean = || col("x").agg(Agg::Mean) + col("n").agg(Agg::Max);
        let windowed = everywhere(|| {
            held(&table.with_columns(&[mean().over(&["b"]).alias("w")]).unwrap())
        });
        let grouped = table.group_by(&["b"], &[mean().alias("w")]).unwrap();
        let ids = table.groups(&["b"]).unwrap().ids;
        let of_group = cells(grouped.get("w").unwrap());
        let expected: Vec<Cell> = ids.iter().map(|&id| of_group[id as usize].clone()).collect();
        prop_assert_eq!(&windowed.last().unwrap().2, &expected);
    }

    #[test]
    fn expressions_are_worked_out_row_by_row(table in table(0..50)) {
        let (x, n) = (|| col("x"), || col("n"));
        let exprs: Vec<Expr> = vec![
            (x() * 2.0 - n()).alias("a1"),
            (n() + 1).alias("a2"),
            (n() / 4).alias("a3"),
            x().gt_eq(0.0).alias("c1"),
            x().eq(f64::NAN).alias("c2"),
            x().lt(n()).alias("c3"),
            (x().gt(0.0).and(n().gt(0))).alias("l1"),
            (x().gt(0.0).or(n().gt(0))).alias("l2"),
            (!n().gt(0)).alias("l3"),
            when(n().gt(0), x(), n()).alias("w"),
            x().fill_null(n()).alias("f"),
            x().clip(-100.0, 100).alias("k"),
            n().between(-10, 10).alias("b"),
            n().is_in([1, 2, 3, 4, 5]).alias("i"),
            least([x(), n().cast(epistat_core::ColumnKind::F64)]).alias("m"),
            x().round(1).alias("r"),
            x().is_null().alias("z"),
        ];
        let made = everywhere(|| held(&table.select_columns(&exprs).unwrap()));
        let answers = |name: &str| &made.iter().find(|column| column.0 == name).unwrap().2;
        let xs: Vec<Option<f64>> = table.f64("x").unwrap().iter().collect();
        let ns: Vec<Option<f64>> =
            table.i32("n").unwrap().iter().map(|n| n.map(f64::from)).collect();
        for row in 0..table.n_rows() {
            let (x, n) = (xs[row], ns[row]);
            let both = x.zip(n);
            let or_null = |x: Option<f64>| x.map_or(Cell::Null, float);
            let truth = |x: Option<bool>| x.map_or(Cell::Null, |x| Cell::Int(x.into()));
            let less = |a: f64, b: f64| canon(a).total_cmp(&canon(b)).is_lt();
            prop_assert_eq!(&answers("a1")[row], &or_null(both.map(|(x, n)| x * 2.0 - n)));
            #[expect(clippy::cast_possible_truncation, reason = "a small whole number")]
            let next = n.map_or(Cell::Null, |n| Cell::Int(n as i128 + 1));
            prop_assert_eq!(&answers("a2")[row], &next);
            prop_assert_eq!(&answers("a3")[row], &or_null(n.map(|n| n / 4.0)));
            prop_assert_eq!(&answers("c1")[row], &truth(x.map(|x| !less(x, 0.0))));
            prop_assert_eq!(&answers("c2")[row], &truth(x.map(f64::is_nan)));
            prop_assert_eq!(&answers("c3")[row], &truth(both.map(|(x, n)| less(x, n))));
            let (p, q) = (x.map(|x| less(0.0, x)), n.map(|n| n > 0.0));
            let and = if p == Some(false) || q == Some(false) {
                Some(false)
            } else {
                p.zip(q).map(|(p, q)| p && q)
            };
            prop_assert_eq!(&answers("l1")[row], &truth(and));
            let or = if p == Some(true) || q == Some(true) {
                Some(true)
            } else {
                p.zip(q).map(|(p, q)| p || q)
            };
            prop_assert_eq!(&answers("l2")[row], &truth(or));
            prop_assert_eq!(&answers("l3")[row], &truth(q.map(|q| !q)));
            prop_assert_eq!(&answers("w")[row], &or_null(if q == Some(true) { x } else { n }));
            prop_assert_eq!(&answers("f")[row], &or_null(x.or(n)));
            let clipped = x.map(|x| x.clamp(-100.0, 100.0));
            prop_assert_eq!(&answers("k")[row], &or_null(clipped));
            prop_assert_eq!(&answers("b")[row], &truth(n.map(|n| n.abs() <= 10.0)));
            prop_assert_eq!(&answers("i")[row], &truth(n.map(|n| (1.0..=5.0).contains(&n))));
            let least = match both {
                Some((x, n)) => Some(if less(n, x) { n } else { x }),
                None => x.or(n),
            };
            prop_assert_eq!(&answers("m")[row], &or_null(least));
            let rounded = x.map(|x| (x * 10.0).round_ties_even() / 10.0);
            prop_assert_eq!(&answers("r")[row], &or_null(rounded));
            prop_assert_eq!(&answers("z")[row], &truth(Some(x.is_none())));
        }
    }

    #[test]
    fn tables_stack_as_their_rows_in_turn(one in table(0..20), two in table(0..20)) {
        let two = two.put("a", one.get("a").map(|a| match a {
            // The same kind as the first table's, from the second's own rows.
            Column::Factor(_) => key_column(5, &vec![Some(1); two.n_rows()]),
            Column::Text(_) => key_column(4, &vec![Some(1); two.n_rows()]),
            _ => Column::I32(Col::from_vec(vec![1; two.n_rows()])),
        }).unwrap()).unwrap();
        let stacked = everywhere(|| held_of(stack_union(&[one.clone(), two.clone(), one.clone()])));
        if let Ok(stacked) = stacked {
            for (name, _, cells) in &stacked {
                prop_assert_eq!(cells.len(), 2 * one.n_rows() + two.n_rows());
                let _ = name;
            }
            let row = &stacked.iter().find(|column| column.0 == "row").unwrap().2;
            let expected: Vec<Cell> = rows_of(&one).into_iter()
                .chain(rows_of(&two))
                .chain(rows_of(&one))
                .map(|row| Cell::Int(row as i128))
                .collect();
            prop_assert_eq!(row, &expected);
        }
    }
}

fn ints(values: &[i32]) -> Table<'static> {
    Table::builder().col("x", values.to_vec()).build().unwrap()
}

#[test]
fn an_integer_that_does_not_fit_is_an_error() {
    let table = ints(&[i32::MAX, 1]);
    assert!(matches!(
        table.evaluate(&(col("x") + 1)),
        Err(Error::OutOfRange(_))
    ));
    // A larger constant widens the sum.
    let wide = table.evaluate(&(col("x") + 3_000_000_000_i64)).unwrap();
    assert_eq!(wide.kind().as_str(), "i64");
    // A null row may hold any number, and is not looked at.
    let nulls = table
        .with_columns(&[when(col("x").gt(1), null(), col("x")).alias("x")])
        .unwrap();
    assert_eq!(
        cells(&nulls.evaluate(&(col("x") + 1)).unwrap()),
        [Cell::Null, Cell::Int(2)]
    );
}

#[test]
fn a_sum_of_integers_has_64_bits() {
    let top = i64::from(i32::MAX);
    let table = Table::builder()
        .col("k", vec!["a", "a", "a", "b"])
        .col("signed", vec![i32::MAX, i32::MAX, 1, 2])
        .col("below", vec![i32::MIN, i32::MIN, 0, -2])
        .col("count", vec![u32::MAX, u32::MAX, 1, 2])
        .col("known", vec![true, true, false, true])
        .build()
        .unwrap();
    let sum = |name: &str| col(name).agg(Agg::Sum);
    let sums = [sum("signed"), sum("below"), sum("count"), sum("known")];
    let groups = table.group_by(&["k"], &sums).unwrap();
    assert_eq!(groups.i64("signed").unwrap().values(), [2 * top + 1, 2]);
    assert_eq!(groups.i64("below").unwrap().values(), [-2 * top - 2, -2]);
    let count = u64::from(u32::MAX) * 2 + 1;
    assert_eq!(groups.u64("count").unwrap().values(), [count, 2]);
    assert_eq!(groups.u32("known").unwrap().values(), [2, 1]);
    let whole = table.select_columns(&sums).unwrap();
    assert_eq!(whole.i64("signed").unwrap().values(), [2 * top + 3]);
    let over = [sum("signed").over(&["k"])];
    let over = table.select_columns(&over).unwrap();
    let every = [2 * top + 1, 2 * top + 1, 2 * top + 1, 2];
    assert_eq!(over.i64("signed").unwrap().values(), every);

    let table = Table::builder()
        .col("signed", vec![i64::MAX, 1])
        .col("count", vec![u64::MAX, 1])
        .build()
        .unwrap();
    for name in ["signed", "count"] {
        assert!(matches!(
            table.select_columns(&[sum(name)]),
            Err(Error::OutOfRange(_))
        ));
    }
}

#[test]
fn kinds_that_do_not_meet_are_errors() {
    let table = Table::builder()
        .col("x", vec![1.0])
        .col("s", vec!["a"])
        .col("b", vec![true])
        .col("big", vec![1_u64])
        .col("n", vec![-1_i64])
        .build()
        .unwrap();
    for expr in [
        col("x") + col("s"),
        col("s").eq(1),
        col("b") + col("b"),
        col("big").lt(col("n")),
        col("s").is_in([1]),
        col("x").upper(),
        col("x").year(),
        col("s").round(1),
        col("x").and(true),
        when(col("x"), 1, 2),
        when(col("b"), "a", 2),
        null(),
        col("x").filter(col("b")),
        col("x").agg(Agg::Sum).agg(Agg::Sum),
        col("s").agg(Agg::Mean),
        col("x").agg(Agg::Any),
        col("x").over(&["s"]),
    ] {
        let made = table.evaluate(&expr);
        assert!(
            matches!(made, Err(Error::Undefined(_))),
            "{expr:?}: {made:?}"
        );
    }
    assert!(table.filter_by(&col("x")).is_err());
    assert!(table.group_by(&["s"], &[col("x")]).is_err());
    assert!(table.group_by::<&str>(&[], &[len()]).is_err());
}

#[test]
fn text_is_read_trimmed_and_looked_up() {
    let table = Table::builder()
        .col(
            "s",
            vec![Some(" ab "), Some("ß"), Some("\u{a0} "), Some(""), None],
        )
        .build()
        .unwrap();
    let read = |expr: Expr| cells(&table.evaluate(&expr).unwrap());
    let text = |values: [Option<&str>; 5]| {
        values.map(|value| value.map_or(Cell::Null, |value| Cell::Text(value.to_owned())))
    };
    assert_eq!(
        read(col("s").trim()),
        text([Some("ab"), Some("ß"), Some(""), Some(""), None])
    );
    assert_eq!(
        read(col("s").upper()),
        text([Some(" AB "), Some("SS"), Some("\u{a0} "), Some(""), None])
    );
    assert_eq!(
        read(col("s").trim().blank_as_null()),
        text([Some("ab"), Some("ß"), None, None, None])
    );
    assert_eq!(
        read(col("s").blank_as_null()),
        text([Some(" ab "), Some("ß"), None, None, None])
    );
    // No blank around any text.
    let table = Table::builder().col("s", ["ab", "", "ß"]).build().unwrap();
    let kept = table
        .select_columns(&[col("s").trim().blank_as_null()])
        .unwrap();
    assert_eq!(
        kept.text("s").unwrap().iter().collect::<Vec<_>>(),
        [Some("ab"), None, Some("ß")]
    );
    let truths = |values: [Option<bool>; 5]| {
        values.map(|value| value.map_or(Cell::Null, |value| Cell::Int(value.into())))
    };
    assert_eq!(
        read(col("s").contains("b")),
        truths([Some(true), Some(false), Some(false), Some(false), None])
    );
    assert_eq!(
        read(col("s").trim().is_in(["ab", ""])),
        truths([Some(true), Some(false), Some(true), Some(true), None])
    );
}

#[test]
fn a_factor_stays_a_factor_until_it_is_worked_on() {
    let table = Table::builder()
        .col(
            "arm",
            FactorCol::new(&[1_u32, 0, 1], ["low", "high"])
                .unwrap()
                .into_static(),
        )
        .build()
        .unwrap();
    let kinds = |exprs: &[Expr]| -> Vec<&'static str> {
        table
            .select_columns(exprs)
            .unwrap()
            .iter()
            .map(|(_, column)| column.kind().as_str())
            .collect()
    };
    assert_eq!(
        kinds(&[col("arm"), col("arm").upper().alias("u")]),
        ["factor", "text"]
    );
    let first = table
        .group_by(&["arm"], &[col("arm").agg(Agg::First).alias("f")])
        .unwrap();
    assert_eq!(first.get("f").unwrap().kind().as_str(), "factor");
    let high = table.filter_by(&col("arm").eq("high")).unwrap();
    assert_eq!(high.n_rows(), 2);
}

#[test]
fn a_table_of_aggregates_has_one_row() {
    let table = ints(&[1, 2, 3]);
    let one = table.select_columns(&[len(), col("x").agg(Agg::Sum), lit("all").alias("which")]);
    let one = one.unwrap();
    assert_eq!(one.n_rows(), 1);
    assert_eq!(one.names().collect::<Vec<_>>(), ["len", "x", "which"]);
    let beside = table.select_columns(&[col("x"), len()]).unwrap();
    assert_eq!(beside.u32("len").unwrap().values(), [3, 3, 3]);
    let share = table
        .evaluate(&(col("x") / col("x").agg(Agg::Sum)))
        .unwrap();
    assert_eq!(cells(&share), [1.0, 2.0, 3.0].map(|x| float(x / 6.0)));
    // An empty table has a number of rows, and no greatest value.
    let none = ints(&[])
        .select_columns(&[len(), col("x").agg(Agg::Max)])
        .unwrap();
    assert_eq!(none.u32("len").unwrap().values(), [0]);
    assert_eq!(none.i32("x").unwrap().get(0), None);
}

#[test]
fn an_empty_table_passes_every_operator() {
    let table = Table::builder()
        .col("k", Vec::<String>::new())
        .col("x", Vec::<f64>::new())
        .build()
        .unwrap();
    let sum = [col("x").agg(Agg::Sum)];
    for made in [
        table.sort(&[SortKey::asc("k")]).unwrap(),
        table.unique(&["k"]).unwrap(),
        table.group_by(&["k"], &sum).unwrap(),
        table.filter_by(&col("x").gt(0)).unwrap(),
        table.take(&[]).unwrap(),
        table
            .join(&table.project(&["k"]).unwrap(), &Join::lookup(&["k"]))
            .unwrap(),
        table.with_columns(&[(col("x") + 1).alias("x")]).unwrap(),
        stack(&[table.clone(), table.clone()]).unwrap(),
    ] {
        assert_eq!(held(&made), held(&table));
    }
}

#[test]
fn what_does_not_fit_a_table_is_refused() {
    let table = ints(&[1, 2]);
    assert!(matches!(
        table.filter(&(&[true]).into()),
        Err(Error::Input(InputError::Length { .. }))
    ));
    assert!(matches!(
        table.take(&[2]),
        Err(Error::Input(InputError::NotBelow { .. }))
    ));
    assert!(table.sort(&[SortKey::asc("y")]).is_err());
    let text = Table::builder().col("x", vec!["1"]).build().unwrap();
    assert!(table.join(&text, &Join::inner(&["x"])).is_err());
    let clash = Table::builder()
        .col("x", vec![1])
        .col("y", vec![1])
        .build()
        .unwrap();
    assert!(clash.join(&clash, &Join::inner(&["x"])).is_err());
    let q = Agg::Quantile {
        q: 1.5,
        interpolation: Interpolation::Linear,
    };
    assert!(table.evaluate(&col("x").agg(q)).is_err());
}

#[test]
fn factors_stack_on_the_levels_of_both() {
    let arm = |codes: [u32; 2], levels: [&str; 2]| {
        let arm = FactorCol::new(&codes, levels).unwrap().into_static();
        Table::builder().col("arm", arm).build().unwrap()
    };
    let one = arm([1, 0], ["low", "high"]);
    let stacked = stack(&[one.clone(), arm([0, 1], ["high", "none"]), one.clone()]).unwrap();
    let factor = stacked.factor("arm").unwrap();
    assert_eq!(factor.levels(), &["low", "high", "none"].into());
    assert_eq!(factor.codes().values(), [1, 0, 1, 2, 1, 0]);
    // With text it is text.
    let text = Table::builder().col("arm", vec!["x"]).build().unwrap();
    let stacked = stack_union(&[one, text]).unwrap();
    assert_eq!(stacked.text("arm").unwrap(), &["high", "low", "x"].into());
}

#[test]
fn a_stack_wants_the_same_columns_and_a_union_does_not() {
    let one = Table::builder()
        .col("x", vec![1])
        .col("y", vec![2.0])
        .build()
        .unwrap();
    let two = Table::builder()
        .col("x", vec![0.5])
        .col("z", vec!["a"])
        .build()
        .unwrap();
    let three = Table::builder()
        .col("z", vec![None::<i32>])
        .col("x", vec![7_i64])
        .build()
        .unwrap();
    assert!(stack(&[one.clone(), two.clone()]).is_err());
    assert!(stack(&[one.project(&["x"]).unwrap(), two.project(&["x"]).unwrap()]).is_err());
    let union = stack_union(&[one.clone(), two.clone(), three]).unwrap();
    assert_eq!(
        held(&union),
        [
            ("x", "f64", vec![float(1.0), float(0.5), float(7.0)]),
            ("y", "f64", vec![float(2.0), Cell::Null, Cell::Null]),
            (
                "z",
                "text",
                vec![Cell::Null, Cell::Text("a".into()), Cell::Null]
            ),
        ]
        .map(|(name, kind, cells)| (name.to_owned(), kind.to_owned(), cells))
    );
    let clash = Table::builder().col("z", vec![1]).build().unwrap();
    assert!(stack_union(&[two, clash]).is_err());
    assert!(stack_union(&[]).is_err());
}

#[test]
fn keys_of_kinds_that_meet_join() {
    let factor = |codes: &[u32], levels: [&str; 3]| {
        let factor = FactorCol::new(codes, levels).unwrap();
        Column::Factor(factor.into_static())
    };
    let left = ["b", "c", "a", "b"];
    let right = ["c", "b"];
    let text = |values: &[&str]| values.iter().map(|text| Some(*text)).collect();
    let lefts = [
        factor(&[1, 2, 0, 1], ["a", "b", "c"]),
        factor(&[0, 1, 2, 0], ["b", "c", "a"]),
        Column::Text(text(&left)),
        Column::I32(Col::from_vec(vec![2, 3, 1, 2])),
        Column::I64(Col::from_vec(vec![2, 3, 1, 2])),
        Column::U32(Col::from_vec(vec![2, 3, 1, 2])),
    ];
    let rights = [
        factor(&[2, 1], ["a", "b", "c"]),
        factor(&[0, 1], ["c", "b", "x"]),
        Column::Text(text(&right)),
        Column::I32(Col::from_vec(vec![3, 2])),
        Column::I64(Col::from_vec(vec![3, 2])),
        Column::U32(Col::from_vec(vec![3, 2])),
    ];
    for (one, key) in lefts.iter().enumerate() {
        for (two, other) in rights.iter().enumerate() {
            let left = Table::new([("key", key.clone())]).unwrap();
            let right = Table::new([
                ("key", other.clone()),
                ("n", Column::I32(Col::from_vec(vec![30, 20]))),
            ])
            .unwrap();
            let joined = everywhere(|| held_of(left.join(&right, &Join::lookup(&["key"]))));
            if (one < 3) != (two < 3) {
                assert!(joined.is_err(), "{one} with {two}");
                continue;
            }
            let joined = joined.unwrap();
            let expected = [Cell::Int(20), Cell::Int(30), Cell::Null, Cell::Int(20)];
            assert_eq!(joined[1].2, expected, "{one} with {two}");
            assert_eq!(joined[0].2, cells(key), "{one} with {two}");
        }
    }
}

/// Values are rounded before they are added, a null is left out, and a value
/// that is no number is refused.
#[test]
fn a_fixed_sum_adds_rounded_values() {
    let table = |cost: Vec<Option<f64>>| {
        Table::builder()
            .col("id", ["a", "b", "a", "a"])
            .col("cost", cost)
            .build()
            .unwrap()
    };
    let sums = |cost, places| {
        table(cost).group_by(
            &["id"],
            &[col("cost").agg(Agg::FixedSum { places }).alias("cost")],
        )
    };
    let cost = vec![Some(0.14), None, Some(0.14), Some(0.14)];
    let made = sums(cost.clone(), 1).unwrap();
    assert_eq!(made.f64("cost").unwrap().values(), [0.3, 0.0]);
    let made = sums(cost, 6).unwrap();
    assert_eq!(made.f64("cost").unwrap().values(), [0.42, 0.0]);
    let refused = sums(vec![Some(f64::NAN), None, None, None], 6).unwrap_err();
    assert!(refused.to_string().contains("cost"), "{refused}");
}
