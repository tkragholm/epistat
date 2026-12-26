//! The working out of an expression.
//!
//! First the aggregates are worked out, each over the groups it stands in, and
//! put in the expression as columns of one value a group. What is left takes
//! each row on its own, and is worked out a morsel of rows at a time, across
//! the pool when the table is long, so that no column between the first and
//! the last is held whole.

use std::ops::Range;
use std::sync::Arc;

use arrow_arith::{boolean, numeric};
use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Float64Type, Int32Type, Int64Type, UInt32Type};
use arrow_array::{
    Array, ArrayRef, BooleanArray, Date32Array, Datum, Float64Array, Int32Array, Int64Array,
    Scalar, StringArray, new_null_array,
};
use arrow_buffer::NullBuffer;
use arrow_ord::cmp;
use arrow_schema::{ArrowError, DataType};
use arrow_select::zip::zip;
use epistat_core::{Column, Day, Table};
use epistat_kernels::math;
use foldhash::fast::FixedState;
use hashbrown::HashSet;

use super::{Expr, Fun, Literal, Node};
use crate::agg::{Agg, aggregate};
use crate::arrays;
use crate::canon::{canon, canonical};
use crate::convert::{by_morsel, convert, data_type, kind_name, small_text};
use crate::error::{Error, Result};
use crate::gather::{Picks, gather};
use crate::groups::Members;
use crate::ops::truths;

/// The values of an [`Expr::is_in`].
#[derive(Debug)]
pub(super) struct Set {
    text: HashSet<String, FixedState>,
    ints: HashSet<i64, FixedState>,
    /// The bits of the canonical floats.
    floats: HashSet<u64, FixedState>,
    dates: HashSet<i32, FixedState>,
}

impl Set {
    pub(super) fn of(values: impl Iterator<Item = Literal>) -> Self {
        let mut set = Self {
            text: HashSet::default(),
            ints: HashSet::default(),
            floats: HashSet::default(),
            dates: HashSet::default(),
        };
        for value in values {
            match value {
                Literal::Null => {}
                Literal::Bool(value) => {
                    set.ints.insert(value.into());
                }
                Literal::Int(value) => {
                    set.ints.insert(value);
                }
                Literal::Float(value) => {
                    set.floats.insert(canon(value).to_bits());
                }
                Literal::Text(value) => {
                    set.text.insert(value);
                }
                Literal::Date(day) => {
                    // No date column holds a day past the range of 32 bits.
                    set.dates.extend(day.unix_days_i32());
                }
            }
        }
        set
    }

    /// Whether the set holds values of another kind than the three given sizes
    /// are of.
    fn others(&self, own: usize) -> bool {
        self.text.len() + self.ints.len() + self.floats.len() + self.dates.len() > own
    }

    fn holds(&self, array: &ArrayRef) -> Result<ArrayRef> {
        let undefined = || {
            Err(Error::Undefined(format!(
                "a column of kind {} holds none of the kinds of the values it is looked up in",
                kind_name(array.data_type())
            )))
        };
        let found: BooleanArray = match array.data_type() {
            DataType::Null => return Ok(new_null_array(&DataType::Boolean, array.len())),
            DataType::Utf8 => {
                if self.others(self.text.len()) {
                    return undefined();
                }
                let text = array.as_string::<i32>().iter();
                text.map(|text| text.map(|text| self.text.contains(text)))
                    .collect()
            }
            DataType::Date32 => {
                if self.others(self.dates.len()) {
                    return undefined();
                }
                let days = array.as_primitive::<Date32Type>().iter();
                days.map(|day| day.map(|day| self.dates.contains(&day)))
                    .collect()
            }
            DataType::Float64 => {
                if self.others(self.floats.len() + self.ints.len()) {
                    return undefined();
                }
                let mut wanted = self.floats.clone();
                wanted.extend(self.ints.iter().map(|&value| canon(value as f64).to_bits()));
                let values = array.as_primitive::<Float64Type>().iter();
                values
                    .map(|x| x.map(|x| wanted.contains(&canon(x).to_bits())))
                    .collect()
            }
            _ if self.floats.is_empty() => {
                if self.others(self.ints.len()) {
                    return undefined();
                }
                // A value past the range of an i64 is in no such set.
                let wide = convert(array, &DataType::Int64)?;
                let nulls = array.nulls();
                let wide = wide.as_primitive::<Int64Type>();
                (0..array.len())
                    .map(|row| {
                        nulls
                            .is_none_or(|nulls| nulls.is_valid(row))
                            .then(|| wide.is_valid(row) && self.ints.contains(&wide.value(row)))
                    })
                    .collect()
            }
            _ => return self.holds(&convert(array, &DataType::Float64)?),
        };
        Ok(Arc::new(found))
    }
}

/// A column worked out before the rows are gone through.
#[derive(Debug, Clone)]
pub(super) struct Made {
    /// The column, of one value when it is the same on every row.
    column: Column<'static>,
    /// The column as an array, a factor as its codes.
    array: ArrayRef,
    /// The labels of a factor.
    levels: Option<ArrayRef>,
    /// Whether it is the same on every row.
    single: bool,
}

impl Made {
    fn new(name: &str, column: Column<'static>, single: bool) -> Result<Self> {
        let levels = match &column {
            Column::Factor(factor) => Some(epistat_arrow::array(
                name,
                &Column::Text(factor.levels().clone()),
            )?),
            _ => None,
        };
        Ok(Self {
            array: arrays::array(name, &column)?,
            column,
            levels,
            single,
        })
    }

    /// The rows `rows`, or the one value there is, a factor as its labels.
    fn read(&self, rows: &Range<usize>) -> Result<Value> {
        let slice = if self.single {
            self.array.clone()
        } else {
            self.array.slice(rows.start, rows.len())
        };
        let array = match &self.levels {
            None => small_text(&slice),
            Some(levels) => {
                let picks = Picks::codes(slice.as_primitive::<UInt32Type>());
                small_text(&gather(levels, &picks)?)
            }
        };
        Ok(if self.single {
            Value::One(array)
        } else {
            Value::Rows(array)
        })
    }
}

/// Where the aggregates of an expression are worked out.
#[derive(Clone, Copy)]
struct Scope<'t> {
    table: &'t Table<'t>,
    /// The groups, or `None` for the table as one group.
    members: Option<&'t Members>,
}

/// `expr` over the rows of `table`: a column of its rows, or of one value
/// when `short` and the expression is the same on every row.
pub(crate) fn evaluate(table: &Table<'_>, expr: &Expr, short: bool) -> Result<Column<'static>> {
    let node = settled(
        &expr.0,
        Scope {
            table,
            members: None,
        },
    )?;
    let rows = if short && node.is_single() {
        1
    } else {
        table.n_rows()
    };
    worked_out(expr.name(), &node, rows)
}

/// `expr` of each group of the rows of `table`, one value a group.
pub(crate) fn grouped(
    table: &Table<'_>,
    expr: &Expr,
    members: &Members,
) -> Result<Column<'static>> {
    of_groups(table, &expr.0, members)
}

fn of_groups(table: &Table<'_>, node: &Node, members: &Members) -> Result<Column<'static>> {
    if !node.is_aggregate() {
        return Err(Error::Undefined(format!(
            "{} gives more than one value a group; an aggregate gives one",
            node.name()
        )));
    }
    let settled = settled(
        node,
        Scope {
            table,
            members: Some(members),
        },
    )?;
    worked_out(node.name(), &settled, members.len())
}

impl Node {
    /// Whether this has one value for a group of rows.
    fn is_aggregate(&self) -> bool {
        match self {
            Self::Literal(_) | Self::Agg(..) => true,
            Self::Column(_) | Self::Filter(..) | Self::Over(..) | Self::Made(_) => false,
            Self::Alias(input, _) => input.is_aggregate(),
            Self::Call(_, inputs) => inputs.iter().all(Self::is_aggregate),
        }
    }

    /// Whether this, its aggregates worked out, is the same on every row.
    fn is_single(&self) -> bool {
        match self {
            Self::Literal(_) => true,
            Self::Made(made) => made.single,
            _ => self.inputs().into_iter().all(Self::is_single),
        }
    }
}

/// `node` with its columns looked up and its aggregates worked out.
fn settled(node: &Node, scope: Scope<'_>) -> Result<Node> {
    Ok(match node {
        Node::Column(name) => {
            let column = arrays::column(scope.table, name)?.clone().into_static();
            Node::Made(Made::new(name, column, false)?)
        }
        Node::Literal(value) => Node::Literal(value.clone()),
        Node::Made(made) => Node::Made(made.clone()),
        Node::Alias(input, _) => settled(input, scope)?,
        Node::Call(function, inputs) => Node::Call(
            function.clone(),
            inputs
                .iter()
                .map(|input| settled(input, scope))
                .collect::<Result<_>>()?,
        ),
        Node::Filter(..) => {
            return Err(Error::Undefined(format!(
                "{} is filtered outside an aggregate",
                node.name()
            )));
        }
        Node::Over(input, by) => {
            if scope.members.is_some() {
                return Err(Error::Undefined(format!(
                    "{} is taken over groups within an aggregate over groups",
                    node.name()
                )));
            }
            let groups = crate::ops::groups(scope.table, by)?;
            let column = of_groups(scope.table, input, &groups.members())?;
            let spread = arrays::picked(node.name(), &column, &Picks::of(groups.ids))?;
            Node::Made(Made::new(node.name(), spread, false)?)
        }
        Node::Agg(agg, input) => {
            let column = aggregated(*agg, input.as_deref(), scope)?;
            Node::Made(Made::new(node.name(), column, scope.members.is_none())?)
        }
    })
}

/// `agg` of `input` in each group of `scope`.
fn aggregated(agg: Agg, input: Option<&Node>, scope: Scope<'_>) -> Result<Column<'static>> {
    let rows = scope.table.n_rows();
    let whole;
    let members = if let Some(members) = scope.members {
        members
    } else {
        whole = Members::whole(rows)?;
        &whole
    };
    // The rows an aggregate reads are those of the table, whichever groups it
    // stands in.
    let over_rows = |node: &Node| -> Result<Column<'static>> {
        let table = Scope {
            table: scope.table,
            members: None,
        };
        if node.has_aggregate() {
            return Err(Error::Undefined(format!(
                "{agg:?} of {}, which is an aggregate itself",
                node.name()
            )));
        }
        worked_out(node.name(), &settled(node, table)?, rows)
    };
    match input {
        None => aggregate(agg, "the rows", None, members),
        Some(Node::Filter(input, condition)) => {
            let Column::Bool(keep) = over_rows(condition)? else {
                return Err(Error::Undefined(format!(
                    "the condition {} is filtered by is not a truth value",
                    input.name()
                )));
            };
            let kept = members.kept(&truths(&keep)?);
            aggregate(agg, input.name(), Some(&over_rows(input)?), &kept)
        }
        Some(input) => aggregate(agg, input.name(), Some(&over_rows(input)?), members),
    }
}

impl Node {
    /// Whether an aggregate over the rows of the table is part of this.
    fn has_aggregate(&self) -> bool {
        match self {
            Self::Agg(..) => true,
            // What is taken over groups is a column again.
            Self::Over(..) => false,
            _ => self.inputs().into_iter().any(Self::has_aggregate),
        }
    }
}

/// `node`, its aggregates worked out, on `rows` rows. A column on its own is
/// handed on as it is.
fn worked_out(name: &str, node: &Node, rows: usize) -> Result<Column<'static>> {
    if let Node::Made(made) = node {
        if !made.single || rows == 1 {
            return Ok(made.column.clone());
        }
        return arrays::picked(name, &made.column, &Picks::of(vec![0; rows]));
    }
    let array = by_morsel(rows, |range| {
        let value = value(node, &range)?;
        let to = value.kind()?;
        value.filled(&to, range.len())
    })?;
    if array.data_type() == &DataType::Null {
        return Err(Error::Undefined(format!(
            "{name} is null on every row and of no kind; cast it to one"
        )));
    }
    Ok(epistat_arrow::column(name, array.as_ref())?)
}

/// What a part of an expression comes to on a morsel of rows.
#[derive(Debug, Clone)]
enum Value {
    /// A value a row.
    Rows(ArrayRef),
    /// One value, the same on every row.
    One(ArrayRef),
    /// A constant, whose kind depends on what it meets.
    Constant(Literal),
}

/// The kind of a value, or the constant it is.
#[derive(Clone, PartialEq)]
enum Kind {
    Of(DataType),
    Int(i64),
    Float,
}

impl Kind {
    /// The Arrow type of a value that meets no other.
    fn settled(&self) -> DataType {
        match self {
            Self::Of(kind) => kind.clone(),
            Self::Int(value) if i32::try_from(*value).is_ok() => DataType::Int32,
            Self::Int(_) => DataType::Int64,
            Self::Float => DataType::Float64,
        }
    }

    /// The kind that holds both, when there is one.
    fn meet(&self, other: &Self) -> Option<Self> {
        use DataType::{Boolean, Float64, Int32, Int64, Null, UInt32, UInt64};
        let of = |kind: &DataType| Some(Self::Of(kind.clone()));
        match (self, other) {
            (Self::Of(Null), other) | (other, Self::Of(Null)) => Some(other.clone()),
            (Self::Of(one), Self::Of(two)) => match (one, two) {
                _ if one == two => of(one),
                (Boolean, number) | (number, Boolean) if number.is_numeric() => of(number),
                (Float64, number) | (number, Float64) if number.is_numeric() => of(&Float64),
                (Int32 | UInt32 | Int64, Int32 | UInt32 | Int64) => of(&Int64),
                (UInt32, UInt64) | (UInt64, UInt32) => of(&UInt64),
                _ => None,
            },
            (Self::Of(kind), Self::Int(value)) | (Self::Int(value), Self::Of(kind)) => {
                let fits = match kind {
                    Int64 | Float64 => true,
                    Int32 => i32::try_from(*value).is_ok(),
                    UInt32 => u32::try_from(*value).is_ok(),
                    UInt64 => u64::try_from(*value).is_ok(),
                    Boolean => return Some(Self::Int(*value)),
                    _ => return None,
                };
                if fits {
                    return of(kind);
                }
                matches!(kind, Int32 | UInt32).then(|| Self::Of(Int64))
            }
            (Self::Of(kind), Self::Float) | (Self::Float, Self::Of(kind)) => {
                (kind.is_numeric() || *kind == Boolean).then_some(Self::Of(Float64))
            }
            (Self::Int(one), Self::Int(two)) => {
                let larger = if one.unsigned_abs() > two.unsigned_abs() {
                    *one
                } else {
                    *two
                };
                Some(Self::Int(larger))
            }
            (Self::Int(_) | Self::Float, Self::Int(_) | Self::Float) => Some(Self::Float),
        }
    }
}

/// The kind that holds the values of both, when there is one.
pub(crate) fn met(one: &DataType, two: &DataType) -> Option<DataType> {
    let met = Kind::Of(one.clone()).meet(&Kind::Of(two.clone()))?;
    Some(met.settled())
}

impl std::fmt::Display for Kind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&kind_name(&self.settled()))
    }
}

impl Value {
    fn read_kind(&self) -> Result<Kind> {
        Ok(match self {
            Self::Rows(array) | Self::One(array) => Kind::Of(array.data_type().clone()),
            Self::Constant(Literal::Int(value)) => Kind::Int(*value),
            Self::Constant(Literal::Float(_)) => Kind::Float,
            Self::Constant(value) => Kind::Of(one_row(value)?.data_type().clone()),
        })
    }

    fn kind(&self) -> Result<DataType> {
        Ok(self.read_kind()?.settled())
    }

    /// The value as an array of `to`, of one row when it is the same on
    /// every row.
    fn cast(&self, to: &DataType) -> Result<(ArrayRef, bool)> {
        let (array, single) = match self {
            Self::Rows(array) => (array.clone(), false),
            Self::One(array) => (array.clone(), true),
            Self::Constant(value) => (one_row(value)?, true),
        };
        let made = convert(&array, to)?;
        if made.logical_null_count() > array.logical_null_count() {
            return Err(Error::OutOfRange(format!(
                "a value of kind {} does not convert to {}",
                kind_name(array.data_type()),
                kind_name(to)
            )));
        }
        Ok((made, single))
    }

    /// The value as an array of `to` on `rows` rows.
    fn filled(&self, to: &DataType, rows: usize) -> Result<ArrayRef> {
        let (array, single) = self.cast(to)?;
        if !single || rows == 1 {
            return Ok(array);
        }
        let rows = arrow_array::UInt32Array::from(vec![0u32; rows]);
        Ok(arrow_select::take::take(&array, &rows, None)?)
    }
}

/// A constant as an array of one row.
fn one_row(value: &Literal) -> Result<ArrayRef> {
    Ok(match value {
        Literal::Null => new_null_array(&DataType::Null, 1),
        Literal::Bool(value) => Arc::new(BooleanArray::from(vec![*value])),
        Literal::Int(value) => match i32::try_from(*value) {
            Ok(value) => Arc::new(Int32Array::from(vec![value])),
            Err(_) => Arc::new(Int64Array::from(vec![*value])),
        },
        Literal::Float(value) => Arc::new(Float64Array::from(vec![*value])),
        Literal::Text(value) => Arc::new(StringArray::from(vec![value.as_str()])),
        Literal::Date(day) => {
            let days = day.unix_days_i32().ok_or_else(|| {
                Error::OutOfRange(format!("{day} is past the range of a date column"))
            })?;
            Arc::new(Date32Array::from(vec![days]))
        }
    })
}

/// The value of `node` on the rows `rows`.
fn value(node: &Node, rows: &Range<usize>) -> Result<Value> {
    match node {
        Node::Made(made) => made.read(rows),
        Node::Literal(value) => Ok(Value::Constant(value.clone())),
        Node::Call(function, inputs) => {
            let inputs: Vec<Value> = inputs
                .iter()
                .map(|input| value(input, rows))
                .collect::<Result<_>>()?;
            called(function, &inputs, rows.len())
        }
        Node::Column(_) | Node::Alias(..) | Node::Agg(..) | Node::Filter(..) | Node::Over(..) => {
            Err(Error::Undefined(format!(
                "{} is not worked out yet",
                node.name()
            )))
        }
    }
}

/// The kind all of `values` meet in.
fn common(what: &str, values: &[Value]) -> Result<DataType> {
    let mut kinds = values.iter().map(Value::read_kind);
    let mut kind = kinds.next().unwrap_or(Ok(Kind::Of(DataType::Null)))?;
    for other in kinds {
        let other = other?;
        kind = kind.meet(&other).ok_or_else(|| {
            Error::Undefined(format!("{what} is not defined for {kind} and {other}"))
        })?;
    }
    Ok(kind.settled())
}

/// `kernel` of two values of `to`, one row standing for all of them where it
/// is the same on every row. Two such values give one row.
fn paired<T>(
    values: &[Value],
    to: &DataType,
    prepare: impl Fn(&ArrayRef) -> ArrayRef,
    kernel: impl Fn(&dyn Datum, &dyn Datum) -> Result<T, ArrowError>,
) -> Result<(T, bool)> {
    let (left, left_single) = values[0].cast(to)?;
    let (right, right_single) = values[1].cast(to)?;
    let (left, right) = (prepare(&left), prepare(&right));
    let made = match (left_single, right_single) {
        (true, false) => kernel(&Scalar::new(left), &right),
        (false, true) => kernel(&left, &Scalar::new(right)),
        _ => kernel(&left, &right),
    };
    let made = made.map_err(|error| match error {
        ArrowError::ArithmeticOverflow(message) => Error::OutOfRange(message),
        error => Error::Arrow(error),
    })?;
    Ok((made, left_single && right_single))
}

fn wrapped((array, single): (ArrayRef, bool)) -> Value {
    if single {
        Value::One(array)
    } else {
        Value::Rows(array)
    }
}

/// The one input of a function as an array of its own kind.
fn own(value: &Value) -> Result<(ArrayRef, bool)> {
    value.cast(&value.kind()?)
}

/// The one input of a function that reads `wanted`.
fn only(what: &str, wanted: &DataType, value: &Value) -> Result<(ArrayRef, bool)> {
    let kind = value.kind()?;
    if kind != *wanted && kind != DataType::Null {
        return Err(Error::Undefined(format!(
            "{what} is not defined for {}",
            kind_name(&kind)
        )));
    }
    value.cast(wanted)
}

/// Where `mask` is true, `then`, and `otherwise` elsewhere, `mask` without
/// nulls.
fn chosen(
    mask: &BooleanArray,
    then: &(ArrayRef, bool),
    otherwise: &(ArrayRef, bool),
) -> Result<ArrayRef> {
    let datum = |(array, single): &(ArrayRef, bool)| -> Box<dyn Datum> {
        if *single {
            Box::new(Scalar::new(array.clone()))
        } else {
            Box::new(array.clone())
        }
    };
    Ok(zip(mask, &*datum(then), &*datum(otherwise))?)
}

fn no_nulls(mask: &BooleanArray) -> BooleanArray {
    match mask.nulls() {
        Some(nulls) => BooleanArray::new(mask.values() & nulls.inner(), None),
        None => mask.clone(),
    }
}

#[expect(clippy::too_many_lines, reason = "one arm for each function")]
fn called(function: &Fun, inputs: &[Value], rows: usize) -> Result<Value> {
    let text = || only(&format!("{function:?}"), &DataType::Utf8, &inputs[0]);
    let truth = |value: &Value| only(&format!("{function:?}"), &DataType::Boolean, value);
    Ok(match function {
        Fun::Add | Fun::Sub | Fun::Mul | Fun::Div => {
            let what = match function {
                Fun::Add => "+",
                Fun::Sub => "-",
                Fun::Mul => "*",
                _ => "/",
            };
            let common = common(what, inputs)?;
            let to = match (&common, function) {
                (DataType::Null, _) => return Ok(Value::Constant(Literal::Null)),
                (kind, Fun::Div) if kind.is_numeric() => DataType::Float64,
                (kind, _) if kind.is_numeric() => kind.clone(),
                (kind, _) => {
                    return Err(Error::Undefined(format!(
                        "{what} is not defined for {}",
                        kind_name(kind)
                    )));
                }
            };
            wrapped(paired(
                inputs,
                &to,
                Clone::clone,
                |one, two| match function {
                    Fun::Add => numeric::add(one, two),
                    Fun::Sub => numeric::sub(one, two),
                    Fun::Mul => numeric::mul(one, two),
                    _ => numeric::div(one, two),
                },
            )?)
        }
        Fun::Eq | Fun::NotEq | Fun::Lt | Fun::LtEq | Fun::Gt | Fun::GtEq => {
            let to = common("a comparison", inputs)?;
            if to == DataType::Null {
                return Ok(Value::One(new_null_array(&DataType::Boolean, 1)));
            }
            let (made, single) = paired(inputs, &to, canonical, |one, two| match function {
                Fun::Eq => cmp::eq(one, two),
                Fun::NotEq => cmp::neq(one, two),
                Fun::Lt => cmp::lt(one, two),
                Fun::LtEq => cmp::lt_eq(one, two),
                Fun::Gt => cmp::gt(one, two),
                _ => cmp::gt_eq(one, two),
            })?;
            wrapped((Arc::new(made), single))
        }
        Fun::And | Fun::Or => {
            let (one, two) = (truth(&inputs[0])?, truth(&inputs[1])?);
            let single = one.1 && two.1;
            let full = |(array, one): (ArrayRef, bool)| {
                if one && !single {
                    Value::One(array).filled(&DataType::Boolean, rows)
                } else {
                    Ok(array)
                }
            };
            let (one, two) = (full(one)?, full(two)?);
            let (one, two) = (one.as_boolean(), two.as_boolean());
            let made = if matches!(function, Fun::And) {
                boolean::and_kleene(one, two)?
            } else {
                boolean::or_kleene(one, two)?
            };
            wrapped((Arc::new(made), single))
        }
        Fun::Not => {
            let (array, single) = truth(&inputs[0])?;
            wrapped((Arc::new(boolean::not(array.as_boolean())?), single))
        }
        Fun::IsNull => {
            let (array, single) = own(&inputs[0])?;
            wrapped((Arc::new(boolean::is_null(&array)?), single))
        }
        Fun::Round(decimals) => {
            let (array, single) = own(&inputs[0])?;
            if array.data_type() != &DataType::Float64 {
                let (array, single) = only_integer("round", array, single)?;
                return Ok(wrapped((array, single)));
            }
            if *decimals > 22 {
                return Err(Error::OutOfRange(format!(
                    "{decimals} places to round at; at most 22 are exact"
                )));
            }
            let factor = (0..*decimals).fold(1.0, |power, _| power * 10.0);
            let rounded = array
                .as_primitive::<Float64Type>()
                .unary::<_, Float64Type>(|x| (x * factor).round_ties_even() / factor);
            wrapped((Arc::new(rounded), single))
        }
        Fun::Clip => clipped(inputs, rows)?,
        Fun::FillNull => {
            let to = common("fill_null", inputs)?;
            let (value, fill) = (inputs[0].cast(&to)?, inputs[1].cast(&to)?);
            if value.0.logical_null_count() == 0 {
                return Ok(wrapped(value));
            }
            if value.1 {
                return Ok(wrapped(fill));
            }
            let present = boolean::is_not_null(&value.0)?;
            Value::Rows(chosen(&present, &value, &fill)?)
        }
        Fun::When => {
            let to = common("when", &inputs[1..])?;
            let (then, otherwise) = (inputs[1].cast(&to)?, inputs[2].cast(&to)?);
            let (mask, single) = truth(&inputs[0])?;
            let mask = no_nulls(mask.as_boolean());
            if single {
                return Ok(wrapped(if mask.value(0) { then } else { otherwise }));
            }
            Value::Rows(chosen(&mask, &then, &otherwise)?)
        }
        Fun::Cast { to, strict } => {
            let to = data_type(*to)?;
            let (array, single) = own(&inputs[0])?;
            let made = convert(&array, &to)?;
            let lost = made.logical_null_count() - array.logical_null_count();
            if *strict && lost > 0 {
                return Err(Error::OutOfRange(format!(
                    "{lost} of {} values of kind {} do not convert to {}",
                    array.len(),
                    kind_name(array.data_type()),
                    kind_name(&to)
                )));
            }
            wrapped((made, single))
        }
        Fun::IsIn(set) => {
            let (array, single) = own(&inputs[0])?;
            wrapped((set.holds(&array)?, single))
        }
        Fun::Least => {
            let to = common("least", inputs)?;
            let mut least = inputs
                .first()
                .ok_or_else(|| Error::Undefined("the least of no values".into()))?
                .filled(&to, rows)?;
            for input in &inputs[1..] {
                let other = input.filled(&to, rows)?;
                let less = cmp::lt(&canonical(&other), &canonical(&least))?;
                // The other is taken where it is less, and where it is alone.
                let alone =
                    boolean::and(&boolean::is_null(&least)?, &boolean::is_not_null(&other)?)?;
                let take = boolean::or(&no_nulls(&less), &alone)?;
                least = zip(&take, &other, &least)?;
            }
            Value::Rows(least)
        }
        Fun::Trim => {
            let (array, single) = text()?;
            let held = array.as_string::<i32>();
            // Text without blanks around it is handed on, not copied.
            let blanks = |text: &str| text.trim().len() < text.len();
            let made: ArrayRef = if held.iter().flatten().any(blanks) {
                let trimmed = held.iter().map(|text| text.map(str::trim));
                Arc::new(trimmed.collect::<StringArray>())
            } else {
                array
            };
            wrapped((made, single))
        }
        Fun::Upper => {
            let (array, single) = text()?;
            let upper = array.as_string::<i32>().iter();
            let upper: StringArray = upper.map(|text| text.map(str::to_uppercase)).collect();
            wrapped((Arc::new(upper), single))
        }
        Fun::BlankAsNull => {
            let (array, single) = text()?;
            let held = array.as_string::<i32>();
            let filled = |text: Option<&str>| text.is_some_and(|text| !text.trim().is_empty());
            let filled: NullBuffer = held.iter().map(filled).collect();
            let (offsets, bytes) = (held.offsets().clone(), held.values().clone());
            let made = StringArray::try_new(offsets, bytes, Some(filled))?;
            wrapped((Arc::new(made), single))
        }
        Fun::Contains(part) => {
            let (array, single) = only("contains", &DataType::Utf8, &inputs[0])?;
            let text = array.as_string::<i32>();
            let found: BooleanArray = text
                .iter()
                .map(|text| text.map(|text| text.contains(part.as_str())))
                .collect();
            wrapped((Arc::new(found), single))
        }
        Fun::Year => {
            let (array, single) = only("year", &DataType::Date32, &inputs[0])?;
            let years = array
                .as_primitive::<Date32Type>()
                .unary_opt::<_, Int32Type>(|day| {
                    i32::try_from(Day::from_unix_days_i32(day).year()).ok()
                });
            wrapped((Arc::new(years), single))
        }
        Fun::Ln => {
            if !inputs[0].read_kind()?.settled().is_numeric() {
                return Err(Error::Undefined("ln is not defined for text".into()));
            }
            let (array, single) = inputs[0].cast(&DataType::Float64)?;
            let logs = array
                .as_primitive::<Float64Type>()
                .unary_opt::<_, Float64Type>(|x| (x > 0.0).then(|| math::ln(x)));
            wrapped((Arc::new(logs), single))
        }
    })
}

/// An integer or nothing but nulls, which a function hands on as it is.
fn only_integer(what: &str, array: ArrayRef, single: bool) -> Result<(ArrayRef, bool)> {
    if array.data_type().is_integer() || array.data_type() == &DataType::Null {
        return Ok((array, single));
    }
    Err(Error::Undefined(format!(
        "{what} is not defined for {}",
        kind_name(array.data_type())
    )))
}

/// The first of `inputs` held between the second and the third.
fn clipped(inputs: &[Value], rows: usize) -> Result<Value> {
    let kind = inputs[0].read_kind()?;
    let to = kind.settled();
    for bound in &inputs[1..] {
        let bound = bound.read_kind()?;
        if kind.meet(&bound).map(|kind| kind.settled()).as_ref() != Some(&to) {
            return Err(Error::Undefined(format!(
                "{kind} is not clipped at a bound of kind {bound}"
            )));
        }
    }
    let array = inputs[0].filled(&to, rows)?;
    let known = match array.data_type() {
        DataType::Float64 => {
            let floats = array.as_primitive::<Float64Type>();
            BooleanArray::from_unary(floats, |x| !x.is_nan())
        }
        _ => boolean::is_not_null(&array)?,
    };
    let canon = canonical(&array);
    let mut made = array;
    for (bound, upper) in [(&inputs[1], false), (&inputs[2], true)] {
        let bound = bound.cast(&to)?;
        let limit: Box<dyn Datum> = if bound.1 {
            Box::new(Scalar::new(canonical(&bound.0)))
        } else {
            Box::new(canonical(&bound.0))
        };
        let past = if upper {
            cmp::gt(&canon, &*limit)?
        } else {
            cmp::lt(&canon, &*limit)?
        };
        let past = no_nulls(&boolean::and(&past, &known)?);
        made = chosen(&past, &bound, &(made, false))?;
    }
    Ok(Value::Rows(made))
}
