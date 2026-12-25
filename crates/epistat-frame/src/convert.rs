//! Columns read as another kind.
//!
//! A value converts when the other kind holds it, and is null otherwise; a
//! caller that wants no value lost counts the nulls. The conversions are
//!
//! | from | to | rule |
//! | --- | --- | --- |
//! | text | a number | one whole number: "+2", ".5", "1e3" and "inf" are, " 1", "1,5" and "" are not, and "9.0" is no integer |
//! | text | a date | a real day written `YYYY-MM-DD` |
//! | a float | an integer | when it is whole and in the range |
//! | an integer | another, or a date as days since 1970 | when it is in the range |
//! | a number | a truth value | whether it is not zero; NaN does not convert |
//! | a truth value | a number | 1 or 0 |
//! | a date | an integer | the days since 1970 |
//! | anything | text | as [`float_text`] writes a float, `true` or `false`, and `YYYY-MM-DD` |
//!
//! and every other pair of kinds is an error.

use std::fmt::Write;
use std::sync::Arc;

use arrow_array::builder::StringBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Float64Type, Int32Type, Int64Type, UInt32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, ArrowPrimitiveType, BooleanArray, PrimitiveArray, StringArray};
use arrow_schema::DataType;
use epistat_core::{ColumnKind, Day};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::gather::stacked;
use crate::parallel::{morsels, split};

/// The Arrow type the kernels hold a kind in.
pub(crate) fn data_type(kind: ColumnKind) -> Result<DataType> {
    Ok(match kind {
        ColumnKind::F64 => DataType::Float64,
        ColumnKind::I32 => DataType::Int32,
        ColumnKind::I64 => DataType::Int64,
        ColumnKind::U32 => DataType::UInt32,
        ColumnKind::U64 => DataType::UInt64,
        ColumnKind::Bool => DataType::Boolean,
        ColumnKind::Text => DataType::Utf8,
        ColumnKind::Date => DataType::Date32,
        kind => return Err(Error::Undefined(format!("no column converts to a {kind}"))),
    })
}

/// The name of an Arrow type as a kind of column.
pub(crate) fn kind_name(data_type: &DataType) -> String {
    match data_type {
        DataType::Float64 => "f64".into(),
        DataType::Int32 => "i32".into(),
        DataType::Int64 => "i64".into(),
        DataType::UInt32 => "u32".into(),
        DataType::UInt64 => "u64".into(),
        DataType::Boolean => "bool".into(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => "text".into(),
        DataType::Date32 => "date".into(),
        other => other.to_string(),
    }
}

/// `f` of each morsel of `rows` rows, put together, across the pool when they
/// are worth splitting.
pub(crate) fn by_morsel(
    rows: usize,
    f: impl Fn(std::ops::Range<usize>) -> Result<ArrayRef> + Sync + Send,
) -> Result<ArrayRef> {
    let Some(morsel) = split(rows) else {
        return f(0..rows);
    };
    let parts: Vec<ArrayRef> = morsels(rows, morsel)
        .into_par_iter()
        .map(f)
        .collect::<Result<_>>()?;
    stacked(&parts)
}

/// `array` as an array of `to`, null where a value does not convert.
pub(crate) fn convert(array: &ArrayRef, to: &DataType) -> Result<ArrayRef> {
    if array.data_type() == to {
        return Ok(array.clone());
    }
    by_morsel(array.len(), |range| {
        converted(&array.slice(range.start, range.len()), to)
    })
}

/// The numbers `f` makes of the values of a text array.
fn parsed<T: ArrowPrimitiveType>(
    text: &StringArray,
    f: impl Fn(&str) -> Option<T::Native>,
) -> ArrayRef {
    let made: PrimitiveArray<T> = text.iter().map(|text| text.and_then(&f)).collect();
    Arc::new(made)
}

/// `f` of each value of a numeric array, a null where it gives none.
fn mapped<A: ArrowPrimitiveType, B: ArrowPrimitiveType>(
    array: &ArrayRef,
    f: impl Fn(A::Native) -> Option<B::Native>,
) -> ArrayRef {
    Arc::new(array.as_primitive::<A>().unary_opt::<_, B>(f))
}

/// The values of a numeric array written out.
fn written<A: ArrowPrimitiveType>(
    array: &ArrayRef,
    write: impl Fn(&mut String, A::Native),
) -> ArrayRef {
    let values = array.as_primitive::<A>();
    let mut made = StringBuilder::with_capacity(values.len(), values.len() * 8);
    let mut text = String::new();
    for value in values {
        match value {
            Some(value) => {
                text.clear();
                write(&mut text, value);
                made.append_value(&text);
            }
            None => made.append_null(),
        }
    }
    Arc::new(made.finish())
}

/// The conversions from one integer type.
fn integers<A: ArrowPrimitiveType>(
    array: &ArrayRef,
    to: &DataType,
    float: impl Fn(A::Native) -> f64,
) -> Option<ArrayRef>
where
    A::Native: Into<i128> + std::fmt::Display,
{
    fn fit<A: ArrowPrimitiveType, B: ArrowPrimitiveType>(array: &ArrayRef) -> ArrayRef
    where
        A::Native: Into<i128>,
        B::Native: TryFrom<i128>,
    {
        mapped::<A, B>(array, |value| B::Native::try_from(value.into()).ok())
    }
    Some(match to {
        DataType::Int32 => fit::<A, Int32Type>(array),
        DataType::Int64 => fit::<A, Int64Type>(array),
        DataType::UInt32 => fit::<A, UInt32Type>(array),
        DataType::UInt64 => fit::<A, UInt64Type>(array),
        DataType::Date32 => fit::<A, Date32Type>(array),
        DataType::Float64 => Arc::new(array.as_primitive::<A>().unary::<_, Float64Type>(float)),
        DataType::Boolean => {
            let numbers = array.as_primitive::<A>();
            Arc::new(BooleanArray::from_unary(numbers, |x| x.into() != 0))
        }
        DataType::Utf8 => written::<A>(array, |out, value| {
            // Writing to a String cannot fail.
            let _ = write!(out, "{value}");
        }),
        _ => return None,
    })
}

fn from_float(array: &ArrayRef, to: &DataType) -> Option<ArrayRef> {
    fn whole<B: ArrowPrimitiveType>(array: &ArrayRef) -> ArrayRef
    where
        B::Native: TryFrom<i128>,
    {
        mapped::<Float64Type, B>(array, |x| {
            // Every i64 and u64 lies within 2^64 of zero, and a whole float
            // within it is exact as an i128.
            #[expect(
                clippy::cast_possible_truncation,
                reason = "whole and below 2^64 in magnitude"
            )]
            (x.fract() == 0.0 && x.abs() <= 18_446_744_073_709_551_616.0)
                .then(|| B::Native::try_from(x as i128).ok())
                .flatten()
        })
    }
    Some(match to {
        DataType::Int32 => whole::<Int32Type>(array),
        DataType::Int64 => whole::<Int64Type>(array),
        DataType::UInt32 => whole::<UInt32Type>(array),
        DataType::UInt64 => whole::<UInt64Type>(array),
        DataType::Boolean => {
            let truths: BooleanArray = array
                .as_primitive::<Float64Type>()
                .iter()
                .map(|x| x.filter(|x| !x.is_nan()).map(|x| x != 0.0))
                .collect();
            Arc::new(truths)
        }
        DataType::Utf8 => written::<Float64Type>(array, write_float),
        _ => return None,
    })
}

fn converted(array: &ArrayRef, to: &DataType) -> Result<ArrayRef> {
    let from = array.data_type();
    let made: Option<ArrayRef> = match from {
        _ if from == to => Some(array.clone()),
        DataType::Null => Some(arrow_array::new_null_array(to, array.len())),
        DataType::LargeUtf8 | DataType::Utf8View => return converted(&small_text(array), to),
        DataType::Utf8 => {
            let text = array.as_string::<i32>();
            match to {
                DataType::Float64 => Some(parsed::<Float64Type>(text, |text| text.parse().ok())),
                DataType::Int32 => Some(parsed::<Int32Type>(text, |text| text.parse().ok())),
                DataType::Int64 => Some(parsed::<Int64Type>(text, |text| text.parse().ok())),
                DataType::UInt32 => Some(parsed::<UInt32Type>(text, |text| text.parse().ok())),
                DataType::UInt64 => Some(parsed::<UInt64Type>(text, |text| text.parse().ok())),
                DataType::Date32 => Some(parsed::<Date32Type>(text, unix_day)),
                _ => None,
            }
        }
        DataType::Int32 => integers::<Int32Type>(array, to, f64::from),
        DataType::Int64 => integers::<Int64Type>(array, to, |x| x as f64),
        DataType::UInt32 => integers::<UInt32Type>(array, to, f64::from),
        DataType::UInt64 => integers::<UInt64Type>(array, to, |x| x as f64),
        DataType::Float64 => from_float(array, to),
        DataType::Boolean => {
            let truths = array.as_boolean();
            if *to == DataType::Utf8 {
                let text: StringArray = truths
                    .iter()
                    .map(|truth| truth.map(|truth| if truth { "true" } else { "false" }))
                    .collect();
                Some(Arc::new(text))
            } else if *to == DataType::Date32 {
                None
            } else {
                let numbers: PrimitiveArray<UInt32Type> =
                    truths.iter().map(|truth| truth.map(u32::from)).collect();
                return converted(&(Arc::new(numbers) as ArrayRef), to);
            }
        }
        DataType::Date32 => match to {
            DataType::Int32 => Some(Arc::new(
                array
                    .as_primitive::<Date32Type>()
                    .reinterpret_cast::<Int32Type>(),
            )),
            DataType::Int64 => Some(mapped::<Date32Type, Int64Type>(array, |x| Some(x.into()))),
            DataType::Utf8 => Some(written::<Date32Type>(array, write_day)),
            _ => None,
        },
        _ => None,
    };
    made.ok_or_else(|| {
        Error::Undefined(format!(
            "a column of kind {} does not convert to {}",
            kind_name(from),
            kind_name(to)
        ))
    })
}

/// Text in the layout with 32-bit offsets, of an array of few rows.
pub(crate) fn small_text(array: &ArrayRef) -> ArrayRef {
    match array.data_type() {
        DataType::LargeUtf8 => Arc::new(array.as_string::<i64>().iter().collect::<StringArray>()),
        DataType::Utf8View => Arc::new(array.as_string_view().iter().collect::<StringArray>()),
        _ => array.clone(),
    }
}

/// The days since 1970-01-01 of a date written `YYYY-MM-DD`, `None` for any
/// other text and for a day that is not in the calendar.
fn unix_day(text: &str) -> Option<i32> {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return None;
    }
    let number = |range: std::ops::Range<usize>| {
        bytes[range].iter().try_fold(0i64, |number, &byte| {
            byte.is_ascii_digit()
                .then(|| number * 10 + i64::from(byte - b'0'))
        })
    };
    let day = Day::civil(number(0..4)?, number(5..7)?, number(8..10)?).ok()?;
    day.unix_days_i32()
}

/// The day `days` after 1970-01-01 as `YYYY-MM-DD`, appended to `out`.
pub(crate) fn write_day(out: &mut String, days: i32) {
    let _ = write!(out, "{}", Day::from_unix_days_i32(days));
}

/// A float as the text columns and the CSV files of this crate hold it: the
/// shortest digits that read back to the same float, in positional notation
/// from $10^{-5}$ up to below $10^{16}$ with at least one decimal, and in
/// exponent notation with a signed exponent otherwise. `NaN`, `inf` and
/// `-inf` are written so.
///
/// ```
/// use epistat_frame::float_text;
///
/// assert_eq!(float_text(1.0), "1.0");
/// assert_eq!(float_text(0.1), "0.1");
/// assert_eq!(float_text(1e16), "1e+16");
/// ```
#[must_use]
pub fn float_text(x: f64) -> String {
    let mut text = String::new();
    write_float(&mut text, x);
    text
}

/// [`float_text`] appended to `out`.
pub(crate) fn write_float(out: &mut String, x: f64) {
    let magnitude = x.abs();
    // Writing to a String cannot fail.
    if x.is_nan() {
        out.push_str("NaN");
    } else if x.is_infinite() {
        out.push_str(if x > 0.0 { "inf" } else { "-inf" });
    } else if magnitude == 0.0 || (1e-5..1e16).contains(&magnitude) {
        let start = out.len();
        let _ = write!(out, "{x}");
        if !out[start..].contains('.') {
            out.push_str(".0");
        }
    } else {
        let digits = format!("{x:e}");
        match digits.split_once('e') {
            Some((mantissa, exponent)) if !exponent.starts_with('-') => {
                let _ = write!(out, "{mantissa}e+{exponent}");
            }
            _ => out.push_str(&digits),
        }
    }
}
