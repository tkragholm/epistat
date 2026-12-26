//! What is made of the values of a group.
//!
//! | aggregate | answer | kind |
//! | --- | --- | --- |
//! | `Len` | the rows | `U32` |
//! | `NUnique` | the distinct values, a null one of them | `U32` |
//! | `First`, `Last` | the value at the group's first or last row, null or not | the column's |
//! | `Min`, `Max` | nulls and NaN skipped, -0.0 below 0.0; NaN when all are NaN | the column's |
//! | `Sum` | the exact sum; 0 for no values | `F64`, `I64` or `U64`; `U32` for booleans |
//! | `FixedSum` | the sum of the values rounded to `places` decimals each | `F64` |
//! | `Mean` | the exact sum over the count; null for no values | `F64` |
//! | `Any` | whether a value is true; false for no values | `Bool` |
//! | `Quantile`, `Median` | below; null for no values | `F64` |
//! | `Std` | below; null for no more values than `ddof` | `F64` |
//!
//! Except where the table says otherwise, a null is skipped.
//!
//! # Algorithm
//!
//! The rows are put in the order of their groups by a counting sort of the
//! group numbers, and each group's rows are read through it, blocks of groups
//! across the pool. A group's answer depends on its own rows alone, in row
//! order, so it is the same at every number of threads.
//!
//! A sum of floats is [exact](epistat_stats::sum::Exact): the sum of the
//! terms rounded once, whatever their order. A sum of integers has 64 bits, so
//! that no sum of an `i32` or a `u32` column overflows, and a sum that 64 bits
//! do not hold is an error. The mean of integers is the exact sum over the
//! count, rounded once.
//!
//! [`Agg::FixedSum`] is the sum of [`FixedPoint`]: a value is the whole number
//! of $10^{-p}$ nearest to it, ties to even, and the whole numbers are added.
//! An amount published to $p$ decimals is then the sum of its published parts.
//!
//! The quantile $q$ of the $n$ values $x_0 \le \dots \le x_{n-1}$, NaN
//! greatest and -0.0 read as 0.0, takes the place $h = q (n - 1)$. `Nearest`
//! is the value at $h$ rounded half away from zero, and `Linear`
//!
//! $$ x_{\lfloor h \rfloor} + (x_{\lceil h \rceil} - x_{\lfloor h \rfloor})
//! (h - \lfloor h \rfloor) $$
//!
//! which is type 7 of Hyndman and Fan (1996). The median is the linear
//! quantile at 0.5. The value at a place is found by selection, in time
//! proportional to $n$, without a sort.
//!
//! The standard deviation is
//!
//! $$ \sqrt{ \frac{\sum_i (x_i - \bar{x})^2}{n - \text{ddof}} } $$
//!
//! with $\bar{x}$ the exact sum over the count and the sum of the squared
//! deviations exact again.
//!
//! # References
//!
//! - Hyndman, R. J. and Fan, Y. (1996). Sample quantiles in statistical
//!   packages. *The American Statistician*, 50(4), 361-365.

use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Date32Type, Float64Type, Int32Type, Int64Type, UInt32Type, UInt64Type};
use arrow_array::{Array, ArrayRef, ArrowPrimitiveType, PrimitiveArray};
use arrow_buffer::NullBuffer;
use arrow_schema::{DataType, SortOptions};
use epistat_core::{BoolCol, Col, Column};
use epistat_stats::sum::Exact;
use epistat_stats::sum::decimal::FixedPoint;
use hashbrown::HashTable;

use crate::arrays;
use crate::canon::{NAN, canon};
use crate::error::{Error, Result};
use crate::gather::{NO_ROW, Picks};
use crate::groups::Members;
use crate::keys::Keys;

/// How a quantile between two values is chosen; see [`Agg::Quantile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Interpolation {
    /// The nearer value, half away from zero.
    Nearest,
    /// The straight line between the two.
    Linear,
}

/// What is made of the values of a group.
///
/// Nulls are skipped except by `Len`, `NUnique`, `First` and `Last`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Agg {
    /// The number of rows.
    Len,
    /// The number of distinct values, a null counting as one.
    NUnique,
    /// The value at the group's first row, null or not.
    First,
    /// The value at the group's last row, null or not.
    Last,
    /// The least value.
    Min,
    /// The greatest value.
    Max,
    /// The exact sum.
    Sum,
    /// The sum of the values of a float column, each rounded to `places`
    /// decimals.
    FixedSum {
        /// The decimals a value is rounded to.
        places: u32,
    },
    /// The exact sum over the number of values.
    Mean,
    /// Whether any value is true.
    Any,
    /// The quantile `q` of the values.
    Quantile {
        /// The quantile, from 0 to 1.
        q: f64,
        /// How a place between two values is read.
        interpolation: Interpolation,
    },
    /// The median: the linear quantile at 0.5.
    Median,
    /// The standard deviation with `ddof` degrees of freedom taken away.
    Std {
        /// Subtracted from the number of values in the divisor.
        ddof: u8,
    },
}

/// `agg` of `column` in each group. Groups may be empty.
pub(crate) fn aggregate(
    agg: Agg,
    name: &str,
    column: Option<&Column<'_>>,
    members: &Members,
) -> Result<Column<'static>> {
    if agg == Agg::Len {
        let sizes = members.map(|| (), |(), group| members.size(group));
        let sizes = sizes
            .into_iter()
            .map(|size| u32::try_from(size).unwrap_or(u32::MAX));
        return Ok(Column::U32(sizes.collect()));
    }
    let column =
        column.ok_or_else(|| Error::Undefined(format!("{agg:?} needs a column to read")))?;
    let undefined = || {
        Error::Undefined(format!(
            "{agg:?} of the column {name} is not defined for its kind, {}",
            column.kind()
        ))
    };
    match agg {
        Agg::Len => unreachable!("answered above"),
        Agg::NUnique => n_unique(name, column, members),
        Agg::First => at_rows(name, column, members, |rows| rows.next()),
        Agg::Last => at_rows(name, column, members, |rows| rows.next_back()),
        Agg::Min | Agg::Max => extreme(name, column, members, agg == Agg::Min),
        Agg::Sum => sum(name, column, members)?.ok_or_else(undefined),
        Agg::FixedSum { places } => {
            let Column::F64(values) = column else {
                return Err(undefined());
            };
            fixed_sum(name, values, members, places)
        }
        Agg::Mean => mean(name, column, members)?.ok_or_else(undefined),
        Agg::Any => {
            let Column::Bool(flags) = column else {
                return Err(undefined());
            };
            let any = |(): &mut (), group| members.rows(group).any(|row| flags.is_true(row));
            Ok(Column::Bool(
                members.map(|| (), any).into_iter().collect::<BoolCol<'_>>(),
            ))
        }
        Agg::Quantile { q, interpolation } => {
            if !(0.0..=1.0).contains(&q) {
                return Err(Error::Input(epistat_core::InputError::Domain {
                    what: "the quantile",
                    value: q,
                    domain: "[0, 1]",
                    row: None,
                }));
            }
            quantiles(column, members, q, interpolation).ok_or_else(undefined)
        }
        Agg::Median => quantiles(column, members, 0.5, Interpolation::Linear).ok_or_else(undefined),
        Agg::Std { ddof } => {
            standard_deviation(column, members, usize::from(ddof)).ok_or_else(undefined)
        }
    }
}

/// The column's value at the row `pick` takes of each group.
fn at_rows(
    name: &str,
    column: &Column<'_>,
    members: &Members,
    pick: impl Fn(&mut dyn DoubleEndedIterator<Item = usize>) -> Option<usize> + Sync,
) -> Result<Column<'static>> {
    let rows = members.map(
        || (),
        |(), group| {
            pick(&mut members.rows(group))
                .and_then(|row| u32::try_from(row).ok())
                .unwrap_or(NO_ROW)
        },
    );
    arrays::picked(name, column, &Picks::or_null(rows))
}

fn n_unique(name: &str, column: &Column<'_>, members: &Members) -> Result<Column<'static>> {
    let keys = Keys::encode(&[arrays::key(name, column)?], column.len())?;
    let counts = members.map(HashTable::<(u64, u32)>::new, |seen, group| {
        seen.clear();
        for row in members.rows(group) {
            let hash = keys.hash(row);
            let entry = seen.entry(
                hash,
                |&(h, other)| h == hash && keys.eq(other as usize, &keys, row),
                |&(h, _)| h,
            );
            if let hashbrown::hash_table::Entry::Vacant(vacant) = entry {
                vacant.insert((hash, u32::try_from(row).unwrap_or(NO_ROW)));
            }
        }
        u32::try_from(seen.len()).unwrap_or(u32::MAX)
    });
    Ok(Column::U32(counts.into_iter().collect()))
}

/// The least or greatest value of each group, the earliest of equal ones.
fn extreme(
    name: &str,
    column: &Column<'_>,
    members: &Members,
    least: bool,
) -> Result<Column<'static>> {
    let array = arrays::array(name, column)?;
    let made: ArrayRef = match array.data_type() {
        DataType::Float64 => {
            let better = |a: f64, b: f64| {
                let order = a.total_cmp(&b);
                if least { order.is_lt() } else { order.is_gt() }
            };
            let values = array.as_primitive::<Float64Type>();
            let floats: PrimitiveArray<Float64Type> = members
                .map(
                    || (),
                    |(), group| {
                        let (mut best, mut nan) = (None, false);
                        members.rows(group).for_each(|row| {
                            if values.is_null(row) {
                                return;
                            }
                            let value = values.value(row);
                            if value.is_nan() {
                                nan = true;
                            } else if best.is_none_or(|best| better(value, best)) {
                                best = Some(value);
                            }
                        });
                        best.or(nan.then_some(NAN))
                    },
                )
                .into_iter()
                .collect();
            Arc::new(floats)
        }
        DataType::Int32 => extreme_of::<Int32Type>(&array, members, least),
        DataType::Date32 => extreme_of::<Date32Type>(&array, members, least),
        DataType::Int64 => extreme_of::<Int64Type>(&array, members, least),
        DataType::UInt32 => extreme_of::<UInt32Type>(&array, members, least),
        DataType::UInt64 => extreme_of::<UInt64Type>(&array, members, least),
        _ => {
            let options = SortOptions::default();
            let compare = arrow_ord::ord::make_comparator(&array, &array, options)?;
            let nulls = array.nulls();
            return at_rows(name, column, members, |rows| {
                rows.filter(|&row| nulls.is_none_or(|nulls| nulls.is_valid(row)))
                    .reduce(|best, row| {
                        let order = compare(row, best);
                        let better = if least { order.is_lt() } else { order.is_gt() };
                        if better { row } else { best }
                    })
            });
        }
    };
    arrays::restored(name, column, &made)
}

fn extreme_of<T: ArrowPrimitiveType>(array: &ArrayRef, members: &Members, least: bool) -> ArrayRef
where
    T::Native: Ord,
{
    let array = array.as_primitive::<T>();
    let (values, nulls) = (array.values(), array.nulls());
    let best: PrimitiveArray<T> = members
        .map(
            || (),
            |(), group| {
                let values = valid(members, group, nulls).map(|row| values[row]);
                if least { values.min() } else { values.max() }
            },
        )
        .into_iter()
        .collect();
    Arc::new(best)
}

/// The rows of `group` that are not null.
#[inline]
fn valid<'m>(
    members: &'m Members,
    group: usize,
    nulls: Option<&'m NullBuffer>,
) -> impl Iterator<Item = usize> + Clone + 'm {
    members
        .rows(group)
        .filter(move |&row| nulls.is_none_or(|nulls| nulls.is_valid(row)))
}

/// The number of values in `group` and their sum.
fn integer_sums<T: ArrowPrimitiveType>(array: &ArrayRef, members: &Members) -> Vec<(i128, u64)>
where
    T::Native: Into<i128>,
{
    let array = array.as_primitive::<T>();
    let (values, nulls) = (array.values(), array.nulls());
    members.map(
        || (),
        |(), group| {
            valid(members, group, nulls).fold((0i128, 0u64), |(sum, count), row| {
                (sum + values[row].into(), count + 1)
            })
        },
    )
}

/// Each group's sum in `i128`, which fewer than $2^{32}$ values of 64 bits
/// cannot pass, and the number of its values; `None` for a column that does
/// not hold integers or booleans.
fn integers(
    name: &str,
    column: &Column<'_>,
    members: &Members,
) -> Result<Option<Vec<(i128, u64)>>> {
    if !matches!(
        column,
        Column::I32(_) | Column::I64(_) | Column::U32(_) | Column::U64(_) | Column::Bool(_)
    ) {
        return Ok(None);
    }
    let array = arrays::key(name, column)?;
    Ok(Some(match array.data_type() {
        DataType::Int32 => integer_sums::<Int32Type>(&array, members),
        DataType::Int64 => integer_sums::<Int64Type>(&array, members),
        DataType::UInt32 => integer_sums::<UInt32Type>(&array, members),
        _ => integer_sums::<UInt64Type>(&array, members),
    }))
}

/// Each group's exact sum of floats and the number of its values.
fn float_sums(values: &Col<'_, f64>, members: &Members) -> Vec<(f64, u64)> {
    let (slice, nulls) = (values.values(), values.null_count() > 0);
    members.map(Exact::new, |sum, group| {
        sum.clear();
        let mut count = 0;
        members.rows(group).for_each(|row| {
            if !(nulls && values.is_null(row)) {
                sum.add(slice[row]);
                count += 1;
            }
        });
        let total = sum.value();
        (if total.is_nan() { NAN } else { total }, count)
    })
}

fn sum(name: &str, column: &Column<'_>, members: &Members) -> Result<Option<Column<'static>>> {
    fn fit<T: TryFrom<i128>>(sums: Vec<(i128, u64)>, name: &str) -> Result<Col<'static, T>> {
        let values: Result<Vec<T>> = sums
            .into_iter()
            .map(|(sum, _)| {
                T::try_from(sum).map_err(|_| {
                    Error::OutOfRange(format!(
                        "a sum of the column {name} is {sum}, which 64 bits do not hold"
                    ))
                })
            })
            .collect();
        Ok(Col::from_vec(values?))
    }
    if let Column::F64(values) = column {
        let sums = float_sums(values, members);
        return Ok(Some(Column::F64(
            sums.into_iter().map(|(sum, _)| sum).collect(),
        )));
    }
    let Some(sums) = integers(name, column, members)? else {
        return Ok(None);
    };
    Ok(Some(match column {
        Column::I32(_) | Column::I64(_) => Column::I64(fit(sums, name)?),
        Column::U32(_) | Column::U64(_) => Column::U64(fit(sums, name)?),
        // The rows of a table are counted in a `u32`.
        _ => Column::U32(fit(sums, name)?),
    }))
}

fn fixed_sum(
    name: &str,
    values: &Col<'_, f64>,
    members: &Members,
    places: u32,
) -> Result<Column<'static>> {
    let refused = |error: epistat_stats::Error| {
        Error::OutOfRange(format!("the sum of the column {name}: {error}"))
    };
    let fixed = FixedPoint::new(places).map_err(refused)?;
    let (slice, nulls) = (values.values(), values.null_count() > 0);
    let sums = members.map(
        || (),
        |(), group| {
            let mut total = 0;
            for row in members.rows(group) {
                if !(nulls && values.is_null(row)) {
                    fixed.add(&mut total, slice[row])?;
                }
            }
            fixed.value(total)
        },
    );
    let sums: std::result::Result<Vec<f64>, _> = sums.into_iter().collect();
    Ok(Column::F64(Col::from_vec(sums.map_err(refused)?)))
}

fn mean(name: &str, column: &Column<'_>, members: &Members) -> Result<Option<Column<'static>>> {
    let means: Vec<Option<f64>> = if let Column::F64(values) = column {
        float_sums(values, members)
            .into_iter()
            .map(|(sum, count)| (count > 0).then(|| sum / count as f64))
            .collect()
    } else {
        let Some(sums) = integers(name, column, members)? else {
            return Ok(None);
        };
        sums.into_iter()
            .map(|(sum, count)| (count > 0).then(|| ratio(sum, count)))
            .collect()
    };
    Ok(Some(Column::F64(means.into_iter().collect())))
}

/// `numerator / denominator`, rounded once to the nearest `f64`, ties to even.
///
/// Both are exact in an `f64` up to $2^{53}$, and then so is the one rounding
/// of their quotient. A larger numerator is divided as an integer with at
/// least 64 bits of quotient and a last bit for a remainder, which rounds
/// once in the conversion.
fn ratio(numerator: i128, denominator: u64) -> f64 {
    const EXACT: u128 = 1 << 53;
    let magnitude = numerator.unsigned_abs();
    let value = if magnitude <= EXACT && u128::from(denominator) <= EXACT {
        magnitude as f64 / denominator as f64
    } else {
        // The magnitude is under 2^96, so the shift loses nothing.
        let shifted = magnitude << 32;
        let denominator = u128::from(denominator);
        let sticky = u128::from(!shifted.is_multiple_of(denominator));
        // 2^-32, exactly.
        ((shifted / denominator) | sticky) as f64 * 2.328_306_436_538_696_3e-10
    };
    if numerator < 0 { -value } else { value }
}

/// A column's values as floats, for an order statistic or a deviation; `None`
/// for a column that has none.
fn floats<'a>(column: &Column<'a>) -> Option<Col<'a, f64>> {
    fn converted<T: Copy>(col: &Col<'_, T>, to: impl Fn(T) -> f64) -> Col<'static, f64> {
        if col.null_count() == 0 {
            return col.values().iter().map(|&value| to(value)).collect();
        }
        col.iter().map(|value| value.map(&to)).collect()
    }
    Some(match column {
        Column::F64(values) => values.clone(),
        Column::I32(values) => converted(values, f64::from),
        Column::U32(values) => converted(values, f64::from),
        Column::I64(values) => converted(values, |value| value as f64),
        Column::U64(values) => converted(values, |value| value as f64),
        _ => return None,
    })
}

/// The quantile `q` of each group's values, a zero given without a sign.
fn quantiles(
    column: &Column<'_>,
    members: &Members,
    q: f64,
    interpolation: Interpolation,
) -> Option<Column<'static>> {
    let floats = floats(column)?;
    let answers = members.map(Vec::new, |values: &mut Vec<f64>, group| {
        values.clear();
        let held = members.rows(group).filter_map(|row| floats.get(row));
        values.extend(held.map(canon));
        quantile(values, q, interpolation)
    });
    Some(Column::F64(answers.into_iter().collect()))
}

/// The quantile `q` of canonical `values`, `None` of none. The values are put
/// in another order, by a selection and not by a sort.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the place lies between 0 and the last, since q lies in [0, 1]"
)]
fn quantile(values: &mut [f64], q: f64, interpolation: Interpolation) -> Option<f64> {
    let last = values.len().checked_sub(1)?;
    let place = match interpolation {
        Interpolation::Nearest => (q * last as f64).round(),
        Interpolation::Linear => q * last as f64,
    };
    let at = (place as usize).min(last);
    let (_, &mut low, above) = values.select_nth_unstable_by(at, f64::total_cmp);
    // A whole place is read as it is: an infinity would give NaN.
    if place.fract() == 0.0 {
        return Some(low);
    }
    let high = above.iter().copied().min_by(f64::total_cmp)?;
    Some(low + (high - low) * place.fract())
}

fn standard_deviation(
    column: &Column<'_>,
    members: &Members,
    ddof: usize,
) -> Option<Column<'static>> {
    let floats = floats(column)?;
    let answers = members.map(Exact::new, |sum, group| {
        let values = || members.rows(group).filter_map(|row| floats.get(row));
        let count = values().count();
        let divisor = count.checked_sub(ddof).filter(|&divisor| divisor > 0)?;
        sum.clear();
        values().for_each(|value| sum.add(value));
        let mean = sum.value() / count as f64;
        sum.clear();
        values().for_each(|value| {
            let deviation = value - mean;
            sum.add(deviation * deviation);
        });
        Some((sum.value() / divisor as f64).sqrt())
    });
    Some(Column::F64(answers.into_iter().collect()))
}
