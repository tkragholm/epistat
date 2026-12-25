//! Canonical floats: one zero and one NaN.
//!
//! Arrow compares floats by `total_cmp` and tests equality on bits. Making a
//! float canonical, -0.0 to 0.0 and every NaN to the quiet NaN with no
//! payload, turns those into equality of values, with NaN equal to itself and
//! greater than every other value. Every float the operators compare, hash or
//! encode as a key is made canonical first. Values that are passed through, a
//! group's key or a row's `first`, keep their bits.

use std::sync::Arc;

use arrow_array::ArrayRef;
use arrow_array::cast::AsArray;
use arrow_array::types::Float64Type;
use arrow_schema::DataType;

/// The NaN every NaN becomes.
pub(crate) const NAN: f64 = f64::from_bits(0x7ff8_0000_0000_0000);

/// `x` made canonical: -0.0 becomes 0.0 and every NaN [`NAN`].
#[inline]
pub(crate) fn canon(x: f64) -> f64 {
    if x.is_nan() { NAN } else { x + 0.0 }
}

/// The array with its floats made canonical. Arrays of other types, and float
/// arrays already canonical, are returned as they are.
pub(crate) fn canonical(array: &ArrayRef) -> ArrayRef {
    if array.data_type() != &DataType::Float64 {
        return array.clone();
    }
    let values = array.as_primitive::<Float64Type>();
    let same = |x: &f64| x.to_bits() == canon(*x).to_bits();
    if values.values().iter().all(same) {
        return array.clone();
    }
    Arc::new(values.unary::<_, Float64Type>(canon))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_zero_and_nan_payloads_collapse() {
        assert_eq!(canon(-0.0).to_bits(), 0);
        for payload in [0xfff8_0000_0000_0001, 0x7ff0_0000_0000_0001] {
            assert_eq!(canon(f64::from_bits(payload)).to_bits(), NAN.to_bits());
        }
        assert_eq!(canon(1.5).to_bits(), 1.5_f64.to_bits());
        assert_eq!(canon(f64::NEG_INFINITY), f64::NEG_INFINITY);
    }
}
