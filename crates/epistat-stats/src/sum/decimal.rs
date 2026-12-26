//! Sums in fixed point: each term rounded to a number of decimals and the
//! terms added exactly as integers.
//!
//! A [`FixedPoint`] holds the scale $10^{\text{places}}$. A term $x$ becomes the integer
//! $\operatorname{round}(x \cdot 10^{\text{places}})$, the `f64` product rounded to the nearest integer
//! with ties to even. The integers are added as `i128`, so the total does not
//! depend on the order of the terms, and a total $t$ is read as the `f64`
//! nearest $t$, divided by $10^{\text{places}}$.
//!
//! This is the arithmetic of polars' `cast(Decimal(38, places)).sum()
//! .cast(Float64)`, and the results are bit for bit those of that expression.
//! The product $x \cdot 10^{\text{places}}$ is rounded, not the exact binary value of $x$:
//! 0.35 at one place gives 0.4 although the double nearest 0.35 lies just
//! below it, because $0.35 \times 10$ is exactly 3.5 in `f64`.
//!
//! A term or a total whose scaled magnitude reaches $10^{38}$ is refused, as
//! `Decimal(38, places)` cannot hold it. Polars refuses such a term too, but
//! not such a total: it wraps around once the sum passes the `i128` range and
//! returns it unchecked between $10^{38}$ and $2^{127}$.
//!
//! Each term loses at most half a unit in the last decimal to the rounding, so
//! a sum of $k$ terms is within $0.5 \thinspace k \times 10^{-\text{places}}$ of the exact sum of the
//! terms as given.
//!
//! A [`FixedSum`] is one such running total whose number of decimals is known
//! when the program is compiled.
//!
//! ```
//! use epistat_stats::sum::decimal::FixedPoint;
//!
//! let cents = FixedPoint::new(2)?;
//! let mut total = 0;
//! for amount in [0.1, 0.2, 1.005] {
//!     cents.add(&mut total, amount)?;
//! }
//! // 1.005 * 100 is 100.49999999999999 in f64, so it counts as 1.00.
//! assert_eq!(cents.value(total)?, 1.3);
//! # Ok::<(), epistat_stats::Error>(())
//! ```

use epistat_core::InputError;

use crate::Error;

/// The largest number of decimals for which $10^{\text{places}}$ is exact in an `f64`.
pub const MAX_PLACES: u32 = 22;

const POWERS_OF_TEN: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

/// $10^{38}$, the first magnitude `Decimal(38, _)` cannot hold.
const LIMIT: u128 = 10u128.pow(38);

/// Scaled terms below this magnitude are converted through an `i64`, whose
/// conversion is one instruction where the `i128` one is a library call;
/// $2^{63}$ is $9.22 \times 10^{18}$.
const I64_BOUND: f64 = 9.0e18;

/// The scale of a fixed-point sum to `places` decimals.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedPoint {
    places: u32,
    scale: f64,
}

impl FixedPoint {
    /// The scale $10^{\text{places}}$.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `places` is above [`MAX_PLACES`].
    pub fn new(places: u32) -> Result<Self, Error> {
        let scale = POWERS_OF_TEN
            .get(places as usize)
            .copied()
            .ok_or(InputError::NotBelow {
                what: "places",
                value: f64::from(places),
                limit: f64::from(MAX_PLACES + 1),
            })?;
        Ok(Self { places, scale })
    }

    /// The number of decimals each term is rounded to.
    #[must_use]
    pub const fn places(self) -> u32 {
        self.places
    }

    /// $10^{\text{places}}$.
    #[must_use]
    pub const fn scale(self) -> f64 {
        self.scale
    }

    /// `value` scaled by $10^{\text{places}}$ and rounded to the nearest integer, ties
    /// to even.
    ///
    /// # Errors
    ///
    /// [`Error::FixedPointNotFinite`] when `value` is NaN or infinite, and
    /// [`Error::FixedPointOverflow`] when its scaled magnitude is $10^{38}$ or
    /// more.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the rounded value is below 2^63, or finite and checked against 10^38 after a \
                  cast that saturates"
    )]
    pub fn term(self, value: f64) -> Result<i128, Error> {
        let scaled = (value * self.scale).round_ties_even();
        // NaN fails this test.
        if scaled.abs() < I64_BOUND {
            return Ok(i128::from(scaled as i64));
        }
        if !scaled.is_finite() {
            return Err(if value.is_finite() {
                self.overflow()
            } else {
                Error::FixedPointNotFinite {
                    places: self.places,
                }
            });
        }
        let integer = scaled as i128;
        if integer.unsigned_abs() >= LIMIT {
            return Err(self.overflow());
        }
        Ok(integer)
    }

    /// Add the fixed-point value of `value` to `total`.
    ///
    /// # Errors
    ///
    /// As [`term`](Self::term), and [`Error::FixedPointOverflow`] when the sum
    /// passes the `i128` range. A total between $10^{38}$ and that range is
    /// refused by [`value`](Self::value).
    pub fn add(self, total: &mut i128, value: f64) -> Result<(), Error> {
        let term = self.term(value)?;
        *total = total.checked_add(term).ok_or_else(|| self.overflow())?;
        Ok(())
    }

    /// The total as the `f64` it stands for: the integer rounded to the
    /// nearest `f64`, divided by $10^{\text{places}}$.
    ///
    /// # Errors
    ///
    /// [`Error::FixedPointOverflow`] when the magnitude of `total` is $10^{38}$
    /// or more.
    #[expect(
        clippy::cast_precision_loss,
        reason = "the conversion rounds to the nearest f64, as polars' does"
    )]
    pub fn value(self, total: i128) -> Result<f64, Error> {
        if total.unsigned_abs() >= LIMIT {
            return Err(self.overflow());
        }
        Ok(total as f64 / self.scale)
    }

    /// The fixed-point sum of `values`. An empty sum is 0.
    ///
    /// # Errors
    ///
    /// As [`add`](Self::add) and [`value`](Self::value).
    pub fn sum(self, values: impl IntoIterator<Item = f64>) -> Result<f64, Error> {
        let mut total = 0;
        for value in values {
            self.add(&mut total, value)?;
        }
        self.value(total)
    }

    const fn overflow(self) -> Error {
        Error::FixedPointOverflow {
            places: self.places,
        }
    }
}

/// A running fixed-point sum to `PLACES` decimals, 16 bytes a sum: for a
/// total per group, where the scale is the same for all of them.
///
/// The total stays within what [`FixedPoint::value`] reads, so
/// [`value`](Self::value) does not fail. `PLACES` above [`MAX_PLACES`] does
/// not compile.
///
/// ```
/// use epistat_stats::sum::decimal::FixedSum;
///
/// let mut sums: [FixedSum<2>; 2] = Default::default();
/// for (group, amount) in [(0, 0.1), (1, 5.0), (0, 0.2)] {
///     sums[group].add(amount)?;
/// }
/// assert_eq!(sums[0].value(), 0.3);
/// let [mut all, second] = sums;
/// all.merge(second)?;
/// assert_eq!(all.value(), 5.3);
/// # Ok::<(), epistat_stats::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FixedSum<const PLACES: u32>(i128);

impl<const PLACES: u32> FixedSum<PLACES> {
    const POINT: FixedPoint = {
        assert!(PLACES <= MAX_PLACES, "a scale that an f64 does not hold");
        FixedPoint {
            places: PLACES,
            scale: POWERS_OF_TEN[PLACES as usize],
        }
    };

    /// The sum of `value` alone.
    ///
    /// # Errors
    ///
    /// As [`FixedPoint::term`].
    pub fn of(value: f64) -> Result<Self, Error> {
        Self::POINT.term(value).map(Self)
    }

    /// Add `value`.
    ///
    /// # Errors
    ///
    /// As [`FixedPoint::term`], and [`Error::FixedPointOverflow`] when the
    /// total reaches $10^{38}$ units of the last decimal.
    pub fn add(&mut self, value: f64) -> Result<(), Error> {
        self.merge(Self::of(value)?)
    }

    /// Add the total of `other`.
    ///
    /// # Errors
    ///
    /// [`Error::FixedPointOverflow`] as in [`add`](Self::add).
    pub const fn merge(&mut self, other: Self) -> Result<(), Error> {
        // Two totals below 10^38 add up to less than 2^127.
        let total = self.0 + other.0;
        if total.unsigned_abs() >= LIMIT {
            return Err(Self::POINT.overflow());
        }
        self.0 = total;
        Ok(())
    }

    /// The total, as [`FixedPoint::value`] reads it.
    #[must_use]
    #[expect(
        clippy::cast_precision_loss,
        reason = "the conversion rounds to the nearest f64, as FixedPoint's does"
    )]
    pub const fn value(self) -> f64 {
        self.0 as f64 / Self::POINT.scale
    }
}

#[cfg(test)]
mod tests {
    use super::{FixedPoint, FixedSum, MAX_PLACES};
    use crate::Error;

    fn at(value: f64, places: u32) -> Result<i128, Error> {
        FixedPoint::new(places).unwrap().term(value)
    }

    #[test]
    fn ties_round_to_even_on_the_scaled_product() {
        let terms: Vec<i128> = [0.5, 1.5, 2.5, -0.5, -1.5, -2.5]
            .iter()
            .map(|&x| at(x, 0).unwrap())
            .collect();
        assert_eq!(terms, [0, 2, 2, 0, -2, -2]);
        // 0.35 lies below its decimal value, but 0.35 * 10 is exactly 3.5.
        assert_eq!(at(0.35, 1).unwrap(), 4);
        assert_eq!(at(0.25, 1).unwrap(), 2);
        // 1.005 * 100 is 100.49999999999999.
        assert_eq!(at(1.005, 2).unwrap(), 100);
        assert_eq!(at(0.1, 9).unwrap(), 100_000_000);
    }

    #[test]
    fn terms_beyond_two_to_the_63_take_the_wide_conversion() {
        assert_eq!(at(1.0e20, 0).unwrap(), 100_000_000_000_000_000_000);
        assert_eq!(at(-1.0e22, 0).unwrap(), -10_i128.pow(22));
    }

    #[test]
    fn the_total_is_converted_after_the_integers_are_added() {
        let nine = FixedPoint::new(9).unwrap();
        // Three terms of 0.1 add to exactly 0.3 in fixed point.
        assert_eq!(nine.sum([0.1; 3]).unwrap().to_bits(), 0.3_f64.to_bits());
        assert_eq!(nine.sum([]).unwrap().to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn places_beyond_the_exact_powers_are_refused() {
        assert!(FixedPoint::new(MAX_PLACES).is_ok());
        assert!(matches!(
            FixedPoint::new(MAX_PLACES + 1),
            Err(Error::Input(_))
        ));
    }

    #[test]
    fn non_finite_and_oversized_terms_and_totals_are_refused() {
        let nine = FixedPoint::new(9).unwrap();
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                nine.term(bad),
                Err(Error::FixedPointNotFinite { places: 9 })
            );
        }
        let overflow = Error::FixedPointOverflow { places: 9 };
        for big in [1.0e30, -1.0e30, 1.0e300] {
            assert_eq!(nine.term(big), Err(overflow.clone()));
        }
        // The largest scaled value Decimal(38) takes, and the next one up.
        assert!(nine.term(1.0e29).is_ok());
        assert_eq!(nine.term(1.000_000_000_000_000_1e29), Err(overflow.clone()));
        // Terms that each fit and whose total does not.
        assert_eq!(nine.sum([6.0e28; 4]), Err(overflow.clone()));
        let mut total = i128::MAX - 1;
        assert_eq!(nine.add(&mut total, 1.0), Err(overflow));
    }

    #[test]
    fn a_running_sum_is_the_sum_of_its_terms() {
        let terms = [0.1, 1.005, -2.5e9, 0.35, 7.0e-7, 1.0e15];
        let (first, second) = terms.split_at(3);
        let mut whole = FixedSum::<6>::default();
        for &term in first {
            whole.add(term).unwrap();
        }
        let mut rest = FixedSum::default();
        for &term in second {
            rest.add(term).unwrap();
        }
        whole.merge(rest).unwrap();
        let six = FixedPoint::new(6).unwrap();
        assert_eq!(whole.value().to_bits(), six.sum(terms).unwrap().to_bits());
        assert_eq!(
            FixedSum::<6>::default().value().to_bits(),
            0.0_f64.to_bits()
        );
    }

    #[test]
    fn a_running_sum_that_overflows_keeps_its_total() {
        let overflow = Error::FixedPointOverflow { places: 9 };
        let mut sum = FixedSum::<9>::of(6.0e28).unwrap();
        assert_eq!(sum.add(6.0e28), Err(overflow.clone()));
        assert_eq!(sum.value(), 6.0e28);
        assert_eq!(FixedSum::<9>::of(1.0e30), Err(overflow));
        assert!(sum.add(f64::NAN).is_err());
    }
}
