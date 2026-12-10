//! The position of the first value that is not finite, or that fails a test.
//!
//! A search that stops at the first failing value tests one value per step
//! and branches on each, which the compiler does not vectorise. These
//! functions test [`CHUNK`] values at a time with no branch inside the chunk,
//! and search a chunk value by value only when one of its values fails, so
//! they return the same position as `values.iter().position(..)`.

use crate::Level;

/// Values tested together before a branch.
pub const CHUNK: usize = 16;

/// The length from which a search chooses its level.
const DISPATCH_FROM: usize = 128;

#[inline(always)]
fn first_failing_body(values: &[f64], ok: &impl Fn(f64) -> bool) -> Option<usize> {
    let (chunks, rest) = values.as_chunks::<CHUNK>();
    for (c, chunk) in chunks.iter().enumerate() {
        let mut all = true;
        for &v in chunk {
            all &= ok(v);
        }
        if !all {
            return chunk.iter().position(|&v| !ok(v)).map(|i| c * CHUNK + i);
        }
    }
    rest.iter()
        .position(|&v| !ok(v))
        .map(|i| chunks.len() * CHUNK + i)
}

/// The position of the first NaN or infinity in `values`, or `None` when
/// every value is finite.
#[must_use]
#[inline]
pub fn first_non_finite(values: &[f64]) -> Option<usize> {
    first_failing(values, f64::is_finite)
}

#[doc(hidden)]
#[must_use]
#[inline]
pub fn first_non_finite_at(level: Level, values: &[f64]) -> Option<usize> {
    first_failing_at(level, values, f64::is_finite)
}

/// The position of the first value of `values` for which `ok` is false, or
/// `None` when it holds for all. `ok` is evaluated for every value of a chunk
/// before the branch, so it should be cheap and free of branches: combine
/// tests with `&` rather than `&&`, as in `|w| w.is_finite() & (w >= 0.0)`.
#[inline]
pub fn first_failing(values: &[f64], ok: impl Fn(f64) -> bool) -> Option<usize> {
    first_failing_at(crate::level(), values, ok)
}

#[doc(hidden)]
#[inline]
pub fn first_failing_at(level: Level, values: &[f64], ok: impl Fn(f64) -> bool) -> Option<usize> {
    if values.len() < DISPATCH_FROM {
        return first_failing_body(values, &ok);
    }
    fearless_simd::dispatch!(level, _simd => first_failing_body(values, &ok))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::same_at_every_level;

    #[test]
    fn the_first_failing_position_is_that_of_a_sequential_search() {
        for n in [0_usize, 1, 15, 16, 17, 127, 128, 129, 1_000, 4_099] {
            let clean: Vec<f64> = (0..n).map(|i| i as f64 - 7.5).collect();
            assert_eq!(
                same_at_every_level(|level| first_non_finite_at(level, &clean)),
                None
            );
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -f64::NAN] {
                for at in [0, n / 3, n / 2, n.saturating_sub(1)] {
                    if at >= n {
                        continue;
                    }
                    let mut x = clean.clone();
                    x[at] = bad;
                    if at + 3 < n {
                        x[at + 3] = f64::NAN;
                    }
                    let want = x.iter().position(|v| !v.is_finite());
                    assert_eq!(
                        same_at_every_level(|level| first_non_finite_at(level, &x)),
                        want
                    );
                    assert_eq!(first_non_finite(&x), want);
                }
            }
        }
    }

    #[test]
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "both tests run for every value of a chunk, without a branch"
    )]
    fn a_test_of_sign_and_finiteness_finds_the_first_negative_or_undefined_weight() {
        let ok = |w: f64| w.is_finite() & (w >= 0.0);
        for n in [5, 16, 300, 1_029] {
            let mut w: Vec<f64> = (0..n).map(|i| (i % 5) as f64 * 0.25).collect();
            w[n / 2] = -0.0;
            assert_eq!(
                same_at_every_level(|level| first_failing_at(level, &w, ok)),
                None
            );
            w[n - 1] = -1e-300;
            w[(n - 1) / 2 + 1] = f64::NAN;
            let want = w.iter().position(|&v| !ok(v));
            assert_eq!(
                same_at_every_level(|level| first_failing_at(level, &w, ok)),
                want
            );
        }
    }
}
