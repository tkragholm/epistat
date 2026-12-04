//! Floating-point sums that do not depend on how the terms happen to round.
//!
//! [`compensated`] is a compensated sum that matches Python's `sum()` over floats,
//! [`exact`] is the correctly rounded sum that matches Python's `math.fsum()`,
//! and [`exact_by_group`] gives that sum within each group of rows, such as
//! the per-cluster totals of a cluster bootstrap,
//! [`blocked`] is the pairwise sum that polars uses for a float column, and
//! [`kahan`] is the compensated sum polars uses within each group of a
//! `group_by` aggregation.
//! [`decimal`] rounds each term to a number of decimals and adds the terms
//! exactly as integers, as polars' `Decimal(38, places)` sum does.
//! [`lanes`] holds sums and dot products over eight fixed lanes, for hot loops
//! whose result is defined by that order rather than by a reference
//! implementation.
//!
//! # Compensated sum
//!
//! [`compensated`] is Neumaier's improvement of Kahan's summation \[1\], in the
//! order of operations of CPython 3.12 and later. With running total `s` and
//! compensation `c`, for each term `v`:
//!
//! ```text
//! t = s + v
//! c = c + ((s - t) + v)    if |s| >= |v|
//! c = c + ((v - t) + s)    otherwise
//! s = t
//! ```
//!
//! The expression in `c` is the rounding error of `s + v`, recovered exactly
//! when the larger operand is subtracted first. The result is `s + c`. The
//! compensation is added only when it is finite and non-zero, so a sum with an
//! infinite term stays infinite instead of becoming NaN, as in CPython. The
//! error is not exact in general. It is about `2^-53` times the sum of the
//! absolute values, plus terms of second order in the rounding error.
//!
//! # Kahan sum
//!
//! [`kahan`] is Kahan's compensated summation \[3\], in the order of
//! operations of polars 1.41's Float64 `sum` inside `group_by(...).agg`, which
//! adds the rows of a group in row order. With running total `s` and
//! compensation `c`, both starting at 0, for each term `v`:
//!
//! ```text
//! y = v - c
//! t = s + y
//! c = (t - s) - y
//! s = t
//! ```
//!
//! The result is `s`. Unlike [`compensated`], the compensation is carried into
//! the next term rather than added at the end, so the two differ in the last
//! bit on some inputs.
//!
//! # Exact sum
//!
//! [`exact`] is Shewchuk's method of exact partials \[2\], the algorithm of
//! `math.fsum()`. It keeps a list of non-overlapping partial sums whose exact
//! total equals the exact sum of the terms so far. Adding a term `x` runs through
//! the partials `y`. For each, with `big` the larger and `small` the smaller in
//! absolute value:
//!
//! ```text
//! hi = big + small,    lo = small - (hi - big)
//! ```
//!
//! Here `hi + lo = big + small` exactly. A non-zero `lo` is kept as a partial, and
//! `hi` carries on as `x`. A non-zero last `x` becomes a new partial. The partials
//! are then summed from the largest down until a remainder `lo` is non-zero.
//!
//! The result is rounded half to even. If the remainder `lo` and the next
//! partial have the same sign, the exact sum lies on the far side of a tie or
//! beyond it, so the code doubles `lo`, adds it to `hi`, and uses that sum if the
//! addition was exact. This is the correction that makes the sum correctly
//! rounded in the tie case, where the partial sum alone would round the wrong way.
//! The result does not depend on the order of the terms. Terms must be finite. A
//! sum beyond the range of `f64` is infinite, and an empty sum is 0.
//!
//! The running [`Exact`] keeps its partials between terms, so [`exact`] is
//! the sum of an iterator by it. A term of 0 is skipped: it leaves the exact
//! sum unchanged, so the correctly rounded result is the same either way, and
//! skipping it saves a pass over the partials.
//!
//! # Exact sums by group
//!
//! [`exact_by_group`] gives, for rows with group `g(i)` and terms `x_ic` in
//! columns `c = 0, ..., C-1`, every total
//!
//! ```text
//! S_gc = round( sum over rows i with g(i) = g of x_ic ),
//! ```
//!
//! each the correctly rounded sum of [`exact`]. A counting sort lists the
//! rows of each group, in `O(n + G)` time and one `u32` per row, and each
//! group is then summed by one [`Exact`] per column, which is cleared and
//! reused for the next group, so the sums allocate nothing per group. Blocks
//! of groups run in parallel. Since each total is the correctly rounded
//! value of an exact sum, it depends neither on the order of the rows nor on
//! the number of threads, and two programs that form it the same way, such
//! as Python's `math.fsum()` over a group's terms, agree to the bit. Adding a
//! term costs a pass over the group's partials, of which a group of a few
//! rows holds one to three, so on one thread the sums take a few times as
//! long as a Kahan sum in row order, and the counting sort reads the rows
//! once more, out of order.
//!
//! # Blocked sum
//!
//! [`blocked`] adds in the order of the float sum of polars 1.41, a
//! pairwise sum over blocks. With `r = len mod 128`, the first `r` terms are
//! added left to right into one total, and the rest, a multiple of 128 terms,
//! is summed recursively. A run of at least two blocks is split after
//! `floor(blocks / 2)` blocks and the two halves are added. A single block of 128
//! terms keeps 16 running sums, one per position modulo 16, each adding
//! its terms in order. The 16 sums are folded onto each other: sum `j` gains sum
//! `j + 8`, then `j + 4`, so four remain, and the block's sum is `(s0 + s2) +
//! (s1 + s3)`. The result is main sum plus remainder sum. It is a fixed
//! sequence of roundings, so it does not depend on a thread count, but it is not
//! the correctly rounded sum.
//!
//! # References
//!
//! 1. Neumaier A. Rundungsfehleranalyse einiger Verfahren zur Summation endlicher
//!    Summen. Zeitschrift für Angewandte Mathematik und Mechanik 1974;54:39-51.
//! 2. Shewchuk JR. Adaptive precision floating-point arithmetic and fast robust
//!    geometric predicates. Discrete and Computational Geometry 1997;18:305-363.
//! 3. Kahan W. Further remarks on reducing truncation errors. Communications of
//!    the ACM 1965;8(1):40.

pub mod decimal;
pub mod lanes;

use rayon::prelude::*;

/// A running Neumaier compensated sum, for terms that arrive one at a time.
///
/// [`compensated`] is the sum of an iterator by this accumulator, so a sum
/// built with [`add`](Self::add) and read with [`value`](Self::value) has the
/// bits of [`compensated`] over the same terms.
#[derive(Clone, Copy, Debug, Default)]
pub struct Compensated {
    total: f64,
    compensation: f64,
}

impl Compensated {
    /// An empty sum, 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds `value`.
    pub fn add(&mut self, value: f64) {
        let candidate = self.total + value;
        if self.total.abs() >= value.abs() {
            self.compensation += (self.total - candidate) + value;
        } else {
            self.compensation += (value - candidate) + self.total;
        }
        self.total = candidate;
    }

    /// The sum so far, with the compensation added only when it is finite and
    /// non-zero.
    #[must_use]
    pub fn value(&self) -> f64 {
        if self.compensation != 0.0 && self.compensation.is_finite() {
            self.total + self.compensation
        } else {
            self.total
        }
    }
}

/// Neumaier's compensated sum, in the order of operations of Python's
/// built-in `sum()` over floats (Python 3.12 and later).
///
/// The compensation is added only when it is finite and non-zero, so a sum
/// with an infinite term stays infinite rather than becoming NaN.
pub fn compensated(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = Compensated::new();
    for value in values {
        sum.add(value);
    }
    sum.value()
}

/// A running Kahan sum, for terms that arrive one at a time, as polars adds
/// the rows of one group of a `group_by` sum.
///
/// [`kahan`] is the sum of an iterator by this accumulator, so the two give
/// the same bits over the same terms.
#[derive(Clone, Copy, Debug, Default)]
pub struct Kahan {
    total: f64,
    compensation: f64,
}

impl Kahan {
    /// An empty sum, 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            total: 0.0,
            compensation: 0.0,
        }
    }

    /// Adds `value`.
    pub fn add(&mut self, value: f64) {
        let corrected = value - self.compensation;
        let candidate = self.total + corrected;
        self.compensation = (candidate - self.total) - corrected;
        self.total = candidate;
    }

    /// The sum so far.
    #[must_use]
    pub const fn value(&self) -> f64 {
        self.total
    }
}

/// Kahan's compensated sum of `values` in the order given, the sum polars
/// 1.41 forms for each group of a Float64 `group_by(...).agg(sum)`. An empty
/// sum is 0.
pub fn kahan(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = Kahan::new();
    for value in values {
        sum.add(value);
    }
    sum.value()
}

/// A running exact sum, for terms that arrive one at a time: Shewchuk's
/// partials, read off correctly rounded by [`value`](Self::value).
///
/// [`exact`] is the sum of an iterator by this accumulator, so the two give
/// the same bits over the same terms. [`clear`](Self::clear) empties it and
/// keeps its allocation.
#[derive(Clone, Debug, Default)]
pub struct Exact {
    partials: Vec<f64>,
}

impl Exact {
    /// An empty sum, 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            partials: Vec::new(),
        }
    }

    /// Adds `value`, which must be finite. A value of 0 is skipped.
    pub fn add(&mut self, value: f64) {
        if value == 0.0 {
            return;
        }
        let partials = &mut self.partials;
        let mut x = value;
        let mut kept = 0;
        for j in 0..partials.len() {
            let y = partials[j];
            let (big, small) = if x.abs() < y.abs() { (y, x) } else { (x, y) };
            let hi = big + small;
            let lo = small - (hi - big);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        if x != 0.0 {
            partials.push(x);
        }
    }

    /// The correctly rounded sum so far, rounded half to even; never `-0.0`.
    #[must_use]
    #[expect(
        clippy::float_cmp,
        reason = "the algorithm tests whether a rounding was exact"
    )]
    pub fn value(&self) -> f64 {
        let partials = &self.partials;
        let Some(mut n) = partials.len().checked_sub(1) else {
            return 0.0;
        };
        let mut hi = partials[n];
        let mut lo = 0.0;
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = partials[n];
            hi = x + y;
            lo = y - (hi - x);
            if lo != 0.0 {
                break;
            }
        }
        // Round half to even when the remaining partials decide a tie.
        if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
            }
        }
        hi
    }

    /// Empties the sum, keeping the allocation of its partials.
    pub fn clear(&mut self) {
        self.partials.clear();
    }
}

/// The correctly rounded sum of finite `values`, whatever their order, by
/// Shewchuk's exact partials, as Python's `math.fsum()` computes it.
///
/// A sum beyond the range of `f64` is infinite.
pub fn exact(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut sum = Exact::new();
    for value in values {
        sum.add(value);
    }
    sum.value()
}

/// Groups summed one after another by one task in [`exact_by_group`].
const GROUP_BLOCK: usize = 1024;

/// The correctly rounded sum of each of `width` terms within each of `groups`
/// groups of rows, as [`exact`] would give it over the group's terms.
///
/// `group[i]` is the group of row `i`, below `groups`. `terms(i, out)` writes
/// the `width` terms of row `i` into `out`, which holds what the last call
/// wrote, so it must write every slot. It is called once per row, from
/// several threads. The result holds `width` columns of `groups` totals each;
/// a group without rows sums to 0. The totals do not depend on the order of
/// the rows or the number of threads. See the [module](self).
///
/// # Errors
///
/// [`InputError::NotBelow`] for a group not below `groups`, and
/// [`InputError::NotFinite`] for a term that is not finite, at its row and
/// column: the first such row in the order of the groups.
///
/// [`InputError::NotBelow`]: epistat_core::InputError::NotBelow
/// [`InputError::NotFinite`]: epistat_core::InputError::NotFinite
pub fn exact_by_group<F>(
    group: &[u32],
    groups: usize,
    width: usize,
    terms: F,
) -> Result<Vec<Vec<f64>>, crate::Error>
where
    F: Fn(usize, &mut [f64]) + Sync,
{
    // The rows of each group, in row order: a counting sort.
    let mut offsets = vec![0_usize; groups + 1];
    for &g in group {
        let g = g as usize;
        if g >= groups {
            return Err(epistat_core::InputError::NotBelow {
                what: "a group",
                value: g as f64,
                limit: groups as f64,
            }
            .into());
        }
        offsets[g + 1] += 1;
    }
    for g in 0..groups {
        offsets[g + 1] += offsets[g];
    }
    if width == 0 {
        return Ok(Vec::new());
    }
    let mut next = offsets[..groups].to_vec();
    let mut order = vec![0_usize; group.len()];
    for (row, &g) in group.iter().enumerate() {
        let at = &mut next[g as usize];
        order[*at] = row;
        *at += 1;
    }
    // Totals group by group, `width` per group, in blocks of groups.
    let mut flat = vec![0.0_f64; groups * width];
    let outcomes: Vec<Result<(), epistat_core::InputError>> = flat
        .par_chunks_mut(GROUP_BLOCK * width)
        .enumerate()
        .map(|(block, out)| {
            let mut sums = vec![Exact::new(); width];
            let mut row_terms = vec![0.0_f64; width];
            for (j, totals) in out.chunks_mut(width).enumerate() {
                let g = block * GROUP_BLOCK + j;
                for &row in &order[offsets[g]..offsets[g + 1]] {
                    terms(row, &mut row_terms);
                    for (column, (&term, sum)) in row_terms.iter().zip(&mut sums).enumerate() {
                        if !term.is_finite() {
                            return Err(epistat_core::InputError::NotFinite {
                                what: "a term of a group sum",
                                row,
                                column: Some(column),
                            });
                        }
                        sum.add(term);
                    }
                }
                for (total, sum) in totals.iter_mut().zip(&mut sums) {
                    *total = sum.value();
                    sum.clear();
                }
            }
            Ok(())
        })
        .collect();
    outcomes.into_iter().collect::<Result<(), _>>()?;
    Ok((0..width)
        .map(|c| (0..groups).map(|g| flat[g * width + c]).collect())
        .collect())
}

const BLOCK: usize = 128;
const LANES: usize = 16;

/// The sum of `values` in the order of the float sum of polars 1.41: the first
/// `len mod 128` terms in order, the remainder as a pairwise sum of blocks of
/// 128 terms with 16 lanes. An empty sum is 0.
#[must_use]
pub fn blocked(values: &[f64]) -> f64 {
    let remainder = values.len() % BLOCK;
    let (rest, main) = values.split_at(remainder);
    let main_sum = if main.is_empty() {
        0.0
    } else {
        blocked_pairwise(main)
    };
    let mut rest_sum = 0.0;
    for &value in rest {
        rest_sum += value;
    }
    main_sum + rest_sum
}

/// `values.len()` is a positive multiple of [`BLOCK`].
fn blocked_pairwise(values: &[f64]) -> f64 {
    if values.len() == BLOCK {
        let mut lanes = [0.0_f64; LANES];
        for chunk in values.as_chunks::<LANES>().0 {
            for (lane, &value) in lanes.iter_mut().zip(chunk) {
                *lane += value;
            }
        }
        let mut width = LANES;
        while width > 4 {
            for j in 0..width / 2 {
                lanes[j] += lanes[width / 2 + j];
            }
            width /= 2;
        }
        return (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    }
    let left = (values.len() / BLOCK / 2) * BLOCK;
    blocked_pairwise(&values[..left]) + blocked_pairwise(&values[left..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_running_sum_has_the_bits_of_the_iterator_sum() {
        let terms = [1e16, 1.0, -1e16, 0.1, 0.2, 0.3, f64::INFINITY, 1.0];
        for n in 0..=terms.len() {
            let mut sum = Compensated::new();
            for &t in &terms[..n] {
                sum.add(t);
            }
            assert_eq!(
                sum.value().to_bits(),
                compensated(terms[..n].iter().copied()).to_bits()
            );
        }
        assert_eq!(Compensated::new().value().to_bits(), 0.0_f64.to_bits());
    }

    // Each expected value is what Python 3.12 returns.
    #[test]
    fn compensated_matches_python_sum() {
        assert_eq!(f64::to_bits(compensated([])), f64::to_bits(0.0));
        assert_eq!(f64::to_bits(compensated([0.1; 10])), f64::to_bits(1.0));
        assert_eq!(
            f64::to_bits(compensated([0.1, 0.2, 0.3])),
            f64::to_bits(0.6)
        );
        assert_eq!(
            f64::to_bits(compensated([1e100, 1.0, -1e100])),
            f64::to_bits(1.0)
        );
        assert_eq!(
            f64::to_bits(compensated([1.0, f64::INFINITY, 3.0])),
            f64::to_bits(f64::INFINITY)
        );
        assert_eq!(
            f64::to_bits(compensated([1e308, 1e308, -1e308])),
            f64::to_bits(f64::INFINITY)
        );
        assert!(compensated([f64::INFINITY, f64::NEG_INFINITY]).is_nan());
    }

    // Each expected value is what polars 1.41 returns for
    // `pl.DataFrame({"g": [0] * n, "v": terms}).group_by("g").agg(pl.col("v").sum())`.
    #[test]
    fn kahan_matches_a_polars_group_sum() {
        assert_eq!(kahan([]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(kahan([0.1; 10]).to_bits(), 1.0_f64.to_bits());
        assert_eq!(kahan([0.1, 0.2, 0.3]).to_bits(), 0.6_f64.to_bits());
        // Kahan loses the 1.0 that Neumaier's sum keeps.
        assert_eq!(kahan([1e100, 1.0, -1e100]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            compensated([1e100, 1.0, -1e100]).to_bits(),
            1.0_f64.to_bits()
        );
    }

    #[test]
    fn the_running_kahan_sum_has_the_bits_of_the_iterator_sum() {
        let terms = [0.1, 1e16, -3.3, 2.5e-8, -1e16, 0.7];
        for n in 0..=terms.len() {
            let mut sum = Kahan::new();
            for &t in &terms[..n] {
                sum.add(t);
            }
            assert_eq!(
                sum.value().to_bits(),
                kahan(terms[..n].iter().copied()).to_bits()
            );
        }
    }

    #[test]
    fn the_running_exact_sum_has_the_bits_of_the_iterator_sum() {
        let terms = [1e16, 1.0, -1e16, 0.1, 0.0, -0.0, 0.2, 2.5e-8, -0.3];
        let mut sum = Exact::new();
        for n in 0..=terms.len() {
            sum.clear();
            for &t in &terms[..n] {
                sum.add(t);
            }
            assert_eq!(
                sum.value().to_bits(),
                exact(terms[..n].iter().copied()).to_bits()
            );
        }
    }

    // A small linear congruential stream, so the test needs no random crate.
    fn stream(seed: u64) -> impl FnMut() -> u64 {
        let mut state = seed;
        move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            state >> 11
        }
    }

    #[test]
    fn group_sums_are_the_exact_sums_of_each_group_in_any_row_order() {
        let mut next = stream(3);
        let n = 5_000;
        let groups: u32 = 1_500;
        let n_groups = usize::try_from(groups).unwrap();
        let group: Vec<u32> = (0..n)
            .map(|_| u32::try_from(next() % u64::from(groups)).unwrap())
            .collect();
        // Terms of very different sizes and both signs, so the order of
        // addition would matter to a plain sum.
        let values: Vec<f64> = (0..n)
            .map(|_| {
                let mantissa = (next() % 1_000_000) as f64 / 7.0 - 70_000.0;
                let scale = [1e-9, 1.0, 1e9, 1e15][(next() % 4) as usize];
                mantissa * scale
            })
            .collect();
        let sums = exact_by_group(&group, n_groups, 2, |i, out| {
            out[0] = values[i];
            out[1] = -2.0 * values[i];
        })
        .unwrap();
        assert_eq!(sums.len(), 2);
        let (group, values) = (&group, &values);
        for g in 0..n_groups {
            let of_group = || {
                (0..n)
                    .filter(move |&i| group[i] as usize == g)
                    .map(|i| values[i])
            };
            assert_eq!(sums[0][g].to_bits(), exact(of_group()).to_bits());
            assert_eq!(
                sums[1][g].to_bits(),
                exact(of_group().map(|v| -2.0 * v)).to_bits()
            );
        }
        // Reversing the rows changes nothing.
        let reversed_group: Vec<u32> = group.iter().rev().copied().collect();
        let again = exact_by_group(&reversed_group, n_groups, 2, |i, out| {
            out[0] = values[n - 1 - i];
            out[1] = -2.0 * values[n - 1 - i];
        })
        .unwrap();
        for c in 0..2 {
            for g in 0..n_groups {
                assert_eq!(again[c][g].to_bits(), sums[c][g].to_bits());
            }
        }
    }

    #[test]
    fn group_sums_of_empty_groups_are_zero_and_bad_input_is_refused() {
        let sums = exact_by_group(&[2, 2], 4, 1, |_, out| out[0] = 0.25).unwrap();
        assert_eq!(sums, vec![vec![0.0, 0.0, 0.5, 0.0]]);
        assert_eq!(
            exact_by_group(&[], 3, 2, |_, _| {}).unwrap(),
            vec![vec![0.0; 3]; 2]
        );
        assert_eq!(exact_by_group(&[0, 1], 2, 0, |_, _| {}).unwrap().len(), 0);
        let not_below = exact_by_group(&[0, 3], 3, 1, |_, out| out[0] = 1.0).unwrap_err();
        assert!(matches!(
            not_below,
            crate::Error::Input(epistat_core::InputError::NotBelow { .. })
        ));
        let not_finite = exact_by_group(&[0, 1, 1], 2, 2, |i, out| {
            out[0] = 1.0;
            out[1] = if i == 2 { f64::NAN } else { 1.0 };
        })
        .unwrap_err();
        assert!(matches!(
            not_finite,
            crate::Error::Input(epistat_core::InputError::NotFinite {
                row: 2,
                column: Some(1),
                ..
            })
        ));
    }

    #[test]
    fn exact_matches_python_fsum() {
        assert_eq!(f64::to_bits(exact([])), f64::to_bits(0.0));
        assert_eq!(exact([-0.0, -0.0]).to_bits(), 0.0_f64.to_bits());
        assert_eq!(f64::to_bits(exact([0.1; 10])), f64::to_bits(1.0));
        assert_eq!(
            f64::to_bits(exact([1.0, 1e-16, 1e-16, -1.0])),
            f64::to_bits(2e-16)
        );
        assert_eq!(
            f64::to_bits(exact([9_007_199_254_740_992.0, 1.0, 1.0, 1.0])),
            f64::to_bits(9_007_199_254_740_996.0)
        );
        assert_eq!(
            f64::to_bits(exact([1e-17, 1.0, -1.0, 3.5e-16])),
            f64::to_bits(3.600_000_000_000_000_3e-16)
        );
        assert_eq!(
            f64::to_bits(exact([4_503_599_627_370_496.5, 1e-300])),
            f64::to_bits(4_503_599_627_370_496.0)
        );
    }
}
