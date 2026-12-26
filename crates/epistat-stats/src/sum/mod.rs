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
//! order of operations of CPython 3.12 and later. With running total $s$ and
//! compensation $c$, for each term $v$:
//!
//! $$
//! \begin{aligned}
//! t &\leftarrow s + v, \cr
//! c &\leftarrow \begin{cases} c + ((s - t) + v) & \text{if } \lvert s \rvert \ge \lvert v \rvert, \cr c + ((v - t) + s) & \text{otherwise,} \end{cases} \cr
//! s &\leftarrow t.
//! \end{aligned}
//! $$
//!
//! The expression in $c$ is the rounding error of $s + v$, recovered exactly
//! when the larger operand is subtracted first. The result is $s + c$. The
//! compensation is added only when it is finite and non-zero, so a sum with an
//! infinite term stays infinite instead of becoming NaN, as in CPython. The
//! error is not exact in general. It is about $2^{-53}$ times the sum of the
//! absolute values, plus terms of second order in the rounding error.
//!
//! # Kahan sum
//!
//! [`kahan`] is Kahan's compensated summation \[3\], in the order of
//! operations of polars 1.41's Float64 `sum` inside `group_by(...).agg`, which
//! adds the rows of a group in row order. With running total $s$ and
//! compensation $c$, both starting at 0, for each term $v$:
//!
//! $$
//! y \leftarrow v - c, \qquad t \leftarrow s + y, \qquad c \leftarrow (t - s) - y, \qquad s \leftarrow t.
//! $$
//!
//! The result is $s$. Unlike [`compensated`], the compensation is carried into
//! the next term rather than added at the end, so the two differ in the last
//! bit on some inputs.
//!
//! # Exact sum
//!
//! [`exact`] is the correctly rounded sum of its terms, rounded half to even,
//! the result of `math.fsum()`. Being correctly rounded, it does not depend
//! on the order of the terms or on how the exact sum is held. A running
//! [`Exact`] holds it in one of two ways.
//!
//! For its first 32 non-zero finite terms it keeps Shewchuk's exact
//! partials \[2\], the algorithm of `math.fsum()`: a list of
//! non-overlapping partial sums whose exact total equals the exact sum of
//! the terms so far. Adding a term $x$ runs through the partials $y$. For
//! each, with $b$ the larger and $a$ the smaller of $x$ and $y$ in absolute value:
//!
//! $$
//! h = b + a, \qquad l = a - (h - b).
//! $$
//!
//! Here $h + l = b + a$ exactly. A non-zero $l$ is kept as a partial, and
//! $h$ carries on as $x$. A non-zero last $x$ becomes a new partial. The partials
//! are then summed from the largest down until a remainder $l$ is non-zero.
//! If the remainder $l$ and the next partial have the same sign, the exact
//! sum lies on the far side of a tie or beyond it, so the code doubles $l$,
//! adds it to $h$, and uses that sum if the addition was exact. This is the
//! correction that makes the sum correctly rounded in the tie case.
//!
//! From the 33rd term on it holds the sum in a fixed-point accumulator in the
//! manner of Neal's superaccumulator \[4\]. Every finite double is an integer
//! multiple of $2^{-1074}$, so the exact sum is an integer in those units, held
//! as 70 signed 64-bit chunks of 32 bits each with 32 bits of room for
//! carries. A term adds its 53-bit significand, shifted to its exponent, into
//! the two or three chunks it covers, with no branch on the values and no
//! rounding; the carries are propagated every $2^{30}$ terms and before the sum
//! is read. Reading it finds the highest non-zero chunk and rounds the bits
//! below the 53rd, half to even, as one rounding of the exact value. The
//! partials are moved into the accumulator, which holds their exact sum, so
//! the switch does not change the result. Short sums, such as the groups of
//! [`exact_by_group`], stay in the partials, which are fast for a few terms.
//!
//! A term of $2^{1000}$ or more in absolute value moves the sum to the
//! accumulator at once, so no partial sum overflows, and a sum beyond the
//! range of `f64` is infinite only when its exact value is. Terms that are
//! not finite are kept apart in an IEEE sum of their own, which is the
//! result when there are any: infinite for infinities of one sign, NaN for
//! both signs or a NaN. An empty sum is 0. A term of 0 is skipped: it leaves
//! the exact sum unchanged.
//!
//! # Exact sums by group
//!
//! [`exact_by_group`] gives, for rows $i$ with group $g(i)$ and terms $x_{ic}$ in
//! columns $c = 0, \dots, C - 1$, every total
//!
//! $$
//! S_{gc} = \operatorname{round}\Bigl(\sum_{i : g(i) = g} x_{ic}\Bigr),
//! $$
//!
//! each the correctly rounded sum of [`exact`]. With $G$ groups and $n$ rows,
//! a counting sort lists the rows of each group, in $O(n + G)$ time and one `u32` per row, and each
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
//! pairwise sum over blocks. With $n$ terms and $r = n \bmod 128$, the first $r$ terms are
//! added left to right into one total, and the rest, a multiple of 128 terms,
//! is summed recursively. A run of $B \ge 2$ blocks is split after
//! $\lfloor B / 2 \rfloor$ blocks and the two halves are added. A single block of 128
//! terms keeps 16 running sums, one per position modulo 16, each adding
//! its terms in order. The 16 sums are folded onto each other: sum $j$ gains sum
//! $j + 8$, then $j + 4$, so four remain, and the block's sum is
//! $(s_0 + s_2) + (s_1 + s_3)$. The result is main sum plus remainder sum. It is a fixed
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
//! 4. Neal RM. Fast exact summation using small and large superaccumulators.
//!    arXiv:1505.05571; 2015.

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

/// Lanes of [`compensated_lanes`].
const COMPENSATED_LANES: usize = 4;

/// Adds $v$ to the running Neumaier sum $s$ with compensation $c$.
#[expect(
    clippy::inline_always,
    reason = "a function that a dispatched body calls is compiled for the baseline unless it is inlined into the body"
)]
#[inline(always)]
fn neumaier(s: &mut f64, c: &mut f64, v: f64) {
    let t = *s + v;
    *c += if s.abs() >= v.abs() {
        (*s - t) + v
    } else {
        (v - t) + *s
    };
    *s = t;
}

#[expect(
    clippy::inline_always,
    reason = "a function that a dispatched body calls is compiled for the baseline unless it is inlined into the body"
)]
#[inline(always)]
fn compensated_body(values: &[f64]) -> f64 {
    let (chunks, rest) = values.as_chunks::<COMPENSATED_LANES>();
    let mut sums = [0.0_f64; COMPENSATED_LANES];
    let mut compensations = [0.0_f64; COMPENSATED_LANES];
    for chunk in chunks {
        for ((s, c), &v) in sums.iter_mut().zip(&mut compensations).zip(chunk) {
            neumaier(s, c, v);
        }
    }
    let (mut s, mut c) = (0.0_f64, 0.0_f64);
    for (&lane, &lane_compensation) in sums.iter().zip(&compensations) {
        neumaier(&mut s, &mut c, lane);
        c += lane_compensation;
    }
    for &v in rest {
        neumaier(&mut s, &mut c, v);
    }
    if c != 0.0 && c.is_finite() { s + c } else { s }
}

/// A compensated sum in four lanes: a different sum from [`compensated`],
/// with a different rounding, that is about four times as fast on long
/// inputs.
///
/// Lane $j$ is Neumaier's sum, as [`Compensated`] adds it, of the terms at
/// positions $j$, $j + 4$, $j + 8$ and so on, up to the last multiple of 4.
/// The four lane totals are then added in order to a fifth Neumaier sum,
/// each with its lane's compensation added to the fifth sum's compensation,
/// and the last $n \bmod 4$ of the $n$ terms after them. The compensation is added
/// once at the end, only when it is finite and non-zero, as [`compensated`]
/// adds it. The error bound is that of Neumaier's sum, but the bits differ
/// from those of [`compensated`] over the same terms; with fewer than 4 terms
/// the two agree. The order is fixed in the source, so the bits do not
/// depend on the CPU.
#[must_use]
pub fn compensated_lanes(values: &[f64]) -> f64 {
    epistat_kernels::run(
        epistat_kernels::level(),
        #[inline(always)]
        || compensated_body(values),
    )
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

/// A running exact sum, for terms that arrive one at a time, read off
/// correctly rounded by [`value`](Self::value).
///
/// [`exact`] is the sum of an iterator by this accumulator, so the two give
/// the same bits over the same terms. [`clear`](Self::clear) empties it and
/// keeps its allocations. The first 32 non-zero finite terms are kept as
/// Shewchuk's partials; after them, or at once for a term of $2^{1000}$ or
/// more in absolute value, the sum moves to a fixed-point accumulator. See
/// the [module](self).
#[derive(Clone, Debug, Default)]
pub struct Exact {
    partials: Vec<f64>,
    /// Non-zero finite terms added since the last clear, while in the
    /// partials.
    terms: usize,
    /// The fixed-point accumulator, kept between clears for its allocation.
    wide: Option<Box<Wide>>,
    /// Whether the sum is in `wide` rather than in `partials`.
    in_wide: bool,
    /// The IEEE sum of the terms that are not finite, 0 when there are none.
    special: f64,
}

impl Exact {
    /// An empty sum, 0.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            partials: Vec::new(),
            terms: 0,
            wide: None,
            in_wide: false,
            special: 0.0,
        }
    }

    /// Adds `value`. A value of 0 is skipped. A value that is not finite is
    /// added to a separate IEEE sum, which is the result once there is one.
    pub fn add(&mut self, value: f64) {
        if value == 0.0 {
            return;
        }
        if !value.is_finite() {
            self.special += value;
            return;
        }
        if !self.in_wide {
            if value.abs() < HUGE && self.terms < PARTIAL_TERMS {
                self.add_partial(value);
                self.terms += 1;
                return;
            }
            self.enter_wide();
        }
        if let Some(wide) = &mut self.wide {
            wide.add(value);
        }
    }

    /// Adds the terms of `other`: the sum is that of all terms, rounded once,
    /// so sums made side by side give what one sum over every term gives.
    ///
    /// ```
    /// use epistat_stats::sum::Exact;
    ///
    /// let (mut first, mut second) = (Exact::new(), Exact::new());
    /// first.add(1e16);
    /// first.add(1.0);
    /// second.add(-1e16);
    /// first.merge(&second);
    /// assert_eq!(first.value(), 1.0);
    /// ```
    pub fn merge(&mut self, other: &Self) {
        self.special += other.special;
        for &partial in &other.partials {
            self.add(partial);
        }
        if other.in_wide
            && let Some(theirs) = &other.wide
        {
            if !self.in_wide {
                self.enter_wide();
            }
            if let Some(wide) = &mut self.wide {
                wide.merge(theirs);
            }
        }
    }

    /// Shewchuk's step: `value` through the partials.
    fn add_partial(&mut self, value: f64) {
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

    /// Moves the partials into the fixed-point accumulator, which holds
    /// their exact sum.
    fn enter_wide(&mut self) {
        let wide = self.wide.get_or_insert_with(|| Box::new(Wide::new()));
        wide.clear();
        for &p in &self.partials {
            wide.add(p);
        }
        self.partials.clear();
        self.in_wide = true;
    }

    /// The correctly rounded sum so far, rounded half to even; never `-0.0`.
    /// With a term that is not finite it is the IEEE sum of those terms, an
    /// infinity or NaN.
    #[must_use]
    #[expect(
        clippy::float_cmp,
        reason = "the algorithm tests whether a rounding was exact"
    )]
    pub fn value(&self) -> f64 {
        if self.special != 0.0 {
            return self.special;
        }
        if self.in_wide
            && let Some(wide) = &self.wide
        {
            return wide.value();
        }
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

    /// Empties the sum, keeping its allocations.
    pub fn clear(&mut self) {
        self.partials.clear();
        self.terms = 0;
        self.in_wide = false;
        self.special = 0.0;
    }
}

/// Terms a running exact sum keeps as Shewchuk's partials before it moves to
/// the fixed-point accumulator.
const PARTIAL_TERMS: usize = 32;

/// The size from which a term goes straight to the fixed-point accumulator:
/// 32 terms below it cannot overflow the partials.
const HUGE: f64 = 1.071_508_607_186_267_3e301;

/// 32-bit chunks of the fixed-point accumulator: positions 0 to 2,098 of a
/// finite double's bits, plus room for the carries of $2^{64}$ terms.
const CHUNKS: usize = 70;

/// Additions after which the chunks' carries are propagated: each addition
/// changes a chunk by less than $2^{32}$, so a chunk stays within `i64` for $2^{30}$
/// of them.
const CARRY_EVERY: u32 = 1 << 30;

/// The exact sum of finite doubles as a fixed-point number in units of
/// $2^{-1074}$, the smallest subnormal, held as signed 32-bit chunks with room
/// to carry: chunk $k$ has weight $2^{32 k}$ units.
#[derive(Clone, Debug)]
struct Wide {
    chunks: [i64; CHUNKS],
    pending: u32,
}

impl Wide {
    const fn new() -> Self {
        Self {
            chunks: [0; CHUNKS],
            pending: 0,
        }
    }

    const fn clear(&mut self) {
        self.chunks = [0; CHUNKS];
        self.pending = 0;
    }

    /// Adds the finite `value` exactly.
    #[inline]
    fn add(&mut self, value: f64) {
        let bits = value.to_bits();
        let biased = ((bits >> 52) & 0x7ff) as usize;
        let fraction = bits & ((1 << 52) - 1);
        // value = mantissa * 2^(position - 1074), for subnormals too.
        let (mantissa, position) = if biased == 0 {
            (fraction, 0)
        } else {
            (fraction | (1 << 52), biased - 1)
        };
        let shifted = u128::from(mantissa) << (position % 32);
        let at = position / 32;
        let parts = [
            (shifted & 0xffff_ffff) as i64,
            ((shifted >> 32) & 0xffff_ffff) as i64,
            (shifted >> 64) as i64,
        ];
        // All ones for a negative value, so `(part ^ sign) - sign` is `-part`.
        let sign = -(bits >> 63).cast_signed();
        for (chunk, part) in self.chunks[at..at + 3].iter_mut().zip(parts) {
            *chunk += (part ^ sign) - sign;
        }
        self.pending += 1;
        if self.pending == CARRY_EVERY {
            self.carry();
        }
    }

    /// Adds the number `other` holds.
    fn merge(&mut self, other: &Self) {
        let mut chunks = other.chunks;
        carry_chunks(&mut chunks);
        self.carry();
        for (chunk, part) in self.chunks.iter_mut().zip(chunks) {
            *chunk += part;
        }
        self.pending = 1;
    }

    /// Propagates the carries, leaving every chunk but the last in
    /// $[0, 2^{32})$ and the sign in the last.
    fn carry(&mut self) {
        for k in 0..CHUNKS - 1 {
            let carry = self.chunks[k] >> 32;
            self.chunks[k] -= carry << 32;
            self.chunks[k + 1] += carry;
        }
        self.pending = 0;
    }

    /// The sum rounded to the nearest double, ties to even; `+0.0` for an
    /// exact zero and an infinity beyond the range of `f64`.
    fn value(&self) -> f64 {
        let mut chunks = self.chunks;
        carry_chunks(&mut chunks);
        let negative = chunks[CHUNKS - 1] < 0;
        if negative {
            for chunk in &mut chunks {
                *chunk = -*chunk;
            }
            carry_chunks(&mut chunks);
        }
        let Some(top) = chunks.iter().rposition(|&c| c != 0) else {
            return 0.0;
        };
        let magnitude = if top == CHUNKS - 1 && chunks[top] >= 1 << 32 {
            f64::INFINITY
        } else {
            round_chunks(&chunks, top)
        };
        if negative { -magnitude } else { magnitude }
    }
}

/// [`Wide::carry`] on a copy of the chunks.
fn carry_chunks(chunks: &mut [i64; CHUNKS]) {
    for k in 0..CHUNKS - 1 {
        let carry = chunks[k] >> 32;
        chunks[k] -= carry << 32;
        chunks[k + 1] += carry;
    }
}

/// The non-negative number in `chunks`, each in $[0, 2^{32})$ with the highest
/// non-zero at `top`, rounded to the nearest double, ties to even.
#[expect(
    clippy::cast_possible_truncation,
    reason = "the window's bits above the 53 kept are shifted out before the cast"
)]
fn round_chunks(chunks: &[i64; CHUNKS], top: usize) -> f64 {
    let low = top.saturating_sub(2);
    let mut window = 0_u128;
    for k in (low..=top).rev() {
        window = (window << 32) | u128::from(chunks[k].cast_unsigned());
    }
    let below = chunks[..low].iter().any(|&c| c != 0);
    let lead = 127 - window.leading_zeros() as usize;
    let position = 32 * low + lead;
    if position < 52 {
        // A subnormal, exact: the window holds the whole number.
        return f64::from_bits(window as u64);
    }
    // The 53 bits from `position` down, and the rounding of the rest.
    let shift = position - 52;
    let cut = lead - 52;
    let mut mantissa = (window >> cut) as u64;
    if cut > 0 {
        let half = (window >> (cut - 1)) & 1 == 1;
        let rest = window & ((1 << (cut - 1)) - 1) != 0 || below;
        if half && (rest || mantissa & 1 == 1) {
            mantissa += 1;
        }
    }
    let mut biased = shift + 1;
    if mantissa == 1 << 53 {
        mantissa >>= 1;
        biased += 1;
    }
    if biased >= 0x7ff {
        return f64::INFINITY;
    }
    f64::from_bits(((biased as u64) << 52) | (mantissa & ((1 << 52) - 1)))
}

/// The correctly rounded sum of finite `values`, whatever their order, as
/// Python's `math.fsum()` computes it, by [`Exact`].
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
/// $n \bmod 128$ of the $n$ terms in order, the remainder as a pairwise sum of blocks of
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
    use epistat_kernels::math;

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

    /// Shewchuk's partials over every term, the exact sum the crate kept
    /// for all terms before the fixed-point accumulator.
    #[expect(clippy::float_cmp, reason = "a reference copy of the partials")]
    fn shewchuk(values: &[f64]) -> f64 {
        let mut partials: Vec<f64> = Vec::new();
        for &value in values {
            if value == 0.0 {
                continue;
            }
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
        if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
            }
        }
        hi
    }

    /// Finite terms whose partial sums stay within range: exponents across
    /// the whole range including subnormals, exact cancellations, and ties
    /// that the low terms break.
    fn hard_terms(n: usize, seed: u64) -> Vec<f64> {
        let mut next = stream(seed);
        let mut terms = Vec::with_capacity(n);
        while terms.len() < n {
            let r = next();
            let kind = r % 8;
            let mantissa = (next() >> 11) as f64 / (1_u64 << 53) as f64 + 0.5;
            let sign = if r & 8 == 0 { 1.0 } else { -1.0 };
            let v = match kind {
                0 => sign * mantissa * math::powi(2.0_f64, ((r >> 8) % 2_000) as i32 - 1_000),
                1 => sign * f64::from_bits((r >> 12) % (1 << 52)),
                2 => sign * mantissa * math::powi(2.0_f64, ((r >> 8) % 120) as i32 - 60),
                3 => terms.last().map_or(1.0, |&last: &f64| -last),
                4 => sign * math::powi(2.0_f64, 53),
                5 => sign * math::powi(2.0_f64, ((r >> 8) % 1_074) as i32 - 1_074),
                6 => sign * (1.0 + f64::EPSILON * ((r >> 8) % 4) as f64),
                _ => 0.0,
            };
            terms.push(v);
        }
        terms
    }

    #[test]
    fn exact_sums_have_the_bits_of_shewchuks_partials() {
        let mut lengths: Vec<usize> = (0..=80).collect();
        lengths.extend([127, 1_000, 4_099, 100_003]);
        for (case, &n) in lengths.iter().enumerate() {
            for seed in 0..4 {
                let terms = hard_terms(n, 1_000 * case as u64 + seed);
                let want = shewchuk(&terms).to_bits();
                assert_eq!(
                    exact(terms.iter().copied()).to_bits(),
                    want,
                    "n = {n}, seed {seed}"
                );
                let mut reversed = terms.clone();
                reversed.reverse();
                assert_eq!(
                    exact(reversed).to_bits(),
                    want,
                    "n = {n}, seed {seed} reversed"
                );
            }
        }
    }

    #[test]
    fn exact_sums_round_ties_to_even_after_many_terms() {
        let ulp_half = math::powi(2.0_f64, -53);
        // `powi(-1_074)` divides by an infinite power unless it is evaluated
        // at compile time.
        let smallest = f64::from_bits(1);
        for (pad, tie, want) in [
            (0.0, ulp_half, 1.0),
            (0.0, 3.0 * ulp_half, 1.0 + 2.0 * f64::EPSILON),
            (smallest, ulp_half, 1.0 + f64::EPSILON),
            (-smallest, 3.0 * ulp_half, 1.0 + f64::EPSILON),
        ] {
            for filler in [0, 31, 32, 33, 500] {
                let mut terms = vec![1.0, tie, pad];
                for i in 0..filler {
                    let v = math::powi(2.0_f64, i % 600 - 300);
                    terms.push(v);
                    terms.push(-v);
                }
                assert_eq!(exact(terms.iter().copied()).to_bits(), want.to_bits());
                terms.reverse();
                assert_eq!(exact(terms).to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn long_exact_sums_stay_exact_beyond_the_range_of_f64() {
        let mut terms = vec![f64::MAX; 40];
        terms.extend([f64::MIN; 40]);
        terms.push(0.75);
        assert_eq!(exact(terms.iter().copied()).to_bits(), 0.75_f64.to_bits());
        let mut over = vec![f64::MAX; 40];
        over.extend([f64::MIN; 39]);
        over.push(f64::MAX);
        assert_eq!(exact(over.iter().copied()), f64::INFINITY);
        let under: Vec<f64> = over.iter().map(|v| -v).collect();
        assert_eq!(exact(under), f64::NEG_INFINITY);
        let mut cancel = vec![1e300; 100];
        cancel.extend([-1e300; 100]);
        assert_eq!(exact(cancel).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn a_non_finite_term_after_many_gives_the_ieee_sum() {
        let mut terms = vec![1.5; 50];
        terms.push(f64::INFINITY);
        terms.push(2.0);
        assert_eq!(exact(terms.iter().copied()), f64::INFINITY);
        terms.push(f64::NEG_INFINITY);
        assert!(exact(terms.iter().copied()).is_nan());
    }

    #[test]
    fn a_cleared_exact_sum_starts_again_from_zero() {
        let terms = hard_terms(300, 9);
        let mut sum = Exact::new();
        for &t in &terms {
            sum.add(t);
        }
        sum.clear();
        for &t in &terms[..10] {
            sum.add(t);
        }
        assert_eq!(sum.value().to_bits(), shewchuk(&terms[..10]).to_bits());
        for &t in &terms[10..] {
            sum.add(t);
        }
        assert_eq!(sum.value().to_bits(), shewchuk(&terms).to_bits());
    }

    #[test]
    fn merged_exact_sums_have_the_bits_of_one_sum() {
        let of = |terms: &[f64]| {
            let mut sum = Exact::new();
            for &term in terms {
                sum.add(term);
            }
            sum
        };
        let terms = hard_terms(300, 11);
        // Few terms are partials, many a fixed-point number, on either side.
        for cut in [0, 5, 20, 150, 290, 300] {
            let mut sum = of(&terms[..cut]);
            sum.merge(&of(&terms[cut..]));
            assert_eq!(sum.value().to_bits(), shewchuk(&terms).to_bits());
            sum.merge(&of(&[-0.75, 3.5]));
            sum.add(-2.75);
            assert_eq!(sum.value().to_bits(), shewchuk(&terms).to_bits());
        }
        let mut sum = of(&terms);
        sum.merge(&of(&[f64::INFINITY]));
        assert_eq!(sum.value(), f64::INFINITY);
        sum.merge(&of(&[f64::NEG_INFINITY]));
        assert!(sum.value().is_nan());
    }

    /// The four-lane order written out term by term with [`Compensated`].
    fn lanes_reference(values: &[f64]) -> f64 {
        let body = values.len() - values.len() % 4;
        let mut lanes = [Compensated::new(); 4];
        for (i, &v) in values[..body].iter().enumerate() {
            lanes[i % 4].add(v);
        }
        let mut sum = Compensated::new();
        for lane in &lanes {
            sum.add(lane.total);
            sum.compensation += lane.compensation;
        }
        for &v in &values[body..] {
            sum.add(v);
        }
        sum.value()
    }

    #[test]
    fn the_four_lane_compensated_sum_is_four_neumaier_sums() {
        for n in [0, 1, 3, 4, 5, 7, 127, 128, 131, 1_000, 65_539] {
            let mut terms: Vec<f64> = hard_terms(n, 77)
                .iter()
                .map(|v| v.clamp(-1e300, 1e300))
                .collect();
            if n > 10 {
                terms[3] = -0.0;
                terms[n - 1] = f64::INFINITY;
            }
            let want = lanes_reference(&terms).to_bits();
            let got = epistat_kernels::same_at_every_level(|level| {
                epistat_kernels::run(level, || compensated_body(&terms)).to_bits()
            });
            assert_eq!(got, want, "n = {n}");
            assert_eq!(compensated_lanes(&terms).to_bits(), want);
            if n < 4 {
                assert_eq!(want, compensated(terms.iter().copied()).to_bits());
            }
        }
        assert_eq!(compensated_lanes(&[1e100, 1.0, -1e100, 0.0, 2.0]), 3.0);
    }
}
