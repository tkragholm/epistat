//! `SplitMix64` streams and the bootstrap draws built on them.
//!
//! Every draw of [`Stream`] is integer arithmetic or scaling by a power of
//! two, so it is the same on every platform and another language can
//! reproduce it bit for bit. A test can then compare a kernel with a reference
//! implementation draw for draw rather than only in distribution.
//!
//! One root seed, `epistat_core::Seed`, gives each bootstrap replicate its own stream, so a
//! replicate draws the same values whichever thread runs it:
//!
//! ```
//! use epistat_rng::prelude::*;
//!
//! let bootstrap = Bootstrap::new(3, Seed(20_381));
//! for (r, seed) in replicate_seeds(bootstrap).into_iter().enumerate() {
//!     assert_eq!(seed, replicate_seed(Seed(20_381), r as u64));
//!     let counts = resample_counts(10, seed);
//!     assert_eq!(counts.iter().sum::<u32>(), 10);
//!     let u = Stream::seeded(seed).uniform();
//!     assert!((0.0..1.0).contains(&u));
//! }
//! ```
//!
//! The streams are not those of R. Nothing here reproduces the numbers that
//! `set.seed()` gives, because R's default generator is Mersenne Twister. The
//! [`prelude`] holds the names a first program uses.
//!
//! # Algorithm
//!
//! [`Stream`] is `SplitMix64` \[1\], the generator of
//! `java.util.SplittableRandom`. Let $\gamma$ be `0x9E37_79B9_7F4A_7C15` and
//! let $\operatorname{mix}$ be the 64-bit mixing function
//!
//! $$
//! \begin{aligned}
//! z &\leftarrow \bigl(z \oplus (z \gg 30)\bigr) \cdot \mathtt{0xBF58476D1CE4E5B9} \cr
//! z &\leftarrow \bigl(z \oplus (z \gg 27)\bigr) \cdot \mathtt{0x94D049BB133111EB} \cr
//! z &\leftarrow z \oplus (z \gg 31)
//! \end{aligned}
//! $$
//!
//! with $\oplus$ the exclusive or, $\gg$ the right shift and all arithmetic
//! modulo $2^{64}$, the `mix64` of `SplittableRandom`. The state is a Weyl
//! counter, and each draw advances it by $\gamma$ and returns the mixed state:
//!
//! $$
//! s_0 = \text{seed}, \qquad s_{n+1} = s_n + \gamma, \qquad u_{n+1} = \operatorname{mix}(s_{n+1}).
//! $$
//!
//! Seeded with 0, the first four outputs are `0xE220_A839_7B1D_CDAF`,
//! `0x6E78_9E6A_A1B9_65F4`, `0x06C4_5D18_8009_454F` and
//! `0xF88B_B8A8_724C_81EC`, which the tests check. [`splitmix64`] computes
//! $\operatorname{mix}(x + \gamma)$, the first output of a stream seeded with
//! $x$.
//!
//! # Period
//!
//! $\gamma$ is odd, so the counter visits every 64-bit value before it
//! repeats, and $\operatorname{mix}$ is a bijection, so every stream has period
//! $2^{64}$ \[1\]. Steele, Lea and
//! Flood report that the generator passes the BigCrush battery of TestU01 \[1\].
//!
//! # Seeding
//!
//! [`Stream::seeded`] takes any [`Seed`] as `s(0)`, unmixed. Two streams
//! whose seeds differ by a multiple of $\gamma$ walk the same counter and reproduce
//! each other's outputs with a shift; seeds are not checked for such overlap.
//! Bootstrap code seeds replicate $r$ with [`replicate_seed`]`(base, r)`,
//! which is $\operatorname{splitmix64}(b \oplus r\gamma)$ for the base seed
//! $b$, so the draws of a replicate depend
//! only on the base seed and $r$, not on which thread runs it or in what
//! order, and a caller that loops replicates itself gets the same streams.
//! [`replicate_seeds`] lists the seeds of a [`Bootstrap`], and a seed below the
//! replicate level is [`derive()`]`(base, &[replicate, index])`, the replicate
//! seed applied once per level.
//!
//! # Derived draws
//!
//! - [`Stream::uniform`] is $(x \gg 11) \cdot 2^{-53}$, a multiple of
//!   $2^{-53}$ in $[0, 1)$. The shifted value and the scale are both exact in
//!   an `f64`, so the result is exact.
//! - [`Stream::below`] maps $x$ to $\lfloor x b / 2^{64} \rfloor$ on
//!   $[0, b)$, the multiply-and-shift method of \[2\] without its rejection
//!   step. The result is therefore biased. For a uniform 64-bit $x$, each
//!   value in $[0, b)$ is the image of either $\lfloor 2^{64} / b \rfloor$ or
//!   $\lceil 2^{64} / b \rceil$ inputs, so its probability differs from $1 / b$
//!   by less than $2^{-64}$, and the most likely value is at most
//!   $1 + 1 / \lfloor 2^{64} / b \rfloor$ times as likely as the least likely,
//!   about $1 + b / 2^{64}$. For $b = 10^6$ that factor is about
//!   $1 + 5.4 \cdot 10^{-14}$.
//! - [`Stream::shuffle`] is the Fisher-Yates shuffle, from the last position
//!   to the first, with `below(i + 1)` choosing the element for position $i$.
//!   It carries the bias of `below`.
//! - [`Stream::exp1`] is $-\log(1 - u)$ for the next uniform $u$, and
//!   [`dirichlet_weights`] scales $n$ such variates to sum to $n$. The
//!   logarithm is `epistat_kernels::math::ln`, which gives the same bits on every
//!   platform; a C library's `log`, such as the one Python's `math.log` calls,
//!   can differ from it in the last bit.
//! - [`rademacher_sum`] takes the signs of 64 values from each output, lowest
//!   bit first, a set bit being $+1$.
//!
//! - [`dirichlet_scale`] is the factor [`dirichlet_weights`] scales by, without
//!   keeping the weights.
//!
//! Normal, gamma, chi-square, Beta, Wishart and inverse Wishart draws, and
//! a sign fill, are on [`Stream`] and described in the `draws` module. They
//! too take their logarithms, sines and cosines from `epistat_kernels::math`.
//!
//! [`Folds`] deals rows, or whole clusters, to the folds of
//! cross-validation or cross-fitting, stratum by stratum, from one stream;
//! the [`folds`] module describes the draw.
//!
//! # Python reference
//!
//! The draws above, written in Python. Python integers do not wrap, so each
//! step that wraps in a `u64` is masked. The outputs in the comments are the
//! values the tests of this crate check.
//!
//! ```python
//! MASK = (1 << 64) - 1
//! GAMMA = 0x9E3779B97F4A7C15
//!
//! def splitmix64(value):
//!     z = (value + GAMMA) & MASK
//!     z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
//!     z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
//!     return z ^ (z >> 31)
//!
//! class Stream:
//!     def __init__(self, seed):          # Stream::seeded
//!         self.state = seed & MASK
//!
//!     def next_u64(self):
//!         out = splitmix64(self.state)
//!         self.state = (self.state + GAMMA) & MASK
//!         return out
//!
//!     def uniform(self):
//!         return (self.next_u64() >> 11) / 2.0**53
//!
//! def replicate_seed(base, replicate):
//!     return splitmix64((base & MASK) ^ ((replicate * GAMMA) & MASK))
//!
//! Stream(0).next_u64()      # 0xE220A8397B1DCDAF
//! Stream(0).uniform()       # 0.8833108082136426
//! replicate_seed(1, 2)      # 0xF893A2EEFB32555E
//! ```
//!
//! # References
//!
//! 1. Steele GL, Lea D, Flood CH. Fast splittable pseudorandom number
//!    generators. In: Proceedings of the 2014 ACM International Conference on
//!    Object Oriented Programming Systems Languages and Applications
//!    (OOPSLA 2014). New York: ACM; 2014. p. 453-72.
//!    doi:10.1145/2660193.2660195
//! 2. Lemire D. Fast random integer generation in an interval. ACM Trans
//!    Model Comput Simul. 2019;29(1):3. doi:10.1145/3230636
#![warn(missing_docs)]

mod draws;
mod error;
pub mod folds;

use epistat_core::Bootstrap;
use epistat_kernels::math;
pub use error::Error;
pub use folds::{FoldAssignment, Folds};

// Types of other crates that the public signatures name, so that a caller
// needs no second dependency, and no second version of one, to use them.
pub use epistat_core::{Classify, Covariance, ErrorKind, InputError, Seed};

/// The Weyl increment of `SplitMix64`: the odd integer nearest $2^{64}$
/// divided by the golden ratio.
pub const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// The `SplitMix64` output function: two xor-shift-multiply rounds and a final
/// xor-shift, with no increment of its own. [`splitmix64`] is this applied to
/// `value + GAMMA`.
#[must_use]
pub const fn mix64(value: u64) -> u64 {
    let mut z = value;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The first output of a stream seeded with `value`.
#[must_use]
pub const fn splitmix64(value: u64) -> u64 {
    mix64(value.wrapping_add(GAMMA))
}

/// The seed of replicate `replicate`: $\operatorname{splitmix64}(b \oplus r\gamma)$ for
/// the base seed $b$ and the replicate $r$, with the product taken modulo $2^{64}$.
#[must_use]
pub const fn replicate_seed(base: Seed, replicate: u64) -> Seed {
    Seed(splitmix64(base.value() ^ replicate.wrapping_mul(GAMMA)))
}

/// The seed at the end of `path`: [`replicate_seed`] folded over the path from
/// `base`, so `derive(s, &[a, b])` is `replicate_seed(replicate_seed(s, a), b)`
/// and `derive(s, &[])` is `s`.
///
/// This is the rule for a seed below the replicate level, such as the
/// candidate `b` of generation `a` of a genetic search, or the cell `b` of
/// replicate `a`. Each level gets its own stream, and the seeds do not depend
/// on the order in which the levels are visited.
#[must_use]
pub const fn derive(base: Seed, path: &[u64]) -> Seed {
    let mut seed = base;
    let mut i = 0;
    while i < path.len() {
        seed = replicate_seed(seed, path[i]);
        i += 1;
    }
    seed
}

/// The seeds of the replicates of `bootstrap`: `replicate_seed(seed, r)` for
/// `r` from 0 to `replicates - 1`, the seeds a bootstrap with these settings
/// draws from.
#[must_use]
pub fn replicate_seeds(bootstrap: Bootstrap) -> Vec<Seed> {
    (0..bootstrap.replicates as u64)
        .map(|replicate| replicate_seed(bootstrap.seed, replicate))
        .collect()
}

/// A hash of `bytes` that is the same in every build and on every platform:
/// `FNV-1a`, then [`splitmix64`] of the result XOR `seed`.
///
/// Sorting by it gives a seeded, reproducible order of identifiers.
#[must_use]
pub fn seeded_id_hash(bytes: &[u8], seed: Seed) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01B3);
    }
    splitmix64(hash ^ seed.value())
}

/// A `SplitMix64` stream.
///
/// The state is a counter that advances by [`GAMMA`] per draw, so every
/// stream has period $2^{64}$. Seeds are used as given; two seeds that differ
/// by a multiple of `GAMMA` give shifted copies of one stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stream {
    state: u64,
}

impl Stream {
    /// A stream that starts from `seed`.
    #[must_use]
    pub const fn seeded(seed: Seed) -> Self {
        Self {
            state: seed.value(),
        }
    }

    /// The stream of replicate `replicate` under the root seed `seed`:
    /// `Stream::seeded(replicate_seed(seed, replicate))`, the stream a
    /// bootstrap replicate draws from.
    ///
    /// ```
    /// use epistat_rng::{Seed, Stream, replicate_seed};
    ///
    /// let mut stream = Stream::for_replicate(Seed(20_381), 4);
    /// assert_eq!(stream.next_u64(), Stream::seeded(replicate_seed(Seed(20_381), 4)).next_u64());
    /// ```
    #[must_use]
    pub const fn for_replicate(seed: Seed, replicate: u64) -> Self {
        Self::seeded(replicate_seed(seed, replicate))
    }

    /// The next 64-bit output.
    pub fn next_u64(&mut self) -> u64 {
        let output = splitmix64(self.state);
        self.state = self.state.wrapping_add(GAMMA);
        output
    }

    /// Uniform on $[0, 1)$: the top 53 bits of the next output times
    /// $2^{-53}$, which is exact.
    pub fn uniform(&mut self) -> f64 {
        const SCALE: f64 = 9_007_199_254_740_992.0;
        (self.next_u64() >> 11) as f64 / SCALE
    }

    /// An integer on `[0, bound)`, or 0 when `bound` is 0.
    ///
    /// Lemire's multiply-and-shift without the rejection step. Values differ
    /// in probability by a factor of at most about $1 + b / 2^{64}$ for the
    /// bound $b$.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the result is below `bound`"
    )]
    pub fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        ((u128::from(self.next_u64()) * bound as u128) >> 64) as usize
    }

    /// Fisher-Yates, from the last position to the first.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for index in (1..items.len()).rev() {
            items.swap(index, self.below(index + 1));
        }
    }

    /// One element of `items`, or `None` when it is empty.
    pub fn choice<'a, T>(&mut self, items: &'a [T]) -> Option<&'a T> {
        if items.is_empty() {
            None
        } else {
            Some(&items[self.below(items.len())])
        }
    }

    /// An $\operatorname{Exp}(1)$ variate, $-\log(1 - u)$ for the next
    /// [`Stream::uniform`] $u$. Since $1 - u$ is at least $2^{-53}$, the variate
    /// lies in $[0, 53 \log 2]$ and is always finite.
    pub fn exp1(&mut self) -> f64 {
        -math::ln(1.0 - self.uniform())
    }

    /// Fills `out` with `Exp(1)` variates, the values of as many successive
    /// [`Stream::exp1`] calls, with their logarithms taken eight at a time.
    pub fn fill_exp1(&mut self, out: &mut [f64]) {
        for v in out.iter_mut() {
            *v = 1.0 - self.uniform();
        }
        math::ln_in_place(out);
        for v in out.iter_mut() {
            *v = -*v;
        }
    }
}

/// With the `rand` feature, a [`Stream`] is a `rand_core` generator, so the
/// distributions of `rand` and `rand_distr` can draw from it. `next_u64` is the
/// stream's own output, `next_u32` its upper 32 bits, and bytes are filled
/// eight at a time from successive outputs, little-endian.
/// `SeedableRng::seed_from_u64(s)` is [`Stream::seeded`]`(Seed(s))`, so a seed gives
/// the same stream either way.
#[cfg(feature = "rand")]
mod rand_impl {
    use core::convert::Infallible;

    use rand_core::{SeedableRng, TryRng};

    use super::{Seed, Stream};

    impl TryRng for Stream {
        type Error = Infallible;

        fn try_next_u32(&mut self) -> Result<u32, Infallible> {
            Ok((self.next_u64() >> 32) as u32)
        }

        fn try_next_u64(&mut self) -> Result<u64, Infallible> {
            Ok(self.next_u64())
        }

        fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Infallible> {
            for chunk in dst.chunks_mut(8) {
                let bytes = self.next_u64().to_le_bytes();
                chunk.copy_from_slice(&bytes[..chunk.len()]);
            }
            Ok(())
        }
    }

    impl SeedableRng for Stream {
        type Seed = [u8; 8];

        fn from_seed(seed: [u8; 8]) -> Self {
            Self::seeded(Seed(u64::from_le_bytes(seed)))
        }

        fn seed_from_u64(state: u64) -> Self {
            Self::seeded(Seed(state))
        }
    }
}

/// How often each of `n` units is drawn in one resample of `n` with
/// replacement, as one count per unit in index order.
#[must_use]
pub fn resample_counts(n: usize, seed: Seed) -> Vec<u32> {
    let mut stream = Stream::seeded(seed);
    let mut counts = vec![0u32; n];
    for _ in 0..n {
        counts[stream.below(n)] += 1;
    }
    counts
}

/// Bayesian bootstrap weights: `n` draws of `Exp(1)` scaled to sum to `n`,
/// which is Dirichlet(1, ..., 1) scaled to mean 1.
///
/// The variates are summed in index order into a plain `f64`. `out` is
/// cleared first, so a replicate loop can reuse one buffer.
pub fn dirichlet_weights(n: usize, seed: Seed, out: &mut Vec<f64>) {
    out.clear();
    out.resize(n, 0.0);
    Stream::seeded(seed).fill_exp1(out);
    let mut sum = 0.0;
    for &variate in out.iter() {
        sum += variate;
    }
    let scale = weight_scale(n, sum);
    for weight in out.iter_mut() {
        *weight *= scale;
    }
}

/// The factor [`dirichlet_weights`] multiplies its variates by: `n` divided by
/// the sum of the `n` `Exp(1)` variates of the stream seeded with `seed`,
/// summed in index order, or 1 when that sum is not positive.
///
/// The weight of unit `i` is the `i`-th variate times this scale, so a
/// caller that needs only the scale, or draws the variates itself, does not
/// store the weights.
#[must_use]
pub fn dirichlet_scale(n: usize, seed: Seed) -> f64 {
    let mut stream = Stream::seeded(seed);
    let mut run = [0.0; 256];
    let mut sum = 0.0;
    for start in (0..n).step_by(run.len()) {
        let run = &mut run[..(n - start).min(256)];
        stream.fill_exp1(run);
        for &variate in run.iter() {
            sum += variate;
        }
    }
    weight_scale(n, sum)
}

fn weight_scale(n: usize, sum: f64) -> f64 {
    if sum > 0.0 { n as f64 / sum } else { 1.0 }
}

/// $\sum_i s_i v_i$ over the values $v_i$ with independent signs
/// $s_i = \pm 1$, the draw of a Rademacher multiplier bootstrap.
///
/// Each output of `stream` gives the signs of 64 values, from the lowest bit
/// up; a set bit is $+1$.
pub fn rademacher_sum(values: &[f64], stream: &mut Stream) -> f64 {
    let [sum] = rademacher_sums(values, std::array::from_mut(stream));
    sum
}

/// [`rademacher_sum`] for `L` streams over the same values at once. Lane `l`
/// returns what `rademacher_sum(values, &mut streams[l])` returns and leaves
/// `streams[l]` where it leaves it, bit for bit: each lane adds the same
/// values in the same order, and a clear sign bit flips the sign of the value,
/// which is what negation does. The lanes are those of
/// `epistat_kernels::signs::lane_sums`, run with the CPU's vector instructions.
pub fn rademacher_sums<const L: usize>(values: &[f64], streams: &mut [Stream; L]) -> [f64; L] {
    epistat_kernels::signs::lane_sums(
        values,
        #[inline(always)]
        || std::array::from_fn(|lane| streams[lane].next_u64()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::Seed;

    #[cfg(feature = "rand")]
    #[test]
    fn the_rand_core_view_is_the_same_stream() {
        use rand_core::{Rng, SeedableRng};
        let mut via_rand = Stream::seed_from_u64(5);
        let mut direct = Stream::seeded(Seed(5));
        assert_eq!(Rng::next_u64(&mut via_rand), direct.next_u64());
        assert_eq!(
            Rng::next_u32(&mut via_rand),
            u32::try_from(direct.next_u64() >> 32).unwrap()
        );
        let mut bytes = [0u8; 12];
        via_rand.fill_bytes(&mut bytes);
        let first = direct.next_u64().to_le_bytes();
        let second = direct.next_u64().to_le_bytes();
        assert_eq!(&bytes[..8], &first);
        assert_eq!(&bytes[8..], &second[..4]);
    }

    #[test]
    fn seed_zero_gives_the_published_outputs() {
        let mut stream = Stream::seeded(Seed(0));
        let first: Vec<u64> = (0..4).map(|_| stream.next_u64()).collect();
        assert_eq!(
            first,
            [
                0xE220_A839_7B1D_CDAF,
                0x6E78_9E6A_A1B9_65F4,
                0x06C4_5D18_8009_454F,
                0xF88B_B8A8_724C_81EC,
            ]
        );
    }

    #[test]
    fn the_python_reference_in_the_docs_gives_these_values() {
        assert_eq!(Stream::seeded(Seed(0)).next_u64(), 0xE220_A839_7B1D_CDAF);
        assert_eq!(
            Stream::seeded(Seed(0)).uniform().to_bits(),
            0.883_310_808_213_642_6_f64.to_bits()
        );
        assert_eq!(replicate_seed(Seed(1), 2), Seed(0xF893_A2EE_FB32_555E));
    }

    #[test]
    fn derive_folds_the_replicate_seed_over_the_path() {
        const AT_COMPILE_TIME: Seed = derive(Seed(1), &[2]);
        assert_eq!(derive(Seed(7), &[]), Seed(7));
        assert_eq!(derive(Seed(7), &[3]), replicate_seed(Seed(7), 3));
        assert_eq!(
            derive(Seed(7), &[3, 11]),
            replicate_seed(replicate_seed(Seed(7), 3), 11)
        );
        assert_eq!(AT_COMPILE_TIME, Seed(0xF893_A2EE_FB32_555E));
    }

    #[test]
    fn replicate_seeds_are_the_seeds_of_each_replicate() {
        let seeds = replicate_seeds(Bootstrap::new(5, Seed(42)));
        assert_eq!(seeds.len(), 5);
        for (r, &seed) in seeds.iter().enumerate() {
            assert_eq!(seed, replicate_seed(Seed(42), r as u64));
        }
        assert_eq!(
            replicate_seeds(Bootstrap::new(0, Seed(42))),
            Vec::<Seed>::new()
        );
    }

    #[test]
    fn the_id_hash_starts_from_fnv1a() {
        // FNV-1a of "" and of "a" are the published test vectors.
        assert_eq!(
            seeded_id_hash(b"", Seed(0)),
            splitmix64(0xCBF2_9CE4_8422_2325)
        );
        assert_eq!(
            seeded_id_hash(b"a", Seed(0)),
            splitmix64(0xAF63_DC4C_8601_EC8C)
        );
        assert_ne!(seeded_id_hash(b"a", Seed(1)), seeded_id_hash(b"a", Seed(2)));
    }

    #[test]
    fn uniform_and_below_stay_in_range() {
        let mut stream = Stream::seeded(Seed(1));
        let mut seen = [false; 7];
        for _ in 0..10_000 {
            assert!((0.0..1.0).contains(&stream.uniform()));
            seen[stream.below(7)] = true;
        }
        assert!(seen.iter().all(|&hit| hit));
        assert_eq!(stream.below(0), 0);
    }

    #[test]
    fn shuffle_permutes() {
        let mut items: Vec<usize> = (0..64).collect();
        Stream::seeded(Seed(99)).shuffle(&mut items);
        let mut sorted = items.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..64).collect::<Vec<_>>());
        assert_ne!(items, sorted);
    }

    #[test]
    fn choice_of_nothing_is_none() {
        assert_eq!(Stream::seeded(Seed(3)).choice::<u8>(&[]), None);
        assert_eq!(Stream::seeded(Seed(3)).choice(&[5]), Some(&5));
    }

    #[test]
    fn resample_counts_add_up() {
        let counts = resample_counts(1_000, Seed(4));
        assert_eq!(counts.iter().sum::<u32>(), 1_000);
        assert_eq!(resample_counts(0, Seed(4)), Vec::<u32>::new());
    }

    #[test]
    fn dirichlet_weights_have_mean_one() {
        let mut weights = vec![9.0];
        dirichlet_weights(500, Seed(11), &mut weights);
        assert_eq!(weights.len(), 500);
        assert!(weights.iter().all(|&w| w > 0.0 && w.is_finite()));
        assert!((weights.iter().sum::<f64>() - 500.0).abs() < 1e-9);
        dirichlet_weights(0, Seed(11), &mut weights);
        assert_eq!(weights, Vec::<f64>::new());
    }

    #[test]
    fn rademacher_signs_come_from_the_bits() {
        let values = vec![1.0; 70];
        let mut stream = Stream::seeded(Seed(8));
        let sum = rademacher_sum(&values, &mut stream);

        let mut reference = Stream::seeded(Seed(8));
        let first = reference.next_u64();
        let second = reference.next_u64() & ((1 << 6) - 1);
        let plus = first.count_ones() + second.count_ones();
        assert_eq!(
            sum.to_bits(),
            (f64::from(plus) - f64::from(70 - plus)).to_bits()
        );
        assert_eq!(stream, reference);
    }

    /// Equal bits, or both NaN: the sign of a NaN produced by arithmetic is
    /// not specified and differs between x86 and ARM.
    fn same(a: f64, b: f64) -> bool {
        a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
    }

    /// The sum with a branch on each bit, negating the value for a clear bit.
    fn reference_sum(values: &[f64], stream: &mut Stream) -> f64 {
        let mut sum = 0.0;
        for chunk in values.chunks(64) {
            let mut bits = stream.next_u64();
            for &value in chunk {
                sum += if bits & 1 == 1 { value } else { -value };
                bits >>= 1;
            }
        }
        sum
    }

    #[test]
    fn lanes_equal_the_single_stream_draw() {
        let specials = [f64::NAN, -0.0, 0.0, f64::INFINITY, -f64::INFINITY, 1e308];
        for n in [0usize, 1, 7, 63, 64, 65, 127, 128, 130, 1000] {
            let values: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 17 == 5 {
                        specials[i % specials.len()]
                    } else {
                        math::sin(i as f64 * 0.37) * 1e-3 * (1.0 + i as f64)
                    }
                })
                .collect();
            let mut lanes: [Stream; 8] =
                std::array::from_fn(|l| Stream::seeded(replicate_seed(Seed(9), l as u64)));
            let mut singles = lanes.clone();
            let mut references = lanes.clone();
            let got = rademacher_sums(&values, &mut lanes);
            for l in 0..8 {
                let want = reference_sum(&values, &mut references[l]);
                assert!(same(got[l], want), "n = {n}, lane {l}");
                assert!(same(rademacher_sum(&values, &mut singles[l]), want));
                assert_eq!(lanes[l], references[l]);
                assert_eq!(singles[l], references[l]);
            }
            let mut four: [Stream; 4] =
                std::array::from_fn(|l| Stream::seeded(Seed(l as u64 + 100)));
            let mut ref_four = four.clone();
            let got = rademacher_sums(&values, &mut four);
            for l in 0..4 {
                let want = reference_sum(&values, &mut ref_four[l]);
                assert!(same(got[l], want));
            }
        }
    }
}

/// The names a first program uses, for `use epistat_rng::prelude::*;`.
///
/// ```
/// use epistat_rng::prelude::*;
///
/// let mut stream = Stream::seeded(Seed(7));
/// let mut items = [1, 2, 3, 4, 5];
/// stream.shuffle(&mut items);
/// items.sort_unstable();
/// assert_eq!(items, [1, 2, 3, 4, 5]);
/// ```
pub mod prelude {
    pub use crate::{
        Stream, derive, dirichlet_weights, rademacher_sum, rademacher_sums, replicate_seed,
        replicate_seeds, resample_counts, seeded_id_hash, splitmix64,
    };
    pub use epistat_core::prelude::*;
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
