//! Numerical kernels for the epistat crates that give the same bits on every
//! CPU, instruction set and thread count, vectorised where that pays.
//!
//! The kernels are the inner loops and elementary functions that the
//! estimators are built on: sums and dot products, triangular and rank-one
//! matrix updates, and `exp`, `ln` and their relatives. The platform's maths
//! library differs between systems in the last bits of `exp` and `ln`; those
//! here do not, so a fit gives the same numbers on a laptop and a server.
//! Smoothing kernels for density estimates are `KernelDensity` in
//! epistat-stats.
//!
//! A kernel over many values is compiled once per instruction set that
//! [`fearless_simd`] knows (the scalar fallback, SSE2, SSE4.2, AVX2 with FMA,
//! AVX-512, and NEON on aarch64), and the best one the CPU has runs, so a
//! build for plain x86-64 still uses AVX2 where the CPU has it. A function of
//! one value, such as [`math::exp`], is scalar code with the same bits as the
//! slice form. No kernel starts threads, so a caller that splits its work into
//! fixed blocks gets the same bits from any number of threads.
//!
//! | module | kernels |
//! |---|---|
//! | [`lanes`] | sums, sums of a map and dot products over eight fixed lanes, and $A^\top x$ column by column |
//! | [`math`] | `exp`, `ln`, `ln_1p`, `exp_m1`, `log1p_exp`, `expit`, `pow` and the sine and cosine of an angle in turns, over a slice or one value; the trigonometric and hyperbolic functions, `log2`, `log10` and `hypot` from a pinned `libm`, and `powi`, one value at a time |
//! | [`finite`] | the position of the first value that is not finite, or fails a test |
//! | [`signs`] | sums of values with signs from random bits, one lane per replicate |
//! | [`tiles`] | the panel solve and trailing update of a tiled Cholesky factorisation |
//! | [`rank_one`] | $\sum_i c_i x_i$ and the lower triangle of $\sum_i c_i x_i x_i^\top$ over a run of rows |
//! | [`triangular`] | a lower-triangular matrix times many vectors, each entry a chain of fused multiply-adds |
//!
//! # The same bits at every level
//!
//! Every kernel fixes its logical lane width in the source, never the width
//! of the hardware's registers, so a sum is split into the same lanes and
//! folded in the same order at every level. No multiply is fused with an
//! addition unless the kernel's documentation says so, and then only through
//! an operation that rounds once at every level (`mul_add_precise`). The
//! functions of [`math`] are written in plain IEEE operations, with no call
//! to the platform's library and no fused multiply-add, and evaluated on one
//! value or on eight lanes with the same result. Each kernel's tests run it
//! at every level the CPU has, through `levels` (feature `test-levels`), and
//! compare the bits.
//!
//! # How a level is chosen
//!
//! A public kernel reads the CPU's level at its entry with [`level`], which is
//! detected once per process and cached, and runs its body compiled for that
//! level. The body is one generic function marked `#[inline(always)]`, so the
//! whole loop nest is compiled for the level; every function it calls is
//! `#[inline(always)]` as well, or it would be compiled for the baseline. A
//! caller that runs work on the rayon pool chooses the level inside each
//! task, since a closure on the pool does not inherit the instruction set of
//! its caller. A kernel on a few values runs its body without a choice, since
//! the choice would cost more than it saves; that body is the same code, so
//! the bits are the same.
//!
//! For each kernel there is a hidden twin whose name ends in `_at`, such as
//! `lanes::sum_map_at` for [`lanes::sum_map`], which takes the level as its
//! first argument. It is for tests: a caller uses the kernel.
//!
//! [`run`] compiles a closure for a level, for a crate whose loop is plain
//! Rust that needs no vector type of its own, such as eight lanes held in an
//! array. The closure and what it calls must be `#[inline(always)]`.

#![expect(
    clippy::inline_always,
    reason = "a function that a dispatched body calls is compiled for the baseline unless it is inlined into the body"
)]

pub mod finite;
pub mod lanes;
pub mod math;
pub mod rank_one;
pub mod signs;
pub mod tiles;
pub mod triangular;

pub use fearless_simd::Level;

/// The best level this CPU runs, detected on the first call and cached.
#[must_use]
#[inline]
pub fn level() -> Level {
    Level::new()
}

/// `body()` compiled for `level`.
///
/// A plain-Rust loop in `body` is compiled with the instruction set of
/// `level`, so eight `f64` lanes held in an array become two AVX2 registers
/// at that level. The bits are those of `body` at any level, as long as it
/// fixes its lane width and never fuses a multiply with an addition, which
/// plain Rust does not do. Mark the closure, and every function it calls,
/// `#[inline(always)]`:
///
/// ```
/// let x = [1.0_f64, 2.0, 3.0];
/// let total = epistat_kernels::run(
///     epistat_kernels::level(),
///     #[inline(always)]
///     || x.iter().fold(0.0, |s, v| s + v),
/// );
/// assert_eq!(total, 6.0);
/// ```
#[inline(always)]
pub fn run<R>(level: Level, body: impl FnOnce() -> R) -> R {
    fearless_simd::dispatch!(level, _simd => body())
}

/// The scalar fallback and every level this CPU runs, lowest first: on x86
/// SSE2, SSE4.2, AVX2 and AVX-512 as far as the CPU goes, on aarch64 NEON.
/// A kernel's test runs it at each of them and compares the bits.
#[cfg(any(test, feature = "test-levels"))]
#[must_use]
pub fn levels() -> Vec<Level> {
    let mut out = vec![Level::fallback()];
    let best = Level::new();
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        out.extend(best.as_sse2().map(Level::Sse2));
        out.extend(best.as_sse4_2().map(Level::Sse4_2));
        out.extend(best.as_avx2().map(Level::Avx2));
        out.extend(best.as_avx512().map(Level::Avx512));
    }
    #[cfg(target_arch = "aarch64")]
    out.extend(best.as_neon().map(Level::Neon));
    out
}

/// `kernel(level)` at every level of [`levels`], asserting that each gives
/// what the fallback gives, which is returned. Compare bit patterns, such as
/// `f64::to_bits`, rather than floats, so that a NaN or a signed zero counts.
///
/// # Panics
///
/// When two levels differ, naming the level.
#[cfg(any(test, feature = "test-levels"))]
pub fn same_at_every_level<T: PartialEq + core::fmt::Debug>(kernel: impl Fn(Level) -> T) -> T {
    let mut all = levels().into_iter();
    let first = all.next().expect("the fallback level");
    let want = kernel(first);
    for level in all {
        assert_eq!(kernel(level), want, "at {level:?}");
    }
    want
}
