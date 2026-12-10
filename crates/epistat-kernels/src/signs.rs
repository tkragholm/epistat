//! Sums of values with signs $\pm 1$ taken from random bits, the inner loop
//! of the Rademacher multiplier bootstrap.
//!
//! Bit $i \bmod 64$ of word $\lfloor i/64 \rfloor$ gives the sign of value
//! $i$, counted from 0: a set bit is $+1$ and a clear bit $-1$. The sign is applied by flipping the value's sign
//! bit, which for every value other than NaN is what multiplying it by `-1.0`
//! gives, so these sums have the bits of the same sums written with a vector
//! of signs, and no branch on the random bit.

use crate::Level;

/// The length from which a sum chooses its level.
const DISPATCH_FROM: usize = 128;

/// `value` with its sign flipped when `bit` is clear.
#[inline(always)]
fn signed(value: f64, bit: u64) -> f64 {
    f64::from_bits(value.to_bits() ^ ((!bit & 1) << 63))
}

#[inline(always)]
fn lane_sums_body<const L: usize>(
    values: &[f64],
    words: &mut impl FnMut() -> [u64; L],
) -> [f64; L] {
    let mut sum = [0.0_f64; L];
    for chunk in values.chunks(64) {
        let mut bits = words();
        for &value in chunk {
            for lane in 0..L {
                sum[lane] += signed(value, bits[lane]);
                bits[lane] >>= 1;
            }
        }
    }
    sum
}

/// `L` signed sums of the same values side by side, one per lane, each in the
/// order of the values: lane $l$ is $\sum_i s_{li} v_i$ for the values $v_i$
/// and the signs $s_{li}$ of lane $l$. `words()` is called once for each block
/// of 64 values, in order, and returns one word of signs per lane, so lane $l$
/// of the result is what a sequential loop over the values gives with the
/// signs of word $l$ of every call.
///
/// This is the draw of `L` replicates of a multiplier bootstrap, each with its
/// own stream of words:
///
/// ```
/// let values = [0.5, -1.0, 2.0];
/// // Lane 0 has every sign +1, lane 1 every sign -1.
/// let sums = epistat_kernels::signs::lane_sums(&values, || [u64::MAX, 0]);
/// assert_eq!(sums, [1.5, -1.5]);
/// ```
#[inline]
pub fn lane_sums<const L: usize>(values: &[f64], words: impl FnMut() -> [u64; L]) -> [f64; L] {
    lane_sums_at(crate::level(), values, words)
}

#[doc(hidden)]
#[inline]
pub fn lane_sums_at<const L: usize>(
    level: Level,
    values: &[f64],
    mut words: impl FnMut() -> [u64; L],
) -> [f64; L] {
    if values.len() < DISPATCH_FROM {
        return lane_sums_body(values, &mut words);
    }
    fearless_simd::dispatch!(level, _simd => lane_sums_body(values, &mut words))
}

#[inline(always)]
fn signed_dot_body(values: &[f64], words: &[u64]) -> f64 {
    let mut lanes = [0.0_f64; 8];
    let mut tail = 0.0;
    for (block, &word) in values.chunks(64).zip(words) {
        let (eights, rest) = block.as_chunks::<8>();
        let mut bits = word;
        for eight in eights {
            for (l, lane) in lanes.iter_mut().enumerate() {
                *lane += signed(eight[l], bits >> l);
            }
            bits >>= 8;
        }
        for &value in rest {
            tail += signed(value, bits);
            bits >>= 1;
        }
    }
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
        + tail
}

/// $\sum_i s_i v_i$ for the values $v_i$ and the signs $s_i$ of `words`, in
/// the eight-lane order of [`lanes::dot`](crate::lanes::dot): it has the
/// bits of `lanes::dot(values, signs)` with `signs[i]` `1.0` or `-1.0` by bit
/// $i$, for values that are not NaN. One draw of words serves any number of
/// columns of values, so a replicate's signs are drawn once and read by bit.
///
/// # Panics
///
/// Panics when `words` has fewer than `values.len().div_ceil(64)` words.
#[must_use]
#[inline]
pub fn signed_dot(values: &[f64], words: &[u64]) -> f64 {
    signed_dot_at(crate::level(), values, words)
}

#[doc(hidden)]
#[must_use]
#[inline]
pub fn signed_dot_at(level: Level, values: &[f64], words: &[u64]) -> f64 {
    assert!(
        words.len() >= values.len().div_ceil(64),
        "fewer words than blocks of 64 values"
    );
    if values.len() < DISPATCH_FROM {
        return signed_dot_body(values, words);
    }
    fearless_simd::dispatch!(level, _simd => signed_dot_body(values, words))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::same_at_every_level;

    fn words(n: usize, seed: u64) -> Vec<u64> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            })
            .collect()
    }

    fn values(n: usize) -> Vec<f64> {
        (0..n)
            .map(|i| ((i * 2_654_435_761) % 1_000_003) as f64 / 997.0 - 500.0)
            .collect()
    }

    /// The signs as a vector of $\pm 1$ and the eight-lane dot over them.
    fn reference_dot(values: &[f64], words: &[u64]) -> f64 {
        let signs: Vec<f64> = (0..values.len())
            .map(|i| {
                if (words[i / 64] >> (i % 64)) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        crate::lanes::dot(values, &signs)
    }

    const SIZES: [usize; 11] = [0, 1, 7, 8, 63, 64, 65, 127, 200, 1_000, 10_007];

    #[test]
    fn the_signed_dot_has_the_bits_of_the_dot_with_a_sign_vector() {
        for n in SIZES {
            let mut x = values(n);
            if n > 10 {
                x[3] = 0.0;
                x[5] = -0.0;
                x[9] = f64::INFINITY;
                x[n - 1] = -0.0;
            }
            let w = words(n.div_ceil(64), 7);
            let got = same_at_every_level(|level| signed_dot_at(level, &x, &w).to_bits());
            assert_eq!(got, reference_dot(&x, &w).to_bits(), "n = {n}");
        }
    }

    #[test]
    fn lane_l_is_the_sequential_signed_sum_of_its_words() {
        for n in SIZES {
            let x = values(n);
            let blocks = n.div_ceil(64);
            let w: Vec<Vec<u64>> = (0..8).map(|l| words(blocks, 100 + l)).collect();
            let got = same_at_every_level(|level| {
                let mut next = 0;
                lane_sums_at(level, &x, || {
                    let out: [u64; 8] = std::array::from_fn(|l| w[l][next]);
                    next += 1;
                    out
                })
                .map(f64::to_bits)
            });
            for (l, &bits) in got.iter().enumerate() {
                let mut want = 0.0;
                for (i, &v) in x.iter().enumerate() {
                    want += if (w[l][i / 64] >> (i % 64)) & 1 == 1 {
                        v
                    } else {
                        -v
                    };
                }
                assert_eq!(bits, want.to_bits(), "n = {n}, lane {l}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "fewer words")]
    fn too_few_words_panic() {
        let _ = signed_dot(&[1.0; 65], &[0]);
    }
}
