//! The calls two downstream register studies make into this crate, pinned to
//! their bits.
//!
//! Each case makes the studies' calls with the arguments they pass: the
//! compatibility approximations of the normal distribution with the studies'
//! clamping, the accurate normal quantile, the
//! chi-square tail, the rounded-rank quantile, weighted moments and the two
//! exact sums. Standardisation and the Kitagawa decomposition are pinned in
//! epistat-epi, where they live. A change
//! that moves a hash moves a protected study, so a port of these calls to new
//! paths must reproduce every hash.
//!
//! The hashes were recorded on aarch64 macOS and are asserted only there.
//! Elsewhere the test computes them and, when `EPISTAT_HASH_OUT` is set,
//! appends them to that file. Print them with
//! `STUDY_PATH_PRINT=1 cargo test --test it study_path:: -- --nocapture`.
use epistat_core::CaseWeights;
use epistat_kernels::math;
use epistat_stats::dist::{chi_square, normal};
use epistat_stats::{compat, sum, weighted};
use epistat_testkit::{Fingerprint, SplitMix64};

/// A fingerprint that hashes NaN and `None` alike, so a value that becomes
/// `Option` without changing leaves the hash alone.
struct Hash(Fingerprint);

impl Hash {
    fn new() -> Self {
        Self(Fingerprint::new())
    }

    fn o(&mut self, value: Option<f64>) {
        let value = value.filter(|v| !v.is_nan());
        self.0 = std::mem::take(&mut self.0).option_f64(value);
    }

    fn f(&mut self, value: f64) {
        self.o(Some(value));
    }

    fn finish(&self) -> u64 {
        self.0.finish()
    }
}

/// Probabilities across the range, the extremes the studies clamp to and a
/// dense grid inside.
fn probabilities() -> Vec<f64> {
    let mut p = vec![0.0, f64::MIN_POSITIVE, 1e-300, 1e-12, 1e-6, 0.025, 0.5];
    p.extend((1..1_000).map(|i| f64::from(i) / 1_000.0));
    p.extend([0.975, 1.0 - 1e-6, 1.0 - 1e-12, 1.0 - f64::EPSILON, 1.0]);
    p
}

/// Positive costs with about a third zeros and weights, shaped like a slice
/// of the cost study's data.
struct Slice {
    cost: Vec<f64>,
    weight: Vec<f64>,
}

/// The number of strata the generator draws, as epistat-epi's study-path test
/// does, so that both tests read the same stream.
const N_STRATA: u64 = 12;

fn slice() -> Slice {
    let mut stream = SplitMix64::new(20_261_126);
    let n = 5_000;
    let mut slice = Slice {
        cost: Vec::with_capacity(n),
        weight: Vec::with_capacity(n),
    };
    for _ in 0..n {
        let zero = stream.unit() < 0.35;
        let cost = if zero {
            0.0
        } else {
            math::exp(8.0 + stream.uniform(-1.5, 2.5))
        };
        slice.cost.push(cost);
        slice
            .weight
            .push(0.25 * f64::from(1 + u32::try_from(stream.below(4)).expect("small")));
        // The stratum and the exposure, drawn and not used here.
        stream.below(N_STRATA);
        stream.unit();
    }
    slice
}

fn cases() -> Vec<(&'static str, u64)> {
    let mut out = Vec::new();
    let p = probabilities();

    // The normal distribution function, erf and the inverse normal.
    let mut h = Hash::new();
    for i in -4_000..=4_000 {
        let x = f64::from(i) / 500.0;
        h.f(compat::cdf_as26(x));
        h.f(compat::erf_as26(x));
    }
    for &p in &p {
        h.f(compat::quantile_acklam(
            p.clamp(f64::MIN_POSITIVE, 1.0 - f64::EPSILON),
        ));
    }
    out.push(("normal_compat", h.finish()));

    // The normal quantile and the chi-square tail.
    let mut h = Hash::new();
    for &p in &p {
        h.f(normal::quantile(p));
    }
    for df in 1..=12 {
        for i in 0..=400 {
            h.f(chi_square::sf(f64::from(i) / 10.0, f64::from(df)));
        }
    }
    out.push(("normal_quantile_chi_square_sf", h.finish()));

    // The quantile of a sorted sample.
    let data = slice();
    let mut sorted = data.cost.clone();
    sorted.sort_by(f64::total_cmp);
    let mut h = Hash::new();
    for &p in &p {
        h.o(compat::rounded_rank(&sorted, p.clamp(0.0, 1.0)));
    }
    out.push(("rounded_rank", h.finish()));

    // The weighted mean and variance.
    let mut h = Hash::new();
    // Prior weights, the studies' kind; a refusal hashes as no value.
    let all = CaseWeights::new(&data.weight).expect("positive weights");
    let first = CaseWeights::new(&data.weight[..1]).expect("a positive weight");
    for (weights, one) in [(None, None), (Some(all), Some(first))] {
        h.o(weighted::try_mean(&data.cost, weights).ok());
        h.o(weighted::try_variance(&data.cost, weights).ok());
        h.o(weighted::try_mean(&data.cost[..1], one).ok());
        h.o(weighted::try_variance(&data.cost[..1], one).ok());
    }
    h.f(f64::from(weighted::WEIGHTED_DECIMAL_PLACES));
    out.push(("weighted_moments", h.finish()));

    // The compensated and the exact float sums.
    let mut h = Hash::new();
    for chunk in data.cost.chunks(97) {
        h.f(sum::compensated(chunk.iter().copied()));
        h.f(sum::exact(chunk.iter().copied()));
    }
    let wide = [1e16, 1.0, -1e16, 3.0, 1e-3, -2.5e15, 2.5e15];
    h.f(sum::compensated(wide));
    h.f(sum::exact(wide));
    out.push(("sums", h.finish()));
    out
}

const GOLDEN: &[(&str, u64)] = &[
    ("normal_compat", 0xe56f_cc5e_b5a8_cf1f),
    ("normal_quantile_chi_square_sf", 0x1389_f9cd_138a_ac97),
    ("rounded_rank", 0xa822_9567_b4df_a6f7),
    ("weighted_moments", 0x43b3_eae4_9d1c_c391),
    ("sums", 0xd236_98d2_f484_6ab8),
];

#[test]
fn study_paths_are_bit_identical_to_the_recorded_hashes() {
    let current = cases();
    for (name, hash) in &current {
        epistat_testkit::hash_out(name, *hash);
    }
    if std::env::var_os("STUDY_PATH_PRINT").is_some() {
        for (name, hash) in &current {
            println!(
                "    (\"{name}\", 0x{:04x}_{:04x}_{:04x}_{:04x}),",
                hash >> 48,
                (hash >> 32) & 0xffff,
                (hash >> 16) & 0xffff,
                hash & 0xffff
            );
        }
    }
    if epistat_testkit::RECORDED_PLATFORM {
        assert_eq!(current.as_slice(), GOLDEN);
    }
}
