//! A typology fit at register size: sticky Markov sequences of `L` yearly
//! states in an alphabet of `A`, `N` people, `k = 6` and 10 restarts.
//!
//! Run with `cargo bench --bench typology`. Settings, all optional: `N`
//! (default 1,000,000), `L` (15), `A` (6), `STAY` (the percent chance of
//! keeping the state from one year to the next, 85), `DIST` (`dh` for dynamic
//! Hamming, `ham` for Hamming, `om` for optimal matching; default `dh`) and
//! `RUNS` (3). Prints the wall time of each fit and their median.

use std::time::Instant;

use epistat_core::Seed;
use epistat_sequences::{Distance, KMedoids, SequenceSet, fit_typology};

fn setting(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let n = setting("N", 1_000_000);
    let length = setting("L", 15);
    let alphabet = setting("A", 6);
    let stay = setting("STAY", 85);
    let runs = setting("RUNS", 3);
    let which = std::env::var("DIST").unwrap_or_else(|_| "dh".into());
    let mut state = 7_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(state >> 33).expect("a 31-bit draw")
    };
    let mut encoded = Vec::with_capacity(n * length);
    for _ in 0..n {
        let mut symbol = next() % alphabet;
        for _ in 0..length {
            if next() % 100 >= stay {
                symbol = next() % alphabet;
            }
            encoded.push(u8::try_from(symbol).expect("an alphabet of at most 256"));
        }
    }
    let weights = vec![1.0; n];
    let panel = SequenceSet::builder(&encoded)
        .length(length)
        .alphabet(alphabet)
        .build()
        .expect("a valid panel");
    let distance = match which.as_str() {
        "ham" => Distance::Hamming,
        "om" => Distance::optimal_matching(),
        _ => Distance::dynamic_hamming(),
    };
    let settings = KMedoids::new(distance, 6).restarts(10);
    println!("{which}: n {n}, length {length}, alphabet {alphabet}, stay {stay}");
    let mut times = Vec::new();
    for run in 0..runs {
        let start = Instant::now();
        let fit = fit_typology(&panel, &weights, &settings, Seed(11)).expect("a fit");
        let elapsed = start.elapsed().as_secs_f64();
        println!(
            "run {run}: wall {elapsed:.3} s, objective {}, iterations {}, silhouette {:?}",
            fit.attempt.objective,
            fit.attempt.iterations(),
            fit.silhouette
        );
        times.push(elapsed);
    }
    times.sort_by(f64::total_cmp);
    println!("median wall {:.3} s", times[times.len() / 2]);
}
