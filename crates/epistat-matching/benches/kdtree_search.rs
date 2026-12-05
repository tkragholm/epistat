//! The k-d tree's searches: nearest-neighbour matching without replacement,
//! one query per eight points with each query's nearest point removed, by
//! the Euclidean distance and by weighted squares, and the points within a
//! radius. Points and queries have coordinates that are sums of three
//! uniform draws, as in the timing behind `worth_a_tree`. The tree is built
//! once outside the timing; each search runs on a copy of its live flags.

use criterion::{Criterion, criterion_group, criterion_main};
use epistat_matching::BenchmarkTree;

/// Values that are sums of three uniform draws on [0, 1), from a fixed seed.
fn points(count: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    (0..count)
        .map(|_| uniform() + uniform() + uniform())
        .collect()
}

fn bench_searches(criterion: &mut Criterion) {
    let n = 100_000;
    let mut group = criterion.benchmark_group("kdtree_search");
    group.sample_size(20);
    for d in [2_usize, 5, 8] {
        let tree = BenchmarkTree::new(d, &points(n * d, 7));
        let queries = points(n / 8 * d, 11);
        let weights: Vec<f64> = (0..d).map(|j| 1.0 + 0.25 * j as f64).collect();
        group.bench_function(format!("euclidean_k1_d{d}"), |b| {
            b.iter(|| tree.match_all(&queries, 1, None));
        });
        group.bench_function(format!("weighted_k1_d{d}"), |b| {
            b.iter(|| tree.match_all(&queries, 1, Some(&weights)));
        });
        group.bench_function(format!("euclidean_k4_d{d}"), |b| {
            b.iter(|| tree.match_all(&queries, 4, None));
        });
        let few = &queries[..n / 80 * d];
        group.bench_function(format!("within_d{d}"), |b| {
            b.iter(|| tree.within_all(few, 0.1));
        });
    }
    group.finish();
}

criterion_group!(benches, bench_searches);
criterion_main!(benches);
