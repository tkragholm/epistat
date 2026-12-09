//! The k-means++ seeding of the k-medoids fit.

use epistat_core::{FitPolicy, Seed};
use epistat_rng::{GAMMA, Stream};
use epistat_sequences::positionwise::kmedoids;
use epistat_sequences::{Restarts, SequenceSet};

/// A stream seeded with `-GAMMA` starts at `mix64(0) = 0`, so its first
/// uniform is exactly 0. The draw of the second medoid then reaches the
/// running total 0 at the first medoid, whose score is 0, and must pass over
/// it: drawn twice, one cluster would be empty and the objective 9.
#[test]
fn a_uniform_of_zero_does_not_draw_a_medoid_again() {
    let seed = Seed(0u64.wrapping_sub(GAMMA));
    assert_eq!(Stream::seeded(seed).uniform().to_bits(), 0.0f64.to_bits());
    let encoded = [0u8, 0, 0, 0, 0, 0, 0, 1, 2, 2, 2, 2, 2, 2, 1, 2];
    let set = SequenceSet::builder(&encoded)
        .length(4)
        .alphabet(3)
        .build()
        .unwrap();
    let restarts = Restarts::from_seeds(vec![seed]).unwrap();
    let fit = kmedoids(&set, &[1.0; 4], 2, &restarts, 50, FitPolicy::strict()).unwrap();
    assert_ne!(fit.medoids[0], fit.medoids[1]);
    assert_eq!(fit.labels[0], fit.labels[1]);
    assert_eq!(fit.labels[2], fit.labels[3]);
    assert_ne!(fit.labels[0], fit.labels[2]);
    assert_eq!(fit.objective.to_bits(), 2.0f64.to_bits());
}
