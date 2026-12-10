//! The solver counts in the summaries and the diagnostics of the optimisation
//! surface: a deterministic call reports the same counts each time.

use crate::calls;
use crate::calls::{HonestOptions, JointPathOptions};
use epistat_core::{Bootstrap, Covariance, EventStudy, Seed};
use epistat_honestdid::honest::JointCalibration;
use epistat_honestdid::honest::{Directions, Grid, Restriction, Surface, Target};

#[test]
fn counts_are_reported_and_repeat() {
    let covariance: Vec<f64> = (0..25)
        .map(|i| if i / 5 == i % 5 { 0.04 } else { 0.005 })
        .collect();
    let study = EventStudy::new(
        vec![0.02, -0.01, 0.03, 0.5, 0.7],
        Covariance::from_values(5, &covariance).expect("covariance"),
        vec![-4, -3, -2, 0, 1],
        -1,
    )
    .expect("event study");
    let restriction = Restriction::Smoothness {
        m: Grid::Values(vec![0.05]),
    };
    let summarize = || {
        calls::summarize(
            &study,
            &Target::Weights(vec![1.0, 0.0]),
            &restriction,
            &HonestOptions {
                least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
                ..HonestOptions::default()
            },
        )
        .expect("smoothness summary")
    };
    let summary = summarize();
    assert_eq!(summary.rows().len(), 1);
    assert_eq!(
        summary.solver(),
        summarize().solver(),
        "the counts of a deterministic call repeat"
    );

    let options = JointPathOptions {
        directions: Directions::Surface(Surface::new(250, Seed(1729))),
        calibration: JointCalibration::Gaussian(Bootstrap::new(20_000, Seed(42))),
        least_favorable: Some(Bootstrap::new(1_000, Seed(0))),
        ..JointPathOptions::default()
    };
    let run = || {
        calls::joint_path(&study, &restriction, &options)
            .expect("surface region")
            .surface()
            .copied()
            .expect("diagnostics")
    };
    let first = run();
    assert_eq!(first, run(), "the counts of a deterministic call repeat");
    assert!(first.directions() >= first.random());
}
