//! The joint region under the linear-trend bound is the scalar analysis of
//! each target at the pointwise level.

use epistat_core::{Bootstrap, Covariance, EventStudy, Level, Seed};
use epistat_honestdid::honest::{
    Directions, FirstStage, Grid, JointCalibration, JointMethod, JointPath, Restriction, RmBound,
    Sensitivity, SensitivityMethod, Surface, Target,
};

fn study() -> EventStudy {
    let covariance: Vec<f64> = (0..36)
        .map(|i| if i / 6 == i % 6 { 0.04 } else { 0.01 })
        .collect();
    EventStudy::new(
        vec![0.05, 0.02, -0.03, -1.0, -1.4, 0.1],
        Covariance::from_values(6, &covariance).expect("covariance"),
        vec![-5, -4, -3, -1, 0, 1],
        -2,
    )
    .expect("event study")
}

fn restriction() -> Restriction {
    Restriction::RelativeMagnitude {
        mbar: Grid::Values(vec![0.5]),
        bound: RmBound::LinearTrend,
    }
}

fn draws() -> Bootstrap {
    Bootstrap::new(1_000, Seed(0))
}

#[test]
fn each_interval_is_the_scalar_one_at_the_pointwise_level() {
    let study = study();
    let joint = JointPath::new(restriction()).first_stage(FirstStage::LeastFavourable(draws()));
    let region = joint.fit(&study).expect("region");
    let level = Level::confidence(1.0 - 0.05 / 3.0).expect("level");
    assert!((region.pointwise_level().confidence_value() - level.confidence_value()).abs() < 1e-12);
    let targets = [-1, 0, 1].map(Target::Period);
    let scalar = Sensitivity::new(restriction())
        .method(SensitivityMethod::ConditionalLeastFavourable(draws()))
        .level(region.pointwise_level())
        .fit_many(&study, &targets)
        .expect("summaries");
    for ((point, summary), period) in region.points().iter().zip(&scalar).zip([-1, 0, 1]) {
        assert_eq!(point.period(), Some(period));
        assert_eq!(Some(point.robust()), summary.rows()[0].interval());
        assert_eq!(Some(point.identified()), summary.rows()[0].identified());
        assert_eq!(point.original(), summary.original());
        let excludes = point.robust().contains(0.0) == Some(false);
        assert_eq!(point.robustly_significant(), excludes);
    }
    assert!(region.points()[0].robustly_significant());
    assert!(!region.points()[2].robustly_significant());

    let gaussian = joint
        .calibration(JointCalibration::Gaussian(Bootstrap::new(20_000, Seed(1))))
        .fit(&study)
        .expect("region");
    assert!(gaussian.critical_value() < region.critical_value());
    let width = |r: &epistat_honestdid::honest::JointPathRegion| r.points()[1].robust().width();
    assert!(width(&gaussian) <= width(&region));
}

#[test]
fn what_the_bound_does_not_have_is_refused() {
    let study = study();
    let joint = JointPath::new(restriction()).first_stage(FirstStage::LeastFavourable(draws()));
    let weights = Directions::Weights(vec![vec![0.5, 0.5, 0.0]]);
    let region = joint.clone().directions(weights).fit(&study);
    assert_eq!(region.expect("region").points().len(), 1);
    assert!(joint.clone().method(JointMethod::Flci).fit(&study).is_err());
    let surface = Directions::Surface(Surface::new(10, Seed(1)));
    assert!(joint.directions(surface).fit(&study).is_err());
    assert!(JointPath::new(restriction()).fit(&study).is_err());
}
