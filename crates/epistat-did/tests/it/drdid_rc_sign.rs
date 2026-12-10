//! The repeated cross-section doubly robust estimators against `DRDID`
//! 1.4.1, whose influence function gives the period-0 outcome regression the
//! sign of Appendix B of Sant'Anna and Zhao (2020). The data and the values
//! are from `tests/data/generate_drdid_rc_sign_reference.R`.

use epistat_did::TwoPeriod;
use epistat_did::engine::TwoPeriodData;
use epistat_did::two_period::TwoPeriodEstimator;
use epistat_linalg::Mat;

/// The outcome, treatment, period and two covariates of the reference data.
type Columns = (Vec<f64>, Vec<bool>, Vec<bool>, Vec<f64>, Vec<f64>);

fn columns() -> Columns {
    let text = include_str!("../data/drdid_rc_sign.csv");
    let (mut y, mut d, mut post, mut x1, mut x2) = (vec![], vec![], vec![], vec![], vec![]);
    for line in text.lines().skip(1).filter(|l| !l.is_empty()) {
        let v: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        y.push(v[0]);
        d.push(v[1] > 0.5);
        post.push(v[2] > 0.5);
        x1.push(v[3]);
        x2.push(v[4]);
    }
    (y, d, post, x1, x2)
}

#[test]
fn the_period_0_regression_term_has_the_sign_of_drdid_1_4() {
    let (y, d, post, x1, x2) = columns();
    let x = Mat::from_fn(y.len(), 2, |i, j| if j == 0 { x1[i] } else { x2[i] });
    let data = TwoPeriodData::repeated_cross_section(&d, &post, &y)
        .covariates(x.as_ref())
        .build()
        .unwrap();
    for (estimator, att, se) in [
        // drdid_rc1(y, post, d, cbind(1, x1, x2))
        (
            TwoPeriodEstimator::TraditionalDoublyRobust,
            0.987_429_273_840,
            0.303_416_372_091,
        ),
        // drdid_rc(y, post, d, cbind(1, x1, x2))
        (
            TwoPeriodEstimator::DoublyRobust,
            1.066_830_561_004,
            0.300_121_326_545,
        ),
    ] {
        let fit = TwoPeriod::new()
            .estimator(estimator)
            .fit_data(&data)
            .unwrap();
        let effect = fit.effect();
        assert!(
            (effect.estimate - att).abs() < 1e-9,
            "{estimator:?} att {}",
            effect.estimate
        );
        let got = effect.se.unwrap();
        assert!(
            (got - se).abs() < 1e-9,
            "{estimator:?} se {got} against {se}"
        );
    }
}
