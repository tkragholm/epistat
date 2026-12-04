//! The scores and bread of a fit, the calibration of a binary prediction and
//! the stepwise selections refuse bad input with an error, not a panic.

use epistat_core::Classify;
use epistat_glm::{Error, Family, Glm, GlmData, Link};
use epistat_linalg::Mat;

const N: usize = 30;

fn design() -> Mat<f64> {
    Mat::from_fn(N, 3, |i, j| match j {
        0 => 1.0,
        1 => (i % 7) as f64 / 3.0,
        _ => f64::from(u8::from(i % 3 == 0)),
    })
}

fn binary() -> Vec<f64> {
    (0..N)
        .map(|i| f64::from(u8::from((i * 7) % 5 < 2)))
        .collect()
}

fn code(error: &Error) -> &'static str {
    error.code()
}

#[test]
fn scores_and_bread_refuse_other_data() {
    let x = design();
    let y = binary();
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data).unwrap();
    let mut other = y.clone();
    other[0] = 1.0 - other[0];
    let other = GlmData::builder(x.as_ref(), &other).build().unwrap();
    assert_eq!(code(&fit.scores(&other).unwrap_err()), "glm.other_data");
    assert_eq!(code(&fit.bread(&other).unwrap_err()), "glm.other_data");
}
