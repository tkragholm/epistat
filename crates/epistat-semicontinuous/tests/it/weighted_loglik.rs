//! A weighted fit's log-likelihood is that of the rows repeated as often as
//! their weights, for every model and in the information criteria of
//! `Compare`, as R's `logLik` of a weighted `glm` is. The data are from
//! `tests/r/weighted_loglik.R`: 200 rows with weights 1, 2 and 3.

use epistat_core::{CaseWeights, Seed};
use epistat_linalg::Mat;
use epistat_semicontinuous::compare::{Candidate, Compare, ModelComparison};
use epistat_semicontinuous::engine::CostData;
use epistat_semicontinuous::{LogNormal, Tweedie, TwoPart};

fn columns() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let text = include_str!("../reference/weighted_loglik.csv");
    let (mut y, mut x, mut w) = (vec![], vec![], vec![]);
    for line in text.lines().skip(1).filter(|l| !l.is_empty()) {
        let v: Vec<f64> = line.split(',').map(|s| s.parse().unwrap()).collect();
        y.push(v[0]);
        x.push(v[1]);
        w.push(v[2]);
    }
    (y, x, w)
}

fn design(x: &[f64]) -> Mat<f64> {
    Mat::from_fn(x.len(), 2, |i, j| if j == 0 { 1.0 } else { x[i] })
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-8 * b.abs().max(1.0), "{a} against {b}");
}

#[test]
fn a_weighted_log_likelihood_is_that_of_the_repeated_rows() {
    let (y, x, w) = columns();
    let (mut yr, mut xr) = (vec![], vec![]);
    for i in 0..y.len() {
        for _ in 0..w[i] as usize {
            yr.push(y[i]);
            xr.push(x[i]);
        }
    }
    let (xw, xrep) = (design(&x), design(&xr));
    let weighted = CostData::builder(xw.as_ref(), &y)
        .weights(CaseWeights::new(&w).unwrap())
        .build()
        .unwrap();
    let repeated = CostData::builder(xrep.as_ref(), &yr).build().unwrap();

    let two_part = |d: &CostData<'_>| {
        let fit = TwoPart::new().fit_data(d).unwrap();
        fit.log_likelihood(d).unwrap()
    };
    let tweedie = |d: &CostData<'_>| {
        let fit = Tweedie::new(1.5).fit_data(d).unwrap();
        fit.quasi_log_likelihood(d).unwrap()
    };
    let lognormal = |d: &CostData<'_>| {
        let fit = LogNormal::new().fit_data(d).unwrap();
        fit.log_likelihood(d).unwrap().unwrap()
    };
    // The repeated rows' values, which the unweighted log-likelihoods of the
    // weighted fits, -361.93 and -256.21, were not.
    close(two_part(&repeated), -732.055_065_124);
    close(two_part(&weighted), two_part(&repeated));
    close(tweedie(&repeated), -529.799_783_590);
    close(tweedie(&weighted), tweedie(&repeated));
    close(lognormal(&weighted), lognormal(&repeated));

    let loglik = |c: &ModelComparison, candidate: Candidate| {
        c.information_criteria
            .iter()
            .find(|row| row.candidate == candidate)
            .unwrap()
            .loglik
    };
    let compare = Compare::new(Seed(7));
    let (cw, cr) = (
        compare.fit_data(&weighted).unwrap(),
        compare.fit_data(&repeated).unwrap(),
    );
    for candidate in [
        Candidate::TwoPart,
        Candidate::Tweedie { power: 1.5 },
        Candidate::LogNormal,
    ] {
        close(loglik(&cw, candidate), loglik(&cr, candidate));
    }
}
