//! A weighted fit's log-likelihood is that of the rows repeated as often as
//! their weights, for every model and in the information criteria of
//! `Compare`, as R's `logLik` of a weighted `glm` is. The data are from
//! `tests/r/weighted_loglik.R`: 200 rows with weights 1, 2 and 3.

use epistat_core::{CaseWeights, Seed};
use epistat_kernels::math;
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
        // Each row as often as its weight, a whole number.
        let mut left = w[i];
        while left > 0.0 {
            yr.push(y[i]);
            xr.push(x[i]);
            left -= 1.0;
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

/// The intercept-only fits of a small weighted sample, whose estimates have
/// closed forms: the weighted share of positive outcomes, the weighted mean
/// of the positive outcomes and the weighted mean of all outcomes.
///
/// The fits reach the closed forms to the convergence tolerance, and a
/// log-likelihood is stationary at its maximum, so the fitted log-likelihood
/// differs from the closed-form one by the square of that error: `1e-12`
/// relative is far above it. R gives the same numbers, from `dgamma` and from
/// the deviance of a weighted `statmod::tweedie` glm: -16.5282503749457 and
/// -12.1925598091177.
#[test]
fn a_weighted_log_likelihood_is_the_weighted_sum_of_its_terms() {
    use epistat_stats::dist::gamma::ln_gamma;
    let y = [0.0, 1.5, 0.0, 2.0, 4.0, 0.5];
    let w = [1.0, 2.0, 3.0, 1.0, 2.0, 1.0];
    let x = Mat::from_fn(y.len(), 1, |_, _| 1.0);
    let data = CostData::builder(x.as_ref(), &y)
        .weights(CaseWeights::new(&w).unwrap())
        .build()
        .unwrap();
    let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-12 * b.abs(), "{a} against {b}");

    // Two-part: six of the ten weights are positive; the positive mean is
    // 13.5 / 6 and the dispersion the weighted mean squared Pearson residual.
    let p: f64 = 0.6;
    let mu: f64 = 13.5 / 6.0;
    let phi = (2.0 * math::powi(1.5 - mu, 2)
        + math::powi(2.0 - mu, 2)
        + 2.0 * math::powi(4.0 - mu, 2)
        + math::powi(0.5 - mu, 2))
        / (mu * mu)
        / 6.0;
    let shape = 1.0 / phi;
    let gamma = |yi: f64| {
        (shape - 1.0) * math::ln(yi)
            - yi / (mu * phi)
            - ln_gamma(shape)
            - shape * math::ln(mu * phi)
    };
    let binomial = 6.0 * math::ln(p) + 4.0 * math::ln(1.0 - p);
    let by_hand = binomial + 2.0 * gamma(1.5) + gamma(2.0) + 2.0 * gamma(4.0) + gamma(0.5);
    let two_part = TwoPart::new().fit_data(&data).unwrap();
    close(two_part.log_likelihood(&data).unwrap(), by_hand);
    close(by_hand, -16.528_250_374_945_7);

    // Tweedie at power 1.5: -D / 2 with D the weighted sum of the unit
    // deviances 2 (y^(2-p) / ((1-p)(2-p)) - y mu^(1-p) / (1-p) + mu^(2-p) / (2-p))
    // at the weighted mean 13.5 / 10.
    let m: f64 = 1.35;
    let unit = |yi: f64| {
        let first = if yi > 0.0 {
            math::pow(yi, 0.5) / (-0.5 * 0.5)
        } else {
            0.0
        };
        2.0 * (first - yi * math::pow(m, -0.5) / -0.5 + math::pow(m, 0.5) / 0.5)
    };
    let deviance: f64 = y.iter().zip(&w).map(|(&yi, &wi)| wi * unit(yi)).sum();
    let tweedie = Tweedie::new(1.5).fit_data(&data).unwrap();
    close(
        tweedie.quasi_log_likelihood(&data).unwrap(),
        -deviance / 2.0,
    );
    close(-deviance / 2.0, -12.192_559_809_117_7);
}
