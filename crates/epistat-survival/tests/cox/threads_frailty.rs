//! `frailty::fit` and `frailty::lognormal::fit` with the exact log
//! determinant give identical bits in rayon pools of 1, 2, 3, 4 and 8
//! threads, with the profile search, strata, entry times and Efron ties.

use crate::common::frailty_fit as fit;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::Seed;
use epistat_survival::engine::SurvBuf;
use epistat_survival::frailty::FrailtyFit;
use epistat_survival::frailty::ThetaInterval;
use epistat_survival::frailty::lognormal::LogNormalFit;
use epistat_testkit::{POOLS, assert_same_on_pools};

fn flat(f: &FrailtyFit) -> Vec<f64> {
    let mut out: Vec<f64> = f
        .estimates()
        .iter()
        .map(|b| b.unwrap_or(f64::NAN))
        .collect();
    for m in [
        &f.covariance(),
        &f.covariance_sandwich(),
        &f.diagonal_covariance(),
        &f.diagonal_covariance_sandwich(),
    ] {
        out.extend(m.as_slice().iter().map(|v| v.unwrap_or(f64::NAN)));
    }
    out.extend(f.frailties().iter().map(|v| v.unwrap_or(f64::NAN)));
    out.extend(f.frailty_variances().iter().map(|v| v.unwrap_or(f64::NAN)));
    out.extend([
        f.theta(),
        f.log_partial_likelihood(),
        f.penalised_log_likelihood(),
    ]);
    out.push(f.marginal_log_likelihood().unwrap_or(f64::NAN));
    out.extend(
        f.history()
            .iter()
            .map(|h| h.marginal_log_likelihood().unwrap_or(f64::NAN)),
    );
    out
}

fn flat_lognormal(f: &LogNormalFit) -> Vec<f64> {
    let mut out: Vec<f64> = f
        .estimates()
        .iter()
        .map(|b| b.unwrap_or(f64::NAN))
        .collect();
    out.extend(
        f.covariance()
            .as_slice()
            .iter()
            .map(|v| v.unwrap_or(f64::NAN)),
    );
    out.extend(f.frailties().iter().map(|v| v.unwrap_or(f64::NAN)));
    out.extend([
        f.variance(),
        f.log_partial_likelihood(),
        f.integrated_log_likelihood(),
        f.cox_log_likelihood(),
    ]);
    out.extend(
        f.history()
            .iter()
            .map(|h| h.integrated_log_likelihood().unwrap_or(f64::NAN)),
    );
    out
}

/// Clusters of `size` rows, strata, entry times and tied times on a grid of
/// 0.1.
fn simulate(n: usize, size: usize) -> (SurvBuf, Mat<f64>) {
    let mut rng = Stream::seeded(Seed(17));
    let (mut time, mut start, mut status, mut cluster, mut stratum) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut z = 1.0;
    for i in 0..n {
        if i % size == 0 {
            z = rng.exp1() * 0.5 + 0.5;
        }
        let a = rng.normal();
        let b = f64::from(u8::from(rng.below(5) < 2));
        let t = rng.exp1() / (0.2 * z * math::exp(0.5 * a - 0.4 * b));
        let c = rng.exp1() * 10.0;
        let stop = (t.min(c) * 10.0).ceil() / 10.0;
        time.push(stop);
        start.push(if rng.below(3) == 0 {
            (0.3 * stop * 10.0).floor() / 10.0
        } else {
            0.0
        });
        status.push(i32::from(t <= c));
        cluster.push(u32::try_from(i / size).unwrap());
        stratum.push(u32::try_from(rng.below(2)).unwrap());
        x[(i, 0)] = a;
        x[(i, 1)] = b;
    }
    let buf = SurvBuf::builder(time, status)
        .entry(start)
        .cluster(cluster)
        .strata(stratum)
        .build()
        .unwrap();
    (buf, x)
}

/// The exact log determinant through both of its dense forms, each of side
/// above one tile of the Cholesky factorisation: clusters of 4 rows give
/// more clusters than columns of the low-rank part, clusters of 20 fewer.
#[test]
fn lognormal_exact() {
    for size in [4, 20] {
        let (buf, x) = simulate(3000, size);
        let data = buf.as_data();
        let options = crate::common::lognormal().variance_interval(ThetaInterval::None);
        assert_same_on_pools(&POOLS, || {
            flat_lognormal(&crate::common::lognormal_fit(&data, x.as_ref(), &options).unwrap())
        });
    }
}

#[test]
fn frailty_profile() {
    let n = 3000;
    let mut rng = Stream::seeded(Seed(17));
    let (mut time, mut start, mut status, mut cluster, mut stratum) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut x = Mat::<f64>::zeros(n, 2);
    let mut z = 1.0;
    for i in 0..n {
        if i % 4 == 0 {
            z = rng.exp1() * 0.5 + 0.5;
        }
        let a = rng.normal();
        let b = f64::from(u8::from(rng.below(5) < 2));
        let t = rng.exp1() / (0.2 * z * math::exp(0.5 * a - 0.4 * b));
        let c = rng.exp1() * 10.0;
        let stop = (t.min(c) * 10.0).ceil() / 10.0;
        time.push(stop);
        start.push(if rng.below(3) == 0 {
            (0.3 * stop * 10.0).floor() / 10.0
        } else {
            0.0
        });
        status.push(i32::from(t <= c));
        cluster.push(u32::try_from(i / 4).unwrap());
        stratum.push(u32::try_from(rng.below(2)).unwrap());
        x[(i, 0)] = a;
        x[(i, 1)] = b;
    }
    let buf = SurvBuf::builder(time, status)
        .entry(start)
        .cluster(cluster)
        .strata(stratum)
        .build()
        .unwrap();
    let data = buf.as_data();
    assert_same_on_pools(&POOLS, || {
        flat(&fit(&data, x.as_ref(), &crate::common::frailty()).unwrap())
    });
}
