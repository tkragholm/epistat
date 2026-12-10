//! `flexpar::fit`, `predict` and `contrast` give identical bits in rayon pools
//! of 1, 2, 3, 4 and 8 threads, for rows that span several blocks.

use crate::common::flexpar_fit as fit;
use epistat_core::Fitted;
use epistat_core::Vcov;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::Seed;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::flexpar::{FlexparPredictOptions, contrast, predict};
use epistat_survival::flexpar::{
    FlexParFit, FlexparContrast, FlexparPredictType, FlexparScale, TimeVarying,
};
use epistat_testkit::{POOLS, assert_same_on_pools};

fn flat(f: &FlexParFit) -> Vec<f64> {
    let mut out = f.gamma().to_vec();
    out.extend(f.beta().iter().map(|b| b.unwrap_or(f64::NAN)));
    out.extend(f.tvc_coefficients().iter().flatten());
    out.extend(
        f.covariance()
            .iter()
            .flat_map(|c| c.as_slice())
            .map(|v| v.unwrap_or(f64::NAN)),
    );
    out.extend(
        f.robust_covariance()
            .iter()
            .flat_map(|c| c.as_slice())
            .map(|v| v.unwrap_or(f64::NAN)),
    );
    out.extend([
        f.log_likelihood(),
        f.null_log_likelihood().unwrap_or(f64::NAN),
        f64::from(u32::try_from(f.diagnostics().convergence().unwrap().iterations).unwrap()),
        f.n_events(),
    ]);
    out
}

/// Weights, delayed entry, clusters, a duplicated column and a time-varying effect.
#[test]
fn flexpar_fit_predict_contrast() {
    let n = 3500;
    let mut rng = Stream::seeded(Seed(41));
    let (mut time, mut start, mut status, mut weight, mut cluster) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut x = Mat::<f64>::zeros(n, 3);
    for i in 0..n {
        let a = rng.normal();
        let b = f64::from(u8::from(rng.below(5) < 2));
        let t = math::pow(rng.exp1(), 0.7) * math::exp(-(0.4 * a - 0.5 * b)) * 3.0 + 0.001;
        let c = rng.exp1() * 6.0 + 0.001;
        let entry = if rng.below(3) == 0 && 0.3 * t < t.min(c) {
            0.3 * t
        } else {
            0.0
        };
        time.push(t.min(c));
        status.push(i32::from(t <= c));
        start.push(entry);
        weight.push(1.0 + f64::from(u32::try_from(rng.below(3)).unwrap()));
        cluster.push(u32::try_from(i / 5).unwrap());
        x[(i, 0)] = a;
        x[(i, 1)] = b;
        x[(i, 2)] = 2.0 * a;
    }
    let data = SurvData::builder(&time, &status)
        .entry(&start)
        .weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .cluster(&cluster)
        .build()
        .unwrap();
    let tvc = [TimeVarying::new("x1", 2)];
    let xs = Mat::from_fn(2, 3, |i, j| [[0.3, 1.0, 9.0], [-0.5, 0.0, 9.0]][i][j]);
    let x0 = Mat::from_fn(1, 3, |_, j| [-0.5, 0.0, 9.0][j]);
    let times = [0.1, 0.5, 1.0, 2.5];
    for scale in [
        FlexparScale::Hazard,
        FlexparScale::Odds,
        FlexparScale::Probit,
    ] {
        let options = crate::common::flexpar(scale, 3).tvc(tvc.to_vec());
        assert_same_on_pools(&POOLS, || {
            let f = fit(&data, x.as_ref(), None, &options).unwrap();
            assert!(f.diagnostics().converged().unwrap() && f.beta()[2].is_none());
            let mut out = flat(&f);
            let o = FlexparPredictOptions {
                vcov: Vcov::Robust,
                ..FlexparPredictOptions::default()
            };
            for what in [
                FlexparPredictType::Survival,
                FlexparPredictType::CumulativeHazard,
                FlexparPredictType::Hazard,
            ] {
                for curve in predict(&f, xs.as_ref(), &times, what, &o).unwrap() {
                    for p in curve {
                        out.extend([
                            p.estimate().unwrap(),
                            p.se().unwrap(),
                            p.lower().unwrap(),
                            p.upper().unwrap(),
                        ]);
                    }
                }
            }
            for what in [
                FlexparContrast::HazardRatio,
                FlexparContrast::HazardDifference,
                FlexparContrast::SurvivalDifference,
            ] {
                for curve in contrast(&f, xs.as_ref(), x0.as_ref(), &times, what, &o).unwrap() {
                    for p in curve {
                        out.extend([
                            p.estimate().unwrap(),
                            p.se().unwrap(),
                            p.lower().unwrap(),
                            p.upper().unwrap(),
                        ]);
                    }
                }
            }
            out
        });
    }
}
