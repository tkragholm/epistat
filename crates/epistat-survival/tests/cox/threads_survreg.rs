//! `survreg::fit`, `predict` and `residuals` give identical bits in rayon pools
//! of 1, 2, 3, 4 and 8 threads.

use crate::common::survreg_fit;
use epistat_core::Fitted;
use epistat_core::StandardErrors;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::Seed;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::survreg::SurvregPredictOptions;
use epistat_survival::survreg::{Distribution, SurvregPredictType, SurvregResidualKind};
use epistat_testkit::{POOLS, assert_same_on_pools};

/// Interval-censored times with strata, case weights and a duplicated column.
#[test]
fn survreg_fit_predict_residuals() {
    let n = 1500;
    let mut rng = Stream::seeded(Seed(31));
    let (mut lower, mut upper, mut weight, mut stratum, mut a) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..n {
        let x = rng.normal();
        let t = math::exp(0.5 * x + 0.8 * math::ln(rng.exp1())) * 3.0;
        let k = (t / 1.5).ceil();
        match rng.below(6) {
            0 => {
                lower.push(t);
                upper.push(t);
            }
            1 => {
                lower.push(k * 1.5);
                upper.push(f64::INFINITY);
            }
            2 => {
                lower.push(f64::NEG_INFINITY);
                upper.push(1.5);
            }
            _ => {
                lower.push((k - 1.0) * 1.5);
                upper.push(k * 1.5);
            }
        }
        weight.push(if rng.below(9) == 0 {
            0.0
        } else {
            1.0 + f64::from(u32::try_from(rng.below(3)).unwrap())
        });
        stratum.push(u32::try_from(rng.below(3)).unwrap());
        a.push(x);
    }
    let design = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        _ => a[i],
    });
    let data = SurvData::interval_builder(&lower, &upper)
        .weight(&weight)
        .stratum(&stratum)
        .build()
        .unwrap();
    for distribution in [Distribution::Weibull, Distribution::Gaussian] {
        let options = crate::common::survreg().distribution(distribution);
        assert_same_on_pools(&POOLS, || {
            let f = survreg_fit(&data, design.as_ref(), &options).unwrap();
            assert!(f.diagnostics().converged().unwrap() && f.estimates()[2].is_none());
            let mut out: Vec<f64> = f
                .estimates()
                .iter()
                .map(|c| c.unwrap_or(f64::NAN))
                .collect();
            out.extend(f.log_scale());
            out.extend(
                f.covariance()
                    .as_slice()
                    .iter()
                    .map(|v| v.unwrap_or(f64::NAN)),
            );
            out.extend([
                f.log_likelihood(),
                f.null_log_likelihood(),
                f64::from(
                    u32::try_from(f.diagnostics().convergence().unwrap().iterations).unwrap(),
                ),
            ]);
            out.extend(f.linear_predictors());
            let p = f
                .predict(
                    design.as_ref(),
                    &SurvregPredictOptions {
                        kind: SurvregPredictType::Quantile { p: vec![0.25, 0.5] },
                        se: StandardErrors::Compute,
                        strata: Some(stratum.clone()),
                        ..SurvregPredictOptions::default()
                    },
                )
                .unwrap();
            out.extend(p.fit());
            out.extend(p.se().unwrap());
            for kind in [
                SurvregResidualKind::Response,
                SurvregResidualKind::Deviance,
                SurvregResidualKind::Working,
                SurvregResidualKind::LdCase,
                SurvregResidualKind::LdResp,
                SurvregResidualKind::LdShape,
            ] {
                out.extend(
                    f.residuals(&data, design.as_ref(), kind, true)
                        .unwrap()
                        .iter()
                        .map(|v| v.unwrap_or(f64::NAN)),
                );
            }
            out
        });
    }
}
