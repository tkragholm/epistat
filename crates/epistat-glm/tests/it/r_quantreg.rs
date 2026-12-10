//! Quantile regression checked against `quantreg::rq` (quantreg 6.1) with the
//! simplex (`"br"`) and interior point (`"fn"`) methods, and the standard
//! errors of `summary.rq` with `se = "iid"`, `"nid"` and `"ker"`, on the
//! `engel` data, heteroskedastic simulated data, weights, ties and a
//! degenerate problem.

use epistat_core::CaseWeights;
use epistat_glm::engine::GlmData;
use epistat_glm::{Bandwidth, QrVariance, QuantReg};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
    degenerate: Degenerate,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    fits: Vec<TauFit>,
}

#[derive(Deserialize)]
struct TauFit {
    tau: f64,
    br: Vec<f64>,
    objective: f64,
    se_iid: Vec<f64>,
    se_nid: Vec<f64>,
    se_ker: Vec<f64>,
}

#[derive(Deserialize)]
struct Degenerate {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    fits: Vec<DegenerateFit>,
}

#[derive(Deserialize)]
struct DegenerateFit {
    tau: f64,
    objective: f64,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/quantreg.json"
    ))
}

fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

#[test]
fn quantile_regression_matches_rq() {
    let r = reference();
    let mut worst = [0.0_f64; 5];
    for case in &r.cases {
        let x = matrix(&case.x);
        let mut builder = GlmData::builder(x.as_ref(), &case.y);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        let data = builder.build().unwrap();
        let taus: Vec<f64> = case.fits.iter().map(|f| f.tau).collect();
        let fits = QuantReg::new()
            .fit_quantiles_data(&data, &crate::common::taus(&taus))
            .into_iter()
            .map(Result::unwrap)
            .collect::<Vec<_>>();
        for (fit, want) in fits.iter().zip(&case.fits) {
            let label = format!("{} tau {}", case.name, want.tau);
            assert!(fit.converged(), "{label}");
            // Both are exact solutions of the linear programme: the objective
            // agrees to the rounding of a sum of n terms, 1e-12 relative.
            let d = (fit.objective() - want.objective).abs() / want.objective;
            worst[0] = worst[0].max(d);
            assert!(d < 1e-12, "{label}: objective {d:e}");
            if !fit.unique() {
                continue;
            }
            assert!(fit.vertex(), "{label}");
            // A unique vertex is br's: the coefficients agree to the solve of
            // a p x p system, 1e-10 relative to their scale.
            for (got, w) in fit.estimates().iter().zip(&want.br) {
                let d = (got - w).abs() / w.abs().max(1.0);
                worst[1] = worst[1].max(d);
                assert!(d < 1e-10, "{label}: {got} against {w}");
            }
            // The nid standard errors refit at tau +- h, which are vertices
            // as br's, so they agree to rounding, 1e-9 relative.
            let se = fit.covariance().standard_errors();
            for (j, w) in want.se_nid.iter().enumerate() {
                let d = (se[j].unwrap() - w).abs() / w;
                worst[2] = worst[2].max(d);
                assert!(d < 1e-9, "{label} nid {j}: {d:e}");
            }
            for (kind, want_se, k) in [
                (QrVariance::Iid(Bandwidth::HallSheather), &want.se_iid, 3),
                (QrVariance::Kernel(Bandwidth::HallSheather), &want.se_ker, 4),
            ] {
                let other = QuantReg::new()
                    .variance(kind)
                    .tau(epistat_core::OpenProbability::new(want.tau).unwrap())
                    .fit_data(&data)
                    .unwrap();
                let se = other.covariance().standard_errors();
                for (j, w) in want_se.iter().enumerate() {
                    let d = (se[j].unwrap() - w).abs() / w;
                    worst[k] = worst[k].max(d);
                    assert!(d < 1e-9, "{label} {kind:?} {j}: {d:e}");
                }
            }
        }
    }
    let degenerate = &r.degenerate;
    let x = matrix(&degenerate.x);
    let data = GlmData::builder(x.as_ref(), &degenerate.y).build().unwrap();
    for want in &degenerate.fits {
        let fit = QuantReg::new()
            .variance(QrVariance::None)
            .tau(epistat_core::OpenProbability::new(want.tau).unwrap())
            .fit_data(&data)
            .unwrap();
        assert!(!fit.unique());
        assert!((fit.objective() - want.objective).abs() < 1e-12 * want.objective);
    }
    eprintln!(
        "largest relative deviation: objective {:e}, coefficients {:e}, se nid {:e}, iid {:e}, ker {:e}",
        worst[0], worst[1], worst[2], worst[3], worst[4]
    );
}
