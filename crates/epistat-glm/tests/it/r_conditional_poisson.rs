//! The conditional Poisson model checked against `gnm(eliminate = )` (gnm
//! 1.1.5) for the coefficients and model-based covariance, and against
//! `fixest::fepois` (fixest 0.14.2) for the coefficients, the rows and groups
//! used, the aliased column constant within families and the covariance
//! clustered by family, with an offset and with weights.

use epistat_core::CaseWeights;
use epistat_glm::engine::ConditionalPoissonData;
use epistat_glm::engine::GlmData;
use epistat_glm::{Clusters, ConditionalPoisson};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    offset: Vec<f64>,
    family: Vec<u32>,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    weights: Option<Vec<f64>>,
    coef: Vec<f64>,
    se_model: Vec<f64>,
    fepois_coef: Vec<f64>,
    se_cluster: Vec<f64>,
    nobs: usize,
    n_groups: usize,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/conditional_poisson.json"
    ))
}

#[test]
fn conditional_poisson_matches_gnm_and_fepois() {
    let r = reference();
    let x = Mat::from_fn(r.y.len(), r.x[0].len(), |i, j| r.x[i][j]);
    let groups = Clusters::from_codes(&r.family);
    let mut worst = [0.0_f64; 3];
    for case in &r.cases {
        let mut builder = GlmData::builder(x.as_ref(), &r.y).offset(&r.offset);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        let data = builder.build().unwrap();
        let fit = ConditionalPoisson::new()
            .fit_data(&ConditionalPoissonData::new(data, &groups).unwrap())
            .unwrap();
        assert_eq!(fit.n_used(), case.nobs);
        assert_eq!(fit.n_informative_groups(), case.n_groups);
        // The family-level column has no variation within families.
        assert!(fit.estimates()[2].is_none());
        let se = fit.covariance().standard_errors();
        let robust = fit.robust_covariance().standard_errors();
        for j in 0..2 {
            // gnm and fepois stop at 1e-12 relative changes of the deviance,
            // which leaves them about 1e-6 standard errors from the maximum
            // (the two differ from each other by 2e-7 of a standard error
            // here); this fit stops within 1e-5 standard errors before its
            // last Newton step, which lands within rounding.
            let got = fit.estimates()[j].unwrap();
            let d = (got - case.coef[j]).abs() / case.se_model[j];
            worst[0] = worst[0].max(d);
            assert!(d < 1e-5, "coefficient {j}: {d:e}");
            assert!((got - case.fepois_coef[j]).abs() / case.se_model[j] < 1e-5);
            // The covariances are smooth in the coefficients, so they agree to
            // about the same 1e-6, here bounded by 1e-5 relative.
            let d = (se[j].unwrap() - case.se_model[j]).abs() / case.se_model[j];
            worst[1] = worst[1].max(d);
            assert!(d < 1e-5, "model se {j}: {d:e}");
            let d = (robust[j].unwrap() - case.se_cluster[j]).abs() / case.se_cluster[j];
            worst[2] = worst[2].max(d);
            assert!(d < 1e-5, "clustered se {j}: {d:e}");
        }
    }
    eprintln!(
        "largest deviation: coefficients {:e} standard errors, model se {:e}, clustered se {:e} relative",
        worst[0], worst[1], worst[2]
    );
}
