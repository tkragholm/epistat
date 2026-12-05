//! The data of `data/aipw.R`, which the R references of g-computation,
//! inverse probability weighting, the regression forms of the doubly robust
//! estimator, trimming and the positivity diagnostics read again from
//! `data/aipw.json`.

use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Scenario {
    outcome: String,
    y: Vec<f64>,
    weights: Vec<f64>,
    weighted: bool,
    cluster: Option<Vec<u32>>,
}

#[derive(Deserialize)]
struct Reference {
    x: Vec<Vec<f64>>,
    treatment: Vec<u8>,
    scenarios: Vec<Scenario>,
}

pub struct Data {
    pub n: usize,
    pub x1: Vec<f64>,
    pub x2: Vec<f64>,
    pub treatment: Vec<bool>,
    pub binary: Vec<f64>,
    pub gaussian: Vec<f64>,
    pub poisson: Vec<f64>,
    pub weight: Vec<f64>,
    pub cluster: Vec<u32>,
}

pub fn load() -> Data {
    let r: Reference = load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/aipw.json"));
    let first = |outcome: &str| {
        r.scenarios
            .iter()
            .find(|s| s.outcome == outcome)
            .unwrap()
            .y
            .clone()
    };
    Data {
        n: r.x.len(),
        x1: r.x.iter().map(|row| row[1]).collect(),
        x2: r.x.iter().map(|row| row[2]).collect(),
        treatment: r.treatment.iter().map(|&a| a == 1).collect(),
        binary: first("binary"),
        gaussian: first("gaussian"),
        poisson: first("poisson"),
        weight: r
            .scenarios
            .iter()
            .find(|s| s.weighted)
            .unwrap()
            .weights
            .clone(),
        cluster: r.scenarios.iter().find_map(|s| s.cluster.clone()).unwrap(),
    }
}

impl Data {
    pub fn outcome(&self, name: &str) -> &[f64] {
        match name {
            "binary" => &self.binary,
            "gaussian" => &self.gaussian,
            "poisson" => &self.poisson,
            other => panic!("outcome {other}"),
        }
    }

    /// The design of R's `~ a * x1 + x2` with the treatment set to `a`, in
    /// R's column order: intercept, a, x1, x2, a:x1.
    pub fn interaction_design(&self, a: f64) -> Mat<f64> {
        Mat::from_fn(self.n, 5, |i, j| {
            [1.0, a, self.x1[i], self.x2[i], a * self.x1[i]][j]
        })
    }
}
