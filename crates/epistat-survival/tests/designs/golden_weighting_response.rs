//! The Cox model weighted by inverse probability of response weights on the
//! data of `r_weighting_response.rs`: the bits of its output, their
//! independence of the thread count, what the incomplete persons may hold,
//! and its refusals.
//!
//! The recorded values are an FNV-1a digest of the `to_bits` of the outputs,
//! with their length. To record again, run with
//! `GOLDEN_RECORD=1 -- --nocapture` and paste the line. The bits depend on
//! the platform's `ln` and `exp`, so the digest is asserted only on aarch64 macOS, where it is
//! recorded; until it is, `EXPECTED` is empty and nothing is asserted.
//! Elsewhere it is computed and, when `EPISTAT_HASH_OUT` is set, appended to
//! that file.

use epistat_core::CaseWeights;
use epistat_core::Stabilisation;
use epistat_glm::response::{ResponseModel, ResponseOptions};
use epistat_linalg::Mat;
use epistat_survival::engine;
use epistat_survival::engine::SurvData;
use epistat_survival::weighting::cox::EstimatedCox;
use epistat_survival::{Cox, Surv};
use epistat_testkit::{Fingerprint, assert_same_on_threads, load_json};
use serde::Deserialize;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[("cox", 4810, 0x7b6f_b67f_5989_39d4)];

#[derive(Deserialize)]
struct Scenario {
    name: String,
    v: Vec<f64>,
    x1: Vec<Option<f64>>,
    x2: Vec<f64>,
    start: Option<Vec<f64>>,
    stop: Vec<f64>,
    status: Vec<i32>,
    complete: Vec<bool>,
    sample_weight: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
}

#[derive(Deserialize)]
struct Reference {
    scenarios: Vec<Scenario>,
}

/// The scenario with delayed entry, clusters, sample weights and stabilised
/// weights.
fn scenario() -> Scenario {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/weighting_response.json"
    ));
    reference
        .scenarios
        .into_iter()
        .find(|s| s.name == "delayed_entry_clustered_weighted")
        .expect("scenario")
}

fn model(c: &Scenario) -> ResponseModel {
    let n = c.v.len();
    let z = Mat::from_fn(n, 4, |i, j| match j {
        0 => 1.0,
        1 => c.v[i],
        2 => f64::from(c.status[i]),
        _ => c.x2[i],
    });
    ResponseModel::fit(
        &c.complete,
        z.as_ref(),
        c.sample_weight
            .as_deref()
            .map(|w| CaseWeights::new(w).unwrap()),
        &ResponseOptions {
            stabilisation: Stabilisation::Marginal,
            ..Default::default()
        },
    )
    .unwrap()
}

/// The fit on the rows `rows` of the scenario, the covariate of an
/// incomplete person set to `filler`, with the clusters when `clustered`.
fn fit(
    c: &Scenario,
    m: &ResponseModel,
    rows: &[usize],
    filler: f64,
    clustered: bool,
) -> EstimatedCox {
    let pick = |v: &[f64]| -> Vec<f64> { rows.iter().map(|&i| v[i]).collect() };
    let stop = pick(&c.stop);
    let start = pick(c.start.as_deref().unwrap());
    let status: Vec<i32> = rows.iter().map(|&i| c.status[i]).collect();
    let cluster: Vec<u32> = rows
        .iter()
        .map(|&i| c.cluster.as_deref().unwrap()[i])
        .collect();
    let subject: Vec<u32> = rows.iter().map(|&i| u32::try_from(i).unwrap()).collect();
    let mut builder = SurvData::builder(&stop, &status).entry(&start);
    if clustered {
        builder = builder.cluster(&cluster);
    }
    let data = builder.build().unwrap();
    let x = Mat::from_fn(rows.len(), 2, |r, j| {
        let i = rows[r];
        if j == 0 {
            c.x1[i].unwrap_or(filler)
        } else {
            c.x2[i]
        }
    });
    let subject = (rows.len() != c.v.len()).then_some(subject.as_slice());
    engine::weighting::response::cox_fit(&data, x.as_ref(), m, subject, &Cox::new(Surv::engine()))
        .unwrap()
}

fn values(f: &EstimatedCox) -> Vec<f64> {
    let mut out: Vec<f64> = f.estimates().iter().map(|c| c.unwrap()).collect();
    out.extend(f.covariance().as_slice().iter().map(|v| v.unwrap()));
    out.extend(
        f.known_weights_covariance()
            .as_slice()
            .iter()
            .map(|v| v.unwrap()),
    );
    out
}

#[test]
fn bits_are_unchanged() {
    let c = scenario();
    let m = model(&c);
    let all: Vec<usize> = (0..c.v.len()).collect();
    let mut v = m.weights().to_vec();
    v.extend(m.influence().col_iter().flat_map(|col| col.iter().copied()));
    v.extend(values(&fit(&c, &m, &all, 0.0, true)));
    let digest = Fingerprint::new().u64(v.len() as u64).f64s(&v).finish();
    let got = [("cox", v.len(), digest)];
    for (name, _, digest) in &got {
        epistat_testkit::hash_out(name, *digest);
    }
    if std::env::var_os("GOLDEN_RECORD").is_some() {
        for (name, len, digest) in &got {
            println!("    (\"{name}\", {len}, {digest:#018x}),");
        }
        return;
    }
    if !epistat_testkit::RECORDED_PLATFORM || EXPECTED.is_empty() {
        return;
    }
    assert_eq!(got.len(), EXPECTED.len());
    for ((name, len, digest), (en, el, ed)) in got.iter().zip(EXPECTED) {
        assert_eq!(name, en);
        assert_eq!(len, el, "{name}: length");
        assert_eq!(digest, ed, "{name}: digest {digest:#018x}");
    }
}

#[test]
fn the_bits_do_not_depend_on_the_thread_count() {
    let c = scenario();
    let all: Vec<usize> = (0..c.v.len()).collect();
    assert_same_on_threads(|| {
        let m = model(&c);
        values(&fit(&c, &m, &all, 0.0, true))
    });
}

#[test]
fn incomplete_persons_need_no_covariates_or_rows() {
    let c = scenario();
    let m = model(&c);
    let all: Vec<usize> = (0..c.v.len()).collect();
    let full = values(&fit(&c, &m, &all, 0.0, true));
    // Their covariates are not read.
    assert_eq!(full, values(&fit(&c, &m, &all, 1e6, true)));
    // Without clusters their rows may be left out: they then add to the
    // variance through the response model alone, as units of their own. The
    // sums are taken over other rows in another order, so the results agree
    // to rounding. With clusters a person without rows is a unit of its own,
    // not a member of its cluster, so there the rows are kept.
    let complete: Vec<usize> = all.iter().copied().filter(|&i| c.complete[i]).collect();
    let full = values(&fit(&c, &m, &all, 0.0, false));
    let only = values(&fit(&c, &m, &complete, f64::NAN, false));
    for (a, b) in full.iter().zip(&only) {
        assert!((a - b).abs() <= 1e-12 * a.abs(), "{a} against {b}");
    }
}

#[test]
fn refusals() {
    let c = scenario();
    let m = model(&c);
    let n = c.v.len();
    let persons = u32::try_from(n).unwrap();
    let x = Mat::from_fn(n, 1, |i, _| c.x2[i]);
    let data = SurvData::builder(&c.stop, &c.status).build().unwrap();
    let opts = Cox::new(Surv::engine());
    // A subject map of the wrong length, one naming an unknown person, and
    // rows that are not the persons without a map.
    let short: Vec<u32> = (0..persons - 1).collect();
    assert!(
        engine::weighting::response::cox_fit(&data, x.as_ref(), &m, Some(&short), &opts).is_err()
    );
    let mut unknown: Vec<u32> = (0..persons).collect();
    unknown[3] = persons;
    assert!(
        engine::weighting::response::cox_fit(&data, x.as_ref(), &m, Some(&unknown), &opts).is_err()
    );
    let half = SurvData::builder(&c.stop[..n / 2], &c.status[..n / 2])
        .build()
        .unwrap();
    let xh = Mat::from_fn(n / 2, 1, |i, _| c.x2[i]);
    assert!(engine::weighting::response::cox_fit(&half, xh.as_ref(), &m, None, &opts).is_err());
    // Data that carries case weights of its own.
    let ones = vec![1.0; n];
    let weighted = SurvData::builder(&c.stop, &c.status)
        .weights(CaseWeights::new(&ones).unwrap())
        .build()
        .unwrap();
    assert!(engine::weighting::response::cox_fit(&weighted, x.as_ref(), &m, None, &opts).is_err());

    // The response model: everyone complete, a design of another length,
    // and sample weights of another length.
    let z = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { c.v[i] });
    let options = ResponseOptions::default();
    let all = vec![true; n];
    let error = ResponseModel::fit(&all, z.as_ref(), None, &options)
        .unwrap_err()
        .into_error();
    assert!(matches!(error, epistat_glm::Error::Invalid(_)), "{error}");
    assert_eq!(
        epistat_core::Classify::code(&error),
        epistat_core::Concept::Domain
    );
    assert!(ResponseModel::fit(&c.complete[1..], z.as_ref(), None, &options).is_err());
    let w = vec![1.0; n - 1];
    assert!(
        ResponseModel::fit(
            &c.complete,
            z.as_ref(),
            Some(CaseWeights::new(&w).unwrap()),
            &options
        )
        .is_err()
    );
}
