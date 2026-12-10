//! The bits of the separation check, the profile likelihood intervals and
//! Firth's penalised logistic regression, on the R reference data of their
//! tests, as an FNV-1a digest of the `to_bits` of each output with its
//! length. To record again, run with `GOLDEN_RECORD=1 -- --nocapture` and
//! paste the lines.
//!
//! The separation check uses no `ln` or `exp`, so its digest is the same on
//! every platform and is asserted everywhere. The others depend on the
//! platform's `ln` and `exp`, so their recorded values are asserted only on
//! aarch64 macOS, where they are recorded; until they are, `EXPECTED` is
//! empty and nothing is asserted. Everywhere the hashes are computed and,
//! when `EPISTAT_HASH_OUT` is set, appended to that file.

use epistat_core::CaseWeights;
use epistat_core::{FitPolicy, Level};
use epistat_glm::engine::GlmData;
use epistat_glm::firth::Firth;
use epistat_glm::profile::Profile;
use epistat_glm::separation;
use epistat_glm::{Family, Glm, Link};
use epistat_linalg::Mat;
use epistat_testkit::{Fingerprint, load_json};
use serde::Deserialize;

/// `(name, length, digest)` of the separation check, the same on every
/// platform.
const PORTABLE: (&str, usize, u64) = ("separation", 26, 0xce42_4c47_3dde_bf68);

/// `(name, length, digest)` of each platform-dependent output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("firth", 58, 0x9c7f_f814_e97a_9633),
    ("profile", 28, 0x3050_8c08_ca5d_0e11),
];

#[track_caller]
fn check(name: &str, values: &[f64]) {
    let got = (values.len(), Fingerprint::new().f64s(values).finish());
    epistat_testkit::hash_out(name, got.1);
    if std::env::var_os("GOLDEN_RECORD").is_some() {
        let hex = format!("{:016x}", got.1);
        let hex: Vec<&str> = (0..4).map(|i| &hex[4 * i..4 * i + 4]).collect();
        println!("    (\"{name}\", {}, 0x{}),", got.0, hex.join("_"));
        return;
    }
    let want = if name == PORTABLE.0 {
        PORTABLE
    } else if epistat_testkit::RECORDED_PLATFORM && !EXPECTED.is_empty() {
        *EXPECTED
            .iter()
            .find(|entry| entry.0 == name)
            .unwrap_or_else(|| panic!("{name} has no recorded value"))
    } else {
        return;
    };
    assert_eq!(
        got,
        (want.1, want.2),
        "{name}: the bits of the output changed"
    );
}

#[derive(Deserialize)]
struct Separations {
    cases: Vec<SeparationCase>,
}

#[derive(Deserialize)]
struct SeparationCase {
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
}

#[test]
fn separation_bits_are_recorded() {
    let reference: Separations = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/separation.json"
    ));
    let mut values = Vec::new();
    for case in &reference.cases {
        let x = Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]);
        let data = GlmData::builder(x.as_ref(), &case.y)
            .weights(CaseWeights::new(&case.weights).unwrap())
            .build()
            .unwrap();
        let got = separation::check(&data).unwrap();
        values.extend(got.direction.iter().map(|d| d.unwrap_or(f64::NAN)));
    }
    check("separation", &values);
}

#[derive(Deserialize)]
struct Profiles {
    cases: Vec<ProfileCase>,
}

#[derive(Deserialize)]
struct ProfileCase {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
    offset: Vec<f64>,
}

#[test]
fn profile_bits_are_recorded() {
    let reference: Profiles = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/profile.json"
    ));
    let mut values = Vec::new();
    // The binomial and Poisson cases, of which the separated one has
    // infinite limits.
    for case in &reference.cases {
        let model = match case.name.as_str() {
            "binomial_logit" | "binomial_logit_offset" | "separated" => {
                Glm::new(Family::Binomial, Link::Logit)
                    .policy(FitPolicy::strict().accept_separation())
            }
            "poisson_log" => Glm::new(Family::Poisson, Link::Log),
            _ => continue,
        };
        let x = Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]);
        let data = GlmData::builder(x.as_ref(), &case.y)
            .weights(CaseWeights::new(&case.weights).unwrap())
            .offset(&case.offset)
            .build()
            .unwrap();
        let fit = model.fit_data(&data).unwrap();
        for ci in fit
            .profile_intervals_data(&data, &Profile::default())
            .unwrap()
        {
            let ci = ci.unwrap();
            values.extend([ci.lower.unwrap(), ci.upper.unwrap()]);
        }
    }
    check("profile", &values);
}

#[derive(Deserialize)]
struct Firths {
    cases: Vec<FirthCase>,
}

#[derive(Deserialize)]
struct FirthCase {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
}

#[test]
fn firth_bits_are_recorded() {
    let reference: Firths = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/firth.json"
    ));
    let mut values = Vec::new();
    for case in &reference.cases {
        let x = Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j]);
        let data = GlmData::builder(x.as_ref(), &case.y)
            .weights(CaseWeights::new(&case.weights).unwrap())
            .build()
            .unwrap();
        let fit = Firth::default().fit_data(&data).unwrap();
        values.extend(fit.estimates());
        values.extend(fit.standard_errors());
        values.extend([fit.loglik(), fit.null_loglik()]);
        let ci = fit.profile_interval_data(&data, 1, Level::P95).unwrap();
        values.extend([ci.lower.unwrap(), ci.upper.unwrap()]);
        values.extend(fit.flic_data(&data).unwrap());
        if case.name != "separated" {
            values.extend(fit.flac_data(&data).unwrap());
        }
    }
    check("firth", &values);
}
