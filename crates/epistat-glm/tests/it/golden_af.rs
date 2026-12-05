//! The bits of the attributable fraction of a logistic model on seeded data,
//! cross-sectional and case-control, with and without weights and clusters, as
//! an FNV-1a digest of the `to_bits` of each output with its length. To record
//! again, run with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The bits depend on the platform's `ln` and `exp`, so the test asserts the
//! recorded values only on the target it was recorded on, aarch64 macOS.
//! Thread-count independence is checked everywhere by `threads_af`. Elsewhere
//! it computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file.

use epistat_glm::attributable::{AfOptions, Design, IntervalScale, attributable_logistic};
use epistat_glm::{Family, Glm, Link};
use epistat_inference::Clusters;
use epistat_linalg::Mat;
use epistat_testkit::{Fingerprint, SplitMix64};

use crate::common;
use common::*;

/// `(name, length, digest)` of each recorded field.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("cs/plain/identity", 4, 0xb772_0247_a939_3174),
    ("cs/plain/log", 4, 0x4f00_9249_5ce6_3a46),
    ("cs/cluster/identity", 4, 0x2ab6_f265_fec8_21f1),
    ("cs/cluster/log", 4, 0x6e0a_e13c_3880_8d58),
    ("cs/weighted/identity", 4, 0x4fe7_23e6_9a28_9cf1),
    ("cs/weighted/log", 4, 0x8893_d598_3c68_0850),
    ("cs/weighted cluster/identity", 4, 0xea9e_32f9_1d4c_fd52),
    ("cs/weighted cluster/log", 4, 0xb337_6f6d_dcb0_2492),
    ("cc/plain/identity", 4, 0x6f58_420e_e399_93d0),
    ("cc/plain/log", 4, 0x0d5b_a3be_361a_a02d),
    ("cc/cluster/identity", 4, 0xdfd2_05f6_4b5b_659f),
    ("cc/cluster/log", 4, 0x140a_b447_703d_6590),
    ("cc/weighted/identity", 4, 0x815f_d45c_1339_78a8),
    ("cc/weighted/log", 4, 0xa941_1f1b_5e90_627b),
    ("cc/weighted cluster/identity", 4, 0xd69c_900e_f2ee_204b),
    ("cc/weighted cluster/log", 4, 0x38f7_8a8e_82f7_6400),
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
    if !epistat_testkit::RECORDED_PLATFORM {
        return;
    }
    let want = EXPECTED
        .iter()
        .find(|entry| entry.0 == name)
        .unwrap_or_else(|| panic!("{name} has no recorded value"));
    assert_eq!(
        got,
        (want.1, want.2),
        "{name}: the bits of the output changed"
    );
}

#[test]
fn attributable_fraction_bits_are_recorded() {
    let mut rng = SplitMix64::new(68);
    let n = 600_usize;
    let z: Vec<f64> = (0..n)
        .map(|_| {
            let (a, b) = (1.0 - rng.unit(), rng.unit());
            (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
        })
        .collect();
    let e: Vec<f64> = (0..n)
        .map(|i| f64::from(u8::from(rng.unit() < 1.0 / (1.0 + (-0.4 * z[i]).exp()))))
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta = -1.0 + 0.8 * e[i] + 0.5 * z[i] + 0.3 * e[i] * z[i];
            f64::from(u8::from(rng.unit() < 1.0 / (1.0 + (-eta).exp())))
        })
        .collect();
    let w: Vec<f64> = (0..n).map(|_| 0.5 + rng.unit()).collect();
    let cluster: Vec<u32> = (0..n).map(|i| u32::try_from(i / 3).unwrap()).collect();
    let x = Mat::from_fn(n, 4, |i, j| [1.0, e[i], z[i], e[i] * z[i]][j]);
    let x0 = Mat::from_fn(n, 4, |i, j| if j == 1 || j == 3 { 0.0 } else { x[(i, j)] });
    let model = Glm::new(Family::Binomial, Link::Logit);
    let plain = model.fit5(x.as_ref(), &y, None, None, None).unwrap();
    let weighted = model.fit5(x.as_ref(), &y, Some(&w), None, None).unwrap();
    for (name, design) in [("cs", Design::CrossSectional), ("cc", Design::CaseControl)] {
        let clusters = Clusters::from_labels_first_seen(&cluster).unwrap();
        let unweighted = glm_data(x.as_ref(), &y, None, None, None).unwrap();
        let with_weights = glm_data(x.as_ref(), &y, Some(&w), None, None).unwrap();
        for (variant, fit, data, cl) in [
            ("plain", &plain, &unweighted, None),
            ("cluster", &plain, &unweighted, Some(&clusters)),
            ("weighted", &weighted, &with_weights, None),
            (
                "weighted cluster",
                &weighted,
                &with_weights,
                Some(&clusters),
            ),
        ] {
            for (scale_name, scale) in [
                ("identity", IntervalScale::Identity),
                ("log", IntervalScale::LogComplement),
            ] {
                let a = attributable_logistic(
                    fit,
                    data,
                    x0.as_ref(),
                    cl,
                    &AfOptions {
                        design,
                        scale,
                        ..AfOptions::default()
                    },
                )
                .unwrap()
                .af
                .unwrap();
                let v: Vec<f64> = [Some(a.estimate), a.se, a.lower(), a.upper()]
                    .map(Option::unwrap)
                    .to_vec();
                check(&format!("{name}/{variant}/{scale_name}"), &v);
            }
        }
    }
}
