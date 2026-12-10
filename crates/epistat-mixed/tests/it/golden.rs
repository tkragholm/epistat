//! The bits of linear and generalised linear mixed model fits on seeded data,
//! as an FNV-1a digest of the `to_bits` of each output with its length. To
//! record again, run with `GOLDEN_RECORD=1 -- --nocapture` and paste the
//! lines.
//!
//! The bits depend on the platform's `ln`, `exp` and `sqrt` and on faer's
//! kernels, so the test asserts the recorded values only on the target it was
//! recorded on, x86_64. Thread-count independence is checked everywhere
//! by `threads`. Elsewhere it computes the hashes and, when `EPISTAT_HASH_OUT`
//! is set, appends them to that file.

use crate::common;

use common::{simulate, view};
use epistat_core::Covariance;
use epistat_glm::{Family, Link};
use epistat_mixed::Quadrature;
use epistat_mixed::{Criterion, Glmm, Lmm};
use epistat_testkit::Fingerprint;

/// `(name, length, digest)` of each recorded field.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("lmm/reml/intercept/beta", 3, 0x2df7_0f8b_f13c_93f2),
    (
        "lmm/reml/intercept/beta_covariance",
        9,
        0xee51_98f3_7e43_702c,
    ),
    ("lmm/reml/intercept/theta", 1, 0xa5a6_dbdb_ca81_36d2),
    (
        "lmm/reml/intercept/sigma criterion",
        2,
        0x9b38_f816_8bd6_0f43,
    ),
    ("lmm/reml/intercept/modes", 700, 0x28bb_0928_a400_a5ca),
    (
        "lmm/reml/intercept/mode_covariances",
        700,
        0x2a36_70d2_5ec0_bcce,
    ),
    ("lmm/reml/slope/beta", 3, 0x374a_28fa_1770_de13),
    ("lmm/reml/slope/beta_covariance", 9, 0x9223_e76f_a92e_7534),
    ("lmm/reml/slope/theta", 3, 0x5fb0_6bb6_3af6_47c7),
    ("lmm/reml/slope/sigma criterion", 2, 0x4329_7782_6d83_63eb),
    ("lmm/reml/slope/modes", 1400, 0x57c0_85f0_cd73_59cd),
    (
        "lmm/reml/slope/mode_covariances",
        2800,
        0x70f2_1a12_4ea0_205d,
    ),
    ("lmm/ml/intercept/beta", 3, 0x157c_5609_b18d_d169),
    ("lmm/ml/intercept/beta_covariance", 9, 0x50a7_e3fe_11cb_917c),
    ("lmm/ml/intercept/theta", 1, 0x6e91_008c_ceb2_254e),
    ("lmm/ml/intercept/sigma criterion", 2, 0xdf2b_53c7_847d_2684),
    ("lmm/ml/intercept/modes", 700, 0x0515_8712_1e99_24e8),
    (
        "lmm/ml/intercept/mode_covariances",
        700,
        0x5ec8_ec8d_1157_923b,
    ),
    ("lmm/ml/slope/beta", 3, 0xa715_7d75_a5d6_99b1),
    ("lmm/ml/slope/beta_covariance", 9, 0xe579_a4ad_73e2_c1dc),
    ("lmm/ml/slope/theta", 3, 0x69d4_912d_cb16_6131),
    ("lmm/ml/slope/sigma criterion", 2, 0x9922_f907_9dca_fc8b),
    ("lmm/ml/slope/modes", 1400, 0x2e9e_9137_6c96_ba69),
    ("lmm/ml/slope/mode_covariances", 2800, 0xc1a4_89dd_549e_433e),
    ("glmm/binomial/1/beta", 3, 0x6355_9e2b_099c_e84c),
    ("glmm/binomial/1/beta_covariance", 9, 0xf66b_0ca5_3280_34e0),
    ("glmm/binomial/1/theta se loglik", 3, 0xcfdc_bf09_e231_dba2),
    ("glmm/binomial/1/modes", 700, 0x6967_6d50_67ea_67a8),
    ("glmm/binomial/1/mode_variances", 700, 0xecbd_56b1_8e56_cca3),
    ("glmm/binomial/9/beta", 3, 0x4bd7_e5fc_96c9_654b),
    ("glmm/binomial/9/beta_covariance", 9, 0xa096_f9a2_68af_1ffb),
    ("glmm/binomial/9/theta se loglik", 3, 0x6bb0_104b_21ba_8cee),
    ("glmm/binomial/9/modes", 700, 0xe297_7355_4990_e94b),
    ("glmm/binomial/9/mode_variances", 700, 0x753c_13ae_194b_8385),
    ("glmm/poisson/1/beta", 3, 0x788a_1e94_7ca5_507c),
    ("glmm/poisson/1/beta_covariance", 9, 0xc149_5670_ac66_c686),
    ("glmm/poisson/1/theta se loglik", 3, 0x3645_ba15_c598_5b61),
    ("glmm/poisson/1/modes", 700, 0xf210_041f_8abe_986b),
    ("glmm/poisson/1/mode_variances", 700, 0xcdcc_1ab5_30b1_7343),
    ("glmm/poisson/9/beta", 3, 0x4d47_aa87_7029_f4ba),
    ("glmm/poisson/9/beta_covariance", 9, 0xa753_d764_86b9_36a2),
    ("glmm/poisson/9/theta se loglik", 3, 0xa931_b6e2_1733_4d18),
    ("glmm/poisson/9/modes", 700, 0xf1c9_a45c_3bb7_c6e1),
    ("glmm/poisson/9/mode_variances", 700, 0x7c4b_6263_2f8a_45ec),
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
fn mixed_model_bits_are_recorded() {
    let d = simulate(700, "gaussian", 21);
    for (label, criterion) in [("reml", Criterion::Reml), ("ml", Criterion::Ml)] {
        for (shape, slope) in [("intercept", None), ("slope", Some(&d.slope[..]))] {
            let fit = Lmm::new()
                .criterion(criterion)
                .fit_data(
                    &view(
                        d.x.as_ref(),
                        &d.y,
                        &d.cluster,
                        slope,
                        Some(&d.weights),
                        Some(&d.offset),
                    )
                    .unwrap(),
                )
                .unwrap();
            let name = format!("lmm/{label}/{shape}");
            check(&format!("{name}/beta"), fit.estimates());
            check(
                &format!("{name}/beta_covariance"),
                &entries(fit.covariance()),
            );
            check(&format!("{name}/theta"), fit.theta());
            check(
                &format!("{name}/sigma criterion"),
                &[fit.sigma(), fit.criterion()],
            );
            check(&format!("{name}/modes"), fit.modes());
            check(&format!("{name}/mode_covariances"), fit.mode_covariances());
        }
    }
    for (kind, family, link) in [
        ("binomial", Family::Binomial, Link::Logit),
        ("poisson", Family::Poisson, Link::Log),
    ] {
        let d = simulate(700, kind, 22);
        for nodes in [1, 9] {
            let fit = Glmm::new(family, link)
                .quadrature(Quadrature::Adaptive(nodes))
                .fit_data(
                    &view(
                        d.x.as_ref(),
                        &d.y,
                        &d.cluster,
                        None,
                        Some(&d.weights),
                        Some(&d.offset),
                    )
                    .unwrap(),
                )
                .unwrap();
            let name = format!("glmm/{kind}/{nodes}");
            check(&format!("{name}/beta"), fit.estimates());
            check(
                &format!("{name}/beta_covariance"),
                &entries(fit.covariance()),
            );
            check(
                &format!("{name}/theta se loglik"),
                &[fit.theta(), fit.theta_se().unwrap(), fit.log_likelihood()],
            );
            check(&format!("{name}/modes"), fit.modes());
            check(&format!("{name}/mode_variances"), fit.mode_variances());
        }
    }
}

/// The entries of a covariance, every one defined.
fn entries(covariance: &Covariance) -> Vec<f64> {
    covariance
        .as_slice()
        .iter()
        .map(|v| v.expect("a defined entry"))
        .collect()
}
