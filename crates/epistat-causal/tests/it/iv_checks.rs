//! The instrumental variable estimators' refusals and properties: bad columns,
//! an unidentified model, collinear instruments, an instrument with one value,
//! persons of weight 0, and an exposure the instrument does not move; and
//! those of the weak-instrument tests: their refusals, sets whose ends the
//! tests reject at their level exactly, and the Fieller set as the robust
//! Anderson-Rubin set.

use epistat_causal::iv::{
    IvInput, IvOptions, TsriOptions, WaldInput, WaldOptions, tsri, two_sls, wald_iv,
};
use epistat_causal::weak_iv::{
    AndersonRubinOptions, ClrOptions, ConfidenceSet, anderson_rubin, conditional_lr,
};
use epistat_causal::{CaseWeights, Error};
use epistat_core::{Classify, Tidy, VarianceKind};
use epistat_glm::Family;
use epistat_inference::sandwich::SandwichAdjustment;
use epistat_linalg::Mat;
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

const N: usize = 60;

fn x(i: usize) -> f64 {
    ((i * 7 % 13) as f64 - 6.0) / 6.5
}

fn z(i: usize) -> f64 {
    ((i * 11 % 17) as f64 - 8.0) / 8.5
}

fn a(i: usize) -> f64 {
    0.9 * z(i) + 0.3 * x(i) + ((i * 5 % 7) as f64 - 3.0) / 7.0
}

fn outcome() -> Vec<f64> {
    (0..N)
        .map(|i| 1.0 + 0.5 * a(i) - 0.2 * x(i) + ((i * 3 % 11) as f64 - 5.0) / 11.0)
        .collect()
}

fn binary() -> Vec<f64> {
    (0..N)
        .map(|i| f64::from(u8::from((i * 3 + 1) % 5 < 2)))
        .collect()
}

struct Designs {
    endogenous: Mat<f64>,
    exogenous: Mat<f64>,
    instruments: Mat<f64>,
}

fn designs() -> Designs {
    Designs {
        endogenous: Mat::from_fn(N, 1, |i, _| a(i)),
        exogenous: Mat::from_fn(N, 2, |i, j| if j == 0 { 1.0 } else { x(i) }),
        instruments: Mat::from_fn(N, 2, |i, j| if j == 0 { z(i) } else { z(i) * z(i) }),
    }
}

fn input<'a>(y: &'a [f64], d: &'a Designs) -> IvInput<'a> {
    IvInput {
        outcome: y,
        endogenous: d.endogenous.as_ref(),
        exogenous: d.exogenous.as_ref(),
        instruments: d.instruments.as_ref(),
        weight: None,
        cluster: None,
    }
}

/// The code of a bad column beside the outcome, which fixes the number of
/// persons, so an empty column is one of the wrong length.
fn beside(bad: BadInput) -> &'static str {
    match bad {
        BadInput::Empty => "input.length",
        other => other.code(),
    }
}

#[test]
fn two_stage_estimators_refuse_bad_columns() {
    let d = designs();
    let (y, yb) = (outcome(), binary());
    assert_rejects_bad_input_with_codes("two_sls outcome", BadInput::code, |bad| {
        (bad != BadInput::Unsorted && bad != BadInput::Mismatched).then(|| {
            let c = bad.column(&y);
            let n = c.len();
            let d = Designs {
                endogenous: Mat::from_fn(n, 1, |i, _| a(i)),
                exogenous: Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { x(i) }),
                instruments: Mat::from_fn(n, 2, |i, j| if j == 0 { z(i) } else { z(i) * z(i) }),
            };
            two_sls(&input(&c, &d), &IvOptions::default()).map(|_| ())
        })
    });
    assert_rejects_bad_input_with_codes("two_sls weight", beside, |bad| {
        (bad != BadInput::Unsorted).then(|| {
            let c = bad.column(&vec![1.0; N]);
            CaseWeights::new(&c).map_err(Error::from).and_then(|w| {
                let i = IvInput {
                    weight: Some(w),
                    ..input(&y, &d)
                };
                two_sls(&i, &IvOptions::default()).map(|_| ())
            })
        })
    });
    assert_rejects_bad_input_with_codes("tsri outcome", beside, |bad| {
        (bad != BadInput::Unsorted && bad != BadInput::Empty).then(|| {
            let c = bad.column(&yb);
            if c.len() == N {
                tsri(&input(&c, &d), &TsriOptions::default()).map(|_| ())
            } else {
                let i = IvInput {
                    outcome: &c,
                    ..input(&yb, &d)
                };
                tsri(&i, &TsriOptions::default()).map(|_| ())
            }
        })
    });
    // A design with a value that is not finite.
    let mut bad = designs();
    bad.instruments[(3, 1)] = f64::NAN;
    let error = two_sls(&input(&y, &bad), &IvOptions::default()).unwrap_err();
    assert_eq!(error.code(), "input.not_finite");
    // A design of another number of rows.
    let short = Mat::from_fn(N - 1, 1, |i, _| a(i));
    let i = IvInput {
        endogenous: short.as_ref(),
        ..input(&y, &d)
    };
    assert_eq!(
        two_sls(&i, &IvOptions::default()).unwrap_err().code(),
        "input.length"
    );
}

#[test]
fn the_wald_estimator_refuses_bad_columns() {
    let (y, e) = (outcome(), (0..N).map(a).collect::<Vec<f64>>());
    let instrument: Vec<bool> = (0..N).map(|i| z(i) > 0.0).collect();
    let base = WaldInput {
        outcome: &y,
        exposure: &e,
        instrument: &instrument,
        weight: None,
        cluster: None,
    };
    for (name, good) in [("outcome", &y), ("exposure", &e)] {
        assert_rejects_bad_input_with_codes(&format!("wald_iv {name}"), beside, |bad| {
            (bad != BadInput::Unsorted).then(|| {
                let c = bad.column(good);
                let i = if name == "outcome" {
                    WaldInput {
                        outcome: &c,
                        ..base
                    }
                } else {
                    WaldInput {
                        exposure: &c,
                        ..base
                    }
                };
                wald_iv(&i, &WaldOptions::default()).map(|_| ())
            })
        });
    }
    // One value of the instrument only.
    let all = vec![true; N];
    let error = wald_iv(
        &WaldInput {
            instrument: &all,
            ..base
        },
        &WaldOptions::default(),
    )
    .unwrap_err();
    assert_eq!(error.code(), "causal.invalid");
    // An instrument that does not move the exposure: no effect.
    let flat = vec![0.5; N];
    let r = wald_iv(
        &WaldInput {
            exposure: &flat,
            ..base
        },
        &WaldOptions::default(),
    )
    .expect("wald_iv");
    assert!(r.effect.is_none());
    assert_eq!(r.exposure_difference.estimate, 0.0);
    // Its Fieller set holds every effect or none, as the instrument's effect
    // on the outcome is or is not significant.
    assert!(matches!(
        r.fieller,
        Some(ConfidenceSet::WholeLine | ConfidenceSet::Empty)
    ));
}

#[test]
fn an_unidentified_or_collinear_model_is_refused() {
    let y = outcome();
    let d = designs();
    let one = Mat::from_fn(N, 1, |i, _| z(i));
    let two = Mat::from_fn(N, 2, |i, j| a(i) + j as f64 * x(i));
    let under = IvInput {
        endogenous: two.as_ref(),
        instruments: one.as_ref(),
        ..input(&y, &d)
    };
    let error = two_sls(&under, &IvOptions::default()).unwrap_err();
    assert_eq!(error.code(), "causal.invalid", "{error}");
    let collinear = Mat::from_fn(N, 2, |i, j| z(i) * (1.0 + j as f64));
    let i = IvInput {
        instruments: collinear.as_ref(),
        ..input(&y, &d)
    };
    assert_eq!(
        two_sls(&i, &IvOptions::default()).unwrap_err().code(),
        "causal.singular"
    );
    // An instrument that is an exogenous regressor gives a singular X_hat.
    let copy = Mat::from_fn(N, 1, |i, _| x(i));
    let i = IvInput {
        instruments: copy.as_ref(),
        ..input(&y, &d)
    };
    assert_eq!(
        two_sls(&i, &IvOptions::default()).unwrap_err().code(),
        "causal.singular"
    );
    let gamma = tsri(
        &input(&y, &d),
        &TsriOptions {
            family: Family::Gamma,
            ..TsriOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(gamma.code(), "causal.invalid");
}

#[test]
fn persons_of_weight_zero_leave_the_estimate() {
    let y = outcome();
    let d = designs();
    let mut w = vec![1.0; N];
    for v in w.iter_mut().skip(50) {
        *v = 0.0;
    }
    let weighted = two_sls(
        &IvInput {
            weight: Some(CaseWeights::new(&w).unwrap()),
            ..input(&y, &d)
        },
        &IvOptions::default(),
    )
    .expect("weighted");
    let m = 50;
    let sub = Designs {
        endogenous: Mat::from_fn(m, 1, |i, _| a(i)),
        exogenous: Mat::from_fn(m, 2, |i, j| if j == 0 { 1.0 } else { x(i) }),
        instruments: Mat::from_fn(m, 2, |i, j| if j == 0 { z(i) } else { z(i) * z(i) }),
    };
    let dropped = two_sls(&input(&y[..m], &sub), &IvOptions::default()).expect("dropped");
    assert_eq!(weighted.df_residual, dropped.df_residual);
    for (p, q) in weighted.coefficients.iter().zip(&dropped.coefficients) {
        assert!((p - q).abs() <= 1e-12 * q.abs().max(1.0), "{p} against {q}");
    }
    let (f1, f2) = (
        weighted.first_stage[0].f.statistic.unwrap(),
        dropped.first_stage[0].f.statistic.unwrap(),
    );
    assert!((f1 - f2).abs() <= 1e-10 * f2);
    for e in 0..9 {
        let (p, q) = (
            weighted.robust_covariance.get(e / 3, e % 3).unwrap(),
            dropped.robust_covariance.get(e / 3, e % 3).unwrap(),
        );
        assert!(
            (p - q).abs() <= 1e-12 * q.abs().max(1e-3),
            "{p} against {q}"
        );
    }
}

#[test]
fn the_tables_report_what_the_fits_have() {
    let (y, yb) = (outcome(), binary());
    let d = designs();
    let fit = two_sls(&input(&y, &d), &IvOptions::default()).expect("two_sls");
    assert_eq!(fit.tidy().unwrap().variance(), VarianceKind::ModelBased);
    assert!(
        fit.coefficients(epistat_core::Level::default(), VarianceKind::Replicate)
            .is_err()
    );
    assert_eq!(fit.names()[0], "endogenous0");
    let r = tsri(&input(&yb, &d), &TsriOptions::default()).expect("tsri");
    assert!(
        r.coefficients(epistat_core::Level::default(), VarianceKind::ModelBased)
            .is_err()
    );
    let table = r.tidy().unwrap();
    assert!(table.exp().is_some(), "log odds ratios");
    assert_eq!(r.names()[3], "residual0");
}

#[test]
fn the_weak_instrument_tests_refuse_what_they_do_not_do() {
    let y = outcome();
    let d = designs();
    let two = Mat::from_fn(N, 2, |i, j| a(i) + j as f64 * x(i));
    let i = IvInput {
        endogenous: two.as_ref(),
        ..input(&y, &d)
    };
    let ar = anderson_rubin(&i, &AndersonRubinOptions::default()).unwrap_err();
    assert_eq!(ar.code(), "causal.invalid", "{ar}");
    let clr = conditional_lr(&i, &ClrOptions::default()).unwrap_err();
    assert_eq!(clr.code(), "causal.invalid", "{clr}");
    let cluster: Vec<u32> = (0..N).map(|i| u32::try_from(i % 6).unwrap()).collect();
    let clustered = IvInput {
        cluster: Some(&cluster),
        ..input(&y, &d)
    };
    let error = conditional_lr(&clustered, &ClrOptions::default()).unwrap_err();
    assert_eq!(error.code(), "causal.invalid", "{error}");
    let error = anderson_rubin(
        &input(&y, &d),
        &AndersonRubinOptions {
            variance: VarianceKind::Replicate,
            ..AndersonRubinOptions::default()
        },
    )
    .unwrap_err();
    assert_eq!(error.code(), "causal.invalid", "{error}");
    assert_rejects_bad_input_with_codes("anderson_rubin weight", beside, |bad| {
        (bad != BadInput::Unsorted).then(|| {
            let c = bad.column(&vec![1.0; N]);
            CaseWeights::new(&c).map_err(Error::from).and_then(|w| {
                let i = IvInput {
                    weight: Some(w),
                    ..input(&y, &d)
                };
                anderson_rubin(&i, &AndersonRubinOptions::default()).map(|_| ())
            })
        })
    });
    // Collinear instruments.
    let collinear = Mat::from_fn(N, 2, |i, j| z(i) * (1.0 + j as f64));
    let i = IvInput {
        instruments: collinear.as_ref(),
        ..input(&y, &d)
    };
    let error = anderson_rubin(&i, &AndersonRubinOptions::default()).unwrap_err();
    assert_eq!(error.code(), "causal.singular", "{error}");
}

/// The finite ends of a set.
fn ends(set: &ConfidenceSet) -> Vec<f64> {
    match *set {
        ConfidenceSet::Interval { lower, upper } | ConfidenceSet::TwoRays { lower, upper } => {
            vec![lower, upper]
        }
        ConfidenceSet::Above(v) | ConfidenceSet::Below(v) => vec![v],
        _ => Vec::new(),
    }
}

#[test]
fn the_tests_reject_the_ends_of_their_sets_at_their_level() {
    let y = outcome();
    let d = designs();
    let cluster: Vec<u32> = (0..N).map(|i| u32::try_from(i % 12).unwrap()).collect();
    let one = Mat::from_fn(N, 1, |i, _| z(i));
    let robust = IvInput {
        instruments: one.as_ref(),
        cluster: Some(&cluster),
        ..input(&y, &d)
    };
    let cases = [
        (input(&y, &d), VarianceKind::ModelBased),
        (robust, VarianceKind::Robust),
    ];
    for (i, variance) in cases {
        let opts = AndersonRubinOptions {
            variance,
            adjustment: SandwichAdjustment::Hc1,
            ..AndersonRubinOptions::default()
        };
        let set = anderson_rubin(&i, &opts).unwrap().set.expect("a set");
        let ends = ends(&set);
        assert_eq!(ends.len(), 2, "{set:?}");
        for end in ends {
            let at = anderson_rubin(&i, &AndersonRubinOptions { null: end, ..opts }).unwrap();
            let p = at.test.p_value.unwrap();
            assert!((p - 0.05).abs() < 1e-9, "{variance:?}: p {p} at {end}");
        }
    }
    let i = input(&y, &d);
    let set = conditional_lr(&i, &ClrOptions::default())
        .unwrap()
        .set
        .expect("a set");
    for end in ends(&set) {
        let at = conditional_lr(
            &i,
            &ClrOptions {
                null: end,
                ..ClrOptions::default()
            },
        )
        .unwrap();
        let p = at.test.p_value.unwrap();
        assert!((p - 0.05).abs() < 1e-9, "CLR: p {p} at {end}");
    }
    // With one instrument both statistics are 0 at the two-stage least
    // squares estimate, which both sets hold, up to the rounding of the
    // reduced form, of the order of 1e-14 here.
    let just = IvInput {
        instruments: one.as_ref(),
        ..input(&y, &d)
    };
    let beta = two_sls(&just, &IvOptions::default()).unwrap().coefficients[0];
    let ar = anderson_rubin(
        &just,
        &AndersonRubinOptions {
            null: beta,
            ..AndersonRubinOptions::default()
        },
    )
    .unwrap();
    assert!(ar.test.statistic.unwrap() < 1e-10, "{:?}", ar.test);
    assert!(ar.set.unwrap().contains(beta));
    let clr = conditional_lr(
        &just,
        &ClrOptions {
            null: beta,
            ..ClrOptions::default()
        },
    )
    .unwrap();
    assert!(clr.test.statistic.unwrap() < 1e-10, "{:?}", clr.test);
}

#[test]
fn the_fieller_set_is_the_robust_anderson_rubin_set() {
    let (y, e) = (outcome(), (0..N).map(a).collect::<Vec<f64>>());
    let instrument: Vec<bool> = (0..N).map(|i| z(i) > 0.0).collect();
    let w: Vec<f64> = (0..N).map(|i| 0.5 + (i % 4) as f64 / 3.0).collect();
    let cluster: Vec<u32> = (0..N).map(|i| u32::try_from(i % 15).unwrap()).collect();
    let endogenous = Mat::from_fn(N, 1, |i, _| e[i]);
    let intercept = Mat::from_fn(N, 1, |_, _| 1.0);
    let z1 = Mat::from_fn(N, 1, |i, _| f64::from(u8::from(instrument[i])));
    for clustered in [false, true] {
        let cluster = clustered.then_some(cluster.as_slice());
        let weight = Some(CaseWeights::new(&w).unwrap());
        let wald = wald_iv(
            &WaldInput {
                outcome: &y,
                exposure: &e,
                instrument: &instrument,
                weight,
                cluster,
            },
            &WaldOptions::default(),
        )
        .unwrap();
        let ar = anderson_rubin(
            &IvInput {
                outcome: &y,
                endogenous: endogenous.as_ref(),
                exogenous: intercept.as_ref(),
                instruments: z1.as_ref(),
                weight,
                cluster,
            },
            &AndersonRubinOptions {
                variance: VarianceKind::Robust,
                // wald_iv's clustered variance has the factor G / (G - 1).
                adjustment: if clustered {
                    SandwichAdjustment::ClusterCount
                } else {
                    SandwichAdjustment::None
                },
                ..AndersonRubinOptions::default()
            },
        )
        .unwrap();
        let (f, r) = (wald.fieller.unwrap(), ar.set.unwrap());
        assert!(f.contains(wald.effect.unwrap().estimate));
        let (fe, re) = (ends(&f), ends(&r));
        assert_eq!(std::mem::discriminant(&f), std::mem::discriminant(&r));
        for (p, q) in fe.iter().zip(&re) {
            assert!((p - q).abs() <= 1e-12 * q.abs().max(1.0), "{p} against {q}");
        }
    }
}
