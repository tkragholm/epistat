//! The closed-form gradients against finite differences, the defaults of the
//! optional inputs, the order of the rows, and the errors.
//!
//! Gradient tolerance. A central difference at step `h` has a truncation
//! error of about `h² |f'''| / 6` and a rounding error of about `ε |f| / h`;
//! with `h = 1e-5` (relative) both are below `1e-8` of the gradient's scale in
//! these data, where `|f|` is a few thousand and the gradient's entries are
//! at least of order 1. The comparison is at `1e-6` of the largest entry.

use crate::common;

use common::{simulate, view};
use epistat_core::{Classify, Concept, Fitted, InputError, Label};
use epistat_glm::{Family, Link};
use epistat_linalg::Mat;
use epistat_mixed::Quadrature;
use epistat_mixed::{Criterion, Error, Glmm, Lmm};
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

#[test]
fn the_lmm_gradient_is_the_derivative_of_the_criterion() {
    let d = simulate(400, "gaussian", 1);
    for criterion in [Criterion::Reml, Criterion::Ml] {
        for slope in [None, Some(&d.slope[..])] {
            let model = Lmm::new().criterion(criterion);
            let theta: Vec<f64> = if slope.is_some() {
                vec![0.7, 0.2, 0.25]
            } else {
                vec![0.6]
            };
            let at = |t: &[f64]| {
                model
                    .evaluate_data(
                        &view(
                            d.x.as_ref(),
                            &d.y,
                            &d.cluster,
                            slope,
                            Some(&d.weights),
                            Some(&d.offset),
                        )
                        .unwrap(),
                        t,
                    )
                    .unwrap()
            };
            let got = at(&theta).gradient().to_vec();
            let mut fd = vec![0.0; theta.len()];
            for j in 0..theta.len() {
                let h = 1e-5;
                let (mut a, mut b) = (theta.clone(), theta.clone());
                a[j] += h;
                b[j] -= h;
                fd[j] = (at(&a).criterion() - at(&b).criterion()) / (2.0 * h);
            }
            let scale = largest(&fd).max(1.0);
            for j in 0..theta.len() {
                assert!(
                    (got[j] - fd[j]).abs() <= 1e-6 * scale,
                    "{criterion:?} {j}: {got:?} against {fd:?}"
                );
            }
        }
    }
}

#[test]
fn the_glmm_gradient_is_the_derivative_of_the_likelihood() {
    for (kind, family, link) in [
        ("binomial", Family::Binomial, Link::Logit),
        ("poisson", Family::Poisson, Link::Log),
    ] {
        let d = simulate(300, kind, 2);
        for nodes in [1, 7] {
            let model = Glmm::new(family, link).quadrature(Quadrature::Adaptive(nodes));
            let par = [0.7, 0.25, 0.45, -0.35];
            let at = |p: &[f64]| {
                model
                    .evaluate_data(
                        &view(
                            d.x.as_ref(),
                            &d.y,
                            &d.cluster,
                            None,
                            Some(&d.weights),
                            Some(&d.offset),
                        )
                        .unwrap(),
                        p[0],
                        &p[1..],
                    )
                    .unwrap()
            };
            let got = at(&par).gradient().to_vec();
            let mut fd = vec![0.0; par.len()];
            for j in 0..par.len() {
                let h = 1e-5;
                let (mut a, mut b) = (par.to_vec(), par.to_vec());
                a[j] += h;
                b[j] -= h;
                fd[j] = -2.0 * (at(&a).log_likelihood() - at(&b).log_likelihood()) / (2.0 * h);
            }
            let scale = largest(&fd).max(1.0);
            for j in 0..par.len() {
                assert!(
                    (got[j] - fd[j]).abs() <= 1e-6 * scale,
                    "{kind} {nodes} {j}: {got:?} against {fd:?}"
                );
            }
        }
    }
}

#[test]
fn absent_weights_and_offset_are_ones_and_zeros() {
    let d = simulate(200, "gaussian", 3);
    let (ones, zeros) = (vec![1.0; d.y.len()], vec![0.0; d.y.len()]);
    let model = Lmm::new().criterion(Criterion::Reml);
    let a = model
        .fit_data(&view(d.x.as_ref(), &d.y, &d.cluster, Some(&d.slope), None, None).unwrap())
        .unwrap();
    let b = model
        .fit_data(
            &view(
                d.x.as_ref(),
                &d.y,
                &d.cluster,
                Some(&d.slope),
                Some(&ones),
                Some(&zeros),
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(a.estimates(), b.estimates());
    assert_eq!(a.theta(), b.theta());
    assert_eq!(a.criterion().to_bits(), b.criterion().to_bits());
    let d = simulate(200, "binomial", 3);
    let (ones, zeros) = (vec![1.0; d.y.len()], vec![0.0; d.y.len()]);
    let model = Glmm::new(Family::Binomial, Link::Logit).quadrature(Quadrature::Adaptive(3));
    let a = model
        .fit_data(&view(d.x.as_ref(), &d.y, &d.cluster, None, None, None).unwrap())
        .unwrap();
    let b = model
        .fit_data(
            &view(
                d.x.as_ref(),
                &d.y,
                &d.cluster,
                None,
                Some(&ones),
                Some(&zeros),
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(a.estimates(), b.estimates());
    assert_eq!(a.theta().to_bits(), b.theta().to_bits());
    assert_eq!(a.log_likelihood().to_bits(), b.log_likelihood().to_bits());
}

#[test]
fn the_order_of_the_rows_does_not_matter() {
    let d = simulate(300, "poisson", 4);
    let n = d.y.len();
    let order: Vec<usize> = (0..n).rev().collect();
    let pick = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let x = Mat::from_fn(n, 3, |i, j| d.x[(order[i], j)]);
    let cluster: Vec<u32> = order.iter().map(|&i| d.cluster[i]).collect();
    let model = Glmm::new(Family::Poisson, Link::Log).quadrature(Quadrature::Adaptive(5));
    let a = model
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
    let b = model
        .fit_data(
            &view(
                x.as_ref(),
                &pick(&d.y),
                &cluster,
                None,
                Some(&pick(&d.weights)),
                Some(&pick(&d.offset)),
            )
            .unwrap(),
        )
        .unwrap();
    assert_eq!(a.groups(), b.groups());
    for (u, v) in a
        .estimates()
        .iter()
        .chain(a.modes())
        .zip(b.estimates().iter().chain(b.modes()))
    {
        assert!((u - v).abs() < 1e-8 * (1.0 + v.abs()));
    }
    let d = simulate(300, "gaussian", 4);
    let x = Mat::from_fn(d.y.len(), 3, |i, j| d.x[(d.y.len() - 1 - i, j)]);
    let rev = |v: &[f64]| v.iter().rev().copied().collect::<Vec<f64>>();
    let cluster: Vec<u32> = d.cluster.iter().rev().copied().collect();
    let model = Lmm::new().criterion(Criterion::Ml);
    let a = model
        .fit_data(
            &view(
                d.x.as_ref(),
                &d.y,
                &d.cluster,
                Some(&d.slope),
                Some(&d.weights),
                None,
            )
            .unwrap(),
        )
        .unwrap();
    let b = model
        .fit_data(
            &view(
                x.as_ref(),
                &rev(&d.y),
                &cluster,
                Some(&rev(&d.slope)),
                Some(&rev(&d.weights)),
                None,
            )
            .unwrap(),
        )
        .unwrap();
    for (u, v) in a
        .estimates()
        .iter()
        .chain(a.theta())
        .zip(b.estimates().iter().chain(b.theta()))
    {
        assert!((u - v).abs() < 1e-8 * (1.0 + v.abs()));
    }
}

#[test]
fn a_model_without_cluster_variation_is_singular() {
    // Every cluster has the same mean, so the random intercept vanishes.
    let n = 400;
    let x = Mat::from_fn(n, 1, |_, _| 1.0);
    let cluster: Vec<u32> = (0..n).map(|i| u32::try_from(i / 4).unwrap()).collect();
    let y: Vec<f64> = (0..n).map(|i| [1.0, -1.0, 0.5, -0.5][i % 4]).collect();
    let fit = Lmm::new()
        .criterion(Criterion::Reml)
        .fit_data(&view(x.as_ref(), &y, &cluster, None, None, None).unwrap())
        .unwrap();
    assert!(fit.singular());
    assert_eq!(fit.theta(), [0.0]);
    assert_eq!(fit.icc(), Some(0.0));
    assert!(fit.modes().iter().all(|&b| b == 0.0));
    let yb: Vec<f64> = (0..n).map(|i| [1.0, 0.0, 1.0, 0.0][i % 4]).collect();
    let fit = Glmm::new(Family::Binomial, Link::Logit)
        .quadrature(Quadrature::Adaptive(1))
        .fit_data(&view(x.as_ref(), &yb, &cluster, None, None, None).unwrap())
        .unwrap();
    assert!(fit.singular());
    assert_eq!(fit.theta().to_bits(), 0.0_f64.to_bits());
    assert_eq!(fit.theta_se(), None);
    assert!(fit.covariance().get(0, 0).is_some());
}

#[test]
fn invalid_input_is_an_error() {
    let d = simulate(50, "binomial", 5);
    let n = d.y.len();
    let lmm = Lmm::new().criterion(Criterion::Reml);
    let glmm = Glmm::new(Family::Binomial, Link::Logit).quadrature(Quadrature::Adaptive(1));
    let data = view(d.x.as_ref(), &d.y, &d.cluster, None, None, None).unwrap();
    assert!(matches!(
        view(d.x.as_ref(), &d.y[1..], &d.cluster, None, None, None),
        Err(Error::Input(InputError::Length { what: "y", .. }))
    ));
    let mut w = vec![1.0; n];
    w[3] = 0.0;
    assert!(matches!(
        view(d.x.as_ref(), &d.y, &d.cluster, None, Some(&w), None),
        Err(Error::Input(InputError::Domain {
            what: "weights",
            row: Some(3),
            ..
        }))
    ));
    w[3] = -1.0;
    assert!(matches!(
        view(d.x.as_ref(), &d.y, &d.cluster, None, Some(&w), None),
        Err(Error::Input(InputError::Domain {
            what: "weights",
            row: Some(3),
            ..
        }))
    ));
    let mut y = d.y.clone();
    y[2] = f64::NAN;
    assert!(matches!(
        view(d.x.as_ref(), &y, &d.cluster, None, None, None),
        Err(Error::Input(InputError::NotFinite {
            what: "y",
            row: 2,
            column: None
        }))
    ));
    y[2] = 1.5;
    let outside = view(d.x.as_ref(), &y, &d.cluster, None, None, None).unwrap();
    assert!(matches!(
        glmm.fit_data(&outside).map_err(Error::from),
        Err(Error::Response { row: 2, .. })
    ));
    let doubled = Mat::from_fn(n, 4, |i, j| {
        if j == 3 {
            2.0 * d.x[(i, 1)]
        } else {
            d.x[(i, j)]
        }
    });
    assert_eq!(
        Error::from(
            lmm.fit_data(&view(doubled.as_ref(), &d.y, &d.cluster, None, None, None).unwrap())
                .unwrap_err()
        ),
        Error::RankDeficient
    );
    for (family, link) in [
        (Family::Gaussian, Link::Identity),
        (Family::Binomial, Link::Probit),
    ] {
        assert!(matches!(
            Glmm::new(family, link)
                .quadrature(Quadrature::Adaptive(1))
                .fit_data(&data)
                .map_err(Error::from),
            Err(Error::Unsupported { .. })
        ));
    }
    let sloped = view(d.x.as_ref(), &d.y, &d.cluster, Some(&d.slope), None, None).unwrap();
    assert!(matches!(
        glmm.fit_data(&sloped).map_err(Error::from),
        Err(Error::Unsupported { .. })
    ));
    for nodes in [0, 101] {
        assert!(matches!(
            Glmm::new(Family::Binomial, Link::Logit)
                .quadrature(Quadrature::Adaptive(nodes))
                .fit_data(&data)
                .map_err(Error::from),
            Err(Error::Input(InputError::Domain { what: "nodes", .. }))
        ));
    }
    let small = Mat::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });
    let small = view(
        small.as_ref(),
        &[1.0, 2.0, 3.0],
        &[1, 1, 2],
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(
        Error::from(lmm.fit_data(&small).unwrap_err()),
        Error::Input(InputError::TooFew {
            what: "rows, more than the coefficients",
            found: 3,
            needed: 4
        })
    );
    assert!(matches!(
        lmm.evaluate_data(&sloped, &[1.0]),
        Err(Error::Input(InputError::Length {
            what: "theta",
            expected: 3,
            found: 1
        }))
    ));
    assert!(matches!(
        glmm.evaluate_data(&data, f64::NAN, &[0.0; 3]),
        Err(Error::Input(InputError::NotFinite { what: "theta", .. }))
    ));
    let bad = lmm.clone().tolerance(0.0);
    assert!(matches!(
        bad.fit_data(&data).map_err(Error::from),
        Err(Error::Input(InputError::Domain {
            what: "tolerance",
            ..
        }))
    ));
    let bad = lmm.max_iterations(0);
    assert!(matches!(
        bad.fit_data(&data).map_err(Error::from),
        Err(Error::Input(InputError::Domain {
            what: "max_iterations",
            ..
        }))
    ));
}

/// Every entry point refuses an empty, non-finite or short column with the
/// shared input codes. The data have no order, so an unsorted column is not
/// a fault. An empty response beside a design with rows is a length error.
#[test]
fn the_entry_points_refuse_bad_columns_with_the_shared_codes() {
    let gaussian = simulate(40, "gaussian", 6);
    let binary = simulate(40, "binomial", 6);
    let code = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    };
    let spoil = |bad: BadInput, y: &[f64]| match bad {
        BadInput::Unsorted => None,
        _ => Some(bad.column(y)),
    };
    let lmm = Lmm::default();
    let glmm = Glmm::new(Family::Binomial, Link::Logit).quadrature(Quadrature::Adaptive(3));
    for (label, column) in [("y", 0), ("slope", 1), ("weights", 2), ("offset", 3)] {
        let d = &gaussian;
        let call = |bad: BadInput, evaluate: bool| {
            let mut columns = [
                d.y.clone(),
                d.slope.clone(),
                d.weights.clone(),
                d.offset.clone(),
            ];
            columns[column] = spoil(bad, &columns[column])?;
            let [y, slope, weights, offset] = &columns;
            let data = view(
                d.x.as_ref(),
                y,
                &d.cluster,
                Some(slope),
                Some(weights),
                Some(offset),
            );
            Some(data.and_then(|data| {
                if evaluate {
                    lmm.evaluate_data(&data, &[0.5, 0.1, 0.4])
                } else {
                    lmm.fit_data(&data).map_err(Error::from)
                }
            }))
        };
        assert_rejects_bad_input_with_codes(&format!("Lmm::fit {label}"), code, |bad| {
            call(bad, false)
        });
        assert_rejects_bad_input_with_codes(&format!("Lmm::evaluate {label}"), code, |bad| {
            call(bad, true)
        });
    }
    for (label, column) in [("y", 0), ("weights", 1), ("offset", 2)] {
        let d = &binary;
        let call = |bad: BadInput, evaluate: bool| {
            let mut columns = [d.y.clone(), d.weights.clone(), d.offset.clone()];
            columns[column] = spoil(bad, &columns[column])?;
            let [y, weights, offset] = &columns;
            let data = view(
                d.x.as_ref(),
                y,
                &d.cluster,
                None,
                Some(weights),
                Some(offset),
            );
            Some(data.and_then(|data| {
                if evaluate {
                    glmm.evaluate_data(&data, 0.5, &[0.1, 0.2, 0.3])
                } else {
                    glmm.fit_data(&data).map_err(Error::from)
                }
            }))
        };
        assert_rejects_bad_input_with_codes(&format!("Glmm::fit {label}"), code, |bad| {
            call(bad, false)
        });
        assert_rejects_bad_input_with_codes(&format!("Glmm::evaluate {label}"), code, |bad| {
            call(bad, true)
        });
    }
    // A design without rows is empty.
    let none = Mat::<f64>::zeros(0, 3);
    assert_eq!(
        view(none.as_ref(), &[], &[], None, None, None)
            .map(|_| ())
            .unwrap_err()
            .code(),
        Concept::Empty
    );
}

#[test]
fn every_fit_gives_a_table_and_its_modes_by_label() {
    use epistat_core::{EffectScale, Tidy};
    let d = simulate(50, "binomial", 5);
    let data = view(d.x.as_ref(), &d.y, &d.cluster, None, None, None).unwrap();
    // The default policy refuses a fit that did not converge.
    let fit = Glmm::binomial().fit_data(&data).unwrap();
    assert_eq!(fit.diagnostics().converged(), Some(true));
    let table = fit.tidy().unwrap();
    assert_eq!(table.effect(), EffectScale::LogOddsRatio);
    assert_eq!(table.len(), fit.estimates().len());
    let label = fit.groups().get(2).unwrap();
    assert_eq!(fit.mode(label), Some(fit.modes()[2]));
    assert_eq!(fit.mode(Label::Integer(i64::from(u32::MAX))), None);
    assert!(fit.glance().aic.is_some());
    let theta = fit.theta();
    let evaluated = Glmm::binomial()
        .evaluate_data(&data, theta, fit.estimates())
        .unwrap();
    // An evaluation optimises nothing, so it reports no convergence.
    assert_eq!(evaluated.diagnostics().convergence(), None);
    let lmm = Lmm::default().fit_data(&data).unwrap();
    let q = lmm.random_covariance().dim();
    assert_eq!(
        lmm.mode(lmm.groups().get(0).unwrap()),
        Some(&lmm.modes()[..q])
    );
}
