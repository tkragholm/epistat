//! A robust covariance from one cluster is undefined, and so are the standard
//! errors and the limits formed with it, from a table and from bound data. An
//! aliased coefficient is a different matter: it counts as 0 and leaves every
//! standard error as it is without the column.

use epistat_core::{Prediction, StandardErrors, Table};
use epistat_linalg::Mat;
use epistat_linalg::design::Terms;
use epistat_survival::cox::CoxResidualKind;
use epistat_survival::cox::predict::CoxPredictType;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::cox::{
    CoxPredictOptions, CoxSurvfitOptions, FittedModel, NewData, PathData, ResidualOptions, predict,
    predict_terms, residuals, survfit, survfit_paths,
};
use epistat_survival::prelude::*;

use crate::common::{cox, defined, fit};

const STOP: [f64; 8] = [1., 2., 3., 4., 5., 6., 7., 8.];
const STATUS: [i32; 8] = [1, 1, 0, 1, 1, 0, 1, 1];
const X: [f64; 8] = [0.5, 1.5, -1.0, 0.2, 2.0, -0.7, 1.1, 0.3];

fn with_se() -> CoxPredictOptions {
    CoxPredictOptions {
        se: StandardErrors::Compute,
        ..CoxPredictOptions::default()
    }
}

#[test]
fn one_cluster_gives_no_standard_error_from_a_table() {
    let data = |clusters: u32| {
        Table::builder()
            .col("time", STOP.to_vec())
            .col("status", STATUS.to_vec())
            .col("x", X.to_vec())
            .col("id", (0..8u32).map(|i| i % clusters).collect::<Vec<_>>())
            .build()
            .unwrap()
    };
    for (clusters, has_se) in [(1, false), (4, true)] {
        let data = data(clusters);
        let model = Cox::new(Surv::right("time", "status"))
            .terms(Terms::new().numeric("x"))
            .cluster("id")
            .fit(&data)
            .unwrap();
        for what in [
            Prediction::Link,
            Prediction::Response,
            Prediction::survival(5.0),
            Prediction::risk(5.0),
        ] {
            let table = model.predict(&data, what).unwrap();
            let column = |name: &str| table.f64(name).unwrap().iter().collect::<Vec<_>>();
            assert!(column("estimate").iter().all(Option::is_some), "{what:?}");
            for name in ["se", "lower", "upper"] {
                assert!(
                    column(name).iter().all(|v| v.is_some() == has_se),
                    "{clusters} clusters, {what:?}, {name}"
                );
            }
        }
    }
}

#[test]
fn one_cluster_gives_no_standard_error_from_bound_data() {
    let data = SurvData::builder(&STOP, &STATUS)
        .cluster(&[7; 8])
        .build()
        .unwrap();
    let x = Mat::from_fn(8, 1, |i, _| X[i]);
    let model = fit(&data, x.as_ref(), &cox()).unwrap();
    let fitted = FittedModel::new(&model, &data, x.as_ref()).unwrap();
    for kind in [
        CoxPredictType::LinearPredictor,
        CoxPredictType::Risk,
        CoxPredictType::Expected,
        CoxPredictType::Survival,
    ] {
        let p = predict(&fitted, kind, None, &with_se()).unwrap();
        assert!(p.fit().iter().all(|v| v.is_finite()), "{kind:?}");
        assert!(p.se().unwrap().iter().all(Option::is_none), "{kind:?}");
    }
    let terms = predict_terms(&fitted, &[&[0]], None, &with_se()).unwrap();
    assert!(terms.se().unwrap().iter().all(Option::is_none));

    let new = NewData::new(x.as_ref());
    let curves = survfit(&fitted, &new, &CoxSurvfitOptions::default()).unwrap();
    for curve in curves.curves() {
        assert!(curve.survival().iter().all(|v| v.is_finite()));
        for values in [curve.se(), curve.lower(), curve.upper()] {
            assert!(values.unwrap().iter().all(Option::is_none));
        }
    }
    let paths = PathData {
        x: x.as_ref(),
        id: &[0, 1, 2, 3, 4, 5, 6, 7],
        start: &[0.0; 8],
        stop: &STOP,
        stratum: None,
        offset: None,
    };
    let curves = survfit_paths(&fitted, &paths, &CoxSurvfitOptions::default()).unwrap();
    for curve in curves.curves() {
        for values in [curve.se(), curve.lower(), curve.upper()] {
            assert!(values.unwrap().iter().all(Option::is_none));
        }
    }
}

#[test]
fn an_aliased_column_changes_nothing() {
    let data = SurvData::builder(&STOP, &STATUS).build().unwrap();
    let alone = Mat::from_fn(8, 1, |i, _| X[i]);
    // The second column is constant, so it has no coefficient.
    let both = Mat::from_fn(8, 2, |i, j| if j == 0 { X[i] } else { 3.0 });
    let models = [&alone, &both].map(|x| fit(&data, x.as_ref(), &cox()).unwrap());
    assert!(models[1].estimates()[1].is_none());
    let bits = |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let results = [(&alone, &models[0]), (&both, &models[1])].map(|(x, model)| {
        let fitted = FittedModel::new(model, &data, x.as_ref()).unwrap();
        let mut out = Vec::new();
        for kind in [
            CoxPredictType::LinearPredictor,
            CoxPredictType::Risk,
            CoxPredictType::Expected,
            CoxPredictType::Survival,
        ] {
            let p = predict(&fitted, kind, None, &with_se()).unwrap();
            out.push(bits(p.fit().to_vec()));
            out.push(bits(defined(p.se())));
        }
        let new = NewData::new(x.as_ref());
        let curves = survfit(&fitted, &new, &CoxSurvfitOptions::default()).unwrap();
        for curve in curves.curves() {
            out.push(bits(curve.survival().to_vec()));
            out.push(bits(defined(curve.se())));
        }
        let kind = CoxResidualKind::ScaledSchoenfeld;
        let scaled = residuals(&data, x.as_ref(), model, &ResidualOptions::new(kind)).unwrap();
        out.push(bits(scaled.columns()[0].clone().unwrap()));
        out
    });
    assert_eq!(results[0], results[1]);
}
