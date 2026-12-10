//! A Cox fit whose likelihood is monotone in a column keeps the estimates of
//! the other columns, and the uses that need the whole linear predictor
//! refuse it rather than read the diverging coefficient as zero.

use epistat_core::Fitted;
use epistat_linalg::Mat;
use epistat_survival::casecohort::CaseCohortMethod;
use epistat_survival::cox::CoxResidualKind;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::cox::{
    BaselineOptions, CoxPredictOptions, FittedModel, ResidualOptions, ZphOptions, basehaz, predict, residuals, zph,
};
use epistat_survival::{CaseCohort, Surv};

use crate::common::{accept_all, cox, fit};

/// Twenty rows. Every event among the first ten has the largest value of
/// column 0 in its risk set, so the likelihood rises without limit in its
/// coefficient; column 1 is noise with a finite estimate.
struct Rows {
    stop: Vec<f64>,
    status: Vec<i32>,
    x: Mat<f64>,
}

fn rows() -> Rows {
    let stop: Vec<f64> = (1..=20).map(f64::from).collect();
    let status = (0..20).map(|i| i32::from(i < 10 || i % 3 == 0)).collect();
    let noise = [
        0.3, -1.0, 0.7, 1.2, -0.4, 0.1, 0.9, -0.8, 0.5, -0.2, 0.6, -0.3, 1.1, -0.9, 0.2, 0.8,
        -0.6, 0.4, -1.1, 0.0,
    ];
    let x = Mat::from_fn(20, 2, |i, j| {
        if j == 0 {
            f64::from(u8::from(i < 10))
        } else {
            noise[i]
        }
    });
    Rows { stop, status, x }
}

#[test]
fn the_fit_keeps_the_column_that_does_not_diverge() {
    let r = rows();
    let data = SurvData::builder(&r.stop, &r.status).build().unwrap();
    let f = fit(&data, r.x.as_ref(), &cox()).unwrap();
    assert_eq!(f.monotone_columns(), &[0]);
    assert!(f.estimates()[0].is_none());
    assert!(f.estimates()[1].is_some_and(f64::is_finite));
    // Without accepting separation the specification refuses the fit.
    let strict = epistat_survival::Cox::new(Surv::engine());
    assert!(strict.fit_data(&data, r.x.as_ref()).is_err());
}

#[test]
fn the_uses_of_the_linear_predictor_refuse_it() {
    let r = rows();
    let data = SurvData::builder(&r.stop, &r.status).build().unwrap();
    let f = fit(&data, r.x.as_ref(), &cox()).unwrap();
    let infinite = |e: epistat_survival::Error| {
        let text = e.to_string();
        assert!(text.contains("may be infinite"), "{text}");
    };
    for kind in [
        CoxResidualKind::Martingale,
        CoxResidualKind::Score,
        CoxResidualKind::Dfbeta,
        CoxResidualKind::Schoenfeld,
    ] {
        infinite(residuals(&data, r.x.as_ref(), &f, &ResidualOptions::new(kind)).unwrap_err());
    }
    infinite(zph(&data, r.x.as_ref(), &f, &ZphOptions::default()).unwrap_err());
    // A fitted model of the right data and design is built, and what it
    // predicts from is refused.
    let fitted = FittedModel::new(&f, &data, r.x.as_ref());
    if let Ok(fitted) = fitted {
        infinite(basehaz(&fitted, &BaselineOptions::default()).unwrap_err());
        infinite(
            predict(
                &fitted,
                epistat_survival::cox::predict::CoxPredictType::Risk,
                None,
                &CoxPredictOptions::default(),
            )
            .unwrap_err(),
        );
    } else {
        infinite(fitted.unwrap_err());
    }
}

#[test]
fn a_case_cohort_fit_of_such_data_is_refused() {
    let r = rows();
    let data = SurvData::builder(&r.stop, &r.status).build().unwrap();
    // Every row is in the subcohort, so the sample is the cohort and the
    // likelihood is that of the full Cox fit.
    let sub = vec![true; 20];
    for method in [
        CaseCohortMethod::Prentice,
        CaseCohortMethod::SelfPrentice,
        CaseCohortMethod::LinYing,
    ] {
        let spec = CaseCohort::new(Surv::engine(), method, [20.0]);
        assert!(
            spec.fit_data(&data, r.x.as_ref(), &sub, None).is_err(),
            "{method:?}: refused by default"
        );
        let accepted = spec.policy(accept_all());
        match accepted.fit_data(&data, r.x.as_ref(), &sub, None) {
            Err(e) => assert!(e.to_string().contains("may be infinite"), "{method:?}: {e}"),
            // The variance of the other column would be read from residuals
            // at a coefficient of zero for column 0.
            Ok(f) => panic!("{method:?}: accepted with estimates {:?}", f.estimates()),
        }
    }
}
