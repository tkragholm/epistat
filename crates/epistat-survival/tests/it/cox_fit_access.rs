//! What a Cox, a Fine-Gray and a conditional logistic fit hand out: the
//! covariance of either kind, the coefficient table with its effect scale
//! and default variance, and the refusal of a fit passed back with data or a
//! design it was not made on.

use epistat_core::{EffectScale, Level, Scale, Tidy, VarianceKind};
use epistat_linalg::Mat;
use epistat_survival::SurvData;
use epistat_survival::cox::predict::FittedModel;
use epistat_survival::cox::residuals::{CoxResidualKind, ResidualOptions, residuals};
use epistat_survival::cox::{CoxModel, CoxOptions, fit};
use epistat_survival::fine_gray::{self, FineGrayOptions};

const STOP: [f64; 12] = [1.0, 2.0, 2.5, 3.0, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
const STATUS: [i32; 12] = [1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1];
const CAUSE: [i32; 12] = [1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 1];
const X: [f64; 12] = [
    0.5, 1.0, -1.0, 0.0, 2.0, 1.0, -0.5, 0.3, 1.5, -1.0, 0.2, 0.7,
];

fn design() -> Mat<f64> {
    Mat::from_fn(12, 1, |i, _| X[i])
}

#[test]
fn a_cox_fit_reports_hazard_ratios_and_the_variance_it_has() {
    let data = SurvData::builder(&STOP, &STATUS).build().unwrap();
    let x = design();
    let model = fit(&data, x.as_ref(), &CoxOptions::default())
        .unwrap()
        .with_names(["dose"])
        .unwrap();
    assert_eq!(model.model(), CoxModel::Cox);
    assert_eq!(model.variance_used(), VarianceKind::ModelBased);
    assert!(model.vcov(VarianceKind::Robust).is_err());
    assert!(model.se(VarianceKind::Robust).is_err());
    let table = model.tidy().unwrap();
    assert_eq!(table.effect(), EffectScale::LogHazardRatio);
    assert_eq!(table.variance(), VarianceKind::ModelBased);
    let term = table.get("dose").and_then(|t| t.estimate).unwrap();
    assert_eq!(Some(term.estimate), model.coefficients()[0]);
    assert_eq!(term.se, model.se(VarianceKind::ModelBased).unwrap()[0]);
    let ratio = table.exp().unwrap();
    let hr = ratio.get("dose").and_then(|t| t.estimate).unwrap();
    assert_eq!(hr.scale, Scale::Log);
    assert_eq!(hr.estimate, term.estimate.exp());
    assert!(model.with_names(["a", "b"]).is_err());

    // With clusters the robust variance is the default, as coxph prints it.
    let cluster: Vec<u32> = (0..12).map(|i| i / 2).collect();
    let clustered = SurvData::builder(&STOP, &STATUS)
        .cluster(&cluster)
        .build()
        .unwrap();
    let model = fit(&clustered, x.as_ref(), &CoxOptions::default()).unwrap();
    assert_eq!(model.variance_used(), VarianceKind::Robust);
    let table = model
        .coefficient_table(Level::P95, VarianceKind::Robust)
        .unwrap();
    assert_eq!(
        table.term(0).and_then(|t| t.estimate).and_then(|e| e.se),
        model.se(VarianceKind::Robust).unwrap()[0]
    );
    assert_eq!(model.glance().n, 12);
}

#[test]
fn a_fine_gray_fit_reports_subdistribution_ratios_with_the_robust_variance() {
    let data = SurvData::builder(&STOP, &CAUSE).n_codes(2).build().unwrap();
    let x = design();
    let model = fine_gray::fit(&data, x.as_ref(), &FineGrayOptions::new(1)).unwrap();
    assert_eq!(model.model(), CoxModel::FineGray { cause: 1 });
    assert_eq!(model.variance_used(), VarianceKind::Robust);
    let table = model.tidy().unwrap();
    assert_eq!(table.effect(), EffectScale::LogSubdistributionHazardRatio);
    assert_eq!(table.variance(), VarianceKind::Robust);
    // The fit has no cause-specific baseline to predict from.
    assert!(FittedModel::new(&model, &data, x.as_ref()).is_err());
}

#[test]
fn a_fit_passed_back_is_checked_against_its_data_and_design() {
    let data = SurvData::builder(&STOP, &STATUS).build().unwrap();
    let x = design();
    let model = fit(&data, x.as_ref(), &CoxOptions::default()).unwrap();
    assert!(FittedModel::new(&model, &data, x.as_ref()).is_ok());
    // The same shape with the rows of the design permuted.
    let permuted = Mat::from_fn(12, 1, |i, _| X[11 - i]);
    assert!(FittedModel::new(&model, &data, permuted.as_ref()).is_err());
    // Other times.
    let mut later = STOP;
    later[0] = 1.5;
    let other = SurvData::builder(&later, &STATUS).build().unwrap();
    assert!(FittedModel::new(&model, &other, x.as_ref()).is_err());
    // Residuals with options the fit was not made with.
    let breslow = CoxOptions {
        ties: epistat_survival::cox::Ties::Breslow,
        ..CoxOptions::default()
    };
    let martingale = ResidualOptions::new(CoxResidualKind::Martingale, breslow);
    assert!(residuals(&data, x.as_ref(), &model, &martingale).is_err());
    let martingale = ResidualOptions::new(CoxResidualKind::Martingale, CoxOptions::default());
    assert!(residuals(&data, x.as_ref(), &model, &martingale).is_ok());
}

#[test]
fn a_survreg_fit_reports_log_time_ratios_without_the_scale() {
    use epistat_survival::survreg::{SurvregOptions, fit as survreg};
    let data = SurvData::builder(&STOP, &STATUS).build().unwrap();
    let x = Mat::from_fn(12, 2, |i, j| if j == 0 { 1.0 } else { X[i] });
    let model = survreg(&data, x.as_ref(), &SurvregOptions::default()).unwrap();
    let table = model.tidy().unwrap();
    assert_eq!(table.effect(), EffectScale::LogTimeRatio);
    assert_eq!(table.len(), 2);
    assert_eq!(
        table.term(1).and_then(|t| t.estimate).map(|e| e.estimate),
        model.coefficients[1]
    );
}

#[test]
fn sampling_weights_have_only_the_robust_variance() {
    use epistat_core::CaseWeights;
    let w = [1.0, 2.0, 1.5, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 2.5, 1.0, 1.0];
    let x = design();
    let unclustered = SurvData::builder(&STOP, &STATUS)
        .case_weights(CaseWeights::sampling(&w).unwrap())
        .build()
        .unwrap();
    assert!(fit(&unclustered, x.as_ref(), &CoxOptions::default()).is_err());
    let person: Vec<u32> = (0..12).collect();
    let data = SurvData::builder(&STOP, &STATUS)
        .case_weights(CaseWeights::sampling(&w).unwrap())
        .cluster(&person)
        .build()
        .unwrap();
    let model = fit(&data, x.as_ref(), &CoxOptions::default()).unwrap();
    assert!(model.vcov(VarianceKind::ModelBased).is_err());
    assert!(model.se(VarianceKind::Robust).is_ok());
    assert_eq!(model.tidy().unwrap().variance(), VarianceKind::Robust);
    // Prior weights of the same values give the same estimate.
    let prior = SurvData::builder(&STOP, &STATUS)
        .case_weights(epistat_survival::CaseWeights::new(&w).unwrap())
        .cluster(&person)
        .build()
        .unwrap();
    let same = fit(&prior, x.as_ref(), &CoxOptions::default()).unwrap();
    assert_eq!(model.coefficients(), same.coefficients());
}

#[test]
fn a_conditional_logistic_fit_reports_odds_ratios_with_the_numbers_of_its_cox_fit() {
    use epistat_survival::clogit::{self, ClogitOptions, MatchedSets};
    let case: Vec<bool> = STATUS.iter().map(|&s| s == 1).collect();
    let set: Vec<u32> = (0..12).map(|i| i / 3).collect();
    let x = design();
    let model = clogit::fit(
        &MatchedSets::new(&case, &set),
        x.as_ref(),
        &ClogitOptions::default(),
    )
    .unwrap()
    .with_names(["dose"])
    .unwrap();
    assert_eq!(model.model(), CoxModel::ConditionalLogit);
    let table = model.tidy().unwrap();
    assert_eq!(table.effect(), EffectScale::LogOddsRatio);
    let ratios = table.exp().unwrap();
    assert!(ratios.to_string().contains("OR"));
    assert!(!ratios.to_string().contains("HR"));
    // The same stratified Cox fit, labelled as hazard ratios, has the same
    // numbers to the bit.
    let time = [1.0; 12];
    let status: Vec<i32> = case.iter().map(|&c| i32::from(c)).collect();
    let data = SurvData::builder(&time, &status)
        .stratum(&set)
        .build()
        .unwrap();
    let options = CoxOptions {
        ties: epistat_survival::cox::Ties::Exact,
        ..CoxOptions::default()
    };
    let cox = fit(&data, x.as_ref(), &options)
        .unwrap()
        .with_names(["dose"])
        .unwrap();
    assert_eq!(cox.model(), CoxModel::Cox);
    let hazard = cox.tidy().unwrap();
    assert_eq!(hazard.effect(), EffectScale::LogHazardRatio);
    let (a, b) = (
        table.get("dose").and_then(|t| t.estimate).unwrap(),
        hazard.get("dose").and_then(|t| t.estimate).unwrap(),
    );
    assert_eq!(a, b);
    assert_eq!(model, cox);
}
