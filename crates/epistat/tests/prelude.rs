//! The prelude with every crate on: a glob import of it names items of each
//! crate without an ambiguity, which would be a compile error here.
#![cfg(feature = "all")]

use epistat::prelude::*;

#[test]
fn every_crates_prelude_is_reachable_with_all_features_on() {
    // core
    let level: Level = Level::P95;
    let _: Option<Interval> = None;
    let _: Option<Estimate> = None;
    let _: Option<FitPolicy> = None;
    // causal
    let _: Option<Aipw> = None;
    let _: Option<GFormula> = None;
    // did
    let _: Option<AttGt> = None;
    let _: Option<Aggregation> = None;
    // epi
    let table = PersonTime2 {
        exposed_events: 30.0,
        exposed_time: 1_200.0,
        unexposed_events: 12.0,
        unexposed_time: 1_500.0,
    };
    let rr = rates::rate_ratio(&table, level).expect("events in both groups");
    assert!((rr.estimate - 3.125).abs() < 1e-12);
    // glm
    let _ = Glm::binomial(Link::Logit);
    // honestdid
    let _: Option<Sensitivity> = None;
    // impute
    let _: Option<Impute> = None;
    // inference
    let _: Option<Adjustment> = None;
    // linalg
    let _: Option<SolveOptions> = None;
    // matching
    let _: Option<MatchGroups> = None;
    let _: Option<RiskSet> = None;
    // mixed
    let _: Option<Lmm> = None;
    // optim
    let _ = Bfgs::default();
    // register
    let _: Option<AgeRule> = None;
    // rng
    let _ = Stream::seeded(Seed(1));
    // semicontinuous
    let _: Option<TwoPart> = None;
    // sequences
    let _: Option<Alphabet> = None;
    // stats
    assert!((Normal::new(0.0, 1.0).unwrap().cdf(0.0) - 0.5).abs() < 1e-15);
    // survival
    let _: Option<Cox> = None;
    let _: Option<CoxTies> = None;
}

#[test]
fn names_two_crates_once_shared_each_mean_one_item() {
    let _: Option<epistat::linalg::Attempt> = None::<Attempt>;
    let _: Option<epistat::linalg::Method> = None::<Method>;
    let _: Option<epistat::sequences::KMedoidsFit> = None::<KMedoidsFit>;
    let _: Option<epistat::impute::ImputeMethod> = None::<ImputeMethod>;
    let _: Option<epistat::honestdid::honest::SensitivityMethod> = None::<SensitivityMethod>;
    let _: Option<epistat::impute::NelsonAalenTies> = None::<NelsonAalenTies>;
    let _: Option<epistat::survival::cox::CoxTies> = None::<CoxTies>;
    let _: Option<epistat::stats::TTestVariance> = None::<TTestVariance>;
    let _: Option<epistat::semicontinuous::CostVariance> = None::<CostVariance>;
    let _: Option<epistat::linalg::design::Factor> = None::<Factor>;
}
