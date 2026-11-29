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
    let _: Option<Seed> = None;
    // causal
    let _: Option<AipwOptions> = None;
    let _: Option<GFormulaOptions> = None;
    // did
    let _: Option<AttGtOptions> = None;
    let _: Option<StaggeredPanel<'_>> = None;
    // epi
    let table = PersonTime2 {
        exposed_events: 30.0,
        exposed_time: 1_200.0,
        unexposed_events: 12.0,
        unexposed_time: 1_500.0,
    };
    let rr = rates::rate_ratio(&table, level)
        .unwrap()
        .expect("events in both groups");
    assert!((rr.estimate - 3.125).abs() < 1e-12);
    // glm
    let _ = Glm::new(Family::Binomial, Link::Logit);
    // honestdid
    let _: Option<HonestOptions> = None;
    // impute
    let _: Option<ImputeOptions> = None;
    // inference
    let _: Option<Adjustment> = None;
    // linalg
    let _: Option<SolveOptions> = None;
    // matching
    let _ = treatment::Options::default();
    let _: Option<BalanceOptions> = None;
    // mixed
    let _: Option<Lmm> = None;
    // optim
    let _ = Bfgs::default();
    // register
    let _: Option<AgeRule> = None;
    // rng
    let _ = Stream::seeded(1);
    // semicontinuous
    let _: Option<TwoPartOptions> = None;
    // sequences
    let _: Option<Alphabet> = None;
    // stats
    assert!((Normal::new(0.0, 1.0).unwrap().cdf(0.0) - 0.5).abs() < 1e-15);
    // survival
    let _ = CoxOptions::default();
    let _: Option<cox::Ties> = None;
}

#[test]
fn the_withheld_names_are_reached_through_their_modules() {
    let _: Option<epistat::linalg::Attempt> = None;
    let _: Option<epistat::sequences::Attempt> = None;
    let _: Option<epistat::impute::Method> = None;
    let _: Option<epistat::linalg::Method> = None;
    let _: Option<epistat::honestdid::honest::Method> = None;
    let _: Option<epistat::impute::Ties> = None;
    let _: Option<epistat::survival::cox::Ties> = None;
    let _ = epistat::epi::balance::smd;
    let _ = epistat::causal::balance::entropy_balance;
}
