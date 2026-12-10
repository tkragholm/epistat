//! Effect estimates from the engine's own output: a match by the engine, the
//! match as a `Matched` on the rows, and the effect on its sample. The R
//! comparisons in `r_effects.rs` start from MatchIt's matched rows; this test
//! checks that the crate's output reaches the estimator with the rows and
//! weights in place.

use crate::codes;
use codes::code;
use epistat_core::Estimand;

use epistat_core::Day;
use epistat_core::Seed;
use epistat_matching::Matched;
use epistat_matching::effects::{
    EffectSpec, MatchedSample, OutcomeModel, UnitData, estimate_effects,
};
use epistat_matching::engine::PassOutcome;
use epistat_matching::engine::{BaseRecord, MatchJob, MatchedPair};

struct Cohort {
    anchors: Vec<BaseRecord>,
    candidates: Vec<BaseRecord>,
    ids: Vec<u32>,
    treated: Vec<bool>,
    x: Vec<f64>,
}

/// 40 anchors and 120 candidates with one covariate, all born on the same day
/// so the birth window admits every pair.
fn cohort() -> Cohort {
    let birth = Day::civil(1990, 6, 1).expect("valid date");
    let (mut anchors, mut candidates) = (Vec::new(), Vec::new());
    let (mut ids, mut treated, mut x) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..160_u32 {
        let id = code(&format!("u{i:03}"));
        let is_case = i < 40;
        let record = BaseRecord::new(id, birth);
        if is_case {
            anchors.push(record);
        } else {
            candidates.push(record);
        }
        ids.push(id);
        treated.push(is_case);
        x.push(f64::from((i * 37) % 101) / 10.0);
    }
    Cohort {
        anchors,
        candidates,
        ids,
        treated,
        x,
    }
}

/// The engine's match of the cohort and the same pairs as a `Matched` on
/// the rows of the cohort.
fn result(cohort: &Cohort) -> (PassOutcome, Matched) {
    let outcome = MatchJob::new_standard(&cohort.anchors, &cohort.candidates, Seed(11))
        .run()
        .expect("a valid job");
    let row = |id: u32| {
        u32::try_from(cohort.ids.iter().position(|&u| u == id).expect("known id")).expect("a row")
    };
    let pairs = outcome
        .pairs()
        .iter()
        .map(|pair| MatchedPair::new(row(pair.case_id), row(pair.control_id)))
        .collect();
    // Labels of one width sort in row order, so a label's position is its row.
    let labels: Vec<String> = (0..cohort.ids.len()).map(|i| format!("{i:04}")).collect();
    let matched = Matched::from_outcome(&PassOutcome::from_pairs(pairs, Estimand::Att), &labels)
        .expect("pairs among the rows");
    (outcome, matched)
}

/// The rows of the cohort as unit data, coded by row.
fn unit_data(cohort: &Cohort, y: Vec<f64>) -> UnitData {
    let rows = (0..u32::try_from(cohort.ids.len()).expect("rows fit u32")).collect();
    UnitData::new(rows, cohort.treated.clone(), y).expect("valid units")
}

fn matched(cohort: &Cohort) -> MatchedSample {
    let (outcome, matched) = result(cohort);
    assert_eq!(
        outcome.matched_cases(),
        40,
        "every anchor finds a candidate"
    );
    let y: Vec<f64> = cohort
        .treated
        .iter()
        .zip(&cohort.x)
        .map(|(t, x)| 2.0 * f64::from(u8::from(*t)) + 0.5 * x + 1.0)
        .collect();
    let units = unit_data(cohort, y)
        .with_covariate("x", cohort.x.clone())
        .expect("valid covariate");
    MatchedSample::from_matched(&matched, &units).expect("every matched row has data")
}

#[test]
fn an_outcome_linear_in_the_covariate_gives_the_effect_exactly() {
    let cohort = cohort();
    let sample = matched(&cohort);
    assert_eq!(sample.len(), 80, "40 pairs");
    let estimates = estimate_effects(
        &sample,
        &EffectSpec::new(OutcomeModel::Linear, Estimand::Att),
    )
    .expect("a linear fit");
    // The outcome is 2 t + 0.5 x + 1 exactly, so the fit has no residual and
    // the effect is 2 to the rounding of a least-squares solve on 80 rows with
    // x up to 10: a few units in the last place of 2.
    assert!(
        (estimates.difference().estimate - 2.0).abs() < 1e-12,
        "{}",
        estimates.difference().estimate
    );
    let se = estimates.difference().se.expect("a defined variance");
    assert!(se < 1e-10, "no residual, so no variance: {se}");
}

#[test]
fn without_covariates_the_effect_is_the_difference_in_matched_means() {
    let cohort = cohort();
    let (outcome, matched) = result(&cohort);
    let y: Vec<f64> = cohort
        .treated
        .iter()
        .zip(&cohort.x)
        .map(|(t, x)| 2.0 * f64::from(u8::from(*t)) + 0.5 * x + 1.0)
        .collect();
    let sample = MatchedSample::from_matched(&matched, &unit_data(&cohort, y.clone()))
        .expect("every matched row has data");
    let estimates = estimate_effects(
        &sample,
        &EffectSpec::new(OutcomeModel::Linear, Estimand::Att),
    )
    .expect("a linear fit");

    // The same difference from the pairs: 1:1 without replacement gives every
    // matched unit weight 1.
    let row = |id: u32| cohort.ids.iter().position(|&u| u == id).expect("known id");
    let (mut treated_sum, mut control_sum) = (0.0, 0.0);
    for pair in outcome.pairs() {
        treated_sum += y[row(pair.case_id)];
        control_sum += y[row(pair.control_id)];
    }
    let n = 40.0;
    let by_hand = treated_sum / n - control_sum / n;
    assert!(
        (estimates.difference().estimate - by_hand).abs() < 1e-12,
        "{} against {by_hand}",
        estimates.difference().estimate
    );
}
