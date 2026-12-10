//! Sensitivity analysis from the engine's own output: a match by the engine,
//! the match as a `Matched` on the rows, its matched sets and the bounds.
//! The R comparisons in `r_sensitivity.rs` start from numbers; this test
//! checks that the crate's output reaches the bounds with the right treated
//! and control outcomes.

use crate::codes;
use codes::code;

use epistat_core::Day;
use epistat_core::Seed;
use epistat_core::Estimand;
use epistat_matching::engine::{BaseRecord, MatchJob, MatchedPair};
use epistat_matching::sensitivity::{
    WilcoxonDistribution, hodges_lehmann_bounds, matched_sets_from, pair_differences,
    wilcoxon_bounds,
};
use epistat_matching::engine::PassOutcome;
use epistat_matching::{Error, Matched};

/// The pairs of codes as a `Matched` on the rows, the code of row `i` being
/// `ids[i]`.
fn result(outcome: &PassOutcome, ids: &[u32]) -> Matched {
    let row = |id: u32| {
        u32::try_from(ids.iter().position(|&u| u == id).expect("known id")).expect("a row")
    };
    let pairs = outcome
        .pairs()
        .iter()
        .map(|pair| MatchedPair::new(row(pair.case_id), row(pair.control_id)))
        .collect();
    // Labels of one width sort in row order, so a label's position is its row.
    let labels: Vec<String> = (0..ids.len()).map(|i| format!("{i:04}")).collect();
    Matched::from_outcome(&PassOutcome::from_pairs(pairs, Estimand::Att), &labels)
        .expect("pairs among the rows")
}

#[test]
fn pairs_from_the_engine_give_the_bounds_of_their_differences() {
    let birth = Day::civil(1990, 6, 1).expect("valid date");
    let (mut anchors, mut candidates) = (Vec::new(), Vec::new());
    let (mut ids, mut treated, mut outcome) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..120_u32 {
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
        // Treated units gain about 1 over the controls, with a spread.
        outcome.push(f64::from((i * 37) % 11) / 5.0 + f64::from(u8::from(is_case)));
    }
    let matched = MatchJob::new_standard(&anchors, &candidates, Seed(5))
        .run()
        .expect("a valid job");
    assert_eq!(matched.matched_cases(), 40);
    let sets = matched_sets_from(&result(&matched, &ids), &outcome).expect("pairs");
    assert_eq!(sets.len(), 40);

    let row = |id: u32| ids.iter().position(|&u| u == id).expect("known id");
    let mut by_hand: Vec<f64> = matched
        .pairs()
        .iter()
        .map(|p| outcome[row(p.case_id)] - outcome[row(p.control_id)])
        .collect();
    let mut got = pair_differences(&sets).expect("1:1 pairs");
    by_hand.sort_by(f64::total_cmp);
    got.sort_by(f64::total_cmp);
    assert_eq!(got, by_hand);

    let bounds =
        wilcoxon_bounds(&sets, &[1.0, 2.0, 4.0], WilcoxonDistribution::Normal).expect("bounds");
    assert!(bounds[0].p_upper() < 0.05, "a clear effect at gamma 1");
    assert!(bounds[2].p_upper() > bounds[0].p_upper());
    let hl = hodges_lehmann_bounds(&sets, &[1.0, 2.0]).expect("bounds");
    assert!(hl[1].lower() <= hl[0].lower() && hl[0].upper() <= hl[1].upper());
}

#[test]
fn a_control_in_two_sets_is_refused() {
    // Matching with replacement puts c1 in both sets; the bounds need
    // independent sets.
    let [t1, c1, t2] = ["t1", "c1", "t2"].map(code);
    let ids = [t1, t2, c1];
    let outcome = PassOutcome::from_pairs(
        vec![MatchedPair::new(t1, c1), MatchedPair::new(t2, c1)],
        Estimand::Att,
    );
    assert_eq!(
        matched_sets_from(&result(&outcome, &ids), &[2.0, 3.0, 1.0]),
        Err(Error::ReusedUnit {
            id: "in row 2".to_string()
        })
    );
}
