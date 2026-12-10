//! Pairs, weights and output shapes checked against R 4.6's `MatchIt` 4.8.2.
//!
//! The reference is `tests/data/match_pairs.json`, written by
//! `tests/data/match_pairs.R`. Its runs cover both estimands, with and without
//! exact strata, calipers on named covariates on the raw scale, with and
//! without replacement and ratios 1 to 3, on a simulated data set whose exact
//! strata include one without controls and several with too few, and on a
//! sample of `lalonde`.
//!
//! `matchit(method = "nearest")` chooses the nearest control by distance and
//! the crate chooses the lowest index, so the script gives MatchIt a distance
//! that is 0 for every focal unit and rises with the row number for the other
//! group. MatchIt's nearest control is then the first available one in row
//! order, which is what `DeterministicSelection` picks. The focal group is the
//! treated group for `ATT` and the control group for `ATC`, as in MatchIt.
//!
//! What the tests check:
//!
//! * The pairs, in order of assignment per anchor, are the same as MatchIt's
//!   whenever each anchor gets one control or controls are reused.
//! * With ratio above 1 and no replacement the pairs differ by design.
//!   MatchIt gives every anchor its first control before any gets a second.
//!   The crate lets each anchor take all its controls before the next anchor
//!   starts. The reference holds the pairs of that second order, made by a
//!   short loop in the script, and the crate must reproduce them.
//! * The unit weights of `CaseUnitControlFractional` are MatchIt's weights
//!   with `normalize = FALSE`, and `UnitWeightSet::normalized` gives the
//!   default `normalize = TRUE` weights.
//! * `ControlUnitCaseFractional` is MatchIt's rule for the opposite
//!   estimand applied to the same pairs with the roles of the groups swapped.
//! * `PairCount` is not a weighting `matchit()` offers. It is compared with
//!   the stratum weights of `estimand = "ATE"`, which nearest neighbour
//!   matching itself refuses, and agrees with them once both are normalized
//!   when every anchor has the same number of controls.
//! * `match.matrix`, `get_matches()` and `match_data()` are the
//!   `match_matrix`, `long_table` and `unit_table` of the pairs as a
//!   `Matched`, and are compared with MatchIt's: the rows of the matrix, the
//!   units, subclasses and weights of the long table, and the weights and
//!   subclass of the matched data, with and without rescaling.
//!
//! Weights in the file are rounded to 12 decimals, so they are compared to an
//! absolute 1e-12 (half a unit in the last place is 5e-13, and the crate's
//! weights are sums of a few reciprocals of small integers, exact to about
//! 1e-16).

use crate::codes;
use crate::r_reference;

use epistat_core::Day;
use epistat_core::Estimand;
use epistat_core::Seed;
use epistat_matching::constraints::caliper_on_field;
use epistat_matching::engine::DeterministicSelection;
use epistat_matching::engine::MatchWeightMethod;
use epistat_matching::engine::PassOutcome;
use epistat_matching::engine::UnitWeightSet;
use epistat_matching::engine::{
    BaseRecord, BirthDateWindowDays, MatchJob, MatchRatio, MatchedPair,
};
use epistat_matching::{MatchRole, Matched};
use epistat_testkit::Tolerance;
use r_reference::{Versions, reference as load_reference};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap, HashSet};

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    scenarios: BTreeMap<String, Scenario>,
    runs: Vec<Run>,
}

#[derive(Deserialize)]
struct Scenario {
    treat: Vec<u8>,
    strata: BTreeMap<String, Vec<String>>,
    numerics: BTreeMap<String, Vec<f64>>,
}

#[derive(Deserialize)]
struct Run {
    scenario: String,
    estimand: String,
    exact: Vec<String>,
    caliper: serde_json::Value,
    replace: bool,
    ratio: usize,
    matchit: Block,
    sequential: Option<Block>,
    get_matches: Option<LongTable>,
}

/// One set of pairs and everything R computed from it.
#[derive(Deserialize)]
struct Block {
    /// Units with a non-zero weight, from 1.
    idx: Vec<usize>,
    raw: Vec<f64>,
    norm: Vec<f64>,
    other_raw: Vec<f64>,
    /// One entry per focal unit in row order: the units matched to it in
    /// order of assignment.
    rows: Vec<Rows>,
    subclass_idx: Option<Vec<usize>>,
    subclass: Option<Vec<usize>>,
    ate_raw: Option<Vec<f64>>,
}

/// R writes a vector of one element as a bare number.
#[derive(Deserialize)]
#[serde(untagged)]
enum Rows {
    Many(Vec<usize>),
    One(usize),
}

impl Rows {
    fn to_vec(&self) -> Vec<usize> {
        match self {
            Self::Many(values) => values.clone(),
            Self::One(value) => vec![*value],
        }
    }
}

#[derive(Deserialize)]
struct LongTable {
    id: Vec<usize>,
    subclass: Vec<usize>,
    weights: Vec<f64>,
}

const WEIGHT_TOLERANCE: Tolerance = Tolerance::exact().abs(1e-12);

fn reference() -> Reference {
    load_reference("match_pairs.json")
}

fn records(scenario: &Scenario, focal_value: u8) -> (Vec<usize>, Vec<BaseRecord>, Vec<BaseRecord>) {
    let birth_date = Day::civil(2000, 1, 1).expect("valid date");
    let mut focal_idx = Vec::new();
    let mut anchors = Vec::new();
    let mut candidates = Vec::new();
    for (row, treat) in scenario.treat.iter().enumerate() {
        let mut record = BaseRecord::new(codes::number(row + 1), birth_date);
        for (name, values) in &scenario.strata {
            record.strata.insert(name.clone(), values[row].clone());
        }
        for (name, values) in &scenario.numerics {
            record = record.with_numeric(name.clone(), values[row]);
        }
        if *treat == focal_value {
            focal_idx.push(row + 1);
            anchors.push(record);
        } else {
            candidates.push(record);
        }
    }
    (focal_idx, anchors, candidates)
}

fn run_ours(run: &Run, anchors: &[BaseRecord], candidates: &[BaseRecord]) -> PassOutcome {
    let calipers: Vec<_> = run.caliper.as_object().map_or_default(|map| {
        map.iter()
            .map(|(name, window)| {
                caliper_on_field::<BaseRecord>(name, window.as_f64().expect("number"))
            })
            .collect()
    });
    MatchJob::new_standard(anchors, candidates, Seed(0))
        .with_strategy(DeterministicSelection)
        .with_ratio(MatchRatio::new(run.ratio).expect("non-zero ratio"))
        .with_birth_window(BirthDateWindowDays::new(36_500).expect("non-negative window"))
        .with_exact_matches(run.exact.clone())
        .with_replacement(run.replace)
        .with_constraints(calipers)
        .run()
        .expect("a valid job")
}

/// The pairs as a `Matched` on the rows of the scenario, 0 for unit 1.
fn matched_of(outcome: &PassOutcome, n: usize) -> Matched {
    let row = |id: u32| u32::try_from(codes::unnumber(id) - 1).expect("a row");
    let pairs = outcome
        .pairs()
        .iter()
        .map(|pair| MatchedPair::new(row(pair.case_id), row(pair.control_id)))
        .collect();
    // Labels of one width sort in row order, so a label's position is its row.
    let labels: Vec<String> = (0..n).map(|row| format!("{row:04}")).collect();
    Matched::from_outcome(&PassOutcome::from_pairs(pairs, Estimand::Att), &labels)
        .expect("pairs among the rows")
}

/// The controls of each anchor in order of assignment, by anchor, read from
/// the match matrix. An anchor left unmatched has no row in the matrix of
/// pairs alone, so it gets an empty one.
fn rows_of(matched: &Matched, focal_idx: &[usize], ratio: usize) -> Vec<Vec<usize>> {
    let matrix = matched.match_matrix().expect("pairs");
    let by_anchor: HashMap<usize, Vec<usize>> = matrix
        .focal()
        .iter()
        .zip(matrix.matched())
        .map(|(&focal, controls)| {
            assert!(controls.len() <= ratio, "no more controls than the ratio");
            (
                focal as usize + 1,
                controls.iter().map(|&row| row as usize + 1).collect(),
            )
        })
        .collect();
    focal_idx
        .iter()
        .map(|anchor| by_anchor.get(anchor).cloned().unwrap_or_default())
        .collect()
}

fn weight_of(set: &UnitWeightSet, treat: &[u8], focal_value: u8, unit: usize) -> f64 {
    let id = codes::number(unit);
    if treat[unit - 1] == focal_value {
        set.case_weight(id)
    } else {
        set.control_weight(id)
    }
    .unwrap_or(0.0)
}

fn expected_of(idx: &[usize], values: &[f64]) -> HashMap<usize, f64> {
    assert_eq!(idx.len(), values.len());
    idx.iter().copied().zip(values.iter().copied()).collect()
}

#[track_caller]
fn assert_weights(
    label: &str,
    ours: &UnitWeightSet,
    scenario: &Scenario,
    focal_value: u8,
    expected: &HashMap<usize, f64>,
) {
    for unit in 1..=scenario.treat.len() {
        let got = weight_of(ours, &scenario.treat, focal_value, unit);
        let want = expected.get(&unit).copied().unwrap_or(0.0);
        assert!(
            WEIGHT_TOLERANCE.accepts(got, want),
            "{label}: unit {unit}: got {got}, MatchIt {want}"
        );
    }
}

/// Divide the positive weights of each group by their mean, in unit order.
fn normalized_by_group(expected: &HashMap<usize, f64>, treat: &[u8]) -> HashMap<usize, f64> {
    let mut out = expected.clone();
    for group in [0_u8, 1] {
        let mut units: Vec<usize> = expected
            .iter()
            .filter(|(unit, weight)| treat[**unit - 1] == group && **weight > 0.0)
            .map(|(unit, _)| *unit)
            .collect();
        units.sort_unstable();
        if units.is_empty() {
            continue;
        }
        let mut sum = 0.0;
        for unit in &units {
            sum += expected[unit];
        }
        #[expect(clippy::cast_precision_loss, reason = "a few hundred units")]
        let mean = sum / units.len() as f64;
        for unit in units {
            out.insert(unit, expected[&unit] / mean);
        }
    }
    out
}

/// The long table as (unit, subclass, weight), in the order of the table: by
/// subclass, and in each subclass the treated unit first. The units of one
/// group keep the order the crate lists them in, which is the order MatchIt
/// lists them in. Subclasses are numbered from 1, as MatchIt's.
fn long_rows(
    matched: &Matched,
    treat: &[u8],
    subclass_of_focal: &HashMap<usize, usize>,
) -> Vec<(usize, usize, f64)> {
    let long = matched.long_table();
    // The sets are numbered in the order their cases first appear in the
    // pairs, MatchIt's subclasses in the order of the focal units, so each
    // set takes the number of its focal unit's subclass.
    let focal_of_set: HashMap<u32, usize> = (0..long.row().len())
        .filter(|&i| long.role()[i] == matched.focal_role())
        .map(|i| (long.set()[i], long.row()[i] as usize + 1))
        .collect();
    let mut out: Vec<(usize, usize, f64)> = (0..long.row().len())
        .map(|i| {
            let focal = focal_of_set[&long.set()[i]];
            (
                long.row()[i] as usize + 1,
                subclass_of_focal[&focal],
                long.weight()[i],
            )
        })
        .collect();
    out.sort_by_key(|(unit, subclass, _)| (*subclass, std::cmp::Reverse(treat[*unit - 1])));
    out
}

#[derive(Default)]
struct Tally {
    runs: usize,
    pairs_equal_to_matchit: usize,
    round_order_runs: usize,
    round_order_differs: usize,
    anchors_lost_by_sequence: usize,
    ate_differs: usize,
    ate_equal: usize,
    shortfall_anchors: usize,
    unmatched_cases: usize,
}

#[test]
fn pairs_weights_and_shapes_agree_with_matchit() {
    let reference = reference();
    assert_eq!(reference.versions["matchit"], "4.8.2");
    assert!(reference.versions["r"].starts_with("R version 4."));
    assert!(reference.versions["jsonlite"].starts_with(char::is_numeric));

    let mut tally = Tally::default();
    for run in &reference.runs {
        let scenario = &reference.scenarios[&run.scenario];
        let focal_value = u8::from(run.estimand == "ATT");
        let (focal_idx, anchors, candidates) = records(scenario, focal_value);
        let label = format!(
            "{} {} exact={:?} caliper={} replace={} ratio={}",
            run.scenario, run.estimand, run.exact, run.caliper, run.replace, run.ratio
        );
        let outcome = run_ours(run, &anchors, &candidates);
        let matched_set = matched_of(&outcome, scenario.treat.len());
        let rows = rows_of(&matched_set, &focal_idx, run.ratio);
        tally.runs += 1;

        // The order of assignment, and which block of the reference the crate
        // must reproduce.
        let matchit_rows: Vec<Vec<usize>> = run.matchit.rows.iter().map(Rows::to_vec).collect();
        assert_eq!(matchit_rows.len(), focal_idx.len(), "{label}");
        let expected = if let Some(sequential) = &run.sequential {
            tally.round_order_runs += 1;
            let sequential_rows: Vec<Vec<usize>> =
                sequential.rows.iter().map(Rows::to_vec).collect();
            if sequential_rows != matchit_rows {
                tally.round_order_differs += 1;
                let ours_matched = rows.iter().filter(|row| !row.is_empty()).count();
                let theirs_matched = matchit_rows.iter().filter(|row| !row.is_empty()).count();
                tally.anchors_lost_by_sequence += theirs_matched.saturating_sub(ours_matched);
            }
            sequential
        } else {
            tally.pairs_equal_to_matchit += 1;
            assert_eq!(rows, matchit_rows, "{label}: pairs differ from MatchIt");
            &run.matchit
        };
        assert_eq!(
            rows,
            expected.rows.iter().map(Rows::to_vec).collect::<Vec<_>>(),
            "{label}: pairs"
        );

        // Counts. MatchIt has no unique-control count, so used_controls is
        // compared with the number of distinct controls in the pairs.
        let matched = rows.iter().filter(|row| !row.is_empty()).count();
        assert_eq!(outcome.matched_cases(), matched, "{label}");
        assert_eq!(
            outcome.unmatched_cases(),
            focal_idx.len() - matched,
            "{label}"
        );
        tally.unmatched_cases += outcome.unmatched_cases();
        tally.shortfall_anchors += rows
            .iter()
            .filter(|row| !row.is_empty() && row.len() < run.ratio)
            .count();
        let distinct: HashSet<usize> = rows.iter().flatten().copied().collect();
        assert_eq!(
            outcome.used_controls(),
            distinct.len(),
            "{label}: used_controls"
        );

        // Weights with the focal group, the anchors, at 1.
        let weights_anchor_side =
            outcome.match_weights(MatchWeightMethod::CaseUnitControlFractional);
        let raw = expected_of(&expected.idx, &expected.raw);
        assert_weights(
            &format!("{label} raw"),
            &weights_anchor_side,
            scenario,
            focal_value,
            &raw,
        );
        let norm = expected_of(&expected.idx, &expected.norm);
        assert_weights(
            &format!("{label} normalized"),
            &weights_anchor_side.normalized(),
            scenario,
            focal_value,
            &norm,
        );
        let weights_candidate_side =
            outcome.match_weights(MatchWeightMethod::ControlUnitCaseFractional);
        let other = expected_of(&expected.idx, &expected.other_raw);
        assert_weights(
            &format!("{label} other"),
            &weights_candidate_side,
            scenario,
            focal_value,
            &other,
        );

        // PairCount is the number of pairs a unit is in.
        let weights_count = outcome.match_weights(
            MatchWeightMethod::for_estimand(Estimand::Ate).expect("a matched estimand"),
        );
        let mut counts: HashMap<usize, f64> = HashMap::new();
        for (anchor, controls) in focal_idx.iter().zip(&rows) {
            for control in controls {
                *counts.entry(*anchor).or_insert(0.0) += 1.0;
                *counts.entry(*control).or_insert(0.0) += 1.0;
            }
        }
        assert_weights(
            &format!("{label} count"),
            &weights_count,
            scenario,
            focal_value,
            &counts,
        );
        if let (Some(ate_raw), false) = (&expected.ate_raw, run.replace) {
            let ate = normalized_by_group(&expected_of(&expected.idx, ate_raw), &scenario.treat);
            let ours = weights_count.normalized();
            let same = (1..=scenario.treat.len()).all(|unit| {
                WEIGHT_TOLERANCE.accepts(
                    weight_of(&ours, &scenario.treat, focal_value, unit),
                    ate.get(&unit).copied().unwrap_or(0.0),
                )
            });
            let equal_sizes = {
                let sizes: HashSet<usize> = rows
                    .iter()
                    .filter(|row| !row.is_empty())
                    .map(Vec::len)
                    .collect();
                sizes.len() <= 1
            };
            if equal_sizes {
                assert!(same, "{label}: equal pair sizes, ATE weights differ");
            }
            if same {
                tally.ate_equal += 1;
            } else {
                tally.ate_differs += 1;
            }
        }

        // match.matrix: one row per anchor, NA for an anchor with no control.
        assert_eq!(
            expected.rows.len(),
            focal_idx.len(),
            "{label}: one row per anchor"
        );
        let matrix = matched_set.match_matrix().expect("matrix");
        let with_controls: Vec<usize> = focal_idx
            .iter()
            .zip(&rows)
            .filter(|(_, controls)| !controls.is_empty())
            .map(|(anchor, _)| *anchor)
            .collect();
        assert_eq!(
            matrix
                .focal()
                .iter()
                .map(|&row| row as usize + 1)
                .collect::<Vec<_>>(),
            with_controls,
            "{label}: anchors in input order"
        );
        assert_eq!(
            matched_set.sample_sizes().focal().matched(),
            with_controls.len(),
            "{label}: matched anchors"
        );

        // match_data(): the matched units with their weights and subclass.
        let table = matched_set.unit_table();
        let reused = rows.iter().flatten().count() > distinct.len();
        for normalize in [false, true] {
            let (wanted, weights) = if normalize {
                (&expected.norm, table.weight_normalized())
            } else {
                (&expected.raw, table.weight())
            };
            let reference: HashMap<usize, f64> = expected
                .idx
                .iter()
                .copied()
                .zip(wanted.iter().copied())
                .filter(|(_, weight)| *weight > 0.0)
                .collect();
            let units_in_order: Vec<usize> =
                table.row().iter().map(|&row| row as usize + 1).collect();
            assert!(
                units_in_order.windows(2).all(|pair| pair[0] < pair[1]),
                "{label}: match_data keeps the order of the data"
            );
            assert_eq!(
                units_in_order.iter().copied().collect::<HashSet<_>>(),
                reference.keys().copied().collect::<HashSet<_>>(),
                "{label}: units of match_data"
            );
            for (row, unit) in units_in_order.iter().enumerate() {
                assert!(
                    WEIGHT_TOLERANCE.accepts(weights[row], reference[unit]),
                    "{label}: match_data weight of unit {unit}"
                );
                let expected_role = if scenario.treat[*unit - 1] == focal_value {
                    MatchRole::Case
                } else {
                    MatchRole::Control
                };
                assert_eq!(table.role()[row], expected_role, "{label}: role");
            }
            // A control in two sets makes the match one with replacement,
            // which has no subclass, as MatchIt gives none.
            if reused {
                assert!(
                    table.set().iter().all(Option::is_none),
                    "{label}: no subclass with replacement"
                );
            }
            if let (Some(subclass_idx), Some(subclass), false) =
                (&expected.subclass_idx, &expected.subclass, run.replace)
            {
                let reference_subclass: HashMap<usize, usize> = subclass_idx
                    .iter()
                    .copied()
                    .zip(subclass.iter().copied())
                    .collect();
                // The sets of the bridge are numbered in the order their
                // cases first appear in the pairs, MatchIt's subclasses in
                // the order of the treated units, so the two must be the
                // same partition: one subclass for each set and back.
                let mut theirs_of: HashMap<u32, usize> = HashMap::new();
                let mut ours_of: HashMap<usize, u32> = HashMap::new();
                for (row, unit) in units_in_order.iter().enumerate() {
                    let ours = table.set()[row];
                    let theirs = reference_subclass.get(unit).copied();
                    assert_eq!(
                        ours.is_some(),
                        theirs.is_some(),
                        "{label}: unit {unit} in a subclass"
                    );
                    if let (Some(ours), Some(theirs)) = (ours, theirs) {
                        assert_eq!(
                            *theirs_of.entry(ours).or_insert(theirs),
                            theirs,
                            "{label}: subclass of unit {unit}"
                        );
                        assert_eq!(
                            *ours_of.entry(theirs).or_insert(ours),
                            ours,
                            "{label}: set of unit {unit}"
                        );
                    }
                }
            }
        }

        // get_matches(): rebuilt from the pairs when the pairs are MatchIt's.
        if let (Some(long), None) = (&run.get_matches, &run.sequential) {
            let mut theirs: Vec<(usize, usize, f64)> = (0..long.id.len())
                .map(|row| (long.id[row], long.subclass[row], long.weights[row]))
                .collect();
            let subclass_of_focal: HashMap<usize, usize> = theirs
                .iter()
                .filter(|(unit, _, _)| scenario.treat[*unit - 1] == focal_value)
                .map(|&(unit, subclass, _)| (unit, subclass))
                .collect();
            let rebuilt = long_rows(&matched_set, &scenario.treat, &subclass_of_focal);
            theirs.sort_by_key(|(unit, subclass, _)| {
                (*subclass, std::cmp::Reverse(scenario.treat[*unit - 1]))
            });
            assert_eq!(rebuilt.len(), theirs.len(), "{label}: get_matches length");
            for (row, ((unit, subclass, weight), (id, sub, w))) in
                rebuilt.iter().zip(&theirs).enumerate()
            {
                assert_eq!(
                    (unit, subclass),
                    (id, sub),
                    "{label}: get_matches, row {row}"
                );
                assert!(
                    WEIGHT_TOLERANCE.accepts(*weight, *w),
                    "{label}: get_matches weight, row {row}: {weight} against {w}"
                );
            }
            // And back: the controls of each anchor from the long table, as a
            // set, since the table lists a reused control where it first occurs.
            let mut back: BTreeMap<usize, (usize, Vec<usize>)> = BTreeMap::new();
            for row in 0..long.id.len() {
                let entry = back.entry(long.subclass[row]).or_default();
                if scenario.treat[long.id[row] - 1] == focal_value {
                    entry.0 = long.id[row];
                } else {
                    entry.1.push(long.id[row]);
                }
            }
            let from_long: HashMap<usize, Vec<usize>> = back.into_values().collect();
            for (anchor, controls) in focal_idx.iter().zip(&rows) {
                let mut from_table = from_long.get(anchor).cloned().unwrap_or_default();
                from_table.sort_unstable();
                let mut ours = controls.clone();
                ours.sort_unstable();
                assert_eq!(from_table, ours, "{label}: match.matrix from get_matches");
            }
        }
    }

    println!(
        "runs {}, pairs equal to MatchIt {}, round-order runs {} (pairs differ in {}, anchors \
         matched by MatchIt and not by the crate {}), ATE equal {} differs {}, anchors short of \
         ratio {}, unmatched anchors {}",
        tally.runs,
        tally.pairs_equal_to_matchit,
        tally.round_order_runs,
        tally.round_order_differs,
        tally.anchors_lost_by_sequence,
        tally.ate_equal,
        tally.ate_differs,
        tally.shortfall_anchors,
        tally.unmatched_cases
    );
    // The reference must contain the cases the comparison is about.
    assert!(tally.pairs_equal_to_matchit > 0);
    assert!(
        tally.round_order_differs > 0,
        "order of assignment never differs"
    );
    assert!(
        tally.shortfall_anchors > 0,
        "no anchor got fewer than the ratio"
    );
    assert!(tally.unmatched_cases > 0, "no unmatched anchor");
    assert!(
        tally.ate_differs > 0,
        "ATE never differs from the pair count"
    );
}
