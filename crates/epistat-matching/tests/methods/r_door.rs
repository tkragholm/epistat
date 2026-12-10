//! `treatment::match_groups` checked against R 4.6's `MatchIt` 4.8.2 and
//! `optmatch` 0.10.8 on `lalonde`.
//!
//! The reference is `tests/data/matchit_door.json`, written by
//! `tests/data/matchit_door.R`: `matchit()` on `lalonde` with 1e-6 times the
//! row number added to age, so that no two units share a propensity score,
//! by nearest neighbour matching (1:1 without and with replacement, 1:2, and
//! a caliper of 0.2 standard deviations), optimal pair matching, full
//! matching and subclassification, under the ATT
//! and the ATC, and full matching and subclassification under the ATE.
//!
//! The data go through the door as a caller holds them, one column per
//! covariate with race as a categorical column, and each run is the
//! options of its `matchit()` call. What is checked:
//!
//! * The distance column equals `matchit()`'s propensity score to 1e-9
//!   relative. The fit is `epistat-glm`'s IRLS, which takes glm's steps; the
//!   two solve each step differently and agree to about 1e-12 here.
//! * For nearest neighbour matching, `match_matrix()` equals
//!   `match.matrix`: each focal unit's matches in the order assigned, every
//!   focal unit including the unmatched, and so do the unmatched units.
//! * For optimal matching, whose optimum on one score is not unique (two
//!   pairs that cross can be exchanged at no cost), the total distance of
//!   the pairs equals R's to 1e-9 relative, and so do the numbers of
//!   matched and unmatched focal units; the weights of 1:1 pairs are 1.
//!   Under the ATC the 429 untreated are focal and 185 of them are matched,
//!   and which 185 is part of the optimum.
//! * For subclassification, the partition of the units equals
//!   `matchit()`'s, and so does every unit's weight.
//! * Full matching on one score has many optima as well, since two
//!   subclasses of one treated and one control unit can exchange their
//!   controls at no cost. Its total distance, the sum over subclasses of the
//!   distances between their treated and control units, equals R's to 1e-9
//!   relative, the subclasses have the same numbers of treated and control
//!   units, and the weights of each group, sorted, are R's.
//! * The raw weights equal `matchit(normalize = FALSE)`'s and the
//!   normalised ones `matchit()`'s, to 1e-12 relative: a weight is a ratio of
//!   counts rescaled by a mean of a few hundred of them. A unit absent from
//!   `unit_table()` has weight 0 in R.
//! * Every focal unit is matched or in `unmatched()`, and the unmatched are
//!   R's focal units without a match.

use crate::r_reference;

use std::collections::{BTreeMap, BTreeSet};

use epistat_core::Estimand;
use epistat_matching::engine::TreatmentData;
use epistat_matching::treatment::{
    self, Caliper, Distance, Full, Method, Nearest, Optimal, Options, Subclass,
};
use epistat_matching::{MatchKind, Matched};
use r_reference::{Versions, assert_r_version, reference};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    data: Data,
    runs: Vec<Run>,
}

#[derive(Deserialize)]
struct Data {
    id: Vec<String>,
    treat: Vec<u8>,
    age: Vec<f64>,
    educ: Vec<f64>,
    race: Vec<String>,
    married: Vec<f64>,
    nodegree: Vec<f64>,
    re74: Vec<f64>,
    re75: Vec<f64>,
}

#[derive(Deserialize)]
struct Run {
    name: String,
    method: String,
    estimand: String,
    ratio: usize,
    replace: bool,
    caliper: Option<f64>,
    distance_kind: String,
    weights_raw: Vec<f64>,
    weights: Vec<f64>,
    distance: Option<Vec<f64>>,
    matches: Option<Vec<Matches>>,
    subclass: Option<Vec<Option<u32>>>,
    total: Option<f64>,
}

#[derive(Deserialize)]
struct Matches {
    focal: u32,
    matched: Vec<u32>,
}

fn data(reference: &Data) -> TreatmentData {
    let treated: Vec<bool> = reference.treat.iter().map(|&t| t == 1).collect();
    TreatmentData::builder(&reference.id, &treated)
        .numeric("age", &reference.age)
        .numeric("educ", &reference.educ)
        .categorical("race", &reference.race)
        .numeric("married", &reference.married)
        .numeric("nodegree", &reference.nodegree)
        .numeric("re74", &reference.re74)
        .numeric("re75", &reference.re75)
        .build()
        .expect("lalonde is a valid view")
}

fn options(run: &Run) -> Options {
    let estimand = match run.estimand.as_str() {
        "ATT" => Estimand::Att,
        "ATC" => Estimand::Atc,
        "ATE" => Estimand::Ate,
        other => panic!("estimand {other}"),
    };
    let method = match run.method.as_str() {
        "nearest" => {
            let nearest = Nearest::new().ratio(run.ratio).replace(run.replace);
            Method::Nearest(match run.caliper {
                Some(width) => nearest.caliper(Caliper::Sd(width)),
                None => nearest,
            })
        }
        "optimal" => Method::Optimal(Optimal {
            ratio: run.ratio,
            ..Optimal::default()
        }),
        "full" => Method::Full(Full::default()),
        "subclass" => Method::Subclass(Subclass::default()),
        other => panic!("method {other}"),
    };
    let distance = match run.distance_kind.as_str() {
        "glm" => Distance::default(),
        other => panic!("distance {other}"),
    };
    Options {
        method,
        distance,
        estimand,
        ..Options::new(Estimand::Att)
    }
}

#[track_caller]
fn assert_close(label: &str, got: f64, want: f64, relative: f64) {
    assert!(
        (got - want).abs() <= relative * want.abs().max(1.0),
        "{label}: {got} against R's {want}"
    );
}

/// The raw and normalised weight of every row, 0 for a row not in the unit
/// table.
fn weights(matched: &Matched) -> (Vec<f64>, Vec<f64>) {
    let table = matched.unit_table();
    let mut raw = vec![0.0; matched.n_rows()];
    let mut normalized = vec![0.0; matched.n_rows()];
    for (at, &row) in table.row().iter().enumerate() {
        raw[row as usize] += table.weight()[at];
        normalized[row as usize] += table.weight_normalized()[at];
    }
    (raw, normalized)
}

fn partition(subclass: impl Iterator<Item = Option<u32>>) -> BTreeSet<Vec<usize>> {
    let mut groups: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (row, number) in subclass.enumerate() {
        if let Some(number) = number {
            groups.entry(number).or_default().push(row);
        }
    }
    groups.into_values().collect()
}

#[test]
fn the_door_gives_matchit_s_matched_sets_and_weights_on_lalonde() {
    let reference: Reference = reference("matchit_door.json");
    assert_r_version(&reference.versions["r"]);
    assert_eq!(reference.versions["matchit"], "4.8.2");
    let data = data(&reference.data);
    let (mut pair_runs, mut partitions) = (0, 0);
    for run in &reference.runs {
        let label = run.name.as_str();
        let matched = treatment::match_groups(&data, &options(run))
            .unwrap_or_else(|error| panic!("{label}: {error}"));

        if let Some(want) = &run.distance {
            let got = matched.distance().expect("a score distance");
            for (row, (&got, &want)) in got.iter().zip(want).enumerate() {
                assert_close(&format!("{label} distance of row {row}"), got, want, 1e-9);
            }
        }

        let focal: Vec<u32> = (0..data.len())
            .filter(|&row| data.treated()[row] == (run.estimand != "ATC"))
            .map(|row| u32::try_from(row).expect("rows fit u32"))
            .collect();
        let optimal = run.method == "optimal";
        if let Some(want) = &run.matches {
            assert_eq!(matched.kind(), MatchKind::Pairs, "{label}");
            let got = matched.match_matrix().expect("pairs have a match matrix");
            assert_eq!(got.focal(), focal, "{label}: focal units");
            if optimal {
                let score = matched.distance().expect("a score distance");
                let total: f64 = got
                    .focal()
                    .iter()
                    .zip(got.matched())
                    .flat_map(|(&focal, matched)| {
                        matched.iter().map(move |&other| {
                            (score[focal as usize] - score[other as usize]).abs()
                        })
                    })
                    .sum();
                let want_total = run.total.expect("a total");
                assert_close(&format!("{label} total distance"), total, want_total, 1e-9);
                let count = |entries: &mut dyn Iterator<Item = usize>| entries.sum::<usize>();
                assert_eq!(
                    count(&mut got.matched().iter().map(Vec::len)),
                    count(&mut want.iter().map(|entry| entry.matched.len())),
                    "{label}: matched units"
                );
            }
            let unmatched: Vec<u32> = want
                .iter()
                .filter(|entry| entry.matched.is_empty())
                .map(|entry| entry.focal)
                .collect();
            let listed: Vec<u32> = matched
                .unmatched()
                .iter()
                .map(epistat_matching::UnmatchedUnit::row)
                .collect();
            if optimal {
                assert_eq!(
                    listed.len(),
                    unmatched.len(),
                    "{label}: unmatched focal units"
                );
            } else {
                for (at, entry) in want.iter().enumerate() {
                    assert_eq!(got.focal()[at], entry.focal, "{label}: focal row");
                    assert_eq!(
                        got.matched()[at],
                        entry.matched,
                        "{label}: matches of row {}",
                        entry.focal
                    );
                }
                assert_eq!(listed, unmatched, "{label}: unmatched focal units");
            }
            pair_runs += 1;
        }

        let full = run.method == "full";
        if let Some(want) = &run.subclass {
            assert_eq!(matched.kind(), MatchKind::Subclasses, "{label}");
            let ours = partition(
                (0..data.len())
                    .map(|row| matched.subclass_of(u32::try_from(row).expect("rows fit u32"))),
            );
            let theirs = partition(want.iter().copied());
            if full {
                let score = matched.distance().expect("a score distance");
                let treated = data.treated();
                let total: f64 = ours
                    .iter()
                    .map(|members| {
                        let mut sum = 0.0;
                        for &t in members.iter().filter(|&&row| treated[row]) {
                            for &c in members.iter().filter(|&&row| !treated[row]) {
                                sum += (score[t] - score[c]).abs();
                            }
                        }
                        sum
                    })
                    .sum();
                assert_close(
                    &format!("{label} total distance"),
                    total,
                    run.total.expect("a total"),
                    1e-9,
                );
                let shape = |groups: &BTreeSet<Vec<usize>>| -> Vec<(usize, usize)> {
                    let mut shapes: Vec<(usize, usize)> = groups
                        .iter()
                        .map(|members| {
                            let t = members.iter().filter(|&&row| treated[row]).count();
                            (t, members.len() - t)
                        })
                        .collect();
                    shapes.sort_unstable();
                    shapes
                };
                assert_eq!(shape(&ours), shape(&theirs), "{label}: subclass sizes");
            } else {
                assert_eq!(ours, theirs, "{label}: subclasses");
            }
            partitions += 1;
        }

        if optimal {
            let table = matched.unit_table();
            assert!(
                table
                    .weight()
                    .iter()
                    .all(|w| w.to_bits() == 1.0_f64.to_bits()),
                "{label}: 1:1 weights"
            );
        } else if full {
            let (raw, normalized) = weights(&matched);
            let treated = data.treated();
            for group in [true, false] {
                let sorted = |values: &[f64]| -> Vec<f64> {
                    let mut kept: Vec<f64> = (0..values.len())
                        .filter(|&row| treated[row] == group)
                        .map(|row| values[row])
                        .collect();
                    kept.sort_by(f64::total_cmp);
                    kept
                };
                for (ours, theirs, what) in [
                    (sorted(&raw), sorted(&run.weights_raw), "raw"),
                    (sorted(&normalized), sorted(&run.weights), "normalised"),
                ] {
                    for (got, want) in ours.iter().zip(&theirs) {
                        assert_close(&format!("{label} {what} weights"), *got, *want, 1e-12);
                    }
                }
            }
        } else {
            let (raw, normalized) = weights(&matched);
            for row in 0..data.len() {
                assert_close(
                    &format!("{label} raw weight of row {row}"),
                    raw[row],
                    run.weights_raw[row],
                    1e-12,
                );
                assert_close(
                    &format!("{label} weight of row {row}"),
                    normalized[row],
                    run.weights[row],
                    1e-12,
                );
            }
        }
        assert_eq!(
            matched.n_focal(),
            focal.len(),
            "{label}: focal units counted"
        );
    }
    println!("{pair_runs} pair runs and {partitions} subclass runs agree with matchit()");
    assert_eq!(pair_runs, 10);
    assert_eq!(partitions, 6);
}
