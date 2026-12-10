//! The methods and options of `treatment::match_groups` beyond the core
//! ones, checked against R 4.6's `MatchIt` 4.8.2 on `lalonde`.
//!
//! The reference is `tests/data/matchit_door_methods.json`, written by
//! `tests/data/matchit_door_methods.R` from the data of `r_door.rs`
//! (`lalonde` with age jittered so that no two units share a score), with
//! sampling weights `0.5 + (row mod 7) / 4`. Each run is the options of its
//! `matchit()` call. What is checked:
//!
//! * The distance equals `matchit()`'s to 1e-9 relative, as in `r_door.rs`.
//!   With `reestimate` the kept units carry the second fit's scores and the
//!   discarded the first fit's, as `matchit()` reports them.
//! * The just-identified covariate balancing score equals the root of its
//!   balance conditions, which the script finds by Newton's method, to 1e-7
//!   (`CBPS_BOUND`). `matchit()`'s own fit stops about 6e-4 short of the
//!   root, which the test asserts, so the pairs are compared with
//!   `matchit()` run on the root as a score.
//! * Where the match is unique, `match_matrix()` equals `match.matrix`, each
//!   focal unit's matches in the order assigned: `mahvars`, a variable
//!   ratio under the ATT and the ATC, the Mahalanobis and rank-based
//!   Mahalanobis distances, a distance matrix, `discard` (also under the
//!   ATC, where the treated are the other group) and `reestimate`, the
//!   covariate balancing score, k:k pairs within CEM's strata under the ATT
//!   and the ATC, and sampling weights in the propensity model. For 1:1
//!   genetic matching with its weights pinned to 1, each focal unit's
//!   matches are compared as a set, since `matchit()` orders them in a way
//!   of its own.
//! * Optimal matching on a distance matrix has many optima, as on a score
//!   (`r_door.rs`), so its total distance is compared, to 1e-9 relative.
//! * The discarded rows equal `matchit()`'s.
//! * Subclassification after `discard`, under the ATE with sampling
//!   weights, and exact matching with sampling weights: the partition and
//!   every weight equal `matchit()`'s. With sampling weights a subclass's
//!   share of treated units is weighted by them. Full matching with sampling
//!   weights has many optima, so its total distance is compared.
//! * The raw and normalised weights equal `matchit()`'s to 1e-12 relative
//!   wherever the match is compared unit by unit.
//! * Cardinality matching (ratio 1) and profile matching for the ATT, with
//!   tolerances of 0.1 standard deviations on the numeric covariates: where
//!   the search proves its subset the largest, the numbers of treated and
//!   untreated units selected equal those of `matchit()` with HiGHS. The
//!   subsets themselves are not unique.

use crate::r_reference;

use std::collections::{BTreeMap, BTreeSet};

use epistat_core::{CaseWeights, Estimand};
use epistat_matching::engine::TreatmentData;
use epistat_matching::treatment::{
    self, Caliper, Cardinality, Cem, Covariates, Discard, DiscardGroup, Distance, Full, Genetic,
    K2k, Mahalanobis, Method, Nearest, Optimal, Options, PairDistances, Propensity, PsModel,
    SolverLimits, Subclass, Tolerance, VariableRatio,
};
use epistat_matching::{MatchKind, Matched, MethodReport};
use r_reference::{Versions, assert_r_version, reference};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    data: Data,
    runs: Vec<Run>,
    cardinality: Vec<CardinalityRun>,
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
    sw: Vec<f64>,
    ps: Vec<f64>,
    ps_cbps: Vec<f64>,
}

#[derive(Deserialize)]
struct Run {
    name: String,
    weights_raw: Vec<f64>,
    weights: Vec<f64>,
    distance: Option<Vec<f64>>,
    matches: Option<Vec<Matches>>,
    subclass: Option<Vec<Option<u32>>>,
    discarded: Vec<u32>,
}

#[derive(Deserialize)]
struct Matches {
    focal: u32,
    matched: Vec<u32>,
}

#[derive(Deserialize)]
struct CardinalityRun {
    name: String,
    selected_treated: usize,
    selected_control: usize,
}

/// The crate's just-identified covariate balancing score against the root
/// of its balance conditions that the script finds by Newton's method. The
/// crate's fit stops when the gradient of its loss is small, which
/// `r_cbps.rs` turns into a bound on the distance from the root; here the
/// scores are within 4e-8 of it. CBPS's `optim()` stops at a relative
/// change of the loss of 1.5e-8, about 6e-4 from the root on the
/// probability scale here, so `matchit()`'s own fit is compared with the
/// root only to show that it falls short.
const CBPS_BOUND: f64 = 1e-7;

const NUMERIC: [&str; 6] = ["age", "educ", "married", "nodegree", "re74", "re75"];

fn treated(data: &Data) -> Vec<bool> {
    data.treat.iter().map(|&t| t == 1).collect()
}

/// The view as `r_door.rs` builds it, with the sampling weights when
/// `sampling` is set.
fn view(data: &Data, sampling: bool) -> TreatmentData {
    let treated = treated(data);
    let builder = TreatmentData::builder(&data.id, &treated)
        .numeric("age", &data.age)
        .numeric("educ", &data.educ)
        .categorical("race", &data.race)
        .numeric("married", &data.married)
        .numeric("nodegree", &data.nodegree)
        .numeric("re74", &data.re74)
        .numeric("re75", &data.re75);
    let builder = if sampling {
        builder.weights(CaseWeights::sampling(&data.sw).expect("valid weights"))
    } else {
        builder
    };
    builder.build().expect("lalonde is a valid view")
}

/// The view of `treat ~ race + married + nodegree`, every column
/// categorical, for exact matching.
fn exact_view(data: &Data) -> TreatmentData {
    let treated = treated(data);
    let level = |values: &[f64]| -> Vec<String> { values.iter().map(f64::to_string).collect() };
    TreatmentData::builder(&data.id, &treated)
        .categorical("race", &data.race)
        .categorical("married", level(&data.married))
        .categorical("nodegree", level(&data.nodegree))
        .weights(CaseWeights::sampling(&data.sw).expect("valid weights"))
        .build()
        .expect("a valid view")
}

/// `|ps_t - ps_c|` for every treated and untreated pair, R's `outer()` of
/// its propensity scores.
fn pair_matrix(data: &Data) -> PairDistances {
    let treated = treated(data);
    let (t, c): (Vec<usize>, Vec<usize>) = (0..data.id.len()).partition(|&row| treated[row]);
    PairDistances {
        rows: t
            .iter()
            .map(|&a| {
                c.iter()
                    .map(|&b| Some((data.ps[a] - data.ps[b]).abs()))
                    .collect()
            })
            .collect(),
    }
}

fn numeric() -> Covariates {
    Covariates::Named(NUMERIC.iter().map(ToString::to_string).collect())
}

/// Genetic matching with the starting weights only.
fn genetic() -> Method {
    Method::Genetic(Genetic {
        population: 0,
        ..Genetic::default()
    })
}

/// The options of each run and whether it reads the sampling weights.
fn options(name: &str, data: &Data) -> (Options, bool) {
    let nearest = |nearest: Nearest| Method::Nearest(nearest);
    let variable = Nearest::new().variable_ratio(VariableRatio {
        mean: 2.0,
        min: 1,
        max: 3,
    });
    let discard = |group| Some(Discard::group(group));
    let options = match name {
        "mahvars" => Options {
            method: nearest(
                Nearest::new()
                    .caliper(Caliper::Sd(0.25))
                    .mahvars(["age", "educ", "re74", "re75"]),
            ),
            ..Options::new(Estimand::Att)
        },
        "variable_ratio" => Options {
            method: nearest(variable),
            ..Options::new(Estimand::Att)
        },
        "variable_ratio_atc" => Options {
            method: nearest(variable),
            estimand: Estimand::Atc,
            ..Options::new(Estimand::Att)
        },
        "mahalanobis" | "robust_mahalanobis" => Options {
            distance: if name == "mahalanobis" {
                Distance::Mahalanobis(Mahalanobis::default())
            } else {
                Distance::RobustMahalanobis
            },
            covariates: numeric(),
            ..Options::new(Estimand::Att)
        },
        "matrix" => Options {
            distance: Distance::Matrix(pair_matrix(data)),
            ..Options::new(Estimand::Att)
        },
        "matrix_optimal" => Options {
            method: Method::Optimal(Optimal::default()),
            distance: Distance::Matrix(pair_matrix(data)),
            ..Options::new(Estimand::Att)
        },
        "discard_both" => Options {
            discard: discard(DiscardGroup::Both),
            ..Options::new(Estimand::Att)
        },
        "discard_treated_atc" => Options {
            discard: discard(DiscardGroup::Treated),
            estimand: Estimand::Atc,
            ..Options::new(Estimand::Att)
        },
        "discard_control_reestimate" => Options {
            discard: Some(Discard::group(DiscardGroup::Control).reestimated()),
            ..Options::new(Estimand::Att)
        },
        "discard_treated_subclass" => Options {
            method: Method::Subclass(Subclass::default()),
            discard: discard(DiscardGroup::Treated),
            ..Options::new(Estimand::Att)
        },
        "cbps_exact" | "cbps_exact_root" => Options {
            distance: Distance::Propensity(Propensity {
                model: PsModel::Cbps { over: false },
                ..Propensity::default()
            }),
            ..Options::new(Estimand::Att)
        },
        "genetic" => Options {
            method: genetic(),
            covariates: numeric(),
            ..Options::new(Estimand::Att)
        },
        "cem_k2k" | "cem_k2k_atc" => Options {
            method: Method::Cem(Cem {
                k2k: Some(K2k::default()),
                ..Cem::default()
            }),
            distance: Distance::None,
            estimand: if name == "cem_k2k" {
                Estimand::Att
            } else {
                Estimand::Atc
            },
            ..Options::new(Estimand::Att)
        },
        "sampling_nearest" => Options::new(Estimand::Att),
        "sampling_subclass_ate" => Options {
            method: Method::Subclass(Subclass::default()),
            estimand: Estimand::Ate,
            ..Options::new(Estimand::Att)
        },
        "sampling_exact" => Options {
            method: Method::Exact,
            distance: Distance::None,
            ..Options::new(Estimand::Att)
        },
        "sampling_full_atc" => Options {
            method: Method::Full(Full::default()),
            estimand: Estimand::Atc,
            ..Options::new(Estimand::Att)
        },
        other => panic!("run {other}"),
    };
    (options, name.starts_with("sampling"))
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

/// The sum over pairs of their distance in the matrix.
fn pair_total(matched: &Matched, data: &Data) -> f64 {
    matched
        .sets()
        .flat_map(|set| {
            set.controls().iter().map(move |&control| {
                (data.ps[set.focal() as usize] - data.ps[control as usize]).abs()
            })
        })
        .sum()
}

/// The sum over subclasses of the distances between their treated and
/// untreated units, as `matchit_door.R` writes it for full matching.
fn subclass_total(subclass: &[Option<u32>], treated: &[bool], score: &[f64]) -> f64 {
    let mut members: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (row, number) in subclass.iter().enumerate() {
        if let Some(number) = number {
            members.entry(*number).or_default().push(row);
        }
    }
    members
        .values()
        .map(|rows| {
            let mut total = 0.0;
            for &t in rows.iter().filter(|&&row| treated[row]) {
                for &c in rows.iter().filter(|&&row| !treated[row]) {
                    total += (score[t] - score[c]).abs();
                }
            }
            total
        })
        .sum()
}

#[test]
fn the_door_s_further_methods_and_options_give_matchit_s_matches_on_lalonde() {
    let reference: Reference = reference("matchit_door_methods.json");
    assert_r_version(&reference.versions["r"]);
    assert_eq!(reference.versions["matchit"], "4.8.2");
    let data = &reference.data;
    let treated = treated(data);
    for run in &reference.runs {
        let label = run.name.as_str();
        let (options, sampling) = options(label, data);
        let view = if label == "sampling_exact" {
            exact_view(data)
        } else {
            view(data, sampling)
        };
        let matched = treatment::match_groups(&view, &options)
            .unwrap_or_else(|error| panic!("{label}: {error}"));

        if let Some(mut want) = run.distance.as_ref() {
            let got = matched.distance().expect("a score distance");
            let bound = if label.starts_with("cbps") {
                CBPS_BOUND
            } else {
                1e-9
            };
            if label == "cbps_exact" {
                // matchit()'s own fit stops short of the root.
                let short = want
                    .iter()
                    .zip(&data.ps_cbps)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(short > 1e-4, "{label}: CBPS within {short:e} of the root");
                want = &data.ps_cbps;
            }
            for (row, (&got, &want)) in got.iter().zip(want).enumerate() {
                assert_close(&format!("{label} distance of row {row}"), got, want, bound);
            }
        }
        assert_eq!(
            matched.discarded(),
            run.discarded
                .iter()
                .copied()
                .filter(|&row| treated[row as usize] == (options.estimand != Estimand::Atc))
                .collect::<Vec<_>>(),
            "{label}: the discarded focal units"
        );
        assert_eq!(
            matched.sample_sizes().other().discarded(),
            run.discarded
                .iter()
                .filter(|&&row| treated[row as usize] != (options.estimand != Estimand::Atc))
                .count(),
            "{label}: the discarded units of the other group"
        );

        let mut unit_by_unit = true;
        match label {
            "matrix_optimal" => {
                let want: f64 = run
                    .matches
                    .as_ref()
                    .expect("pairs")
                    .iter()
                    .flat_map(|m| {
                        m.matched
                            .iter()
                            .map(move |&c| (data.ps[m.focal as usize] - data.ps[c as usize]).abs())
                    })
                    .sum();
                assert_close(
                    &format!("{label} total"),
                    pair_total(&matched, data),
                    want,
                    1e-9,
                );
                assert_eq!(matched.n_sets(), 185, "{label}");
                unit_by_unit = false;
            }
            "cbps_exact" => {
                // matchit()'s pairs are those of its fit, which is not the
                // root; "cbps_exact_root" compares the pairs.
                assert_eq!(matched.n_sets(), 185, "{label}");
                unit_by_unit = false;
            }
            "sampling_full_atc" => {
                let got: Vec<Option<u32>> = (0..view.len())
                    .map(|row| matched.subclass_of(u32::try_from(row).expect("rows fit u32")))
                    .collect();
                let want = run.subclass.as_ref().expect("subclasses");
                let score = run.distance.as_ref().expect("a score");
                assert_close(
                    &format!("{label} total"),
                    subclass_total(&got, &treated, score),
                    subclass_total(want, &treated, score),
                    1e-9,
                );
                unit_by_unit = false;
            }
            _ => {}
        }
        if let (Some(want), true) = (&run.matches, unit_by_unit) {
            assert_eq!(matched.kind(), MatchKind::Pairs, "{label}");
            let got = matched.match_matrix().expect("pairs have a match matrix");
            let want_focal: Vec<u32> = want.iter().map(|m| m.focal).collect();
            let mut want_focal_sorted = want_focal.clone();
            want_focal_sorted.sort_unstable();
            assert_eq!(got.focal(), want_focal_sorted, "{label}: the focal units");
            for m in want {
                let at = got
                    .focal()
                    .iter()
                    .position(|&row| row == m.focal)
                    .expect("every focal unit is listed");
                if label.starts_with("genetic") {
                    let got: BTreeSet<u32> = got.matched()[at].iter().copied().collect();
                    let want: BTreeSet<u32> = m.matched.iter().copied().collect();
                    assert_eq!(got, want, "{label}: matches of row {}", m.focal);
                } else {
                    assert_eq!(
                        got.matched()[at],
                        m.matched,
                        "{label}: matches of row {}",
                        m.focal
                    );
                }
            }
        }
        if let (Some(want), true) = (&run.subclass, unit_by_unit && run.matches.is_none()) {
            let got = partition(
                (0..view.len())
                    .map(|row| matched.subclass_of(u32::try_from(row).expect("rows fit u32"))),
            );
            assert_eq!(got, partition(want.iter().copied()), "{label}: subclasses");
        }
        if unit_by_unit {
            let (raw, normalized) = weights(&matched);
            for row in 0..view.len() {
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
        let accounted = match matched.kind() {
            MatchKind::Pairs => matched.n_sets(),
            _ => matched
                .unit_table()
                .role()
                .iter()
                .filter(|&&role| role == matched.focal_role())
                .count(),
        };
        assert_eq!(
            accounted + matched.unmatched().len(),
            matched.n_focal(),
            "{label}: every focal unit is matched or listed"
        );
        if sampling {
            assert_eq!(matched.sampling_weights(), Some(&data.sw[..]), "{label}");
        }
    }
}

#[test]
fn cardinality_and_profile_matching_select_matchit_s_numbers_of_units() {
    let reference: Reference = reference("matchit_door_methods.json");
    let data = &reference.data;
    let view = view(data, false);
    for run in &reference.cardinality {
        let label = run.name.as_str();
        let options = Options {
            method: Method::Cardinality(Cardinality {
                ratio: (label == "cardinality").then_some(1.0),
                tols: vec![Tolerance::Sd(0.1)],
                limits: SolverLimits {
                    time_limit: None,
                    node_limit: Some(4000),
                },
                ..Cardinality::default()
            }),
            distance: Distance::None,
            covariates: numeric(),
            ..Options::new(Estimand::Att)
        };
        let matched = treatment::match_groups(&view, &options)
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        assert_eq!(matched.kind(), MatchKind::Selection, "{label}");
        let Some(MethodReport::Cardinality(strata)) = matched.method_report() else {
            panic!("{label}: no report of the search");
        };
        let sizes = matched.sample_sizes();
        let (treated, control) = (sizes.focal().matched(), sizes.other().matched());
        if strata
            .iter()
            .all(epistat_matching::engine::StratumReport::proven_optimal)
        {
            assert_eq!(
                (treated, control),
                (run.selected_treated, run.selected_control),
                "{label}"
            );
        } else {
            assert!(
                treated + control <= run.selected_treated + run.selected_control,
                "{label}"
            );
        }
        assert_eq!(
            treated + matched.unmatched().len(),
            matched.n_focal(),
            "{label}: every focal unit is selected or listed"
        );
    }
}
