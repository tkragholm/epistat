//! The bounds of `bounds::ate_bounds` against the linear programme over arm
//! and causal type, solved by `epistat_optim::simplex::DenseSimplex`, for
//! every combination of the monotone assumptions on the tables of the R
//! reference; and the rules for ties, strata with one arm and weights.
//!
//! Tolerance. The simplex method stops when no reduced cost exceeds `1e-9`
//! of the largest cost, 1, and the bounds are found at a vertex, so its
//! optimum is exact but for the rounding of the pivots on numbers no larger
//! than 1 over a basis of at most six columns; `1e-12` is many times that.

use epistat_epi::Counts2x2;
use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone, StratumWeights, ate_bounds};
use epistat_optim::Error as LpError;
use epistat_optim::simplex::DenseSimplex;

use crate::r_bounds::tables;

const TOLERANCE: f64 = 1e-12;

/// The causal types `(Y(0), Y(1))`.
const TYPES: [(u8, u8); 4] = [(1, 1), (1, 0), (0, 1), (0, 0)];

/// The smallest and largest of `effect · λ` over `λ ≥ 0` with `columns · λ
/// = shares`, `None` when no `λ` meets the constraints.
pub(crate) fn extremes(columns: &[Vec<f64>], shares: &[f64], effect: &[f64]) -> Option<[f64; 2]> {
    let mut lp = DenseSimplex::new(columns, shares).unwrap();
    lp.set_cost(effect);
    match lp.solve() {
        Ok(()) => {}
        Err(LpError::Infeasible) => return None,
        Err(e) => panic!("the programme failed: {e}"),
    }
    let largest = lp.objective();
    let minus: Vec<f64> = effect.iter().map(|e| -e).collect();
    lp.set_cost(&minus);
    lp.solve().unwrap();
    Some([-lp.objective(), largest])
}

/// The programme over the shares of response types: the columns of `A`,
/// the right-hand side `g`, and each type's `Y(1)` and `Y(0)`.
pub(crate) struct Types {
    pub(crate) columns: Vec<Vec<f64>>,
    pub(crate) g: Vec<f64>,
    pub(crate) c1: Vec<f64>,
    pub(crate) c0: Vec<f64>,
}

impl Types {
    fn effect(&self) -> Vec<f64> {
        self.c1.iter().zip(&self.c0).map(|(a, b)| a - b).collect()
    }
}

/// One stratum's programme: a share of persons for each arm and causal
/// type, the types that break the response assumption left out, the four
/// observed cells as constraints and, under the selection assumption, the
/// difference of each potential outcome's mean between the arms set to a
/// surplus of the sign assumed.
pub(crate) fn stratum_types(t: &Counts2x2, assume: Assumptions) -> Types {
    let n = t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases;
    let shares = [
        t.unexposed_noncases / n,
        t.unexposed_cases / n,
        t.exposed_noncases / n,
        t.exposed_cases / n,
    ];
    let arm = [shares[0] + shares[1], shares[2] + shares[3]];
    let selection = assume.selection.filter(|_| arm[0] > 0.0 && arm[1] > 0.0);
    let rows = if selection.is_some() { 6 } else { 4 };
    let (mut columns, mut c1, mut c0) = (Vec::new(), Vec::new(), Vec::new());
    for a in 0..2 {
        for (y0, y1) in TYPES {
            let breaks = match assume.response {
                Some(Monotone::Increasing) => y1 < y0,
                Some(Monotone::Decreasing) => y1 > y0,
                None => false,
            };
            if breaks {
                continue;
            }
            let mut column = vec![0.0; rows];
            let seen = if a == 1 { y1 } else { y0 };
            column[2 * a + usize::from(seen)] = 1.0;
            if selection.is_some() {
                let sign = if a == 1 { 1.0 } else { -1.0 };
                column[4] = sign * f64::from(y1) / arm[a];
                column[5] = sign * f64::from(y0) / arm[a];
            }
            columns.push(column);
            c1.push(f64::from(y1));
            c0.push(f64::from(y0));
        }
    }
    let mut g = shares.to_vec();
    if let Some(direction) = selection {
        let surplus = match direction {
            Monotone::Increasing => -1.0,
            Monotone::Decreasing => 1.0,
        };
        for row in [4, 5] {
            let mut column = vec![0.0; rows];
            column[row] = surplus;
            columns.push(column);
            c1.push(0.0);
            c0.push(0.0);
        }
        g.extend([0.0, 0.0]);
    }
    Types { columns, g, c1, c0 }
}

/// The bounds of one stratum's table by the linear programme.
fn programme(t: &Counts2x2, assume: Assumptions) -> Option<[f64; 2]> {
    let types = stratum_types(t, assume);
    extremes(&types.columns, &types.g, &types.effect())
}

pub(crate) const DIRECTIONS: [Option<Monotone>; 3] =
    [None, Some(Monotone::Increasing), Some(Monotone::Decreasing)];

pub(crate) fn reference_tables() -> Vec<(Vec<Counts2x2>, Option<Vec<f64>>)> {
    #[derive(serde::Deserialize)]
    struct Reference {
        cases: Vec<Case>,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        cells: Vec<[f64; 4]>,
        weights: Option<Vec<f64>>,
    }
    let reference: Reference = epistat_testkit::load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/bounds.json"
    ));
    reference
        .cases
        .into_iter()
        .map(|c| (tables(&c.cells), c.weights))
        .collect()
}

#[test]
fn ate_bounds_are_those_of_the_linear_programme() {
    let mut worst = 0.0_f64;
    for (strata, weights) in reference_tables() {
        let given = weights.as_deref();
        for response in DIRECTIONS {
            for selection in DIRECTIONS {
                let assumptions = Assumptions {
                    response,
                    selection,
                };
                let options = BoundsOptions {
                    assumptions,
                    weights: given.map_or(StratumWeights::Shares, StratumWeights::Given),
                    ..Default::default()
                };
                let got = ate_bounds(&strata, &options).unwrap();
                let n: Vec<f64> = strata
                    .iter()
                    .map(|t| {
                        t.exposed_cases
                            + t.exposed_noncases
                            + t.unexposed_cases
                            + t.unexposed_noncases
                    })
                    .collect();
                let w: Vec<f64> = given.map_or_else(|| n.clone(), <[f64]>::to_vec);
                let total: f64 = w.iter().sum();
                let mut want = Some([0.0, 0.0]);
                for (t, &ws) in strata.iter().zip(&w) {
                    if ws == 0.0 {
                        continue;
                    }
                    want = want
                        .zip(programme(t, assumptions))
                        .map(|(sum, b)| [sum[0] + ws / total * b[0], sum[1] + ws / total * b[1]]);
                }
                let label = format!("{response:?} {selection:?}");
                match (got, want) {
                    (None, None) => {}
                    (Some(got), Some(want)) => {
                        let e = got.bounds.effect;
                        for (g, w) in [(e.lower.value, want[0]), (e.upper.value, want[1])] {
                            assert!((g - w).abs() <= TOLERANCE, "{label}: {g} against {w}");
                            worst = worst.max((g - w).abs() / TOLERANCE);
                        }
                    }
                    (got, want) => panic!("{label}: {got:?} against the programme's {want:?}"),
                }
            }
        }
    }
    println!("worst {worst:.3} of the tolerance");
}

const TABLE: Counts2x2 = Counts2x2 {
    exposed_cases: 30.0,
    exposed_noncases: 70.0,
    unexposed_cases: 40.0,
    unexposed_noncases: 260.0,
};

/// A table whose arms have the same risk, 0.25.
const TIED: Counts2x2 = Counts2x2 {
    exposed_cases: 10.0,
    exposed_noncases: 30.0,
    unexposed_cases: 20.0,
    unexposed_noncases: 60.0,
};

#[test]
fn a_tie_between_the_two_risks_has_no_standard_error() {
    // A decreasing response with an increasing selection puts m1 below the
    // smaller of r0 and r1; at r0 = r1 the upper end is a kink.
    let options = BoundsOptions {
        assumptions: Assumptions {
            response: Some(Monotone::Decreasing),
            selection: Some(Monotone::Increasing),
        },
        ..Default::default()
    };
    let got = ate_bounds(&[TIED], &options).unwrap().unwrap().bounds;
    assert_eq!(got.effect.upper.value, 0.0);
    assert!(got.effect.upper.se.is_none());
    assert!(got.effect.lower.se.is_some());
    // Both increasing meet at r0 = r1 without a kink: the interval of m1 is
    // the point r0 and each end is one candidate.
    let options = BoundsOptions {
        assumptions: Assumptions {
            response: Some(Monotone::Increasing),
            selection: Some(Monotone::Increasing),
        },
        ..Default::default()
    };
    let got = ate_bounds(&[TIED], &options).unwrap().unwrap().bounds;
    assert_eq!([got.effect.lower.value, got.effect.upper.value], [0.0, 0.0]);
    assert_eq!(got.effect.lower.se, Some(0.0));
    assert!(got.effect.upper.se.is_some());
}

#[test]
fn a_stratum_with_one_arm_is_listed_and_selection_restricts_nothing_there() {
    let untreated = Counts2x2 {
        exposed_cases: 0.0,
        exposed_noncases: 0.0,
        unexposed_cases: 12.0,
        unexposed_noncases: 48.0,
    };
    let empty = Counts2x2 {
        unexposed_cases: 0.0,
        unexposed_noncases: 0.0,
        ..untreated
    };
    let selection = BoundsOptions {
        assumptions: Assumptions {
            response: None,
            selection: Some(Monotone::Increasing),
        },
        ..Default::default()
    };
    let got = ate_bounds(&[TABLE, untreated, empty], &selection)
        .unwrap()
        .unwrap();
    assert_eq!(got.one_arm, vec![1]);
    let alone = ate_bounds(&[untreated], &selection).unwrap().unwrap();
    let manski = ate_bounds(&[untreated], &BoundsOptions::default())
        .unwrap()
        .unwrap();
    assert_eq!(alone.bounds, manski.bounds);
    // A stratum of weight 0 leaves the bounds.
    let options = BoundsOptions {
        weights: StratumWeights::Given(&[1.0, 0.0]),
        ..BoundsOptions::default()
    };
    let weighted = ate_bounds(&[TABLE, untreated], &options).unwrap().unwrap();
    let single = ate_bounds(&[TABLE], &BoundsOptions::default())
        .unwrap()
        .unwrap();
    assert_eq!(weighted.bounds.effect, single.bounds.effect);
    assert_eq!(weighted.one_arm, Vec::<usize>::new());
}

#[test]
fn weights_and_tables_are_checked() {
    use epistat_core::Classify;
    let bad = |weights: &[f64]| {
        let options = BoundsOptions {
            weights: StratumWeights::Given(weights),
            ..BoundsOptions::default()
        };
        ate_bounds(&[TABLE, TIED], &options).unwrap_err()
    };
    assert_eq!(bad(&[1.0]).code(), "input.length");
    assert_eq!(bad(&[1.0, -1.0]).code(), "input.domain");
    assert_eq!(bad(&[1.0, f64::NAN]).code(), "input.not_finite");
    assert_eq!(bad(&[0.0, 0.0]).code(), "epi.invalid");
    let empty = Counts2x2 {
        exposed_cases: 0.0,
        exposed_noncases: 0.0,
        unexposed_cases: 0.0,
        unexposed_noncases: 0.0,
    };
    let options = BoundsOptions {
        weights: StratumWeights::Given(&[1.0, 1.0]),
        ..BoundsOptions::default()
    };
    assert_eq!(
        ate_bounds(&[TABLE, empty], &options).unwrap_err().code(),
        "input.domain"
    );
    let options = BoundsOptions::default();
    assert_eq!(ate_bounds(&[], &options).unwrap_err().code(), "input.empty");
    assert_eq!(
        ate_bounds(&[empty], &options).unwrap_err().code(),
        "epi.invalid"
    );
    let negative = Counts2x2 {
        exposed_cases: -1.0,
        ..TABLE
    };
    assert_eq!(
        ate_bounds(&[negative], &options).unwrap_err().code(),
        "input.domain"
    );
    let nan = Counts2x2 {
        unexposed_noncases: f64::NAN,
        ..TABLE
    };
    assert_eq!(
        ate_bounds(&[nan], &options).unwrap_err().code(),
        "input.not_finite"
    );
}

/// The compliance types `(X(0), X(1))`: never takers, compliers, defiers,
/// always takers.
const TAKERS: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

/// The programme over the pairs of a compliance type and a causal type.
pub(crate) fn iv_types(tables: &[Counts2x2; 2], no_defiers: bool) -> Types {
    let mut g = Vec::new();
    for t in tables {
        let n = t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases;
        g.extend([
            t.unexposed_noncases / n,
            t.unexposed_cases / n,
            t.exposed_noncases / n,
            t.exposed_cases / n,
        ]);
    }
    let (mut columns, mut c1, mut c0) = (Vec::new(), Vec::new(), Vec::new());
    for (a0, a1) in TAKERS {
        if no_defiers && (a0, a1) == (1, 0) {
            continue;
        }
        for (y0, y1) in TYPES {
            let mut column = vec![0.0; 8];
            for (z, x) in [(0, a0), (1, a1)] {
                let y = if x == 1 { y1 } else { y0 };
                column[4 * z + 2 * x + usize::from(y)] = 1.0;
            }
            columns.push(column);
            c1.push(f64::from(y1));
            c0.push(f64::from(y0));
        }
    }
    Types { columns, g, c1, c0 }
}

/// The sharp bounds of the effect, the risk with the treatment and the risk
/// without it by the linear programme over the pairs of a compliance type
/// and a causal type, `None` when no shares reproduce the tables.
fn iv_programme(tables: &[Counts2x2; 2], no_defiers: bool) -> Option<[[f64; 2]; 3]> {
    let types = iv_types(tables, no_defiers);
    let targets = [types.effect(), types.c1.clone(), types.c0.clone()];
    let mut out = [[0.0; 2]; 3];
    for (k, target) in targets.iter().enumerate() {
        out[k] = extremes(&types.columns, &types.g, target)?;
    }
    Some(out)
}

/// Tables of counts from a fixed sequence, some of which break the
/// inequalities.
pub(crate) fn iv_tables(count: usize) -> Vec<[Counts2x2; 2]> {
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % 41) as f64
    };
    (0..count)
        .map(|_| {
            [(); 2].map(|()| Counts2x2 {
                exposed_cases: next(),
                exposed_noncases: next(),
                unexposed_cases: next(),
                unexposed_noncases: next() + 1.0,
            })
        })
        .collect()
}

#[test]
fn iv_sharp_bounds_are_those_of_the_linear_programme() {
    use epistat_epi::bounds::instrument::{IvOptions, iv_bounds};
    let mut tables: Vec<[Counts2x2; 2]> = crate::r_bounds_iv::cases()
        .iter()
        .map(crate::r_bounds_iv::Case::tables)
        .collect();
    tables.extend(iv_tables(300));
    let (mut worst, mut refuted) = (0.0_f64, [0; 2]);
    for t in &tables {
        for no_defiers in [false, true] {
            let options = IvOptions {
                no_defiers,
                ..IvOptions::default()
            };
            let got = iv_bounds(t, &options).unwrap();
            let holds = if no_defiers {
                got.monotonicity_inequalities
            } else {
                got.instrumental_inequalities
            };
            let want = iv_programme(t, no_defiers);
            assert_eq!(
                holds,
                want.is_some(),
                "{t:?} {no_defiers}: the inequalities"
            );
            assert_eq!(got.sharp.is_some(), want.is_some());
            let (Some(got), Some(want)) = (got.sharp, want) else {
                refuted[usize::from(no_defiers)] += 1;
                continue;
            };
            for (ends, w) in [got.effect, got.risk1, got.risk0].iter().zip(want) {
                for (g, w) in [(ends.lower.value, w[0]), (ends.upper.value, w[1])] {
                    assert!(
                        (g - w).abs() <= TOLERANCE,
                        "{t:?} {no_defiers}: {g} against {w}"
                    );
                    worst = worst.max((g - w).abs() / TOLERANCE);
                }
            }
        }
    }
    // Both kinds of table occur among those tried.
    assert!(refuted[0] > 0 && refuted[0] < tables.len());
    assert!(refuted[1] > refuted[0]);
    println!(
        "worst {worst:.3} of the tolerance, refuted {refuted:?} of {}",
        tables.len()
    );
}

#[test]
fn iv_bounds_refuse_an_instrument_level_without_persons() {
    use epistat_core::Classify;
    use epistat_epi::bounds::instrument::{IvOptions, iv_bounds};
    let empty = Counts2x2 {
        exposed_cases: 0.0,
        exposed_noncases: 0.0,
        unexposed_cases: 0.0,
        unexposed_noncases: 0.0,
    };
    let options = IvOptions::default();
    assert_eq!(
        iv_bounds(&[TABLE, empty], &options).unwrap_err().code(),
        "epi.invalid"
    );
    let negative = Counts2x2 {
        exposed_noncases: -2.0,
        ..TABLE
    };
    assert_eq!(
        iv_bounds(&[TABLE, negative], &options).unwrap_err().code(),
        "input.domain"
    );
    let infinite = Counts2x2 {
        unexposed_cases: f64::INFINITY,
        ..TABLE
    };
    assert_eq!(
        iv_bounds(&[infinite, TABLE], &options).unwrap_err().code(),
        "input.not_finite"
    );
}

#[test]
fn sensitivity_runs_from_the_standardised_difference_to_manski() {
    use epistat_epi::bounds::sensitivity::sensitivity_bounds;
    for (strata, weights) in reference_tables() {
        let weights = weights
            .as_deref()
            .map_or(StratumWeights::Shares, StratumWeights::Given);
        let options = BoundsOptions {
            weights,
            ..BoundsOptions::default()
        };
        let manski = ate_bounds(&strata, &options).unwrap().unwrap();
        for delta in [1.0, 2.5] {
            let got = sensitivity_bounds(&strata, delta, weights).unwrap();
            for (g, w) in [
                (got.effect.lower.value, manski.bounds.effect.lower.value),
                (got.effect.upper.value, manski.bounds.effect.upper.value),
            ] {
                assert!((g - w).abs() <= 1e-15, "delta {delta}: {g} against {w}");
            }
        }
        // At 0 the ends meet where every stratum with weight has both arms.
        if manski.one_arm.is_empty() {
            let point = sensitivity_bounds(&strata, 0.0, weights).unwrap().effect;
            assert!((point.lower.value - point.upper.value).abs() <= 1e-15);
        }
    }
}

#[test]
fn sensitivity_has_no_standard_error_at_a_clipped_risk() {
    use epistat_epi::bounds::sensitivity::sensitivity_bounds;
    // r1 = 0.3: at delta = 0.3 the lower end of m1 is max(0, r1 - delta),
    // a kink.
    let got = sensitivity_bounds(&[TABLE], 0.3, StratumWeights::Shares).unwrap();
    assert!(got.effect.lower.se.is_none());
    assert!(got.risk1.lower.se.is_none());
    assert!(got.effect.upper.se.is_some());
    let near = sensitivity_bounds(&[TABLE], 0.299, StratumWeights::Shares).unwrap();
    assert!(near.effect.lower.se.is_some());
}

#[test]
fn sensitivity_refuses_a_bad_delta() {
    use epistat_core::Classify;
    use epistat_epi::bounds::sensitivity::sensitivity_bounds;
    let code = |delta: f64| {
        sensitivity_bounds(&[TABLE], delta, StratumWeights::Shares)
            .unwrap_err()
            .code()
    };
    assert_eq!(code(-0.1), "input.domain");
    assert_eq!(code(f64::NAN), "input.not_finite");
    assert_eq!(code(f64::INFINITY), "input.not_finite");
}
