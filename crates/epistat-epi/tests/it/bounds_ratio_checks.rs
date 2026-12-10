//! The risk ratio bounds of `Bounds::risk_ratio` against the
//! linear-fractional programme over the shares of the response types,
//! solved by the transform of Charnes and Cooper with
//! `epistat_optim::simplex::DenseSimplex`: without an instrument for every
//! combination of the monotone assumptions on the tables of the R
//! reference, over strata at once; with an instrument for the sharp bounds
//! with and without defiers on the tables of the reference and 300 more.
//!
//! The programme `max c1'λ / c0'λ` subject to `A λ = g`, `λ >= 0` becomes,
//! with `t = 1 / c0'λ` and `μ = t λ`, the linear programme `max c1'μ`
//! subject to `A μ - g t = 0`, `c0'μ = 1`, `μ >= 0`, `t >= 0`. It is
//! unbounded when a feasible `λ` has `c0'λ = 0` and `c1'λ > 0`, and
//! infeasible when every feasible `λ` has `c0'λ = 0`.
//!
//! Tolerance. The simplex method stops at a vertex, so its optimum is exact
//! but for the rounding of the pivots. The entries are cell shares, 1 and
//! inverse arm shares no larger than 40, and `μ` is scaled by `t`, at most
//! the inverse of the smallest risk without the treatment, about 50 here;
//! `1e-10` relative is many times the rounding over bases of at most 30
//! columns.

use epistat_epi::Counts2x2;
use epistat_epi::bounds::instrument::{Defiers, iv_bounds};
use epistat_epi::bounds::ratio::RiskRatio;
use epistat_epi::bounds::{Assumptions, BoundsOptions, StratumShares, ate_bounds};
use epistat_optim::Error as LpError;
use epistat_optim::simplex::DenseSimplex;

use crate::bounds_checks::{
    DIRECTIONS, Types, iv_tables, iv_types, reference_tables, stratum_types,
};

const TOLERANCE: f64 = 1e-10;

/// The smallest and largest of `Σ w_s c1_s'λ_s / Σ w_s c0_s'λ_s` over
/// `λ_s >= 0` with `A_s λ_s = g_s` in each block `s`, by the transform of
/// Charnes and Cooper; `None` when every feasible point has a denominator
/// of 0, and no upper end when the ratio is unbounded above.
fn fractional(blocks: &[(f64, Types)]) -> Option<RiskRatio> {
    let rows: usize = blocks.iter().map(|(_, b)| b.g.len()).sum::<usize>() + 1;
    let (mut columns, mut c1) = (Vec::new(), Vec::new());
    let mut t = vec![0.0; rows];
    let mut start = 0;
    for (w, b) in blocks {
        for ((column, y1), y0) in b.columns.iter().zip(&b.c1).zip(&b.c0) {
            let mut full = vec![0.0; rows];
            full[start..start + column.len()].copy_from_slice(column);
            full[rows - 1] = w * y0;
            columns.push(full);
            c1.push(w * y1);
        }
        for (k, g) in b.g.iter().enumerate() {
            t[start + k] = -g;
        }
        start += b.g.len();
    }
    columns.push(t);
    c1.push(0.0);
    let mut g = vec![0.0; rows];
    g[rows - 1] = 1.0;
    let mut lp = DenseSimplex::new(&columns, &g).unwrap();
    let minus: Vec<f64> = c1.iter().map(|c| -c).collect();
    lp.set_cost(&minus);
    match lp.solve() {
        Ok(()) => {}
        Err(LpError::Infeasible) => return None,
        Err(e) => panic!("the programme failed: {e}"),
    }
    let lower = -lp.objective();
    lp.set_cost(&c1);
    let upper = match lp.solve() {
        Ok(()) => Some(lp.objective()),
        Err(LpError::Unbounded) => None,
        Err(e) => panic!("the programme failed: {e}"),
    };
    Some(RiskRatio { lower, upper })
}

fn close(label: &str, got: Option<RiskRatio>, want: Option<RiskRatio>) -> f64 {
    let (Some(got), Some(want)) = (got, want) else {
        assert_eq!(
            got.is_none(),
            want.is_none(),
            "{label}: {got:?} against {want:?}"
        );
        return 0.0;
    };
    let mut worst = 0.0_f64;
    for (g, w) in [(Some(got.lower), Some(want.lower)), (got.upper, want.upper)] {
        match (g, w) {
            (Some(g), Some(w)) => {
                let d = (g - w).abs() / w.abs().max(1.0);
                assert!(d <= TOLERANCE, "{label}: {got:?} against {want:?}");
                worst = worst.max(d);
            }
            (None, None) => {}
            _ => panic!("{label}: {got:?} against {want:?}"),
        }
    }
    worst
}

#[test]
fn ate_risk_ratio_is_that_of_the_fractional_programme() {
    let mut worst = 0.0_f64;
    let mut unbounded = 0;
    for (strata, weights) in reference_tables() {
        let given = weights.as_deref();
        let w: Vec<f64> = given.map_or_else(
            || {
                strata
                    .iter()
                    .map(|t| {
                        t.exposed_cases
                            + t.exposed_noncases
                            + t.unexposed_cases
                            + t.unexposed_noncases
                    })
                    .collect()
            },
            <[f64]>::to_vec,
        );
        for response in DIRECTIONS {
            for selection in DIRECTIONS {
                let assumptions = Assumptions {
                    response,
                    selection,
                };
                let options = BoundsOptions::new()
                    .assumptions(assumptions)
                    .shares(given.map_or(StratumShares::Observed, StratumShares::Given));
                let Some(got) = ate_bounds(&strata, &options).unwrap() else {
                    continue;
                };
                let blocks: Vec<(f64, Types)> = strata
                    .iter()
                    .zip(&w)
                    .filter(|&(_, &ws)| ws > 0.0)
                    .map(|(t, &ws)| (ws, stratum_types(t, assumptions)))
                    .collect();
                let want = fractional(&blocks);
                let label = format!("{response:?} {selection:?}");
                worst = worst.max(close(&label, got.bounds().risk_ratio().copied(), want));
                unbounded += usize::from(want.is_some_and(|r| r.upper.is_none()));
            }
        }
    }
    println!("worst relative deviation {worst:.1e}, {unbounded} unbounded above");
}

#[test]
fn iv_risk_ratio_is_that_of_the_fractional_programme() {
    let mut tables: Vec<[Counts2x2; 2]> = crate::r_bounds_iv::cases()
        .iter()
        .map(crate::r_bounds_iv::Case::tables)
        .collect();
    tables.extend(iv_tables(300));
    let mut worst = 0.0_f64;
    let mut compared = 0;
    for t in &tables {
        for no_defiers in [false, true] {
            let options = if no_defiers {
                Defiers::Excluded
            } else {
                Defiers::Allowed
            };
            let Some(got) = iv_bounds(t, options).unwrap().sharp().copied() else {
                continue;
            };
            let want = fractional(&[(1.0, iv_types(t, no_defiers))]);
            let label = format!("{t:?} {no_defiers}");
            worst = worst.max(close(&label, got.risk_ratio().copied(), want));
            compared += 1;
        }
    }
    println!("worst relative deviation {worst:.1e} over {compared} sharp bounds");
}
