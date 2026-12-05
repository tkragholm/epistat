//! Wall time of the bounds on a treatment effect over many strata. The
//! program makes its tables in memory. The driver and the environment are
//! described in `bench/tier1/common.rs`; there is no R counterpart.
//!
//! `N` is the number of strata, each a table of 20 to 219 persons with a
//! treated share and risks that vary between strata. Methods:
//! `bounds_strata`, the bounds under an increasing selection with their
//! standard errors and the Imbens-Manski interval of the effect;
//! `bounds_tipping`, the tipping point of the sensitivity bounds and the
//! bounds at it; and `bounds_clr`, the intersection bounds of Chernozhukov,
//! Lee and Rosen under an increasing selection, with 2000 normal draws, over
//! the first `min(N, 4)` strata, whose ends of the effect have up to 256
//! functions each, the most the method takes.

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng};
use epistat_core::{Level, Seed};
use epistat_epi::Counts2x2;
use epistat_epi::bounds::intersection::{ClrOptions, Normals, ate_intersection};
use epistat_epi::bounds::sensitivity::{sensitivity_bounds, tipping_point};
use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone, StratumWeights, ate_bounds};

const SEED: u64 = 20_261_205;

fn tables(n: usize) -> Vec<Counts2x2> {
    let mut rng = Rng(SEED);
    (0..n)
        .map(|_| {
            let persons = 20 + rng.below(200);
            let treated_share = 0.1 + 0.8 * rng.uniform();
            let risk0 = 0.05 + 0.4 * rng.uniform();
            let risk1 = risk0 * (0.5 + rng.uniform());
            let mut t = Counts2x2 {
                exposed_cases: 0.0,
                exposed_noncases: 0.0,
                unexposed_cases: 0.0,
                unexposed_noncases: 0.0,
            };
            for _ in 0..persons {
                if rng.bernoulli(treated_share) {
                    if rng.bernoulli(risk1) {
                        t.exposed_cases += 1.0;
                    } else {
                        t.exposed_noncases += 1.0;
                    }
                } else if rng.bernoulli(risk0) {
                    t.unexposed_cases += 1.0;
                } else {
                    t.unexposed_noncases += 1.0;
                }
            }
            t
        })
        .collect()
}

fn main() {
    let (method, n) = (common::method(), common::size());
    let strata = tables(n);
    let mut lines = Lines::default();
    match method.as_str() {
        "bounds_strata" => {
            let options = BoundsOptions {
                assumptions: Assumptions {
                    response: None,
                    selection: Some(Monotone::Increasing),
                },
                ..BoundsOptions::default()
            };
            let (times, got) = common::timed(common::reps(), || {
                let got = ate_bounds(&strata, &options)
                    .expect("bounds")
                    .expect("consistent");
                let interval = got
                    .bounds
                    .effect
                    .imbens_manski(Level::P95)
                    .expect("a level");
                (got, interval)
            });
            let effect = got.0.bounds.effect;
            lines.push("lower", effect.lower.value);
            lines.push("upper", effect.upper.value);
            lines.push_opt("se_lower", effect.lower.se);
            lines.push_opt("se_upper", effect.upper.se);
            lines.push_opt("interval_lower", got.1.and_then(|i| i.lower));
            lines.push_opt("interval_upper", got.1.and_then(|i| i.upper));
            common::finish(&method, n, &times, &lines);
        }
        "bounds_tipping" => {
            let (times, got) = common::timed(common::reps(), || {
                let delta = tipping_point(&strata, StratumWeights::Shares).expect("tipping point");
                let at =
                    sensitivity_bounds(&strata, delta, StratumWeights::Shares).expect("bounds");
                (delta, at)
            });
            lines.push("tipping_point", got.0);
            lines.push("lower", got.1.effect.lower.value);
            lines.push("upper", got.1.effect.upper.value);
            common::finish(&method, n, &times, &lines);
        }
        "bounds_clr" => {
            let strata = &strata[..n.min(4)];
            let bounds = BoundsOptions {
                assumptions: Assumptions {
                    response: None,
                    selection: Some(Monotone::Increasing),
                },
                ..BoundsOptions::default()
            };
            let options = ClrOptions {
                normals: Normals::Seeded {
                    draws: 2_000,
                    seed: Seed(SEED),
                },
                ..ClrOptions::new(Seed(SEED))
            };
            let (times, got) = common::timed(common::reps(), || {
                ate_intersection(strata, &bounds, &options).expect("intersection bounds")
            });
            let effect = got.effect;
            lines.push_opt("estimate_lower", effect.lower.as_ref().map(|e| e.estimate));
            lines.push_opt("estimate_upper", effect.upper.as_ref().map(|e| e.estimate));
            lines.push_opt("interval_lower", effect.interval.and_then(|i| i.lower));
            lines.push_opt("interval_upper", effect.interval.and_then(|i| i.upper));
            common::finish(&method, n, &times, &lines);
        }
        other => panic!("unknown method {other}"),
    }
}
