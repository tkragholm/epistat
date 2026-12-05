//! Properties of the targeted estimators on simulated data: the score equations
//! they solve, the range of their estimates, their approach to the augmented
//! estimator as the sample grows, and their refusals.

#![expect(
    deprecated,
    reason = "the fits take their data as separate arguments, the epistat-glm 0.2 form"
)]

use epistat_causal::Estimand;
use epistat_causal::ProbabilityBounds;
use epistat_causal::aipw::{AipwInput, AipwOptions, GlmInput, aipw, aipw_glm};
use epistat_causal::tmle::{
    OutcomeModel, OutcomeRange, PropensityBound, Targeting, TmleGlmOptions, TmleOptions, tmle,
    tmle_glm,
};
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_rng::Stream;

struct Data {
    y: Vec<f64>,
    a: Vec<bool>,
    x: Mat<f64>,
}

fn expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

fn simulate(seed: u64, n: usize) -> Data {
    simulate_with(seed, n, 1.0, [-0.5, 0.8])
}

/// The data of [`simulate`] with the confounding of the treatment multiplied
/// by `strength` and the intercept and coefficient of `x1` in the outcome
/// model given.
fn simulate_with(seed: u64, n: usize, strength: f64, outcome: [f64; 2]) -> Data {
    let mut rng = Stream::seeded(seed);
    let (mut y, mut a, mut u, mut v) = (vec![], vec![], vec![], vec![]);
    for _ in 0..n {
        let (x1, x2) = (rng.normal(), f64::from(u8::from(rng.uniform() < 0.4)));
        let t = rng.uniform() < expit(strength * (0.6 * x1 - 0.5 * x2) - 0.1);
        let p = expit(outcome[0] + outcome[1] * x1 + 0.6 * x2 + 0.7 * f64::from(u8::from(t)));
        y.push(f64::from(u8::from(rng.uniform() < p)));
        a.push(t);
        u.push(x1);
        v.push(x2);
    }
    let x = Mat::from_fn(n, 3, |i, j| [1.0, u[i], v[i]][j]);
    Data { y, a, x }
}

impl Data {
    fn input(&self) -> GlmInput<'_> {
        GlmInput {
            outcome: &self.y,
            treatment: &self.a,
            outcome_design: self.x.as_ref(),
            propensity_design: self.x.as_ref(),
            weight: None,
            cluster: None,
        }
    }
}

fn binomial_deviance(y: f64, q: f64) -> f64 {
    let term = |a: f64, b: f64| if a > 0.0 { a * (a / b).ln() } else { 0.0 };
    2.0 * (term(y, q) + term(1.0 - y, 1.0 - q))
}

/// The fluctuation stops when the deviance changes by less than `1e-8 (D + 0.1)`.
/// A Newton step lowers the deviance by about `U' I^-1 U` for the score `U` and
/// information `I` at its start, so at the start of the last step `|U_a| <=
/// sqrt(1e-8 (D + 0.1) I_aa)` for each of the two clever covariates, whose
/// information matrix is diagonal since no person has both. The step only shrinks
/// the score. The score of the result is `(u - l) (U_1 - U_0) / n`.
#[test]
fn fluctuation_solves_its_score_equations() {
    let d = simulate(31, 2000);
    let n = d.y.len() as f64;
    let opts = TmleOptions {
        propensity_bound: PropensityBound::Tmle,
        ..TmleOptions::default()
    };
    let r = tmle_glm(
        &d.input(),
        Family::Binomial,
        &TmleGlmOptions {
            tmle: TmleOptions {
                estimand: Estimand::Ate,
                ..opts
            },
            outcome_model: OutcomeModel::Pooled,
            ..Default::default()
        },
    )
    .unwrap();
    let Targeting::Fluctuation { epsilon, .. } = r.targeting else {
        panic!("targeting");
    };
    let b = r.propensity_bound.map_or(0.0, ProbabilityBounds::lower);
    let g = propensity(&d);
    let (mut u, mut info, mut deviance) = ([0.0f64; 2], [0.0f64; 2], 0.0);
    for (i, &gi) in g.iter().enumerate() {
        let (q, cov) = if d.a[i] {
            (r.targeted1[i].unwrap(), 1.0 / gi.max(b))
        } else {
            (r.targeted0[i].unwrap(), 1.0 / (1.0 - gi).max(b))
        };
        let k = usize::from(d.a[i]);
        u[k] += cov * (d.y[i] - q);
        info[k] += cov * cov * q * (1.0 - q);
        deviance += binomial_deviance(d.y[i], q);
    }
    let limit = |k: usize| (1e-8 * (deviance + 0.1) * info[k]).sqrt();
    for (k, score) in u.iter().enumerate() {
        assert!(score.abs() <= limit(k), "score {k}: {score} > {}", limit(k));
    }
    assert!(r.score.abs() <= (limit(0) + limit(1)) / n);
    assert!(epsilon.iter().all(|e| e.is_finite()));
    println!(
        "scores {u:?}, limits {:?}, score {:e}",
        [limit(0), limit(1)],
        r.score
    );
}

/// Under poor overlap, with six times the confounding and an outcome model
/// with a stronger covariate, the clever covariates of the controls reach the
/// thousands, and the logistic fit of the fluctuation either does not converge
/// in 25 iterations (seed 19) or stops by its deviance rule at a coefficient
/// far out that sends the controls' targeted risk to 0 while their score is
/// far from 0 (seed 12). The estimator finds the root of each arm's score
/// equation instead, which the test locates on its own by bisection to
/// adjacent doubles. Both lie within a bracket of a sign change of the
/// computed score, ITP's of width `2 eps / max H`. The two compute the score
/// with different rounding, of at most `rho = n eps sum |H (Y - Q*)|` each,
/// and the computed sign is not fixed within `rho / U'` of the root, `U' = sum
/// H^2 Q* (1 - Q*)` the slope. So the two roots differ by at most `2 rho / U'`
/// plus ITP's width and the spacing of doubles at the root. At the root the
/// arm's score is at most `rho` plus the slope times ITP's width.
#[test]
fn poor_overlap_fluctuation_is_the_root_of_its_score() {
    use epistat_optim::root::{Bisection, bisect};
    let logistic = || epistat_glm::Glm::new(Family::Binomial, epistat_glm::Link::Logit);
    let delta = TmleOptions::default().outcome_bound;
    for (seed, converged) in [(12, true), (19, false)] {
        let d = simulate_with(seed, 2000, 6.0, [-2.0, 2.0]);
        let n = d.y.len();
        let g = propensity(&d);
        let pooled = Mat::from_fn(n, 4, |i, j| {
            if j < 3 {
                d.x[(i, j)]
            } else {
                f64::from(u8::from(d.a[i]))
            }
        });
        let beta = logistic()
            .fit_slices(pooled.as_ref(), &d.y, None, None, None)
            .unwrap()
            .full_rank()
            .unwrap();
        let predict = |arm: f64| -> Vec<f64> {
            (0..n)
                .map(|i| {
                    let eta = (0..3).map(|j| d.x[(i, j)] * beta[j]).sum::<f64>() + arm * beta[3];
                    expit(eta).clamp(delta, 1.0 - delta)
                })
                .collect()
        };
        let (q1, q0) = (predict(1.0), predict(0.0));
        let r = tmle(
            &AipwInput {
                outcome: &d.y,
                treatment: &d.a,
                mu1: &q1,
                mu0: &q0,
                propensity: &g,
                weight: None,
                cluster: None,
            },
            &TmleOptions::default(),
        )
        .unwrap();
        let Targeting::Fluctuation { epsilon, .. } = r.targeting else {
            panic!("targeting");
        };
        // The fluctuation as one logistic fit, which is what fails.
        let logit = |q: f64| (q / (1.0 - q)).ln();
        let clever = |i: usize| -> [f64; 2] {
            if d.a[i] {
                [0.0, 1.0 / g[i]]
            } else {
                [1.0 / (1.0 - g[i]), 0.0]
            }
        };
        let design = Mat::from_fn(n, 2, |i, j| clever(i)[j]);
        let offset: Vec<f64> = (0..n)
            .map(|i| logit(if d.a[i] { q1[i] } else { q0[i] }))
            .collect();
        let fit = logistic()
            .fit_slices(design.as_ref(), &d.y, None, Some(&offset), None)
            .unwrap();
        let controls: Vec<usize> = (0..n).filter(|&i| !d.a[i]).collect();
        let score = |e: f64| -> f64 {
            controls
                .iter()
                .map(|&i| {
                    let h = clever(i)[0];
                    h * (d.y[i] - expit(offset[i] + e * h))
                })
                .sum()
        };
        assert_eq!(fit.converged, converged, "seed {seed}");
        if converged {
            let fitted = fit.coefficients[0].unwrap();
            assert!(fitted < -1e10, "{fitted}");
            assert!(score(fitted).abs() > 100.0, "{}", score(fitted));
        }
        assert!(r.fluctuation_root[0], "seed {seed}");
        assert!(r.contrast.mean0.estimate > 0.05);
        // Bisection to adjacent doubles on a bracket wide enough for both.
        let bisected = bisect(score, -1.0, 1.0, &Bisection::default())
            .unwrap()
            .require_converged()
            .unwrap()
            .x;
        let max_h = controls.iter().map(|&i| clever(i)[0]).fold(0.0, f64::max);
        let width = 2.0 * f64::EPSILON / max_h;
        let spacing = 2.0 * f64::EPSILON * bisected.abs();
        let (mut value, mut magnitude, mut slope) = (0.0, 0.0, 0.0);
        for &i in &controls {
            let (h, q) = (clever(i)[0], r.targeted0[i].unwrap());
            value += h * (d.y[i] - q);
            magnitude += (h * (d.y[i] - q)).abs();
            slope += h * h * q * (1.0 - q);
        }
        let rounding = n as f64 * f64::EPSILON * magnitude;
        assert!(
            (epsilon[0] - bisected).abs() <= 2.0 * rounding / slope + width + spacing,
            "seed {seed}: {} against {bisected}",
            epsilon[0]
        );
        let limit = rounding + slope * width;
        assert!(value.abs() <= limit, "seed {seed}: {value} > {limit}");
    }
}

/// The propensities of the propensity model, bounded as the estimator bounds them.
fn propensity(d: &Data) -> Vec<f64> {
    let z: Vec<f64> = d.a.iter().map(|&t| f64::from(u8::from(t))).collect();
    let fit = epistat_glm::Glm::new(Family::Binomial, epistat_glm::Link::Logit)
        .fit_slices(d.x.as_ref(), &z, None, None, None)
        .unwrap();
    fit.fitted
}

/// The one-step path stops within one step `h` of the minimum of the loss along
/// it. Along the path the mean of the influence function changes by about `q
/// P_n IC^2 <= m se^2 / (u - l)` per unit of `epsilon`, so the score at step `h`
/// is within `m se^2 h / (u - l)` of its limit as `h` goes to 0, and the test
/// allows twice that, with the score at the smallest step standing in for the
/// limit. The limit is not 0: it is `psi (q - P_n g) / q` (see the module
/// documentation), which the test does not need.
#[test]
fn one_step_score_converges_with_the_step() {
    let d = simulate(32, 2000);
    let steps = [1e-3, 1e-4, 1e-5];
    for target in [Estimand::Att, Estimand::Atc] {
        let runs: Vec<_> = steps
            .iter()
            .map(|&step| {
                let opts = TmleOptions {
                    step,
                    ..TmleOptions::default()
                };
                tmle_glm(
                    &d.input(),
                    Family::Binomial,
                    &TmleGlmOptions {
                        tmle: TmleOptions {
                            estimand: target,
                            ..opts
                        },
                        outcome_model: OutcomeModel::Pooled,
                        ..Default::default()
                    },
                )
                .unwrap()
            })
            .collect();
        let last = runs.last().unwrap();
        let curvature = 2.0 * last.n_used as f64 * last.contrast.difference.se.unwrap().powi(2);
        for (r, &h) in runs.iter().zip(&steps) {
            let Targeting::OneStep { steps: k, .. } = r.targeting else {
                panic!("targeting");
            };
            println!("{target:?} step {h:e}: {k} steps, score {:e}", r.score);
            let bound = curvature * (h + steps[2]);
            assert!(
                (r.score - last.score).abs() <= bound,
                "{target:?} {h}: {} against {} (bound {bound:e})",
                r.score,
                last.score
            );
        }
    }
}

/// With a few treated persons of very small propensity whose outcome the outcome
/// model misses, the augmented mean of the treated leaves `[0, 1]`, and the
/// targeted mean, a mean of predictions in `(0, 1)`, does not.
#[test]
fn estimates_stay_in_the_range_of_the_outcome() {
    let n = 200;
    let a: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let y: Vec<f64> = (0..n).map(|i| f64::from(u8::from(i % 4 != 2))).collect();
    let e: Vec<f64> = (0..n)
        .map(|i| if i % 2 == 0 && i < 20 { 0.01 } else { 0.5 })
        .collect();
    let m1 = vec![0.9; n];
    let m0 = vec![0.5; n];
    let input = AipwInput {
        outcome: &y,
        treatment: &a,
        mu1: &m1,
        mu0: &m0,
        propensity: &e,
        weight: None,
        cluster: None,
    };
    let augmented = aipw(
        &input,
        &AipwOptions {
            estimand: Estimand::Ate,
            ..AipwOptions::default()
        },
    )
    .unwrap();
    assert!(
        !(0.0..=1.0).contains(&augmented.contrast.mean1.estimate),
        "{}",
        augmented.contrast.mean1.estimate
    );
    let targeted = tmle(
        &input,
        &TmleOptions {
            estimand: Estimand::Ate,
            ..TmleOptions::default()
        },
    )
    .unwrap();
    for m in [
        targeted.contrast.mean1.estimate,
        targeted.contrast.mean0.estimate,
    ] {
        assert!(m > 0.0 && m < 1.0, "{m}");
    }
}

/// The targeted and the augmented estimators differ by a term of order `1 / n`
/// on the same models, so their difference shrinks relative to the standard
/// error, by about `sqrt(8)` for each eightfold sample. The test asks for a
/// factor of 2 each time and a difference below a tenth of the standard error
/// at the largest size.
#[test]
fn targeted_estimate_approaches_the_augmented_one() {
    let mut ratios = Vec::new();
    for (seed, n) in [(41, 1000), (42, 8000), (43, 64000)] {
        let d = simulate(seed, n);
        let opts = TmleOptions::default();
        let t = tmle_glm(
            &d.input(),
            Family::Binomial,
            &TmleGlmOptions {
                tmle: TmleOptions {
                    estimand: Estimand::Ate,
                    ..opts
                },
                outcome_model: OutcomeModel::ByArm,
                ..Default::default()
            },
        )
        .unwrap();
        let s = aipw_glm(
            &d.input(),
            Family::Binomial,
            &AipwOptions {
                estimand: Estimand::Ate,
                ..AipwOptions::default()
            },
        )
        .unwrap();
        let ratio = (t.contrast.difference.estimate - s.contrast.difference.estimate).abs()
            / t.contrast.difference.se.unwrap();
        println!(
            "n {n}: tmle {} aipw {} se {} ratio {ratio:e}",
            t.contrast.difference.estimate,
            s.contrast.difference.estimate,
            t.contrast.difference.se.unwrap()
        );
        ratios.push(ratio);
    }
    assert!(
        ratios[1] < ratios[0] / 2.0 && ratios[2] < ratios[1] / 2.0,
        "{ratios:?}"
    );
    assert!(ratios[2] < 0.1, "{ratios:?}");
}

#[test]
fn options_that_change_nothing_change_no_bits() {
    let d = simulate(33, 500);
    let base = TmleOptions::default();
    let lo = d.y.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = d.y.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let known = TmleOptions {
        range: OutcomeRange::Known {
            lower: lo,
            upper: hi,
        },
        ..base
    };
    for target in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
        let r1 = tmle_glm(
            &d.input(),
            Family::Binomial,
            &TmleGlmOptions {
                tmle: TmleOptions {
                    estimand: target,
                    ..base
                },
                outcome_model: OutcomeModel::Pooled,
                ..Default::default()
            },
        )
        .unwrap();
        let r2 = tmle_glm(
            &d.input(),
            Family::Binomial,
            &TmleGlmOptions {
                tmle: TmleOptions {
                    estimand: target,
                    ..known
                },
                outcome_model: OutcomeModel::Pooled,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(r1.influence, r2.influence);
        assert_eq!(
            r1.contrast.difference.estimate.to_bits(),
            r2.contrast.difference.estimate.to_bits()
        );
    }
    let open = TmleOptions {
        restrict_support: false,
        ..base
    };
    let r = tmle_glm(
        &d.input(),
        Family::Binomial,
        &TmleGlmOptions {
            tmle: TmleOptions {
                estimand: Estimand::Att,
                ..open
            },
            outcome_model: OutcomeModel::Pooled,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(r.n_used, d.y.len());
    assert!(r.targeted1.iter().all(Option::is_some));
}

#[test]
fn refusals() {
    let d = simulate(34, 300);
    let m = vec![0.5; 300];
    let e = vec![0.5; 300];
    let input = |e: &[f64]| -> Result<(), String> {
        let input = AipwInput {
            outcome: &d.y,
            treatment: &d.a,
            mu1: &m,
            mu0: &m,
            propensity: e,
            weight: None,
            cluster: None,
        };
        tmle(
            &input,
            &TmleOptions {
                estimand: Estimand::Ate,
                ..TmleOptions::default()
            },
        )
        .map(|_| ())
        .map_err(|e| e.to_string())
    };
    assert!(input(&e).is_ok());
    let mut bad = e.clone();
    bad[3] = 0.0;
    assert!(input(&bad).is_err());
    bad[3] = 1.0;
    assert!(input(&bad).is_err());
    assert!(input(&e[1..]).is_err());
    let run = |opts: TmleOptions| {
        tmle_glm(
            &d.input(),
            Family::Binomial,
            &TmleGlmOptions {
                tmle: TmleOptions { ..opts },
                outcome_model: OutcomeModel::Pooled,
                ..Default::default()
            },
        )
    };
    let base = TmleOptions::default();
    for opts in [
        TmleOptions {
            range: OutcomeRange::Known {
                lower: 0.0,
                upper: 0.5,
            },
            ..base
        },
        TmleOptions {
            range: OutcomeRange::Known {
                lower: 1.0,
                upper: 0.0,
            },
            ..base
        },
        TmleOptions {
            propensity_bound: PropensityBound::At(ProbabilityBounds::new(0.5, 0.5).unwrap()),
            ..base
        },
        TmleOptions {
            outcome_bound: 0.0,
            ..base
        },
        TmleOptions { step: 0.0, ..base },
        TmleOptions {
            estimand: Estimand::Atm,
            ..base
        },
    ] {
        assert!(run(opts).is_err(), "{opts:?}");
    }
    assert!(
        tmle_glm(
            &d.input(),
            Family::Poisson,
            &TmleGlmOptions {
                tmle: TmleOptions {
                    estimand: Estimand::Ate,
                    ..base
                },
                outcome_model: OutcomeModel::Pooled,
                ..Default::default()
            }
        )
        .is_err()
    );
    let constant = vec![1.0; 300];
    let flat = GlmInput {
        outcome: &constant,
        ..d.input()
    };
    assert!(
        tmle_glm(
            &flat,
            Family::Binomial,
            &TmleGlmOptions {
                tmle: TmleOptions {
                    estimand: Estimand::Ate,
                    ..base
                },
                outcome_model: OutcomeModel::Pooled,
                ..Default::default()
            }
        )
        .is_err()
    );
}

/// With one interval and no censoring the risk is a binary outcome, and the
/// survival estimator targets each arm with the clever covariate `-1 / g_a` of
/// the binary estimator of the effect in the population, whose two clever
/// covariates have disjoint support and so are fitted as two separate
/// regressions. The two solve the same score equations, each to the stopping
/// rule of the logistic fit: at the start of the last step `|U_a| <= sqrt(1e-8
/// (D + 0.1) I_aa)` (see `fluctuation_solves_its_score_equations`), so each
/// coefficient is within `sqrt(1e-8 (D + 0.1) / I_aa)` of the root, and a mean
/// moves by at most `max(1 / g_a) / 4` times that, the derivative of a mean of
/// `expit(logit q + e / g_a)` in `e`.
#[test]
fn survival_with_one_interval_is_the_binary_estimator() {
    use epistat_causal::tmle::survival::{SurvivalInput, SurvivalOptions, tmle_survival};
    let d = simulate(35, 2000);
    let n = d.y.len();
    let z: Vec<f64> = d.a.iter().map(|&t| f64::from(u8::from(t))).collect();
    let logistic = epistat_glm::Glm::new(Family::Binomial, epistat_glm::Link::Logit);
    let g = logistic
        .fit_slices(d.x.as_ref(), &z, None, None, None)
        .unwrap()
        .fitted;
    let q = Mat::from_fn(n, 4, |i, j| if j < 3 { d.x[(i, j)] } else { z[i] });
    let fit = logistic
        .fit_slices(q.as_ref(), &d.y, None, None, None)
        .unwrap();
    let beta: Vec<f64> = fit.coefficients.iter().map(|c| c.unwrap()).collect();
    let pred = |treated: f64| -> Vec<f64> {
        (0..n)
            .map(|i| expit((0..3).map(|j| d.x[(i, j)] * beta[j]).sum::<f64>() + treated * beta[3]))
            .collect()
    };
    let (m1, m0) = (pred(1.0), pred(0.0));
    let binary = tmle(
        &AipwInput {
            outcome: &d.y,
            treatment: &d.a,
            mu1: &m1,
            mu0: &m0,
            propensity: &g,
            weight: None,
            cluster: None,
        },
        &TmleOptions {
            estimand: Estimand::Ate,
            ..TmleOptions::default()
        },
    )
    .unwrap();
    let h1 = Mat::from_fn(n, 1, |i, _| m1[i]);
    let h0 = Mat::from_fn(n, 1, |i, _| m0[i]);
    let none = Mat::<f64>::zeros(n, 0);
    let time = vec![1usize; n];
    let event: Vec<bool> = d.y.iter().map(|&y| y > 0.5).collect();
    let survival = tmle_survival(
        &SurvivalInput {
            time: &time,
            event: &event,
            treatment: &d.a,
            hazard1: h1.as_ref(),
            hazard0: h0.as_ref(),
            censoring1: none.as_ref(),
            censoring0: none.as_ref(),
            propensity: &g,
            weight: None,
            cluster: None,
        },
        &SurvivalOptions::new(1),
    )
    .unwrap();
    assert_eq!(survival.iterations, [1, 1]);
    for (arm, (risk, mean)) in [
        (survival.contrast.mean1, binary.contrast.mean1),
        (survival.contrast.mean0, binary.contrast.mean0),
    ]
    .into_iter()
    .enumerate()
    {
        let treated = arm == 0;
        let (mut deviance, mut info, mut slope) = (0.0, 0.0, 0.0f64);
        for (i, &gi) in g.iter().enumerate() {
            let ga = if treated { gi } else { 1.0 - gi };
            slope = slope.max(1.0 / ga / 4.0);
            if d.a[i] == treated {
                let qs = if treated {
                    binary.targeted1[i].unwrap()
                } else {
                    binary.targeted0[i].unwrap()
                };
                deviance += binomial_deviance(d.y[i], qs);
                info += qs * (1.0 - qs) / (ga * ga);
            }
        }
        let tol = 2.0 * (1e-8 * (deviance + 0.1) / info).sqrt() * slope;
        assert!(
            (risk.estimate - mean.estimate).abs() <= tol,
            "arm {arm}: {} against {} (tolerance {tol:e})",
            risk.estimate,
            mean.estimate
        );
        assert!(
            (risk.se.unwrap() - mean.se.unwrap()).abs() <= tol,
            "arm {arm}: se"
        );
        println!(
            "arm {arm}: {:e} apart, tolerance {tol:e}",
            (risk.estimate - mean.estimate).abs()
        );
    }
}

#[test]
fn survival_refusals() {
    use epistat_causal::tmle::survival::{SurvivalInput, SurvivalOptions, tmle_survival};
    let n = 40;
    let time: Vec<usize> = (0..n).map(|i| 1 + i % 3).collect();
    let event: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let a: Vec<bool> = (0..n).map(|i| i % 4 < 2).collect();
    let g = vec![0.5; n];
    let h = Mat::from_fn(n, 3, |_, _| 0.2);
    let c = Mat::from_fn(n, 2, |_, _| 0.1);
    let run = |time: &[usize], h: &Mat<f64>, c: &Mat<f64>, horizon: usize| {
        tmle_survival(
            &SurvivalInput {
                time,
                event: &event,
                treatment: &a,
                hazard1: h.as_ref(),
                hazard0: h.as_ref(),
                censoring1: c.as_ref(),
                censoring0: c.as_ref(),
                propensity: &g,
                weight: None,
                cluster: None,
            },
            &SurvivalOptions::new(horizon),
        )
    };
    let ok = run(&time, &h, &c, 3).unwrap();
    for r in [ok.contrast.mean1.estimate, ok.contrast.mean0.estimate] {
        assert!(r > 0.0 && r < 1.0);
    }
    assert!(run(&time, &h, &c, 0).is_err());
    assert!(run(&time, &h, &c, 4).is_err());
    let mut zero = time.clone();
    zero[0] = 0;
    assert!(run(&zero, &h, &c, 3).is_err());
    let mut bad = h.clone();
    bad[(1, 0)] = 0.0;
    assert!(run(&time, &bad, &c, 3).is_err());
    let mut full = c.clone();
    full[(1, 1)] = 1.0;
    assert!(run(&time, &h, &full, 3).is_err());
    // Censoring hazards of 0, no censoring, are allowed.
    let none = Mat::from_fn(n, 2, |_, _| 0.0);
    assert!(run(&time, &h, &none, 3).is_ok());
}

/// Under poor overlap without a propensity bound, a clever covariate in the
/// thousands sends a targeted hazard to 1 in floating point, after which the
/// survival is 0 and the clever covariate 0 / 0. That is refused by name, and
/// the same data with a bound are estimated.
#[test]
fn survival_hazard_of_one_is_refused() {
    use epistat_causal::Error;
    use epistat_causal::tmle::survival::{SurvivalInput, SurvivalOptions, tmle_survival};
    let d = simulate_with(1, 2000, 6.0, [-2.0, 1.0]);
    let n = d.y.len();
    let k = 5;
    let x1 = |i: usize| d.x[(i, 1)];
    let hazard = |arm: f64| {
        Mat::from_fn(n, k, |i, j| {
            expit(-2.0 + 0.1 * j as f64 + x1(i) - 0.5 * arm)
        })
    };
    let censoring = |arm: f64| Mat::from_fn(n, k, |i, _| expit(-2.5 + 0.3 * x1(i) + 0.3 * arm));
    let (h1, h0, c1, c0) = (hazard(1.0), hazard(0.0), censoring(1.0), censoring(0.0));
    let g: Vec<f64> = (0..n)
        .map(|i| expit(6.0 * (0.6 * x1(i) - 0.5 * d.x[(i, 2)]) - 0.1))
        .collect();
    let mut rng = Stream::seeded(5);
    let (mut time, mut event) = (vec![k; n], vec![false; n]);
    for i in 0..n {
        let (h, c) = if d.a[i] { (&h1, &c1) } else { (&h0, &c0) };
        for j in 0..k {
            if rng.uniform() < h[(i, j)] {
                (time[i], event[i]) = (j + 1, true);
                break;
            }
            if rng.uniform() < c[(i, j)] {
                time[i] = j + 1;
                break;
            }
        }
    }
    let run = |bound| {
        tmle_survival(
            &SurvivalInput {
                time: &time,
                event: &event,
                treatment: &d.a,
                hazard1: h1.as_ref(),
                hazard0: h0.as_ref(),
                censoring1: c1.as_ref(),
                censoring0: c0.as_ref(),
                propensity: &g,
                weight: None,
                cluster: None,
            },
            &SurvivalOptions {
                propensity_bound: bound,
                ..SurvivalOptions::new(k)
            },
        )
    };
    assert!(matches!(
        run(PropensityBound::None),
        Err(Error::Infeasible { .. })
    ));
    let bounded = run(PropensityBound::Tmle).unwrap();
    assert_eq!(bounded.fluctuation_roots, [0, 0]);
}

#[test]
fn survival_with_one_cluster_has_no_standard_errors() {
    use epistat_causal::tmle::survival::{SurvivalInput, SurvivalOptions, tmle_survival};
    let n = 40;
    let time: Vec<usize> = (0..n).map(|i| 1 + i % 3).collect();
    let event: Vec<bool> = (0..n).map(|i| i % 2 == 0).collect();
    let a: Vec<bool> = (0..n).map(|i| i % 4 < 2).collect();
    let g = vec![0.5; n];
    let h = Mat::from_fn(n, 3, |_, _| 0.2);
    let c = Mat::from_fn(n, 2, |_, _| 0.1);
    let one = vec![7_u32; n];
    let run = |cluster: Option<&[u32]>| {
        tmle_survival(
            &SurvivalInput {
                time: &time,
                event: &event,
                treatment: &a,
                hazard1: h.as_ref(),
                hazard0: h.as_ref(),
                censoring1: c.as_ref(),
                censoring0: c.as_ref(),
                propensity: &g,
                weight: None,
                cluster,
            },
            &SurvivalOptions::new(3),
        )
        .expect("fit")
    };
    let clustered = run(Some(&one));
    let plain = run(None);
    // The stopping rule takes each person as a cluster, so the estimates are
    // those without clusters, and only the standard errors are undefined.
    assert_eq!(
        clustered.contrast.mean1.estimate,
        plain.contrast.mean1.estimate
    );
    assert_eq!(
        clustered.contrast.mean0.estimate,
        plain.contrast.mean0.estimate
    );
    assert_eq!(clustered.contrast.mean1.se, None);
    assert_eq!(clustered.contrast.difference.se, None);
    assert!(plain.contrast.mean1.se.is_some());
}
