//! The gamma and Tweedie fits stop near their maximum.
//!
//! Each case fits weighted cost data at the default tolerance and at `1e-13`,
//! and measures the distance between the two by the coefficient rule's own
//! measure (`tweedie` module, convergence): on the centred design,
//! `max_j s_j |b_j - b*_j| / (s_j |b*_j| + 1)`, with `s_j` the weighted
//! standard deviation of column `j` and 1 for the intercept.
//!
//! The bound is the default tolerance, `1e-8`. A fit that stops after a step
//! below `tolerance` in this measure is about `ρ / (1 - ρ)` times that step
//! from the maximum, with `ρ` the contraction per step, so within `tolerance`
//! for any `ρ < 1/2`; these fits contract by less than 0.1 per step. The tight
//! fit adds its own `1e-13`. For a coefficient whose term `s_j b_j` of the
//! linear predictor is at least 0.07, as every slope here is, the bound is
//! `1.5e-7` relative or better.
//!
//! A small, dispersed slice contracts by about 0.8 per step instead
//! (`slow`). Its fits reach the iteration limit before the coefficient rule
//! holds and are converged there, since the deviance rule holds.
//!
//! `1e-13` is the tightest tolerance the coefficient rule reaches with some
//! margin: the step stops falling at the rounding of the normal equations,
//! near `1e-14` here, and the compact fit, whose centred information is formed
//! by subtraction, does not reach `1e-15`.

use crate::fits;
use epistat_core::{CaseWeights, Concern, FitError};
use epistat_glm::fit::coefficient_change;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::{dirichlet_weights, replicate_seed};
use epistat_semicontinuous::CostVariance;
use epistat_semicontinuous::Tweedie;
use epistat_semicontinuous::TwoPart;
use epistat_semicontinuous::engine::CostData;
use epistat_semicontinuous::engine::{
    BATCH, PreparedGammaDesign, PreparedScratch, PreparedTwoPartDesign,
};
use epistat_semicontinuous::two_part::TwoPartWarmStart;
use epistat_testkit::SplitMix64;

const N_ROWS: usize = 3_000;
const SEED: u64 = 20_261_129;
const TIGHT: f64 = 1e-13;
const BOUND: f64 = 1e-8 + TIGHT;

/// Costs of families of one to four rows with a family weight: an intercept,
/// an exposure, sex, two age groups and a calendar year from -6 to 5, a third
/// of the costs zero; with `floor` the zeros are 1.
struct Costs {
    x: Mat<f64>,
    y: Vec<f64>,
    weights: Vec<f64>,
    family_of_row: Vec<usize>,
    families: usize,
}

fn costs(floor: bool) -> Costs {
    let mut stream = SplitMix64::new(SEED);
    let mut x = Mat::<f64>::zeros(N_ROWS, 6);
    let (mut y, mut weights, mut family_of_row) = (Vec::new(), Vec::new(), Vec::new());
    let mut families = 0;
    while y.len() < N_ROWS {
        let size = 1 + usize::try_from(stream.below(4)).expect("small");
        let exposed = f64::from(stream.unit() < 0.2);
        let weight = 0.25 * (1 + stream.below(4)) as f64;
        for _ in 0..size.min(N_ROWS - y.len()) {
            let i = y.len();
            let age = stream.below(3);
            let row = [
                1.0,
                exposed,
                f64::from(stream.unit() < 0.5),
                f64::from(age == 1),
                f64::from(age == 2),
                stream.below(12) as f64 - 6.0,
            ];
            for (j, value) in row.into_iter().enumerate() {
                x[(i, j)] = value;
            }
            let eta = 0.45 * row[1] + 0.1 * row[2] - 0.2 * row[3] + 0.15 * row[4] + 0.02 * row[5];
            let zero = stream.unit() < 0.35 - 0.1 * row[1];
            let noise = -math::ln(1.0 - stream.unit()) - math::ln(1.0 - stream.unit());
            y.push(if zero {
                if floor { 1.0 } else { 0.0 }
            } else {
                math::exp(8.0 + eta) / 2.0 * noise + 1.0
            });
            weights.push(weight);
            family_of_row.push(families);
        }
        families += 1;
    }
    Costs {
        x,
        y,
        weights,
        family_of_row,
        families,
    }
}

/// The distance of `beta` from `tight` in the coefficient rule's measure, on
/// the rows of `x` with a positive `y` when `positive` and on all otherwise.
fn distance(
    x: &Mat<f64>,
    y: &[f64],
    weights: &[f64],
    positive: bool,
    beta: &[f64],
    tight: &[f64],
) -> f64 {
    let rows: Vec<usize> = (0..x.nrows())
        .filter(|&i| !positive || y[i] > 0.0)
        .collect();
    let total: f64 = rows.iter().map(|&i| weights[i]).sum();
    let p = x.ncols();
    let mean = |j: usize| rows.iter().map(|&i| weights[i] * x[(i, j)]).sum::<f64>() / total;
    let means: Vec<f64> = (0..p).map(|j| if j == 0 { 0.0 } else { mean(j) }).collect();
    let scales: Vec<f64> = (0..p)
        .map(|j| {
            if j == 0 {
                1.0
            } else {
                let squares: f64 = rows
                    .iter()
                    .map(|&i| weights[i] * math::powi(x[(i, j)] - means[j], 2))
                    .sum();
                (squares / total).sqrt()
            }
        })
        .collect();
    let centred = |b: &[f64]| {
        let mut b = b.to_vec();
        b[0] += (1..p).map(|j| means[j] * b[j]).sum::<f64>();
        b
    };
    coefficient_change(&centred(beta), &centred(tight), &scales)
}

fn within(label: &str, distance: f64) {
    eprintln!("{label}: {distance:.2e}");
    assert!(
        distance <= BOUND,
        "{label}: {distance:e} from the tight fit"
    );
}

#[test]
fn weighted_gamma_and_tweedie_fits_end_near_the_maximum() {
    for (label, floor, power) in [("gamma", true, 2.0), ("tweedie 1.5", false, 1.5)] {
        let data = costs(floor);
        let input = CostData::builder(data.x.as_ref(), &data.y)
            .weights(CaseWeights::new(&data.weights).expect("weights"))
            .build()
            .expect("data");
        let fit = |tolerance: f64| {
            let options = Tweedie::new(1.5)
                .tolerance(tolerance)
                .variance(CostVariance::None);
            fits::tweedie(&input, power, &options, None).expect("fit")
        };
        let (default, tight) = (fit(1e-8), fit(TIGHT));
        within(
            label,
            distance(
                &data.x,
                &data.y,
                &data.weights,
                false,
                &default.coefficients,
                &tight.coefficients,
            ),
        );
    }
}

#[test]
fn weighted_two_part_fits_end_near_the_maximum() {
    let data = costs(false);
    let input = CostData::builder(data.x.as_ref(), &data.y)
        .weights(CaseWeights::new(&data.weights).expect("weights"))
        .build()
        .expect("data");
    let fit = |tolerance: f64| {
        let options = TwoPart::stable()
            .tolerance(tolerance)
            .variance(CostVariance::None);
        fits::two_part(&input, &options, None).expect("fit")
    };
    let (default, tight) = (fit(1e-8), fit(TIGHT));
    let (x, y, w) = (&data.x, &data.y, &data.weights);
    // The logit stops by the deviance rule alone; Newton's method lands it far
    // nearer than the bound.
    within(
        "two-part logit",
        distance(
            x,
            y,
            w,
            false,
            &default.logit.coefficients,
            &tight.logit.coefficients,
        ),
    );
    within(
        "two-part gamma",
        distance(
            x,
            y,
            w,
            true,
            &default.gamma.coefficients,
            &tight.gamma.coefficients,
        ),
    );
}

#[test]
fn compact_replicates_end_near_the_maximum() {
    let data = costs(false);
    let positive: Vec<f64> = data.y.iter().map(|&y| y.max(1.0)).collect();
    let point_options = TwoPart::stable().variance(CostVariance::None);
    let point = fits::two_part(
        &CostData::builder(data.x.as_ref(), &data.y)
            .build()
            .expect("data"),
        &point_options,
        None,
    )
    .expect("two-part");
    let warm = TwoPartWarmStart::from(&point);
    let gamma_options = |tolerance: f64| {
        Tweedie::new(1.5)
            .tolerance(tolerance)
            .variance(CostVariance::None)
    };
    let gamma = fits::tweedie(
        &CostData::builder(data.x.as_ref(), &positive)
            .build()
            .expect("data"),
        2.0,
        &gamma_options(1e-8),
        None,
    )
    .expect("gamma");
    let gamma_design = PreparedGammaDesign::new(data.x.as_ref(), &positive).expect("gamma design");
    let two_part_design = PreparedTwoPartDesign::new(data.x.as_ref(), &data.y).expect("design");
    let mut scratch = PreparedScratch::default();
    for replicate in 0..4 {
        let mut family_weights = Vec::new();
        dirichlet_weights(
            data.families,
            replicate_seed(epistat_core::Seed(SEED), replicate),
            &mut family_weights,
        );
        let weights: Vec<f64> = (0..N_ROWS)
            .map(|i| data.weights[i] * family_weights[data.family_of_row[i]])
            .collect();
        let case_weights = CaseWeights::new(&weights).expect("weights");
        let mut gamma_fit = |tolerance: f64| {
            gamma_design
                .fit(
                    case_weights,
                    &gamma.coefficients,
                    &gamma_options(tolerance),
                    &mut scratch,
                )
                .expect("compact gamma")
                .coefficients
        };
        let (default, tight) = (gamma_fit(1e-8), gamma_fit(TIGHT));
        within(
            &format!("compact gamma {replicate}"),
            distance(&data.x, &positive, &weights, false, &default, &tight),
        );
        let mut two_part_fit = |tolerance: f64| {
            let options = point_options.clone().tolerance(tolerance);
            two_part_design
                .fit(case_weights, &warm, &options, &mut scratch)
                .expect("compact two-part")
                .gamma
        };
        let (default, tight) = (two_part_fit(1e-8), two_part_fit(TIGHT));
        within(
            &format!("compact two-part gamma {replicate}"),
            distance(&data.x, &data.y, &weights, true, &default, &tight),
        );
    }
}

/// Seventeen weighted positive costs from 0.01 to 844 on two columns, where
/// Fisher scoring contracts the error by about -0.8 per step, and a start a
/// few tenths from the maximum: the deviance rule holds after 22 iterations,
/// the coefficient rule not within 50.
struct Slow {
    x: Mat<f64>,
    y: Vec<f64>,
    weights: Vec<f64>,
    warm: Vec<f64>,
}

const SLOW_X: [[f64; 2]; 17] = [
    [-0.57, 1.37],
    [-0.41, -0.11],
    [1.46, 0.31],
    [-0.83, -0.22],
    [-1.66, 0.21],
    [-0.24, -0.42],
    [-0.84, 0.79],
    [-0.05, -0.82],
    [-0.8, 1.1],
    [0.13, 1.19],
    [-1.39, -0.09],
    [1.22, -0.27],
    [0.76, -1.78],
    [-0.42, 0.5],
    [0.9, 1.24],
    [1.02, -2.15],
    [-1.0, -0.72],
];
const SLOW_Y: [f64; 17] = [
    47.73, 17.05, 44.15, 7.01, 0.01, 0.03, 28.34, 67.95, 54.46, 79.57, 0.02, 11.96, 0.2, 37.06,
    4.83, 843.52, 16.36,
];
const SLOW_W: [f64; 17] = [
    1.2, 2.12, 0.58, 2.44, 1.43, 0.21, 0.91, 1.2, 1.92, 2.83, 1.51, 2.01, 1.85, 1.48, 1.81, 0.31,
    2.79,
];

fn slow() -> Slow {
    let x = Mat::from_fn(17, 3, |i, j| if j == 0 { 1.0 } else { SLOW_X[i][j - 1] });
    Slow {
        x,
        y: SLOW_Y.to_vec(),
        weights: SLOW_W.to_vec(),
        warm: vec![3.85, 0.97, 0.12],
    }
}

/// The gamma fit of `slow` by glm's deviance rule alone.
fn deviance_rule_only(slow: &Slow, max_iterations: usize) -> epistat_glm::GlmFit {
    let data = epistat_glm::engine::GlmData::builder(slow.x.as_ref(), &slow.y)
        .weights(CaseWeights::new(&slow.weights).expect("weights"))
        .start(&slow.warm)
        .build()
        .expect("data");
    epistat_glm::Glm::new(epistat_glm::Family::Gamma, epistat_glm::Link::Log)
        .max_iterations(max_iterations)
        .policy(epistat_core::FitPolicy::strict().accept_non_convergence())
        .fit_data(&data)
        .expect("deviance-rule fit")
}

/// Five zero costs added to `slow` for the two-part fits, whose gamma part is
/// then the fit of `slow`.
fn with_zeros(slow: &Slow) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
    const ZERO_X: [[f64; 2]; 5] = [
        [0.3, -0.5],
        [-1.2, 0.8],
        [0.7, 0.4],
        [-0.2, -1.1],
        [1.1, 0.9],
    ];
    const ZERO_W: [f64; 5] = [1.0, 1.5, 0.7, 2.2, 1.3];
    let x = Mat::from_fn(22, 3, |i, j| {
        if i < 17 {
            slow.x[(i, j)]
        } else if j == 0 {
            1.0
        } else {
            ZERO_X[i - 17][j - 1]
        }
    });
    let mut y = slow.y.clone();
    y.extend([0.0; 5]);
    let mut weights = slow.weights.clone();
    weights.extend(ZERO_W);
    (x, y, weights)
}

/// The error of a specification's fit as the prepared designs return it: a
/// fit refused for not converging, with its `iterations`, reads as
/// `NotConverged`.
fn refused_as_error(error: FitError<usize, epistat_semicontinuous::Error>) -> String {
    match error {
        FitError::Refused(refused) if refused.refusal().concern() == Concern::NonConvergence => {
            assert_eq!(refused.diagnostics().converged(), Some(false));
            format!("NotConverged {{ iterations: {} }}", refused.fit())
        }
        other => format!("{:?}", epistat_semicontinuous::Error::from(other)),
    }
}

/// The coefficients and the iterations of the gamma part, or the error.
type SlowFit = Result<(Vec<f64>, usize), String>;

/// The gamma fit of `slow` by each fitter with the coefficient rule, at the
/// default tolerance with at most `max_iterations` iterations or at `TIGHT`
/// with 400: the coefficients and the iterations of the gamma part.
fn slow_fits(slow: &Slow, max_iterations: usize, tight: bool) -> Vec<(&'static str, SlowFit)> {
    let (tolerance, max_iterations) = if tight {
        (TIGHT, 400)
    } else {
        (1e-8, max_iterations)
    };
    let weights = CaseWeights::new(&slow.weights).expect("weights");
    let input = CostData::builder(slow.x.as_ref(), &slow.y)
        .weights(weights)
        .build()
        .expect("data");
    let options = Tweedie::new(1.5)
        .max_iterations(max_iterations)
        .tolerance(tolerance)
        .variance(CostVariance::None);
    let (zx, zy, zw) = with_zeros(slow);
    let zero_weights = CaseWeights::new(&zw).expect("weights");
    let two_part_input = CostData::builder(zx.as_ref(), &zy)
        .weights(zero_weights)
        .build()
        .expect("data");
    let two_part_options = TwoPart::new()
        .max_iterations(max_iterations)
        .tolerance(tolerance)
        .variance(CostVariance::None);
    let warm = TwoPartWarmStart {
        logit: vec![0.0; 3],
        gamma: slow.warm.clone(),
    };
    let mut scratch = PreparedScratch::default();
    let shown = |e: epistat_semicontinuous::Error| format!("{e:?}");
    vec![
        (
            "tweedie 2",
            options
                .clone()
                .power(2.0)
                .start(slow.warm.clone())
                .fit_data(&input)
                .map(|m| (m.coefficients, m.report.meta.iterations))
                .map_err(|e| refused_as_error(e.map_fit(|m| m.report.meta.iterations))),
        ),
        (
            "two-part gamma",
            two_part_options
                .clone()
                .start(warm.clone())
                .fit_data(&two_part_input)
                .map(|m| (m.gamma.coefficients, m.gamma.meta.iterations))
                .map_err(|e| refused_as_error(e.map_fit(|m| m.gamma.meta.iterations))),
        ),
        (
            "compact gamma",
            PreparedGammaDesign::new(slow.x.as_ref(), &slow.y)
                .expect("design")
                .fit(weights, &slow.warm, &options, &mut scratch)
                .map(|f| (f.coefficients, f.iterations))
                .map_err(shown),
        ),
        (
            "compact two-part gamma",
            PreparedTwoPartDesign::new(zx.as_ref(), &zy)
                .expect("design")
                .fit(zero_weights, &warm, &two_part_options, &mut scratch)
                .map(|f| (f.gamma, f.iterations_gamma))
                .map_err(shown),
        ),
    ]
}

/// The dense and the compact fits go on with Newton's method.
#[test]
fn a_slowly_contracting_fit_is_finished_by_newton_steps() {
    let slow = slow();
    let tight = slow_fits(&slow, 400, true);
    for max_iterations in [10, 50] {
        // The deviance rule first holds after 22 iterations.
        assert_eq!(
            deviance_rule_only(&slow, max_iterations).converged(),
            max_iterations == 50
        );
        let fits = slow_fits(&slow, max_iterations, false);
        for ((label, fit), (_, tight)) in fits.into_iter().zip(&tight) {
            let (beta, iterations) = fit.unwrap_or_else(|e| panic!("{label}: {e}"));
            let (tight, _) = tight.as_ref().unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(
                (max_iterations + 1..max_iterations + 10).contains(&iterations),
                "{label}: {iterations}"
            );
            let reached = distance(&slow.x, &slow.y, &slow.weights, false, &beta, tight);
            assert!(reached < 1e-7, "{label}: {reached:e} standard errors");
        }
    }
}

/// A batch makes the compact fits one by one when they go on with Newton's method.
#[test]
fn a_batch_of_slowly_contracting_fits_has_the_bits_of_each() {
    let slow = slow();
    let design = PreparedGammaDesign::new(slow.x.as_ref(), &slow.y).expect("design");
    let options = Tweedie::new(1.5).variance(CostVariance::None);
    let columns: [Vec<f64>; BATCH] = std::array::from_fn(|k| {
        let scale = |i: usize| 1.0 + 0.01 * f64::from(u8::try_from((i * (k + 1)) % 7).unwrap());
        let weights = slow.weights.iter().enumerate();
        weights.map(|(i, w)| w * scale(i)).collect()
    });
    let weights = columns
        .each_ref()
        .map(|w| CaseWeights::new(w).expect("weights"));
    let mut scratch = PreparedScratch::default();
    let batch = design.fit_batch(weights, &slow.warm, &options, &mut scratch);
    for (together, w) in batch.into_iter().zip(weights) {
        let together = together.expect("settles");
        let alone = design
            .fit(w, &slow.warm, &options, &mut scratch)
            .expect("settles");
        assert!(alone.iterations > *options.get_max_iterations());
        assert_eq!(together.coefficients, alone.coefficients);
        assert_eq!(together.iterations, alone.iterations);
    }
}

/// One step of either method does not reach the maximum.
#[test]
fn a_fit_that_neither_method_settles_fails() {
    for (label, fit) in slow_fits(&slow(), 1, false) {
        assert_eq!(
            fit.map(|(_, iterations)| iterations),
            Err("NotConverged { iterations: 1 }".to_owned()),
            "{label}"
        );
    }
}
