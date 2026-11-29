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
//! `1e-13` is the tightest tolerance the coefficient rule reaches with some
//! margin: the step stops falling at the rounding of the normal equations,
//! near `1e-14` here, and the compact fit, whose centred information is formed
//! by subtraction, does not reach `1e-15`.

use epistat_core::CaseWeights;
use epistat_glm::fit::coefficient_change;
use epistat_linalg::Mat;
use epistat_rng::{dirichlet_weights, replicate_seed};
use epistat_semicontinuous::prepared::{
    PreparedGammaDesign, PreparedScratch, PreparedTwoPartDesign,
};
use epistat_semicontinuous::tweedie::TweedieOptions;
use epistat_semicontinuous::two_part::{TwoPartOptions, TwoPartWarmStart};
use epistat_semicontinuous::{CostData, Variance, tweedie, two_part};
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
            let noise = -(1.0 - stream.unit()).ln() - (1.0 - stream.unit()).ln();
            y.push(if zero {
                if floor { 1.0 } else { 0.0 }
            } else {
                (8.0 + eta).exp() / 2.0 * noise + 1.0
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
                    .map(|&i| weights[i] * (x[(i, j)] - means[j]).powi(2))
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
            let options = TweedieOptions {
                tolerance,
                variance: Variance::None,
                ..TweedieOptions::default()
            };
            tweedie::fit(&input, power, &options, None).expect("fit")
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
        let options = TwoPartOptions {
            tolerance,
            variance: Variance::None,
            ..TwoPartOptions::stable_defaults()
        };
        two_part::fit(&input, &options, None).expect("fit")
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
    let point_options = TwoPartOptions {
        variance: Variance::None,
        ..TwoPartOptions::stable_defaults()
    };
    let point = two_part::fit(
        &CostData::builder(data.x.as_ref(), &data.y)
            .build()
            .expect("data"),
        &point_options,
        None,
    )
    .expect("two-part");
    let warm = TwoPartWarmStart::from(&point);
    let gamma_options = |tolerance: f64| TweedieOptions {
        tolerance,
        variance: Variance::None,
        ..TweedieOptions::default()
    };
    let gamma = tweedie::fit(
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
            replicate_seed(SEED, replicate),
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
            let options = TwoPartOptions {
                tolerance,
                ..point_options
            };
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
