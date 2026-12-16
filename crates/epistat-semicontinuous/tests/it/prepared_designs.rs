//! The compact fits against the dense fits, and the cases where a compact fit refuses.
//!
//! Compact and dense fits take the same steps with the arithmetic in another order, so
//! they are compared within a tolerance: `AGREEMENT` for the gamma fits, absolute or
//! relative to the dense value, and `LOGIT_AGREEMENT` for the logit part.

use std::sync::Arc;

use crate::fits;
use epistat_core::FitPolicy;
use epistat_core::{CaseWeights, InputError};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_semicontinuous::CostVariance;
use epistat_semicontinuous::Error;
use epistat_semicontinuous::Tweedie;
use epistat_semicontinuous::TwoPart;
use epistat_semicontinuous::engine::CostData;
use epistat_semicontinuous::engine::{
    BATCH, PreparedCovariates, PreparedGammaDesign, PreparedPredictionDesign, PreparedScratch,
    PreparedTwoPartDesign,
};
use epistat_semicontinuous::two_part::{InterceptOnly, Regularisation, TwoPartWarmStart};
use epistat_testkit::{Tolerance, assert_close_to};
use rstest::rstest;

/// Largest accepted move between the compact and the dense fit of one weight column.
const AGREEMENT: f64 = 1e-8;

/// The same for the fitted logit linear predictors. The logit's last step is the size of
/// the convergence tolerance and its deviance change is the size of the rounding, so
/// either path can halve that step while the other takes it whole.
const LOGIT_AGREEMENT: f64 = 1e-5;

struct Stream(u64);

impl Stream {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn exponential(&mut self) -> f64 {
        -math::ln(self.uniform().max(1e-12))
    }
}

/// Shaped like a matched cost cohort: an intercept, a calendar year, an age with two
/// spline-like terms, dummies from common to rare, and a heavy-tailed cost.
fn design(n: usize, zero_share: f64, seed: u64) -> (Mat<f64>, Vec<f64>) {
    let mut stream = Stream(seed);
    let p = 16;
    let mut x = Mat::<f64>::zeros(n, p);
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        x[(i, 0)] = 1.0;
        let age = (stream.uniform() * stream.uniform() * 215.0).floor();
        x[(i, 1)] = age;
        x[(i, 2)] = math::powi(age / 60.0, 3);
        x[(i, 3)] = math::powi((age - 12.0).max(0.0) / 60.0, 3);
        x[(i, 4)] = 2000.0 + (stream.uniform() * 19.0).floor();
        for (j, share) in (5..p).zip([
            0.6, 0.45, 0.3, 0.2, 0.15, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005,
        ]) {
            x[(i, j)] = f64::from(stream.uniform() < share);
        }
        let eta = 9.5 + 0.2 * x[(i, 5)] - 0.3 * x[(i, 6)] + 0.5 * x[(i, 12)] - 0.004 * age
            + 0.01 * (x[(i, 4)] - 2010.0);
        let noise = math::exp(1.2 * (stream.uniform() - 0.5) + 0.5 * (stream.exponential() - 1.0));
        y[i] = if stream.uniform() < zero_share {
            0.0
        } else {
            math::exp(eta) * noise
        };
    }
    (x, y)
}

fn replicate_weights(n: usize, seed: u64) -> Vec<f64> {
    let mut stream = Stream(seed);
    (0..n).map(|_| stream.exponential()).collect()
}

#[track_caller]
fn close(label: &str, compact: f64, dense: f64) {
    assert_close_to(
        label,
        compact,
        dense,
        Tolerance::exact().abs(AGREEMENT).rel(AGREEMENT),
    );
}

fn close_columns(label: &str, compact: &[f64], dense: &[f64]) {
    assert_eq!(compact.len(), dense.len(), "{label}");
    for (j, (&compact, &dense)) in compact.iter().zip(dense).enumerate() {
        close(&format!("{label}[{j}]"), compact, dense);
    }
}

/// The fitted linear predictors over the rows of `x`. The dense logit runs on the raw
/// design, whose intercept and calendar-year coefficients trade off against each other
/// by far more than either moves a prediction.
fn close_predictors(label: &str, x: &Mat<f64>, compact: &[f64], dense: &[f64], tolerance: f64) {
    let mut largest = 0.0_f64;
    for i in 0..x.nrows() {
        let difference: f64 = (0..x.ncols())
            .map(|j| x[(i, j)] * (compact[j] - dense[j]))
            .sum();
        largest = largest.max(difference.abs());
    }
    assert!(
        largest <= tolerance,
        "{label}: linear predictors {largest:e} apart"
    );
}

fn gamma_options() -> Tweedie {
    Tweedie::new(1.5)
}

fn two_part_options() -> TwoPart {
    TwoPart::new().variance(CostVariance::None)
}

fn case_weights(weights: &[f64]) -> CaseWeights<'_> {
    CaseWeights::new(weights).expect("weights")
}

fn data<'a>(x: &'a Mat<f64>, y: &'a [f64]) -> CostData<'a> {
    CostData::builder(x.as_ref(), y).build().expect("data")
}

fn weighted<'a>(x: &'a Mat<f64>, y: &'a [f64], weights: &'a [f64]) -> CostData<'a> {
    CostData::builder(x.as_ref(), y)
        .weights(case_weights(weights))
        .build()
        .expect("data")
}

fn gamma_warm(x: &Mat<f64>, y: &[f64]) -> Vec<f64> {
    fits::tweedie(&data(x, y), 2.0, &gamma_options(), None)
        .expect("point fit")
        .coefficients
}

fn two_part_warm(x: &Mat<f64>, y: &[f64], options: &TwoPart) -> TwoPartWarmStart {
    let model = fits::two_part(&data(x, y), options, None).expect("point");
    TwoPartWarmStart::from(&model)
}

#[test]
fn a_gamma_fit_agrees_with_the_dense_fit() {
    let (x, y) = design(20_000, 0.0, 1);
    let warm = gamma_warm(&x, &y);
    let prepared = PreparedGammaDesign::new(x.as_ref(), &y).expect("design");
    assert_eq!((prepared.nrows(), prepared.ncols()), (20_000, 16));
    let mut scratch = PreparedScratch::default();
    for seed in 0..12 {
        let weights = replicate_weights(20_000, 100 + seed);
        let dense = fits::tweedie(
            &weighted(&x, &y, &weights),
            2.0,
            &gamma_options(),
            Some(&warm),
        )
        .expect("dense");
        let compact = prepared
            .fit(
                case_weights(&weights),
                &warm,
                &gamma_options(),
                &mut scratch,
            )
            .expect("compact");
        close_columns("beta", &compact.coefficients, &dense.coefficients);
        assert!(compact.iterations.abs_diff(dense.report.meta.iterations) <= 1);
    }
}

#[test]
fn a_ridge_gamma_fit_agrees_with_the_dense_fit() {
    let (x, y) = design(8_000, 0.0, 2);
    let warm = gamma_warm(&x, &y);
    let options = gamma_options().ridge(1e-2);
    let prepared = PreparedGammaDesign::new(x.as_ref(), &y).expect("design");
    let weights = replicate_weights(8_000, 7);
    let dense =
        fits::tweedie(&weighted(&x, &y, &weights), 2.0, &options, Some(&warm)).expect("dense");
    let compact = prepared
        .fit(
            case_weights(&weights),
            &warm,
            &options,
            &mut PreparedScratch::default(),
        )
        .expect("compact");
    close_columns("beta", &compact.coefficients, &dense.coefficients);
}

#[test]
fn a_two_part_fit_agrees_with_the_dense_fit() {
    for (zero_share, n) in [(0.35, 20_000), (0.02, 20_000)] {
        let (x, y) = design(n, zero_share, 3);
        let warm = two_part_warm(&x, &y, &two_part_options());
        let prepared = PreparedTwoPartDesign::new(x.as_ref(), &y).expect("design");
        assert_eq!(prepared.nrows(), n);
        assert!(prepared.positive_nrows() < n);
        let mut scratch = PreparedScratch::default();
        for seed in 0..8 {
            let weights = replicate_weights(n, 200 + seed);
            let dense = fits::two_part(
                &weighted(&x, &y, &weights),
                &two_part_options(),
                Some(&warm),
            )
            .expect("dense");
            let compact = prepared
                .fit(
                    case_weights(&weights),
                    &warm,
                    &two_part_options(),
                    &mut scratch,
                )
                .expect("compact");
            close_predictors(
                "logit",
                &x,
                &compact.logit,
                &dense.logit.coefficients,
                LOGIT_AGREEMENT,
            );
            close_predictors(
                "gamma",
                &x,
                &compact.gamma,
                &dense.gamma.coefficients,
                AGREEMENT,
            );
            assert!(
                compact
                    .iterations_logit
                    .abs_diff(dense.logit.meta.iterations)
                    <= 1
            );
            assert!(
                compact
                    .iterations_gamma
                    .abs_diff(dense.gamma.meta.iterations)
                    <= 1
            );
        }
    }
}

#[test]
fn a_rare_outcome_class_gives_the_intercept_only_logit_of_the_dense_fit() {
    let (x, mut y) = design(6_000, 0.0, 4);
    // Five zeros on sixteen columns, which the covariates separate.
    for i in 0..5 {
        y[i * 100] = 0.0;
    }
    let options = two_part_options().policy(FitPolicy::strict().accept_separation());
    let warm = two_part_warm(&x, &y, &options);
    let prepared = PreparedTwoPartDesign::new(x.as_ref(), &y).expect("design");
    let weights = replicate_weights(6_000, 9);
    let dense = fits::two_part(&weighted(&x, &y, &weights), &options, Some(&warm)).expect("dense");
    let compact = prepared
        .fit(
            case_weights(&weights),
            &warm,
            &options,
            &mut PreparedScratch::default(),
        )
        .expect("compact");
    assert_eq!(compact.iterations_logit, 0);
    assert_eq!(
        compact.logit_intercept_only,
        dense.report.logit_intercept_only
    );
    close_columns("logit", &compact.logit, &dense.logit.coefficients);
    close_predictors(
        "gamma",
        &x,
        &compact.gamma,
        &dense.gamma.coefficients,
        AGREEMENT,
    );

    // Both paths refuse the separable logit by default.
    let refused = prepared
        .fit(
            case_weights(&weights),
            &warm,
            &two_part_options(),
            &mut PreparedScratch::default(),
        )
        .map(|_| ())
        .unwrap_err();
    let Error::Refused(compact) = refused else {
        panic!("refused: {refused:?}")
    };
    let Error::Refused(dense) =
        fits::two_part(&weighted(&x, &y, &weights), &two_part_options(), None).unwrap_err()
    else {
        panic!("the dense fit is not refused")
    };
    assert_eq!(compact.concern(), epistat_core::Concern::Separation);
    assert_eq!(dense.concern(), compact.concern());
    assert_eq!(
        epistat_core::Classify::origin(&*dense),
        epistat_core::Classify::origin(&*compact)
    );
    // The dense refusal also reports the convergence of the parts it fitted;
    // the compact refit refuses before it fits.
    let separated = dense.diagnostics().separated().expect("separated").to_vec();
    assert_eq!(
        compact.diagnostics(),
        &epistat_core::Diagnostics::new(dense.diagnostics().accepted()).with_separation(separated)
    );
}

#[test]
fn a_ridge_two_part_fit_agrees_with_the_dense_fit() {
    let (x, y) = design(8_000, 0.3, 5);
    let warm = two_part_warm(&x, &y, &two_part_options());
    let options = two_part_options().regularisation(Regularisation::Ridge { lambda: 1e-2 });
    let prepared = PreparedTwoPartDesign::new(x.as_ref(), &y).expect("design");
    let weights = replicate_weights(8_000, 11);
    let dense = fits::two_part(&weighted(&x, &y, &weights), &options, Some(&warm)).expect("dense");
    let compact = prepared
        .fit(
            case_weights(&weights),
            &warm,
            &options,
            &mut PreparedScratch::default(),
        )
        .expect("compact");
    close_predictors(
        "logit",
        &x,
        &compact.logit,
        &dense.logit.coefficients,
        LOGIT_AGREEMENT,
    );
    close_predictors(
        "gamma",
        &x,
        &compact.gamma,
        &dense.gamma.coefficients,
        AGREEMENT,
    );
}

#[test]
fn predictions_average_as_the_models_do() {
    let (x, y) = design(9_000, 0.25, 6);
    let gamma_y: Vec<f64> = y.iter().map(|v| v.max(1.0)).collect();
    let beta = gamma_warm(&x, &gamma_y);
    let gamma_model =
        fits::tweedie(&data(&x, &gamma_y), 2.0, &gamma_options(), Some(&beta)).expect("gamma");
    let two_part_model =
        fits::two_part(&data(&x, &y), &two_part_options(), None).expect("two-part");

    let prediction = PreparedPredictionDesign::new(x.as_ref()).expect("design");
    assert_eq!(prediction.nrows(), 9_000);
    let mut stream = Stream(13);
    let weights: Vec<f64> = (0..9_000)
        .map(|i| {
            if i % 3 == 0 {
                0.0
            } else {
                stream.exponential()
            }
        })
        .collect();
    close(
        "gamma",
        prediction.mean_gamma(&gamma_model.coefficients, &weights),
        gamma_model
            .predict_mean(x.as_ref(), Some(&weights))
            .expect("mean"),
    );
    close(
        "two-part",
        prediction.mean_two_part(
            &two_part_model.logit.coefficients,
            &two_part_model.gamma.coefficients,
            &weights,
        ),
        two_part_model
            .predict_mean(x.as_ref(), Some(&weights))
            .expect("mean"),
    );
}

#[test]
fn a_prediction_design_may_hold_a_constant_column() {
    let (mut x, y) = design(2_000, 0.0, 7);
    let model = fits::tweedie(&data(&x, &y), 2.0, &gamma_options(), None).expect("fit");
    for i in 0..2_000 {
        x[(i, 5)] = 1.0;
    }
    let weights = vec![1.0; 2_000];
    close(
        "mean",
        PreparedPredictionDesign::new(x.as_ref())
            .expect("design")
            .mean_gamma(&model.coefficients, &weights),
        model
            .predict_mean(x.as_ref(), Some(&weights))
            .expect("mean"),
    );
}

#[test]
fn a_design_the_compact_form_cannot_represent_is_refused() {
    let (x, y) = design(1_000, 0.2, 8);
    let y_gamma: Vec<f64> = y.iter().map(|v| v.max(1.0)).collect();
    let y_two_part = &y[..];
    let gamma = |x: &Mat<f64>| PreparedGammaDesign::new(x.as_ref(), &y_gamma).is_some();
    let two_part = |x: &Mat<f64>| PreparedTwoPartDesign::new(x.as_ref(), y_two_part).is_some();
    let prediction = |x: &Mat<f64>| PreparedPredictionDesign::new(x.as_ref()).is_some();
    assert!(gamma(&x) && two_part(&x) && prediction(&x));

    // A two-part design holds no constant column. A gamma design leaves it out.
    let mut constant = x.clone();
    for i in 0..1_000 {
        constant[(i, 3)] = 7.0;
    }
    assert!(gamma(&constant) && !two_part(&constant) && prediction(&constant));

    // Column 0 is not the intercept.
    let mut no_intercept = x.clone();
    no_intercept[(10, 0)] = 2.0;
    assert!(!gamma(&no_intercept) && !two_part(&no_intercept) && !prediction(&no_intercept));

    // A column's number has to fit a byte.
    let wide = |p: usize| {
        Mat::from_fn(600, p, |i, j| {
            if j == 0 {
                1.0
            } else {
                f64::from(((i * 2_654_435_761 + j * 40_503) >> 7) % 5 == 0)
            }
        })
    };
    let y_wide = vec![1.0; 600];
    assert!(PreparedGammaDesign::new(wide(255).as_ref(), &y_wide).is_some());
    assert!(PreparedGammaDesign::new(wide(256).as_ref(), &y_wide).is_none());
    assert!(PreparedPredictionDesign::new(wide(255).as_ref()).is_some());
    assert!(PreparedPredictionDesign::new(wide(256).as_ref()).is_none());

    // The gamma deviance needs positive outcomes.
    assert!(PreparedGammaDesign::new(x.as_ref(), y_two_part).is_none());
    // A two-part design needs a positive row, and no column constant among those rows.
    let none_positive = vec![0.0; 1_000];
    assert!(PreparedTwoPartDesign::new(x.as_ref(), &none_positive).is_none());
    let mut constant_on_positive = x.clone();
    for i in 0..1_000 {
        constant_on_positive[(i, 3)] = if y_two_part[i] > 0.0 { 1.0 } else { 0.0 };
    }
    assert!(!two_part(&constant_on_positive));

    // Empty input and a length mismatch.
    let empty = Mat::<f64>::zeros(0, 3);
    assert!(PreparedPredictionDesign::new(empty.as_ref()).is_none());
    assert!(PreparedGammaDesign::new(x.as_ref(), &y_gamma[..10]).is_none());
    assert!(PreparedTwoPartDesign::new(x.as_ref(), &y_gamma[..10]).is_none());
}

#[test]
fn a_fit_refuses_what_it_cannot_answer_reliably() {
    let (x, y) = design(6_000, 0.0, 9);
    let warm = gamma_warm(&x, &y);
    let mut scratch = PreparedScratch::default();
    let prepared = PreparedGammaDesign::new(x.as_ref(), &y).expect("design");
    let good = vec![1.0; 6_000];
    let error = |result: Result<(), Error>| result.unwrap_err();

    // A weight of 0 takes its row out of the fit, as in the dense fit.
    let mut zero = good.clone();
    zero[3] = 0.0;
    let compact = prepared
        .fit(case_weights(&zero), &warm, &gamma_options(), &mut scratch)
        .expect("a zero weight");
    let dense =
        fits::tweedie(&weighted(&x, &y, &zero), 2.0, &gamma_options(), Some(&warm)).expect("dense");
    close_columns("beta", &compact.coefficients, &dense.coefficients);
    assert_eq!(
        error(
            prepared
                .fit(
                    case_weights(&good[1..]),
                    &warm,
                    &gamma_options(),
                    &mut scratch
                )
                .map(|_| ())
        ),
        Error::Input(InputError::Length {
            what: "weights",
            expected: 6_000,
            found: 5_999,
        })
    );
    assert_eq!(
        error(
            prepared
                .fit(
                    case_weights(&good),
                    &[0.0; 3],
                    &gamma_options(),
                    &mut scratch
                )
                .map(|_| ())
        ),
        Error::Input(InputError::Length {
            what: "warm",
            expected: 16,
            found: 3,
        })
    );

    // No iterations allowed: the fit cannot have converged.
    let no_iterations = gamma_options().max_iterations(0);
    assert_eq!(
        error(
            prepared
                .fit(case_weights(&good), &warm, &no_iterations, &mut scratch)
                .map(|_| ())
        ),
        Error::NotConverged { iterations: 0 }
    );

    let warm_zero = {
        let mut beta = vec![0.0; 16];
        beta[0] = 9.0;
        beta
    };

    // A dummy that holds a 1 on all but one row, whose weight then almost vanishes.
    let mut nearly_all = x.clone();
    for i in 0..6_000 {
        nearly_all[(i, 9)] = f64::from(i != 17);
    }
    let prepared_nearly_all = PreparedGammaDesign::new(nearly_all.as_ref(), &y).expect("design");
    let mut tiny = good.clone();
    tiny[17] = 1e-9;
    assert_eq!(
        error(
            prepared_nearly_all
                .fit(
                    case_weights(&tiny),
                    &warm_zero,
                    &gamma_options(),
                    &mut scratch
                )
                .map(|_| ())
        ),
        Error::IllConditioned
    );

    // An outcome far beyond the log-link bound: from a zero start the first step's
    // means overflow, and halving the step does not bring the deviance back to a
    // finite value within the iterations, as in glm's iteration.
    let hot: Vec<f64> = y.iter().map(|v| v * 1e20).collect();
    let prepared_hot = PreparedGammaDesign::new(x.as_ref(), &hot).expect("design");
    assert_eq!(
        error(
            prepared_hot
                .fit(
                    case_weights(&good),
                    &warm_zero,
                    &gamma_options(),
                    &mut scratch
                )
                .map(|_| ())
        ),
        Error::NotFinite
    );
}

#[test]
fn a_two_part_fit_refuses_what_it_cannot_answer_reliably() {
    let (x, y) = design(6_000, 0.3, 10);
    let warm = two_part_warm(&x, &y, &two_part_options());
    let mut scratch = PreparedScratch::default();
    let prepared = PreparedTwoPartDesign::new(x.as_ref(), &y).expect("design");
    let good = vec![1.0; 6_000];
    let code = |options: TwoPart,
                weights: &[f64],
                warm: &TwoPartWarmStart,
                scratch: &mut PreparedScratch| {
        prepared
            .fit(case_weights(weights), warm, &options, scratch)
            .map(|_| ())
            .unwrap_err()
    };

    assert_eq!(
        code(
            two_part_options().regularisation(Regularisation::ElasticNet {
                lambda: 1e-3,
                alpha: 0.5,
            }),
            &good,
            &warm,
            &mut scratch
        ),
        Error::Unsupported {
            what: "an elastic net in a compact design"
        }
    );
    // A weight that is not finite is refused when the weights are built.
    let mut bad = good.clone();
    bad[0] = f64::NAN;
    assert_eq!(
        CaseWeights::new(&bad),
        Err(InputError::NotFinite {
            what: "weights",
            row: 0,
            column: None
        })
    );
    assert_eq!(
        code(two_part_options(), &good[1..], &warm, &mut scratch),
        Error::Input(InputError::Length {
            what: "weights",
            expected: 6_000,
            found: 5_999,
        })
    );
    assert_eq!(
        code(
            two_part_options(),
            &good,
            &TwoPartWarmStart {
                logit: vec![0.0; 2],
                gamma: vec![0.0; 16],
            },
            &mut scratch
        ),
        Error::Input(InputError::Length {
            what: "warm",
            expected: 16,
            found: 2
        })
    );
    assert_eq!(
        code(
            two_part_options().max_iterations(0),
            &good,
            &warm,
            &mut scratch
        ),
        Error::NotConverged { iterations: 0 }
    );
}

#[test]
fn a_compact_result_does_not_depend_on_what_the_scratch_held() {
    let (x, y) = design(6_000, 0.0, 11);
    let (x_two, y_two) = design(7_000, 0.3, 12);
    let warm = gamma_warm(&x, &y);
    let warm_two = two_part_warm(&x_two, &y_two, &two_part_options());
    let gamma = PreparedGammaDesign::new(x.as_ref(), &y).expect("gamma");
    let two_part = PreparedTwoPartDesign::new(x_two.as_ref(), &y_two).expect("two");
    let weights = replicate_weights(6_000, 300);
    let weights_two = replicate_weights(7_000, 301);

    let fresh_gamma = gamma
        .fit(
            case_weights(&weights),
            &warm,
            &gamma_options(),
            &mut PreparedScratch::default(),
        )
        .expect("gamma");
    let fresh_two = two_part
        .fit(
            case_weights(&weights_two),
            &warm_two,
            &two_part_options(),
            &mut PreparedScratch::default(),
        )
        .expect("two-part");

    let mut shared = PreparedScratch::default();
    for _ in 0..2 {
        let used_two = two_part
            .fit(
                case_weights(&weights_two),
                &warm_two,
                &two_part_options(),
                &mut shared,
            )
            .expect("two-part");
        let used_gamma = gamma
            .fit(case_weights(&weights), &warm, &gamma_options(), &mut shared)
            .expect("gamma");
        assert_same_bits("gamma", &fresh_gamma.coefficients, &used_gamma.coefficients);
        assert_same_bits("logit", &fresh_two.logit, &used_two.logit);
        assert_same_bits("two-part gamma", &fresh_two.gamma, &used_two.gamma);
    }
}

fn assert_same_bits(label: &str, a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len(), "{label}");
    for (i, (a, b)) in a.iter().zip(b).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "{label} [{i}]");
    }
}

/// Every entry of a batch has the bits of the fit of its column, also when the number of
/// rows leaves a short last block.
#[test]
fn a_batch_has_the_bits_of_the_fits_one_by_one() {
    for n in [1_500, 1_501, 1_527, 1_543] {
        let mut scratch = PreparedScratch::default();
        let mut columns: Vec<Vec<f64>> = (0..BATCH as u64)
            .map(|k| replicate_weights(n, 900 + k))
            .collect();

        let (x, y) = design(n, 0.0, 41);
        let gamma = PreparedGammaDesign::new(x.as_ref(), &y).expect("representable");
        let warm = gamma_warm(&x, &y);
        let options = gamma_options();
        let weights = std::array::from_fn(|k| case_weights(&columns[k]));
        let batch = gamma.fit_batch(weights, &warm, &options, &mut scratch);
        for (k, fit) in batch.iter().enumerate() {
            let one = gamma.fit(weights[k], &warm, &options, &mut PreparedScratch::default());
            let (fit, one) = (fit.as_ref().expect("fits"), one.expect("fits"));
            assert_eq!(fit.iterations, one.iterations);
            assert_same_bits("gamma", &fit.coefficients, &one.coefficients);
        }

        let (x, y) = design(n, 0.3, 43);
        let two_part = PreparedTwoPartDesign::new(x.as_ref(), &y).expect("representable");
        let options = two_part_options();
        let warm = two_part_warm(&x, &y, &options);
        // The second round has a weight of 0, which sends the batch to the fits one by one.
        for zero in [false, true] {
            if zero {
                columns[3][5] = 0.0;
            }
            let weights = std::array::from_fn(|k| case_weights(&columns[k]));
            let batch = two_part.fit_batch(weights, &warm, &options, &mut scratch);
            for (k, fit) in batch.iter().enumerate() {
                let one =
                    two_part.fit(weights[k], &warm, &options, &mut PreparedScratch::default());
                let (fit, one) = (fit.as_ref().expect("fits"), one.expect("fits"));
                assert_eq!(fit.iterations_logit, one.iterations_logit);
                assert_eq!(fit.iterations_gamma, one.iterations_gamma);
                assert_same_bits("logit", &fit.logit, &one.logit);
                assert_same_bits("gamma part", &fit.gamma, &one.gamma);
            }
        }
    }
}

/// A column that no compact fit answers is refused as it is alone, and leaves the other
/// columns of its batch as they are.
#[test]
fn a_batch_refuses_the_columns_the_fit_refuses() {
    let n = 1_503;
    let (x, y) = design(n, 0.0, 41);
    let gamma = PreparedGammaDesign::new(x.as_ref(), &y).expect("representable");
    let warm = gamma_warm(&x, &y);
    let mut columns: Vec<Vec<f64>> = (0..BATCH as u64)
        .map(|k| replicate_weights(n, 900 + k))
        .collect();
    // One row carries nearly all the weight.
    columns[2].fill(1e-14);
    columns[2][7] = 1.0;
    let weights = std::array::from_fn(|k| case_weights(&columns[k]));
    for max_iterations in [1, 3, *gamma_options().get_max_iterations()] {
        for start in [warm.clone(), vec![0.0; warm.len()], vec![800.0; warm.len()]] {
            let options = gamma_options().max_iterations(max_iterations);
            let mut scratch = PreparedScratch::default();
            let batch = gamma.fit_batch(weights, &start, &options, &mut scratch);
            assert!(batch[2].is_err());
            for (k, fit) in batch.iter().enumerate() {
                match (fit, gamma.fit(weights[k], &start, &options, &mut scratch)) {
                    (Ok(fit), Ok(one)) => {
                        assert_eq!(fit.iterations, one.iterations);
                        assert_same_bits("gamma", &fit.coefficients, &one.coefficients);
                    }
                    (Err(fit), Err(one)) => assert_eq!(fit.to_string(), one.to_string()),
                    (fit, one) => panic!("column {k}: {fit:?} against {one:?}"),
                }
            }
        }
    }
}

#[test]
fn means_of_a_batch_have_the_bits_of_the_means_one_by_one() {
    let n = 1_503;
    let (x, _) = design(n, 0.0, 47);
    let prediction = PreparedPredictionDesign::new(x.as_ref()).expect("representable");
    let vectors = |scale: f64| -> Vec<Vec<f64>> {
        (0..BATCH)
            .map(|k| {
                (0..x.ncols())
                    .map(|j| scale * math::sin((k + 3 * j) as f64))
                    .collect()
            })
            .collect()
    };
    let (logit, gamma) = (vectors(0.01), vectors(0.02));
    let mut weights: Vec<Vec<f64>> = (0..BATCH as u64)
        .map(|k| replicate_weights(n, 300 + k))
        .collect();
    for zero in [false, true] {
        if zero {
            weights[4][11] = 0.0;
        }
        let (logit, gamma, weights) = (
            std::array::from_fn(|k| logit[k].as_slice()),
            std::array::from_fn(|k| gamma[k].as_slice()),
            std::array::from_fn(|k| weights[k].as_slice()),
        );
        let one: [f64; BATCH] =
            std::array::from_fn(|k| prediction.mean_gamma(gamma[k], weights[k]));
        assert_same_bits("gamma", &prediction.mean_gamma_batch(gamma, weights), &one);
        let one: [f64; BATCH] =
            std::array::from_fn(|k| prediction.mean_two_part(logit[k], gamma[k], weights[k]));
        let batch = prediction.mean_two_part_batch(logit, gamma, weights);
        assert_same_bits("two-part", &batch, &one);
    }
}

/// One covariate level without a zero outcome separates the classes. The unpenalised logit
/// then has no finite estimate, and a ridge logit keeps its covariates on both paths.
#[test]
fn a_ridge_logit_keeps_its_covariates_under_separation() {
    let n = 6_000;
    let (x, mut y) = design(n, 0.3, 43);
    for (i, value) in y.iter_mut().enumerate() {
        if x[(i, 5)] > 0.0 {
            *value = value.max(1.0);
        }
    }
    let unpenalised = two_part_options().policy(FitPolicy::strict().accept_separation());
    let point = fits::two_part(&data(&x, &y), &unpenalised, None).expect("fits");
    assert!(matches!(
        point.report.logit_intercept_only,
        Some(InterceptOnly::Separable { .. })
    ));

    let ridge = two_part_options().regularisation(Regularisation::Ridge { lambda: 1e-4 });
    let warm = two_part_warm(&x, &y, &ridge);
    let weights = replicate_weights(n, 77);
    let dense = fits::two_part(&weighted(&x, &y, &weights), &ridge, Some(&warm)).expect("dense");
    assert_eq!(dense.report.logit_intercept_only, None);
    assert!(dense.logit.coefficients[1..].iter().all(|&b| b != 0.0));

    let new = PreparedTwoPartDesign::new(x.as_ref(), &y).expect("design");
    let penalised = PreparedTwoPartDesign::for_penalised_fits(x.as_ref(), &y).expect("design");
    let mut scratch = PreparedScratch::default();
    let mut fit = |design: &PreparedTwoPartDesign, options: &TwoPart| {
        design.fit(case_weights(&weights), &warm, options, &mut scratch)
    };
    let (a, b) = (
        fit(&new, &ridge).expect("fits"),
        fit(&penalised, &ridge).expect("fits"),
    );
    assert_eq!(a.logit_intercept_only, None);
    assert_same_bits("logit", &a.logit, &b.logit);
    assert_same_bits("gamma", &a.gamma, &b.gamma);
    close_predictors(
        "logit",
        &x,
        &a.logit,
        &dense.logit.coefficients,
        LOGIT_AGREEMENT,
    );
    close_predictors("gamma", &x, &a.gamma, &dense.gamma.coefficients, AGREEMENT);

    // Without a penalty the search is needed, and the design has not made it.
    assert!(
        fit(&new, &unpenalised)
            .expect("fits")
            .logit_intercept_only
            .is_some()
    );
    assert!(matches!(
        fit(&penalised, &unpenalised).unwrap_err(),
        Error::Unsupported { .. }
    ));
}

/// A constant column, a copy of a column, and the last indicator of a full set have the
/// coefficient 0 in the dense fit, and the compact fit agrees with it.
#[test]
fn a_gamma_design_leaves_its_aliased_columns_out() {
    let n = 6_000;
    let (base, y) = design(n, 0.0, 47);
    let p = base.ncols();
    let x = Mat::from_fn(n, p + 3, |i, j| match j {
        j if j < p => base[(i, j)],
        j if j == p => 1.0,
        j if j == p + 1 => base[(i, 5)],
        // The complement of column 6, so that the two add up to the intercept.
        _ => 1.0 - base[(i, 6)],
    });
    let warm = gamma_warm(&x, &y);
    let prepared = PreparedGammaDesign::new(x.as_ref(), &y).expect("design");
    assert_eq!(prepared.ncols(), p + 3);
    let mut scratch = PreparedScratch::default();
    let columns: [Vec<f64>; BATCH] = std::array::from_fn(|k| replicate_weights(n, 100 + k as u64));
    let batch = prepared.fit_batch(
        columns.each_ref().map(|w| case_weights(w)),
        &warm,
        &gamma_options(),
        &mut scratch,
    );
    for (weights, batched) in columns.iter().zip(batch) {
        let compact = prepared
            .fit(case_weights(weights), &warm, &gamma_options(), &mut scratch)
            .expect("compact");
        assert_same_bits(
            "batch",
            &batched.expect("batch").coefficients,
            &compact.coefficients,
        );
        let dense = fits::tweedie(
            &weighted(&x, &y, weights),
            2.0,
            &gamma_options(),
            Some(&warm),
        )
        .expect("dense");
        assert_eq!(compact.coefficients[p..], [0.0; 3]);
        assert_eq!(dense.coefficients[p..], [0.0; 3]);
        close_columns("beta", &compact.coefficients, &dense.coefficients);
    }

    let ridge = gamma_options().ridge(1e-3);
    assert!(matches!(
        prepared
            .fit(case_weights(&columns[0]), &warm, &ridge, &mut scratch)
            .unwrap_err(),
        Error::Unsupported { .. }
    ));
}

/// 38 rows hold a rare level and one of them has a zero outcome, which a replicate weights
/// heavily. A full step from the point fit overshoots there, and an iteration without step
/// halving cycles between linear predictors of opposite signs.
/// Every field of a design is in its `Debug` text, a number by the shortest text that
/// reads back as its bits, so equal texts are equal designs.
#[test]
fn covariates_give_every_outcome_the_design_of_its_constructor() {
    let same = |label: &str, shared: &dyn std::fmt::Debug, own: &dyn std::fmt::Debug| {
        assert!(format!("{shared:?}") == format!("{own:?}"), "{label}");
    };
    let (full, positive) = design(1_500, 0.0, 41);
    let (_, partly_zero) = design(1_500, 0.3, 42);
    let doubled: Vec<f64> = positive.iter().map(|value| 2.0 * value).collect();
    let outcomes = [&positive, &partly_zero, &doubled, &vec![0.0; 1_500]];
    let aliased = Mat::from_fn(full.nrows(), full.ncols() + 1, |i, j| {
        if j < full.ncols() {
            full[(i, j)]
        } else {
            1.0 - full[(i, 5)]
        }
    });
    let no_intercept = Mat::from_fn(full.nrows(), 3, |i, j| full[(i, j + 1)]);
    for (label, x) in [
        ("full rank", full),
        ("aliased", aliased),
        ("no intercept", no_intercept),
    ] {
        let covariates = PreparedCovariates::new(Arc::new(x.clone()));
        for (k, y) in outcomes.iter().enumerate() {
            let label = format!("{label}, outcome {k}");
            let x = x.as_ref();
            same(
                &label,
                &covariates.gamma(y),
                &PreparedGammaDesign::new(x, y),
            );
            same(
                &label,
                &covariates.two_part(y),
                &PreparedTwoPartDesign::new(x, y),
            );
            same(
                &label,
                &covariates.two_part_for_penalised_fits(y),
                &PreparedTwoPartDesign::for_penalised_fits(x, y),
            );
        }
        let representable = label != "no intercept";
        assert_eq!(covariates.gamma(&doubled).is_some(), representable);
        assert!(covariates.gamma(&partly_zero).is_none());
    }
}

#[test]
fn a_logit_step_that_overshoots_is_halved() {
    let n = 8_000;
    let mut stream = Stream(5);
    let x = Mat::from_fn(n, 2, |i, j| f64::from(j == 0 || i < 38));
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let zero = if i < 38 { i == 0 } else { i % 70 == 0 };
            if zero {
                0.0
            } else {
                1.0 + stream.exponential()
            }
        })
        .collect();
    let options = two_part_options().regularisation(Regularisation::Ridge { lambda: 1e-4 });
    let warm = two_part_warm(&x, &y, &options);
    let mut weights = vec![1.0; n];
    weights[0] = 6.0;
    for w in &mut weights[1..38] {
        *w = 0.05;
    }
    let dense = fits::two_part(&weighted(&x, &y, &weights), &options, Some(&warm)).expect("dense");
    // The level's share of positive outcomes, which the small ridge leaves in place.
    let eta = dense.logit.coefficients[0] + dense.logit.coefficients[1];
    let share = 37.0 * 0.05 / (6.0 + 37.0 * 0.05);
    assert!((math::expit(eta) - share).abs() < 1e-3);

    let prepared = PreparedTwoPartDesign::for_penalised_fits(x.as_ref(), &y).expect("design");
    let mut scratch = PreparedScratch::default();
    let compact = prepared
        .fit(case_weights(&weights), &warm, &options, &mut scratch)
        .expect("compact");
    close_predictors(
        "logit",
        &x,
        &compact.logit,
        &dense.logit.coefficients,
        LOGIT_AGREEMENT,
    );
    let batch = prepared.fit_batch(
        [case_weights(&weights); BATCH],
        &warm,
        &options,
        &mut scratch,
    );
    for fit in batch {
        assert_same_bits("batch", &fit.expect("batch").logit, &compact.logit);
    }
}

/// Three rows hold a rare level and have outcomes about 400 times the others. A full first
/// step puts their linear predictor near 400, and Fisher scoring comes back by 1 per
/// iteration, so the fit needs the halved step to converge in 50.
#[rstest]
#[case::gamma(2.0, true)]
#[case::tweedie(1.5, false)]
fn a_gamma_step_that_overshoots_is_halved(#[case] power: f64, #[case] compact_fits: bool) {
    let n = 8_000;
    let mut stream = Stream(7);
    let x = Mat::from_fn(n, 2, |i, j| f64::from(j == 0 || i < 3));
    let y: Vec<f64> = (0..n)
        .map(|i| (1.0 + stream.exponential()) * if i < 3 { 400.0 } else { 1.0 })
        .collect();
    let weights = replicate_weights(n, 3);
    let options = gamma_options();
    let dense = fits::tweedie(&weighted(&x, &y, &weights), power, &options, None).expect("dense");
    // One indicator: each group's fitted mean is its weighted mean outcome.
    let mean = |rows: std::ops::Range<usize>| {
        let total: f64 = weights[rows.clone()].iter().sum();
        rows.map(|i| weights[i] * y[i]).sum::<f64>() / total
    };
    let expected = [math::ln(mean(3..n)), math::ln(mean(0..3) / mean(3..n))];
    for (b, e) in dense.coefficients.iter().zip(expected) {
        assert!((b - e).abs() < 1e-7, "{b} against {e}");
    }
    if !compact_fits {
        return;
    }

    // The compact fits, from a warm start at the mean of the other rows.
    let warm = [math::ln(mean(3..n)), 0.0];
    let prepared = PreparedGammaDesign::new(x.as_ref(), &y).expect("design");
    let mut scratch = PreparedScratch::default();
    let compact = prepared
        .fit(case_weights(&weights), &warm, &options, &mut scratch)
        .expect("compact");
    for (b, e) in compact.coefficients.iter().zip(expected) {
        assert!((b - e).abs() < 1e-7, "{b} against {e}");
    }
    let batch = prepared.fit_batch(
        [case_weights(&weights); BATCH],
        &warm,
        &options,
        &mut scratch,
    );
    for fit in batch {
        assert_same_bits(
            "batch",
            &fit.expect("batch").coefficients,
            &compact.coefficients,
        );
    }
}

/// Five zeros on sixteen columns do not determine the slopes.
#[test]
fn a_sparse_class_gives_the_intercept_only_logit_when_asked() {
    let n = 6_000;
    let (x, mut y) = design(n, 0.0, 4);
    for i in 0..5 {
        y[i * 100] = 0.0;
    }
    let fitted = two_part_options().regularisation(Regularisation::Ridge { lambda: 1e-4 });
    let sparse = fitted.clone().intercept_only_when_sparse(true);
    let weights = replicate_weights(n, 9);
    let warm = two_part_warm(&x, &y, &fitted);
    let prepared = PreparedTwoPartDesign::for_penalised_fits(x.as_ref(), &y).expect("design");
    let mut scratch = PreparedScratch::default();
    let reason = InterceptOnly::Sparse {
        minority: 5,
        columns: 16,
    };
    for (options, expected) in [(fitted, None), (sparse, Some(reason))] {
        let dense =
            fits::two_part(&weighted(&x, &y, &weights), &options, Some(&warm)).expect("dense");
        assert_eq!(dense.report.logit_intercept_only, expected);
        let compact = prepared
            .fit(case_weights(&weights), &warm, &options, &mut scratch)
            .expect("compact");
        assert_eq!(compact.logit_intercept_only, expected);
        if expected.is_some() {
            close_columns("logit", &compact.logit, &dense.logit.coefficients);
        }
    }
}
