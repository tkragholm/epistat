//! The refusals of the estimators, and the double robustness of the stacked
//! estimator on simulated data: with the outcome model wrong and the propensity
//! model right, and the reverse, the mean estimate is unbiased and the stacked
//! confidence interval covers the true effect.
//!
//! The tolerances are multiples of the Monte Carlo standard error computed in the
//! test: the bias of the mean of `R` estimates is within 4 standard errors of
//! their mean, and the coverage within 4 binomial standard errors of 95 percent.

use epistat_causal::aipw::{Aipw, AipwFit, AipwInput, ArmPredictions, GlmInput};
use epistat_causal::tmle::Tmle;
use epistat_causal::{
    ClusterRule, Clusters, Error, Estimand, FitError, Influence, Level, OpenProbability,
    PropensityRule, Seed,
};
use epistat_glm::Family;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;

fn input<'a>(
    y: &'a [f64],
    a: &'a [bool],
    m1: &'a [f64],
    m0: &'a [f64],
    e: &'a [f64],
) -> AipwInput<'a> {
    AipwInput {
        outcome: y,
        treatment: a,
        predictions: ArmPredictions {
            treated: m1,
            control: m0,
        },
        propensity: e,
        weight: None,
        cluster: None,
    }
}

fn aipw(
    input: &AipwInput<'_>,
    estimand: Estimand,
    rule: PropensityRule,
) -> Result<AipwFit, FitError<AipwFit, Error>> {
    Aipw::new(estimand, Family::Gaussian)
        .propensity_rule(rule)
        .fit_predictions(input)
}

fn plain(input: &AipwInput<'_>, estimand: Estimand) -> Result<AipwFit, FitError<AipwFit, Error>> {
    aipw(input, estimand, PropensityRule::None)
}

#[test]
fn refusals() {
    let (y, a) = ([1.0, 0.0, 1.0, 0.0], [true, false, true, false]);
    let (m1, m0, e) = ([0.5; 4], [0.4; 4], [0.5; 4]);
    let ok = input(&y, &a, &m1, &m0, &e);
    assert!(plain(&ok, Estimand::Ate).is_ok());
    let short = [0.5; 3];
    assert!(plain(&input(&y, &a, &short, &m0, &e), Estimand::Ate).is_err());
    for bad in [0.0, 1.0, -0.1, 1.2, f64::NAN] {
        let p = [0.5, bad, 0.5, 0.5];
        assert!(
            plain(&input(&y, &a, &m1, &m0, &p), Estimand::Ate).is_err(),
            "propensity {bad}"
        );
    }
    let all_treated = [true; 4];
    assert!(plain(&input(&y, &all_treated, &m1, &m0, &e), Estimand::Ate).is_err());
    let nan_y = [1.0, f64::NAN, 1.0, 0.0];
    assert!(plain(&input(&nan_y, &a, &m1, &m0, &e), Estimand::Ate).is_err());
    // Limits of 0 or 1 cannot be built, and limits that do not leave a range
    // are refused by the estimator.
    assert!(OpenProbability::new(0.0).is_err() && OpenProbability::new(1.0).is_err());
    for (lower, upper) in [(0.6, 0.4), (0.5, 0.5)] {
        let rule = PropensityRule::Truncate {
            lower: OpenProbability::new(lower).unwrap(),
            upper: OpenProbability::new(upper).unwrap(),
        };
        assert!(aipw(&ok, Estimand::Ate, rule).is_err(), "{lower}, {upper}");
    }
    // A level of 0 or 1 cannot be built, so it cannot reach the estimator.
    assert!(Level::alpha(0.0).is_err() && Level::alpha(1.0).is_err());
    // One cluster has no variance: the standard errors are undefined.
    let one = [1_u32; 4];
    let clustered = AipwInput {
        cluster: Some(&one),
        ..ok
    };
    let r = plain(&clustered, Estimand::Ate).unwrap();
    let c = r.contrast();
    assert!(
        [c.mean1, c.mean0, c.difference]
            .iter()
            .all(|e| e.se.is_none() && e.interval.is_none())
    );
    // An estimand the estimator does not estimate is an error.
    assert!(plain(&ok, Estimand::Ato).is_err());
    // The ratio is undefined when the mean of the controls is 0.
    let zero = [0.0; 4];
    let y0 = [1.0, 0.0, 1.0, 0.0];
    let r = plain(&input(&y0, &a, &m1, &zero, &e), Estimand::Att).unwrap();
    assert!(r.contrast().ratio.is_none() || r.contrast().mean0.estimate != 0.0);
}

#[test]
fn separated_propensity_model_is_an_error() {
    let n = 40;
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    // Treated if and only if the covariate is above 19.5.
    let a: Vec<bool> = (0..n).map(|i| i >= 20).collect();
    let y: Vec<f64> = (0..n).map(|i| (i % 3) as f64).collect();
    let input = GlmInput {
        outcome: &y,
        treatment: &a,
        outcome_design: x.as_ref(),
        propensity_design: x.as_ref(),
        weight: None,
        cluster: None,
    };
    let r = Aipw::new(Estimand::Ate, Family::Gaussian).fit_data(&input);
    assert!(r.is_err(), "{r:?}");
    // An aliased design column and an unsupported family are errors.
    let dup = Mat::from_fn(n, 3, |i, j| if j == 0 { 1.0 } else { (i % 7) as f64 });
    let a2: Vec<bool> = (0..n).map(|i| i % 2 == 0 || i % 5 == 0).collect();
    let input = GlmInput {
        outcome: &y,
        treatment: &a2,
        outcome_design: dup.as_ref(),
        propensity_design: x.as_ref(),
        weight: None,
        cluster: None,
    };
    assert!(
        Aipw::new(Estimand::Ate, Family::Gaussian)
            .fit_data(&input)
            .is_err()
    );
    let input = GlmInput {
        outcome_design: x.as_ref(),
        ..input
    };
    assert!(
        Aipw::new(Estimand::Ate, Family::Gamma)
            .fit_data(&input)
            .is_err()
    );
}

/// One simulated data set: `x` standard normal truncated at 2.5 in absolute value (the weights of the tails of an untruncated normal make the sampling distribution of the estimate heavy-tailed, which no variance estimate describes), a propensity and an outcome that depend on
/// `x` and `x^2 - 1`, the true average effect 1.
fn simulate(rng: &mut Stream, n: usize) -> (Vec<f64>, Vec<bool>, Vec<f64>) {
    let mut y = Vec::with_capacity(n);
    let mut a = Vec::with_capacity(n);
    let mut x = Vec::with_capacity(n);
    for _ in 0..n {
        let xi = rng.normal().clamp(-2.5, 2.5);
        let q = xi * xi - 1.0;
        let e = math::expit(0.2 + 0.4 * xi + 0.3 * q);
        let t = rng.uniform() < e;
        let mu = 1.0 + f64::from(u8::from(t)) + 0.8 * xi + 1.2 * q;
        y.push(mu + rng.normal());
        a.push(t);
        x.push(xi);
    }
    (y, a, x)
}

fn design(x: &[f64], quadratic: bool) -> Mat<f64> {
    Mat::from_fn(x.len(), if quadratic { 3 } else { 2 }, |i, j| match j {
        0 => 1.0,
        1 => x[i],
        _ => x[i] * x[i] - 1.0,
    })
}

#[test]
fn estimator_is_unbiased_when_one_model_is_wrong() {
    let reps: usize = 300;
    let n: usize = 1000;
    for (name, outcome_quadratic, propensity_quadratic) in [
        ("both models right", true, true),
        ("outcome model wrong", false, true),
        ("propensity model wrong", true, false),
    ] {
        let mut rng = Stream::seeded(Seed(20_261_124));
        let (mut estimates, mut ses, mut covered) = (Vec::new(), Vec::new(), 0usize);
        for _ in 0..reps {
            let (y, a, x) = simulate(&mut rng, n);
            let (xo, xp) = (
                design(&x, outcome_quadratic),
                design(&x, propensity_quadratic),
            );
            let r = Aipw::new(Estimand::Ate, Family::Gaussian)
                .fit_data(&GlmInput {
                    outcome: &y,
                    treatment: &a,
                    outcome_design: xo.as_ref(),
                    propensity_design: xp.as_ref(),
                    weight: None,
                    cluster: None,
                })
                .unwrap();
            estimates.push(r.contrast().difference.estimate);
            let d = r.contrast().difference;
            ses.push(d.se.unwrap());
            covered += usize::from(d.lower().unwrap() <= 1.0 && 1.0 <= d.upper().unwrap());
        }
        let mean = estimates.iter().sum::<f64>() / reps as f64;
        let var = estimates
            .iter()
            .map(|e| math::powi(e - mean, 2))
            .sum::<f64>()
            / (reps as f64 - 1.0);
        let mc_se = (var / reps as f64).sqrt();
        println!(
            "{name}: mean {mean:.4}, sd {:.4}, mean se {:.4}, coverage {:.3}",
            var.sqrt(),
            ses.iter().sum::<f64>() / reps as f64,
            covered as f64 / reps as f64
        );
        assert!(
            (mean - 1.0).abs() <= 4.0 * mc_se,
            "{name}: mean {mean}, Monte Carlo standard error {mc_se}"
        );
        let coverage = covered as f64 / reps as f64;
        let coverage_se = (0.95 * 0.05 / reps as f64).sqrt();
        assert!(
            (coverage - 0.95).abs() <= 4.0 * coverage_se,
            "{name}: coverage {coverage} (standard error {coverage_se})"
        );
        println!(
            "{name}: bias {:.4} (Monte Carlo se {mc_se:.4}), sd {:.4}, mean se {:.4}, coverage {coverage:.3}",
            mean - 1.0,
            var.sqrt(),
            ses.iter().sum::<f64>() / reps as f64
        );
    }
}

/// The variance of the difference of the two columns of `influence` with the
/// clusters `cluster` of the rows, under the influence function's own rule.
fn difference_variance(influence: &Influence, cluster: Option<&[u32]>) -> f64 {
    let clusters = cluster.map(|c| Clusters::per_row(c).unwrap());
    influence
        .combine(&[1.0, -1.0])
        .unwrap()
        .variance(clusters.as_ref())
        .unwrap()
        .get(0, 0)
        .unwrap()
}

#[test]
fn the_influence_function_carries_the_rule_of_the_reference() {
    let mut rng = Stream::seeded(Seed(7));
    let n = 300;
    let (y, a, x) = simulate(&mut rng, n);
    let e: Vec<f64> = x.iter().map(|xi| math::expit(0.2 + 0.4 * xi)).collect();
    let m1: Vec<f64> = x.iter().map(|xi| 2.0 + 0.8 * xi).collect();
    let m0: Vec<f64> = x.iter().map(|xi| 1.0 + 0.8 * xi).collect();
    let cluster: Vec<u32> = (0..n).map(|i| u32::try_from(i % 40).unwrap()).collect();
    for (c, aipw_rule) in [
        (None, ClusterRule::NoSmallSample),
        (Some(cluster.as_slice()), ClusterRule::SmallSample),
    ] {
        let input = AipwInput {
            cluster: c,
            ..input(&y, &a, &m1, &m0, &e)
        };
        // AIPW follows `riskRegression::ate`, the `n` divisor, without
        // clusters and `G / (G - 1)` with them.
        let r = plain(&input, Estimand::Ate).unwrap();
        assert_eq!(r.influence().rule(), aipw_rule);
        let se = r.contrast().difference.se.unwrap();
        assert_eq!(
            se.to_bits(),
            difference_variance(r.influence(), c).sqrt().to_bits()
        );
        // TMLE follows `tmle`, the `n - 1` divisor and `G / (G - 1)`.
        let t = Tmle::new(Estimand::Ate, Family::Gaussian)
            .fit_predictions(&input)
            .unwrap();
        assert_eq!(t.influence().rule(), ClusterRule::SmallSample);
        let se = t.contrast().difference.se.unwrap();
        assert_eq!(
            se.to_bits(),
            difference_variance(t.influence(), c).sqrt().to_bits()
        );
    }
}
