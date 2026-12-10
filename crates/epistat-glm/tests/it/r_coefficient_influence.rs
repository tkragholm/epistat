//! The influence function of the coefficients on the per-unit scale,
//! `Fit::coefficient_influence` and `FeolsFit::coefficient_influence`,
//! checked against R 4.6's `sandwich::estfun %*% sandwich::bread` on the
//! fits of `tests/data/diagnostics.R`, against `sandwich::vcovHC` and
//! `vcovCL` on those of `tests/data/robust.R`, and against the crate's own
//! sandwich and `fixest` covariances.

use epistat_core::{CaseWeights, Covariance};
use epistat_glm::FeolsVcov;
use epistat_glm::engine::FeolsData;
use epistat_glm::engine::GlmData;
use epistat_glm::{Family, Feols, FixedEffects, Glm, Link, SandwichType, Singletons, Ssc};
use epistat_inference::{ClusterRule, Clusters, Influence, KeyedBy};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

use crate::common::glm_data;

#[derive(Deserialize)]
struct Scores {
    cases: Vec<ScoreCase>,
}

#[derive(Deserialize)]
struct ScoreCase {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
    estfun: Vec<Vec<f64>>,
    bread: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct Robust {
    cases: Vec<RobustCase>,
}

#[derive(Deserialize)]
struct RobustCase {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
    cluster: Option<Vec<usize>>,
    hc0: Vec<Option<f64>>,
    cl_hc0: Option<Vec<Option<f64>>>,
}

fn matrix(rows: &[Vec<f64>]) -> Mat<f64> {
    Mat::from_fn(rows.len(), rows[0].len(), |i, j| rows[i][j])
}

fn score_model(name: &str) -> Glm {
    let (family, link) = match name {
        "poisson_log" | "poisson_aliased" => (Family::Poisson, Link::Log),
        "binomial_logit_trials" => (Family::Binomial, Link::Logit),
        "binomial_probit" => (Family::Binomial, Link::Probit),
        "binomial_cloglog" => (Family::Binomial, Link::Cloglog),
        "gaussian_identity" => (Family::Gaussian, Link::Identity),
        "gamma_log" => (Family::Gamma, Link::Log),
        "quasipoisson_log" => (Family::QuasiPoisson, Link::Log),
        "quasibinomial_logit" => (Family::QuasiBinomial, Link::Logit),
        "negbin_log" => (Family::NegativeBinomial { theta: 1.5 }, Link::Log),
        "tweedie_log" => (Family::Tweedie { power: 1.5 }, Link::Log),
        other => panic!("no model for {other}"),
    };
    Glm::new(family, link).tolerance(1e-12).max_iterations(100)
}

/// The largest deviation of the off-`None` entries over the largest entry of
/// the reference.
fn worst(got: &Covariance, want: &[Option<f64>], label: &str) -> f64 {
    let scale = want.iter().flatten().fold(0.0_f64, |a, &b| a.max(b.abs()));
    let kept: Vec<f64> = want.iter().flatten().copied().collect();
    let got: Vec<f64> = got.as_slice().iter().flatten().copied().collect();
    assert_eq!(got.len(), kept.len(), "{label}");
    got.iter()
        .zip(&kept)
        .fold(0.0_f64, |a, (g, w)| a.max((g - w).abs() / scale))
}

/// Value `i` of column `a` is `n / N` times entry `(i, a)` of R's
/// `estfun(fit) %*% bread(fit)`, `N` the rows of positive weight, for every
/// family, prior weights of 0 and an aliased column.
///
/// The scores and the bread each agree with R to `1e-11` of their largest
/// value (`r_scores.rs`); the product of a row of the one with the other, a
/// sum of at most five terms, carries the same relative error, so it is
/// checked to `1e-10` of the largest value of the product.
#[test]
fn the_influence_is_n_times_estfun_times_bread_over_n_used() {
    let reference: Scores = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/diagnostics.json"
    ));
    let mut overall = 0.0_f64;
    for case in &reference.cases {
        let x = matrix(&case.x);
        let mut builder = GlmData::builder(x.as_ref(), &case.y);
        if let Some(w) = &case.weights {
            builder = builder.weights(CaseWeights::new(w).unwrap());
        }
        if let Some(o) = &case.offset {
            builder = builder.offset(o);
        }
        let data = builder.build().unwrap();
        let fit = score_model(&case.name).fit_data(&data).unwrap();
        let influence = fit.coefficient_influence_data(&data).unwrap();
        let n = case.y.len();
        let used = case
            .weights
            .as_ref()
            .map_or(n, |w| w.iter().filter(|&&w| w > 0.0).count());
        let k = case.bread.len();
        assert_eq!(influence.keyed_by(), KeyedBy::Rows, "{}", case.name);
        assert_eq!(influence.n_units(), n, "{}", case.name);
        assert_eq!(influence.n_columns(), k, "{}", case.name);
        assert_eq!(influence.rule(), ClusterRule::SmallSample);
        let factor = n as f64 / used as f64;
        let want: Vec<Vec<f64>> = (0..k)
            .map(|a| {
                case.estfun
                    .iter()
                    .map(|s| factor * (0..k).map(|c| s[c] * case.bread[c][a]).sum::<f64>())
                    .collect()
            })
            .collect();
        let scale = want.iter().flatten().fold(0.0_f64, |m, v| m.max(v.abs()));
        for (a, column) in want.iter().enumerate() {
            for (got, want) in influence.column(a).iter().zip(column) {
                let d = (got - want).abs() / scale;
                assert!(d < 1e-10, "{} column {a}: {d:e}", case.name);
                overall = overall.max(d);
            }
        }
        // `n` times `influence_functions` to the bit.
        let own = fit.influence_functions_data(&data).unwrap();
        for a in 0..k {
            for (i, value) in influence.column(a).iter().enumerate() {
                let want = own.get(i, a).unwrap() * n as f64;
                assert_eq!(value.to_bits(), want.to_bits(), "{} [{i}, {a}]", case.name);
            }
        }
    }
    eprintln!("largest deviation from estfun %*% bread: {overall:e}");
}

/// What centring takes from the uncentred variance `sum_g S_ga S_gb / n^2`,
/// row-major over the columns: `(m_a T_b + m_b T_a - m_a m_b sum_g n_g^2) /
/// n^2` with `m_a` the mean of column `a`, `S_ga` its sum over cluster `g` of
/// `n_g` keys and `T_a = sum_g n_g S_ga`; every key its own cluster without
/// clusters.
fn centring(influence: &Influence, clusters: Option<&Clusters>) -> Vec<f64> {
    let n = influence.n_units();
    let k = influence.n_columns();
    let of: Vec<u32> = clusters.map_or_else(
        || (0..u32::try_from(n).unwrap()).collect(),
        |c| c.of().to_vec(),
    );
    let count = clusters.map_or(n, Clusters::count);
    let mut size = vec![0.0; count];
    for &g in &of {
        size[g as usize] += 1.0;
    }
    let (mean, t): (Vec<f64>, Vec<f64>) = (0..k)
        .map(|a| {
            let column = influence.column(a);
            let mut sums = vec![0.0; count];
            for (&g, v) in of.iter().zip(column) {
                sums[g as usize] += v;
            }
            let t = sums.iter().zip(&size).map(|(s, m)| s * m).sum::<f64>();
            (column.iter().sum::<f64>() / n as f64, t)
        })
        .unzip();
    let squares: f64 = size.iter().map(|m| m * m).sum();
    let nn = (n * n) as f64;
    (0..k * k)
        .map(|ab| {
            let (a, b) = (ab / k, ab % k);
            (mean[a] * t[b] + mean[b] * t[a] - mean[a] * mean[b] * squares) / nn
        })
        .collect()
}

/// `want` less `factor` times the centring of [`centring`], over the entries
/// of `want` that are not `None`.
fn centred(want: &[Option<f64>], factor: f64, centring: &[f64]) -> Vec<Option<f64>> {
    let mut terms = centring.iter();
    want.iter()
        .map(|w| w.map(|w| w - factor * terms.next().copied().unwrap_or(f64::NAN)))
        .collect()
}

/// The variance of the influence function under `NoSmallSample` is R's
/// `vcovHC(type = "HC0")` without clusters and `vcovCL(type = "HC0", cadjust
/// = FALSE)` with them, and under its own rule the `ClusterCount` sandwich,
/// each less the term that centring removes.
///
/// The influence function's mean is the score equation's residual at the
/// fit's convergence, so the centred variance and the sandwich differ by a
/// term of first order in it with clusters, `1.5e-11` of the largest entry
/// here; the test takes that term, computed by [`centring`], from the
/// reference. What remains is the rounding of the sums: the sandwich agrees
/// with R to `1e-12` of its largest entry (`r_robust.rs`), and the variance
/// forms the same products over 1589 rows in another order, of order `n ε`
/// relative, so `1e-12` holds against R and against the sandwich.
#[test]
fn the_variance_of_the_influence_is_the_sandwich() {
    let reference: Robust = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/robust.json"
    ));
    let bound = 1e-12;
    let mut overall = 0.0_f64;
    for case in &reference.cases {
        let x = matrix(&case.x);
        let data = glm_data(
            x.as_ref(),
            &case.y,
            case.weights.as_deref(),
            case.offset.as_deref(),
            None,
        )
        .unwrap();
        let fit = Glm::new(Family::Poisson, Link::Log)
            .fit_data(&data)
            .unwrap();
        let influence = fit.coefficient_influence_data(&data).unwrap();
        let n = case.y.len() as f64;
        let plain = centring(&influence, None);
        let got = influence
            .variance_with(None, ClusterRule::NoSmallSample)
            .unwrap();
        let d = worst(&got, &centred(&case.hc0, 1.0, &plain), "hc0");
        assert!(d <= bound, "{} hc0: {d:e}", case.name);
        overall = overall.max(d);
        let own = fit
            .sandwich_data(&data, None, SandwichType::ClusterCount)
            .unwrap();
        let want = centred(own.as_slice(), n / (n - 1.0), &plain);
        let d = worst(&influence.variance(None).unwrap(), &want, "own");
        assert!(d <= bound, "{} n/(n-1): {d:e}", case.name);
        if let Some(cluster) = &case.cluster {
            let clusters = Clusters::from_labels_first_seen(cluster).unwrap();
            let term = centring(&influence, Some(&clusters));
            let got = influence
                .variance_with(Some(&clusters), ClusterRule::NoSmallSample)
                .unwrap();
            let want = centred(case.cl_hc0.as_ref().unwrap(), 1.0, &term);
            let d = worst(&got, &want, "cl_hc0");
            assert!(d <= bound, "{} cluster hc0: {d:e}", case.name);
            overall = overall.max(d);
            let own = fit
                .sandwich_data(&data, Some(&clusters), SandwichType::ClusterCount)
                .unwrap();
            let g = clusters.count() as f64;
            let want = centred(own.as_slice(), g / (g - 1.0), &term);
            let d = worst(&influence.variance(Some(&clusters)).unwrap(), &want, "own");
            assert!(d <= bound, "{} cluster count: {d:e}", case.name);
            // Clusters looked up by row give the positional result.
            let codes: Vec<u32> = clusters.of().to_vec();
            let by_row = influence
                .variance(Some(&Clusters::per_row(&codes).unwrap()))
                .unwrap();
            assert_eq!(by_row, influence.variance(Some(&clusters)).unwrap());
        }
    }
    eprintln!("largest deviation from vcovHC and vcovCL: {overall:e}");
}

/// A fit with absorbed fixed effects and a GLM give the influence function
/// on the same scale: the Gaussian GLM with the group dummies and the
/// absorbed fit agree on the covariate's influence, and the variance of the
/// absorbed fit's influence is its cluster and hetero covariance without the
/// `(n - 1)/(n - K)` factor.
#[test]
fn absorbed_and_glm_influence_share_the_scale() {
    let group: Vec<u32> = (0..30).map(|i| i / 5).collect();
    let cluster: Vec<u32> = (0..30).map(|i| i % 7).collect();
    let z: Vec<f64> = (0..30u32)
        .map(|i| f64::from((i * 13 + 5) % 17) / 4.0)
        .collect();
    let y: Vec<f64> = (0..30u32)
        .map(|i| {
            let r = i as usize;
            0.7 * z[r] + f64::from(group[r]) + f64::from((i * 7 + 3) % 11) / 5.0
        })
        .collect();
    let fe = FixedEffects::new(&[&group], None, Singletons::Remove).unwrap();
    let covariate = Mat::from_fn(30, 1, |i, _| z[i]);
    let feols = Feols::default()
        .fit_data(
            &FeolsData::builder(covariate.as_ref(), &y, &fe)
                .build()
                .unwrap(),
        )
        .unwrap();
    let absorbed = feols.coefficient_influence(&fe).unwrap();
    assert_eq!(absorbed.rows(), Some(&(0..30).collect::<Vec<u32>>()[..]));

    // The covariate, then one dummy per group.
    let x = Mat::from_fn(30, 7, |i, j| match j {
        0 => z[i],
        g => f64::from(u8::from(group[i] as usize == g - 1)),
    });
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = Glm::new(Family::Gaussian, Link::Identity)
        .fit_data(&data)
        .unwrap();
    let glm = fit.coefficient_influence_data(&data).unwrap();
    // Both are `n (X'X)^-1 x_i e_i` for the covariate, by the Frisch-Waugh-Lovell
    // theorem, from two solvers over 30 rows: a few hundred ε of the largest.
    let scale = glm.column(0).iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in absorbed.column(0).iter().zip(glm.column(0)) {
        assert!((a - b).abs() <= 1e-12 * scale, "{a} against {b}");
    }

    let no_k = Ssc {
        k_adj: false,
        ..Ssc::new()
    };
    let clustered = feols
        .vcov(&fe, FeolsVcov::Cluster(&[&cluster]), no_k)
        .unwrap();
    let got = absorbed
        .variance(Some(&Clusters::per_row(&cluster).unwrap()))
        .unwrap();
    let (g, w) = (got.get(0, 0).unwrap(), clustered.matrix.get(0, 0).unwrap());
    assert!((g - w).abs() <= 1e-13 * w, "{g} against {w}");
    let hetero = feols.vcov(&fe, FeolsVcov::Hetero, no_k).unwrap();
    let got = absorbed
        .variance_with(None, ClusterRule::NoSmallSample)
        .unwrap();
    let (g, w) = (got.get(0, 0).unwrap(), hetero.matrix.get(0, 0).unwrap());
    assert!((g - w).abs() <= 1e-13 * w, "{g} against {w}");
}

#[test]
fn the_influence_refuses_other_data() {
    let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let fit = Glm::new(Family::Binomial, Link::Logit)
        .fit_data(&data)
        .unwrap();
    let other_y = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let other = GlmData::builder(x.as_ref(), &other_y).build().unwrap();
    assert!(fit.coefficient_influence_data(&other).is_err());
    let shorter = Mat::from_fn(7, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let short = GlmData::builder(shorter.as_ref(), &y[..7]).build().unwrap();
    assert!(fit.coefficient_influence_data(&short).is_err());
}
