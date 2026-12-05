//! The weak-instrument tests checked against `ivmodel` 1.9 and written out in
//! R 4.6 (`data/weak_iv.R`), on the data of `data/iv.json`: the
//! Anderson-Rubin test and set, homoskedastic against `ivmodel::AR.test` and
//! robust against the Wald test with `sandwich::vcovHC` and `vcovCL`; the
//! conditional likelihood ratio test and set against `ivmodel::CLR` and the
//! same with tight tolerances; and the Fieller set of the Wald estimator
//! against its ends found by root finding in R.
//!
//! # The tolerances
//!
//! The crate solves the normal equations by Cholesky, R by Householder QR.
//! A weighted least squares residual from a Gram matrix of 2-norm condition
//! `kappa` and `p` columns has a relative error of about `p kappa eps` (Higham
//! 2002, section 20.4), so the cross products `Psi` and `R` have absolute
//! errors `d0 S` with `d0 = 16 (k_0 + l) kappa_W eps`, `S = (sqrt(syy) +
//! sqrt(saa))^2` the scale of `[y, a]` after the covariates, and the factor 16
//! for the sums over the rows.
//!
//! The Anderson-Rubin F is `(num / l) / (den / df)`, two forms of these with
//! `num + den = s0`; each has the absolute error `d0 S_b`, `S_b =
//! (sqrt(syy) + |beta_0| sqrt(saa))^2`, so the F has the relative error `d0
//! S_b (1 / num + 1 / den)`, with `num / den = l F / df`. An end `r` of a set
//! from the quadratic `q(beta) = q_2 beta^2 + q_1 beta + q_0` moves by `(|dq_2|
//! r^2 + |dq_1| |r| + |dq_0|) / |q'(r)|` (the first-order change of a simple
//! root), with the changes of the coefficients bounded by `d0` times the
//! scale of the matrix they come from, `q` computed from R's `Psi` and `R`.
//!
//! The conditional likelihood ratio statistics are ratios of forms in `Psi`
//! and `Omega^-1`: the relative error of `Omega^-1` is `kappa_R` times that
//! of `R`, so `QT` and `lambda_max` move by `4 d0 kappa_R S / lambda_min(R)`
//! relative, and `LR = lambda_max - QT` by that times `lambda_max`, absolute.
//! The cut-off `C` of the set has the error of the root finding on both
//! sides, the machine epsilon times `lambda_max` here and `1e-15` in R, plus
//! the error of the p-values, `1e-13` relative, divided by the slope of the
//! p-value in `C`, which R's sets at `C -/+ 1.2e-4` bound.
//!
//! A p-value is compared within the change of its survival function over the
//! statistic's interval, plus `1e-12` relative for the quadratures of both
//! sides, plus twice the machine epsilon absolute where R forms `1 - pf(F)`; against `ivmodel`, whose `integrate` has the relative tolerance
//! `1.2e-4`, within that. `ivmodel`'s CLR set is compared within the spread
//! of R's tight set at `C -/+ 1.2e-4`, its `uniroot` tolerance.
//!
//! The Fieller set and the robust set have the error of their quadratic, the
//! covariance a sum of `n` products, `16 n eps` relative, and R's ends that
//! of `uniroot` at `1e-13`.

use epistat_causal::CaseWeights;
use epistat_causal::iv::{IvInput, WaldInput, WaldOptions, wald_iv};
use epistat_causal::weak_iv::{
    AndersonRubinOptions, ClrOptions, ConfidenceSet, anderson_rubin, conditional_lr,
};
use epistat_core::{Level, VarianceKind};
use epistat_inference::sandwich::SandwichAdjustment;
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

const EPS: f64 = f64::EPSILON;

#[derive(Deserialize)]
struct Tsls {
    name: String,
    y: Vec<f64>,
    endogenous: Vec<Vec<f64>>,
    exogenous: Vec<Vec<f64>>,
    instruments: Vec<Vec<f64>>,
    weights: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
}

#[derive(Deserialize)]
struct Wald {
    y: Vec<f64>,
    a: Vec<f64>,
    z: Vec<u8>,
}

#[derive(Deserialize)]
struct IvData {
    tsls: Vec<Tsls>,
    wald: Wald,
}

#[derive(Deserialize, Debug)]
struct Set {
    shape: String,
    lower: Option<f64>,
    upper: Option<f64>,
}

#[derive(Deserialize)]
struct NullTest {
    beta0: f64,
    s0: f64,
    ar_f: f64,
    ar_df: Vec<f64>,
    ar_p: f64,
    clr: f64,
    clr_p: f64,
    clr_qt: f64,
    clr_p_tight: f64,
    clr_p_slope: f64,
}

#[derive(Deserialize)]
struct Robust {
    kind: String,
    statistic: Vec<f64>,
    amplification: Vec<f64>,
    /// `[pi_y, pi_a, V_yy, V_ya, V_aa]` with one instrument.
    quadratic: Option<Vec<f64>>,
    set: Option<Set>,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    source: String,
    weighted: bool,
    clustered: bool,
    l: usize,
    p: usize,
    kappa_w: f64,
    syy: f64,
    saa: f64,
    psi: Vec<Vec<f64>>,
    resid: Vec<Vec<f64>>,
    tests: Vec<NullTest>,
    ar_set: Set,
    clr_set: Set,
    lambda_max: f64,
    clr_set_tight: Set,
    clr_set_low: Set,
    clr_set_high: Set,
    robust: Vec<Robust>,
}

#[derive(Deserialize)]
struct FiellerCase {
    weighted: bool,
    clustered: bool,
    level: f64,
    dy: f64,
    da: f64,
    set: Set,
}

#[derive(Deserialize)]
struct Fieller {
    cases: Vec<FiellerCase>,
    weak: FiellerWeak,
}

#[derive(Deserialize)]
struct FiellerWeak {
    cases: Vec<FiellerCase>,
}

#[derive(Deserialize)]
struct Versions {
    r: String,
    ivmodel: String,
}

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    scenarios: Vec<Scenario>,
    fieller: Fieller,
}

fn data() -> (IvData, Reference) {
    (
        load_json(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/iv.json")),
        load_json(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/weak_iv.json"
        )),
    )
}

/// The data of a scenario: `y`, the first endogenous regressor, the
/// covariates and the instruments.
struct Data {
    y: Vec<f64>,
    a: Mat<f64>,
    x0: Mat<f64>,
    z1: Mat<f64>,
    weights: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
}

fn scenario_data(iv: &IvData, s: &Scenario) -> Data {
    let t = iv.tsls.iter().find(|t| t.name == s.source).expect("source");
    let n = t.y.len();
    Data {
        y: t.y.clone(),
        a: Mat::from_fn(n, 1, |i, _| t.endogenous[i][0]),
        x0: Mat::from_fn(n, s.p, |i, j| t.exogenous[i][j]),
        z1: Mat::from_fn(n, s.l, |i, j| t.instruments[i][j]),
        weights: s.weighted.then(|| t.weights.clone().expect("weights")),
        cluster: s.clustered.then(|| t.cluster.clone().expect("cluster")),
    }
}

impl Data {
    fn input(&self) -> IvInput<'_> {
        IvInput {
            outcome: &self.y,
            endogenous: self.a.as_ref(),
            exogenous: self.x0.as_ref(),
            instruments: self.z1.as_ref(),
            weight: self
                .weights
                .as_deref()
                .map(|w| CaseWeights::new(w).expect("weights")),
            cluster: self.cluster.as_deref(),
        }
    }
}

/// The ends of R's set as `(lower, upper)`, infinite for a ray.
fn r_set(set: &Set) -> (String, f64, f64) {
    (
        set.shape.clone(),
        set.lower.unwrap_or(f64::NEG_INFINITY),
        set.upper.unwrap_or(f64::INFINITY),
    )
}

/// The shape and ends of the crate's set, in R's names.
fn our_set(set: &ConfidenceSet) -> (String, f64, f64) {
    let (shape, lo, hi) = match *set {
        ConfidenceSet::Interval { lower, upper } => ("interval", lower, upper),
        ConfidenceSet::Above(lower) => ("above", lower, f64::INFINITY),
        ConfidenceSet::Below(upper) => ("below", f64::NEG_INFINITY, upper),
        ConfidenceSet::TwoRays { lower, upper } => ("two rays", lower, upper),
        ConfidenceSet::WholeLine => ("whole line", f64::NEG_INFINITY, f64::INFINITY),
        ConfidenceSet::Empty => ("empty", f64::NAN, f64::NAN),
        _ => unreachable!("a new shape"),
    };
    (shape.to_owned(), lo, hi)
}

/// The same shape and each finite end within its tolerance.
fn assert_set(what: &str, got: &ConfidenceSet, want: &Set, tolerance: impl Fn(f64) -> f64) {
    let (gs, gl, gu) = our_set(got);
    let (ws, wl, wu) = r_set(want);
    let ws = if ws == "unbounded" { gs.clone() } else { ws };
    assert_eq!(gs, ws, "{what}: shape {got:?} against {want:?}");
    for (g, w) in [(gl, wl), (gu, wu)] {
        if w.is_finite() {
            let t = tolerance(w);
            assert!(
                (g - w).abs() <= t,
                "{what}: end {g} against {w}, tolerance {t}"
            );
        }
    }
}

#[test]
fn anderson_rubin_matches_ivmodel() {
    let (iv, r) = data();
    assert!(r.versions.r.starts_with("R version 4."), "{}", r.versions.r);
    assert!(
        r.versions.ivmodel.starts_with("1."),
        "{}",
        r.versions.ivmodel
    );
    for s in &r.scenarios {
        let d = scenario_data(&iv, s);
        let d0 = 16.0 * (s.p + s.l) as f64 * s.kappa_w * EPS;
        for t in &s.tests {
            let fit = anderson_rubin(
                &d.input(),
                &AndersonRubinOptions {
                    null: t.beta0,
                    ..AndersonRubinOptions::default()
                },
            )
            .expect("anderson_rubin");
            let f = fit.test.statistic.expect("F");
            let (l, df) = (t.ar_df[0], t.ar_df[1]);
            let ratio = l * t.ar_f / df;
            let den = t.s0 / (1.0 + ratio);
            let num = t.s0 - den;
            let sb = (s.syy.sqrt() + t.beta0.abs() * s.saa.sqrt()).powi(2);
            let rel = 2.0 * d0 * sb * (1.0 / num + 1.0 / den);
            assert!(
                (f - t.ar_f).abs() <= rel * t.ar_f,
                "{}: F {f} against {}, tolerance {rel}",
                s.name,
                t.ar_f
            );
            assert_eq!(fit.test.df, Some(l));
            let sf = |x: f64| epistat_stats::dist::f::sf(x, l, df);
            let spread = (sf(t.ar_f * (1.0 - rel)) - sf(t.ar_f * (1.0 + rel))).abs();
            let p = fit.test.p_value.expect("p");
            assert!(
                (p - t.ar_p).abs() <= spread + 1e-14 * t.ar_p + 2.0 * EPS,
                "{}: p {p} against {}",
                s.name,
                t.ar_p
            );
        }
        let fit = anderson_rubin(&d.input(), &AndersonRubinOptions::default()).expect("ar");
        let df = (d.y.len() - s.p - s.l) as f64;
        let c = epistat_stats::dist::f::isf(0.05, s.l as f64, df) * s.l as f64 / df;
        let q = [
            s.psi[1][1] - c * s.resid[1][1],
            -2.0 * (s.psi[0][1] - c * s.resid[0][1]),
            s.psi[0][0] - c * s.resid[0][0],
        ];
        let scale = s.syy.sqrt() + s.saa.sqrt();
        let dq = [
            d0 * (1.0 + c) * scale * scale,
            2.0 * d0 * (1.0 + c) * scale * scale,
            d0 * (1.0 + c) * scale * scale,
        ];
        let root = |r: f64| {
            2.0 * (dq[0] * r * r + dq[1] * r.abs() + dq[2]) / (2.0 * q[0] * r + q[1]).abs()
        };
        assert_set(
            &format!("{}: AR set", s.name),
            &fit.set.expect("a set"),
            &s.ar_set,
            root,
        );
    }
}

#[test]
fn robust_anderson_rubin_matches_sandwich() {
    let (iv, r) = data();
    for s in &r.scenarios {
        let d = scenario_data(&iv, s);
        let d0 = 16.0 * (s.p + s.l) as f64 * s.kappa_w * EPS;
        for robust in &s.robust {
            let adjustment = match (robust.kind.as_str(), s.clustered) {
                ("HC0", false) => SandwichAdjustment::None,
                // vcovCL(type = "HC0", cadjust = TRUE) has G / (G - 1).
                ("HC0", true) => SandwichAdjustment::ClusterCount,
                _ => SandwichAdjustment::Hc1,
            };
            let what = format!("{} {}", s.name, robust.kind);
            for (j, t) in s.tests.iter().enumerate() {
                let fit = anderson_rubin(
                    &d.input(),
                    &AndersonRubinOptions {
                        null: t.beta0,
                        variance: VarianceKind::Robust,
                        adjustment,
                        ..AndersonRubinOptions::default()
                    },
                )
                .expect("anderson_rubin");
                let (got, want) = (fit.test.statistic.expect("statistic"), robust.statistic[j]);
                let rel = 4.0 * d0 * robust.amplification[j];
                assert!(
                    (got - want).abs() <= rel * want,
                    "{what}: statistic {got} against {want}, tolerance {rel}"
                );
                assert_eq!(fit.test.df, Some(s.l as f64));
                if j > 0 {
                    continue;
                }
                match (&robust.set, &robust.quadratic) {
                    (Some(want), Some(q)) => {
                        let got = fit.set.expect("a set with one instrument");
                        let c = epistat_stats::dist::chi_square::isf(0.05, 1.0);
                        let [py, pa, vyy, vya, vaa] = [q[0], q[1], q[2], q[3], q[4]];
                        let (q2, q1) = (pa * pa - c * vaa, -2.0 * (py * pa - c * vya));
                        let dq = [
                            2.0 * d0 * (pa * pa + c * vaa.abs()),
                            4.0 * d0 * ((py * pa).abs() + c * vya.abs()),
                            2.0 * d0 * (py * py + c * vyy.abs()),
                        ];
                        let root = |x: f64| {
                            (dq[0] * x * x + dq[1] * x.abs() + dq[2]) / (2.0 * q2 * x + q1).abs()
                                + 2e-13 * x.abs().max(1.0)
                        };
                        assert_set(&format!("{what}: robust set"), &got, want, root);
                    }
                    _ => assert!(fit.set.is_none(), "{what}: no set with several instruments"),
                }
            }
        }
    }
}

#[test]
fn conditional_lr_matches_ivmodel() {
    let (iv, r) = data();
    for s in &r.scenarios {
        // The homoskedastic test refuses clusters, which it would not use.
        let mut d = scenario_data(&iv, s);
        d.cluster = None;
        let d0 = 16.0 * (s.p + s.l) as f64 * s.kappa_w * EPS;
        let scale = (s.syy.sqrt() + s.saa.sqrt()).powi(2);
        let (r00, r01, r11) = (s.resid[0][0], s.resid[0][1], s.resid[1][1]);
        let half = (r00 - r11).hypot(2.0 * r01) / 2.0;
        let rmin = f64::midpoint(r00, r11) - half;
        let kappa_r = (f64::midpoint(r00, r11) + half) / rmin;
        let rel = 4.0 * d0 * kappa_r * scale / rmin;
        let lr_tolerance = rel * s.lambda_max;
        for t in &s.tests {
            let fit = conditional_lr(
                &d.input(),
                &ClrOptions {
                    null: t.beta0,
                    ..ClrOptions::default()
                },
            )
            .expect("conditional_lr");
            let what = format!("{} at {}", s.name, t.beta0);
            let qt = fit.qt.expect("QT");
            assert!(
                (qt - t.clr_qt).abs() <= rel * t.clr_qt,
                "{what}: QT {qt} against {}",
                t.clr_qt
            );
            let lr = fit.test.statistic.expect("LR");
            assert!(
                (lr - t.clr).abs() <= lr_tolerance,
                "{what}: LR {lr} against {}",
                t.clr
            );
            // The p-value moves by its slope in LR times the error of LR,
            // twice for the curvature, plus the quadratures' errors.
            let p = fit.test.p_value.expect("p");
            let spread = 2.0 * t.clr_p_slope.abs() * lr_tolerance;
            assert!(
                (p - t.clr_p_tight).abs() <= spread + 1e-12 * t.clr_p_tight + 2.0 * EPS,
                "{what}: p {p} against {}",
                t.clr_p_tight
            );
            assert!(
                (p - t.clr_p).abs() <= spread + 1.2e-4 * t.clr_p + 2.0 * EPS,
                "{what}: p {p} against ivmodel's {}",
                t.clr_p
            );
        }
        // R's sets at the cut-off -/+ uniroot's tolerance: the distance of
        // their ends from those of the tight set bounds ivmodel's error, and
        // 1e-9 of it the error of the cut-offs of both tight sets.
        let got = conditional_lr(&d.input(), &ClrOptions::default())
            .expect("conditional_lr")
            .set
            .expect("a set");
        let ends: Vec<f64> = [&s.clr_set_low, &s.clr_set_high]
            .iter()
            .flat_map(|set| [set.lower, set.upper])
            .flatten()
            .collect();
        let spread = |w: f64| {
            ends.iter()
                .map(|&e| (e - w).abs())
                .filter(|&e| e < 0.1 * w.abs().max(1.0))
                .fold(0.0_f64, f64::max)
        };
        assert_set(
            &format!("{}: CLR set", s.name),
            &got,
            &s.clr_set_tight,
            |w| 1e-9 * spread(w) + rel * w.abs().max(1.0),
        );
        assert_set(
            &format!("{}: ivmodel's CLR set", s.name),
            &got,
            &s.clr_set,
            |w| spread(w) + rel * w.abs().max(1.0),
        );
    }
}

#[test]
fn fieller_matches_r() {
    let (iv, r) = data();
    let over = iv
        .tsls
        .iter()
        .find(|t| t.name == "over weighted clustered")
        .expect("weights and clusters");
    let weak = iv.tsls.iter().find(|t| t.name == "weak").expect("weak");
    let n = iv.wald.y.len();
    let z: Vec<bool> = iv.wald.z.iter().map(|&v| v == 1).collect();
    let zw: Vec<bool> = weak.instruments.iter().map(|row| row[0] > 0.0).collect();
    let aw: Vec<f64> = weak.endogenous.iter().map(|row| row[0]).collect();
    let tolerance = 16.0 * n as f64 * EPS;
    let cases = r
        .fieller
        .cases
        .iter()
        .map(|c| (c, &iv.wald.y, &iv.wald.a, &z))
        .chain(r.fieller.weak.cases.iter().map(|c| (c, &weak.y, &aw, &zw)));
    for (case, y, a, z) in cases {
        let fit = wald_iv(
            &WaldInput {
                outcome: y,
                exposure: a,
                instrument: z,
                weight: case.weighted.then(|| {
                    CaseWeights::new(over.weights.as_deref().expect("weights")).expect("weights")
                }),
                cluster: case
                    .clustered
                    .then(|| over.cluster.as_deref().expect("cluster")),
            },
            &WaldOptions {
                level: Level::confidence(case.level).expect("level"),
                ..WaldOptions::default()
            },
        )
        .expect("wald_iv");
        assert!((fit.outcome_difference.estimate - case.dy).abs() <= tolerance * case.dy.abs());
        assert!((fit.exposure_difference.estimate - case.da).abs() <= tolerance * case.da.abs());
        let what = format!(
            "Fieller {} {} {}",
            case.weighted, case.clustered, case.level
        );
        assert_set(&what, &fit.fieller.expect("a set"), &case.set, |w| {
            4.0 * tolerance * w.abs().max(1.0) + 2e-13
        });
    }
}
