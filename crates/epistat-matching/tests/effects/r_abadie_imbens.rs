//! The Abadie-Imbens matching estimator, checked against `Matching::Match`
//! 4.10.15.
//!
//! The reference is `tests/data/abadie_imbens.json`, written by
//! `tests/data/abadie_imbens.R`. For `lalonde` (age, educ, married,
//! nodegree and re74 as covariates, re78 as the outcome, with many tied
//! distances) and for a simulated cohort of 300 units without ties, the script
//! runs `Match()` with replacement and ties for the ATT, ATE and ATC, with one
//! and three matches, with and without bias adjustment, with the
//! homoskedastic variance and with two neighbours for the conditional
//! variances, and with the standardised Euclidean and the Mahalanobis
//! distance. It records the estimate, the unadjusted estimate and the standard
//! errors `se`, `se.cond`, `se.standard` and, from a second call with
//! `sample = TRUE`, the standard error of the sample effect. Two more runs on
//! the simulated cohort adjust for regressors that are not the matching
//! covariates.
//!
//! Tolerances. The matches are found from the same distances, so the sets of
//! matches agree and the estimate is a mean of outcome differences that
//! differ from R's only by the order of sums, 1e-12 relative. The standard
//! errors add sums of squares of the same kind, 1e-10 relative. The bias
//! adjustment solves a weighted least squares problem by Cholesky on the normal
//! equations where R inverts them with `solve()`. On `lalonde` the normal
//! equations have a condition number of about 1e9 (re74 is in the thousands
//! next to a constant), which makes the coefficients uncertain at about 1e-7
//! relative, and the adjusted results are compared at 1e-6. The standard
//! error `se.cond` is the square root of a difference of variances that are
//! equal to about 1e-14, so it is compared at 1e-7 of `se`. The test prints the
//! worst ratio of deviation to tolerance in each group.

use crate::r_reference;

use epistat_core::Estimand;
use epistat_matching::abadie_imbens::{
    AbadieImbensData, AbadieImbensSpec, DistanceWeight, abadie_imbens,
};

use r_reference::{Versions, reference as load_reference};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    lalonde: Lalonde,
    sim: Sim,
    results: Vec<Result>,
}

#[derive(Deserialize)]
struct Lalonde {
    treat: Vec<f64>,
    re78: Vec<f64>,
    age: Vec<f64>,
    educ: Vec<f64>,
    married: Vec<f64>,
    nodegree: Vec<f64>,
    re74: Vec<f64>,
}

#[derive(Deserialize)]
struct Sim {
    treat: Vec<f64>,
    y: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    x3: Vec<f64>,
    x4: Vec<f64>,
    extra: Vec<f64>,
}

#[derive(Deserialize)]
struct Result {
    data: String,
    estimand: String,
    #[serde(rename = "M")]
    m: usize,
    bias: bool,
    var_calc: usize,
    weight: u8,
    z: bool,
    est: f64,
    est_noadj: f64,
    se: f64,
    se_sample: f64,
    se_cond: f64,
    se_standard: f64,
}

fn reference() -> Reference {
    load_reference("abadie_imbens.json")
}

fn data(r: &Reference, name: &str, with_z: bool) -> AbadieImbensData {
    if name == "lalonde" {
        let l = &r.lalonde;
        return AbadieImbensData::new(
            l.treat.iter().map(|t| *t > 0.5).collect(),
            l.re78.clone(),
            vec![
                l.age.clone(),
                l.educ.clone(),
                l.married.clone(),
                l.nodegree.clone(),
                l.re74.clone(),
            ],
        )
        .unwrap();
    }
    let s = &r.sim;
    let columns = vec![s.x1.clone(), s.x2.clone(), s.x3.clone(), s.x4.clone()];
    let mut z = columns.clone();
    z.push(s.extra.clone());
    let d = AbadieImbensData::new(
        s.treat.iter().map(|t| *t > 0.5).collect(),
        s.y.clone(),
        columns,
    )
    .unwrap();
    if with_z {
        d.with_bias_covariates(z).unwrap()
    } else {
        d
    }
}

#[test]
fn estimate_and_standard_errors_agree_with_match() {
    let r = reference();
    assert!(
        r.versions["matching"].starts_with("4.10"),
        "{}",
        r.versions["r"]
    );
    let mut worst = [0.0_f64; 4];
    let mut count = 0;
    for case in &r.results {
        let target = match case.estimand.as_str() {
            "ATT" => Estimand::Att,
            "ATE" => Estimand::Ate,
            _ => Estimand::Atc,
        };
        let spec = AbadieImbensSpec {
            target,
            matches: case.m,
            bias_adjust: case.bias,
            var_calc: case.var_calc,
            weight: if case.weight == 1 {
                DistanceWeight::Diagonal
            } else {
                DistanceWeight::Mahalanobis
            },
            ..AbadieImbensSpec::new()
        };
        let got = abadie_imbens(&data(&r, &case.data, case.z), &spec).unwrap();
        let label = format!(
            "{} {} M={} bias={} var={} weight={} z={}",
            case.data, case.estimand, case.m, case.bias, case.var_calc, case.weight, case.z
        );
        let (est_tol, se_tol): (f64, f64) = if case.bias && case.data == "lalonde" {
            (1e-6, 1e-6)
        } else {
            (1e-12, 1e-10)
        };
        let pairs = [
            ("est", got.estimate(), case.est, est_tol, 0),
            (
                "est_noadj",
                got.estimate_unadjusted(),
                case.est_noadj,
                1e-12,
                0,
            ),
            ("se", got.se(), case.se, se_tol, 1),
            ("se_sample", got.se_sample(), case.se_sample, se_tol, 2),
            (
                "se_cond",
                got.se_conditional(),
                case.se_cond,
                se_tol.max(1e-7),
                3,
            ),
            ("se_standard", got.se_standard(), case.se_standard, 1e-10, 1),
        ];
        for (name, ours, theirs, tol, slot) in pairs {
            let dev = (ours - theirs).abs() / (tol * theirs.abs().max(1e-300));
            // se.cond is the square root of a difference of two variances
            // that are equal up to rounding, about 1e-14 of their size, so
            // its error is about 1e-7 of se, and it is judged against se.
            let dev = if name == "se_cond" {
                (ours - theirs).abs() / (tol * case.se.abs())
            } else {
                dev
            };
            worst[slot] = worst[slot].max(dev);
            assert!(dev <= 1.0, "{label} {name}: {ours} against {theirs}");
        }
        count += 1;
    }
    println!("{count} runs; worst ratios of deviation to tolerance: {worst:?}");
}

/// The table door gives the engine's estimate to the bit, with and without
/// the bias adjustment and with regressors that are not the matching
/// covariates, and its effect is the bias-adjusted estimate with the
/// population standard error.
#[test]
fn the_table_door_gives_the_engine_estimate() {
    use epistat_core::{Classify, Concept, Table};
    use epistat_linalg::design::Terms;
    use epistat_matching::abadie_imbens::AbadieImbens;

    let r = reference();
    let s = &r.sim;
    let treated: Vec<bool> = s.treat.iter().map(|t| *t > 0.5).collect();
    let table = Table::builder()
        .col("treat", &treated[..])
        .col("y", s.y.clone())
        .col("x1", s.x1.clone())
        .col("x2", s.x2.clone())
        .col("x3", s.x3.clone())
        .col("x4", s.x4.clone())
        .col("extra", s.extra.clone())
        .build()
        .expect("a table");
    let covariates = || {
        Terms::new()
            .numeric("x1")
            .numeric("x2")
            .numeric("x3")
            .numeric("x4")
    };
    for (estimand, bias, with_z) in [
        (Estimand::Att, false, false),
        (Estimand::Ate, true, false),
        (Estimand::Atc, true, true),
    ] {
        let mut door = AbadieImbens::new(estimand)
            .treatment("treat")
            .outcome("y")
            .terms(covariates())
            .ratio(3)
            .bias_adjust(bias)
            .var_calc(2);
        if with_z {
            door = door.bias_terms(covariates().numeric("extra"));
        }
        let fit = door.fit(&table).expect("a fit");
        let engine = abadie_imbens(
            &data(&r, "sim", with_z),
            &AbadieImbensSpec {
                target: estimand,
                matches: 3,
                bias_adjust: bias,
                var_calc: 2,
                ..AbadieImbensSpec::new()
            },
        )
        .expect("an estimate");
        let label = format!("{estimand:?} bias {bias} z {with_z}");
        assert_eq!(fit.details(), &engine, "{label}");
        assert_eq!(fit.estimand(), estimand, "{label}");
        assert_eq!(
            fit.effect().estimate.to_bits(),
            engine.estimate().to_bits(),
            "{label}"
        );
        assert_eq!(
            fit.effect().se.map(f64::to_bits),
            Some(engine.se().to_bits()),
            "{label}"
        );
        if bias {
            assert_ne!(engine.estimate(), engine.estimate_unadjusted(), "{label}");
        } else {
            assert_eq!(
                engine.estimate().to_bits(),
                engine.estimate_unadjusted().to_bits(),
                "{label}"
            );
        }
    }

    let missing = AbadieImbens::new(Estimand::Att)
        .treatment("treat")
        .outcome("y")
        .terms(covariates().numeric("x5"))
        .fit(&table)
        .expect_err("no column x5")
        .into_error();
    assert_eq!(missing.code(), Concept::NoColumn, "{missing:?}");
    let no_outcome = AbadieImbens::new(Estimand::Att)
        .treatment("treat")
        .terms(covariates())
        .fit(&table)
        .expect_err("no outcome role")
        .into_error();
    assert!(
        matches!(
            no_outcome,
            epistat_matching::Error::Option {
                option: "outcome",
                ..
            }
        ),
        "{no_outcome:?}"
    );
}
