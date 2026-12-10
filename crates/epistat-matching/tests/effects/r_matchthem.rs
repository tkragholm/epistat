//! Matching after multiple imputation and the pooled effect, checked against
//! R 4.6's `MatchThem` 1.2.1 and `mice` 3.19.0.
//!
//! The reference is `tests/data/matchthem.json`, written by
//! `tests/data/matchthem.R`. It holds five data sets that `mice()` imputed
//! from `lalonde` with values removed at random from age, educ, re74, re75 and
//! re78, and for the approaches `within` and `across` of `matchthem()` the
//! control matched to each treated row in every data set, the distance the
//! matching used, the coefficient of the treatment in `lm(re78 ~ treat)` on the
//! matched rows with its cluster-robust variance by subclass, and
//! `mice::pool.scalar()` of the five.
//!
//! The crate matches the same five data sets from the covariates through the
//! door, within each set or across them on the averaged score as
//! `pooled_from_matched` describes, and must give the same pairs in every
//! data set and approach. The propensity scores agree with R's to about 1e-13 (see
//! `r_propensity.rs`) and the averaged scores to the same, so a pair would
//! differ only where two controls lie that close to each other, which the
//! continuous scores do not. The scores are compared at 1e-11 absolute, a
//! hundred times that, and the effects at 1e-9 relative as in `r_effects.rs`,
//! where the linear fit solves the normal equations and R a QR
//! decomposition. The pooled quantities add a few operations on those and
//! are compared at 1e-9.
//!
//! The pooled estimate is also compared with the coefficient that
//! `MatchThem`'s own `with()` and `pool()` return. Its model-based standard
//! error is not compared: the crate pools the cluster-robust one.
use crate::codes;
use crate::r_reference;
use epistat_core::Estimand;

use epistat_matching::effects::{Clustering, EffectEstimates, EffectSpec, OutcomeModel, UnitData};
use epistat_matching::engine::TreatmentData;
use epistat_matching::imputation::{CompleteDataDf, pool_effects, pooled_from_matched};
use epistat_matching::treatment::{self, Distance, Options};
use epistat_matching::{Error, Matched};

use epistat_testkit::Tolerance;
use r_reference::{Versions, assert_r_version, reference as load_reference};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Deserialize)]
struct Reference {
    versions: Versions,
    data: Vec<BTreeMap<String, Vec<f64>>>,
    approaches: Vec<Approach>,
}

#[derive(Deserialize)]
struct Approach {
    #[serde(rename = "approach")]
    name: String,
    sets: Vec<RSet>,
    pooled: RPooled,
    matchthem_estimate: f64,
}

#[derive(Deserialize)]
struct RSet {
    treated: Vec<usize>,
    control: Vec<usize>,
    distance: Vec<f64>,
    estimate: f64,
    variance: f64,
}

#[derive(Deserialize)]
struct RPooled {
    qbar: f64,
    ubar: f64,
    b: f64,
    t: f64,
    df: f64,
    fmi: f64,
    r: f64,
}

fn reference() -> Reference {
    load_reference("matchthem.json")
}

const COVARIATES: [&str; 6] = ["age", "educ", "married", "nodegree", "re74", "re75"];

/// One imputed data set as a view of its rows, labelled so that their text
/// order is their row order, with the covariates and, when given, a score.
fn view(data: &BTreeMap<String, Vec<f64>>, score: Option<&[f64]>) -> TreatmentData {
    let n = data["treat"].len();
    let labels: Vec<String> = (0..n).map(|row| format!("{row:04}")).collect();
    let treated: Vec<bool> = data["treat"].iter().map(|t| *t > 0.5).collect();
    let mut builder = TreatmentData::builder(&labels, &treated);
    for name in COVARIATES {
        builder = builder.numeric(name, &data[name][..]);
    }
    if let Some(score) = score {
        builder = builder.numeric("score", score);
    }
    builder.build().expect("a valid view")
}

/// The options of `matchit()` 1:1 nearest on a logistic propensity score
/// from the covariates.
fn on_propensity() -> Options {
    Options {
        covariates: treatment::Covariates::Named(
            COVARIATES.iter().map(|name| (*name).to_string()).collect(),
        ),
        ..Options::new(Estimand::Att)
    }
}

/// The match of every data set and the score each was matched on: within
/// each set on its own propensity score, or across the sets on the mean of
/// the sets' scores.
fn match_sets(data: &[BTreeMap<String, Vec<f64>>], across: bool) -> Vec<(Matched, Vec<f64>)> {
    let within: Vec<Matched> = data
        .iter()
        .map(|d| treatment::match_groups(&view(d, None), &on_propensity()).unwrap())
        .collect();
    let score = |m: &Matched| m.distance().expect("a score").to_vec();
    if !across {
        return within
            .into_iter()
            .map(|m| {
                let s = score(&m);
                (m, s)
            })
            .collect();
    }
    let n = data[0]["treat"].len();
    let mut mean = vec![0.0; n];
    for m in &within {
        for (sum, value) in mean.iter_mut().zip(score(m)) {
            *sum += value;
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "five sets")]
    let sets = within.len() as f64;
    for value in &mut mean {
        *value /= sets;
    }
    let options = Options {
        distance: Distance::Score {
            column: "score".to_string(),
        },
        ..on_propensity()
    };
    data.iter()
        .map(|d| {
            let matched = treatment::match_groups(&view(d, Some(&mean)), &options).unwrap();
            (matched, mean.clone())
        })
        .collect()
}

/// 1e-9 relative to the reference, and absolute below 1e-300.
const RESULTS: Tolerance = Tolerance::exact().rel(1e-9).abs(1e-9 * 1e-300);

#[test]
fn reference_was_made_by_the_documented_versions() {
    let r = reference();
    assert_r_version(&r.versions["r"]);
    assert_eq!(r.versions["MatchThem"], "1.2.1");
    assert_eq!(r.versions["mice"], "3.19.0");
}

#[test]
fn matches_and_pooled_effects_agree_with_matchthem() {
    let r = reference();
    let units: Vec<UnitData> = r
        .data
        .iter()
        .map(|d| {
            let ids = (1..=d["treat"].len()).map(codes::number).collect();
            let treated = d["treat"].iter().map(|t| *t > 0.5).collect();
            UnitData::new(ids, treated, d["re78"].clone()).unwrap()
        })
        .collect();
    let mut spec = EffectSpec::new(OutcomeModel::Linear, Estimand::Att);
    spec.clustering = Clustering::Pair;

    for reference in &r.approaches {
        let sets = match_sets(&r.data, reference.name != "within");
        let mut worst_score = 0.0_f64;
        for (i, ((ours, score), rs)) in sets.iter().zip(&reference.sets).enumerate() {
            let label = format!("{} set {i}", reference.name);
            let table = ours.pair_table().expect("pairs");
            let by_anchor: HashMap<usize, usize> = table
                .focal()
                .iter()
                .zip(table.control())
                .map(|(&t, &c)| (t as usize + 1, c as usize + 1))
                .collect();
            assert_eq!(by_anchor.len(), rs.treated.len(), "{label}: pairs");
            for (t, c) in rs.treated.iter().zip(&rs.control) {
                assert_eq!(by_anchor[t], *c, "{label}: control of {t}");
            }
            assert_eq!(score.len(), rs.distance.len(), "{label}: scores");
            for (got, want) in score.iter().zip(&rs.distance) {
                worst_score = worst_score.max((got - want).abs());
            }
        }
        assert!(
            worst_score < 1e-11,
            "{}: scores {worst_score:e}",
            reference.name
        );

        let matches: Vec<Matched> = sets.into_iter().map(|(m, _)| m).collect();
        let effects =
            pooled_from_matched(&matches, &units, &spec, CompleteDataDf::Residual).unwrap();
        for (i, (ours, rs)) in effects.per_set().iter().zip(&reference.sets).enumerate() {
            let se = ours.difference().se.unwrap();
            assert!(
                RESULTS.accepts(ours.difference().estimate, rs.estimate),
                "set {i} estimate {} vs {}",
                ours.difference().estimate,
                rs.estimate
            );
            assert!(
                RESULTS.accepts(se * se, rs.variance),
                "set {i} variance {} vs {}",
                se * se,
                rs.variance
            );
        }
        let p = effects.pooled().difference().expect("a pooled difference");
        let want = &reference.pooled;
        eprintln!(
            "{}: worst score deviation {worst_score:e}, pooled estimate {:e}, total variance {:e}, df {:e}",
            reference.name,
            (p.estimate() - want.qbar).abs() / want.qbar.abs(),
            (p.total() - want.t).abs() / want.t,
            (p.df().unwrap() - want.df).abs() / want.df
        );
        assert!(RESULTS.accepts(p.estimate(), want.qbar), "estimate");
        assert!(
            RESULTS.accepts(p.estimate(), reference.matchthem_estimate),
            "MatchThem"
        );
        assert!(RESULTS.accepts(p.within(), want.ubar), "within");
        assert!(RESULTS.accepts(p.between(), want.b), "between");
        assert!(RESULTS.accepts(p.total(), want.t), "total");
        assert!(
            RESULTS.accepts(p.df().unwrap(), want.df),
            "df {:?} vs {}",
            p.df(),
            want.df
        );
        assert!(RESULTS.accepts(p.fmi().unwrap(), want.fmi), "fmi");
        assert!(RESULTS.accepts(p.riv().unwrap(), want.r), "riv");
        assert!(p.between() > 0.0, "the sets differ in their outcomes");
        let rows_rule =
            pool_effects(effects.per_set(), CompleteDataDf::RowsLessCoefficients).unwrap();
        assert_eq!(
            &rows_rule,
            effects.pooled(),
            "the rules agree for many rows"
        );
        if reference.name == "within" {
            check_given_degrees_of_freedom(effects.per_set());
        }
    }
}

#[derive(Deserialize)]
struct DfReference {
    versions: Versions,
    cases: Vec<DfCase>,
}

#[derive(Deserialize)]
struct DfCase {
    dfcom: serde_json::Value,
    df: f64,
    t: f64,
    fmi: f64,
}

/// The pooled difference under a given complete-data degrees of freedom against
/// `mice::pool.scalar()` with `n` set to `dfcom + 2`, finite and infinite.
fn check_given_degrees_of_freedom(per_set: &[EffectEstimates]) {
    let r: DfReference = load_reference("matchthem_df.json");
    assert_eq!(r.versions["mice"], "3.19.0");
    for case in &r.cases {
        let dfcom = match &case.dfcom {
            serde_json::Value::String(text) => {
                assert_eq!(text, "Inf");
                None
            }
            number => number.as_f64(),
        };
        let pooled = pool_effects(per_set, CompleteDataDf::Given(dfcom)).unwrap();
        assert_eq!(pooled.complete_data_df(), dfcom);
        let p = pooled.difference().unwrap();
        assert!(RESULTS.accepts(p.total(), case.t), "total {dfcom:?}");
        assert!(RESULTS.accepts(p.df().unwrap(), case.df), "df {dfcom:?}");
        assert!(RESULTS.accepts(p.fmi().unwrap(), case.fmi), "fmi {dfcom:?}");
    }
}

#[test]
fn input_errors_are_reported() {
    let r = reference();
    let sets = match_sets(&r.data[..2], false);
    let matches: Vec<Matched> = sets.into_iter().map(|(m, _)| m).collect();
    let units: Vec<UnitData> = r.data[..2]
        .iter()
        .map(|d| {
            let ids = (1..=d["treat"].len()).map(codes::number).collect();
            let treated = d["treat"].iter().map(|t| *t > 0.5).collect();
            UnitData::new(ids, treated, d["re78"].clone()).unwrap()
        })
        .collect();
    let spec = EffectSpec::new(OutcomeModel::Linear, Estimand::Att);
    assert!(matches!(
        pooled_from_matched(&matches[..1], &units[..1], &spec, CompleteDataDf::Residual),
        Err(Error::TooFewSets { found: 1 })
    ));
    // The unit data of one set fewer than the matches.
    assert!(matches!(
        pooled_from_matched(&matches, &units[..1], &spec, CompleteDataDf::Residual),
        Err(Error::Input(_))
    ));
}
