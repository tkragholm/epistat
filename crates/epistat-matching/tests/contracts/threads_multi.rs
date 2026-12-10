//! Vector matching and matching after multiple imputation give bit-identical
//! output in rayon pools of 1, 2, 3, 4 and 8 threads.
//!
//! The vector match is on 600 simulated units in three groups. The imputation
//! match is the door within each of the five data sets of
//! `tests/data/matchthem.json` and across them on the averaged score, with
//! the pooled effect.

use crate::codes;
use codes::code;
use epistat_core::Estimand;

use epistat_core::Day;
use epistat_kernels::math;
use epistat_matching::Matched;
use epistat_matching::effects::{EffectSpec, OutcomeModel, UnitData};
use epistat_matching::engine::{BalanceRecord, CovariateValue, TreatmentData};
use epistat_matching::imputation::{CompleteDataDf, pooled_from_matched};
use epistat_matching::multigroup::{VectorMatchSpec, vector_match};
use epistat_matching::treatment::{self, Covariates, Distance, Options};
use epistat_testkit::{POOLS, assert_same_on_pools, load_json};
use std::collections::BTreeMap;

fn units(n: usize) -> (Vec<BalanceRecord>, Vec<usize>) {
    let birth = Day::civil(2010, 1, 1).unwrap();
    let mut state = 12345_u64;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut records = Vec::new();
    let mut groups = Vec::new();
    for i in 0..n {
        let (a, b) = (next() * 2.0 - 1.0, next() * 2.0 - 1.0);
        let w1 = math::exp(0.8 * a);
        let w2 = math::exp(0.8 * b - 0.4 * a);
        let draw = next() * (1.0 + w1 + w2);
        let group = if draw < 1.0 {
            0
        } else if draw < 1.0 + w1 {
            1
        } else {
            2
        };
        let mut record = BalanceRecord::new(code(&format!("u{i}")), birth);
        record
            .covariates
            .insert("a".to_string(), CovariateValue::Numeric(a));
        record
            .covariates
            .insert("b".to_string(), CovariateValue::Numeric(b));
        records.push(record);
        groups.push(group);
    }
    (records, groups)
}

#[test]
fn vector_matching_does_not_depend_on_the_number_of_threads() {
    let (records, groups) = units(600);
    assert_same_on_pools(&POOLS, || {
        let out = vector_match(&records, &groups, 3, &VectorMatchSpec::new(0, 3)).unwrap();
        let mut values = out.gps().probabilities().to_vec();
        for comparison in out.comparisons() {
            for pair in comparison.outcome().pairs() {
                values.push(f64::from(pair.case_id));
                values.push(f64::from(pair.control_id));
            }
        }
        values
    });
}

const COVARIATES: [&str; 6] = ["age", "educ", "married", "nodegree", "re74", "re75"];

/// The imputed data sets of `matchthem.json`.
fn matchthem_data() -> Vec<BTreeMap<String, Vec<f64>>> {
    #[derive(serde::Deserialize)]
    struct File {
        data: Vec<BTreeMap<String, Vec<f64>>>,
    }
    let file: File = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/matchthem.json"
    ));
    file.data
}

/// One data set as a view, labelled in row order, with a score when given.
fn view(data: &BTreeMap<String, Vec<f64>>, score: Option<&[f64]>) -> TreatmentData {
    let labels: Vec<String> = (0..data["treat"].len())
        .map(|row| format!("{row:04}"))
        .collect();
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

/// The match of every set within it, or across the sets on the mean score.
fn match_sets(data: &[BTreeMap<String, Vec<f64>>], across: bool) -> Vec<Matched> {
    let options = Options {
        covariates: Covariates::Named(COVARIATES.iter().map(|name| (*name).to_string()).collect()),
        ..Options::new(Estimand::Att)
    };
    let within: Vec<Matched> = data
        .iter()
        .map(|d| treatment::match_groups(&view(d, None), &options).unwrap())
        .collect();
    if !across {
        return within;
    }
    let mut mean = vec![0.0; data[0]["treat"].len()];
    for m in &within {
        for (sum, value) in mean.iter_mut().zip(m.distance().expect("a score")) {
            *sum += value;
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "five sets")]
    let sets = within.len() as f64;
    for value in &mut mean {
        *value /= sets;
    }
    let on_score = Options {
        distance: Distance::Score {
            column: "score".to_string(),
        },
        ..options
    };
    data.iter()
        .map(|d| treatment::match_groups(&view(d, Some(&mean)), &on_score).unwrap())
        .collect()
}

#[test]
fn imputation_matching_does_not_depend_on_the_number_of_threads() {
    let data = matchthem_data();
    let outcomes: Vec<UnitData> = data
        .iter()
        .map(|d| {
            UnitData::new(
                (1..=d["treat"].len()).map(codes::number).collect(),
                d["treat"].iter().map(|t| *t > 0.5).collect(),
                d["re78"].clone(),
            )
            .unwrap()
        })
        .collect();
    for across in [false, true] {
        assert_same_on_pools(&POOLS, || {
            let matches = match_sets(&data, across);
            let effects = pooled_from_matched(
                &matches,
                &outcomes,
                &EffectSpec::new(OutcomeModel::Linear, Estimand::Att),
                CompleteDataDf::Residual,
            )
            .unwrap();
            let p = effects.pooled().difference().unwrap();
            let mut values = vec![
                p.estimate(),
                p.within(),
                p.between(),
                p.total(),
                p.df().unwrap(),
            ];
            for set in &matches {
                let table = set.pair_table().expect("pairs");
                for (focal, control) in table.focal().iter().zip(table.control()) {
                    values.push(f64::from(*focal));
                    values.push(f64::from(*control));
                }
            }
            values
        });
    }
}
