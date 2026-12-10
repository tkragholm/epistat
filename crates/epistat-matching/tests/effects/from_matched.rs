//! The door's result reaches the effect estimates, the sensitivity sets and
//! the pooling after imputation through the `from_matched` constructors, and
//! each gives what a sample or a set built by hand from the match's unit or
//! long table gives.

use epistat_core::Estimand;
use epistat_matching::effects::{
    EffectSpec, MatchedSample, OutcomeModel, UnitData, estimate_effects,
};
use epistat_matching::engine::TreatmentData;
use epistat_matching::imputation::{CompleteDataDf, pool_effects, pooled_from_matched};
use epistat_matching::sensitivity::{self, matched_sets_from};
use epistat_matching::treatment::{self, Method, Nearest, Options};
use epistat_matching::{Error, MatchRole, Matched};

struct Data {
    /// The ids, zero-padded so that their text order is their row order.
    labels: Vec<String>,
    /// The code of each id, its position in that order.
    ids: Vec<u32>,
    treated: Vec<bool>,
    x: Vec<f64>,
    y: Vec<f64>,
}

/// 30 treated units and 90 controls with one covariate and an outcome.
fn data(shift: f64) -> Data {
    let n = 120_u32;
    let labels = (0..n).map(|i| format!("u{i:03}")).collect();
    let ids = (0..n).collect();
    let treated: Vec<bool> = (0..n).map(|i| i % 4 == 0).collect();
    let x: Vec<f64> = (0..n).map(|i| f64::from((i * 37) % 101) / 10.0).collect();
    let y = treated
        .iter()
        .zip(&x)
        .zip(0_u32..)
        .map(|((t, x), i)| {
            2.0 * f64::from(u8::from(*t)) + 0.5 * x + shift + f64::from(i % 7) / 10.0
        })
        .collect();
    Data {
        labels,
        ids,
        treated,
        x,
        y,
    }
}

fn view(d: &Data) -> TreatmentData {
    TreatmentData::builder(&d.labels, &d.treated)
        .numeric("x", &d.x[..])
        .build()
        .expect("a valid view")
}

fn matched(d: &Data, replace: bool) -> Matched {
    let options = Options {
        method: Method::Nearest(Nearest::new().ratio(2).replace(replace)),
        ..Options::new(Estimand::Att)
    };
    treatment::match_groups(&view(d), &options).expect("a match")
}

fn units(d: &Data) -> UnitData {
    UnitData::new(d.ids.clone(), d.treated.clone(), d.y.clone())
        .and_then(|u| u.with_covariate("x", d.x.clone()))
        .expect("valid units")
}

/// The sample of a match without replacement, built from its unit table:
/// one row per unit with its normalised weight and its set as the pair.
fn sample_of_unit_table(m: &Matched, d: &Data) -> MatchedSample {
    let table = m.unit_table();
    let rows: Vec<usize> = table.row().iter().map(|&row| row as usize).collect();
    MatchedSample::new(
        table
            .role()
            .iter()
            .map(|role| *role == MatchRole::Treated)
            .collect(),
        table.weight_normalized().to_vec(),
        rows.iter().map(|&row| d.y[row]).collect(),
        vec![rows.iter().map(|&row| d.x[row]).collect()],
        table
            .set()
            .iter()
            .map(|set| set.map(|set| set as usize))
            .collect(),
        rows,
    )
    .expect("a valid sample")
}

/// The sample of a match with replacement, built from its long table: one
/// row per unit and set, with the set as the pair.
fn sample_of_long_table(m: &Matched, d: &Data) -> MatchedSample {
    let table = m.long_table();
    let rows: Vec<usize> = table.row().iter().map(|&row| row as usize).collect();
    MatchedSample::new(
        table
            .role()
            .iter()
            .map(|role| *role == MatchRole::Treated)
            .collect(),
        table.weight().to_vec(),
        rows.iter().map(|&row| d.y[row]).collect(),
        vec![rows.iter().map(|&row| d.x[row]).collect()],
        table.set().iter().map(|&set| Some(set as usize)).collect(),
        rows,
    )
    .expect("a valid sample")
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "{a} against {b}");
}

#[test]
fn the_sample_of_a_match_without_replacement_is_that_of_its_unit_table() {
    let d = data(1.0);
    let m = matched(&d, false);
    assert!(!m.replacement());
    let spec = EffectSpec::new(OutcomeModel::Linear, Estimand::Att);
    let door =
        estimate_effects(&MatchedSample::from_matched(&m, &units(&d)).unwrap(), &spec).unwrap();
    let by_hand = estimate_effects(&sample_of_unit_table(&m, &d), &spec).unwrap();
    close(door.difference().estimate, by_hand.difference().estimate);
    close(
        door.difference().se.unwrap(),
        by_hand.difference().se.unwrap(),
    );
}

#[test]
fn the_sample_of_a_match_with_replacement_is_that_of_its_long_table() {
    let d = data(1.0);
    let m = matched(&d, true);
    assert!(m.replacement());
    let sample = MatchedSample::from_matched(&m, &units(&d)).unwrap();
    assert_eq!(sample.len(), m.long_table().len());
    let spec = EffectSpec::new(OutcomeModel::Linear, Estimand::Att);
    let door = estimate_effects(&sample, &spec).unwrap();
    let by_hand = estimate_effects(&sample_of_long_table(&m, &d), &spec).unwrap();
    close(door.difference().estimate, by_hand.difference().estimate);
    close(
        door.difference().se.unwrap(),
        by_hand.difference().se.unwrap(),
    );
}

#[test]
fn unit_data_that_are_not_those_matched_are_refused() {
    let d = data(1.0);
    let m = matched(&d, false);
    let mut flipped = d.treated.clone();
    flipped[0] = !flipped[0];
    let wrong = UnitData::new(d.ids.clone(), flipped, d.y.clone()).unwrap();
    assert!(matches!(
        MatchedSample::from_matched(&m, &wrong),
        Err(Error::DataMismatch { .. })
    ));
    let short = UnitData::new(
        d.ids[..10].to_vec(),
        d.treated[..10].to_vec(),
        d.y[..10].to_vec(),
    )
    .unwrap();
    assert!(matches!(
        MatchedSample::from_matched(&m, &short),
        Err(Error::DataMismatch { .. })
    ));
}

#[test]
fn the_sets_of_a_match_are_those_of_its_long_table() {
    let d = data(1.0);
    let options = Options {
        method: Method::Nearest(Nearest::default()),
        ..Options::new(Estimand::Att)
    };
    let m = treatment::match_groups(&view(&d), &options).unwrap();
    let door = matched_sets_from(&m, &d.y).unwrap();

    // The sets from the long table: the treated unit of each set with the
    // outcomes of its controls.
    let long = m.long_table();
    let mut by_set: std::collections::BTreeMap<u32, sensitivity::MatchedSet> =
        std::collections::BTreeMap::new();
    for i in 0..long.len() {
        let y = d.y[long.row()[i] as usize];
        let set = by_set
            .entry(long.set()[i])
            .or_insert_with(|| sensitivity::MatchedSet {
                treated: f64::NAN,
                controls: Vec::new(),
            });
        if long.role()[i] == MatchRole::Treated {
            set.treated = y;
        } else {
            set.controls.push(y);
        }
    }
    let old: Vec<sensitivity::MatchedSet> = by_set.into_values().collect();
    assert!(old.iter().all(|set| set.treated.is_finite()));
    // The door numbers the sets in the order made, the long table here in
    // the order of the sets: the same sets, compared in one order.
    let sorted = |mut sets: Vec<sensitivity::MatchedSet>| {
        sets.sort_by(|a, b| a.treated.total_cmp(&b.treated));
        sets
    };
    assert_eq!(sorted(door), sorted(old));

    // With replacement a control is in more than one set.
    assert!(matches!(
        matched_sets_from(&matched(&d, true), &d.y),
        Err(Error::ReusedUnit { .. })
    ));
    assert!(matches!(
        matched_sets_from(&m, &d.y[..3]),
        Err(Error::Input(_))
    ));
}

#[test]
fn the_pooled_effects_of_the_door_are_those_of_each_set_pooled() {
    let sets = [data(1.0), data(1.3), data(0.8)];
    let matches: Vec<Matched> = sets.iter().map(|d| matched(d, false)).collect();
    let data: Vec<UnitData> = sets.iter().map(units).collect();
    let spec = EffectSpec::new(OutcomeModel::Linear, Estimand::Att);
    let pooled = pooled_from_matched(&matches, &data, &spec, CompleteDataDf::Residual).unwrap();
    let per_set: Vec<_> = matches
        .iter()
        .zip(&data)
        .map(|(m, u)| estimate_effects(&MatchedSample::from_matched(m, u).unwrap(), &spec).unwrap())
        .collect();
    assert_eq!(pooled.per_set(), per_set);
    assert_eq!(
        pooled.pooled(),
        &pool_effects(&per_set, CompleteDataDf::Residual).unwrap()
    );
    assert!(matches!(
        pooled_from_matched(&matches[..1], &data[..1], &spec, CompleteDataDf::Residual),
        Err(Error::TooFewSets { found: 1 })
    ));
}
