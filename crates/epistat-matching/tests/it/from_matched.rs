//! The door's result reaches the effect estimates, the sensitivity sets and
//! the pooling after imputation through the `from_matched` constructors, and
//! each gives what the engine's tables gave for the same match.
#![expect(
    deprecated,
    reason = "the tests compare the door's constructors with the deprecated tables"
)]

use epistat_matching::effects::{
    EffectSpec, MatchedSample, OutcomeModel, UnitData, estimate_effects,
};
use epistat_matching::imputation::{CompleteDataDf, pool_effects, pooled_from_matched};
use epistat_matching::output::{MatchDataOptions, Units, get_matches, match_data};
use epistat_matching::sensitivity::{self, matched_sets_from};
use epistat_matching::treatment::{self, Method, Nearest, Options};
use epistat_matching::{Error, Matched, TreatmentData};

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
        method: Method::Nearest(Nearest {
            ratio: 2,
            replace,
            ..Nearest::default()
        }),
        ..Options::default()
    };
    treatment::match_groups(&view(d), &options).expect("a match")
}

fn units(d: &Data) -> UnitData {
    UnitData::new(d.ids.clone(), d.treated.clone(), d.y.clone())
        .and_then(|u| u.with_covariate("x", d.x.clone()))
        .expect("valid units")
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 1e-12 * a.abs().max(1.0), "{a} against {b}");
}

#[test]
fn the_sample_of_a_match_without_replacement_is_that_of_match_data() {
    let d = data(1.0);
    let m = matched(&d, false);
    let spec = EffectSpec::new(OutcomeModel::Linear);
    let door =
        estimate_effects(&MatchedSample::from_matched(&m, &units(&d)).unwrap(), &spec).unwrap();

    let outcome = m.to_outcome(0, &d.labels).unwrap().expect("one pass");
    let old_units = Units::new(d.ids.clone(), d.treated.clone()).unwrap();
    let table = match_data(&outcome, &old_units, MatchDataOptions::default()).unwrap();
    let old = estimate_effects(
        &MatchedSample::from_match_data(&table, &units(&d)).unwrap(),
        &spec,
    )
    .unwrap();
    close(door.difference.estimate, old.difference.estimate);
    close(door.difference.se.unwrap(), old.difference.se.unwrap());
}

#[test]
fn the_sample_of_a_match_with_replacement_is_that_of_get_matches() {
    let d = data(1.0);
    let m = matched(&d, true);
    assert!(m.replacement());
    let sample = MatchedSample::from_matched(&m, &units(&d)).unwrap();
    assert_eq!(sample.len(), m.long_table().len());

    let outcome = m.to_outcome(0, &d.labels).unwrap().expect("one pass");
    let old_units = Units::new(d.ids.clone(), d.treated.clone()).unwrap();
    let long = get_matches(&outcome, &old_units, false).unwrap();
    let spec = EffectSpec::new(OutcomeModel::Linear);
    let door = estimate_effects(&sample, &spec).unwrap();
    let old = estimate_effects(
        &MatchedSample::from_long_matches(&long, &units(&d)).unwrap(),
        &spec,
    )
    .unwrap();
    close(door.difference.estimate, old.difference.estimate);
    close(door.difference.se.unwrap(), old.difference.se.unwrap());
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
        ..Options::default()
    };
    let m = treatment::match_groups(&view(&d), &options).unwrap();
    let door = matched_sets_from(&m, &d.y).unwrap();

    let outcome = m.to_outcome(0, &d.labels).unwrap().expect("one pass");
    let old_units = Units::new(d.ids.clone(), d.treated.clone()).unwrap();
    let long = get_matches(&outcome, &old_units, false).unwrap();
    let old = sensitivity::matched_sets(&long, &units(&d)).unwrap();
    // The door numbers the sets in the order made, the long table in the
    // order of the units: the same sets in another order.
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
    let spec = EffectSpec::new(OutcomeModel::Linear);
    let pooled = pooled_from_matched(&matches, &data, &spec, CompleteDataDf::Residual).unwrap();
    let per_set: Vec<_> = matches
        .iter()
        .zip(&data)
        .map(|(m, u)| estimate_effects(&MatchedSample::from_matched(m, u).unwrap(), &spec).unwrap())
        .collect();
    assert_eq!(pooled.per_set, per_set);
    assert_eq!(
        pooled.pooled,
        pool_effects(&per_set, CompleteDataDf::Residual).unwrap()
    );
    assert!(matches!(
        pooled_from_matched(&matches[..1], &data[..1], &spec, CompleteDataDf::Residual),
        Err(Error::TooFewSets { found: 1 })
    ));
}
