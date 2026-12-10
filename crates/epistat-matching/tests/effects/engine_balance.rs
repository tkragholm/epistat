//! A match run on the engine is balanced through the view its records came
//! from: `Matched::from_outcome_on` gives the balance the door gives for the
//! same pairs, and refuses a view whose treatments do not fit the pairs.

use epistat_core::Estimand;
use epistat_matching::engine::TreatmentData;
use epistat_matching::treatment::{self, Distance, Mahalanobis, Method, Nearest, Options};
use epistat_matching::{BalanceOptions, Error, Matched};

struct Data {
    ids: Vec<String>,
    treated: Vec<bool>,
    age: Vec<f64>,
    sex: Vec<&'static str>,
}

fn data() -> Data {
    let n = 60_u32;
    Data {
        ids: (0..n).map(|i| format!("u{i:02}")).collect(),
        treated: (0..n).map(|i| i % 3 == 0).collect(),
        age: (0..n).map(|i| f64::from((i * 29) % 47) + 20.0).collect(),
        sex: (0..n).map(|i| if i % 2 == 0 { "f" } else { "m" }).collect(),
    }
}

fn view(d: &Data) -> TreatmentData {
    TreatmentData::builder(&d.ids, &d.treated)
        .numeric("age", &d.age[..])
        .categorical("sex", &d.sex[..])
        .build()
        .expect("a valid view")
}

fn same_balance(options: &Options) {
    let d = data();
    let data = view(&d);
    let door = treatment::match_groups(&data, options).expect("a match");
    let outcome = door.to_outcome(0, &d.ids).unwrap().expect("one pass");
    let engine = Matched::from_outcome_on(&outcome, &data).expect("the same view");
    assert_eq!(engine.focal_role(), door.focal_role());
    // The door's score is not part of an engine outcome.
    let (a, b) = (door.unit_table(), engine.unit_table());
    assert_eq!(
        (
            a.row(),
            a.role(),
            a.set(),
            a.weight(),
            a.weight_normalized()
        ),
        (
            b.row(),
            b.role(),
            b.set(),
            b.weight(),
            b.weight_normalized()
        )
    );
    let balance = BalanceOptions {
        distance: false,
        ..BalanceOptions::default()
    };
    let (a, b) = (
        door.balance_data(&data, &balance).unwrap(),
        engine.balance_data(&data, &balance).unwrap(),
    );
    assert_eq!(a.rows(), b.rows());
}

#[test]
fn an_engine_outcome_has_the_balance_of_the_door() {
    same_balance(&Options {
        distance: Distance::Mahalanobis(Mahalanobis::default()),
        ..Options::new(Estimand::Att)
    });
    same_balance(&Options {
        method: Method::Nearest(Nearest::new().ratio(2).replace(true)),
        ..Options::new(Estimand::Att)
    });
    same_balance(&Options {
        estimand: Estimand::Atc,
        method: Method::Nearest(Nearest::new().replace(true)),
        ..Options::new(Estimand::Att)
    });
}

#[test]
fn a_view_whose_treatments_do_not_fit_the_pairs_is_refused() {
    let d = data();
    let door = treatment::match_groups(&view(&d), &Options::new(Estimand::Att)).unwrap();
    let outcome = door.to_outcome(0, &d.ids).unwrap().expect("one pass");
    let mut flipped = d.treated.clone();
    flipped[0] = !flipped[0];
    let other = TreatmentData::builder(&d.ids, &flipped)
        .numeric("age", &d.age[..])
        .build()
        .unwrap();
    assert!(matches!(
        Matched::from_outcome_on(&outcome, &other),
        Err(Error::DataMismatch { .. })
    ));
    // Without the bridge the engine's result has no data to balance.
    let bare = Matched::from_outcome(&outcome, &d.ids).unwrap();
    assert!(matches!(
        bare.balance_data(&view(&d), &BalanceOptions::default()),
        Err(Error::DataMismatch { .. })
    ));
}
