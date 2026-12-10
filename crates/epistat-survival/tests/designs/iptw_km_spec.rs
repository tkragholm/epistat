//! The `IptwKm` specification against the engine it binds: one row per
//! person, follow-up split into periods with the person in the `id` column,
//! censoring weights from a Kaplan-Meier curve of censoring in each arm, and
//! curves that start at time 0 when every horizon is later.
//!
//! The engine route is given the same rows, weights and groups, so the
//! specification agrees with it to the bit. Split follow-up gives the curve of
//! one row per person with its sums of weights added in another order: the
//! curve, a product of `m` factors `1 - d/Y`, agrees to `4 (n + m) eps`
//! relative and the standard error, a sum over the `n` persons of squares, to
//! `64 (n + m) eps` relative, as in `r_weighting_km.rs`.

#![expect(
    clippy::cast_precision_loss,
    reason = "the counts of rows and periods are a few thousand at most"
)]

use epistat_core::{InputError, Table};
use epistat_glm::propensity::{Propensity, PropensityWeights};
use epistat_kernels::math;
use epistat_rng::Stream;
use epistat_survival::aipw::CensoringModel;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::weighting::ipcw::{CensoringModel as HazardModel, IpcwOptions};
use epistat_survival::engine::weighting::km::{KmOptions, estimate};
use epistat_survival::weighting::km::WeightedKm;
use epistat_survival::weighting::{IptwKm, OutcomeCensoring, OutcomeWeights, WeightAt};
use epistat_survival::{Error, Surv};

const EPS: f64 = f64::EPSILON;
const HORIZONS: [f64; 4] = [1.5, 3.0, 4.5, 6.0];

/// One row per person: a covariate, the arm it makes likelier, the exit
/// time on a grid of tenths, and the status, 0 for censoring.
struct Persons {
    id: Vec<i64>,
    x: Vec<f64>,
    arm: Vec<i64>,
    time: Vec<f64>,
    status: Vec<i64>,
}

fn persons() -> Persons {
    let mut rng = Stream::seeded(epistat_core::Seed(20_261_210));
    let n = 240;
    let mut p = Persons {
        id: Vec::new(),
        x: Vec::new(),
        arm: Vec::new(),
        time: Vec::new(),
        status: Vec::new(),
    };
    for i in 0..n {
        let x = 2.0 * rng.uniform() - 1.0;
        let arm = i64::from(rng.uniform() < math::expit(0.8 * x));
        let event = rng.exp1() * 4.0 / math::exp(1.0 + 0.3 * arm as f64 + 0.4 * x);
        let censoring = rng.exp1() * 9.0;
        let time = (event.min(censoring).min(8.0) * 10.0).ceil() / 10.0;
        p.id.push(1000 + i);
        p.x.push(x);
        p.arm.push(arm);
        p.time.push(time);
        p.status.push(i64::from(event <= censoring && event <= 8.0));
    }
    p
}

fn person_table(p: &Persons) -> Table<'static> {
    Table::builder()
        .col("id", p.id.clone())
        .col("x", p.x.clone())
        .col("arm", p.arm.clone())
        .col("time", p.time.clone())
        .col("status", p.status.clone())
        .build()
        .unwrap()
}

fn weights(p: &Persons) -> PropensityWeights {
    Propensity::new()
        .treatment("arm")
        .terms("x")
        .fit(&person_table(p))
        .unwrap()
}

/// The follow-up of every person split at the whole times, the status on
/// the last piece; `person` is the position of each piece's person.
struct Periods {
    id: Vec<i64>,
    person: Vec<u32>,
    arm: Vec<i64>,
    start: Vec<f64>,
    stop: Vec<f64>,
    status: Vec<i64>,
}

fn periods(p: &Persons) -> Periods {
    let mut s = Periods {
        id: Vec::new(),
        person: Vec::new(),
        arm: Vec::new(),
        start: Vec::new(),
        stop: Vec::new(),
        status: Vec::new(),
    };
    for i in 0..p.id.len() {
        let mut start = 0.0;
        while start < p.time[i] {
            let last = start + 1.0 >= p.time[i];
            let stop = if last { p.time[i] } else { start + 1.0 };
            s.id.push(p.id[i]);
            s.person.push(u32::try_from(i).unwrap());
            s.arm.push(p.arm[i]);
            s.start.push(start);
            s.stop.push(stop);
            s.status.push(if last { p.status[i] } else { 0 });
            start += 1.0;
        }
    }
    s
}

fn period_table(s: &Periods) -> Table<'static> {
    Table::builder()
        .col("id", s.id.clone())
        .col("arm", s.arm.clone())
        .col("start", s.start.clone())
        .col("stop", s.stop.clone())
        .col("status", s.status.clone())
        .build()
        .unwrap()
}

fn spec() -> IptwKm {
    IptwKm::new(Surv::right("time", "status"), HORIZONS).group("arm")
}

fn split_spec() -> IptwKm {
    IptwKm::new(Surv::right("stop", "status").entry("start"), HORIZONS)
        .group("arm")
        .id("id")
}

fn arms(arm: &[i64]) -> Vec<u32> {
    arm.iter().map(|&a| u32::try_from(a).unwrap()).collect()
}

fn ipcw_options() -> IpcwOptions {
    IpcwOptions::default()
}

/// The curves and standard errors of the specification and of the engine,
/// to the bit.
fn assert_same(spec: &epistat_survival::weighting::IptwKmFit, engine: &WeightedKm) {
    assert_eq!(spec.labels(), ["0", "1"]);
    let curves = spec.curves();
    assert_eq!(curves.groups(), engine.groups());
    assert_eq!(curves.times(), engine.times());
    for &g in engine.groups() {
        for t in 0..HORIZONS.len() {
            assert_eq!(
                curves.survival(g, t).map(f64::to_bits),
                engine.survival(g, t).map(f64::to_bits),
                "group {g} time {t}"
            );
            assert_eq!(
                curves.se(g, t).map(f64::to_bits),
                engine.se(g, t).map(f64::to_bits),
                "group {g} time {t}"
            );
        }
    }
}

#[test]
fn one_row_per_person_is_the_engine_on_the_same_rows() {
    let p = persons();
    let w = weights(&p);
    let fit = spec().fit(&person_table(&p), &w).unwrap();
    let arm = arms(&p.arm);
    let status: Vec<i32> = p
        .status
        .iter()
        .map(|&s| i32::try_from(s).unwrap())
        .collect();
    let data = SurvData::builder(&p.time, &status)
        .strata(&arm)
        .build()
        .unwrap();
    let engine = estimate(
        &data,
        &HORIZONS,
        &KmOptions::default(),
        &OutcomeWeights::iptw(&w, None),
    )
    .unwrap();
    assert_same(&fit, &engine);
}

/// Every horizon is after time 0, and each curve opens with survival 1 and
/// standard error 0 at time 0 before its rows at the horizons.
#[test]
fn every_series_opens_at_the_origin() {
    let p = persons();
    let fit = spec().fit(&person_table(&p), &weights(&p)).unwrap();
    let curve = fit.curve();
    let per_group = HORIZONS.len() + 1;
    assert_eq!(curve.groups(), ["0", "1"]);
    assert_eq!(curve.len(), 2 * per_group);
    for k in 0..2 {
        let rows = k * per_group..(k + 1) * per_group;
        let first = rows.start;
        assert_eq!(curve.time()[first], 0.0);
        assert_eq!(curve.estimate()[first], 1.0);
        assert_eq!(curve.se()[first], Some(0.0));
        assert_eq!(&curve.time()[first + 1..rows.end], HORIZONS);
        let g = fit.curves().groups()[k];
        for t in 0..HORIZONS.len() {
            assert_eq!(
                Some(curve.estimate()[first + 1 + t]),
                fit.curves().survival(g, t)
            );
            assert_eq!(curve.se()[first + 1 + t], fit.curves().se(g, t));
        }
    }
}

/// The censoring weights at each person's exit, $1 / G(T^-)$ from a
/// Kaplan-Meier curve of censoring in each arm, as the engine forms them.
#[test]
fn censoring_weights_by_arm_are_the_engine_s() {
    let p = persons();
    let w = weights(&p);
    let fit = spec()
        .censoring_model(CensoringModel::KaplanMeierByArm)
        .fit(&person_table(&p), &w)
        .unwrap();
    let arm = arms(&p.arm);
    let status: Vec<i32> = p
        .status
        .iter()
        .map(|&s| i32::try_from(s).unwrap())
        .collect();
    let data = SurvData::builder(&p.time, &status)
        .strata(&arm)
        .build()
        .unwrap();
    let options = ipcw_options();
    let weights = OutcomeWeights::iptw(&w, None).with_censoring(OutcomeCensoring::Hazard {
        model: HazardModel::KaplanMeier,
        options: &options,
        at: WeightAt::Stop,
    });
    let engine = estimate(&data, &HORIZONS, &KmOptions::default(), &weights).unwrap();
    assert_same(&fit, &engine);
    // The weights change the curves: some persons are censored before the
    // last horizon.
    let plain = spec().fit(&person_table(&p), &w).unwrap();
    assert_ne!(plain.curves().surv(), fit.curves().surv());
}

/// Split follow-up with each piece weighted by its person's propensity
/// weight is the curve of one row per person.
#[test]
fn split_follow_up_is_one_row_per_person() {
    let p = persons();
    let w = weights(&p);
    let s = periods(&p);
    let whole = spec().fit(&person_table(&p), &w).unwrap();
    let split = split_spec()
        .fit_periods(&period_table(&s), &person_table(&p), &w)
        .unwrap();
    assert_eq!(split.labels(), whole.labels());
    let n = p.id.len() as f64;
    let m = s.id.len() as f64;
    let (a, b) = (split.curves(), whole.curves());
    for &g in b.groups() {
        for t in 0..HORIZONS.len() {
            let (x, y) = (a.survival(g, t).unwrap(), b.survival(g, t).unwrap());
            assert!(
                (x - y).abs() <= 4.0 * (n + m) * EPS * y,
                "group {g} time {t}: {x} against {y}"
            );
            // The variance is undefined where the curve has reached 0.
            match (a.se(g, t), b.se(g, t)) {
                (Some(x), Some(y)) => assert!(
                    (x - y).abs() <= 64.0 * (n + m) * EPS * y,
                    "group {g} time {t}: se {x} against {y}"
                ),
                (x, y) => assert!(
                    x.is_none() && y.is_none() && a.survival(g, t) == Some(0.0),
                    "group {g} time {t}: se {x:?} against {y:?}"
                ),
            }
        }
    }
}

/// Under split follow-up a piece takes the censoring weight at its entry,
/// $1 / G(\text{start})$, with its person's propensity weight, as the
/// engine forms it.
#[test]
fn split_follow_up_takes_the_censoring_weight_at_entry() {
    let p = persons();
    let w = weights(&p);
    let s = periods(&p);
    let fit = split_spec()
        .censoring_model(CensoringModel::KaplanMeierByArm)
        .fit_periods(&period_table(&s), &person_table(&p), &w)
        .unwrap();
    let arm = arms(&s.arm);
    let status: Vec<i32> = s
        .status
        .iter()
        .map(|&v| i32::try_from(v).unwrap())
        .collect();
    let id: Vec<u32> = s.person.clone();
    let data = SurvData::builder(&s.stop, &status)
        .entry(&s.start)
        .strata(&arm)
        .id(&id)
        .build()
        .unwrap();
    let options = ipcw_options();
    let weights =
        OutcomeWeights::iptw(&w, Some(&s.person)).with_censoring(OutcomeCensoring::Hazard {
            model: HazardModel::KaplanMeier,
            options: &options,
            at: WeightAt::Start,
        });
    let engine = estimate(&data, &HORIZONS, &KmOptions::default(), &weights).unwrap();
    assert_same(&fit, &engine);
}

#[test]
fn an_id_belongs_to_split_follow_up() {
    let p = persons();
    let w = weights(&p);
    let error = spec().id("id").fit(&person_table(&p), &w).unwrap_err();
    assert!(
        matches!(error, Error::Unsupported { what: "id", .. }),
        "{error:?}"
    );
    let s = periods(&p);
    let error = spec()
        .fit_periods(&period_table(&s), &person_table(&p), &w)
        .unwrap_err();
    assert!(
        matches!(error, Error::Input(InputError::RoleNotSet { role: "id" })),
        "{error:?}"
    );
}

/// Each piece's id must be one of the persons the propensity model read,
/// and each of those persons must have an id of their own.
#[test]
fn ids_are_matched_to_the_persons() {
    let p = persons();
    let w = weights(&p);
    let mut s = periods(&p);
    s.id[3] = 7;
    let error = split_spec()
        .fit_periods(&period_table(&s), &person_table(&p), &w)
        .unwrap_err();
    assert!(
        matches!(error, Error::Input(InputError::Domain { what: "id", .. })),
        "{error:?}"
    );
    let s = periods(&p);
    let mut twice = persons();
    twice.id[5] = twice.id[4];
    let error = split_spec()
        .fit_periods(&period_table(&s), &person_table(&twice), &w)
        .unwrap_err();
    assert!(
        matches!(error, Error::Input(InputError::DuplicateOf { .. })),
        "{error:?}"
    );
}
