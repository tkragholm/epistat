//! Window averages and cumulative sums of an event-study curve, against
//! `did::aggte` 2.5.1.
//!
//! The dynamic summary's overall effect is the plain mean of the event-time
//! effects from event time 0 on, with the mean of their influence functions
//! as its own. A window over those event times with equal treated counts is
//! the same combination. The curve here is built from R's own event-time
//! estimates and influence functions in `tests/data/aggte_ref.json`,
//! clustered on the fixture's states, so the comparison is with R alone.
//! The sums differ from R's in order only, hence the tolerance of `1e-12`
//! relative.

use epistat_core::{Bootstrap, Level, Seed};
use epistat_did::engine::did_standard_error;
use epistat_did::event_curve::{EventCurve, Window};
use epistat_did::{Clusters, Influence};
use epistat_inference::{ClusterRule, InfluenceScale, Keys};
use epistat_testkit::{Tolerance, assert_close_to, load_json};
use serde::Deserialize;

#[derive(Deserialize)]
struct Agg {
    overall_att: f64,
    overall_se: f64,
    egt: Vec<i64>,
    att_egt: Vec<f64>,
    se_egt: Vec<f64>,
    /// One row per unit, one column per event time.
    inf_path: Vec<Vec<f64>>,
}

#[derive(Deserialize)]
struct Clustered {
    dynamic: Agg,
}

#[derive(Deserialize)]
struct Reference {
    unit_state: Vec<u32>,
    clustered: Clustered,
}

const TOLERANCE: f64 = 1e-12;

#[track_caller]
fn close(label: &str, got: f64, want: f64, tolerance: f64) {
    assert_close_to(
        label,
        got,
        want,
        Tolerance::exact().abs(tolerance).rel(tolerance),
    );
}

/// R's clustered dynamic summary as a curve, every event time with one
/// treated unit so that windows weigh them equally.
fn curve() -> (EventCurve, Agg) {
    let r: Reference = load_json("tests/data/aggte_ref.json");
    let dynamic = r.clustered.dynamic;
    let units = u32::try_from(dynamic.inf_path.len()).expect("units");
    let values: Vec<f64> = (0..dynamic.egt.len())
        .flat_map(|j| dynamic.inf_path.iter().map(move |row| row[j]))
        .collect();
    let influence = Influence::from_values(
        values,
        Keys::Units((0..units).collect()),
        dynamic.egt.len(),
        InfluenceScale::PerUnit,
        ClusterRule::NoSmallSample,
    )
    .expect("influence");
    let curve = EventCurve::new(
        dynamic.egt.clone(),
        dynamic.att_egt.clone(),
        vec![1; dynamic.egt.len()],
        influence,
        Some(Clusters::from_codes(&r.unit_state)),
    )
    .expect("curve");
    (curve, dynamic)
}

#[test]
fn each_event_time_has_did_s_standard_error() {
    let (curve, r) = curve();
    let standard_errors = curve.standard_errors().expect("standard errors");
    for (index, (got, &want)) in standard_errors.iter().zip(&r.se_egt).enumerate() {
        close(
            &format!("se at {}", r.egt[index]),
            got.expect("se"),
            want,
            1e-9,
        );
    }
}

#[test]
fn a_window_over_the_post_period_is_the_dynamic_overall_effect() {
    let (curve, r) = curve();
    let last = *r.egt.last().expect("event times");
    let windows = curve
        .windows(
            &[Window::new(0, last)],
            Level::P95,
            Bootstrap::new(999, Seed(5)),
        )
        .expect("windows");
    let window = windows.averages()[0];
    close("window estimate", window.estimate, r.overall_att, TOLERANCE);
    close("window se", window.se.expect("se"), r.overall_se, 1e-9);
    let pointwise = window.interval.expect("interval");
    let z = 1.959_963_984_540_054;
    close(
        "window lower limit",
        pointwise.lower.expect("lower"),
        r.overall_att - z * r.overall_se,
        1e-9,
    );
}

/// The sum to a horizon has unit weights: its estimate is the sum of R's
/// estimates and its influence the sum of theirs.
#[test]
fn the_cumulative_sum_adds_the_estimates_and_their_influence() {
    let (curve, r) = curve();
    let start = r.egt.iter().position(|&e| e == 0).expect("event time 0");
    let sum = curve
        .cumulative(2, Level::P95)
        .expect("horizon")
        .expect("a sum");
    assert_eq!((sum.start, sum.end), (start, start + 3));
    close(
        "sum",
        sum.estimate,
        r.att_egt[start..start + 3].iter().sum(),
        TOLERANCE,
    );
    let total: Vec<f64> = (0..curve.influence().n_units())
        .map(|i| {
            (start..start + 3)
                .map(|e| curve.influence().column(e)[i])
                .sum()
        })
        .collect();
    let clusters = curve.clusters().expect("clusters");
    let se = did_standard_error(&total, clusters)
        .expect("se")
        .expect("clusters");
    close("sum se", sum.se.expect("se"), se, TOLERANCE);
    assert_eq!(
        curve
            .cumulative(i64::from(u8::MAX), Level::P95)
            .expect("horizon"),
        None
    );
}

/// The bands are the same for the same seed, and their critical value is
/// above the pointwise one.
#[test]
fn the_bands_are_deterministic_given_the_seed() {
    let (curve, _) = curve();
    let windows = [Window::new(0, 1), Window::new(2, 3), Window::new(-3, -1)];
    let draws = Bootstrap::new(2_000, Seed(17_431));
    let first = curve.windows(&windows, Level::P95, draws).expect("windows");
    let again = curve.windows(&windows, Level::P95, draws).expect("windows");
    assert_eq!(first, again);
    let critical = first.critical_value().expect("critical value");
    assert!(critical > 1.959 && critical < 4.0, "{critical}");
    assert_eq!(first.averages().len(), 3);
}
