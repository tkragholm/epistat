//! Plotting positions, normal quantile plots and their lines checked against
//! R 4.6's `ppoints`, `qqnorm` and `qqline` (`tests/data/quantile_plot.R`).
//!
//! The reference is written with 15 significant digits, which rounds each
//! value by up to `5e-15` of itself. The positions take one subtraction and
//! one division, the plot adds `qnorm`, within two units in the last place
//! of R's, and the line two type 7 quartiles and a quotient. Each is
//! checked to `1e-14` relative, or `1e-15` absolute for a value near 0
//! such as the median quantile.

use epistat_stats::quantile_plot::{ppoints, ppoints_with, qqline, qqnorm};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    ppoints: Vec<Positions>,
    qq: Vec<Plot>,
}

#[derive(Deserialize)]
struct Positions {
    n: Vec<usize>,
    default: Vec<f64>,
    blom: Vec<f64>,
    hazen: Vec<f64>,
}

#[derive(Deserialize)]
struct Plot {
    y: Vec<f64>,
    x: Vec<f64>,
    slope: Vec<f64>,
    intercept: Vec<f64>,
}

#[track_caller]
fn close(got: &[f64], want: &[f64], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-14 * w.abs() || (g - w).abs() < 1e-15,
            "{label}: {g} against {w}"
        );
    }
}

#[test]
fn quantile_plot_matches_r() {
    let r: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/quantile_plot.json"
    ));
    for p in &r.ppoints {
        let n = p.n[0];
        close(&ppoints(n), &p.default, &format!("ppoints({n})"));
        close(&ppoints_with(n, 3.0 / 8.0).unwrap(), &p.blom, "a = 3/8");
        close(&ppoints_with(n, 0.5).unwrap(), &p.hazen, "a = 1/2");
    }
    for (k, plot) in r.qq.iter().enumerate() {
        let qq = qqnorm(&plot.y).unwrap();
        assert_eq!(qq.sample, plot.y);
        close(&qq.theoretical, &plot.x, &format!("qqnorm {k}"));
        let line = qqline(&plot.y).unwrap();
        close(&[line.slope], &plot.slope, &format!("qqline slope {k}"));
        close(
            &[line.intercept],
            &plot.intercept,
            &format!("qqline intercept {k}"),
        );
    }
}

#[test]
fn quantile_plot_refuses_bad_input() {
    assert_eq!(ppoints(0), [] as [f64; 0]);
    for a in [-0.1, 1.5, f64::NAN] {
        assert!(ppoints_with(5, a).is_err(), "{a}");
    }
    assert!(qqnorm(&[]).is_err());
    assert!(qqnorm(&[1.0, f64::NAN]).is_err());
    assert!(qqline(&[1.0, f64::INFINITY]).is_err());
    assert!(qqline(&[]).is_err());
}
