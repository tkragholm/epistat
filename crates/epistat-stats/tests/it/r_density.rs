//! Kernel density estimates, their bandwidths and the influence function of a
//! quantile, checked against R 4.6's `bw.nrd0`, `bw.SJ` and the normal kernel
//! density written out, and against `summary(quantreg::rq(x ~ 1), se =
//! "ker")` (quantreg 6.1), on samples of 15 to 700 values with ties, a long
//! tail and two modes (`tests/data/density.R`).
//!
//! Tolerances. `bw.nrd0` is a product of a standard deviation, a quartile
//! difference and a power, each within a few ε of R's: `1e-14` relative.
//! The kernel density at a point is a mean of at most 700 positive terms,
//! each an `exp` within 2.3 ulp, so it agrees with R's to some `10 ε`
//! relative: `1e-13` relative, with R's bandwidth given as fixed so that
//! only the density is compared. The standard error of a quantile is a
//! root of a ratio of such a density: `1e-13` relative.
//!
//! The Sheather-Jones bandwidth is the root of an equation whose sums of up
//! to 1000 binned terms of both signs are added in another order than R's,
//! and R's `uniroot` stops within its `tol` of `1e-15`. The bandwidth moves
//! by about a fifth of the relative error of the sum, which is a few ε for
//! these samples, whose terms cancel little: `1e-13` relative.
//! With R's default `tol`, `0.1 * lower`, R stops one or two digits short,
//! which `density(x, bw = "SJ")` inherits: that bandwidth is checked to
//! `0.01 * h_max / h`, relative, the tolerance R gives it.

use epistat_kernels::math;
use epistat_stats::density::{Bandwidth, KernelDensity, quantile_influence};
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Sample>,
}

#[derive(Deserialize)]
struct Sample {
    name: String,
    x: Vec<f64>,
    nrd0: f64,
    sj: f64,
    sj_default: f64,
    density_sj_bw: f64,
    at: Vec<f64>,
    density_nrd0: Vec<f64>,
    density_sj: Vec<f64>,
    quantiles: Vec<AtProbability>,
}

#[derive(Deserialize)]
struct AtProbability {
    p: f64,
    quantile: f64,
    type7: f64,
    bandwidth: f64,
    density: f64,
    se: f64,
}

#[track_caller]
fn relative(got: f64, want: f64, tolerance: f64, label: &str) -> f64 {
    let d = (got - want).abs() / (tolerance * want.abs());
    assert!(d <= 1.0, "{label}: {got} against {want}");
    d
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/density.json"
    ))
}

#[test]
fn bandwidths_match_bw_nrd0_and_bw_sj() {
    let (mut nrd0, mut sj) = (0.0_f64, 0.0_f64);
    for case in &reference().cases {
        let name = &case.name;
        let h = Bandwidth::Nrd0.select(&case.x).unwrap();
        nrd0 = nrd0.max(relative(h, case.nrd0, 1e-14, &format!("{name} nrd0")));
        let h = Bandwidth::SheatherJones.select(&case.x).unwrap();
        sj = sj.max(relative(h, case.sj, 1e-13, &format!("{name} SJ")));
        // R's default stops within 0.1 * lower = 0.01 h_max of the root.
        let n = case.x.len() as f64;
        let mut sorted = case.x.clone();
        sorted.sort_by(f64::total_cmp);
        let sd =
            epistat_stats::moments::mean_sd(&case.x, epistat_stats::moments::Divisor::NMinusOne)
                .unwrap()
                .1;
        let iqr = epistat_stats::quantile::type7(&sorted, 0.75).unwrap()
            - epistat_stats::quantile::type7(&sorted, 0.25).unwrap();
        let h_max = 1.144 * sd.min(iqr / 1.349) * math::pow(n, -0.2);
        assert_eq!(case.sj_default, case.density_sj_bw, "{name}");
        relative(
            h,
            case.sj_default,
            0.01 * h_max / h,
            &format!("{name} SJ default"),
        );
    }
    eprintln!("largest deviation: nrd0 {nrd0:.3}, SJ {sj:.3} of the tolerance");
}

#[test]
fn the_density_is_the_normal_kernel_sum() {
    let mut worst = 0.0_f64;
    for case in &reference().cases {
        for (h, want, label) in [
            (case.nrd0, &case.density_nrd0, "nrd0"),
            (case.sj, &case.density_sj, "SJ"),
        ] {
            let density = KernelDensity::new(&case.x, Bandwidth::Fixed(h)).unwrap();
            assert_eq!(density.bandwidth(), h);
            for (got, want) in density.evaluate(&case.at).iter().zip(want) {
                let label = format!("{} {label}", case.name);
                worst = worst.max(relative(*got, *want, 1e-13, &label));
            }
        }
    }
    eprintln!("largest deviation: {worst:.3} of the tolerance");
}

#[test]
fn the_quantile_standard_error_is_that_of_rq_with_a_kernel() {
    let mut worst = 0.0_f64;
    for case in &reference().cases {
        for q in &case.quantiles {
            let label = format!("{} {}", case.name, q.p);
            assert_eq!(q.quantile, q.type7, "{label}: rq and type 7");
            let got = quantile_influence(&case.x, q.p, Bandwidth::Fixed(q.bandwidth)).unwrap();
            assert_eq!(got.quantile, q.quantile, "{label}");
            assert_eq!(got.bandwidth, q.bandwidth, "{label}");
            worst = worst.max(relative(got.density, q.density, 1e-13, &label));
            worst = worst.max(relative(got.se, q.se, 1e-13, &label));
            // The influence values take two values, (p - 1) / f and p / f.
            let at_or_below = case.x.iter().filter(|&&v| v <= q.quantile).count();
            let low = got.influence.iter().filter(|&&v| v < 0.0).count();
            assert_eq!(low, at_or_below, "{label}");
        }
    }
    eprintln!("largest deviation: {worst:.3} of the tolerance");
}
