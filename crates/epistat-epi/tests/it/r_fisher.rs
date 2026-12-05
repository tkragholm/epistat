//! Fisher's exact test against R 4.6.1's `fisher.test` on every 2 x 2 table
//! with at most 9 in all, 250 tables with up to 40, and tables with zero
//! cells, zero margins and large counts, from `tests/data/fisher.json`.

#![expect(
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the limits 0 and infinity are compared exactly, and the cells are small counts"
)]

use epistat_core::Level;
use epistat_epi::Counts2x2;
use epistat_epi::fisher::{Alternative, FisherOptions, fisher_test};
use epistat_stats::dist::Hypergeometric;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    tables: Vec<Table>,
}

/// A number or R's `"inf"`.
#[derive(Deserialize, Clone)]
#[serde(untagged)]
enum Number {
    Finite(f64),
    Named(String),
}

impl Number {
    fn value(&self) -> f64 {
        match self {
            Self::Finite(v) => *v,
            Self::Named(s) if s == "inf" => f64::INFINITY,
            Self::Named(s) => panic!("unknown number {s}"),
        }
    }
}

#[derive(Deserialize)]
struct Table {
    cells: [f64; 4],
    level: f64,
    or: f64,
    p_two_sided: f64,
    p_less: f64,
    p_greater: f64,
    r_estimate: Number,
    r_lower: Number,
    r_upper: Number,
    r_less_upper: Number,
    r_greater_lower: Number,
    estimate: Option<f64>,
    lower: Number,
    upper: Number,
}

fn tables() -> Vec<Table> {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/fisher.json"
    ));
    reference.tables
}

fn counts(cells: [f64; 4]) -> Counts2x2 {
    Counts2x2 {
        exposed_cases: cells[0],
        exposed_noncases: cells[1],
        unexposed_cases: cells[2],
        unexposed_noncases: cells[3],
    }
}

fn options(t: &Table, alternative: Alternative) -> FisherOptions {
    FisherOptions {
        alternative,
        level: Level::confidence(t.level).unwrap(),
        null_odds_ratio: t.or,
        ..FisherOptions::default()
    }
}

/// The p-values are sums of the same point probabilities, each within about
/// `1e-14` relative of R's: the central ones from Loader's product, R's
/// from `dhyper` on the log scale, normalised over the support.
fn p_close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-12 * want + 4.0 * f64::EPSILON
}

/// The tolerance on `θ = ln ψ` against the precise reference. Both sides
/// find a root of the same equation `f(θ) = c` to within `1e-12` (this
/// crate) and `1e-15` (R's `uniroot`), and `f` is formed with an error of a
/// few units in the last place of its largest term, at most `hi` for the
/// mean and 1 for a tail, which moves the root by that over the slope
/// `f'(θ)`, measured here by a central difference.
fn theta_tolerance(slope: f64, scale: f64) -> f64 {
    2e-12 + 64.0 * f64::EPSILON * scale / slope.abs()
}

/// `fisher.test` stops `uniroot` at its default tolerance,
/// `.Machine$double.eps^0.25`, on `ψ` when `ψ < 1` and on `1 / ψ` otherwise.
fn r_close(got: f64, want: f64) -> bool {
    let tol = f64::EPSILON.powf(0.25);
    if got == want {
        return true;
    }
    if want <= 1.0 {
        (got - want).abs() <= tol
    } else {
        (1.0 / got - 1.0 / want).abs() <= tol
    }
}

#[test]
fn fisher_test_matches_r() {
    // The largest deviations, printed with `--nocapture`: p-values relative
    // to their tolerance, and log odds ratios against the precise reference
    // relative to theirs.
    let (mut worst_p, mut worst_theta) = (0.0_f64, 0.0_f64);
    for t in &tables() {
        let table = counts(t.cells);
        let tag = format!("{:?} level {} or {}", t.cells, t.level, t.or);
        let two = fisher_test(&table, &options(t, Alternative::TwoSided)).unwrap();
        let less = fisher_test(&table, &options(t, Alternative::Less)).unwrap();
        let greater = fisher_test(&table, &options(t, Alternative::Greater)).unwrap();
        for (got, want) in [
            (two.p_value, t.p_two_sided),
            (less.p_value, t.p_less),
            (greater.p_value, t.p_greater),
        ] {
            worst_p = worst_p.max((got - want).abs() / (1e-12 * want + 4.0 * f64::EPSILON));
        }
        assert!(p_close(two.p_value, t.p_two_sided), "two-sided {tag}");
        assert!(p_close(less.p_value, t.p_less), "less {tag}");
        assert!(p_close(greater.p_value, t.p_greater), "greater {tag}");

        let [a, b, c, d] = t.cells.map(|v| v as u64);
        let urn = Hypergeometric::new(a + c, b + d, a + b).unwrap();
        let central = urn.noncentral(1.0).unwrap();
        let x = t.cells[0];
        let slope = |f: &dyn Fn(f64) -> f64, theta: f64| {
            let h = 1e-5;
            (f(theta + h) - f(theta - h)) / (2.0 * h)
        };
        let at = |theta: f64| central.with_log_odds_ratio(theta).unwrap();

        // The estimate, precise and as fisher.test gives it.
        match (two.odds_ratio, t.estimate) {
            (Some(got), Some(want)) => {
                let mean = |theta: f64| at(theta).mean();
                let tol = theta_tolerance(slope(&mean, want.ln()), urn.support().1);
                worst_theta = worst_theta.max((got.ln() - want.ln()).abs() / tol);
                assert!(
                    (got.ln() - want.ln()).abs() <= tol,
                    "estimate {tag}: {got} {want}"
                );
                assert!(r_close(got, t.r_estimate.value()), "R estimate {tag}");
            }
            (None, None) => {
                let r = t.r_estimate.value();
                assert!(r == 0.0 || r == f64::INFINITY, "{tag}");
            }
            (got, want) => panic!("estimate {tag}: {got:?} against {want:?}"),
        }

        // The limits of the central interval and of the one-sided ones.
        let alpha = 1.0 - t.level;
        let lower_tail = |theta: f64| at(theta).sf(x - 1.0);
        let upper_tail = |theta: f64| at(theta).cdf(x);
        for (got, want, r, tail, a_tail) in [
            (
                two.interval.lower,
                &t.lower,
                &t.r_lower,
                &lower_tail as &dyn Fn(f64) -> f64,
                alpha / 2.0,
            ),
            (
                two.interval.upper,
                &t.upper,
                &t.r_upper,
                &upper_tail,
                alpha / 2.0,
            ),
            (
                less.interval.upper,
                &t.upper,
                &t.r_less_upper,
                &upper_tail,
                alpha,
            ),
            (
                greater.interval.lower,
                &t.lower,
                &t.r_greater_lower,
                &lower_tail,
                alpha,
            ),
        ] {
            let got = got.unwrap();
            assert!(
                r_close(got, r.value()),
                "R limit {tag}: {got} {:?}",
                r.value()
            );
            // The precise reference holds the two-sided limits only.
            if a_tail == alpha / 2.0 {
                let want = want.value();
                if want == 0.0 || want == f64::INFINITY {
                    assert_eq!(got, want, "{tag}");
                } else {
                    let tol = theta_tolerance(slope(tail, want.ln()), 1.0);
                    worst_theta = worst_theta.max((got.ln() - want.ln()).abs() / tol);
                    assert!(
                        (got.ln() - want.ln()).abs() <= tol,
                        "limit {tag}: {got} {want}"
                    );
                }
            }
        }
        assert_eq!(less.interval.lower, Some(0.0));
        assert_eq!(greater.interval.upper, Some(f64::INFINITY));
    }
    println!(
        "largest p-value deviation {worst_p:.3} and log odds ratio deviation {worst_theta:.3} of their tolerances"
    );
}

#[test]
fn bad_input_is_refused() {
    let mut table = counts([3.0, 4.0, 5.0, 6.0]);
    let ok = FisherOptions::default();
    for (cell, value) in [(0, -1.0), (1, 2.5), (2, f64::NAN), (3, f64::INFINITY)] {
        let mut t = table;
        match cell {
            0 => t.exposed_cases = value,
            1 => t.exposed_noncases = value,
            2 => t.unexposed_cases = value,
            _ => t.unexposed_noncases = value,
        }
        assert!(fisher_test(&t, &ok).is_err(), "cell {cell} = {value}");
    }
    for psi in [-1.0, f64::NAN] {
        let options = FisherOptions {
            null_odds_ratio: psi,
            ..FisherOptions::default()
        };
        assert!(
            fisher_test(&table, &options).is_err(),
            "null odds ratio {psi}"
        );
    }
    table.exposed_cases = 0.0;
    let at_zero = fisher_test(&table, &ok).unwrap();
    assert_eq!(at_zero.odds_ratio, None);
    assert_eq!(at_zero.interval.lower, Some(0.0));
}
