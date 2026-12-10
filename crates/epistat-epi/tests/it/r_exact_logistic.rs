//! Exact conditional logistic regression against brute-force enumeration in
//! R 4.6.1 (`tests/data/exact_logistic.R`), against `fisher.test` and
//! `survival::clogit(method = "exact")`, and against the values printed in
//! Stata's `exlogistic` manual.

#![expect(
    clippy::float_cmp,
    clippy::unreadable_literal,
    reason = "statistics and support ends are whole numbers, compared exactly; Stata's printed \
              values are kept as printed"
)]

use epistat_epi::Counts2x2;
use epistat_epi::engine::ExactData;
use epistat_epi::exact_logistic::{EstimateKind, ExactFit, ExactLogistic};
use epistat_epi::fisher::Fisher;
use epistat_kernels::math;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
    fisher: FisherReference,
    clogit_schizophrenia: f64,
    large: Large,
}

#[derive(Deserialize)]
struct FisherReference {
    p_value: f64,
    estimate: f64,
    lower: f64,
    upper: f64,
}

#[derive(Deserialize)]
struct Large {
    events: Vec<f64>,
    x: Vec<f64>,
    strata: Vec<u32>,
    clogit: f64,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    data: Data,
    terms: Vec<Term>,
    joint: Option<Joint>,
    support_points: usize,
}

/// A vector, or one value where R's `auto_unbox` dropped the brackets.
#[derive(Deserialize, Clone)]
#[serde(untagged)]
enum Many<T> {
    One(T),
    Several(Vec<T>),
}

impl<T: Clone> Many<T> {
    fn values(&self) -> Vec<T> {
        match self {
            Self::One(v) => vec![v.clone()],
            Self::Several(v) => v.clone(),
        }
    }
}

#[derive(Deserialize)]
struct Data {
    events: Vec<f64>,
    trials: Vec<f64>,
    terms: Vec<Vec<f64>>,
    term_names: Many<String>,
    nuisance: Vec<Vec<f64>>,
    strata: Vec<u32>,
}

/// A number or R's `"inf"` and `"-inf"`.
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
            Self::Named(s) if s == "-inf" => f64::NEG_INFINITY,
            Self::Named(s) => panic!("unknown number {s}"),
        }
    }
}

#[derive(Deserialize)]
struct Term {
    degenerate: bool,
    t: f64,
    lo: Option<f64>,
    hi: Option<f64>,
    cmle: Option<f64>,
    mue: Option<f64>,
    lower: Option<Number>,
    upper: Option<Number>,
    p_less: Option<f64>,
    p_greater: Option<f64>,
    p_sufficient: Option<f64>,
    probability: Option<f64>,
    p_probability: Option<f64>,
    score: Option<f64>,
    p_score: Option<f64>,
    values: Option<Many<f64>>,
    null: Option<Many<f64>>,
}

#[derive(Deserialize)]
struct Joint {
    score: f64,
    p_score: f64,
    probability: f64,
    p_probability: f64,
}

fn reference() -> Reference {
    load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/exact_logistic.json"
    ))
}

fn fit(data: &Data) -> ExactFit {
    let names = data.term_names.values();
    let nuisance: Vec<String> = (0..data.nuisance.len()).map(|k| format!("w{k}")).collect();
    let mut view = ExactData::new(&data.events)
        .trials(&data.trials)
        .strata(&data.strata);
    for (name, values) in names.iter().zip(&data.terms) {
        view = view.term(name, values);
    }
    for (name, values) in nuisance.iter().zip(&data.nuisance) {
        view = view.nuisance(name, values);
    }
    ExactLogistic::default().fit_data(&view).unwrap()
}

/// The tolerance on a probability. R adds the exact counts in double
/// precision; here each count is `exp` of a sum, over the groups, of
/// `ln C(n, j)` from `binomial::ln_pmf` (about `1e-14` relative, Loader) and
/// of log-scale additions (a few units of `2^-53` each). With at most 22
/// groups and as many additions per state, a weight is within about `1e-12`
/// relative, and so is a sum of them; `1e-11` leaves a margin of ten.
const P_RELATIVE: f64 = 1e-11;

fn p_close(got: f64, want: f64) -> bool {
    (got - want).abs() <= P_RELATIVE * want.abs() + 1e-15
}

/// The distribution of the term at slope `beta` from R's null
/// distribution.
fn tilt(values: &[f64], null: &[f64], beta: f64) -> Vec<f64> {
    let l: Vec<f64> = values
        .iter()
        .zip(null)
        .map(|(u, &p)| math::ln(p) + beta * u)
        .collect();
    let top = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = l.iter().map(|v| math::exp(v - top)).collect();
    let total: f64 = e.iter().sum();
    e.iter().map(|v| v / total).collect()
}

/// The tolerance on a root `beta` of `f(beta) = c`. This crate stops at
/// `1e-12` on the lattice's scale, R's `uniroot` at `1e-14`, and `f` here is
/// formed with a relative error of [`P_RELATIVE`] on a value of magnitude
/// `scale`, which moves the root by that over the slope `f'(beta)`, measured
/// by a central difference on R's distribution.
fn root_tolerance(f: &dyn Fn(f64) -> f64, beta: f64, scale: f64) -> f64 {
    let h = 1e-5;
    let slope = (f(beta + h) - f(beta - h)) / (2.0 * h);
    2e-12 + 4.0 * P_RELATIVE * scale / slope.abs()
}

#[test]
fn exact_logistic_matches_brute_force() {
    let reference = reference();
    // The largest deviations, relative to their tolerances, printed with
    // `--nocapture`.
    let (mut worst_p, mut worst_beta) = (0.0_f64, 0.0_f64);
    for case in &reference.cases {
        let got = fit(&case.data);
        assert_eq!(got.support_points(), case.support_points, "{}", case.name);
        assert_eq!(got.terms().len(), case.terms.len());
        for (term, want) in got.terms().iter().zip(&case.terms) {
            let tag = format!("{} {}", case.name, term.name());
            assert_eq!(term.statistic(), want.t, "{tag}");
            if want.degenerate {
                assert!(term.estimate().is_none(), "{tag}");
                assert!(term.sufficient().p_value().is_none(), "{tag}");
                continue;
            }
            assert_eq!(
                term.support(),
                (want.lo.unwrap(), want.hi.unwrap()),
                "{tag}"
            );
            let values = want.values.as_ref().unwrap().values();
            let null = want.null.as_ref().unwrap().values();
            // The null distribution, point by point.
            let positive: Vec<(f64, f64)> =
                values.iter().zip(&null).map(|(&u, &p)| (u, p)).collect();
            assert_eq!(term.null_distribution().len(), positive.len(), "{tag}");
            for (&(u, p), &(wu, wp)) in term.null_distribution().iter().zip(&positive) {
                assert_eq!(u, wu, "{tag}");
                assert!(p_close(p, wp), "{tag} null at {u}: {p} {wp}");
            }
            for (got_p, want_p, what) in [
                (term.p_less(), want.p_less, "p_less"),
                (term.p_greater(), want.p_greater, "p_greater"),
                (term.sufficient().p_value(), want.p_sufficient, "sufficient"),
                (
                    term.probability().p_value(),
                    want.p_probability,
                    "probability test",
                ),
                (
                    term.probability().statistic(),
                    want.probability,
                    "probability",
                ),
                (term.score().p_value(), want.p_score, "score test"),
            ] {
                let (got_p, want_p) = (got_p.unwrap(), want_p.unwrap());
                worst_p = worst_p.max((got_p - want_p).abs() / (P_RELATIVE * want_p + 1e-15));
                assert!(p_close(got_p, want_p), "{tag} {what}: {got_p} {want_p}");
            }
            let score = term.score().statistic().unwrap();
            let want_score = want.score.unwrap();
            assert!(
                (score - want_score).abs() <= 1e-9 * want_score.max(1.0),
                "{tag} score {score} {want_score}"
            );

            let at = |beta: f64| tilt(&values, &null, beta);
            let t = want.t;
            let mean = |beta: f64| at(beta).iter().zip(&values).map(|(p, u)| p * u).sum();
            let upper_tail = |beta: f64| {
                at(beta)
                    .iter()
                    .zip(&values)
                    .filter(|(_, u)| **u >= t)
                    .map(|(p, _)| p)
                    .sum()
            };
            let lower_tail = |beta: f64| {
                at(beta)
                    .iter()
                    .zip(&values)
                    .filter(|(_, u)| **u <= t)
                    .map(|(p, _)| p)
                    .sum()
            };
            let scale = values.iter().fold(1.0_f64, |m, u| m.max(u.abs()));
            let mut check = |got: f64, want: f64, f: &dyn Fn(f64) -> f64, scale: f64, what| {
                if want.is_infinite() {
                    assert_eq!(got, want, "{tag} {what}");
                    return;
                }
                let tol = root_tolerance(f, want, scale);
                worst_beta = worst_beta.max((got - want).abs() / tol);
                assert!(
                    (got - want).abs() <= tol,
                    "{tag} {what}: {got} {want} {tol}"
                );
            };
            match (term.conditional_mle(), want.cmle) {
                (Some(g), Some(w)) => check(g, w, &mean, scale, "cmle"),
                (None, None) => {}
                (g, w) => panic!("{tag} cmle {g:?} {w:?}"),
            }
            let estimate = term.estimate().unwrap();
            let interval = estimate.interval.unwrap();
            check(
                interval.lower.unwrap(),
                want.lower.as_ref().unwrap().value(),
                &upper_tail,
                1.0,
                "lower",
            );
            check(
                interval.upper.unwrap(),
                want.upper.as_ref().unwrap().value(),
                &lower_tail,
                1.0,
                "upper",
            );
            // The median unbiased estimate is a mean of two roots of the
            // tails, each within its tolerance.
            let mue = want.mue.unwrap();
            let tail_slope = |beta: f64| {
                root_tolerance(&upper_tail, beta, 1.0).max(root_tolerance(&lower_tail, beta, 1.0))
            };
            let got_mue = term.median_unbiased().unwrap();
            let tol = 2.0 * tail_slope(mue);
            worst_beta = worst_beta.max((got_mue - mue).abs() / tol);
            assert!((got_mue - mue).abs() <= tol, "{tag} mue {got_mue} {mue}");
            let kind = if want.cmle.is_some() {
                EstimateKind::ConditionalMaximumLikelihood
            } else {
                EstimateKind::MedianUnbiased
            };
            assert_eq!(term.kind(), Some(kind), "{tag}");
        }
        match (&got.joint(), &case.joint) {
            (Some(g), Some(w)) => {
                assert!(
                    p_close(g.score().p_value().unwrap(), w.p_score),
                    "{} joint score",
                    case.name
                );
                assert!(
                    p_close(g.probability().p_value().unwrap(), w.p_probability),
                    "{} joint probability",
                    case.name
                );
                assert!(p_close(g.probability().statistic().unwrap(), w.probability));
                let s = g.score().statistic().unwrap();
                assert!(
                    (s - w.score).abs() <= 1e-9 * w.score.max(1.0),
                    "{}",
                    case.name
                );
            }
            (None, None) => {}
            _ => panic!("{} joint tests", case.name),
        }
    }
    println!(
        "worst p-value deviation {worst_p:.3} and coefficient deviation {worst_beta:.3} of tolerance"
    );
}

/// One binary term is Fisher's exact test: the probability test is its
/// p-value, the conditional estimate and the interval are its own, to the
/// tolerance on a root, and to `fisher.test`'s `uniroot` tolerance,
/// `.Machine$double.eps^0.25` on the odds ratio below 1 and on its inverse
/// above.
#[test]
fn one_binary_term_is_fishers_test() {
    let reference = reference();
    let case = reference.cases.iter().find(|c| c.name == "fisher").unwrap();
    let got = fit(&case.data);
    let term = &got.terms()[0];
    let x = &case.data.terms[0];
    let cell = |exposed: f64, event: f64| {
        x.iter()
            .zip(&case.data.events)
            .filter(|&(&xi, &yi)| xi == exposed && yi == event)
            .count() as f64
    };
    let table = Counts2x2 {
        exposed_cases: cell(1.0, 1.0),
        exposed_noncases: cell(1.0, 0.0),
        unexposed_cases: cell(0.0, 1.0),
        unexposed_noncases: cell(0.0, 0.0),
    };
    let fisher = Fisher::new().test(&table).unwrap();
    let p = term.probability().p_value().unwrap();
    assert!(p_close(p, fisher.p_value()));
    assert!(p_close(p, reference.fisher.p_value));
    let estimate = term.estimate().unwrap();
    let interval = estimate.interval.unwrap();
    for (got, own, r) in [
        (
            estimate.estimate,
            fisher.odds_ratio().unwrap(),
            reference.fisher.estimate,
        ),
        (
            interval.lower.unwrap(),
            fisher.interval().lower.unwrap(),
            reference.fisher.lower,
        ),
        (
            interval.upper.unwrap(),
            fisher.interval().upper.unwrap(),
            reference.fisher.upper,
        ),
    ] {
        assert!((got - math::ln(own)).abs() < 1e-9, "{got} {own}");
        let tol = math::pow(f64::EPSILON, 0.25);
        if r <= 1.0 {
            assert!((math::exp(got) - r).abs() <= tol, "{got} {r}");
        } else {
            assert!((1.0 / math::exp(got) - 1.0 / r).abs() <= tol, "{got} {r}");
        }
    }
}

/// With one term and strata, the conditional estimate is that of
/// `clogit(method = "exact")`, which R's Newton iteration reaches to well
/// within `1e-9` once the change of its log-likelihood is below `1e-14`.
#[test]
fn one_term_with_strata_is_clogits_estimate() {
    let reference = reference();
    let case = reference
        .cases
        .iter()
        .find(|c| c.name == "schizophrenia")
        .unwrap();
    let got = fit(&case.data);
    let cmle = got.terms()[0].conditional_mle().unwrap();
    assert!(
        (cmle - reference.clogit_schizophrenia).abs() < 1e-9,
        "{cmle}"
    );

    let large = &reference.large;
    let data = ExactData::new(&large.events)
        .term("x", &large.x)
        .strata(&large.strata);
    let fit = ExactLogistic::default().fit_data(&data).unwrap();
    let cmle = fit.terms()[0].conditional_mle().unwrap();
    assert!(
        (cmle - large.clogit).abs() < 1e-9,
        "{cmle} {}",
        large.clogit
    );
}

/// The values printed in Stata's `exlogistic` manual (StataCorp, Stata 19
/// Base Reference Manual, `exlogistic`, examples 1, 2 and 4): Mehta and
/// Patel's HIV data and Garsd's schizophrenia data, each to half a unit in
/// its last printed digit.
#[test]
fn stata_manual_examples() {
    let reference = reference();
    let case = |name: &str| reference.cases.iter().find(|c| c.name == name).unwrap();
    let close = |got: f64, printed: f64, decimals: i32| {
        assert!(
            (got - printed).abs() <= 0.5 * math::powi(10f64, -decimals) * (1.0 + 1e-9),
            "{got} printed as {printed}"
        );
    };

    // Example 1: exlogistic hiv cd4 cd8, binomial form, and test(score).
    let hiv = fit(&case("hiv").data);
    let joint = hiv.joint().unwrap();
    close(joint.score().statistic().unwrap(), 13.34655, 5);
    close(joint.score().p_value().unwrap(), 0.0006, 4);
    for (term, coef, suff, p, lower, upper, score, p_score) in [
        (
            &hiv.terms()[0],
            -2.387632,
            10.0,
            0.0004,
            -4.699633,
            -0.8221807,
            12.88022,
            0.0003,
        ),
        (
            &hiv.terms()[1],
            1.592366,
            12.0,
            0.0528,
            -0.0137905,
            3.907876,
            4.604816,
            0.0410,
        ),
    ] {
        let e = term.estimate().unwrap();
        let i = e.interval.unwrap();
        close(e.estimate, coef, 6);
        assert_eq!(term.statistic(), suff);
        close(term.sufficient().p_value().unwrap(), p, 4);
        close(
            i.lower.unwrap(),
            lower,
            if lower.abs() < 0.1 { 7 } else { 6 },
        );
        close(
            i.upper.unwrap(),
            upper,
            if upper.abs() < 1.0 { 7 } else { 6 },
        );
        close(
            term.score().statistic().unwrap(),
            score,
            if score > 10.0 { 5 } else { 6 },
        );
        close(term.score().p_value().unwrap(), p_score, 4);
    }

    // Example 2: indicators of levels 0 and 1 against 2, all median
    // unbiased, as odds ratios, with the probability tests.
    let factors = fit(&case("hiv_factors").data);
    close(
        factors.joint().unwrap().probability().p_value().unwrap(),
        0.0011,
        4,
    );
    for (term, or, prob, p, lower, upper) in [
        (
            &factors.terms()[0],
            18.82831,
            0.0072,
            0.0072,
            Some(1.714079),
            None,
        ),
        (
            &factors.terms()[1],
            11.53732,
            0.0064,
            0.0105,
            Some(1.575285),
            None,
        ),
        (
            &factors.terms()[2],
            0.1056887,
            0.0290,
            0.0290,
            None,
            Some(1.072531),
        ),
        (
            &factors.terms()[3],
            0.0983388,
            0.0242,
            0.0242,
            None,
            Some(0.9837203),
        ),
    ] {
        assert_eq!(term.kind(), Some(EstimateKind::MedianUnbiased));
        let e = term.estimate().unwrap();
        let i = e.interval.unwrap();
        let decimals = |v: f64| {
            if v >= 10.0 {
                5
            } else if v >= 1.0 {
                6
            } else {
                7
            }
        };
        close(math::exp(e.estimate), or, decimals(or));
        close(term.probability().statistic().unwrap(), prob, 4);
        close(term.probability().p_value().unwrap(), p, 4);
        match lower {
            Some(l) => close(math::exp(i.lower.unwrap()), l, decimals(l)),
            None => assert_eq!(i.lower, Some(f64::NEG_INFINITY)),
        }
        match upper {
            Some(u) => close(math::exp(i.upper.unwrap()), u, decimals(u)),
            None => assert_eq!(i.upper, Some(f64::INFINITY)),
        }
    }

    // Example 4: families as strata, with the score test.
    let schizo = fit(&case("schizophrenia").data);
    let term = &schizo.terms()[0];
    let e = term.estimate().unwrap();
    let i = e.interval.unwrap();
    close(e.estimate, 0.3251178, 7);
    close(term.score().statistic().unwrap(), 6.328033, 6);
    close(term.score().p_value().unwrap(), 0.0167, 4);
    close(i.lower.unwrap(), 0.0223423, 7);
    close(i.upper.unwrap(), 0.7408832, 7);
}
