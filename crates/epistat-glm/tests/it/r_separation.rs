//! Separation checked against `detectseparation` 0.4.0 on R 4.6.1, and the
//! refusal of a separated binomial fit.

use epistat_core::CaseWeights;
use epistat_glm::separation::{self, Kind, Limit};
use epistat_glm::{Error, Family, Glm, GlmData, Link, OnSeparation};
use epistat_linalg::Mat;
use epistat_testkit::load_json;
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    x: Vec<Vec<f64>>,
    y: Vec<f64>,
    weights: Vec<f64>,
    separated: bool,
    complete: bool,
    limits: Vec<String>,
    beta: Vec<Option<f64>>,
}

fn cases() -> Vec<Case> {
    let reference: Reference = load_json(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/separation.json"
    ));
    reference.cases
}

fn design(case: &Case) -> Mat<f64> {
    Mat::from_fn(case.x.len(), case.x[0].len(), |i, j| case.x[i][j])
}

fn limit(code: &str) -> Option<Limit> {
    match code {
        "finite" => Some(Limit::Finite),
        "plus" => Some(Limit::PlusInfinity),
        "minus" => Some(Limit::MinusInfinity),
        "aliased" => None,
        other => panic!("unknown limit {other}"),
    }
}

#[test]
fn check_matches_detectseparation() {
    for case in &cases() {
        let x = design(case);
        let data = GlmData::builder(x.as_ref(), &case.y)
            .case_weights(CaseWeights::new(&case.weights).unwrap())
            .build()
            .unwrap();
        let got = separation::check(&data).unwrap();
        let kind = match (case.separated, case.complete) {
            (false, _) => Kind::NotSeparated,
            (true, false) => Kind::QuasiComplete,
            (true, true) => Kind::Complete,
        };
        assert_eq!(got.kind, kind, "{}", case.name);
        let want: Vec<Option<Limit>> = case.limits.iter().map(|c| limit(c)).collect();
        assert_eq!(got.limits, want, "{}", case.name);
        // Both solve Konis's programme, whose optimum here is a single
        // vertex. lpSolve and the dense simplex method each stop within
        // about 1e-9 of it, the reduced-cost tolerance on costs of size 1,
        // so the directions agree to 1e-8 relative to the column scale;
        // components below the zero rule are 0 here and about 1e-16 in R.
        for (j, (g, r)) in got.direction.iter().zip(&case.beta).enumerate() {
            let scale = (0..x.nrows())
                .filter(|&i| case.weights[i] > 0.0)
                .fold(0.0_f64, |m, i| m.max(x[(i, j)].abs()));
            match (g, r) {
                (Some(g), Some(r)) => assert!(
                    (g - r).abs() * scale <= 1e-8 || (*g == 0.0 && r.abs() * scale <= 1e-6),
                    "{} column {j}: {g} against {r}",
                    case.name
                ),
                (None, None) => {}
                _ => panic!("{} column {j}: aliasing differs", case.name),
            }
        }
    }
}

#[test]
fn refusal_names_the_infinite_columns_and_leaves_other_fits_alone() {
    for case in &cases() {
        let x = design(case);
        let data = GlmData::builder(x.as_ref(), &case.y)
            .case_weights(CaseWeights::new(&case.weights).unwrap())
            .build()
            .unwrap();
        let strict = Glm {
            separation: OnSeparation::Refuse,
            ..Glm::new(Family::Binomial, Link::Logit)
        };
        let got = strict.fit(&data);
        if case.separated {
            let columns: Vec<usize> = (0..case.limits.len())
                .filter(|&j| matches!(case.limits[j].as_str(), "plus" | "minus"))
                .collect();
            assert_eq!(
                got.unwrap_err(),
                Error::Separation { columns },
                "{}",
                case.name
            );
        } else {
            let plain = Glm::new(Family::Binomial, Link::Logit).fit(&data).unwrap();
            let strict = got.unwrap();
            let bits =
                |v: &[Option<f64>]| v.iter().map(|c| c.map(f64::to_bits)).collect::<Vec<_>>();
            assert_eq!(bits(&strict.coefficients), bits(&plain.coefficients));
            assert_eq!(strict.deviance.to_bits(), plain.deviance.to_bits());
        }
    }
}

#[test]
fn refusal_applies_to_binomial_links_with_infinite_estimates_only() {
    let case = cases()
        .into_iter()
        .find(|c| c.name == "quasi_table")
        .unwrap();
    let x = design(&case);
    let data = GlmData::builder(x.as_ref(), &case.y).build().unwrap();
    for (family, link, refused) in [
        (Family::QuasiBinomial, Link::Logit, true),
        (Family::Binomial, Link::Probit, true),
        (Family::Binomial, Link::Cloglog, true),
        (Family::Poisson, Link::Log, false),
    ] {
        let model = Glm {
            separation: OnSeparation::Refuse,
            ..Glm::new(family, link)
        };
        let got = model.fit(&data);
        assert_eq!(
            matches!(got, Err(Error::Separation { .. })),
            refused,
            "{family:?} {link:?}"
        );
    }
}

#[test]
fn bad_input_is_refused() {
    let x = Mat::from_fn(4, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    let y = [0.0, 1.5, 1.0, 0.0];
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    assert_eq!(
        separation::check(&data).unwrap_err(),
        Error::Response { row: 1, value: 1.5 }
    );
}

#[test]
fn display_lists_each_column() {
    let case = cases()
        .into_iter()
        .find(|c| c.name == "quasi_table")
        .unwrap();
    let x = design(&case);
    let names = ["(Intercept)", "exposed"];
    let data = GlmData::builder(x.as_ref(), &case.y)
        .names(&names)
        .build()
        .unwrap();
    let got = separation::check(&data).unwrap().to_string();
    assert_eq!(
        got,
        "Separation: quasi-complete\n(Intercept)  -Inf\nexposed      Inf\n"
    );
}

#[test]
fn a_column_far_from_zero_beside_the_intercept_is_checked() {
    // A calendar year beside the intercept and an age: without centring the
    // year is nearly parallel to the intercept.
    let n = 400;
    let x = Mat::from_fn(n, 3, |i, j| match j {
        0 => 1.0,
        1 => 2000.0 + (i % 19) as f64,
        _ => ((i * 37) % 90) as f64,
    });
    let mixed: Vec<f64> = (0..n).map(|i| f64::from((i * 7) % 5 == 0)).collect();
    let data = GlmData::builder(x.as_ref(), &mixed).build().unwrap();
    assert_eq!(separation::check(&data).unwrap().kind, Kind::NotSeparated);
    let late: Vec<f64> = (0..n).map(|i| f64::from(i % 19 >= 10)).collect();
    let data = GlmData::builder(x.as_ref(), &late).build().unwrap();
    let got = separation::check(&data).unwrap();
    assert_eq!(got.kind, Kind::Complete);
    assert_eq!(got.limits[1], Some(Limit::PlusInfinity));
    assert_eq!(got.limits[2], Some(Limit::Finite));
}

#[test]
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a uniform draw in [0, 1) times 3 picks one of three weights"
)]
fn a_basis_left_singular_by_rounding_is_recovered() {
    // Between rebuilds of its inverse, the simplex method on this design lets
    // a column that depends on the basis in while it decides whether the
    // separation is complete. Column 7 is 1 only on rows with an event, so its
    // estimate is infinite and the separation is quasi-complete.
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1_u64 << 53) as f64
    };
    let (n, indicators) = (1_500, 18);
    let mut rows = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let age = (uniform() * 266.0).floor();
        let mut row = vec![
            1.0,
            f64::from(uniform() < 0.3),
            age,
            (age - 60.0).max(0.0).powi(3) / 1e4,
            (age - 150.0).max(0.0).powi(3) / 1e4,
            2000.0 + (uniform() * 11.0).floor(),
            [0.25, 0.5, 1.0][(uniform() * 3.0) as usize],
        ];
        for j in 0..indicators {
            row.push(f64::from(uniform() < 0.03 + 0.45 * f64::from(j) / 18.0));
        }
        let event = row[7] > 0.0 || uniform() < 0.975;
        y.push(f64::from(event));
        rows.push(row);
    }
    let x = Mat::from_fn(n, rows[0].len(), |i, j| rows[i][j]);
    let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
    let got = separation::check(&data).unwrap();
    assert_eq!(got.kind, Kind::QuasiComplete);
    assert_eq!(got.limits[7], Some(Limit::PlusInfinity));
}
