//! Exact conditional logistic regression: invalid input, the refusal of a
//! problem past the limits, and properties of the method that hold to the
//! bit: the order of the rows does not matter, rows of several trials are
//! the same as their units one by one, and moving a term into the nuisance
//! covariates leaves the inference on the others unchanged.

use epistat_core::{Classify, Col, Concept, Estimator, Fitted, Missing, Table};
use epistat_epi::Error;
use epistat_epi::engine::ExactData;
use epistat_epi::exact_logistic::{ExactFit, ExactLogistic};
use epistat_testkit::{BadInput, assert_input_error_code, assert_rejects_bad_input_with_codes};

/// Stata's binomial form of Mehta and Patel's HIV data.
const CD4: [f64; 8] = [0.0, 1.0, 0.0, 1.0, 2.0, 1.0, 2.0, 2.0];
const CD8: [f64; 8] = [2.0, 2.0, 0.0, 1.0, 2.0, 0.0, 0.0, 1.0];
const HIV: [f64; 8] = [1.0, 2.0, 4.0, 4.0, 1.0, 2.0, 0.0, 0.0];
const N: [f64; 8] = [1.0, 2.0, 7.0, 12.0, 3.0, 7.0, 2.0, 13.0];

fn hiv() -> ExactFit {
    let data = ExactData::new(&HIV)
        .trials(&N)
        .term("cd4", &CD4)
        .term("cd8", &CD8);
    ExactLogistic::default().fit_data(&data).unwrap()
}

/// The numbers of a fit that the tests compare to the bit.
fn numbers(fit: &ExactFit, term: usize) -> Vec<u64> {
    let t = &fit.terms()[term];
    let e = t.estimate().unwrap();
    let i = e.interval.unwrap();
    [
        e.estimate,
        i.lower.unwrap(),
        i.upper.unwrap(),
        t.median_unbiased().unwrap(),
        t.sufficient().p_value().unwrap(),
        t.probability().p_value().unwrap(),
        t.score().p_value().unwrap(),
    ]
    .iter()
    .map(|v| v.to_bits())
    .collect()
}

#[test]
fn refuses_bad_columns() {
    let several = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    };
    assert_rejects_bad_input_with_codes("covariate", several, |bad| {
        if matches!(bad, BadInput::Unsorted) {
            return None;
        }
        let x = bad.column(&CD4);
        Some(
            ExactLogistic::default().fit_data(
                &ExactData::new(&HIV)
                    .trials(&N)
                    .term("cd4", &x)
                    .nuisance("cd8", &CD8),
            ),
        )
    });
    assert_rejects_bad_input_with_codes("events", several, |bad| {
        if matches!(bad, BadInput::Unsorted) {
            return None;
        }
        let y = bad.column(&HIV);
        Some(ExactLogistic::default().fit_data(&ExactData::new(&y).trials(&N).term("cd4", &CD4)))
    });
}

#[test]
fn refuses_invalid_values() {
    let fit = |events: &[f64], trials: &[f64], x: &[f64]| {
        ExactLogistic::default().fit_data(&ExactData::new(events).trials(trials).term("x", x))
    };
    assert_input_error_code("fractional covariate", Concept::Domain, || {
        fit(&[1.0, 0.0], &[1.0, 1.0], &[0.5, 1.0])
    });
    assert_input_error_code("negative events", Concept::Domain, || {
        fit(&[-1.0, 0.0], &[1.0, 1.0], &[0.0, 1.0])
    });
    assert_input_error_code("huge covariate", Concept::Domain, || {
        fit(&[1.0, 0.0], &[1.0, 1.0], &[0.0, 1e12])
    });
    assert_input_error_code("no trials", Concept::Domain, || {
        fit(&[0.0, 0.0], &[0.0, 0.0], &[0.0, 1.0])
    });
    let more = fit(&[2.0, 0.0], &[1.0, 1.0], &[0.0, 1.0]).unwrap_err();
    assert_eq!(more.code(), Concept::Domain);
    assert_input_error_code("no term", Concept::Empty, || {
        ExactLogistic::default().fit_data(&ExactData::new(&[1.0, 0.0]))
    });
    assert_input_error_code("repeated name", Concept::Duplicate, || {
        ExactLogistic::default().fit_data(
            &ExactData::new(&HIV)
                .trials(&N)
                .term("x", &CD4)
                .nuisance("x", &CD8),
        )
    });
    let limits = ExactLogistic::new().max_states(0);
    let error = limits
        .fit_data(&ExactData::new(&HIV).trials(&N).term("cd4", &CD4))
        .unwrap_err();
    assert_eq!(error.code(), Concept::Domain);
}

#[test]
fn refuses_a_problem_past_the_limits() {
    let tight = ExactLogistic::new().max_states(50);
    let data = ExactData::new(&HIV)
        .trials(&N)
        .term("cd4", &CD4)
        .term("cd8", &CD8);
    assert_eq!(
        Error::from(tight.fit_data(&data).unwrap_err()),
        Error::TooLarge
    );
    let short = ExactLogistic::new().max_work(100);
    assert_eq!(
        Error::from(short.fit_data(&data).unwrap_err()),
        Error::TooLarge
    );
    let fit = ExactLogistic::default().fit_data(&data).unwrap();
    assert!(fit.largest_states() > 50 && fit.work() > 100);
}

#[test]
fn row_order_does_not_matter() {
    let order = [5, 2, 7, 0, 3, 6, 1, 4];
    let pick = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let (cd4, cd8, hiv_, n) = (pick(&CD4), pick(&CD8), pick(&HIV), pick(&N));
    let shuffled = ExactLogistic::default()
        .fit_data(
            &ExactData::new(&hiv_)
                .trials(&n)
                .term("cd4", &cd4)
                .term("cd8", &cd8),
        )
        .unwrap();
    let fit = hiv();
    for k in 0..2 {
        assert_eq!(numbers(&fit, k), numbers(&shuffled, k));
    }
}

#[test]
fn rows_of_several_trials_are_their_units() {
    let mut events = Vec::new();
    let mut cd4 = Vec::new();
    let mut cd8 = Vec::new();
    for i in 0..HIV.len() {
        let mut unit = 0.0;
        while unit < N[i] {
            events.push(if unit < HIV[i] { 1.0 } else { 0.0 });
            unit += 1.0;
            cd4.push(CD4[i]);
            cd8.push(CD8[i]);
        }
    }
    let units = ExactLogistic::default()
        .fit_data(&ExactData::new(&events).term("cd4", &cd4).term("cd8", &cd8))
        .unwrap();
    assert_eq!(units.rows(), 47);
    let fit = hiv();
    for k in 0..2 {
        assert_eq!(numbers(&fit, k), numbers(&units, k));
    }
}

/// Stata's technical note to its example 1: conditioning on cd8 instead of
/// estimating it gives cd4 the same inference.
#[test]
fn a_nuisance_covariate_is_a_term_conditioned_on() {
    let conditioned = ExactLogistic::default()
        .fit_data(
            &ExactData::new(&HIV)
                .trials(&N)
                .term("cd4", &CD4)
                .nuisance("cd8", &CD8),
        )
        .unwrap();
    assert_eq!(numbers(&hiv(), 0), numbers(&conditioned, 0));
    assert!(conditioned.largest_states() <= hiv().largest_states());
}

#[test]
fn prints_a_table() {
    let text = hiv().to_string();
    assert!(text.contains("cd4"), "{text}");
    assert!(text.contains("-2.387632"), "{text}");
}

fn hiv_table(cd4: Col<'static, f64>) -> Table<'static> {
    Table::builder()
        .col("hiv", HIV)
        .col("n", N)
        .col("cd4", cd4)
        .col("cd8", CD8)
        .col(
            "set",
            ["a", "a", "a", "a", "b", "b", "b", "b"].map(String::from),
        )
        .col("one", [1.0; 8])
        .build()
        .unwrap()
}

fn same_inference(got: &ExactFit, want: &ExactFit) {
    assert_eq!(got.terms(), want.terms());
    assert_eq!(got.joint(), want.joint());
}

#[test]
fn the_estimator_reads_the_roles_of_a_table() {
    let table = hiv_table(Col::from(&CD4));
    let spec = ExactLogistic::new()
        .outcome("hiv")
        .trials("n")
        .terms("cd4")
        .nuisance_terms("cd8")
        .strata("set");
    let fit = spec.fit(&table).unwrap();
    let set = [0_u32, 0, 0, 0, 1, 1, 1, 1];
    let data = ExactData::new(&HIV)
        .trials(&N)
        .term("cd4", &CD4)
        .nuisance("cd8", &CD8)
        .strata(&set);
    same_inference(&fit, &ExactLogistic::new().fit_data(&data).unwrap());
    assert_eq!(fit.rows(), 8);
    assert_eq!(fit.diagnostics().rows_dropped(), 0);

    let code = |spec: ExactLogistic| Error::from(spec.fit(&table).unwrap_err()).code();
    assert_eq!(code(ExactLogistic::new().terms("cd4")), Concept::Role);
    assert_eq!(code(ExactLogistic::new().outcome("hiv")), Concept::Role);
    assert_eq!(code(spec.clone().terms("none")), Concept::NoColumn);
    let constant = Error::from(spec.clone().terms("one").fit(&table).unwrap_err());
    assert_eq!(constant.code(), Concept::Singular);
    assert_eq!(constant.origin(), "epistat-linalg");
}

#[test]
fn a_null_is_refused_or_its_row_dropped() {
    let mut cd4: Vec<Option<f64>> = CD4.iter().copied().map(Some).collect();
    cd4[1] = None;
    let table = hiv_table(Col::from_options(&cd4));
    let spec = ExactLogistic::new().outcome("hiv").trials("n").terms("cd4");
    let refused = Error::from(spec.fit(&table).unwrap_err());
    assert_eq!(refused.code(), Concept::Missing);
    let fit = spec.missing(Missing::DropRows).fit(&table).unwrap();
    assert_eq!(fit.diagnostics().rows_dropped(), 1);
    assert_eq!(fit.rows(), 7);
    let keep = |v: &[f64]| [&v[..1], &v[2..]].concat();
    let (hiv, n, x) = (keep(&HIV), keep(&N), keep(&CD4));
    let want = ExactLogistic::new()
        .fit_data(&ExactData::new(&hiv).trials(&n).term("cd4", &x))
        .unwrap();
    same_inference(&fit, &want);
}

#[test]
fn a_resampled_fit_weights_each_row_by_its_count() {
    let table = hiv_table(Col::from(&CD4));
    let spec = ExactLogistic::new().outcome("hiv").trials("n").terms("cd4");
    let counts = [2_u32, 1, 0, 1, 3, 1, 1, 1];
    let fit = spec.fit_resampled(&table, &counts).unwrap();
    let rows: Vec<usize> = (0..8).filter(|&i| counts[i] > 0).collect();
    let times = |v: &[f64]| {
        rows.iter()
            .map(|&i| v[i] * f64::from(counts[i]))
            .collect::<Vec<f64>>()
    };
    let (hiv, n) = (times(&HIV), times(&N));
    let x: Vec<f64> = rows.iter().map(|&i| CD4[i]).collect();
    let want = ExactLogistic::new()
        .fit_data(&ExactData::new(&hiv).trials(&n).term("cd4", &x))
        .unwrap();
    same_inference(&fit, &want);
}
