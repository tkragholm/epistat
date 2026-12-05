//! Exact conditional logistic regression: invalid input, the refusal of a
//! problem past the limits, and properties of the method that hold to the
//! bit: the order of the rows does not matter, rows of several trials are
//! the same as their units one by one, and moving a term into the nuisance
//! covariates leaves the inference on the others unchanged.

use epistat_core::Classify;
use epistat_epi::Error;
use epistat_epi::exact_logistic::{ExactData, ExactFit, ExactLogistic};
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
    ExactLogistic::default().fit(&data).unwrap()
}

/// The numbers of a fit that the tests compare to the bit.
fn numbers(fit: &ExactFit, term: usize) -> Vec<u64> {
    let t = &fit.terms[term];
    let e = t.estimate.unwrap();
    let i = e.interval.unwrap();
    [
        e.estimate,
        i.lower.unwrap(),
        i.upper.unwrap(),
        t.median_unbiased.unwrap(),
        t.sufficient.p_value.unwrap(),
        t.probability.p_value.unwrap(),
        t.score.p_value.unwrap(),
    ]
    .iter()
    .map(|v| v.to_bits())
    .collect()
}

#[test]
fn refuses_bad_columns() {
    let several = |bad: BadInput| match bad {
        BadInput::Empty => "input.length",
        other => other.code(),
    };
    assert_rejects_bad_input_with_codes("covariate", several, |bad| {
        if matches!(bad, BadInput::Unsorted) {
            return None;
        }
        let x = bad.column(&CD4);
        Some(
            ExactLogistic::default().fit(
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
        Some(ExactLogistic::default().fit(&ExactData::new(&y).trials(&N).term("cd4", &CD4)))
    });
}

#[test]
fn refuses_invalid_values() {
    let fit = |events: &[f64], trials: &[f64], x: &[f64]| {
        ExactLogistic::default().fit(&ExactData::new(events).trials(trials).term("x", x))
    };
    assert_input_error_code("fractional covariate", "input.domain", || {
        fit(&[1.0, 0.0], &[1.0, 1.0], &[0.5, 1.0])
    });
    assert_input_error_code("negative events", "input.domain", || {
        fit(&[-1.0, 0.0], &[1.0, 1.0], &[0.0, 1.0])
    });
    assert_input_error_code("huge covariate", "input.domain", || {
        fit(&[1.0, 0.0], &[1.0, 1.0], &[0.0, 1e12])
    });
    assert_input_error_code("no trials", "input.all_zero", || {
        fit(&[0.0, 0.0], &[0.0, 0.0], &[0.0, 1.0])
    });
    let more = fit(&[2.0, 0.0], &[1.0, 1.0], &[0.0, 1.0]).unwrap_err();
    assert_eq!(more.code(), "epi.invalid");
    assert_input_error_code("no term", "input.empty", || {
        ExactLogistic::default().fit(&ExactData::new(&[1.0, 0.0]))
    });
    assert_input_error_code("repeated name", "input.duplicate", || {
        ExactLogistic::default().fit(
            &ExactData::new(&HIV)
                .trials(&N)
                .term("x", &CD4)
                .nuisance("x", &CD8),
        )
    });
    let limits = ExactLogistic {
        max_states: 0,
        ..ExactLogistic::default()
    };
    let error = limits
        .fit(&ExactData::new(&HIV).trials(&N).term("cd4", &CD4))
        .unwrap_err();
    assert_eq!(error.code(), "epi.invalid");
}

#[test]
fn refuses_a_problem_past_the_limits() {
    let tight = ExactLogistic {
        max_states: 50,
        ..ExactLogistic::default()
    };
    let data = ExactData::new(&HIV)
        .trials(&N)
        .term("cd4", &CD4)
        .term("cd8", &CD8);
    assert_eq!(tight.fit(&data).unwrap_err(), Error::TooLarge);
    let short = ExactLogistic {
        max_work: 100,
        ..ExactLogistic::default()
    };
    assert_eq!(short.fit(&data).unwrap_err(), Error::TooLarge);
    let fit = ExactLogistic::default().fit(&data).unwrap();
    assert!(fit.largest_states > 50 && fit.work > 100);
}

#[test]
fn row_order_does_not_matter() {
    let order = [5, 2, 7, 0, 3, 6, 1, 4];
    let pick = |v: &[f64]| order.iter().map(|&i| v[i]).collect::<Vec<f64>>();
    let (cd4, cd8, hiv_, n) = (pick(&CD4), pick(&CD8), pick(&HIV), pick(&N));
    let shuffled = ExactLogistic::default()
        .fit(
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
        .fit(&ExactData::new(&events).term("cd4", &cd4).term("cd8", &cd8))
        .unwrap();
    assert_eq!(units.rows, 47);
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
        .fit(
            &ExactData::new(&HIV)
                .trials(&N)
                .term("cd4", &CD4)
                .nuisance("cd8", &CD8),
        )
        .unwrap();
    assert_eq!(numbers(&hiv(), 0), numbers(&conditioned, 0));
    assert!(conditioned.largest_states <= hiv().largest_states);
}

#[test]
fn prints_a_table() {
    let text = hiv().to_string();
    assert!(text.contains("cd4"), "{text}");
    assert!(text.contains("-2.387632"), "{text}");
}
