//! Bad input to the engine's entry points is an input error with a stable
//! code, not a panic and not an empty outcome: the columns of a `Cohort`, the
//! calipers and date windows of a `MatchJob`, the job's records, and the
//! columns of a trial panel. Each column is spoiled in the ways of
//! `epistat_testkit::BadInput` that apply to it; a column that keeps NaN as a
//! value, as a numeric field does, is spoiled only in its length.

use crate::codes;
use codes::code;
use epistat_core::Concept;

use epistat_core::Day;
use epistat_core::{Panel, Seed};
use epistat_matching::Error;
use epistat_matching::constraints::{DateWindow, caliper_on_field};
use epistat_matching::engine::PassOutcome;
use epistat_matching::engine::{
    BaseRecord, Cohort, CohortBuilder, MatchJob, MatchRatio, RoleTransitionRecord, TrialPanel,
};
use epistat_testkit::{BadInput, assert_input_error_code, assert_rejects_bad_input_with_codes};

fn date(y: i64, m: i64, d: i64) -> Day {
    Day::civil(y, m, d).expect("a valid date")
}

const ROWS: usize = 5;

fn ids() -> Vec<String> {
    (0..ROWS).map(|i| format!("p{i}")).collect()
}

/// The values of a numeric column for `bad`, or `None` when the column takes
/// them as they are.
fn spoiled_length(bad: BadInput, good: &[f64]) -> Option<Vec<f64>> {
    matches!(bad, BadInput::Empty | BadInput::Mismatched).then(|| bad.column(good))
}

/// A cohort of `ROWS` rows with one column added by `add` from `bad`'s
/// spoiling of a good column, `None` when `bad` does not apply.
fn cohort_with(
    bad: BadInput,
    add: fn(CohortBuilder, &[f64]) -> CohortBuilder,
) -> Option<Result<Cohort, Error>> {
    let values = spoiled_length(bad, &[1.0, 2.0, 3.0, 4.0, 5.0])?;
    Some(
        add(
            Cohort::builder(ids(), vec![date(2010, 1, 1); ROWS]),
            &values,
        )
        .build(),
    )
}

#[test]
fn a_cohort_refuses_a_column_of_another_length() {
    let good = [1.0, 2.0, 3.0, 4.0, 5.0];
    let build = |add: fn(CohortBuilder, &[f64]) -> CohortBuilder| move |bad| cohort_with(bad, add);
    let code = |_: BadInput| Concept::Length;
    assert_rejects_bad_input_with_codes(
        "numeric field",
        code,
        build(|b, v| b.numeric("x", v.iter().copied().map(Some))),
    );
    assert_rejects_bad_input_with_codes(
        "numeric covariate",
        code,
        build(|b, v| b.numeric_covariate("x", v.iter().copied().map(Some))),
    );
    assert_rejects_bad_input_with_codes(
        "stratum",
        code,
        build(|b, v| b.stratum("s", v.iter().map(|x| Some(x.to_string())))),
    );
    assert_rejects_bad_input_with_codes(
        "categorical covariate",
        code,
        build(|b, v| b.categorical_covariate("c", v.iter().map(|x| Some(x.to_string())))),
    );
    assert_rejects_bad_input_with_codes(
        "death date",
        code,
        build(|b, v| b.death_date(v.iter().map(|_| Some(date(2020, 1, 1))).collect())),
    );
    assert_rejects_bad_input_with_codes(
        "event date",
        code,
        build(|b, v| b.event_date(v.iter().map(|_| None).collect())),
    );
    assert_rejects_bad_input_with_codes("birth dates", code, |bad: BadInput| {
        let values = spoiled_length(bad, &good)?;
        Some(Cohort::builder(ids(), vec![date(2010, 1, 1); values.len()]).build())
    });
    // NaN is a value of a numeric field, kept as it is.
    let nan = Cohort::builder(ids(), vec![date(2010, 1, 1); ROWS])
        .numeric("x", BadInput::Nan.column(&good).into_iter().map(Some))
        .build();
    assert!(nan.is_ok());
}

#[test]
fn a_cohort_refuses_a_name_used_twice() {
    let built = Cohort::builder(ids(), vec![date(2010, 1, 1); ROWS])
        .stratum("s", (0..ROWS).map(|_| Some("a")))
        .stratum("s", (0..ROWS).map(|_| Some("b")))
        .build();
    assert_input_error_code("duplicate stratum", Concept::Duplicate, || built);
}

fn transition_cohort() -> Vec<RoleTransitionRecord> {
    (0..5_u32)
        .map(|i| {
            let record = BaseRecord::new(code(&format!("p{i}")), date(2010, 1, 1 + i64::from(i)))
                .with_numeric("x", f64::from(i));
            RoleTransitionRecord::from_record(record, (i == 0).then(|| date(2012, 1, 1)))
        })
        .collect()
}

fn run_with_window(records: &[RoleTransitionRecord], window: f64) -> Result<PassOutcome, Error> {
    MatchJob::new_transition(records, Seed(1))
        .with_ratio(MatchRatio::new(1).expect("ratio"))
        .with_constraint(caliper_on_field("x", window))
        .run()
}

#[test]
fn a_caliper_refuses_a_width_that_is_not_finite_or_is_negative() {
    let records = transition_cohort();
    for window in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.5] {
        assert_input_error_code(&format!("caliper {window}"), Concept::Domain, || {
            run_with_window(&records, window)
        });
    }
    run_with_window(&records, 0.0).expect("a zero window is a caliper");
}

#[test]
fn a_date_window_refuses_a_negative_width() {
    let records = transition_cohort();
    let run = |days: i64| {
        MatchJob::new_transition(&records, Seed(1))
            .with_ratio(MatchRatio::new(1).expect("ratio"))
            .with_constraint(DateWindow::on(
                |r: &RoleTransitionRecord| Some(r.record.birth_date),
                days,
            ))
            .run()
    };
    assert_input_error_code("negative date window", Concept::Domain, || run(-1));
    run(0).expect("a zero window");
}

#[test]
fn a_job_refuses_duplicate_ids_and_events_before_birth() {
    let mut twice = transition_cohort();
    twice.push(twice[1].clone());
    assert_input_error_code("duplicate id", Concept::Duplicate, || {
        run_with_window(&twice, 10.0)
    });
    let mut early = transition_cohort();
    early[2].transition_date = Some(date(2009, 1, 1));
    assert_input_error_code("event before birth", Concept::Domain, || {
        run_with_window(&early, 10.0)
    });
}

#[test]
fn a_trial_panel_refuses_bad_columns() {
    let records: Vec<BaseRecord> = (0..2)
        .map(|i| BaseRecord::new(code(&format!("p{i}")), date(2010, 1, 1)))
        .collect();
    let unit = [0_u32, 0, 1, 1];
    let period = [0_i64, 1, 0, 1];
    let key = Panel::new(&unit, &period).expect("a valid key");
    let eligible = [true; 4];
    let treatment = [Some(true), Some(false), Some(false), Some(false)];
    let event = [false; 4];
    let short_eligible = [true; 3];
    assert_input_error_code("short eligibility", Concept::Length, || {
        TrialPanel::builder(&records, key, &short_eligible, &treatment, &event).build()
    });
    let short_treatment = [Some(true); 3];
    assert_input_error_code("short treatment", Concept::Length, || {
        TrialPanel::builder(&records, key, &eligible, &short_treatment, &event).build()
    });
    let short_event = [false; 3];
    assert_input_error_code("short event", Concept::Length, || {
        TrialPanel::builder(&records, key, &eligible, &treatment, &short_event).build()
    });
    let dates = [date(2010, 1, 1); 3];
    assert_input_error_code("short dates", Concept::Length, || {
        TrialPanel::builder(&records, key, &eligible, &treatment, &event)
            .dates(&dates)
            .build()
    });
    let far = [0_u32, 0, 7, 7];
    let far_key = Panel::new(&far, &period).expect("a valid key");
    assert_input_error_code("unit beyond the records", Concept::Domain, || {
        TrialPanel::builder(&records, far_key, &eligible, &treatment, &event).build()
    });
    let twice = vec![records[0].clone(), records[0].clone()];
    assert_input_error_code("duplicate id", Concept::Duplicate, || {
        TrialPanel::builder(&twice, key, &eligible, &treatment, &event).build()
    });
    TrialPanel::builder(&records, key, &eligible, &treatment, &event)
        .build()
        .expect("a valid panel");
}
