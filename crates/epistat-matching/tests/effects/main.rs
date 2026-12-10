//! Integration tests of epistat-matching, one module per test file, built as
//! one binary: balance, weights, effect estimates and sensitivity analyses
//! after matching, and the propensity models.
//!
//! The other targets of this crate hold the rest of its tests by topic, and
//! `tests/compile_fail.rs`, the trybuild suite, is a target of its own. The
//! helpers shared by the targets are in `tests/common`.

#[path = "../common/codes.rs"]
mod codes;
#[path = "../common/mod.rs"]
mod common;
#[path = "../common/r_reference.rs"]
mod r_reference;

use epistat_matching::effects::MatchedSample;

/// The sample of matched rows of a data set as R gives them: `rows` from 1,
/// each row's weight and set, the treatment, outcome and covariates of every
/// row of the data. Rows of weight 0 are left out, as `match_data()` leaves
/// them out, and each row is its own unit.
fn sample_of_rows(
    rows: &[usize],
    weight: &[f64],
    set: &[Option<usize>],
    treated: &[bool],
    outcome: &[f64],
    covariates: &[&[f64]],
) -> MatchedSample {
    let keep: Vec<usize> = (0..rows.len()).filter(|&i| weight[i] > 0.0).collect();
    let row = |i: usize| rows[i] - 1;
    MatchedSample::new(
        keep.iter().map(|&i| treated[row(i)]).collect(),
        keep.iter().map(|&i| weight[i]).collect(),
        keep.iter().map(|&i| outcome[row(i)]).collect(),
        covariates
            .iter()
            .map(|column| keep.iter().map(|&i| column[row(i)]).collect())
            .collect(),
        keep.iter().map(|&i| set[i]).collect(),
        keep.iter().map(|&i| row(i)).collect(),
    )
    .expect("a valid sample")
}

mod effects_end_to_end;
mod engine_balance;
mod from_matched;
mod matched_tables;
mod r_abadie_imbens;
mod r_cbps;
mod r_cv_glmnet;
mod r_effects;
mod r_effects_bootstrap;
mod r_eqq;
mod r_exposure_density;
mod r_glmnet;
mod r_matched_balance;
mod r_matchthem;
mod r_propensity;
mod r_rosenbaum_methods;
mod r_sensitivity;
mod sensitivity_end_to_end;
mod threads_abadie_imbens;
mod threads_effects;
mod threads_enet_cv;

/// The coefficients of the outcome model of an effect estimate, in the
/// order of its coefficient table.
///
/// # Panics
///
/// When the estimate has no coefficient table or a term no estimate.
#[must_use]
pub fn coefficients_of(out: &epistat_matching::effects::EffectEstimates) -> Vec<f64> {
    use epistat_core::Tidy;
    out.tidy()
        .expect("the coefficient table")
        .terms()
        .iter()
        .map(|term| term.estimate.as_ref().expect("an estimated term").estimate)
        .collect()
}
