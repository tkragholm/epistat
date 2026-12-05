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

mod effective_sample_size;
mod effects_end_to_end;
mod engine_balance;
mod from_matched;
mod golden_balance_scale;
mod matched_tables;
mod r_abadie_imbens;
mod r_atc;
mod r_balance;
mod r_balance_weights;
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
