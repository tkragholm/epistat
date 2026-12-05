//! The integration tests of epistat-matching, one module per test file, built
//! as one binary.
//!
//! `tests/compile_fail.rs`, the trybuild suite, is a target of its own.

#[path = "common/codes.rs"]
mod codes;
mod common;
#[path = "common/r_reference.rs"]
mod r_reference;
#[path = "common/trial_panel.rs"]
mod trial_panel;

mod arrow;
mod bad_input;
mod cardinality_brute;
mod cohort_rows;
mod effective_sample_size;
mod effects_end_to_end;
mod engine_balance;
mod engine_contracts;
mod fine_balance_brute;
mod from_matched;
mod golden;
mod golden_balance_scale;
mod input_errors;
mod matched_tables;
mod newcomer_task5;
mod optimal_scale;
mod options_serde;
mod r_abadie_imbens;
mod r_atc;
mod r_balance;
mod r_balance_weights;
mod r_cardinality;
mod r_cbps;
mod r_ccwc;
mod r_cem;
mod r_common_support;
mod r_cv_glmnet;
mod r_discard_methods;
mod r_distance_matrix;
mod r_distances;
mod r_door;
mod r_door_methods;
mod r_effects;
mod r_effects_bootstrap;
mod r_eqq;
mod r_exact;
mod r_exposure_density;
mod r_fine_balance;
mod r_full;
mod r_genetic;
mod r_glmnet;
mod r_match_pairs;
mod r_matched_balance;
mod r_matchthem;
mod r_nearest;
mod r_nearest_ratio;
mod r_optimal;
mod r_prepared_distances;
mod r_propensity;
mod r_quick;
mod r_reestimate_match;
mod r_risk_set_common_support;
mod r_rosenbaum_methods;
mod r_sensitivity;
mod r_std_caliper_field;
mod r_subclass;
mod r_trial_chain;
mod r_trial_emulation;
mod r_trial_limits;
mod r_trial_varying;
mod r_vector_matching;
mod risk_set_contracts;
mod risk_set_door;
mod score_inputs;
mod scores_by_position;
mod sensitivity_end_to_end;
mod spec;
mod spec_validation;
mod study_path;
mod threads;
mod threads_abadie_imbens;
mod threads_effects;
mod threads_enet_cv;
mod threads_multi;
