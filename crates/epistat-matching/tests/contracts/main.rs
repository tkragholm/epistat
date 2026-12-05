//! Integration tests of epistat-matching, one module per test file, built as
//! one binary: the API: input errors, specifications, options, engine
//! contracts, scores and thread counts.
//!
//! The other targets of this crate hold the rest of its tests by topic, and
//! `tests/compile_fail.rs`, the trybuild suite, is a target of its own. The
//! helpers shared by the targets are in `tests/common`.

#[path = "../common/codes.rs"]
mod codes;
#[path = "../common/mod.rs"]
mod common;
#[path = "../common/trial_panel.rs"]
mod trial_panel;

mod bad_input;
mod cardinality_brute;
mod engine_contracts;
mod input_errors;
mod optimal_scale;
mod options_serde;
mod score_inputs;
mod scores_by_position;
mod spec;
mod spec_validation;
mod threads;
mod threads_multi;
