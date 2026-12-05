//! Integration tests of epistat-matching, one module per test file, built as
//! one binary: risk-set matching, trial emulation, fine balance, the golden
//! cohorts and the study path.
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
#[path = "../common/trial_panel.rs"]
mod trial_panel;

mod arrow;
mod cohort_rows;
mod fine_balance_brute;
mod golden;
mod newcomer_task5;
mod r_ccwc;
mod r_fine_balance;
mod r_risk_set_common_support;
mod r_trial_chain;
mod r_trial_emulation;
mod r_trial_limits;
mod r_trial_varying;
mod risk_set_contracts;
mod risk_set_door;
mod study_path;
