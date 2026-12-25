//! The integration tests of epistat-semicontinuous, one module per test file,
//! built as one binary.
//!
//! `tests/serial_inner.rs` is a target of its own: it runs its own binary
//! again under several `RAYON_NUM_THREADS` values.

mod bad_input;
mod borrowed_equivalence;
mod convergence;
mod cost_contrast;
mod dense_designs;
mod determinism;
mod estimator_fingerprints;
mod fit_golden;
mod fits;
mod mtp_robustness;
mod mtp_workflow;
mod prepared_designs;
mod robust_se;
mod study_path;
mod tweedie_reference;
mod weighted_loglik;
mod weighted_tweedie;
