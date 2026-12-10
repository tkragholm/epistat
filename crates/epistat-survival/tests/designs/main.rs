//! Integration tests of epistat-survival, one module per test file, built as
//! one binary: study designs, weighting and data handling: case-cohort, nested
//! case-control, SCCS, case-crossover, inverse probability weights, clone-
//! censor-weight and trial emulation, AIPW survival, Lexis splitting,
//! reshaping, survfit, survdiff, survcheck and the study path.
//!
//! The other targets of this crate hold the rest of its tests by topic. The
//! helper modules shared by the targets are folders directly under `tests/`.

#[path = "../aipw_surv_sim/mod.rs"]
mod aipw_surv_sim;
#[path = "../ccw_run/mod.rs"]
mod ccw_run;
#[path = "../treatment_sim/mod.rs"]
mod treatment_sim;
#[path = "../trial_msm_run/mod.rs"]
mod trial_msm_run;

mod aipw_spec_nuisance;
mod aipw_surv_grid;
mod bad_input;
mod casecohort_checks;
mod crossover_checks;
mod crossover_controls;
mod golden_aipw_surv;
mod golden_aipw_surv_variants;
mod golden_casecohort;
mod golden_clone_censor_weight;
mod golden_crossover;
mod golden_ncc;
mod golden_sccs;
mod golden_trial_msm;
mod golden_trials_scale;
mod golden_weighting_response;
mod golden_weighting_treatment;
mod influence_extensions;
mod iptw;
mod iptw_km_spec;
mod lexis_edges;
mod lexis_separation;
mod ncc_checks;
mod r_adjusted_rmst;
mod r_aipw_surv;
mod r_apc;
mod r_casecohort;
mod r_clone_censor_weight;
mod r_clone_spec;
mod r_clone_strategies;
mod r_crossover;
mod r_crossover_strata;
mod r_influence_ext;
mod r_initiators;
mod r_lexis;
mod r_ncc;
mod r_overlap;
mod r_reshape;
mod r_sccs;
mod r_sccs_calendar;
mod r_sccs_eventdep;
mod r_sccs_semi;
mod r_surv2;
mod r_survcheck;
mod r_survdiff;
mod r_survfit;
mod r_trial_competing;
mod r_trial_msm;
mod r_weighting;
mod r_weighting_estimated;
mod r_weighting_ipcw;
mod r_weighting_km;
mod r_weighting_pooled;
mod r_weighting_response;
mod r_weighting_treatment;
mod reshape_rules;
mod sccs_checks;
mod study_path;
mod survdiff_edges;
mod threads_aipw_surv;
mod threads_casecohort;
mod threads_clone_censor_weight;
mod threads_crossover;
mod threads_influence_extensions;
mod threads_lexis;
mod threads_ncc;
mod threads_reshape;
mod threads_sccs;
mod threads_surv2;
mod threads_survcheck;
mod threads_survdiff;
mod threads_survfit;
mod threads_survfit_times;
mod threads_trial_msm;
mod threads_weighting;
mod threads_weighting_estimated;
mod threads_weighting_treatment;
mod weighting_checks;
mod weighting_estimated_checks;
