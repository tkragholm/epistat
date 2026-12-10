//! Integration tests of epistat-survival, one module per test file, built as
//! one binary: competing risks and multi-state models: Aalen-Johansen, Fine-
//! Gray, Markov and multi-state regression, pseudo-observations, absolute risk,
//! RMST, standardisation, prediction metrics, attributable fractions and
//! relative survival.
//!
//! The other targets of this crate hold the rest of its tests by topic. The
//! helper modules shared by the targets are folders directly under `tests/`.

#[path = "../absrisk_naive/mod.rs"]
mod absrisk_naive;
#[path = "../engine/mod.rs"]
#[expect(
    dead_code,
    reason = "the shared specifications serve several targets, and none uses all of them"
)]
mod common;
#[path = "../golden_values/mod.rs"]
mod golden_values;
#[path = "../influence_bound/mod.rs"]
mod influence_bound;
#[path = "../relsurv_sim/mod.rs"]
mod relsurv_sim;

mod absrisk_checks;
mod golden_aalen_johansen;
mod golden_af;
mod golden_fine_gray;
mod golden_markov;
mod golden_multistate;
mod golden_relsurv;
mod golden_relsurv_scale;
mod markov_data;
mod metrics_censoring_ties;
mod metrics_checks;
mod metrics_gaps_checks;
mod msreg_checks;
mod msreg_more_checks;
mod multistate_data;
mod pseudo_checks;
mod pseudo_states_checks;
mod r_aalen_johansen;
mod r_aalen_johansen_variance;
mod r_absrisk;
mod r_af;
mod r_fine_gray;
mod r_markov;
mod r_metrics_counting;
mod r_metrics_gaps;
mod r_metrics_recalibration;
mod r_metrics_score;
mod r_metrics_survival;
mod r_msreg;
mod r_msreg_more;
mod r_multistate;
mod r_multistate_variance;
mod r_pseudo;
mod r_pseudo_glm;
mod r_pseudo_ipcw;
mod r_pseudo_states;
mod r_pyears;
mod r_ratetable;
mod r_relsurv;
mod r_relsurv_extras;
mod r_rmst;
mod r_rmst_covariates;
mod r_standardise;
mod relsurv_checks;
mod relsurv_extras_checks;
mod rmst_checks;
mod standardise_checks;
mod standardise_edges;
mod threads_aalen_johansen;
mod threads_aalen_johansen_advance;
mod threads_aalen_johansen_variance;
mod threads_absrisk;
mod threads_af;
mod threads_fine_gray;
mod threads_markov;
mod threads_metrics;
mod threads_metrics_gaps;
mod threads_msreg;
mod threads_msreg_more;
mod threads_multistate;
mod threads_multistate_variance;
mod threads_pseudo;
mod threads_pseudo_ipcw;
mod threads_pseudo_states;
mod threads_pyears;
mod threads_relsurv;
mod threads_rmst;
mod threads_rmst_covariates;
mod threads_standardise;
