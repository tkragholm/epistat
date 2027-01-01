//! Integration tests of epistat-survival, one module per test file, built as
//! one binary: Cox regression, frailty, parametric survival (survreg, flexible
//! parametric and Royston-Parmar models), concordance and Yates means.
//!
//! The other targets of this crate hold the rest of its tests by topic. The
//! helper modules shared by the targets are folders directly under `tests/`.

#[path = "../engine/mod.rs"]
#[expect(
    dead_code,
    reason = "the shared specifications serve several targets, and none uses all of them"
)]
mod common;
mod cox_anova_checks;
mod cox_control;
mod cox_curve_checks;
mod cox_exact_checks;
mod cox_fit_access;
mod cox_residuals_edges;
mod cox_survdata;
mod cox_tt;
mod flexpar_checks;
mod frailty_checks;
mod frailty_lognormal_checks;
mod golden_cox;
mod golden_cox_scale;
mod golden_flexpar;
mod golden_frailty;
mod golden_frailty_lognormal;
mod monotone_callers;
mod r_concordance;
mod r_cox;
mod r_cox_anova;
mod r_cox_control;
mod r_cox_curve;
mod r_cox_exact;
mod r_cox_null;
mod r_cox_predict;
mod r_cox_predict_martingale;
mod r_cox_residuals;
mod r_cox_tt;
mod r_flexpar;
mod r_frailty;
mod r_frailty_lognormal;
mod r_informative;
mod r_royston;
mod r_survreg;
mod r_survreg_extra;
mod r_timefix;
mod r_yates;
mod royston_checks;
mod survreg_checks;
mod survreg_extra_checks;
mod threads_concordance;
mod threads_cox;
mod threads_cox_anova;
mod threads_cox_control;
mod threads_cox_curve;
mod threads_cox_exact;
mod threads_cox_null;
mod threads_cox_predict;
mod threads_cox_predict_martingale;
mod threads_cox_residuals;
mod threads_cox_tt;
mod threads_flexpar;
mod threads_frailty;
mod threads_royston;
mod threads_survreg;
mod threads_survreg_extra;
mod threads_yates;
mod undefined_covariance;
mod yates_edges;
