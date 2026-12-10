//! The integration tests of epistat-did, one module per test file, built as one
//! binary.

#[path = "common/feols_bound.rs"]
mod feols_bound;
#[path = "common/att_gt_rows.rs"]
#[cfg_attr(
    not(feature = "parity-tests"),
    expect(dead_code, reason = "the parity tests use the rest of the module")
)]
mod rows;
#[path = "common/switching.rs"]
mod switching;

mod bad_input;
mod dcdh_properties;
mod doors;
mod drdid_rc_sign;
mod efficient_influence;
mod event_curve;
mod fingerprint;
mod fixed_baseline;
mod imputation_properties;
mod missing_properties;
#[cfg(feature = "parity-tests")]
mod parity;
mod parity_acrt;
mod parity_aggte;
#[cfg(feature = "parity-tests")]
mod parity_att_gt_rules;
mod parity_bacon;
#[cfg(feature = "parity-tests")]
mod parity_cs_panel;
mod parity_dcdh;
mod parity_dcdh_options;
#[cfg(feature = "parity-tests")]
mod parity_drdid_improved;
#[cfg(feature = "parity-tests")]
mod parity_drdid_rc_efficient;
mod parity_efficient;
mod parity_etwfe;
mod parity_etwfe_glm;
mod parity_fe_intervals;
mod parity_imputation;
#[cfg(feature = "parity-tests")]
mod parity_ipw_or;
mod parity_missing;
mod parity_sunab;
mod parity_synthdid;
mod parity_twfe;
mod propensity_convergence;
mod study_path;
