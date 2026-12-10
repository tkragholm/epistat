//! The comparisons with R that read the engine's balance tables on records,
//! the spec or the propensity step, which are the crate's own and back the
//! doors, so they are unit tests. They share the integration tests' helpers
//! in `tests/common` and read the references in `tests/data`.

#[path = "../tests/common/codes.rs"]
mod codes;
#[path = "../tests/common/r_reference.rs"]
mod r_reference;

mod effective_sample_size;
mod golden_balance_scale;
mod r_atc;
mod r_balance;
mod r_balance_weights;
mod r_discard_methods;
mod r_quick;
mod r_reestimate_match;
mod r_std_caliper_field;
