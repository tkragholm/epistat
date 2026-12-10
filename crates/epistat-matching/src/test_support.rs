//! The helpers of the integration tests in `tests/common`, loaded once for
//! the unit tests that need the crate's private items.

#[path = "../tests/common/codes.rs"]
pub(crate) mod codes;
#[path = "../tests/common/mod.rs"]
pub(crate) mod common;
#[path = "../tests/common/r_reference.rs"]
pub(crate) mod r_reference;
#[path = "../tests/common/trial_panel.rs"]
pub(crate) mod trial_panel;
