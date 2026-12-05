//! Integration tests of epistat-matching, one module per test file, built as
//! one binary: the matching methods against MatchIt and related R packages:
//! nearest, optimal, full, genetic, exact, CEM, subclass, cardinality and the
//! distances.
//!
//! The other targets of this crate hold the rest of its tests by topic, and
//! `tests/compile_fail.rs`, the trybuild suite, is a target of its own. The
//! helpers shared by the targets are in `tests/common`.

#[path = "../common/codes.rs"]
mod codes;
#[path = "../common/r_reference.rs"]
mod r_reference;

mod r_cardinality;
mod r_cem;
mod r_common_support;
mod r_discard_methods;
mod r_distance_matrix;
mod r_distances;
mod r_door;
mod r_door_methods;
mod r_exact;
mod r_full;
mod r_genetic;
mod r_match_pairs;
mod r_nearest;
mod r_nearest_ratio;
mod r_optimal;
mod r_prepared_distances;
mod r_quick;
mod r_reestimate_match;
mod r_std_caliper_field;
mod r_subclass;
mod r_vector_matching;
