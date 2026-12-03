//! Case definitions read off diagnosis codes: each the code list of a
//! published definition and the rule that turns a person's diagnoses into a
//! case.
//!
//! [`severe_chronic_disease`] is one published definition. [`code_list`] is
//! the rule for a definition the caller declares as ordered lists of code
//! prefixes, and the summary of a person's qualifying diagnoses that goes with
//! it.

pub mod code_list;
pub mod severe_chronic_disease;
