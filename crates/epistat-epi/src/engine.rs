//! The slice and view forms of epi's specifications, for callers that hold
//! the values of each group or the columns of a model already, such as
//! other crates' matching and weighting code. A table goes through the
//! specification's own door, as
//! [`BalanceTable::apply`](crate::balance::BalanceTable::apply).

pub mod balance;

pub use crate::exact_logistic::data::ExactData;
