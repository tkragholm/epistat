//! The engine run of an imputation with `mice`'s controls, as the tests call
//! it.

use epistat_core::Table;
use epistat_impute::engine::{ImputeModels, Incomplete};
use epistat_impute::{Impute, Imputed, Result, Seed};

/// The number of data sets and iterations of a run, `mice`'s `m` and `maxit`,
/// whose defaults are 5.
#[derive(Clone, Copy, Debug)]
pub struct ImputeOptions {
    pub m: usize,
    pub max_iterations: usize,
}

impl Default for ImputeOptions {
    fn default() -> Self {
        Self {
            m: 5,
            max_iterations: 5,
        }
    }
}

/// The imputation of `data` by `models` with the controls `options` and
/// `seed`.
pub fn impute(
    data: &Incomplete,
    models: &ImputeModels,
    options: &ImputeOptions,
    seed: Seed,
) -> Result<Imputed> {
    Impute::new(seed)
        .m(options.m)
        .max_iterations(options.max_iterations)
        .apply_data(data, models)
}

/// The columns of a completed table of engine data, which the imputation
/// writes as `f64` columns, in order.
pub fn columns(table: &Table<'_>) -> Vec<Vec<f64>> {
    table
        .names()
        .map(|name| table.f64(name).expect("a number column").values().to_vec())
        .collect()
}
