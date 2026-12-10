use std::borrow::Cow;

use epistat_core::Seed;
use epistat_kernels::math;
use epistat_rng::{Stream, replicate_seed, splitmix64};
use rayon::prelude::*;

use crate::data::{Column, Incomplete};
use crate::error::{Error, Result, at_least_one, length};
use crate::parts::{
    SortedDonors, augmentation_of, class_from_uniform, class_probabilities, design_matrix,
    draw_coefficients, draw_linear, linear_fit, logistic_fit, multinomial_fit,
};
use crate::spec::{ImputeMethod, ImputeModels, ImputeOptions, MatchType};

/// The imputed values of every incomplete column, the diagnostics of the
/// chains and what the imputation had to repair.
///
/// Only the imputed cells are stored, as `mids$imp` of `mice` does, not `m`
/// copies of the data. The result keeps the data it was imputed from, shared
/// and not copied, so [`table`](Imputed::table) builds a completed data set
/// and [`pool`](Imputed::pool) and [`pool_fits`](Imputed::pool_fits) analyse
/// them without being handed the data again.
#[derive(Clone, Debug)]
pub struct Imputed {
    m: usize,
    max_iterations: usize,
    missing_rows: Vec<Vec<usize>>,
    values: Vec<Vec<Vec<f64>>>,
    chain_mean: Vec<Vec<f64>>,
    chain_variance: Vec<Vec<Option<f64>>>,
    n_aliased_dropped: usize,
    n_augmented: usize,
    data: Incomplete,
    /// How each column is written back into a table, for data read from
    /// one.
    pub(crate) forms: Option<std::sync::Arc<[crate::door::Form]>>,
}

impl Imputed {
    /// The same imputation with the imputed values of the continuous column
    /// `column` shifted by `delta`, the observed values unchanged: the delta
    /// adjustment of a sensitivity analysis to data missing not at random,
    /// as a `post` processing `imp[[j]][, i] + delta` in `mice` does after
    /// the imputation. The other columns' imputations, drawn with the
    /// unshifted values as predictors, are kept.
    ///
    /// ```
    /// use epistat_core::{Seed, Table};
    /// use epistat_impute::Impute;
    ///
    /// let x: Vec<Option<f64>> =
    ///     (0..40).map(|i| (i % 6 != 0).then(|| f64::from(i % 7))).collect();
    /// let y: Vec<f64> = (0..40).map(|i| 1.0 + 0.5 * f64::from(i % 7)).collect();
    /// let data = Table::builder().col("x", &x).col("y", &y).build()?;
    /// let imputed = Impute::new(Seed(7)).apply(&data)?;
    /// let lower = imputed.shifted("x", -0.5)?;
    /// let (a, b) = (imputed.table(0)?, lower.table(0)?);
    /// assert_eq!(b.f64("x")?.values()[0], a.f64("x")?.values()[0] - 0.5);
    /// assert_eq!(b.f64("x")?.values()[1], a.f64("x")?.values()[1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::UnknownColumn`] for a name no column has,
    /// [`Error::WrongType`] for a column that is not continuous, and
    /// [`Error::Input`] for a `delta` that is not finite.
    pub fn shifted(&self, column: &str, delta: f64) -> Result<Self> {
        if !delta.is_finite() {
            return Err(epistat_core::InputError::NotFinite {
                what: "delta",
                row: 0,
                column: None,
            }
            .into());
        }
        let j = self.data.column(column)?;
        if !matches!(self.data.columns()[j], Column::Continuous(_)) {
            return Err(Error::WrongType { column: j });
        }
        let mut shifted = self.clone();
        for set in &mut shifted.values[j] {
            for value in set {
                *value += delta;
            }
        }
        Ok(shifted)
    }

    /// The data that were imputed, with their missing cells.
    #[must_use]
    pub const fn data(&self) -> &Incomplete {
        &self.data
    }

    /// The number of data sets.
    #[must_use]
    pub const fn m(&self) -> usize {
        self.m
    }

    /// The number of iterations of each chain.
    #[must_use]
    pub const fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// For each column the rows that were missing, in increasing order.
    /// Empty for a complete column.
    #[must_use]
    pub fn missing_rows(&self) -> &[Vec<usize>] {
        &self.missing_rows
    }

    /// The imputed values, by column, data set and missing cell in the order
    /// of [`missing_rows`](Self::missing_rows). A binary or categorical
    /// value is its code.
    #[must_use]
    pub fn values(&self) -> &[Vec<Vec<f64>>] {
        &self.values
    }

    /// The mean of the imputed cells of each column after each iteration, by
    /// column and then data set times `max_iterations` plus iteration, as
    /// the chain means of `mice`.
    #[must_use]
    pub fn chain_mean(&self) -> &[Vec<f64>] {
        &self.chain_mean
    }

    /// The variance of the imputed cells, laid out as
    /// [`chain_mean`](Self::chain_mean), `None` where fewer than two cells
    /// are imputed.
    #[must_use]
    pub fn chain_variance(&self) -> &[Vec<Option<f64>>] {
        &self.chain_variance
    }

    /// The number of regressions fitted with a column of the design left out
    /// because it was a linear combination of earlier ones.
    #[must_use]
    pub const fn n_aliased_dropped(&self) -> usize {
        self.n_aliased_dropped
    }

    /// The number of regressions that had the rows of `mice:::augment` added.
    #[must_use]
    pub const fn n_augmented(&self) -> usize {
        self.n_augmented
    }
}

struct Context<'a> {
    data: &'a Incomplete,
    spec: &'a ImputeModels,
    options: &'a ImputeOptions,
    seed: u64,
    observed: Vec<Vec<usize>>,
    missing: Vec<Vec<usize>>,
    /// The values of each complete column as numbers, shared by the chains,
    /// `None` for an incomplete column and for every column when a passive
    /// method needs the whole completed data of each chain.
    shared: Vec<Option<Vec<f64>>>,
}

/// The completed data of one chain. Without a passive method a chain holds its
/// own copy of the incomplete columns only and reads the complete ones from
/// the copy the chains share.
enum Completed<'a> {
    Shared(Vec<Cow<'a, [f64]>>),
    Full(Vec<Vec<f64>>),
}

impl Completed<'_> {
    fn column(&self, j: usize) -> &[f64] {
        match self {
            Self::Shared(c) => &c[j],
            Self::Full(c) => &c[j],
        }
    }

    fn column_mut(&mut self, j: usize) -> &mut [f64] {
        match self {
            Self::Shared(c) => c[j].to_mut(),
            Self::Full(c) => &mut c[j],
        }
    }

    /// Every column, for a passive method.
    fn full(&self) -> Option<&[Vec<f64>]> {
        match self {
            Self::Shared(_) => None,
            Self::Full(c) => Some(c),
        }
    }
}

struct ChainOutput {
    values: Vec<Vec<f64>>,
    mean: Vec<Vec<f64>>,
    variance: Vec<Vec<Option<f64>>>,
    aliased: usize,
    augmented: usize,
}

/// Imputes the missing cells of `data` by chained equations, with the draws
/// from the streams of `seed`.
///
/// Each chain starts from a random draw of an observed value for every missing
/// cell. An iteration then visits the incomplete columns in `spec.visit_order`:
/// the column is regressed on its predictors as currently completed, using the
/// rows where it is observed, and its missing cells are replaced by draws from
/// the fitted model. After `max_iterations` iterations the missing cells are
/// the imputation. The `m` chains are independent. A draw depends only on
/// `seed`, the chain, the iteration, the column and the row. See the crate
/// documentation for the methods, the streams and the survival predictors.
///
/// # Errors
///
/// [`Error`]: no data set or iteration, a method list or predictor list
/// that does not fit the data, an incomplete column without a method or a
/// complete one with a method, a column with no observed value, a method that
/// does not apply to the column's type, a column with too few observed rows
/// for its model, a categorical level that never occurs among the observed
/// values, a regression that did not converge, and a covariance that is not
/// positive definite.
pub(crate) fn impute(
    data: &Incomplete,
    spec: &ImputeModels,
    options: &ImputeOptions,
    seed: Seed,
) -> Result<Imputed> {
    let seed = seed.value();
    validate(data, spec, options)?;
    let n_columns = data.n_columns();
    let observed: Vec<Vec<usize>> = (0..n_columns)
        .map(|j| {
            (0..data.rows())
                .filter(|&r| !data.missing(j).get(r))
                .collect()
        })
        .collect();
    let missing: Vec<Vec<usize>> = (0..n_columns).map(|j| data.missing(j).rows()).collect();
    let passive = spec
        .methods
        .iter()
        .any(|m| matches!(m, Some(ImputeMethod::Passive(_))));
    let shared = (0..n_columns)
        .map(|j| {
            (!passive && missing[j].is_empty()).then(|| {
                (0..data.rows())
                    .map(|r| data.columns()[j].value(r))
                    .collect()
            })
        })
        .collect();
    let ctx = Context {
        data,
        spec,
        options,
        seed,
        observed,
        missing,
        shared,
    };
    let chains: Vec<ChainOutput> = (0..options.m)
        .into_par_iter()
        .map(|chain| run_chain(&ctx, chain))
        .collect::<Result<_>>()?;

    let m = options.m;
    let maxit = options.max_iterations;
    let mut values = vec![Vec::with_capacity(m); n_columns];
    let mut chain_mean = vec![Vec::with_capacity(m * maxit); n_columns];
    let mut chain_variance = vec![Vec::with_capacity(m * maxit); n_columns];
    let (mut aliased, mut augmented) = (0, 0);
    for mut chain in chains {
        aliased += chain.aliased;
        augmented += chain.augmented;
        for j in 0..n_columns {
            values[j].push(std::mem::take(&mut chain.values[j]));
            chain_mean[j].extend_from_slice(&chain.mean[j]);
            chain_variance[j].extend_from_slice(&chain.variance[j]);
        }
    }
    Ok(Imputed {
        m,
        max_iterations: maxit,
        missing_rows: ctx.missing,
        values,
        chain_mean,
        chain_variance,
        n_aliased_dropped: aliased,
        n_augmented: augmented,
        data: data.clone(),
        forms: None,
    })
}

fn validate(data: &Incomplete, spec: &ImputeModels, options: &ImputeOptions) -> Result<()> {
    at_least_one("m", options.m)?;
    at_least_one("max_iterations", options.max_iterations)?;
    let n = data.n_columns();
    length("methods", n, spec.methods.len())?;
    length("predictors", n, spec.predictors.len())?;
    let incomplete: Vec<usize> = (0..n).filter(|&j| data.missing(j).count() > 0).collect();
    let mut visited = spec.visit_order.clone();
    visited.sort_unstable();
    if visited != incomplete {
        return Err(Error::VisitOrder);
    }
    for (j, method) in spec.methods.iter().enumerate() {
        let missing = data.missing(j).count();
        let column = &data.columns()[j];
        match (method, missing) {
            (None, 0) => {}
            (Some(_), 0) => return Err(Error::MethodOnComplete { column: j }),
            (None, _) => return Err(Error::NoMethod { column: j }),
            (Some(method), _) => {
                if missing == data.rows() {
                    return Err(Error::NothingObserved { column: j });
                }
                let fits = matches!(
                    (method, column),
                    (
                        ImputeMethod::Norm | ImputeMethod::Pmm { .. } | ImputeMethod::Passive(_),
                        Column::Continuous(_)
                    ) | (ImputeMethod::Logreg, Column::Binary(_))
                        | (ImputeMethod::Polyreg { .. }, Column::Nominal { .. })
                        | (ImputeMethod::Sample, _)
                );
                if !fits {
                    return Err(Error::WrongType { column: j });
                }
                if matches!(method, ImputeMethod::Pmm { donors: 0, .. }) {
                    return Err(Error::NoDonors { column: j });
                }
            }
        }
    }
    for (j, predictors) in spec.predictors.iter().enumerate() {
        let mut seen = vec![false; n];
        for &k in predictors {
            if k >= n || k == j || seen[k] {
                return Err(Error::Predictor {
                    column: j,
                    predictor: k,
                });
            }
            seen[k] = true;
        }
    }
    // Every level of a categorical column that is imputed or used to impute
    // must occur among the observed values.
    for j in 0..n {
        let used = data.missing(j).count() > 0
            || spec
                .predictors
                .iter()
                .enumerate()
                .any(|(i, p)| spec.methods[i].is_some() && p.contains(&j));
        if let (true, Column::Nominal { codes, levels }) = (used, &data.columns()[j]) {
            let mut seen = vec![false; *levels];
            for r in (0..data.rows()).filter(|&r| !data.missing(j).get(r)) {
                seen[codes[r] as usize] = true;
            }
            if let Some(level) = seen.iter().position(|&s| !s) {
                return Err(Error::EmptyLevel { column: j, level });
            }
        }
    }
    Ok(())
}

/// The level of a categorical code stored as a number.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a code is a small non-negative whole number"
)]
const fn code(value: f64) -> usize {
    value as usize
}

/// The seed of one column in one iteration of one chain.
fn column_seed(seed: u64, chain: usize, iteration: usize, column: usize) -> u64 {
    let mut s = splitmix64(seed);
    for part in [chain, iteration, column] {
        s = replicate_seed(Seed(s), part as u64).value();
    }
    s
}

/// The seed of the draws that belong to the column as a whole, such as the
/// parameters of its model, which no row index takes.
const PARAMETER_ROW: u64 = u64::MAX;

fn row_stream(column_seed: u64, row: usize) -> Stream {
    Stream::seeded(replicate_seed(Seed(column_seed), row as u64))
}

fn run_chain(ctx: &Context<'_>, chain: usize) -> Result<ChainOutput> {
    let (data, spec, options, seed) = (ctx.data, ctx.spec, ctx.options, ctx.seed);
    let n_columns = data.n_columns();
    let maxit = options.max_iterations;
    let own = |j: usize| -> Vec<f64> {
        (0..data.rows())
            .map(|r| data.columns()[j].value(r))
            .collect()
    };
    let mut completed = if ctx.shared.iter().any(Option::is_some) {
        Completed::Shared(
            (0..n_columns)
                .map(|j| {
                    ctx.shared[j]
                        .as_deref()
                        .map_or_else(|| Cow::Owned(own(j)), Cow::Borrowed)
                })
                .collect(),
        )
    } else {
        Completed::Full((0..n_columns).map(own).collect())
    };
    // Starting values: a random observed value for each missing cell.
    for j in 0..n_columns {
        let (obs, mis) = (&ctx.observed[j], &ctx.missing[j]);
        if mis.is_empty() {
            continue;
        }
        let column = completed.column_mut(j);
        let seed = column_seed(seed, chain, 0, j);
        let draws: Vec<f64> = mis
            .par_iter()
            .with_min_len(4096)
            .map(|&r| column[obs[row_stream(seed, r).below(obs.len())]])
            .collect();
        for (&r, v) in mis.iter().zip(draws) {
            column[r] = v;
        }
    }
    let mut out = ChainOutput {
        values: vec![Vec::new(); n_columns],
        mean: vec![Vec::with_capacity(maxit); n_columns],
        variance: vec![Vec::with_capacity(maxit); n_columns],
        aliased: 0,
        augmented: 0,
    };
    for iteration in 1..=maxit {
        for &j in &spec.visit_order {
            let column_seed = column_seed(seed, chain, iteration, j);
            let cells = impute_column(ctx, &completed, j, column_seed, &mut out)?;
            let column = completed.column_mut(j);
            for (&r, &v) in ctx.missing[j].iter().zip(&cells) {
                column[r] = v;
            }
            let (mean, variance) = moments(&cells);
            out.mean[j].push(mean);
            out.variance[j].push(variance);
        }
    }
    for j in 0..n_columns {
        let column = completed.column(j);
        out.values[j] = ctx.missing[j].iter().map(|&r| column[r]).collect();
    }
    Ok(out)
}

fn moments(values: &[f64]) -> (f64, Option<f64>) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, None);
    }
    let ss: f64 = values.iter().map(|v| (v - mean) * (v - mean)).sum();
    (mean, Some(ss / (n - 1.0)))
}

/// The predictors of column `j` as numeric columns without an intercept:
/// indicators for the levels of a nominal predictor after the first, and the
/// completed columns themselves for the others.
fn predictor_columns<'c>(
    data: &Incomplete,
    completed: &'c Completed<'_>,
    predictors: &[usize],
) -> Vec<Cow<'c, [f64]>> {
    let mut out = Vec::new();
    for &k in predictors {
        match &data.columns()[k] {
            Column::Nominal { levels, .. } => {
                for level in 1..*levels {
                    let target = level as f64;
                    out.push(Cow::Owned(
                        completed
                            .column(k)
                            .iter()
                            .map(|&v| f64::from(u8::from((v - target).abs() < 0.5)))
                            .collect(),
                    ));
                }
            }
            _ => out.push(Cow::Borrowed(completed.column(k))),
        }
    }
    out
}

fn predict(columns: &[Cow<'_, [f64]>], rows: &[usize], beta: &[f64]) -> Vec<f64> {
    rows.iter()
        .map(|&r| {
            let mut s = beta[0];
            for (k, col) in columns.iter().enumerate() {
                s += beta[k + 1] * col[r];
            }
            s
        })
        .collect()
}

fn impute_column(
    ctx: &Context<'_>,
    completed: &Completed<'_>,
    j: usize,
    seed: u64,
    out: &mut ChainOutput,
) -> Result<Vec<f64>> {
    let (data, spec) = (ctx.data, ctx.spec);
    let (obs, mis) = (&ctx.observed[j], &ctx.missing[j]);
    let method = spec.methods[j].as_ref().expect("validated");
    let y_obs: Vec<f64> = obs.iter().map(|&r| data.columns()[j].value(r)).collect();
    let uniform = |row: usize| row_stream(seed, row).uniform();

    match method {
        ImputeMethod::Sample => Ok(mis
            .iter()
            .map(|&r| y_obs[row_stream(seed, r).below(y_obs.len())])
            .collect()),
        ImputeMethod::Passive(f) => {
            let column = f.call(
                completed
                    .full()
                    .expect("a passive method keeps every column"),
            );
            if column.len() != data.rows() || mis.iter().any(|&r| !column[r].is_finite()) {
                return Err(Error::Passive { column: j });
            }
            Ok(mis.iter().map(|&r| column[r]).collect())
        }
        ImputeMethod::Norm | ImputeMethod::Pmm { .. } => {
            let cols = predictor_columns(data, completed, &spec.predictors[j]);
            let x = design_matrix(&cols, obs);
            let fit = linear_fit(x.as_ref(), &y_obs, j)?;
            drop(x);
            out.aliased += usize::from(fit.n_active() < fit.active.len());
            let mut stream = Stream::seeded(replicate_seed(Seed(seed), PARAMETER_ROW));
            let chi = stream.chi_square(fit.df)?;
            let mut z = vec![0.0; fit.n_active()];
            stream.fill_normals(&mut z);
            let draw = draw_linear(&fit, chi, &z, j)?;
            if let ImputeMethod::Pmm { donors, match_type } = method {
                let (obs_beta, mis_beta) = match match_type {
                    MatchType::Fitted => (&fit.coefficients, &fit.coefficients),
                    MatchType::Mixed => (&fit.coefficients, &draw.beta),
                    MatchType::Drawn => (&draw.beta, &draw.beta),
                };
                let donors_sorted = SortedDonors::new(&predict(&cols, obs, obs_beta), j)?;
                let targets = predict(&cols, mis, mis_beta);
                if targets.iter().any(|t| !t.is_finite()) {
                    return Err(Error::NotFinite { column: j });
                }
                Ok(mis
                    .par_iter()
                    .zip(targets.par_iter())
                    .with_min_len(2048)
                    .map(|(&r, &t)| y_obs[donors_sorted.pick(t, *donors, uniform(r))])
                    .collect())
            } else {
                let means = predict(&cols, mis, &draw.beta);
                let cells: Vec<f64> = mis
                    .par_iter()
                    .zip(means.par_iter())
                    .with_min_len(2048)
                    .map(|(&r, &m)| m + row_stream(seed, r).normal() * draw.sigma)
                    .collect();
                if cells.iter().any(|v| !v.is_finite()) {
                    return Err(Error::NotFinite { column: j });
                }
                Ok(cells)
            }
        }
        ImputeMethod::Logreg => {
            let cols = predictor_columns(data, completed, &spec.predictors[j]);
            let (x_aug, y_aug, w_aug, used) = augmented_problem(&cols, obs, &y_obs, &[0.0, 1.0]);
            out.augmented += usize::from(used);
            let fit = logistic_fit(x_aug.as_ref(), &y_aug, &w_aug, j)?;
            drop((x_aug, y_aug, w_aug));
            out.aliased += usize::from(fit.active.iter().any(|&a| !a));
            let mut stream = Stream::seeded(replicate_seed(Seed(seed), PARAMETER_ROW));
            let mut z = vec![0.0; fit.active.iter().filter(|&&a| a).count()];
            stream.fill_normals(&mut z);
            let beta =
                draw_coefficients(&fit.coefficients, &fit.active, &fit.covariance, &z, 1.0, j)?;
            let mut prob = predict(&cols, mis, &beta);
            prob.par_chunks_mut(2048).for_each(math::expit_in_place);
            Ok(mis
                .par_iter()
                .zip(prob.par_iter())
                .with_min_len(2048)
                .map(|(&r, &p)| f64::from(u8::from(uniform(r) <= p)))
                .collect())
        }
        ImputeMethod::Polyreg { proper } => {
            let Column::Nominal { levels, .. } = &data.columns()[j] else {
                return Err(Error::WrongType { column: j });
            };
            let cols = predictor_columns(data, completed, &spec.predictors[j]);
            let outcomes: Vec<f64> = (0..*levels).map(|l| l as f64).collect();
            let (x_aug, y_aug, w_aug, used) = augmented_problem(&cols, obs, &y_obs, &outcomes);
            out.augmented += usize::from(used);
            let y_class: Vec<usize> = y_aug.iter().map(|&v| code(v)).collect();
            let fit = multinomial_fit(x_aug.as_ref(), &y_class, *levels, &w_aug)?;
            out.aliased += usize::from(fit.active.iter().any(|&a| !a));
            let coefficients = if *proper {
                let mut stream = Stream::seeded(replicate_seed(Seed(seed), PARAMETER_ROW));
                let mut z = vec![0.0; fit.n_free()];
                stream.fill_normals(&mut z);
                fit.draw(&z, j)?
            } else {
                fit.coefficients.clone()
            };
            let p = cols.len() + 1;
            Ok(mis
                .par_iter()
                .with_min_len(1024)
                .map(|&r| {
                    let mut x = Vec::with_capacity(p);
                    x.push(1.0);
                    x.extend(cols.iter().map(|c| c[r]));
                    let probabilities = class_probabilities(&coefficients, *levels, &x);
                    class_from_uniform(&probabilities, uniform(r)) as f64
                })
                .collect())
        }
    }
}

/// The observed rows of the design with the intercept, followed by the
/// augmentation rows, with the outcome and weight of each.
fn augmented_problem(
    cols: &[Cow<'_, [f64]>],
    obs: &[usize],
    y_obs: &[f64],
    outcomes: &[f64],
) -> (epistat_linalg::Mat<f64>, Vec<f64>, Vec<f64>, bool) {
    let n_obs = obs.len();
    let base = design_matrix(cols, obs);
    let mut present: Vec<f64> = outcomes
        .iter()
        .copied()
        .filter(|o| y_obs.contains(o))
        .collect();
    present.sort_unstable_by(f64::total_cmp);
    match augmentation_of(cols, &present) {
        None => (base, y_obs.to_vec(), vec![1.0; n_obs], false),
        Some(aug) => {
            let p = cols.len();
            let x = epistat_linalg::Mat::from_fn(n_obs + aug.rows, p + 1, |i, k| {
                if i < n_obs {
                    base[(i, k)]
                } else if k == 0 {
                    1.0
                } else {
                    aug.x[(i - n_obs) * p + (k - 1)]
                }
            });
            let mut y = y_obs.to_vec();
            y.extend_from_slice(&aug.y);
            let mut w = vec![1.0; n_obs];
            w.extend(std::iter::repeat_n(aug.weight, aug.rows));
            (x, y, w, true)
        }
    }
}

impl core::fmt::Display for Imputed {
    /// The number of data sets and iterations, then one line per column
    /// with its missing cells, as `mice` prints a `mids` object.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "Multiply imputed data: {} data sets, {} iterations",
            self.m, self.max_iterations
        )?;
        let names = self.data.names();
        for (j, rows) in self.missing_rows.iter().enumerate() {
            let name = names
                .and_then(|names| names.get(j))
                .map_or_else(|| format!("x{j}"), Clone::clone);
            writeln!(f, "  {name}: {} missing", rows.len())?;
        }
        if self.n_aliased_dropped > 0 {
            writeln!(f, "  {} aliased predictors dropped", self.n_aliased_dropped)?;
        }
        Ok(())
    }
}
