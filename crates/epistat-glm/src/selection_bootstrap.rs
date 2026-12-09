//! The bootstrap of a whole selection procedure: how often each term is
//! selected and how a named coefficient varies when the selection is
//! repeated on resamples of the rows.
//!
//! A model chosen by [`Step`](crate::stepwise::Step),
//! [`Elimination`](crate::stepwise::Elimination) or any other rule depends on the
//! sample, and the intervals of the chosen fit ignore that. Repeating the
//! whole procedure on bootstrap samples shows which terms are chosen
//! reliably and how much the coefficient of interest moves with the choice
//! \[1, 2\].
//!
//! # Method
//!
//! [`bootstrap_selection`] runs the caller's procedure on the data and on
//! each of $B$ resamples. Replicate $r$ draws $n$ rows with replacement by
//! [`epistat_inference::bootstrap::unit_counts_of`], so that a row drawn
//! $k$ times appears $k$ times, in the order of the data, with its weight,
//! offset and starting coefficients. With $s_{rt} = 1$ when replicate $r$
//! selects term $t$, and 0 otherwise, and $R$ the replicates whose procedure
//! succeeded, the inclusion frequency of term $t$ is
//!
//! $$
//! \frac{1}{R} \sum_r s_{rt}.
//! $$
//!
//! The coefficient named by the caller is, in each replicate, the
//! coefficient of that column of the selected fit ([`Draw::Estimate`]),
//! [`Draw::NotSelected`] when the selected model has no such column, and
//! [`Draw::Undefined`] when the procedure failed or the coefficient is
//! aliased. [`SelectionBootstrap::when_selected`] reads a coefficient that
//! was not selected as absent, which describes the estimate given that it
//! is selected, and [`SelectionBootstrap::absent_as_zero`] as 0, which
//! describes the estimator the procedure defines, the coefficient of a
//! dropped term being 0.
//!
//! The replicates run in parallel, each from its own seed and into its own
//! slot, so the result is the same on any number of threads when the
//! procedure's is.
//!
//! # References
//!
//! 1. Sauerbrei W, Schumacher M. A bootstrap resampling procedure for model
//!    building: application to the Cox regression model. Stat Med.
//!    1992;11(16):2093-109.
//! 2. Heinze G, Wallisch C, Dunkler D. Variable selection: a review and
//!    recommendations for the practicing statistician. Biom J.
//!    2018;60(3):431-49.

use epistat_core::{Bootstrap, CaseWeights, WeightKind};
use epistat_inference::bootstrap::{Replicated, unit_counts_of};
use epistat_linalg::Mat;
use rayon::prelude::*;

use crate::nested::term_order;
use crate::stepwise::Selection;
use crate::{Error, GlmData, GlmFit};

/// What a selection procedure hands back: the terms it selected and the fit
/// of the selected model.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Selected {
    /// The labels of the selected terms.
    pub terms: Vec<String>,
    /// The fit of the selected model, whose column names name the
    /// coefficients.
    pub fit: GlmFit,
}

impl Selected {
    /// The terms `terms` and the fit `fit` of a procedure of the caller's.
    #[must_use]
    pub const fn new(terms: Vec<String>, fit: GlmFit) -> Self {
        Self { terms, fit }
    }
}

impl From<Selection> for Selected {
    fn from(selection: Selection) -> Self {
        let (terms, fit) = selection.into_parts();
        Self { terms, fit }
    }
}

/// The named coefficient in one replicate.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Draw {
    /// The coefficient of the selected fit.
    Estimate(f64),
    /// The selected model has no column of that name.
    NotSelected,
    /// The procedure failed, or the coefficient is aliased.
    Undefined,
}

impl Draw {
    fn of(selected: &Result<Selected, Error>, name: &str) -> Self {
        match selected {
            Ok(s) => match s.fit.position(name) {
                None => Self::NotSelected,
                Some(j) => s.fit.coefficients[j].map_or(Self::Undefined, Self::Estimate),
            },
            Err(_) => Self::Undefined,
        }
    }
}

/// How often one term was selected.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Inclusion {
    /// The label of the term.
    pub term: String,
    /// Whether the procedure selected it on the data.
    pub on_data: bool,
    /// The replicates that selected it.
    pub count: usize,
    /// `count` over the replicates whose procedure succeeded, `None` when
    /// none did.
    pub frequency: Option<f64>,
}

/// The result of [`bootstrap_selection`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct SelectionBootstrap {
    /// One row per term of the data, in the order of their first columns.
    pub inclusion: Vec<Inclusion>,
    /// The named coefficient on the data.
    pub estimate: Draw,
    /// The named coefficient in each replicate, in replicate order.
    pub draws: Vec<Draw>,
    /// The replicates whose procedure failed.
    pub failed: usize,
}

impl SelectionBootstrap {
    /// The coefficient with a coefficient that was not selected as absent,
    /// `None`, as are undefined draws.
    #[must_use]
    pub fn when_selected(&self) -> Replicated {
        let value = |d: &Draw| match d {
            Draw::Estimate(b) => Some(*b),
            _ => None,
        };
        Replicated::new(
            value(&self.estimate),
            self.draws.iter().map(value).collect(),
        )
    }

    /// The coefficient with a coefficient that was not selected as 0;
    /// undefined draws are `None`.
    #[must_use]
    pub fn absent_as_zero(&self) -> Replicated {
        let value = |d: &Draw| match d {
            Draw::Estimate(b) => Some(*b),
            Draw::NotSelected => Some(0.0),
            Draw::Undefined => None,
        };
        Replicated::new(
            value(&self.estimate),
            self.draws.iter().map(value).collect(),
        )
    }
}

/// The rows of `data` repeated as `counts` says, in their order.
struct Resample {
    x: Mat<f64>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
}

impl Resample {
    fn new(data: &GlmData<'_>, counts: &[u32]) -> Self {
        let rows: Vec<usize> = counts
            .iter()
            .enumerate()
            .flat_map(|(i, &k)| std::iter::repeat_n(i, k as usize))
            .collect();
        let pick = |v: &[f64]| rows.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        let x = data.x();
        Self {
            x: Mat::from_fn(rows.len(), x.ncols(), |i, j| x[(rows[i], j)]),
            y: pick(data.y()),
            weights: data.weights().map(pick),
            offset: data.offset().map(pick),
        }
    }

    /// `run` on the resample, a view with the names, terms, weight kind and
    /// starting coefficients of `data`.
    fn run<T>(
        &self,
        data: &GlmData<'_>,
        run: impl FnOnce(&GlmData<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut builder = GlmData::builder(self.x.as_ref(), &self.y);
        if let Some(w) = &self.weights {
            let weights = match data.weight_kind() {
                WeightKind::Frequency => CaseWeights::frequency(w)?,
                WeightKind::Sampling => CaseWeights::sampling(w)?,
                _ => CaseWeights::new(w)?,
            };
            builder = builder.weights(weights);
        }
        if let Some(o) = &self.offset {
            builder = builder.offset(o);
        }
        if let Some(s) = data.start() {
            builder = builder.start(s);
        }
        if let Some(names) = data.names() {
            builder = builder.names(names);
        }
        if let Some(terms) = data.terms() {
            builder = builder.terms(terms);
        }
        run(&builder.build()?)
    }
}

/// Runs the selection procedure `select` on `data` and on `bootstrap`'s
/// resamples of its rows, and reports how often each term is selected and
/// the draws of the coefficient named `coefficient`; see the
/// [module](self).
///
/// The terms are the labels of [`GlmDataBuilder::terms`](crate::engine::GlmDataBuilder::terms),
/// or the column names when the data have none, and each resample carries
/// them, so that `select` can call [`engine::step`](crate::engine::step) or
/// [`engine::eliminate`](crate::engine::eliminate) on it.
///
/// ```
/// use epistat_core::{Bootstrap, Seed};
/// use epistat_glm::selection_bootstrap::bootstrap_selection;
/// use epistat_glm::engine::{self, GlmData};
/// use epistat_glm::stepwise::Step;
/// use epistat_glm::{Family, Glm, Link, Mat};
///
/// let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0, 47.0, 36.0, 55.0, 42.0];
/// let noise = [0.3, -1.2, 0.8, 0.1, -0.4, 1.1, -0.7, 0.2, -0.9, 0.5, 0.0, -0.3];
/// let y = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0];
/// let columns: [&[f64]; 2] = [&age, &noise];
/// let x = Mat::from_fn(columns[0].len(), 3, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
/// let data = GlmData::builder(x.as_ref(), &y)
///     .names(&["(Intercept)", "age", "noise"])
///     .build()?;
/// let spec = Step::new(Glm::new(Family::Binomial, Link::Logit));
/// let result = bootstrap_selection(&data, Bootstrap::new(20, Seed(1)), "age", |d| {
///     Ok(engine::step(&spec, d)?.into())
/// })?;
/// assert_eq!(result.draws.len(), 20);
/// assert_eq!(result.inclusion.len(), 3);
/// # Ok::<(), epistat_glm::Error>(())
/// ```
///
/// # Errors
///
/// The error of `select` on the data itself; a failure on a resample is
/// counted in [`SelectionBootstrap::failed`] instead.
pub fn bootstrap_selection<F>(
    data: &GlmData<'_>,
    bootstrap: Bootstrap,
    coefficient: &str,
    select: F,
) -> Result<SelectionBootstrap, Error>
where
    F: Fn(&GlmData<'_>) -> Result<Selected, Error> + Sync,
{
    let n = data.n_rows();
    selection_over(data, bootstrap.replicates, coefficient, select, |r| {
        unit_counts_of(n, bootstrap, r)
    })
}

/// [`bootstrap_selection`] with the counts of replicate `r` from `counts`.
fn selection_over<F, C>(
    data: &GlmData<'_>,
    replicates: usize,
    coefficient: &str,
    select: F,
    counts: C,
) -> Result<SelectionBootstrap, Error>
where
    F: Fn(&GlmData<'_>) -> Result<Selected, Error> + Sync,
    C: Fn(usize) -> Vec<u32> + Sync,
{
    let original = select(data)?;
    let names = crate::tidy::names_of(data.names(), data.n_columns());
    let labels: Vec<&str> = match data.terms() {
        Some(terms) => terms.to_vec(),
        None => names.iter().map(String::as_str).collect(),
    };
    let terms = term_order(&labels);
    let runs: Vec<(Option<Vec<bool>>, Draw)> = (0..replicates)
        .into_par_iter()
        .map(|r| {
            let resample = Resample::new(data, &counts(r));
            let selected = resample.run(data, &select);
            let chosen = selected.as_ref().ok().map(|s| {
                terms
                    .iter()
                    .map(|t| s.terms.iter().any(|u| u == t))
                    .collect()
            });
            (chosen, Draw::of(&selected, coefficient))
        })
        .collect();
    let succeeded = runs.iter().filter(|(c, _)| c.is_some()).count();
    let inclusion = terms
        .iter()
        .enumerate()
        .map(|(t, &term)| {
            let count = runs
                .iter()
                .filter(|(c, _)| c.as_ref().is_some_and(|c| c[t]))
                .count();
            Inclusion {
                term: term.to_owned(),
                on_data: original.terms.iter().any(|u| u == term),
                count,
                frequency: (succeeded > 0).then(|| count as f64 / succeeded as f64),
            }
        })
        .collect();
    Ok(SelectionBootstrap {
        inclusion,
        estimate: Draw::of(&Ok(original), coefficient),
        draws: runs.into_iter().map(|(_, d)| d).collect(),
        failed: replicates - succeeded,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stepwise::{Step, step};
    use crate::{Family, Glm, Link};
    use epistat_testkit::load_json;
    use serde::Deserialize;

    #[derive(Deserialize)]
    struct Reference {
        x: Vec<Vec<f64>>,
        names: Vec<String>,
        terms: Vec<String>,
        y: Vec<f64>,
        counts: Vec<Vec<u32>>,
        selected: Vec<Vec<String>>,
        x1: Vec<Option<f64>>,
        inclusion: Vec<usize>,
        inclusion_terms: Vec<String>,
    }

    /// The selection by `step()` on R's own resamples
    /// (`tests/data/selection_bootstrap.R`), both ways by AIC from every
    /// term. The fits run to `1e-12` as in `r_stepwise.rs`, so the selected
    /// terms and the counts of replicates that select each term are exact,
    /// and the coefficient of `x1` is within `1e-5`.
    #[test]
    fn selections_on_r_resamples_match_step() {
        let reference: Reference = load_json(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/data/selection_bootstrap.json"
        ));
        let x = Mat::from_fn(reference.x.len(), reference.x[0].len(), |i, j| {
            reference.x[i][j]
        });
        let names: Vec<&str> = reference.names.iter().map(String::as_str).collect();
        let terms: Vec<&str> = reference.terms.iter().map(String::as_str).collect();
        let data = GlmData::builder(x.as_ref(), &reference.y)
            .names(&names)
            .terms(&terms)
            .build()
            .unwrap();
        let glm = Glm {
            tolerance: 1e-12,
            max_iterations: 100,
            ..Glm::new(Family::Binomial, Link::Logit)
        };
        let select = |d: &GlmData<'_>| Ok(step(&glm, d, &Step::default())?.into());
        let result = selection_over(&data, reference.counts.len(), "x1", select, |r| {
            reference.counts[r].clone()
        })
        .unwrap();
        assert_eq!(result.failed, 0);
        for (r, want) in reference.selected.iter().enumerate() {
            let resample = Resample::new(&data, &reference.counts[r]);
            let got = resample.run(&data, select).unwrap();
            let mut got: Vec<&str> = got
                .terms
                .iter()
                .map(String::as_str)
                .filter(|t| *t != "(Intercept)")
                .collect();
            let mut want: Vec<&str> = want.iter().map(String::as_str).collect();
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want, "replicate {r}");
        }
        for (r, (got, want)) in result.draws.iter().zip(&reference.x1).enumerate() {
            match (got, want) {
                (Draw::Estimate(b), Some(w)) => assert!((b - w).abs() < 1e-5, "{r}: {b} {w}"),
                (Draw::NotSelected, None) => {}
                other => panic!("replicate {r}: {other:?}"),
            }
        }
        for (term, want) in reference.inclusion_terms.iter().zip(&reference.inclusion) {
            let row = result.inclusion.iter().find(|i| &i.term == term).unwrap();
            assert_eq!(row.count, *want, "{term}");
            assert_eq!(row.frequency, Some(*want as f64 / 30.0), "{term}");
        }
    }
}
