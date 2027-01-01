//! Stepwise selection of the terms of a generalised linear model: the
//! addition of each term in turn, as R's `add1`, selection by an information
//! criterion backward, forward or both ways, as `step`, and backward
//! elimination by p-value.
//!
//! These are tools for prediction and description. They are not a way to
//! choose the confounders of an exposure: which variables to adjust for
//! follows from the causal question and the assumed causal structure, and a
//! data-driven choice can remove a confounder or add a collider or a
//! mediator. The standard errors, intervals and p-values of the selected
//! fit take the selection as given and are too small \[3\];
//! [`selection_bootstrap`](crate::selection_bootstrap) reruns the whole
//! selection on resamples and shows how unstable it is.
//!
//! # Terms
//!
//! A term is the set of columns that share a label of
//! [`GlmDataBuilder::terms`](crate::engine::GlmDataBuilder::terms), or one column
//! when the data have no labels. A term whose columns are all constant is
//! the intercept and is in every model. As R's `step`, a term is not dropped
//! while a larger term that contains it is in the model, and not added before
//! every smaller term it contains: the term `a:b` contains `a` and `b`, the
//! factors of a label being its parts between colons. A term of
//! [`Step::lower`] is never dropped.
//!
//! # Add1
//!
//! [`GlmFit::add1`] refits the model with each term of a larger design that it
//! lacks, starting from the fit's coefficients with 0 for the new columns.
//! With $D_0$, $p_0$, $\phi_0$ the deviance, rank and dispersion of the fit,
//! $n_0$ its residual degrees of freedom, $\mathrm{AIC}_ 0 = \mathrm{AIC} + (k - 2) p_0$
//! the criterion $C$ of the next section, and $D_j$, $p_j$ those with term
//! $j$ and $q_j = p_j - p_0$, the statistics are those of R's `add1.glm`:
//!
//! $$
//! \begin{aligned}
//! \ell_j &= n \log(D_j / n) &&\text{Gaussian, } n \text{ the rows of positive weight} \cr
//! \ell_j &= D_j / \phi_0 &&\text{other families} \cr
//! X_j &= \ell_0 - \ell_j &&\text{chi-square on } q_j \text{ df} \cr
//! F_j &= \frac{(D_0 - D_j) / q_j}{D_j / (n_0 - q_j)} &&\text{F on } q_j \text{ and } n_0 - q_j \text{ df} \cr
//! \mathrm{AIC}_ j &= \mathrm{AIC}_ 0 + (\ell_j + k p_j) - (\ell_0 + k p_0)
//! \end{aligned}
//! $$
//!
//! Negative statistics are taken as 0, and a term that adds no parameter
//! has no test.
//!
//! # Step
//!
//! [`Step`] follows R's `step`. The criterion of a fit is `extractAIC`'s
//!
//! $$
//! C = \mathrm{AIC} + (k - 2) p
//! $$
//!
//! with the AIC of [`GlmFit::glance_with`], $p$ the rank and $k$ 2 for the AIC
//! or $\log n$ for the BIC, $n$ the rows of positive weight or the sum of
//! frequency weights. Each step forms the table of [`GlmFit::drop1`] for the
//! terms that may be dropped and, going forward, of [`GlmFit::add1`] for those
//! that may be added, each row with the criterion of its refit, $\mathrm{AIC}_ j$
//! above with penalty $k$. A term that removes no parameter, being aliased,
//! is dropped first without a comparison. Otherwise the row of the smallest
//! criterion is taken if it is below the current fit's, rows of equal
//! criterion in the order no change, deletions, additions, each in the
//! order of the terms' first columns. The new fit is the refit of that row,
//! which started from the coefficients of the fit before it. The search
//! stops when no row improves on the current fit, when the new fit's own
//! criterion is $10^{-7}$ or more above the old, or after
//! [`Step::max_steps`] steps. In that second case R keeps the new fit; here
//! the old one is kept.
//!
//! The refits of a step run in parallel, as many at once as a memory budget
//! allows, and one at a time when the rows alone give every thread work
//! (16,384 rows per thread or more). Of them only the one the step would
//! take is kept, so that a step holds the current fit, the refits running
//! and one more.
//!
//! # Elimination by p-value
//!
//! [`Elimination`] drops, while one exceeds [`Elimination::p_threshold`], the term
//! whose deletion has the largest p-value in the table of [`GlmFit::drop1`],
//! the first of equal p-values, among the terms that may be dropped. A term
//! that removes no parameter is dropped first. R has no function for this;
//! it is the loop of `drop1` calls an analyst writes.
//!
//! # References
//!
//! 1. Venables WN, Ripley BD. Modern Applied Statistics with S. 4th ed. New
//!    York: Springer; 2002. Section 6.8.
//! 2. R Core Team. Choose a model by AIC in a stepwise algorithm: `step`, and
//!    `add1` and `drop1`. Help pages of the stats package of R.
//! 3. Harrell FE. Regression Modeling Strategies. 2nd ed. Cham: Springer;
//!    2015. Section 4.3.

use epistat_core::{NullDistribution, Test, WeightKind};
use epistat_kernels::math;
use epistat_linalg::MatRef;
use epistat_linalg::design::select_columns;
use epistat_stats::dist::{chi_square, f};

use crate::nested::{
    Deletion, Kept, NestedTest, Preference, factors_of, glm_wave, intercept_term, term_order,
};
use epistat_core::Table;

use crate::{Error, Glm, GlmData, GlmFit};

/// The direction of [`Step`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Direction {
    /// Drop or add a term at each step, R's default.
    #[default]
    Both,
    /// Only drop terms.
    Backward,
    /// Only add terms.
    Forward,
}

/// The penalty per parameter of the criterion of [`Step`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Criterion {
    /// Akaike's, $k = 2$.
    #[default]
    Aic,
    /// Schwarz's, $k = \log n$ with $n$ the rows of positive weight or the
    /// sum of frequency weights.
    Bic,
    /// A penalty $k$ of the caller's.
    Penalty(f64),
}

epistat_core::spec! {
    /// Selection of the terms of a model by an information criterion, as
    /// R's `step`; see the [module](self#step), and its first section on
    /// what selection is for.
    ///
    /// The model's terms are the largest model; its family, link, roles
    /// and controls are those of every fit.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_glm::stepwise::{Direction, Step};
    /// use epistat_glm::{Glm, Link};
    /// use epistat_linalg::design::Terms;
    ///
    /// let data = Table::builder()
    ///     .col("age", &[30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0, 47.0, 36.0, 55.0, 42.0])
    ///     .col("noise", &[0.3, -1.2, 0.8, 0.1, -0.4, 1.1, -0.7, 0.2, -0.9, 0.5, 0.0, -0.3])
    ///     .col("y", &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0])
    ///     .build()?;
    /// let model = Glm::binomial(Link::Logit)
    ///     .outcome("y")
    ///     .terms(Terms::new().numeric("age").numeric("noise"));
    /// let selected = Step::new(model).direction(Direction::Backward).select(&data)?;
    /// assert!(selected.terms().contains(&"(Intercept)".to_owned()));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Step {
        required {
            /// The largest model, whose terms are selected among.
            model / get_model: Glm, r "object";
        }
        optional {
            /// The direction of the search.
            direction / get_direction: Direction = Direction::Both, r "direction";
            /// The criterion, R's `k`.
            criterion / get_criterion: Criterion = Criterion::Aic, r "k";
            /// The terms that are in every model, R's `scope$lower`.
            lower / get_lower: Vec<String> as list = Vec::new(), r "scope";
            /// The most steps taken.
            max_steps / get_max_steps: usize = 1000, r "steps";
        }
        maybe {
            /// The terms of the starting model, besides the intercept: every
            /// term of the model when unset, or for [`Direction::Forward`]
            /// the terms of [`lower`](Self::lower).
            start / get_start: Vec<String> as list, r _;
        }
    }
}

epistat_core::spec! {
    /// Backward elimination of the terms of a model by p-value; see the
    /// [module](self#elimination-by-p-value), and its first section on what
    /// selection is for. No default threshold: the level at which a term is
    /// kept is the caller's.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Elimination {
        required {
            /// The largest model, whose terms are eliminated from.
            model / get_model: Glm, r _;
            /// A term is dropped while its p-value exceeds this.
            p_threshold / get_p_threshold: f64, r _;
        }
        optional {
            /// The test of each deletion.
            test / get_test: NestedTest = NestedTest::ChiSquare, r "test";
            /// The terms that are never dropped.
            lower / get_lower: Vec<String> as list = Vec::new(), r "scope";
            /// The most terms dropped.
            max_steps / get_max_steps: usize = 1000, r _;
        }
        maybe {
            /// The terms of the starting model besides the intercept; every
            /// term of the model when unset.
            start / get_start: Vec<String> as list, r _;
        }
    }
}

impl Step {
    /// The selection among the terms of [`model`](Self::model) on `data`:
    /// the model's roles bound from the table, each term the columns of one
    /// term of its design.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for an outcome role that is not set or a column that
    /// is missing, of the wrong kind or null; [`Error::Design`] when the
    /// design cannot be built; and the errors of
    /// [`engine::step`](crate::engine::step).
    pub fn select(&self, data: &Table<'_>) -> Result<Selection, Error> {
        self.model.on_table(data, |view| step(self, view))
    }
}

impl Elimination {
    /// The elimination among the terms of [`model`](Self::model) on `data`,
    /// bound as [`Step::select`] binds it.
    ///
    /// # Errors
    ///
    /// As [`Step::select`], with those of
    /// [`engine::eliminate`](crate::engine::eliminate).
    pub fn select(&self, data: &Table<'_>) -> Result<Selection, Error> {
        self.model.on_table(data, |view| eliminate(self, view))
    }
}

/// The terms of `lower` and `start` as the selection reads them.
fn term_lists<'a>(
    lower: &'a [String],
    start: Option<&'a Vec<String>>,
) -> (Vec<&'a str>, Option<Vec<&'a str>>) {
    (
        lower.iter().map(String::as_str).collect(),
        start.map(|start| start.iter().map(String::as_str).collect()),
    )
}

/// The fit with one more term, a row of [`Add1`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Addition {
    /// The label of the term.
    pub term: String,
    /// The parameters the term adds.
    pub df: f64,
    /// The deviance of the fit with the term.
    pub deviance: f64,
    /// The AIC of the fit with the term, `None` where the fit has none.
    pub aic: Option<f64>,
    /// The test of the term, `None` p-value when it adds no parameter.
    pub test: Test,
}

/// The single-term additions of [`GlmFit::add1`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Add1 {
    /// The deviance of the fit.
    pub deviance: f64,
    /// The AIC of the fit, `None` for a family without a likelihood.
    pub aic: Option<f64>,
    /// One row per term that can be added, in the order of their first
    /// columns in the larger design.
    pub terms: Vec<Addition>,
}

/// A change of one step of a selection.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    /// The term was dropped.
    Drop(String),
    /// The term was added.
    Add(String),
}

/// One model of the path of a selection, a row of R's `step(...)$anova`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct StepRecord {
    /// The change that led to the model, `None` for the starting model.
    pub change: Option<Change>,
    /// The change in residual degrees of freedom, `None` for the start.
    pub df: Option<f64>,
    /// The absolute change in deviance, `None` for the start.
    pub deviance: Option<f64>,
    /// The residual degrees of freedom.
    pub residual_df: f64,
    /// The residual deviance.
    pub residual_deviance: f64,
    /// The criterion `AIC + (k - 2) p` of [`Step`], or the AIC for
    /// [`Elimination`], `None` for a family without a likelihood.
    pub criterion: Option<f64>,
    /// For [`Elimination`], the p-value of the deletion; `None` otherwise.
    pub p_value: Option<f64>,
}

/// The result of [`Step`] and [`Elimination`].
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct Selection {
    terms: Vec<String>,
    columns: Vec<usize>,
    fit: GlmFit,
    path: Vec<StepRecord>,
}

impl Selection {
    /// The terms of the selected model, intercept included, in the order of
    /// their first columns.
    #[must_use]
    pub fn terms(&self) -> &[String] {
        &self.terms
    }

    /// The columns of the design in the selected model, ascending.
    #[must_use]
    pub fn columns(&self) -> &[usize] {
        &self.columns
    }

    /// The fit of the selected model, on the columns
    /// [`columns`](Self::columns) with their names.
    #[must_use]
    pub const fn fit(&self) -> &GlmFit {
        &self.fit
    }

    /// The terms and the fit, taken out.
    #[must_use]
    pub fn into_parts(self) -> (Vec<String>, GlmFit) {
        (self.terms, self.fit)
    }

    /// The models visited, the start first.
    #[must_use]
    pub fn path(&self) -> &[StepRecord] {
        &self.path
    }

    /// Whether each column of the design is in the selected model, for
    /// [`select_columns`].
    #[must_use]
    pub fn keep(&self, columns: usize) -> Vec<bool> {
        (0..columns).map(|j| self.columns.contains(&j)).collect()
    }
}

/// The terms of a design: their labels, the factors of each, and which is
/// the intercept.
struct Space<'d, 'a> {
    data: &'d GlmData<'a>,
    labels: Vec<&'a str>,
    order: Vec<&'a str>,
    intercept: Vec<bool>,
    factors: Vec<Vec<&'a str>>,
    names: Vec<String>,
}

/// A model of a [`Space`]: its terms and its fit.
struct Model {
    included: Vec<bool>,
    fit: GlmFit,
}

impl Model {
    /// The model of `fit`, the refit of this model with term `t` included or
    /// left out.
    fn with(&self, t: usize, include: bool, fit: GlmFit) -> Self {
        let mut included = self.included.clone();
        included[t] = include;
        Self { included, fit }
    }
}

impl<'d, 'a> Space<'d, 'a> {
    fn new(data: &'d GlmData<'a>, names: Vec<String>) -> Self {
        let labels: Vec<&'a str> = match (data.terms(), data.names()) {
            (Some(terms), _) => terms.to_vec(),
            (None, Some(names)) => names.to_vec(),
            (None, None) => Vec::new(),
        };
        Self::with_labels(data, labels, names)
    }

    fn with_labels(data: &'d GlmData<'a>, labels: Vec<&'a str>, names: Vec<String>) -> Self {
        let order = term_order(&labels);
        let intercept = order
            .iter()
            .map(|&t| intercept_term(data.x(), &labels, t))
            .collect();
        let factors = order.iter().map(|t| factors_of(t)).collect();
        Self {
            data,
            labels,
            order,
            intercept,
            factors,
            names,
        }
    }

    /// The position of each of `terms` among the terms.
    fn positions(&self, terms: &[&str]) -> Result<Vec<usize>, Error> {
        terms
            .iter()
            .map(|t| {
                self.order.iter().position(|o| o == t).ok_or(Error::Invalid(
                    "a term named in the options is not a term of the data",
                ))
            })
            .collect()
    }

    /// Whether each column is in the model of `included` terms.
    fn keep(&self, included: &[bool]) -> Vec<bool> {
        self.labels
            .iter()
            .map(|l| {
                let at = self.order.iter().position(|o| o == l);
                included[at.expect("the order holds the label of every column")]
            })
            .collect()
    }

    /// Whether term `a` contains term `b`: every factor of `b` is one of
    /// `a`'s.
    fn contains(&self, a: usize, b: usize) -> bool {
        self.factors[b].iter().all(|f| self.factors[a].contains(f))
    }

    /// The terms of the model that may be dropped: not the intercept, not
    /// forced in, and in no other such term of the model.
    fn droppable(&self, included: &[bool], lower: &[bool]) -> Vec<usize> {
        let free: Vec<usize> = (0..self.order.len())
            .filter(|&t| included[t] && !lower[t] && !self.intercept[t])
            .collect();
        free.iter()
            .copied()
            .filter(|&t| !free.iter().any(|&u| u != t && self.contains(u, t)))
            .collect()
    }

    /// The terms that may be added: not in the model, and containing no
    /// other term that is not in it.
    fn addable(&self, included: &[bool]) -> Vec<usize> {
        let out: Vec<usize> = (0..self.order.len())
            .filter(|&t| !included[t] && !self.intercept[t])
            .collect();
        out.iter()
            .copied()
            .filter(|&t| !out.iter().any(|&u| u != t && self.contains(t, u)))
            .collect()
    }

    /// The fit by `glm` of the model of `included` terms, from `start`, one
    /// coefficient per column of the data, when given. The model's design
    /// is a copy of its columns, dropped after the fit.
    fn fit(&self, glm: &Glm, included: &[bool], start: Option<&[f64]>) -> Result<GlmFit, Error> {
        let keep = self.keep(included);
        let x = select_columns(self.data.x(), &keep);
        let start: Option<Vec<f64>> =
            start.map(|s| (0..keep.len()).filter(|&j| keep[j]).map(|j| s[j]).collect());
        self.with_view(&keep, x.as_ref(), start.as_deref(), |data| {
            glm.fit_inner(data)
        })
    }

    /// `run` on the view of the columns `keep` of the data, as `x`, with
    /// their names and the starting coefficients `start`.
    fn with_view<T>(
        &self,
        keep: &[bool],
        x: MatRef<'_, f64>,
        start: Option<&[f64]>,
        run: impl FnOnce(&GlmData<'_>) -> T,
    ) -> T {
        let names: Vec<&str> = (0..keep.len())
            .filter(|&j| keep[j])
            .map(|j| self.names[j].as_str())
            .collect();
        run(&self.data.with_design(x, start).with_names(Some(&names)))
    }

    /// `run` on the view of `model`, on a copy of its columns.
    fn on_model<T>(&self, model: &Model, run: impl FnOnce(&GlmData<'_>) -> T) -> T {
        let keep = self.keep(&model.included);
        let x = select_columns(self.data.x(), &keep);
        self.with_view(&keep, x.as_ref(), None, run)
    }

    /// The AIC of `fit`, a fit of a model of the space. It reads the
    /// response, the weights and the fitted means, which the view of any
    /// model shares with the data, and not the design.
    fn aic(&self, fit: &GlmFit) -> Option<f64> {
        fit.glance_with_unchecked(self.data).aic
    }

    /// The coefficients of `fit`, of the model of `included` terms, spread
    /// over the columns of the data, 0 for a column it lacks or that is
    /// aliased.
    fn spread(&self, included: &[bool], fit: &GlmFit) -> Vec<f64> {
        let keep = self.keep(included);
        let mut out = vec![0.0; keep.len()];
        let mut k = 0;
        for (j, &kept) in keep.iter().enumerate() {
            if kept {
                out[j] = fit.coefficients[k].unwrap_or(0.0);
                k += 1;
            }
        }
        out
    }

    /// The labels of the columns of `model`.
    fn labels_of(&self, model: &Model) -> Vec<&'a str> {
        let keep = self.keep(&model.included);
        (0..keep.len())
            .filter(|&j| keep[j])
            .map(|j| self.labels[j])
            .collect()
    }
}

/// The single-term additions to the model of `included` terms of `space`,
/// fitted as `fit`, of the terms `candidates`, with the AIC column of penalty
/// `k`, and the refit with the term that `prefer` ranks first, as
/// [`candidates`](crate::nested::candidates) keeps it.
fn additions(
    space: &Space<'_, '_>,
    included: &[bool],
    fit: &GlmFit,
    candidates: &[usize],
    test: NestedTest,
    k: f64,
    prefer: impl Fn(usize, &Addition) -> Option<Preference> + Sync,
) -> Result<(Add1, Kept), Error> {
    let glm = fit.spec().clone();
    if space.data.weight_kind() == WeightKind::Sampling {
        return Err(Error::Unsupported {
            what: "add1 under sampling weights",
        });
    }
    if test == NestedTest::F && glm.get_family().fixed_dispersion() {
        return Err(Error::Unsupported {
            what: "an F test for a family whose dispersion is fixed",
        });
    }
    let dispersion = fit
        .dispersion
        .filter(|&d| d > 0.0)
        .ok_or(Error::Undefined("a positive dispersion"))?;
    let log_likelihood = fit.deviance_scale(dispersion);
    let ll0 = log_likelihood(fit.deviance);
    let rank = fit.rank as f64;
    let residual_df = fit.residual_df as f64;
    let aic = space.aic(fit).map(|a| a + (k - 2.0) * rank);
    let start = space.spread(included, fit);
    let evaluate = |c: usize| -> Result<(Addition, GlmFit), Error> {
        let t = candidates[c];
        let mut with = included.to_vec();
        with[t] = true;
        let refit = space.fit(&glm, &with, Some(&start))?;
        let df = refit.rank as f64 - rank;
        let ll = log_likelihood(refit.deviance);
        let df2 = residual_df - df;
        let test = if df < 1e-4 {
            let reference = match test {
                NestedTest::ChiSquare => NullDistribution::ChiSquare,
                NestedTest::F => NullDistribution::F { df2 },
            };
            Test::new(None, Some(df), None, reference)
        } else {
            match test {
                NestedTest::ChiSquare => {
                    let statistic = (ll0 - ll).max(0.0);
                    Test::chi_square(Some(statistic), df, Some(chi_square::sf(statistic, df)))
                }
                NestedTest::F => {
                    let gain = ((fit.deviance - refit.deviance) / df).max(0.0);
                    let statistic = gain / (refit.deviance / df2);
                    let p = (df2 > 0.0).then(|| f::sf(statistic, df, df2));
                    Test::new(Some(statistic), Some(df), p, NullDistribution::F { df2 })
                }
            }
        };
        let row = Addition {
            term: space.order[t].to_owned(),
            df,
            deviance: refit.deviance,
            aic: aic.map(|a| a + (ll + k * refit.rank as f64) - (ll0 + k * rank)),
            test,
        };
        Ok((row, refit))
    };
    let wave = glm_wave(space.data.n_rows(), space.labels.len());
    let (terms, kept) = crate::nested::candidates(candidates.len(), wave, evaluate, prefer)?;
    Ok((
        Add1 {
            deviance: fit.deviance,
            aic,
            terms,
        },
        kept,
    ))
}

/// The single-term deletions from `current` of the terms `candidates` of
/// `space`, with the AIC column of penalty `k`, and the refit without the
/// term that `prefer` ranks first, as
/// [`candidates`](crate::nested::candidates) keeps it.
fn deletions(
    space: &Space<'_, '_>,
    current: &Model,
    candidates: &[usize],
    test: NestedTest,
    k: f64,
    prefer: impl Fn(usize, &Deletion) -> Option<Preference> + Sync,
) -> Result<(crate::Drop1, Kept), Error> {
    let labels = space.labels_of(current);
    let names: Vec<&str> = candidates.iter().map(|&t| space.order[t]).collect();
    space.on_model(current, |data| {
        current
            .fit
            .deletions(data, &labels, &names, test, k, prefer)
    })
}

/// The rank of a candidate of [`Step`]: the deletion of an aliased term
/// first, the last of them, then the smallest criterion, the first of equal
/// ones.
fn step_preference(c: usize, df: f64, aic: Option<f64>) -> Option<Preference> {
    if df < 0.5 {
        return Some(Preference {
            class: 0,
            value: 0.0,
            position: usize::MAX - c,
        });
    }
    aic.filter(|a| !a.is_nan()).map(|value| Preference {
        class: 1,
        value,
        position: c,
    })
}

impl GlmFit {
    /// The fit with each term of `upper` that it lacks added in turn, with
    /// the test of each, as R's `add1(fit, scope, test = ...)`; see the
    /// [module](crate::stepwise#add1).
    ///
    /// `data` are the data of the fit and `upper` a larger design of the
    /// same rows, response, weights and offset, labelled by
    /// [`GlmDataBuilder::terms`](crate::engine::GlmDataBuilder::terms) or by its
    /// names, that holds each term of the fit with the same columns, in the
    /// same order.
    ///
    /// ```
    /// use epistat_glm::nested::NestedTest;
    /// use epistat_glm::{Family, Glm, Link, Mat};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0, 47.0, 36.0];
    /// let b = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    /// let c = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    /// let y = [1.0, 3.0, 4.0, 1.0, 6.0, 2.0, 2.0, 5.0, 3.0, 2.0];
    /// let columns: [&[f64]; 3] = [&age, &b, &c];
    /// let full = Mat::from_fn(columns[0].len(), 4, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let upper = GlmData::builder(full.as_ref(), &y)
    ///     .terms(&["(Intercept)", "age", "group", "group"])
    ///     .build()?;
    /// let columns: [&[f64]; 1] = [&age];
    /// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let data = GlmData::builder(x.as_ref(), &y).terms(&["(Intercept)", "age"]).build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
    /// let table = fit.add1(&data, &upper, NestedTest::ChiSquare)?;
    /// assert_eq!((table.terms[0].term.as_str(), table.terms[0].df), ("group", 2.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit or `upper` not of the same rows; [`Error::Invalid`] when a
    /// term of the fit is not in `upper` with the same columns in the same
    /// order; and those of [`GlmFit::drop1`].
    pub fn add1(
        &self,
        data: &GlmData<'_>,
        upper: &GlmData<'_>,
        test: NestedTest,
    ) -> Result<Add1, Error> {
        self.check_data(data)?;
        crate::nested::same_rows(data, upper)?;
        let space = Space::new(upper, upper_names(upper));
        let names = self.names();
        let own: Vec<&str> = match data.terms() {
            Some(terms) => terms.to_vec(),
            None => names.iter().map(String::as_str).collect(),
        };
        let (x, big) = (data.x(), upper.x());
        let mut included = vec![false; space.order.len()];
        for term in term_order(&own) {
            let mine: Vec<usize> = (0..own.len()).filter(|&j| own[j] == term).collect();
            let theirs: Vec<usize> = (0..space.labels.len())
                .filter(|&j| space.labels[j] == term)
                .collect();
            let same = mine.len() == theirs.len()
                && mine.iter().zip(&theirs).all(|(&a, &b)| {
                    (0..x.nrows()).all(|i| x[(i, a)].to_bits() == big[(i, b)].to_bits())
                });
            if !same {
                return Err(Error::Invalid(
                    "a term of the fit is not a term of the larger design with the same columns",
                ));
            }
            included[space.positions(&[term])?[0]] = true;
        }
        let keep = space.keep(&included);
        let mapped: Vec<usize> = (0..keep.len()).filter(|&j| keep[j]).collect();
        let in_order = (0..own.len()).all(|j| {
            let column = mapped[j];
            space.labels[column] == own[j]
        });
        if !in_order {
            return Err(Error::Invalid(
                "the columns of the fit are not in the order of the larger design",
            ));
        }
        let candidates = space.addable(&included);
        Ok(additions(&space, &included, self, &candidates, test, 2.0, |_, _| None)?.0)
    }
}

/// The names of the columns of `data`: given, or `x0`, `x1`, ...
fn upper_names(data: &GlmData<'_>) -> Vec<String> {
    crate::tidy::names_of(data.names(), data.n_columns())
}

/// The criterion `AIC + (k - 2) p` of `model`.
fn criterion(space: &Space<'_, '_>, model: &Model, k: f64) -> Result<f64, Error> {
    let fit = &model.fit;
    space
        .aic(fit)
        .map(|aic| aic + (k - 2.0) * fit.rank as f64)
        .ok_or(Error::Unsupported {
            what: "selection by a criterion for a family without a likelihood",
        })
}

/// The record of `model`, reached from `previous` by `change`.
fn record(
    model: &Model,
    previous: Option<&Model>,
    change: Option<Change>,
    criterion: Option<f64>,
    p_value: Option<f64>,
) -> StepRecord {
    let fit = &model.fit;
    StepRecord {
        change,
        df: previous.map(|p| fit.residual_df as f64 - p.fit.residual_df as f64),
        deviance: previous.map(|p| (fit.deviance - p.fit.deviance).abs()),
        residual_df: fit.residual_df as f64,
        residual_deviance: fit.deviance,
        criterion,
        p_value,
    }
}

/// The model selected, as [`Selection`].
fn selection(space: &Space<'_, '_>, model: Model, path: Vec<StepRecord>) -> Selection {
    let keep = space.keep(&model.included);
    Selection {
        terms: (0..space.order.len())
            .filter(|&t| model.included[t])
            .map(|t| space.order[t].to_owned())
            .collect(),
        columns: (0..keep.len()).filter(|&j| keep[j]).collect(),
        fit: model.fit,
        path,
    }
}

/// The space of `data`, the terms forced in and the starting model of
/// `start`, or of `fallback` when `start` is `None`.
fn starting<'d, 'a>(
    data: &'d GlmData<'a>,
    lower: &[&str],
    start: Option<&[&str]>,
    fallback_all: bool,
) -> Result<(Space<'d, 'a>, Vec<bool>, Vec<bool>), Error> {
    if data.weight_kind() == WeightKind::Sampling {
        return Err(Error::Unsupported {
            what: "selection under sampling weights",
        });
    }
    let space = Space::new(data, upper_names(data));
    let terms = space.order.len();
    let mut forced = vec![false; terms];
    for t in space.positions(lower)? {
        forced[t] = true;
    }
    let mut included: Vec<bool> = match start {
        Some(start) => {
            let mut included = vec![false; terms];
            for t in space.positions(start)? {
                included[t] = true;
            }
            included
        }
        None if fallback_all => vec![true; terms],
        None => forced.clone(),
    };
    for t in 0..terms {
        included[t] |= space.intercept[t];
    }
    if (0..terms).any(|t| forced[t] && !included[t]) {
        return Err(Error::Invalid(
            "a term of lower is not in the starting model",
        ));
    }
    Ok((space, forced, included))
}

/// The penalty per parameter of `criterion` on the data of `space`.
fn penalty(criterion: Criterion, data: &GlmData<'_>) -> Result<f64, Error> {
    match criterion {
        Criterion::Aic => Ok(2.0),
        Criterion::Bic => {
            let n: f64 = match (data.weight_kind(), data.weights()) {
                (WeightKind::Frequency, Some(w)) => epistat_stats::sum::lanes::sum(w),
                (_, Some(w)) => w.iter().filter(|&&v| v > 0.0).count() as f64,
                (_, None) => data.n_rows() as f64,
            };
            Ok(math::ln(n))
        }
        Criterion::Penalty(k) if k.is_finite() && k >= 0.0 => Ok(k),
        Criterion::Penalty(k) => Err(epistat_core::InputError::Domain {
            what: "penalty",
            value: k,
            domain: "[0, inf)",
            row: None,
        }
        .into()),
    }
}

/// The selection of [`Step`] on the view `data`; see
/// [`engine::step`](crate::engine::step).
pub(crate) fn step(options: &Step, data: &GlmData<'_>) -> Result<Selection, Error> {
    let glm = &options.model;
    let (lower, start_terms) = term_lists(&options.lower, options.start.as_ref());
    let backward = options.direction != Direction::Forward;
    let forward = options.direction != Direction::Backward;
    let (space, forced, included) = starting(
        data,
        &lower,
        start_terms.as_deref(),
        options.direction != Direction::Forward,
    )?;
    let k = penalty(options.criterion, data)?;
    let start = included.iter().all(|&i| i).then(|| data.start()).flatten();
    let fit = space.fit(glm, &included, start)?;
    let mut current = Model { included, fit };
    let mut best = criterion(&space, &current, k)?;
    let mut path = vec![record(&current, None, None, Some(best), None)];
    for _ in 0..options.max_steps {
        // The deletion of an aliased term is taken first. Otherwise the
        // candidate of the smallest criterion, deletions before additions,
        // each the first of equal ones.
        let mut aliased = None;
        let mut drop: Option<(f64, Change, Model)> = None;
        if backward {
            let drops = space.droppable(&current.included, &forced);
            if !drops.is_empty() {
                let (table, kept) = deletions(
                    &space,
                    &current,
                    &drops,
                    NestedTest::ChiSquare,
                    k,
                    |c, row| step_preference(c, row.df, row.aic),
                )?;
                if let Some((c, fit)) = kept {
                    let row = &table.terms[c];
                    let model = current.with(drops[c], false, fit);
                    let change = Change::Drop(row.term.clone());
                    match row.aic {
                        _ if row.df < 0.5 => aliased = Some((change, model)),
                        Some(aic) => drop = Some((aic, change, model)),
                        None => {}
                    }
                }
            }
        }
        let (change, next) = if let Some(change) = aliased {
            change
        } else {
            let mut add: Option<(f64, Change, Model)> = None;
            if forward {
                let adds = space.addable(&current.included);
                if !adds.is_empty() {
                    let (table, kept) = additions(
                        &space,
                        &current.included,
                        &current.fit,
                        &adds,
                        NestedTest::ChiSquare,
                        k,
                        |c, row| step_preference(c, row.df, row.aic).filter(|p| p.class == 1),
                    )?;
                    if let Some((c, fit)) = kept
                        && let Some(aic) = table.terms[c].aic
                    {
                        let model = current.with(adds[c], true, fit);
                        add = Some((aic, Change::Add(table.terms[c].term.clone()), model));
                    }
                }
            }
            let chosen = match (drop, add) {
                (Some(drop), Some(add)) => Some(if add.0 < drop.0 { add } else { drop }),
                (drop, add) => drop.or(add),
            };
            match chosen.filter(|c| c.0 < best) {
                Some((_, change, model)) => (change, model),
                None => break,
            }
        };
        let value = criterion(&space, &next, k)?;
        if value >= best + 1e-7 {
            break;
        }
        path.push(record(
            &next,
            Some(&current),
            Some(change),
            Some(value),
            None,
        ));
        current = next;
        best = value;
    }
    Ok(selection(&space, current, path))
}

/// The elimination of [`Elimination`] on the view `data`; see
/// [`engine::eliminate`](crate::engine::eliminate).
pub(crate) fn eliminate(options: &Elimination, data: &GlmData<'_>) -> Result<Selection, Error> {
    let glm = &options.model;
    let (lower, start_terms) = term_lists(&options.lower, options.start.as_ref());
    if !(options.p_threshold > 0.0 && options.p_threshold < 1.0) {
        return Err(epistat_core::InputError::Domain {
            what: "p_threshold",
            value: options.p_threshold,
            domain: "(0, 1)",
            row: None,
        }
        .into());
    }
    let (space, forced, included) = starting(data, &lower, start_terms.as_deref(), true)?;
    let start = included.iter().all(|&i| i).then(|| data.start()).flatten();
    let fit = space.fit(glm, &included, start)?;
    let mut current = Model { included, fit };
    let aic = |model: &Model| space.aic(&model.fit);
    let mut path = vec![record(&current, None, None, aic(&current), None)];
    for _ in 0..options.max_steps {
        let drops = space.droppable(&current.included, &forced);
        if drops.is_empty() {
            break;
        }
        // The refit kept is that of the aliased term, the last of them, or of
        // the largest p-value, the first of equal ones, the term the rule
        // below drops.
        let (table, kept) = deletions(&space, &current, &drops, options.test, 2.0, |c, row| {
            if row.df < 0.5 {
                return Some(Preference {
                    class: 0,
                    value: 0.0,
                    position: usize::MAX - c,
                });
            }
            row.test
                .p_value()
                .filter(|p| !p.is_nan())
                .map(|p| Preference {
                    class: 1,
                    value: -p,
                    position: c,
                })
        })?;
        let mut aliased = None;
        let mut worst: Option<(f64, usize)> = None;
        for (i, row) in table.terms.iter().enumerate() {
            if row.df < 0.5 {
                aliased = Some(i);
            } else if let Some(p) = row.test.p_value()
                && worst.is_none_or(|(q, _)| p > q)
            {
                worst = Some((p, i));
            }
        }
        let (i, p) = match (aliased, worst) {
            (Some(i), _) => (i, None),
            (None, Some((p, i))) if p > options.p_threshold => (i, Some(p)),
            _ => break,
        };
        let term = table.terms[i].term.clone();
        let next = kept
            .filter(|&(c, _)| c == i)
            .map(|(c, fit)| current.with(drops[c], false, fit))
            .ok_or(Error::Undefined("a refit"))?;
        path.push(record(
            &next,
            Some(&current),
            Some(Change::Drop(term)),
            aic(&next),
            p,
        ));
        current = next;
    }
    Ok(selection(&space, current, path))
}
