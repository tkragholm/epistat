//! Poisson models for rates on split follow-up.
//!
//! The pieces of a Lexis split, or the cells they are summed into, have an
//! exposure $y$ (person-time) and a count of events $d$. The rate model is
//! the Poisson regression
//!
//! $$
//! d \sim \operatorname{Poisson}(\mu), \qquad \log \mu = \log y + x \beta,
//! $$
//!
//! with the log of the person-time as offset, which is
//! `glm(d ~ x, family = poisson, offset = log(y))` in R. The design $x$ is
//! built by the caller, one row per piece or cell and one column per
//! parameter, intercept included if wanted: R builds the formula, and this
//! takes its columns. The fit is [`epistat_glm::Glm`] with the Poisson family
//! and the log link, so its iterations are those of `glm.fit`.
//!
//! # Rates and limits
//!
//! The rate of a log-linear prediction with contrast row $l$ is
//! $\exp(l \hat\beta)$. [`Rates::ci_lin`] returns $l \hat\beta$, its standard error
//! $\sqrt{l \hat V l^\top}$ with $\hat V$ the covariance of the fit, the model-based
//! inverse of the Poisson information $(X^\top \operatorname{diag}(\hat\mu) X)^{-1}$,
//! the limits $l \hat\beta \mp z \thinspace \mathrm{se}$ with $z$ the normal quantile of
//! the upper probability of the level, and the
//! two-sided Wald p-value of $l \beta = 0$, as `Epi::ci.lin`. [`Rates::ci_exp`]
//! returns the exponentials of the estimate and the limits, as `Epi::ci.exp`:
//! rates, or rate ratios for contrasts of differences, with the limits of
//! the Wald interval on the log scale. The unit of a rate is that of the
//! person-time. A contrast with a nonzero weight on an aliased coefficient is
//! not estimable and gives `None`, where R drops the coefficient silently.
//!
//! # Pieces with no exposure
//!
//! A piece of length 0, which the split makes of a row of duration 0, has
//! $\log y = -\infty$ and contributes nothing to the likelihood when it has no
//! event. Such pieces are left out and counted in [`Rates::n_zero_length`].
//! R would fail on them. A piece of length 0 with an event is an error: the
//! rate is not defined.
//!
//! # Groups without events
//!
//! When a column of the design is 0 on every piece with events and has one
//! sign, not all 0, on the pieces without, the likelihood rises without a
//! finite maximum as its coefficient goes to minus infinity (for a column not
//! below 0) or to plus infinity (not above 0): the pieces where it is not 0
//! get a fitted rate that tends to 0, and the pieces where it is 0 are not
//! affected. The indicator of a group without events, a factor level coded as
//! a column of its own, is such a column. R's `glm` stops at a coefficient of
//! large magnitude, with a rate ratio like `1e-9` or `1e9` and the limits 0
//! and infinity, which are not estimates.
//!
//! [`fit_rates`] finds these columns and reports them in [`Rates::separated`].
//! The coefficient of such a column is `None`, and so is every contrast of
//! [`Rates::ci_lin`] and [`Rates::ci_exp`] with a nonzero weight on it, with
//! the reason in [`LinCi::unestimable`]. The other coefficients are those of
//! the limit of the likelihood as the coefficient goes to infinity: the fit of
//! the pieces on which the column is 0, which R's coefficients approach to
//! within its convergence tolerance. The pieces left out are counted in
//! [`Rates::n_separated`]. The search is repeated on the pieces that remain,
//! since leaving pieces out can give another column one sign.
//!
//! The check is exact for a column of its own. A separation that only a
//! combination of columns shows, such as a reference level without events
//! under an intercept and the indicators of the other levels, is not found,
//! and its coefficients are those `glm` gives; coding the factor with one
//! indicator per level and no intercept makes it a column of its own. Data
//! without any event leave nothing to estimate and are an error.
//!
//! # Cells and pieces
//!
//! The pieces with the same design row have the likelihood of one cell with
//! the sums of their $y$ and $d$, see [`crate::lexis::cells`], so the
//! estimates and the covariance are those of the pieces. The deviance of the
//! fit differs between the two by the saturated terms, which are not the same
//! sum, and the iterations may differ, since the starting means $d + 0.1$
//! are not sums.
//!
//! # References
//!
//! 1. Carstensen B, Plummer M, Laara E, Hills M. Epi: A Package for
//!    Statistical Analysis in Epidemiology. R package, help pages of `ci.lin`
//!    and `ci.exp`.
//! 2. Breslow NE, Day NE. Statistical Methods in Cancer Research, volume II.
//!    IARC 1987, chapter 4, Poisson regression for rates.
//! 3. Clayton D, Hills M. Statistical Models in Epidemiology. Oxford 1993,
//!    chapters 22 to 24.

use epistat_core::{InputError, Level, check};
use epistat_glm::{Family, Glm, GlmFit as Fit, Link};
use epistat_linalg::Mat;
use epistat_stats::dist::normal;

use crate::error::{Error, Result};

pub(crate) mod engine;
mod spec;
pub(crate) use engine::*;
use epistat_kernels::math;
pub use spec::{LexisRates, LexisRatesFit, Scale};

impl Default for RateOptions {
    /// `glm.control`'s defaults: `1e-8` and 25 iterations.
    fn default() -> Self {
        let glm = Glm::new(Family::Poisson, Link::Log);
        Self {
            tolerance: *glm.get_tolerance(),
            max_iterations: *glm.get_max_iterations(),
        }
    }
}

/// A fitted rate model.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct Rates {
    pub(crate) fit: Fit,
    pub(crate) n_input: usize,
    pub(crate) n_used: usize,
    pub(crate) n_zero_length: usize,
    pub(crate) n_separated: usize,
    pub(crate) separated: Vec<usize>,
    pub(crate) events: f64,
    pub(crate) person_time: f64,
}

impl Rates {
    /// The Poisson fit, over the pieces used only: the coefficients with
    /// `None` for an aliased or a separated column, and the covariance.
    #[must_use]
    pub const fn fit(&self) -> &Fit {
        &self.fit
    }

    /// The number of pieces or cells given.
    #[must_use]
    pub const fn n_input(&self) -> usize {
        self.n_input
    }

    /// The number used: those with positive exposure that no separated column
    /// leaves out.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }

    /// The number left out for having no exposure.
    #[must_use]
    pub const fn n_zero_length(&self) -> usize {
        self.n_zero_length
    }

    /// The number left out because a separated column is not 0 on them.
    #[must_use]
    pub const fn n_separated(&self) -> usize {
        self.n_separated
    }

    /// The columns that are 0 on every piece with events and of one sign on
    /// the others, in ascending order, whose coefficients have no finite
    /// estimate; see the module documentation.
    #[must_use]
    pub fn separated(&self) -> &[usize] {
        &self.separated
    }

    /// The sum of the events of the pieces used, which is that of all
    /// pieces.
    #[must_use]
    pub const fn events(&self) -> f64 {
        self.events
    }

    /// The sum of the exposure of the pieces used.
    #[must_use]
    pub const fn person_time(&self) -> f64 {
        self.person_time
    }
}

/// Why a coefficient or a contrast of a rate model has no estimate.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unestimable {
    /// The column is a combination of other columns on the pieces used, and
    /// the contrast puts weight on it.
    Aliased {
        /// The first such column with a nonzero weight.
        column: usize,
    },
    /// The column is separated: the likelihood has no finite maximum in its
    /// coefficient, and the contrast puts weight on it.
    Separated {
        /// The first such column with a nonzero weight.
        column: usize,
    },
}

/// A log-linear prediction with its Wald limits, as a row of `ci.lin`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LinCi {
    pub(crate) estimate: Option<f64>,
    pub(crate) se: Option<f64>,
    pub(crate) lower: Option<f64>,
    pub(crate) upper: Option<f64>,
    pub(crate) p_value: Option<f64>,
    pub(crate) unestimable: Option<Unestimable>,
}

impl LinCi {
    /// $l \hat\beta$, `None` when the contrast is not estimable.
    #[must_use]
    pub const fn estimate(&self) -> Option<f64> {
        self.estimate
    }

    /// Its standard error.
    #[must_use]
    pub const fn se(&self) -> Option<f64> {
        self.se
    }

    /// The lower limit.
    #[must_use]
    pub const fn lower(&self) -> Option<f64> {
        self.lower
    }

    /// The upper limit.
    #[must_use]
    pub const fn upper(&self) -> Option<f64> {
        self.upper
    }

    /// The two-sided Wald p-value of $l \beta = 0$.
    #[must_use]
    pub const fn p_value(&self) -> Option<f64> {
        self.p_value
    }

    /// Why the contrast has no estimate, `None` when it has one.
    #[must_use]
    pub const fn unestimable(&self) -> Option<Unestimable> {
        self.unestimable
    }
}

/// The exponential of a prediction and its limits, as a row of `ci.exp`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ExpCi {
    pub(crate) estimate: Option<f64>,
    pub(crate) lower: Option<f64>,
    pub(crate) upper: Option<f64>,
    pub(crate) unestimable: Option<Unestimable>,
}

impl ExpCi {
    /// $\exp(l \hat\beta)$, `None` when the contrast is not estimable.
    #[must_use]
    pub const fn estimate(&self) -> Option<f64> {
        self.estimate
    }

    /// The lower limit.
    #[must_use]
    pub const fn lower(&self) -> Option<f64> {
        self.lower
    }

    /// The upper limit.
    #[must_use]
    pub const fn upper(&self) -> Option<f64> {
        self.upper
    }

    /// Why the contrast has no estimate, `None` when it has one.
    #[must_use]
    pub const fn unestimable(&self) -> Option<Unestimable> {
        self.unestimable
    }
}

/// The refusal of `value`, at row `row` of `what`, where a count or a length
/// must be finite and not negative.
fn not_a_count(what: &'static str, value: f64, row: usize) -> InputError {
    if value.is_finite() {
        InputError::Domain {
            what,
            value,
            domain: "[0, inf)",
            row: Some(row),
        }
    } else {
        InputError::NotFinite {
            what,
            row,
            column: None,
        }
    }
}

/// The columns that are 0 on every piece of `keep` with events and of one
/// sign, not all 0, on the others, in ascending order. Each one found takes
/// the pieces on which it is not 0 out of `keep`, and the search repeats on
/// the pieces that remain until a pass finds none.
fn separate(columns: &[&[f64]], events: &[f64], keep: &mut Vec<usize>) -> Vec<usize> {
    let mut separated = Vec::new();
    loop {
        let mut found = false;
        for (j, column) in columns.iter().enumerate() {
            if separated.contains(&j) {
                continue;
            }
            let mut positive: Option<bool> = None;
            let one_sided = keep.iter().all(|&i| {
                let v = column[i];
                if v == 0.0 {
                    return true;
                }
                if events[i] > 0.0 {
                    return false;
                }
                *positive.get_or_insert(v > 0.0) == (v > 0.0)
            });
            if one_sided && positive.is_some() {
                separated.push(j);
                keep.retain(|&i| column[i] == 0.0);
                found = true;
            }
        }
        if !found {
            break;
        }
    }
    separated.sort_unstable();
    separated
}

impl Rates {
    /// Why coefficient `column` has no estimate: [`Unestimable::Separated`]
    /// for a column in [`Rates::separated`], [`Unestimable::Aliased`] for
    /// another column whose coefficient is `None`, and `None` when it has an
    /// estimate or there is no such column.
    #[must_use]
    pub fn unestimable(&self, column: usize) -> Option<Unestimable> {
        if self.separated.contains(&column) {
            Some(Unestimable::Separated { column })
        } else if self
            .fit
            .estimates()
            .get(column)
            .is_some_and(Option::is_none)
        {
            Some(Unestimable::Aliased { column })
        } else {
            None
        }
    }

    /// The linear predictions $l \hat\beta$ of the contrast rows, with standard
    /// errors, limits at `level` and p-values, as `Epi::ci.lin`.
    ///
    /// Each contrast has one weight per coefficient. `level` mirrors the `alpha` of `ci.lin`.
    ///
    /// # Errors
    ///
    /// An input error when a contrast has the wrong length or a weight that
    /// is not finite.
    pub fn ci_lin(&self, contrasts: &[&[f64]], level: Level) -> Result<Vec<LinCi>> {
        let p = self.fit.estimates().len();
        let z = normal::quantile(level.upper_probability());
        let mut out = Vec::with_capacity(contrasts.len());
        for (r, l) in contrasts.iter().enumerate() {
            if l.len() != p {
                return Err(Error::mismatch(format!(
                    "contrast {r} has {} weights against {p} coefficients",
                    l.len()
                )));
            }
            if let Some(j) = l.iter().position(|w| !w.is_finite()) {
                return Err(InputError::NotFinite {
                    what: "contrasts",
                    row: r,
                    column: Some(j),
                }
                .into());
            }
            let weighted = || (0..p).filter(|&j| l[j] != 0.0);
            let unestimable = weighted()
                .find(|j| self.separated.contains(j))
                .or_else(|| weighted().find(|&j| self.fit.estimates()[j].is_none()))
                .and_then(|j| self.unestimable(j));
            if unestimable.is_some() {
                out.push(LinCi {
                    estimate: None,
                    se: None,
                    lower: None,
                    upper: None,
                    p_value: None,
                    unestimable,
                });
                continue;
            }
            let mut estimate = 0.0;
            for j in 0..p {
                if l[j] != 0.0 {
                    estimate += l[j] * self.fit.estimates()[j].unwrap_or(0.0);
                }
            }
            let mut variance = Some(0.0);
            'sum: for a in 0..p {
                if l[a] == 0.0 {
                    continue;
                }
                for b in 0..p {
                    if l[b] == 0.0 {
                        continue;
                    }
                    if let (Some(v), Some(acc)) = (self.fit.covariance().get(a, b), variance) {
                        variance = Some(acc + l[a] * l[b] * v);
                    } else {
                        variance = None;
                        break 'sum;
                    }
                }
            }
            let se = variance.map(|v| v.max(0.0).sqrt());
            out.push(LinCi {
                estimate: Some(estimate),
                se,
                lower: se.map(|s| estimate - z * s),
                upper: se.map(|s| estimate + z * s),
                p_value: se.and_then(|s| (s > 0.0).then(|| normal::two_sided_p(estimate / s))),
                unestimable: None,
            });
        }
        Ok(out)
    }

    /// The exponentials of [`ci_lin`](Self::ci_lin): rates, or rate ratios,
    /// with the limits of the Wald interval on the log scale, as
    /// `Epi::ci.exp`.
    ///
    /// # Errors
    ///
    /// As [`ci_lin`](Self::ci_lin).
    pub fn ci_exp(&self, contrasts: &[&[f64]], level: Level) -> Result<Vec<ExpCi>> {
        Ok(self
            .ci_lin(contrasts, level)?
            .into_iter()
            .map(|c| ExpCi {
                estimate: c.estimate.map(math::exp),
                lower: c.lower.map(math::exp),
                upper: c.upper.map(math::exp),
                unestimable: c.unestimable,
            })
            .collect())
    }
}
