//! Tests of nested generalised linear models: the comparison of two fits, as
//! R's `anova(m0, m1, test = "Chisq" | "F")`, and the deletion of each term of
//! one fit in turn, as `drop1(fit, test = "Chisq" | "F")`.
//!
//! # Two fits
//!
//! [`Anova`] takes a smaller and a larger fit with their data. It refuses
//! fits that are not of the same rows (the same response, weights and offset
//! to the bit), not of the same family and link, or of which the first does
//! not have fewer parameters. It also refuses a smaller design whose column
//! space is not inside the larger one's, which a comparison of deviances
//! assumes: each column of the smaller design that is not aliased is
//! projected on the columns of the larger that are not aliased, over the
//! rows of positive weight, by modified Gram-Schmidt with a second pass, and
//! must leave a residual below $10^{-7}$ of its norm. That is the tolerance of
//! R's pivoted QR, under which a fit with both designs side by side would
//! report the column as aliased; Gram-Schmidt with two passes computes the
//! residual to about $k\varepsilon$ of the norm, far below it.
//!
//! With deviances $D_0 > D_1$, ranks $p_0 \lt p_1$, $q = p_1 - p_0$ and $\phi_1$
//! the dispersion of the larger fit (1 for the binomial, Poisson and negative
//! binomial families, the Pearson estimate otherwise), as `anova.glm`:
//!
//! $$
//! \begin{aligned}
//! X &= (D_0 - D_1) / \phi_1 &&\text{chi-square on } q \text{ df} \cr
//! F &= (D_0 - D_1) / (q \phi_1) &&\text{F on } q \text{ and } n_1 \text{ df}
//! \end{aligned}
//! $$
//!
//! with $n_1$ the residual degrees of freedom of the larger fit. For a family
//! whose dispersion is fixed, $X$ is the likelihood ratio statistic of
//! `lmtest::lrtest`. The F test is for a family whose dispersion is
//! estimated, and is refused for the others, where R warns that it assumes a
//! quasi family. A negative difference of deviances, which a fit that did not
//! converge can give, has no p-value.
//!
//! # One term at a time
//!
//! [`GlmFit::drop1`] refits the model without each term in turn: the columns that
//! share a label of [`GlmDataBuilder::terms`](crate::engine::GlmDataBuilder::terms),
//! or each column alone when the data have none. A term whose columns are all
//! constant is the intercept and is not dropped, as R's `drop1` does not
//! drop it. Nor is a term contained in another term of the model, such as
//! `a` in the presence of `a:b`, the parts of a label between colons being
//! its factors, as R's `drop.scope` leaves it out. Each refit starts from the full fit's coefficients of the
//! columns it keeps, with the full fit's controls. With $D_j$ and $p_j$ the
//! deviance and rank without term $j$, $q_j = p - p_j$ and $n$ the rows of
//! positive weight, the statistics are those of R's `drop1.glm`:
//!
//! $$
//! \begin{aligned}
//! \ell_j &= n \log(D_j / n) &&\text{Gaussian} \cr
//! \ell_j &= D_j / \phi &&\text{other families} \cr
//! X_j &= \ell_j - \ell &&\text{chi-square on } q_j \text{ df} \cr
//! F_j &= \frac{(D_j - D) / q_j}{D / n_r} &&\text{F on } q_j \text{ and } n_r \text{ df} \cr
//! \mathrm{AIC}_ j &= \mathrm{AIC} + (\ell_j + 2 p_j) - (\ell + 2 p)
//! \end{aligned}
//! $$
//!
//! with $\ell$, $D$, $p$ and $\phi$ those of the full fit and $n_r$ its residual degrees
//! of freedom. The Gaussian chi-square is thus the likelihood ratio with the
//! variance estimated in each fit, and the F denominator is the deviance
//! mean square, not the Pearson dispersion of [`Anova`]; the two agree for
//! the Gaussian family. R counts every row in $n$, those of weight 0
//! included; here only those of positive weight count. The AIC is that of
//! [`GlmFit::glance_with`] and `None` where it is. Negative statistics are
//! taken as 0, as R does.
//!
//! # References
//!
//! 1. McCullagh P, Nelder JA. Generalized Linear Models. 2nd ed. London:
//!    Chapman and Hall; 1989. Section 2.3 and chapter 9.
//! 2. R Core Team. Analysis of deviance for generalized linear model fits:
//!    `anova.glm`, and `add1` and `drop1`. Help pages of the stats package of R.

use std::sync::{Mutex, PoisonError};

use core::fmt;

use epistat_core::{NullDistribution, Table, Test, WeightKind};
use epistat_kernels::math;
use epistat_linalg::MatRef;
use epistat_linalg::design::select_columns;
use epistat_stats::dist::{chi_square, f};
use rayon::prelude::*;

use crate::{Error, Glm, GlmData, GlmFit};

/// The reference of a test of nested fits.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum NestedTest {
    /// The chi-square on the difference of the ranks, R's `test = "Chisq"`.
    #[default]
    ChiSquare,
    /// The F on the difference of the ranks and the residual degrees of
    /// freedom, R's `test = "F"`, for a family whose dispersion is estimated.
    F,
}

/// The comparison of two nested fits of [`Anova::compare`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnovaTest {
    df: f64,
    deviance_change: f64,
    test: Test,
}

impl AnovaTest {
    /// The difference of the ranks, the parameters the smaller fit leaves
    /// out.
    #[must_use]
    pub const fn df(&self) -> f64 {
        self.df
    }

    /// The deviance of the smaller fit less that of the larger.
    #[must_use]
    pub const fn deviance_change(&self) -> f64 {
        self.deviance_change
    }

    /// The test, with the statistic of the module's table.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }
}

impl AsRef<Test> for AnovaTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for AnovaTest {
    /// `chi-square = 3.21 on 1 df, p = 0.073` and the change in deviance on
    /// the next line, as R's `anova` table gives them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.test)?;
        write!(
            f,
            "deviance change: {:.4} on {} df",
            self.deviance_change, self.df
        )
    }
}

/// The fit without one term, a row of [`Drop1`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Deletion {
    /// The label of the term.
    pub term: String,
    /// The parameters the term held: the rank of the full fit less that of
    /// the fit without it.
    pub df: f64,
    /// The deviance of the fit without the term.
    pub deviance: f64,
    /// The AIC of the fit without the term, `None` where the full fit has
    /// none.
    pub aic: Option<f64>,
    /// The test of the term, `None` p-value when it held no parameter.
    pub test: Test,
}

/// The single-term deletions of [`GlmFit::drop1`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Drop1 {
    /// The deviance of the full fit.
    pub deviance: f64,
    /// The AIC of the full fit, `None` for a family without a likelihood.
    pub aic: Option<f64>,
    /// One row per term that can be dropped, in the order of their first
    /// columns.
    pub terms: Vec<Deletion>,
}

/// Whether two optional columns hold the same bits, `None` reading as
/// `fill` in every row.
fn same_column(a: Option<&[f64]>, b: Option<&[f64]>, n: usize, fill: f64) -> bool {
    let at = |c: Option<&[f64]>, i: usize| c.map_or(fill, |c| c[i]);
    (0..n).all(|i| at(a, i).to_bits() == at(b, i).to_bits())
}

/// The factors of a term label: its parts between colons, sorted, so that
/// `a:b` and `b:a` are one term and `a:b` contains `a`.
pub(crate) fn factors_of(label: &str) -> Vec<&str> {
    let mut parts: Vec<&str> = label.split(':').collect();
    parts.sort_unstable();
    parts
}

/// The two data are of the same rows: the same response, weight kind,
/// weights and offset, to the bit.
pub(crate) fn same_rows(a: &GlmData<'_>, b: &GlmData<'_>) -> Result<(), Error> {
    let n = b.n_rows();
    crate::error::length("rows of the smaller fit", n, a.n_rows())?;
    let same = same_column(Some(a.y()), Some(b.y()), n, 0.0)
        && a.weight_kind() == b.weight_kind()
        && same_column(a.weights(), b.weights(), n, 1.0)
        && same_column(a.offset(), b.offset(), n, 0.0);
    if same { Ok(()) } else { Err(Error::OtherData) }
}

/// The norm of `v`.
fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// `v` less its projection on the orthonormal `basis`, by modified
/// Gram-Schmidt with a second pass.
fn project_out(v: &mut [f64], basis: &[Vec<f64>]) {
    for _ in 0..2 {
        for q in basis {
            let d: f64 = q.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
            for (x, &qi) in v.iter_mut().zip(q) {
                *x -= d * qi;
            }
        }
    }
}

/// Relative residual below which a column lies in the span of others.
const NESTED: f64 = 1e-7;

/// Whether every column of `small` that the fit `small_fit` kept lies in the
/// span of the columns of `large` that `large_fit` kept, over `rows`.
fn nested(
    small: MatRef<'_, f64>,
    small_fit: &GlmFit,
    large: MatRef<'_, f64>,
    large_fit: &GlmFit,
    rows: &[usize],
) -> bool {
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for j in (0..large.ncols()).filter(|&j| large_fit.coefficients[j].is_some()) {
        let mut v: Vec<f64> = rows.iter().map(|&i| large[(i, j)]).collect();
        let size = norm(&v);
        project_out(&mut v, &basis);
        let left = norm(&v);
        if left > NESTED * size {
            for x in &mut v {
                *x /= left;
            }
            basis.push(v);
        }
    }
    (0..small.ncols())
        .filter(|&j| small_fit.coefficients[j].is_some())
        .all(|j| {
            let mut v: Vec<f64> = rows.iter().map(|&i| small[(i, j)]).collect();
            let size = norm(&v);
            project_out(&mut v, &basis);
            norm(&v) <= NESTED * size
        })
}

epistat_core::spec! {
    /// The test of a smaller fit against a larger one that nests it, as R's
    /// `anova(m0, m1, test = ...)`; see the [module](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_glm::nested::Anova;
    /// use epistat_glm::{Family, Glm, Link};
    /// use epistat_linalg::design::Terms;
    ///
    /// let data = Table::builder()
    ///     .col("age", &[30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0])
    ///     .col("sex", &[0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    ///     .col("y", &[1.0, 3.0, 4.0, 1.0, 6.0, 2.0, 2.0, 5.0])
    ///     .build()?;
    /// let model = Glm::new(Family::Poisson, Link::Log).outcome("y");
    /// let m0 = model.clone().terms(Terms::new().numeric("age")).fit(&data)?;
    /// let m1 = model.terms(Terms::new().numeric("age").numeric("sex")).fit(&data)?;
    /// let lr = Anova::new().compare(&m0, &m1, &data)?;
    /// assert_eq!(lr.df(), 1.0);
    /// assert_eq!(lr.test().statistic(), Some(m0.deviance() - m1.deviance()));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Anova {
        optional {
            /// The reference of the test: the chi-square, or the F for a
            /// family whose dispersion is estimated.
            test / get_test: NestedTest = NestedTest::ChiSquare, r "test";
        }
    }
}

impl Default for Anova {
    fn default() -> Self {
        Self::new()
    }
}

impl Anova {
    /// The test of the fit `smaller` against the fit `larger`, both made
    /// from the table `data` by [`Glm::fit`].
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table, and
    /// [`Error::Input`] and [`Error::OtherData`] when `data` is not the
    /// table of both fits; and the errors of
    /// [`engine::compare`](crate::engine::compare).
    pub fn compare(
        &self,
        smaller: &GlmFit,
        larger: &GlmFit,
        data: &Table<'_>,
    ) -> Result<AnovaTest, Error> {
        smaller.on_table(data, |small| {
            larger.on_table(data, |large| {
                self.compare_data(smaller, small, larger, large)
            })
        })
    }

    /// The test of `smaller` on `smaller_data` against `larger` on
    /// `larger_data`; see [`engine::compare`](crate::engine::compare).
    pub(crate) fn compare_data(
        &self,
        smaller: &GlmFit,
        smaller_data: &GlmData<'_>,
        larger: &GlmFit,
        larger_data: &GlmData<'_>,
    ) -> Result<AnovaTest, Error> {
        let test = self.test;
        smaller.check_data(smaller_data)?;
        larger.check_data(larger_data)?;
        let n = larger_data.n_rows();
        same_rows(smaller_data, larger_data)?;
        if smaller.family() != larger.family() || smaller.link() != larger.link() {
            return Err(Error::Invalid("the two fits differ in family or link"));
        }
        if smaller.rank >= larger.rank {
            return Err(Error::Invalid(
                "the smaller fit must have fewer parameters than the larger",
            ));
        }
        let rows: Vec<usize> = (0..n)
            .filter(|&i| larger_data.weights().is_none_or(|w| w[i] > 0.0))
            .collect();
        if !nested(smaller_data.x(), smaller, larger_data.x(), larger, &rows) {
            return Err(Error::Invalid(
                "the columns of the smaller fit are not in the span of the larger's",
            ));
        }
        let fixed = larger.family().fixed_dispersion();
        if test == NestedTest::F && fixed {
            return Err(Error::Unsupported {
                what: "an F test for a family whose dispersion is fixed",
            });
        }
        let dispersion = larger
            .dispersion
            .filter(|&d| d > 0.0)
            .ok_or(Error::Undefined("a positive dispersion of the larger fit"))?;
        let df = (larger.rank - smaller.rank) as f64;
        let change = smaller.deviance - larger.deviance;
        let test = match test {
            NestedTest::ChiSquare => {
                let statistic = change / dispersion;
                let p = (statistic >= 0.0).then(|| chi_square::sf(statistic, df));
                Test::chi_square(Some(statistic), df, p)
            }
            NestedTest::F => {
                let df2 = larger.residual_df as f64;
                let statistic = change / df / dispersion;
                let p = (statistic >= 0.0 && df2 > 0.0).then(|| f::sf(statistic, df, df2));
                Test::new(Some(statistic), Some(df), p, NullDistribution::F { df2 })
            }
        };
        Ok(AnovaTest {
            df,
            deviance_change: change,
            test,
        })
    }
}

impl GlmFit {
    /// The fit without each of its terms in turn, with the test of each, as
    /// R's `drop1(fit, test = ...)`, on the engine view of the fit's data,
    /// whose terms label its columns; see the
    /// [module](crate::nested#one-term-at-a-time). A fit from a table takes
    /// the table in [`drop1`](Self::drop1), with the design's terms.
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
    /// let x = Mat::from_fn(columns[0].len(), 4, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let data = GlmData::builder(x.as_ref(), &y)
    ///     .terms(&["(Intercept)", "age", "group", "group"])
    ///     .build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
    /// let table = fit.drop1_data(&data, NestedTest::ChiSquare)?;
    /// assert_eq!(table.terms.len(), 2);
    /// assert_eq!((table.terms[1].term.as_str(), table.terms[1].df), ("group", 2.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit; [`Error::Unsupported`] for the F test of a family whose
    /// dispersion is fixed and under sampling weights, which have no
    /// likelihood; [`Error::Undefined`] when the fit has no dispersion or the
    /// F test no residual degrees of freedom; and the errors of
    /// [`Glm::fit`] for a refit.
    pub fn drop1_data(&self, data: &GlmData<'_>, test: NestedTest) -> Result<Drop1, Error> {
        self.check_data(data)?;
        let x = data.x();
        let names = self.names();
        let labels: Vec<&str> = match data.terms() {
            Some(terms) => terms.to_vec(),
            None => names.iter().map(String::as_str).collect(),
        };
        let terms: Vec<&str> = term_order(&labels)
            .into_iter()
            .filter(|&label| !intercept_term(x, &labels, label))
            .collect();
        let factors: Vec<Vec<&str>> = terms.iter().map(|t| factors_of(t)).collect();
        let candidates: Vec<&str> = (0..terms.len())
            .filter(|&t| {
                !(0..terms.len())
                    .any(|u| u != t && factors[t].iter().all(|f| factors[u].contains(f)))
            })
            .map(|t| terms[t])
            .collect();
        let (table, _) = self.deletions(data, &labels, &candidates, test, 2.0, |_, _| None)?;
        Ok(table)
    }

    /// The deletion of each term of `candidates`, labels of the columns of
    /// `data` by `labels`, with the AIC column of penalty `k` per
    /// parameter, R's `drop1(fit, scope, k = k)`, and the refit without the
    /// term that `prefer` ranks first, as [`candidates`] keeps it. `data`
    /// are taken to be the data of the fit.
    pub(crate) fn deletions(
        &self,
        data: &GlmData<'_>,
        labels: &[&str],
        candidates: &[&str],
        test: NestedTest,
        k: f64,
        prefer: impl Fn(usize, &Deletion) -> Option<Preference> + Sync,
    ) -> Result<(Drop1, Kept), Error> {
        let model: Glm = self.spec().clone();
        if data.weight_kind() == WeightKind::Sampling {
            return Err(Error::Unsupported {
                what: "drop1 under sampling weights",
            });
        }
        if test == NestedTest::F && model.get_family().fixed_dispersion() {
            return Err(Error::Unsupported {
                what: "an F test for a family whose dispersion is fixed",
            });
        }
        let dispersion = self
            .dispersion
            .filter(|&d| d > 0.0)
            .ok_or(Error::Undefined("a positive dispersion"))?;
        let x = data.x();
        let p = x.ncols();
        let log_likelihood = self.deviance_scale(dispersion);
        let full_ll = log_likelihood(self.deviance);
        let aic = self
            .glance_with_unchecked(data)
            .aic
            .map(|a| a + (k - 2.0) * self.rank as f64);
        let rank = self.rank as f64;
        let residual_df = self.residual_df as f64;
        if test == NestedTest::F && residual_df <= 0.0 {
            return Err(Error::Undefined("residual degrees of freedom"));
        }
        let start_all: Vec<f64> = self.coefficients.iter().map(|c| c.unwrap_or(0.0)).collect();
        let names = self.names();
        let evaluate = |c: usize| -> Result<(Deletion, GlmFit), Error> {
            let label = candidates[c];
            let keep: Vec<bool> = labels.iter().map(|&l| l != label).collect();
            let reduced = select_columns(x, &keep);
            let start: Vec<f64> = (0..p).filter(|&j| keep[j]).map(|j| start_all[j]).collect();
            let kept: Vec<&str> = (0..p)
                .filter(|&j| keep[j])
                .map(|j| names[j].as_str())
                .collect();
            let refit = model.fit_inner(
                &data
                    .with_design(reduced.as_ref(), Some(&start))
                    .with_names(Some(&kept)),
            )?;
            let df = rank - refit.rank as f64;
            let ll = log_likelihood(refit.deviance);
            let statistic = match test {
                NestedTest::ChiSquare => (ll - full_ll).max(0.0),
                NestedTest::F => {
                    let mean_square = self.deviance / residual_df;
                    (refit.deviance - self.deviance).max(0.0) / df / mean_square
                }
            };
            let test = if df < 1e-4 {
                let reference = match test {
                    NestedTest::ChiSquare => NullDistribution::ChiSquare,
                    NestedTest::F => NullDistribution::F { df2: residual_df },
                };
                Test::new(None, Some(df), None, reference)
            } else {
                match test {
                    NestedTest::ChiSquare => {
                        Test::chi_square(Some(statistic), df, Some(chi_square::sf(statistic, df)))
                    }
                    NestedTest::F => Test::new(
                        Some(statistic),
                        Some(df),
                        Some(f::sf(statistic, df, residual_df)),
                        NullDistribution::F { df2: residual_df },
                    ),
                }
            };
            let row = Deletion {
                term: label.to_owned(),
                df,
                deviance: refit.deviance,
                aic: aic.map(|a| a + (ll + k * refit.rank as f64) - (full_ll + k * rank)),
                test,
            };
            Ok((row, refit))
        };
        let wave = glm_wave(x.nrows(), p);
        let (terms, kept) = self::candidates(candidates.len(), wave, evaluate, prefer)?;
        Ok((
            Drop1 {
                deviance: self.deviance,
                aic,
                terms,
            },
            kept,
        ))
    }

    /// The $-2 \log L$ of a fit of this family by its deviance, up to a
    /// constant, as R's `drop1` and `add1` take it: $n \log(D / n)$ for the
    /// Gaussian family with $n$ the rows of positive weight, $D / \phi$
    /// otherwise.
    pub(crate) fn deviance_scale(&self, dispersion: f64) -> impl Fn(f64) -> f64 {
        let gaussian = self.family() == crate::Family::Gaussian;
        let used = self.n_used() as f64;
        move |deviance: f64| {
            if gaussian {
                used * math::ln(deviance / used)
            } else {
                deviance / dispersion
            }
        }
    }
}

/// The refit a selection among candidate refits keeps, with its candidate's
/// position.
pub(crate) type Kept = Option<(usize, GlmFit)>;

/// The rank of a candidate refit in a selection among refits, the smaller
/// first: by `class`, then `value`, then `position`. `value` is not NaN, and
/// the candidates of one selection have distinct positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Preference {
    pub(crate) class: u8,
    pub(crate) value: f64,
    pub(crate) position: usize,
}

impl Preference {
    /// Whether `self` ranks before `other`.
    fn before(self, other: Self) -> bool {
        (self.class, self.value, self.position) < (other.class, other.value, other.position)
    }
}

/// The values that the refits running at once in [`candidates`] and in the
/// profile limits may hold together, 256 MiB.
const REFIT_BUDGET: usize = 1 << 25;

/// How many refits that each hold `size` values may run at once: as many as
/// [`REFIT_BUDGET`] allows, at least one.
pub(crate) const fn wave(size: usize) -> usize {
    let wave = REFIT_BUDGET / if size == 0 { 1 } else { size };
    if wave == 0 { 1 } else { wave }
}

/// How many GLM refits of `rows` rows and `columns` columns may run at once:
/// one when the rows give every thread at least [`rows::CHUNK`] of them,
/// and [`wave`] of [`refit_size`] otherwise. The row loops of one such refit
/// keep every thread busy by themselves, so a second refit in flight saves
/// little time and adds its memory, which the allocator then keeps in the
/// arena of the thread it ran on.
///
/// [`rows::CHUNK`]: crate::columns::rows::CHUNK
pub(crate) fn glm_wave(rows: usize, columns: usize) -> usize {
    if rows / rayon::current_num_threads().max(1) >= crate::columns::rows::CHUNK {
        1
    } else {
        wave(refit_size(rows, columns))
    }
}

/// The rows of `count` candidates and the refit of the one that `prefer`
/// ranks first, `None` when it ranks none. `evaluate` refits candidate `c`
/// and forms its row. The candidates run in parallel, in waves of `wave`,
/// as [`glm_wave`] gives it, and a refit is dropped as soon as one that ranks
/// before it has finished, so that at most one is kept besides those
/// running. Each refit depends on its candidate alone and the ranks are
/// distinct, so the result does not depend on the order in which the refits
/// finish or on the number of threads. An error is that of the first
/// candidate that fails, in candidate order.
pub(crate) fn candidates<R: Send>(
    count: usize,
    wave: usize,
    evaluate: impl Fn(usize) -> Result<(R, GlmFit), Error> + Sync,
    prefer: impl Fn(usize, &R) -> Option<Preference> + Sync,
) -> Result<(Vec<R>, Kept), Error> {
    let wave = wave.max(1);
    let kept: Mutex<Option<(Preference, usize, GlmFit)>> = Mutex::new(None);
    let one = |c: usize| -> Result<R, Error> {
        let (row, fit) = evaluate(c)?;
        if let Some(rank) = prefer(c, &row) {
            let mut slot = kept.lock().unwrap_or_else(PoisonError::into_inner);
            if slot
                .as_ref()
                .is_none_or(|(other, _, _)| rank.before(*other))
            {
                *slot = Some((rank, c, fit));
            }
        }
        Ok(row)
    };
    let mut rows = Vec::with_capacity(count);
    for first in (0..count).step_by(wave) {
        let last = count.min(first + wave);
        if last - first == 1 {
            // On the calling thread, whose allocator keeps the memory one
            // refit frees for the next.
            rows.push(one(first)?);
            continue;
        }
        let done: Vec<Result<R, Error>> = (first..last).into_par_iter().map(one).collect();
        for row in done {
            rows.push(row?);
        }
    }
    let kept = kept
        .into_inner()
        .unwrap_or_else(PoisonError::into_inner)
        .map(|(_, c, fit)| (c, fit));
    Ok((rows, kept))
}

/// The values a refit of `columns` of `rows` rows holds while it runs: its
/// design and about ten vectors of one value per row.
pub(crate) const fn refit_size(rows: usize, columns: usize) -> usize {
    rows.saturating_mul(columns + 10)
}

/// The distinct labels of `labels`, in the order of their first columns.
pub(crate) fn term_order<'a>(labels: &[&'a str]) -> Vec<&'a str> {
    let mut order: Vec<&str> = Vec::new();
    for &label in labels {
        if !order.contains(&label) {
            order.push(label);
        }
    }
    order
}

/// Whether every column of the term `label` is constant, the intercept,
/// which `drop1` does not drop.
pub(crate) fn intercept_term(x: MatRef<'_, f64>, labels: &[&str], label: &str) -> bool {
    (0..x.ncols())
        .filter(|&j| labels[j] == label)
        .all(|j| crate::fit::constant(x, j))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Family, Link};
    use epistat_linalg::Mat;

    /// The rows and the refit kept are the same whether the candidates run
    /// one at a time, as for a design of many rows, or all at
    /// once.
    #[test]
    fn candidates_one_at_a_time_and_at_once_agree() {
        let n = 400;
        let x = Mat::from_fn(n, 4, |i, j| match j {
            0 => 1.0,
            _ => ((i * (7 + 3 * j)) % 23) as f64 / 23.0 - 0.5,
        });
        let y: Vec<f64> = (0..n).map(|i| ((i * 13) % 5) as f64).collect();
        let glm = Glm::new(Family::Poisson, Link::Log);
        let evaluate = |c: usize| -> Result<(f64, GlmFit), Error> {
            let keep: Vec<bool> = (0..4).map(|j| j != c + 1).collect();
            let reduced = select_columns(x.as_ref(), &keep);
            let fit = glm.fit5(reduced.as_ref(), &y, None, None, None)?;
            Ok((fit.deviance, fit))
        };
        let prefer = |c: usize, deviance: &f64| {
            Some(Preference {
                class: 1,
                value: *deviance,
                position: c,
            })
        };
        let bits = |(rows, kept): (Vec<f64>, Kept)| {
            let (c, fit) = kept.expect("a refit");
            let mut out: Vec<u64> = rows.iter().map(|v| v.to_bits()).collect();
            out.push(c as u64);
            out.extend(fit.fitted.iter().map(|v| v.to_bits()));
            out
        };
        let one = candidates(3, 1, evaluate, prefer).unwrap();
        let all = candidates(3, 3, evaluate, prefer).unwrap();
        assert_eq!(bits(one), bits(all));
    }
}
