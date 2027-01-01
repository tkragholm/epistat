//! Exact conditional logistic regression: inference on some coefficients of
//! a logistic model from the distribution of their sufficient statistics
//! given those of the others, as Stata's `exlogistic` and LogXact.
//!
//! # Model
//!
//! Row $i$ has $y_i$ events in $n_i$ trials, binomial with
//! $\operatorname{logit} p_i = \alpha_{s(i)} + z_i^\top \beta + w_i^\top \gamma$:
//! $z$ are the terms of interest, $w$ the nuisance covariates and $\alpha_s$
//! an intercept for each stratum $s$, one in all without strata. The
//! sufficient statistics are
//!
//! $$
//! T = \sum_i y_i z_i \text{ for } \beta, \qquad
//! S = \sum_i y_i w_i \text{ for } \gamma, \qquad
//! M_s = \sum_{i \in s} y_i \text{ for } \alpha_s,
//! $$
//!
//! and given $S = s$ and $M = m$, $T$ has the distribution
//!
//! $$
//! \Pr(T = t \mid S = s, M = m; \beta) = \frac{c(t, s, m) \exp(\beta^\top t)}{\sum_u c(u, s, m) \exp(\beta^\top u)},
//! $$
//!
//! with $c(t, s, m) = \sum \prod_i \binom{n_i}{y_i}$ over the response vectors
//! with statistics $(t, s, m)$. It does not depend on $\alpha$ or $\gamma$, so
//! inference on $\beta$ from it is exact whatever their values \[1, 2\].
//!
//! # Algorithm
//!
//! Rows of one stratum with the same covariates are one group of $n$ trials.
//! The generating polynomial of a group with covariates $x = (z, w)$ is
//! $\sum_{j=0}^{n} \binom{n}{j} u^{j x} v^{j}$, $v$ marking the stratum's events,
//! and the coefficient of $u^{(t, s)} v^{m}$ in the product over the groups
//! is `c(t, s, m)`, the multivariate shift algorithm of Hirji, Mehta and
//! Patel \[3\]. The product is formed stratum by stratum \[3, 5\]: each
//! stratum's own polynomial is the coefficient of $v^{m_s}$ in the product
//! of its groups, formed one group at a time over a sorted list of states,
//! each a vector of partial sums and the stratum's events with `ln` of its
//! coefficient; the running product over the strata is then multiplied by
//! it, one merge of the list shifted by each of the stratum's points. A
//! state is dropped as soon as a nuisance sum or the stratum's events can no
//! longer reach their observed values through the groups and strata that
//! remain. A stratum whose polynomial is one point, with no events, all its
//! trials events or one covariate pattern, only shifts the statistics by
//! fixed sums, which are added at the end without a pass over the states.
//! Coefficients are added on the log scale,
//! $\log(e^a + e^b) = a + \log(1 + e^{b - a})$ for $a \ge b$, so no count
//! overflows; each holds $\log \binom{n}{j} - n \log 2$ from
//! `epistat_stats::dist::binomial::ln_pmf`, a constant offset that cancels,
//! as does the coefficient of a one-point stratum. The covariates must be
//! whole numbers, which a covariate on a lattice becomes by scaling: the
//! coefficient of $x / h$ is $h$ times that of $x$.
//!
//! With one term and no nuisance covariate the distribution is that of a
//! single sum, and nothing is pruned, so the strata are collapsed instead
//! \[5, 6\]: strata of the same composition, the same events and the same
//! trials at each value of the term, have the same polynomial, and $k$ of
//! them contribute its $k$th power, by the binomial expansion when it has
//! two points and by repeated squaring otherwise. The powers are multiplied
//! in the order of the compositions, as dense arrays over the lattice of the
//! sum, in extended-range arithmetic: each coefficient a mantissa with an
//! exponent of its own, so the far tails neither underflow, as the linear
//! arithmetic of R's `mantelhaen.test(exact = TRUE)` does on many strata,
//! nor lose the accuracy of a sum of logarithms. Every coefficient is a sum
//! of positive products, so its relative error is at most $u = 2^{-53}$ times
//! the number of terms of each product it went through, a few thousand $u$
//! at most for thousands of strata, where each $\log(e^a + e^b)$ of the log
//! scale rounds at about $\lvert a \rvert u$ with $\lvert a \rvert$ growing with the strata. A
//! support whose lattice holds more points than
//! [`ExactLogistic::max_states`] takes the log-scale path.
//!
//! The cost grows with the number of states, which is at most the product
//! of the ranges of the statistics: exponential in the number of terms and
//! nuisance covariates and polynomial in the number of rows. It suits tens
//! to a few thousand rows with a few binary or small integer covariates.
//! One binary term in 20,000 matched sets of five, 100,000 rows, takes
//! about 0.15 seconds collapsed; with a nuisance covariate as well, on the
//! log scale, about `2.7e8` transitions and a few seconds.
//! [`ExactLogistic::max_states`] and [`ExactLogistic::max_work`] bound the
//! states held and the transitions taken, and a problem past either is
//! refused with [`Error::TooLarge`] rather than left to run.
//!
//! # Inference on one term
//!
//! Each term $\beta_k$ is inferred from the distribution of $T_k$ given $S$,
//! $M$ and the other terms' statistics at their observed values, the slice
//! of the joint distribution through the observed point, as `exlogistic`
//! does. It is a [`Tilted`]
//! distribution on the lattice of $T_k$'s values. With $t$ observed,
//! $u_{\text{lo}}$ and $u_{\text{hi}}$ the ends of the support and $P_0$ the
//! distribution at $\beta_k = 0$, with mean $\mu_0$ and variance
//! $\sigma_0^2$, the p-values are
//!
//! $$
//! \begin{aligned}
//! \text{sufficient statistic test:} &\quad p = \min\bigl(1, 2 \min(P_0(T \le t), P_0(T \ge t))\bigr), \cr
//! \text{probability test:} &\quad p = \sum_{u :\thinspace P_0(u) \le P_0(t) (1 + 10^{-7})} P_0(u), \cr
//! \text{score test:} &\quad p = \sum_{u :\thinspace q(u) \ge q(t) (1 - 10^{-7})} P_0(u), \qquad q(u) = (u - \mu_0)^2 / \sigma_0^2.
//! \end{aligned}
//! $$
//!
//! The conditional maximum likelihood estimate solves
//! $\mathbb{E}(T; \beta) = t$ and is infinite when $t$ is $u_{\text{lo}}$ or
//! $u_{\text{hi}}$. The interval at level $1 - \alpha$ has the limits
//!
//! $$
//! \Pr(T \ge t; \beta_L) = \alpha / 2, \qquad \Pr(T \le t; \beta_U) = \alpha / 2,
//! $$
//!
//! with $\beta_L = -\infty$ at $t = u_{\text{lo}}$ and $\beta_U = \infty$ at
//! $t = u_{\text{hi}}$. The median unbiased estimate is
//! $(\beta_- + \beta_+) / 2$ with
//! $\Pr(T \ge t; \beta_-) = \Pr(T \le t; \beta_+) = 1/2$, $\beta_+$ alone at
//! $t = u_{\text{lo}}$ and $\beta_-$ alone at $t = u_{\text{hi}}$.
//!
//! The relative tolerances `1e-7` let outcomes as likely as the one observed
//! count despite their rounding, as R's `fisher.test` does. The estimate
//! reported is the conditional maximum likelihood estimate where it is
//! finite and the median unbiased estimate where it is not \[4\]; both are
//! kept. Its p-value is that of the sufficient statistic test, which the
//! interval inverts; the estimate has no standard error. The roots are found
//! as for [`crate::fisher`], to `1e-12`
//! on the scale of the lattice's step.
//!
//! The joint tests of all terms use the joint distribution of $T$ given $S$
//! and $M$: the probability test as above and the score test with
//! $q(u) = (u - \mu_0)^\top V_0^{+} (u - \mu_0)$, $V_0^{+}$ the generalised
//! inverse of the covariance of $T$ at $\beta = 0$, `exlogistic`'s model
//! score test.
//!
//! With one binary term and no nuisance covariates the conditional
//! distribution is the hypergeometric one, and the probability test, the
//! estimate and the interval are those of Fisher's exact test.
//!
//! # References
//!
//! 1. Cox DR. Analysis of Binary Data. London: Methuen; 1970.
//! 2. Mehta CR, Patel NR. Exact logistic regression: theory and examples.
//!    Stat Med. 1995;14(19):2143-60.
//! 3. Hirji KF, Mehta CR, Patel NR. Computing distributions for exact
//!    logistic regression. J Am Stat Assoc. 1987;82(400):1110-7.
//! 4. Hirji KF, Tsiatis AA, Mehta CR. Median unbiased estimation for binary
//!    data. Am Stat. 1989;43(1):7-11.
//! 5. Vollset SE, Hirji KF, Elashoff RM. Fast computation of exact confidence
//!    limits for the common odds ratio in a series of 2 x 2 tables. J Am Stat
//!    Assoc. 1991;86(414):404-9.
//! 6. Hirji KF. Exact Analysis of Discrete Data. Boca Raton: Chapman and
//!    Hall/CRC; 2006.

use epistat_kernels::math;

pub(crate) mod data;
mod extended;
mod network;

use core::fmt;
use std::collections::BTreeMap;

use epistat_core::{
    Acceptances, CodeOrder, Coefficients, Col, Column, Covariance, Diagnostics, EffectScale,
    Estimate, Estimator, FitError, Fitted, Glance, InputError, Interval, Level, Missing,
    NullDistribution, Role, Scale, Table, Term as CoefficientTerm, Test, TextCol, Tidy,
    VarianceKind, check,
};
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_linalg::eigen::pinv;
use epistat_stats::dist::tilted::Tilted;

use crate::Error;
use crate::conditional::{Conditional, NoRoot};
use crate::engine::ExactData;

use network::{Group, Joint, Limits};

/// The relative tolerance by which an outcome counts as no more likely, or
/// no less extreme, than the one observed.
const TIE: f64 = 1e-7;

/// Eigenvalues of the null covariance of the statistics below this
/// fraction of the largest count as zero in the joint score test.
const RANK_TOLERANCE: f64 = 1e-10;

/// The largest magnitude of a covariate value or a count of trials, so that
/// every sum of their products is an exact integer.
const MAX_VALUE: f64 = 2_147_483_648.0;

epistat_core::spec! {
    /// Exact conditional logistic regression, Stata's `exlogistic`.
    ///
    /// [`fit`](Estimator::fit) reads the events of each row from `outcome`,
    /// its trials from `trials` (1 when not set), the terms of interest from
    /// `terms`, the covariates conditioned on from `nuisance_terms` and the
    /// stratum of each row from `strata`. The terms are coded as a model
    /// without an intercept codes them, since the stratum intercepts are
    /// conditioned on: a factor has a column for each level but the first,
    /// and a constant column is refused. Every column must hold whole
    /// numbers. [`fit_data`](Self::fit_data) takes the columns as
    /// [`ExactData`](crate::engine::ExactData).
    ///
    /// ```
    /// use epistat_core::{Estimator, Table};
    /// use epistat_epi::exact_logistic::ExactLogistic;
    /// use epistat_kernels::math;
    ///
    /// // 3 of 44 exposed and 9 of 36 unexposed with the event, as two rows of
    /// // trials.
    /// let data = Table::builder()
    ///     .col("events", &[3.0, 9.0])
    ///     .col("trials", &[44.0, 36.0])
    ///     .col("exposed", &[1.0, 0.0])
    ///     .build()?;
    /// let fit = ExactLogistic::new()
    ///     .outcome("events")
    ///     .trials("trials")
    ///     .terms("exposed")
    ///     .fit(&data)?;
    /// let term = fit.term("exposed").expect("the term");
    /// // The conditional estimate of the odds ratio is Fisher's, 0.2237.
    /// let estimate = term.estimate().expect("an interior statistic");
    /// assert!((math::exp(estimate.estimate) - 0.223_720_366).abs() < 1e-8);
    /// // The probability test is Fisher's exact test.
    /// assert!((term.probability().p_value().unwrap() - 0.030_079_159_175_167).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct ExactLogistic {
        optional {
            /// The level of the intervals. Default 95%.
            level / get_level: Level = Level::P95, r "level";
            /// The most states of the enumeration held at once. Default
            /// 2,000,000, about 64 MB for each of the three lists it keeps.
            max_states / get_max_states: usize = 2_000_000, r _;
            /// The most state transitions of the enumeration. Default `2e9`,
            /// about 20 seconds at the 10 ns a transition takes at most on a
            /// desktop.
            max_work / get_max_work: u64 = 2_000_000_000, r _;
            /// What a null in a column the fit reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the events of each row: 0 or 1 for a binary
            /// outcome, or a count up to the row's trials.
            outcome / get_outcome: String as into, r "depvar";
            /// The column of the trials of each row, for rows that hold the
            /// events among several units with the same covariates; 1 for
            /// every row when not set.
            trials / get_trials: String as into, r "binomial";
            /// The terms of interest.
            terms / get_terms: Terms as into, r "indepvars";
            /// The covariates conditioned on by their sufficient statistics.
            nuisance_terms / get_nuisance_terms: Terms as into, r "condvars";
            /// The column of the stratum of each row, such as a matched set,
            /// each with its own intercept; one stratum for all rows when
            /// not set.
            strata / get_strata: String as into, r "group";
        }
    }
}

impl Default for ExactLogistic {
    fn default() -> Self {
        Self::new()
    }
}

/// Which estimate a term reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EstimateKind {
    /// The conditional maximum likelihood estimate.
    ConditionalMaximumLikelihood,
    /// The median unbiased estimate, where the conditional maximum
    /// likelihood estimate is infinite.
    MedianUnbiased,
}

/// The exact inference on one term of interest.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ExactTerm {
    name: String,
    statistic: f64,
    support: (f64, f64),
    estimate: Option<Estimate>,
    kind: Option<EstimateKind>,
    conditional_mle: Option<f64>,
    median_unbiased: Option<f64>,
    p_less: Option<f64>,
    p_greater: Option<f64>,
    sufficient: Test,
    probability: Test,
    score: Test,
    null: Vec<(f64, f64)>,
}

impl ExactTerm {
    /// The term's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The observed sufficient statistic $t = \sum_i y_i z_i$.
    #[must_use]
    pub const fn statistic(&self) -> f64 {
        self.statistic
    }

    /// The smallest and the largest value of the statistic given the
    /// others.
    #[must_use]
    pub const fn support(&self) -> (f64, f64) {
        self.support
    }

    /// The coefficient on the log odds scale, with the exact interval and
    /// the p-value of the sufficient statistic test; `None` when the
    /// conditional distribution has one point, so that the data carry no
    /// information on the term.
    #[must_use]
    pub const fn estimate(&self) -> Option<Estimate> {
        self.estimate
    }

    /// Which estimate [`estimate`](Self::estimate) holds.
    #[must_use]
    pub const fn kind(&self) -> Option<EstimateKind> {
        self.kind
    }

    /// The conditional maximum likelihood estimate, `None` when it is
    /// infinite or the distribution has one point.
    #[must_use]
    pub const fn conditional_mle(&self) -> Option<f64> {
        self.conditional_mle
    }

    /// The median unbiased estimate, `None` when the distribution has one
    /// point.
    #[must_use]
    pub const fn median_unbiased(&self) -> Option<f64> {
        self.median_unbiased
    }

    /// $\Pr(T \le t)$ at a coefficient of 0, the p-value against a negative
    /// coefficient.
    #[must_use]
    pub const fn p_less(&self) -> Option<f64> {
        self.p_less
    }

    /// $\Pr(T \ge t)$ at a coefficient of 0, the p-value against a positive
    /// coefficient.
    #[must_use]
    pub const fn p_greater(&self) -> Option<f64> {
        self.p_greater
    }

    /// The sufficient statistic test, `exlogistic`'s `2*Pr(Suff.)`, with the
    /// observed statistic.
    #[must_use]
    pub const fn sufficient(&self) -> &Test {
        &self.sufficient
    }

    /// The conditional probability test, with the observed outcome's
    /// probability as its statistic.
    #[must_use]
    pub const fn probability(&self) -> &Test {
        &self.probability
    }

    /// The conditional score test.
    #[must_use]
    pub const fn score(&self) -> &Test {
        &self.score
    }
}

impl ExactTerm {
    /// The conditional distribution of the statistic at a coefficient of 0:
    /// each value with positive probability and the probability, in order.
    #[must_use]
    pub fn null_distribution(&self) -> &[(f64, f64)] {
        &self.null
    }
}

/// The joint tests of every term of interest.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointTests {
    score: Test,
    probability: Test,
}

impl JointTests {
    /// The conditional score test, `exlogistic`'s model score.
    #[must_use]
    pub const fn score(&self) -> &Test {
        &self.score
    }

    /// The conditional probability test.
    #[must_use]
    pub const fn probability(&self) -> &Test {
        &self.probability
    }
}

/// The result of an [`ExactLogistic`] fit.
///
/// Its coefficient table, from [`Tidy`], holds each term's estimate with
/// its exact interval and the p-value of the sufficient statistic test, and
/// no standard errors; the probability and score tests are on each
/// [`ExactTerm`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct ExactFit {
    terms: Vec<ExactTerm>,
    joint: Option<JointTests>,
    rows: usize,
    level: Level,
    support_points: usize,
    largest_states: usize,
    work: u64,
    diagnostics: Diagnostics,
}

impl ExactFit {
    /// The terms of interest, in the order given.
    #[must_use]
    pub fn terms(&self) -> &[ExactTerm] {
        &self.terms
    }

    /// The joint tests of all terms, `None` when their joint distribution
    /// has one point.
    #[must_use]
    pub fn joint(&self) -> Option<&JointTests> {
        self.joint.as_ref()
    }

    /// The term named `name`.
    #[must_use]
    pub fn term(&self, name: &str) -> Option<&ExactTerm> {
        self.terms.iter().find(|term| term.name == name)
    }

    /// The rows the fit read.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The points of the joint conditional distribution of the terms.
    #[must_use]
    pub const fn support_points(&self) -> usize {
        self.support_points
    }

    /// The most states the enumeration held at once.
    #[must_use]
    pub const fn largest_states(&self) -> usize {
        self.largest_states
    }

    /// The state transitions the enumeration took.
    #[must_use]
    pub const fn work(&self) -> u64 {
        self.work
    }
}

impl fmt::Display for ExactFit {
    /// The joint tests and a table of the terms, as `exlogistic` prints them.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Exact conditional logistic regression, {} rows",
            self.rows
        )?;
        if let Some(joint) = &self.joint {
            let number = |v: Option<f64>| v.map_or_else(|| "NA".into(), |v| format!("{v:.4}"));
            writeln!(
                f,
                "Joint score = {}, p = {}; joint probability test p = {}",
                number(joint.score.statistic()),
                number(joint.score.p_value()),
                number(joint.probability.p_value())
            )?;
        }
        writeln!(
            f,
            "{:<12} {:>12} {:>8} {:>10} {:>12} {:>12}",
            "term", "coef", "suff", "2*Pr(suff)", "lower", "upper"
        )?;
        let mut median = false;
        for term in &self.terms {
            let (coef, lower, upper) = term.estimate.map_or_else(
                || ("NA".to_owned(), "NA".to_owned(), "NA".to_owned()),
                |e| {
                    let limit =
                        |v: Option<f64>| v.map_or_else(|| "NA".into(), |v| format!("{v:.6}"));
                    let interval = e.interval.unwrap_or(Interval::new(None, None, self.level));
                    (
                        format!("{:.6}", e.estimate),
                        limit(interval.lower),
                        limit(interval.upper),
                    )
                },
            );
            let mark = if term.kind == Some(EstimateKind::MedianUnbiased) {
                median = true;
                "*"
            } else {
                " "
            };
            let p = term
                .sufficient
                .p_value()
                .map_or_else(|| "NA".into(), |p| format!("{p:.4}"));
            writeln!(
                f,
                "{:<12} {:>11}{mark} {:>8} {:>10} {:>12} {:>12}",
                term.name, coef, term.statistic, p, lower, upper
            )?;
        }
        if median {
            write!(f, "(*) median unbiased estimate")?;
        }
        Ok(())
    }
}

impl Fitted for ExactFit {
    type Error = Error;

    /// No convergence to report; the rows dropped for a null under
    /// [`Missing::DropRows`].
    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.rows + self.diagnostics.rows_dropped(), self.rows)
    }

    /// One row per term: `term`, `statistic` (the observed sufficient
    /// statistic), `estimate`, `kind` (`cmle` or `median_unbiased`),
    /// `conditional_mle`, `median_unbiased`, `lower`, `upper`,
    /// `p_sufficient`, `p_probability`, `score`, `p_score`, `p_less` and
    /// `p_greater`, null where undefined.
    fn to_table(&self) -> Table<'static> {
        let column = |f: &dyn Fn(&ExactTerm) -> Option<f64>| -> Col<'static, f64> {
            let values: Vec<Option<f64>> = self.terms.iter().map(f).collect();
            Col::from_options(&values)
        };
        let interval = |term: &ExactTerm| term.estimate.and_then(|e| e.interval);
        Table::builder()
            .col(
                "term",
                self.terms
                    .iter()
                    .map(|t| t.name.clone())
                    .collect::<Vec<String>>(),
            )
            .col("statistic", column(&|t| Some(t.statistic)))
            .col("estimate", column(&|t| t.estimate.map(|e| e.estimate)))
            .col(
                "kind",
                TextCol::from_options(
                    &self
                        .terms
                        .iter()
                        .map(|t| {
                            t.kind.map(|kind| match kind {
                                EstimateKind::ConditionalMaximumLikelihood => "cmle".to_owned(),
                                EstimateKind::MedianUnbiased => "median_unbiased".to_owned(),
                            })
                        })
                        .collect::<Vec<Option<String>>>(),
                ),
            )
            .col("conditional_mle", column(&|t| t.conditional_mle))
            .col("median_unbiased", column(&|t| t.median_unbiased))
            .col(
                "lower",
                column(&|t| interval(t).and_then(|i| i.lower).filter(|v| v.is_finite())),
            )
            .col(
                "upper",
                column(&|t| interval(t).and_then(|i| i.upper).filter(|v| v.is_finite())),
            )
            .col("p_sufficient", column(&|t| t.sufficient.p_value()))
            .col("p_probability", column(&|t| t.probability.p_value()))
            .col("score", column(&|t| t.score.statistic()))
            .col("p_score", column(&|t| t.score.p_value()))
            .col("p_less", column(&|t| t.p_less))
            .col("p_greater", column(&|t| t.p_greater))
            .build()
            .expect("the columns of the exact fit's table have one length and distinct names")
    }
}

impl Tidy for ExactFit {
    /// Each term's estimate on the log odds scale with its exact interval
    /// and the p-value of the sufficient statistic test, as `exlogistic`
    /// reports them; no standard errors.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a level other than the fit's, whose exact
    /// intervals need a refit with that level, and for a variance other than
    /// [`VarianceKind::ModelBased`], since the intervals are exact and not
    /// formed from a covariance.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        if !level.same_coverage(self.level) {
            return Err(Error::Unsupported {
                what: "exact intervals at another level than the fit's; refit with that level",
            });
        }
        if variance != VarianceKind::ModelBased {
            return Err(Error::Unsupported {
                what: "a covariance for exact conditional estimates",
            });
        }
        let p = self.terms.len();
        let terms = self
            .terms
            .iter()
            .map(|t| CoefficientTerm::new(t.name.clone(), t.estimate, None))
            .collect();
        Ok(Coefficients::new(
            terms,
            Covariance::new(p, vec![None; p * p])?,
            self.level,
            variance,
            EffectScale::LogOddsRatio,
        )?)
    }

    /// [`VarianceKind::ModelBased`], the only one: the exact intervals use
    /// no covariance.
    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

/// The value at `row` of the column `what` as a whole number of magnitude
/// at most $2^{31}$, not below `floor`.
fn whole(what: &'static str, row: usize, value: f64, floor: f64) -> Result<i64, Error> {
    if !value.is_finite() {
        return Err(InputError::NotFinite {
            what,
            row,
            column: None,
        }
        .into());
    }
    if value.fract() != 0.0 || value.abs() > MAX_VALUE || value < floor {
        return Err(InputError::Domain {
            what,
            value,
            domain: if floor == 0.0 {
                "whole numbers from 0 to 2^31"
            } else {
                "whole numbers from -2^31 to 2^31"
            },
            row: Some(row),
        }
        .into());
    }
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a whole number of magnitude at most 2^31"
    )]
    Ok(value as i64)
}

/// The groups of rows that share stratum and covariates, in the order of
/// the strata's codes and then of the covariates, and the events of each
/// stratum.
fn groups(data: &ExactData<'_>) -> Result<(Vec<Group>, Vec<u64>), Error> {
    let rows = data.events.len();
    let mut lengths = vec![("events", rows)];
    if let Some(trials) = data.trials {
        lengths.push(("trials", trials.len()));
    }
    for (_, values) in &data.terms {
        lengths.push(("term", values.len()));
    }
    for (_, values) in &data.nuisance {
        lengths.push(("nuisance", values.len()));
    }
    if let Some(strata) = data.strata {
        lengths.push(("strata", strata.len()));
    }
    crate::error::columns(&lengths)?;
    if data.terms.is_empty() {
        return Err(InputError::Empty { what: "terms" }.into());
    }
    let names: Vec<&str> = data
        .terms()
        .chain(data.nuisance.iter().map(|(n, _)| *n))
        .collect();
    for (index, name) in names.iter().enumerate() {
        if names[..index].contains(name) {
            return Err(InputError::Duplicate {
                what: "covariate names",
                row: index,
            }
            .into());
        }
    }
    let columns: Vec<&[f64]> = data
        .terms
        .iter()
        .chain(&data.nuisance)
        .map(|(_, values)| *values)
        .collect();
    let mut cells: BTreeMap<(u32, Vec<i64>), (u64, u64)> = BTreeMap::new();
    for row in 0..rows {
        let events = whole("events", row, data.events[row], 0.0)?;
        let trials = match data.trials {
            Some(trials) => whole("trials", row, trials[row], 0.0)?,
            None => 1,
        };
        if events > trials {
            return Err(crate::error::invalid(
                "events",
                "exceed the trials of a row",
            ));
        }
        let mut x = Vec::with_capacity(columns.len());
        for column in &columns {
            x.push(whole("covariates", row, column[row], -MAX_VALUE)?);
        }
        if trials == 0 {
            continue;
        }
        let stratum = data.strata.map_or(0, |s| s[row]);
        let cell = cells.entry((stratum, x)).or_insert((0, 0));
        #[expect(clippy::cast_sign_loss, reason = "counts checked not negative")]
        {
            cell.0 += trials as u64;
            cell.1 += events as u64;
        }
    }
    if cells.is_empty() {
        return Err(InputError::AllZero { what: "trials" }.into());
    }
    let mut groups = Vec::with_capacity(cells.len());
    let mut stratum_events: Vec<u64> = Vec::new();
    let mut code = None;
    for ((stratum, x), (trials, events)) in cells {
        if code != Some(stratum) {
            code = Some(stratum);
            stratum_events.push(0);
        }
        let index = stratum_events.len() - 1;
        stratum_events[index] += events;
        groups.push(Group {
            stratum: index,
            trials,
            events,
            x,
        });
    }
    Ok((groups, stratum_events))
}

/// The error of a root search that failed, which the monotone functions of
/// a support with at least two points rule out.
const fn no_root(_: NoRoot) -> Error {
    Error::Invalid {
        what: "data",
        rule: "no coefficient solves the conditional equation",
    }
}

/// The probabilities of the points with log weights `ln_weights`.
fn normalise(ln_weights: &[f64]) -> Vec<f64> {
    let top = ln_weights.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b));
    let mut p: Vec<f64> = ln_weights.iter().map(|l| math::exp(l - top)).collect();
    let total: f64 = p.iter().sum();
    for v in &mut p {
        *v /= total;
    }
    p
}

/// The conditional probability and score tests of the observed point, at
/// index `observed`, of a distribution on `points` (`dimension` values
/// each, one after another) with probabilities `probabilities`; `None` when
/// the covariance of the points is 0.
fn exact_tests(
    points: &[f64],
    dimension: usize,
    probabilities: &[f64],
    observed: usize,
) -> Option<(Test, Test)> {
    let d = dimension;
    let point = |i: usize| &points[i * d..(i + 1) * d];
    let p_observed = probabilities[observed];
    let probability = probabilities
        .iter()
        .filter(|&&p| p <= p_observed * (1.0 + TIE))
        .sum::<f64>()
        .min(1.0);

    let mut mean = vec![0.0; d];
    for (i, &p) in probabilities.iter().enumerate() {
        for (m, &u) in mean.iter_mut().zip(point(i)) {
            *m += p * u;
        }
    }
    let mut covariance = vec![0.0; d * d];
    for (i, &p) in probabilities.iter().enumerate() {
        let u = point(i);
        for a in 0..d {
            for b in 0..d {
                covariance[a * d + b] += p * (u[a] - mean[a]) * (u[b] - mean[b]);
            }
        }
    }
    let (inverse, _) = pinv(&covariance, d, RANK_TOLERANCE)?;
    let form = |i: usize| {
        let u = point(i);
        let mut q = 0.0;
        for a in 0..d {
            for b in 0..d {
                q += (u[a] - mean[a]) * inverse[a * d + b] * (u[b] - mean[b]);
            }
        }
        q
    };
    let q_observed = form(observed);
    let mut score = 0.0;
    for (i, &p) in probabilities.iter().enumerate() {
        if form(i) >= q_observed * (1.0 - TIE) {
            score += p;
        }
    }
    Some((
        Test::new(
            Some(q_observed),
            None,
            Some(score.min(1.0)),
            NullDistribution::Exact,
        ),
        Test::new(
            Some(p_observed),
            None,
            Some(probability),
            NullDistribution::Exact,
        ),
    ))
}

/// The greatest common divisor of two non-negative integers.
const fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// The inference on term `k` from the slice of `joint` through the observed
/// values of the other terms.
fn term(name: &str, joint: &Joint, k: usize, level: Level) -> Result<ExactTerm, Error> {
    let observed = &joint.observed;
    let mut slice: Vec<(i64, f64)> = Vec::new();
    for (i, &l) in joint.ln_weights.iter().enumerate() {
        let u = joint.point(i);
        if u.iter()
            .enumerate()
            .all(|(j, &v)| j == k || v == observed[j])
        {
            slice.push((u[k], l));
        }
    }
    let lo = slice.iter().map(|s| s.0).min().unwrap_or(observed[k]);
    let hi = slice.iter().map(|s| s.0).max().unwrap_or(observed[k]);
    // The values lie on the lattice lo + step i; the distribution is formed
    // over i, whose coefficient is step times the term's.
    let step = slice.iter().fold(0, |g, s| gcd(g, s.0 - lo)).max(1);
    let index = |t: i64| usize::try_from((t - lo) / step).unwrap_or(usize::MAX);
    let size = index(hi) + 1;
    let mut ln_weights = vec![f64::NEG_INFINITY; size];
    for &(t, l) in &slice {
        ln_weights[index(t)] = l;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "statistics and steps are sums of values of magnitude below 2^31 over rows \
                  below 2^31"
    )]
    let (t_observed, step_f, lo_f) = (observed[k] as f64, step as f64, lo as f64);
    #[expect(
        clippy::cast_precision_loss,
        reason = "an index of the lattice, below the number of states"
    )]
    let x = index(observed[k]) as f64;
    let distribution = Tilted::new(0.0, &ln_weights)
        .expect("finite weights on a lattice that holds the observed point");
    let probabilities = distribution.probabilities().to_vec();
    let mut null = Vec::new();
    let mut points = Vec::new();
    let mut at = lo_f;
    for &p in &probabilities {
        if p > 0.0 {
            null.push((at, p));
        }
        points.push(at);
        at += step_f;
    }
    let mut result = ExactTerm {
        name: name.to_owned(),
        statistic: t_observed,
        support: (lo_f, hi as f64),
        estimate: None,
        kind: None,
        conditional_mle: None,
        median_unbiased: None,
        p_less: None,
        p_greater: None,
        sufficient: Test::new(Some(t_observed), None, None, NullDistribution::Exact),
        probability: Test::new(None, None, None, NullDistribution::Exact),
        score: Test::new(None, None, None, NullDistribution::Exact),
        null,
    };
    if lo == hi {
        return Ok(result);
    }
    let p_less = distribution.cdf(x);
    let p_greater = distribution.sf(x - 1.0);
    let sufficient = (2.0 * p_less.min(p_greater)).min(1.0);
    let tests = exact_tests(&points, 1, &probabilities, index(observed[k]));
    let conditional = Conditional::new(distribution, x);
    let scale = |theta: f64| theta / step_f;
    let cmle = conditional.estimate().map_err(no_root)?.map(scale);
    let median = conditional.median_unbiased().map_err(no_root)?.map(scale);
    let alpha = level.alpha_value() / 2.0;
    let lower = scale(conditional.lower(alpha).map_err(no_root)?);
    let upper = scale(conditional.upper(alpha).map_err(no_root)?);
    let (value, kind) = match cmle {
        Some(v) => (Some(v), EstimateKind::ConditionalMaximumLikelihood),
        None => (median, EstimateKind::MedianUnbiased),
    };
    result.estimate = value.map(|v| {
        Estimate::new(
            v,
            None,
            Some(Interval::new(Some(lower), Some(upper), level)),
            Some(sufficient),
            Scale::Identity,
        )
    });
    result.kind = value.map(|_| kind);
    result.conditional_mle = cmle;
    result.median_unbiased = median;
    result.p_less = Some(p_less);
    result.p_greater = Some(p_greater);
    result.sufficient = Test::new(
        Some(t_observed),
        None,
        Some(sufficient),
        NullDistribution::Exact,
    );
    if let Some((score, probability)) = tests {
        result.score = score;
        result.probability = probability;
    }
    Ok(result)
}

impl ExactLogistic {
    /// The exact conditional inference on the terms of `data`, conditioning
    /// on the nuisance covariates and on an intercept for each stratum.
    ///
    /// # Errors
    ///
    /// Inside [`FitError::Failed`]: [`Error::Input`] for columns of different lengths or no rows, no
    /// term, a repeated name, events or trials that are not whole numbers
    /// from 0 to $2^{31}$, covariates that are not whole numbers of magnitude
    /// at most $2^{31}$, or no row with a trial; [`Error::Invalid`] for a row
    /// with more events than trials or a limit of 0; [`Error::TooLarge`]
    /// when the enumeration would pass [`max_states`](Self::max_states) or
    /// [`max_work`](Self::max_work).
    ///
    /// # Panics
    ///
    /// Only on a broken internal invariant: the observed responses are
    /// always among those the enumeration counts.
    pub fn fit_data(&self, data: &ExactData<'_>) -> Result<ExactFit, FitError<ExactFit, Error>> {
        Ok(self.enumerate(data)?)
    }

    fn enumerate(&self, data: &ExactData<'_>) -> Result<ExactFit, Error> {
        if self.max_states == 0 || self.max_work == 0 {
            return Err(crate::error::invalid("limits", "must be above 0"));
        }
        let (groups, stratum_events) = groups(data)?;
        let p = data.terms.len();
        let limits = Limits {
            states: self.max_states,
            work: self.max_work,
        };
        let joint = network::joint(&groups, &stratum_events, p, limits)?;
        let terms = data
            .terms
            .iter()
            .enumerate()
            .map(|(k, (name, _))| term(name, &joint, k, self.level))
            .collect::<Result<Vec<_>, _>>()?;
        let joint_tests = if p == 1 {
            terms[0].estimate.map(|_| JointTests {
                score: terms[0].score,
                probability: terms[0].probability,
            })
        } else {
            let observed = (0..joint.ln_weights.len())
                .find(|&i| joint.point(i) == joint.observed.as_slice())
                .expect("the observed responses are one of the vectors counted");
            #[expect(
                clippy::cast_precision_loss,
                reason = "statistics are sums of values of magnitude below 2^31 over rows below 2^31"
            )]
            let points: Vec<f64> = joint.points.iter().map(|&v| v as f64).collect();
            let probabilities = normalise(&joint.ln_weights);
            exact_tests(&points, p, &probabilities, observed)
                .map(|(score, probability)| JointTests { score, probability })
        };
        Ok(ExactFit {
            terms,
            joint: joint_tests,
            rows: data.events.len(),
            level: self.level,
            support_points: joint.ln_weights.len(),
            largest_states: joint.largest,
            work: joint.work,
            diagnostics: Diagnostics::new(Acceptances::none()),
        })
    }

    /// The fit of the table's columns, each row counted `counts[row]` times
    /// when counts are given: the events and trials of a row are multiplied
    /// by its count, which is the same as repeating the row, and a row
    /// counted 0 times is left out.
    fn fit_counted(&self, data: &Table<'_>, counts: Option<&[u32]>) -> Result<ExactFit, Error> {
        let outcome = self
            .outcome
            .as_deref()
            .ok_or(InputError::RoleNotSet { role: "outcome" })?;
        let terms = self
            .terms
            .as_ref()
            .ok_or(InputError::RoleNotSet { role: "terms" })?;
        if let Some(counts) = counts {
            check::same_length("counts", data.n_rows(), counts.len())?;
        }
        let mut read: Vec<&str> = vec![outcome];
        read.extend(self.trials.as_deref());
        read.extend(self.strata.as_deref());
        read.extend(terms.columns());
        if let Some(nuisance) = &self.nuisance_terms {
            read.extend(nuisance.columns());
        }
        let complete = match self.missing {
            Missing::DropRows => data.complete_rows(&read)?,
            Missing::Error => (0..data.n_rows()).collect(),
        };
        let dropped = data.n_rows() - complete.len();
        let kept: Vec<usize> = match counts {
            Some(counts) => complete
                .into_iter()
                .filter(|&row| counts[row] > 0)
                .collect(),
            None => complete,
        };
        let selected;
        let table = if kept.len() == data.n_rows() {
            data
        } else {
            selected = data.select_when_read(&kept)?;
            &selected
        };
        let multiplier = |row: usize| counts.map_or(1.0, |counts| f64::from(counts[kept[row]]));

        let events: Vec<f64> = numbers(table, "outcome", outcome)?
            .values()
            .iter()
            .enumerate()
            .map(|(row, &value)| value * multiplier(row))
            .collect();
        let trials: Option<Vec<f64>> = match (self.trials.as_deref(), counts) {
            (Some(name), _) => Some(
                numbers(table, "trials", name)?
                    .values()
                    .iter()
                    .enumerate()
                    .map(|(row, &value)| value * multiplier(row))
                    .collect(),
            ),
            (None, Some(_)) => Some((0..table.n_rows()).map(multiplier).collect()),
            (None, None) => None,
        };
        let strata = self
            .strata
            .as_deref()
            .map(|name| Role::new("strata", name).code(table, CodeOrder::Natural))
            .transpose()?;
        let design = Design::build(terms, table, Intercept::Absorbed)?;
        let nuisance = self
            .nuisance_terms
            .as_ref()
            .map(|nuisance| Design::build(nuisance, table, Intercept::Absorbed))
            .transpose()?;

        let mut view = ExactData::new(&events);
        if let Some(trials) = &trials {
            view = view.trials(trials);
        }
        if let Some(strata) = &strata {
            view = view.strata(strata.codes().values());
        }
        let term_names = design.names().to_vec();
        let (term_columns, _) = design.into_parts();
        for (j, name) in term_names.iter().enumerate() {
            view = view.term(name, term_columns.col_as_slice(j));
        }
        let nuisance_names = nuisance.as_ref().map_or_default(|n| n.names().to_vec());
        let nuisance_columns = nuisance.map(|n| n.into_parts().0);
        if let Some(columns) = &nuisance_columns {
            for (j, name) in nuisance_names.iter().enumerate() {
                view = view.nuisance(name, columns.col_as_slice(j));
            }
        }
        let mut fit = self.enumerate(&view)?;
        fit.rows = table.n_rows();
        fit.diagnostics = Diagnostics::new(Acceptances::none().with_missing(self.missing))
            .with_rows_dropped(dropped);
        Ok(fit)
    }
}

/// The column `name` as numbers: a bool column as 0 and 1, any other as
/// the numeric role reads it.
fn numbers<'a>(table: &Table<'a>, role: &'static str, name: &str) -> Result<Col<'a, f64>, Error> {
    let reader = Role::new(role, name);
    Ok(match table.get(name) {
        Some(Column::Bool(_)) => reader.binary_f64(table)?,
        _ => reader.numeric(table)?,
    })
}

impl Estimator for ExactLogistic {
    type Fit = ExactFit;
    type Error = Error;

    /// The exact conditional inference on the terms of `data`; see the
    /// [type](ExactLogistic).
    ///
    /// # Errors
    ///
    /// Inside [`FitError::Failed`]: [`InputError::RoleNotSet`] without an
    /// `outcome` or `terms`; the errors of the role readers and of the
    /// design for a missing column, a column of another kind, a constant
    /// term or a null under [`Missing::Error`]; and those of
    /// [`fit_data`](ExactLogistic::fit_data).
    fn fit(&self, data: &Table<'_>) -> Result<ExactFit, FitError<ExactFit, Error>> {
        Ok(self.fit_counted(data, None)?)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<ExactFit, FitError<ExactFit, Error>> {
        Ok(self.fit_counted(data, Some(counts))?)
    }
}
