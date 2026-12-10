//! The wild cluster bootstrap of a linear restriction on the coefficients of
//! a linear model, for inference with few clusters: the bootstrap of
//! `boottest` \[1\] and `fwildclusterboot`, with ties to the observed
//! statistic counted in the p-value.
//!
//! [`FeolsFit::wild_bootstrap`](crate::FeolsFit::wild_bootstrap) takes a fit
//! with absorbed fixed effects, and [`GlmFit::wild_bootstrap`](crate::GlmFit::wild_bootstrap)
//! a Gaussian fit with the identity link, which is ordinary or weighted least
//! squares. Both test $H_0: a^\top \beta = r$ against the two-sided alternative and
//! give the confidence interval that inverts the test.
//!
//! # Method
//!
//! With the design $X$ (demeaned when fixed effects are absorbed), weights
//! $W$, $B = (X^\top W X)^{-1}$, $q = B a$ and one-way clusters $g = 1, \dots, G$, the
//! statistic is
//!
//! $$
//! t = \frac{a^\top \hat\beta - r}{\sqrt{c \sum_g (q^\top s_g)^2}}, \qquad s_g = X_g^\top W_g e_g, \qquad
//! c = \frac{G}{G - 1} \frac{n - 1}{n - k},
//! $$
//!
//! the cluster-robust (CRV1) t statistic, with $n$ rows and $k$ coefficients
//! that are not aliased; the fixed effects do not enter $k$, as in
//! `fwildclusterboot`'s default `boot_ssc()`. The factor $c$ is common to the
//! statistic and to every bootstrap statistic, so it changes neither the
//! p-value nor the interval.
//!
//! With the null imposed (WCR, the default \[1\]\[2\]), replicate $b$ draws one
//! weight $v_g$ per cluster, forms $y^\ast = X \tilde\beta + v_g \tilde u$ from the fit $\tilde\beta$
//! under $H_0$ and its residuals $\tilde u$, refits and computes the statistic $t^\ast_b$
//! of $a^\top \beta^\ast = r$ in the same way. Without the null imposed (WCU),
//! $y^\ast = X \hat\beta + v_g e$ and $t^\ast_b$ tests $a^\top \beta^\ast = a^\top \hat\beta$.
//! No refit is done: $\tilde\beta = \hat\beta - q (a^\top \hat\beta - r) / (a^\top q)$,
//! so $\tilde u = e + X q \delta$ with $\delta = (a^\top \hat\beta - r) / (a^\top q)$, and
//!
//! $$
//! t^\ast_b = \frac{n_0^\top v + \delta n_1^\top v}{\sqrt{c \thinspace \lVert A_0 v + \delta A_1 v \rVert^2}},
//! $$
//!
//! where $n_g = q^\top X^\top W d_g$ and
//! $A_{hg} = q^\top X_h^\top W_h d_g - q^\top X_h^\top W_h X_h B X^\top W d_g$
//! with $d_g$ the residual part of cluster $g$ (the $e$ part
//! for $n_0$ and $A_0$, the $X q$ part for $n_1$ and $A_1$), projected off the
//! fixed effects when a factor is not nested in the clusters \[3\]. For
//! factors nested in the clusters the projection changes nothing and is
//! skipped. Each replicate keeps five numbers, $n_0^\top v$, $n_1^\top v$, $\lVert A_0 v \rVert^2$,
//! $(A_0 v)^\top (A_1 v)$ and $\lVert A_1 v \rVert^2$, so the p-value at any $r$ costs one pass
//! over the replicates. A replicate takes $O(G k)$ operations when the fixed
//! effects are nested in the clusters and $O(G^2)$ otherwise; the projection
//! demeans $2G$ columns once.
//!
//! # P-values
//!
//! [`Tails::Symmetric`] gives the share of replicates with $\lvert t^\ast_b \rvert \ge \lvert t \rvert$
//! and [`Tails::Equal`] twice the smaller share of $t^\ast_b \le t$ and $t^\ast_b \ge t$,
//! at most 1. A replicate whose statistic agrees with $t$ to a relative
//! $10^{-9}$ counts as at least as extreme, so the draw $v = 1$, which
//! reproduces the data, counts whatever its rounding. With every pattern
//! used, the observed statistic is then counted among the patterns, as a
//! randomisation test over sign changes counts it \[5\], and the p-value is
//! at least $2/2^G$ with Rademacher weights. `boottest` and `fwildclusterboot`
//! count only replicates beyond $t$, so with every Rademacher pattern used
//! and the null imposed, where the pattern of ones and its negative give
//! $\lvert t \rvert$ again, their p-value is lower by $2/2^G$, and their interval is
//! narrower. With the null imposed, a draw that gives every cluster the same
//! weight $v$ gives $t^\ast = \operatorname{sign}(v) t$ exactly, so drawn weights tie too: in
//! $2/2^G$ of draws with Rademacher weights, $6/6^G$ with Webb's and about
//! $0.724^G$ with Mammen's, where the weight $-0.618$ has probability
//! $0.724$. With Mammen weights and eight clusters that share is 0.075, so
//! counting ties keeps the test from rejecting at 5%; Rademacher or Webb
//! weights suit few clusters better.
//!
//! The interval is the set of $r$ whose p-value exceeds $1 - \text{level}$. Each
//! limit is found by doubling outward from $a^\top \hat\beta$ in steps of the standard
//! error until the p-value is at most $1 - \text{level}$, then by bisection to
//! adjacent floating-point numbers, and is the last $r$ inside. A limit is
//! `None` when no $r$ within $2^{40}$ standard errors is rejected, which
//! happens with few clusters and a level the replicates cannot reach.
//!
//! # Weights
//!
//! [`WildWeights`] gives the distribution of $v_g$. With Rademacher or Webb
//! weights and $G$ clusters, when the $2^G$ or $6^G$ equally likely patterns
//! number no more than the replicates asked for, every pattern is used once
//! instead of drawing, and the p-value is exact for that distribution.
//! `fwildclusterboot` 0.14.3 does the same for Rademacher weights and draws
//! Webb weights. Otherwise replicate `b` draws its weights from
//! `Stream::for_replicate(seed, b)` of `epistat-rng`, in cluster order.
//! Clusters are numbered in order of first appearance among the rows that
//! enter the fit.
//!
//! # References
//!
//! 1. Roodman D, MacKinnon JG, Nielsen MØ, Webb MD. Fast and wild:
//!    bootstrap inference in Stata using boottest. Stata J.
//!    2019;19(1):4-60. doi:10.1177/1536867X19830877
//! 2. Cameron AC, Gelbach JB, Miller DL. Bootstrap-based improvements for
//!    inference with clustered errors. Rev Econ Stat. 2008;90(3):414-27.
//!    doi:10.1162/rest.90.3.414
//! 3. MacKinnon JG. Fast cluster bootstrap methods for linear regression
//!    models. Econom Stat. 2023;26:52-71. doi:10.1016/j.ecosta.2021.11.005
//! 4. Webb MD. Reworking wild bootstrap-based inference for clustered
//!    errors. Can J Econ. 2023;56(3):839-58. doi:10.1111/caje.12661
//! 5. Canay IA, Romano JP, Shaikh AM. Randomization tests under an
//!    approximate symmetry assumption. Econometrica. 2017;85(3):1013-30.
//!    doi:10.3982/ECTA13081

use epistat_core::{Bootstrap, Interval, Level, Test};
use epistat_linalg::{Attempt, Factor, Mat, MatRef, row_scaled_gram};
use epistat_rng::Stream;
use rayon::prelude::*;

use crate::absorb::{Absorb, FixedEffects};
use crate::error::length;
use crate::family::{Family, Link};
use crate::feols::FeolsFit;
use crate::fit::GlmFit;
use crate::{Error, GlmData};

/// The relative agreement within which a replicate's statistic counts as
/// equal to the observed one.
const TIE: f64 = 1e-9;

/// The largest number of standard errors the interval search goes out.
const REACH: f64 = 1_099_511_627_776.0;

/// The distribution of the weight of a cluster.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum WildWeights {
    /// $-1$ and $1$, each with probability $1/2$.
    #[default]
    Rademacher,
    /// $\pm\sqrt{1/2}$, $\pm 1$ and $\pm\sqrt{3/2}$, each with probability $1/6$, for
    /// fewer than about a dozen clusters \[4\].
    Webb,
    /// $-(\sqrt{5} - 1)/2$ with probability $(\sqrt{5} + 1)/(2 \sqrt{5})$, and
    /// $(\sqrt{5} + 1)/2$ otherwise.
    Mammen,
    /// Standard normal.
    Normal,
}

/// The p-value of the two-sided test.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Tails {
    /// From $\lvert t^\ast \rvert$ against $\lvert t \rvert$, as `fwildclusterboot`'s `"two-tailed"`.
    #[default]
    Symmetric,
    /// Twice the smaller tail, as `fwildclusterboot`'s `"equal-tailed"`.
    Equal,
}

/// The restriction $a^\top \beta = r$ tested.
#[derive(Clone, Debug, PartialEq)]
pub enum Hypothesis {
    /// The coefficient of column `column` of the design equals `value`.
    Coefficient {
        /// The column.
        column: usize,
        /// The value under the null.
        value: f64,
    },
    /// $\sum_j a_j \beta_j = r$ with $a$ the `weights` and $r$ the `value`,
    /// one weight per column of the design.
    Combination {
        /// The weights.
        weights: Vec<f64>,
        /// The value under the null.
        value: f64,
    },
}

/// The controls of the bootstrap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WildBootstrap {
    /// The replicates and the seed.
    pub bootstrap: Bootstrap,
    /// The distribution of the cluster weights.
    pub weights: WildWeights,
    /// Whether the bootstrap data are drawn from the fit under the null
    /// (WCR) or from the unrestricted fit (WCU).
    pub impose_null: bool,
    /// The p-value.
    pub tails: Tails,
    /// The level of the interval.
    pub level: Level,
    /// The controls of the demeaning, for fixed effects not nested in the
    /// clusters.
    pub absorb: Absorb,
}

impl WildBootstrap {
    /// Rademacher weights with the null imposed, the symmetric p-value and a
    /// 95% interval, the defaults of `boottest` and `fwildclusterboot`.
    #[must_use]
    pub const fn new(bootstrap: Bootstrap) -> Self {
        Self {
            bootstrap,
            weights: WildWeights::Rademacher,
            impose_null: true,
            tails: Tails::Symmetric,
            level: Level::P95,
            absorb: Absorb::new(),
        }
    }
}

/// The test of a restriction and its interval.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct WildTest {
    estimate: f64,
    std_error: f64,
    test: Test,
    interval: Interval,
    statistics: Vec<f64>,
    enumerated: bool,
    clusters: usize,
}

impl WildTest {
    /// $a^\top \hat\beta$.
    #[must_use]
    pub const fn estimate(&self) -> f64 {
        self.estimate
    }

    /// The CRV1 standard error of the estimate.
    #[must_use]
    pub const fn std_error(&self) -> f64 {
        self.std_error
    }

    /// The statistic $(a^\top \hat\beta - r) / \mathrm{se}$ at the hypothesis and its
    /// bootstrap p-value, referred to the bootstrap distribution.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The values of $r$ the test does not reject at the level.
    #[must_use]
    pub const fn interval(&self) -> &Interval {
        &self.interval
    }

    /// The bootstrap statistics at the hypothesis, one per replicate.
    #[must_use]
    pub fn statistics(&self) -> &[f64] {
        &self.statistics
    }

    /// Whether every pattern of weights was used once.
    #[must_use]
    pub const fn is_enumerated(&self) -> bool {
        self.enumerated
    }

    /// The clusters.
    #[must_use]
    pub const fn clusters(&self) -> usize {
        self.clusters
    }
}

impl AsRef<Test> for WildTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl core::fmt::Display for WildTest {
    /// The estimate with its standard error, the test, and the interval.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "estimate: {:.4} (se {:.4}), {} clusters",
            self.estimate, self.std_error, self.clusters
        )?;
        writeln!(f, "{}", self.test)?;
        write!(f, "interval: {}", self.interval)
    }
}

/// A weighted least-squares fit over the rows that enter it and its
/// columns that are not aliased.
struct Model<'a> {
    /// $n \times k$, demeaned when fixed effects are absorbed.
    design: MatRef<'a, f64>,
    weights: Option<&'a [f64]>,
    residuals: &'a [f64],
    /// $(X^\top W X)^{-1}$.
    bread: MatRef<'a, f64>,
    /// The coefficients of the kept columns.
    beta: Vec<f64>,
    /// The input column of each kept column.
    columns: &'a [usize],
    /// The input columns.
    n_columns: usize,
}

/// Removes the fixed effects from columns given on the rows that enter.
type Project<'a> = dyn Fn(&[Vec<f64>]) -> Result<Vec<Vec<f64>>, Error> + Sync + 'a;

/// The residual part of the clusters: the cluster sums $X^\top W d_g$, $k$
/// per cluster, and $q^\top X_h^\top W_h d_g$, diagonal when nothing is projected.
struct Part {
    sums: Vec<f64>,
    cross: Vec<f64>,
}

impl FeolsFit {
    /// The wild cluster bootstrap of `hypothesis` over the clusters
    /// `clusters`, one code per input row, with `fe` the fixed effects the
    /// fit was made with. See the [module](crate::wild).
    ///
    /// ```
    /// use epistat_core::{Bootstrap, Seed};
    /// use epistat_glm::wild::{Hypothesis, WildBootstrap};
    /// use epistat_glm::engine::FeolsData;
    /// use epistat_glm::{Feols, FixedEffects, Singletons};
    /// use epistat_linalg::Mat;
    ///
    /// let firm: Vec<u32> = (0..40).map(|i| i / 4).collect();
    /// let state: Vec<u32> = firm.iter().map(|f| f / 2).collect();
    /// let x = Mat::from_fn(40, 1, |i, _| ((i * 7) % 11) as f64);
    /// let y: Vec<f64> = (0..40).map(|i| 0.5 * x[(i, 0)] + ((i * 5) % 9) as f64).collect();
    /// let fe = FixedEffects::new(&[&firm], None, Singletons::Remove)?;
    /// let fit = Feols::default().fit_data(&FeolsData::builder(x.as_ref(), &y, &fe).build()?)?;
    /// let null = Hypothesis::Coefficient { column: 0, value: 0.0 };
    /// let test = fit.wild_bootstrap(&fe, &state, &null, &WildBootstrap::new(Bootstrap::new(999, Seed(1))))?;
    /// // Five clusters: every one of the 32 sign patterns is used.
    /// assert!(test.is_enumerated() && test.statistics().len() == 32);
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`FeolsFit::fixed_effects`], [`Error::Input`] when `clusters` does
    /// not have one code per input row, [`Error::Invalid`] for fewer than two
    /// clusters, no replicates, or a hypothesis that names a column outside
    /// the design, puts weight on an aliased column or on none, and
    /// [`Error::Undefined`] when the standard error is zero, as well as the
    /// errors of the demeaning when a factor is not nested in the clusters.
    pub fn wild_bootstrap(
        &self,
        fe: &FixedEffects,
        clusters: &[u32],
        hypothesis: &Hypothesis,
        options: &WildBootstrap,
    ) -> Result<WildTest, Error> {
        self.check(fe)?;
        length("clusters", fe.n_input(), clusters.len())?;
        let (codes, count) = Self::clusters_of(fe, clusters);
        let nested = Self::nested(fe, &[clusters]).iter().all(|&n| n);
        let beta = self
            .kept_columns()
            .iter()
            .map(|&j| self.estimates()[j].unwrap_or(0.0))
            .collect();
        let model = Model {
            design: self.design(),
            weights: fe.weights(),
            residuals: self.residuals(),
            bread: self.bread(),
            beta,
            columns: self.kept_columns(),
            n_columns: self.estimates().len(),
        };
        let absorb = options.absorb;
        let project = move |columns: &[Vec<f64>]| -> Result<Vec<Vec<f64>>, Error> {
            let rows = fe.rows();
            let scattered: Vec<Vec<f64>> = columns
                .iter()
                .map(|column| {
                    let mut full = vec![0.0; fe.n_input()];
                    for (&row, &value) in rows.iter().zip(column) {
                        full[row] = value;
                    }
                    full
                })
                .collect();
            let views: Vec<&[f64]> = scattered.iter().map(Vec::as_slice).collect();
            let demeaned = fe.demean(&views, &absorb)?;
            Ok((0..columns.len())
                .map(|j| demeaned.column(j).to_vec())
                .collect())
        };
        let project: Option<&Project<'_>> = if nested { None } else { Some(&project) };
        run(&model, &codes, count, project, hypothesis, options)
    }
}

impl GlmFit {
    /// The wild cluster bootstrap of `hypothesis` over the clusters
    /// `clusters`, one code per row of `data`, for a Gaussian fit with the
    /// identity link and prior weights, which is least squares. Rows of
    /// weight 0 do not enter. See the [module](crate::wild).
    ///
    /// ```
    /// use epistat_core::{Bootstrap, Seed};
    /// use epistat_glm::wild::{Hypothesis, WildBootstrap, WildWeights};
    /// use epistat_glm::{Family, Glm, Link};
    /// use epistat_glm::engine::GlmData;
    /// use epistat_linalg::Mat;
    ///
    /// let school: Vec<u32> = (0..60).map(|i| i / 6).collect();
    /// let x = Mat::from_fn(60, 2, |i, j| if j == 0 { 1.0 } else { ((i * 7) % 13) as f64 });
    /// let y: Vec<f64> = (0..60).map(|i| 1.0 + 0.2 * x[(i, 1)] + ((i * 5) % 9) as f64).collect();
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Gaussian, Link::Identity).fit_data(&data)?;
    /// let options = WildBootstrap {
    ///     weights: WildWeights::Webb,
    ///     ..WildBootstrap::new(Bootstrap::new(9_999, Seed(7)))
    /// };
    /// let null = Hypothesis::Coefficient { column: 1, value: 0.0 };
    /// let test = fit.wild_bootstrap_data(&data, &school, &null, &options)?;
    /// assert!(!test.is_enumerated() && test.statistics().len() == 9_999);
    /// assert!(test.interval().lower.is_some_and(|l| l < test.estimate()));
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for another family or link, a ridge, or weights
    /// that are not prior weights, the errors of [`GlmFit::checked`] when `data`
    /// are not the data of the fit, [`Error::Input`] when `clusters` does
    /// not have one code per row, and the errors of
    /// [`FeolsFit::wild_bootstrap`] for the clusters, the hypothesis and the
    /// standard error.
    pub fn wild_bootstrap_data(
        &self,
        data: &GlmData<'_>,
        clusters: &[u32],
        hypothesis: &Hypothesis,
        options: &WildBootstrap,
    ) -> Result<WildTest, Error> {
        let model = self.spec();
        if *model.get_family() != Family::Gaussian || *model.get_link() != Link::Identity {
            return Err(Error::Unsupported {
                what: "the wild cluster bootstrap of a model other than least squares",
            });
        }
        if *model.get_ridge() != 0.0 {
            return Err(Error::Unsupported {
                what: "the wild cluster bootstrap of a fit with a ridge",
            });
        }
        data.prior_weights_only("the wild cluster bootstrap with case weights")?;
        self.check_data(data)?;
        length("clusters", data.n_rows(), clusters.len())?;
        let x = data.x();
        let weights = data.weights();
        let rows: Vec<usize> = (0..data.n_rows())
            .filter(|&i| weights.is_none_or(|w| w[i] > 0.0))
            .collect();
        let columns: Vec<usize> = (0..self.coefficients.len())
            .filter(|&j| self.coefficients[j].is_some())
            .collect();
        let design = Mat::from_fn(rows.len(), columns.len(), |i, a| x[(rows[i], columns[a])]);
        let kept_weights: Option<Vec<f64>> = weights.map(|w| rows.iter().map(|&i| w[i]).collect());
        let residuals: Vec<f64> = rows.iter().map(|&i| data.y()[i] - self.fitted[i]).collect();
        let root: Vec<f64> = kept_weights
            .as_deref()
            .map_or_else(Vec::new, |w| w.iter().map(|v| v.sqrt()).collect());
        let gram = row_scaled_gram(design.as_ref(), |i| root.get(i).copied().unwrap_or(1.0));
        let bread = if columns.is_empty() {
            Mat::<f64>::zeros(0, 0)
        } else {
            Factor::new(gram.as_ref(), &Attempt::SYMMETRIC)?
                .solve(Mat::<f64>::identity(columns.len(), columns.len()).as_ref())?
        };
        let (codes, count) = first_seen(rows.iter().map(|&i| clusters[i]));
        let model = Model {
            design: design.as_ref(),
            weights: kept_weights.as_deref(),
            residuals: &residuals,
            bread: bread.as_ref(),
            beta: columns
                .iter()
                .map(|&j| self.coefficients[j].unwrap_or(0.0))
                .collect(),
            columns: &columns,
            n_columns: self.coefficients.len(),
        };
        run(&model, &codes, count, None, hypothesis, options)
    }
}

/// The codes numbered `0..count` in order of first appearance.
fn first_seen(codes: impl Iterator<Item = u32>) -> (Vec<u32>, usize) {
    let mut number = std::collections::HashMap::new();
    let of = codes
        .map(|code| {
            let next = u32::try_from(number.len()).unwrap_or(u32::MAX);
            *number.entry(code).or_insert(next)
        })
        .collect();
    (of, number.len())
}

/// $a$ over the kept columns.
fn restriction(model: &Model<'_>, hypothesis: &Hypothesis) -> Result<(Vec<f64>, f64), Error> {
    let p = model.n_columns;
    let (full, value) = match hypothesis {
        Hypothesis::Coefficient { column, value } => {
            if *column >= p {
                return Err(Error::Invalid(
                    "the hypothesis names a column outside the design",
                ));
            }
            let mut a = vec![0.0; p];
            a[*column] = 1.0;
            (a, *value)
        }
        Hypothesis::Combination { weights, value } => {
            length("hypothesis weights", p, weights.len())?;
            crate::error::finite("hypothesis weights", weights)?;
            (weights.clone(), *value)
        }
    };
    crate::error::finite("hypothesis value", &[value])?;
    let mut kept = vec![false; p];
    for &j in model.columns {
        kept[j] = true;
    }
    if (0..p).any(|j| !kept[j] && full[j] != 0.0) {
        return Err(Error::Invalid(
            "the hypothesis puts weight on an aliased column",
        ));
    }
    let a: Vec<f64> = model.columns.iter().map(|&j| full[j]).collect();
    if a.iter().all(|&v| v == 0.0) {
        return Err(Error::Invalid(
            "the hypothesis puts weight on no column that is not aliased",
        ));
    }
    Ok((a, value))
}

/// The product $m v$ for a row-major `m` of `cols` columns.
fn times(m: &[f64], cols: usize, v: &[f64]) -> Vec<f64> {
    m.chunks_exact(cols)
        .map(|row| row.iter().zip(v).map(|(a, b)| a * b).sum())
        .collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The cluster sums of `residual` (one value per row) with $q^\top X_h^\top W_h$
/// against each cluster, through `project` when given.
fn part(
    model: &Model<'_>,
    codes: &[u32],
    count: usize,
    z: &[f64],
    residual: &[f64],
    project: Option<&Project<'_>>,
) -> Result<Part, Error> {
    let k = model.design.ncols();
    let x = model.design;
    let w = |i: usize| model.weights.map_or(1.0, |w| w[i]);
    let mut sums = vec![0.0; count * k];
    let Some(project) = project else {
        let mut cross = vec![0.0; count];
        for (i, &g) in codes.iter().enumerate() {
            let g = g as usize;
            let s = w(i) * residual[i];
            for a in 0..k {
                sums[g * k + a] += s * x[(i, a)];
            }
            cross[g] += z[i] * residual[i];
        }
        return Ok(Part { sums, cross });
    };
    let mut cross = vec![0.0; count * count];
    // Eight clusters' columns at a time bound the memory of the projection.
    for first in (0..count).step_by(8) {
        let last = (first + 8).min(count);
        let columns: Vec<Vec<f64>> = (first..last)
            .map(|g| {
                codes
                    .iter()
                    .zip(residual)
                    .map(|(&h, &r)| if h as usize == g { r } else { 0.0 })
                    .collect()
            })
            .collect();
        let projected = project(&columns)?;
        for (offset, d) in projected.iter().enumerate() {
            let g = first + offset;
            for (i, &h) in codes.iter().enumerate() {
                let s = w(i) * d[i];
                for a in 0..k {
                    sums[g * k + a] += s * x[(i, a)];
                }
                cross[h as usize * count + g] += z[i] * d[i];
            }
        }
    }
    Ok(Part { sums, cross })
}

/// The quantities of one residual part that a replicate multiplies by its
/// weights: $n_g$, $B X^\top W d_g$ as $k \times G$ row-major, and the cross term.
struct Linear {
    n: Vec<f64>,
    q: Vec<f64>,
    cross: Vec<f64>,
    diagonal: bool,
}

impl Linear {
    fn new(part: Part, bread: MatRef<'_, f64>, q: &[f64], count: usize) -> Self {
        let k = q.len();
        let n = part.sums.chunks_exact(k).map(|s| dot(q, s)).collect();
        let mut bq = vec![0.0; k * count];
        for g in 0..count {
            let s = &part.sums[g * k..(g + 1) * k];
            for a in 0..k {
                bq[a * count + g] = (0..k).map(|b| bread[(a, b)] * s[b]).sum();
            }
        }
        let diagonal = part.cross.len() == count;
        Self {
            n,
            q: bq,
            cross: part.cross,
            diagonal,
        }
    }

    /// $n^\top v$ and $A v$ with $A = \text{cross} - P Q$.
    fn apply(&self, p: &[f64], v: &[f64]) -> (f64, Vec<f64>) {
        let count = v.len();
        let k = self.q.len() / count.max(1);
        let u = times(&self.q, count, v);
        let mut av = if self.diagonal {
            self.cross.iter().zip(v).map(|(c, v)| c * v).collect()
        } else {
            times(&self.cross, count, v)
        };
        for (h, out) in av.iter_mut().enumerate() {
            *out -= dot(&p[h * k..(h + 1) * k], &u);
        }
        (dot(&self.n, v), av)
    }
}

/// The weights of replicate `b`.
fn draw(weights: WildWeights, enumerate: bool, seed: epistat_core::Seed, b: usize, v: &mut [f64]) {
    const WEBB: [f64; 6] = [
        -1.224_744_871_391_589,
        -1.0,
        -std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
        1.0,
        1.224_744_871_391_589,
    ];
    if enumerate {
        let mut rest = b;
        for value in v.iter_mut() {
            if weights == WildWeights::Webb {
                *value = WEBB[rest % 6];
                rest /= 6;
            } else {
                *value = if rest & 1 == 1 { 1.0 } else { -1.0 };
                rest >>= 1;
            }
        }
        return;
    }
    let mut stream = Stream::for_replicate(seed, b as u64);
    match weights {
        WildWeights::Rademacher => stream.fill_signs(v),
        WildWeights::Webb => {
            for value in v.iter_mut() {
                *value = WEBB[stream.below(6)];
            }
        }
        WildWeights::Mammen => {
            // With the golden ratio φ: 1 - φ = -1/φ with probability φ/sqrt 5, else φ.
            const PHI: f64 = std::f64::consts::GOLDEN_RATIO;
            const LOW: f64 = 0.723_606_797_749_978_9;
            for value in v.iter_mut() {
                *value = if stream.uniform() < LOW {
                    1.0 - PHI
                } else {
                    PHI
                };
            }
        }
        WildWeights::Normal => stream.fill_normals(v),
    }
}

/// The number of equally likely patterns when it is at most `replicates`.
fn patterns(weights: WildWeights, count: usize, replicates: usize) -> Option<usize> {
    let base: usize = match weights {
        WildWeights::Rademacher => 2,
        WildWeights::Webb => 6,
        WildWeights::Mammen | WildWeights::Normal => return None,
    };
    let mut total: usize = 1;
    for _ in 0..count {
        total = total.checked_mul(base)?;
        if total > replicates {
            return None;
        }
    }
    Some(total)
}

/// The five numbers of each replicate, and how the statistic follows from
/// them.
struct Replicates {
    sums: Vec<[f64; 5]>,
    impose_null: bool,
    c: f64,
}

impl Replicates {
    /// The bootstrap statistic of replicate `b` at the null shift `delta`.
    fn statistic(&self, b: usize, delta: f64) -> f64 {
        let [e0, e1, f0, f1, f2] = self.sums[b];
        let (num, square) = if self.impose_null {
            (e0 + delta * e1, f0 + 2.0 * delta * f1 + delta * delta * f2)
        } else {
            (e0, f0)
        };
        let den = (self.c * square.max(0.0)).sqrt();
        if den > 0.0 {
            num / den
        } else if num == 0.0 {
            0.0
        } else {
            num * f64::INFINITY
        }
    }

    fn p_value(&self, tails: Tails, t: f64, delta: f64) -> f64 {
        let tol = TIE * t.abs();
        let total = self.sums.len();
        let (mut extreme, mut below, mut above) = (0usize, 0usize, 0usize);
        for b in 0..total {
            let s = self.statistic(b, delta);
            extreme += usize::from(s.abs() >= t.abs() - tol);
            below += usize::from(s <= t + tol);
            above += usize::from(s >= t - tol);
        }
        let share = |c: usize| c as f64 / total as f64;
        match tails {
            Tails::Symmetric => share(extreme),
            Tails::Equal => (2.0 * share(below.min(above))).min(1.0),
        }
    }
}

fn run(
    model: &Model<'_>,
    codes: &[u32],
    count: usize,
    project: Option<&Project<'_>>,
    hypothesis: &Hypothesis,
    options: &WildBootstrap,
) -> Result<WildTest, Error> {
    let (a, value) = restriction(model, hypothesis)?;
    if count < 2 {
        return Err(Error::Invalid(
            "the wild cluster bootstrap needs at least two clusters",
        ));
    }
    if options.bootstrap.replicates == 0 {
        return Err(Error::Invalid("the bootstrap needs at least one replicate"));
    }
    let n = codes.len();
    let k = model.design.ncols();
    if n <= k {
        return Err(Error::Undefined(
            "the fit has no residual degrees of freedom",
        ));
    }
    let x = model.design;
    let bread = model.bread;
    let q: Vec<f64> = (0..k)
        .map(|r| (0..k).map(|s| bread[(r, s)] * a[s]).sum())
        .collect();
    let aq = dot(&a, &q);
    let estimate = dot(&a, &model.beta);
    let w = |i: usize| model.weights.map_or(1.0, |w| w[i]);
    // x_i'q, and w_i x_i'q.
    let xq: Vec<f64> = (0..n)
        .map(|i| (0..k).map(|r| x[(i, r)] * q[r]).sum())
        .collect();
    let z: Vec<f64> = (0..n).map(|i| w(i) * xq[i]).collect();
    // P_h = X_h' W_h X_h q.
    let mut p = vec![0.0; count * k];
    for (i, &h) in codes.iter().enumerate() {
        for r in 0..k {
            p[h as usize * k + r] += z[i] * x[(i, r)];
        }
    }
    let residual = part(model, codes, count, &z, model.residuals, project)?;
    let scores_q: Vec<f64> = residual.sums.chunks_exact(k).map(|s| dot(&q, s)).collect();
    let c = count as f64 / (count - 1) as f64 * (n as f64 - 1.0) / (n as f64 - k as f64);
    let std_error = (c * scores_q.iter().map(|s| s * s).sum::<f64>()).sqrt();
    if !(std_error > 0.0 && std_error.is_finite()) {
        return Err(Error::Undefined("the clustered standard error is zero"));
    }
    let zero = Linear::new(residual, bread, &q, count);
    let one = if options.impose_null {
        Some(Linear::new(
            part(model, codes, count, &z, &xq, project)?,
            bread,
            &q,
            count,
        ))
    } else {
        None
    };
    let enumeration = patterns(options.weights, count, options.bootstrap.replicates);
    let total = enumeration.unwrap_or(options.bootstrap.replicates);
    let seed = options.bootstrap.seed;
    let sums: Vec<[f64; 5]> = (0..total)
        .into_par_iter()
        .map_init(
            || vec![0.0; count],
            |v, b| {
                draw(options.weights, enumeration.is_some(), seed, b, v);
                let (e0, a0) = zero.apply(&p, v);
                let f0 = dot(&a0, &a0);
                match &one {
                    Some(one) => {
                        let (e1, a1) = one.apply(&p, v);
                        [e0, e1, f0, dot(&a0, &a1), dot(&a1, &a1)]
                    }
                    None => [e0, 0.0, f0, 0.0, 0.0],
                }
            },
        )
        .collect();
    let replicates = Replicates {
        sums,
        impose_null: options.impose_null,
        c,
    };
    let at = |r: f64| {
        let t = (estimate - r) / std_error;
        let delta = (estimate - r) / aq;
        (t, delta)
    };
    let p_at = |r: f64| {
        let (t, delta) = at(r);
        replicates.p_value(options.tails, t, delta)
    };
    let (statistic, delta) = at(value);
    let p_value = replicates.p_value(options.tails, statistic, delta);
    let statistics = (0..total).map(|b| replicates.statistic(b, delta)).collect();
    let alpha = options.level.alpha_value();
    let inside = |r: f64| p_at(r) > alpha;
    let (lower, upper) = if inside(estimate) {
        (
            limit(estimate, -std_error, &inside),
            limit(estimate, std_error, &inside),
        )
    } else {
        (None, None)
    };
    Ok(WildTest {
        estimate,
        std_error,
        test: Test::exact(Some(statistic), Some(p_value)),
        interval: Interval::new(lower, upper, options.level),
        statistics,
        enumerated: enumeration.is_some(),
        clusters: count,
    })
}

/// The last `r` from `start` in the direction of `step` that `inside`
/// accepts, by doubling and then bisection; `None` when every point within
/// [`REACH`] steps is accepted.
#[expect(
    clippy::float_cmp,
    reason = "the bisection ends on adjacent floating-point numbers"
)]
fn limit(start: f64, step: f64, inside: &dyn Fn(f64) -> bool) -> Option<f64> {
    let mut good = start;
    let mut m = 1.0;
    let bad = loop {
        let r = start + m * step;
        if !inside(r) {
            break r;
        }
        good = r;
        m *= 2.0;
        if m > REACH {
            return None;
        }
    };
    let mut bad = bad;
    loop {
        let mid = good.midpoint(bad);
        if mid == good || mid == bad {
            return Some(good);
        }
        if inside(mid) {
            good = mid;
        } else {
            bad = mid;
        }
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::Seed;

    use super::*;
    use crate::absorb::Singletons;
    use crate::feols::{Feols, FeolsData, FeolsVcov, GDf, KFixef, Ssc};
    use crate::fit::Glm;

    /// Rows in `firms` firms of five, a covariate correlated with the firm,
    /// another one, and clusters that hold whole firms when `nested` and cut
    /// across them otherwise.
    struct Cohort {
        x: Mat<f64>,
        y: Vec<f64>,
        firm: Vec<u32>,
        cluster: Vec<u32>,
        weights: Option<Vec<f64>>,
    }

    fn cohort(firms: usize, clusters: usize, nested: bool, weighted: bool) -> Cohort {
        let n = firms * 5;
        let mut stream = Stream::seeded(Seed(20_261_206));
        let firm: Vec<u32> = (0..n).map(|i| u32::try_from(i / 5).unwrap()).collect();
        let effect: Vec<f64> = (0..firms).map(|_| stream.normal()).collect();
        let cluster: Vec<u32> = (0..n)
            .map(|i| {
                if nested {
                    u32::try_from((i / 5) % clusters).unwrap()
                } else {
                    u32::try_from((i * 3 + i / 5) % clusters).unwrap()
                }
            })
            .collect();
        let shock: Vec<f64> = (0..clusters).map(|_| stream.normal()).collect();
        let x = Mat::from_fn(n, 2, |_, _| 0.0);
        let mut x = x;
        let mut y = vec![0.0; n];
        for i in 0..n {
            let f = effect[i / 5];
            x[(i, 0)] = 0.7 * f + stream.normal();
            x[(i, 1)] = stream.normal();
            y[i] = 0.3 * x[(i, 0)] - 0.2 * x[(i, 1)]
                + f
                + shock[cluster[i] as usize] * (1.0 + x[(i, 0)].abs())
                + stream.normal();
        }
        let weights = weighted.then(|| (0..n).map(|_| 0.5 + stream.uniform()).collect());
        Cohort {
            x,
            y,
            firm,
            cluster,
            weights,
        }
    }

    /// The CRV1 statistic of coefficient 0 of a refit by `Feols`, with the
    /// factor of the module: $k$ is the covariates.
    fn feols_statistic(c: &Cohort, fe: &FixedEffects, y: &[f64], centre: f64) -> (f64, f64) {
        let fit = feols(c.x.as_ref(), y, fe);
        let ssc = Ssc {
            k_fixef: KFixef::None,
            g_df: GDf::Conventional,
            ..Ssc::new()
        };
        let v = fit
            .vcov(fe, FeolsVcov::Cluster(&[&c.cluster]), ssc)
            .unwrap()
            .matrix;
        let b = fit.estimates()[0].unwrap();
        (b, (b - centre) / v.get(0, 0).unwrap().sqrt())
    }

    /// The `Feols` fit of `y` on `x` with the fixed effects `fe`.
    fn feols(x: MatRef<'_, f64>, y: &[f64], fe: &FixedEffects) -> FeolsFit {
        Feols::default()
            .fit_data(&FeolsData::builder(x, y, fe).build().unwrap())
            .unwrap()
    }

    fn close(a: f64, b: f64, tolerance: f64) -> bool {
        (a - b).abs() <= tolerance * a.abs().max(b.abs()).max(1.0)
    }

    /// Each replicate's statistic against the refit of its bootstrap data.
    fn check_feols(nested: bool, weighted: bool, impose_null: bool, weights: WildWeights) {
        let c = cohort(24, 12, nested, weighted);
        let fe = FixedEffects::new(&[&c.firm], c.weights.as_deref(), Singletons::Keep).unwrap();
        let fit = feols(c.x.as_ref(), &c.y, &fe);
        let value = 0.1;
        let options = WildBootstrap {
            weights,
            impose_null,
            ..WildBootstrap::new(Bootstrap::new(25, Seed(5)))
        };
        let null = Hypothesis::Coefficient { column: 0, value };
        let test = fit
            .wild_bootstrap(&fe, &c.cluster, &null, &options)
            .unwrap();
        assert!(!test.is_enumerated());
        let (estimate, statistic) = feols_statistic(&c, &fe, &c.y, value);
        assert!(close(test.estimate(), estimate, 1e-12));
        assert!(
            close(test.test().statistic().unwrap(), statistic, 1e-9),
            "{:?} {statistic}",
            test.test().statistic()
        );
        // The data the replicates start from: the fit under the null, or
        // the unrestricted fit.
        let residuals: Vec<f64> = if impose_null {
            let shifted: Vec<f64> = (0..c.y.len())
                .map(|i| c.y[i] - value * c.x[(i, 0)])
                .collect();
            let rest = Mat::from_fn(c.y.len(), 1, |i, _| c.x[(i, 1)]);
            let restricted = feols(rest.as_ref(), &shifted, &fe);
            restricted
                .residuals_by_row()
                .iter()
                .map(|r| r.unwrap())
                .collect()
        } else {
            fit.residuals_by_row().iter().map(|r| r.unwrap()).collect()
        };
        let centre = if impose_null { value } else { estimate };
        let (codes, count) = FeolsFit::clusters_of(&fe, &c.cluster);
        let mut v = vec![0.0; count];
        for (b, &fast) in test.statistics().iter().enumerate() {
            draw(weights, false, Seed(5), b, &mut v);
            let star: Vec<f64> = (0..c.y.len())
                .map(|i| c.y[i] - residuals[i] + v[codes[i] as usize] * residuals[i])
                .collect();
            let (_, slow) = feols_statistic(&c, &fe, &star, centre);
            // The demeaning stops at a relative 1e-10 of each column.
            assert!(
                close(fast, slow, 1e-7),
                "replicate {b}: {fast} against {slow}"
            );
        }
    }

    #[test]
    fn nested_fixed_effects_match_refits() {
        check_feols(true, false, true, WildWeights::Rademacher);
        check_feols(true, true, true, WildWeights::Webb);
        check_feols(true, false, false, WildWeights::Mammen);
    }

    #[test]
    fn fixed_effects_across_clusters_match_refits() {
        check_feols(false, false, true, WildWeights::Rademacher);
        check_feols(false, true, true, WildWeights::Normal);
        check_feols(false, true, false, WildWeights::Webb);
    }

    /// Least squares by the normal equations and its CRV1 statistic for
    /// $a^\top \beta = r$, written out with no code of the module.
    fn ols_statistic(
        x: MatRef<'_, f64>,
        y: &[f64],
        w: Option<&[f64]>,
        cluster: &[u32],
        a: &[f64],
        r: f64,
    ) -> f64 {
        let (n, k) = (x.nrows(), x.ncols());
        let wt = |i: usize| w.map_or(1.0, |w| w[i]);
        let gram = Mat::from_fn(k, k, |p, q| {
            (0..n).map(|i| wt(i) * x[(i, p)] * x[(i, q)]).sum()
        });
        let bread = Factor::new(gram.as_ref(), &Attempt::SYMMETRIC)
            .unwrap()
            .solve(Mat::<f64>::identity(k, k).as_ref())
            .unwrap();
        let xy: Vec<f64> = (0..k)
            .map(|p| (0..n).map(|i| wt(i) * x[(i, p)] * y[i]).sum())
            .collect();
        let beta: Vec<f64> = (0..k)
            .map(|p| (0..k).map(|q| bread[(p, q)] * xy[q]).sum())
            .collect();
        let g = cluster.iter().map(|&c| c as usize + 1).max().unwrap();
        let mut s = vec![vec![0.0; k]; g];
        for i in 0..n {
            let e = y[i] - (0..k).map(|p| x[(i, p)] * beta[p]).sum::<f64>();
            for p in 0..k {
                s[cluster[i] as usize][p] += wt(i) * x[(i, p)] * e;
            }
        }
        let q: Vec<f64> = (0..k)
            .map(|p| (0..k).map(|j| bread[(p, j)] * a[j]).sum())
            .collect();
        let meat: f64 = s
            .iter()
            .map(|s| {
                let d = dot(&q, s);
                d * d
            })
            .sum();
        let c = g as f64 / (g - 1) as f64 * (n as f64 - 1.0) / (n - k) as f64;
        (dot(a, &beta) - r) / (c * meat).sqrt()
    }

    #[test]
    fn least_squares_matches_refits_and_enumerates() {
        let c = cohort(16, 6, false, true);
        let n = c.y.len();
        let x = Mat::from_fn(n, 3, |i, j| if j == 0 { 1.0 } else { c.x[(i, j - 1)] });
        let w = c.weights.as_deref().unwrap();
        let weights = epistat_core::CaseWeights::new(w).unwrap();
        let data = GlmData::builder(x.as_ref(), &c.y)
            .weights(weights)
            .build()
            .unwrap();
        let fit = Glm::new(Family::Gaussian, Link::Identity)
            .fit_data(&data)
            .unwrap();
        let a = [0.0, 1.0, 1.0];
        let null = Hypothesis::Combination {
            weights: a.to_vec(),
            value: 0.05,
        };
        let options = WildBootstrap::new(Bootstrap::new(64, Seed(3)));
        let test = fit
            .wild_bootstrap_data(&data, &c.cluster, &null, &options)
            .unwrap();
        assert!(test.is_enumerated() && test.statistics().len() == 64);
        let observed = ols_statistic(x.as_ref(), &c.y, Some(w), &c.cluster, &a, 0.05);
        assert!(close(test.test().statistic().unwrap(), observed, 1e-10));
        // The fit under the null: β~ = β^ - q (a'β^ - r)/(a'q).
        let beta: Vec<f64> = fit.coefficients.iter().map(|b| b.unwrap()).collect();
        let k = 3;
        let gram = Mat::from_fn(k, k, |p, q| {
            (0..n).map(|i| w[i] * x[(i, p)] * x[(i, q)]).sum()
        });
        let bread = Factor::new(gram.as_ref(), &Attempt::SYMMETRIC)
            .unwrap()
            .solve(Mat::<f64>::identity(k, k).as_ref())
            .unwrap();
        let q: Vec<f64> = (0..k)
            .map(|p| (0..k).map(|j| bread[(p, j)] * a[j]).sum())
            .collect();
        let shift = (dot(&a, &beta) - 0.05) / dot(&a, &q);
        let tilde: Vec<f64> = (0..k).map(|p| beta[p] - q[p] * shift).collect();
        let (codes, _) = first_seen(c.cluster.iter().copied());
        let mut v = vec![0.0; 6];
        let mut extreme = 0;
        for (b, &fast) in test.statistics().iter().enumerate() {
            draw(WildWeights::Rademacher, true, Seed(3), b, &mut v);
            let star: Vec<f64> = (0..n)
                .map(|i| {
                    let fitted: f64 = (0..k).map(|p| x[(i, p)] * tilde[p]).sum();
                    fitted + v[codes[i] as usize] * (c.y[i] - fitted)
                })
                .collect();
            let slow = ols_statistic(x.as_ref(), &star, Some(w), &c.cluster, &a, 0.05);
            assert!(
                close(fast, slow, 1e-9),
                "pattern {b}: {fast} against {slow}"
            );
            extreme += usize::from(slow.abs() >= observed.abs() * (1.0 - 1e-9));
        }
        assert_eq!(test.test().p_value(), Some(extreme as f64 / 64.0));
        // The pattern of ones gives the data back.
        assert!(close(test.statistics()[63], observed, 1e-9));
    }

    #[test]
    fn interval_limits_are_where_the_test_turns() {
        let c = cohort(20, 10, true, false);
        let fe = FixedEffects::new(&[&c.firm], None, Singletons::Keep).unwrap();
        let fit = feols(c.x.as_ref(), &c.y, &fe);
        for tails in [Tails::Symmetric, Tails::Equal] {
            for impose_null in [true, false] {
                let options = WildBootstrap {
                    impose_null,
                    tails,
                    ..WildBootstrap::new(Bootstrap::new(999, Seed(9)))
                };
                let at = |value: f64| {
                    let null = Hypothesis::Coefficient { column: 0, value };
                    fit.wild_bootstrap(&fe, &c.cluster, &null, &options)
                        .unwrap()
                };
                let test = at(0.0);
                let (lower, upper) = (
                    test.interval().lower.unwrap(),
                    test.interval().upper.unwrap(),
                );
                assert!(lower < test.estimate() && test.estimate() < upper);
                let gap = 1e-9 * test.std_error();
                let p = |value: f64| at(value).test().p_value().unwrap();
                assert!(p(lower) > 0.05 && p(lower - gap) <= 0.05);
                assert!(p(upper) > 0.05 && p(upper + gap) <= 0.05);
            }
        }
    }

    #[test]
    fn refuses_what_it_cannot_test() {
        let c = cohort(6, 3, true, false);
        let fe = FixedEffects::new(&[&c.firm], None, Singletons::Keep).unwrap();
        let fit = feols(c.x.as_ref(), &c.y, &fe);
        let options = WildBootstrap::new(Bootstrap::new(99, Seed(1)));
        let one = vec![0; c.y.len()];
        let null = Hypothesis::Coefficient {
            column: 0,
            value: 0.0,
        };
        assert!(matches!(
            fit.wild_bootstrap(&fe, &one, &null, &options),
            Err(Error::Invalid(_))
        ));
        let outside = Hypothesis::Coefficient {
            column: 2,
            value: 0.0,
        };
        assert!(matches!(
            fit.wild_bootstrap(&fe, &c.cluster, &outside, &options),
            Err(Error::Invalid(_))
        ));
        let none = Hypothesis::Combination {
            weights: vec![0.0, 0.0],
            value: 0.0,
        };
        assert!(matches!(
            fit.wild_bootstrap(&fe, &c.cluster, &none, &options),
            Err(Error::Invalid(_))
        ));
        let data = GlmData::builder(c.x.as_ref(), &c.y).build().unwrap();
        let poisson_y: Vec<f64> = c.y.iter().map(|v| v.abs().round()).collect();
        let counts = GlmData::builder(c.x.as_ref(), &poisson_y).build().unwrap();
        let poisson = Glm::new(Family::Poisson, Link::Log)
            .fit_data(&counts)
            .unwrap();
        assert!(matches!(
            poisson.wild_bootstrap_data(&counts, &c.cluster, &null, &options),
            Err(Error::Unsupported { .. })
        ));
        let gaussian = Glm::new(Family::Gaussian, Link::Identity)
            .fit_data(&data)
            .unwrap();
        assert!(
            gaussian
                .wild_bootstrap_data(&data, &c.cluster, &null, &options)
                .is_ok()
        );
    }
}
