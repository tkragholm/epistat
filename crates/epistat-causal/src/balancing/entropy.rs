//! Entropy balancing.
//!
//! # Algorithm
//!
//! Take the groups to weight: the controls for the effect on the treated (ATT),
//! the treated for the effect on the controls (ATC), both for the effect in the
//! population (ATE). The target is the treated, the controls or everyone. With
//! sample weights $s_i$, base weights $q_i$ and balance columns $c_i$
//! (the covariates, and their higher moments and products if asked for), the
//! weights of a group $g$ solve
//!
//! $$
//! \min \sum_{i \in g} s_i w_i \log(w_i / q_i) \quad \text{subject to} \quad
//! \sum_{i \in g} s_i w_i = \sum_{i \in T} s_i, \quad
//! \sum_{i \in g} s_i w_i c_i = \sum_{i \in T} s_i c_i
//! $$
//!
//! (Hainmueller 2012), where $T$ is the target. With
//! $u_i = (c_i - m) / \mathrm{sd}$ for the mean $m$ and standard deviation
//! $\mathrm{sd}$ of each column in the target, the solution is
//! $w_i = \kappa q_i \exp(\lambda^\top u_i)$, where $\lambda$ minimises the
//! convex function
//!
//! $$
//! F(\lambda) = \log \sum_{i \in g} s_i q_i \exp(\lambda^\top u_i)
//! $$
//!
//! and $\kappa$ makes the weights sum to the size of the target. The gradient
//! of $F$ is the weighted mean of $u$ in $g$, which is the standardised
//! difference from the target, and the Hessian is its weighted covariance.
//! They are computed in blocks of rows that do not depend on the number of
//! threads.
//!
//! Damped Newton steps $-H^{-1} \nabla F$ are taken from $\lambda = 0$, with the step
//! halved until $F$ falls by the Armijo amount ($c = 10^{-4}$) plus eight units of
//! rounding. Newton's method is invariant to the scaling of the columns, so the
//! standardisation serves the stopping rule: the iteration stops when the
//! largest standardised difference of the weighted means from the target is at
//! most [`EntropyBalance::tolerance`]. The balance is therefore exact to that
//! tolerance by construction, and it is recomputed from the returned weights and
//! reported as [`EntropyBalanceFit::max_imbalance`].
//!
//! # When balance is not possible
//!
//! The weights can match the target only if it lies in the interior of the convex
//! hull of the group's columns. A column whose target mean is outside the range
//! of the group, or on its edge, is reported before the iteration with its
//! index. Otherwise the multipliers diverge: `F` has no minimum. The iteration
//! returns [`Error::Infeasible`] when a multiplier exceeds 200 standardised
//! units, where the weights are in effect on one person. That bound also catches
//! a target so close to the boundary that no weight vector with reasonable
//! effective sample size balances it. A column that does not vary in the target,
//! or that is a linear combination of the others in the group, is an
//! error ([`Error::Invalid`] or [`Error::Aliased`]), not dropped. No weights are returned from a problem that
//! was not solved.
//!
//! # Variance
//!
//! The multipliers solve $\sum_i \psi_i = 0$ with
//! $\psi_i = s_i b_i (\mathbf{1}(i \in T) - \mathbf{1}(i \in g) w_i)$,
//! $b_i = (1, u_i)$, where the constant in $b_i$ is the normalisation. With
//! $G_g = \sum_{i \in g} s_i w_i b_i b_i^\top$ the influence of the
//! multipliers is $G_g^{-1} \psi_i$, and
//! $\partial \log w_i / \partial \lambda_g = b_i$ for $i \in g$. The target
//! mean and standard deviation enter as constants of the parametrisation, and the
//! mean of the target is estimated through $\psi_i$. These feed
//! [`BalanceWeights::weighted_regression`](super::BalanceWeights::weighted_regression)
//! and [`BalanceWeights::mean_difference`](super::BalanceWeights::mean_difference).
//! Zhao and Percival (2017) show that an estimate with these weights is
//! consistent if the outcome is linear in the balanced columns or the weights are
//! log-linear in them, so the stacked variance is the one to use.
//!
//! # References
//!
//! 1. Hainmueller J. Entropy balancing for causal effects: a multivariate
//!    reweighting method to produce balanced samples in observational studies.
//!    Polit Anal. 2012;20(1):25-46.
//! 2. Zhao Q, Percival D. Entropy balancing is doubly robust. J Causal Inference.
//!    2017;5(1).
//! 3. Boyd S, Vandenberghe L. Convex Optimization. Cambridge University Press;
//!    2004. Section 9.5.

#![expect(
    clippy::float_cmp,
    reason = "a column of exactly 0 and 1 is binary, and equal bounds mean a constant column"
)]

use epistat_linalg::{
    Attempt, Mat, MatRef, Method,
    design::{independent_columns, select_rows},
    inverse, matvec_into, weighted_gram, xtv,
};

use super::{BalanceWeights, Nuisance, compensated, resolve_weights, summarise};
use epistat_core::{
    Acceptances, CaseWeights, Diagnostics, Estimand, Estimator, FitError, FitPolicy, Fitted,
    Glance, Level, Missing, Table, Weights,
};
use epistat_kernels::math;
use epistat_linalg::design::{Intercept, Terms};

use epistat_core::check;

use crate::bind::{Kept, WeightRole, binary, columns, design, required};
use crate::error::{Error, Model, ORIGIN, Result, domain, empty};
use crate::shared::{check_design, check_estimand, finite_design};

/// The data of [`EntropyBalance::fit_data`].
#[derive(Debug, Clone, Copy)]
pub struct EntropyInput<'a> {
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The columns to balance, one row per person, without an intercept. Build
    /// higher moments and products with [`balance_columns`].
    pub covariates: MatRef<'a, f64>,
    /// Sample weights, 1 for each person when `None`.
    pub sample_weight: Option<CaseWeights<'a>>,
    /// The base weights `q` the weights stay close to, 1 for each person when
    /// `None`. A person with base weight 0 gets weight 0.
    pub base_weight: Option<&'a [f64]>,
}

/// What the estimator does besides the data, as the specification gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EntropyOptions {
    /// The population to balance to: the ATE, ATT or ATC. Another
    /// estimand is refused at the fit.
    pub estimand: Estimand,
    /// The largest standardised difference between the weighted means and the
    /// target that is accepted. The default is `1e-10`.
    pub tolerance: f64,
    /// The most Newton iterations in one group. The default is 100.
    pub max_iterations: usize,
    /// What a fit whose iterations stopped before the tolerance does:
    /// refused unless accepted.
    pub policy: FitPolicy,
}

epistat_core::spec! {
    /// Entropy balancing of a binary treatment, as `ebal::ebalance` and
    /// `WeightIt::weightit(method = "ebal")`: the treatment, sample weights
    /// and base weights by name, the terms whose means are balanced, and the
    /// population to balance to.
    ///
    /// [`fit`](Self::fit) builds the columns to balance from the terms
    /// without an intercept, adds the higher moments and products that
    /// [`moments`](Self::moments) and [`interactions`](Self::interactions)
    /// ask for with [`balance_columns`], and finds the weights closest to
    /// the base weights whose means match the target's.
    ///
    /// ```
    /// use epistat_causal::balancing::EntropyBalance;
    /// use epistat_causal::Estimand;
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 200;
    /// let age: Vec<f64> = (0..n).map(|i| (i % 10) as f64 / 10.0).collect();
    /// let statin: Vec<bool> = (0..n).map(|i| (i * 7) % 10 < 3 + i % 4).collect();
    /// let cohort = Table::builder().col("age", &age).col("statin", &statin).build()?;
    /// let fit = EntropyBalance::new(Estimand::Att)
    ///     .treatment("statin")
    ///     .terms(Terms::new().numeric("age"))
    ///     .fit(&cohort)?;
    /// assert!(fit.max_imbalance() < 1e-8);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct EntropyBalance {
        required {
            /// The population to balance to: the ATE, ATT or ATC. Another
            /// estimand is refused at the fit.
            estimand / get_estimand: Estimand, r "estimand";
        }
        optional {
            /// The covariates whose means are balanced.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The highest power of each column that is not binary to
            /// balance as well, centred at its mean; 1 balances the means
            /// only.
            moments / get_moments: usize = 1, r "moments";
            /// Whether the products of each pair of columns are balanced as
            /// well.
            interactions / get_interactions: bool = false, r "int";
            /// The largest standardised difference between the weighted
            /// means and the target that is accepted.
            tolerance / get_tolerance: f64 = 1e-10, r "tol";
            /// The most Newton iterations in one group.
            max_iterations / get_max_iterations: usize = 100, r "maxit";
            /// What a fit whose iterations stopped before the tolerance
            /// does: refused by default, the fit inside the error.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the intervals of the outcome estimates that use
            /// the weights.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the treatment: a bool, or 0 and 1.
            treatment / get_treatment: String as into, r "formula";
            /// The column of the sample weights and what they mean;
            /// frequency weights are refused.
            weights / get_weights: Weights as into, r "s.weights";
            /// The column of the base weights the weights stay close to; a
            /// person with base weight 0 gets weight 0.
            base_weights / get_base_weights: String as into, r "base.weight";
        }
    }
}

impl EntropyBalance {
    const fn options(&self) -> EntropyOptions {
        EntropyOptions {
            estimand: self.estimand,
            tolerance: self.tolerance,
            max_iterations: self.max_iterations,
            policy: self.policy,
        }
    }

    /// The weights before the policy is applied.
    fn compute(&self, input: &EntropyInput<'_>) -> Result<EntropyBalanceFit> {
        let mut fit = entropy_balance(input, &self.options())?;
        fit.balance = fit.balance.with_level(self.level);
        fit.spec = Some(self.clone());
        Ok(fit)
    }

    /// Fits the weights to `data`, the treatment, sample weights and base
    /// weights read from the columns the specification names and the
    /// columns to balance built from its terms without an intercept.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read, a null unless
    /// [`Missing::DropRows`] is set and `moments` of 0; [`Error::Linalg`]
    /// for a design that cannot be built; [`Error::Unsupported`] for
    /// frequency weights; and the errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<EntropyBalanceFit, FitError<EntropyBalanceFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<EntropyBalanceFit, FitError<EntropyBalanceFit, Error>> {
        let treatment = required("treatment", self.treatment.as_deref())?;
        let read = columns(
            &[Some(treatment), self.base_weights.as_deref()],
            self.weights.as_ref(),
            &[&self.terms],
        );
        let kept = Kept::of(data, &read, self.missing, counts)?;
        let table = kept.table(data);
        let treated = binary(table, "treatment", treatment)?;
        let x = design(table, &self.terms, Intercept::Excluded, Model::Balance)?;
        let expanded = if self.moments != 1 || self.interactions {
            Some(balance_columns(x.x(), self.moments, self.interactions)?)
        } else {
            None
        };
        let base = self
            .base_weights
            .as_deref()
            .map(|name| crate::bind::numeric(table, "base weights", name))
            .transpose()?;
        let weights = WeightRole::read(table, self.weights.as_ref(), kept.counts(counts))?;
        let input = EntropyInput {
            treatment: treated.values(),
            covariates: expanded.as_ref().map_or_else(|| x.x(), Mat::as_ref),
            sample_weight: weights.case_weights()?,
            base_weight: base.as_ref().map(epistat_core::Col::values),
        };
        let mut fit = self.compute(&input)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        FitError::check(fit, ORIGIN)
    }

    /// The weights for the treatment and columns of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles, terms, moments and
    /// interactions are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for values of different
    /// lengths, a value that is not finite, a negative sample or base
    /// weight and a tolerance that is not positive; [`Error::Invalid`] for a
    /// group or target without persons of positive weight and a column that
    /// does not vary in the target; [`Error::Aliased`] for a column collinear
    /// among the persons to weight; [`Error::Infeasible`] when the target
    /// moments cannot be matched, as when a target mean is outside the range
    /// of the group. [`FitError::Refused`] with the fit at the multipliers
    /// the iterations reached when they stop at the iteration limit or when
    /// the line search fails, unless the policy accepts it.
    pub fn fit_data(
        &self,
        input: &EntropyInput<'_>,
    ) -> core::result::Result<EntropyBalanceFit, FitError<EntropyBalanceFit, Error>> {
        FitError::check(self.compute(input)?, ORIGIN)
    }
}

impl Estimator for EntropyBalance {
    type Fit = EntropyBalanceFit;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<EntropyBalanceFit, FitError<EntropyBalanceFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the sample weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<EntropyBalanceFit, FitError<EntropyBalanceFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl EntropyBalanceFit {
    /// The weight of each person, to be multiplied with the sample weight.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        self.balance.weights()
    }

    /// The weights with the sample weights, the groups' summaries and the
    /// outcome estimates that use them.
    #[must_use]
    pub const fn balance(&self) -> &BalanceWeights {
        &self.balance
    }

    /// The iterations the solver ran.
    #[must_use]
    pub fn iterations(&self) -> usize {
        self.balance.iterations()
    }

    /// The specification the weights were fitted under, `None` for weights
    /// fitted through the engine alone.
    #[must_use]
    pub fn spec(&self) -> Option<&EntropyBalance> {
        self.spec.as_ref()
    }

    /// The rows of the table the fit used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

impl Fitted for EntropyBalanceFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let s = self.balance.sample_weight();
        let mut glance = Glance::new(s.len(), s.iter().filter(|&&w| w > 0.0).count());
        glance.iterations = Some(self.balance.iterations());
        glance
    }

    /// One row per person: `weight` and `sample_weight`.
    fn to_table(&self) -> Table<'static> {
        crate::fitted::weights_table(self.balance.weights(), self.balance.sample_weight(), None)
    }
}

impl core::fmt::Display for EntropyBalanceFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display_weights(
            f,
            "Entropy balancing weights",
            &self.balance.estimand(),
            &[
                ("treated", self.balance.treated()),
                ("controls", self.balance.controls()),
            ],
            &self.diagnostics,
        )
    }
}

/// The result of [`EntropyBalance`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct EntropyBalanceFit {
    balance: BalanceWeights,
    max_imbalance: f64,
    multipliers: Vec<Vec<f64>>,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<EntropyBalance>,
}

impl EntropyBalanceFit {
    /// The largest absolute difference, in standard deviations of the target,
    /// between a weighted mean of a column and its target, found from the
    /// returned weights.
    #[must_use]
    pub const fn max_imbalance(&self) -> f64 {
        self.max_imbalance
    }

    /// The multipliers `lambda` of each weighted group, on the standardised
    /// columns: the controls first, then the treated.
    #[must_use]
    pub fn multipliers(&self) -> &[Vec<f64>] {
        &self.multipliers
    }
}

const MULTIPLIER_LIMIT: f64 = 200.0;

/// The raw columns, then the powers `2..=moments` of each column that is not
/// binary, then, if `interactions`, the products of each pair of columns. Powers
/// and products use columns centred at their means, which spans the same space
/// as the raw ones. A product that is constant is not generated.
///
/// This is the choice `WeightIt` makes with `moments` and `int = TRUE`.
///
/// # Errors
///
/// [`Error::Input`] for `moments` of 0 and a value that is not finite.
pub fn balance_columns(
    covariates: MatRef<'_, f64>,
    moments: usize,
    interactions: bool,
) -> Result<Mat<f64>> {
    if moments == 0 {
        return Err(domain("moments", 0.0, "at least 1"));
    }
    finite_design("covariates", covariates)?;
    let (n, p) = (covariates.nrows(), covariates.ncols());
    let nf = n as f64;
    let mean: Vec<f64> = (0..p)
        .map(|j| compensated((0..n).map(|i| covariates[(i, j)])) / nf)
        .collect();
    let binary: Vec<bool> = (0..p)
        .map(|j| (0..n).all(|i| covariates[(i, j)] == 0.0 || covariates[(i, j)] == 1.0))
        .collect();
    let mut cols: Vec<Vec<f64>> = (0..p)
        .map(|j| (0..n).map(|i| covariates[(i, j)]).collect())
        .collect();
    for k in 2..=moments {
        for j in 0..p {
            if !binary[j] {
                cols.push(
                    (0..n)
                        .map(|i| {
                            math::powi(
                                covariates[(i, j)] - mean[j],
                                i32::try_from(k).unwrap_or(i32::MAX),
                            )
                        })
                        .collect(),
                );
            }
        }
    }
    if interactions {
        for a in 0..p {
            for b in (a + 1)..p {
                let col: Vec<f64> = (0..n)
                    .map(|i| {
                        let (x, y) = (covariates[(i, a)], covariates[(i, b)]);
                        let cx = if binary[a] { x } else { x - mean[a] };
                        let cy = if binary[b] { y } else { y - mean[b] };
                        cx * cy
                    })
                    .collect();
                if col.iter().any(|&v| v != col[0]) {
                    cols.push(col);
                }
            }
        }
    }
    Ok(Mat::from_fn(n, cols.len(), |i, j| cols[j][i]))
}

struct Armsolve {
    lambda: Vec<f64>,
    iterations: usize,
    /// Whether the moments met the tolerance; the multipliers are where the
    /// iterations stopped otherwise.
    converged: bool,
}

/// $F$ and the weights $a_i \exp(\eta_i - \max_j \eta_j)$ at $\lambda$.
fn evaluate(u: MatRef<'_, f64>, a: &[f64], lambda: &[f64]) -> (f64, Vec<f64>, f64) {
    let m = u.nrows();
    let p = u.ncols();
    let mut eta = vec![0.0; m];
    matvec_into(&mut eta, u, MatRef::from_column_major_slice(lambda, p, 1));
    let mx = eta
        .iter()
        .zip(a)
        .filter(|(_, ai)| **ai > 0.0)
        .map(|(e, _)| *e)
        .fold(f64::NEG_INFINITY, f64::max);
    for et in &mut eta {
        *et -= mx;
    }
    math::exp_in_place(&mut eta);
    let e: Vec<f64> = eta
        .iter()
        .zip(a)
        .map(|(&ex, &ai)| if ai > 0.0 { ai * ex } else { 0.0 })
        .collect();
    let z = compensated(e.iter().copied());
    (mx + math::ln(z), e, z)
}

fn solve_arm(u: MatRef<'_, f64>, a: &[f64], opts: &EntropyOptions) -> Result<Armsolve> {
    let model = Model::Balance;
    let p = u.ncols();
    let mut lambda = vec![0.0; p];
    let (mut f, mut e, mut z) = evaluate(u, a, &lambda);
    for iteration in 0..=opts.max_iterations {
        let sum = xtv(u, &e);
        let g: Vec<f64> = (0..p).map(|j| sum[(j, 0)] / z).collect();
        let gmax = g.iter().fold(0.0_f64, |acc, x| acc.max(x.abs()));
        if gmax <= opts.tolerance {
            return Ok(Armsolve {
                lambda,
                iterations: iteration,
                converged: true,
            });
        }
        if iteration == opts.max_iterations {
            break;
        }
        let mut h = weighted_gram(u, &e).map_err(|err| Error::linalg(model, err))?;
        for r in 0..p {
            for c in 0..p {
                h[(r, c)] = h[(r, c)] / z - g[r] * g[c];
            }
        }
        let rhs = Mat::from_fn(p, 1, |r, _| -g[r]);
        let step = match epistat_linalg::solve(
            h.as_ref(),
            rhs.as_ref(),
            &[Attempt::plain(Method::Cholesky)],
        ) {
            Ok(s) => s.x,
            Err(_) if iteration == 0 => {
                return Err(Error::invalid(
                    "covariates",
                    "the columns are collinear among the persons to weight",
                ));
            }
            Err(_) => {
                return Err(Error::Infeasible {
                    model,
                    why: "the weights have collapsed onto a few persons, so the target is on the boundary of the group",
                });
            }
        };
        let slope: f64 = (0..p).map(|j| g[j] * step[(j, 0)]).sum();
        let mut t = 1.0;
        let mut accepted = false;
        for _ in 0..60 {
            let trial: Vec<f64> = (0..p).map(|j| lambda[j] + t * step[(j, 0)]).collect();
            let (f2, e2, z2) = evaluate(u, a, &trial);
            if f2.is_finite() && f2 <= f + 1e-4 * t * slope + 8.0 * f64::EPSILON * (f.abs() + 1.0) {
                lambda = trial;
                (f, e, z) = (f2, e2, z2);
                accepted = true;
                break;
            }
            t *= 0.5;
        }
        if !accepted {
            return Ok(Armsolve {
                lambda,
                iterations: iteration,
                converged: false,
            });
        }
        if lambda.iter().any(|x| x.abs() > MULTIPLIER_LIMIT) {
            return Err(Error::Infeasible {
                model,
                why: "the multipliers grow without bound, so the target cannot be reached with weights on the group",
            });
        }
    }
    Ok(Armsolve {
        lambda,
        iterations: opts.max_iterations,
        converged: false,
    })
}

/// Entropy balancing of a binary treatment.
///
/// # Errors
///
/// [`Error::Input`] for values of different lengths, a value that is not
/// finite, a negative sample or base weight and a tolerance that is not
/// positive; [`Error::Invalid`] for a group or target without persons of
/// positive weight and a column that does not vary in the target;
/// [`Error::Aliased`] for a column collinear among the persons to weight.
/// [`Error::Infeasible`] when the target moments cannot be matched, as when
/// a target mean is outside the range of the group. A group whose iterations
/// stop at the limit or where the line search fails gives the weights at the
/// multipliers reached, marked as not converged in the diagnostics.
pub(crate) fn entropy_balance(
    input: &EntropyInput<'_>,
    opts: &EntropyOptions,
) -> Result<EntropyBalanceFit> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_design("covariates", input.covariates, n)?;
    let p = input.covariates.ncols();
    check::positive("tolerance", opts.tolerance)?;
    check_estimand(opts.estimand)?;
    let s = resolve_weights("sample_weight", input.sample_weight, n)?;
    let q = crate::shared::weight_column("base_weight", input.base_weight, n)?;
    let t = input.treatment;
    let in_target = |i: usize| {
        s[i] > 0.0
            && match opts.estimand {
                Estimand::Att => t[i],
                Estimand::Atc => !t[i],
                _ => true,
            }
    };
    let target_rows: Vec<usize> = (0..n).filter(|&i| in_target(i)).collect();
    if target_rows.is_empty() {
        return Err(Error::invalid(
            "sample_weight",
            "the target population has weight 0",
        ));
    }
    let size = compensated(target_rows.iter().map(|&i| s[i]));
    let c = input.covariates;
    let mean: Vec<f64> = (0..p)
        .map(|j| compensated(target_rows.iter().map(|&i| s[i] * c[(i, j)])) / size)
        .collect();
    let sd: Vec<f64> = (0..p)
        .map(|j| {
            (compensated(
                target_rows
                    .iter()
                    .map(|&i| s[i] * math::powi(c[(i, j)] - mean[j], 2)),
            ) / size)
                .sqrt()
        })
        .collect();
    if let Some(j) = sd.iter().position(|&x| x == 0.0) {
        return Err(Error::invalid_at(
            "covariate column",
            j,
            "does not vary in the target",
        ));
    }
    let u = Mat::from_fn(n, p, |i, j| (c[(i, j)] - mean[j]) / sd[j]);

    // Groups to weight: false = controls, true = treated.
    let groups: Vec<bool> = match opts.estimand {
        Estimand::Att => vec![false],
        Estimand::Atc => vec![true],
        _ => vec![false, true],
    };
    let mut weights = vec![1.0; n];
    let mut iterations = 0;
    let mut converged = true;
    let mut multipliers = Vec::new();
    let width = p + 1;
    let mut influence = Mat::<f64>::zeros(n, width * groups.len());
    let mut dlog = Mat::<f64>::zeros(n, width * groups.len());
    let mut max_imbalance = 0.0_f64;
    let b_of = |i: usize, j: usize| if j == 0 { 1.0 } else { u[(i, j - 1)] };
    for (slot, &arm) in groups.iter().enumerate() {
        let name = if arm { "treated" } else { "controls" };
        let rows: Vec<usize> = (0..n)
            .filter(|&i| t[i] == arm && s[i] * q[i] > 0.0)
            .collect();
        if rows.is_empty() {
            return Err(Error::invalid(name, "has no persons with positive weight"));
        }
        let ug = select_rows(u.as_ref(), &rows);
        for j in 0..p {
            let lo = (0..rows.len())
                .map(|r| ug[(r, j)])
                .fold(f64::INFINITY, f64::min);
            let hi = (0..rows.len())
                .map(|r| ug[(r, j)])
                .fold(f64::NEG_INFINITY, f64::max);
            if lo == hi {
                return Err(if lo == 0.0 {
                    Error::invalid_at(
                        "covariate column",
                        j,
                        "does not vary in the group and equals the target",
                    )
                } else {
                    Error::Infeasible {
                        model: Model::Balance,
                        why: "a column is constant in the group and the target mean differs",
                    }
                });
            }
            if !(lo < 0.0 && hi > 0.0) {
                return Err(Error::Infeasible {
                    model: Model::Balance,
                    why: "the target mean of a column is not inside the range of the group",
                });
            }
        }
        let a: Vec<f64> = rows.iter().map(|&i| s[i] * q[i]).collect();
        let keep = independent_columns(ug.as_ref(), &a, None, 1e-8)
            .map_err(|e| Error::linalg(Model::Balance, e))?;
        if let Some(column) = keep.iter().position(|&x| !x) {
            return Err(Error::Aliased {
                model: Model::Balance,
                column,
            });
        }
        let sol = solve_arm(ug.as_ref(), &a, opts)?;
        iterations += sol.iterations;
        converged &= sol.converged;
        // The weights of everyone in the group, from the multipliers.
        let eta: Vec<f64> = (0..n)
            .map(|i| (0..p).map(|j| sol.lambda[j] * u[(i, j)]).sum())
            .collect();
        let mx = rows
            .iter()
            .map(|&i| eta[i])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut ex: Vec<f64> = eta.iter().map(|e| e - mx).collect();
        math::exp_in_place(&mut ex);
        let denom = compensated(rows.iter().map(|&i| s[i] * q[i] * ex[i]));
        for i in (0..n).filter(|&i| t[i] == arm) {
            weights[i] = size / denom * q[i] * ex[i];
        }
        // Imbalance from the returned weights.
        for j in 0..p {
            let diff = compensated(rows.iter().map(|&i| s[i] * weights[i] * u[(i, j)])) / size;
            max_imbalance = max_imbalance.max(diff.abs());
        }
        // The influence of the multipliers and the derivative of the log weights.
        let off = slot * width;
        let total: Vec<f64> = (0..n)
            .map(|i| if t[i] == arm { s[i] * weights[i] } else { 0.0 })
            .collect();
        let b = Mat::from_fn(n, width, &b_of);
        let gram =
            weighted_gram(b.as_ref(), &total).map_err(|e| Error::linalg(Model::Balance, e))?;
        let ginv = inverse(gram.as_ref(), &Attempt::SYMMETRIC)
            .map_err(|_| Error::Singular {
                model: Model::Balance,
            })?
            .x;
        for i in 0..n {
            let member = t[i] == arm;
            let target_part = f64::from(u8::from(match opts.estimand {
                Estimand::Att => t[i] && s[i] > 0.0,
                Estimand::Atc => !t[i] && s[i] > 0.0,
                _ => s[i] > 0.0,
            }));
            let factor = s[i] * (target_part - if member { weights[i] } else { 0.0 });
            if factor != 0.0 {
                for r in 0..width {
                    let mut x = 0.0;
                    for cc in 0..width {
                        x += ginv[(r, cc)] * b[(i, cc)];
                    }
                    influence[(i, off + r)] = x * factor;
                }
            }
            if member {
                for r in 0..width {
                    dlog[(i, off + r)] = b[(i, r)];
                }
            }
        }
        multipliers.push(sol.lambda);
    }
    let weighted = |arm: bool| groups.contains(&arm);
    let controls = summarise(weighted(false), false, t, &s, &weights);
    let treated = summarise(weighted(true), true, t, &s, &weights);
    Ok(EntropyBalanceFit {
        balance: BalanceWeights::new(
            opts.estimand,
            weights,
            s,
            t.to_vec(),
            controls,
            treated,
            iterations,
            Nuisance { influence, dlog },
        ),
        max_imbalance,
        multipliers,
        diagnostics: Diagnostics::new(Acceptances::from(opts.policy))
            .with_convergence(converged, iterations),
        rows: None,
        spec: None,
    })
}
