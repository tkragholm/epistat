//! Firth's penalised logistic regression, as the R package `logistf`.
//!
//! # Method
//!
//! Firth's estimate maximises the log-likelihood of a logistic model with
//! the penalty of Jeffreys's prior \[1\] \[2\],
//!
//! $$
//! \begin{aligned}
//! \ell^\ast(\beta) &= \sum_i w_i \big(y_i \log \pi_i + (1 - y_i) \log(1 - \pi_i)\big) + \tfrac{1}{2} \log \det I(\beta), \cr
//! I(\beta) &= X^\top W X, \quad W = \operatorname{diag}\big(w_i \pi_i (1 - \pi_i)\big), \quad \pi_i = \operatorname{expit}(x_i^\top \beta + o_i),
//! \end{aligned}
//! $$
//!
//! with prior weights $w_i$ and offset $o_i$. The penalty removes the
//! first-order bias of the maximum likelihood estimate and keeps the estimate
//! finite under separation. Its score is the modified score
//!
//! $$
//! U^\ast(\beta) = \sum_i \big(w_i (y_i - \pi_i) + h_i (\tfrac{1}{2} - \pi_i)\big) x_i,
//! $$
//!
//! with $h_i$ the diagonal of the hat matrix $W^{1/2} X I^{-1} X^\top W^{1/2}$.
//! Firth's estimate is the maximum likelihood estimate on data augmented by
//! two copies of each row, one with $y = 1$ and one with $y = 0$, each of
//! weight $h_i / 2$ \[2\], whose information is
//!
//! $$
//! A(\beta) = X^\top \operatorname{diag}\big((w_i + h_i) \pi_i (1 - \pi_i)\big) X.
//! $$
//!
//! The estimate is found by the scoring steps
//! $\beta_F \leftarrow \beta_F + A_{FF}^{-1} U^\ast_F$
//! on the free coefficients $F$, with the step scaled down to at most
//! [`Firth::step_max`] in every coefficient and halved while it lowers
//! $\ell^\ast$ by more than $64 \varepsilon \lvert \ell^\ast \rvert$, until the largest step, the change of $\ell^\ast$
//! and the largest modified score are below [`Firth::tolerance`].
//!
//! $\ell^\ast$ is a sum over the rows, and its computed value is within
//! $\rho = (n + 1) \varepsilon \big(\lvert \ell \rvert + \lvert \tfrac{1}{2} \log \det I \rvert\big)$
//! of the exact one, with $n$ the rows of positive weight and $\ell$ the
//! log-likelihood without the penalty: the bound on a
//! sum of $n + 1$ terms of Higham (Accuracy and Stability of Numerical
//! Algorithms, 2nd ed., 2002, section 4.2) with room for each term's own
//! error. At $10^5$ rows $\rho$ is about $5 \times 10^{-7}$, and computed values of $\ell^\ast$ a
//! step of $10^{-6}$ apart were seen to differ from the quadratic model by
//! $5 \times 10^{-8}$. Two values that differ by no more than $2 \rho$ cannot be told apart,
//! so a change of $\ell^\ast$ within $2 \rho$ counts as below the tolerance, and a step
//! is also taken, rather than halved, when both the rise that the quadratic
//! model with curvature $A_{FF}$ predicts for it and its fall are within
//! $2 \rho$. The step and the score rules keep the precision: the score, formed
//! from the gradient, has a rounding far below the tolerance. The
//! covariance is $A(\hat\beta)^{-1}$, as `logistf` reports it; $I(\hat\beta)^{-1}$ omits the
//! pseudo-observations and is larger by about the share of the hat values.
//!
//! # Constrained fits
//!
//! A test or a profile holds some coefficients at given values and fits the
//! others. The penalty stays that of the full information matrix, its
//! determinant over every column, as `logistf` computes it \[3\]: Newton's
//! method above with the held coefficients outside $F$. The penalised
//! likelihood ratio test of $\beta_S = 0$ for a set $S$ refers
//! $2 \big(\ell^\ast(\hat\beta) - \ell^\ast(\tilde\beta)\big)$, with $\tilde\beta$ the fit under $\beta_S = 0$, to the
//! chi-square on $\lvert S \rvert$ degrees of freedom. The profile penalised likelihood
//! interval of $\beta_j$ is the set of $b$ at which that statistic for
//! $\beta_j = b$ is at most the chi-square quantile. Its limits are found as
//! `logistf` finds them, by the method of Venzon and Moolgavkar \[5\] that
//! the [`profile`](crate::profile) intervals of a GLM use, with the
//! augmented information $A$ in place of the negative Hessian of $\ell^\ast$.
//! Where that does not converge, the limit is found by the search of those
//! intervals, each constrained fit starting from the last one inside the
//! interval. Under separation the penalised likelihood falls without bound
//! as a coefficient goes to infinity, so every limit is finite.
//!
//! # FLIC and FLAC
//!
//! Firth's estimate shrinks the predicted probabilities toward $1/2$, so their
//! mean differs from the observed proportion. Puhr et al. \[4\] correct this
//! in two ways. FLIC keeps the slopes and refits the intercept by maximum
//! likelihood with the linear predictor of the slopes as an offset. FLAC
//! fits the model by maximum likelihood on the data augmented by two copies
//! of each row, one with $y = 1$ and one with $y = 0$, each of weight
//! $h_i / 2$, with an indicator of the copies as a further covariate, whose
//! coefficient is not reported.
//!
//! The sums of the fit run on one thread, in row order; the hat values are
//! formed over rows in parallel and the profile limits are found in
//! parallel. The results do not depend on the number of threads.
//!
//! # References
//!
//! 1. Firth D. Bias reduction of maximum likelihood estimates. Biometrika.
//!    1993;80(1):27-38.
//! 2. Heinze G, Schemper M. A solution to the problem of separation in
//!    logistic regression. Stat Med. 2002;21(16):2409-2419.
//! 3. Heinze G, Ploner M, Jiricka L, Steiner G. logistf: Firth's bias-reduced
//!    logistic regression. R package version 1.26; 2023.
//! 4. Puhr R, Heinze G, Nold M, Lusa L, Geroldinger A. Firth's logistic
//!    regression with rare events: accurate effect estimates and
//!    predictions? Stat Med. 2017;36(14):2302-2317.
//! 5. Venzon DJ, Moolgavkar SH. A method for computing
//!    profile-likelihood-based confidence intervals. J R Stat Soc Ser C Appl
//!    Stat. 1988;37(1):87-94.

use epistat_core::Missing;
use epistat_core::{
    Acceptances, CodeOrder, Coefficients, Covariance, Diagnostics, EffectScale, Estimator,
    FitError, FitPolicy, Fitted, Glance, InputError, Interval, Level, Table, Test, Tidy,
    VarianceKind, WeightKind, Weights,
};
use epistat_linalg::Mat;
use epistat_linalg::cholesky::{Pivot, cholesky_lower};
use epistat_linalg::design::{Coding, Intercept, Terms};
use epistat_linalg::small::{cholesky_inverse, cholesky_solve, log_det_from_cholesky};
use epistat_stats::dist::{ChiSquared, Normal};
use epistat_stats::logistic::{expit, log_expit};

use crate::bind::{self, Roles, Settle, settle};
use crate::diagnostics::leverages_of;
use crate::maximise::{step_taken, sum_rounding, within_rounding};
use crate::{Error, Family, Glm, GlmData, Link, StepHalving};

epistat_core::spec! {
    /// Firth's penalised logistic regression, as `logistf`: the outcome,
    /// weights and offset by name, the terms, and the settings of the fit.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Firth {
        optional {
            /// The covariates, built into the design with the intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// Whether the design has a column of ones.
            intercept / get_intercept: Intercept = Intercept::Included, r "formula";
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "alpha";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The most Newton iterations of each fit.
            max_iterations / get_max_iterations: usize = 100, r "maxit";
            /// The largest step of any coefficient, the change of the
            /// penalised log-likelihood and the largest modified score below
            /// which a fit has converged, a change within the rounding of the
            /// penalised log-likelihood counting as below it.
            tolerance / get_tolerance: f64 = 1e-10, r "xconv";
            /// The largest change of any coefficient in one step.
            step_max / get_step_max: f64 = 5.0, r "maxstep";
            /// What the fit accepts of a result it flags: a fit or a null
            /// fit that did not converge is refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
        }
        maybe {
            /// The column of the outcome, a bool or 0 and 1.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor.
            offset / get_offset: String as into, r "offset";
        }
    }
}

settle!(FirthFit);

impl Default for Firth {
    fn default() -> Self {
        Self::new()
    }
}

/// The most halvings of one Newton step.
const MAX_HALVINGS: usize = 60;

/// A fitted Firth regression.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub struct FirthFit {
    /// The penalised estimates.
    pub(crate) coefficients: Vec<f64>,
    /// $A(\hat\beta)^{-1}$, the covariance of the estimates.
    pub(crate) covariance: Covariance,
    /// The penalised log-likelihood $\ell^\ast(\hat\beta)$, `logistf`'s `loglik["full"]`.
    pub(crate) loglik: f64,
    /// The penalised log-likelihood with every coefficient but the
    /// intercept held at 0, or every coefficient when column 0 is not
    /// constant, `logistf`'s `loglik["null"]`.
    pub(crate) null_loglik: f64,
    /// The diagonal $h_i$ of the hat matrix at the estimate.
    pub(crate) hat: Vec<f64>,
    /// The Newton iterations of the fit.
    pub(crate) iterations: usize,
    settings: Firth,
    names: Vec<String>,
    coding: Option<Coding>,
    diagnostics: Diagnostics,
}

impl FirthFit {
    /// The penalised estimates.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// $A(\hat\beta)^{-1}$, the covariance of the estimates.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The penalised log-likelihood $\ell^\ast(\hat\beta)$, `logistf`'s `loglik["full"]`.
    #[must_use]
    pub const fn loglik(&self) -> f64 {
        self.loglik
    }

    /// The penalised log-likelihood with every coefficient but the
    /// intercept held at 0, or every coefficient when column 0 is not
    /// constant, `logistf`'s `loglik["null"]`.
    #[must_use]
    pub const fn null_loglik(&self) -> f64 {
        self.null_loglik
    }

    /// The diagonal $h_i$ of the hat matrix at the estimate.
    #[must_use]
    pub fn hat(&self) -> &[f64] {
        &self.hat
    }

    /// The Newton iterations of the fit.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }
}

/// The data of a fit, copied once.
struct Problem {
    x: Mat<f64>,
    /// The design row by row, `rows[i * p + j]`.
    rows: Vec<f64>,
    y: Vec<f64>,
    weights: Vec<f64>,
    offset: Vec<f64>,
}

/// The penalised likelihood and its derivatives at one $\beta$.
struct State {
    loglik: f64,
    /// A bound on the rounding error of `loglik`.
    rounding: f64,
    /// The information of the augmented data,
    /// $X^\top \operatorname{diag}\big((w_i + h_i) \pi_i (1 - \pi_i)\big) X$, row-major.
    augmented: Vec<f64>,
    hat: Vec<f64>,
    score: Vec<f64>,
}

impl Problem {
    fn of(data: &GlmData<'_>) -> Result<Self, Error> {
        if data.weight_kind() == WeightKind::Sampling {
            return Err(Error::Unsupported {
                what: "Firth's regression under sampling weights",
            });
        }
        let (x, y) = (data.x(), data.y());
        let n = x.nrows();
        if let Some((row, &value)) = y
            .iter()
            .enumerate()
            .find(|&(_, &v)| !(0.0..=1.0).contains(&v))
        {
            return Err(Error::Response { row, value });
        }
        if x.ncols() == 0 || n == 0 {
            return Err(InputError::Empty { what: "design" }.into());
        }
        let p = x.ncols();
        Ok(Self {
            x: x.to_owned(),
            rows: (0..n * p).map(|k| x[(k / p, k % p)]).collect(),
            y: y.to_vec(),
            weights: data.weights().map_or_else(|| vec![1.0; n], <[f64]>::to_vec),
            offset: data.offset().map_or_else(|| vec![0.0; n], <[f64]>::to_vec),
        })
    }

    fn p(&self) -> usize {
        self.x.ncols()
    }

    /// The penalised log-likelihood, the information and its inverse, the
    /// hat values and the modified score at `beta`.
    fn state(&self, beta: &[f64]) -> Result<State, Error> {
        let (n, p) = (self.x.nrows(), self.p());
        let mut loglik = 0.0;
        let mut terms = 1;
        let mut pi = vec![0.0; n];
        let mut working = vec![0.0; n];
        let mut information = vec![0.0; p * p];
        for i in 0..n {
            let row = &self.rows[i * p..(i + 1) * p];
            let mut eta = self.offset[i];
            for (x, b) in row.iter().zip(beta) {
                eta += x * b;
            }
            let (w, y) = (self.weights[i], self.y[i]);
            pi[i] = expit(eta);
            working[i] = w * pi[i] * (1.0 - pi[i]);
            if w > 0.0 {
                loglik += w * (y * log_expit(eta) + (1.0 - y) * log_expit(-eta));
                terms += 1;
            }
            for a in 0..p {
                let xa = working[i] * row[a];
                for b in 0..=a {
                    information[a * p + b] += xa * row[b];
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                information[b * p + a] = information[a * p + b];
            }
        }
        let lower = cholesky_lower(&information, p, Pivot::Strict).ok_or(Error::Singular)?;
        let penalty = 0.5 * log_det_from_cholesky(&lower, p)?;
        // The terms of the log-likelihood are negative, so their absolute
        // values add to its own.
        let rounding = sum_rounding(terms, loglik.abs() + penalty.abs());
        loglik += penalty;
        let inverse = cholesky_inverse(&lower, p)?;
        let inverse = Mat::from_fn(p, p, |a, b| inverse[a * p + b]);
        let hat = leverages_of(self.x.as_ref(), &inverse, &working);
        let mut score = vec![0.0; p];
        let mut augmented = vec![0.0; p * p];
        for i in 0..n {
            let row = &self.rows[i * p..(i + 1) * p];
            let r = self.weights[i] * (self.y[i] - pi[i]) + hat[i] * (0.5 - pi[i]);
            let weight = (self.weights[i] + hat[i]) * pi[i] * (1.0 - pi[i]);
            for a in 0..p {
                score[a] += r * row[a];
                let xa = weight * row[a];
                for b in 0..=a {
                    augmented[a * p + b] += xa * row[b];
                }
            }
        }
        for a in 0..p {
            for b in 0..a {
                augmented[b * p + a] = augmented[a * p + b];
            }
        }
        Ok(State {
            loglik,
            rounding,
            augmented,
            hat,
            score,
        })
    }

    /// Whether column 0 is a constant other than 0 over the rows with a
    /// positive weight: an intercept.
    #[expect(
        clippy::float_cmp,
        reason = "a column is constant when its entries are exactly equal"
    )]
    fn has_intercept(&self) -> bool {
        let mut used = (0..self.x.nrows()).filter(|&i| self.weights[i] > 0.0);
        let Some(first) = used.next() else {
            return false;
        };
        let c = self.x[(first, 0)];
        c != 0.0 && used.all(|i| self.x[(i, 0)] == c)
    }
}

impl Firth {
    /// The roles of the specification.
    fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: self.outcome.as_deref(),
            weights: self.weights.as_ref(),
            offset: self.offset.as_deref(),
            exposure: None,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            terms: &self.terms,
            intercept: self.intercept,
        }
    }

    /// Firth's penalised logistic regression of the outcome of `data`, a
    /// bool or proportions in $[0, 1]$, on the design of the terms, with the
    /// weights and offset the specification names.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_glm::firth::Firth;
    /// use epistat_linalg::design::Terms;
    ///
    /// // No event among the unexposed: the maximum likelihood estimate is
    /// // infinite, Firth's is not.
    /// let exposed = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    /// let event = [false, false, false, false, true, false, true, false];
    /// let data = Table::builder().col("exposed", &exposed).col("event", &event).build()?;
    /// let fit = Firth::new()
    ///     .outcome("event")
    ///     .terms(Terms::new().numeric("exposed"))
    ///     .fit(&data)?;
    /// assert!(fit.estimates()[1].is_finite() && fit.estimates()[1] > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of reading the roles and building
    /// the design, as in [`Glm::fit`], and of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<FirthFit, FitError<FirthFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<FirthFit, FitError<FirthFit, Error>> {
        let roles = self.roles();
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let view = bind::view(&bound, &names, None)?;
        bind::finish(self.fit_data(&view), |mut fit| {
            fit.coding = Some(bound.design.coding().clone());
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }

    /// Firth's penalised logistic regression of the proportions `y` of
    /// `data`, with their prior or frequency weights and offset, the engine
    /// of [`fit`](Self::fit). The specification's roles and terms are not
    /// read.
    ///
    /// # Errors
    ///
    /// [`Error::Response`] for a response outside $[0, 1]$,
    /// [`Error::Unsupported`] under sampling weights, [`Error::Input`] for
    /// settings out of range or an empty design, [`Error::Singular`] when the
    /// information matrix is singular, as it is for aliased columns, all
    /// inside [`FitError::Failed`]; [`FitError::Refused`] with the fit when
    /// the fit or the null fit did not converge and the policy does not
    /// accept it.
    pub fn fit_data(&self, data: &GlmData<'_>) -> Result<FirthFit, FitError<FirthFit, Error>> {
        self.fit_unchecked(data)?.settle(self.policy)
    }

    /// The fit of [`fit_data`](Self::fit_data) before the policy is applied.
    fn fit_unchecked(&self, data: &GlmData<'_>) -> Result<FirthFit, Error> {
        self.check()?;
        let problem = Problem::of(data)?;
        let p = problem.p();
        let start = data.start().map_or_else(|| vec![0.0; p], <[f64]>::to_vec);
        let (beta, state, iterations, converged) =
            self.iterate(&problem, &vec![None; p], &start)?;
        let null = if problem.has_intercept() {
            let mut held = vec![Some(0.0); p];
            held[0] = None;
            held
        } else {
            vec![Some(0.0); p]
        };
        let null_start: Vec<f64> = null
            .iter()
            .zip(&beta)
            .map(|(h, b)| h.unwrap_or(*b))
            .collect();
        let (_, null_state, _, null_converged) = self.iterate(&problem, &null, &null_start)?;
        let lower = cholesky_lower(&state.augmented, p, Pivot::Strict).ok_or(Error::Singular)?;
        Ok(FirthFit {
            covariance: Covariance::from_values(p, &cholesky_inverse(&lower, p)?)?,
            coefficients: beta,
            loglik: state.loglik,
            null_loglik: null_state.loglik,
            hat: state.hat,
            iterations,
            settings: self.clone(),
            names: crate::tidy::names_of(data.names(), p),
            coding: None,
            diagnostics: Diagnostics::new(Acceptances::none())
                .with_convergence(converged && null_converged, iterations),
        })
    }

    fn check(&self) -> Result<(), Error> {
        for (what, value) in [("tolerance", self.tolerance), ("step_max", self.step_max)] {
            if !(value.is_finite() && value > 0.0) {
                return Err(InputError::Domain {
                    what,
                    value,
                    domain: "a finite number above 0",
                    row: None,
                }
                .into());
            }
        }
        Ok(())
    }

    /// The fit with the coefficients `held` where they are `Some`, the
    /// others free and starting from `start`: the estimates, the state at
    /// them and the iterations. Shared by the fit, its tests and its
    /// profiles.
    fn constrained(
        &self,
        problem: &Problem,
        held: &[Option<f64>],
        start: &[f64],
    ) -> Result<(Vec<f64>, State, usize), Error> {
        match self.iterate(problem, held, start)? {
            (beta, state, iterations, true) => Ok((beta, state, iterations)),
            _ => Err(Error::NotConverged {
                iterations: self.max_iterations,
                column: None,
            }),
        }
    }

    /// [`constrained`](Self::constrained) with the estimates at the last
    /// iteration and whether the iteration converged.
    fn iterate(
        &self,
        problem: &Problem,
        held: &[Option<f64>],
        start: &[f64],
    ) -> Result<(Vec<f64>, State, usize, bool), Error> {
        let p = problem.p();
        let free: Vec<usize> = (0..p).filter(|&j| held[j].is_none()).collect();
        let k = free.len();
        let mut beta: Vec<f64> = (0..p).map(|j| held[j].unwrap_or(start[j])).collect();
        let mut state = problem.state(&beta)?;
        for iteration in 1..=self.max_iterations {
            if k == 0 {
                return Ok((beta, state, 0, true));
            }
            let mut sub = vec![0.0; k * k];
            for (a, &ja) in free.iter().enumerate() {
                for (b, &jb) in free.iter().enumerate() {
                    sub[a * k + b] = state.augmented[ja * p + jb];
                }
            }
            let lower = cholesky_lower(&sub, k, Pivot::Strict).ok_or(Error::Singular)?;
            let mut step: Vec<f64> = free.iter().map(|&j| state.score[j]).collect();
            cholesky_solve(&lower, k, &mut step)?;
            // The scoring step's decrement `U' A^-1 U`: a fraction `c` of the
            // step raises `l*` by `c (1 - c / 2)` times it on the quadratic
            // model of `l*` with `A` as its curvature.
            let decrement: f64 = free
                .iter()
                .zip(&step)
                .map(|(&j, s)| s * state.score[j])
                .sum();
            let mut fraction = 1.0;
            let largest = step.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
            if largest > self.step_max {
                let shrink = self.step_max / largest;
                fraction = shrink;
                for s in &mut step {
                    *s *= shrink;
                }
            }
            let mut halvings = 0;
            let (next, next_state) = loop {
                let mut next = beta.clone();
                for (&j, s) in free.iter().zip(&step) {
                    next[j] += s;
                }
                let next_state = problem.state(&next)?;
                let floor = state.loglik - 64.0 * f64::EPSILON * state.loglik.abs();
                let rise = decrement * fraction * (1.0 - fraction / 2.0);
                let rounding = state.rounding.max(next_state.rounding);
                if next_state.loglik >= floor
                    || step_taken(next_state.loglik - state.loglik, rise, rounding)
                    || halvings == MAX_HALVINGS
                {
                    break (next, next_state);
                }
                halvings += 1;
                fraction *= 0.5;
                for s in &mut step {
                    *s *= 0.5;
                }
            };
            let moved = step.iter().fold(0.0_f64, |m, s| m.max(s.abs()));
            let rounding = state.rounding.max(next_state.rounding);
            let change = next_state.loglik - state.loglik;
            let still = change.abs() <= self.tolerance || within_rounding(change, rounding);
            (beta, state) = (next, next_state);
            let score = free
                .iter()
                .fold(0.0_f64, |m, &j| m.max(state.score[j].abs()));
            if moved <= self.tolerance && still && score <= self.tolerance {
                return Ok((beta, state, iteration, true));
            }
        }
        Ok((beta, state, self.max_iterations, false))
    }
}

impl FirthFit {
    /// The standard errors, the square roots of the diagonal of
    /// [`FirthFit::covariance`].
    #[must_use]
    pub fn standard_errors(&self) -> Vec<f64> {
        self.covariance
            .standard_errors()
            .into_iter()
            .map(|se| se.unwrap_or(f64::NAN))
            .collect()
    }

    /// The Wald intervals $\hat\beta_j \pm z_{1 - \alpha/2} \mathrm{se}_ j$.
    #[must_use]
    pub fn wald_intervals(&self, level: Level) -> Vec<Interval> {
        let z = Normal::STANDARD.quantile(level.upper_probability());
        self.coefficients
            .iter()
            .zip(self.standard_errors())
            .map(|(b, se)| Interval::new(Some(b - z * se), Some(b + z * se), level))
            .collect()
    }

    /// The Wald tests of each $\beta_j = 0$, $(\hat\beta_j / \mathrm{se}_ j)^2$ on the chi-square
    /// with 1 degree of freedom, as `logistf` with `pl = FALSE`.
    #[must_use]
    pub fn wald_tests(&self) -> Vec<Test> {
        let chi = ChiSquared::new(1.0).ok();
        self.coefficients
            .iter()
            .zip(self.standard_errors())
            .map(|(b, se)| {
                let statistic = (b / se) * (b / se);
                Test::chi_square(Some(statistic), 1.0, chi.as_ref().map(|c| c.sf(statistic)))
            })
            .collect()
    }

    /// The penalised likelihood ratio test of $\beta_j = 0$ for every $j$ in
    /// `columns`, as `logistftest`. `data` are the data of the fit.
    ///
    /// # Errors
    ///
    /// [`Error::OtherData`] when `data` are not the data of the fit,
    /// [`Error::Input`] for a column out of range or no column, and the
    /// errors of the constrained fit.
    pub fn likelihood_ratio_test_data(
        &self,
        data: &GlmData<'_>,
        columns: &[usize],
    ) -> Result<Test, Error> {
        let problem = self.problem(data)?;
        let p = problem.p();
        if columns.is_empty() {
            return Err(InputError::Empty { what: "columns" }.into());
        }
        let mut held = vec![None; p];
        for &j in columns {
            if j >= p {
                return Err(column_range(j, p));
            }
            held[j] = Some(0.0);
        }
        let start: Vec<f64> = held
            .iter()
            .zip(&self.coefficients)
            .map(|(h, b)| h.unwrap_or(*b))
            .collect();
        let (_, state, _) = self.settings.constrained(&problem, &held, &start)?;
        let statistic = (2.0 * (self.loglik - state.loglik)).max(0.0);
        let df = columns.len() as f64;
        let p_value = ChiSquared::new(df).ok().map(|c| c.sf(statistic));
        Ok(Test::chi_square(Some(statistic), df, p_value))
    }

    /// The profile penalised likelihood interval of coefficient `column`,
    /// as `logistf`'s default interval. `data` are the data of the fit.
    ///
    /// # Errors
    ///
    /// [`Error::OtherData`] when `data` are not the data of the fit,
    /// [`Error::Input`] for a column out of range, and the errors of the
    /// constrained fits and of the search.
    pub fn profile_interval_data(
        &self,
        data: &GlmData<'_>,
        column: usize,
        level: Level,
    ) -> Result<Interval, Error> {
        let problem = self.problem(data)?;
        let p = problem.p();
        if column >= p {
            return Err(column_range(column, p));
        }
        let found = self.profile_limits(&problem, &[column], level)?;
        let [lower, upper] = found[0];
        Ok(Interval::new(Some(lower), Some(upper), level))
    }

    /// The profile penalised likelihood intervals of every coefficient, their
    /// limits found in parallel.
    ///
    /// # Errors
    ///
    /// As [`FirthFit::profile_interval_data`].
    pub fn profile_intervals_data(
        &self,
        data: &GlmData<'_>,
        level: Level,
    ) -> Result<Vec<Interval>, Error> {
        let problem = self.problem(data)?;
        let columns: Vec<usize> = (0..problem.p()).collect();
        Ok(self
            .profile_limits(&problem, &columns, level)?
            .into_iter()
            .map(|[lower, upper]| Interval::new(Some(lower), Some(upper), level))
            .collect())
    }

    /// The lower and upper profile limits of each of `columns`, all found
    /// in parallel, each by the method of Venzon and Moolgavkar with the
    /// augmented information, and where that fails by stepping out from the
    /// estimate and ITP over constrained fits.
    fn profile_limits(
        &self,
        problem: &Problem,
        columns: &[usize],
        level: Level,
    ) -> Result<Vec<[f64; 2]>, Error> {
        let p = problem.p();
        let se = self.standard_errors();
        let cutoff = Normal::STANDARD.quantile(level.upper_probability());
        let wave = crate::nested::wave(crate::nested::refit_size(problem.x.nrows(), 0));
        crate::profile::limits(columns, wave, |&column, upward| {
            let estimate = self.coefficients[column];
            let se = se[column];
            let target = self.loglik - 0.5 * cutoff * cutoff;
            let newton = crate::profile::venzon_moolgavkar(
                &self.coefficients,
                column,
                target,
                upward,
                se,
                |beta| {
                    let state = problem.state(beta).ok()?;
                    Some(crate::profile::Local {
                        value: state.loglik,
                        gradient: state.score,
                        information: state.augmented,
                    })
                },
            );
            if let Some(found) = newton {
                return Ok(found);
            }
            let mut start = self.coefficients.clone();
            let z = |b: f64| {
                let mut held = vec![None; p];
                held[column] = Some(b);
                let (beta, state, _) = self.settings.constrained(problem, &held, &start)?;
                let statistic = (2.0 * (self.loglik - state.loglik)).max(0.0);
                let z = (b - estimate).signum() * statistic.sqrt();
                if z.abs() < cutoff {
                    start = beta;
                }
                Ok(z)
            };
            crate::profile::limit(estimate, 0.25 * cutoff * se, cutoff, 1e-8 * se, upward, z)
        })
    }

    /// The FLIC estimates: the slopes of the fit, and the intercept refitted
    /// by maximum likelihood with their linear predictor as an offset.
    ///
    /// # Errors
    ///
    /// [`Error::OtherData`] when `data` are not the data of the fit,
    /// [`Error::Unsupported`] when column 0 is not an intercept, and the
    /// errors of the refit.
    pub fn flic_data(&self, data: &GlmData<'_>) -> Result<Vec<f64>, Error> {
        let problem = self.problem(data)?;
        if !problem.has_intercept() {
            return Err(Error::Unsupported {
                what: "FLIC without an intercept in column 0",
            });
        }
        let n = problem.x.nrows();
        let offset: Vec<f64> = (0..n)
            .map(|i| {
                let mut eta = problem.offset[i];
                for j in 1..problem.p() {
                    eta += problem.x[(i, j)] * self.coefficients[j];
                }
                eta
            })
            .collect();
        let intercept = Mat::from_fn(n, 1, |i, _| problem.x[(i, 0)]);
        let refit = maximum_likelihood(
            intercept.as_ref(),
            &problem.y,
            &problem.weights,
            &offset,
            &self.coefficients[..1],
            self.settings.tolerance,
        )?;
        let mut out = self.coefficients.clone();
        out[0] = refit[0];
        Ok(out)
    }

    /// The FLAC estimates: maximum likelihood on the data augmented by a
    /// copy of each row with $y = 1$ and one with $y = 0$, each weighted by
    /// half its hat value, with an indicator of the copies as a covariate.
    ///
    /// # Errors
    ///
    /// [`Error::OtherData`] when `data` are not the data of the fit, and the
    /// errors of the refit, which fails under separation that the
    /// augmentation leaves in place.
    pub fn flac_data(&self, data: &GlmData<'_>) -> Result<Vec<f64>, Error> {
        let problem = self.problem(data)?;
        let (n, p) = (problem.x.nrows(), problem.p());
        let rows = 3 * n;
        let source = |r: usize| r % n;
        let x = Mat::from_fn(rows, p + 1, |r, j| {
            if j < p {
                problem.x[(source(r), j)]
            } else {
                f64::from(u8::from(r >= n))
            }
        });
        let y: Vec<f64> = (0..rows)
            .map(|r| match r / n {
                0 => problem.y[r],
                1 => 1.0,
                _ => 0.0,
            })
            .collect();
        let weights: Vec<f64> = (0..rows)
            .map(|r| {
                if r < n {
                    problem.weights[r]
                } else {
                    0.5 * self.hat[source(r)]
                }
            })
            .collect();
        let offset: Vec<f64> = (0..rows).map(|r| problem.offset[source(r)]).collect();
        let mut start = self.coefficients.clone();
        start.push(0.0);
        let mut out = maximum_likelihood(
            x.as_ref(),
            &y,
            &weights,
            &offset,
            &start,
            self.settings.tolerance,
        )?;
        out.truncate(p);
        Ok(out)
    }

    /// `call` on the engine view of `data` bound as the fit bound its
    /// table, under the specification's roles, terms and
    /// [`Missing`], with the name of each column.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table,
    /// [`Error::Input`] when `data` cannot be bound, and the errors of
    /// `call`.
    pub fn on_table<T>(
        &self,
        data: &Table<'_>,
        call: impl FnOnce(&GlmData<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        if self.coding.is_none() {
            return Err(Error::Unsupported {
                what: "a call with a table, for a fit not made from a table",
            });
        }
        let roles = self.settings.roles();
        let kept = bind::Kept::rows(data, &roles.columns(), self.settings.missing, None)?;
        let bound = bind::bind(&roles, kept.table(data), None)?;
        let names = bound.names();
        let view = bind::view(&bound, &names, None)?;
        call(&view)
    }

    /// The column of the coefficient named `name`.
    fn column(&self, name: &str) -> Result<usize, Error> {
        self.names.iter().position(|n| n == name).ok_or_else(|| {
            epistat_core::CoefficientError::NoTerm {
                name: name.to_owned(),
                names: self.names.clone(),
            }
            .into()
        })
    }

    /// The penalised likelihood ratio test that the coefficients named
    /// `names` are all 0, as `logistftest`, from `data`, the table of the
    /// fit; see [`likelihood_ratio_test_data`](Self::likelihood_ratio_test_data).
    ///
    /// # Errors
    ///
    /// A [`CoefficientError`](epistat_core::CoefficientError) for a name
    /// the fit does not have, as [`on_table`](Self::on_table), and the
    /// errors of [`likelihood_ratio_test_data`](Self::likelihood_ratio_test_data).
    pub fn likelihood_ratio_test(&self, data: &Table<'_>, names: &[&str]) -> Result<Test, Error> {
        let columns: Vec<usize> = names
            .iter()
            .map(|name| self.column(name))
            .collect::<Result<_, _>>()?;
        self.on_table(data, |view| self.likelihood_ratio_test_data(view, &columns))
    }

    /// The profile penalised likelihood interval of the coefficient named
    /// `name` at `level`, as `logistf`'s default interval, from `data`, the
    /// table of the fit.
    ///
    /// ```
    /// use epistat_core::{Level, Table};
    /// use epistat_glm::firth::Firth;
    ///
    /// let exposed = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    /// let event = [false, false, false, false, true, false, true, false];
    /// let data = Table::builder().col("exposed", &exposed).col("event", &event).build()?;
    /// let fit = Firth::new().outcome("event").terms("exposed").fit(&data)?;
    /// let interval = fit.profile_interval(&data, "exposed", Level::P95)?;
    /// assert!(interval.lower.is_some_and(|l| l < fit.estimates()[1]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`likelihood_ratio_test`](Self::likelihood_ratio_test), with those
    /// of [`profile_interval_data`](Self::profile_interval_data).
    pub fn profile_interval(
        &self,
        data: &Table<'_>,
        name: &str,
        level: Level,
    ) -> Result<Interval, Error> {
        let column = self.column(name)?;
        self.on_table(data, |view| self.profile_interval_data(view, column, level))
    }

    /// The profile penalised likelihood intervals of every coefficient at
    /// `level`, from `data`, the table of the fit.
    ///
    /// # Errors
    ///
    /// As [`on_table`](Self::on_table), with those of
    /// [`profile_intervals_data`](Self::profile_intervals_data).
    pub fn profile_intervals(
        &self,
        data: &Table<'_>,
        level: Level,
    ) -> Result<Vec<Interval>, Error> {
        self.on_table(data, |view| self.profile_intervals_data(view, level))
    }

    /// The FLIC estimates, from `data`, the table of the fit; see
    /// [`flic_data`](Self::flic_data).
    ///
    /// # Errors
    ///
    /// As [`on_table`](Self::on_table), with those of
    /// [`flic_data`](Self::flic_data).
    pub fn flic(&self, data: &Table<'_>) -> Result<Vec<f64>, Error> {
        self.on_table(data, |view| self.flic_data(view))
    }

    /// The FLAC estimates, from `data`, the table of the fit; see
    /// [`flac_data`](Self::flac_data).
    ///
    /// # Errors
    ///
    /// As [`on_table`](Self::on_table), with those of
    /// [`flac_data`](Self::flac_data).
    pub fn flac(&self, data: &Table<'_>) -> Result<Vec<f64>, Error> {
        self.on_table(data, |view| self.flac_data(view))
    }

    /// The data of the fit, checked to be those it was made from: the same
    /// shape and the same penalised log-likelihood at the estimates, to the
    /// bit.
    fn problem(&self, data: &GlmData<'_>) -> Result<Problem, Error> {
        let problem = Problem::of(data)?;
        crate::error::length("rows of the data", self.hat.len(), problem.x.nrows())?;
        crate::error::length("columns of the data", self.coefficients.len(), problem.p())?;
        let state = problem.state(&self.coefficients)?;
        if state.loglik.to_bits() == self.loglik.to_bits() {
            Ok(problem)
        } else {
            Err(Error::OtherData)
        }
    }
}

fn column_range(column: usize, p: usize) -> Error {
    InputError::NotBelow {
        what: "column",
        value: column as f64,
        limit: p as f64,
    }
    .into()
}

/// The maximum likelihood logistic fit of `y` on `x` with prior `weights`
/// and `offset`, from `start`, with the step halving of
/// [`Glm::halve_rising_deviance`].
fn maximum_likelihood(
    x: epistat_linalg::MatRef<'_, f64>,
    y: &[f64],
    weights: &[f64],
    offset: &[f64],
    start: &[f64],
    tolerance: f64,
) -> Result<Vec<f64>, Error> {
    let data = GlmData::builder(x, y)
        .weights(epistat_core::CaseWeights::new(weights)?)
        .offset(offset)
        .start(start)
        .build()?;
    let model = Glm::new(Family::Binomial, Link::Logit)
        .tolerance(tolerance)
        .max_iterations(100_usize)
        .step_halving(StepHalving::Rising);
    let fit = model
        .policy(epistat_core::FitPolicy::strict().accept_separation())
        .fit_data(&data)?;
    fit.coefficients
        .iter()
        .map(|c| c.ok_or(Error::Singular))
        .collect()
}

impl Estimator for Firth {
    type Fit = FirthFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<FirthFit, FitError<FirthFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<FirthFit, FitError<FirthFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// The penalised log odds ratios with Wald intervals from
/// $A(\hat\beta)^{-1}$, as `logistf` with `pl = FALSE`.
impl Tidy for FirthFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        if variance != VarianceKind::ModelBased {
            return Err(Error::Unsupported {
                what: "a covariance of a Firth fit other than the model-based one",
            });
        }
        let estimates: Vec<Option<f64>> = self.coefficients.iter().copied().map(Some).collect();
        let table = epistat_stats::coefficients(
            self.names.clone(),
            &estimates,
            self.covariance.clone(),
            level,
            variance,
            EffectScale::LogOddsRatio,
            None,
        )
        .map_err(Error::Table)?;
        match &self.coding {
            Some(coding) => Ok(table.with_groups(coding.groups())?),
            None => Ok(table),
        }
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.settings.level
    }
}

impl Fitted for FirthFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.hat.len();
        Glance::new(n, n).with_log_likelihood(Some(self.loglik), Some(self.null_loglik))
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for FirthFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "Firth's penalised logistic regression", f)
    }
}
