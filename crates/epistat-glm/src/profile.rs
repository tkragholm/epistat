//! Profile likelihood intervals for the coefficients of a GLM, as R's
//! `confint()` on a `glm`.
//!
//! # Method
//!
//! For coefficient $j$, the constrained fit at $\beta_j = b$ moves $b x_j$ into
//! the offset and fits the other columns, giving the profile deviance
//! $D(b)$. With $\hat D$ the deviance of the fit and $\phi$ its dispersion, the
//! signed root
//!
//! $$
//! z(b) = \operatorname{sign}(b - \hat\beta_j) \sqrt{(D(b) - \hat D) / \phi}
//! $$
//!
//! is about standard normal at the true $\beta_j$, and the interval at level
//! $1 - \alpha$ is $\lbrace b : \lvert z(b) \rvert \le z_{1-\alpha/2} \rbrace$
//! \[1\] \[2\]. R refers $z$ to the
//! normal quantile for every family, the estimated dispersions included,
//! and so does this module.
//!
//! Each limit is first found by the method of Venzon and Moolgavkar \[1\]:
//! Newton's method from $\hat\beta$ on the equations
//! $l(\beta) = \hat l - z_{1-\alpha/2}^2 / 2$ and
//! $\partial l / \partial \beta_k = 0$ for every $k$ other than $j$, with
//! $l = -D / (2\phi)$, its gradient
//! $X^\top \bigl(w (y - \mu) \mu^{\prime}(\eta) / V(\mu)\bigr) / \phi$ and the
//! expected information $X^\top W X / \phi$. Each step solves the second
//! equations to first order for the other coefficients, as linear in the
//! step of $\beta_j$, and
//! the first to second order, a quadratic in that step whose root on the
//! side searched is taken. A solution of the equations is the limit, with
//! the expected information as with the observed one. The terms of the
//! rows are formed in parallel; the deviance is added in row order and the
//! gradient and the information in fixed blocks of rows. The iteration is
//! left when a step has no real root or crosses $\hat\beta_j$, or after 30
//! steps.
//!
//! When that fails, and on rows whose fit has drifted along a separating
//! direction, the limit is found by stepping outward from $\hat\beta_j$ by a
//! quarter of $z_{1-\alpha/2}$ times a scale $s$, the step doubling each time
//! $\lvert z \rvert$ stays below the cutoff, until $\lvert z \rvert$ passes
//! it; then ITP (`epistat_optim::root::itp`) finds the root of
//! $z(b) \mp z_{1-\alpha/2}$ in the last step to within $10^{-8} s$. The
//! scale is the standard error, or $1 + \lvert \hat\beta_j \rvert$ when that
//! is smaller, as it is for a fit that has drifted along a separating
//! direction, whose standard error has grown without bound. Every
//! constrained fit starts from the coefficients of the last one with
//! $\lvert z \rvert \lt z_{1-\alpha/2}$, the first from the fit's own, and is
//! fitted to a relative deviance change below [`Profile::tolerance`]. A
//! start far from the constrained optimum can have fitted probabilities of
//! 0 or 1, from which the iteration does not move and the deviance is too
//! large, so a fit that puts $b$ beyond the limit is repeated from the
//! family's own start and the smaller deviance kept. A fit inside the limit
//! cannot be wrong that way, since its deviance is at least the profile's. R instead fits a grid of points $b$ at steps of
//! about half a standard error and interpolates a spline through $z$, so
//! its limits differ from the roots by the error of that interpolation,
//! about `1e-5` standard errors on smooth profiles.
//!
//! # Infinite limits
//!
//! Under separation of a binomial outcome, or a group of zero counts of a
//! Poisson or negative binomial outcome with the log link, some
//! coefficients can move without bound while the likelihood never falls,
//! and $z(b)$ never reaches the cutoff on that side. Whether coefficient $j$
//! can move to $+\infty$ is decided before any search, by Farkas's lemma on the
//! signed rows (see [`separation`]): the rows of a
//! binomial response of 1 enter with sign `+1` and of 0 with `-1`, those of
//! a count of 0 with `-1`, and the other rows with both signs. When it can,
//! the limit on that side is `f64::INFINITY` (`-f64::INFINITY` below), with
//! no search. R's `confint()` reports `NA` there, or a number from the drift
//! of its constrained fits.
//!
//! The fit itself is then not at a maximum but has drifted along a
//! separating direction until its deviance changed by less than its
//! tolerance. Along Konis's separating direction $d$ of the
//! [`separation`] module, the rows whose signed margin $\bar x_i^\top d$ is positive
//! have fitted means that go to their bounds, and their deviance to 0, while
//! the margins of the other rows are 0. For a coefficient $j$ with
//! $d_j = 0$, moving the other coefficients along $d$ leaves $\beta_j$ and the
//! other rows' likelihood as they are, so the profile deviance at every $b$
//! is that of the rows that $d$ does not separate, and so is $\hat D$. Such a
//! coefficient is profiled on those rows alone, whose fits converge without
//! drifting; the column of a dummy whose rows are all separated is aliased
//! there. A coefficient that $d$ moves is profiled on all rows, with $\hat D$
//! the deviance of the drifted fit, the supremum to within its tolerance.
//! When the fit to the unseparated rows does not converge, every
//! coefficient is profiled on all rows.
//!
//! # References
//!
//! 1. Venzon DJ, Moolgavkar SH. A method for computing profile-likelihood-
//!    based confidence intervals. J R Stat Soc Ser C. 1988;37(1):87-94.
//! 2. Venables WN, Ripley BD. Modern Applied Statistics with S. 4th ed.
//!    New York: Springer; 2002. Section 8.4, the profile of a glm that R's
//!    `confint()` computes.

use epistat_core::{CaseWeights, Interval, Level};
use epistat_core::{FitError, FitPolicy};
use epistat_linalg::cholesky::{Pivot, cholesky_lower_in_place};
use epistat_linalg::small::cholesky_solve;
use epistat_linalg::{Mat, weighted_gram, xtv};
use epistat_optim::root::Itp;
use epistat_stats::dist::Normal;
use rayon::prelude::*;

use crate::columns::{column_slices, contiguous_copy, linear_predictor_into, rows};
use crate::nested::glm_wave;
use crate::separation::{self, Rows, Signed};
use crate::{Error, Family, Glm, GlmData, GlmFit, Link, StepHalving, WeightKind};

/// The settings of [`GlmFit::profile_interval`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Profile {
    /// The confidence level; 95 % by default.
    pub level: Level,
    /// The relative change of the deviance below which each constrained fit,
    /// and the refit of the model the profile starts from, has converged:
    /// R's `epsilon`. The default is `1e-10`.
    pub tolerance: f64,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            level: Level::P95,
            tolerance: 1e-10,
        }
    }
}

/// The most doublings of the outward step before a search gives up.
const MAX_DOUBLINGS: u32 = 60;

/// The most that a constrained fit's scaled deviance may fall below the
/// fit's before the fit is taken not to be at its maximum, R's rule.
const BETTER_FIT: f64 = 1e-3;

/// One side of a profile: from `estimate`, step by `step` and doubling
/// toward `upward`, until the signed root `z` passes `cutoff`, then find
/// where it equals the cutoff by ITP to `tolerance`. `z` holds its own warm
/// starts. Shared by every profile in the crate.
pub(crate) fn limit(
    estimate: f64,
    step: f64,
    cutoff: f64,
    tolerance: f64,
    upward: bool,
    mut z: impl FnMut(f64) -> Result<f64, Error>,
) -> Result<f64, Error> {
    let sign = if upward { 1.0 } else { -1.0 };
    let (mut inner, mut at_inner) = (estimate, -cutoff);
    let mut outer = estimate + sign * step;
    let mut width = step;
    let mut doublings = 0;
    let mut at_outer = sign * z(outer)? - cutoff;
    while at_outer < 0.0 {
        doublings += 1;
        if doublings > MAX_DOUBLINGS || !outer.is_finite() {
            return Err(Error::Undefined(
                "a profile limit: the likelihood does not fall to the cutoff",
            ));
        }
        (inner, at_inner) = (outer, at_outer);
        width *= 2.0;
        outer = inner + sign * width;
        at_outer = sign * z(outer)? - cutoff;
    }
    let mut failure = None;
    // The search ends within its bound of steps, so it is accepted as R's
    // `uniroot` accepts it.
    let options = Itp::new()
        .tolerance(tolerance)
        .policy(FitPolicy::strict().accept_non_convergence());
    let (lower, upper) = if upward {
        (inner, outer)
    } else {
        (outer, inner)
    };
    // The ends are known, and are not fitted again from another start.
    let root = options.solve(
        |b| {
            if b.to_bits() == inner.to_bits() {
                return at_inner;
            }
            if b.to_bits() == outer.to_bits() {
                return at_outer;
            }
            match z(b) {
                Ok(value) => sign * value - cutoff,
                Err(error) => {
                    failure.get_or_insert(error);
                    f64::NAN
                }
            }
        },
        lower,
        upper,
    );
    if let Some(error) = failure {
        return Err(error);
    }
    match root {
        Ok(root) => Ok(root.x),
        Err(FitError::Refused(refused)) => Ok(refused.into_fit().x),
        Err(FitError::Failed(error)) => Err(Error::Programme(Box::new(error))),
    }
}

/// The lower and upper limits of each of `columns`, with `limit(column,
/// upward)` the limit of one side. The limits run in parallel, `wave` at a
/// time, as [`wave`](crate::nested::wave) or
/// [`glm_wave`](crate::nested::glm_wave) gives it; each depends on its
/// column and side alone. An error is the first in the order of the columns,
/// the lower side first, the one a search of one limit after another stops
/// at. Shared by every profile in the crate.
pub(crate) fn limits<C: Sync>(
    columns: &[C],
    wave: usize,
    limit: impl Fn(&C, bool) -> Result<f64, Error> + Sync,
) -> Result<Vec<[f64; 2]>, Error> {
    let count = 2 * columns.len();
    let wave = wave.max(1);
    let one = |k: usize| limit(&columns[k / 2], k % 2 == 1);
    let mut found = Vec::with_capacity(count);
    for first in (0..count).step_by(wave) {
        let last = count.min(first + wave);
        if last - first == 1 {
            found.push(one(first));
        } else {
            found.par_extend((first..last).into_par_iter().map(one));
        }
    }
    let mut found = found.into_iter();
    let mut out = Vec::with_capacity(columns.len());
    while let (Some(lower), Some(upper)) = (found.next(), found.next()) {
        out.push([lower?, upper?]);
    }
    Ok(out)
}

/// The log-likelihood, its gradient and an information matrix at one point,
/// over the free coefficients of a profile: what a step of
/// [`venzon_moolgavkar`] needs.
pub(crate) struct Local {
    /// The log-likelihood, or the penalised one.
    pub(crate) value: f64,
    /// Its gradient.
    pub(crate) gradient: Vec<f64>,
    /// The information, row-major, the negative of the Hessian or its
    /// expectation.
    pub(crate) information: Vec<f64>,
}

/// The most Newton steps of one limit before it is left to the search.
const MAX_NEWTON_STEPS: usize = 30;

/// One limit by the method of Venzon and Moolgavkar: Newton's method on the
/// equations $l(\beta) = \text{target}$ and $\partial l / \partial \beta_k = 0$
/// for every free $k$ other than $j$, from the maximum `start`, the limit
/// being $\beta_j$ at the solution. Each step solves the second equations to
/// first order for the other coefficients as linear in the step $\delta$ of
/// $\beta_j$, and the first to second order, a quadratic in $\delta$ whose
/// root on the side searched is taken, at most 8 times `scale` in size. The
/// iteration has converged when $\lvert \delta \rvert$ is at most
/// $10^{-9}$ times `scale`, or at most $10^{-6}$ times `scale` and no smaller
/// than the step before it, where the rounding of $l$ stops its progress.
/// `None` when an
/// evaluation fails, a step has no real root, the iteration crosses to the
/// other side of the estimate or does not converge in
/// [`MAX_NEWTON_STEPS`], for the caller's search to take over.
pub(crate) fn venzon_moolgavkar(
    start: &[f64],
    j: usize,
    target: f64,
    upward: bool,
    scale: f64,
    mut local: impl FnMut(&[f64]) -> Option<Local>,
) -> Option<f64> {
    let k = start.len();
    let rest: Vec<usize> = (0..k).filter(|&a| a != j).collect();
    let m = rest.len();
    let estimate = start[j];
    let mut x = start.to_vec();
    let mut previous = f64::INFINITY;
    for _ in 0..MAX_NEWTON_STEPS {
        let Local {
            value,
            gradient: u,
            information: i,
        } = local(&x)?;
        // I_rr v = U_r and I_rr w = -I_rj.
        let mut sub = vec![0.0; m * m];
        for (a, &ra) in rest.iter().enumerate() {
            for (b, &rb) in rest.iter().enumerate() {
                sub[a * m + b] = i[ra * k + rb];
            }
        }
        let (v, w) = if m == 0 {
            (Vec::new(), Vec::new())
        } else {
            cholesky_lower_in_place(&mut sub, m, Pivot::Strict)?;
            let mut v: Vec<f64> = rest.iter().map(|&r| u[r]).collect();
            cholesky_solve(&sub, m, &mut v).ok()?;
            let mut w: Vec<f64> = rest.iter().map(|&r| -i[r * k + j]).collect();
            cholesky_solve(&sub, m, &mut w).ok()?;
            (v, w)
        };
        let mut a = -i[j * k + j];
        let mut b = u[j];
        let mut c = value - target;
        for (t, &r) in rest.iter().enumerate() {
            a -= i[j * k + r] * w[t];
            b -= i[j * k + r] * v[t];
            c += 0.5 * u[r] * v[t];
        }
        let discriminant = b * b - 2.0 * a * c;
        if !(a < 0.0 && discriminant >= 0.0) {
            return None;
        }
        let root = discriminant.sqrt();
        let step = if upward {
            (-b - root) / a
        } else {
            (-b + root) / a
        }
        .clamp(-8.0 * scale, 8.0 * scale);
        x[j] += step;
        for (t, &r) in rest.iter().enumerate() {
            x[r] += v[t] + w[t] * step;
        }
        if !x.iter().all(|v| v.is_finite()) || (x[j] > estimate) != upward {
            return None;
        }
        let size = step.abs();
        if size <= 1e-9 * scale || (size <= 1e-6 * scale && size >= previous) {
            return Some(x[j]);
        }
        previous = size;
    }
    None
}

/// The scaled log-likelihood $-D(\beta) / (2\phi)$ of `data` under `model`, its
/// gradient and its expected information, over the columns `kept`, the
/// others held at 0. The terms of each row are formed in parallel; the
/// deviance is added in row order and the gradient and information in
/// fixed blocks of rows, so the result does not depend on the number of
/// threads.
fn glm_local(
    model: &Glm,
    data: &GlmData<'_>,
    columns: &[&[f64]],
    kept: &[usize],
    dispersion: f64,
    beta: &[f64],
) -> Option<Local> {
    let (family, link) = (*model.get_family(), *model.get_link());
    let (x, y) = (data.x(), data.y());
    let (n, p) = (x.nrows(), x.ncols());
    let mut full = vec![0.0; p];
    for (&j, &b) in kept.iter().zip(beta) {
        full[j] = b;
    }
    let mut eta = vec![0.0; n];
    linear_predictor_into(columns, &full, data.offset(), &mut eta);
    let prior = |i: usize| data.weights().map_or(1.0, |w| w[i]);
    // Per row: the score factor, then the working weight, then the
    // deviance term, written over the linear predictor.
    let mut score = vec![0.0; n];
    let mut weight = vec![0.0; n];
    rows::each2(&mut score, &mut weight, |i, r, w2| {
        let (mu, slope) = link.inverse_and_derivative(eta[i]);
        let w = prior(i);
        (*r, *w2) = if w > 0.0 && slope != 0.0 {
            let variance = family.variance(mu);
            (
                w * (y[i] - mu) * slope / variance,
                w * slope * slope / variance,
            )
        } else {
            (0.0, 0.0)
        };
    });
    rows::each(&mut eta, |i, e| {
        let mu = link.inverse(*e);
        *e = family.deviance(y[i], mu, prior(i));
    });
    let deviance: f64 = eta.iter().copied().sum();
    let gram = weighted_gram(x, &weight).ok()?;
    let gradient = xtv(x, &score);
    let k = kept.len();
    let mut information = vec![0.0; k * k];
    for (a, &ja) in kept.iter().enumerate() {
        for (b, &jb) in kept.iter().enumerate() {
            information[a * k + b] = gram[(ja, jb)] / dispersion;
        }
    }
    let value = -deviance / (2.0 * dispersion);
    let local = Local {
        value,
        gradient: kept
            .iter()
            .map(|&j| gradient[(j, 0)] / dispersion)
            .collect(),
        information,
    };
    (value.is_finite() && local.gradient.iter().all(|g| g.is_finite())).then_some(local)
}

/// Which signs the rows take when deciding whether a coefficient of
/// `model` can go to infinity, if it can at all.
fn unbounded_rows(model: &Glm) -> Option<Rows> {
    match (*model.get_family(), *model.get_link()) {
        (Family::Binomial | Family::QuasiBinomial, Link::Logit | Link::Probit | Link::Cloglog) => {
            Some(Rows::Binomial)
        }
        (Family::Poisson | Family::QuasiPoisson | Family::NegativeBinomial { .. }, Link::Log) => {
            Some(Rows::Count)
        }
        _ => None,
    }
}

impl GlmFit {
    /// The profile likelihood interval of coefficient `column`, as R's
    /// `confint()` on a `glm`, with an infinite limit where the coefficient
    /// can move without bound and the likelihood never falls to the cutoff.
    /// `data` is the engine view of the fit's data; a fit from a table takes
    /// the table and the coefficient's name in
    /// [`profile_interval`](Self::profile_interval). See the
    /// [module documentation](self).
    ///
    /// ```
    /// use epistat_glm::profile::Profile;
    /// use epistat_glm::{Family, Glm, Link, Mat};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let dose = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    /// let y = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0];
    /// let columns: [&[f64]; 1] = [&dose];
    /// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Binomial, Link::Logit).fit_data(&data)?;
    /// let ci = fit.profile_interval_data(&data, 1, &Profile::default())?;
    /// let (lower, upper) = (ci.lower.unwrap(), ci.upper.unwrap());
    /// assert!(lower < fit.estimates()[1].unwrap() && upper > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::OtherData`] when `data` are not the data of the fit,
    /// [`Error::Input`] for a column out of range or a tolerance that is not
    /// positive, [`Error::Aliased`] for an aliased column or one without a
    /// standard error,
    /// [`Error::Unsupported`] for a fit with a ridge or sampling weights,
    /// [`Error::Undefined`] without a dispersion or when the likelihood does
    /// not fall to the cutoff on a side where the coefficient is bounded,
    /// [`Error::NotConverged`] when a constrained fit finds a likelihood
    /// above the fit's, and the errors of the constrained fits.
    pub fn profile_interval_data(
        &self,
        data: &GlmData<'_>,
        column: usize,
        options: &Profile,
    ) -> Result<Interval, Error> {
        self.check_data(data)?;
        let prepared = self.prepare(data, column, options)?;
        let found = self.profile_limits(data, &[prepared])?;
        let [lower, upper] = found[0];
        Ok(Interval::new(Some(lower), Some(upper), options.level))
    }

    /// The profile likelihood intervals of every coefficient, `None` for an
    /// aliased one, as [`GlmFit::profile_interval_data`] gives each. The limits of
    /// all columns and sides are found in parallel, one at a time when the
    /// rows alone give every thread work, and the signed rows that decide
    /// whether a limit is infinite are formed once for all of them.
    ///
    /// # Errors
    ///
    /// As [`GlmFit::profile_interval_data`].
    pub fn profile_intervals_data(
        &self,
        data: &GlmData<'_>,
        options: &Profile,
    ) -> Result<Vec<Option<Interval>>, Error> {
        self.check_data(data)?;
        // The checks of each column in turn, up to the first that fails,
        // whose error follows those of the limits of the columns before it.
        let mut ready = Vec::new();
        let mut failed = None;
        for j in (0..self.coefficients.len()).filter(|&j| self.coefficients[j].is_some()) {
            match self.prepare(data, j, options) {
                Ok(prepared) => ready.push(prepared),
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            }
        }
        let found = self.profile_limits(data, &ready)?;
        if let Some(error) = failed {
            return Err(error);
        }
        let mut out = vec![None; self.coefficients.len()];
        for (c, limits) in ready.iter().zip(found) {
            out[c.column] = Some(Interval::new(
                Some(limits[0]),
                Some(limits[1]),
                options.level,
            ));
        }
        Ok(out)
    }

    /// The lower and upper limits of each column of `ready`, all found in
    /// parallel. A column that a separating direction does not move is
    /// profiled on the rows it does not separate, as the module
    /// documentation describes, unless their fit does not converge.
    fn profile_limits(
        &self,
        data: &GlmData<'_>,
        ready: &[Prepared],
    ) -> Result<Vec<[f64; 2]>, Error> {
        let Some(first) = ready.first() else {
            return Ok(Vec::new());
        };
        let full = first.refit_full(self, data)?;
        // The signed rows of every limit's question whether it is infinite.
        let signed = unbounded_rows(self.spec())
            .map(|rows| Signed::of(data, rows).map(|signed| (rows, signed)))
            .transpose()?;
        let recession = signed.as_ref().and_then(|(rows, signed)| {
            separation::separated_rows(data, *rows, signed)
                .ok()
                .flatten()
        });
        let unseparated = recession
            .as_ref()
            .map(|r| Unseparated::of(data, &r.separated));
        let reduced_data = unseparated.as_ref().and_then(|u| u.data(data).ok());
        let reduced = reduced_data.and_then(|reduced| {
            let fit = first.refit_full(self, &reduced).ok()?;
            fit.converged.then_some((reduced, fit))
        });
        let wave = glm_wave(data.n_rows(), self.coefficients.len());
        limits(ready, wave, |c, upward| {
            // The search starts from a maximum, so Newton's method is tried
            // first, except on rows whose fit has drifted.
            let (base, base_fit, newton) = match (&reduced, &recession) {
                (Some((reduced, fit)), Some(r))
                    if r.direction[c.column] == 0.0 && fit.coefficients[c.column].is_some() =>
                {
                    (reduced, fit, true)
                }
                _ => (data, &full, recession.is_none()),
            };
            let signed = signed.as_ref().map(|(_, signed)| signed);
            c.limit(self, signed, base, base_fit, newton, upward)
        })
    }

    /// The checks of a profile of `column` and what its limits share.
    fn prepare(
        &self,
        data: &GlmData<'_>,
        column: usize,
        options: &Profile,
    ) -> Result<Prepared, Error> {
        let model = self.spec().clone();
        if *model.get_ridge() != 0.0 {
            return Err(Error::Unsupported {
                what: "a profile of a fit with a ridge",
            });
        }
        if data.weight_kind() == WeightKind::Sampling {
            return Err(Error::Unsupported {
                what: "a profile under sampling weights",
            });
        }
        let p = self.coefficients.len();
        if column >= p {
            return Err(epistat_core::InputError::NotBelow {
                what: "column",
                value: column as f64,
                limit: p as f64,
            }
            .into());
        }
        let (Some(_), Some(se)) = (self.coefficients[column], self.standard_errors()[column])
        else {
            return Err(Error::Aliased { column });
        };
        let dispersion = self
            .dispersion
            .ok_or(Error::Undefined("a profile without a dispersion"))?;
        if !(options.tolerance.is_finite() && options.tolerance > 0.0) {
            return Err(epistat_core::InputError::Domain {
                what: "tolerance",
                value: options.tolerance,
                domain: "a finite number above 0",
                row: None,
            }
            .into());
        }
        let refit = model
            .clone()
            .tolerance(options.tolerance)
            .max_iterations((*model.get_max_iterations()).max(100))
            .step_halving(StepHalving::Rising);
        Ok(Prepared {
            column,
            se,
            dispersion,
            cutoff: Normal::STANDARD.quantile(options.level.upper_probability()),
            refit,
        })
    }
}

/// A profile of one column, checked: what its two limits share.
struct Prepared {
    column: usize,
    se: f64,
    dispersion: f64,
    cutoff: f64,
    /// The model of the constrained fits.
    refit: Glm,
}

impl Prepared {
    /// The fit to `data`, the fit's data or its unseparated rows, to the
    /// tolerance of the profile, from the fit's own coefficients. It is the
    /// same for every column.
    fn refit_full(&self, fit: &GlmFit, data: &GlmData<'_>) -> Result<GlmFit, Error> {
        let start: Vec<f64> = fit.coefficients.iter().map(|c| c.unwrap_or(0.0)).collect();
        self.refit.fit_inner(&data.with_start(Some(&start))?)
    }

    /// The lower or upper limit of `fit`, searched on `base`, the data or
    /// their unseparated rows, with `full` the refit to it: infinite when
    /// the data's signed rows `signed` let the coefficient go to infinity,
    /// by Newton's method when `newton` and it converges, and otherwise by
    /// stepping out and ITP.
    fn limit(
        &self,
        fit: &GlmFit,
        signed: Option<&Signed>,
        base: &GlmData<'_>,
        full: &GlmFit,
        newton: bool,
        upward: bool,
    ) -> Result<f64, Error> {
        let (column, cutoff, dispersion) = (self.column, self.cutoff, self.dispersion);
        let p = fit.coefficients.len();
        let estimate = full.coefficients[column].unwrap_or(0.0);
        let unbounded = match signed {
            Some(signed) => separation::unbounded(signed, column, upward)?.unwrap_or(false),
            None => false,
        };
        if unbounded {
            return Ok(if upward {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            });
        }
        let constrained = Constrained::new(base, column);
        let warm: Vec<f64> = (0..p)
            .filter(|&j| j != column)
            .map(|j| full.coefficients[j].unwrap_or(0.0))
            .collect();
        // The scale of the search: the standard error, or for a fit that
        // has drifted along a separating direction, whose standard error
        // has grown without bound, the size of the estimate.
        let scale = self.se.min(1.0 + estimate.abs());
        if newton && let Some(found) = self.newton(base, full, scale, upward) {
            return Ok(found);
        }
        let refit = &self.refit;
        let mut start = warm.clone();
        let z = |b: f64| {
            let signed = |constrained_fit: &GlmFit| -> Result<f64, Error> {
                let scaled = (constrained_fit.deviance - full.deviance) / dispersion;
                if scaled < -BETTER_FIT {
                    return Err(Error::NotConverged {
                        iterations: fit.iterations,
                        column: Some(column),
                    });
                }
                Ok((b - estimate).signum() * scaled.max(0.0).sqrt())
            };
            // From the last constrained fit inside the interval, or from the
            // fit's own coefficients when that start does not converge.
            let mut found = constrained.fit(refit, b, Some(&start))?;
            if !found.converged {
                found = constrained.fit(refit, b, Some(&warm))?;
            }
            // A start far from the constrained optimum can have fitted
            // probabilities of 0 or 1, from which the iteration does not
            // move, and a deviance too large. A fit that places `b` beyond
            // the limit is checked from the family's own start, and the
            // smaller deviance kept; one inside it cannot be wrong that way,
            // since its deviance is at least the profile's.
            if found.converged && signed(&found)?.abs() >= cutoff {
                let fresh = constrained.fit(refit, b, None)?;
                if fresh.converged && fresh.deviance < found.deviance {
                    found = fresh;
                }
            }
            if !found.converged {
                return Err(Error::NotConverged {
                    iterations: found.iterations,
                    column: Some(column),
                });
            }
            let z = signed(&found)?;
            if z.abs() < cutoff {
                start = found
                    .coefficients
                    .iter()
                    .map(|c| c.unwrap_or(0.0))
                    .collect();
            }
            Ok(z)
        };
        limit(
            estimate,
            0.25 * cutoff * scale,
            cutoff,
            1e-8 * scale,
            upward,
            z,
        )
    }
}

impl Prepared {
    /// The limit by [`venzon_moolgavkar`] on `base`, from `full`, the fit to
    /// it, over the columns `full` does not alias. `None` where the method
    /// does not converge.
    fn newton(&self, base: &GlmData<'_>, full: &GlmFit, scale: f64, upward: bool) -> Option<f64> {
        let kept: Vec<usize> = (0..full.coefficients.len())
            .filter(|&j| full.coefficients[j].is_some())
            .collect();
        let j = kept.iter().position(|&k| k == self.column)?;
        let start: Vec<f64> = kept
            .iter()
            .map(|&k| full.coefficients[k].unwrap_or(0.0))
            .collect();
        let x = base.x();
        let copy = contiguous_copy(x);
        let columns = column_slices(x, &copy);
        let local =
            |beta: &[f64]| glm_local(&self.refit, base, &columns, &kept, self.dispersion, beta);
        let maximum = local(&start)?.value;
        let target = maximum - 0.5 * self.cutoff * self.cutoff;
        venzon_moolgavkar(&start, j, target, upward, scale, local)
    }
}

/// The rows of the data that a separating direction does not separate.
struct Unseparated {
    x: Mat<f64>,
    y: Vec<f64>,
    weights: Option<Vec<f64>>,
    offset: Option<Vec<f64>>,
}

impl Unseparated {
    /// The rows of `data` that `separated` does not mark, in order.
    fn of(data: &GlmData<'_>, separated: &[bool]) -> Self {
        let x = data.x();
        let rows: Vec<usize> = (0..x.nrows()).filter(|&i| !separated[i]).collect();
        let pick = |v: &[f64]| rows.iter().map(|&i| v[i]).collect::<Vec<f64>>();
        Self {
            x: Mat::from_fn(rows.len(), x.ncols(), |i, j| x[(rows[i], j)]),
            y: pick(data.y()),
            weights: data.weights().map(pick),
            offset: data.offset().map(pick),
        }
    }

    /// The view of these rows, with the weights of the kind of `data`.
    fn data(&self, data: &GlmData<'_>) -> Result<GlmData<'_>, Error> {
        let mut builder = GlmData::builder(self.x.as_ref(), &self.y);
        if let Some(offset) = &self.offset {
            builder = builder.offset(offset);
        }
        if let Some(w) = &self.weights {
            builder = builder.weights(CaseWeights::of_kind(w, data.weight_kind())?);
        }
        builder.build()
    }
}

/// The fits of `data` with coefficient `column` held at a value: the column
/// is moved into the offset, and the other columns are fitted.
struct Constrained<'a> {
    data: GlmData<'a>,
    /// The design without `column`.
    reduced: Mat<f64>,
    /// The column held.
    held: Vec<f64>,
    /// The offset of the data, 0 without one.
    offset: Vec<f64>,
}

impl<'a> Constrained<'a> {
    fn new(data: &GlmData<'a>, column: usize) -> Self {
        let x = data.x();
        let (n, p) = (x.nrows(), x.ncols());
        let others: Vec<usize> = (0..p).filter(|&j| j != column).collect();
        let reduced = Mat::from_fn(n, others.len(), |i, a| x[(i, others[a])]);
        let held = (0..n).map(|i| x[(i, column)]).collect();
        let offset = data.offset().map_or_else(|| vec![0.0; n], <[f64]>::to_vec);
        Self {
            data: *data,
            reduced,
            held,
            offset,
        }
    }

    /// The fit with the held coefficient at `b`, from `start`, or from the
    /// family's own start without one.
    fn fit(&self, model: &Glm, b: f64, start: Option<&[f64]>) -> Result<GlmFit, Error> {
        let offset: Vec<f64> = self
            .offset
            .iter()
            .zip(&self.held)
            .map(|(o, x)| o + b * x)
            .collect();
        let mut builder = GlmData::builder(self.reduced.as_ref(), self.data.y()).offset(&offset);
        if let Some(start) = start {
            builder = builder.start(start);
        }
        if let Some(w) = self.data.weights() {
            builder = builder.weights(CaseWeights::of_kind(w, self.data.weight_kind())?);
        }
        model.fit_inner(&builder.build()?)
    }
}
