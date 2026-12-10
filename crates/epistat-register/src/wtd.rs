//! The parametric waiting time distribution and the duration of a
//! prescription.
//!
//! The waiting time distribution (WTD) of Hallas et al. \[1\] is the
//! distribution, over the persons who redeem a drug in an observation window,
//! of the time from the start of the window to their first redemption in it.
//! Prevalent users, who were in treatment when the window opened, give short
//! times; incident users, who start during the window, give times spread
//! evenly over it. The reverse WTD of Pottegård and Hallas \[2\] is the time
//! from the last redemption in the window to its end, and has the same form.
//! Støvring et al. \[3\] fit a parametric two-component model to it by maximum
//! likelihood and read off the duration of a prescription as a percentile of
//! the inter-arrival distribution: the time within which a share $k$ of
//! prevalent users redeem their next prescription. This module does that.
//!
//! # Model
//!
//! For a stationary renewal process with inter-arrival distribution $F$ and
//! mean $M$, the time from a random instant to the next redemption, and from
//! the last redemption to a random instant, have the forward recurrence
//! density $g(t) = (1 - F(t)) / M$ \[3\]. With a share $\gamma$ of prevalent
//! users and a uniform density for the incident ones over a window of
//! $\delta$ days, the likelihood of one person with waiting time $t$ is \[3\]
//!
//! $$
//! L(t) = \gamma \thinspace g(t) + \frac{1 - \gamma}{\delta}, \qquad 0 \lt t \le \delta.
//! $$
//!
//! For the two families of the paper, with $\Phi$ the standard normal
//! distribution function and $\Gamma$ the gamma function, the log-normal
//! with log-mean $\mu$ and log-standard deviation $\sigma$ has
//!
//! $$
//! g(t) = \frac{\Phi\bigl(-(\log t - \mu) / \sigma\bigr)}{M}, \qquad M = \exp(\mu + \sigma^2 / 2), \qquad \tau_k = \exp\bigl(\mu + \sigma \thinspace \Phi^{-1}(k)\bigr),
//! $$
//!
//! and the Weibull with shape $\alpha$ and rate $\beta$ has
//!
//! $$
//! g(t) = \frac{\exp\bigl(-(\beta t)^\alpha\bigr)}{M}, \qquad M = \frac{\Gamma(1 + 1/\alpha)}{\beta}, \qquad \tau_k = \frac{\bigl(-\log(1 - k)\bigr)^{1/\alpha}}{\beta},
//! $$
//!
//! where $\tau_k$ is the $k$ percentile of the inter-arrival distribution, the
//! duration. As in the paper, the likelihood does not account for censoring
//! at the end of the window: $g$ is not renormalised to $(0, \delta]$, which
//! is close to exact when $\delta$ is several times the mean $M$.
//!
//! # Estimand and variance
//!
//! The estimands are the share of prevalent users $\gamma$, the parameters of
//! the inter-arrival distribution, $(\mu, \sigma)$ or $(\alpha, \beta)$, and
//! from them the mean inter-arrival time $M$ and the duration $\tau_k$
//! \[3\]. They are estimated by maximum likelihood from the waiting times
//! $t_1, \dots, t_n$ of the $n$ persons, each person one independent
//! observation:
//!
//! $$
//! (\hat\gamma, \hat\mu, \hat\sigma) = \arg\max \sum_{i=1}^{n} \log L(t_i),
//! $$
//!
//! and likewise for the Weibull. $\hat M$ and $\hat\tau_k$ are the plug-in
//! values. No variance is estimated: the fit computes no information matrix,
//! so the standard errors of the parameters and of $\hat\tau_k$ are not
//! available, and the coefficient table leaves them empty.
//!
//! # Algorithm
//!
//! The parameters are estimated on the scale the paper uses,
//! $\operatorname{logit}\gamma$ with $\mu$ and $\log\sigma$ or with
//! $\log\alpha$ and $\log\beta$, by BFGS from `epistat-optim` on the mean
//! negative log-likelihood $-\frac{1}{n} \sum_i \ell(t_i)$, with
//! $\ell(t) = \log L(t)$, and its analytic gradient. With
//! $D = \gamma g + (1 - \gamma) / \delta$, $c = \exp(-\mu - \sigma^2 / 2)$,
//! $z = (\log t - \mu) / \sigma$, $\phi$ the normal density and $\psi$ the
//! digamma function,
//!
//! $$
//! \begin{aligned}
//! \frac{\partial \ell}{\partial \operatorname{logit}\gamma} &= \gamma (1 - \gamma) (g - 1 / \delta) / D, \cr
//! \frac{\partial \ell}{\partial \mu} &= \gamma \bigl(c \thinspace \phi(z) / \sigma - g\bigr) / D, \cr
//! \frac{\partial \ell}{\partial \log\sigma} &= \gamma \bigl(c \thinspace \phi(z) \thinspace z - \sigma^2 g\bigr) / D, \cr
//! \frac{\partial \ell}{\partial \log\alpha} &= \gamma \thinspace g \bigl(\psi(1 + 1/\alpha) / \alpha - \alpha (\beta t)^\alpha \log(\beta t)\bigr) / D, \cr
//! \frac{\partial \ell}{\partial \log\beta} &= \gamma \thinspace g \bigl(1 - \alpha (\beta t)^\alpha\bigr) / D.
//! \end{aligned}
//! $$
//!
//! The start is $\gamma = 1/2$, and for the log-normal the mean and standard
//! deviation of $\log t$, the standard deviation with divisor $n$ and its
//! square at least $10^{-4}$; for the Weibull $\alpha = 1$ and
//! $\beta = 1 / \bar t$. BFGS ends where the cost stops changing in its last
//! bits, which can leave a gradient of about $10^{-8}$. Up to 20 Newton steps
//! follow, with the Hessian from central differences of the analytic
//! gradient, and a step is kept only when it lowers the gradient norm. The
//! fit is converged when BFGS says so or the final gradient norm is below
//! $10^{-10}$.
//! The fit is serial and its result depends only on the times.
//!
//! [`Wtd`] reads the dispensings of a table, and
//! [`engine::waiting_times`] turns dispensing
//! days in CSR layout into times. A dispensing on day $d$
//! of a window of days $[\text{start}, \text{end})$ is at the middle of its
//! day, so the forward time is $d - \text{start} + 1/2$ and the reverse time
//! $\text{end} - d - 1/2$, both in $(0, \delta)$ with
//! $\delta = \text{end} - \text{start}$. The middle of the day keeps a
//! dispensing on the first day away from $t = 0$, where $\log t$ is
//! undefined.
//!
//! # Not covered
//!
//! Standard errors of the estimates and of the duration are not computed,
//! and neither are the variants with covariates or with censoring at the end
//! of the window. The non-parametric WTD, the histogram of the times, is the
//! caller's to draw.
//!
//! # References
//!
//! 1. Hallas J, Gaist D, Bjerrum L. The waiting time distribution as a
//!    graphical approach to epidemiologic measures of drug utilization.
//!    Epidemiology. 1997;8(6):666-70.
//! 2. Pottegård A, Hallas J. Assigning exposure duration to single
//!    prescriptions by use of the waiting time distribution.
//!    Pharmacoepidemiol Drug Saf. 2013;22(8):803-9.
//! 3. Støvring H, Pottegård A, Hallas J. Determining prescription durations
//!    based on the parametric waiting time distribution. Pharmacoepidemiol
//!    Drug Saf. 2016;25(12):1451-9.

use core::fmt;

use epistat_optim::bfgs::Bfgs;
use epistat_stats::dist::{gamma, normal};

use crate::Error;
use crate::error::{ORIGIN, length, row_count};
use epistat_core::{
    Acceptances, Coefficients, Col, Covariance, DateCol, Day, Diagnostics, EffectScale, Estimate,
    Estimator, FitError, FitPolicy, Fitted, Glance, InputError, Level, Missing, Table, Term, Tidy,
    VarianceKind,
};
use epistat_kernels::math;

/// The family of the inter-arrival distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum WtdFamily {
    /// Log-normal with log-mean $\mu$ and log-standard deviation $\sigma$.
    LogNormal,
    /// Weibull with shape $\alpha$ and rate $\beta$.
    Weibull,
}

impl WtdFamily {
    const fn name(self) -> &'static str {
        match self {
            Self::LogNormal => "log-normal",
            Self::Weibull => "Weibull",
        }
    }
}

/// Which waiting time a [`Wtd`] reads from a person's dispensings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum WaitingTime {
    /// From the start of the window to the first dispensing in it, the WTD
    /// of Hallas et al.
    Forward,
    /// From the last dispensing in the window to its end, the reverse WTD of
    /// Pottegård and Hallas.
    Reverse,
}

epistat_core::spec! {
    /// The parametric waiting time distribution of Støvring et al., fitted
    /// to the dispensings of a table in the window of days `[start, end)`.
    ///
    /// Each row is a dispensing. With an `id` column the rows of one person
    /// give one waiting time; without it each row is a person, as in a table
    /// that holds each person's first dispensing. Persons with no dispensing
    /// in the window give no time.
    ///
    /// ```
    /// use epistat_core::{Day, Fitted, Table, Tidy};
    /// use epistat_register::wtd::{Wtd, WtdFamily};
    ///
    /// let start = Day::civil(2019, 1, 1)?;
    /// let end = Day::civil(2020, 1, 1)?;
    /// let days: Vec<i64> = (0..200)
    ///     .map(|i| start.unix_days() + i64::from(i % 50) * 7)
    ///     .collect();
    /// let dispensings = Table::builder().unix_days("day", days).build()?;
    /// let fit = Wtd::new(WtdFamily::LogNormal, start, end).fit(&dispensings)?;
    /// let table = fit.tidy()?;
    /// assert_eq!(table.names().collect::<Vec<_>>(), ["logit(prevalent)", "mu", "log(sigma)"]);
    /// assert_eq!(fit.glance().n, 200);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Wtd {
        required {
            /// The family of the inter-arrival distribution.
            family / get_family: WtdFamily, r _;
            /// The first day of the observation window.
            start / get_start: Day, r "start";
            /// The first day after the observation window.
            end / get_end: Day, r "end";
        }
        optional {
            /// The column of the day of each dispensing.
            day / get_day: String as into = String::from("day"), r _;
            /// Which waiting time is read: from the start of the window to
            /// the first dispensing, or from the last dispensing to the end.
            direction / get_direction: WaitingTime = WaitingTime::Forward, r _;
            /// The level of the fit's intervals.
            level / get_level: Level = Level::P95, r _;
            /// What the fit accepts of a likelihood search that did not
            /// converge.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What is done with a row whose id or day is null.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the person, a `u32` code; without it each row is
            /// one person.
            id / get_id: String as into, r _;
        }
    }
}

impl Wtd {
    /// The width $\delta = \text{end} - \text{start}$ of the window, in days.
    const fn window_days(&self) -> i64 {
        self.end.unix_days() - self.start.unix_days()
    }

    /// The fit to the dispensings of `data`.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a missing column, one
    /// of the wrong kind, a null id or day under [`Missing::Error`] and a
    /// window that is empty or inverted; and the errors of
    /// [`engine::fit_waiting_times`].
    /// [`FitError::Refused`], with the fit inside, when the likelihood
    /// search did not converge and the policy does not accept it.
    pub fn fit(&self, data: &Table<'_>) -> Result<WtdFit, FitError<WtdFit, Error>> {
        let (times, dropped) = self.times(data)?;
        fit_times(self, &times, dropped)
    }

    /// The waiting time of each person of `data`, in the order of the
    /// person codes, and the number of rows left out for a null.
    fn times(&self, data: &Table<'_>) -> Result<(Vec<f64>, usize), Error> {
        let day = data.date(self.get_day())?;
        let n = day.len();
        let id = match self.get_id() {
            Some(name) => {
                let col = data.u32(name)?;
                length("id", n, col.len())?;
                Some(col)
            }
            None => None,
        };
        row_count("day", n)?;
        let mut rows: Vec<(u32, Day)> = Vec::with_capacity(n);
        let mut dropped = 0;
        for row in 0..n {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the row count is checked to fit a u32"
            )]
            let person = id.map_or(Some(row as u32), |col| col.get(row));
            match (person, day.day(row)) {
                (Some(person), Some(day)) => rows.push((person, day)),
                _ if self.missing.accepts() => dropped += 1,
                (None, _) => {
                    return Err(InputError::Missing {
                        role: "id",
                        name: self.get_id().cloned().unwrap_or_default(),
                        row,
                    }
                    .into());
                }
                (Some(_), None) => {
                    return Err(InputError::Missing {
                        role: "day",
                        name: self.get_day().clone(),
                        row,
                    }
                    .into());
                }
            }
        }
        rows.sort_unstable();
        let mut person_offsets = vec![0_usize];
        for at in 1..rows.len() {
            if rows[at].0 != rows[at - 1].0 {
                person_offsets.push(at);
            }
        }
        if !rows.is_empty() {
            person_offsets.push(rows.len());
        }
        let days = DateCol::of_days(rows.iter().map(|&(_, day)| day).collect::<Vec<_>>());
        let times =
            engine::waiting_times(&person_offsets, &days, self.start, self.end, self.direction)?;
        Ok((times, dropped))
    }
}

impl Estimator for Wtd {
    type Fit = WtdFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<WtdFit, FitError<WtdFit, Error>> {
        Self::fit(self, data)
    }

    /// Refused: a row of the table is a dispensing and the unit of the fit
    /// is a person, so counting rows again does not resample persons.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<WtdFit, FitError<WtdFit, Error>> {
        Err(FitError::Failed(Error::Unsupported {
            what: "refitting a waiting time distribution on resampled dispensings",
        }))
    }
}

/// A fitted parametric WTD.
#[derive(Clone, Debug, PartialEq)]
pub struct WtdFit {
    spec: Wtd,
    prevalent: f64,
    parameters: (f64, f64),
    mean_interarrival: f64,
    log_likelihood: f64,
    n: usize,
    estimation_scale: [f64; 3],
    gradient: [f64; 3],
    diagnostics: Diagnostics,
}

impl WtdFit {
    /// The specification the fit was made by.
    #[must_use]
    pub const fn spec(&self) -> &Wtd {
        &self.spec
    }

    /// The family of the inter-arrival distribution.
    #[must_use]
    pub const fn family(&self) -> WtdFamily {
        self.spec.family
    }

    /// The share of prevalent users, $\gamma$.
    #[must_use]
    pub const fn prevalent(&self) -> f64 {
        self.prevalent
    }

    /// $(\mu, \sigma)$ for the log-normal, $(\alpha, \beta)$ for the Weibull.
    #[must_use]
    pub const fn parameters(&self) -> (f64, f64) {
        self.parameters
    }

    /// The mean inter-arrival time $M$, in days.
    #[must_use]
    pub const fn mean_interarrival(&self) -> f64 {
        self.mean_interarrival
    }

    /// The maximised log-likelihood.
    #[must_use]
    pub const fn log_likelihood(&self) -> f64 {
        self.log_likelihood
    }

    /// The number of waiting times.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The window width $\delta$, in days.
    #[must_use]
    pub const fn window_days(&self) -> i64 {
        self.spec.window_days()
    }

    /// The parameters on the scale of estimation: $\operatorname{logit}\gamma$
    /// and then $\mu, \log\sigma$ or $\log\alpha, \log\beta$.
    #[must_use]
    pub const fn estimation_scale(&self) -> [f64; 3] {
        self.estimation_scale
    }

    /// The gradient of the mean negative log-likelihood at the estimate, on
    /// the scale of estimation.
    #[must_use]
    pub const fn gradient(&self) -> [f64; 3] {
        self.gradient
    }

    /// The duration of a prescription: the $k$ percentile $\tau_k$ of the
    /// inter-arrival distribution, the time within which a share $k$ of
    /// prevalent users redeem again. Støvring et al. use $k = 0.8$. [`None`]
    /// unless $0 \lt k \lt 1$.
    #[must_use]
    pub fn duration(&self, k: f64) -> Option<f64> {
        if !(k > 0.0 && k < 1.0) {
            return None;
        }
        let (a, b) = self.parameters;
        Some(match self.spec.family {
            WtdFamily::LogNormal => math::exp(a + b * normal::quantile(k)),
            WtdFamily::Weibull => math::pow(-math::ln(1.0 - k), 1.0 / a) / b,
        })
    }

    /// The forward recurrence density $g(t)$ of the prevalent users.
    #[must_use]
    pub fn recurrence_density(&self, t: f64) -> f64 {
        let (a, b) = self.parameters;
        density(self.spec.family, a, b, t).0
    }

    const fn names(&self) -> [&'static str; 3] {
        match self.spec.family {
            WtdFamily::LogNormal => ["logit(prevalent)", "mu", "log(sigma)"],
            WtdFamily::Weibull => ["logit(prevalent)", "log(alpha)", "log(beta)"],
        }
    }
}

impl fmt::Display for WtdFit {
    /// The family, the window, the share of prevalent users and the mean
    /// inter-arrival time, then the diagnostics.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Parametric waiting time distribution, {} inter-arrival times, \
             window of {} days, n = {}",
            self.spec.family.name(),
            self.spec.window_days(),
            self.n
        )?;
        write!(
            f,
            "prevalent share {:.4}; mean inter-arrival time {:.4} days; log-likelihood {:.4}",
            self.prevalent, self.mean_interarrival, self.log_likelihood
        )?;
        let diagnostics = self.diagnostics.to_string();
        if !diagnostics.is_empty() {
            write!(f, "\n{diagnostics}")?;
        }
        Ok(())
    }
}

impl Fitted for WtdFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n, self.n)
            .with_log_likelihood(Some(self.log_likelihood), None)
            .with_information(Some(2.0 * 3.0 - 2.0 * self.log_likelihood), None)
            .with_iterations(self.diagnostics.convergence().map(|c| c.iterations))
    }

    /// One row per parameter on the scale of estimation: `term` and
    /// `estimate`.
    fn to_table(&self) -> Table<'static> {
        let terms: Vec<String> = self.names().iter().map(|&n| n.to_owned()).collect();
        Table::builder()
            .col("term", terms)
            .col("estimate", Col::from_vec(self.estimation_scale.to_vec()))
            .build()
            .expect("two columns of three rows with distinct names")
    }
}

/// The coefficient table of the fit on the scale of estimation,
/// `logit(prevalent)` and then `mu` and `log(sigma)` or `log(alpha)` and
/// `log(beta)`.
///
/// The fit computes no information matrix, so every standard error, interval
/// and p-value is `None`, whichever variance is asked for; the table names
/// the estimates and the glance reports the fit.
impl Tidy for WtdFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let terms = self
            .names()
            .iter()
            .zip(self.estimation_scale)
            .map(|(&name, b)| Term::new(name, Some(Estimate::point(b)), None))
            .collect();
        Ok(Coefficients::new(
            terms,
            Covariance::new(3, vec![None; 9])?,
            level,
            variance,
            EffectScale::Identity,
        )?)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.spec.level
    }
}

/// $g(t)$ and the two derivatives on the log scale that the gradient needs:
/// for the log-normal
/// $(g, \partial g / \partial \mu, \partial g / \partial \log\sigma)$, for the
/// Weibull $(g, \partial g / \partial \log\alpha, \partial g / \partial \log\beta)$.
fn density(family: WtdFamily, a: f64, b: f64, t: f64) -> (f64, f64, f64) {
    match family {
        WtdFamily::LogNormal => {
            let (mu, sigma) = (a, b);
            let c = math::exp(-mu - 0.5 * sigma * sigma);
            let z = (math::ln(t) - mu) / sigma;
            let g = c * normal::cdf(-z);
            let pz = normal::pdf(z);
            (g, c * pz / sigma - g, c * pz * z - sigma * sigma * g)
        }
        WtdFamily::Weibull => {
            let (alpha, beta) = (a, b);
            let bt = beta * t;
            let power = math::pow(bt, alpha);
            let g = beta * math::exp(-gamma::ln_gamma(1.0 + 1.0 / alpha) - power);
            let d_alpha =
                g * (gamma::digamma(1.0 + 1.0 / alpha) / alpha - alpha * power * math::ln(bt));
            let d_beta = g * (1.0 - alpha * power);
            (g, d_alpha, d_beta)
        }
    }
}

/// The natural parameters from the scale of estimation.
fn natural(family: WtdFamily, x: &[f64]) -> (f64, f64, f64) {
    let prevalent = epistat_stats::logistic::expit(x[0]);
    match family {
        WtdFamily::LogNormal => (prevalent, x[1], math::exp(x[2])),
        WtdFamily::Weibull => (prevalent, math::exp(x[1]), math::exp(x[2])),
    }
}

/// The mean negative log-likelihood and its gradient on the scale of
/// estimation, summed in the order of the times.
fn objective(family: WtdFamily, times: &[f64], delta: f64, x: &[f64]) -> (f64, Vec<f64>) {
    let (prevalent, a, b) = natural(family, x);
    let uniform = 1.0 / delta;
    let mut value = 0.0;
    let mut grad = [0.0; 3];
    for &t in times {
        let (g, d1, d2) = density(family, a, b, t);
        let mix = prevalent * g + (1.0 - prevalent) * uniform;
        value -= math::ln(mix);
        grad[0] -= prevalent * (1.0 - prevalent) * (g - uniform) / mix;
        grad[1] -= prevalent * d1 / mix;
        grad[2] -= prevalent * d2 / mix;
    }
    #[expect(clippy::cast_precision_loss, reason = "a count of persons")]
    let n = times.len() as f64;
    (value / n, grad.iter().map(|v| v / n).collect())
}

/// [`engine::fit_waiting_times`] with `dropped` rows left out for a null.
fn fit_times(spec: &Wtd, times: &[f64], dropped: usize) -> Result<WtdFit, FitError<WtdFit, Error>> {
    let family = spec.family;
    #[expect(
        clippy::cast_precision_loss,
        reason = "days of register data are far below 2^53"
    )]
    let (window_days, start, end) = (
        spec.window_days() as f64,
        spec.start.unix_days() as f64,
        spec.end.unix_days() as f64,
    );
    if spec.window_days() <= 0 {
        return Err(Error::from(InputError::NotBelow {
            what: "start",
            value: start,
            limit: end,
        })
        .into());
    }
    if times.len() < 3 {
        return Err(Error::TooFew {
            what: "times",
            needed: 3,
            found: times.len(),
        }
        .into());
    }
    if let Some(i) = times.iter().position(|&t| !(t > 0.0 && t <= window_days)) {
        return Err(Error::from(if times[i].is_finite() {
            InputError::Domain {
                what: "times",
                value: times[i],
                domain: "(0, window_days]",
                row: Some(i),
            }
        } else {
            InputError::NotFinite {
                what: "times",
                row: i,
                column: None,
            }
        })
        .into());
    }
    #[expect(clippy::cast_precision_loss, reason = "a count of persons")]
    let n = times.len() as f64;
    let start = match family {
        WtdFamily::LogNormal => {
            let mut logs = vec![0.0; times.len()];
            math::ln_into(times, &mut logs);
            let mean = logs.iter().sum::<f64>() / n;
            let var = logs.iter().map(|l| (l - mean) * (l - mean)).sum::<f64>() / n;
            [0.0, mean, 0.5 * math::ln(var.max(1e-4))]
        }
        WtdFamily::Weibull => {
            let mean = times.iter().sum::<f64>() / n;
            [0.0, 0.0, -math::ln(mean)]
        }
    };
    let gradient_tolerance = 1e-10;
    // Stop on a step that leaves the cost unchanged, and refuse any step
    // that raises it; the gradient tolerance decides convergence. A
    // search that stops short is polished below and judged by its final
    // gradient, so the search itself accepts stopping early.
    let bfgs = Bfgs::new()
        .max_iterations(500_usize)
        .gradient_tolerance(gradient_tolerance)
        .cost_tolerance(f64::MIN_POSITIVE)
        .policy(FitPolicy::strict().accept_non_convergence());
    let minimum = bfgs
        .minimise(&start, |x| objective(family, times, window_days, x), None)
        .map_err(|e| FitError::Failed(Error::from(e)))?;
    let (x, gradient) = polish(family, times, window_days, &minimum.x, &minimum.gradient);
    let converged = minimum.converged() || norm(&gradient) < gradient_tolerance;
    let (prevalent, a, b) = natural(family, &x);
    let mean_interarrival = match family {
        WtdFamily::LogNormal => math::exp(a + 0.5 * b * b),
        WtdFamily::Weibull => math::exp(gamma::ln_gamma(1.0 + 1.0 / a)) / b,
    };
    let diagnostics = Diagnostics::new(
        Acceptances::none()
            .with_policy(spec.policy)
            .with_missing(spec.missing),
    )
    .with_convergence(converged, minimum.iterations)
    .with_rows_dropped(dropped);
    FitError::check(
        WtdFit {
            spec: spec.clone(),
            prevalent,
            parameters: (a, b),
            mean_interarrival,
            log_likelihood: -minimum.value * n,
            n: times.len(),
            estimation_scale: [x[0], x[1], x[2]],
            gradient,
            diagnostics,
        },
        ORIGIN,
    )
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|g| g * g).sum::<f64>().sqrt()
}

/// Newton steps from the BFGS point, with the Hessian from central
/// differences of the analytic gradient, each kept only when it lowers the
/// gradient norm.
fn polish(
    family: WtdFamily,
    times: &[f64],
    delta: f64,
    x0: &[f64],
    g0: &[f64],
) -> ([f64; 3], [f64; 3]) {
    let grad = |x: &[f64; 3]| -> [f64; 3] {
        let g = objective(family, times, delta, x).1;
        [g[0], g[1], g[2]]
    };
    let mut x = [x0[0], x0[1], x0[2]];
    let mut g = [g0[0], g0[1], g0[2]];
    for _ in 0..20 {
        let mut h = [[0.0; 3]; 3];
        for j in 0..3 {
            let step = 1e-5 * x[j].abs().max(1.0);
            let (mut up, mut down) = (x, x);
            up[j] += step;
            down[j] -= step;
            let (gu, gd) = (grad(&up), grad(&down));
            for i in 0..3 {
                h[i][j] = (gu[i] - gd[i]) / (2.0 * step);
            }
        }
        // Symmetrise, then solve h d = g by Cramer's rule.
        for i in 0..3 {
            for j in 0..i {
                let m = f64::midpoint(h[i][j], h[j][i]);
                h[i][j] = m;
                h[j][i] = m;
            }
        }
        let det = |m: &[[f64; 3]; 3]| {
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        };
        let d0 = det(&h);
        if !(d0.is_finite() && d0 != 0.0) {
            break;
        }
        let mut next = x;
        for j in 0..3 {
            let mut m = h;
            for (i, row) in m.iter_mut().enumerate() {
                row[j] = g[i];
            }
            next[j] = x[j] - det(&m) / d0;
        }
        let gn = grad(&next);
        if norm(&gn).partial_cmp(&norm(&g)) != Some(std::cmp::Ordering::Less) {
            break;
        }
        x = next;
        g = gn;
    }
    (x, g)
}

/// The engine forms, public in [`crate::engine`].
pub(crate) mod engine {
    use super::{Error, FitError, WaitingTime, Wtd, WtdFit, fit_times};
    use crate::dates;
    use crate::error::csr;
    use epistat_core::{DateCol, Day, InputError};

    /// The parametric WTD of `wtd`'s family fitted to waiting times in
    /// $(0, \delta]$, where $\delta = \text{end} - \text{start}$ is the width
    /// of `wtd`'s window in days. The columns, the direction and `missing` of
    /// `wtd` are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::TooFew`] when there are fewer than
    /// three times, with [`Error::Input`] when the window is empty or inverted
    /// or a time is outside $(0, \delta]$ (with its row), and with
    /// [`Error::Optim`] when the optimiser cannot start.
    /// [`FitError::Refused`], with the fit inside, when the likelihood search
    /// did not converge and the policy does not accept it.
    pub fn fit_waiting_times(wtd: &Wtd, times: &[f64]) -> Result<WtdFit, FitError<WtdFit, Error>> {
        fit_times(wtd, times, 0)
    }

    /// The waiting time of each person with a dispensing in the window of days
    /// `[window_start, window_end)`, in person order: from the start to the first
    /// dispensing, or from the last dispensing to the end. A dispensing on day
    /// $d$ is at the middle of its day, $d + 1/2$. Persons with no dispensing
    /// in the window give no time.
    ///
    /// `person_offsets` lays out `day` by person, as in
    /// [`crate::engine::Dispensings`]; the days of a person need not be sorted.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the offsets are not a layout over the days, a day
    /// is null, or the window is empty or inverted (`window_start` not before
    /// `window_end`).
    #[expect(
        clippy::cast_precision_loss,
        reason = "day differences of register data are far below 2^53"
    )]
    pub fn waiting_times(
        person_offsets: &[usize],
        day: &DateCol<'_>,
        window_start: Day,
        window_end: Day,
        direction: WaitingTime,
    ) -> Result<Vec<f64>, Error> {
        let day = dates::required("day", day)?;
        let day = day.values();
        csr("person_offsets", person_offsets, day.len())?;
        let (window_start, window_end) = (window_start.unix_days(), window_end.unix_days());
        if window_end <= window_start {
            return Err(InputError::NotBelow {
                what: "window_start",
                value: window_start as f64,
                limit: window_end as f64,
            }
            .into());
        }
        let inside = |d: &&i64| (window_start..window_end).contains(*d);
        Ok(person_offsets
            .windows(2)
            .filter_map(|w| {
                let days = day[w[0]..w[1]].iter().filter(inside);
                match direction {
                    WaitingTime::Forward => days.min().map(|&d| (d - window_start) as f64 + 0.5),
                    WaitingTime::Reverse => days.max().map(|&d| (window_end - d) as f64 - 0.5),
                }
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::engine::{fit_waiting_times, waiting_times};
    use super::*;
    use crate::test_days::*;
    use epistat_kernels::math;

    /// Central differences of the objective, step $h = 10^{-5}$, agree with
    /// the analytic gradient to the truncation error $O(h^2)$ times the third
    /// derivative plus the rounding $\epsilon / h$ times the value, below
    /// $10^{-7}$ for these values of order one.
    #[test]
    fn the_gradient_is_the_derivative_of_the_objective() {
        let times: Vec<f64> = (0..60).map(|i| 0.5 + f64::from(i) * 5.9).collect();
        for family in [WtdFamily::LogNormal, WtdFamily::Weibull] {
            let x = match family {
                WtdFamily::LogNormal => [0.3, 3.5, -0.4],
                WtdFamily::Weibull => [-0.2, 0.4, -4.0],
            };
            let (_, grad) = objective(family, &times, 365.0, &x);
            for j in 0..3 {
                let h = 1e-5;
                let (mut up, mut down) = (x, x);
                up[j] += h;
                down[j] -= h;
                let numeric = (objective(family, &times, 365.0, &up).0
                    - objective(family, &times, 365.0, &down).0)
                    / (2.0 * h);
                assert!(
                    (numeric - grad[j]).abs() < 1e-7,
                    "{family:?} {j}: {numeric} against {}",
                    grad[j]
                );
            }
        }
    }

    #[test]
    fn the_duration_is_the_percentile_of_the_inter_arrival_distribution() {
        // Støvring et al.: a log-normal with mean 90 and SD 30 days has the
        // 80th percentile 112.1 days.
        let sigma2 = math::ln(1.0_f64 + 30.0 * 30.0 / (90.0 * 90.0));
        let mu = math::ln(90.0_f64) - 0.5 * sigma2;
        let fit = WtdFit {
            spec: Wtd::new(WtdFamily::LogNormal, uday(0), uday(365)),
            prevalent: 0.5,
            parameters: (mu, sigma2.sqrt()),
            mean_interarrival: 90.0,
            log_likelihood: 0.0,
            n: 0,
            estimation_scale: [0.0; 3],
            gradient: [0.0; 3],
            diagnostics: Diagnostics::default(),
        };
        // The paper rounds mu and sigma^2 to 4.447 and 0.105 before the
        // percentile; unrounded it is 112.23, which the paper's one decimal
        // and its rounding of sigma^2 by up to 5e-4 (about 0.15 days here)
        // cover.
        assert!((fit.duration(0.8).unwrap() - 112.1).abs() < 0.15);
        assert_eq!(fit.duration(1.0), None);
        // A Weibull of shape 1 is the exponential, whose percentile is
        // -log(1 - k) / beta.
        let exp = WtdFit {
            spec: fit.spec.clone().family(WtdFamily::Weibull),
            parameters: (1.0, 1.0 / 90.0),
            ..fit
        };
        assert!((exp.duration(0.8).unwrap() - 90.0 * math::ln(5.0_f64)).abs() < 1e-9);
    }

    #[test]
    fn waiting_times_take_the_middle_of_the_day() {
        let day = ucol([10, 3, 40, 100, 5]);
        let (start, end) = (uday(0), uday(50));
        let forward = waiting_times(&[0, 3, 4, 5], &day, start, end, WaitingTime::Forward).unwrap();
        assert_eq!(forward, [3.5, 5.5]);
        let reverse = waiting_times(&[0, 3, 4, 5], &day, start, end, WaitingTime::Reverse).unwrap();
        assert_eq!(reverse, [9.5, 44.5]);
        assert!(waiting_times(&[0, 2], &day, start, end, WaitingTime::Forward).is_err());
        assert!(waiting_times(&[0, 5], &day, uday(5), uday(5), WaitingTime::Forward).is_err());
    }

    #[test]
    fn refusals() {
        let ten_days = |family| Wtd::new(family, uday(0), uday(10));
        let log_normal = ten_days(WtdFamily::LogNormal);
        assert!(fit_waiting_times(&log_normal, &[1.0, 2.0]).is_err());
        assert!(fit_waiting_times(&log_normal, &[1.0, 2.0, 11.0]).is_err());
        let weibull = ten_days(WtdFamily::Weibull);
        assert!(fit_waiting_times(&weibull, &[0.0, 2.0, 3.0]).is_err());
        assert!(fit_waiting_times(&weibull, &[1.0, 2.0, f64::NAN]).is_err());
        let empty = Wtd::new(WtdFamily::Weibull, uday(10), uday(10));
        assert!(fit_waiting_times(&empty, &[1.0, 2.0, 3.0]).is_err());
    }
}
