//! Park tests of the variance function of a fitted model.
//!
//! A model for a mean $\mu$ with variance $\operatorname{Var}(Y \mid X) = \kappa \mu^\lambda$
//! has squared raw residuals with $\mathbb{E}[r^2] = \kappa \mu^\lambda$, so
//! $\log \mathbb{E}[r^2] = \log \kappa + \lambda \log \mu$. Both tests
//! estimate $\lambda$ from that line: about 0 for a Gaussian variance, 1 for a
//! Poisson, 2 for a gamma and 3 for an inverse Gaussian variance \[1\].
//!
//! # Modified Park test
//!
//! [`Park`] is the test of Manning and Mullahy \[1\]. With the
//! fitted means $\mu$ and the raw residuals $r = y - \mu$, it fits
//!
//! $$
//! \mathbb{E}[r^2] = \exp(\gamma + \lambda \log \mu)
//! $$
//!
//! by a gamma GLM with a log link, by [`Glm::fit`] with R's defaults, and
//! reports $\lambda$, with the Wald t test of $\lambda$ against [`Park::null`]. It is the fit of R's
//! `glm(r2 ~ log(mu), family = Gamma(link = "log"))`, with the same iteration
//! counts and, to 1e-11, the same coefficients. The residual is on the raw
//! scale of the outcome, not the log scale, which is the point of the
//! modification: the log of a squared residual is a biased estimate of the log
//! of its mean, and the gamma fit with a log link models the mean directly.
//!
//! Optional prior weights, which the original paper does not use, are passed on
//! as the prior weights of the gamma fit, so that the residuals of a weighted
//! model count as the model counted them. The standard error is the
//! model-based one scaled by the Pearson dispersion, as R's `summary.glm`
//! reports it. A row enters when its fitted mean is positive and finite, its
//! weight is positive and its squared residual is positive and finite. R's
//! default stopping rule is on the deviance, so the coefficients are about 1e-7
//! from the root of the likelihood equations. [`Park::model`] takes the
//! controls of the fit for a tighter rule.
//!
//! R starts the gamma fit at the log of the response. Squared residuals spread
//! over orders of magnitude, and from there the first steps can overshoot
//! until the deviance is not finite, where R and the default [`Park`] fail.
//! [`Park::start`] with [`ParkStart::Intercept`] starts instead
//! from the fit without $\log \mu$, the intercept at the log of the weighted mean
//! squared residual and the power at 0, and reaches R's fit from that start.
//!
//! # Classic Park test
//!
//! [`ClassicPark`] is the original test \[2\]: ordinary least squares of
//! $\log r^2$ on $\log \mu$, over the rows with a positive mean and a non-zero residual.
//! Its slope estimates $\lambda$ only when the errors of the log-squared residuals
//! have a mean that does not depend on $\mu$, which holds for a gamma variance
//! and not in general, so it is biased where the modified test is not \[1\]. The
//! standard error is the least-squares one on $n - 2$ degrees of freedom.
//!
//! Both tests read the fitted means and the outcome from the columns their
//! specifications name; [`engine::modified_park_test`] and
//! [`engine::classic_park_test`] take them as slices.
//!
//! [`engine::modified_park_test`]: crate::engine::modified_park_test
//! [`engine::classic_park_test`]: crate::engine::classic_park_test
//!
//! # References
//!
//! 1. Manning WG, Mullahy J. Estimating log models: to transform or not to
//!    transform? J Health Econ. 2001;20(4):461-94.
//!    doi:10.1016/S0167-6296(01)00086-8
//! 2. Park RE. Estimation with heteroscedastic error terms. Econometrica.
//!    1966;34(4):888.
//! 3. R Core Team. Fitting generalized linear models: `glm` and `summary.glm`.
//!    Help pages of the stats package of R.

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{Missing, Table, Test, WeightKind, Weights};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_stats::dist::t;
use epistat_stats::sum::lanes;

use crate::bind::Kept;
use crate::error::{length, weights as check_weights};
use crate::{Error, Family, Glm, GlmData, Link};

/// Where the gamma fit of the modified Park test starts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum ParkStart {
    /// R's start for the gamma family: the linear predictor at the log of the
    /// squared residual. Squared residuals spread over several orders of
    /// magnitude, and from there the first steps can overshoot until the
    /// deviance is not finite, where R stops with an error.
    #[default]
    Response,
    /// The fit without $\log \mu$: the intercept at the log of the weighted mean
    /// squared residual and the power at 0. Every row starts at the same
    /// mean, and the iterations reach the fit on data where they diverge
    /// from [`ParkStart::Response`].
    Intercept,
}

epistat_core::spec! {
    /// The modified Park test of Manning and Mullahy of a fitted model's
    /// variance function; see the [module](self).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_glm::park::Park;
    ///
    /// let data = Table::builder()
    ///     .col("mu", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    ///     .col("cost", &[1.5, 1.2, 4.6, 2.1, 8.9, 3.4, 12.0, 4.1])
    ///     .build()?;
    /// let test = Park::new().fitted("mu").outcome("cost").test(&data)?;
    /// assert!(test.is_some_and(|test| test.power().is_finite()));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Park {
        optional {
            /// The power $\lambda$ under the null hypothesis of the test: 2, the
            /// gamma variance, by default.
            null / get_null: f64 = 2.0, r _;
            /// Where the gamma fit starts.
            start / get_start: ParkStart = ParkStart::Response, r _;
            /// The controls of the gamma fit, such as its tolerance and
            /// iteration limit; its family and link are replaced by the
            /// gamma family and the log link.
            model / get_model: Glm = Glm::new(Family::Gamma, Link::Log), r _;
            /// What a null in a column the test reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the fitted means of the model tested.
            fitted / get_fitted: String as into, r _;
            /// The column of the outcome the model was fitted to.
            outcome / get_outcome: String as into, r _;
            /// The column of the prior weights of the model tested.
            weights / get_weights: Weights as into, r "weights";
        }
    }
}

impl Default for Park {
    fn default() -> Self {
        Self::new()
    }
}

epistat_core::spec! {
    /// The classic Park test, least squares of $\log r^2$ on $\log \mu$; see the
    /// [module](self).
    #[derive(Clone, Debug, PartialEq)]
    pub struct ClassicPark {
        optional {
            /// The power $\lambda$ under the null hypothesis of the test: 2, the
            /// gamma variance, by default.
            null / get_null: f64 = 2.0, r _;
            /// What a null in a column the test reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The column of the fitted means of the model tested.
            fitted / get_fitted: String as into, r _;
            /// The column of the outcome the model was fitted to.
            outcome / get_outcome: String as into, r _;
        }
    }
}

impl Default for ClassicPark {
    fn default() -> Self {
        Self::new()
    }
}

/// The result of [`Park`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParkTest {
    intercept: f64,
    power: f64,
    se: f64,
    rows: usize,
    converged: bool,
    iterations: usize,
    test: Test,
}

impl ParkTest {
    /// The intercept $\gamma$.
    #[must_use]
    pub const fn intercept(&self) -> f64 {
        self.intercept
    }

    /// The estimated power $\lambda$ of the mean in the variance function.
    #[must_use]
    pub const fn power(&self) -> f64 {
        self.power
    }

    /// The model-based standard error of [`power`](Self::power), with the
    /// Pearson dispersion.
    #[must_use]
    pub const fn se(&self) -> f64 {
        self.se
    }

    /// The rows used.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Whether the gamma fit converged within its iteration limit.
    #[must_use]
    pub const fn converged(&self) -> bool {
        self.converged
    }

    /// The IRLS iterations of the gamma fit.
    #[must_use]
    pub const fn iterations(&self) -> usize {
        self.iterations
    }

    /// The Wald t test of the power against [`Park::null`], on the residual
    /// degrees of freedom of the gamma fit, two-sided.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }
}

impl AsRef<Test> for ParkTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for ParkTest {
    /// The power with its standard error, then the test.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "power: {:.4} (se {:.4}), {} rows",
            self.power, self.se, self.rows
        )?;
        write!(f, "{}", self.test)
    }
}

/// The result of [`ClassicPark`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClassicParkTest {
    intercept: f64,
    power: f64,
    se: f64,
    rows: usize,
    test: Test,
}

impl ClassicParkTest {
    /// The intercept of $\log r^2$ on $\log \mu$.
    #[must_use]
    pub const fn intercept(&self) -> f64 {
        self.intercept
    }

    /// The slope, the estimate of the power $\lambda$.
    #[must_use]
    pub const fn power(&self) -> f64 {
        self.power
    }

    /// The least-squares standard error of the slope.
    #[must_use]
    pub const fn se(&self) -> f64 {
        self.se
    }

    /// The rows used.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The t test of the slope against [`ClassicPark::null`], on $n - 2$
    /// degrees of freedom, two-sided.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }
}

impl AsRef<Test> for ClassicParkTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for ClassicParkTest {
    /// The power with its standard error, then the test.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "power: {:.4} (se {:.4}), {} rows",
            self.power, self.se, self.rows
        )?;
        write!(f, "{}", self.test)
    }
}

/// The two-sided t test of `power` against `null` with standard error `se`
/// on `df` degrees of freedom.
fn wald(power: f64, null: f64, se: f64, df: f64) -> Test {
    let statistic = (power - null) / se;
    let p = (statistic.is_finite() && df > 0.0).then(|| t::two_sided_p(statistic, df));
    Test::student_t(Some(statistic), df, p)
}

/// The fitted means and outcome of `data` under `fitted` and `outcome`, and
/// the weights of `weights`, with the rows `missing` keeps.
fn read_columns<T>(
    data: &Table<'_>,
    fitted: Option<&str>,
    outcome: Option<&str>,
    weights: Option<&Weights>,
    missing: Missing,
    call: impl FnOnce(&[f64], &[f64], Option<&[f64]>) -> Result<T, Error>,
) -> Result<T, Error> {
    let fitted = fitted.ok_or(epistat_core::InputError::RoleNotSet { role: "fitted" })?;
    let outcome = outcome.ok_or(epistat_core::InputError::RoleNotSet { role: "outcome" })?;
    let mut columns = vec![fitted, outcome];
    columns.extend(weights.map(Weights::column));
    let kept = Kept::rows(data, &columns, missing, None)?;
    let data = kept.table(data);
    let mu = Role::new("fitted", fitted).numeric(data)?;
    let y = Role::new("outcome", outcome).numeric(data)?;
    let w = weights.map(|weights| weights.read(data)).transpose()?;
    if w.as_ref().is_some_and(|w| w.kind() != WeightKind::Prior) {
        return Err(Error::Unsupported {
            what: "a Park test under frequency or sampling weights",
        });
    }
    call(
        mu.values(),
        y.values(),
        w.as_ref().map(epistat_core::WeightColumn::values),
    )
}

impl Park {
    /// The test of the fitted means in the column [`fitted`](Self::fitted)
    /// against the outcome in [`outcome`](Self::outcome) of `data`.
    ///
    /// `Ok(None)` when fewer than three rows qualify or $\log \mu$ does not vary
    /// among them, which leave the slope undefined.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a role that is not set or a column that is
    /// missing, of the wrong kind or null; [`Error::Unsupported`] for
    /// weights that are not prior weights; and the errors of
    /// [`engine::modified_park_test`](crate::engine::modified_park_test).
    pub fn test(&self, data: &Table<'_>) -> Result<Option<ParkTest>, Error> {
        read_columns(
            data,
            self.fitted.as_deref(),
            self.outcome.as_deref(),
            self.weights.as_ref(),
            self.missing,
            |fitted, outcome, weights| self.test_values(fitted, outcome, weights),
        )
    }

    /// The test of `fitted` against `outcome`; see
    /// [`engine::modified_park_test`](crate::engine::modified_park_test).
    pub(crate) fn test_values(
        &self,
        fitted: &[f64],
        outcome: &[f64],
        weights: Option<&[f64]>,
    ) -> Result<Option<ParkTest>, Error> {
        let (start, controls) = (self.start, self.model.clone());
        let n = fitted.len();
        length("outcome", n, outcome.len())?;
        if let Some(w) = weights {
            length("weights", n, w.len())?;
            check_weights("weights", w)?;
        }
        let rows = usable(fitted, outcome, weights);
        if rows.len() < 3 {
            return Ok(None);
        }
        let design = Mat::from_fn(rows.len(), 2, |i, j| {
            if j == 0 {
                1.0
            } else {
                math::ln(fitted[rows[i]])
            }
        });
        let squared: Vec<f64> = rows
            .iter()
            .map(|&i| {
                let r = outcome[i] - fitted[i];
                r * r
            })
            .collect();
        let prior: Option<Vec<f64>> = weights.map(|w| rows.iter().map(|&i| w[i]).collect());
        let model = controls.family(Family::Gamma).link(Link::Log);
        let coefficients = match start {
            ParkStart::Response => None,
            ParkStart::Intercept => {
                let mean = match &prior {
                    Some(w) => lanes::sum_map2(w, &squared, |w, r| w * r) / lanes::sum(w),
                    None => lanes::sum(&squared) / squared.len() as f64,
                };
                Some([math::ln(mean), 0.0])
            }
        };
        let data = GlmData::from_parts(
            design.as_ref(),
            &squared,
            prior.as_deref(),
            None,
            coefficients.as_ref().map(<[f64; 2]>::as_slice),
        )?;
        let fit = model.fit_inner(&data)?;
        let (Some(intercept), Some(power), Some(Some(se))) = (
            fit.coefficients[0],
            fit.coefficients[1],
            fit.standard_errors().get(1).copied(),
        ) else {
            return Ok(None);
        };
        Ok(Some(ParkTest {
            intercept,
            power,
            se,
            rows: rows.len(),
            converged: fit.converged,
            iterations: fit.iterations,
            test: wald(power, self.null, se, fit.residual_df as f64),
        }))
    }
}

impl ClassicPark {
    /// The test of the fitted means in the column [`fitted`](Self::fitted)
    /// against the outcome in [`outcome`](Self::outcome) of `data`.
    ///
    /// `Ok(None)` when fewer than three rows qualify or $\log \mu$ does not
    /// vary.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a role that is not set or a column that is
    /// missing, of the wrong kind or null.
    pub fn test(&self, data: &Table<'_>) -> Result<Option<ClassicParkTest>, Error> {
        read_columns(
            data,
            self.fitted.as_deref(),
            self.outcome.as_deref(),
            None,
            self.missing,
            |fitted, outcome, _| self.test_values(fitted, outcome),
        )
    }

    /// The test of `fitted` against `outcome`; see
    /// [`engine::classic_park_test`](crate::engine::classic_park_test).
    pub(crate) fn test_values(
        &self,
        fitted: &[f64],
        outcome: &[f64],
    ) -> Result<Option<ClassicParkTest>, Error> {
        length("outcome", fitted.len(), outcome.len())?;
        let rows = usable(fitted, outcome, None);
        if rows.len() < 3 {
            return Ok(None);
        }
        let n = rows.len() as f64;
        let x: Vec<f64> = rows.iter().map(|&i| math::ln(fitted[i])).collect();
        let y: Vec<f64> = rows
            .iter()
            .map(|&i| {
                let r = outcome[i] - fitted[i];
                math::ln(r * r)
            })
            .collect();
        let mean_x = lanes::sum(&x) / n;
        let mean_y = lanes::sum(&y) / n;
        let sxx = lanes::centred_squares(&x, mean_x);
        if sxx <= 0.0 || !sxx.is_finite() {
            return Ok(None);
        }
        let sxy = lanes::sum_map2(&x, &y, |a, b| (a - mean_x) * (b - mean_y));
        let power = sxy / sxx;
        let intercept = mean_y - power * mean_x;
        let rss = lanes::sum_map2(&x, &y, |a, b| {
            let e = b - intercept - power * a;
            e * e
        });
        let se = (rss / (n - 2.0) / sxx).sqrt();
        Ok(Some(ClassicParkTest {
            intercept,
            power,
            se,
            rows: rows.len(),
            test: wald(power, self.null, se, n - 2.0),
        }))
    }
}

/// The rows with a positive finite mean, a positive weight and a positive
/// finite squared residual.
fn usable(fitted: &[f64], outcome: &[f64], weights: Option<&[f64]>) -> Vec<usize> {
    (0..fitted.len())
        .filter(|&i| {
            let r = outcome[i] - fitted[i];
            let squared = r * r;
            fitted[i] > 0.0
                && fitted[i].is_finite()
                && weights.is_none_or(|w| w[i] > 0.0)
                && squared > 0.0
                && squared.is_finite()
        })
        .collect()
}
