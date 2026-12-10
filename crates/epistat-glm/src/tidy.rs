//! Coefficient tables, one-row summaries and sandwich covariances of the
//! fits, through [`epistat_core::Tidy`].
//!
//! Each table is formed by [`epistat_stats::coefficients`] from the fit's
//! coefficients and the covariance asked for, with the fit's column names or
//! `x0`, `x1`, ... The scale of the coefficients follows the link:
//!
//! ```text
//! link    family                                   scale       exp(b)
//! logit   any                                      log odds    odds ratio
//! log     Binomial, QuasiBinomial                  log risk    risk ratio
//! log     Poisson, QuasiPoisson, NegativeBinomial  log rate    rate ratio
//! log     Gaussian, Gamma, Tweedie                 log mean    ratio of means
//! other   any                                      identity    none
//! ```
//!
//! As R's `summary.glm`, a family whose dispersion is estimated refers the
//! statistics to Student's t on the residual degrees of freedom, and the
//! binomial, Poisson and negative binomial families to the standard normal.
//! The model-based covariance is the fit's own. A robust covariance needs the
//! data again, so [`GlmFit::sandwich`] and [`GlmFit::robust_coefficients`] take the
//! fit's table, and their `_data` forms the engine view, and check that
//! they are the data of the fit; the table refers to the normal, as
//! `lmtest::coeftest(fit, vcov = sandwich)` does for a `glm`.
//!
//! [`Fitted::glance`](epistat_core::Fitted::glance) has the deviance, residual degrees of freedom and
//! iterations; [`GlmFit::glance_with`] adds R's `logLik`, `AIC` and `BIC`, which
//! need the response again, for the Gaussian, binomial and Poisson families.
//! The quasi families have no likelihood.

use epistat_core::{Coefficients, EffectScale, Glance, Level, Tidy, VarianceKind, WeightKind};
use epistat_inference::Clusters;
use epistat_kernels::math;
use epistat_stats::dist::{binomial, poisson};
use epistat_stats::likelihood;

use crate::columns::{column_slices, contiguous_copy, linear_predictor_into, rows};
use crate::fit::GlmFit;
use crate::robust::{SandwichType, sandwich_of_finite};
use crate::{
    ElasticNetFit, Error, Family, GeeFit, GlmData, Link, MultinomFit, NegBinFit, OrdinalFit,
};
use epistat_core::Covariance;

/// The scale of the coefficients of `family` under `link`, as the module's
/// table gives it.
pub(crate) const fn effect_scale(family: Family, link: Link) -> EffectScale {
    match link {
        Link::Logit => EffectScale::LogOddsRatio,
        Link::Log => match family {
            Family::Binomial | Family::QuasiBinomial => EffectScale::LogRiskRatio,
            Family::Poisson | Family::QuasiPoisson | Family::NegativeBinomial { .. } => {
                EffectScale::LogRateRatio
            }
            Family::Gaussian | Family::Gamma | Family::Tweedie { .. } => EffectScale::LogMeanRatio,
        },
        Link::Identity | Link::Probit | Link::Cloglog => EffectScale::Identity,
    }
}

impl GlmFit {
    /// The data are those the fit was made from: the same shape, the linear
    /// predictor of the fit's coefficients on the design and the deviance of
    /// its means on the response, each to the bit, which a fit reproduces on
    /// its own data. The predictor and the deviance terms of the rows are
    /// formed in parallel, and the terms added in row order. Gives the
    /// column-major copy of the design that the check reads, empty when the
    /// design is column-major, for a caller that reads its columns again.
    pub(crate) fn check_data(&self, data: &GlmData<'_>) -> Result<Vec<f64>, Error> {
        let (x, y) = (data.x(), data.y());
        crate::error::length("rows of the data", self.fitted.len(), x.nrows())?;
        crate::error::length("columns of the data", self.coefficients.len(), x.ncols())?;
        let beta: Vec<f64> = self.coefficients.iter().map(|c| c.unwrap_or(0.0)).collect();
        let copy = contiguous_copy(x);
        let columns = column_slices(x, &copy);
        let mut terms = vec![0.0; x.nrows()];
        linear_predictor_into(&columns, &beta, data.offset(), &mut terms);
        if !rows::same_bits(&terms, &self.linear_predictor) {
            return Err(Error::OtherData);
        }
        let family = self.family();
        let weights = data.weights();
        rows::each(&mut terms, |i, t| {
            *t = family.deviance(y[i], self.fitted[i], weights.map_or(1.0, |w| w[i]));
        });
        let deviance: f64 = terms.iter().sum();
        if deviance.to_bits() == self.deviance.to_bits() {
            Ok(copy)
        } else {
            Err(Error::OtherData)
        }
    }

    /// The sandwich covariance of the coefficients, from the fit's own model
    /// and its data `data`, with the scores summed within `clusters` first
    /// when given. See [`robust`](crate::robust) for the formulas and the
    /// small-sample forms of `kind`.
    ///
    /// ```
    /// use epistat_glm::{Family, Glm, Link, SandwichType};
    /// use epistat_glm::engine::GlmData;
    /// use epistat_linalg::Mat;
    ///
    /// let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    /// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
    /// let v = fit.sandwich_data(&data, None, SandwichType::Unadjusted)?;
    /// assert!(v.get(1, 1).is_some_and(|v| v > 0.0));
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `data` or `clusters` do not have the fit's rows
    /// and columns, [`Error::OtherData`] when `data` are not the data of the
    /// fit, [`Error::Undefined`] when the fit has no positive dispersion,
    /// [`Error::Unsupported`] for `Hc3` with clusters, and
    /// [`Error::Inference`] when a cluster sum or the sandwich cannot be
    /// formed.
    pub fn sandwich_data(
        &self,
        data: &GlmData<'_>,
        clusters: Option<&Clusters>,
        kind: SandwichType,
    ) -> Result<epistat_core::Covariance, Error> {
        self.check_data(data)?;
        sandwich_of_finite(self.link(), self, data.x(), data.y(), clusters, kind)
    }

    /// The coefficient table with the standard errors of
    /// [`sandwich_data`](Self::sandwich_data), its statistics referred to the standard
    /// normal.
    ///
    /// ```
    /// use epistat_core::Level;
    /// use epistat_glm::{Family, Glm, Link, SandwichType};
    /// use epistat_glm::engine::GlmData;
    /// use epistat_linalg::Mat;
    ///
    /// let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    /// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    /// let data = GlmData::builder(x.as_ref(), &y).names(&["(Intercept)", "t"]).build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
    /// let table = fit.robust_coefficients_data(&data, None, SandwichType::Unadjusted, Level::P95)?;
    /// let ratio = table.exp().expect("log risk ratios");
    /// assert!(ratio.get("t").is_some());
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`sandwich_data`](Self::sandwich_data), and [`Error::Inference`] when the
    /// table cannot be formed.
    pub fn robust_coefficients_data(
        &self,
        data: &GlmData<'_>,
        clusters: Option<&Clusters>,
        kind: SandwichType,
        level: Level,
    ) -> Result<Coefficients, Error> {
        let covariance = self.sandwich_data(data, clusters, kind)?;
        self.table(covariance, level, VarianceKind::Robust, None)
    }

    /// The table of the fit's coefficients with `covariance`.
    pub(crate) fn table(
        &self,
        covariance: epistat_core::Covariance,
        level: Level,
        variance: VarianceKind,
        df: Option<f64>,
    ) -> Result<Coefficients, Error> {
        let table = epistat_stats::coefficients(
            self.names(),
            &self.coefficients,
            covariance,
            level,
            variance,
            effect_scale(self.family(), self.link()),
            df,
        )
        .map_err(Error::Table)?;
        match &self.coding {
            Some(coding) => Ok(table.with_groups(coding.groups())?),
            None => Ok(table),
        }
    }

    /// The summary of [`Fitted::glance`](epistat_core::Fitted::glance) with the log likelihood, AIC and BIC
    /// of R's `logLik`, `AIC` and `BIC`, which need the response and
    /// weights: for the Gaussian, binomial and Poisson families, `None` for
    /// the others. BIC counts the rows of positive weight, as R's `nobs`.
    /// Under frequency weights each is that of the expanded rows, a 0/1
    /// binomial response and BIC on `sum(w)` rows; under sampling weights
    /// there is no likelihood.
    ///
    /// ```
    /// use epistat_glm::{Family, Glm, Link, Mat};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let columns: [&[f64]; 1] = [&[30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0]];
    /// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let y = [0.0, 1.0, 3.0, 2.0, 5.0, 4.0, 1.0, 6.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
    /// let glance = fit.glance_with_data(&data)?;
    /// assert!(glance.aic.is_some_and(|aic| aic > 0.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit.
    pub fn glance_with_data(&self, data: &GlmData<'_>) -> Result<Glance, Error> {
        self.check_data(data)?;
        Ok(self.glance_with_unchecked(data))
    }

    /// [`glance_with_data`](Self::glance_with_data) for data known to be the fit's.
    pub(crate) fn glance_with_unchecked(&self, data: &GlmData<'_>) -> Glance {
        let y = data.y();
        let w = |i: usize| data.weights().map_or(1.0, |w| w[i]);
        let used: Vec<usize> = (0..y.len()).filter(|&i| w(i) > 0.0).collect();
        let kind = self.weight_kind();
        let frequency = kind == WeightKind::Frequency;
        let nobs = if frequency {
            // A weight of 0 adds nothing, so the total over all rows is the
            // total over the rows used.
            data.weights()
                .map_or(used.len() as f64, epistat_stats::sum::lanes::sum)
        } else {
            used.len() as f64
        };
        let rank = self.rank;
        // The terms of the rows used, formed in parallel and added in row
        // order.
        let sum_over_used = |term: &(dyn Fn(usize) -> f64 + Sync)| -> f64 {
            let mut terms = vec![0.0; used.len()];
            rows::each(&mut terms, |k, t| *t = term(used[k]));
            terms.iter().sum()
        };
        let (log_likelihood, k) = match self.family() {
            _ if kind == WeightKind::Sampling => (None, rank),
            Family::Gaussian => {
                let log_w: f64 = if frequency {
                    0.0
                } else {
                    sum_over_used(&|i| math::ln(w(i)))
                };
                let ll = -nobs / 2.0
                    * (math::ln(2.0 * std::f64::consts::PI * self.deviance / nobs) + 1.0)
                    + log_w / 2.0;
                (Some(ll), rank + 1)
            }
            Family::Poisson => {
                let ll = sum_over_used(&|i| w(i) * poisson::ln_pmf(y[i], self.fitted[i]));
                (Some(ll), rank)
            }
            Family::Binomial => {
                let ll = sum_over_used(&|i| {
                    let m = w(i);
                    if frequency {
                        m * binomial::ln_pmf(y[i], 1.0, self.fitted[i])
                    } else {
                        binomial::ln_pmf((m * y[i]).round(), m.round(), self.fitted[i])
                    }
                });
                (Some(ll), rank)
            }
            _ => (None, rank),
        };
        let log_likelihood = log_likelihood.filter(|ll| ll.is_finite());
        epistat_core::Fitted::glance(self)
            .with_log_likelihood(log_likelihood, None)
            .with_information(
                log_likelihood.map(|ll| likelihood::aic(ll, k)),
                log_likelihood.map(|ll| likelihood::bic(ll, k, whole(nobs))),
            )
    }
}

/// The coefficient table of a fit, with the model-based covariance of
/// [`GlmFit::covariance`]; see the [module](self).
///
/// ```
/// use epistat_core::{Fitted, Level, Tidy, VarianceKind};
/// use epistat_glm::{Family, Glm, Link, Mat};
/// use epistat_glm::engine::GlmData;
///
/// let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0];
/// let columns: [&[f64]; 1] = [&age];
/// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
/// let y = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
/// let data = GlmData::builder(x.as_ref(), &y).names(&["(Intercept)", "age"]).build()?;
/// let fit = Glm::new(Family::Binomial, Link::Logit).fit_data(&data)?;
/// let table = fit.tidy()?;
/// let age = table.get("age").and_then(|t| t.estimate).expect("a slope");
/// assert_eq!(Some(age.estimate), fit.coefficient("age"));
/// let odds_ratios = table.exp().expect("log odds ratios");
/// assert!(odds_ratios.get("age").is_some());
/// assert_eq!(fit.glance().deviance, Some(fit.deviance()));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
impl Tidy for GlmFit {
    /// # Errors
    ///
    /// [`Error::Unsupported`] for [`VarianceKind::Robust`] on a fit without
    /// a robust covariance, one fitted by
    /// [`fit_data`](crate::Glm::fit_data) whose sandwich needs the data
    /// again ([`GlmFit::robust_coefficients`]), and for a model-based table
    /// under sampling weights; [`Error::Table`] when the table cannot be
    /// formed.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        match variance {
            VarianceKind::ModelBased if self.weight_kind() == WeightKind::Sampling => {
                Err(Error::Unsupported {
                    what: "model-based standard errors under sampling weights",
                })
            }
            VarianceKind::ModelBased => {
                let df = (!self.family().fixed_dispersion() && self.residual_df > 0)
                    .then_some(self.residual_df as f64);
                self.table(self.covariance.clone(), level, variance, df)
            }
            VarianceKind::Robust => match &self.robust {
                Some(robust) => {
                    let table = self.table(robust.clone(), level, variance, None)?;
                    Ok(match self.robust_form {
                        Some(form) => table.with_variance_form(form),
                        None => table,
                    })
                }
                None => Err(Error::Unsupported {
                    what: "a robust table without the data; use GlmFit::robust_coefficients",
                }),
            },
            _ => Err(Error::Unsupported {
                what: "a replicate covariance, which a GLM fit does not have",
            }),
        }
    }

    /// Robust where the specification has a cluster role or sampling
    /// weights, clustered where there are clusters; otherwise model-based,
    /// as `summary.glm`.
    fn default_variance(&self) -> VarianceKind {
        if self.robust.is_some() || self.weight_kind() == WeightKind::Sampling {
            VarianceKind::Robust
        } else {
            VarianceKind::ModelBased
        }
    }

    fn level(&self) -> Level {
        *self.spec().get_level()
    }
}

impl epistat_core::Fitted for GlmFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.fitted.len(), self.n_used())
            .with_deviance(Some(self.deviance), Some(self.residual_df as f64))
            .with_iterations(Some(self.iterations))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for GlmFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "Generalised linear model", f)
    }
}

/// A count of rows or a sum of whole frequency weights as a count.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "a count of rows or a sum of whole frequency weights"
)]
const fn whole(rows: f64) -> usize {
    rows as usize
}

/// The names of `p` columns: those given, or `x0`, `x1`, ...
pub(crate) fn names_of(names: Option<&[&str]>, p: usize) -> Vec<String> {
    names.map_or_else(
        || Coefficients::positional_names(p),
        |names| names.iter().map(|&n| n.to_owned()).collect(),
    )
}

/// The table of `names` and `estimates` with `covariance`, on `effect`, with
/// normal statistics.
fn table_of(
    names: Vec<String>,
    estimates: &[Option<f64>],
    covariance: Covariance,
    level: Level,
    variance: VarianceKind,
    effect: EffectScale,
) -> Result<Coefficients, Error> {
    epistat_stats::coefficients(names, estimates, covariance, level, variance, effect, None)
        .map_err(Error::Table)
}

/// The refusal of a robust table for a fit that has none.
const NO_ROBUST: Error = Error::Unsupported {
    what: "a robust covariance, which this fit does not have",
};

/// The coefficients of a GEE with the naive or the robust covariance; the
/// robust one by default, as `summary(geeglm)` reports it.
impl Tidy for GeeFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let covariance = match variance {
            VarianceKind::ModelBased => self.covariance.clone(),
            _ => self.robust_covariance.clone(),
        };
        table_of(
            self.names.clone(),
            &self.coefficients,
            covariance,
            level,
            variance,
            self.effect,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl epistat_core::Fitted for GeeFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.fitted.len(), self.fitted.len()).with_iterations(Some(self.iterations))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for GeeFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "GeeFit", f)
    }
}

/// The coefficients of the negative binomial fit's $\beta$, those of its final
/// [`GlmFit`] with $\theta$ held, as `summary(glm.nb)`; AIC counts $\theta$ as
/// `glm.nb` does.
impl Tidy for NegBinFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        self.glm.coefficients(level, variance)
    }

    /// The sandwich under a cluster role, else the model-based covariance
    /// given $\theta$.
    fn default_variance(&self) -> VarianceKind {
        self.glm.default_variance()
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl epistat_core::Fitted for NegBinFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let k = self.glm.rank + 1;
        let ll = self.log_likelihood;
        let nobs = self.glm.n_used();
        self.glm
            .glance()
            .with_log_likelihood(Some(ll), None)
            .with_information(
                Some(likelihood::aic(ll, k)),
                Some(likelihood::bic(ll, k, nobs)),
            )
            .with_iterations(Some(self.alternations))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for NegBinFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "Negative binomial regression", f)
    }
}

/// The thresholds `0|1`, `1|2`, ..., then the coefficients by name, then the
/// category-specific coefficients `w{j}:{k}|{k+1}`, in the order of the
/// covariance, as `summary(polr)` lists them; cumulative log odds ratios for
/// the logit link. A fit from a table names the categories by their labels
/// and the category-specific columns by the design's names.
impl Tidy for OrdinalFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let covariance = match variance {
            VarianceKind::ModelBased => self.covariance().clone(),
            _ => self.robust_covariance().cloned().ok_or(NO_ROBUST)?,
        };
        let k1 = self.thresholds().len();
        let q = self.nominal().len().checked_div(k1).unwrap_or(0);
        let category = |k: usize| match &self.labels {
            Some(labels) => labels[k].clone(),
            None => k.to_string(),
        };
        let column = |j: usize| match &self.nominal_names {
            Some(names) => names[j].clone(),
            None => format!("w{j}"),
        };
        let threshold = |k: usize| format!("{}|{}", category(k), category(k + 1));
        let mut names: Vec<String> = (0..k1).map(threshold).collect();
        names.extend(self.names.iter().cloned());
        names.extend(
            (0..k1).flat_map(|k| (0..q).map(move |j| format!("{}:{}", column(j), threshold(k)))),
        );
        let mut estimates: Vec<Option<f64>> = self.thresholds().iter().map(|&t| Some(t)).collect();
        estimates.extend(self.estimates().iter().copied());
        estimates.extend(self.nominal().iter().map(|&t| Some(t)));
        let effect = match self.link() {
            crate::OrdinalLink::Logit => EffectScale::LogOddsRatio,
            _ => EffectScale::Identity,
        };
        table_of(names, &estimates, covariance, level, variance, effect)
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl epistat_core::Fitted for OrdinalFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let ll = self.log_likelihood();
        let k = self.thresholds().len()
            + self.estimates().iter().filter(|c| c.is_some()).count()
            + self.nominal().len();
        Glance::new(self.n_rows, self.n_rows)
            .with_log_likelihood(Some(ll), Some(self.null_log_likelihood()))
            .with_information(
                Some(likelihood::aic(ll, k)),
                Some(likelihood::bic(ll, k, self.n_rows)),
            )
            .with_iterations(Some(self.iterations()))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for OrdinalFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "OrdinalFit", f)
    }
}

impl MultinomFit {
    /// The name of outcome class `class`: its label for a fit from a table,
    /// its number otherwise.
    fn class_name(&self, class: usize) -> String {
        match &self.labels {
            Some(labels) => labels[class].clone(),
            None => class.to_string(),
        }
    }
}

/// The coefficients of each class after the baseline, log odds ratios
/// against the baseline class as `nnet::multinom` gives them; AIC is the
/// deviance plus twice their number. In the coefficient table a term is
/// named `{class}:{column}`, as `vcov(multinom)` names it, so that every
/// name is unique; the long table of [`Fitted::to_table`] gives the class
/// in a `level` column and the column's own name as the term, as broom's
/// `y.level` does.
///
/// [`Fitted::to_table`]: epistat_core::Fitted::to_table
impl Tidy for MultinomFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        if variance != VarianceKind::ModelBased {
            return Err(NO_ROBUST);
        }
        let names = (1..self.classes())
            .flat_map(|class| {
                let label = self.class_name(class);
                self.names.iter().map(move |n| format!("{label}:{n}"))
            })
            .collect();
        let estimates: Vec<Option<f64>> = self.estimates().iter().map(|&b| Some(b)).collect();
        table_of(
            names,
            &estimates,
            self.covariance().clone(),
            level,
            variance,
            EffectScale::LogOddsRatio,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl epistat_core::Fitted for MultinomFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self
            .probabilities()
            .len()
            .checked_div(self.classes())
            .unwrap_or(0);
        let k = self.estimates().len() as f64;
        Glance::new(n, n)
            .with_log_likelihood(Some(self.log_likelihood()), None)
            .with_deviance(Some(self.deviance()), None)
            .with_information(
                Some(self.deviance() + 2.0 * k),
                Some(self.deviance() + k * math::ln(n as f64)),
            )
            .with_iterations(Some(self.iterations()))
    }

    /// One row per class after the baseline and column, with the class in
    /// a first column `level` and the column's name in `term`.
    fn to_table(&self) -> epistat_core::Table<'static> {
        let Ok(table) = self.tidy() else {
            return Coefficients::empty_table();
        };
        let p = self.names.len();
        let mut parts = Vec::with_capacity(self.classes().saturating_sub(1));
        for class in 1..self.classes() {
            let positions: Vec<usize> = ((class - 1) * p..class * p).collect();
            let estimates: Vec<Option<f64>> = positions
                .iter()
                .map(|&i| table.term(i).and_then(|t| t.estimate).map(|e| e.estimate))
                .collect();
            let block = table.sub_covariance(&positions).and_then(|covariance| {
                table_of(
                    self.names.clone(),
                    &estimates,
                    covariance,
                    table.level(),
                    table.variance(),
                    table.effect(),
                )
                .ok()
            });
            let Some(block) = block else {
                return Coefficients::empty_table();
            };
            parts.push((self.class_name(class), block));
        }
        let parts: Vec<(&str, &Coefficients)> = parts
            .iter()
            .map(|(label, block)| (label.as_str(), block))
            .collect();
        Coefficients::stacked_table("level", &parts)
    }
}

impl core::fmt::Display for MultinomFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "MultinomFit", f)
    }
}

/// The penalised coefficients without standard errors: a penalised fit has
/// no sampling covariance of the usual form, as glmnet reports none.
impl Tidy for ElasticNetFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let p = self.estimates().len();
        let names = if self.names.is_empty() {
            Coefficients::positional_names(p)
        } else {
            self.names.clone()
        };
        let estimates: Vec<Option<f64>> = self.estimates().iter().map(|&b| Some(b)).collect();
        let undefined = Covariance::new(p, vec![None; p * p])?;
        table_of(
            names,
            &estimates,
            undefined,
            level,
            variance,
            EffectScale::Identity,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::ModelBased
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl epistat_core::Fitted for ElasticNetFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.fitted().len();
        Glance::new(n, n).with_iterations(Some(self.iterations()))
    }

    fn to_table(&self) -> epistat_core::Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for ElasticNetFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display(self, "ElasticNetFit", f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Glm;
    use epistat_core::covariance::Vcov;
    use epistat_core::{Table, Weights};
    use epistat_linalg::Mat;

    /// The design of a column of ones and the columns `columns`.
    fn from_columns(columns: &[&[f64]]) -> Mat<f64> {
        let n = columns[0].len();
        Mat::from_fn(n, columns.len() + 1, |i, j| {
            if j == 0 { 1.0 } else { columns[j - 1][i] }
        })
    }

    const X: [f64; 8] = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0];
    const W: [f64; 8] = [1.0, 2.0, 1.0, 1.0, 2.0, 1.0, 3.0, 1.0];
    const COUNTS: [usize; 8] = [1, 2, 1, 1, 2, 1, 3, 1];

    /// `logLik`, `AIC` and `BIC` of R 4.5's `glm(y ~ x, family, weights = w)`.
    #[test]
    fn the_likelihood_summaries_are_those_of_r() {
        let x = from_columns(&[&X]);
        let cases: [(Family, [f64; 8], [f64; 3]); 3] = [
            (
                Family::Binomial,
                [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                [
                    -3.494_945_244_676_8,
                    10.989_890_489_353_6,
                    11.148_773_572_713_3,
                ],
            ),
            (
                Family::Poisson,
                [0.0, 1.0, 3.0, 2.0, 5.0, 4.0, 1.0, 6.0],
                [
                    -16.824_103_496_221_2,
                    37.648_206_992_442_38,
                    37.807_090_075_802_05,
                ],
            ),
            (
                Family::Gaussian,
                [1.2, 2.3, 3.1, 2.2, 5.4, 4.1, 1.9, 6.3],
                [
                    -7.360_323_672_956_3,
                    20.720_647_345_912_6,
                    20.958_971_970_952_1,
                ],
            ),
        ];
        for (family, y, [ll, aic, bic]) in cases {
            let data = GlmData::builder(x.as_ref(), &y)
                .weights(epistat_core::CaseWeights::new(&W).unwrap())
                .build()
                .unwrap();
            let fit = Glm::new(family, family.canonical_link())
                .fit_data(&data)
                .unwrap();
            let glance = fit.glance_with_data(&data).unwrap();
            for (got, want) in [
                (glance.log_likelihood, ll),
                (glance.aic, aic),
                (glance.bic, bic),
            ] {
                let got = got.unwrap();
                assert!(
                    (got - want).abs() <= 1e-8 * want.abs(),
                    "{family:?} {got} {want}"
                );
            }
        }
    }

    #[test]
    fn data_other_than_the_fit_are_refused() {
        let x = from_columns(&[&X]);
        let y = [0.0, 1.0, 3.0, 2.0, 5.0, 4.0, 1.0, 6.0];
        let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
        let fit = Glm::new(Family::Poisson, Link::Log)
            .fit_data(&data)
            .unwrap();
        assert!(
            fit.sandwich_data(&data, None, SandwichType::Unadjusted)
                .is_ok()
        );
        let mut other_y = y;
        other_y[2] = 4.0;
        let other = GlmData::builder(x.as_ref(), &other_y).build().unwrap();
        assert_eq!(
            fit.sandwich_data(&other, None, SandwichType::Unadjusted),
            Err(Error::OtherData)
        );
        let mut other_x = x.clone();
        other_x[(3, 1)] = 39.0;
        let other = GlmData::builder(other_x.as_ref(), &y).build().unwrap();
        assert_eq!(fit.glance_with_data(&other).err(), Some(Error::OtherData));
    }

    /// The table door forms the sandwich of the engine view of the same rows,
    /// at the fit and on request.
    #[test]
    fn the_sandwich_of_a_table_fit_is_that_of_the_view() {
        let x = from_columns(&[&X]);
        let y = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let data = GlmData::builder(x.as_ref(), &y)
            .weights(epistat_core::CaseWeights::new(&W).unwrap())
            .build()
            .unwrap();
        let model = Glm::new(Family::Binomial, Link::Logit);
        let fit = model.fit_data(&data).unwrap();
        let table = Table::builder()
            .col("y", y)
            .col("x1", X)
            .col("w", W)
            .build()
            .unwrap();
        let spec = model.outcome("y").terms("x1").weights(Weights::prior("w"));
        for kind in [
            SandwichType::Unadjusted,
            SandwichType::Hc1,
            SandwichType::Hc3,
        ] {
            let expected = fit.sandwich_data(&data, None, kind).unwrap();
            let robust = spec
                .clone()
                .vcov(Vcov::Robust)
                .sandwich(kind)
                .fit(&table)
                .unwrap();
            assert_eq!(robust.robust_covariance(), Some(&expected));
            let plain = spec.clone().fit(&table).unwrap();
            assert_eq!(plain.robust_covariance(), None);
            assert_eq!(
                plain.sandwich(&table, Vcov::Robust).unwrap(),
                fit.sandwich_data(&data, None, SandwichType::ClusterCount)
                    .unwrap()
            );
            let asked = spec.clone().sandwich(kind).fit(&table).unwrap();
            assert_eq!(asked.sandwich(&table, Vcov::Robust).unwrap(), expected);
        }
        let table = fit
            .robust_coefficients_data(&data, None, SandwichType::Unadjusted, Level::P95)
            .unwrap();
        assert_eq!(table.names().collect::<Vec<_>>(), ["x0", "x1"]);
        assert_eq!(fit.position("x1"), Some(1));
        assert_eq!(fit.position("x01"), None);
    }

    /// A frequency-weighted fit is the fit of the expanded rows.
    #[test]
    fn frequency_weights_fit_the_expanded_rows() {
        let x = from_columns(&[&X]);
        let y = [1.2, 2.3, 3.1, 2.2, 5.4, 4.1, 1.9, 6.3];
        let expanded: Vec<usize> = (0..8).flat_map(|i| vec![i; COUNTS[i]]).collect();
        let xe = from_columns(&[&expanded.iter().map(|&i| X[i]).collect::<Vec<_>>()]);
        for family in [Family::Gaussian, Family::Gamma, Family::Poisson] {
            let yy: Vec<f64> = if family == Family::Poisson {
                y.iter().map(|v: &f64| v.round()).collect()
            } else {
                y.to_vec()
            };
            let yye: Vec<f64> = expanded.iter().map(|&i| yy[i]).collect();
            let data = GlmData::builder(x.as_ref(), &yy)
                .weights(epistat_core::CaseWeights::frequency(&W).unwrap())
                .build()
                .unwrap();
            let long = GlmData::builder(xe.as_ref(), &yye).build().unwrap();
            let model = Glm::new(family, family.canonical_link());
            let (a, b) = (
                model.fit_data(&data).unwrap(),
                model.fit_data(&long).unwrap(),
            );
            assert_eq!(a.residual_df, b.residual_df);
            let close = |u: f64, v: f64| (u - v).abs() <= 1e-9 * v.abs().max(1.0);
            for (u, v) in a.standard_errors().iter().zip(b.standard_errors()) {
                assert!(close(u.unwrap(), v.unwrap()), "{family:?} {u:?} {v:?}");
            }
            let (ga, gb) = (
                a.glance_with_data(&data).unwrap(),
                b.glance_with_data(&long).unwrap(),
            );
            assert_eq!(ga.log_likelihood.is_some(), gb.log_likelihood.is_some());
            if let (Some(u), Some(v)) = (ga.bic, gb.bic) {
                assert!(close(u, v), "{family:?} {u} {v}");
            }
        }
    }

    #[test]
    fn sampling_weights_have_only_the_sandwich() {
        let x = from_columns(&[&X]);
        let y = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let sampled = GlmData::builder(x.as_ref(), &y)
            .weights(epistat_core::CaseWeights::sampling(&W).unwrap())
            .build()
            .unwrap();
        let prior = GlmData::builder(x.as_ref(), &y)
            .weights(epistat_core::CaseWeights::new(&W).unwrap())
            .build()
            .unwrap();
        let model = Glm::new(Family::Binomial, Link::Logit);
        let (s, p) = (
            model.fit_data(&sampled).unwrap(),
            model.fit_data(&prior).unwrap(),
        );
        assert_eq!(s.coefficients, p.coefficients);
        assert!(s.standard_errors().iter().all(Option::is_none));
        assert_eq!(s.default_variance(), VarianceKind::Robust);
        assert!(matches!(s.tidy(), Err(Error::Unsupported { .. })));
        assert_eq!(
            s.sandwich_data(&sampled, None, SandwichType::Unadjusted)
                .unwrap(),
            p.sandwich_data(&prior, None, SandwichType::Unadjusted)
                .unwrap()
        );
        assert_eq!(s.glance_with_data(&sampled).unwrap().log_likelihood, None);
        assert!(matches!(
            crate::NegBin::new().fit_data(&sampled),
            Err(epistat_core::FitError::Failed(Error::Unsupported { .. }))
        ));
    }

    #[test]
    fn every_fit_gives_a_table() {
        use crate::{Correlation, Gee, GeeData, Multinom, MultinomData, NegBin};
        let x = from_columns(&[&X]);
        let counts = [0.0, 1.0, 3.0, 2.0, 5.0, 4.0, 1.0, 6.0];
        let data = GlmData::builder(x.as_ref(), &counts)
            .names(&["(Intercept)", "age"])
            .build()
            .unwrap();
        let nb = NegBin::new().fit_data(&data).unwrap();
        assert!(nb.tidy().unwrap().get("age").is_some());
        assert!(epistat_core::Fitted::glance(&nb).aic.is_some());
        let clusters = [0, 0, 1, 1, 2, 2, 3, 3];
        let gee_data = GeeData::builder(x.as_ref(), &counts, &clusters)
            .names(&["(Intercept)", "age"])
            .build()
            .unwrap();
        let gee = Gee::new(Family::Poisson, Link::Log, Correlation::Exchangeable)
            .fit_data(&gee_data)
            .unwrap();
        let table = gee.tidy().unwrap();
        assert_eq!(table.effect(), EffectScale::LogRateRatio);
        assert_eq!(
            table.get("age").and_then(|t| t.estimate).and_then(|e| e.se),
            gee.standard_errors()[1]
        );
        let classes = [0, 1, 2, 2, 0, 1, 1, 0];
        let m = Multinom::default()
            .fit_data(
                &MultinomData::builder(x.as_ref(), &classes, 3)
                    .build()
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(
            m.tidy().unwrap().names().collect::<Vec<_>>(),
            ["1:x0", "1:x1", "2:x0", "2:x1"]
        );
    }

    #[test]
    fn estimated_dispersion_refers_to_t() {
        let x = from_columns(&[&X]);
        let y = [1.2, 2.3, 3.1, 2.2, 5.4, 4.1, 1.9, 6.3];
        let data = GlmData::builder(x.as_ref(), &y).build().unwrap();
        let fit = Glm::new(Family::Gamma, Link::Log).fit_data(&data).unwrap();
        let table = fit.tidy().unwrap();
        assert_eq!(table.df(), Some(6.0));
        assert_eq!(
            effect_scale(Family::Gamma, Link::Log),
            EffectScale::LogMeanRatio
        );
    }
}
