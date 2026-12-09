//! [`Glm::fit`] on a table, and the prediction of its fit for new rows.

use epistat_core::covariance::Vcov;
use epistat_core::role::Nulls;
use epistat_core::{
    Col, Estimator, FitError, InputError, Predict, Prediction, Table, Tidy, VarianceKind,
};
use epistat_stats::dist::{normal, t};

use crate::bind::{self, Bound, Roles};
use crate::{Error, Glm, GlmData, GlmFit};

impl Glm {
    /// Fits the model to `data`: the outcome, weights, offset and clusters
    /// read from the columns the specification names, and the design built
    /// from its terms with the intercept.
    ///
    /// The design's coefficient names (`age`, `sex[M]`, `ns(bmi)[2]`) name
    /// the table's rows, and the fit keeps the design's coding, so that
    /// [`predict`](Predict::predict) rebuilds the columns of new rows with
    /// the same levels and knots. A cluster role or sampling weights make the
    /// robust covariance, of the specification's
    /// [`sandwich`](Self::sandwich) form, the default of
    /// [`tidy`](Tidy::tidy); without clusters,
    /// [`vcov`](Self::vcov) with `Vcov::Robust` does so with the
    /// [`sandwich`](Self::sandwich) form, HC0, HC1 or HC3. The table names the form.
    ///
    /// ```
    /// use epistat_core::{Table, Tidy};
    /// use epistat_glm::{Glm, Link};
    /// use epistat_linalg::design::Terms;
    ///
    /// let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0];
    /// let sex = ["F", "M", "M", "F", "F", "M", "M", "F"];
    /// let admitted = [false, true, true, false, true, false, false, true];
    /// let data = Table::builder()
    ///     .col("age", &age)
    ///     .col("sex", &sex)
    ///     .col("admitted", &admitted)
    ///     .build()?;
    /// let fit = Glm::binomial(Link::Logit)
    ///     .outcome("admitted")
    ///     .terms(Terms::new().numeric("age").factor("sex"))
    ///     .fit(&data)?;
    /// let table = fit.tidy()?;
    /// assert!(table.get("sex[M]").is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge or the
    /// classes are separated and the [`policy`](Self::policy) does not
    /// accept it. [`FitError::Failed`] with [`Error::Input`] for an outcome
    /// role that is not set, a column that is missing, of the wrong kind or
    /// null; [`Error::Design`] when the design cannot be built; and the
    /// errors of [`fit_data`](Self::fit_data).
    ///
    /// Under [`Missing::DropRows`](epistat_core::Missing::DropRows) the rows
    /// with a null in the outcome, weights, offset, clusters or a column of
    /// the terms are left out first, and the fit's diagnostics count them;
    /// the fitted values are then those of the rows kept, in order.
    pub fn fit(&self, data: &Table<'_>) -> Result<GlmFit, FitError<GlmFit, Error>> {
        self.fit_counted(data, None)
    }

    /// `call` on the view of `data` bound under the specification's roles,
    /// terms and [`Missing`](epistat_core::Missing), with the term label of
    /// each column and the specification's starting coefficients.
    pub(crate) fn on_table<T>(
        &self,
        data: &Table<'_>,
        call: impl FnOnce(&GlmData<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let roles = self.roles();
        let kept = bind::Kept::rows(data, &roles.columns(), *self.get_missing(), None)?;
        let bound = bind::bind(&roles, kept.table(data), None)?;
        let names = bound.names();
        let labels = bound.design.coding().column_terms();
        let view = bind::view(&bound, &names, self.get_start().map(Vec::as_slice))?
            .with_terms(Some(&labels));
        call(&view)
    }

    /// The roles of the specification.
    pub(crate) fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: self.get_outcome().map(String::as_str),
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
            exposure: self.get_exposure().map(String::as_str),
            cluster: self.get_cluster().map(String::as_str),
            cluster_order: *self.get_cluster_order(),
            terms: self.get_terms(),
            intercept: *self.get_intercept(),
        }
    }

    /// [`fit`](Self::fit) with row `i` counted `counts[i]` times when given.
    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<GlmFit, FitError<GlmFit, Error>> {
        let roles = self.roles();
        let kept = bind::Kept::rows(data, &roles.columns(), *self.get_missing(), counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let view = bind::view(&bound, &names, self.get_start().map(Vec::as_slice))?;
        bind::finish(self.fit_data(&view), |fit| {
            let mut fit = self.finish(fit, &view, &bound)?;
            kept.record(&mut fit.diagnostics);
            fit.table_rows = counts.is_none().then_some(data.n_rows());
            Ok(fit)
        })
    }

    /// The fit with the design's coding and, under a cluster role or
    /// sampling weights, its robust covariance.
    fn finish(
        &self,
        mut fit: GlmFit,
        view: &GlmData<'_>,
        bound: &Bound<'_>,
    ) -> Result<GlmFit, Error> {
        let sampling = bound.weight_kind == epistat_core::WeightKind::Sampling;
        let vcov = match (self.get_vcov(), &bound.clusters) {
            (Some(&vcov), _) => vcov,
            (None, Some(_)) => Vcov::Cluster,
            (None, None) if sampling => Vcov::Robust,
            (None, None) => Vcov::ModelBased,
        };
        let clusters = match vcov {
            Vcov::ModelBased if sampling => {
                return Err(Error::Unsupported {
                    what: "the model-based covariance under sampling weights",
                });
            }
            Vcov::Cluster => Some(
                bound
                    .clusters
                    .as_ref()
                    .ok_or(InputError::RoleNotSet { role: "cluster" })?,
            ),
            _ => None,
        };
        if vcov != Vcov::ModelBased {
            let form = *self.get_sandwich();
            fit.robust = Some(crate::robust::sandwich_of_finite(
                *self.get_link(),
                &fit,
                view.x(),
                view.y(),
                clusters,
                form,
            )?);
            fit.robust_form = Some(form.label(clusters.is_some()));
        }
        fit.coding = Some(bound.design.coding().clone());
        Ok(fit)
    }
}

impl Estimator for Glm {
    type Fit = GlmFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<GlmFit, FitError<GlmFit, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts as frequency weights, multiplying
    /// the case weights when the specification has them, whose kind they
    /// then keep.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<GlmFit, FitError<GlmFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl Predict for GlmFit {
    /// The linear predictor ([`Prediction::Link`]) or the mean
    /// ([`Prediction::Response`]) of each row of `new`, with its standard
    /// error and interval at the fit's level from the fit's default
    /// covariance, as `predict(fit, newdata, type, se.fit = TRUE)`. The
    /// design is rebuilt with the fit's coding, and the offset read from
    /// `new` when the model has one. A row with a null in a column the model
    /// reads is null. The columns are `estimate`, `se`, `lower` and `upper`.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit made by
    /// [`fit_data`](Glm::fit_data), which has no coding, and for a risk or
    /// survival prediction; [`Error::Design`] for a column that is missing
    /// or of another kind, or a level the fit did not see; and the errors of
    /// [`tidy`](Tidy::tidy) for a fit without its default covariance.
    fn predict(&self, new: &Table<'_>, what: Prediction) -> Result<Table<'static>, Error> {
        let coding = self.coding.as_ref().ok_or(Error::Unsupported {
            what: "a prediction from a table, for a fit not made from a table",
        })?;
        let response = match what {
            Prediction::Link => false,
            Prediction::Response => true,
            _ => {
                return Err(Error::Unsupported {
                    what: "a risk or survival prediction from a GLM",
                });
            }
        };
        let (x, mut complete) = coding.apply_with_nulls(new).map_err(Error::Design)?;
        let spec = self.spec();
        let offset = match bind::offset(
            spec.get_offset().map(String::as_str),
            spec.get_exposure().map(String::as_str),
            new,
            Nulls::Keep,
        )? {
            Some(column) => {
                let values: Vec<f64> = (0..new.n_rows())
                    .map(|i| {
                        complete[i] &= column.is_valid(i);
                        if complete[i] { column.values()[i] } else { 0.0 }
                    })
                    .collect();
                Some(values)
            }
            None => None,
        };
        let variance = self.default_variance();
        let (covariance, df) = match variance {
            VarianceKind::Robust => (
                self.robust.clone().ok_or(Error::Unsupported {
                    what: "a robust covariance, which this fit does not have",
                })?,
                None,
            ),
            _ => (
                self.covariance.clone(),
                (!self.family().fixed_dispersion() && self.residual_df > 0)
                    .then_some(self.residual_df as f64),
            ),
        };
        let level = self.level();
        let p = self.predict_with(x.as_ref(), offset.as_deref(), &covariance, level, df)?;
        let q = match df {
            Some(df) => t::quantile(level.upper_probability(), df),
            None => normal::quantile(level.upper_probability()),
        };
        let n = new.n_rows();
        let keep = |i: usize, value: Option<f64>| value.filter(|_| complete[i]);
        let (estimate, se, lower, upper): (Vec<_>, Vec<_>, Vec<_>, Vec<_>) = if response {
            (
                (0..n).map(|i| keep(i, Some(p.mean[i]))).collect(),
                (0..n).map(|i| keep(i, p.mean_se[i])).collect(),
                (0..n)
                    .map(|i| keep(i, p.interval[i].and_then(|v| v.lower)))
                    .collect(),
                (0..n)
                    .map(|i| keep(i, p.interval[i].and_then(|v| v.upper)))
                    .collect(),
            )
        } else {
            (
                (0..n).map(|i| keep(i, Some(p.link[i]))).collect(),
                (0..n).map(|i| keep(i, p.link_se[i])).collect(),
                (0..n)
                    .map(|i| keep(i, p.link_se[i].map(|s| p.link[i] - q * s)))
                    .collect(),
                (0..n)
                    .map(|i| keep(i, p.link_se[i].map(|s| p.link[i] + q * s)))
                    .collect(),
            )
        };
        Ok(Table::builder()
            .col("estimate", Col::from_options(&estimate))
            .col("se", Col::from_options(&se))
            .col("lower", Col::from_options(&lower))
            .col("upper", Col::from_options(&upper))
            .build()
            .expect("four columns of one length with distinct names"))
    }
}

/// The calls on a fit that need its data again, with the table the fit was
/// made from. Each binds the table as the fit did, under the
/// specification's roles, terms and [`Missing`](epistat_core::Missing), and
/// checks it against the fit's fingerprint: the number of rows of the
/// table, and the linear predictor and deviance of the bound rows to the
/// bit. The results are those of the rows the fit used, in order.
impl GlmFit {
    /// `call` on the view of `data` bound as the fit bound its table, with
    /// the term label of each column, after the check of the row count.
    pub(crate) fn on_table<T>(
        &self,
        data: &Table<'_>,
        call: impl FnOnce(&GlmData<'_>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let rows = self.table_rows.ok_or(Error::Unsupported {
            what: "a call with a table, for a fit not made from one table without resample counts",
        })?;
        crate::error::length("rows of the table", rows, data.n_rows())?;
        let spec = self.spec();
        let roles = spec.roles();
        let kept = bind::Kept::rows(data, &roles.columns(), *spec.get_missing(), None)?;
        let bound = bind::bind(&roles, kept.table(data), None)?;
        let names = bound.names();
        let labels = bound.design.coding().column_terms();
        let view = bind::view(&bound, &names, None)?.with_terms(Some(&labels));
        call(&view)
    }

    /// The residuals of the fit's rows of `kind`, as R's
    /// `residuals(fit, type = ...)`, from `data`, the table of the fit; see
    /// the [module](crate::diagnostics#residuals).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table by
    /// [`Glm::fit`]; [`Error::Input`] and [`Error::OtherData`] when `data`
    /// is not the table of the fit; and the errors of
    /// [`residuals_data`](Self::residuals_data).
    pub fn residuals(
        &self,
        data: &Table<'_>,
        kind: crate::diagnostics::Residual,
    ) -> Result<Vec<f64>, Error> {
        self.on_table(data, |view| self.residuals_data(view, kind))
    }

    /// The leverages of the fit's rows, as R's `hatvalues`, from `data`,
    /// the table of the fit.
    ///
    /// # Errors
    ///
    /// As [`residuals`](Self::residuals), with those of
    /// [`leverages_data`](Self::leverages_data).
    pub fn leverages(&self, data: &Table<'_>) -> Result<Vec<Option<f64>>, Error> {
        self.on_table(data, |view| self.leverages_data(view))
    }

    /// The leverages, standardised and studentised residuals and Cook's
    /// distances of the fit's rows, from `data`, the table of the fit.
    ///
    /// # Errors
    ///
    /// As [`residuals`](Self::residuals), with those of
    /// [`influence_data`](Self::influence_data).
    pub fn influence(&self, data: &Table<'_>) -> Result<crate::InfluenceMeasures, Error> {
        self.on_table(data, |view| self.influence_data(view))
    }

    /// The fit without each of its terms in turn, with the test of each, as
    /// R's `drop1(fit, test = ...)`, from `data`, the table of the fit. A
    /// term is a term of the specification, so a factor's columns are
    /// dropped together.
    ///
    /// # Errors
    ///
    /// As [`residuals`](Self::residuals), with those of
    /// [`drop1_data`](Self::drop1_data).
    pub fn drop1(
        &self,
        data: &Table<'_>,
        test: crate::nested::NestedTest,
    ) -> Result<crate::Drop1, Error> {
        self.on_table(data, |view| self.drop1_data(view, test))
    }

    /// The profile likelihood interval of the coefficient named `name`, as
    /// R's `confint()` on a `glm`, from `data`, the table of the fit.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a name the fit does not have, as
    /// [`residuals`](Self::residuals), and the errors of
    /// [`profile_interval_data`](Self::profile_interval_data).
    pub fn profile_interval(
        &self,
        data: &Table<'_>,
        name: &str,
        options: &crate::profile::Profile,
    ) -> Result<epistat_core::Interval, Error> {
        let column = self.position(name).ok_or_else(|| {
            Error::from(epistat_core::CoefficientError::NoTerm {
                name: name.to_owned(),
                names: self.names(),
            })
        })?;
        self.on_table(data, |view| {
            self.profile_interval_data(view, column, options)
        })
    }

    /// The profile likelihood intervals of every coefficient, `None` for an
    /// aliased one, from `data`, the table of the fit.
    ///
    /// # Errors
    ///
    /// As [`residuals`](Self::residuals), with those of
    /// [`profile_intervals_data`](Self::profile_intervals_data).
    pub fn profile_intervals(
        &self,
        data: &Table<'_>,
        options: &crate::profile::Profile,
    ) -> Result<Vec<Option<epistat_core::Interval>>, Error> {
        self.on_table(data, |view| self.profile_intervals_data(view, options))
    }

    /// The score contributions of the fit's rows, as `sandwich::estfun`,
    /// from `data`, the table of the fit; see the
    /// [module](crate::robust#scores-and-bread).
    ///
    /// # Errors
    ///
    /// As [`residuals`](Self::residuals), with those of
    /// [`scores_data`](Self::scores_data).
    pub fn scores(&self, data: &Table<'_>) -> Result<epistat_core::Matrix, Error> {
        self.on_table(data, |view| self.scores_data(view))
    }

    /// The bread of the sandwich, as `sandwich::bread`, from `data`, the
    /// table of the fit.
    ///
    /// # Errors
    ///
    /// As [`residuals`](Self::residuals), with those of
    /// [`bread_data`](Self::bread_data).
    pub fn bread(&self, data: &Table<'_>) -> Result<epistat_core::Matrix, Error> {
        self.on_table(data, |view| self.bread_data(view))
    }

    /// The influence functions of the coefficients on their own scale, from
    /// `data`, the table of the fit.
    ///
    /// # Errors
    ///
    /// As [`residuals`](Self::residuals), with those of
    /// [`influence_functions_data`](Self::influence_functions_data).
    pub fn influence_functions(&self, data: &Table<'_>) -> Result<epistat_core::Matrix, Error> {
        self.on_table(data, |view| self.influence_functions_data(view))
    }

    /// The influence function of the coefficients on the per-unit scale of
    /// [`epistat_inference::influence`], from `data`, the table of the fit.
    ///
    /// # Errors
    ///
    /// As [`residuals`](Self::residuals), with those of
    /// [`coefficient_influence_data`](Self::coefficient_influence_data).
    pub fn coefficient_influence(
        &self,
        data: &Table<'_>,
    ) -> Result<epistat_inference::Influence, Error> {
        self.on_table(data, |view| self.coefficient_influence_data(view))
    }
}
