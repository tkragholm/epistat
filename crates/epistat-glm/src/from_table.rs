//! [`Glm::fit`] on a table, and the prediction of its fit for new rows.

use epistat_core::role::Role;
use epistat_core::{Col, Estimator, FitError, Predict, Prediction, Table, Tidy, VarianceKind};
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
    /// [`robust`](Self::robust) does so with the form it names, HC0, HC1 or
    /// HC3. The table names the form.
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
    ///     .f64("age", &age)
    ///     .text("sex", &sex)
    ///     .bool("admitted", &admitted)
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

    /// The roles of the specification.
    pub(crate) fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: self.get_outcome().map(String::as_str),
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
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
        if self.get_robust().is_some() && self.get_cluster().is_some() {
            return Err(Error::Invalid(
                "both robust and a cluster role: the clustered sandwich's form is set by sandwich",
            )
            .into());
        }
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
        let form = match (&bound.clusters, self.get_robust()) {
            (Some(_), _) => Some(*self.get_sandwich()),
            (None, Some(&form)) => Some(form),
            (None, None) if sampling => Some(*self.get_sandwich()),
            (None, None) => None,
        };
        if let Some(form) = form {
            fit.robust = Some(crate::robust::sandwich_of_finite(
                *self.get_link(),
                &fit,
                view.x(),
                view.y(),
                bound.clusters.as_ref(),
                form,
            )?);
            fit.robust_form = Some(form.label(bound.clusters.is_some()));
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
        let offset = match self.spec().get_offset() {
            Some(name) => {
                let column = Role::new("offset", name).keep_nulls().numeric(new)?;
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
            .f64("estimate", Col::from_options(&estimate))
            .f64("se", Col::from_options(&se))
            .f64("lower", Col::from_options(&lower))
            .f64("upper", Col::from_options(&upper))
            .build()
            .expect("four columns of one length with distinct names"))
    }
}
