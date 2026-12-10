//! Wald tests of named coefficients, linear combinations of coefficients by
//! name, and the reference distribution of the robust coefficient table, each
//! against a chosen covariance.
//!
//! # Covariance
//!
//! [`WaldVcov`] chooses the covariance $V$ of the coefficients: the fit's own
//! model-based one, or a sandwich of [`GlmFit::sandwich`] (HC0, HC1, HC3, or
//! clustered), which needs the fit's data again.
//!
//! # Linear combinations
//!
//! A combination is a list of coefficient names with a weight each, $c$, and
//! estimates $c^\top \hat\beta$ with the standard error $\sqrt{c^\top V c}$
//! ([`GlmFit::linear_combinations`]), as `multcomp::glht` and
//! `car::linearHypothesis` do for one row of a hypothesis matrix. The
//! interval and the p-value of $c^\top \beta = 0$ refer to Student's t on the residual
//! degrees of freedom when the covariance is the model-based one of a family
//! whose dispersion is estimated, as the coefficient table does, and to the
//! standard normal otherwise. Several combinations are each tested alone,
//! without adjustment for their number.
//!
//! # Joint tests
//!
//! For $q$ combinations stacked as the rows of $L$, the Wald statistic of
//! $L\beta = 0$ is
//!
//! $$
//! W = (L\hat\beta)^\top (L V L^\top)^{-1} (L\hat\beta)
//! $$
//!
//! referred to the chi-square on $q$ degrees of freedom, or $F = W / q$ to the
//! F on $q$ and the residual degrees of freedom of the fit
//! ([`GlmFit::linear_hypothesis`]). [`GlmFit::wald_test`] takes the rows of $L$ to
//! be the named coefficients, the test of `lmtest::waldtest(m1, m0, vcov =
//! V)` for the fit `m0` without them, and of `car::linearHypothesis(m1,
//! names, vcov. = V)`. $(L V L^\top)^{-1} L\hat\beta$ is solved by
//! `epistat_inference::wald::test`, which refuses a covariance whose
//! reciprocal condition number is below the machine epsilon, as R's `solve`.
//!
//! # The robust table
//!
//! [`GlmFit::robust_coefficients`] refers its statistics to the standard
//! normal, as `lmtest::coeftest(fit, vcov = V)` does for a `glm`.
//! [`GlmFit::robust_coefficients_with`] can refer those of a Gaussian fit to
//! Student's t on the residual degrees of freedom instead, as `coeftest`
//! does for an `lm` ([`RobustReference::ResidualT`]); the two agree in large
//! samples.
//!
//! # References
//!
//! 1. Hothorn T, Bretz F, Westfall P. Simultaneous inference in general
//!    parametric models. Biom J. 2008;50(3):346-63.
//! 2. Zeileis A, Hothorn T. Diagnostic checking in regression relationships.
//!    R News. 2002;2(3):7-10.
//! 3. Fox J, Weisberg S. An R Companion to Applied Regression. 3rd ed.
//!    Thousand Oaks: Sage; 2019. Section 5.3.

use epistat_core::{
    Coefficients, Covariance, Estimate, InputError, Interval, Level, NullDistribution, Scale, Test,
    VarianceKind,
};
use epistat_inference::Clusters;
use epistat_inference::wald;
use epistat_stats::dist::{f, normal, t};

use crate::{Error, Family, GlmData, GlmFit, SandwichType};

/// The covariance of the coefficients a test or combination uses.
#[non_exhaustive]
#[derive(Clone, Copy, Debug)]
pub enum WaldVcov<'a> {
    /// The fit's model-based covariance, [`GlmFit::covariance`].
    ModelBased,
    /// The sandwich of [`GlmFit::sandwich_data`] without clusters.
    Robust(SandwichType),
    /// The sandwich of [`GlmFit::sandwich_data`] with the scores summed within
    /// clusters.
    Cluster(&'a Clusters, SandwichType),
}

/// The reference of a joint Wald test.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaldReference {
    /// `W` on the chi-square with `q` degrees of freedom.
    ChiSquare,
    /// `W / q` on the F with `q` and the residual degrees of freedom.
    F,
}

/// The reference of the statistics of the robust coefficient table.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RobustReference {
    /// The standard normal, as `lmtest::coeftest` for a `glm`.
    #[default]
    Normal,
    /// Student's t on the residual degrees of freedom for a Gaussian fit, as
    /// `lmtest::coeftest` for an `lm`; the standard normal for the other
    /// families.
    ResidualT,
}

impl GlmFit {
    /// The covariance `variance` chooses, from the fit and its data.
    fn chosen(&self, data: &GlmData<'_>, variance: WaldVcov<'_>) -> Result<Covariance, Error> {
        match variance {
            WaldVcov::ModelBased => {
                self.check_data(data)?;
                Ok(self.covariance.clone())
            }
            WaldVcov::Robust(kind) => self.sandwich_data(data, None, kind),
            WaldVcov::Cluster(clusters, kind) => self.sandwich_data(data, Some(clusters), kind),
        }
    }

    /// The degrees of freedom of a t reference under `variance`, as the
    /// module describes, or `None` for the normal.
    fn combination_df(&self, variance: WaldVcov<'_>) -> Option<f64> {
        (matches!(variance, WaldVcov::ModelBased)
            && !self.family().fixed_dispersion()
            && self.residual_df > 0)
            .then_some(self.residual_df as f64)
    }

    /// The weight of each coefficient in `combination`, a list of names
    /// with weights; a name may appear once.
    fn weights_of(&self, combination: &[(&str, f64)]) -> Result<Vec<f64>, Error> {
        let mut c = vec![0.0; self.coefficients.len()];
        let mut seen = vec![false; c.len()];
        for (row, &(name, weight)) in combination.iter().enumerate() {
            let j = self.position(name).ok_or(InputError::Domain {
                what: "coefficient name",
                value: row as f64,
                domain: "the names of the fit's coefficients",
                row: Some(row),
            })?;
            if seen[j] {
                return Err(InputError::Duplicate {
                    what: "coefficient names",
                    row,
                }
                .into());
            }
            if !weight.is_finite() {
                return Err(InputError::NotFinite {
                    what: "combination weights",
                    row,
                    column: None,
                }
                .into());
            }
            if weight != 0.0 && self.coefficients[j].is_none() {
                return Err(Error::Aliased { column: j });
            }
            seen[j] = true;
            c[j] = weight;
        }
        Ok(c)
    }

    /// The linear combinations $c^\top \hat\beta$ of the coefficients, each a list of
    /// coefficient names with their weights, with standard errors from
    /// `variance` and intervals at `level`; see the
    /// [module](crate::hypotheses#linear-combinations).
    ///
    /// ```
    /// use epistat_core::Level;
    /// use epistat_glm::hypotheses::WaldVcov;
    /// use epistat_glm::{Family, Glm, Link, Mat};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0];
    /// let smoker = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
    /// let both: Vec<f64> = age.iter().zip(&smoker).map(|(a, s)| a * s).collect();
    /// let y = [3.1, 4.4, 5.9, 3.6, 6.8, 4.2, 3.9, 5.3];
    /// let columns: [&[f64]; 3] = [&age, &smoker, &both];
    /// let x = Mat::from_fn(columns[0].len(), 4, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let data = GlmData::builder(x.as_ref(), &y)
    ///     .names(&["(Intercept)", "age", "smoker", "age:smoker"])
    ///     .build()?;
    /// let fit = Glm::new(Family::Gaussian, Link::Identity).fit_data(&data)?;
    /// // The slope of age among smokers.
    /// let slope = &fit.linear_combinations_data(
    ///     &data,
    ///     &[&[("age", 1.0), ("age:smoker", 1.0)]],
    ///     WaldVcov::ModelBased,
    ///     Level::P95,
    /// )?[0];
    /// let sum = fit.coefficient("age").unwrap() + fit.coefficient("age:smoker").unwrap();
    /// assert!((slope.estimate - sum).abs() < 1e-12);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a name the fit does not have, a name given twice
    /// in one combination, or a weight that is not finite, and when `data`
    /// are not the data of the fit ([`Error::OtherData`] too);
    /// [`Error::Aliased`] for an aliased coefficient with a weight that is
    /// not 0; and the errors of [`GlmFit::sandwich_data`].
    pub fn linear_combinations_data(
        &self,
        data: &GlmData<'_>,
        combinations: &[&[(&str, f64)]],
        variance: WaldVcov<'_>,
        level: Level,
    ) -> Result<Vec<Estimate>, Error> {
        let weights: Vec<Vec<f64>> = combinations
            .iter()
            .map(|c| self.weights_of(c))
            .collect::<Result<_, _>>()?;
        let covariance = self.chosen(data, variance)?;
        let df = self.combination_df(variance);
        let q = match df {
            Some(df) => t::quantile(level.upper_probability(), df),
            None => normal::quantile(level.upper_probability()),
        };
        Ok(weights
            .iter()
            .map(|c| {
                let estimate: f64 = c
                    .iter()
                    .zip(&self.coefficients)
                    .filter(|(w, _)| **w != 0.0)
                    .map(|(w, b)| w * b.unwrap_or(0.0))
                    .sum();
                let se = covariance.quadratic(c).filter(|&v| v >= 0.0).map(f64::sqrt);
                let point = Estimate::point(estimate).with_se(se);
                let Some(se) = se else { return point };
                let p = (se > 0.0).then(|| match df {
                    Some(df) => t::two_sided_p(estimate / se, df),
                    None => normal::two_sided_p(estimate / se),
                });
                point
                    .with_interval(Some(Interval::new(
                        Some(estimate - q * se),
                        Some(estimate + q * se),
                        level,
                    )))
                    .with_p_value(p)
                    .with_scale(Scale::Identity)
            })
            .collect())
    }

    /// The joint Wald test that every combination of `combinations` is 0,
    /// $L\beta = 0$, with the covariance `variance` and the reference
    /// `reference`; see the [module](crate::hypotheses#joint-tests).
    ///
    /// # Errors
    ///
    /// As [`linear_combinations_data`](Self::linear_combinations_data);
    /// [`Error::Input`] for no combinations; [`Error::Undefined`] when the
    /// covariance of the combinations is undefined or, for the F reference,
    /// the fit has no residual degrees of freedom; and [`Error::Inference`]
    /// when $L V L^\top$ is singular or too ill-conditioned to invert.
    pub fn linear_hypothesis_data(
        &self,
        data: &GlmData<'_>,
        combinations: &[&[(&str, f64)]],
        variance: WaldVcov<'_>,
        reference: WaldReference,
    ) -> Result<Test, Error> {
        if combinations.is_empty() {
            return Err(InputError::Empty {
                what: "combinations",
            }
            .into());
        }
        let rows: Vec<Vec<f64>> = combinations
            .iter()
            .map(|c| self.weights_of(c))
            .collect::<Result<_, _>>()?;
        let covariance = self.chosen(data, variance)?;
        let q = rows.len();
        let estimates: Vec<f64> = rows
            .iter()
            .map(|c| {
                c.iter()
                    .zip(&self.coefficients)
                    .filter(|(w, _)| **w != 0.0)
                    .map(|(w, b)| w * b.unwrap_or(0.0))
                    .sum()
            })
            .collect();
        let p = self.coefficients.len();
        let mut values = Vec::with_capacity(q * q);
        for a in &rows {
            for b in &rows {
                let mut total = 0.0;
                for i in (0..p).filter(|&i| a[i] != 0.0) {
                    for j in (0..p).filter(|&j| b[j] != 0.0) {
                        total += a[i]
                            * covariance
                                .get(i, j)
                                .ok_or(Error::Undefined("the covariance of the combinations"))?
                            * b[j];
                    }
                }
                values.push(total);
            }
        }
        let inner = Covariance::from_values(q, &values)?;
        let chi = wald::test(&estimates, &inner)?;
        let statistic = chi
            .statistic()
            .ok_or(Error::Undefined("a Wald statistic"))?;
        let q = q as f64;
        Ok(match reference {
            WaldReference::ChiSquare => chi,
            WaldReference::F => {
                let df2 = self.residual_df as f64;
                if df2 <= 0.0 {
                    return Err(Error::Undefined("residual degrees of freedom"));
                }
                let fvalue = statistic / q;
                Test::new(
                    Some(fvalue),
                    Some(q),
                    Some(f::sf(fvalue, q, df2)),
                    NullDistribution::F { df2 },
                )
            }
        })
    }

    /// The joint Wald test that the coefficients named `names` are all 0,
    /// with the covariance `variance`, as `lmtest::waldtest` of the fit
    /// against the fit without them and `car::linearHypothesis`; see the
    /// [module](crate::hypotheses#joint-tests).
    ///
    /// ```
    /// use epistat_glm::hypotheses::{WaldReference, WaldVcov};
    /// use epistat_glm::{Family, Glm, Link, Mat, SandwichType};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0, 47.0, 36.0];
    /// let b = [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    /// let c = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0];
    /// let y = [1.0, 3.0, 4.0, 1.0, 6.0, 2.0, 2.0, 5.0, 3.0, 2.0];
    /// let columns: [&[f64]; 3] = [&age, &b, &c];
    /// let x = Mat::from_fn(columns[0].len(), 4, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let data = GlmData::builder(x.as_ref(), &y)
    ///     .names(&["(Intercept)", "age", "group b", "group c"])
    ///     .build()?;
    /// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
    /// let test = fit.wald_test_data(
    ///     &data,
    ///     &["group b", "group c"],
    ///     WaldVcov::Robust(SandwichType::Hc3),
    ///     WaldReference::ChiSquare,
    /// )?;
    /// assert_eq!(test.df(), Some(2.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`linear_hypothesis_data`](Self::linear_hypothesis_data).
    pub fn wald_test_data(
        &self,
        data: &GlmData<'_>,
        names: &[&str],
        variance: WaldVcov<'_>,
        reference: WaldReference,
    ) -> Result<Test, Error> {
        if let Some(row) = (1..names.len()).find(|&k| names[..k].contains(&names[k])) {
            return Err(InputError::Duplicate {
                what: "coefficient names",
                row,
            }
            .into());
        }
        let rows: Vec<[(&str, f64); 1]> = names.iter().map(|&name| [(name, 1.0)]).collect();
        let combinations: Vec<&[(&str, f64)]> = rows.iter().map(<[_; 1]>::as_slice).collect();
        self.linear_hypothesis_data(data, &combinations, variance, reference)
    }

    /// The coefficient table of [`robust_coefficients_data`](Self::robust_coefficients_data)
    /// with its statistics referred to the distribution `reference` chooses;
    /// see the [module](crate::hypotheses#the-robust-table).
    ///
    /// ```
    /// use epistat_core::{Level, NullDistribution};
    /// use epistat_glm::hypotheses::RobustReference;
    /// use epistat_glm::{Family, Glm, Link, Mat, SandwichType};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let columns: [&[f64]; 1] = [&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]];
    /// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let y = [1.1, 2.3, 2.8, 4.4, 4.9, 6.2];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Gaussian, Link::Identity).fit_data(&data)?;
    /// let table = fit.robust_coefficients_with_data(
    ///     &data,
    ///     None,
    ///     SandwichType::Hc3,
    ///     Level::P95,
    ///     RobustReference::ResidualT,
    /// )?;
    /// assert_eq!(table.distribution(), NullDistribution::StudentT);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`robust_coefficients_data`](Self::robust_coefficients_data).
    pub fn robust_coefficients_with_data(
        &self,
        data: &GlmData<'_>,
        clusters: Option<&Clusters>,
        kind: SandwichType,
        level: Level,
        reference: RobustReference,
    ) -> Result<Coefficients, Error> {
        let model = self.spec();
        let df = (reference == RobustReference::ResidualT
            && *model.get_family() == Family::Gaussian
            && self.residual_df > 0)
            .then_some(self.residual_df as f64);
        if df.is_none() {
            return self.robust_coefficients_data(data, clusters, kind, level);
        }
        let covariance = self.sandwich_data(data, clusters, kind)?;
        epistat_stats::coefficients(
            self.names(),
            &self.coefficients,
            covariance,
            level,
            VarianceKind::Robust,
            crate::tidy::effect_scale(*model.get_family(), *model.get_link()),
            df,
        )
        .map_err(Error::Table)
    }
}
