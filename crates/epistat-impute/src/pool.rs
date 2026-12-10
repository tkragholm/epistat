use core::fmt;

use epistat_core::{
    Acceptances, Coefficients, Col, Covariance, Diagnostics, EffectScale, Estimate, Estimator,
    Fitted, Glance, InputError, Level, Refusal, Scale, Table, Term, TermGroup, Tidy, VarianceKind,
};
use epistat_inference::pooling::{Dfcom, Pooled, PooledVector, rubin, rubin_values, rubin_vector};
use epistat_kernels::math;
use epistat_linalg::convert::covariance_to_mat;
use epistat_linalg::{Mat, MatRef};

use crate::error::{Error, Result, length};
use crate::impute::Imputed;

/// The estimate of one completed data set and its uncertainty, which an
/// analysis passed to [`Imputed::pool`] returns.
///
/// It is built from a standard error or from a variance by a constructor
/// that names which, so the one cannot be passed as the other.
///
/// ```
/// use epistat_impute::Analysis;
///
/// let a = Analysis::with_se(1.5, 0.2);
/// let b = Analysis::with_variance(1.5, 0.04);
/// assert_eq!(a.estimate(), 1.5);
/// assert!((a.variance() - b.variance()).abs() < 1e-15);
/// assert!((b.se() - 0.2).abs() < 1e-15);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Analysis {
    estimate: f64,
    spread: Spread,
}

/// How the uncertainty of an [`Analysis`] was given, kept as given so that a
/// variance reaches the pooling with its own bits.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Spread {
    Se(f64),
    Variance(f64),
}

impl Analysis {
    /// An estimate with its standard error.
    #[must_use]
    pub const fn with_se(estimate: f64, se: f64) -> Self {
        Self {
            estimate,
            spread: Spread::Se(se),
        }
    }

    /// An estimate with its variance, the square of its standard error.
    #[must_use]
    pub const fn with_variance(estimate: f64, variance: f64) -> Self {
        Self {
            estimate,
            spread: Spread::Variance(variance),
        }
    }

    /// The estimate.
    #[must_use]
    pub const fn estimate(&self) -> f64 {
        self.estimate
    }

    /// The variance of the estimate.
    #[must_use]
    pub fn variance(&self) -> f64 {
        match self.spread {
            Spread::Se(se) => se * se,
            Spread::Variance(variance) => variance,
        }
    }

    /// The standard error of the estimate.
    #[must_use]
    pub fn se(&self) -> f64 {
        match self.spread {
            Spread::Se(se) => se,
            Spread::Variance(variance) => variance.sqrt(),
        }
    }

    /// The variance, refused where the standard error or variance given is
    /// negative or not finite; `set` is reported as the row.
    fn checked_variance(&self, set: usize) -> Result<f64> {
        let (what, value) = match self.spread {
            Spread::Se(se) => ("se", se),
            Spread::Variance(variance) => ("variance", variance),
        };
        if value.is_finite() && value >= 0.0 {
            Ok(self.variance())
        } else {
            Err(InputError::Domain {
                what,
                value,
                domain: "[0, inf)",
                row: Some(set),
            }
            .into())
        }
    }
}

/// The estimates of one completed data set and their covariance, which an
/// analysis passed to [`Imputed::pool_vector`] returns.
///
/// ```
/// use epistat_core::Covariance;
/// use epistat_impute::VectorAnalysis;
///
/// let a = VectorAnalysis {
///     estimates: vec![0.3, -1.2],
///     covariance: Covariance::from_values(2, &[0.04, 0.01, 0.01, 0.09])?,
/// };
/// assert_eq!(a.covariance.dim(), a.estimates.len());
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct VectorAnalysis {
    /// The estimates.
    pub estimates: Vec<f64>,
    /// Their covariance, one row and column per estimate, every entry
    /// defined.
    pub covariance: Covariance,
}

impl Imputed {
    /// The completed data of set `set`: every column as numbers (a binary or
    /// categorical value as its code), observed values from the data that
    /// were imputed and missing cells from the imputation.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `set` is not below the number of data sets
    /// ([`InputError::NotBelow`]).
    #[expect(
        clippy::cast_precision_loss,
        reason = "the set number is reported, not computed with"
    )]
    pub fn completed(&self, set: usize) -> Result<Vec<Vec<f64>>> {
        if set >= self.m() {
            return Err(InputError::NotBelow {
                what: "set",
                value: set as f64,
                limit: self.m() as f64,
            }
            .into());
        }
        let data = self.data();
        Ok((0..data.n_columns())
            .map(|j| {
                let mut column: Vec<f64> = (0..data.rows())
                    .map(|r| data.columns()[j].value(r))
                    .collect();
                for (&row, &value) in self.missing_rows()[j].iter().zip(&self.values()[j][set]) {
                    column[row] = value;
                }
                column
            })
            .collect())
    }

    /// Analyses each completed data set, as the table
    /// [`table`](Self::table) gives, with `analysis` and pools the estimates
    /// by Rubin's rules, with the Barnard-Rubin degrees of freedom for
    /// `dfcom` complete-data degrees of freedom.
    ///
    /// `analysis` returns an [`Analysis`], the estimate with its standard
    /// error or its variance.
    ///
    /// ```
    /// use epistat_core::{InputError, Role, Seed, Table};
    /// use epistat_impute::{Analysis, Dfcom, Impute};
    ///
    /// let x: Vec<Option<f64>> =
    ///     (0..40).map(|i| (i % 6 != 0).then(|| f64::from(i % 7))).collect();
    /// let y: Vec<f64> = (0..40).map(|i| 1.0 + 0.5 * f64::from(i % 7)).collect();
    /// let data = Table::builder().col("x", &x).col("y", &y).build()?;
    /// let imputed = Impute::new(Seed(7)).apply(&data)?;
    /// // the mean of x and its standard error
    /// let pooled = imputed.pool(Dfcom::residual(40, 1), |table| {
    ///     let x = Role::new("analysis", "x").numeric(table)?;
    ///     let x = x.values();
    ///     let n = x.len() as f64;
    ///     let mean = x.iter().sum::<f64>() / n;
    ///     let ss = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>();
    ///     Ok::<_, InputError>(Analysis::with_variance(mean, ss / (n - 1.0) / n))
    /// })?;
    /// assert_eq!(pooled.m(), 5);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Analysis`] for an analysis that fails, [`Error::Input`] with
    /// [`InputError::Domain`] for a standard error or variance that is
    /// negative or not finite (its row the data set), and the errors of
    /// [`rubin_values`].
    pub fn pool<E>(
        &self,
        dfcom: Dfcom,
        analysis: impl Fn(&Table<'_>) -> std::result::Result<Analysis, E>,
    ) -> Result<Pooled>
    where
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let (mut estimates, mut variances) = (Vec::new(), Vec::new());
        for set in 0..self.m() {
            let completed = self.table(set)?;
            let result = analysis(&completed).map_err(|e| Error::Analysis {
                set,
                source: e.into(),
            })?;
            estimates.push(result.estimate());
            variances.push(result.checked_variance(set)?);
        }
        Ok(rubin_values(&estimates, &variances, dfcom)?)
    }

    /// As [`pool`](Self::pool) for a vector of estimates and their
    /// covariance, by [`rubin_vector`]. Every data set's analysis gives as
    /// many estimates as the first.
    ///
    /// # Errors
    ///
    /// [`Error::Analysis`] for an analysis that fails, [`Error::Input`] with
    /// [`InputError::Length`] for estimates or a covariance of another length
    /// than the first data set's, [`Error::UndefinedCovariance`] for a
    /// covariance with an undefined entry, and the errors of
    /// [`rubin_vector`].
    pub fn pool_vector<E>(
        &self,
        analysis: impl Fn(&Table<'_>) -> std::result::Result<VectorAnalysis, E>,
    ) -> Result<PooledVector>
    where
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let (mut estimates, mut covariances) = (Vec::new(), Vec::new());
        for set in 0..self.m() {
            let completed = self.table(set)?;
            let result = analysis(&completed).map_err(|e| Error::Analysis {
                set,
                source: e.into(),
            })?;
            let k = estimates.first().map_or(result.estimates.len(), Vec::len);
            length("estimates", k, result.estimates.len())?;
            length("covariance", k, result.covariance.dim())?;
            let covariance =
                covariance_to_mat(&result.covariance).ok_or(Error::UndefinedCovariance { set })?;
            estimates.push(result.estimates);
            covariances.push(covariance);
        }
        let k = estimates.first().map_or(0, Vec::len);
        let q = Mat::from_fn(estimates.len(), k, |i, j| estimates[i][j]);
        let views: Vec<MatRef<'_, f64>> = covariances.iter().map(Mat::as_ref).collect();
        Ok(rubin_vector(q.as_ref(), &views)?)
    }

    /// Fits `spec` to each completed data set and pools every coefficient
    /// of its table by Rubin's rules, term by term on the coefficient scale,
    /// as `mice::pool(with(imp, model))`. Its [`Tidy`] table refers each
    /// coefficient to t on its own Barnard-Rubin degrees of freedom for
    /// `dfcom` complete-data degrees of freedom, at the level of the fits'
    /// tables and with their variance. The covariance between two
    /// coefficients is the entry of Rubin's total covariance matrix
    /// $T = \bar U + (1 + 1/m) B$ of [`rubin_vector`], so contrasts between
    /// terms have a variance; it is undefined when a fit's covariance has an
    /// undefined entry.
    ///
    /// ```
    /// use epistat_core::{Seed, Table, Tidy};
    /// use epistat_glm::{Glm, Link};
    /// use epistat_impute::{Dfcom, Impute};
    /// use epistat_linalg::design::Terms;
    ///
    /// let x: Vec<Option<f64>> =
    ///     (0..60).map(|i| (i % 7 != 0).then(|| f64::from(i % 9))).collect();
    /// let y: Vec<f64> = (0..60).map(|i| 0.5 + 0.3 * f64::from(i % 9) + f64::from(i % 4) / 5.0).collect();
    /// let data = Table::builder().col("x", &x).col("y", &y).build()?;
    /// let imputed = Impute::new(Seed(11)).apply(&data)?;
    /// let model = Glm::gaussian(Link::Identity).outcome("y").terms(Terms::new().numeric("x"));
    /// let pooled = imputed.pool_fits(&model, Dfcom::residual(60, 2))?;
    /// assert!(pooled.estimate("x")?.se.is_some());
    /// assert!(pooled.tidy()?.get("x").and_then(|term| term.df).is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Fit`] for a fit that fails or is refused, or whose table
    /// cannot be formed, with the fit's own concept; [`Error::Terms`] for a
    /// fit whose coefficients differ from the first's; [`Error::Input`] for
    /// a coefficient without an estimate or standard error in some data set;
    /// and the errors of [`rubin`] and [`rubin_vector`].
    pub fn pool_fits<S>(&self, spec: &S, dfcom: Dfcom) -> Result<PooledFit>
    where
        S: Estimator,
        S::Error: From<Refusal>,
        S::Fit: Tidy,
    {
        let mut names: Vec<String> = Vec::new();
        let mut columns: Vec<Vec<Estimate>> = Vec::new();
        let mut covariances: Option<Vec<Mat<f64>>> = Some(Vec::with_capacity(self.m()));
        let mut first = None;
        for set in 0..self.m() {
            let completed = self.table(set)?;
            let fit = spec.fit(&completed).map_err(|e| Error::Fit {
                set,
                error: Box::new(e.into_error()),
            })?;
            let table = fit.tidy().map_err(|e| Error::Fit {
                set,
                error: Box::new(e),
            })?;
            let terms = table.terms();
            if set == 0 {
                names = terms.iter().map(|t| t.name.clone()).collect();
                columns = vec![Vec::with_capacity(self.m()); names.len()];
            } else if terms.len() != names.len()
                || terms.iter().zip(&names).any(|(t, n)| &t.name != n)
            {
                return Err(Error::Terms { set });
            }
            for (k, term) in terms.iter().enumerate() {
                let estimate = term.estimate.ok_or_else(|| InputError::Missing {
                    role: "coefficient",
                    name: term.name.clone(),
                    row: set,
                })?;
                columns[k].push(estimate);
            }
            covariances = covariances.and_then(|mut all| {
                all.push(covariance_to_mat(table.covariance())?);
                Some(all)
            });
            if set == 0 {
                first = Some(table);
            }
        }
        let pooled = columns
            .iter()
            .map(|estimates| rubin(estimates, dfcom))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let total = match covariances {
            Some(covariances) if !names.is_empty() => {
                // Each estimate on the scale of its covariance, as `rubin`
                // takes it, which refused a log-scale estimate that is not
                // positive.
                let q = Mat::from_fn(self.m(), names.len(), |set, k| {
                    let estimate = &columns[k][set];
                    match estimate.scale {
                        Scale::Log => math::ln(estimate.estimate),
                        _ => estimate.estimate,
                    }
                });
                let views: Vec<MatRef<'_, f64>> = covariances.iter().map(Mat::as_ref).collect();
                Some(rubin_vector(q.as_ref(), &views)?.total)
            }
            _ => None,
        };
        let first = first.as_ref();
        Ok(PooledFit {
            names,
            pooled,
            total,
            level: first.map_or(Level::P95, Coefficients::level),
            variance: first.map_or(VarianceKind::ModelBased, Coefficients::variance),
            effect: first.map_or(EffectScale::Identity, Coefficients::effect),
            form: first.and_then(|t| t.variance_form().map(str::to_owned)),
            groups: first.map_or_else(Vec::new, |t| t.groups().to_vec()),
            n: self.data().rows(),
            diagnostics: Diagnostics::new(Acceptances::none()),
        })
    }
}

/// The coefficients of a model pooled over imputed data sets by
/// [`Imputed::pool_fits`], with the variance components of each.
///
/// Its [`Tidy`] table is a [`Coefficients`] whose terms are referred to t on
/// their own Barnard-Rubin degrees of freedom. Its covariance holds the
/// pooled variance of each coefficient on the diagonal and, off it, the
/// entries of Rubin's total covariance matrix, so a contrast between two
/// coefficients has a variance. The within
/// and between variances and the fraction of missing information of each
/// coefficient, which a coefficient table does not hold, are in
/// [`get`](Self::get) and in the long table.
#[derive(Clone, Debug, PartialEq)]
pub struct PooledFit {
    names: Vec<String>,
    pooled: Vec<Pooled>,
    /// Rubin's total covariance matrix, `None` when a fit's covariance has
    /// an undefined entry.
    total: Option<Covariance>,
    level: Level,
    variance: VarianceKind,
    effect: EffectScale,
    form: Option<String>,
    groups: Vec<TermGroup>,
    n: usize,
    diagnostics: Diagnostics,
}

impl PooledFit {
    /// The names of the coefficients, in the order of the fits' tables.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The pooled coefficient `name`, with its variance components, `None`
    /// for a name the fits do not have.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Pooled> {
        let k = self.names.iter().position(|n| n == name)?;
        self.pooled.get(k)
    }

    /// The number of imputed data sets pooled.
    #[must_use]
    pub fn m(&self) -> usize {
        self.pooled
            .first()
            .map_or(0, epistat_inference::pooling::Pooled::m)
    }
}

impl Tidy for PooledFit {
    /// The pooled coefficients with intervals at `level` on each term's
    /// Barnard-Rubin degrees of freedom. A term pooled on infinite degrees
    /// of freedom is referred to the normal.
    ///
    /// # Errors
    ///
    /// [`Error::Variance`] for a variance other than the one the fits
    /// reported, and [`Error::Input`] when the table cannot be formed.
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        if variance != self.variance {
            return Err(Error::Variance {
                asked: variance,
                pooled: self.variance,
            });
        }
        let k = self.pooled.len();
        let mut terms = Vec::with_capacity(k);
        let mut df = Vec::with_capacity(k);
        // The diagonal is each term's own pool, whose variance comes from
        // the standard errors, as the estimate, df and fmi do.
        let mut values: Vec<Option<f64>> = (0..k * k)
            .map(|e| self.total.as_ref().and_then(|t| t.get(e / k, e % k)))
            .collect();
        for (j, (name, pooled)) in self.names.iter().zip(&self.pooled).enumerate() {
            let estimate = pooled.to_estimate(level);
            let statistic = pooled.se().map(|se| pooled.estimate() / se);
            terms.push(Term::new(name.clone(), Some(estimate), statistic));
            df.push(pooled.df().filter(|df| df.is_finite()));
            values[j * k + j] = Some(pooled.total());
        }
        let table = Coefficients::new(
            terms,
            Covariance::new(k, values)?,
            level,
            self.variance,
            self.effect,
        )?
        .with_term_df(df)?
        .with_groups(self.groups.clone())?;
        Ok(match &self.form {
            Some(form) => table.with_variance_form(form.clone()),
            None => table,
        })
    }

    fn default_variance(&self) -> VarianceKind {
        self.variance
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for PooledFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The rows of the data that was imputed.
    fn glance(&self) -> Glance {
        Glance::new(self.n, self.n)
    }

    /// The pooled table as [`Coefficients::to_table`] gives it, with a `df`
    /// column and a last column `fmi`, the fraction of missing information
    /// of each coefficient. An undefined number is a null.
    fn to_table(&self) -> Table<'static> {
        let table = self.tidy_table();
        if table.n_rows() != self.pooled.len() {
            return table;
        }
        let fmi: Vec<Option<f64>> = self
            .pooled
            .iter()
            .map(epistat_inference::pooling::Pooled::fmi)
            .collect();
        table
            .with_column("fmi", Col::from_options(&fmi))
            .expect("a column of the table's length and a new name")
    }
}

impl fmt::Display for PooledFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Pooled over {} imputed data sets by Rubin's rules",
            self.m()
        )?;
        match self.tidy() {
            Ok(table) => write!(f, "{table}")?,
            Err(error) => write!(f, "No coefficient table: {error}.")?,
        }
        let fmi: Vec<String> = self
            .names
            .iter()
            .zip(&self.pooled)
            .filter_map(|(name, pooled)| pooled.fmi().map(|fmi| format!("{name} {fmi:.3}")))
            .collect();
        if !fmi.is_empty() {
            write!(f, "\nFraction of missing information: {}.", fmi.join(", "))?;
        }
        Ok(())
    }
}
