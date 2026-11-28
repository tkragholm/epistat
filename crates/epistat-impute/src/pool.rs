use epistat_core::{Covariance, InputError};
use epistat_inference::pooling::{
    Pooled, PooledVector, dfcom_events, dfcom_residual, rubin, rubin_vector,
};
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

/// The complete-data degrees of freedom of the analysis, `dfcom` of
/// `mice::pool`. `Infinite` differs from `mice`, which takes the residual
/// degrees of freedom of a fitted model that has them.
///
/// With finite degrees of freedom the pooled estimate is referred to the t
/// distribution with the Barnard-Rubin degrees of freedom; with infinite
/// ones, to Rubin's large-sample degrees of freedom.
///
/// ```
/// use epistat_impute::Dfcom;
///
/// // a regression of 200 rows on an intercept and two covariates
/// assert_eq!(Dfcom::residual(200, 3), Dfcom::Finite(197.0));
/// ```
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dfcom {
    /// No small-sample correction.
    Infinite,
    /// The given degrees of freedom, finite and above 0.
    Finite(f64),
}

impl Dfcom {
    /// The residual degrees of freedom of a regression of `rows` rows on
    /// `coefficients` coefficients, `rows - coefficients` and at least 1, as
    /// `mice` takes them.
    #[must_use]
    pub fn residual(rows: usize, coefficients: usize) -> Self {
        Self::Finite(dfcom_residual(rows, coefficients))
    }

    /// The degrees of freedom of a Cox model with `events` events and
    /// `coefficients` coefficients, `events - coefficients` and at least 1,
    /// as `mice::get.dfcom` takes them.
    #[must_use]
    pub fn events(events: usize, coefficients: usize) -> Self {
        Self::Finite(dfcom_events(events, coefficients))
    }

    const fn as_option(self) -> Option<f64> {
        match self {
            Self::Infinite => None,
            Self::Finite(d) => Some(d),
        }
    }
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
        if set >= self.m {
            return Err(InputError::NotBelow {
                what: "set",
                value: set as f64,
                limit: self.m as f64,
            }
            .into());
        }
        let data = self.data();
        Ok((0..data.n_columns())
            .map(|j| {
                let mut column: Vec<f64> = (0..data.rows())
                    .map(|r| data.columns()[j].value(r))
                    .collect();
                for (&row, &value) in self.missing_rows[j].iter().zip(&self.values[j][set]) {
                    column[row] = value;
                }
                column
            })
            .collect())
    }

    /// Analyses each completed data set with `analysis` and pools the
    /// estimates by Rubin's rules, with the Barnard-Rubin degrees of freedom
    /// for `dfcom` complete-data degrees of freedom.
    ///
    /// `analysis` returns an [`Analysis`], the estimate with its standard
    /// error or its variance.
    ///
    /// ```
    /// use epistat_impute::{
    ///     Analysis, Column, Dfcom, ImputeOptions, ImputeSpec, Incomplete, Seed, impute,
    /// };
    ///
    /// let x: Vec<f64> = (0..40).map(|i| f64::from(i % 7)).collect();
    /// let missing: Vec<bool> = (0..40).map(|i| i % 6 == 0).collect();
    /// let y: Vec<f64> = x.iter().map(|v| 1.0 + 0.5 * v).collect();
    /// let data = Incomplete::new(
    ///     vec![Column::Continuous(x), Column::Continuous(y)],
    ///     &[missing, vec![false; 40]],
    /// )?;
    /// let spec = ImputeSpec::default_for(&data)?;
    /// let imputed = impute(&data, &spec, &ImputeOptions::default(), Seed(7))?;
    /// // the mean of the first column and its standard error
    /// let pooled = imputed.pool(Dfcom::residual(40, 1), |columns| {
    ///     let x = &columns[0];
    ///     let n = x.len() as f64;
    ///     let mean = x.iter().sum::<f64>() / n;
    ///     let ss = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    ///     Ok::<_, std::convert::Infallible>(Analysis::with_variance(mean, ss / (n - 1.0) / n))
    /// })?;
    /// assert_eq!(pooled.m, 5);
    /// # Ok::<(), epistat_impute::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Analysis`] for an analysis that fails, [`Error::Input`] with
    /// [`InputError::Domain`] for a standard error or variance that is
    /// negative or not finite (its row the data set), and the errors of
    /// [`rubin`](epistat_inference::pooling::rubin).
    pub fn pool<E>(
        &self,
        dfcom: Dfcom,
        analysis: impl Fn(&[Vec<f64>]) -> std::result::Result<Analysis, E>,
    ) -> Result<Pooled>
    where
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let (mut estimates, mut variances) = (Vec::new(), Vec::new());
        for set in 0..self.m {
            let completed = self.completed(set)?;
            let result = analysis(&completed).map_err(|e| Error::Analysis {
                set,
                source: e.into(),
            })?;
            estimates.push(result.estimate());
            variances.push(result.checked_variance(set)?);
        }
        Ok(rubin(&estimates, &variances, dfcom.as_option())?)
    }

    /// As [`pool`](Self::pool) for a vector of estimates and their
    /// covariance, by [`rubin_vector`](epistat_inference::pooling::rubin_vector).
    /// Every data set's analysis gives as many estimates as the first.
    ///
    /// # Errors
    ///
    /// [`Error::Analysis`] for an analysis that fails, [`Error::Input`] with
    /// [`InputError::Length`] for estimates or a covariance of another length
    /// than the first data set's, [`Error::UndefinedCovariance`] for a
    /// covariance with an undefined entry, and the errors of
    /// [`rubin_vector`](epistat_inference::pooling::rubin_vector).
    pub fn pool_vector<E>(
        &self,
        analysis: impl Fn(&[Vec<f64>]) -> std::result::Result<VectorAnalysis, E>,
    ) -> Result<PooledVector>
    where
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let (mut estimates, mut covariances) = (Vec::new(), Vec::new());
        for set in 0..self.m {
            let completed = self.completed(set)?;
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
}
