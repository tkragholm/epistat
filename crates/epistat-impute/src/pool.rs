use epistat_core::check;
use epistat_inference::Error as InferenceError;
use epistat_inference::pooling::{Pooled, PooledVector, rubin, rubin_vector};
use epistat_linalg::{Mat, MatRef};

use epistat_core::InputError;

use crate::error::{Error, Result};
use crate::impute::Imputed;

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

    /// Analyses each completed data set with `analysis`, which returns an
    /// estimate and its variance, and pools them by Rubin's rules with the
    /// Barnard-Rubin degrees of freedom for `dfcom` complete-data degrees of
    /// freedom (`None` for infinite).
    ///
    /// # Errors
    ///
    /// [`Error::Analysis`] for an analysis that fails, and the errors of
    /// [`completed`](Self::completed) and of
    /// [`rubin`](epistat_inference::pooling::rubin).
    pub fn pool<E>(
        &self,
        dfcom: Option<f64>,
        analysis: impl Fn(&[Vec<f64>]) -> std::result::Result<(f64, f64), E>,
    ) -> Result<Pooled>
    where
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let (mut estimates, mut variances) = (Vec::new(), Vec::new());
        for set in 0..self.m {
            let completed = self.completed(set)?;
            let (q, u) = analysis(&completed).map_err(|e| Error::Analysis {
                set,
                source: e.into(),
            })?;
            estimates.push(q);
            variances.push(u);
        }
        Ok(rubin(&estimates, &variances, dfcom)?)
    }

    /// As [`pool`](Self::pool) for `k` estimates and their `k` by `k`
    /// covariance matrix, row-major, by
    /// [`rubin_vector`](epistat_inference::pooling::rubin_vector).
    ///
    /// # Errors
    ///
    /// As [`pool`](Self::pool).
    pub fn pool_vector<E>(
        &self,
        k: usize,
        analysis: impl Fn(&[Vec<f64>]) -> std::result::Result<(Vec<f64>, Vec<f64>), E>,
    ) -> Result<PooledVector>
    where
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let (mut estimates, mut covariances) = (Vec::new(), Vec::new());
        for set in 0..self.m {
            let completed = self.completed(set)?;
            let (q, u) = analysis(&completed).map_err(|e| Error::Analysis {
                set,
                source: e.into(),
            })?;
            estimates.push(q);
            covariances.push(u);
        }
        for (q, u) in estimates.iter().zip(&covariances) {
            check::same_length("estimates", k, q.len()).map_err(InferenceError::from)?;
            check::same_length("covariance", k * k, u.len()).map_err(InferenceError::from)?;
        }
        let q = Mat::from_fn(estimates.len(), k, |i, j| estimates[i][j]);
        let u: Vec<Mat<f64>> = covariances
            .iter()
            .map(|u| Mat::from_fn(k, k, |i, j| u[i * k + j]))
            .collect();
        let views: Vec<MatRef<'_, f64>> = u.iter().map(Mat::as_ref).collect();
        Ok(rubin_vector(q.as_ref(), &views)?)
    }
}
