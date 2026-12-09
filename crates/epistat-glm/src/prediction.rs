//! Predictions of a fitted generalised linear model on new rows with their
//! standard errors and confidence intervals, as R's
//! `predict(fit, newdata, type = "link", se.fit = TRUE)` gives them.
//!
//! # Method
//!
//! For a new row $x$ with offset $o$, the linear predictor is
//! $\eta = x^\top \hat\beta + o$, formed as
//! [`GlmFit::linear_predictor_at`](crate::GlmFit::linear_predictor_at)
//! forms it, so that on the rows of the fit it is the fit's own. With $V$ a
//! covariance of the coefficients, by default the fit's
//! $\hat\phi (X^\top W X)^{-1}$, the standard error of $\eta$ is
//!
//! $$
//! \mathrm{se}(\eta) = \sqrt{x^\top V x}
//! $$
//!
//! over the columns that are not aliased; an aliased coefficient enters $\eta$
//! as 0 and its column is left out of the form, as R's `predict.lm` does for
//! a fit that is not of full rank. The interval is formed on the scale of
//! the link and carried to the scale of the response by the inverse link,
//!
//! $$
//! \bigl\lbrack g^{-1}(\eta - q \thinspace \mathrm{se}(\eta)), \thickspace g^{-1}(\eta + q \thinspace \mathrm{se}(\eta)) \bigr\rbrack
//! $$
//!
//! which keeps it inside the range of the mean (a probability inside
//! $(0, 1)$, a rate above 0), where an interval formed on the scale of the
//! mean need not stay. Every link of the crate is increasing, so the limits
//! keep their order. $q$ is the quantile of Student's t on the residual
//! degrees of freedom when the dispersion is estimated and the covariance is
//! the fit's, as the coefficient table refers its statistics, and of the
//! standard normal otherwise. The standard error of the mean is that of the
//! delta method, $\lvert \mu^{\prime}(\eta) \rvert \thinspace \mathrm{se}(\eta)$,
//! R's `se.fit` for `type = "response"`.
//!
//! A covariance that is undefined, as the model-based one of a fit under
//! sampling weights, gives standard errors and intervals of `None`.
//!
//! # References
//!
//! 1. McCullagh P, Nelder JA. Generalized Linear Models. 2nd ed. London:
//!    Chapman and Hall; 1989.
//! 2. R Core Team. Predict method for GLM fits: `predict.glm`. Help page of
//!    the stats package of R.

use epistat_core::{Covariance, Interval, Level};
use epistat_linalg::MatRef;
use epistat_stats::dist::{normal, t};

use crate::columns::{column_slices, contiguous_copy, rows};
use crate::{Error, GlmFit};

/// The predictions of a fit on new rows, one value per row; see the
/// [module](self).
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Predictions {
    /// The linear predictor $\eta = x^\top \hat\beta + o$.
    pub link: Vec<f64>,
    /// The standard error of $\eta$, `None` where the covariance is undefined.
    pub link_se: Vec<Option<f64>>,
    /// The mean $\mu = g^{-1}(\eta)$.
    pub mean: Vec<f64>,
    /// The standard error of $\mu$ by the delta method,
    /// $\lvert \mu^{\prime}(\eta) \rvert \thinspace \mathrm{se}(\eta)$.
    pub mean_se: Vec<Option<f64>>,
    /// The interval of the mean, the interval of $\eta$ carried through the
    /// inverse link.
    pub interval: Vec<Option<Interval>>,
}

impl GlmFit {
    /// The predictions of the fit on the rows of `x`, with the offset
    /// `offset` (0 when `None`), their standard errors from the fit's
    /// covariance and intervals at `level`; see the [module](crate::prediction).
    ///
    /// ```
    /// use epistat_core::Level;
    /// use epistat_glm::{Family, Glm, Link, Mat};
    /// use epistat_glm::engine::GlmData;
    ///
    /// let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0];
    /// let columns: [&[f64]; 1] = [&age];
    /// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let y = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Binomial, Link::Logit).fit_data(&data)?;
    /// let columns: [&[f64]; 1] = [&[35.0, 55.0]];
    /// let new = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
    /// let p = fit.predictions(new.as_ref(), None, Level::P95)?;
    /// let interval = p.interval[1].expect("an interval");
    /// assert!(interval.lower.unwrap() < p.mean[1] && p.mean[1] < interval.upper.unwrap());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `x` does not have one column per coefficient,
    /// `offset` not one value per row of `x`, or either holds a value that
    /// is not finite.
    pub fn predictions(
        &self,
        x: MatRef<'_, f64>,
        offset: Option<&[f64]>,
        level: Level,
    ) -> Result<Predictions, Error> {
        let family = self.family();
        let df =
            (!family.fixed_dispersion() && self.residual_df > 0).then_some(self.residual_df as f64);
        self.predict_with(x, offset, &self.covariance, level, df)
    }

    /// [`predictions`](Self::predictions) with the standard errors from
    /// `covariance`, such as a sandwich of [`GlmFit::sandwich`], and intervals
    /// from the standard normal.
    ///
    /// # Errors
    ///
    /// As [`predictions`](Self::predictions), and [`Error::Input`] when
    /// `covariance` is not one row and column per coefficient.
    pub fn predictions_with(
        &self,
        x: MatRef<'_, f64>,
        offset: Option<&[f64]>,
        covariance: &Covariance,
        level: Level,
    ) -> Result<Predictions, Error> {
        crate::error::length(
            "covariance dimension",
            self.coefficients.len(),
            covariance.dim(),
        )?;
        self.predict_with(x, offset, covariance, level, None)
    }

    /// The predictions with `covariance` and a t quantile on `df` degrees of
    /// freedom, or the normal one without.
    pub(crate) fn predict_with(
        &self,
        x: MatRef<'_, f64>,
        offset: Option<&[f64]>,
        covariance: &Covariance,
        level: Level,
        df: Option<f64>,
    ) -> Result<Predictions, Error> {
        let model = self.spec();
        let link = *model.get_link();
        let eta = self.linear_predictor_at(x, offset)?;
        let q = match df {
            Some(df) => t::quantile(level.upper_probability(), df),
            None => normal::quantile(level.upper_probability()),
        };
        let p = self.coefficients.len();
        let copy = contiguous_copy(x);
        let columns = column_slices(x, &copy);
        let n = x.nrows();
        let mut out = Predictions {
            link: Vec::new(),
            link_se: vec![None; n],
            mean: vec![0.0; n],
            mean_se: vec![None; n],
            interval: vec![None; n],
        };
        rows::chunks4(
            &mut out.mean,
            &mut out.link_se,
            &mut out.mean_se,
            &mut out.interval,
            |at, mean, link_se, mean_se, interval| {
                let mut row = vec![0.0; p];
                for k in 0..mean.len() {
                    let i = at + k;
                    for (j, value) in row.iter_mut().enumerate() {
                        *value = if self.coefficients[j].is_some() {
                            columns[j][i]
                        } else {
                            0.0
                        };
                    }
                    let eta = eta[i];
                    let (m, slope) = link.inverse_and_derivative(eta);
                    let se = covariance
                        .quadratic(&row)
                        .filter(|&v| v >= 0.0)
                        .map(f64::sqrt);
                    mean[k] = m;
                    link_se[k] = se;
                    mean_se[k] = se.map(|se| slope.abs() * se);
                    interval[k] = se.map(|se| {
                        Interval::new(
                            Some(link.inverse(eta - q * se)),
                            Some(link.inverse(eta + q * se)),
                            level,
                        )
                    });
                }
            },
        );
        out.link = eta;
        Ok(out)
    }
}
