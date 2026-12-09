//! The slice forms of stats' specifications, for callers that hold the
//! values already. A table goes through the specification's own door, as
//! [`TTest::test`](crate::ttest::TTest::test).

/// The t-tests on slices, with the settings of a [`TTest`](crate::ttest::TTest).
pub mod ttest {
    use crate::Error;
    use crate::ttest::{TTest, TTestResult};

    /// The one-sample t-test of the mean of `x`, as `t.test(x, mu = mu)`;
    /// see the [module](crate::ttest).
    ///
    /// ```
    /// use epistat_stats::engine::ttest;
    /// use epistat_stats::ttest::TTest;
    ///
    /// let x = [5.1, 4.9, 5.6, 5.8, 6.0, 5.3, 4.7, 5.5];
    /// let result = ttest::one_sample(&TTest::new().mu(5.0), &x)?;
    /// assert_eq!(result.test().df(), Some(7.0));
    /// assert!(result.estimate().interval.unwrap().contains(5.3625) == Some(true));
    /// # Ok::<(), epistat_stats::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for fewer than two values, a value that is NaN or
    /// infinite, or a null value that is not finite; [`Error::Constant`] for
    /// essentially constant values.
    pub fn one_sample(spec: &TTest, x: &[f64]) -> Result<TTestResult, Error> {
        spec.one_sample_data(x)
    }

    /// The paired t-test of the differences $x_i - y_i$, as
    /// `t.test(x, y, paired = TRUE, mu = mu)`; see the
    /// [module](crate::ttest).
    ///
    /// ```
    /// use epistat_stats::engine::ttest;
    /// use epistat_stats::ttest::TTest;
    ///
    /// let before = [140.0, 152.0, 138.0, 147.0, 160.0, 155.0];
    /// let after = [135.0, 150.0, 136.0, 141.0, 152.0, 151.0];
    /// let result = ttest::paired(&TTest::new(), &before, &after)?;
    /// assert!((result.estimate().estimate - 4.5).abs() < 1e-12);
    /// # Ok::<(), epistat_stats::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when `x` and `y` differ in length, and those of
    /// [`one_sample`] for the differences.
    pub fn paired(spec: &TTest, x: &[f64], y: &[f64]) -> Result<TTestResult, Error> {
        spec.paired_data(x, y)
    }

    /// The two-sample t-test of the difference of the means of `x` and `y`,
    /// as `t.test(x, y, var.equal = ..., mu = mu)`, with the variance of
    /// [`TTest::variance`]; see the [module](crate::ttest).
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a value that is NaN or infinite, a null value
    /// that is not finite, and too few values: two in each group for Welch's
    /// test, and one in each and three in all for the pooled test;
    /// [`Error::Constant`] for essentially constant values.
    pub fn two_sample(spec: &TTest, x: &[f64], y: &[f64]) -> Result<TTestResult, Error> {
        spec.two_sample_data(x, y)
    }
}
