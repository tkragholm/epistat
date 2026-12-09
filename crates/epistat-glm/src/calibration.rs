//! Calibration of predicted risks of a binary outcome: the Hosmer-Lemeshow
//! test with its table of observed and expected events by groups of risk, as
//! `ResourceSelection::hoslem.test`, and the calibration intercept and slope,
//! as `rms::val.prob`.
//!
//! # Groups
//!
//! [`Grouping::Quantiles`], the default with 10 groups, cuts the risks at
//! their type 7 quantiles at $0, 1/g, \dots, 1$, drops repeated cut points
//! and puts each row in the group $(b_{k-1}, b_k \rbrack$, the first also
//! holding $b_0$, as `hoslem.test` does with `cut(include.lowest = TRUE)`. These are
//! the groups of [`epistat_stats::cut::Cut`], which
//! `epistat_survival::metrics::calibration` also uses. Rows of equal risk are
//! always in one group, so the groups can differ in size, and with heavy ties
//! there are fewer than $g$. When the risks take no more distinct values than
//! there are cut points, each distinct risk is a group of its own, where
//! `cut` would still cut at the quantiles.
//!
//! [`Grouping::EqualSize`] sorts the rows by risk, rows of equal risk in
//! their order in the data, and puts the row of rank $r$, counted from 0 of
//! $n$, in group $\lfloor r g / n \rfloor$: the "deciles of risk" of Hosmer and
//! Lemeshow, of sizes that differ by at most one, at the cost of splitting
//! rows of equal risk between neighbouring groups by their order.
//!
//! # Test
//!
//! With $m_k$ rows in group $k$, $O_k$ events and $E_k$ the sum of the
//! predicted risks, over the $G$ groups that hold a row:
//!
//! $$
//! C = \sum_k \Big(\frac{(O_k - E_k)^2}{E_k} + \frac{(O_k - E_k)^2}{m_k - E_k}\Big)
//!   = \sum_k \frac{(O_k - E_k)^2}{E_k (1 - E_k / m_k)},
//! $$
//!
//! the sum over both columns of the table of events and non-events that
//! `hoslem.test` forms, referred to a $\chi^2$ distribution on $G - 2$
//! degrees of freedom. The statistic is `None` when a group has $E_k = 0$
//! or $E_k = m_k$, where a term is undefined, and the p-value is `None`
//! below three groups. The ratio $O_k / E_k$ of each group is `None` where
//! $E_k = 0$.
//!
//! # Intercept and slope
//!
//! [`calibration_line`] fits the logistic regressions
//!
//! $$
//! \operatorname{logit} \Pr(y = 1) = a + b \operatorname{logit}(p),
//! \qquad
//! \operatorname{logit} \Pr(y = 1) = a_L + \operatorname{logit}(p),
//! $$
//!
//! the first with intercept $a$ and slope $b$, the second with the
//! calibration in the large $a_L$, by [`Glm`] with its default controls. $a$
//! and $b$ are `rms::val.prob`'s `Intercept` and `Slope`; $a_L$ is the
//! intercept with the slope fixed at 1, as
//! `glm(y ~ 1, offset = qlogis(p), family = binomial)`. Predictions that
//! are right on average have $a_L = 0$, and predictions that are right at
//! every level $a = 0$ and $b = 1$; $b \lt 1$ means predictions too extreme.
//! The unreliability test of `val.prob`, $U$, is the likelihood ratio of
//! $a = 0, b = 1$, on 2 degrees of freedom:
//!
//! $$
//! U = D(p) - D(\hat a, \hat b), \qquad
//! D(p) = -2 \sum_i \big(y_i \log p_i + (1 - y_i) \log(1 - p_i)\big),
//! $$
//!
//! with $D(\hat a, \hat b)$ the deviance of the first fit, and $U$ taken as 0
//! when rounding makes it negative.
//! The estimates carry Wald intervals from the model-based standard errors,
//! and their p-values test the value 0, as every
//! [`Estimate`] does: for the slope the test of
//! interest is $U$.
//!
//! # References
//!
//! 1. Hosmer DW, Lemeshow S. Goodness of fit tests for the multiple logistic
//!    regression model. Commun Stat Theory Methods. 1980;9(10):1043-69.
//! 2. Hosmer DW, Lemeshow S, Sturdivant RX. Applied Logistic Regression. 3rd
//!    ed. Hoboken: Wiley; 2013. Section 5.2.2.
//! 3. Cox DR. Two further applications of a model for binary regression.
//!    Biometrika. 1958;45(3-4):562-5.
//! 4. Harrell FE. Regression Modeling Strategies. 2nd ed. Cham: Springer;
//!    2015. Section 10.11.
//! 5. Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW.
//!    Calibration: the Achilles heel of predictive analytics. BMC Med.
//!    2019;17:230.

use epistat_core::{Estimate, InputError, Level, Test, check};
use epistat_linalg::Mat;
use epistat_stats::cut::Cut;
use epistat_stats::dist::chi_square;
use epistat_stats::logistic::logit;
use epistat_stats::wald;

use crate::{Error, Family, Glm, GlmData, GlmFit, Link};

/// How the rows are divided into groups of risk; see the [module](self).
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grouping {
    /// At the quantiles of the risks, rows of equal risk together, as
    /// `hoslem.test`. At least 1 group.
    Quantiles(usize),
    /// Groups of equal size by rank, rows of equal risk in data order. At
    /// least 1 group.
    EqualSize(usize),
}

impl Default for Grouping {
    /// Ten groups at the quantiles, `hoslem.test`'s default.
    fn default() -> Self {
        Self::Quantiles(10)
    }
}

/// One group of risk, a row of the calibration table.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct RiskGroup {
    /// The lower cut point, or for groups of equal size the smallest risk.
    pub lower: f64,
    /// The upper cut point, or for groups of equal size the largest risk.
    pub upper: f64,
    /// The number of rows.
    pub n: usize,
    /// The number of events, $O$.
    pub observed: f64,
    /// The sum of the predicted risks, $E$.
    pub expected: f64,
    /// $O / E$, `None` where $E$ is 0.
    pub ratio: Option<f64>,
}

impl RiskGroup {
    /// The observed risk, $O / n$.
    #[must_use]
    pub fn observed_risk(&self) -> f64 {
        self.observed / self.n as f64
    }

    /// The mean predicted risk, $E / n$.
    #[must_use]
    pub fn predicted_risk(&self) -> f64 {
        self.expected / self.n as f64
    }
}

/// The Hosmer-Lemeshow test and its table.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct HosmerLemeshow {
    /// The groups that hold a row, by ascending risk.
    pub groups: Vec<RiskGroup>,
    /// The test on $G - 2$ degrees of freedom.
    pub test: Test,
}

/// The calibration intercept and slope of [`calibration_line`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibrationLine {
    /// The intercept $a$ of the recalibration $a + b \operatorname{logit}(p)$.
    pub intercept: Estimate,
    /// The slope $b$.
    pub slope: Estimate,
    /// The intercept $a_L$ with the slope fixed at 1.
    pub in_the_large: Estimate,
    /// The likelihood ratio test of $a = 0, b = 1$, `val.prob`'s $U$.
    pub unreliability: Test,
}

const ZERO: u64 = 0.0_f64.to_bits();
const ONE: u64 = 1.0_f64.to_bits();
const NEGATIVE_ZERO: u64 = (-0.0_f64).to_bits();

/// The group of each row and the bounds of each group.
type Assignment = (Vec<usize>, Vec<(f64, f64)>);

/// Checks an outcome of 0 and 1 and risks in `[0, 1]` of the same length.
fn check_binary(y: &[f64], risk: &[f64]) -> Result<(), Error> {
    check::non_empty("y", y.len())?;
    crate::error::length("risk", y.len(), risk.len())?;
    if let Some(row) = y
        .iter()
        .position(|&v| !matches!(v.to_bits(), ZERO | NEGATIVE_ZERO | ONE))
    {
        return Err(Error::Response { row, value: y[row] });
    }
    crate::error::finite("risk", risk)?;
    if let Some(row) = risk.iter().position(|p| !(0.0..=1.0).contains(p)) {
        return Err(InputError::Domain {
            what: "risk",
            value: risk[row],
            domain: "[0, 1]",
            row: Some(row),
        }
        .into());
    }
    Ok(())
}

/// The group of each row, from 0, and the bounds of each group.
fn assign(risk: &[f64], grouping: Grouping) -> Result<Assignment, Error> {
    let n = risk.len();
    match grouping {
        Grouping::Quantiles(0) | Grouping::EqualSize(0) => Err(InputError::Domain {
            what: "groups",
            value: 0.0,
            domain: "at least 1",
            row: None,
        }
        .into()),
        Grouping::Quantiles(g) => {
            let cut = Cut::at_quantiles(risk, g).ok_or(InputError::Empty { what: "risk" })?;
            let group = risk
                .iter()
                .enumerate()
                .map(|(row, &p)| {
                    cut.group(p).ok_or(InputError::Domain {
                        what: "risk",
                        value: p,
                        domain: "within the quantiles of the risks",
                        row: Some(row),
                    })
                })
                .collect::<Result<_, _>>()?;
            let bounds = (0..cut.len()).map(|k| cut.bounds(k)).collect();
            Ok((group, bounds))
        }
        Grouping::EqualSize(g) => {
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| risk[a].total_cmp(&risk[b]));
            let mut group = vec![0; n];
            let mut bounds = vec![(f64::INFINITY, f64::NEG_INFINITY); g];
            for (rank, &row) in order.iter().enumerate() {
                let k = rank * g / n;
                group[row] = k;
                bounds[k] = (bounds[k].0.min(risk[row]), bounds[k].1.max(risk[row]));
            }
            Ok((group, bounds))
        }
    }
}

/// The Hosmer-Lemeshow test of the predicted risks `risk` against the
/// outcomes `y`, 0 or 1, with the table of observed and expected events by
/// group of risk; see the [module](self).
///
/// ```
/// use epistat_glm::calibration::{Grouping, hosmer_lemeshow};
///
/// let y = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0];
/// let risk = [0.1, 0.2, 0.3, 0.3, 0.5, 0.6, 0.4, 0.8, 0.2, 0.9];
/// let hl = hosmer_lemeshow(&y, &risk, Grouping::Quantiles(4))?;
/// assert_eq!(hl.groups.iter().map(|g| g.n).sum::<usize>(), 10);
/// assert_eq!(hl.test.df(), Some(hl.groups.len() as f64 - 2.0));
/// # Ok::<(), epistat_glm::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for no rows, risks of another length, a risk that is not
/// finite or outside `[0, 1]`, or no groups; [`Error::Response`] for an
/// outcome other than 0 and 1.
pub fn hosmer_lemeshow(
    y: &[f64],
    risk: &[f64],
    grouping: Grouping,
) -> Result<HosmerLemeshow, Error> {
    check_binary(y, risk)?;
    let (group, bounds) = assign(risk, grouping)?;
    let k = bounds.len();
    let (mut n, mut observed, mut expected) = (vec![0_usize; k], vec![0.0; k], vec![0.0; k]);
    for (i, &g) in group.iter().enumerate() {
        n[g] += 1;
        observed[g] += y[i];
        expected[g] += risk[i];
    }
    let groups: Vec<RiskGroup> = (0..k)
        .filter(|&g| n[g] > 0)
        .map(|g| RiskGroup {
            lower: bounds[g].0,
            upper: bounds[g].1,
            n: n[g],
            observed: observed[g],
            expected: expected[g],
            ratio: (expected[g] > 0.0).then(|| observed[g] / expected[g]),
        })
        .collect();
    let statistic = groups
        .iter()
        .map(|g| {
            let m = g.n as f64;
            let (events, non_events) = (g.expected, m - g.expected);
            (events > 0.0 && non_events > 0.0).then(|| {
                let d = g.observed - g.expected;
                d * d / events + d * d / non_events
            })
        })
        .sum::<Option<f64>>();
    let df = groups.len() as f64 - 2.0;
    let p_value = statistic
        .filter(|_| df >= 1.0)
        .map(|c| chi_square::sf(c, df));
    Ok(HosmerLemeshow {
        groups,
        test: Test::chi_square(statistic, df.max(0.0), p_value),
    })
}

/// The calibration intercept and slope of the predicted risks `risk` against
/// the outcomes `y`, 0 or 1, the intercept with the slope fixed at 1, and
/// the unreliability test, with Wald intervals at `level`; see the
/// [module](self#intercept-and-slope).
///
/// ```
/// use epistat_core::Level;
/// use epistat_glm::calibration::calibration_line;
///
/// let y = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
/// let risk = [0.1, 0.2, 0.3, 0.3, 0.5, 0.6, 0.4, 0.8, 0.2, 0.9, 0.7, 0.5];
/// let line = calibration_line(&y, &risk, Level::P95)?;
/// assert!(line.slope.estimate > 0.0);
/// assert_eq!(line.unreliability.df(), Some(2.0));
/// # Ok::<(), epistat_glm::Error>(())
/// ```
///
/// # Errors
///
/// As [`hosmer_lemeshow`], [`Error::Input`] for a risk of exactly 0 or 1,
/// whose logit is infinite, and the errors of [`Glm::fit`].
pub fn calibration_line(y: &[f64], risk: &[f64], level: Level) -> Result<CalibrationLine, Error> {
    check_binary(y, risk)?;
    if let Some(row) = risk.iter().position(|&p| p <= 0.0 || p >= 1.0) {
        return Err(InputError::Domain {
            what: "risk",
            value: risk[row],
            domain: "(0, 1)",
            row: Some(row),
        }
        .into());
    }
    let n = y.len();
    let scores: Vec<f64> = risk.iter().map(|&p| logit(p)).collect();
    let model = Glm::new(Family::Binomial, Link::Logit);
    let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { scores[i] });
    let recalibration = model.fit_inner(&GlmData::builder(x.as_ref(), y).build()?)?;
    let ones = Mat::from_fn(n, 1, |_, _| 1.0);
    let large = model.fit_inner(&GlmData::builder(ones.as_ref(), y).offset(&scores).build()?)?;
    let estimate = |fit: &GlmFit, j: usize| -> Result<Estimate, Error> {
        let b = fit.coefficients[j].ok_or(Error::Aliased { column: j })?;
        Ok(wald(b, fit.standard_errors()[j], level))
    };
    let at_risk: f64 = (0..n)
        .map(|i| Family::Binomial.deviance(y[i], risk[i], 1.0))
        .sum();
    let u = (at_risk - recalibration.deviance).max(0.0);
    Ok(CalibrationLine {
        intercept: estimate(&recalibration, 0)?,
        slope: estimate(&recalibration, 1)?,
        in_the_large: estimate(&large, 0)?,
        unreliability: Test::chi_square(Some(u), 2.0, Some(chi_square::sf(u, 2.0))),
    })
}

impl GlmFit {
    /// The Hosmer-Lemeshow test of a logistic fit on its own data, as
    /// `hoslem.test(fit$y, fitted(fit), g)`; see [`hosmer_lemeshow`].
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit, [`Error::Unsupported`] for a family other than the
    /// binomial or data with weights, and the errors of [`hosmer_lemeshow`].
    pub fn hosmer_lemeshow_data(
        &self,
        data: &GlmData<'_>,
        grouping: Grouping,
    ) -> Result<HosmerLemeshow, Error> {
        self.check_data(data)?;
        if self.family() != Family::Binomial {
            return Err(Error::Unsupported {
                what: "the Hosmer-Lemeshow test of a family other than the binomial",
            });
        }
        if data.weights().is_some() {
            return Err(Error::Unsupported {
                what: "the Hosmer-Lemeshow test with weights",
            });
        }
        hosmer_lemeshow(data.y(), &self.fitted, grouping)
    }
}
