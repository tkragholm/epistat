//! The table door of the Abadie-Imbens estimator.

use core::fmt;

use epistat_core::{
    Acceptances, Col, Diagnostics, Estimand, Estimate, Estimator, FitError, Fitted, Glance,
    Interval, Level, Missing, Role, Scale, Table,
};
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_stats::dist::normal;

use super::{
    AbadieImbensData, AbadieImbensEstimate, AbadieImbensSpec, DistanceWeight, abadie_imbens,
};
use crate::Error;
use crate::door::{design_error, kept_rows};

epistat_core::spec! {
    /// The matching estimator of Abadie and Imbens on the columns of a
    /// table, as `Matching::Match` takes `Y`, `Tr` and `X`: each unit of the
    /// target group matched with replacement to its nearest units of the
    /// other group on the covariates, the differences averaged, and the
    /// standard error of Abadie and Imbens (see the [module](super)).
    ///
    /// The estimand has no default. Every other choice takes `Match`'s
    /// default. The fit cannot be resampled: the bootstrap does not
    /// estimate the variance of a matching estimator with replacement, and
    /// the standard error is analytic.
    ///
    /// ```
    /// use epistat_core::{Estimand, Table};
    /// use epistat_linalg::design::Terms;
    /// use epistat_matching::abadie_imbens::AbadieImbens;
    ///
    /// let table = Table::builder()
    ///     .col("treat", &[true, true, true, false, false, false, false, false][..])
    ///     .col("age", vec![30.0, 42.0, 25.0, 28.0, 33.0, 45.0, 22.0, 39.0])
    ///     .col("y", vec![5.0, 7.0, 4.0, 3.0, 4.5, 6.0, 2.5, 5.0])
    ///     .build()?;
    /// let fit = AbadieImbens::new(Estimand::Att)
    ///     .treatment("treat")
    ///     .outcome("y")
    ///     .terms(Terms::new().numeric("age"))
    ///     .fit(&table)?;
    /// assert!(fit.effect().estimate > 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct AbadieImbens {
        required {
            /// The group the effect is for: the treated
            /// ([`Estimand::Att`]), the controls ([`Estimand::Atc`]) or
            /// everyone ([`Estimand::Ate`]).
            estimand / get_estimand: Estimand, r "estimand";
        }
        optional {
            /// The number of matches per unit.
            ratio / get_ratio: usize = 1, r "M";
            /// Whether the outcome of a match is corrected for its
            /// covariate difference by a regression on the
            /// [`bias_terms`](Self::bias_terms), or on the matching
            /// covariates when those are unset.
            bias_adjust / get_bias_adjust: bool = false, r "BiasAdjust";
            /// The number of neighbours for the conditional variances; 0
            /// gives the homoskedastic estimate.
            var_calc / get_var_calc: usize = 0, r "Var.calc";
            /// The distance.
            weight / get_weight: DistanceWeight = DistanceWeight::Diagonal, r "Weight";
            /// Distances within this of the $M$-th nearest also match.
            distance_tolerance / get_distance_tolerance: f64 = 1e-5, r "distance.tolerance";
            /// The confidence level of the normal interval.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role reads does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves the row out and counts it in the
            /// diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the treatment: `Bool`, or numbers that are 0
            /// and 1.
            treatment / get_treatment: String as into, r "Tr";
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "Y";
            /// The matching covariates, coded without an intercept; each
            /// factor level against its reference is one covariate.
            terms / get_terms: Terms as into, r "X";
            /// The covariates of the bias adjustment, where they are not
            /// the matching covariates.
            bias_terms / get_bias_terms: Terms as into, r "Z";
        }
    }
}

impl AbadieImbens {
    /// The estimate of the columns of `table` that the roles name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Option`] for a role that is not
    /// set, [`Error::Input`] for a column that is missing, of the wrong
    /// kind or null, and the errors of the engine's
    /// [`abadie_imbens`](super::abadie_imbens).
    pub fn fit(
        &self,
        table: &Table<'_>,
    ) -> Result<AbadieImbensFit, FitError<AbadieImbensFit, Error>> {
        Ok(self.fit_table(table)?)
    }

    fn fit_table(&self, table: &Table<'_>) -> Result<AbadieImbensFit, Error> {
        let treatment = role(self.treatment.as_deref(), "treatment")?;
        let outcome = role(self.outcome.as_deref(), "outcome")?;
        let terms = self
            .terms
            .as_ref()
            .ok_or_else(|| Error::option("terms", "name the matching covariates"))?;
        let mut columns = vec![treatment, outcome];
        columns.extend(terms.columns());
        if let Some(bias) = &self.bias_terms {
            columns.extend(bias.columns());
        }
        let (kept, dropped) = kept_rows(table, &columns, self.missing)?;
        let table = kept.as_ref().unwrap_or(table);
        let treated = Role::new("treatment", treatment)
            .binary(table)?
            .into_values();
        let y = Role::new("outcome", outcome).numeric(table)?;
        let mut data = AbadieImbensData::new(treated, values(&y), covariates(terms, table)?)?;
        if let Some(bias) = &self.bias_terms {
            data = data.with_bias_covariates(covariates(bias, table)?)?;
        }
        let spec = AbadieImbensSpec {
            target: self.estimand,
            matches: self.ratio,
            bias_adjust: self.bias_adjust,
            var_calc: self.var_calc,
            weight: self.weight,
            distance_tolerance: self.distance_tolerance,
        };
        let result = abadie_imbens(&data, &spec)?;
        let mut diagnostics = Diagnostics::new(Acceptances::none());
        if self.missing == Missing::DropRows {
            diagnostics = diagnostics
                .with_rows_dropped(dropped)
                .with_accepted(Acceptances::none().with_missing(Missing::DropRows));
        }
        Ok(AbadieImbensFit {
            effect: normal_estimate(result.estimate(), result.se(), self.level),
            result,
            estimand: self.estimand,
            rows: table.n_rows(),
            level: self.level,
            diagnostics,
        })
    }
}

impl Estimator for AbadieImbens {
    type Fit = AbadieImbensFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<AbadieImbensFit, FitError<AbadieImbensFit, Error>> {
        Self::fit(self, data)
    }

    /// Refused: the bootstrap does not estimate the variance of a matching
    /// estimator with replacement (Abadie and Imbens 2008).
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<AbadieImbensFit, FitError<AbadieImbensFit, Error>> {
        Err(Error::option(
            "bootstrap",
            "the bootstrap does not estimate the variance of the Abadie-Imbens estimator; \
             use its analytic standard error",
        )
        .into())
    }
}

/// The column a role names, or an error that asks for it.
fn role<'s>(name: Option<&'s str>, what: &'static str) -> Result<&'s str, Error> {
    name.ok_or_else(|| Error::option(what, format!("name the column of the {what}")))
}

/// The values of a column without nulls.
fn values(col: &Col<'_, f64>) -> Vec<f64> {
    col.values().to_vec()
}

/// The columns of the design of `terms` in `table`, without an intercept.
fn covariates(terms: &Terms, table: &Table<'_>) -> Result<Vec<Vec<f64>>, Error> {
    let design = Design::build(terms, table, Intercept::Absorbed).map_err(design_error)?;
    let x = design.x();
    Ok((0..x.ncols())
        .map(|j| (0..x.nrows()).map(|i| x[(i, j)]).collect())
        .collect())
}

/// The estimate with its normal interval and p-value at `level`; a part
/// that is not finite is `None`.
fn normal_estimate(estimate: f64, se: f64, level: Level) -> Estimate {
    let se = se.is_finite().then_some(se);
    let z = normal::two_sided_z(level);
    let interval =
        se.map(|se| Interval::new(Some(estimate - z * se), Some(estimate + z * se), level));
    let p_value = se
        .filter(|&se| se > 0.0)
        .map(|se| normal::two_sided_p(estimate / se));
    Estimate::new(estimate, se, interval, p_value, Scale::Identity)
}

/// An Abadie-Imbens estimate read from a table.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct AbadieImbensFit {
    result: AbadieImbensEstimate,
    effect: Estimate,
    estimand: Estimand,
    rows: usize,
    level: Level,
    diagnostics: Diagnostics,
}

impl AbadieImbensFit {
    /// The effect, bias-adjusted when the specification asks for it, with
    /// the population standard error, `Match`'s `se`, its normal interval
    /// at the specification's level and its p-value.
    #[must_use]
    pub const fn effect(&self) -> &Estimate {
        &self.effect
    }

    /// The estimand.
    #[must_use]
    pub const fn estimand(&self) -> Estimand {
        self.estimand
    }

    /// The engine's result, with the unadjusted estimate, the other
    /// standard errors and how often each unit is a match.
    #[must_use]
    pub const fn details(&self) -> &AbadieImbensEstimate {
        &self.result
    }

    /// The level of the interval.
    #[must_use]
    pub const fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for AbadieImbensFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    /// The rows read, and the units the effect averages over as `n_used`.
    fn glance(&self) -> Glance {
        Glance::new(self.rows, self.result.units())
    }

    /// One row: `estimate`, `se`, `lower`, `upper`, `p_value`,
    /// `estimate_unadjusted`, `se_sample` and `units`.
    fn to_table(&self) -> Table<'static> {
        let e = &self.effect;
        let units = u64::try_from(self.result.units()).unwrap_or(u64::MAX);
        Table::builder()
            .col("estimate", vec![e.estimate])
            .col("se", Col::from_options(&[e.se]))
            .col("lower", Col::from_options(&[e.lower()]))
            .col("upper", Col::from_options(&[e.upper()]))
            .col("p_value", Col::from_options(&[e.p_value]))
            .col(
                "estimate_unadjusted",
                vec![self.result.estimate_unadjusted()],
            )
            .col("se_sample", vec![self.result.se_sample()])
            .col("units", vec![units])
            .build()
            .expect("columns of one length with distinct names")
    }
}

impl fmt::Display for AbadieImbensFit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Abadie-Imbens matching estimator, {:?}", self.estimand)?;
        writeln!(f, "{}", self.effect)?;
        write!(f, "{} units", self.result.units())?;
        let diagnostics = self.diagnostics.to_string();
        if !diagnostics.is_empty() {
            write!(f, "\n{diagnostics}")?;
        }
        Ok(())
    }
}
