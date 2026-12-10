//! Predictions of a fit made from a table, for the rows of a new table.
//!
//! A fit made by a specification's `fit` keeps the coding of its design,
//! so [`Predict::predict`] rebuilds the design of a new table with the
//! fit's factor levels and bases, as R's `predict(fit, newdata)` does, and
//! `predict_mean_at` averages the predicted mean over its rows. A fit made
//! by `fit_data` from a design matrix has no coding and predicts only from
//! a design, through [`CostModel::predict_design`] and `predict_mean`.

use epistat_core::{Col, Predict, Prediction, Table};
use epistat_linalg::Mat;
use epistat_linalg::design::Coding;

use crate::Error;
use crate::fit::CostModel;
use crate::lognormal::LogNormalFit;
use crate::tweedie::TweedieFit;
use crate::two_part::TwoPartFit;

/// The design of `new` under the fit's `coding`, and whether each row has
/// a value in every column the design reads.
fn design(coding: Option<&Coding>, new: &Table<'_>) -> Result<(Mat<f64>, Vec<bool>), Error> {
    let coding = coding.ok_or(Error::Unsupported {
        what: "a prediction from a table, for a fit not made from a table",
    })?;
    Ok(coding.apply_with_nulls(new)?)
}

/// The design of `new` and the weights of its column `weights`, refusing a
/// null in either.
fn complete_design(
    coding: Option<&Coding>,
    new: &Table<'_>,
    weights: Option<&str>,
) -> Result<(Mat<f64>, Option<Vec<f64>>), Error> {
    let (x, complete) = design(coding, new)?;
    if let Some(row) = complete.iter().position(|&c| !c) {
        return Err(epistat_core::InputError::Missing {
            role: "terms",
            name: "a column of the terms".to_owned(),
            row,
        }
        .into());
    }
    let weights = weights
        .map(|name| epistat_core::Role::new("weights", name).numeric(new))
        .transpose()?
        .map(|col| col.values().to_vec());
    Ok((x, weights))
}

/// `values` with the rows that are not complete as nulls.
fn masked(values: &[f64], complete: &[bool]) -> Vec<Option<f64>> {
    values
        .iter()
        .zip(complete)
        .map(|(&v, &c)| c.then_some(v))
        .collect()
}

/// A table of the named columns, each with nulls at the incomplete rows.
fn table(columns: &[(&str, &[f64])], complete: &[bool]) -> Table<'static> {
    let mut builder = Table::builder();
    for &(name, values) in columns {
        builder = builder.col(name, Col::from_options(&masked(values, complete)));
    }
    builder
        .build()
        .expect("columns of one length with distinct names")
}

/// The linear predictor $x^\top \beta$ of each row of `x`.
fn linear(x: &Mat<f64>, coefficients: &[f64]) -> Vec<f64> {
    let beta = Mat::from_fn(coefficients.len(), 1, |j, _| coefficients[j]);
    crate::utils::linear_predictor(x.as_ref(), &beta)
        .col_as_slice(0)
        .to_vec()
}

fn unsupported(what: &'static str) -> Error {
    Error::Unsupported { what }
}

impl Predict for TwoPartFit {
    /// For [`Prediction::Response`], the mean of the outcome,
    /// $\Pr(y > 0 \mid x) \thinspace \mathbb{E}[y \mid y > 0, x]$, in the
    /// column `estimate`, with its two factors in `prob_positive` and
    /// `mean_positive`. A row with a null in a column the model reads is
    /// null.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table and for a
    /// prediction other than the response, since the two parts have no
    /// common linear predictor; [`Error::Linalg`] for a column that is
    /// missing or of another kind, or a level the fit did not see.
    fn predict(&self, new: &Table<'_>, what: Prediction) -> Result<Table<'static>, Error> {
        if what != Prediction::Response {
            return Err(unsupported(
                "a prediction other than the response from a two-part model",
            ));
        }
        let (x, complete) = design(self.coding(), new)?;
        let p = self.predict_design(x.as_ref())?;
        Ok(table(
            &[
                ("estimate", &p.mean),
                ("prob_positive", &p.prob_positive),
                ("mean_positive", &p.mean_positive),
            ],
            &complete,
        ))
    }
}

impl Predict for TweedieFit {
    /// The mean of the outcome ([`Prediction::Response`]) or its log
    /// ([`Prediction::Link`]) in the column `estimate`. A row with a null in
    /// a column the model reads is null.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table and for a
    /// risk or survival prediction; [`Error::Linalg`] for a column that is
    /// missing or of another kind, or a level the fit did not see.
    fn predict(&self, new: &Table<'_>, what: Prediction) -> Result<Table<'static>, Error> {
        let (x, complete) = design(self.coding(), new)?;
        let estimate = match what {
            Prediction::Response => self.predict_design(x.as_ref())?.mean,
            Prediction::Link => linear(&x, &self.coefficients),
            _ => {
                return Err(unsupported(
                    "a risk or survival prediction from a cost model",
                ));
            }
        };
        Ok(table(&[("estimate", &estimate)], &complete))
    }
}

impl Predict for LogNormalFit {
    /// The smeared mean of a positive outcome ([`Prediction::Response`]) or
    /// the mean of its log ([`Prediction::Link`]) in the column `estimate`.
    /// A row with a null in a column the model reads is null.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table and for a
    /// risk or survival prediction; [`Error::Linalg`] for a column that is
    /// missing or of another kind, or a level the fit did not see.
    fn predict(&self, new: &Table<'_>, what: Prediction) -> Result<Table<'static>, Error> {
        let (x, complete) = design(self.coding(), new)?;
        let estimate = match what {
            Prediction::Response => self.predict_design(x.as_ref())?.mean_positive,
            Prediction::Link => linear(&x, &self.coefficients),
            _ => {
                return Err(unsupported(
                    "a risk or survival prediction from a cost model",
                ));
            }
        };
        Ok(table(&[("estimate", &estimate)], &complete))
    }
}

macro_rules! predict_mean_at {
    ($fit:ty, $what:literal) => {
        impl $fit {
            #[doc = concat!("The mean of the predicted ", $what, " over the rows of `new`,")]
            /// weighted by its column `weights` when one is named: the
            /// design of `new` is rebuilt with the fit's coding and averaged
            /// as `predict_mean` averages a design. A standardised mean under
            /// an intervention is this mean on a copy of the data with the
            /// exposure set.
            ///
            /// # Errors
            ///
            /// [`Error::Unsupported`] for a fit not made from a table;
            /// [`Error::Input`] for a null in a column the model or the
            /// weights read; [`Error::Linalg`] for a column that is missing or
            /// of another kind, or a level the fit did not see.
            pub fn predict_mean_at(
                &self,
                new: &Table<'_>,
                weights: Option<&str>,
            ) -> Result<f64, Error> {
                let (x, weights) = complete_design(self.coding(), new, weights)?;
                self.predict_mean(x.as_ref(), weights.as_deref())
            }
        }
    };
}

predict_mean_at!(TwoPartFit, "outcome");
predict_mean_at!(TweedieFit, "outcome");
predict_mean_at!(LogNormalFit, "positive outcome");
