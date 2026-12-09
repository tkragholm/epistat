//! The fitters on a design built by the caller, for crates that fit models
//! inside their own estimators.
//!
//! A model's `fit` reads its roles from a table and builds its design. A
//! caller that already has the design matrix and the role columns, such as a
//! propensity score refitted in every cell of an estimator or every
//! replicate of a bootstrap, binds them once into one of the views here and
//! calls the model's `fit_data`, which takes the family, link, controls,
//! policy and level from the specification and ignores its roles and terms:
//!
//! | view | engine fit |
//! |---|---|
//! | [`GlmData`] | [`Glm::fit_data`](crate::Glm::fit_data), and the models built on it |
//! | [`GeeData`] | [`Gee::fit_data`](crate::Gee::fit_data) |
//! | [`WithinData`] | [`Within::fit_data`](crate::Within::fit_data) |
//! | [`FeolsData`] | [`Feols::fit_data`](crate::Feols::fit_data) |
//! | [`ConditionalPoissonData`] | [`ConditionalPoisson::fit_data`](crate::ConditionalPoisson::fit_data) |
//! | [`OrdinalData`] | [`Ordinal::fit_data`](crate::Ordinal::fit_data) |
//! | [`MultinomData`] | [`Multinom::fit_data`](crate::Multinom::fit_data) |
//!
//! A fit made on a view takes the same view again in the calls that need
//! its data, the `_data` forms such as
//! [`GlmFit::residuals_data`](crate::GlmFit::residuals_data) and
//! [`GlmFit::scores_data`](crate::GlmFit::scores_data); a fit from a table
//! takes the table in the forms without the suffix.
//!
//! Each view is checked once when built. The engine has no promise beyond
//! that of the crate's version.

pub use crate::data::{
    GeeData, GeeDataBuilder, GlmData, GlmDataBuilder, MultinomData, MultinomDataBuilder,
    OrdinalData, OrdinalDataBuilder,
};
pub use crate::conditional_poisson::ConditionalPoissonData;
pub use crate::within::{WithinData, WithinDataBuilder};
pub use crate::feols::{FeolsData, FeolsDataBuilder};

use crate::overdispersion::{DispersionTest, Overdispersion};
use crate::{Error, GlmFit};

/// The test of [`Overdispersion`] of the Poisson fit `fit` on `data`, the
/// view it was fitted on, as `AER::dispersiontest`.
///
/// ```
/// use epistat_glm::engine::{self, GlmData};
/// use epistat_glm::overdispersion::{Overdispersion, Trafo};
/// use epistat_glm::{Family, Glm, Link, Mat};
///
/// let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { (i + 1) as f64 });
/// let y = [0.0, 4.0, 1.0, 7.0, 2.0, 12.0, 3.0, 15.0];
/// let data = GlmData::builder(x.as_ref(), &y).build()?;
/// let fit = Glm::new(Family::Poisson, Link::Log).fit_data(&data)?;
/// let spec = Overdispersion::new().trafo(Trafo::Quadratic);
/// let test = engine::dispersion_test(&spec, &fit, &data)?;
/// assert!(test.estimate() > 0.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data of
/// the fit, [`Error::Unsupported`] for a fit that is not of the Poisson
/// family or weights that are not prior weights, and [`Error::Undefined`]
/// with fewer than two rows of positive weight or auxiliary values without
/// spread.
pub fn dispersion_test(
    spec: &Overdispersion,
    fit: &GlmFit,
    data: &GlmData<'_>,
) -> Result<DispersionTest, Error> {
    spec.test_data(fit, data)
}
