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
//! | [`RiskData`] | [`RiskRegression::fit_data`](crate::RiskRegression::fit_data) |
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

pub use crate::between::between_within;
pub use crate::conditional_poisson::ConditionalPoissonData;
pub use crate::robust::RiskData;
pub use crate::data::{
    GeeData, GeeDataBuilder, GlmData, GlmDataBuilder, MultinomData, MultinomDataBuilder,
    OrdinalData, OrdinalDataBuilder,
};
pub use crate::feols::{FeolsData, FeolsDataBuilder};
pub use crate::within::{WithinData, WithinDataBuilder};

use crate::nested::{Anova, AnovaTest};
use crate::overdispersion::{DispersionTest, Overdispersion};
use crate::park::{ClassicPark, ClassicParkTest, Park, ParkTest};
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

/// The test of [`Anova`] of the fit `smaller`, on `smaller_data`, against
/// the fit `larger`, on `larger_data`, as R's `anova(m0, m1, test = ...)`;
/// see the [module](crate::nested).
///
/// # Errors
///
/// [`Error::Input`] and [`Error::OtherData`] when the data of either fit are
/// not its own or the two data are not of the same rows, response, weights
/// and offset; [`Error::Invalid`] when the families or links differ, the
/// smaller fit does not have fewer parameters, or its columns are not in the
/// span of the larger's; [`Error::Unsupported`] for the F test of a family
/// whose dispersion is fixed; and [`Error::Undefined`] when the larger fit
/// has no dispersion.
pub fn compare(
    spec: &Anova,
    smaller: &GlmFit,
    smaller_data: &GlmData<'_>,
    larger: &GlmFit,
    larger_data: &GlmData<'_>,
) -> Result<AnovaTest, Error> {
    spec.compare_data(smaller, smaller_data, larger, larger_data)
}

/// The modified Park test of [`Park`] of the fitted means `fitted` against
/// `outcome`, with the prior weights `weights` of the model tested; see the
/// [module](crate::park). The specification's columns are not read.
///
/// `Ok(None)` when fewer than three rows qualify or $\log \mu$ does not vary
/// among them, which leave the slope undefined.
///
/// # Errors
///
/// [`Error::Input`] when the inputs differ in length or a weight is negative
/// or not finite, and the errors of the gamma fit.
pub fn modified_park_test(
    spec: &Park,
    fitted: &[f64],
    outcome: &[f64],
    weights: Option<&[f64]>,
) -> Result<Option<ParkTest>, Error> {
    spec.test_values(fitted, outcome, weights)
}

/// The classic Park test of [`ClassicPark`] of the fitted means `fitted`
/// against `outcome`; see the [module](crate::park). The specification's
/// columns are not read.
///
/// `Ok(None)` when fewer than three rows qualify or $\log \mu$ does not vary.
///
/// # Errors
///
/// [`Error::Input`] when the inputs differ in length.
pub fn classic_park_test(
    spec: &ClassicPark,
    fitted: &[f64],
    outcome: &[f64],
) -> Result<Option<ClassicParkTest>, Error> {
    spec.test_values(fitted, outcome)
}

/// The Brant test of the proportional odds assumption for the categories of
/// `data` (numbered `0..K`, `K >= 3`) on the columns of its design, which
/// must not hold an intercept, with the case weights of the data; see
/// [`Brant`](crate::Brant).
///
/// # Errors
///
/// [`Error::Unsupported`] for data with category-specific columns, an offset
/// or clusters, which the test does not take, [`Error::Invalid`] for fewer
/// than three categories, and the errors of the binary fits: a binary model
/// that cannot be fitted, such as one with separation, is an error of the
/// fit or [`Error::Singular`].
pub fn brant(data: &OrdinalData<'_>) -> Result<crate::BrantTest, Error> {
    crate::ordinal::brant(data)
}

/// The selection of [`Step`](crate::stepwise::Step) among the terms of
/// `data`, as R's `step`; see the [module](crate::stepwise#step). A term is
/// the set of columns that share a label of
/// [`GlmDataBuilder::terms`], or one column when the data have none. The
/// specification's model gives the family, link and controls; its roles
/// and terms are not read.
///
/// # Errors
///
/// [`Error::Invalid`] for a term of the specification that is not a term of
/// the data or a term of `lower` outside the starting model;
/// [`Error::Input`] for a penalty that is negative or not finite;
/// [`Error::Unsupported`] under sampling weights and for a family without a
/// likelihood; and the errors of the fits and refits.
pub fn step(
    spec: &crate::stepwise::Step,
    data: &GlmData<'_>,
) -> Result<crate::stepwise::Selection, Error> {
    crate::stepwise::step(spec, data)
}

/// The backward elimination of
/// [`Elimination`](crate::stepwise::Elimination) among the terms of `data`,
/// read as [`step`] reads them; see the
/// [module](crate::stepwise#elimination-by-p-value).
///
/// # Errors
///
/// [`Error::Input`] for a threshold outside $(0, 1)$, and those of [`step`]
/// and [`GlmFit::drop1`].
pub fn eliminate(
    spec: &crate::stepwise::Elimination,
    data: &GlmData<'_>,
) -> Result<crate::stepwise::Selection, Error> {
    crate::stepwise::eliminate(spec, data)
}
