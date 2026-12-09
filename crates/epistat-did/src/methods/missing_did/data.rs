//! The validated view of a sample with missing pre-treatment outcomes,
//! the predictions made elsewhere and the folds of cross-fitting.

use epistat_core::{Col, InputError, Seed, check};
use epistat_inference::Clusters;
use epistat_linalg::MatRef;

use super::fit;
use crate::error::Error;

/// A validated sample of units, one entry per unit: the treatment, both
/// outcomes, and optionally covariates and clusters.
///
/// [`MissingData::builder`] takes the required columns, the builder's
/// methods add the optional ones, and [`MissingDataBuilder::build`] checks
/// every column once:
///
/// | column | check |
/// |---|---|
/// | every column | one entry per unit, at least one unit, at most `u32::MAX` units |
/// | `outcome_post` | finite |
/// | `outcome_pre` | finite where observed |
/// | `covariates` | finite |
///
/// The covariates are given without an intercept: every nuisance model adds
/// it. Cluster codes, when given, cluster the standard error and are dealt
/// to the folds of cross-fitting whole; they are numbered in increasing code
/// ([`Clusters::from_codes`]).
///
/// ```
/// use epistat_did::engine::MissingData;
/// use epistat_did::missing_did::{MissingDid, NuisanceModels};
/// use epistat_linalg::MatRef;
///
/// let treated = [true, true, true, false, false, false, false, false];
/// let pre = [Some(1.0), None, Some(1.4), Some(0.9), Some(1.1), None, Some(1.0), Some(1.3)];
/// let post = [3.2, 2.9, 3.6, 1.0, 1.3, 1.2, 1.1, 1.5];
/// let age = [41.0, 37.0, 45.0, 40.0, 38.0, 44.0, 39.0, 43.0];
/// let data = MissingData::builder(&treated, &pre[..], &post)
///     .covariates(MatRef::from_column_major_slice(&age, 8, 1))
///     .build()?;
/// // Age in the propensity and outcome models, the missingness by arm only.
/// let fit = MissingDid::new()
///     .models(NuisanceModels {
///         missingness: Some(vec![]),
///         ..NuisanceModels::default()
///     })
///     .fit_data(&data)?;
/// assert!(fit.effect().estimate > 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone)]
pub struct MissingData<'a> {
    pub(crate) treated: &'a [bool],
    pub(crate) outcome_pre: Vec<Option<f64>>,
    pub(crate) outcome_post: &'a [f64],
    pub(crate) covariates: Option<MatRef<'a, f64>>,
    pub(crate) clusters: Option<Clusters>,
}

/// The builder of a [`MissingData`].
#[derive(Debug, Clone)]
#[must_use]
pub struct MissingDataBuilder<'a> {
    pub(crate) treated: &'a [bool],
    pub(crate) outcome_pre: Vec<Option<f64>>,
    pub(crate) outcome_post: &'a [f64],
    pub(crate) covariates: Option<MatRef<'a, f64>>,
    pub(crate) clusters: Option<&'a [u32]>,
}

impl<'a> MissingData<'a> {
    /// Whether each unit is treated, its pre-treatment outcome (null where
    /// it is missing, a `&[Option<f64>]` or a [`Col`] over an Arrow column)
    /// and its post-treatment outcome, which is observed for every unit.
    pub fn builder(
        treated: &'a [bool],
        outcome_pre: impl Into<Col<'a, f64>>,
        outcome_post: &'a [f64],
    ) -> MissingDataBuilder<'a> {
        MissingDataBuilder {
            treated,
            outcome_pre: outcome_pre.into().iter().collect(),
            outcome_post,
            covariates: None,
            clusters: None,
        }
    }

    /// Whether each unit is treated.
    #[must_use]
    pub const fn treated(&self) -> &'a [bool] {
        self.treated
    }

    /// The pre-treatment outcome, `None` where it is missing.
    #[must_use]
    pub fn outcome_pre(&self) -> &[Option<f64>] {
        &self.outcome_pre
    }

    /// The post-treatment outcome.
    #[must_use]
    pub const fn outcome_post(&self) -> &'a [f64] {
        self.outcome_post
    }

    /// The covariates, without the intercept the models add; `None` without
    /// covariates.
    #[must_use]
    pub const fn covariates(&self) -> Option<MatRef<'a, f64>> {
        self.covariates
    }

    /// The clusters of the units, numbered in increasing code; `None` when
    /// each unit is its own cluster.
    #[must_use]
    pub const fn clusters(&self) -> Option<&Clusters> {
        self.clusters.as_ref()
    }

    /// The number of units.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.treated.len()
    }

    /// Whether there are no units, which the builder refuses, so always false.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.treated.is_empty()
    }

    /// The covariates, or a matrix without columns.
    pub(crate) fn covariate_matrix(&self) -> MatRef<'a, f64> {
        self.covariates
            .unwrap_or_else(|| MatRef::from_column_major_slice(&[], self.len(), 0))
    }
}

impl<'a> MissingDataBuilder<'a> {
    /// Covariates, one row per unit, without an intercept: the models add it.
    pub const fn covariates(mut self, covariates: MatRef<'a, f64>) -> Self {
        self.covariates = Some(covariates);
        self
    }

    /// Cluster codes, one per unit.
    pub const fn cluster(mut self, clusters: &'a [u32]) -> Self {
        self.clusters = Some(clusters);
        self
    }

    /// The validated data.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for the first check of [`MissingData`] that fails:
    /// [`InputError::Empty`] without units, [`InputError::TooLarge`] for more
    /// units than `u32` numbers, [`InputError::Length`] for a column of the
    /// wrong length and [`InputError::NotFinite`] for an outcome or covariate
    /// that is not finite.
    pub fn build(self) -> Result<MissingData<'a>, Error> {
        let n = self.treated.len();
        check::non_empty("treated", n)?;
        check::fits_u32("units", n)?;
        check::same_length("outcome_pre", n, self.outcome_pre.len())?;
        check::same_length("outcome_post", n, self.outcome_post.len())?;
        check::finite("outcome_post", self.outcome_post)?;
        if let Some(row) = self
            .outcome_pre
            .iter()
            .position(|v| v.is_some_and(|v| !v.is_finite()))
        {
            return Err(InputError::NotFinite {
                what: "outcome_pre",
                row,
                column: None,
            }
            .into());
        }
        if let Some(x) = self.covariates {
            check::same_length("covariates", n, x.nrows())?;
            for j in 0..x.ncols() {
                if let Some(row) = (0..n).find(|&i| !x[(i, j)].is_finite()) {
                    return Err(InputError::NotFinite {
                        what: "covariates",
                        row,
                        column: Some(j),
                    }
                    .into());
                }
            }
        }
        if let Some(codes) = self.clusters {
            check::same_length("clusters", n, codes.len())?;
        }
        Ok(MissingData {
            treated: self.treated,
            outcome_pre: self.outcome_pre,
            outcome_post: self.outcome_post,
            covariates: self.covariates,
            clusters: self.clusters.map(Clusters::from_codes),
        })
    }
}
/// Nuisance predictions for every unit, as
/// [`MissingDid::fit_predictions`](crate::MissingDid::fit_predictions) takes them. Every value must be finite;
/// the ranges are checked only where a value enters the estimator.
#[derive(Debug, Clone, Copy)]
pub struct MissingPredictions<'a> {
    /// $\pi(X)$. Enters for the controls.
    pub propensity: &'a [f64],
    /// $\gamma(X, 1)$, or $\gamma(X, Y_1, 1)$. Enters for treated units with
    /// $Y_0$ observed.
    pub gamma_treated: &'a [f64],
    /// $\gamma(X, 0)$, or $\gamma(X, Y_1, 0)$. Enters for controls with $Y_0$
    /// observed.
    pub gamma_control: &'a [f64],
    /// $\mu_0(X, 1)$, or $\mu_0(X, Y_1, 1)$. Enters for the treated.
    pub pre_treated: &'a [f64],
    /// $\mu_1(X, 0)$. Enters for every unit.
    pub post_control: &'a [f64],
    /// $\mu_0(X, 0)$, or $\mu_0(X, Y_1, 0)$. Enters for every unit under `MarX`
    /// and for the controls under `MarXY1`.
    pub pre_control: &'a [f64],
    /// $\eta_0(X)$: required under `MarXY1`, `None` under `MarX`, where it is
    /// $\mu_0(X, 0)$.
    pub nested_control: Option<&'a [f64]>,
}
/// The folds of cross-fitting, as [`cross_fit_folds`] deals them.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossFitFolds {
    /// The fold of each unit, from 0 to the number of folds less 1.
    pub fold: Vec<usize>,
    /// The half of the training units each unit belongs to for the nested
    /// regression: `false` for the half on which $\mu_0(\cdot, Y_1, 0)$ and
    /// $\gamma(\cdot, Y_1, 0)$ of the pseudo-outcome are fitted, `true` for the
    /// half on whose controls $\eta_0$ is fitted.
    pub nested_half: Vec<bool>,
}

/// The folds that [`MissingDid::fit_data`](crate::MissingDid::fit_data) uses with
/// [`MissingDid::folds`](super::MissingDid::folds): the
/// units, or the clusters, are put in a random order from `seed` and dealt
/// to the folds in turn, and within each fold alternately to the two halves
/// of the nested regression. For cross-fitting other learners on the same
/// folds before [`MissingDid::fit_predictions`](crate::MissingDid::fit_predictions).
///
/// # Errors
///
/// [`Error::Input`] for fewer than 2 folds or more folds than units (or
/// clusters).
pub fn cross_fit_folds(
    data: &MissingData<'_>,
    folds: usize,
    seed: Seed,
) -> Result<CrossFitFolds, Error> {
    let (fold, nested_half) =
        fit::fold_assignment(data.len(), data.clusters(), folds, seed.value())?;
    Ok(CrossFitFolds { fold, nested_half })
}
