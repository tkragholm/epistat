//! Sandwich covariances of a fitted generalised linear model, and risk ratios
//! and risk differences of a binary outcome by modified Poisson regression.
//!
//! # Sandwich covariance
//!
//! For a model fitted by [`Glm::fit`] with the working weights `W_i = w_i
//! μ'(η_i)² / V(μ_i)` of its last iteration and the working residuals
//! `e_i = (y_i - μ_i) / μ'(η_i)`, the score of row `i` is `s_i = W_i e_i x_i`
//! \[1, 2\]. The bread is `A^-1 = (X'WX)^-1`, which the fit stores as its
//! covariance divided by its dispersion, and the meat `M` sums the scores
//! row by row or within clusters first:
//!
//! ```text
//! M = Σ_i r_i² x_i x_i'              r_i = W_i e_i
//! M = Σ_g s_g s_g'                   s_g = Σ_{i in g} r_i x_i
//! V = c A^-1 M A^-1
//! ```
//!
//! This is `sandwich::estfun.glm`, whose scores also use the weights of the
//! last iteration and the residuals at the final means, and `bread.glm`.
//! The factor `c` follows `sandwich::vcovHC` without clusters and
//! `sandwich::vcovCL(cadjust = TRUE)` with them, with `N` the number of rows,
//! `K` the rank of the model and `G` the number of clusters:
//!
//! ```text
//! type          no clusters                    clusters
//! Unadjusted    1                              1
//! Hc1           N / (N - K)                    G/(G-1) (N-1)/(N-K)
//! ClusterCount  N / (N - 1)                    G/(G-1)
//! Hc3           r_i replaced by r_i/(1-h_i)    not defined
//! ```
//!
//! where `h_i = W_i x_i' A^-1 x_i` is the leverage. `Unadjusted` with clusters
//! has no small-sample factor, and `ClusterCount` is `sandwich::vcovCL(type =
//! "HC0", cadjust = TRUE)`, every row its own cluster when there are none. The factors are
//! those of [`SandwichAdjustment`]. The covariance is `None` throughout where the
//! factor does not exist (`N <= K` for `Hc1`, fewer than two clusters), and
//! `None` for an aliased coefficient. A dispersion in the fit is divided out,
//! so the sandwich is the same for a family with an estimated dispersion.
//!
//! # Scores and bread
//!
//! [`GlmFit::scores`] and [`GlmFit::bread`] hand out the two pieces as
//! `sandwich::estfun` and `sandwich::bread` give them for a `glm`, so that a
//! caller can stack the influence functions of several fits or form its own
//! meat. With `N` the rank and the residual degrees of freedom together (the
//! rows of positive weight, or the sum of frequency weights) and `φ_s = 1`
//! for the binomial, Poisson and negative binomial families and
//! `φ_s = Σ r_i² / Σ W_i` otherwise:
//!
//! ```text
//! scores   ψ_i = r_i x_i / φ_s          one row per row of the data
//! bread    B   = N A^-1 φ_s
//! ```
//!
//! over the columns that are not aliased. `φ_s` cancels in `B M B / N²` with
//! `M = Σ ψ_i ψ_i'`, which is the `Unadjusted` sandwich, and `B ψ_i / N =
//! A^-1 r_i x_i` is the influence function of the coefficients on their own
//! scale, whose sum of outer products is the same sandwich. [`GlmFit::influence_functions`]
//! gives it, formed from `ψ_i` and `B` as written, the `sandwich` product
//! `estfun(fit) %*% bread(fit) / N`.
//!
//! # Influence on the per-unit scale
//!
//! [`GlmFit::coefficient_influence`] gives the same values on the scale of
//! [`epistat_inference::influence`], `β̂ - β ≈ Σ_i φ_i / n` over the `n` rows
//! of the data, as an [`Influence`] keyed by row:
//!
//! ```text
//! φ_i = n A^-1 r_i x_i = n B ψ_i / N
//! ```
//!
//! With no row of weight 0 and no frequency weights `N = n`, and `φ_i` is
//! R's `estfun(fit) %*% bread(fit)` itself. Its rule is
//! [`ClusterRule::SmallSample`], so that [`Influence::variance`] with
//! clusters is the `ClusterCount` sandwich of [`GlmFit::sandwich`], and
//! without them the `N / (N - 1)` form; under
//! [`ClusterRule::NoSmallSample`] it is the `Unadjusted` sandwich. The
//! variance centres the values, whose mean is zero at the maximum, so the
//! two agree to the convergence of the fit: with clusters the difference is
//! of first order in the residual of the score equations.
//!
//! # Modified Poisson regression
//!
//! [`RiskRegression`] fits the Poisson family with a log link to a 0/1
//! outcome \[3\]. The coefficients are log risk ratios when the log-linear mean
//! `P(y = 1 | x) = exp(x'β)` holds. The Poisson variance is wrong for a
//! binary outcome, so the standard errors are those of the sandwich. The
//! estimate is consistent without the constraint `x'β <= 0`, but a fitted
//! probability above 1 shows that the model does not hold there, and
//! [`RiskFit::n_fitted_above_one`] counts such rows.
//!
//! For risk differences the model is binomial with an identity link. It is
//! fitted by the iteratively reweighted least squares of [`Glm`], from the
//! family's starting means and, if the first step leaves the unit interval,
//! from the least-squares coefficients. It fails with an [`Error`] when that
//! does not give fitted probabilities inside `(0, 1)`, which is the case when
//! the maximum lies on the boundary. The same sandwich is used.
//!
//! # References
//!
//! 1. Huber PJ. The behavior of maximum likelihood estimates under nonstandard
//!    conditions. In: Proceedings of the Fifth Berkeley Symposium on
//!    Mathematical Statistics and Probability, vol 1. Berkeley: University of
//!    California Press; 1967. p. 221-33.
//! 2. Zeileis A, Köll S, Graham N. Various versatile variances: an
//!    object-oriented implementation of clustered covariances in R. J Stat
//!    Softw. 2020;95(1):1-36.
//! 3. Zou G. A modified Poisson regression approach to prospective studies
//!    with binary data. Am J Epidemiol. 2004;159(7):702-6.
//! 4. Wacholder S. Binomial regression in GLIM: estimating risk ratios and
//!    risk differences. Am J Epidemiol. 1986;123(1):174-84.

use epistat_core::Missing;
use epistat_core::{
    CodeOrder, Coefficients, Covariance, EffectScale, Estimator, FitError, FitPolicy, Fitted,
    Glance, Level, Matrix, Table, Tidy, VarianceKind, Weights,
};
use epistat_inference::sandwich::{SandwichAdjustment, meat, sandwich_with_inverse};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::design::{Intercept, Terms, select_columns};
use epistat_linalg::{Mat, MatMut, MatRef};

use crate::bind::{self, Roles, Settle};
use crate::columns::{column_slices, contiguous_copy, rows};
use crate::diagnostics::leverages_of;
use crate::fit::covariance;
use crate::{Error, Family, Glm, GlmData, Link, fit::GlmFit};

/// The small-sample form of the sandwich, named by what is computed.
///
/// With `N` rows, `K` the rank and `G` clusters, the factor `c` of the
/// module's `V = c A^-1 M A^-1` and the matching calls in R and Stata:
///
/// ```text
/// variant       no clusters          R                      Stata
/// Unadjusted    1                    vcovHC(type = "HC0")   -
/// Hc1           N / (N - K)          vcovHC(type = "HC1")   vce(robust)
/// ClusterCount  N / (N - 1)          vcovCL(type = "HC0")   -
/// Hc3           r_i / (1 - h_i)      vcovHC(type = "HC3")   vce(hc3)
///
/// variant       clusters             R                                  Stata
/// Unadjusted    1                    vcovCL(type = "HC0", cadjust = F)  -
/// Hc1           G/(G-1) (N-1)/(N-K)  vcovCL(type = "HC1")               vce(cluster id)
/// ClusterCount  G / (G - 1)          vcovCL(type = "HC0"), the default  -
/// Hc3           not defined
/// ```
///
/// Without clusters each row is its own cluster, which is why
/// `ClusterCount` gives `N / (N - 1)` there.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SandwichType {
    /// No factor: HC0, and CR0 with clusters.
    Unadjusted,
    /// `N/(N-K)`, and with clusters `G/(G-1) (N-1)/(N-K)`, Stata's factor.
    Hc1,
    /// Each score divided by `1 - h_i`. Not defined with clusters.
    Hc3,
    /// `G/(G-1)`, the number of clusters' factor of `sandwich::vcovCL`;
    /// `N/(N-1)` without clusters.
    ClusterCount,
}

impl SandwichType {
    /// The name of the form, as a coefficient table prints it: `HC0`,
    /// `HC1`, `HC3` and `HC0 with N/(N-1)` without clusters; `CR0`, `CR1`
    /// and `CR0 with G/(G-1)` with them.
    #[must_use]
    pub const fn label(self, clustered: bool) -> &'static str {
        match (self, clustered) {
            (Self::Unadjusted, false) => "HC0",
            (Self::Hc1, false) => "HC1",
            (Self::Hc3, _) => "HC3",
            (Self::ClusterCount, false) => "HC0 with N/(N-1)",
            (Self::Unadjusted, true) => "CR0",
            (Self::Hc1, true) => "CR1",
            (Self::ClusterCount, true) => "CR0 with G/(G-1)",
        }
    }

    /// The factor `c` for `rows` rows, a model of rank `rank` and `clusters`
    /// clusters (`None` without clusters), or `None` where it does not exist.
    pub(crate) fn factor(self, rows: usize, rank: usize, clusters: Option<usize>) -> Option<f64> {
        let rule = match self {
            Self::Unadjusted | Self::Hc3 => SandwichAdjustment::None,
            Self::Hc1 => SandwichAdjustment::Hc1,
            Self::ClusterCount => SandwichAdjustment::ClusterCount,
        };
        rule.factor(rows, rank, clusters)
    }
}

/// `c V` over the kept `columns`, placed in a `p x p` covariance with `None`
/// in the rows and columns of the others, or `None` throughout when the factor
/// `c` does not exist.
pub(crate) fn place(
    v: &Mat<f64>,
    factor: Option<f64>,
    columns: &[usize],
    p: usize,
) -> Result<Covariance, Error> {
    let mut out = vec![None; p * p];
    if let Some(factor) = factor {
        for (a, &i) in columns.iter().enumerate() {
            for (b, &j) in columns.iter().enumerate() {
                out[i * p + j] = Some(factor * v[(a, b)]);
            }
        }
    }
    covariance(p, out)
}

/// The inverse of `X'WX` over the columns that are not aliased, from the
/// covariance of a fit and its dispersion.
pub(crate) fn bread(fit: &GlmFit, columns: &[usize]) -> Result<Mat<f64>, Error> {
    let dispersion = fit
        .dispersion
        .filter(|&d| d > 0.0)
        .ok_or(Error::Undefined("a positive dispersion"))?;
    Ok(Mat::from_fn(columns.len(), columns.len(), |a, b| {
        fit.information_covariance()
            .get(columns[a], columns[b])
            .map_or(f64::NAN, |v| v / dispersion)
    }))
}

/// The columns that are not aliased.
pub(crate) fn kept_columns(fit: &GlmFit) -> Vec<usize> {
    (0..fit.coefficients.len())
        .filter(|&j| fit.coefficients[j].is_some())
        .collect()
}

/// The score factor `r_i = W_i e_i` of every row, 0 where the working weight
/// is not positive.
fn row_scores(link: Link, fit: &GlmFit, y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; y.len()];
    rows::each(&mut out, |i, r| {
        let w = fit.working_weights[i];
        *r = if w > 0.0 {
            w * (y[i] - fit.fitted[i]) / link.derivative(fit.linear_predictor[i])
        } else {
            0.0
        };
    });
    out
}

/// The meat `M` from the pieces: the design without aliased columns, the row
/// scores `r_i` and the leverages, for `Hc3`.
fn meat_of(
    reduced: MatRef<'_, f64>,
    scores: &[f64],
    leverage: Option<&[f64]>,
    clusters: Option<&Clusters>,
) -> Result<Mat<f64>, Error> {
    Ok(match leverage {
        Some(leverage) => meat(reduced, |i| scores[i] / (1.0 - leverage[i]), clusters)?,
        None => meat(reduced, |i| scores[i], clusters)?,
    })
}

/// The sandwich of `fit` under `link`, from the design `x` and response `y`.
pub(crate) fn sandwich_of(
    link: Link,
    fit: &GlmFit,
    x: MatRef<'_, f64>,
    y: &[f64],
    clusters: Option<&Clusters>,
    kind: SandwichType,
) -> Result<Covariance, Error> {
    let (n, p) = (x.nrows(), x.ncols());
    for (what, expected, found) in [
        ("y", n, y.len()),
        ("fitted", n, fit.fitted.len()),
        ("coefficients", p, fit.coefficients.len()),
    ] {
        crate::error::length(what, expected, found)?;
    }
    crate::error::finite("y", y)?;
    crate::error::finite_matrix("x", x)?;
    sandwich_of_finite(link, fit, x, y, clusters, kind)
}

/// [`sandwich_of`] of a design and response of the fit's shape whose values
/// are finite, as those of a [`GlmData`] are. The design is read in place
/// when it is column-major and no column is aliased.
pub(crate) fn sandwich_of_finite(
    link: Link,
    fit: &GlmFit,
    x: MatRef<'_, f64>,
    y: &[f64],
    clusters: Option<&Clusters>,
    kind: SandwichType,
) -> Result<Covariance, Error> {
    let (n, p) = (x.nrows(), x.ncols());
    if kind == SandwichType::Hc3 && clusters.is_some() {
        return Err(Error::Unsupported {
            what: "HC3 with clusters",
        });
    }
    let columns = kept_columns(fit);
    let copy;
    let reduced = if columns.len() == p && x.try_as_col_major().is_some() {
        x
    } else {
        let keep: Vec<bool> = (0..p).map(|j| fit.coefficients[j].is_some()).collect();
        copy = select_columns(x, &keep);
        copy.as_ref()
    };
    let inverse = bread(fit, &columns)?;
    let scores = row_scores(link, fit, y);
    let leverage: Option<Vec<f64>> =
        (kind == SandwichType::Hc3).then(|| leverages_of(reduced, &inverse, &fit.working_weights));
    let factor = kind.factor(n, fit.rank, clusters.map(Clusters::count));
    let middle = meat_of(reduced, &scores, leverage.as_deref(), clusters)?;
    let v = sandwich_with_inverse(inverse.as_ref(), middle.as_ref());
    place(&v, factor, &columns, p)
}

impl GlmFit {
    /// The fit with its data, checked once to be the data of the fit, for
    /// [`scores`](CheckedFit::scores), [`bread`](CheckedFit::bread) and
    /// [`influence_functions`](CheckedFit::influence_functions) of the same
    /// fit without a check for each.
    ///
    /// ```
    /// use epistat_glm::{Family, Glm, GlmData, Link};
    /// use epistat_linalg::Mat;
    ///
    /// let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    /// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data)?;
    /// let checked = fit.checked(&data)?;
    /// assert_eq!(checked.scores()?, fit.scores(&data)?);
    /// assert_eq!(checked.bread()?, fit.bread(&data)?);
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit.
    pub fn checked<'a>(&'a self, data: &GlmData<'a>) -> Result<CheckedFit<'a>, Error> {
        self.check_data(data)?;
        let r = row_scores(self.link(), self, data.y());
        let scale = self.score_scale(&r);
        Ok(CheckedFit {
            fit: self,
            x: data.x(),
            r,
            scale,
            columns: kept_columns(self),
        })
    }

    /// The score contributions of the rows, `n x k` over the `k` columns that
    /// are not aliased, in their order, as `sandwich::estfun` gives them for
    /// a `glm`: row `i` is `r_i x_i / φ_s`; see the
    /// [module](crate::robust#scores-and-bread).
    ///
    /// ```
    /// use epistat_glm::{Family, Glm, GlmData, Link};
    /// use epistat_linalg::Mat;
    ///
    /// let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    /// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data)?;
    /// let scores = fit.scores(&data)?;
    /// // One row per row of the data, one column per coefficient. At the
    /// // maximum the columns sum to zero.
    /// assert_eq!((scores.rows().len(), scores.row(0).map(<[f64]>::len)), (8, Some(2)));
    /// assert!(scores.column(1).sum::<f64>().abs() < 1e-4);
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] and [`Error::OtherData`] when `data` are not the data
    /// of the fit, and [`Error::Undefined`] for a family whose dispersion is
    /// estimated when every score is 0, where `φ_s` is.
    pub fn scores_data(&self, data: &GlmData<'_>) -> Result<Matrix, Error> {
        self.checked(data)?.scores()
    }

    /// The bread of the sandwich, `k x k` over the columns that are not
    /// aliased, as `sandwich::bread` gives it for a `glm`: `N A^-1 φ_s`, with
    /// `N` the rank and the residual degrees of freedom together; see the
    /// [module](crate::robust#scores-and-bread).
    ///
    /// # Errors
    ///
    /// As [`scores`](Self::scores), and [`Error::Undefined`] when the fit has
    /// no positive dispersion.
    pub fn bread_data(&self, data: &GlmData<'_>) -> Result<Matrix, Error> {
        self.checked(data)?.bread()
    }

    /// The influence functions of the coefficients on their own scale, `n x
    /// k` over the `k` columns that are not aliased: row `i` is `B ψ_i / N`
    /// with the scores of [`scores`](Self::scores) and the bread of
    /// [`bread`](Self::bread), R's `estfun(fit) %*% bread(fit) / N`. The sum
    /// of their outer products is the `Unadjusted` sandwich; see the
    /// [module](crate::robust#scores-and-bread). These are the dfbeta-scale
    /// values, `1/n` of those of
    /// [`coefficient_influence`](Self::coefficient_influence) for `n` rows.
    ///
    /// ```
    /// use epistat_glm::{Family, Glm, GlmData, Link};
    /// use epistat_linalg::Mat;
    ///
    /// let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    /// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data)?;
    /// let influence = fit.influence_functions(&data)?;
    /// // At the maximum the influences of a coefficient sum to zero.
    /// assert!(influence.column(1).sum::<f64>().abs() < 1e-6);
    /// # Ok::<(), epistat_glm::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`bread`](Self::bread).
    pub fn influence_functions_data(&self, data: &GlmData<'_>) -> Result<Matrix, Error> {
        self.checked(data)?.influence_functions()
    }

    /// The influence function of the coefficients on the per-unit scale of
    /// [`epistat_inference::influence`], one column per coefficient that is
    /// not aliased, in order, keyed by the rows of the data: value `i` of
    /// column `a` is `n` times entry `(i, a)` of
    /// [`influence_functions`](Self::influence_functions), with `n` the
    /// number of rows. [`Influence::variance`] gives the `ClusterCount`
    /// sandwich of [`sandwich`](Self::sandwich), clustered by positional
    /// clusters or by clusters from [`Clusters::per_row`]; see the
    /// [module](crate::robust#influence-on-the-per-unit-scale).
    ///
    /// ```
    /// use epistat_glm::{Family, Glm, GlmData, Link, SandwichType};
    /// use epistat_inference::Clusters;
    /// use epistat_linalg::Mat;
    ///
    /// let x = Mat::from_fn(8, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
    /// let y = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    /// let data = GlmData::builder(x.as_ref(), &y).build()?;
    /// let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data)?;
    /// let influence = fit.coefficient_influence(&data)?;
    /// let clusters = Clusters::from_codes(&[0, 0, 1, 1, 2, 2, 3, 3]);
    /// let from_influence = influence.variance(Some(&clusters))?;
    /// let sandwich = fit.sandwich(&data, Some(&clusters), SandwichType::ClusterCount)?;
    /// let (a, b) = (from_influence.get(1, 1).unwrap(), sandwich.get(1, 1).unwrap());
    /// assert!((a - b).abs() < 1e-12 * b);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`bread`](Self::bread), [`Error::Input`] for more rows than a `u32`
    /// counts, and [`Error::Inference`] when every coefficient is aliased.
    pub fn coefficient_influence_data(&self, data: &GlmData<'_>) -> Result<Influence, Error> {
        self.checked(data)?.coefficient_influence()
    }

    /// `φ_s`: 1 for a family whose dispersion is fixed, `Σ r_i² / Σ W_i`
    /// otherwise, `None` where that is not positive and finite.
    fn score_scale(&self, r: &[f64]) -> Option<f64> {
        if self.family().fixed_dispersion() {
            return Some(1.0);
        }
        let squares: f64 = r.iter().map(|v| v * v).sum();
        let weights: f64 = self.working_weights.iter().sum();
        let scale = squares / weights;
        (scale > 0.0 && scale.is_finite()).then_some(scale)
    }
}

/// A fit and its data, checked by [`GlmFit::checked`] to be the data of the fit,
/// with the row scores `r_i` and `φ_s` of the
/// [module](crate::robust#scores-and-bread) formed once.
#[derive(Clone, Debug)]
pub struct CheckedFit<'a> {
    fit: &'a GlmFit,
    x: MatRef<'a, f64>,
    r: Vec<f64>,
    scale: Option<f64>,
    columns: Vec<usize>,
}

impl CheckedFit<'_> {
    /// The scores of [`GlmFit::scores`].
    ///
    /// # Errors
    ///
    /// [`Error::Undefined`] for a family whose dispersion is estimated when
    /// every score is 0, where `φ_s` is.
    pub fn scores(&self) -> Result<Matrix, Error> {
        let (x, r, columns) = (self.x, &self.r, &self.columns);
        let scale = self.scale()?;
        Ok(Matrix::from_fn(x.nrows(), columns.len(), |i, a| {
            r[i] * x[(i, columns[a])] / scale
        })?)
    }

    /// The bread of [`GlmFit::bread`].
    ///
    /// # Errors
    ///
    /// As [`scores`](Self::scores), and [`Error::Undefined`] when the fit has
    /// no positive dispersion.
    pub fn bread(&self) -> Result<Matrix, Error> {
        let scale = self.scale()?;
        let inverse = bread(self.fit, &self.columns)?;
        let total = self.total();
        Ok(Matrix::from_fn(
            self.columns.len(),
            self.columns.len(),
            |a, b| inverse[(a, b)] * total * scale,
        )?)
    }

    /// The influence functions of [`GlmFit::influence_functions`].
    ///
    /// # Errors
    ///
    /// As [`bread`](Self::bread).
    pub fn influence_functions(&self) -> Result<Matrix, Error> {
        let (n, k) = (self.x.nrows(), self.columns.len());
        let mut values = vec![0.0; n * k];
        self.influence_into(MatMut::from_row_major_slice_mut(&mut values, n, k))?;
        Ok(Matrix::new(n, k, values)?)
    }

    /// The influence functions of [`GlmFit::influence_functions`] written into
    /// `out`, `n x k` and of any layout, such as columns of a larger matrix.
    ///
    /// # Errors
    ///
    /// As [`bread`](Self::bread), and [`Error::Input`] when `out` is not `n x
    /// k`.
    pub fn influence_into(&self, mut out: MatMut<'_, f64>) -> Result<(), Error> {
        crate::error::length("rows of the output", self.x.nrows(), out.nrows())?;
        crate::error::length("columns of the output", self.columns.len(), out.ncols())?;
        let scale = self.scale()?;
        let inverse = bread(self.fit, &self.columns)?;
        let total = self.total();
        let k = self.columns.len();
        // The entries of `B / N` and of `ψ_i` as `bread` and `scores` give
        // them, so that the result is their product to the bit.
        let b: Vec<f64> = (0..k * k)
            .map(|e| inverse[(e / k, e % k)] * total * scale / total)
            .collect();
        let copy = contiguous_copy(self.x);
        let x = column_slices(self.x, &copy);
        let x: Vec<&[f64]> = self.columns.iter().map(|&j| x[j]).collect();
        let mut psi = vec![0.0; k];
        for (i, &ri) in self.r.iter().enumerate() {
            for (value, column) in psi.iter_mut().zip(&x) {
                *value = ri * column[i] / scale;
            }
            for (a, row) in b.chunks_exact(k.max(1)).take(k).enumerate() {
                out[(i, a)] = row.iter().zip(&psi).map(|(b, p)| b * p).sum::<f64>();
            }
        }
        Ok(())
    }

    /// The influence function of [`GlmFit::coefficient_influence`].
    ///
    /// # Errors
    ///
    /// As [`GlmFit::coefficient_influence`].
    pub fn coefficient_influence(&self) -> Result<Influence, Error> {
        let (n, k) = (self.x.nrows(), self.columns.len());
        let rows =
            (0..epistat_core::check::fits_u32("rows of an influence function", n)?).collect();
        let mut values = vec![0.0; n * k];
        self.influence_into(MatMut::from_column_major_slice_mut(&mut values, n, k))?;
        // `influence_into` gives `B ψ_i / N`, whose squares sum to the
        // variance: the dfbeta scale, which `from_values` multiplies by `n`.
        Ok(Influence::from_values(
            values,
            Keys::Rows(rows),
            k,
            InfluenceScale::Dfbeta,
            ClusterRule::SmallSample,
        )?)
    }

    /// `N`, the rank and the residual degrees of freedom together.
    fn total(&self) -> f64 {
        (self.fit.rank + self.fit.residual_df) as f64
    }

    /// `φ_s`, or [`Error::Undefined`] where it is not.
    fn scale(&self) -> Result<f64, Error> {
        self.scale
            .ok_or(Error::Undefined("the dispersion of the scores"))
    }
}

/// The scale on which a risk is compared.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum RiskScale {
    /// Risk ratios: the Poisson family with a log link.
    Ratio,
    /// Risk differences: the binomial family with an identity link.
    Difference,
}

epistat_core::spec! {
    /// Risk ratios or risk differences of a binary outcome by modified
    /// Poisson regression and its sandwich covariance, as the
    /// [module](self#modified-poisson-regression) describes.
    #[derive(Clone, Debug, PartialEq)]
    pub struct RiskRegression {
        required {
            /// Ratios or differences.
            scale / get_scale: RiskScale, r _;
        }
        optional {
            /// The covariates, built into the design with the intercept.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The small-sample form of the sandwich.
            sandwich / get_sandwich: SandwichType = SandwichType::ClusterCount, r "type";
            /// What the fit accepts of a result it flags: non-convergence is
            /// refused unless accepted here.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of every interval the fit reports.
            level / get_level: Level = Level::P95, r "level";
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the fit's diagnostics.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome, a bool or 0 and 1.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the case weights and what they mean.
            weights / get_weights: Weights as into, r "weights";
            /// The column added to the linear predictor.
            offset / get_offset: String as into, r "offset";
            /// The column of the clusters, within which the scores are summed.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

/// A risk regression and its sandwich covariance.
#[derive(Clone, Debug)]
pub struct RiskFit {
    fit: GlmFit,
    robust_covariance: Covariance,
    n_fitted_above_one: usize,
    max_fitted: f64,
    scale: RiskScale,
    level: Level,
}

impl RiskFit {
    /// The fit of the model. Its own covariance is the model-based one,
    /// which is not valid for a binary outcome under the Poisson family.
    #[must_use]
    pub const fn glm(&self) -> &GlmFit {
        &self.fit
    }

    /// The sandwich covariance, $p \times p$.
    #[must_use]
    pub const fn robust_covariance(&self) -> &Covariance {
        &self.robust_covariance
    }

    /// The number of rows with a fitted value above 1, where the log-linear
    /// model of a risk does not hold.
    #[must_use]
    pub const fn n_fitted_above_one(&self) -> usize {
        self.n_fitted_above_one
    }

    /// The largest fitted value.
    #[must_use]
    pub const fn max_fitted(&self) -> f64 {
        self.max_fitted
    }

    /// Ratios or differences.
    #[must_use]
    pub const fn scale(&self) -> RiskScale {
        self.scale
    }
}

impl RiskRegression {
    /// The roles of the specification.
    fn roles(&self) -> Roles<'_> {
        Roles {
            outcome: self.get_outcome().map(String::as_str),
            weights: self.get_weights(),
            offset: self.get_offset().map(String::as_str),
            exposure: None,
            cluster: self.get_cluster().map(String::as_str),
            cluster_order: *self.get_cluster_order(),
            terms: self.get_terms(),
            intercept: Intercept::Included,
        }
    }

    /// Fits the model to `data`, the outcome, weights, offset and clusters
    /// read from the columns the specification names and the design built
    /// from its terms with an intercept.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it; [`FitError::Failed`] with the errors of
    /// reading the roles and building the design, as in
    /// [`Glm::fit`], and of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> Result<RiskFit, FitError<RiskFit, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> Result<RiskFit, FitError<RiskFit, Error>> {
        let roles = self.roles();
        let kept = bind::Kept::rows(data, &roles.columns(), self.missing, counts)?;
        let bound = bind::bind(&roles, kept.table(data), kept.counts(counts))?;
        let names = bound.names();
        let view = bind::view(&bound, &names, None)?;
        bind::finish(self.fit_data(&view, bound.clusters.as_ref()), |mut fit| {
            fit.fit.coding = Some(bound.design.coding().clone());
            kept.record(&mut fit.fit.diagnostics);
            Ok(fit)
        })
    }

    /// Fits the model to the binary outcome of `data`, in $[0, 1]$, the
    /// engine of [`fit`](Self::fit), with the scores summed within
    /// `clusters` when given. The prior weights and offset of `data` enter
    /// the fit; its starting coefficients are not used.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when it did not converge and the
    /// policy does not accept it; [`FitError::Failed`] with
    /// [`Error::Response`] for a response outside $[0, 1]$, and the errors of
    /// [`Glm::fit_data`] and of the sandwich.
    pub fn fit_data(
        &self,
        data: &GlmData<'_>,
        clusters: Option<&Clusters>,
    ) -> Result<RiskFit, FitError<RiskFit, Error>> {
        let (x, y) = (data.x(), data.y());
        if let Some((row, &value)) = y
            .iter()
            .enumerate()
            .find(|&(_, &v)| !(0.0..=1.0).contains(&v))
        {
            return Err(Error::Response { row, value }.into());
        }
        let data = data.with_start(None)?;
        let (model, fit) = match self.scale {
            RiskScale::Ratio => {
                let model = Glm::new(Family::Poisson, Link::Log);
                let fit = model.fit_inner(&data)?;
                (model, fit)
            }
            RiskScale::Difference => {
                let model = Glm::new(Family::Binomial, Link::Identity);
                match model.fit_inner(&data) {
                    Ok(fit) => (model, fit),
                    Err(Error::NoValidStart | Error::StepHalving) => {
                        let ols = Glm::new(Family::Gaussian, Link::Identity).fit_inner(&data)?;
                        let start: Vec<f64> =
                            ols.coefficients.iter().map(|c| c.unwrap_or(0.0)).collect();
                        let fit = model.fit_inner(&data.with_start(Some(&start))?)?;
                        (model, fit)
                    }
                    Err(error) => return Err(error.into()),
                }
            }
        };
        let robust_covariance =
            sandwich_of(*model.get_link(), &fit, x, y, clusters, self.sandwich)?;
        let n_fitted_above_one = fit.fitted.iter().filter(|&&m| m > 1.0).count();
        let max_fitted = fit.fitted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        RiskFit {
            fit,
            robust_covariance,
            n_fitted_above_one,
            max_fitted,
            scale: self.scale,
            level: self.level,
        }
        .settle(self.policy)
    }
}

impl Settle for RiskFit {
    fn diagnostics_mut(&mut self) -> &mut epistat_core::Diagnostics {
        &mut self.fit.diagnostics
    }
}

impl Estimator for RiskRegression {
    type Fit = RiskFit;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<RiskFit, FitError<RiskFit, Error>> {
        Self::fit(self, data)
    }

    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<RiskFit, FitError<RiskFit, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

/// Log risk ratios or risk differences, with the sandwich covariance by
/// default and the model-based one of the fit on request.
impl Tidy for RiskFit {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients, Error> {
        let effect = match self.scale {
            RiskScale::Ratio => EffectScale::LogRiskRatio,
            RiskScale::Difference => EffectScale::Identity,
        };
        let covariance = match variance {
            VarianceKind::Robust => self.robust_covariance.clone(),
            VarianceKind::ModelBased => self.fit.covariance.clone(),
            _ => {
                return Err(Error::Unsupported {
                    what: "a replicate covariance, which a risk regression does not have",
                });
            }
        };
        let table = epistat_stats::coefficients(
            self.fit.names(),
            &self.fit.coefficients,
            covariance,
            level,
            variance,
            effect,
            None,
        )
        .map_err(Error::Table)?;
        match &self.fit.coding {
            Some(coding) => Ok(table.with_groups(coding.groups())?),
            None => Ok(table),
        }
    }

    /// The sandwich, which a binary outcome under the Poisson family needs.
    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

impl Fitted for RiskFit {
    type Error = Error;

    fn diagnostics(&self) -> &epistat_core::Diagnostics {
        &self.fit.diagnostics
    }

    fn glance(&self) -> Glance {
        Fitted::glance(&self.fit)
    }

    fn to_table(&self) -> Table<'static> {
        epistat_core::Tidy::tidy_table(self)
    }
}

impl core::fmt::Display for RiskFit {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let title = match self.scale {
            RiskScale::Ratio => "Risk ratios by modified Poisson regression",
            RiskScale::Difference => "Risk differences by binomial regression",
        };
        crate::fitted::display(self, title, f)
    }
}
