//! The data views the models take.
//!
//! Each model takes its data as one borrowed view, built by a builder whose
//! `build` checks the columns once and returns a `Result`. A bootstrap or a
//! search over controls builds the view once and fits it many times. The
//! views hold no copy of the data.
//!
//! | view | models | columns |
//! |---|---|---|
//! | [`GlmData`] | [`Glm`](crate::Glm), [`NegBin`](crate::NegBin), [`ElasticNet`](crate::ElasticNet) | design, response, weights, offset, starting coefficients |
//! | [`GeeData`] | [`Gee`](crate::Gee) | design, response, clusters, waves, weights, offset |
//! | [`OrdinalData`] | [`Ordinal`](crate::Ordinal) | design, category-specific design, categories, weights, offset, clusters |
//! | [`MultinomData`] | [`Multinom`](crate::Multinom) | design, class labels, weights |
//!
//! # Checks
//!
//! Every view refuses, with [`Error::Input`](crate::Error::Input):
//!
//! - a design without rows ([`InputError::Empty`]),
//! - a column whose length is not the number of rows of the design, or
//!   starting coefficients whose length is not its number of columns
//!   ([`InputError::Length`]),
//! - a value of the design, the response, the offset or the starting
//!   coefficients that is NaN or infinite ([`InputError::NotFinite`], with the
//!   row; for the design the row of the first such entry, columns read in
//!   order),
//! - a weight that is NaN or infinite ([`InputError::NotFinite`]) or
//!   negative ([`InputError::Domain`]),
//! - column names, when given, that are not one per column of the design
//!   ([`InputError::Length`]) or repeat an earlier name
//!   ([`InputError::Duplicate`], with the position of the repeat).
//!
//! # Intercept
//!
//! No view adds an intercept: the design is the model's design as given,
//! as R's `model.matrix` gives it. A model with an intercept has a column of
//! ones, which [`from_columns`](epistat_linalg::design::from_columns)`(.., true)`
//! puts first. [`Glm`](crate::Glm) fits a design without one, as R's
//! `y ~ 0 + x` does, and a ridge or penalty that spares the intercept takes
//! it to be the first column and checks that it is constant. The ordinal
//! model is the exception: its thresholds are the intercepts, so its design
//! must have none.
//!
//! A weight of 0 is allowed: its row does not enter the fit. What the
//! response must be depends on the model (a count, a proportion, a positive
//! cost), so the model checks it when it fits, with
//! [`Error::Response`](crate::Error::Response).

use epistat_core::{CaseWeights, InputError, WeightKind, check};
use epistat_linalg::MatRef;

use crate::Error;
use crate::error::{finite, finite_matrix, length, weights as check_weights};

/// The design with the weights and offset that every view has, checked.
#[derive(Clone, Copy, Debug)]
struct Common<'a> {
    x: MatRef<'a, f64>,
    weights: Option<&'a [f64]>,
    offset: Option<&'a [f64]>,
    names: Option<&'a [&'a str]>,
    kind: WeightKind,
}

impl Common<'_> {
    /// The weights are prior weights, or [`Error::Unsupported`] naming `what`.
    fn prior_only(&self, what: &'static str) -> Result<(), Error> {
        match self.kind {
            WeightKind::Prior => Ok(()),
            _ => Err(Error::Unsupported { what }),
        }
    }

    fn check(self) -> Result<Self, Error> {
        let n = self.x.nrows();
        check::non_empty("x", n)?;
        if let Some(names) = self.names {
            length("names", self.x.ncols(), names.len())?;
            if let Some(row) = (1..names.len()).find(|&j| names[..j].contains(&names[j])) {
                return Err(InputError::Duplicate { what: "names", row }.into());
            }
        }
        if let Some(w) = self.weights {
            length("weights", n, w.len())?;
            check_weights("weights", w)?;
        }
        if let Some(o) = self.offset {
            length("offset", n, o.len())?;
            finite("offset", o)?;
        }
        finite_matrix("x", self.x)?;
        Ok(self)
    }
}

/// The data of a generalised linear model: a design, a response and optional
/// prior weights, offset and starting coefficients.
///
/// ```
/// use epistat_glm::{Family, Glm, GlmData, Link};
/// use epistat_linalg::Mat;
///
/// let x = Mat::from_fn(6, 2, |i, j| if j == 0 { 1.0 } else { i as f64 });
/// let y = [0.0, 0.0, 1.0, 0.0, 1.0, 1.0];
/// let w = [1.0, 2.0, 1.0, 1.0, 2.0, 1.0];
/// let data = GlmData::builder(x.as_ref(), &y).weights(&w).build()?;
/// let fit = Glm::new(Family::Binomial, Link::Logit).fit(&data)?;
/// assert!(fit.converged);
/// # Ok::<(), epistat_glm::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct GlmData<'a> {
    common: Common<'a>,
    y: &'a [f64],
    start: Option<&'a [f64]>,
    terms: Option<&'a [&'a str]>,
}

/// The builder of [`GlmData`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct GlmDataBuilder<'a> {
    data: GlmData<'a>,
}

impl<'a> GlmData<'a> {
    /// The response `y` on the columns of the design `x`, one row each.
    pub const fn builder(x: MatRef<'a, f64>, y: &'a [f64]) -> GlmDataBuilder<'a> {
        GlmDataBuilder {
            data: Self {
                common: Common {
                    x,
                    weights: None,
                    offset: None,
                    names: None,
                    kind: WeightKind::Prior,
                },
                y,
                start: None,
                terms: None,
            },
        }
    }

    /// The term of each column of the design, if given: the columns with one
    /// label, such as the indicators of a factor or a spline basis, form one
    /// term, which [`Fit::drop1`](crate::Fit::drop1) drops as a whole.
    #[must_use]
    pub const fn terms(&self) -> Option<&'a [&'a str]> {
        self.terms
    }

    /// The names of the columns of the design, if given.
    #[must_use]
    pub const fn names(&self) -> Option<&'a [&'a str]> {
        self.common.names
    }

    /// The design.
    #[must_use]
    pub const fn x(&self) -> MatRef<'a, f64> {
        self.common.x
    }

    /// The response.
    #[must_use]
    pub const fn y(&self) -> &'a [f64] {
        self.y
    }

    /// The weights, 1 for every row when `None`, of the kind
    /// [`weight_kind`](Self::weight_kind) gives.
    #[must_use]
    pub const fn weights(&self) -> Option<&'a [f64]> {
        self.common.weights
    }

    /// What the weights mean: [`WeightKind::Prior`] unless the view was
    /// built with [`case_weights`](GlmDataBuilder::case_weights).
    #[must_use]
    pub const fn weight_kind(&self) -> WeightKind {
        self.common.kind
    }

    /// The offset, 0 for every row when `None`.
    #[must_use]
    pub const fn offset(&self) -> Option<&'a [f64]> {
        self.common.offset
    }

    /// The starting coefficients, one per column of the design.
    #[must_use]
    pub const fn start(&self) -> Option<&'a [f64]> {
        self.start
    }

    /// The number of rows.
    #[must_use]
    pub fn n_rows(&self) -> usize {
        self.common.x.nrows()
    }

    /// The number of columns of the design.
    #[must_use]
    pub fn n_columns(&self) -> usize {
        self.common.x.ncols()
    }

    /// The weights are prior weights, or [`Error::Unsupported`] naming
    /// `what`, a model that takes no other kind.
    pub(crate) fn prior_weights_only(&self, what: &'static str) -> Result<(), Error> {
        match self.common.kind {
            WeightKind::Prior => Ok(()),
            _ => Err(Error::Unsupported { what }),
        }
    }

    /// The view with other starting coefficients, checked as `build` checks
    /// them.
    pub(crate) fn with_start(self, start: Option<&'a [f64]>) -> Result<Self, Error> {
        if let Some(s) = start {
            length("start", self.n_columns(), s.len())?;
            finite("start", s)?;
        }
        Ok(Self { start, ..self })
    }

    /// The view with the design `x`, of the same rows, and the starting
    /// coefficients `start`, one per column of `x`, without names or terms:
    /// the data of a model with other columns.
    pub(crate) fn with_design<'b>(
        &self,
        x: MatRef<'b, f64>,
        start: Option<&'b [f64]>,
    ) -> GlmData<'b>
    where
        'a: 'b,
    {
        GlmData {
            common: Common {
                x,
                names: None,
                ..self.common
            },
            y: self.y,
            start,
            terms: None,
        }
    }

    /// The view with the column names `names`, one per column and distinct,
    /// unchecked.
    pub(crate) const fn with_names(mut self, names: Option<&'a [&'a str]>) -> Self {
        self.common.names = names;
        self
    }

    /// The view of the given parts, each checked as `build` checks it.
    pub(crate) fn from_parts(
        x: MatRef<'a, f64>,
        y: &'a [f64],
        weights: Option<&'a [f64]>,
        offset: Option<&'a [f64]>,
        start: Option<&'a [f64]>,
    ) -> Result<Self, Error> {
        let mut builder = Self::builder(x, y);
        builder.data.common.weights = weights;
        builder.data.common.offset = offset;
        builder.data.start = start;
        builder.build()
    }
}

impl<'a> GlmDataBuilder<'a> {
    /// Prior weights, as R's `weights`: 1 when not given, and a row of weight
    /// 0 does not enter the fit. Frequency and sampling weights are given
    /// with [`case_weights`](Self::case_weights).
    #[doc(hidden)]
    #[deprecated(
        since = "0.3.0",
        note = "use case_weights(CaseWeights::new(w)?), which checks the weights where they are built; removed in 0.4.0"
    )]
    pub const fn weights(mut self, weights: &'a [f64]) -> Self {
        self.data.common.weights = Some(weights);
        self.data.common.kind = WeightKind::Prior;
        self
    }

    /// Weights of a kind, checked where they were built. [`Glm::fit`]
    /// treats them as the table of [`epistat_core::weights`] says:
    ///
    /// - prior weights, from [`CaseWeights::new`], as R's `weights`: a row of
    ///   weight 0 does not enter the fit;
    /// - frequency weights as rows that occur `w` times, so the residual
    ///   degrees of freedom are `sum(w) - rank` and the dispersion, the
    ///   standard errors and the likelihood are those of the expanded rows;
    /// - sampling weights in the estimating equations only: the fit has no
    ///   model-based covariance, and its standard errors are those of
    ///   [`Fit::sandwich`](crate::Fit::sandwich), as `survey::svyglm`.
    ///
    /// The other models of the crate take prior weights only and refuse the
    /// other two kinds.
    ///
    /// ```
    /// use epistat_core::CaseWeights;
    /// use epistat_glm::{Family, Glm, GlmData, Link, from_columns};
    ///
    /// let x = from_columns(&[&[1.0, 2.0, 3.0, 4.0]], true)?;
    /// let (y, count) = ([1.1, 1.9, 3.2, 3.9], [2.0, 1.0, 3.0, 2.0]);
    /// let data = GlmData::builder(x.as_ref(), &y)
    ///     .case_weights(CaseWeights::frequency(&count)?)
    ///     .build()?;
    /// let fit = Glm::new(Family::Gaussian, Link::Identity).fit(&data)?;
    /// assert_eq!(fit.residual_df, 6);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// [`Glm::fit`]: crate::Glm::fit
    pub const fn case_weights(mut self, weights: CaseWeights<'a>) -> Self {
        self.data.common.weights = Some(weights.as_slice());
        self.data.common.kind = weights.kind();
        self
    }

    /// An offset added to the linear predictor, as R's `offset`.
    pub const fn offset(mut self, offset: &'a [f64]) -> Self {
        self.data.common.offset = Some(offset);
        self
    }

    /// Starting coefficients, one per column of the design, as R's `start`.
    pub const fn start(mut self, start: &'a [f64]) -> Self {
        self.data.start = Some(start);
        self
    }

    /// A name for each column of the design, which the fit's coefficient
    /// table and [`Fit::coefficient`](crate::Fit::coefficient) use; `x0`,
    /// `x1`, ... when not given.
    pub const fn names(mut self, names: &'a [&'a str]) -> Self {
        self.data.common.names = Some(names);
        self
    }

    /// The term of each column of the design, as R's `assign` attribute of
    /// a model matrix: columns with the same label form one term, such as
    /// the indicators of a factor, which
    /// [`Fit::drop1`](crate::Fit::drop1) drops together. Without labels each
    /// column is its own term, named as the column.
    ///
    /// ```
    /// use epistat_glm::{GlmData, from_columns};
    ///
    /// let (age, b, c) = ([30.0, 41.0, 52.0, 38.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]);
    /// let x = from_columns(&[&age, &b, &c], true)?;
    /// let y = [0.0, 1.0, 1.0, 0.0];
    /// let data = GlmData::builder(x.as_ref(), &y)
    ///     .terms(&["(Intercept)", "age", "smoking", "smoking"])
    ///     .build()?;
    /// assert_eq!(data.terms().map(<[&str]>::len), Some(4));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    pub const fn terms(mut self, labels: &'a [&'a str]) -> Self {
        self.data.terms = Some(labels);
        self
    }

    /// The view, checked as the module documentation describes, and the
    /// term labels, when given, one per column.
    ///
    /// # Errors
    ///
    /// [`Error::Input`](crate::Error::Input) for a check that fails.
    pub fn build(self) -> Result<GlmData<'a>, Error> {
        let data = self.data;
        let common = data.common.check()?;
        let n = common.x.nrows();
        length("y", n, data.y.len())?;
        finite("y", data.y)?;
        if let Some(terms) = data.terms {
            length("terms", common.x.ncols(), terms.len())?;
        }
        let data = GlmData { common, ..data };
        data.with_start(data.start)
    }
}

/// The data of a GEE: a design, a response, the cluster of each row and
/// optional waves, prior weights and offset.
///
/// The rows of a cluster need not be adjacent. Without waves the rows of a
/// cluster are ordered as given.
#[derive(Clone, Copy, Debug)]
pub struct GeeData<'a> {
    common: Common<'a>,
    y: &'a [f64],
    clusters: &'a [u32],
    waves: Option<&'a [u32]>,
}

/// The builder of [`GeeData`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct GeeDataBuilder<'a> {
    data: GeeData<'a>,
}

impl<'a> GeeData<'a> {
    /// The response `y` on the columns of `x`, with the cluster of each row.
    pub const fn builder(
        x: MatRef<'a, f64>,
        y: &'a [f64],
        clusters: &'a [u32],
    ) -> GeeDataBuilder<'a> {
        GeeDataBuilder {
            data: Self {
                common: Common {
                    x,
                    weights: None,
                    offset: None,
                    names: None,
                    kind: WeightKind::Prior,
                },
                y,
                clusters,
                waves: None,
            },
        }
    }

    /// The names of the columns of the design, if given.
    #[must_use]
    pub const fn names(&self) -> Option<&'a [&'a str]> {
        self.common.names
    }

    /// The design.
    #[must_use]
    pub const fn x(&self) -> MatRef<'a, f64> {
        self.common.x
    }

    /// The response.
    #[must_use]
    pub const fn y(&self) -> &'a [f64] {
        self.y
    }

    /// The cluster of each row.
    #[must_use]
    pub const fn clusters(&self) -> &'a [u32] {
        self.clusters
    }

    /// The wave of each row, its time or position within its cluster.
    #[must_use]
    pub const fn waves(&self) -> Option<&'a [u32]> {
        self.waves
    }

    /// The prior weights, 1 for every row when `None`.
    #[must_use]
    pub const fn weights(&self) -> Option<&'a [f64]> {
        self.common.weights
    }

    /// The offset, 0 for every row when `None`.
    #[must_use]
    pub const fn offset(&self) -> Option<&'a [f64]> {
        self.common.offset
    }
}

impl<'a> GeeDataBuilder<'a> {
    /// The wave of each row, which orders the rows of a cluster and indexes
    /// the unstructured correlation.
    pub const fn waves(mut self, waves: &'a [u32]) -> Self {
        self.data.waves = Some(waves);
        self
    }

    /// Prior weights, which scale the variance of a row by `1 / w`.
    #[doc(hidden)]
    #[deprecated(
        since = "0.3.0",
        note = "use case_weights(CaseWeights::new(w)?); removed in 0.4.0"
    )]
    pub const fn weights(mut self, weights: &'a [f64]) -> Self {
        self.data.common.weights = Some(weights);
        self
    }

    /// Prior weights, from [`CaseWeights::new`], which scale the variance of a
    /// row by `1 / w`. A GEE takes no other kind: `build` refuses frequency
    /// and sampling weights.
    pub const fn case_weights(mut self, weights: CaseWeights<'a>) -> Self {
        self.data.common.weights = Some(weights.as_slice());
        self.data.common.kind = weights.kind();
        self
    }

    /// An offset added to the linear predictor.
    pub const fn offset(mut self, offset: &'a [f64]) -> Self {
        self.data.common.offset = Some(offset);
        self
    }

    /// A name for each column of the design, which the fit's coefficient
    /// table and [`Fit::coefficient`](crate::Fit::coefficient) use; `x0`,
    /// `x1`, ... when not given.
    pub const fn names(mut self, names: &'a [&'a str]) -> Self {
        self.data.common.names = Some(names);
        self
    }

    /// The view, checked as the module documentation describes.
    ///
    /// # Errors
    ///
    /// [`Error::Input`](crate::Error::Input) for a check that fails, and
    /// [`Error::Unsupported`](crate::Error::Unsupported) for weights that are
    /// not prior weights.
    pub fn build(self) -> Result<GeeData<'a>, Error> {
        let data = self.data;
        let common = data.common.check()?;
        common.prior_only("frequency or sampling weights for a GEE")?;
        let n = common.x.nrows();
        length("y", n, data.y.len())?;
        finite("y", data.y)?;
        length("clusters", n, data.clusters.len())?;
        if let Some(w) = data.waves {
            length("waves", n, w.len())?;
        }
        Ok(GeeData { common, ..data })
    }
}

/// The data of an ordinal model: a design, the category of each row and
/// optional category-specific columns, case weights, offset and clusters.
///
/// The design must not hold an intercept: the thresholds are the intercepts.
/// The columns of `nominal`, if given, have one coefficient per threshold, the
/// partial proportional odds model.
#[derive(Clone, Copy, Debug)]
pub struct OrdinalData<'a> {
    common: Common<'a>,
    nominal: Option<MatRef<'a, f64>>,
    y: &'a [u32],
    clusters: Option<&'a [u32]>,
}

/// The builder of [`OrdinalData`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct OrdinalDataBuilder<'a> {
    data: OrdinalData<'a>,
}

impl<'a> OrdinalData<'a> {
    /// The categories `y`, numbered `0..K`, on the columns of `x`.
    pub const fn builder(x: MatRef<'a, f64>, y: &'a [u32]) -> OrdinalDataBuilder<'a> {
        OrdinalDataBuilder {
            data: Self {
                common: Common {
                    x,
                    weights: None,
                    offset: None,
                    names: None,
                    kind: WeightKind::Prior,
                },
                nominal: None,
                y,
                clusters: None,
            },
        }
    }

    /// The names of the columns of the design, if given.
    #[must_use]
    pub const fn names(&self) -> Option<&'a [&'a str]> {
        self.common.names
    }

    /// The design.
    #[must_use]
    pub const fn x(&self) -> MatRef<'a, f64> {
        self.common.x
    }

    /// The category-specific columns.
    #[must_use]
    pub const fn nominal(&self) -> Option<MatRef<'a, f64>> {
        self.nominal
    }

    /// The category of each row.
    #[must_use]
    pub const fn y(&self) -> &'a [u32] {
        self.y
    }

    /// The case weights, 1 for every row when `None`.
    #[must_use]
    pub const fn weights(&self) -> Option<&'a [f64]> {
        self.common.weights
    }

    /// The offset, 0 for every row when `None`.
    #[must_use]
    pub const fn offset(&self) -> Option<&'a [f64]> {
        self.common.offset
    }

    /// The cluster of each row, for the robust covariance.
    #[must_use]
    pub const fn clusters(&self) -> Option<&'a [u32]> {
        self.clusters
    }
}

impl<'a> OrdinalDataBuilder<'a> {
    /// Category-specific columns, one row per row of the design.
    pub const fn nominal(mut self, nominal: MatRef<'a, f64>) -> Self {
        self.data.nominal = Some(nominal);
        self
    }

    /// Case weights.
    #[doc(hidden)]
    #[deprecated(
        since = "0.3.0",
        note = "use case_weights(CaseWeights::new(w)?); removed in 0.4.0"
    )]
    pub const fn weights(mut self, weights: &'a [f64]) -> Self {
        self.data.common.weights = Some(weights);
        self
    }

    /// Prior weights, from [`CaseWeights::new`]: a row of weight 0 does not
    /// enter. An ordinal model takes no other kind: `build` refuses frequency
    /// and sampling weights.
    pub const fn case_weights(mut self, weights: CaseWeights<'a>) -> Self {
        self.data.common.weights = Some(weights.as_slice());
        self.data.common.kind = weights.kind();
        self
    }

    /// An offset added to the linear predictor.
    pub const fn offset(mut self, offset: &'a [f64]) -> Self {
        self.data.common.offset = Some(offset);
        self
    }

    /// The cluster of each row, which sums the scores of the robust
    /// covariance within a cluster.
    pub const fn clusters(mut self, clusters: &'a [u32]) -> Self {
        self.data.clusters = Some(clusters);
        self
    }

    /// A name for each column of the design, which the fit's coefficient
    /// table and [`Fit::coefficient`](crate::Fit::coefficient) use; `x0`,
    /// `x1`, ... when not given.
    pub const fn names(mut self, names: &'a [&'a str]) -> Self {
        self.data.common.names = Some(names);
        self
    }

    /// The view, checked as the module documentation describes.
    ///
    /// # Errors
    ///
    /// [`Error::Input`](crate::Error::Input) for a check that fails, and
    /// [`Error::Unsupported`](crate::Error::Unsupported) for weights that are
    /// not prior weights.
    pub fn build(self) -> Result<OrdinalData<'a>, Error> {
        let data = self.data;
        let common = data.common.check()?;
        common.prior_only("frequency or sampling weights for an ordinal model")?;
        let n = common.x.nrows();
        length("y", n, data.y.len())?;
        if let Some(nominal) = data.nominal {
            length("nominal", n, nominal.nrows())?;
            finite_matrix("nominal", nominal)?;
        }
        if let Some(c) = data.clusters {
            length("clusters", n, c.len())?;
        }
        Ok(OrdinalData { common, ..data })
    }
}

/// The data of a multinomial logit: a design, the class of each row and
/// optional case weights.
#[derive(Clone, Copy, Debug)]
pub struct MultinomData<'a> {
    common: Common<'a>,
    y: &'a [usize],
    classes: usize,
}

/// The builder of [`MultinomData`].
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct MultinomDataBuilder<'a> {
    data: MultinomData<'a>,
}

impl<'a> MultinomData<'a> {
    /// The class labels `y`, each in `0..classes`, on the columns of `x`,
    /// which holds the intercept if the model has one.
    pub const fn builder(
        x: MatRef<'a, f64>,
        y: &'a [usize],
        classes: usize,
    ) -> MultinomDataBuilder<'a> {
        MultinomDataBuilder {
            data: Self {
                common: Common {
                    x,
                    weights: None,
                    offset: None,
                    names: None,
                    kind: WeightKind::Prior,
                },
                y,
                classes,
            },
        }
    }

    /// The names of the columns of the design, if given.
    #[must_use]
    pub const fn names(&self) -> Option<&'a [&'a str]> {
        self.common.names
    }

    /// The design.
    #[must_use]
    pub const fn x(&self) -> MatRef<'a, f64> {
        self.common.x
    }

    /// The class of each row.
    #[must_use]
    pub const fn y(&self) -> &'a [usize] {
        self.y
    }

    /// The number of classes.
    #[must_use]
    pub const fn classes(&self) -> usize {
        self.classes
    }

    /// The case weights, 1 for every row when `None`.
    #[must_use]
    pub const fn weights(&self) -> Option<&'a [f64]> {
        self.common.weights
    }

    /// The view of the given parts, checked as `build` checks them.
    pub(crate) fn from_parts(
        x: MatRef<'a, f64>,
        y: &'a [usize],
        classes: usize,
        weights: Option<&'a [f64]>,
    ) -> Result<Self, Error> {
        let mut builder = Self::builder(x, y, classes);
        builder.data.common.weights = weights;
        builder.build()
    }
}

impl<'a> MultinomDataBuilder<'a> {
    /// Case weights: a row of weight 0 does not enter.
    #[doc(hidden)]
    #[deprecated(
        since = "0.3.0",
        note = "use case_weights(CaseWeights::new(w)?); removed in 0.4.0"
    )]
    pub const fn weights(mut self, weights: &'a [f64]) -> Self {
        self.data.common.weights = Some(weights);
        self
    }

    /// Prior weights, from [`CaseWeights::new`]: a row of weight 0 does not
    /// enter. A multinomial logit takes no other kind: `build` refuses
    /// frequency and sampling weights.
    pub const fn case_weights(mut self, weights: CaseWeights<'a>) -> Self {
        self.data.common.weights = Some(weights.as_slice());
        self.data.common.kind = weights.kind();
        self
    }

    /// A name for each column of the design, which the fit's coefficient
    /// table uses; `x0`, `x1`, ... when not given.
    pub const fn names(mut self, names: &'a [&'a str]) -> Self {
        self.data.common.names = Some(names);
        self
    }

    /// The view, checked as the module documentation describes, and with at
    /// least two classes and every label below their number.
    ///
    /// # Errors
    ///
    /// [`Error::Input`](crate::Error::Input) for a check that fails,
    /// [`Error::Unsupported`](crate::Error::Unsupported) for weights that are
    /// not prior weights,
    /// [`Error::Invalid`](crate::Error::Invalid) for fewer than two classes
    /// and [`Error::Response`](crate::Error::Response) for a label that is
    /// not below their number.
    pub fn build(self) -> Result<MultinomData<'a>, Error> {
        let data = self.data;
        let common = data.common.check()?;
        common.prior_only("frequency or sampling weights for a multinomial logit")?;
        let n = common.x.nrows();
        length("y", n, data.y.len())?;
        if data.classes < 2 {
            return Err(Error::Invalid("a multinomial logit needs two classes"));
        }
        if let Some(row) = data.y.iter().position(|&c| c >= data.classes) {
            return Err(Error::Response {
                row,
                value: data.y[row] as f64,
            });
        }
        Ok(MultinomData { common, ..data })
    }
}
