//! The covariates of a model as a typed list of terms.

use epistat_core::Table;

use super::coding::has_one_level;
use crate::Error;

/// How a spline places its knots.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Knots {
    /// A natural spline of `df` columns, R's `ns(x, df = df)`: $\text{df} - 1$
    /// interior knots at evenly spaced quantiles of the column, the boundary
    /// knots at its range unless set.
    Df(usize),
    /// A restricted cubic spline on $k$ knots placed by Harrell's rule,
    /// `rms::rcs(x, k)`, which has $k - 1$ columns.
    Harrell(usize),
    /// The knots given: the interior knots of a natural spline, every knot
    /// of a restricted cubic spline.
    At(Vec<f64>),
}

impl Knots {
    /// `df` columns, with knots at quantiles; for a natural spline.
    #[must_use]
    pub const fn df(df: usize) -> Self {
        Self::Df(df)
    }

    /// $k$ knots by Harrell's rule; for a restricted cubic spline.
    #[must_use]
    pub const fn harrell(k: usize) -> Self {
        Self::Harrell(k)
    }

    /// The knots given, in increasing order.
    #[must_use]
    pub fn at(knots: impl Into<Vec<f64>>) -> Self {
        Self::At(knots.into())
    }
}

/// The kind of a spline basis.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum SplineKind {
    /// The natural cubic spline of R's `splines::ns`, without the constant.
    Natural,
    /// Harrell's restricted cubic spline of `rms::rcs`, with the linear
    /// function first.
    RestrictedCubic,
}

impl SplineKind {
    /// The prefix of the term's label: `ns` or `rcs`.
    #[must_use]
    pub const fn prefix(self) -> &'static str {
        match self {
            Self::Natural => "ns",
            Self::RestrictedCubic => "rcs",
        }
    }
}

/// A spline of one numeric column.
///
/// Its knots are placed once, on the data the design is built on, and kept,
/// so new data is evaluated on the same basis.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Spline {
    column: String,
    kind: SplineKind,
    knots: Knots,
    boundary: Option<(f64, f64)>,
}

impl Spline {
    /// A natural cubic spline of `column`, R's `ns`, with knots by
    /// [`Knots::df`] or [`Knots::at`].
    #[must_use]
    pub fn natural(column: impl Into<String>, knots: Knots) -> Self {
        Self {
            column: column.into(),
            kind: SplineKind::Natural,
            knots,
            boundary: None,
        }
    }

    /// A restricted cubic spline of `column`, `rms::rcs`, with knots by
    /// [`Knots::harrell`] or [`Knots::at`].
    #[must_use]
    pub fn restricted_cubic(column: impl Into<String>, knots: Knots) -> Self {
        Self {
            column: column.into(),
            kind: SplineKind::RestrictedCubic,
            knots,
            boundary: None,
        }
    }

    /// The same natural spline with the boundary knots `lower` and `upper`
    /// in place of the column's range, R's `Boundary.knots`.
    #[must_use]
    pub const fn boundary(mut self, lower: f64, upper: f64) -> Self {
        self.boundary = Some((lower, upper));
        self
    }

    /// The column.
    #[must_use]
    pub fn column(&self) -> &str {
        &self.column
    }

    /// The kind of basis.
    #[must_use]
    pub const fn kind(&self) -> SplineKind {
        self.kind
    }

    /// How the knots are placed.
    #[must_use]
    pub const fn knots(&self) -> &Knots {
        &self.knots
    }

    /// The boundary knots set, `None` for the column's range.
    #[must_use]
    pub const fn get_boundary(&self) -> Option<(f64, f64)> {
        self.boundary
    }
}

/// A factor: a column whose values are levels, coded by indicator columns.
///
/// The reference level is the first level unless named. Levels are ordered
/// naturally: numbers by value, text by its bytes, a factor column's levels
/// in their own order, `false` before `true`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Factor {
    column: String,
    reference: Option<String>,
}

impl Factor {
    /// The factor `column`, against its first level.
    #[must_use]
    pub fn new(column: impl Into<String>) -> Self {
        Self {
            column: column.into(),
            reference: None,
        }
    }

    /// The same factor against the level `level`, written as the level
    /// prints: `"M"`, `"1"`, `"true"`. R's `relevel(f, ref = level)`.
    #[must_use]
    pub fn reference(mut self, level: impl Into<String>) -> Self {
        self.reference = Some(level.into());
        self
    }

    /// The column.
    #[must_use]
    pub fn column(&self) -> &str {
        &self.column
    }

    /// The reference level named, `None` for the first level.
    #[must_use]
    pub fn get_reference(&self) -> Option<&str> {
        self.reference.as_deref()
    }
}

impl From<&str> for Factor {
    fn from(column: &str) -> Self {
        Self::new(column)
    }
}

impl From<String> for Factor {
    fn from(column: String) -> Self {
        Self::new(column)
    }
}

/// One variable of a term: a column and how it is coded.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Variable {
    /// A column whose coding is given elsewhere in the terms, or follows
    /// from its kind: an `f64` column is numeric; text, factor and bool
    /// columns are factors. An integer column must be declared.
    Column(String),
    /// A numeric column, one coefficient.
    Numeric(String),
    /// A factor.
    Factor(Factor),
    /// A spline.
    Spline(Spline),
}

impl Variable {
    /// The numeric column `column`.
    #[must_use]
    pub fn numeric(column: impl Into<String>) -> Self {
        Self::Numeric(column.into())
    }

    /// The column the variable reads.
    #[must_use]
    pub fn column(&self) -> &str {
        match self {
            Self::Column(column) | Self::Numeric(column) => column,
            Self::Factor(factor) => factor.column(),
            Self::Spline(spline) => spline.column(),
        }
    }
}

impl From<&str> for Variable {
    fn from(column: &str) -> Self {
        Self::Column(column.to_owned())
    }
}

impl From<String> for Variable {
    fn from(column: String) -> Self {
        Self::Column(column)
    }
}

impl From<Factor> for Variable {
    fn from(factor: Factor) -> Self {
        Self::Factor(factor)
    }
}

impl From<Spline> for Variable {
    fn from(spline: Spline) -> Self {
        Self::Spline(spline)
    }
}

/// The covariates of a model: main effects and interactions of a table's
/// columns, in the order given.
///
/// ```
/// use epistat_linalg::design::{Factor, Knots, Spline, Terms};
///
/// let terms = Terms::new()
///     .numeric("age")
///     .factor("sex")
///     .factor(Factor::new("parity").reference("1"))
///     .spline(Spline::natural("bmi", Knots::df(3)))
///     .interaction(["exposed", "sex"]);
/// assert_eq!(terms.len(), 5);
///
/// // One column, or several main effects, convert where `Terms` is taken.
/// assert_eq!(Terms::from("arm"), Terms::new().add("arm"));
/// assert_eq!(Terms::from(["age", "arm"]), Terms::new().add("age").add("arm"));
/// assert_eq!(Terms::from(Factor::new("parity").reference("1")).len(), 1);
/// ```
///
/// A variable has one coding wherever it appears: an interaction of a
/// column already in the terms takes that coding, and two different codings
/// of one column are an error when the design is built. The intercept is
/// not a term; the model decides it.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Terms {
    terms: Vec<Entry>,
}

/// One term as given: a main effect, or an interaction, which a design
/// refuses unless it has two or more distinct variables.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
enum Entry {
    Main(Variable),
    Interaction(Vec<Variable>),
}

impl Entry {
    fn variables(&self) -> &[Variable] {
        match self {
            Self::Main(variable) => core::slice::from_ref(variable),
            Self::Interaction(variables) => variables,
        }
    }
}

/// One column, coded by its kind as [`Terms::add`] codes it.
impl From<&str> for Terms {
    fn from(column: &str) -> Self {
        Self::new().add(column)
    }
}

/// One column, coded by its kind as [`Terms::add`] codes it.
impl From<String> for Terms {
    fn from(column: String) -> Self {
        Self::new().add(column)
    }
}

/// Main effects of the columns, in order, each coded by its kind as
/// [`Terms::add`] codes it: `.terms(["age", "sex"])`.
impl<const N: usize> From<[&str; N]> for Terms {
    fn from(columns: [&str; N]) -> Self {
        columns.into_iter().fold(Self::new(), Self::add)
    }
}

/// Main effects of the columns, in order, each coded by its kind as
/// [`Terms::add`] codes it.
impl From<Vec<&str>> for Terms {
    fn from(columns: Vec<&str>) -> Self {
        columns.into_iter().fold(Self::new(), Self::add)
    }
}

/// Main effects of the columns, in order, each coded by its kind as
/// [`Terms::add`] codes it.
impl From<Vec<String>> for Terms {
    fn from(columns: Vec<String>) -> Self {
        columns.into_iter().fold(Self::new(), Self::add)
    }
}

/// One factor.
impl From<Factor> for Terms {
    fn from(factor: Factor) -> Self {
        Self::new().factor(factor)
    }
}

/// One spline.
impl From<Spline> for Terms {
    fn from(spline: Spline) -> Self {
        Self::new().spline(spline)
    }
}

/// One variable as a main effect.
impl From<Variable> for Terms {
    fn from(variable: Variable) -> Self {
        Self::new().main(variable)
    }
}

impl Terms {
    /// No terms.
    #[must_use]
    pub const fn new() -> Self {
        Self { terms: Vec::new() }
    }

    /// The main effect of `column`, coded by its kind: an `f64` column is
    /// numeric; text, factor and bool columns are factors against their
    /// first level. An integer column is refused when the design is built
    /// unless the terms declare it elsewhere; use [`numeric`](Self::numeric)
    /// or [`factor`](Self::factor) for it.
    #[must_use]
    #[expect(
        clippy::should_implement_trait,
        reason = "adds a term as `+` does in an R formula; it is not arithmetic"
    )]
    pub fn add(self, column: impl Into<String>) -> Self {
        self.main(Variable::Column(column.into()))
    }

    /// The numeric column `column`, one coefficient. Integers are converted
    /// exactly and a bool column reads as 0 and 1.
    #[must_use]
    pub fn numeric(self, column: impl Into<String>) -> Self {
        self.main(Variable::Numeric(column.into()))
    }

    /// A factor, by column name against its first level, or a [`Factor`]
    /// with its reference level.
    #[must_use]
    pub fn factor(self, factor: impl Into<Factor>) -> Self {
        self.main(Variable::Factor(factor.into()))
    }

    /// A spline of a numeric column.
    #[must_use]
    pub fn spline(self, spline: Spline) -> Self {
        self.main(Variable::Spline(spline))
    }

    /// The interaction of two or more variables: the products of their
    /// columns. A variable is a column name, whose coding comes from the
    /// rest of the terms or its kind, or a typed [`Variable`], [`Factor`] or
    /// [`Spline`].
    #[must_use]
    pub fn interaction<V: Into<Variable>>(
        mut self,
        variables: impl IntoIterator<Item = V>,
    ) -> Self {
        self.terms.push(Entry::Interaction(
            variables.into_iter().map(Into::into).collect(),
        ));
        self
    }

    /// The terms that have a contrast on `table`: without those of a factor
    /// that has one level there, which [`Design::build`](super::Design::build)
    /// refuses. For terms declared once and fitted to several subsets of the
    /// rows, one of which may be a single level, such as the first births
    /// where parity is a covariate.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let first_births = Table::builder()
    ///     .col("parity", ["1", "1", "1"])
    ///     .col("sex", ["female", "male", "male"])
    ///     .build()?;
    /// let terms = Terms::from(["parity", "sex"]).with_contrasts(&first_births)?;
    /// assert_eq!(terms.columns(), ["sex"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As [`Design::build`](super::Design::build) for a column that is
    /// missing, null or of a kind that cannot be coded.
    pub fn with_contrasts(self, table: &Table<'_>) -> Result<Self, Error> {
        let mut constant: Vec<String> = Vec::new();
        for column in self.columns() {
            let mentions: Vec<&Variable> = (self.iter().flatten())
                .filter(|variable| variable.column() == column)
                .collect();
            if has_one_level(column, &mentions, table)? {
                constant.push(column.to_owned());
            }
        }
        let is_constant = |variable: &Variable| constant.iter().any(|c| c == variable.column());
        let mut terms = self.terms;
        terms.retain(|term| !term.variables().iter().any(is_constant));
        Ok(Self { terms })
    }

    fn main(mut self, variable: Variable) -> Self {
        self.terms.push(Entry::Main(variable));
        self
    }

    /// Whether term `index` was given as an interaction.
    pub(crate) fn is_interaction(&self, index: usize) -> bool {
        matches!(self.terms.get(index), Some(Entry::Interaction(_)))
    }

    /// The number of terms.
    #[must_use]
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Whether there are no terms.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// The terms in the order given, each the list of its variables: one for
    /// a main effect, two or more for an interaction.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[Variable]> + '_ {
        self.terms.iter().map(Entry::variables)
    }

    /// The distinct columns the terms read, in the order they first appear.
    /// A model that drops rows with a null finds them in these columns.
    #[must_use]
    pub fn columns(&self) -> Vec<&str> {
        let mut columns: Vec<&str> = Vec::new();
        for variable in self.terms.iter().flat_map(Entry::variables) {
            let column = variable.column();
            if !columns.contains(&column) {
                columns.push(column);
            }
        }
        columns
    }
}
