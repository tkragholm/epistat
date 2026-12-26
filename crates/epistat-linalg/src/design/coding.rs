//! The design matrix of a list of terms, and the coding that rebuilds it on
//! new data.

use core::ops::Range;
use std::collections::{BTreeMap, BTreeSet};

use epistat_core::col::Col as Values;
use epistat_core::column::{BoolCol, FactorCol, TextCol};
use epistat_core::role::Role;
use epistat_core::{Column, ColumnKind, InputError, Table, TermGroup, check};
use faer::{Mat, MatRef};

use super::terms::{Factor, Knots, Spline, SplineKind, Terms, Variable};
use crate::Error;
use crate::basis::{
    NaturalSpline, RestrictedCubic, basis_matrix, harrell_knots, natural_spline_knots,
};

/// The role a design's columns are read for, as errors name it.
const ROLE: &str = "covariate";
/// The name and label of the intercept's column.
const INTERCEPT: &str = "(Intercept)";
/// The share of the sample at an end value above which Harrell's rule
/// moves the outer knot inward, the default of `rcspline.eval`.
const FRACTIED: f64 = 0.05;
/// The code of a null row of a factor read with its nulls.
const NULL: u32 = u32::MAX;

/// How a model holds its intercept. The model decides it, not the terms.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Intercept {
    /// A column of ones comes first, named `(Intercept)`, and each factor
    /// is coded against its reference level, as a GLM has it.
    Included,
    /// The model holds the intercept elsewhere, as a Cox model's baseline
    /// hazard or a fixed-effects model's unit effects: no column of ones,
    /// factors coded against their reference level as if there were one,
    /// and a constant column refused, since the model cannot estimate it.
    Absorbed,
    /// No intercept at all, R's `~ 0 + ...`: the first factor has a column
    /// for every level, as R codes it.
    Excluded,
}

/// The levels of a factor, in their natural order: numbers by value, text
/// by its bytes, a factor column's levels in their own order, `false` before
/// `true`.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Levels {
    /// Integers, from an integer column or whole `f64`s.
    Integers(Vec<i64>),
    /// Unsigned integers beyond the range of `i64`.
    Unsigned(Vec<u64>),
    /// Text, from a text column or a factor column's levels.
    Text(Vec<String>),
    /// `false`, `true` or both, from a bool column.
    Bool(Vec<bool>),
}

impl Levels {
    /// The number of levels.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Integers(levels) => levels.len(),
            Self::Unsigned(levels) => levels.len(),
            Self::Text(levels) => levels.len(),
            Self::Bool(levels) => levels.len(),
        }
    }

    /// Whether there are no levels.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Level `index` as it prints in a coefficient's name.
    ///
    /// # Panics
    ///
    /// When `index` is not below [`len`](Self::len).
    #[must_use]
    pub fn label(&self, index: usize) -> String {
        match self {
            Self::Integers(levels) => levels[index].to_string(),
            Self::Unsigned(levels) => levels[index].to_string(),
            Self::Text(levels) => levels[index].clone(),
            Self::Bool(levels) => levels[index].to_string(),
        }
    }

    fn labels(&self) -> Vec<String> {
        (0..self.len()).map(|index| self.label(index)).collect()
    }
}

/// How a design codes one numeric column, fixed when it was built.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum VariableCoding {
    /// The column's values.
    Numeric {
        /// The column.
        column: String,
    },
    /// Indicator columns of the levels.
    Factor(FactorCoding),
    /// A spline basis on fixed knots.
    Spline(SplineCoding),
}

impl VariableCoding {
    /// The column the variable reads.
    #[must_use]
    pub fn column(&self) -> &str {
        match self {
            Self::Numeric { column } => column,
            Self::Factor(factor) => &factor.column,
            Self::Spline(spline) => &spline.column,
        }
    }

    /// The variable's label in a term's label: the column, or `ns(bmi)` for
    /// a spline.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::Spline(spline) => spline.label(),
            other => other.column().to_owned(),
        }
    }

    const fn is_factor(&self) -> bool {
        matches!(self, Self::Factor(_))
    }
}

/// A factor's levels and reference level, from the data the design was
/// built on.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct FactorCoding {
    column: String,
    levels: Levels,
    reference: usize,
}

impl FactorCoding {
    /// The column.
    #[must_use]
    pub fn column(&self) -> &str {
        &self.column
    }

    /// The levels seen, in order.
    #[must_use]
    pub const fn levels(&self) -> &Levels {
        &self.levels
    }

    /// The position of the reference level among the levels.
    #[must_use]
    pub const fn reference(&self) -> usize {
        self.reference
    }

    /// The reference level as it prints.
    #[must_use]
    pub fn reference_label(&self) -> String {
        self.levels.label(self.reference)
    }
}

/// A spline's kind, knots and boundary, placed on the data the design was
/// built on.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct SplineCoding {
    column: String,
    kind: SplineKind,
    knots: Vec<f64>,
    boundary: Option<(f64, f64)>,
}

impl SplineCoding {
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

    /// The knots: the interior knots of a natural spline, every knot of a
    /// restricted cubic spline.
    #[must_use]
    pub fn knots(&self) -> &[f64] {
        &self.knots
    }

    /// The boundary knots of a natural spline, `None` for a restricted
    /// cubic spline.
    #[must_use]
    pub const fn boundary(&self) -> Option<(f64, f64)> {
        self.boundary
    }

    /// The number of columns of the basis.
    #[must_use]
    pub fn len(&self) -> usize {
        match self.kind {
            SplineKind::Natural => self.knots.len() + 1,
            SplineKind::RestrictedCubic => self.knots.len() - 1,
        }
    }

    /// Whether the basis has no columns, which a built coding never has.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The label, such as `ns(bmi)` or `rcs(age)`.
    #[must_use]
    pub fn label(&self) -> String {
        format!("{}({})", self.kind.prefix(), self.column)
    }

    /// The basis on `values`, one row per value.
    fn basis(&self, values: &[f64]) -> Result<Mat<f64>, Error> {
        match self.kind {
            SplineKind::Natural => {
                let boundary = self.boundary.ok_or(Error::Boundary)?;
                let basis = NaturalSpline::new(&self.knots, boundary, false)?;
                Ok(basis_matrix(&basis, values))
            }
            SplineKind::RestrictedCubic => {
                let basis = RestrictedCubic::new(&self.knots, true)?;
                Ok(basis_matrix(&basis, values))
            }
        }
    }
}

/// How one variable enters a term.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum PartCoding {
    /// A numeric column or a spline's basis, as it is.
    Value,
    /// A factor's indicators for every level but the reference.
    Contrasts,
    /// A factor's indicators for every level.
    Indicators,
}

/// One variable of a term and how it enters it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Part {
    variable: usize,
    coding: PartCoding,
}

impl Part {
    /// The variable's position in [`Coding::variables`].
    #[must_use]
    pub const fn variable(&self) -> usize {
        self.variable
    }

    /// How it enters the term.
    #[must_use]
    pub const fn coding(&self) -> PartCoding {
        self.coding
    }
}

/// One term of a design: its label, its variables and its columns.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct TermCoding {
    label: String,
    parts: Vec<Part>,
    columns: Range<usize>,
    reference: Option<String>,
}

impl TermCoding {
    /// The label, such as `age`, `sex`, `ns(bmi)` or `exposed:sex`.
    #[must_use]
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The variables, in the order given; the first varies fastest across
    /// the term's columns.
    #[must_use]
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// The term's columns in the design.
    #[must_use]
    pub fn columns(&self) -> Range<usize> {
        self.columns.clone()
    }

    /// The reference level of a factor's main effect coded against one.
    #[must_use]
    pub fn reference(&self) -> Option<&str> {
        self.reference.as_deref()
    }
}

/// Everything a design records about how it wrote its columns: the
/// intercept, each variable's levels or knots, each term's columns, and the
/// coefficient names. A fit keeps it to rebuild the columns on new data
/// with [`apply`](Self::apply).
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct Coding {
    intercept: Intercept,
    variables: Vec<VariableCoding>,
    terms: Vec<TermCoding>,
    names: Vec<String>,
}

/// A model matrix with its coding; see the [module](super).
#[derive(Clone, Debug, PartialEq)]
pub struct Design {
    x: Mat<f64>,
    coding: Coding,
}

/// One variable's values on the rows of a table.
enum Evaluated<'a> {
    Numeric(Values<'a, f64>),
    /// The code of each row's level, [`NULL`] for a null row.
    Factor(Vec<u32>),
    /// The basis, and the rows whose value is null when there are any.
    Spline(Mat<f64>, Option<Vec<bool>>),
}

/// One factor of a column's product: a numeric column, a spline's column
/// or a level's indicator.
#[derive(Clone, Copy)]
enum Selector {
    Numeric(usize),
    SplineColumn(usize, usize),
    Level(usize, u32),
}

impl Design {
    /// The design matrix of `terms` on `table`, with the intercept as the
    /// model holds it.
    ///
    /// Terms are ordered by the number of variables they have, main effects
    /// first, keeping the order given within each degree, as R orders a
    /// formula's terms. A factor in a term is coded against its reference
    /// level when the rest of the term is the intercept or appears in an
    /// earlier term, and by an indicator for every level otherwise, which is
    /// R's rule; with [`Intercept::Excluded`] the first factor has every
    /// level.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a table without rows, and for a column that is
    /// missing, of a kind its variable cannot read, null or not finite;
    /// [`Error::Ambiguous`] for an integer column the terms do not declare;
    /// [`Error::Conflicting`] for one column coded two ways;
    /// [`Error::Interaction`] for an interaction of fewer than two distinct
    /// variables; [`Error::Duplicate`] for a term given twice or two columns
    /// of one name; [`Error::NoSuchLevel`] and [`Error::OneLevel`] for a
    /// factor; the knot errors and [`Error::KnotRule`] for a spline; and
    /// [`Error::Constant`] for a constant column under
    /// [`Intercept::Absorbed`]. An error about one variable comes inside
    /// [`Error::InVariable`].
    pub fn build(terms: &Terms, table: &Table<'_>, intercept: Intercept) -> Result<Self, Error> {
        let rows = table.n_rows();
        check::non_empty("design rows", rows)?;

        // The variables in the order they first appear, and every mention.
        let mut columns: Vec<&str> = Vec::new();
        let mut mentions: Vec<Vec<&Variable>> = Vec::new();
        let mut given: Vec<Vec<usize>> = Vec::with_capacity(terms.len());
        for (index, term) in terms.iter().enumerate() {
            let mut ids: Vec<usize> = Vec::with_capacity(term.len());
            for variable in term {
                let column = variable.column();
                let id = columns
                    .iter()
                    .position(|&c| c == column)
                    .unwrap_or_else(|| {
                        columns.push(column);
                        mentions.push(Vec::new());
                        columns.len() - 1
                    });
                mentions[id].push(variable);
                ids.push(id);
            }
            let distinct: BTreeSet<usize> = ids.iter().copied().collect();
            if terms.is_interaction(index) && (distinct.len() < 2 || distinct.len() != ids.len()) {
                let label = term
                    .iter()
                    .map(Variable::column)
                    .collect::<Vec<_>>()
                    .join(":");
                return Err(Error::Interaction { label });
            }
            given.push(ids);
        }

        let mut variables = Vec::with_capacity(columns.len());
        for (column, mentions) in columns.iter().zip(&mentions) {
            let coding = resolve(column, mentions, table).map_err(|e| e.in_variable(column))?;
            variables.push(coding);
        }
        let terms = order_terms(&given, &variables, intercept)?;
        let coding = Coding::new(intercept, variables, terms)?;
        let values = coding.evaluate(table, false)?;
        let x = coding.fill(&values, rows);
        if intercept == Intercept::Absorbed {
            for (j, name) in coding.names.iter().enumerate() {
                let column = x.col_as_slice(j);
                #[expect(
                    clippy::float_cmp,
                    reason = "a constant column is one whose values are all equal"
                )]
                let constant = column.iter().all(|&value| value == column[0]);
                if constant {
                    return Err(Error::Constant { name: name.clone() });
                }
            }
        }
        Ok(Self { x, coding })
    }

    /// The design matrix, column-major, one row per row of the table.
    #[must_use]
    pub fn x(&self) -> MatRef<'_, f64> {
        self.x.as_ref()
    }

    /// How the columns were written.
    #[must_use]
    pub const fn coding(&self) -> &Coding {
        &self.coding
    }

    /// The name of each column, as [`Coding::names`].
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.coding.names
    }

    /// The number of rows.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.x.nrows()
    }

    /// The number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.x.ncols()
    }

    /// The matrix and the coding.
    #[must_use]
    pub fn into_parts(self) -> (Mat<f64>, Coding) {
        (self.x, self.coding)
    }
}

impl Coding {
    fn new(
        intercept: Intercept,
        variables: Vec<VariableCoding>,
        mut terms: Vec<TermCoding>,
    ) -> Result<Self, Error> {
        let mut names: Vec<String> = Vec::new();
        if intercept == Intercept::Included {
            names.push(INTERCEPT.to_owned());
        }
        for term in &mut terms {
            let start = names.len();
            let parts: Vec<Vec<String>> = term
                .parts
                .iter()
                .map(|part| part_names(&variables[part.variable], part.coding))
                .collect();
            let total: usize = parts.iter().map(Vec::len).product();
            for at in 0..total {
                let mut rest = at;
                let mut name = String::new();
                for (k, part) in parts.iter().enumerate() {
                    if k > 0 {
                        name.push(':');
                    }
                    name.push_str(&part[rest % part.len()]);
                    rest /= part.len();
                }
                names.push(name);
            }
            term.columns = start..names.len();
        }
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for name in &names {
            if !seen.insert(name) {
                return Err(Error::Duplicate { name: name.clone() });
            }
        }
        Ok(Self {
            intercept,
            variables,
            terms,
            names,
        })
    }

    /// How the model holds its intercept.
    #[must_use]
    pub const fn intercept(&self) -> Intercept {
        self.intercept
    }

    /// The variables, in the order they first appear in the terms.
    #[must_use]
    pub fn variables(&self) -> &[VariableCoding] {
        &self.variables
    }

    /// The variable that reads `column`.
    #[must_use]
    pub fn variable(&self, column: &str) -> Option<&VariableCoding> {
        self.variables.iter().find(|v| v.column() == column)
    }

    /// The terms, in the order of their columns.
    #[must_use]
    pub fn terms(&self) -> &[TermCoding] {
        &self.terms
    }

    /// The coefficient name of each column: `(Intercept)`, `age`, `sex[M]`,
    /// `ns(bmi)[2]`, `exposed:sex[M]`. A level is written in brackets, so a
    /// name cannot be read two ways.
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The number of columns.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.names.len()
    }

    /// The label of the term of each column, `(Intercept)` for the
    /// intercept's.
    #[must_use]
    pub fn column_terms(&self) -> Vec<&str> {
        let mut labels = Vec::with_capacity(self.names.len());
        if self.intercept == Intercept::Included {
            labels.push(INTERCEPT);
        }
        for term in &self.terms {
            labels.extend(term.columns.clone().map(|_| term.label.as_str()));
        }
        labels
    }

    /// The coefficients of each term, with a factor's reference level, for
    /// [`Coefficients::with_groups`](epistat_core::Coefficients::with_groups).
    #[must_use]
    pub fn groups(&self) -> Vec<TermGroup> {
        let mut groups = Vec::with_capacity(self.terms.len() + 1);
        if self.intercept == Intercept::Included {
            groups.push(TermGroup::new(INTERCEPT, vec![INTERCEPT.to_owned()], None));
        }
        for term in &self.terms {
            groups.push(TermGroup::new(
                term.label.clone(),
                self.names[term.columns.clone()].to_vec(),
                term.reference.clone(),
            ));
        }
        groups
    }

    /// The design's columns on `table`, coded as when the design was built:
    /// the same levels, reference levels and knots. Nothing is placed or
    /// coded again from `table`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, of another kind than
    /// when the design was built, null or not finite, and
    /// [`Error::UnseenLevel`] for a level the design did not see, each
    /// inside [`Error::InVariable`].
    pub fn apply(&self, table: &Table<'_>) -> Result<Mat<f64>, Error> {
        let values = self.evaluate(table, false)?;
        Ok(self.fill(&values, table.n_rows()))
    }

    /// As [`apply`](Self::apply), with rows that hold a null in a column the
    /// design reads kept: such a row is zero in every column and `false` in
    /// the flags, which are `true` for the rows that can be predicted.
    ///
    /// # Errors
    ///
    /// As [`apply`](Self::apply), but for nulls.
    pub fn apply_with_nulls(&self, table: &Table<'_>) -> Result<(Mat<f64>, Vec<bool>), Error> {
        let rows = table.n_rows();
        let values = self.evaluate(table, true)?;
        let mut complete = vec![true; rows];
        for value in &values {
            match value {
                Evaluated::Numeric(col) => {
                    if col.null_count() > 0 {
                        for (row, flag) in complete.iter_mut().enumerate() {
                            *flag &= col.is_valid(row);
                        }
                    }
                }
                Evaluated::Factor(codes) => {
                    for (flag, &code) in complete.iter_mut().zip(codes) {
                        *flag &= code != NULL;
                    }
                }
                Evaluated::Spline(_, valid) => {
                    if let Some(valid) = valid {
                        for (flag, &ok) in complete.iter_mut().zip(valid) {
                            *flag &= ok;
                        }
                    }
                }
            }
        }
        let mut x = self.fill(&values, rows);
        for j in 0..x.ncols() {
            for (value, &flag) in x.col_as_slice_mut(j).iter_mut().zip(&complete) {
                if !flag {
                    *value = 0.0;
                }
            }
        }
        Ok((x, complete))
    }

    /// Each variable's values on `table`. With `nulls` a null row is kept;
    /// a spline's basis is then evaluated at 0 there, a value the caller
    /// discards with the row.
    fn evaluate<'a>(&self, table: &Table<'a>, nulls: bool) -> Result<Vec<Evaluated<'a>>, Error> {
        self.variables
            .iter()
            .map(|variable| {
                evaluate(variable, table, nulls).map_err(|e| e.in_variable(variable.column()))
            })
            .collect()
    }

    /// The matrix of the terms' columns from the variables' values.
    fn fill(&self, values: &[Evaluated<'_>], rows: usize) -> Mat<f64> {
        let mut x = Mat::<f64>::zeros(rows, self.names.len());
        if self.intercept == Intercept::Included {
            x.col_as_slice_mut(0).fill(1.0);
        }
        for term in &self.terms {
            let parts: Vec<Vec<Selector>> = term
                .parts
                .iter()
                .map(|part| selectors(part, &self.variables[part.variable]))
                .collect();
            for (offset, j) in term.columns.clone().enumerate() {
                let out = x.col_as_slice_mut(j);
                let mut rest = offset;
                for (k, part) in parts.iter().enumerate() {
                    let selector = part[rest % part.len()];
                    rest /= part.len();
                    if k == 0 {
                        write(out, selector, values);
                    } else {
                        multiply(out, selector, values);
                    }
                }
            }
        }
        x
    }
}

/// The names of one variable's columns in a term.
fn part_names(variable: &VariableCoding, coding: PartCoding) -> Vec<String> {
    match variable {
        VariableCoding::Numeric { column } => vec![column.clone()],
        VariableCoding::Spline(spline) => {
            let label = spline.label();
            (1..=spline.len())
                .map(|k| format!("{label}[{k}]"))
                .collect()
        }
        VariableCoding::Factor(factor) => levels_in(factor, coding)
            .map(|level| format!("{}[{}]", factor.column, factor.levels.label(level)))
            .collect(),
    }
}

/// The levels with a column under `coding`.
fn levels_in(factor: &FactorCoding, coding: PartCoding) -> impl Iterator<Item = usize> + '_ {
    let skip = (coding == PartCoding::Contrasts).then_some(factor.reference);
    (0..factor.levels.len()).filter(move |&level| Some(level) != skip)
}

/// The selectors of one variable's columns in a term, in the order of
/// [`part_names`].
fn selectors(part: &Part, variable: &VariableCoding) -> Vec<Selector> {
    let id = part.variable;
    match variable {
        VariableCoding::Numeric { .. } => vec![Selector::Numeric(id)],
        VariableCoding::Spline(spline) => (0..spline.len())
            .map(|k| Selector::SplineColumn(id, k))
            .collect(),
        VariableCoding::Factor(factor) => levels_in(factor, part.coding)
            .map(|level| Selector::Level(id, u32::try_from(level).unwrap_or(NULL)))
            .collect(),
    }
}

fn write(out: &mut [f64], selector: Selector, values: &[Evaluated<'_>]) {
    match (selector, values) {
        (Selector::Numeric(id), values) => {
            if let Evaluated::Numeric(col) = &values[id] {
                out.copy_from_slice(col.values());
            }
        }
        (Selector::SplineColumn(id, k), values) => {
            if let Evaluated::Spline(basis, _) = &values[id] {
                out.copy_from_slice(basis.col_as_slice(k));
            }
        }
        (Selector::Level(id, level), values) => {
            if let Evaluated::Factor(codes) = &values[id] {
                for (slot, &code) in out.iter_mut().zip(codes) {
                    *slot = f64::from(u8::from(code == level));
                }
            }
        }
    }
}

fn multiply(out: &mut [f64], selector: Selector, values: &[Evaluated<'_>]) {
    match (selector, values) {
        (Selector::Numeric(id), values) => {
            if let Evaluated::Numeric(col) = &values[id] {
                for (slot, &value) in out.iter_mut().zip(col.values()) {
                    *slot *= value;
                }
            }
        }
        (Selector::SplineColumn(id, k), values) => {
            if let Evaluated::Spline(basis, _) = &values[id] {
                for (slot, &value) in out.iter_mut().zip(basis.col_as_slice(k)) {
                    *slot *= value;
                }
            }
        }
        (Selector::Level(id, level), values) => {
            if let Evaluated::Factor(codes) = &values[id] {
                for (slot, &code) in out.iter_mut().zip(codes) {
                    *slot *= f64::from(u8::from(code == level));
                }
            }
        }
    }
}

/// The terms in the order of their columns, with each variable's part
/// coding by R's rule.
fn order_terms(
    given: &[Vec<usize>],
    variables: &[VariableCoding],
    intercept: Intercept,
) -> Result<Vec<TermCoding>, Error> {
    let mut order: Vec<usize> = (0..given.len()).collect();
    order.sort_by_key(|&t| given[t].len());
    let sets: Vec<BTreeSet<usize>> = order
        .iter()
        .map(|&t| given[t].iter().copied().collect())
        .collect();
    let label = |ids: &[usize]| {
        ids.iter()
            .map(|&id| variables[id].label())
            .collect::<Vec<_>>()
            .join(":")
    };
    for (at, set) in sets.iter().enumerate() {
        if sets[..at].contains(set) {
            return Err(Error::Duplicate {
                name: label(&given[order[at]]),
            });
        }
    }
    // Without an intercept, R gives the first factor of the first term that
    // has one an indicator for every level.
    let full = if intercept == Intercept::Excluded {
        sets.iter().enumerate().find_map(|(at, set)| {
            set.iter()
                .find(|&&id| variables[id].is_factor())
                .map(|&id| (at, id))
        })
    } else {
        None
    };
    let mut terms = Vec::with_capacity(order.len());
    for (at, &t) in order.iter().enumerate() {
        let ids = &given[t];
        let parts: Vec<Part> = ids
            .iter()
            .map(|&id| {
                let coding = if !variables[id].is_factor() {
                    PartCoding::Value
                } else if full == Some((at, id)) {
                    PartCoding::Indicators
                } else {
                    let mut margin = sets[at].clone();
                    margin.remove(&id);
                    if margin.is_empty() || sets[..at].iter().any(|s| margin.is_subset(s)) {
                        PartCoding::Contrasts
                    } else {
                        PartCoding::Indicators
                    }
                };
                Part {
                    variable: id,
                    coding,
                }
            })
            .collect();
        let reference = match (parts.as_slice(), &variables[ids[0]]) {
            (
                [
                    Part {
                        coding: PartCoding::Contrasts,
                        ..
                    },
                ],
                VariableCoding::Factor(factor),
            ) => Some(factor.reference_label()),
            _ => None,
        };
        terms.push(TermCoding {
            label: label(ids),
            parts,
            columns: 0..0,
            reference,
        });
    }
    Ok(terms)
}

/// Whether the column of `mentions` is a factor of one level on `table`.
pub(super) fn has_one_level(
    column: &str,
    mentions: &[&Variable],
    table: &Table<'_>,
) -> Result<bool, Error> {
    match resolve(column, mentions, table) {
        Ok(_) => Ok(false),
        Err(Error::OneLevel { .. }) => Ok(true),
        Err(error) => Err(error.in_variable(column)),
    }
}

/// The coding of one variable from its mentions in the terms and its
/// column: levels and reference for a factor, knots for a spline.
fn resolve(
    column: &str,
    mentions: &[&Variable],
    table: &Table<'_>,
) -> Result<VariableCoding, Error> {
    let mut declared: Option<&Variable> = None;
    for &mention in mentions {
        if matches!(mention, Variable::Column(_)) {
            continue;
        }
        match declared {
            Some(earlier) if earlier != mention => {
                return Err(Error::Conflicting {
                    variable: column.to_owned(),
                });
            }
            _ => declared = Some(mention),
        }
    }
    let inferred;
    let declared = if let Some(declared) = declared {
        declared
    } else {
        let found = table.column(ROLE, column)?;
        inferred = match found.kind() {
            ColumnKind::F64 => Variable::Numeric(column.to_owned()),
            ColumnKind::Text | ColumnKind::Factor | ColumnKind::Bool => {
                Variable::Factor(Factor::new(column))
            }
            ColumnKind::I32 | ColumnKind::I64 | ColumnKind::U32 | ColumnKind::U64 => {
                return Err(Error::Ambiguous {
                    variable: column.to_owned(),
                });
            }
            other => {
                return Err(InputError::ColumnKind {
                    role: ROLE,
                    name: column.to_owned(),
                    found: other,
                    expected: "numbers, text, a factor or bool",
                }
                .into());
            }
        };
        &inferred
    };
    match declared {
        Variable::Column(_) | Variable::Numeric(_) => Ok(VariableCoding::Numeric {
            column: column.to_owned(),
        }),
        Variable::Factor(factor) => {
            let found = Role::new(ROLE, column).column(table)?;
            let levels = find_levels(found, column)?;
            let labels = levels.labels();
            let reference =
                match factor.get_reference() {
                    None => 0,
                    Some(level) => labels.iter().position(|l| l == level).ok_or_else(|| {
                        Error::NoSuchLevel {
                            level: level.to_owned(),
                            levels: labels.join(", "),
                        }
                    })?,
                };
            if levels.len() < 2 {
                return Err(Error::OneLevel {
                    level: labels.into_iter().next().unwrap_or_default(),
                });
            }
            Ok(VariableCoding::Factor(FactorCoding {
                column: column.to_owned(),
                levels,
                reference,
            }))
        }
        Variable::Spline(spline) => place_knots(spline, table).map(VariableCoding::Spline),
    }
}

/// A spline's knots and boundary, placed on its column.
fn place_knots(spline: &Spline, table: &Table<'_>) -> Result<SplineCoding, Error> {
    let column = spline.column();
    let values = Role::new(ROLE, column).numeric(table)?;
    let x = values.values();
    let coding = |knots: Vec<f64>, boundary| SplineCoding {
        column: column.to_owned(),
        kind: spline.kind(),
        knots,
        boundary,
    };
    let coded = match spline.kind() {
        SplineKind::Natural => {
            let boundary = spline.get_boundary().unwrap_or_else(|| {
                (
                    x.iter().copied().fold(f64::INFINITY, f64::min),
                    x.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                )
            });
            let interior = match spline.knots() {
                Knots::Df(df) => {
                    if *df == 0 {
                        return Err(InputError::Domain {
                            what: "df",
                            value: 0.0,
                            domain: "1 or more",
                            row: None,
                        }
                        .into());
                    }
                    natural_spline_knots(x, *df, false, Some(boundary))?
                }
                Knots::At(knots) => knots.clone(),
                Knots::Harrell(_) => {
                    return Err(Error::KnotRule {
                        spline: "a natural spline",
                        rule: "Harrell's rule; use Knots::df or Knots::at",
                    });
                }
            };
            coding(interior, Some(boundary))
        }
        SplineKind::RestrictedCubic => {
            if spline.get_boundary().is_some() {
                return Err(Error::KnotRule {
                    spline: "a restricted cubic spline",
                    rule: "boundary knots; its outer knots are its boundary",
                });
            }
            let knots = match spline.knots() {
                Knots::Harrell(k) => harrell_knots(x, *k, FRACTIED)?,
                Knots::At(knots) => knots.clone(),
                Knots::Df(_) => {
                    return Err(Error::KnotRule {
                        spline: "a restricted cubic spline",
                        rule: "degrees of freedom; use Knots::harrell or Knots::at",
                    });
                }
            };
            coding(knots, None)
        }
    };
    // Checks the knots once, so that a coding always has a basis.
    match coded.kind {
        SplineKind::Natural => {
            NaturalSpline::new(&coded.knots, coded.boundary.ok_or(Error::Boundary)?, false)?;
        }
        SplineKind::RestrictedCubic => {
            RestrictedCubic::new(&coded.knots, true)?;
        }
    }
    Ok(coded)
}

/// One variable's values on `table`, by its fixed coding.
fn evaluate<'a>(
    variable: &VariableCoding,
    table: &Table<'a>,
    nulls: bool,
) -> Result<Evaluated<'a>, Error> {
    let column = variable.column();
    let role = if nulls {
        Role::new(ROLE, column).keep_nulls()
    } else {
        Role::new(ROLE, column)
    };
    match variable {
        VariableCoding::Numeric { .. } => Ok(Evaluated::Numeric(numeric(&role, table)?)),
        VariableCoding::Spline(spline) => {
            let values = numeric(&role, table)?;
            if values.null_count() == 0 {
                return Ok(Evaluated::Spline(spline.basis(values.values())?, None));
            }
            let zeroed: Vec<f64> = values.iter().map(|v| v.unwrap_or(0.0)).collect();
            let valid = values.iter().map(|v| v.is_some()).collect();
            Ok(Evaluated::Spline(spline.basis(&zeroed)?, Some(valid)))
        }
        VariableCoding::Factor(factor) => {
            let found = role.column(table)?;
            Ok(Evaluated::Factor(code_rows(found, column, &factor.levels)?))
        }
    }
}

/// A numeric column: numbers as they are, integers converted exactly, a
/// bool column as 0 and 1.
fn numeric<'a>(role: &Role<'_>, table: &Table<'a>) -> Result<Values<'a, f64>, Error> {
    if let Column::Bool(_) = role.column(table)? {
        return Ok(role.binary_f64(table)?);
    }
    Ok(role.numeric(table)?)
}

/// Row `row` of an integer column, or of an `f64` column of whole numbers:
/// `None` for a null row, the value of a fractional `f64` as the error.
fn integer_at(column: &Column<'_>, row: usize) -> Option<Result<i128, f64>> {
    match column {
        Column::I32(col) => col.get(row).map(|v| Ok(i128::from(v))),
        Column::I64(col) => col.get(row).map(|v| Ok(i128::from(v))),
        Column::U32(col) => col.get(row).map(|v| Ok(i128::from(v))),
        Column::U64(col) => col.get(row).map(|v| Ok(i128::from(v))),
        Column::F64(col) => col.get(row).map(|v| whole(v).ok_or(v)),
        _ => None,
    }
}

/// A whole `f64` of at most $2^{53}$ in size.
fn whole(value: f64) -> Option<i128> {
    const LIMIT: f64 = 9_007_199_254_740_992.0;
    if value.fract() == 0.0 && (-LIMIT..=LIMIT).contains(&value) {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "a whole number checked to lie within 2^53 in size"
        )]
        let whole = value as i64;
        Some(i128::from(whole))
    } else {
        None
    }
}

fn fractional(column: &str, value: f64, row: usize) -> Error {
    InputError::InColumn {
        name: column.to_owned(),
        error: Box::new(InputError::Domain {
            what: ROLE,
            value,
            domain: "whole numbers, for a factor",
            row: Some(row),
        }),
    }
    .into()
}

/// The distinct levels of a factor's column, in their natural order.
fn find_levels(column: &Column<'_>, name: &str) -> Result<Levels, Error> {
    match column {
        Column::I32(_) | Column::I64(_) | Column::U32(_) | Column::U64(_) | Column::F64(_) => {
            let mut seen: BTreeSet<i128> = BTreeSet::new();
            for row in 0..column.len() {
                match integer_at(column, row) {
                    Some(Ok(value)) => {
                        seen.insert(value);
                    }
                    Some(Err(value)) => return Err(fractional(name, value, row)),
                    None => {}
                }
            }
            let integers: Result<Vec<i64>, _> = seen.iter().map(|&v| i64::try_from(v)).collect();
            if let Ok(levels) = integers {
                Ok(Levels::Integers(levels))
            } else {
                Ok(Levels::Unsigned(
                    seen.iter()
                        .map(|&v| u64::try_from(v).unwrap_or(u64::MAX))
                        .collect(),
                ))
            }
        }
        Column::Text(col) => {
            let seen: BTreeSet<&str> = col.iter().flatten().collect();
            Ok(Levels::Text(seen.into_iter().map(str::to_owned).collect()))
        }
        Column::Factor(col) => {
            let mut used = vec![false; col.n_levels()];
            for row in 0..col.len() {
                if let Some(code) = col.code(row) {
                    used[code as usize] = true;
                }
            }
            Ok(Levels::Text(
                (0..col.n_levels())
                    .filter(|&level| used[level])
                    .map(|level| level_label(col, level))
                    .collect(),
            ))
        }
        Column::Bool(col) => {
            let mut used = [false; 2];
            for value in col.iter().flatten() {
                used[usize::from(value)] = true;
            }
            Ok(Levels::Bool(
                [false, true]
                    .into_iter()
                    .filter(|&v| used[usize::from(v)])
                    .collect(),
            ))
        }
        other => Err(InputError::ColumnKind {
            role: ROLE,
            name: name.to_owned(),
            found: other.kind(),
            expected: "integers, whole f64, text, a factor or bool",
        }
        .into()),
    }
}

fn level_label(col: &FactorCol<'_>, level: usize) -> String {
    col.levels().get(level).unwrap_or_default().to_owned()
}

/// The code of each row's level among `levels`, [`NULL`] for a null row.
fn code_rows(column: &Column<'_>, name: &str, levels: &Levels) -> Result<Vec<u32>, Error> {
    let rows = column.len();
    let wrong = |expected: &'static str| -> Error {
        InputError::ColumnKind {
            role: ROLE,
            name: name.to_owned(),
            found: column.kind(),
            expected,
        }
        .into()
    };
    let code = |at: usize| u32::try_from(at).unwrap_or(NULL);
    let unseen = |level: String| Error::UnseenLevel { level };
    match (column, levels) {
        (
            Column::I32(_) | Column::I64(_) | Column::U32(_) | Column::U64(_) | Column::F64(_),
            Levels::Integers(_) | Levels::Unsigned(_),
        ) => {
            let lookup: BTreeMap<i128, u32> = match levels {
                Levels::Integers(levels) => levels
                    .iter()
                    .enumerate()
                    .map(|(at, &v)| (i128::from(v), code(at)))
                    .collect(),
                Levels::Unsigned(levels) => levels
                    .iter()
                    .enumerate()
                    .map(|(at, &v)| (i128::from(v), code(at)))
                    .collect(),
                _ => BTreeMap::new(),
            };
            (0..rows)
                .map(|row| match integer_at(column, row) {
                    None => Ok(NULL),
                    Some(Err(value)) => Err(fractional(name, value, row)),
                    Some(Ok(value)) => lookup
                        .get(&value)
                        .copied()
                        .ok_or_else(|| unseen(value.to_string())),
                })
                .collect()
        }
        (Column::Text(col), Levels::Text(levels)) => text_codes(col, levels, code),
        (Column::Factor(col), Levels::Text(levels)) => {
            let lookup: BTreeMap<&str, u32> = levels
                .iter()
                .enumerate()
                .map(|(at, level)| (level.as_str(), code(at)))
                .collect();
            let map: Vec<Option<u32>> = (0..col.n_levels())
                .map(|level| lookup.get(level_label(col, level).as_str()).copied())
                .collect();
            (0..rows)
                .map(|row| match col.code(row) {
                    None => Ok(NULL),
                    Some(level) => {
                        map[level as usize].ok_or_else(|| unseen(level_label(col, level as usize)))
                    }
                })
                .collect()
        }
        (Column::Bool(col), Levels::Bool(levels)) => bool_codes(col, levels, code),
        (_, Levels::Integers(_) | Levels::Unsigned(_)) => {
            Err(wrong("integers, as when the design was built"))
        }
        (_, Levels::Text(_)) => Err(wrong("text or a factor, as when the design was built")),
        (_, Levels::Bool(_)) => Err(wrong("bool, as when the design was built")),
    }
}

fn text_codes(
    col: &TextCol<'_>,
    levels: &[String],
    code: impl Fn(usize) -> u32,
) -> Result<Vec<u32>, Error> {
    let lookup: BTreeMap<&str, u32> = levels
        .iter()
        .enumerate()
        .map(|(at, level)| (level.as_str(), code(at)))
        .collect();
    col.iter()
        .map(|value| match value {
            None => Ok(NULL),
            Some(value) => lookup
                .get(value)
                .copied()
                .ok_or_else(|| Error::UnseenLevel {
                    level: value.to_owned(),
                }),
        })
        .collect()
}

fn bool_codes(
    col: &BoolCol<'_>,
    levels: &[bool],
    code: impl Fn(usize) -> u32,
) -> Result<Vec<u32>, Error> {
    let mut map = [None; 2];
    for (at, &level) in levels.iter().enumerate() {
        map[usize::from(level)] = Some(code(at));
    }
    col.iter()
        .map(|value| match value {
            None => Ok(NULL),
            Some(value) => map[usize::from(value)].ok_or_else(|| Error::UnseenLevel {
                level: value.to_string(),
            }),
        })
        .collect()
}
