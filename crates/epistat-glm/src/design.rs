//! A design matrix built from named columns, factors and their interactions,
//! with the column names and term labels of R's `model.matrix`, so that
//! [`GlmFit::drop1`](crate::GlmFit::drop1), [`GlmFit::add1`](crate::GlmFit::add1) and
//! [`stepwise`](crate::stepwise) treat a factor as one term.
//!
//! # Coding
//!
//! A factor, or a set or stratum id, with levels `l_1 < ... < l_K` in the
//! order of [`Ord`] is coded by indicator columns, as R's treatment
//! contrasts:
//!
//! ```text
//! column of level l_k = 1 where the value is l_k, else 0,
//! ```
//!
//! for every level but the reference level, which is the first level by
//! default ([`Baseline::First`]) or a level the caller names
//! ([`Baseline::Level`]). With [`Baseline::None`] every level has a column,
//! which is the coding of a factor in a model without an intercept. Each
//! column is named the label followed by its level, as `groupb`, and all are
//! labelled with the term `group`.
//!
//! An interaction of terms has the products of their columns, the columns of
//! the first term varying fastest, named and labelled by joining the names
//! and labels of its terms with `:`, as `x1:groupb` of the term `x1:group`.
//! The columns are those the terms have in the design, which is R's coding
//! when the design holds the main effects of the interaction.
//!
//! # Order of levels
//!
//! The levels sort by [`Ord`]: numbers in numeric order and strings in byte
//! order, which is R's order in the C locale. R in another locale can sort
//! strings of mixed case or with accents differently, and then picks
//! another first level; [`Baseline::Level`] names the reference level
//! either way.
//!
//! # Example
//!
//! ```
//! use epistat_glm::design::{Baseline, Design};
//! use epistat_glm::nested::NestedTest;
//! use epistat_glm::{Family, Glm, GlmData, Link};
//!
//! let age = [30.0, 41.0, 52.0, 38.0, 60.0, 45.0, 33.0, 58.0, 47.0, 36.0];
//! let group = ["a", "b", "c", "a", "b", "c", "a", "b", "c", "a"];
//! let y = [1.0, 3.0, 4.0, 1.0, 6.0, 2.0, 2.0, 5.0, 3.0, 2.0];
//! let design = Design::builder(10)
//!     .intercept()
//!     .numeric("age", &age)
//!     .factor("group", &group, Baseline::First)
//!     .build()?;
//! assert_eq!(design.names(), ["(Intercept)", "age", "groupb", "groupc"]);
//! let (names, terms) = (design.names(), design.terms());
//! let data = GlmData::builder(design.x(), &y).names(&names).terms(&terms).build()?;
//! let fit = Glm::new(Family::Poisson, Link::Log).fit(&data)?;
//! let table = fit.drop1(&data, NestedTest::ChiSquare)?;
//! assert_eq!(table.terms[1].term, "group");
//! # Ok::<(), epistat_glm::Error>(())
//! ```

use std::collections::BTreeSet;
use std::fmt::Display;

use epistat_core::{InputError, check};
use epistat_linalg::{Mat, MatRef};

use crate::Error;

/// The reference level of a factor, the level without a column.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Baseline<T> {
    /// The first level in sorted order, R's default.
    #[default]
    First,
    /// The level given, as R's `relevel(f, ref = level)`.
    Level(T),
    /// No reference level: every level has a column.
    None,
}

/// The indicator columns of a factor, from [`indicators`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Indicators<T> {
    /// Every level, in sorted order.
    pub levels: Vec<T>,
    /// The reference level, `None` under [`Baseline::None`].
    pub reference: Option<T>,
    /// The levels with a column, in the order of the columns.
    pub coded: Vec<T>,
    /// One column per level of `coded`, of one entry per value.
    pub columns: Vec<Vec<f64>>,
}

/// The indicator columns of the factor `values` with the reference level
/// `baseline`; see the [module](self).
///
/// ```
/// use epistat_glm::design::{Baseline, indicators};
///
/// let set = [3_u32, 1, 2, 3, 1];
/// let coded = indicators(&set, Baseline::Level(3))?;
/// assert_eq!(coded.levels, [1, 2, 3]);
/// assert_eq!(coded.coded, [1, 2]);
/// assert_eq!(coded.columns[0], [0.0, 1.0, 0.0, 0.0, 1.0]);
/// # Ok::<(), epistat_glm::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for no values; [`Error::Invalid`] for a reference level
/// that is not a level, and for a single level with a reference level,
/// which leaves no column.
pub fn indicators<T: Ord + Clone>(
    values: &[T],
    baseline: Baseline<T>,
) -> Result<Indicators<T>, Error> {
    check::non_empty("factor", values.len())?;
    let levels: Vec<T> = values
        .iter()
        .cloned()
        .collect::<BTreeSet<T>>()
        .into_iter()
        .collect();
    let reference = match baseline {
        Baseline::First => Some(levels[0].clone()),
        Baseline::Level(level) => {
            if !levels.contains(&level) {
                return Err(Error::Invalid(
                    "the reference level is not a level of the factor",
                ));
            }
            Some(level)
        }
        Baseline::None => None,
    };
    let coded: Vec<T> = levels
        .iter()
        .filter(|l| reference.as_ref() != Some(*l))
        .cloned()
        .collect();
    if coded.is_empty() {
        return Err(Error::Invalid(
            "a factor with a reference level needs two levels",
        ));
    }
    let columns = coded
        .iter()
        .map(|level| {
            values
                .iter()
                .map(|v| f64::from(u8::from(v == level)))
                .collect()
        })
        .collect();
    Ok(Indicators {
        levels,
        reference,
        coded,
        columns,
    })
}

/// A design matrix with its column names and term labels; see the
/// [module](self).
#[derive(Clone, Debug, PartialEq)]
pub struct Design {
    x: Mat<f64>,
    names: Vec<String>,
    terms: Vec<String>,
}

impl Design {
    /// A builder of a design of `rows` rows.
    #[must_use]
    pub const fn builder(rows: usize) -> DesignBuilder {
        DesignBuilder {
            rows,
            columns: Vec::new(),
            names: Vec::new(),
            terms: Vec::new(),
            error: None,
        }
    }

    /// The design matrix.
    #[must_use]
    pub fn x(&self) -> MatRef<'_, f64> {
        self.x.as_ref()
    }

    /// The name of each column, for
    /// [`GlmDataBuilder::names`](crate::GlmDataBuilder::names).
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.names.iter().map(String::as_str).collect()
    }

    /// The term label of each column, for
    /// [`GlmDataBuilder::terms`](crate::GlmDataBuilder::terms).
    #[must_use]
    pub fn terms(&self) -> Vec<&str> {
        self.terms.iter().map(String::as_str).collect()
    }

    /// The design matrix, the names and the term labels.
    #[must_use]
    pub fn into_parts(self) -> (Mat<f64>, Vec<String>, Vec<String>) {
        (self.x, self.names, self.terms)
    }
}

/// The builder of a [`Design`], from [`Design::builder`]. The columns are in
/// the order of the calls; the first error is kept and returned by
/// [`build`](Self::build).
#[derive(Clone, Debug)]
pub struct DesignBuilder {
    rows: usize,
    columns: Vec<Vec<f64>>,
    names: Vec<String>,
    terms: Vec<String>,
    error: Option<Error>,
}

impl DesignBuilder {
    /// A column of ones, named and labelled `(Intercept)`.
    #[must_use]
    pub fn intercept(self) -> Self {
        let rows = self.rows;
        self.push(
            "(Intercept)",
            vec![("(Intercept)".to_owned(), vec![1.0; rows])],
        )
    }

    /// The column `values`, named and labelled `label`.
    #[must_use]
    pub fn numeric(self, label: &str, values: &[f64]) -> Self {
        if let Err(e) = check::finite("numeric column", values) {
            return self.fail(e.into());
        }
        self.push(label, vec![(label.to_owned(), values.to_vec())])
    }

    /// The indicator columns of the factor `values` with the reference level
    /// `baseline`, named the label followed by the level and labelled
    /// `label`.
    #[must_use]
    pub fn factor<T: Ord + Clone + Display>(
        self,
        label: &str,
        values: &[T],
        baseline: Baseline<T>,
    ) -> Self {
        match indicators(values, baseline) {
            Ok(coded) => {
                let columns = coded
                    .coded
                    .iter()
                    .zip(coded.columns)
                    .map(|(level, column)| (format!("{label}{level}"), column))
                    .collect();
                self.push(label, columns)
            }
            Err(e) => self.fail(e),
        }
    }

    /// The interaction of the terms `labels` already in the design: the
    /// products of their columns, the first term's varying fastest.
    #[must_use]
    pub fn interaction(self, labels: &[&str]) -> Self {
        if labels.len() < 2 {
            return self.fail(Error::Invalid("an interaction needs two terms"));
        }
        let mut columns: Vec<(String, Vec<f64>)> = vec![(String::new(), vec![1.0; self.rows])];
        for (k, label) in labels.iter().enumerate() {
            let own: Vec<usize> = (0..self.terms.len())
                .filter(|&j| self.terms[j] == *label)
                .collect();
            if own.is_empty() {
                return self.fail(Error::Invalid(
                    "a term of an interaction is not in the design",
                ));
            }
            let mut next = Vec::with_capacity(columns.len() * own.len());
            for &j in &own {
                for (name, column) in &columns {
                    let product = column
                        .iter()
                        .zip(&self.columns[j])
                        .map(|(a, b)| a * b)
                        .collect();
                    let name = if k == 0 {
                        self.names[j].clone()
                    } else {
                        format!("{name}:{}", self.names[j])
                    };
                    next.push((name, product));
                }
            }
            columns = next;
        }
        let label = labels.join(":");
        self.push(&label, columns)
    }

    /// The design.
    ///
    /// # Errors
    ///
    /// The first error of a call: [`Error::Input`] for no rows or no column,
    /// a column whose length is not the number of rows or a numeric value
    /// that is not finite; [`Error::Invalid`] for a label used twice, an
    /// interaction of an absent term, and the factor errors of
    /// [`indicators`].
    pub fn build(self) -> Result<Design, Error> {
        if let Some(e) = self.error {
            return Err(e);
        }
        check::non_empty("design rows", self.rows)?;
        if self.columns.is_empty() {
            return Err(InputError::Empty { what: "columns" }.into());
        }
        let columns = &self.columns;
        Ok(Design {
            x: Mat::from_fn(self.rows, columns.len(), |i, j| columns[j][i]),
            names: self.names,
            terms: self.terms,
        })
    }

    fn push(mut self, label: &str, columns: Vec<(String, Vec<f64>)>) -> Self {
        if self.error.is_some() {
            return self;
        }
        if self.terms.iter().any(|t| t == label) {
            return self.fail(Error::Invalid("a term label is used twice"));
        }
        for (name, column) in columns {
            if let Err(e) = check::same_length("design rows", self.rows, column.len()) {
                return self.fail(e.into());
            }
            self.names.push(name);
            self.terms.push(label.to_owned());
            self.columns.push(column);
        }
        self
    }

    fn fail(mut self, error: Error) -> Self {
        self.error.get_or_insert(error);
        self
    }
}
