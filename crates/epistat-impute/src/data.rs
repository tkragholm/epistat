use std::sync::Arc;

use epistat_core::{InputError, check};

use crate::error::{Error, Result, length};

/// A set of flags, one bit per row, that marks the missing cells of a column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mask {
    bits: Vec<u64>,
    len: usize,
}

impl Mask {
    /// A mask of `len` rows with the rows where `flags` is true set.
    #[must_use]
    pub fn from_flags(flags: &[bool]) -> Self {
        let mut bits = vec![0_u64; flags.len().div_ceil(64)];
        for (row, _) in flags.iter().enumerate().filter(|&(_, &flag)| flag) {
            bits[row / 64] |= 1 << (row % 64);
        }
        Self {
            bits,
            len: flags.len(),
        }
    }

    /// The number of rows.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the mask has no rows.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether row `row` is set. Rows past the end are not.
    #[must_use]
    pub fn get(&self, row: usize) -> bool {
        row < self.len && (self.bits[row / 64] >> (row % 64)) & 1 == 1
    }

    /// The number of rows that are set.
    #[must_use]
    pub fn count(&self) -> usize {
        self.bits
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }

    /// The rows that are set, in increasing order.
    #[must_use]
    pub fn rows(&self) -> Vec<usize> {
        (0..self.len).filter(|&row| self.get(row)).collect()
    }
}

/// One variable of the data.
///
/// Values at missing cells are ignored and may be anything. A binary value is
/// 0 or 1, a categorical code lies in `0..levels`.
#[derive(Clone, Debug, PartialEq)]
pub enum Column {
    /// A numeric variable.
    Continuous(Vec<f64>),
    /// A variable with the values 0 and 1.
    Binary(Vec<u8>),
    /// An unordered categorical variable with `levels` levels, coded
    /// `0..levels`. As a predictor it enters as `levels - 1` indicators, the
    /// level 0 being the reference.
    Nominal {
        /// The level of each row.
        codes: Vec<u32>,
        /// The number of levels.
        levels: usize,
    },
    /// An ordered categorical variable. It can be a predictor, where its code
    /// enters as a score. It cannot be imputed, because ordered logistic
    /// imputation is not implemented.
    Ordered {
        /// The level of each row.
        codes: Vec<u32>,
        /// The number of levels.
        levels: usize,
    },
}

impl Column {
    /// The number of rows.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::Continuous(v) => v.len(),
            Self::Binary(v) => v.len(),
            Self::Nominal { codes, .. } | Self::Ordered { codes, .. } => codes.len(),
        }
    }

    /// Whether the column has no rows.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The value of row `row` as a number, a code for a categorical column.
    pub(crate) fn value(&self, row: usize) -> f64 {
        match self {
            Self::Continuous(v) => v[row],
            Self::Binary(v) => f64::from(v[row]),
            Self::Nominal { codes, .. } | Self::Ordered { codes, .. } => f64::from(codes[row]),
        }
    }

    /// The number of levels of a categorical column, 0 for the others.
    pub(crate) const fn levels(&self) -> usize {
        match self {
            Self::Nominal { levels, .. } | Self::Ordered { levels, .. } => *levels,
            _ => 0,
        }
    }
}

/// Columns of equal length and, for each, the cells that are missing.
///
/// The columns are shared, not copied, by a clone, so the [`Imputed`]
/// result of [`impute`] keeps the data it was made from at the cost of a
/// reference count.
///
/// [`Imputed`]: crate::Imputed
/// [`impute`]: crate::Impute::apply
#[derive(Clone, Debug, PartialEq)]
pub struct Incomplete {
    parts: Arc<Parts>,
    names: Option<Arc<[String]>>,
}

#[derive(Debug, PartialEq)]
struct Parts {
    columns: Vec<Column>,
    missing: Vec<Mask>,
    rows: usize,
}

impl Incomplete {
    /// Data from its columns and, for each column, a flag per row that is true
    /// where the cell is missing.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for no columns or no rows
    /// ([`InputError::Empty`]), columns or masks that differ in length
    /// ([`InputError::Length`]) and an observed continuous value that is not
    /// finite ([`InputError::NotFinite`], with its row and column);
    /// [`Error::Levels`] for a categorical column with fewer than two levels,
    /// and [`Error::Value`] for an observed binary value other than 0 and 1
    /// or a code outside the levels.
    pub fn new(columns: Vec<Column>, missing: &[Vec<bool>]) -> Result<Self> {
        check::non_empty("columns", columns.len())?;
        length("missing", columns.len(), missing.len())?;
        let rows = columns.first().map_or(0, Column::len);
        check::non_empty("columns", rows)?;
        for (j, (column, flags)) in columns.iter().zip(missing).enumerate() {
            length("columns", rows, column.len())?;
            length("missing", rows, flags.len())?;
            let levels = column.levels();
            if matches!(column, Column::Nominal { .. } | Column::Ordered { .. }) && levels < 2 {
                return Err(Error::Levels { column: j, levels });
            }
            for row in (0..rows).filter(|&r| !flags[r]) {
                let ok = match column {
                    Column::Continuous(v) => {
                        if !v[row].is_finite() {
                            return Err(InputError::NotFinite {
                                what: "columns",
                                row,
                                column: Some(j),
                            }
                            .into());
                        }
                        true
                    }
                    Column::Binary(v) => v[row] <= 1,
                    Column::Nominal { codes, levels } | Column::Ordered { codes, levels } => {
                        (codes[row] as usize) < *levels
                    }
                };
                if !ok {
                    return Err(Error::Value { column: j, row });
                }
            }
        }
        Ok(Self {
            parts: Arc::new(Parts {
                missing: missing
                    .iter()
                    .map(|flags| Mask::from_flags(flags))
                    .collect(),
                columns,
                rows,
            }),
            names: None,
        })
    }

    /// The same data with a name for each column, so that a spec can be set
    /// by name and a column an error names can be reported by its name.
    ///
    /// ```
    /// use epistat_impute::engine::{Column, Incomplete};
    ///
    /// let data = Incomplete::new(
    ///     vec![Column::Continuous(vec![1.0, 2.0]), Column::Binary(vec![0, 1])],
    ///     &[vec![true, false], vec![false, false]],
    /// )?
    /// .with_names(&["income", "smoker"])?;
    /// assert_eq!(data.column("smoker")?, 1);
    /// assert_eq!(data.name(0), Some("income"));
    /// # Ok::<(), epistat_impute::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] with [`InputError::Length`] for other than one name
    /// per column, and [`Error::DuplicateName`] for a name given twice.
    pub fn with_names(mut self, names: &[&str]) -> Result<Self> {
        length("names", self.n_columns(), names.len())?;
        for (j, name) in names.iter().enumerate() {
            if names[..j].contains(name) {
                return Err(Error::DuplicateName {
                    name: (*name).to_owned(),
                });
            }
        }
        self.names = Some(names.iter().map(|&n| n.to_owned()).collect());
        Ok(self)
    }

    /// The names of the columns, when they were given.
    #[must_use]
    pub fn names(&self) -> Option<&[String]> {
        self.names.as_deref()
    }

    /// The name of column `column`, `None` without names or for a column out
    /// of range.
    #[must_use]
    pub fn name(&self, column: usize) -> Option<&str> {
        self.names()?.get(column).map(String::as_str)
    }

    /// The position of the column called `name`.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownColumn`] when no column has that name, which includes
    /// data without names.
    pub fn column(&self, name: &str) -> Result<usize> {
        self.names()
            .and_then(|names| names.iter().position(|n| n == name))
            .ok_or_else(|| Error::UnknownColumn {
                name: name.to_owned(),
            })
    }

    /// The number of rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.parts.rows
    }

    /// The number of columns.
    #[must_use]
    pub fn n_columns(&self) -> usize {
        self.parts.columns.len()
    }

    /// The columns.
    #[must_use]
    pub fn columns(&self) -> &[Column] {
        &self.parts.columns
    }

    /// The mask of the missing cells of column `column`.
    ///
    /// # Panics
    ///
    /// If `column` is out of range.
    #[must_use]
    pub fn missing(&self, column: usize) -> &Mask {
        &self.parts.missing[column]
    }
}
