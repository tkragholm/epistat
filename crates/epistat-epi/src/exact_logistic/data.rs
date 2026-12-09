//! The columns of an exact logistic regression, borrowed.

use epistat_core::{InputError, Table};

use crate::Error;

/// The data of an exact logistic regression: events, trials, the terms of
/// interest, nuisance covariates and strata, one row each.
///
/// ```
/// use epistat_epi::engine::ExactData;
///
/// let events = [0.0, 1.0, 1.0, 0.0, 1.0];
/// let dose = [0.0, 1.0, 2.0, 0.0, 2.0];
/// let sex = [0.0, 0.0, 1.0, 1.0, 0.0];
/// let data = ExactData::new(&events)
///     .term("dose", &dose)
///     .nuisance("sex", &sex);
/// assert_eq!(data.terms().count(), 1);
/// ```
#[derive(Clone, Debug)]
pub struct ExactData<'a> {
    pub(super) events: &'a [f64],
    pub(super) trials: Option<&'a [f64]>,
    pub(super) terms: Vec<(&'a str, &'a [f64])>,
    pub(super) nuisance: Vec<(&'a str, &'a [f64])>,
    pub(super) strata: Option<&'a [u32]>,
}

impl<'a> ExactData<'a> {
    /// The data of the columns of `table`, borrowed: the `f64` column
    /// `events`, the `f64` columns `terms` of interest and the `f64` columns
    /// `nuisance` covariates. Trials and strata are set with
    /// [`trials_from`](Self::trials_from) and
    /// [`strata_from`](Self::strata_from).
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not `f64` or null.
    pub fn from_table(
        table: &'a Table<'_>,
        events: &str,
        terms: &[&'a str],
        nuisance: &[&'a str],
    ) -> Result<Self, Error> {
        let mut data = Self::new(crate::tables::numbers(table, "events", events)?);
        for &name in terms {
            data = data.term(name, crate::tables::numbers(table, "term", name)?);
        }
        for &name in nuisance {
            data = data.nuisance(name, crate::tables::numbers(table, "nuisance", name)?);
        }
        Ok(data)
    }

    /// The trials of each row from the `f64` column `name` of `table`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not `f64` or null.
    pub fn trials_from(self, table: &'a Table<'_>, name: &str) -> Result<Self, Error> {
        Ok(self.trials(crate::tables::numbers(table, "trials", name)?))
    }

    /// The stratum of each row from the `u32` column `name` of `table`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not `u32` or null.
    pub fn strata_from(self, table: &'a Table<'_>, name: &str) -> Result<Self, Error> {
        let column = table.u32(name)?;
        if let Some(row) = column.first_null() {
            return Err(InputError::Missing {
                role: "strata",
                name: name.to_owned(),
                row,
            }
            .into());
        }
        Ok(self.strata(column.values()))
    }

    /// The events of each row: 0 or 1 for a binary outcome, or a count up
    /// to the row's [trials](Self::trials).
    #[must_use]
    pub const fn new(events: &'a [f64]) -> Self {
        Self {
            events,
            trials: None,
            terms: Vec::new(),
            nuisance: Vec::new(),
            strata: None,
        }
    }

    /// The trials of each row, 1 when not given, for rows that hold the
    /// events among several units with the same covariates.
    #[must_use]
    pub const fn trials(mut self, trials: &'a [f64]) -> Self {
        self.trials = Some(trials);
        self
    }

    /// A term of interest, whole numbers.
    #[must_use]
    pub fn term(mut self, name: &'a str, values: &'a [f64]) -> Self {
        self.terms.push((name, values));
        self
    }

    /// A nuisance covariate, whole numbers, conditioned on by its sufficient
    /// statistic.
    #[must_use]
    pub fn nuisance(mut self, name: &'a str, values: &'a [f64]) -> Self {
        self.nuisance.push((name, values));
        self
    }

    /// The stratum of each row, such as a matched set, each with its own
    /// intercept; one stratum for all rows when not given.
    #[must_use]
    pub const fn strata(mut self, strata: &'a [u32]) -> Self {
        self.strata = Some(strata);
        self
    }

    /// The names of the terms of interest, in order.
    pub fn terms(&self) -> impl ExactSizeIterator<Item = &'a str> + '_ {
        self.terms.iter().map(|(name, _)| *name)
    }
}
