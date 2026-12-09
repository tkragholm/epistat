//! The two tables every measure of the crate starts from.
//!
//! [`Counts2x2`] holds the four counts of a 2 x 2 table, [`PersonTime`] the
//! events and person-time of one group and [`PersonTime2`] those of two
//! groups. The fields are named, so a table
//! means the same thing in every module: textbooks and R packages order the
//! cells differently (`episensr` puts the unexposed cases second, `epiR` the
//! exposed non-cases), and a table built for one order and read in the other
//! gives a silently wrong answer.
//!
//! # Formulas
//!
//! With $a$ exposed cases, $b$ exposed non-cases, $c$ unexposed cases and $d$
//! unexposed non-cases,
//!
//! $$
//! \begin{aligned}
//! \text{risk ratio} &= \frac{a / (a + b)}{c / (c + d)}, \cr
//! \text{odds ratio} &= \frac{a d}{c b}, \cr
//! \text{risk difference} &= \frac{a}{a + b} - \frac{c}{c + d},
//! \end{aligned}
//! $$
//!
//! and with $x_1$, $t_1$ the exposed events and person-time and $x_0$, $t_0$
//! the unexposed ones, the rate ratio is $(x_1 / t_1) / (x_0 / t_0)$ and the
//! rate difference $x_1 / t_1 - x_0 / t_0$. Each is `None` where it is not a
//! finite number.
//!
//! Each table is filled from one record per person, as slices or as the
//! columns of a [`Table`] chosen by name, with every sum exact:
//!
//! ```
//! use epistat_core::{InputError, Table};
//! use epistat_epi::{Counts2x2, PersonTime, PersonTime2};
//!
//! let data = Table::builder()
//!     .col("treated", &[true, true, false, false])
//!     .col("admitted", &[1, 0, 0, 1])
//!     .col("events", &[2.0, 1.0, 0.0, 3.0])
//!     .col("person_years", &[10.0, 5.0, 4.0, 8.0])
//!     .build()?;
//! let counts = Counts2x2::from_table(&data, "treated", "admitted")?;
//! assert_eq!((counts.exposed_cases, counts.unexposed_noncases), (1.0, 1.0));
//! let all = PersonTime::from_table(&data, "events", "person_years")?;
//! assert_eq!((all.events, all.time), (6.0, 27.0));
//! let arms = PersonTime2::from_table(&data, "treated", "events", "person_years")?;
//! assert_eq!((arms.exposed_events, arms.unexposed_time), (3.0, 12.0));
//! # Ok::<(), epistat_epi::Error>(())
//! ```

use epistat_core::role::Role;
use epistat_core::{InputError, Table};
use epistat_stats::sum;

use crate::Error;
use crate::error::{columns, counts};

/// The values of the `f64` column `name` of `table`, borrowed, with no null.
/// `role` names what the column is read as.
pub(crate) fn numbers<'t>(
    table: &'t Table<'_>,
    role: &'static str,
    name: &str,
) -> Result<&'t [f64], Error> {
    let column = table.f64(name)?;
    if let Some(row) = column.first_null() {
        return Err(InputError::Missing {
            role,
            name: name.to_owned(),
            row,
        }
        .into());
    }
    Ok(column.values())
}


/// A 2 x 2 table of counts by exposure and outcome. Cells may be fractional,
/// as in a table corrected for bias or a weighted one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Counts2x2 {
    /// Exposed cases.
    pub exposed_cases: f64,
    /// Exposed non-cases.
    pub exposed_noncases: f64,
    /// Unexposed cases.
    pub unexposed_cases: f64,
    /// Unexposed non-cases.
    pub unexposed_noncases: f64,
}

impl Counts2x2 {
    /// That every cell is a count, finite and not negative.
    pub(crate) fn check_cells(&self) -> Result<(), crate::Error> {
        for (what, value) in [
            ("exposed_cases", self.exposed_cases),
            ("exposed_noncases", self.exposed_noncases),
            ("unexposed_cases", self.unexposed_cases),
            ("unexposed_noncases", self.unexposed_noncases),
        ] {
            crate::error::count(what, value, None)?;
        }
        Ok(())
    }

    /// The risk ratio, or `None` when a risk is undefined or the unexposed
    /// risk is zero.
    #[must_use]
    pub fn risk_ratio(&self) -> Option<f64> {
        let (r1, r0) = (
            self.exposed_cases / (self.exposed_cases + self.exposed_noncases),
            self.unexposed_cases / (self.unexposed_cases + self.unexposed_noncases),
        );
        defined(r1 / r0)
    }

    /// The odds ratio, or `None` when it is undefined.
    #[must_use]
    pub fn odds_ratio(&self) -> Option<f64> {
        defined(
            (self.exposed_cases * self.unexposed_noncases)
                / (self.unexposed_cases * self.exposed_noncases),
        )
    }

    /// The risk difference, or `None` when a risk is undefined.
    #[must_use]
    pub fn risk_difference(&self) -> Option<f64> {
        defined(
            self.exposed_cases / (self.exposed_cases + self.exposed_noncases)
                - self.unexposed_cases / (self.unexposed_cases + self.unexposed_noncases),
        )
    }
}

/// The events and person-time of one group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonTime {
    /// The events.
    pub events: f64,
    /// The person-time.
    pub time: f64,
}

impl Counts2x2 {
    /// The table of one row per person of `table`: the binary column
    /// `exposure` and the binary column `case`, each a bool column or 0
    /// and 1.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a column that is missing, not binary or null,
    /// and for a table without rows.
    pub fn from_table(table: &Table<'_>, exposure: &str, case: &str) -> Result<Self, Error> {
        let exposed = Role::new("exposure", exposure).binary(table)?;
        let case = Role::new("case", case).binary(table)?;
        Self::from_records(exposed.values(), case.values())
    }
}

impl PersonTime {
    /// The events and person-time of one group: the exact sums of
    /// `events` and `time`, one value per person.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for slices of different length, no rows, or a value
    /// that is negative or not finite.
    pub fn from_records(events: &[f64], time: &[f64]) -> Result<Self, Error> {
        columns(&[("events", events.len()), ("time", time.len())])?;
        counts("events", events)?;
        counts("time", time)?;
        Ok(Self {
            events: sum::exact(events.iter().copied()),
            time: sum::exact(time.iter().copied()),
        })
    }

    /// [`from_records`](Self::from_records) of the numeric columns
    /// `events` and `time` of `table`.
    ///
    /// # Errors
    ///
    /// As [`from_records`](Self::from_records), and [`Error::Input`] for a
    /// column that is missing, not numeric or null.
    pub fn from_table(table: &Table<'_>, events: &str, time: &str) -> Result<Self, Error> {
        let events = Role::new("events", events).numeric(table)?;
        let time = Role::new("time", time).numeric(table)?;
        Self::from_records(events.values(), time.values())
    }
}

/// The events and person-time of an exposed and an unexposed group.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonTime2 {
    /// Events among the exposed.
    pub exposed_events: f64,
    /// Person-time of the exposed.
    pub exposed_time: f64,
    /// Events among the unexposed.
    pub unexposed_events: f64,
    /// Person-time of the unexposed.
    pub unexposed_time: f64,
}

impl PersonTime2 {
    /// The events and person-time of the exposed and the unexposed, one
    /// value per person: the exact sums of `events` and `time` within each
    /// value of `exposed`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for slices of different length, no rows, or a value
    /// that is negative or not finite.
    pub fn from_records(exposed: &[bool], events: &[f64], time: &[f64]) -> Result<Self, Error> {
        columns(&[
            ("exposed", exposed.len()),
            ("events", events.len()),
            ("time", time.len()),
        ])?;
        counts("events", events)?;
        counts("time", time)?;
        let arm = |values: &[f64], arm: bool| {
            sum::exact(
                exposed
                    .iter()
                    .zip(values)
                    .filter(|&(&e, _)| e == arm)
                    .map(|(_, &v)| v),
            )
        };
        Ok(Self {
            exposed_events: arm(events, true),
            exposed_time: arm(time, true),
            unexposed_events: arm(events, false),
            unexposed_time: arm(time, false),
        })
    }

    /// [`from_records`](Self::from_records) of `table`: the binary column
    /// `exposure`, a bool column or 0 and 1, and the numeric columns
    /// `events` and `time`.
    ///
    /// # Errors
    ///
    /// As [`from_records`](Self::from_records), and [`Error::Input`] for a
    /// column that is missing, of the wrong kind or null.
    pub fn from_table(
        table: &Table<'_>,
        exposure: &str,
        events: &str,
        time: &str,
    ) -> Result<Self, Error> {
        let exposed = Role::new("exposure", exposure).binary(table)?;
        let events = Role::new("events", events).numeric(table)?;
        let time = Role::new("time", time).numeric(table)?;
        Self::from_records(exposed.values(), events.values(), time.values())
    }

    /// The rate ratio, or `None` when it is undefined.
    #[must_use]
    pub fn rate_ratio(&self) -> Option<f64> {
        let ratio = (self.exposed_events / self.exposed_time)
            / (self.unexposed_events / self.unexposed_time);
        ratio.is_finite().then_some(ratio)
    }

    /// The rate difference, or `None` when it is undefined.
    #[must_use]
    pub fn rate_difference(&self) -> Option<f64> {
        let difference =
            self.exposed_events / self.exposed_time - self.unexposed_events / self.unexposed_time;
        difference.is_finite().then_some(difference)
    }
}

fn defined(x: f64) -> Option<f64> {
    x.is_finite().then_some(x)
}
