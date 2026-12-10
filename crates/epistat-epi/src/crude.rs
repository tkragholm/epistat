//! The crude risks, risk difference and risk ratio of two groups, from one
//! record per person or from the outcomes of each group.
//!
//! # Method
//!
//! [`Counts2x2::from_records`] counts the persons by exposure and outcome,
//! and [`Counts2x2::from_groups`] counts the cases and non-cases of each
//! group. [`crude_risks`] then gives, with $a, b, c, d$ the exposed cases,
//! exposed non-cases, unexposed cases and unexposed non-cases, $n_1 = a + b$
//! and $n_0 = c + d$, the risks $p_1 = a / n_1$ and $p_0 = c / n_0$ and
//!
//! $$
//! \begin{aligned}
//! \mathrm{RD} &= p_1 - p_0, & \operatorname{Var}(\mathrm{RD}) &= \frac{p_1 (1 - p_1)}{n_1} + \frac{p_0 (1 - p_0)}{n_0}, \cr
//! \mathrm{RR} &= p_1 / p_0, & \operatorname{Var}(\log \mathrm{RR}) &= \frac{1}{a} - \frac{1}{n_1} + \frac{1}{c} - \frac{1}{n_0},
//! \end{aligned}
//! $$
//!
//! with Wald intervals, on the log scale for the ratio, and the two-sided
//! normal p-values of no effect. These are the one-table forms of the
//! Mantel-Haenszel estimators of [`mantel_haenszel`],
//! whose Greenland-Robins variances reduce to the two above for a single
//! stratum, and they are computed by those functions. The interval of the
//! difference is that of `prop.test(correct = FALSE)` in R, and both are
//! those of `epiR::epi.2by2(method = "cohort.count")`. The p-values are Wald
//! p-values, not the score test of `prop.test`.
//!
//! # Undefined values
//!
//! A risk is `None` in a group without persons, and the difference and the
//! ratio are `None` without persons in both groups. The ratio is also `None`
//! without cases in either group, where its logarithm is not finite.
//!
//! # References
//!
//! 1. Rothman KJ, Greenland S, Lash TL. Modern Epidemiology. 3rd ed.
//!    Philadelphia: Lippincott Williams & Wilkins; 2008. Chapter 14.
//! 2. Greenland S, Robins JM. Estimation of a common effect parameter from
//!    sparse follow-up data. Biometrics. 1985;41(1):55-68.

use epistat_core::{Estimate, InputError, Level};

use crate::error::{columns, defined};
use crate::mantel_haenszel;
use crate::{Counts2x2, Error};

impl Counts2x2 {
    /// The table of one record per person: whether the person is exposed
    /// and whether the person is a case.
    ///
    /// ```
    /// use epistat_epi::Counts2x2;
    ///
    /// let exposed = [true, true, true, false, false];
    /// let case = [true, false, false, true, false];
    /// let table = Counts2x2::from_records(&exposed, &case)?;
    /// assert_eq!((table.exposed_cases, table.unexposed_noncases), (1.0, 1.0));
    /// # Ok::<(), epistat_epi::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`InputError::Length`] for slices of different length and
    /// [`InputError::Empty`] for no records.
    pub fn from_records(exposed: &[bool], case: &[bool]) -> Result<Self, Error> {
        columns(&[("exposed", exposed.len()), ("case", case.len())])?;
        let mut table = Self::empty();
        for (&e, &c) in exposed.iter().zip(case) {
            table.add(e, c);
        }
        Ok(table)
    }

    /// The table of the outcomes of the exposed and of the unexposed, one
    /// value per person, `true` for a case. A group may be empty, but not
    /// both.
    ///
    /// # Errors
    ///
    /// [`InputError::Empty`] when both groups are empty.
    pub fn from_groups(exposed: &[bool], unexposed: &[bool]) -> Result<Self, Error> {
        if exposed.is_empty() && unexposed.is_empty() {
            return Err(InputError::Empty { what: "groups" }.into());
        }
        let mut table = Self::empty();
        for &c in exposed {
            table.add(true, c);
        }
        for &c in unexposed {
            table.add(false, c);
        }
        Ok(table)
    }

    /// The table of no one.
    pub(crate) const fn empty() -> Self {
        Self {
            exposed_cases: 0.0,
            exposed_noncases: 0.0,
            unexposed_cases: 0.0,
            unexposed_noncases: 0.0,
        }
    }

    /// One person more in the cell of `exposed` and `case`.
    pub(crate) fn add(&mut self, exposed: bool, case: bool) {
        match (exposed, case) {
            (true, true) => self.exposed_cases += 1.0,
            (true, false) => self.exposed_noncases += 1.0,
            (false, true) => self.unexposed_cases += 1.0,
            (false, false) => self.unexposed_noncases += 1.0,
        }
    }
}

/// The crude risks of two groups and their comparison; see the
/// [module](self).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrudeRisks {
    /// The table the risks are computed from.
    pub table: Counts2x2,
    /// The risk of the exposed, `None` without exposed persons.
    pub risk_exposed: Option<f64>,
    /// The risk of the unexposed, `None` without unexposed persons.
    pub risk_unexposed: Option<f64>,
    /// The risk difference, exposed minus unexposed, with its Wald interval.
    pub difference: Option<Estimate>,
    /// The risk ratio, exposed over unexposed, with its Wald interval on
    /// the log scale; its standard error is that of the log ratio.
    pub ratio: Option<Estimate>,
}

/// The crude risks, risk difference and risk ratio of `table` at the
/// coverage `level`; see the [module](self).
///
/// ```
/// use epistat_core::Level;
/// use epistat_epi::Counts2x2;
/// use epistat_epi::crude::crude_risks;
///
/// let treated = [true, true, false, false, false, true, false, false];
/// let untreated = [true, false, false, false, false, false, false, false];
/// let table = Counts2x2::from_groups(&treated, &untreated)?;
/// let risks = crude_risks(&table, Level::P95)?;
/// let difference = risks.difference.expect("both groups have persons");
/// assert!((difference.estimate - (3.0 / 8.0 - 1.0 / 8.0)).abs() < 1e-15);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error`] for a negative or non-finite cell, and for a table of no one.
pub fn crude_risks(table: &Counts2x2, level: Level) -> Result<CrudeRisks, Error> {
    let tables = std::slice::from_ref(table);
    let difference =
        defined(mantel_haenszel::risk_difference(tables, level))?.map(|p| *p.estimate());
    let ratio = defined(mantel_haenszel::risk_ratio(tables, level))?.map(|p| *p.estimate());
    let risk = |cases: f64, noncases: f64| {
        let n = cases + noncases;
        (n > 0.0).then(|| cases / n)
    };
    Ok(CrudeRisks {
        table: *table,
        risk_exposed: risk(table.exposed_cases, table.exposed_noncases),
        risk_unexposed: risk(table.unexposed_cases, table.unexposed_noncases),
        difference,
        ratio,
    })
}

/// [`crude_risks`] of the table of one record per person, as
/// [`Counts2x2::from_records`] counts it.
///
/// # Errors
///
/// As [`Counts2x2::from_records`].
pub fn crude_risks_from_records(
    exposed: &[bool],
    case: &[bool],
    level: Level,
) -> Result<CrudeRisks, Error> {
    crude_risks(&Counts2x2::from_records(exposed, case)?, level)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_and_groups_give_the_same_table() {
        let exposed = [true, false, true, true, false, false, true];
        let case = [true, true, false, false, false, true, true];
        let from_records = Counts2x2::from_records(&exposed, &case).unwrap();
        let treated: Vec<bool> = (0..7).filter(|&i| exposed[i]).map(|i| case[i]).collect();
        let untreated: Vec<bool> = (0..7).filter(|&i| !exposed[i]).map(|i| case[i]).collect();
        let from_groups = Counts2x2::from_groups(&treated, &untreated).unwrap();
        assert_eq!(from_records, from_groups);
        assert_eq!(
            from_records,
            crate::mantel_haenszel::tables_from_records(&[0; 7], &exposed, &case).unwrap()[0]
        );
    }

    #[test]
    fn an_empty_group_leaves_the_comparisons_undefined() {
        let table = Counts2x2::from_groups(&[true, false], &[]).unwrap();
        let risks = crude_risks(&table, Level::P95).unwrap();
        assert_eq!(risks.risk_exposed, Some(0.5));
        assert_eq!(risks.risk_unexposed, None);
        assert_eq!(risks.difference, None);
        assert_eq!(risks.ratio, None);
    }

    #[test]
    fn no_cases_leave_the_ratio_undefined() {
        let table = Counts2x2::from_groups(&[true, false], &[false, false]).unwrap();
        let risks = crude_risks(&table, Level::P95).unwrap();
        assert_eq!(risks.ratio, None);
        assert_eq!(risks.difference.map(|d| d.estimate), Some(0.5));
    }

    #[test]
    fn refuses_bad_input() {
        assert!(Counts2x2::from_records(&[true], &[true, false]).is_err());
        assert!(Counts2x2::from_records(&[], &[]).is_err());
        assert!(Counts2x2::from_groups(&[], &[]).is_err());
        let negative = Counts2x2 {
            exposed_cases: -1.0,
            ..Counts2x2::empty()
        };
        assert!(crude_risks(&negative, Level::P95).is_err());
        assert!(crude_risks(&Counts2x2::empty(), Level::P95).is_err());
    }
}
