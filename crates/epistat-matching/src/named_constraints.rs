//! [`Constraint`]: a rule a matched pair must satisfy, named by the column it
//! reads, as the options of the front door hold them.

use serde::{Deserialize, Serialize};

use crate::Error;
use crate::constraints::CaliperMissing;
use crate::views::ExactMissing;

/// A rule a matched pair must satisfy, with what it does when a value is
/// missing.
///
/// A constraint is data, so options that hold it can be printed, compared and
/// read from a file. It names the column it reads; the column is looked up in
/// the data when the match runs, and a name the data do not have is refused
/// with [`Error::UnknownColumn`], listing the names they have.
///
/// The missing-value policy is kept apart from the rule, so that
/// [`on_missing`](Self::on_missing) on an exact key, or
/// [`missing_as_level`](Self::missing_as_level) on a caliper, is recorded and
/// then refused by [`check`](Self::check) instead of being dropped.
///
/// ```
/// use epistat_matching::{CaliperMissing, Constraint};
///
/// let parents = Constraint::within("mother_birth_year", 1.0).on_missing(CaliperMissing::MatchMissing);
/// assert!(parents.check().is_ok());
///
/// let misused = Constraint::exact("sex").on_missing(CaliperMissing::MatchMissing);
/// assert!(misused.check().is_err());
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    rule: Rule,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    missing: Option<OnMissing>,
}

/// What a [`Constraint`] asks of a pair.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Rule {
    /// The same value of a categorical column, `exact` in `matchit()`.
    Exact {
        /// The column.
        column: String,
    },
    /// The values of a numeric column at most `width` apart.
    Within {
        /// The column.
        column: String,
        /// The largest difference allowed, in the column's units.
        width: f64,
    },
    /// The dates of a date column at most `days` apart.
    WithinDays {
        /// The column.
        column: String,
        /// The largest difference allowed, in days.
        days: u32,
    },
    /// Birth dates at most `days` apart.
    BirthWindow {
        /// The largest difference allowed, in days.
        days: u32,
    },
}

/// The missing-value policy given to a [`Constraint`], by the method that
/// gave it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnMissing {
    /// From [`Constraint::on_missing`], for a caliper.
    Caliper(CaliperMissing),
    /// From [`Constraint::missing_as_level`], for an exact key.
    Exact(ExactMissing),
}

impl Constraint {
    const fn of(rule: Rule) -> Self {
        Self {
            rule,
            missing: None,
        }
    }

    /// The same value of the categorical column `column`. A null is refused
    /// unless [`missing_as_level`](Self::missing_as_level) makes it a level.
    #[must_use]
    pub fn exact(column: &str) -> Self {
        Self::of(Rule::Exact {
            column: column.to_string(),
        })
    }

    /// Values of the numeric column `column` at most `width` apart, both
    /// ends included. A pair with a missing value is refused unless
    /// [`on_missing`](Self::on_missing) says otherwise.
    #[must_use]
    pub fn within(column: &str, width: f64) -> Self {
        Self::of(Rule::Within {
            column: column.to_string(),
            width,
        })
    }

    /// Dates of the date column `column` at most `days` apart, both ends
    /// included. A pair with a missing date is refused unless
    /// [`on_missing`](Self::on_missing) says otherwise.
    #[must_use]
    pub fn within_days(column: &str, days: u32) -> Self {
        Self::of(Rule::WithinDays {
            column: column.to_string(),
            days,
        })
    }

    /// Birth dates at most `days` apart, both ends included: the birth window
    /// of a register study. The birth date is never missing.
    #[must_use]
    pub const fn birth_window(days: u32) -> Self {
        Self::of(Rule::BirthWindow { days })
    }

    /// What a caliper ([`within`](Self::within),
    /// [`within_days`](Self::within_days)) does with a missing value.
    /// [`check`](Self::check) refuses it on any other rule.
    #[must_use]
    pub const fn on_missing(mut self, missing: CaliperMissing) -> Self {
        self.missing = Some(OnMissing::Caliper(missing));
        self
    }

    /// A null of an exact key is a level of its own, so a null matches a
    /// null. [`check`](Self::check) refuses it on any rule but
    /// [`exact`](Self::exact).
    #[must_use]
    pub const fn missing_as_level(mut self) -> Self {
        self.missing = Some(OnMissing::Exact(ExactMissing::OwnLevel));
        self
    }

    /// The rule.
    #[must_use]
    pub const fn rule(&self) -> &Rule {
        &self.rule
    }

    /// The column the rule reads, `None` for the birth window.
    #[must_use]
    pub fn column(&self) -> Option<&str> {
        match &self.rule {
            Rule::Exact { column }
            | Rule::Within { column, .. }
            | Rule::WithinDays { column, .. } => Some(column),
            Rule::BirthWindow { .. } => None,
        }
    }

    /// The missing-value policy as given, `None` when none was.
    #[must_use]
    pub const fn missing(&self) -> Option<OnMissing> {
        self.missing
    }

    /// The policy of an exact key: [`ExactMissing::Refuse`] unless
    /// [`missing_as_level`](Self::missing_as_level) was given.
    pub(crate) const fn exact_missing(&self) -> ExactMissing {
        match self.missing {
            Some(OnMissing::Exact(missing)) => missing,
            _ => ExactMissing::Refuse,
        }
    }

    /// The policy of a caliper: [`CaliperMissing::Refuse`] unless
    /// [`on_missing`](Self::on_missing) gave another.
    pub(crate) const fn caliper_missing(&self) -> CaliperMissing {
        match self.missing {
            Some(OnMissing::Caliper(missing)) => missing,
            _ => CaliperMissing::Refuse,
        }
    }

    /// Checks the constraint without the data: a missing-value policy that
    /// fits the rule, a finite width that is not negative, and a column name
    /// that is not empty.
    ///
    /// # Errors
    ///
    /// [`Error::Option`] for the option `constraints`, saying what is wrong.
    pub fn check(&self) -> Result<(), Error> {
        let refuse = |message: String| Err(Error::option("constraints", message));
        if self.column().is_some_and(str::is_empty) {
            return refuse("a constraint names no column".to_string());
        }
        match (&self.rule, self.missing) {
            (Rule::Exact { column }, Some(OnMissing::Caliper(_))) => refuse(format!(
                "on_missing() is for a caliper; the exact key {column} takes missing_as_level()"
            )),
            (
                Rule::Within { column, .. } | Rule::WithinDays { column, .. },
                Some(OnMissing::Exact(_)),
            ) => refuse(format!(
                "missing_as_level() is for an exact key; the caliper on {column} takes on_missing()"
            )),
            (Rule::BirthWindow { .. }, Some(_)) => refuse(
                "the birth window takes no missing-value policy: a birth date is never missing"
                    .to_string(),
            ),
            (Rule::Within { column, width }, _) if !width.is_finite() || *width < 0.0 => refuse(
                format!("the width on {column} is {width}; give a finite width of 0 or more"),
            ),
            _ => Ok(()),
        }
    }
}

/// A caliper width with its unit. A caliper is never a bare number, so the
/// unit is written where the caliper is.
///
/// ```
/// use epistat_matching::Caliper;
///
/// // matchit(caliper = 0.2), whose std.caliper = TRUE reads it in SDs.
/// let sd = Caliper::Sd(0.2);
/// // matchit(caliper = 0.05, std.caliper = FALSE).
/// let units = Caliper::Units(0.05);
/// assert_eq!((sd.width(), units.width()), (0.2, 0.05));
/// assert!(Caliper::Sd(-1.0).check("caliper").is_err());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Caliper {
    /// In standard deviations of the distance, as `matchit()` reads a
    /// caliper by default (`std.caliper = TRUE`). The standard deviation is
    /// that of the scores of every unit, with divisor $n - 1$.
    Sd(f64),
    /// In the units of the distance (`std.caliper = FALSE`).
    Units(f64),
}

impl Caliper {
    /// The width as written, in its unit.
    #[must_use]
    pub const fn width(self) -> f64 {
        match self {
            Self::Sd(width) | Self::Units(width) => width,
        }
    }

    /// Refuses a width that is negative or not finite.
    ///
    /// # Errors
    ///
    /// [`Error::Option`] for `option`.
    pub fn check(self, option: &'static str) -> Result<(), Error> {
        let width = self.width();
        if width.is_finite() && width >= 0.0 {
            Ok(())
        } else {
            Err(Error::option(
                option,
                format!("the caliper is {width}; give a finite width of 0 or more"),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_policy_that_does_not_fit_the_rule_is_refused() {
        let refused = [
            Constraint::exact("sex").on_missing(CaliperMissing::Refuse),
            Constraint::within("x", 1.0).missing_as_level(),
            Constraint::within_days("d", 3).missing_as_level(),
            Constraint::birth_window(30).on_missing(CaliperMissing::MatchMissing),
            Constraint::birth_window(30).missing_as_level(),
            Constraint::within("x", -1.0),
            Constraint::within("x", f64::NAN),
            Constraint::exact(""),
        ];
        for constraint in refused {
            assert!(
                matches!(
                    constraint.check(),
                    Err(Error::Option {
                        option: "constraints",
                        ..
                    })
                ),
                "{constraint:?}"
            );
        }
        let accepted = [
            Constraint::exact("sex").missing_as_level(),
            Constraint::within("x", 0.0).on_missing(CaliperMissing::MatchMissing),
            Constraint::within_days("d", 3).on_missing(CaliperMissing::Refuse),
            Constraint::birth_window(30),
        ];
        for constraint in accepted {
            assert!(constraint.check().is_ok(), "{constraint:?}");
        }
    }

    #[test]
    fn a_constraint_reads_back_from_its_serde_form() {
        let constraint = Constraint::within("x", 1.5).on_missing(CaliperMissing::MatchMissing);
        let text = serde_json::to_string(&constraint).expect("serialises");
        assert_eq!(
            text,
            r#"{"rule":{"within":{"column":"x","width":1.5}},"missing":{"caliper":"match_missing"}}"#
        );
        let back: Constraint = serde_json::from_str(&text).expect("deserialises");
        assert_eq!(back, constraint);
        let misused: Constraint = serde_json::from_str(
            r#"{"rule":{"exact":{"column":"sex"}},"missing":{"caliper":"refuse"}}"#,
        )
        .expect("deserialises");
        assert!(misused.check().is_err());
    }
}
