//! The priority coalesce that prices register cost records.
//!
//! A cost component takes each record's cost from an ordered list of price
//! rules, and the first rule present on the record wins. A rule reads the
//! first of its columns ([`RuleMode::First`]), present where that value is not
//! missing, or adds its columns with a missing value counted as zero
//! ([`RuleMode::Sum`]), present where any of them is not missing. The winning
//! value is multiplied by a constant scale, which does not affect which rule
//! wins.
//!
//! The module knows nothing about registers: which columns a rule reads, the
//! order of the rules and the scale are inputs.
//! `denmark`, behind the cargo feature `denmark`, holds how the Danish
//! registers record costs.
//!
//! # Summation order
//!
//! A sum rule adds its $n$ columns by splitting them in halves at
//! $\lfloor n / 2 \rfloor$, summing each half the same way and adding the two
//! ([`sum_in_halves`]). That is the order in which polars' `sum_horizontal`
//! adds, so a pipeline that summed its price fields with polars gets the same
//! doubles; adding left to right can differ in the last bit for three or more
//! columns.

use epistat_core::Col;

use crate::error::{Error, length, row_count};

#[cfg(feature = "denmark")]
pub mod denmark;

/// How a price rule combines its columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RuleMode {
    /// Read the first column. Present where that value is not missing.
    First,
    /// Add the columns, a missing value counted as zero, in the order of
    /// [`sum_in_halves`]. Present where any of them is not missing.
    Sum,
}

impl RuleMode {
    /// Every mode.
    pub const ALL: &'static [Self] = &[Self::First, Self::Sum];

    /// The stable label, `first` or `sum`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Sum => "sum",
        }
    }

    /// The mode of a label, or `None` for another text.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|mode| mode.label() == label)
    }
}

/// A price rule with its columns resolved to one value per record.
///
/// `columns` is empty when none of the rule's candidate columns is in the
/// input. Such a rule is never present.
#[derive(Clone, Debug)]
pub struct PriceRule<'a> {
    /// How the columns combine.
    pub mode: RuleMode,
    /// The rule's columns, each with one value per record, null where the
    /// record has none.
    pub columns: Vec<Col<'a, f64>>,
}

/// The price of every record: the cost, and which rule gave it.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Priced {
    /// The winning rule's value times the scale, or `None` where no rule is
    /// present.
    pub cost: Vec<Option<f64>>,
    /// The position of the winning rule in the rule list, or `None`.
    pub rule: Vec<Option<u32>>,
}

/// Row `row` of `columns` summed with a null as zero, split in halves at
/// $\lfloor n / 2 \rfloor$ for $n$ columns. One column is returned as it is,
/// negative zero included, as polars does.
///
/// # Panics
///
/// When `row` is not below the length of a column.
#[must_use]
pub fn sum_in_halves(columns: &[Col<'_, f64>], row: usize) -> f64 {
    match columns {
        [] => 0.0,
        [only] => only.get(row).unwrap_or(0.0),
        _ => {
            let (left, right) = columns.split_at(columns.len() / 2);
            sum_in_halves(left, row) + sum_in_halves(right, row)
        }
    }
}

/// The value of `rule` on record `row`, or `None` where the rule is absent.
fn rule_value(rule: &PriceRule<'_>, row: usize) -> Option<f64> {
    let first = rule.columns.first()?;
    match rule.mode {
        RuleMode::First => first.get(row),
        RuleMode::Sum => rule
            .columns
            .iter()
            .any(|column| column.is_valid(row))
            .then(|| sum_in_halves(&rule.columns, row)),
    }
}

/// Price `n_rows` records: the first rule present on a record wins, and its
/// value is multiplied by `scale`.
///
/// # Errors
///
/// [`Error::Input`] when a column does not have `n_rows` values, or there are
/// more rules than a `u32` numbers.
pub fn priority_coalesce(
    rules: &[PriceRule<'_>],
    n_rows: usize,
    scale: f64,
) -> Result<Priced, Error> {
    row_count("price rules", rules.len())?;
    for rule in rules {
        for column in &rule.columns {
            length("price rule column", n_rows, column.len())?;
        }
    }
    let mut cost = Vec::with_capacity(n_rows);
    let mut winner = Vec::with_capacity(n_rows);
    for row in 0..n_rows {
        let found = rules
            .iter()
            .zip(0_u32..)
            .find_map(|(rule, position)| rule_value(rule, row).map(|value| (position, value)));
        cost.push(found.map(|(_, value)| value * scale));
        winner.push(found.map(|(position, _)| position));
    }
    Ok(Priced { cost, rule: winner })
}

#[cfg(test)]
// The tests assert exact values: the arithmetic is deterministic, and a
// tolerance would pass a change it should catch.
mod tests {
    use super::*;

    fn rule<'a>(mode: RuleMode, columns: &[&'a [Option<f64>]]) -> PriceRule<'a> {
        PriceRule {
            mode,
            columns: columns.iter().map(|&c| Col::from(c)).collect(),
        }
    }

    #[test]
    fn the_first_present_rule_wins() {
        let primary = [Some(10.0), None, None, None];
        let a = [None, Some(1.0), None, None];
        let b = [None, Some(2.0), None, None];
        let fallback = [None, None, Some(5.0), None];
        let rules = [
            rule(RuleMode::First, &[&primary]),
            rule(RuleMode::Sum, &[&a, &b]),
            rule(RuleMode::First, &[&fallback]),
        ];
        let priced = priority_coalesce(&rules, 4, 1.0).unwrap();
        assert_eq!(priced.cost, [Some(10.0), Some(3.0), Some(5.0), None]);
        assert_eq!(priced.rule, [Some(0), Some(1), Some(2), None]);
    }

    #[test]
    fn a_sum_rule_is_present_where_any_column_is() {
        let a = [None, Some(2.0), None];
        let b = [Some(4.0), None, None];
        let priced = priority_coalesce(&[rule(RuleMode::Sum, &[&a, &b])], 3, 1.0).unwrap();
        assert_eq!(priced.cost, [Some(4.0), Some(2.0), None]);
    }

    #[test]
    fn columns_are_summed_in_halves_not_left_to_right() {
        // 1e16 + 1 + 1 is 1e16 left to right, and 1e16 + 2 when the last two
        // are added first, which is what the split at len / 2 does with three.
        let big = [Some(1e16)];
        let one = [Some(1.0)];
        let priced =
            priority_coalesce(&[rule(RuleMode::Sum, &[&big, &one, &one])], 1, 1.0).unwrap();
        assert_eq!(priced.cost, [Some(1e16 + 2.0)]);
        let columns: [&[Option<f64>]; 5] = [&one, &one, &big, &one, &one];
        let columns = columns.map(Col::from);
        assert_eq!(sum_in_halves(&columns, 0), 2.0 + (1e16 + 2.0));
    }

    #[test]
    fn a_sum_of_one_negative_zero_stays_negative_zero() {
        let a = [Some(-0.0)];
        let priced = priority_coalesce(&[rule(RuleMode::Sum, &[&a])], 1, 1.0).unwrap();
        assert!(priced.cost[0].unwrap().is_sign_negative());
    }

    #[test]
    fn the_scale_multiplies_the_cost_only() {
        let total = [Some(1.5), None];
        let priced = priority_coalesce(&[rule(RuleMode::First, &[&total])], 2, 1000.0).unwrap();
        assert_eq!(priced.cost, [Some(1500.0), None]);
        assert_eq!(priced.rule, [Some(0), None]);
    }

    #[test]
    fn a_rule_without_columns_is_never_present() {
        let aup = [Some(7.0)];
        let rules = [rule(RuleMode::First, &[]), rule(RuleMode::First, &[&aup])];
        let priced = priority_coalesce(&rules, 1, 1.0).unwrap();
        assert_eq!(priced.cost, [Some(7.0)]);
        assert_eq!(priced.rule, [Some(1)]);
    }

    #[test]
    fn a_column_of_the_wrong_length_is_refused() {
        let short = [Some(1.0)];
        assert!(priority_coalesce(&[rule(RuleMode::First, &[&short])], 2, 1.0).is_err());
    }

    #[test]
    fn modes_have_labels() {
        assert_eq!(RuleMode::from_label("first"), Some(RuleMode::First));
        assert_eq!(RuleMode::from_label("sum"), Some(RuleMode::Sum));
        assert_eq!(RuleMode::from_label("max"), None);
    }
}
