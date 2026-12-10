//! Values grouped by cut points, as R's `cut(x, breaks, include.lowest =
//! TRUE)`, with the cut points given or at the sample quantiles of the
//! values.
//!
//! # Groups
//!
//! [`Cut::at_quantiles`] with $q$ groups takes the type 7 quantiles
//! ([`crate::quantile::type7_ratio`]) of the values at $0, 1/q, \dots, 1$, as
//! `quantile(x, seq(0, 1, 1/q))`; [`Cut::at_points`] takes the cut points
//! from the caller. Repeated cut points are dropped, as `unique()` drops
//! them before `cut`. With cut points $b_0 < b_1 < \dots < b_m$ a value $v$
//! is in the group $(b_{k-1}, b_k]$, the first group also holding $b_0$.
//! Counting the groups from 0, for $b_0 \le v \le b_m$,
//!
//! $$
//! \operatorname{group}(v) = \max\bigl(0, \thinspace \lvert \lbrace k : b_k \lt v \rbrace \rvert - 1\bigr).
//! $$
//!
//! When the values take no more distinct values than there are cut points,
//! each distinct value is a group of its own instead: the quantiles of so
//! few values would put several of them on one cut point, and the groups
//! of `cut` would then depend on the rounding of the interpolation.
//!
//! A value below $b_0$ or above $b_m$, and NaN, is in no group, as `cut`
//! gives `NA` for it; [`Cut::covers`] tells whether every value lies within
//! the cut points.
//!
//! # References
//!
//! 1. Hyndman RJ, Fan Y. Sample quantiles in statistical packages. Am Stat.
//!    1996;50(4):361-5.
//! 2. R Core Team. Convert numeric to factor: `cut`. Help page of the base
//!    package of R.

use crate::quantile::type7_ratio;

/// Values grouped by cut points; see the [module](self).
///
/// ```
/// use epistat_stats::cut::Cut;
///
/// let risk = [0.125, 0.5, 0.25, 0.875, 0.375, 0.75];
/// let cut = Cut::at_quantiles(&risk, 2).expect("values to cut");
/// assert_eq!(cut.len(), 2);
/// assert_eq!(cut.group(0.125), Some(0));
/// assert_eq!(cut.group(0.75), Some(1));
/// assert_eq!(cut.group(0.9), None);
/// assert_eq!(cut.bounds(1), (0.4375, 0.875));
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    points: Vec<f64>,
    distinct: Vec<f64>,
    by_value: bool,
}

impl Cut {
    /// `groups` groups of about equal size, cut at the type 7 quantiles of
    /// `values`. `None` when `groups` is 0 or there are no values.
    #[must_use]
    pub fn at_quantiles(values: &[f64], groups: usize) -> Option<Self> {
        if groups == 0 {
            return None;
        }
        let sorted = sorted(values);
        let points = (0..=groups)
            .map(|k| type7_ratio(&sorted, k, groups))
            .collect::<Option<Vec<f64>>>()?;
        Some(Self::from_sorted(sorted, points))
    }

    /// The groups between the cut points `points`, in any order.
    #[must_use]
    pub fn at_points(values: &[f64], points: &[f64]) -> Self {
        Self::from_sorted(sorted(values), points.to_vec())
    }

    fn from_sorted(mut distinct: Vec<f64>, mut points: Vec<f64>) -> Self {
        distinct.dedup();
        points.sort_by(f64::total_cmp);
        points.dedup();
        let by_value = distinct.len() <= points.len();
        Self {
            points,
            distinct,
            by_value,
        }
    }

    /// The number of groups.
    #[must_use]
    pub fn len(&self) -> usize {
        if self.by_value {
            self.distinct.len()
        } else {
            self.points.len().saturating_sub(1)
        }
    }

    /// Whether there is no group.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether each distinct value is a group of its own.
    #[must_use]
    pub const fn by_value(&self) -> bool {
        self.by_value
    }

    /// The cut points, ascending and without repeats.
    #[must_use]
    pub fn points(&self) -> &[f64] {
        &self.points
    }

    /// The distinct values, ascending.
    #[must_use]
    pub fn distinct(&self) -> &[f64] {
        &self.distinct
    }

    /// Whether the cut points reach from the smallest value to the largest.
    #[must_use]
    pub fn covers(&self) -> bool {
        match (self.distinct.first(), self.distinct.last()) {
            (Some(&low), Some(&high)) => {
                self.points.first().is_some_and(|&b| b <= low)
                    && self.points.last().is_some_and(|&b| b >= high)
            }
            _ => true,
        }
    }

    /// The group of `value`, from 0, or `None` when it is in no group, where
    /// `cut` gives `NA`: a value below the first cut point or above the last,
    /// NaN, or, when each distinct value is a group, a value that is not one
    /// of them.
    #[must_use]
    pub fn group(&self, value: f64) -> Option<usize> {
        if self.by_value {
            let g = self.distinct.partition_point(|&d| d < value);
            (self.distinct.get(g) == Some(&value)).then_some(g)
        } else {
            let (&low, &high) = (self.points.first()?, self.points.last()?);
            if !(low <= value && value <= high) || self.points.len() < 2 {
                return None;
            }
            // The first group holds its lower cut point; the others are open
            // below and closed above.
            Some(
                self.points
                    .partition_point(|&b| b < value)
                    .saturating_sub(1),
            )
        }
    }

    /// The lower and upper cut points of group `g`, or its value twice when
    /// each distinct value is a group.
    ///
    /// # Panics
    ///
    /// When `g` is not below [`len`](Self::len).
    #[must_use]
    pub fn bounds(&self, g: usize) -> (f64, f64) {
        if self.by_value {
            (self.distinct[g], self.distinct[g])
        } else {
            (self.points[g], self.points[g + 1])
        }
    }
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_are_those_of_cut_with_the_lowest_point_included() {
        // quantile(1:9, seq(0, 1, 1/3)) is 1, 3.667, 6.333, 9, and
        // cut(1:9, that, include.lowest = TRUE) gives 1 1 1 2 2 2 3 3 3.
        let values: Vec<f64> = (1..=9).map(f64::from).collect();
        let cut = Cut::at_quantiles(&values, 3).unwrap();
        let groups: Vec<Option<usize>> = values.iter().map(|&v| cut.group(v)).collect();
        assert_eq!(groups, [0, 0, 0, 1, 1, 1, 2, 2, 2].map(Some));
        assert!(cut.covers());
    }

    #[test]
    fn few_distinct_values_are_groups_of_their_own() {
        let values = [0.2, 0.2, 0.5, 0.5, 0.5];
        let cut = Cut::at_quantiles(&values, 4).unwrap();
        assert!(cut.by_value());
        assert_eq!(cut.len(), 2);
        assert_eq!((cut.group(0.2), cut.group(0.5)), (Some(0), Some(1)));
        assert_eq!(cut.group(0.3), None);
        assert_eq!(cut.bounds(1), (0.5, 0.5));
    }

    #[test]
    fn a_value_outside_the_cut_points_is_in_no_group() {
        // cut(c(1, 2, 3, 8, 9, NaN), c(2, 5, 8), include.lowest = TRUE)
        // gives NA 1 1 2 NA NA.
        let values: Vec<f64> = (1..=9).map(f64::from).collect();
        let cut = Cut::at_points(&values, &[2.0, 5.0, 8.0]);
        let groups: Vec<Option<usize>> = [1.0, 2.0, 3.0, 8.0, 9.0, f64::NAN]
            .iter()
            .map(|&v| cut.group(v))
            .collect();
        assert_eq!(groups, [None, Some(0), Some(0), Some(1), None, None]);
        assert!(!cut.covers());
    }

    #[test]
    fn nothing_to_cut_has_no_groups() {
        assert_eq!(Cut::at_quantiles(&[], 3), None);
        assert_eq!(Cut::at_quantiles(&[1.0], 0), None);
        let cut = Cut::at_points(&[0.5, 0.7], &[0.6, 1.0]);
        assert!(!cut.covers());
    }
}
