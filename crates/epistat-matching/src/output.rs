//! Engine results in the order of their ids: each map of codes to values
//! as parallel vectors sorted by code, for a binding that turns them into
//! columns without reading a hash map.

use crate::matching::{PropensityScoreEstimate, SubclassedUnits, UnitWeightSet};
use crate::types::Estimand;

/// Rows of a map sorted by key, as a pair of vectors.
fn sorted_by_key<'a, V: Copy + 'a>(
    entries: impl Iterator<Item = (&'a u32, &'a V)>,
) -> (Vec<u32>, Vec<V>) {
    let mut rows: Vec<(u32, V)> = entries.map(|(key, value)| (*key, *value)).collect();
    rows.sort_unstable_by_key(|row| row.0);
    rows.into_iter().unzip()
}

impl UnitWeightSet {
    /// The cases' weights sorted by id, as parallel vectors.
    #[must_use]
    pub fn case_sorted(&self) -> (Vec<u32>, Vec<f64>) {
        sorted_by_key(self.case.iter())
    }

    /// The controls' weights sorted by id, as parallel vectors.
    #[must_use]
    pub fn control_sorted(&self) -> (Vec<u32>, Vec<f64>) {
        sorted_by_key(self.control.iter())
    }
}

impl SubclassedUnits {
    /// The weights of the kept units for an estimand as per-group maps by id,
    /// the shape the balance functions take, or `None` for an estimand other
    /// than the ATT, the ATC and the ATE. A dropped unit is in neither map.
    #[must_use]
    pub fn unit_weights(&self, estimand: Estimand) -> Option<UnitWeightSet> {
        let weights = self.weights(estimand)?;
        let mut set = UnitWeightSet::default();
        for (position, id) in self.ids.iter().enumerate() {
            if self.subclass[position].is_some() {
                let group = if self.is_case(position) {
                    &mut set.case
                } else {
                    &mut set.control
                };
                group.insert(*id, weights[position]);
            }
        }
        Some(set)
    }
}

impl PropensityScoreEstimate {
    /// The scores matching used, sorted by id.
    #[must_use]
    pub fn distance_scores_sorted(&self) -> (Vec<u32>, Vec<f64>) {
        sorted_by_key(self.ids().iter().zip(self.distance_scores().iter()))
    }

    /// The fitted probabilities, sorted by id.
    #[must_use]
    pub fn probabilities_sorted(&self) -> (Vec<u32>, Vec<f64>) {
        sorted_by_key(self.ids().iter().zip(self.probabilities().iter()))
    }

    /// The fitted linear predictors, sorted by id.
    #[must_use]
    pub fn linear_predictor_sorted(&self) -> (Vec<u32>, Vec<f64>) {
        sorted_by_key(self.ids().iter().zip(self.linear_predictor().iter()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::code;

    #[test]
    fn sorted_views_follow_the_key_order_whatever_the_map_order() {
        let mut set = UnitWeightSet::default();
        for (id, weight) in [("b", 2.0), ("c", 3.0), ("a", 1.0), ("d", 4.0)] {
            set.case.insert(code(id), weight);
        }
        set.control.insert(code("z"), 9.0);
        let (ids, weights) = set.case_sorted();
        assert_eq!(ids, ["a", "b", "c", "d"].map(code));
        assert_eq!(weights, [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(set.control_sorted().0, [code("z")]);
    }
}
