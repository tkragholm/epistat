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
    use crate::test_utils::test_outcome;
    use crate::types::MatchedPair;

    fn units() -> Units {
        // Rows in data order: c1, a1, c2, a2, c3, a3.
        Units::new(
            ["c1", "a1", "c2", "a2", "c3", "a3"].map(code).to_vec(),
            vec![false, true, false, true, false, true],
        )
        .expect("valid units")
    }

    fn outcome() -> PassOutcome {
        // a1 got c3 then c1, a2 got c2, a3 got nobody.
        test_outcome(
            vec![
                MatchedPair::new(code("a1"), code("c3")),
                MatchedPair::new(code("a2"), code("c2")),
                MatchedPair::new(code("a1"), code("c1")),
            ],
            2,
            1,
        )
    }

    #[test]
    fn matrix_has_a_row_per_anchor_in_input_order_with_controls_in_assignment_order() {
        let matrix = match_matrix(&outcome(), &units(), 3).expect("matrix");
        assert_eq!(matrix.case_id, ["a1", "a2", "a3"].map(code));
        assert_eq!(matrix.ncol(), 3);
        assert_eq!(matrix.controls_of_row(0), ["c3", "c1"].map(code));
        assert_eq!(matrix.controls_of_row(1), ["c2"].map(code));
        assert_eq!(matrix.controls_of_row(2).len(), 0);
        assert_eq!(matrix.columns[2], [None, None, None]);
        // More controls than the ratio widens the matrix.
        assert_eq!(
            match_matrix(&outcome(), &units(), 1)
                .expect("matrix")
                .ncol(),
            2
        );
    }

    #[test]
    fn long_form_orders_pairs_by_anchor_and_controls_by_assignment() {
        let long = get_matches(&outcome(), &units(), false).expect("long");
        assert_eq!(long.id, ["a1", "c3", "c1", "a2", "c2"].map(code));
        assert_eq!(long.pair_id, [Some(1), Some(1), Some(1), Some(2), Some(2)]);
        assert_eq!(long.weight, [1.0, 0.5, 0.5, 1.0, 1.0]);
        assert_eq!(long.role[0], UnitRole::Case);
        assert_eq!(long.role[1], UnitRole::Control);

        let with_unmatched = get_matches(&outcome(), &units(), true).expect("long");
        assert_eq!(with_unmatched.len(), 6);
        assert_eq!(with_unmatched.id[5], code("a3"));
        assert_eq!(with_unmatched.pair_id[5], None);
        assert!((with_unmatched.weight[5]).abs() < f64::EPSILON);
    }

    #[test]
    fn a_reused_control_is_listed_where_it_first_occurs() {
        // a1 took c1 then c3, a2 took c3 then c1. In a2's pair c3 comes first
        // although it was assigned second to a1, since MatchIt lists a control
        // by its first occurrence over all pairs. Here that is c1 before c3.
        let reused = test_outcome(
            vec![
                MatchedPair::new(code("a1"), code("c1")),
                MatchedPair::new(code("a1"), code("c3")),
                MatchedPair::new(code("a2"), code("c3")),
                MatchedPair::new(code("a2"), code("c2")),
                MatchedPair::new(code("a2"), code("c1")),
            ],
            2,
            0,
        );
        let long = get_matches(&reused, &units(), false).expect("long");
        assert_eq!(
            long.id,
            ["a1", "c1", "c3", "a2", "c1", "c3", "c2"].map(code)
        );
        // a2's controls by first occurrence: c1, c3, c2.
        assert_eq!(long.pair_id[3..], [Some(2); 4]);
    }

    #[test]
    fn risk_set_units_have_a_role_in_each_pair() {
        // p1 is a case with p2 and p3 as controls, p2 is a case with p3 and p1
        // as controls. p1 and p2 are controls in the other's pair.
        let ids = ["p3", "p1", "p2", "p4"].map(code).to_vec();
        let units = Units::without_fixed_roles(ids).expect("units");
        assert!(!units.has_fixed_roles());
        let outcome = test_outcome(
            vec![
                MatchedPair::new(code("p2"), code("p3")),
                MatchedPair::new(code("p1"), code("p2")),
                MatchedPair::new(code("p2"), code("p1")),
                MatchedPair::new(code("p1"), code("p3")),
            ],
            2,
            0,
        );
        let long = get_matches(&outcome, &units, false).expect("long");
        // Pairs follow the order of the units: p1 before p2.
        assert_eq!(long.id, ["p1", "p2", "p3", "p2", "p3", "p1"].map(code));
        assert_eq!(
            long.pair_id,
            [Some(1), Some(1), Some(1), Some(2), Some(2), Some(2)]
        );
        assert_eq!(
            long.role,
            [
                UnitRole::Case,
                UnitRole::Control,
                UnitRole::Control,
                UnitRole::Case,
                UnitRole::Control,
                UnitRole::Control
            ]
        );
        assert_eq!(long.weight, [1.0, 0.5, 0.5, 1.0, 0.5, 0.5]);
        assert!(matches!(
            get_matches(&outcome, &units, true),
            Err(Error::NoFixedRoles { .. })
        ));
        assert!(matches!(
            match_matrix(&outcome, &units, 2),
            Err(Error::NoFixedRoles { .. })
        ));
        assert!(
            match_data(&outcome, &units, MatchDataOptions::default())
                .expect_err("roles")
                .to_string()
                .contains("a role in each pair")
        );
        let stray = test_outcome(vec![MatchedPair::new(code("zz"), code("p1"))], 1, 0);
        assert_eq!(
            get_matches(&stray, &units, false),
            Err(Error::UnknownCase { id: code("zz") })
        );
    }

    #[test]
    fn match_data_keeps_the_data_order_and_drops_unmatched_units() {
        let data = match_data(
            &outcome(),
            &units(),
            MatchDataOptions {
                normalize: false,
                ..MatchDataOptions::default()
            },
        )
        .expect("data");
        assert_eq!(data.id, ["c1", "a1", "c2", "a2", "c3"].map(code));
        assert_eq!(data.weight, [0.5, 1.0, 1.0, 1.0, 0.5]);
        assert_eq!(data.subclass, [Some(1), Some(1), Some(2), Some(2), Some(1)]);

        let kept = match_data(
            &outcome(),
            &units(),
            MatchDataOptions {
                drop_unmatched: false,
                replacement: true,
                ..MatchDataOptions::default()
            },
        )
        .expect("data");
        assert_eq!(kept.len(), 6);
        assert!(kept.subclass.iter().all(Option::is_none));
        assert!(kept.weight[5].abs() < f64::EPSILON);
        // Normalized: the anchors' weights have mean 1 over the matched ones.
        assert!((kept.weight[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn a_pair_outside_the_units_is_an_error() {
        let stray = test_outcome(vec![MatchedPair::new(code("zz"), code("c1"))], 1, 0);
        assert_eq!(
            match_matrix(&stray, &units(), 1),
            Err(Error::UnknownCase { id: code("zz") })
        );
        let stray = test_outcome(vec![MatchedPair::new(code("a1"), code("a2"))], 1, 0);
        assert_eq!(
            get_matches(&stray, &units(), false),
            Err(Error::UnknownControl { id: code("a2") })
        );
        assert!(
            Units::new(vec![code("x"), code("x")], vec![true, false])
                .expect_err("duplicate")
                .to_string()
                .contains("more than once")
        );
        assert!(Units::new(vec![code("x")], vec![]).is_err());
    }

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

    #[test]
    fn match_data_from_weights_numbers_labels_from_one_with_gaps_closed() {
        let units = Units::new(
            vec![code("a"), code("b"), code("c"), code("d")],
            vec![true, false, true, false],
        )
        .unwrap();
        let pair = [Some(3), Some(3), Some(7), Some(7)];
        let weights = [1.0; 4];
        let data =
            match_data_from_weights(&weights, &pair, &units, MatchDataOptions::default()).unwrap();
        assert_eq!(data.subclass, [Some(1), Some(1), Some(2), Some(2)]);
        let long = get_matches_from_pairs(&pair, &weights, &units, false).unwrap();
        assert_eq!(long.pair_id, [Some(1), Some(1), Some(2), Some(2)]);
        let from_zero = [Some(0), Some(0), Some(1), Some(1)];
        let data =
            match_data_from_weights(&weights, &from_zero, &units, MatchDataOptions::default())
                .unwrap();
        assert_eq!(data.subclass, [Some(1), Some(1), Some(2), Some(2)]);
    }

    #[test]
    fn invalid_weights_are_errors() {
        let units = Units::new(vec![code("a"), code("b")], vec![true, false]).unwrap();
        let pair = [Some(0), Some(0)];
        for bad in [f64::NAN, -1.0, f64::INFINITY] {
            let weights = [1.0, bad];
            assert!(matches!(
                match_data_from_weights(&weights, &pair, &units, MatchDataOptions::default()),
                Err(Error::InvalidWeight { .. })
            ));
            assert!(matches!(
                get_matches_from_pairs(&pair, &weights, &units, false),
                Err(Error::InvalidWeight { .. })
            ));
        }
        // The weight of a unit that is not selected is not read.
        assert!(get_matches_from_pairs(&[None, None], &[f64::NAN, 1.0], &units, false).is_ok());
    }

    #[test]
    fn subclassed_units_give_match_data_and_weight_maps() {
        let units = SubclassedUnits {
            ids: ["a1", "a2", "a3", "c1", "c2", "c3", "c4"]
                .map(code)
                .to_vec(),
            case_count: 3,
            // a3 and c4 are dropped.
            subclass: vec![Some(0), Some(0), None, Some(0), Some(0), Some(1), None],
            subclasses: vec![
                crate::matching::SubclassSummary {
                    subclass: 0,
                    case_count: 2,
                    control_count: 2,
                    subclass_propensity: Some(0.5),
                },
                crate::matching::SubclassSummary {
                    subclass: 1,
                    case_count: 1,
                    control_count: 1,
                    subclass_propensity: Some(0.5),
                },
            ],
            trimmed: crate::TrimmedUnits::default(),
        };
        let weights = units.unit_weights(Estimand::Att).unwrap();
        assert_eq!(weights.case.len(), 2);
        assert_eq!(weights.control.len(), 3);
        assert!(units.unit_weights(Estimand::Atm).is_none());
        let options = MatchDataOptions {
            normalize: false,
            ..MatchDataOptions::default()
        };
        let data = units.match_data(Estimand::Att, options).unwrap().unwrap();
        assert_eq!(data.id, ["a1", "a2", "c1", "c2", "c3"].map(code));
        assert_eq!(data.subclass, [Some(1), Some(1), Some(1), Some(1), Some(2)]);
        assert_eq!(data.weight, [1.0, 1.0, 1.0, 1.0, 1.0]);
        assert!(units.match_data(Estimand::Atm, options).unwrap().is_none());
    }

    /// The long form and the matched data as they were built with maps keyed by
    /// id, kept to check the columns against.
    mod reference {
        use super::*;

        pub fn get_matches_by_maps(
            outcome: &PassOutcome,
            units: &Units,
            include_unmatched: bool,
        ) -> Result<LongMatches, Error> {
            if include_unmatched {
                units.require_fixed_roles("get_matches with include_unmatched")?;
            }
            let position = units.positions();
            let pair_weights = outcome.pair_weights(MatchWeightMethod::CaseUnitControlFractional);
            let mut by_anchor: HashMap<u32, Vec<(u32, f64)>> = HashMap::new();
            for entry in &pair_weights.pairs {
                let anchor = entry.pair.case_id;
                let control = entry.pair.control_id;
                let anchor_known = position
                    .get(&anchor)
                    .is_some_and(|at| !units.fixed_roles || units.anchor[*at]);
                if !anchor_known {
                    return Err(Error::UnknownCase { id: anchor });
                }
                let control_known = position
                    .get(&control)
                    .is_some_and(|at| !units.fixed_roles || !units.anchor[*at]);
                if !control_known {
                    return Err(Error::UnknownControl { id: control });
                }
                by_anchor
                    .entry(anchor)
                    .or_default()
                    .push((control, entry.weight));
            }

            let anchors: Vec<u32> = if units.fixed_roles {
                units.case_ids()
            } else {
                units
                    .ids
                    .iter()
                    .copied()
                    .filter(|id| by_anchor.contains_key(id))
                    .collect()
            };
            let mut first_met: HashMap<u32, usize> = HashMap::new();
            for anchor in &anchors {
                for (control, _) in by_anchor.get(anchor).into_iter().flatten() {
                    let next = first_met.len();
                    first_met.entry(*control).or_insert(next);
                }
            }

            let mut out = LongMatches {
                id: Vec::new(),
                role: Vec::new(),
                pair_id: Vec::new(),
                weight: Vec::new(),
            };
            let mut next_pair = 0_usize;
            let mut unmatched: Vec<u32> = Vec::new();
            for anchor in anchors {
                let Some(mut controls) = by_anchor.remove(&anchor) else {
                    unmatched.push(anchor);
                    continue;
                };
                next_pair += 1;
                controls.sort_by_key(|(control, _)| first_met[control]);
                out.id.push(anchor);
                out.role.push(UnitRole::Case);
                out.pair_id.push(Some(next_pair));
                out.weight.push(1.0);
                for (control, weight) in controls {
                    out.id.push(control);
                    out.role.push(UnitRole::Control);
                    out.pair_id.push(Some(next_pair));
                    out.weight.push(weight);
                }
            }
            if include_unmatched {
                for anchor in unmatched {
                    out.id.push(anchor);
                    out.role.push(UnitRole::Case);
                    out.pair_id.push(None);
                    out.weight.push(0.0);
                }
            }
            Ok(out)
        }

        pub fn match_data_by_maps(
            outcome: &PassOutcome,
            units: &Units,
            options: MatchDataOptions,
        ) -> Result<MatchData, Error> {
            units.require_fixed_roles("match_data")?;
            let long = get_matches_by_maps(outcome, units, false)?;
            let mut subclass_of: HashMap<u32, usize> = HashMap::new();
            for (id, pair) in long.id.iter().zip(&long.pair_id) {
                if let Some(pair) = pair {
                    subclass_of.entry(*id).or_insert(*pair);
                }
            }
            let weights = {
                let raw = outcome.match_weights(options.method);
                if options.normalize {
                    raw.normalized()
                } else {
                    raw
                }
            };
            let mut out = MatchData {
                id: Vec::new(),
                role: Vec::new(),
                weight: Vec::new(),
                subclass: Vec::new(),
            };
            for (id, is_case) in units.ids.iter().zip(&units.anchor) {
                let group = if *is_case {
                    &weights.case
                } else {
                    &weights.control
                };
                let weight = group.get(id).copied();
                if weight.is_none() && options.drop_unmatched {
                    continue;
                }
                out.id.push(*id);
                out.role.push(if *is_case {
                    UnitRole::Case
                } else {
                    UnitRole::Control
                });
                out.weight.push(weight.unwrap_or(0.0));
                out.subclass.push(if options.replacement {
                    None
                } else {
                    subclass_of.get(id).copied()
                });
            }
            Ok(out)
        }
    }

    #[test]
    fn the_columns_equal_the_maps_keyed_by_id() {
        struct Lcg(u64);
        impl Lcg {
            fn below(&mut self, bound: usize) -> usize {
                self.0 = self
                    .0
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                usize::try_from((self.0 >> 33) % u64::try_from(bound).unwrap()).unwrap()
            }
        }
        let mut rng = Lcg(17);
        let mut compared = 0;
        for round in 0..120_u64 {
            let n = 4 + rng.below(40);
            // Anchors and candidates in a shuffled data order.
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                order.swap(i, rng.below(i + 1));
            }
            let case_flags: Vec<bool> = (0..n).map(|_| rng.below(3) == 0).collect();
            let ids: Vec<u32> = order.iter().map(|i| code(&format!("u{i:03}"))).collect();
            let flags: Vec<bool> = order.iter().map(|i| case_flags[*i]).collect();
            let units = Units::new(ids.clone(), flags.clone()).unwrap();
            let anchors: Vec<u32> = ids
                .iter()
                .zip(&flags)
                .filter(|f| *f.1)
                .map(|f| *f.0)
                .collect();
            let controls: Vec<u32> = ids
                .iter()
                .zip(&flags)
                .filter(|f| !*f.1)
                .map(|f| *f.0)
                .collect();
            if anchors.is_empty() || controls.is_empty() {
                continue;
            }
            let replace = round % 2 == 0;
            let mut used = HashSet::new();
            let mut pairs = Vec::new();
            for anchor in &anchors {
                for _ in 0..rng.below(4) {
                    let control = controls[rng.below(controls.len())];
                    if replace || used.insert(control) {
                        pairs.push(MatchedPair::new(*anchor, control));
                    }
                }
            }
            // A pair naming an unknown unit, now and then.
            if round % 11 == 0 {
                pairs.push(MatchedPair::new(code("zzz"), controls[0]));
            }
            let matched = pairs
                .iter()
                .map(|pair: &MatchedPair| pair.case_id)
                .collect::<HashSet<_>>()
                .len();
            let outcome = test_outcome(pairs, matched, anchors.len().saturating_sub(matched));
            for include in [false, true] {
                assert_eq!(
                    get_matches(&outcome, &units, include),
                    reference::get_matches_by_maps(&outcome, &units, include),
                    "round {round}"
                );
            }
            for method in [
                MatchWeightMethod::PairCount,
                MatchWeightMethod::CaseUnitControlFractional,
                MatchWeightMethod::ControlUnitCaseFractional,
            ] {
                for (normalize, drop_unmatched, replacement) in [
                    (true, true, false),
                    (false, false, true),
                    (true, false, false),
                ] {
                    let options = MatchDataOptions {
                        method,
                        normalize,
                        drop_unmatched,
                        replacement,
                    };
                    let new = match_data(&outcome, &units, options);
                    let old = reference::match_data_by_maps(&outcome, &units, options);
                    assert_eq!(new, old, "round {round} {options:?}");
                    compared += usize::from(new.is_ok());
                }
            }
        }
        assert!(compared > 100, "only {compared} comparisons produced data");
    }
}
