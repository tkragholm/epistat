//! Properties of the matchers on random cohorts: no self-matches, no control
//! used twice without replacement, and the same pairs from equal requests.

use crate::constraints::Constraint;
use crate::matching::{StandardMatchRequest, match_standard};
use crate::role_transition::{TransitionMatchRequest, match_transition_ordered};
use crate::{
    AgeLimitYears, BaseRecord, DefaultRiskSetPolicy, DeterministicSelection, MatchRatio,
    MatchingCriteria, MatchingRecord, RandomSelection, RoleTransitionOptions, RoleTransitionRecord,
    date,
};
use chrono::{Months, NaiveDate};
use epistat_core::Seed;
use std::collections::{HashMap, HashSet};

fn base_record(id: &str, day_offset: i64) -> BaseRecord {
    let base = date(2010, 1, 1);
    BaseRecord::new(id, base + chrono::TimeDelta::days(day_offset))
}

#[test]
fn property_no_self_match_and_no_reuse_without_replacement() {
    let criteria = MatchingCriteria {
        birth_date_window_days: 365,
        match_ratio: 2,
        ..MatchingCriteria::default()
    };

    for seed in 0_u64..100 {
        let anchors = (0..20)
            .map(|idx| base_record(&format!("id_{idx}"), i64::from(idx)))
            .collect::<Vec<_>>();
        let candidates = (0..40)
            .map(|idx| base_record(&format!("id_{idx}"), i64::from(idx % 20)))
            .collect::<Vec<_>>();

        let outcome = match_standard(
            &anchors,
            &candidates,
            StandardMatchRequest {
                criteria: &criteria,
                strategy: RandomSelection::seeded(Seed(seed)),
                constraints: &(),
                ratio_fallback: &[],
                distance_config: None,
            },
        );

        for pair in &outcome.pairs {
            assert_ne!(pair.case_id.as_str(), pair.control_id.as_str());
        }

        let unique_controls = outcome
            .pairs
            .iter()
            .map(|pair: &crate::MatchedPair| pair.control_id.as_str())
            .collect::<HashSet<_>>();
        assert_eq!(unique_controls.len(), outcome.pairs.len());
        assert_eq!(outcome.used_controls, outcome.pairs.len());
    }
}

#[test]
fn property_role_transition_respects_age_threshold() {
    let criteria = MatchingCriteria {
        birth_date_window_days: 730,
        ..MatchingCriteria::default()
    };
    let options = RoleTransitionOptions {
        transition_age_limit_years: AgeLimitYears::new(6),
        ratio_fallback: vec![MatchRatio::new(1).expect("non-zero ratio")],
        ..Default::default()
    };

    for seed in 0_i64..80 {
        let cohort = (0..25)
            .map(|idx| {
                let row = base_record(
                    &format!("p_{idx}"),
                    i64::try_from(idx).expect("small non-negative index"),
                );

                let birth = row.birth_date;
                let transition_date = match (idx + usize::try_from(seed % 3).expect("small")) % 4 {
                    0 => Some(birth + chrono::TimeDelta::days(365 * 4)),
                    1 => Some(birth + chrono::TimeDelta::days(365 * 7)),
                    2 => None,
                    _ => Some(birth + chrono::TimeDelta::days(365 * 2)),
                };

                RoleTransitionRecord::from_record(row, transition_date)
            })
            .collect::<Vec<_>>();

        let eligible_ids = cohort
            .iter()
            .filter_map(|row| {
                let event = row.transition_date?;
                let age_limit = row
                    .record
                    .birth_date
                    .checked_add_months(Months::new(6 * 12))
                    .expect("valid age-limit date");
                if event < age_limit {
                    Some(row.record.id.as_str())
                } else {
                    None
                }
            })
            .collect::<HashSet<_>>();

        let outcome = match_transition_ordered(
            &cohort,
            TransitionMatchRequest {
                criteria: &criteria,
                options: &options,
                strategy: DeterministicSelection,
                constraints: &(),
                distance_config: None,
                risk_set_policy: &DefaultRiskSetPolicy,
            },
            None,
        );

        for pair in &outcome.pairs {
            assert!(eligible_ids.contains(pair.case_id.as_str()));
            assert_ne!(pair.case_id.as_str(), pair.control_id.as_str());
        }
    }
}

#[test]
fn property_anchor_candidate_api_supports_multiple_record_shapes() {
    #[derive(Clone)]
    struct CompactRecord {
        id: String,
        when: NaiveDate,
        strata: HashMap<String, String>,
    }

    impl MatchingRecord for CompactRecord {
        fn id(&self) -> &str {
            &self.id
        }

        fn birth_date(&self) -> NaiveDate {
            self.when
        }

        fn strata(&self) -> &HashMap<String, String> {
            &self.strata
        }

        fn stratum(&self, key: &str) -> Option<&str> {
            self.strata.get(key).map(String::as_str)
        }

        fn unique_key(&self) -> Option<&str> {
            None
        }
    }

    let criteria = MatchingCriteria {
        birth_date_window_days: 365,
        ..MatchingCriteria::default()
    };

    let anchors_a = vec![base_record("a0", 0), base_record("a1", 1)];
    let candidates_a = vec![base_record("c0", 0), base_record("c1", 2)];
    let outcome_a = match_standard(
        &anchors_a,
        &candidates_a,
        StandardMatchRequest {
            criteria: &criteria,
            strategy: RandomSelection::seeded(Seed(1)),
            constraints: &(),
            ratio_fallback: &[],
            distance_config: None,
        },
    );
    assert_eq!(outcome_a.matched_cases, 2);

    let anchors_b = vec![CompactRecord {
        id: "a0".to_string(),
        when: date(2010, 1, 1),
        strata: HashMap::new(),
    }];
    let candidates_b = vec![CompactRecord {
        id: "c0".to_string(),
        when: date(2010, 1, 2),
        strata: HashMap::new(),
    }];
    let outcome_b = match_standard(
        &anchors_b,
        &candidates_b,
        StandardMatchRequest {
            criteria: &criteria,
            strategy: RandomSelection::seeded(Seed(1)),
            constraints: &(),
            ratio_fallback: &[],
            distance_config: None,
        },
    );
    assert_eq!(outcome_b.matched_cases, 1);
    assert_eq!(outcome_b.pairs.len(), 1);
}

#[test]
fn criteria_builder_validates() {
    assert!(
        MatchingCriteria {
            match_ratio: 0,
            ..MatchingCriteria::default()
        }
        .validate()
        .is_err()
    );

    let validated = MatchingCriteria {
        birth_date_window_days: 30,
        match_ratio: 1,
        ..MatchingCriteria::default()
    }
    .validate()
    .expect("valid criteria from builder");
    assert_eq!(validated.as_ref().match_ratio, 1);
}

/// The low-level request types accept an owned, heterogeneous constraint list.
///
/// They take a list of `[&dyn Constraint<R>]`, so
/// dynamic dispatch is available. What `Box` adds is ownership. Without it a
/// caller cannot build its constraints in a helper and return them, which is
/// the shape a caller has when its matching rules come from configuration
/// rather than from code. Both entry points are pinned.
#[test]
fn requests_accept_an_owned_list_of_boxed_constraints() {
    use crate::constraints::caliper_on_field;

    fn rules_from_config<R: MatchingRecord + 'static>(
        config: &[(&str, f64)],
    ) -> Vec<Box<dyn Constraint<R>>> {
        config
            .iter()
            .map(|&(field, window)| {
                Box::new(caliper_on_field::<R>(field, window)) as Box<dyn Constraint<R>>
            })
            .collect()
    }

    let config = [("mother_birth_year", 1.0), ("father_birth_year", 1.0)];

    // Standard.
    let anchors = vec![
        BaseRecord::new("a", date(2010, 1, 1))
            .with_numeric("mother_birth_year", 1980.0)
            .with_numeric("father_birth_year", 1978.0),
    ];
    let candidates = vec![
        BaseRecord::new("far", date(2010, 1, 1))
            .with_numeric("mother_birth_year", 1996.0)
            .with_numeric("father_birth_year", 1978.0),
        BaseRecord::new("near", date(2010, 1, 1))
            .with_numeric("mother_birth_year", 1981.0)
            .with_numeric("father_birth_year", 1978.0),
    ];
    let criteria = MatchingCriteria {
        birth_date_window_days: 365,
        match_ratio: 1,
        ..MatchingCriteria::default()
    };
    let constraints = rules_from_config::<BaseRecord>(&config);
    let outcome = match_standard(
        &anchors,
        &candidates,
        StandardMatchRequest {
            criteria: &criteria,
            strategy: DeterministicSelection,
            constraints: &constraints,
            ratio_fallback: &[],
            distance_config: None,
        },
    );
    assert_eq!(outcome.pairs.len(), 1);
    assert_eq!(outcome.pairs[0].control_id, "near");

    // Role transition.
    let records = vec![
        RoleTransitionRecord::from_record(anchors[0].clone(), Some(date(2014, 1, 1))),
        RoleTransitionRecord::from_record(candidates[0].clone(), None),
        RoleTransitionRecord::from_record(candidates[1].clone(), None),
    ];
    let options = RoleTransitionOptions::default();
    let constraints = rules_from_config::<RoleTransitionRecord<BaseRecord>>(&config);
    let outcome = match_transition_ordered(
        &records,
        TransitionMatchRequest {
            criteria: &criteria,
            options: &options,
            strategy: DeterministicSelection,
            constraints: &constraints,
            distance_config: None,
            risk_set_policy: &DefaultRiskSetPolicy,
        },
        None,
    );
    assert_eq!(outcome.pairs.len(), 1);
    assert_eq!(outcome.pairs[0].control_id, "near");
}
