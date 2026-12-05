//! `Matched`'s tables, weights, effective sample sizes, summary and output,
//! on a risk set small enough to check by hand, and the bridges to and from
//! the engine's outcome.

use crate::common;

use common::{cohort, door_cohort, two_pass_options};
use epistat_core::{Classify, Seed};
use epistat_matching::risk_set::{self, ControlReuse, Options, PassSeeds, Ratio};
use epistat_matching::{
    DateCol, Error, MatchKind, MatchOutcome, MatchWeightMethod, Matched, RiskSetCohort, Role,
    match_weights_from_pairs, pair_weights_from_pairs,
};

/// Three cases, "a" indexed on day 800, "b" on day 900 and "p3" on day
/// 1000, and six others, so that with a ratio of up to 2 each case gets two
/// controls, drawn once.
fn small() -> (Vec<&'static str>, RiskSetCohort) {
    let ids = vec!["a", "b", "p3", "p4", "p5", "p6", "p7", "p8", "p9"];
    let birth = [0_i64, 1, 2, 3, 4, 5, 6, 7, 8];
    let index = [
        Some(800_i64),
        Some(900),
        Some(1_000),
        None,
        None,
        None,
        None,
        None,
        None,
    ];
    let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth[..]))
        .index_date(DateCol::unix_days(&index[..]))
        .build()
        .expect("a valid cohort");
    (ids, cohort)
}

fn options() -> Options {
    Options {
        resident: false,
        ..Options::new(Seed(3), Ratio::up_to(2).expect("valid ratio"))
    }
}

fn matched() -> Matched {
    risk_set::match_cases(&small().1, &options()).expect("a valid match")
}

#[test]
fn the_unit_table_has_each_unit_and_role_once_in_id_order() {
    let matched = matched();
    assert_eq!(matched.kind(), MatchKind::Pairs);
    assert_eq!(matched.n_sets(), 3);
    let units = matched.unit_table();
    assert_eq!(units.len(), units.weight.len());
    // Rows in the order of the ids, a person's focal row before its control row.
    let keys: Vec<(u32, Role)> = units
        .row
        .iter()
        .copied()
        .zip(units.role.iter().copied())
        .collect();
    let mut sorted = keys.clone();
    sorted.sort_by_key(|&(row, role)| (row, role != Role::Case));
    assert_eq!(keys, sorted);
    for i in 0..units.len() {
        if units.role[i] == Role::Case {
            assert_eq!(units.weight[i], 1.0);
        } else {
            let sets = matched.sets_of(units.row[i], Role::Control);
            assert_eq!(sets.len(), 1, "drawn once");
            let m = matched.set_size(sets[0]) as f64;
            assert_eq!(units.weight[i], 1.0 / m);
        }
        assert!(units.set[i].is_some());
    }
    // match_data(): each role rescaled to a mean of 1.
    for role in [Role::Case, Role::Control] {
        let normalized: Vec<f64> = (0..units.len())
            .filter(|&i| units.role[i] == role)
            .map(|i| units.weight_normalized[i])
            .collect();
        let mean = normalized.iter().sum::<f64>() / normalized.len() as f64;
        assert!((mean - 1.0).abs() < 1e-12, "{role}: {mean}");
    }
}

#[test]
fn the_long_table_lists_each_set_focal_first_with_the_later_index_date() {
    let matched = matched();
    let long = matched.long_table();
    let pairs = matched.pair_table().expect("pairs");
    assert_eq!(long.len(), matched.n_sets() + pairs.len());
    let days = long.index_day.as_ref().expect("risk-set days");
    let later = long.later_index_day.as_ref().expect("risk-set days");
    let mut row = 0;
    for set in matched.sets() {
        assert_eq!(
            (long.row[row], long.role[row], long.weight[row]),
            (set.focal, Role::Case, 1.0)
        );
        assert_eq!(later[row], None);
        let m = set.controls.len() as f64;
        for (k, &control) in set.controls.iter().enumerate() {
            let at = row + 1 + k;
            assert_eq!(
                (long.row[at], long.role[at], long.set[at]),
                (control, Role::Control, set.set)
            );
            assert_eq!(long.weight[at], 1.0 / m);
            assert_eq!(days[at], days[row]);
            // p3 is a case on day 1000, after every other set's date.
            let expected = (control == 2 && days[row] < 1_000).then_some(1_000);
            assert_eq!(later[at], expected);
        }
        row += 1 + set.controls.len();
    }
}

#[test]
fn a_unit_can_be_a_control_of_an_earlier_set_and_the_case_of_a_later_one() {
    let matched = matched();
    for set in matched.sets() {
        assert_eq!(matched.sets_of(set.focal, Role::Case), &[set.set]);
        for &control in set.controls {
            assert!(matched.sets_of(control, Role::Control).contains(&set.set));
        }
    }
    assert_eq!(matched.sets_of(99, Role::Control), &[] as &[u32]);
    assert_eq!(matched.sets_of(0, Role::Treated), &[] as &[u32]);
}

#[test]
fn the_effective_sample_sizes_are_kish_of_the_unit_weights() {
    let matched = matched();
    let units = matched.unit_table();
    let kish = |weights: Vec<f64>| {
        let sum: f64 = weights.iter().sum();
        let squares: f64 = weights.iter().map(|w| w * w).sum();
        sum * sum / squares
    };
    for role in [Role::Case, Role::Control] {
        let weights = (0..units.len())
            .filter(|&i| units.role[i] == role)
            .map(|i| units.weight[i])
            .collect();
        let got = matched.effective_sample_size(role).expect("matched units");
        assert!((got - kish(weights)).abs() < 1e-12);
    }
    let total = matched
        .total_effective_sample_size()
        .expect("matched units");
    assert!((total - kish(units.weight.clone())).abs() < 1e-12);
    assert_eq!(matched.effective_sample_size(Role::Treated), None);

    let sizes = matched.sample_sizes();
    assert_eq!(sizes.focal_role, Role::Case);
    assert_eq!((sizes.focal.all, sizes.focal.matched), (3, 3));
    assert_eq!(sizes.other.all, 9);
    assert_eq!(sizes.other.matched + sizes.other.unmatched, sizes.other.all);
}

#[test]
fn the_summary_is_laid_out_as_matchit_prints_it() {
    let people = cohort(2_000, 120, 20, 7);
    let options = two_pass_options(7, true, PassSeeds::Replicate);
    let matched =
        risk_set::match_cases(&door_cohort(&people, true, false), &options).expect("a valid match");
    let text = matched.to_string();
    let lines: Vec<&str> = text.lines().collect();
    let table = lines
        .iter()
        .position(|line| line.starts_with("pass "))
        .expect("the pass table");
    assert!(lines[table].contains("cases   matched"), "{text}");
    assert!(lines[table].contains(":1"), "{text}");
    assert!(lines[table].ends_with("unmatched"), "{text}");
    assert!(lines[table + 1].starts_with("municipality"), "{text}");
    assert!(lines[table + 2].starts_with("region"), "{text}");
    let sizes = lines
        .iter()
        .position(|line| *line == "Sample sizes:")
        .expect("the sample sizes");
    for (offset, label) in [
        "",
        "All",
        "Matched (ESS)",
        "Matched",
        "Unmatched",
        "Discarded",
    ]
    .iter()
    .enumerate()
    {
        assert!(lines[sizes + 1 + offset].starts_with(label), "{text}");
    }
    assert!(lines[sizes + 1].contains("cases") && lines[sizes + 1].contains("controls"));
    let set_sizes = &matched.passes()[0].set_sizes;
    assert!(set_sizes.windows(2).all(|pair| pair[0].0 > pair[1].0));
    let sets: usize = matched
        .passes()
        .iter()
        .flat_map(|pass| &pass.set_sizes)
        .map(|&(_, n)| n)
        .sum();
    assert_eq!(sets, matched.n_sets());
}

#[test]
fn with_replacement_no_unit_has_a_set() {
    let people = cohort(1_000, 150, 3, 4);
    let options = Options {
        controls: ControlReuse::Replace,
        ..two_pass_options(4, false, PassSeeds::Replicate)
    };
    let matched =
        risk_set::match_cases(&door_cohort(&people, true, false), &options).expect("a valid match");
    let units = matched.unit_table();
    assert!(units.set.iter().all(Option::is_none));
    assert!((0..units.len()).any(|i| units.role[i] == Role::Control
        && matched.sets_of(units.row[i], Role::Control).len() > 1));
}

#[test]
fn the_tables_are_written_as_csv_with_the_callers_labels() {
    let (_, cohort) = small();
    let matched = risk_set::match_cases(&cohort, &options()).expect("a valid match");
    let labels = ["a", "b,1", "p\"3", "p4", "p5", "p6", "p7", "p8", "p9"];
    let mut csv = Vec::new();
    matched
        .long_table()
        .write_csv(&mut csv, &labels)
        .expect("written");
    let text = String::from_utf8(csv).expect("utf-8");
    let mut lines = text.lines();
    assert_eq!(
        lines.next(),
        Some("id,set,role,weight,pass,index_date,later_index_date")
    );
    assert!(
        lines
            .next()
            .expect("a row")
            .starts_with("a,0,case,1,0,1972-03-11,")
    );
    assert!(
        text.contains("\"b,1\"") && text.contains("\"p\"\"3\""),
        "{text}"
    );
    let mut csv = Vec::new();
    matched
        .pair_table()
        .expect("pairs")
        .write_csv(&mut csv, &labels)
        .expect("written");
    let text = String::from_utf8(csv).expect("utf-8");
    assert_eq!(
        text.lines().next(),
        Some("focal,control,set,pass,index_date")
    );
    assert_eq!(
        text.lines().count(),
        1 + matched.pair_table().expect("pairs").len()
    );
}

/// A writer that fails every write.
struct Broken;
impl std::io::Write for Broken {
    fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("disk full"))
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Err(std::io::Error::other("disk full"))
    }
}

#[test]
fn too_few_labels_or_a_failing_writer_is_an_error() {
    let matched = matched();
    let error = matched
        .unit_table()
        .write_csv(Vec::new(), &["a", "b"])
        .expect_err("too few labels");
    assert!(matches!(error, Error::TooFewLabels { labels: 2, .. }));
    assert_eq!(error.code(), "matching.too_few_labels");
    assert!(matches!(
        matched.to_outcome(0, &["a"]),
        Err(Error::TooFewLabels { .. })
    ));
    assert!(matches!(
        matched.to_unit_weight_table(&["a"]),
        Err(Error::TooFewLabels { .. })
    ));

    let (ids, _) = small();
    let error = matched
        .unit_table()
        .write_csv(Broken, &ids)
        .expect_err("cannot write");
    assert_eq!(
        error,
        Error::Write {
            message: "disk full".to_string()
        }
    );
    assert_eq!(error.code(), "matching.write");
}

#[cfg(feature = "arrow")]
#[test]
fn the_tables_become_arrow_record_batches_with_the_label_type() {
    use arrow_array::{Array, DictionaryArray, Int64Array, StringArray, types::Int32Type};
    let matched = matched();
    let labels = vec!["a", "b", "p3", "p4", "p5", "p6", "p7", "p8", "p9"];
    let text = StringArray::from(labels.clone());
    let batch = matched
        .unit_table()
        .to_record_batch(&text)
        .expect("a batch");
    assert_eq!(batch.num_rows(), matched.unit_table().len());
    let names: Vec<String> = batch
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(names, ["id", "role", "set", "weight", "weight_normalized"]);
    let numbers = Int64Array::from(vec![10, 20, 30, 40, 50, 60, 70, 80, 90]);
    let batch = matched
        .pair_table()
        .expect("pairs")
        .to_record_batch(&numbers)
        .expect("a batch");
    let focal = batch
        .column(0)
        .as_any()
        .downcast_ref::<Int64Array>()
        .expect("Int64");
    assert_eq!(focal.value(0), 10);
    let dictionary: DictionaryArray<Int32Type> = labels.into_iter().collect();
    let batch = matched
        .long_table()
        .to_record_batch(&dictionary)
        .expect("a batch");
    assert_eq!(batch.num_columns(), 7);
    let floats = arrow_array::Float64Array::from(vec![1.0; 9]);
    assert!(matches!(
        matched.unit_table().to_record_batch(&floats),
        Err(Error::WrongType { .. })
    ));
    let short = StringArray::from(vec!["a"]);
    assert!(matches!(
        matched.unit_table().to_record_batch(&short),
        Err(Error::TooFewLabels { .. })
    ));
}

#[test]
fn an_engine_outcome_bridges_to_matched_and_back() {
    let people = cohort(2_000, 120, 20, 9);
    let ids: Vec<&str> = people.iter().map(|p| p.id.as_str()).collect();
    let options = two_pass_options(9, false, PassSeeds::Legacy);
    let door =
        risk_set::match_cases(&door_cohort(&people, true, false), &options).expect("a valid match");
    let outcomes: Vec<MatchOutcome> = (0..2)
        .map(|pass| door.to_outcome(pass, &ids).expect("labels").expect("ran"))
        .collect();
    let bridged = Matched::from_outcomes(
        &[("municipality", &outcomes[0]), ("region", &outcomes[1])],
        &ids,
    )
    .expect("a valid bridge");
    assert_eq!(
        bridged.pair_table(),
        door.pair_table().map(|mut pairs| {
            pairs.index_day = None;
            pairs
        })
    );
    assert_eq!(bridged.unit_table(), door.unit_table());
    assert_eq!(
        bridged
            .effective_sample_size(Role::Control)
            .map(f64::to_bits),
        door.effective_sample_size(Role::Control).map(f64::to_bits)
    );
    assert_eq!(bridged.n_focal(), door.n_focal());
    assert_eq!(bridged.passes()[1].seed, None);
    if bridged.passes()[1].unmatched > 0 {
        assert!(bridged.to_string().contains("not named by the outcome"));
    }
    for (pass, outcome) in outcomes.iter().enumerate() {
        assert_eq!(
            format!("{:?}", bridged.to_outcome(pass, &ids).expect("labels")),
            format!("{:?}", Some(outcome))
        );
    }

    // The engine's weight tables of the pairs, row for row and bit for bit.
    let pairs: Vec<_> = outcomes
        .iter()
        .flat_map(|outcome| outcome.pairs.clone())
        .collect();
    let method = MatchWeightMethod::CaseUnitControlFractional;
    assert_eq!(
        bridged.to_unit_weight_table(&ids).expect("labels"),
        match_weights_from_pairs(&pairs, method).to_table()
    );
    assert_eq!(
        bridged.to_pair_weight_table(&ids).expect("labels"),
        pair_weights_from_pairs(&pairs, method).to_table()
    );
}

#[test]
fn a_bridge_refuses_ids_it_cannot_place() {
    // The labels a and b have the codes 0 and 1, so 7 names no unit.
    let pairs = vec![epistat_matching::MatchedPair::new(0, 7)];
    let outcome = MatchOutcome::from_pairs(pairs, epistat_core::Estimand::Att);
    assert_eq!(
        Matched::from_outcome(&outcome, &["a", "b"]).expect_err("zz"),
        Error::UnknownControl { id: 7 }
    );
    let unknown_case = vec![epistat_matching::MatchedPair::new(5, 0)];
    let outcome = MatchOutcome::from_pairs(unknown_case, epistat_core::Estimand::Att);
    assert!(matches!(
        Matched::from_outcome(&outcome, &["b", "zz"]),
        Err(Error::UnknownCase { id: 5 })
    ));
    assert!(matches!(
        Matched::from_outcome(&outcome, &["a", "zz", "a"]),
        Err(Error::DuplicateIdRows { .. })
    ));
}
