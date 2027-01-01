//! [`ExcessContrast`] on rows whose contrasts are known by hand.

use epistat_core::{Estimator, Fitted, Missing, Table, Weights};
use epistat_epi::Error;
use epistat_epi::excess_contrast::{ClusteredSe, ExcessContrast, ExcessRow};

const EXPOSED: [bool; 8] = [true, true, false, false, true, true, false, false];
const GROUP: [bool; 8] = [true, true, true, true, false, false, false, false];
const COST: [f64; 8] = [10.0, 14.0, 3.0, 5.0, 7.0, 9.0, 1.0, 2.0];

fn spec() -> ExcessContrast {
    ExcessContrast::new()
        .treated("exposed")
        .group("group")
        .outcomes(["cost"])
        .cluster("set")
}

fn row(spec: &ExcessContrast, exposed: [bool; 8], family: [u32; 8]) -> ExcessRow {
    let data = Table::builder()
        .col("exposed", exposed)
        .col("group", GROUP)
        .col("stratum", ["a"; 8])
        .col("cost", COST)
        .col("set", [0_u32, 1, 2, 3, 4, 5, 6, 7])
        .col("family", family)
        .build()
        .expect("a table");
    let found = spec.fit(&data).expect("a contrast");
    found.rows()[0].clone()
}

#[test]
fn independent_rows_give_the_sum_of_the_variances_of_four_means() {
    let spec = spec().strata("stratum").second_cluster("family");
    let found = row(&spec, EXPOSED, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert_eq!(found.outcome(), "cost");
    assert_eq!(found.difference(), Some(8.0 - 6.5));
    // Half the squared gap of each pair, over 2 * 2.
    let variance: f64 = [4.0_f64, 2.0, 2.0, 1.0].iter().map(|d| d * d / 8.0).sum();
    let se = found.difference_se().one_way().expect("a standard error");
    assert!((se - variance.sqrt()).abs() < 1e-14);
    let both = found.difference_se().two_way().expect("a standard error");
    assert!((both - se).abs() < 1e-14);
    // The delta method for a ratio of two independent excesses.
    let ratio = 8.0 / 6.5;
    assert_eq!(found.ratio(), Some(ratio));
    let (own, reference) = ((16.0 + 4.0) / 8.0, (4.0 + 1.0) / 8.0);
    let by_delta = (own + ratio * ratio * reference).sqrt() / 6.5;
    let se = found.ratio_se().one_way().expect("a standard error");
    assert!((se - by_delta).abs() < 1e-14);
    // With one stratum the standardised ratio is the crude one.
    let standardised = found.standardised_ratio_se().one_way();
    assert!((standardised.expect("a standard error") - se).abs() < 1e-14);
    assert!((found.standardised_ratio().expect("a ratio") - ratio).abs() < 1e-14);
}

#[test]
fn a_second_clustering_adds_its_dependence() {
    // The two rows share a sign of influence: 2 / 2 and 1 / 2.
    let spec = spec().second_cluster("family");
    let found = row(&spec, EXPOSED, [0, 1, 1, 2, 3, 4, 5, 6]);
    let se = found.difference_se();
    let (sets, both) = (se.one_way().expect("one"), se.two_way().expect("two"));
    assert!((both * both - sets * sets - 1.0).abs() < 1e-14);
    assert_eq!(found.standardised_ratio(), None);
    assert_eq!(found.standardised_ratio_se(), ClusteredSe::default());
}

/// A family with one member in each group: the influence on the excess is 1 of
/// the one and 1/2 of the other, which count against each other in the
/// difference. The variance changes by (1 - 1/2)^2 - 1 - 1/4 = -1.
#[test]
fn a_family_in_both_groups_makes_the_difference_more_certain() {
    let spec = spec().second_cluster("family");
    let found = row(&spec, EXPOSED, [0, 1, 2, 3, 4, 1, 5, 6]);
    let se = found.difference_se();
    let (sets, both) = (se.one_way().expect("one"), se.two_way().expect("two"));
    assert!((both * both - sets * sets + 1.0).abs() < 1e-14);
}

#[test]
fn an_arm_without_rows_has_no_contrast() {
    let found = row(&spec(), [true; 8], [0; 8]);
    assert_eq!(found.difference(), None);
    assert_eq!(found.difference_se(), ClusteredSe::default());
}

/// The variance of the standardised ratio is checked against the jackknife
/// with infinitesimal steps: the influence of a row is the derivative of the
/// ratio in its weight, times the weight.
#[test]
fn the_standardised_ratio_has_the_derivative_in_each_weight_as_influence() {
    let n = 60_u32;
    let exposed: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
    let group: Vec<bool> = (0..n).map(|i| i % 5 < 2).collect();
    let stratum: Vec<u32> = (0..n).map(|i| (i / 7) % 2).collect();
    let cost: Vec<f64> = (0..n)
        .map(|i| f64::from((i * 37) % 23) + f64::from(i % 3 * 4))
        .collect();
    let weight: Vec<f64> = (0..n).map(|i| 1.0 + f64::from(i % 4) / 4.0).collect();
    let spec = ExcessContrast::new()
        .treated("exposed")
        .group("group")
        .strata("stratum")
        .outcomes(["cost"])
        .weights(Weights::prior("weight"));
    let fit = |weight: &[f64]| {
        let data = Table::builder()
            .col("exposed", &exposed)
            .col("group", &group)
            .col("stratum", &stratum)
            .col("cost", &cost)
            .col("weight", weight)
            .build()
            .expect("a table");
        spec.fit(&data).expect("a contrast").rows()[0].clone()
    };
    let found = fit(&weight);
    let step = 1e-5;
    let variance: f64 = (0..n as usize)
        .map(|i| {
            let moved = |by: f64| {
                let mut weight = weight.clone();
                weight[i] *= 1.0 + by;
                fit(&weight).standardised_ratio().expect("a ratio")
            };
            let slope = (moved(step) - moved(-step)) / (2.0 * step);
            slope * slope
        })
        .sum();
    let se = found
        .standardised_ratio_se()
        .one_way()
        .expect("a standard error");
    assert!(
        (se / variance.sqrt() - 1.0).abs() < 1e-7,
        "{se} {}",
        variance.sqrt()
    );
}

#[test]
fn a_role_that_is_not_set_is_an_error() {
    let data = Table::builder()
        .col("exposed", EXPOSED)
        .build()
        .expect("a table");
    let error = ExcessContrast::new().treated("exposed").fit(&data);
    let error = error.expect_err("no group").into_error();
    assert!(matches!(error, Error::Input(_)));
}

#[test]
fn the_table_has_a_row_per_outcome() {
    let days = COST.map(|cost| 2.0 * cost);
    let data = Table::builder()
        .col("exposed", EXPOSED)
        .col("group", GROUP)
        .col("cost", COST)
        .col("days", days)
        .build()
        .expect("a table");
    let found = ExcessContrast::new()
        .treated("exposed")
        .group("group")
        .outcomes(["cost", "days"])
        .fit(&data)
        .expect("contrasts");
    assert_eq!(found.to_table().n_rows(), 2);
    // The ratio has no unit.
    assert_eq!(found.rows()[0].ratio(), found.rows()[1].ratio());
    assert_eq!(found.get("days"), found.rows().last());
    assert_eq!(found.get("visits"), None);
}

#[test]
fn a_row_with_a_null_is_refused_or_left_out() {
    let mut cost: Vec<Option<f64>> = COST.iter().copied().map(Some).collect();
    cost[0] = None;
    let data = Table::builder()
        .col("exposed", EXPOSED)
        .col("group", GROUP)
        .col("cost", cost)
        .col("set", [0_u32, 1, 2, 3, 4, 5, 6, 7])
        .build()
        .expect("a table");
    assert!(spec().fit(&data).is_err());
    let found = spec().missing(Missing::DropRows).fit(&data);
    let found = found.expect("a contrast");
    assert_eq!(found.diagnostics().rows_dropped(), 1);
    assert_eq!(found.rows()[0].difference(), Some(10.0 - 6.5));
}
