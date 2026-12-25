//! Contrasts against a fixed baseline event time, against hand computations
//! and the two-period estimator on the pairs written out.
//!
//! Without covariates the doubly robust estimator is the difference between
//! the arms' weighted mean changes, which the first test computes by hand.
//! The others check the pairing, the skipped event times, the covariate
//! screen and the curve the contrasts make.

use epistat_core::{CaseWeights, Seed, Table, Weights};
use epistat_did::Clusters;
use epistat_did::engine::{TwoPeriodData, did_standard_error};
use epistat_did::fixed_baseline::{
    BaselinePanel, ContrastSkip, CovariateScreen, FixedBaseline, FixedBaselineFit,
    varying_in_each_arm,
};
use epistat_did::two_period::{TwoPeriod, TwoPeriodEstimator};
use epistat_linalg::MatRef;
use epistat_rng::Stream;

/// A long panel: unit, event time, treated, outcome, weight, cluster and two
/// covariates, column-major.
struct Long {
    unit: Vec<u64>,
    time: Vec<i64>,
    treated: Vec<bool>,
    y: Vec<f64>,
    weight: Vec<f64>,
    cluster: Vec<u32>,
    x: Vec<f64>,
}

/// Forty units over event times -2 to 2, a fifth of them missing at 2, in
/// clusters of up to three, treated effect 1.5 from event time 0.
fn long() -> Long {
    let mut stream = Stream::seeded(Seed(41));
    let mut rows = Long {
        unit: vec![],
        time: vec![],
        treated: vec![],
        y: vec![],
        weight: vec![],
        cluster: vec![],
        x: vec![],
    };
    let mut x1 = vec![];
    let mut x2 = vec![];
    for u in 0..40_u64 {
        let treated = u % 3 == 0;
        let level = stream.uniform() * 4.0;
        let weight = 0.5 + stream.uniform();
        let a = stream.uniform();
        let b = if u % 2 == 0 { 1.0 } else { 0.0 };
        for e in -2..=2_i64 {
            if e == 2 && u % 5 == 0 {
                continue;
            }
            rows.unit.push(u);
            rows.time.push(e);
            rows.treated.push(treated);
            let effect = if treated && e >= 0 { 1.5 } else { 0.0 };
            rows.y
                .push(level + 0.3 * e as f64 + effect + a * 0.2 + stream.uniform() * 0.1);
            rows.weight.push(weight);
            rows.cluster.push(u32::try_from(u / 3).expect("small"));
            x1.push(a);
            x2.push(b);
        }
    }
    rows.x = [x1, x2].concat();
    rows
}

fn panel(rows: &Long, covariates: bool) -> BaselinePanel<'_> {
    let mut builder = BaselinePanel::builder(&rows.unit, &rows.time, &rows.treated, &rows.y)
        .weights(CaseWeights::new(&rows.weight).expect("weights"))
        .clusters(&rows.cluster);
    if covariates {
        builder = builder.covariates(MatRef::from_column_major_slice(&rows.x, rows.unit.len(), 2));
    }
    builder.build().expect("panel")
}

/// The pairs of event time `e` against -1, in unit order: treated, change,
/// weight, cluster.
fn pairs(rows: &Long, e: i64) -> (Vec<bool>, Vec<f64>, Vec<f64>, Vec<u32>) {
    let mut out = (vec![], vec![], vec![], vec![]);
    for i in 0..rows.unit.len() {
        if rows.time[i] != -1 {
            continue;
        }
        let later =
            (0..rows.unit.len()).find(|&j| rows.unit[j] == rows.unit[i] && rows.time[j] == e);
        if let Some(j) = later {
            out.0.push(rows.treated[i]);
            out.1.push(rows.y[j] - rows.y[i]);
            out.2.push(rows.weight[i]);
            out.3.push(rows.cluster[i]);
        }
    }
    out
}

#[test]
fn without_covariates_a_contrast_is_the_difference_in_mean_changes() {
    let rows = long();
    let fit = FixedBaseline::new(-1)
        .event_times([-2_i64, -1, 0, 1, 2])
        .fit_data(&panel(&rows, false))
        .expect("fit");
    assert_eq!(
        fit.contrasts()
            .iter()
            .map(|c| c.event_time)
            .collect::<Vec<_>>(),
        [-2, 0, 1, 2]
    );
    for contrast in fit.contrasts() {
        let (treated, change, weight, _) = pairs(&rows, contrast.event_time);
        let mean = |arm: bool| {
            let (mut sum, mut total) = (0.0, 0.0);
            for i in 0..treated.len() {
                if treated[i] == arm {
                    sum += weight[i] * change[i];
                    total += weight[i];
                }
            }
            sum / total
        };
        let got = contrast.result.as_ref().expect("estimated").estimate;
        let want = mean(true) - mean(false);
        assert!((got - want).abs() < 1e-12, "{got} vs {want}");
        assert_eq!(
            contrast.n_treated + contrast.n_control,
            treated.len(),
            "event time {}",
            contrast.event_time
        );
    }
    // A fifth of the units are missing at event time 2.
    assert_eq!(
        fit.contrasts()[3].n_treated + fit.contrasts()[3].n_control,
        32
    );
}

/// Each contrast is the two-period fit of its pairs, clustered by
/// `did_standard_error`, bit for bit.
#[test]
fn a_contrast_is_the_two_period_fit_of_its_pairs() {
    let rows = long();
    let spec = FixedBaseline::new(-1);
    let fit = spec
        .event_times([1_i64])
        .fit_data(&panel(&rows, true))
        .expect("fit");
    let got = fit.contrasts()[0].result.as_ref().expect("estimated");
    let (treated, change, weight, cluster) = pairs(&rows, 1);
    let n = treated.len();
    let mut x = Vec::new();
    for j in 0..2 {
        for i in 0..rows.unit.len() {
            if rows.time[i] == -1
                && (0..rows.unit.len()).any(|k| rows.unit[k] == rows.unit[i] && rows.time[k] == 1)
            {
                x.push(rows.x[j * rows.unit.len() + i]);
            }
        }
    }
    let data = TwoPeriodData::panel(&treated, &change)
        .weights(CaseWeights::new(&weight).expect("weights"))
        .covariates(MatRef::from_column_major_slice(&x, n, 2))
        .build()
        .expect("data");
    let direct = TwoPeriod::new()
        .estimator(TwoPeriodEstimator::DoublyRobust)
        .fit_data(&data)
        .expect("fit");
    assert_eq!(got.estimate.to_bits(), direct.effect().estimate.to_bits());
    assert_eq!(got.se_unclustered, direct.effect().se);
    let clusters = Clusters::from_labels_first_seen(&cluster).expect("clusters");
    let se = did_standard_error(direct.influence().column(0), &clusters).expect("se");
    assert_eq!(got.se, se);
    assert_eq!(got.n_clusters, clusters.count());
    assert_eq!(got.influence.column(0), direct.influence().column(0));
    assert_eq!(got.covariates, [0, 1]);
}

#[test]
fn an_event_time_with_too_few_treated_is_skipped() {
    let rows = long();
    let fit = FixedBaseline::new(-1)
        .min_treated(12)
        .event_times([0_i64, 2])
        .fit_data(&panel(&rows, false))
        .expect("fit");
    // 14 treated units at event time 0, 11 at event time 2.
    assert_eq!(fit.contrasts()[0].n_treated, 14);
    assert!(fit.contrasts()[0].result.is_ok());
    assert_eq!(fit.contrasts()[1].n_treated, 11);
    assert!(matches!(
        fit.contrasts()[1].result,
        Err(ContrastSkip::TooFew)
    ));
    let curve = fit.curve().expect("curve").expect("one event time");
    assert_eq!(curve.event_times(), [0]);
    assert_eq!(curve.treated(), [14]);
}

/// The screen drops a covariate constant within an arm of the sample.
#[test]
fn the_screen_keeps_covariates_that_vary_in_both_arms() {
    let treated = [true, true, true, false, false, false];
    let x = [
        0.1, 0.4, 0.2, 0.9, 0.3, 0.5, // varies in both
        1.0, 1.0, 1.0, 0.0, 1.0, 0.0, // constant among the treated
        -0.0, 0.0, 2.0, 1.0, 1.0, 3.0, // -0 is 0, still varies in both
    ];
    let kept =
        varying_in_each_arm(&treated, MatRef::from_column_major_slice(&x, 6, 3)).expect("screen");
    assert_eq!(kept, [0, 2]);

    let rows = long();
    let screened = FixedBaseline::new(-1)
        .screen(CovariateScreen::ArmVariation { tolerance: 1e-8 })
        .event_times([0_i64])
        .fit_data(&panel(&rows, true))
        .expect("fit");
    assert_eq!(
        screened.contrasts()[0]
            .result
            .as_ref()
            .expect("estimated")
            .covariates,
        [0, 1]
    );
}

/// The covariates with a column that is the intercept less another: the
/// screen keeps the first of the dependent pair.
#[test]
fn the_screen_drops_a_column_dependent_on_the_intercept() {
    let mut rows = long();
    let n = rows.unit.len();
    let complement: Vec<f64> = rows.x[n..].iter().map(|b| 1.0 - b).collect();
    rows.x.extend(complement);
    let data = BaselinePanel::builder(&rows.unit, &rows.time, &rows.treated, &rows.y)
        .clusters(&rows.cluster)
        .covariates(MatRef::from_column_major_slice(&rows.x, n, 3))
        .build()
        .expect("panel");
    let fit = FixedBaseline::new(-1)
        .screen(CovariateScreen::ArmVariation { tolerance: 1e-8 })
        .event_times([1_i64])
        .fit_data(&data)
        .expect("fit");
    let contrast = fit.contrasts()[0].result.as_ref().expect("estimated");
    assert_eq!(contrast.covariates, [0, 1]);
    assert_eq!(contrast.columns_dropped, 0);
}

#[test]
fn a_unit_with_two_rows_at_one_event_time_is_refused() {
    let unit = [1_u64, 1, 2];
    let time = [0_i64, 0, 0];
    let treated = [true, true, false];
    let y = [1.0, 2.0, 3.0];
    assert!(
        BaselinePanel::builder(&unit, &time, &treated, &y)
            .build()
            .is_err()
    );
}

/// Without clusters each unit is its own, and the curve's influence function
/// covers the units observed at the baseline.
#[test]
fn without_clusters_each_unit_is_a_cluster() {
    let rows = long();
    let data = BaselinePanel::builder(&rows.unit, &rows.time, &rows.treated, &rows.y)
        .build()
        .expect("panel");
    let fit = FixedBaseline::new(-1)
        .event_times([0_i64, 1, 2])
        .fit_data(&data)
        .expect("fit");
    let curve = fit.curve().expect("curve").expect("estimated");
    assert!(curve.clusters().is_none());
    assert_eq!(curve.influence().n_units(), 40);
    same_standard_errors(&fit);
}

/// The curve over the union of the samples gives each contrast its own
/// standard error, to rounding: each contrast's influence function is
/// centred in its own sample and zero outside it.
#[track_caller]
fn same_standard_errors(fit: &FixedBaselineFit) {
    let curve = fit.curve().expect("curve").expect("estimated");
    let standard_errors = curve.standard_errors().expect("standard errors");
    let estimated = fit
        .contrasts()
        .iter()
        .filter_map(|c| c.result.as_ref().ok());
    for (se, contrast) in standard_errors.iter().zip(estimated) {
        let (got, want) = (se.expect("se"), contrast.se.expect("se"));
        assert!(
            (got - want).abs() <= 16.0 * f64::EPSILON * want,
            "{got} against {want}"
        );
    }
}

#[test]
fn the_curve_keeps_each_contrast_s_standard_error() {
    let rows = long();
    let fit = FixedBaseline::new(-1)
        .min_treated(12)
        .event_times([-2_i64, 0, 1, 2])
        .fit_data(&panel(&rows, true))
        .expect("fit");
    let curve = fit.curve().expect("curve").expect("estimated");
    assert!(curve.clusters().is_some());
    same_standard_errors(&fit);
}

/// Fitting outcomes together gives the bits of fitting them apart, with each
/// event time's own units, at 2 fewer than at the others.
#[test]
fn outcomes_fitted_together_equal_their_own_fits() {
    let mut rows = long();
    let first = rows.y.clone();
    let second: Vec<f64> = first.iter().map(|y| y * y).collect();
    for estimator in [
        TwoPeriodEstimator::DoublyRobust,
        TwoPeriodEstimator::OutcomeRegression,
    ] {
        for screen in [
            CovariateScreen::All,
            CovariateScreen::ArmVariation { tolerance: 1e-8 },
        ] {
            let spec = FixedBaseline::new(-1)
                .estimator(TwoPeriod::new().estimator(estimator))
                .screen(screen)
                .event_times([-2_i64, 0, 1, 2]);
            let mut apart = Vec::new();
            for outcome in [&first, &second] {
                rows.y.clone_from(outcome);
                let fit = spec.fit_data(&panel(&rows, true)).expect("fit");
                assert!(fit.contrasts().iter().all(|c| c.result.is_ok()));
                apart.push(format!("{fit:?}"));
            }
            let together: Vec<String> = spec
                .fit_data_outcomes(&panel(&rows, true), &[&first, &second])
                .expect("fits")
                .iter()
                .map(|fit| format!("{fit:?}"))
                .collect();
            assert_eq!(together, apart);
        }
    }
}

/// The columns by name give the bits of the slices, for one outcome and for
/// several, and an event time that the data lack is a skipped contrast.
#[test]
fn the_columns_by_name_give_the_fit_of_the_slices() {
    let rows = long();
    let n = rows.unit.len();
    let squares: Vec<f64> = rows.y.iter().map(|y| y * y).collect();
    let table = Table::builder()
        .col("id", rows.unit.clone())
        .col("since", rows.time.clone())
        .col("exposed", rows.treated.clone())
        .col("wage", rows.y.clone())
        .col("wage2", squares.clone())
        .col("w", rows.weight.clone())
        .col("family", rows.cluster.clone())
        .col("a", rows.x[..n].to_vec())
        .col("b", rows.x[n..].to_vec())
        .build()
        .expect("table");
    let spec = FixedBaseline::new(-1)
        .id("id")
        .event_time("since")
        .treated("exposed")
        .outcome("wage")
        .terms(["a", "b"])
        .weights(Weights::prior("w"))
        .cluster("family")
        .event_times([-2_i64, 0, 1, 2, 7]);
    let sliced = spec
        .fit_data_outcomes(&panel(&rows, true), &[&rows.y, &squares])
        .expect("fits");
    let named = spec.fit_outcomes(&table, &["wage", "wage2"]).expect("fits");
    assert_eq!(format!("{named:?}"), format!("{sliced:?}"));
    let one = spec.fit(&table).expect("fit");
    assert_eq!(format!("{one:?}"), format!("{:?}", sliced[0]));

    let out = one.to_table();
    assert_eq!(out.n_rows(), 5);
    assert_eq!(out.i64("event_time").expect("column").get(4), Some(7));
    assert_eq!(out.f64("estimate").expect("column").get(4), None);
    assert_eq!(out.u64("n_treated").expect("column").get(4), Some(0));
    assert!(out.text("skipped").expect("column").get(4).is_some());
    assert_eq!(out.text("skipped").expect("column").get(0), None);
}
