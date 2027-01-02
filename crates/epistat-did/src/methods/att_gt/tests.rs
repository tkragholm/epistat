use epistat_core::{
    Bootstrap, CellFailure, Classify, Concept, InputError, OpenProbability, PropensityRule, Seed,
};
use epistat_linalg::MatRef;

use super::*;
use crate::methods::staggered::StaggeredPanel;

/// Panel columns pushed row by row, in unit and then period order.
#[derive(Default)]
struct Data {
    unit: Vec<u32>,
    period: Vec<i64>,
    cohort: Vec<Option<i64>>,
    outcome: Vec<f64>,
    weight: Vec<f64>,
    /// Column-major, `n_covariates` columns.
    covariates: Vec<Vec<f64>>,
    cluster: Vec<u32>,
    matched: Vec<Option<i64>>,
}

impl Data {
    fn push(&mut self, unit: u32, cohort: Option<i64>, period: i64, outcome: f64, x: &[f64]) {
        self.unit.push(unit);
        self.period.push(period);
        self.cohort.push(cohort);
        self.outcome.push(outcome);
        self.weight.push(1.0);
        self.covariates.resize_with(x.len(), Vec::new);
        for (column, &value) in self.covariates.iter_mut().zip(x) {
            column.push(value);
        }
        self.cluster.push(unit);
        self.matched.push(None);
    }

    /// The fit of the panel, with the covariates, the clusters and the
    /// matched cohorts as asked.
    fn fit(&self, clusters: bool, options: &AttGt) -> Result<AttGtFit, Error> {
        self.fit_design(Design::Panel, clusters, options)
    }

    /// The fit of the rows as a panel or as repeated cross-sections.
    fn fit_design(
        &self,
        design: Design,
        clusters: bool,
        options: &AttGt,
    ) -> Result<AttGtFit, Error> {
        let flat: Vec<f64> = self.covariates.concat();
        let n = self.unit.len();
        let builder = match design {
            Design::Panel => {
                StaggeredPanel::builder(&self.unit, &self.period, &self.cohort, &self.outcome)
            }
            _ => StaggeredPanel::cross_sections(&self.period, &self.cohort, &self.outcome),
        };
        let builder =
            builder.weights(epistat_core::CaseWeights::new(&self.weight).expect("weights"));
        let builder = if self.covariates.is_empty() {
            builder
        } else {
            builder.covariates(MatRef::from_column_major_slice(
                &flat,
                n,
                self.covariates.len(),
            ))
        };
        let builder = if clusters {
            builder.cluster(&self.cluster)
        } else {
            builder
        };
        let builder = if self.matched.iter().any(Option::is_some) {
            builder.comparison_cohort(&self.matched)
        } else {
            builder
        };
        options.fit_data(&builder.build()?).map_err(Error::from)
    }
}

fn universal() -> AttGt {
    AttGt::new(Comparison::NeverTreated)
        .cells(CellFailure::Skip)
        .base_period(BasePeriod::Universal)
}

fn att(fit: &AttGtFit, group: i64, time: i64) -> f64 {
    fit.cells()
        .iter()
        .find(|cell| cell.group == group && cell.time == time)
        .and_then(|cell| cell.estimate)
        .map(|estimate| estimate.estimate)
        .expect("an estimated cell")
}

/// Thirty units over periods 1 to 4: ten first treated in period 2 with an
/// effect of 2, ten in period 3 with an effect of 1, ten never treated. The
/// outcome is linear in the covariate and the period, so the doubly robust
/// estimate is exact up to rounding; `noise` adds a deterministic wobble that
/// gives the influence functions a spread.
fn staggered(noise: f64) -> Data {
    let mut data = Data::default();
    for unit in 0..30_u32 {
        let cohort = match unit / 10 {
            0 => Some(2),
            1 => Some(3),
            _ => None,
        };
        let x = f64::from(unit % 3);
        for period in 1..=4_i64 {
            let effect = match cohort {
                Some(g) if period >= g => (4 - g) as f64,
                _ => 0.0,
            };
            let wobble = noise * ((i64::from(unit) * 7 + period * 3) % 5 - 2) as f64;
            let y = f64::from(unit % 5) + 0.5 * period as f64 + 0.25 * x + effect + wobble;
            data.push(unit, cohort, period, y, &[x]);
        }
    }
    data
}

/// The exact data: sums of about thirty terms of size ten round to within a
/// few times 1e-14, so 1e-10 leaves a wide margin.
const EXACT: f64 = 1e-10;

#[test]
fn a_constant_effect_is_recovered_cell_by_cell() {
    let fit = staggered(0.0).fit(false, &universal()).unwrap();
    // Universal base: cohort 2 against period 1, cohort 3 against period 2.
    let cells: Vec<(i64, i64, i64)> = fit
        .cells()
        .iter()
        .map(|cell| (cell.group, cell.time, cell.base))
        .collect();
    assert_eq!(
        cells,
        [
            (2, 2, 1),
            (2, 3, 1),
            (2, 4, 1),
            (3, 1, 2),
            (3, 3, 2),
            (3, 4, 2)
        ]
    );
    for (group, time, want) in [
        (2, 2, 2.0),
        (2, 3, 2.0),
        (2, 4, 2.0),
        (3, 1, 0.0),
        (3, 3, 1.0),
    ] {
        assert!((att(&fit, group, time) - want).abs() < EXACT);
    }
    let influence = fit.influence().unwrap();
    assert_eq!((influence.n_units(), influence.n_columns()), (30, 6));
    assert_eq!(
        influence.rule(),
        epistat_inference::ClusterRule::NoSmallSample
    );
    assert_eq!(fit.sample().units, (0..30).collect::<Vec<u32>>());
    let cell = &fit.cells()[0];
    assert_eq!(
        (cell.n_treated, cell.n_control, cell.event_time),
        (10, 10, 0)
    );
    assert!(cell.overlap.is_some_and(|o| o.max_propensity.is_some()));
}

#[test]
fn the_four_summaries_weight_the_cells_as_aggte() {
    let fit = staggered(0.0).fit(false, &universal()).unwrap();
    let run = |aggregation, weights| {
        fit.aggregate(
            &Aggregation::new(AggteType::Group)
                .kind(aggregation)
                .cell_weights(weights),
        )
        .unwrap()
    };
    let close = |a: f64, b: f64| (a - b).abs() < EXACT;
    let keyed = |result: &Aggte| -> Vec<(i64, f64)> {
        result
            .points()
            .iter()
            .map(|p| (p.key, p.estimate.estimate))
            .collect()
    };
    let overall = |result: &Aggte| result.overall.unwrap().estimate.estimate;

    // Equal cohort shares: event times 0 and 1 average both cohorts.
    let dynamic = run(AggteType::Dynamic, CellWeights::Estimated);
    let want = [(-2, 0.0), (0, 1.5), (1, 1.5), (2, 2.0)];
    for ((key, value), (want_key, want_value)) in keyed(&dynamic).into_iter().zip(want) {
        assert_eq!(key, want_key);
        assert!(close(value, want_value));
    }
    assert!(close(overall(&dynamic), 5.0 / 3.0));
    assert_eq!(dynamic.influence().n_columns(), 5);

    let group = run(AggteType::Group, CellWeights::Estimated);
    assert!(close(keyed(&group)[0].1, 2.0) && close(keyed(&group)[1].1, 1.0));
    assert!(close(overall(&group), 1.5));
    let calendar = run(AggteType::Calendar, CellWeights::Estimated);
    assert!(close(overall(&calendar), 5.0 / 3.0));
    let simple = run(AggteType::Simple, CellWeights::Estimated);
    assert_eq!(simple.points(), []);
    assert!(close(overall(&simple), 1.6));
    assert_eq!(simple.overall.unwrap().n_cells, 5);

    // The fixed weights count every post-treatment cell's total weight, and
    // only the simple summary has an overall effect.
    let cell_weight = fit.cells()[0].total_weight;
    for weights in [
        CellWeights::Equal,
        CellWeights::TreatedCount,
        CellWeights::TotalWeight,
    ] {
        let group = run(AggteType::Group, weights);
        assert!(group.overall.is_none());
        assert_eq!(group.points()[0].n_cells, 3);
        assert_eq!(
            group.points()[0].total_weight.to_bits(),
            (3.0 * cell_weight).to_bits()
        );
        let simple = run(AggteType::Simple, weights);
        assert_eq!(
            simple.overall.unwrap().total_weight.to_bits(),
            (5.0 * cell_weight).to_bits()
        );
        // Every cell of an event time, the pre-treatment one included.
        assert_eq!(run(AggteType::Dynamic, weights).points().len(), 4);
    }
}

#[test]
fn a_combination_of_points_has_the_standard_error_of_its_influence() {
    let fit = staggered(0.3).fit(true, &universal()).unwrap();
    let dynamic = fit
        .aggregate(&Aggregation::new(AggteType::Group).kind(AggteType::Dynamic))
        .unwrap();
    let alone = dynamic.combine(&[(0, 1.0)]).unwrap();
    let point = dynamic.point(0).unwrap().estimate;
    assert_eq!(alone.estimate.to_bits(), point.estimate.to_bits());
    assert_eq!(alone.se, point.se);
    let window = dynamic.combine(&[(1, 0.5), (2, 0.5)]).unwrap();
    let mean = 0.5 * dynamic.point(1).unwrap().estimate.estimate
        + 0.5 * dynamic.point(2).unwrap().estimate.estimate;
    assert_eq!(window.estimate.to_bits(), mean.to_bits());
    assert!(matches!(
        dynamic.combine(&[(7, 1.0)]),
        Err(Error::Input(InputError::Domain { what: "key", .. }))
    ));

    // The event study's covariance has the points' variances on its diagonal.
    let study = dynamic.event_study().unwrap();
    assert_eq!(study.relative_periods(), [-2, 0, 1, 2]);
    assert_eq!(study.reference(), -1);
    for (j, point) in dynamic.points().iter().enumerate() {
        let variance = study.covariance().get(j, j).unwrap();
        assert_eq!(Some(variance.sqrt()), point.estimate.se);
    }
    let varying = staggered(0.3)
        .fit(
            true,
            &AttGt::new(Comparison::NeverTreated).cells(CellFailure::Skip),
        )
        .unwrap();
    assert!(matches!(
        varying.event_study(&Aggregation::dynamic()),
        Err(Error::Unsupported { .. })
    ));
}

#[test]
fn a_point_counts_each_cohort_with_its_largest_cell() {
    let cell = |group, time, treated_n, control_n| aggte::Cell {
        group,
        time,
        event_time: time - group,
        att: 0.0,
        treated_n,
        control_n,
        total_weight: 0.0,
    };
    let cells = [cell(3, 4, 5, 40), cell(4, 5, 7, 30), cell(4, 6, 6, 32)];
    let counts = UnitCounts::of(&cells, &[0, 1, 2]);
    assert_eq!(counts.treated, 12);
    assert_eq!((counts.control_shared, counts.control_summed), (40, 72));
}

/// The event curve of a dynamic summary has the summary's estimates and
/// standard errors, from one influence value per cluster.
#[test]
fn the_curve_of_a_dynamic_summary_has_its_points() {
    let mut data = staggered(0.4);
    for cluster in &mut data.cluster {
        *cluster /= 3;
    }
    let fit = data.fit(true, &universal()).expect("fit");
    for weights in [CellWeights::Estimated, CellWeights::TotalWeight] {
        let summary = fit
            .aggregate(&Aggregation::dynamic().cell_weights(weights))
            .expect("summary");
        let curve = summary.curve().expect("curve").expect("points");
        let mut distinct = data.cluster.clone();
        distinct.dedup();
        assert_eq!(curve.influence().n_units(), distinct.len());
        let points: Vec<&AggtePoint> = summary
            .points()
            .iter()
            .filter(|point| point.estimate.se.is_some_and(|se| se > 0.0))
            .collect();
        assert_eq!(curve.event_times().len(), points.len());
        let errors = curve.standard_errors().expect("errors");
        for (j, point) in points.iter().enumerate() {
            assert_eq!(curve.event_times()[j], point.key);
            assert_eq!(curve.estimates()[j], point.estimate.estimate);
            assert_eq!(curve.treated()[j], point.units.treated as u64);
            let (got, want) = (errors[j].expect("se"), point.estimate.se.expect("se"));
            assert!((got - want).abs() < 1e-14 * want, "{got} {want}");
        }
    }
    let group = fit.aggregate(&Aggregation::group()).expect("summary");
    assert!(matches!(group.curve(), Err(Error::Unsupported { .. })));
}

#[test]
fn singleton_clusters_reproduce_the_cells_own_standard_errors() {
    let data = staggered(0.3);
    let plain = data.fit(false, &universal()).unwrap();
    let clustered = data.fit(true, &universal()).unwrap();
    for (a, b) in plain.cells().iter().zip(clustered.cells()) {
        let (a, b) = (
            a.estimate.unwrap().se.unwrap(),
            b.estimate.unwrap().se.unwrap(),
        );
        // `sqrt(sum psi^2) / n` against the centred sum of the same thirty
        // values, whose mean is zero up to rounding: each sum carries at most
        // 30 roundings of relative size 2^-53, about 4e-15.
        assert!((a - b).abs() <= 1e-12 * a, "{a} against {b}");
    }
    assert_eq!(
        clustered.clusters(),
        Some(&(0..30).collect::<Vec<u32>>()[..])
    );
}

#[test]
fn the_bands_and_the_pretest_read_the_estimated_cells() {
    let fit = staggered(0.3).fit(false, &universal()).unwrap();
    let bands = fit
        .bands(Level::default(), Bootstrap::new(199, Seed(20_261_127)))
        .unwrap();
    assert_eq!(bands.cells.len(), 6);
    assert!(bands.critical_value.is_finite() && bands.critical_value > 0.0);
    for band in &bands.cells {
        let estimate = band.estimate;
        assert!(estimate.lower().unwrap() <= estimate.estimate);
        assert!(estimate.estimate <= estimate.upper().unwrap());
        assert!(estimate.interval.unwrap().coverage.is_simultaneous());
        assert_eq!(estimate.p_value, None);
    }
    let test = fit.pretest().unwrap();
    assert_eq!((test.df(), test.cells()), (1, &[(3, 1)][..]));
    assert!(test.p_value() > 0.0 && test.p_value() <= 1.0);
}

#[test]
fn without_the_influence_function_the_aggregations_refuse() {
    let options = universal().keep_influence(false);
    let fit = staggered(0.3).fit(true, &options).unwrap();
    assert!(fit.influence().is_none());
    assert!(fit.cells().iter().all(|cell| cell.estimate.is_some()));
    let kept = staggered(0.3).fit(true, &universal()).unwrap();
    assert_eq!(fit.cells(), kept.cells());
    let tidy = |fit: &AttGtFit| epistat_core::Tidy::tidy(fit).unwrap();
    let (table, full) = (tidy(&fit), tidy(&kept));
    assert_eq!(table.to_table().n_rows(), fit.cells().len());
    for (row, whole) in table.rows().iter().zip(full.rows()) {
        assert_eq!(row.estimate, whole.estimate);
        let (se, whole) = (row.std_error.unwrap(), whole.std_error.unwrap());
        assert!((se - whole).abs() <= 1e-15 * whole);
    }
    assert_eq!(
        fit.aggregate(&Aggregation::new(AggteType::Group))
            .unwrap_err(),
        Error::NoInfluence
    );
    assert_eq!(fit.pretest().unwrap_err(), Error::NoInfluence);
    assert_eq!(
        fit.bands(Level::default(), Bootstrap::new(9, Seed(1)))
            .unwrap_err(),
        Error::NoInfluence
    );
    assert_eq!(
        fit.pretest().unwrap_err().code(),
        epistat_core::Concept::UnsupportedCombination
    );
}

/// Every unit is eventually treated (cohorts 2, 3 and 4). `did` then drops the
/// periods from the last cohort's start on and lets that cohort serve as the
/// not-yet-treated comparison without cells of its own, so four cells remain:
/// (2, 2), (2, 3), (3, 1) and (3, 3). A not-yet-treated comparator must be
/// untreated at the later of a cell's two periods.
#[test]
fn not_yet_treated_comparators_on_a_repeated_cross_section() {
    let mut data = Data::default();
    let mut unit = 0;
    for _ in 0..40 {
        for period in 1..=4_i64 {
            for x in [0.0, 1.0] {
                let base = 0.4 * x + 10.0 + period as f64;
                for (cohort, effect) in [(2, 2.0), (3, 1.0), (4, 0.0)] {
                    let y = base + if period >= cohort { effect } else { 0.0 };
                    data.push(unit, Some(cohort), period, y, &[x]);
                    unit += 1;
                }
            }
        }
    }
    let fit = data
        .fit_design(
            Design::RepeatedCrossSection,
            false,
            &universal().comparison(Comparison::NotYetTreated),
        )
        .unwrap();
    let cells: Vec<(i64, i64)> = fit.cells().iter().map(|c| (c.group, c.time)).collect();
    assert_eq!(cells, [(2, 2), (2, 3), (3, 1), (3, 3)]);
    for (group, time, want) in [(2, 2, 2.0), (2, 3, 2.0), (3, 1, 0.0), (3, 3, 1.0)] {
        assert!((att(&fit, group, time) - want).abs() < EXACT);
    }
    let sample = fit.sample();
    assert_eq!(sample.last_cohort_as_comparison, Some(4));
    assert_eq!(sample.dropped_late_rows, 40 * 2 * 3);
    // On a repeated cross-section the positions are rows.
    assert_eq!(sample.units.len(), 40 * 3 * 2 * 3);
}

/// Eight units treated at period 2 and eight never treated, over periods 1
/// to 3, with the treated units unobserved at period 3. The cell `(2, 3)`
/// has no treated unit: it is reported with its reason, and refused when
/// failed cells are not skipped.
#[test]
fn a_cell_without_treated_units_is_reported_or_refused() {
    let mut data = Data::default();
    for unit in 0..16_u32 {
        let cohort = (unit < 8).then_some(2);
        for period in 1..=3_i64 {
            if cohort.is_some() && period == 3 {
                continue;
            }
            let effect = if cohort.is_some() && period >= 2 {
                5.0
            } else {
                0.0
            };
            let y = 10.0 + period as f64 + f64::from(unit % 4) * 0.5 + effect;
            data.push(unit, cohort, period, y, &[]);
        }
    }
    let options = AttGt::new(Comparison::NeverTreated)
        .cells(CellFailure::Skip)
        .unbalanced(UnbalancedPanel::PerCell);
    let fit = data.fit(false, &options).unwrap();
    let cells: Vec<_> = fit
        .cells()
        .iter()
        .map(|c| (c.group, c.time, c.base, c.skipped))
        .collect();
    assert_eq!(
        cells,
        [(2, 2, 1, None), (2, 3, 1, Some(SkipReason::NoTreated))]
    );
    assert_eq!(fit.influence().unwrap().n_columns(), 1);
    let strict = options.clone().cells(CellFailure::Error);
    let Error::Refused(refusal) = data.fit(false, &strict).unwrap_err() else {
        panic!("a failed cell is refused");
    };
    assert_eq!(refusal.concern(), epistat_core::Concern::CellFailure);
    let skipped = refusal.diagnostics().skipped();
    assert_eq!(skipped.len(), 1);
    assert_eq!(
        (
            skipped[0].key.as_str(),
            skipped[0].concept,
            skipped[0].reason.as_str()
        ),
        ("cohort(2):period(3)", Concept::Empty, "no_treated")
    );
}

/// Twenty units treated at period 2 and twenty never treated over periods 1
/// to 4, one continuous covariate, and a rare indicator held by one treated
/// unit and one comparator, the comparator observed at periods 1 and 2 only.
/// In cells (2, 3) and (2, 4) no comparator holds the indicator, so the cell
/// is fitted without it, to the last bit as without the column.
#[test]
fn a_covariate_no_comparator_in_the_cell_holds_is_dropped_for_that_cell() {
    let panel = |with_indicator: bool| {
        let mut data = Data::default();
        for unit in 0..40_u32 {
            let cohort = (unit < 20).then_some(2);
            let holder = unit == 1 || unit == 21;
            let x = f64::from(unit % 7) * 0.3 - 1.0;
            for period in 1..=4_i64 {
                if unit == 21 && period > 2 {
                    continue;
                }
                let effect = if cohort.is_some() && period >= 2 {
                    3.0
                } else {
                    0.0
                };
                let y = 5.0 + period as f64 * 0.5 + 1.2 * x + f64::from(unit % 3) * 0.25 + effect;
                let row = [x, f64::from(u8::from(holder))];
                data.push(
                    unit,
                    cohort,
                    period,
                    y,
                    &row[..=usize::from(with_indicator)],
                );
            }
        }
        data
    };
    // The indicator separates the arms in the cells it is dropped from, which
    // `did`'s overlap check would refuse; the test is of the pruning.
    let options = AttGt::new(Comparison::NeverTreated)
        .cells(CellFailure::Skip)
        .unbalanced(UnbalancedPanel::PerCell)
        .poor_overlap(PoorOverlap::Accept);
    let full = panel(true).fit(false, &options).unwrap();
    let reduced = panel(false).fit(false, &options).unwrap();
    let estimated: Vec<_> = full
        .cells()
        .iter()
        .filter(|c| c.estimate.is_some())
        .map(|c| (c.group, c.time, c.columns_dropped))
        .collect();
    assert_eq!(estimated, [(2, 2, 0), (2, 3, 1), (2, 4, 1)]);
    let both = full.cells().iter().zip(reduced.cells());
    for (with, without) in both.filter(|(c, _)| c.columns_dropped > 0) {
        assert_eq!(with.estimate, without.estimate);
    }
    // The cell that kept the indicator is a different fit.
    assert_ne!(full.cells()[0].estimate, reduced.cells()[0].estimate);

    // The overlap check refuses those cells on every covariate, and none on
    // the covariates their fits keep.
    let checked = |overlap_design| {
        let options = options
            .clone()
            .poor_overlap(PoorOverlap::Error)
            .overlap_design(overlap_design);
        panel(true).fit(false, &options).unwrap()
    };
    let every = checked(OverlapDesign::Full);
    let skipped: Vec<_> = every.cells().iter().map(|c| c.skipped).collect();
    let poor = Some(SkipReason::PoorOverlap);
    assert_eq!(skipped, [None, poor, poor]);
    let fitted = checked(OverlapDesign::Fitted);
    for (cell, unchecked) in fitted.cells().iter().zip(full.cells()) {
        assert_eq!(cell.estimate, unchecked.estimate);
    }
    for (cell, without) in fitted.cells().iter().zip(reduced.cells()).skip(1) {
        assert_eq!(cell.overlap, without.overlap);
    }
}

/// The covariates of a cell are those of the earlier of its two periods, as in
/// `did`: what happens to them later, perhaps because of the treatment, does
/// not enter. Under a universal base no cell here has both its periods after 2.
#[test]
fn covariates_measured_after_the_base_period_do_not_enter() {
    let fit = |moved: &[i64]| {
        let mut data = staggered(0.3);
        let rows = data.period.iter().zip(&data.unit);
        for (x, (period, &unit)) in data.covariates[0].iter_mut().zip(rows) {
            if moved.contains(period) {
                *x += f64::from(unit % 4);
            }
        }
        data.fit(false, &universal()).unwrap()
    };
    let estimates = |fit: &AttGtFit| -> Vec<_> { fit.cells().iter().map(|c| c.estimate).collect() };
    let plain = estimates(&fit(&[]));
    assert!(plain.iter().flatten().count() >= 4);
    assert_eq!(estimates(&fit(&[3, 4])), plain);
    assert_ne!(estimates(&fit(&[1, 2])), plain);
}

/// Three matched sets, indexed at periods 3, 4 and 5, each with treated units
/// and their own never-treated comparators, observed from two periods before
/// the index to three after. Every unit of a set follows the set's own
/// trend, and the treated gain 1 from their index on. Within a set the
/// trends cancel, so $\mathrm{ATT}(g,t)$ is 1 after the index and 0 before it; pooling
/// every comparator mixes three trends and reports something else.
#[test]
fn matched_comparators_recover_the_effect_where_the_pool_reports_the_trends() {
    let mut data = Data::default();
    let mut unit = 0_u32;
    for index in 3..=5_i64 {
        let slope = index as f64;
        for member in 0..8 {
            for treated in [true, false] {
                let x = f64::from(member % 3);
                for period in (index - 2)..=(index + 3) {
                    let effect = if treated && period >= index { 1.0 } else { 0.0 };
                    let y = 2.0 * x + slope * period as f64 + effect;
                    data.push(unit, treated.then_some(index), period, y, &[x]);
                    *data.matched.last_mut().unwrap() = (!treated).then_some(index);
                }
                unit += 1;
            }
        }
    }
    let options = |comparison_group| {
        universal()
            .comparison(comparison_group)
            .unbalanced(UnbalancedPanel::PerCell)
    };
    let matched = data
        .fit(false, &options(Comparison::MatchedNeverTreated))
        .unwrap();
    assert!(
        matched
            .cells()
            .iter()
            .all(|c| c.skipped.is_none_or(|r| r == SkipReason::NoTreated))
    );
    let estimated: Vec<_> = matched
        .cells()
        .iter()
        .filter(|c| c.estimate.is_some())
        .collect();
    assert_eq!(estimated.len(), 15);
    for cell in estimated {
        let want = if cell.time >= cell.group { 1.0 } else { 0.0 };
        assert!((cell.estimate.unwrap().estimate - want).abs() < 1e-9);
        // Eight comparators per cell: the set's own and nobody else's.
        assert_eq!(cell.n_control, 8);
    }
    let pooled = data.fit(false, &options(Comparison::NeverTreated)).unwrap();
    assert!(pooled.cells().iter().any(|cell| {
        cell.estimate.is_some_and(|e| {
            let want = if cell.time >= cell.group { 1.0 } else { 0.0 };
            (e.estimate - want).abs() > 0.1
        })
    }));
}

/// Forty units over periods 1 to 4, half first treated in period 3 with an
/// effect of 2. The efficient estimator combines both pre-treatment
/// baselines with weights that sum to one.
#[test]
fn the_efficient_estimator_combines_every_baseline() {
    let mut data = Data::default();
    for unit in 0..40_u32 {
        let cohort = (unit < 20).then_some(3);
        for period in 1..=4_i64 {
            let effect = if unit < 20 && period >= 3 { 2.0 } else { 0.0 };
            data.push(
                unit,
                cohort,
                period,
                f64::from(unit) + period as f64 + effect,
                &[],
            );
        }
    }
    let options = AttGt::new(Comparison::NeverTreated)
        .cells(CellFailure::Skip)
        .estimator(CellEstimator::Efficient);
    let fit = data.fit(false, &options).unwrap();
    let cell = fit.cells().iter().find(|c| c.time == 4).unwrap();
    assert!((cell.estimate.unwrap().estimate - 2.0).abs() < EXACT);
    let weights = cell.efficient.as_ref().unwrap();
    let sum: f64 = weights.baselines.iter().map(|b| b.weight).sum();
    assert!((sum - 1.0).abs() < EXACT);
    assert_eq!(weights.baselines.len(), 2);
    assert_eq!(
        (
            weights.baselines[0].n_treated,
            weights.baselines[0].n_control
        ),
        (20, 20)
    );
    assert_eq!(weights.covariance.dim(), 2);
    assert_eq!(weights.precision_solution.len(), 2);
    // Its cells aggregate as any other.
    let dynamic = fit
        .aggregate(&Aggregation::new(AggteType::Group).kind(AggteType::Dynamic))
        .unwrap();
    assert!((dynamic.overall.unwrap().estimate.estimate - 2.0).abs() < EXACT);

    let covariates = Data {
        covariates: vec![vec![0.0; data.unit.len()]],
        ..data
    };
    assert!(matches!(
        covariates.fit(false, &options),
        Err(Error::Unsupported { .. })
    ));
}

/// Every treated unit at 10 and every comparator at 20, plus the effect: the
/// baselines' influence functions are all zero, and the weights are equal.
#[test]
fn the_efficient_estimator_weights_degenerate_baselines_equally() {
    let mut data = Data::default();
    for unit in 0..12_u32 {
        let cohort = (unit < 6).then_some(3);
        for period in 1..=4_i64 {
            let level = if unit < 6 { 10.0 } else { 20.0 };
            let effect = if unit < 6 && period >= 3 { 3.0 } else { 0.0 };
            data.push(unit, cohort, period, level + effect, &[]);
        }
    }
    let options = AttGt::new(Comparison::NeverTreated)
        .cells(CellFailure::Skip)
        .estimator(CellEstimator::Efficient);
    let fit = data.fit(false, &options).unwrap();
    let cell = fit.cells().iter().find(|c| c.time == 4).unwrap();
    let weights = cell.efficient.as_ref().unwrap();
    assert_eq!(weights.ridge, None);
    assert!(
        weights
            .baselines
            .iter()
            .all(|b| (b.weight - 0.5).abs() < EXACT)
    );
}

#[test]
fn invalid_input_and_options_are_refused() {
    let data = staggered(0.0);
    let mut varying = staggered(0.0);
    varying.weight[1] = 2.0;
    assert!(matches!(
        varying.fit(false, &universal()),
        Err(Error::Input(InputError::NotConstant {
            what: "weights",
            unit: 0
        }))
    ));
    // A repeated cross-section reads each row on its own.
    let mut rows = Data::default();
    for (i, (&cohort, &y)) in data.cohort.iter().zip(&data.outcome).enumerate() {
        rows.push(u32::try_from(i).unwrap(), cohort, data.period[i], y, &[]);
    }
    rows.weight[1] = 2.0;
    assert!(
        rows.fit_design(Design::RepeatedCrossSection, false, &universal())
            .is_ok()
    );
    let mut zero = staggered(0.0);
    zero.weight.iter_mut().take(4).for_each(|w| *w = 0.0);
    assert_eq!(
        zero.fit(false, &universal()).unwrap_err().code(),
        epistat_core::Concept::Domain
    );
    for options in [
        universal().anticipation(-1),
        universal().nuisance(NuisanceOptions::new().propensity_rule(
            PropensityRule::truncate_symmetric(OpenProbability::new(0.5).expect("clip")),
        )),
        universal().bootstrap(Bootstrap::new(0, Seed(1))),
    ] {
        assert_eq!(
            data.fit(false, &options).unwrap_err().code(),
            epistat_core::Concept::Domain
        );
    }
    for (clusters, options) in [
        (
            false,
            universal().estimator(CellEstimator::TraditionalDoublyRobust),
        ),
        (true, universal().bootstrap(Bootstrap::new(9, Seed(1)))),
    ] {
        assert_eq!(
            data.fit(clusters, &options).unwrap_err().code(),
            epistat_core::Concept::UnsupportedOption
        );
    }
    let fit = data.fit(false, &universal()).unwrap();
    // A uniform band without its bootstrap is refused.
    let uniform = Aggregation::new(AggteType::Group).cband(AggteBand::Uniform);
    assert_eq!(
        fit.aggregate(&uniform).unwrap_err().code(),
        epistat_core::Concept::UnsupportedOption
    );
}

#[test]
fn bad_columns_are_input_errors() {
    use epistat_testkit::{BadInput, assert_rejects_bad_input};
    let data = staggered(0.3);
    let lpop = data.covariates.concat();
    assert_rejects_bad_input("att_gt::estimate", |bad| {
        if bad == BadInput::Unsorted {
            return None;
        }
        let y = bad.column(&data.outcome);
        let x = MatRef::from_column_major_slice(&lpop, data.unit.len(), 1);
        let built = StaggeredPanel::builder(&data.unit, &data.period, &data.cohort, &y)
            .covariates(x)
            .build()
            .and_then(|panel| universal().fit_data(&panel).map_err(Error::from));
        Some(built.map(|fit| fit.cells().len()))
    });
}

/// The estimators that follow units refuse repeated cross-sections built
/// with `StaggeredPanel::cross_sections`.
#[test]
fn unit_estimators_refuse_repeated_cross_sections() {
    // The estimators that follow units refuse repeated cross-sections.
    let y = [1.0, 2.0];
    let view = StaggeredPanel::cross_sections(&[1, 2], &[None, Some(2)][..], &y)
        .build()
        .unwrap();
    assert_eq!(view.design(), Design::RepeatedCrossSection);
    assert_eq!(view.n_units(), 2);
    assert_eq!(
        crate::twfe::Twfe::new()
            .fit_data(&view)
            .map_err(Error::from)
            .unwrap_err()
            .code(),
        Concept::UnsupportedOption
    );
}

/// A uniform band marks the points simultaneous without p-values and
/// leaves the overall summary pointwise; a bootstrap alone stays pointwise.
#[test]
fn a_uniform_band_is_simultaneous_without_p_values() {
    let fit = staggered(0.3).fit(false, &universal()).unwrap();
    let draws = Bootstrap::new(299, Seed(20_261_128));
    let dynamic = Aggregation::dynamic();
    let new = fit
        .aggregate(&dynamic.bootstrap(draws).cband(AggteBand::Uniform))
        .unwrap();
    assert!(new.uniform_band());
    for a in new.points() {
        let interval = a.estimate.interval.unwrap();
        assert_eq!(interval.coverage.critical(), Some(new.critical_value()));
        assert_eq!(a.estimate.p_value, None);
    }
    let overall = new.overall.unwrap().estimate;
    assert!(!overall.interval.unwrap().coverage.is_simultaneous());
    assert!(overall.p_value.is_some());

    let pointwise = fit.aggregate(&dynamic.bootstrap(draws)).unwrap();
    assert!(!pointwise.uniform_band());
    assert!(
        pointwise
            .points()
            .iter()
            .all(|p| p.estimate.p_value.is_some())
    );
}

/// The event study of a fit under the default varying base names the option
/// to set, before any aggregation.
#[test]
fn the_event_study_names_the_base_period_to_set() {
    let varying = staggered(0.3)
        .fit(
            false,
            &AttGt::new(Comparison::NeverTreated).cells(CellFailure::Skip),
        )
        .unwrap();
    let error = varying.event_study(&Aggregation::dynamic()).unwrap_err();
    assert!(
        error.to_string().contains("BasePeriod::Universal"),
        "{error}"
    );
    let universal = staggered(0.3).fit(false, &universal()).unwrap();
    let study = universal
        .event_study(&Aggregation::dynamic().min_e(-1))
        .unwrap();
    assert!(study.relative_periods().iter().all(|&e| e >= -1));
}

/// Sixteen units over periods 1 and 2, eight first treated at 2 and eight
/// never treated observed at period 1 only: the one cell has no comparator.
/// Whether failed cells are skipped or refused, the error names the cell
/// and why it failed.
#[test]
fn no_estimable_cell_names_each_failed_cell() {
    let mut data = Data::default();
    for unit in 0..16_u32 {
        let cohort = (unit < 8).then_some(2);
        for period in 1..=2_i64 {
            if cohort.is_none() && period == 2 {
                continue;
            }
            data.push(unit, cohort, period, f64::from(unit) + period as f64, &[]);
        }
    }
    let skip = AttGt::new(Comparison::NeverTreated)
        .cells(CellFailure::Skip)
        .small_never_treated(SmallNeverTreated::Accept)
        .unbalanced(UnbalancedPanel::PerCell);
    for options in [skip.clone(), skip.cells(CellFailure::Error)] {
        let error = data.fit(false, &options).unwrap_err();
        let Error::NoEstimableCells { failed } = &error else {
            panic!("{error:?}");
        };
        assert_eq!(
            failed,
            &[SkippedCell::new(
                "cohort(2):period(2)",
                Concept::Empty,
                "no_comparison"
            )]
        );
        assert_eq!(
            error.to_string(),
            "no ATT(g,t) cell could be estimated: cohort(2):period(2) (input.empty: no_comparison)"
        );
    }
}

/// Twenty never-treated units over periods 1 to 4 and twenty first treated
/// at 3, half of them observed at periods 1 to 3 and half at 2 to 4. No
/// treated unit is observed at period 4 and at both baselines, so the
/// efficient cell (3, 4) fails and cell (3, 3) is estimated.
#[test]
fn an_efficient_panel_cell_without_complete_units_is_skipped_or_refused() {
    let mut data = Data::default();
    for unit in 0..40_u32 {
        let cohort = (unit < 20).then_some(3);
        for period in 1..=4_i64 {
            let observed = match (cohort, unit % 2) {
                (None, _) => true,
                (Some(_), 0) => period <= 3,
                (Some(_), _) => period >= 2,
            };
            if !observed {
                continue;
            }
            let effect = if cohort.is_some() && period >= 3 {
                2.0
            } else {
                0.0
            };
            data.push(
                unit,
                cohort,
                period,
                f64::from(unit) + period as f64 + effect,
                &[],
            );
        }
    }
    let options = AttGt::new(Comparison::NeverTreated)
        .cells(CellFailure::Skip)
        .estimator(CellEstimator::Efficient);
    let fit = data.fit(false, &options).unwrap();
    let cells: Vec<_> = fit
        .cells()
        .iter()
        .map(|c| (c.group, c.time, c.skipped))
        .collect();
    assert_eq!(cells, [(3, 3, None), (3, 4, Some(SkipReason::NoTreated))]);
    assert!((att(&fit, 3, 3) - 2.0).abs() < EXACT);
    assert_eq!(fit.influence().unwrap().n_columns(), 1);
    let skipped = fit.diagnostics.skipped();
    assert_eq!(skipped.len(), 1);
    assert_eq!(skipped[0].key, "cohort(3):period(4)");

    let Error::Refused(refusal) = data
        .fit(false, &options.cells(CellFailure::Error))
        .unwrap_err()
    else {
        panic!("a failed cell is refused");
    };
    assert_eq!(refusal.concern(), epistat_core::Concern::CellFailure);
    assert_eq!(refusal.diagnostics().skipped(), skipped);
}

/// Repeated cross-sections over periods 1 to 3, twenty rows of each arm a
/// period, cohort 3 against the never treated. The covariate separates the
/// arms at periods 1 and 3 and overlaps at period 2, so of cell (3, 3) the
/// baseline pair at 1 separates and the pair at 2 is fitted. With
/// `separated_everywhere` the covariate separates the arms at every period
/// and no cell is estimated.
fn efficient_cross_sections(separated_everywhere: bool) -> Data {
    let mut data = Data::default();
    let mut row = 0_u32;
    for period in 1..=3_i64 {
        for treated in [true, false] {
            for i in 0..20_u32 {
                let spread = f64::from(i) / 20.0;
                let x = if period == 2 && !separated_everywhere {
                    spread - 0.5
                } else if treated {
                    1.0 + spread
                } else {
                    -1.0 - spread
                };
                let effect = if treated && period >= 3 { 2.0 } else { 0.0 };
                let wobble = f64::from((i * 7) % 5) * 0.1;
                let y = period as f64 + 0.5 * x + effect + wobble;
                data.push(row, treated.then_some(3), period, y, &[x]);
                row += 1;
            }
        }
    }
    data
}

#[test]
fn an_efficient_baseline_pair_that_fails_is_left_out_or_refused() {
    let options = AttGt::new(Comparison::NeverTreated)
        .cells(CellFailure::Skip)
        .estimator(CellEstimator::Efficient);
    let data = efficient_cross_sections(false);
    let fit = data
        .fit_design(Design::RepeatedCrossSection, false, &options)
        .unwrap();
    let cell = fit.cells().iter().find(|c| c.time == 3).unwrap();
    let bases: Vec<i64> = cell
        .efficient
        .as_ref()
        .unwrap()
        .baselines()
        .iter()
        .map(|b| b.base)
        .collect();
    assert_eq!(bases, [2]);
    // Cell (3, 1) would compare with period 0, which the data do not have,
    // as in `did`.
    let skipped = [
        SkippedCell::new("cohort(3):period(1)", Concept::Empty, "no_baselines"),
        SkippedCell::new(
            "cohort(3):period(1):base(0)",
            Concept::Empty,
            "no_treated_base",
        ),
        SkippedCell::new(
            "cohort(3):period(3):base(1)",
            Concept::Separation,
            "fit.separation",
        ),
    ];
    assert_eq!(fit.diagnostics.skipped(), skipped);

    let Error::Refused(refusal) = data
        .fit_design(
            Design::RepeatedCrossSection,
            false,
            &options.clone().cells(CellFailure::Error),
        )
        .unwrap_err()
    else {
        panic!("a failed baseline pair is refused");
    };
    assert_eq!(refusal.diagnostics().skipped(), skipped);

    let error = efficient_cross_sections(true)
        .fit_design(Design::RepeatedCrossSection, false, &options)
        .unwrap_err();
    let Error::NoEstimableCells { failed } = error else {
        panic!("{error:?}");
    };
    let keys: Vec<&str> = failed.iter().map(|cell| cell.key.as_str()).collect();
    assert_eq!(
        keys,
        [
            "cohort(3):period(1)",
            "cohort(3):period(2)",
            "cohort(3):period(3)",
            "cohort(3):period(1):base(0)",
            "cohort(3):period(2):base(1)",
            "cohort(3):period(3):base(1)",
            "cohort(3):period(3):base(2)",
        ]
    );
}

/// A hundred and twenty units over periods 1 to 6, first treated in period 3
/// or 5 or never, with a fixed covariate and one that some units change in
/// period 4, unequal weights, and 15 units not observed in period 2.
fn changing_covariates() -> Data {
    let mut data = Data::default();
    for unit in 0..120_u32 {
        let cohort = [Some(3), None, Some(5), None][unit as usize % 4];
        let fixed = f64::from(unit * 37 % 11);
        for period in (1..=6_i64).filter(|&t| t != 2 || unit % 8 != 1) {
            let moved = period >= 4 && unit % 5 == 0;
            let x = [fixed, f64::from(unit * 13 % 7) + f64::from(u8::from(moved))];
            let wobble = ((i64::from(unit) * 17 + period * 5) % 9) as f64;
            let effect = cohort.map_or(0.0, |g| (period - g + 1).max(0) as f64);
            data.push(
                unit,
                cohort,
                period,
                0.3 * x[0] - 0.2 * x[1] + wobble + effect,
                &x,
            );
            data.weight
                .iter_mut()
                .last()
                .into_iter()
                .for_each(|w| *w = 1.0 + f64::from(unit % 3));
            data.matched
                .iter_mut()
                .last()
                .into_iter()
                .for_each(|m| *m = [None, Some(3), None, Some(5)][unit as usize % 4]);
        }
    }
    data
}

/// The debug text of a fit, which holds every digit of its numbers.
fn digits(fit: &Result<AttGtFit, Error>) -> String {
    match fit {
        Ok(fit) => format!("{:?} {:?}", fit.cells(), fit.influence()),
        Err(error) => format!("{error:?}"),
    }
}

/// Several outcomes read by name have the cells of their own fits, and an
/// outcome that is not finite is refused by its column's name.
#[test]
fn outcomes_by_name_have_their_own_fits() {
    let n_units = 12_u32;
    let n = 48_usize;
    let wage: Vec<f64> = (0..n).map(|i| ((i * 37) % 23) as f64).collect();
    let tax: Vec<f64> = (0..n).map(|i| ((i * 11) % 17) as f64).collect();
    let mut broken = wage.clone();
    broken[5] = f64::INFINITY;
    let table = Table::builder()
        .col("id", (0..n_units).flat_map(|u| [u; 4]).collect::<Vec<_>>())
        .col(
            "year",
            (0..n_units).flat_map(|_| 1..=4_i64).collect::<Vec<_>>(),
        )
        .col(
            "first",
            (0..n)
                .map(|i| (i < n / 2).then_some(3_i64))
                .collect::<Vec<_>>(),
        )
        .col("wage", wage)
        .col("tax", tax)
        .col("broken", broken)
        .build()
        .unwrap();
    let spec = AttGt::new(Comparison::NeverTreated)
        .small_never_treated(SmallNeverTreated::Accept)
        .id("id")
        .period("year")
        .first_treated("first");
    let fits = spec.fit_outcomes(&table, &["tax", "wage"]).unwrap();
    for (fit, name) in fits.iter().zip(["tax", "wage"]) {
        let alone = spec.clone().outcome(name).fit(&table).unwrap();
        assert_eq!(fit.as_ref().unwrap().cells(), alone.cells());
    }
    let error = spec.fit_outcomes(&table, &["wage", "broken"]).unwrap_err();
    assert!(error.to_string().contains("broken"), "{error}");
    assert_eq!(spec.fit_outcomes(&table, &[]).unwrap().len(), 0);
}

/// Fitting outcomes together gives the bits of fitting them apart, for every
/// estimator, comparison group and treatment of an unbalanced panel.
#[test]
fn outcomes_fitted_together_equal_their_own_fits() {
    let mut data = changing_covariates();
    let first = data.outcome.clone();
    let second: Vec<f64> = first
        .iter()
        .enumerate()
        .map(|(i, y)| y * y - f64::from(u8::from(i % 7 == 0)))
        .collect();
    let mut compared = 0;
    for estimator in [
        CellEstimator::DoublyRobust,
        CellEstimator::InverseProbabilityWeighting,
        CellEstimator::OutcomeRegression,
    ] {
        for comparison in [
            Comparison::NeverTreated,
            Comparison::NotYetTreated,
            Comparison::MatchedNeverTreated,
        ] {
            for base in [BasePeriod::Universal, BasePeriod::Varying] {
                for unbalanced in [
                    UnbalancedPanel::Balance,
                    UnbalancedPanel::RepeatedCrossSection,
                ] {
                    let options = AttGt::new(comparison)
                        .estimator(estimator)
                        .base_period(base)
                        .unbalanced(unbalanced)
                        .small_never_treated(SmallNeverTreated::Accept)
                        .cells(CellFailure::Skip);
                    let mut apart = Vec::new();
                    for outcome in [&first, &second] {
                        data.outcome.clone_from(outcome);
                        apart.push(digits(&data.fit(false, &options)));
                    }
                    let flat = data.covariates.concat();
                    let panel = StaggeredPanel::builder(
                        &data.unit,
                        &data.period,
                        &data.cohort,
                        &data.outcome,
                    )
                    .weights(epistat_core::CaseWeights::new(&data.weight).expect("weights"))
                    .covariates(MatRef::from_column_major_slice(&flat, data.unit.len(), 2))
                    .comparison_cohort(&data.matched)
                    .build()
                    .expect("panel");
                    let together: Vec<String> = options
                        .fit_data_outcomes(&panel, &[&first, &second])
                        .expect("fits")
                        .into_iter()
                        .map(|fit| digits(&fit.map_err(Error::from)))
                        .collect();
                    assert_eq!(together, apart, "{estimator:?} {comparison:?} {base:?}");
                    compared += usize::from(together[0].contains("estimate: Some"));
                }
            }
        }
    }
    assert!(compared >= 30, "{compared} settings were estimated");
}

/// A cell whose covariates are read at another period gets that period's
/// values, although its units are those of the cell before it: its estimate
/// is that of a two-period panel of the cell alone.
#[test]
fn cells_whose_covariates_differ_do_not_share_a_score() {
    let data = changing_covariates();
    let options = AttGt::new(Comparison::NeverTreated)
        .base_period(BasePeriod::Varying)
        .cells(CellFailure::Skip);
    let fit = data.fit(false, &options).expect("fit");
    for (time, base) in [(4, 3), (6, 4)] {
        let mut pair = Data::default();
        for i in 0..data.unit.len() {
            // The units of the balanced panel, in the cohort and the
            // comparison group.
            if data.unit[i] % 8 != 1
                && data.cohort[i] != Some(3)
                && [time, base].contains(&data.period[i])
            {
                let x = [data.covariates[0][i], data.covariates[1][i]];
                let cohort = data.cohort[i].map(|_| time);
                pair.push(data.unit[i], cohort, data.period[i], data.outcome[i], &x);
                if let Some(weight) = pair.weight.last_mut() {
                    *weight = data.weight[i];
                }
            }
        }
        let alone = pair.fit(false, &options).expect("pair");
        assert_eq!(
            att(&fit, 5, time).to_bits(),
            att(&alone, time, time).to_bits(),
            "period {time}"
        );
    }
}
