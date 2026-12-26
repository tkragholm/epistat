//! The balance specifications: `BalanceTable` and `KolmogorovSmirnov` read
//! their roles from a table, give the numbers of the engine's slice
//! functions on the split samples, and refuse what they cannot read.

use epistat_core::{Classify, Col, Concept, Missing, Table, TextCol, Weights};
use epistat_epi::balance::{BalanceRowKind, BalanceTable, CovariateRow, KolmogorovSmirnov};
use epistat_epi::engine::balance::{cramers_v, ecdf_distance, eqq_distance, ks_test};
use epistat_linalg::design::{Knots, Spline, Terms};

const TREATED: [bool; 8] = [true, true, true, true, false, false, false, false];
const AGE: [f64; 8] = [52.0, 61.0, 47.0, 58.0, 50.0, 44.0, 49.0, 55.0];

fn data() -> Table<'static> {
    Table::builder()
        .col("treated", TREATED)
        .col("age", AGE)
        .col(
            "sex",
            ["F", "M", "F", "F", "M", "M", "F", "M"].map(String::from),
        )
        .col("parity", [0_i32, 1, 2, 1, 1, 0, 3, 1])
        .col("ipw", [1.0, 2.0, 1.0, 0.5, 1.5, 1.0, 2.0, 1.0])
        .col(
            "gap",
            Col::from_options(&[
                Some(1.0),
                None,
                Some(3.0),
                Some(4.0),
                Some(5.0),
                Some(6.0),
                None,
                Some(8.0),
            ]),
        )
        .col("all_treated", [true; 8])
        .build()
        .unwrap()
}

fn split(values: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let treated = values
        .iter()
        .zip(TREATED)
        .filter(|(_, t)| *t)
        .map(|(v, _)| *v);
    let untreated = values
        .iter()
        .zip(TREATED)
        .filter(|(_, t)| !*t)
        .map(|(v, _)| *v);
    (treated.collect(), untreated.collect())
}

#[test]
fn a_numeric_row_holds_the_engine_numbers() {
    let balance = BalanceTable::new()
        .treatment("treated")
        .terms("age")
        .apply(&data())
        .unwrap();
    assert_eq!((balance.n_treated(), balance.n_untreated()), (4, 4));
    assert_eq!(balance.rows_dropped(), 0);
    assert!(!balance.is_weighted());
    let age = balance.get("age").unwrap();
    assert_eq!(age.kind(), BalanceRowKind::Numeric);
    assert_eq!(age.means(), Some((54.5, 49.5)));
    let (treated, untreated) = split(&AGE);
    let (ecdf_mean, ecdf_max) = ecdf_distance(&treated, &untreated).unwrap();
    let (eqq_mean, eqq_max) = eqq_distance(&treated, &untreated).unwrap();
    assert_eq!(age.ecdf_mean(), Some(ecdf_mean));
    assert_eq!(age.ecdf_max(), Some(ecdf_max));
    assert_eq!(age.eqq_mean(), Some(eqq_mean));
    assert_eq!(age.eqq_max(), Some(eqq_max));
    // Sample variances 117 / 3 and 61 / 3 with divisor n - 1.
    let smd = 5.0 / ((117.0_f64 + 61.0) / 6.0).sqrt();
    assert!((age.smd().unwrap() - smd).abs() <= 4.0 * f64::EPSILON * smd);
    assert!((age.variance_ratio().unwrap() - 117.0 / 61.0).abs() <= 4.0 * f64::EPSILON);
}

#[test]
fn a_factor_has_a_row_per_level_and_one_for_the_whole() {
    let balance = BalanceTable::new()
        .treatment("treated")
        .terms("sex")
        .apply(&data())
        .unwrap();
    let names: Vec<&str> = balance.rows().iter().map(CovariateRow::name).collect();
    assert_eq!(names, ["sex[F]", "sex[M]", "sex"]);
    assert_eq!(balance.get("sex[F]").unwrap().kind(), BalanceRowKind::Level);
    assert_eq!(balance.get("sex[F]").unwrap().means(), Some((0.75, 0.25)));
    let whole = balance.get("sex").unwrap();
    assert_eq!(whole.kind(), BalanceRowKind::Factor);
    assert_eq!(
        whole.cramers_v(),
        Some(cramers_v(&[3, 1], &[1, 3]).unwrap())
    );
    let table = balance.to_table();
    assert_eq!(table.n_rows(), 3);
    let term: &TextCol<'_> = table.text("term").unwrap();
    assert_eq!(term.get(2), Some("sex"));
}

#[test]
fn an_integer_column_is_declared_by_the_terms() {
    let refused = BalanceTable::new()
        .treatment("treated")
        .terms("parity")
        .apply(&data())
        .unwrap_err();
    assert_eq!(refused.code(), Concept::Domain);
    let numeric = BalanceTable::new()
        .treatment("treated")
        .terms(Terms::new().numeric("parity"))
        .apply(&data())
        .unwrap();
    assert_eq!(numeric.get("parity").unwrap().means(), Some((1.0, 1.25)));
    let factor = BalanceTable::new()
        .treatment("treated")
        .terms(Terms::new().factor("parity"))
        .apply(&data())
        .unwrap();
    assert!(factor.get("parity[3]").is_some());
}

#[test]
fn weights_enter_the_means() {
    let balance = BalanceTable::new()
        .treatment("treated")
        .terms("age")
        .weights(Weights::sampling("ipw"))
        .apply(&data())
        .unwrap();
    assert!(balance.is_weighted());
    let treated = (52.0 + 2.0 * 61.0 + 47.0 + 0.5 * 58.0) / 4.5;
    let untreated = (1.5 * 50.0 + 44.0 + 2.0 * 49.0 + 55.0) / 5.5;
    let (got_treated, got_untreated) = balance.get("age").unwrap().means().unwrap();
    assert!((got_treated - treated).abs() <= 4.0 * f64::EPSILON * treated);
    assert!((got_untreated - untreated).abs() <= 4.0 * f64::EPSILON * untreated);
}

#[test]
fn nulls_are_refused_or_their_rows_dropped() {
    let spec = BalanceTable::new().treatment("treated").terms("gap");
    assert_eq!(spec.apply(&data()).unwrap_err().code(), Concept::Missing);
    let dropped = spec.missing(Missing::DropRows).apply(&data()).unwrap();
    assert_eq!(dropped.rows_dropped(), 2);
    assert_eq!((dropped.n_treated(), dropped.n_untreated()), (3, 3));
    assert_eq!(
        dropped.get("gap").unwrap().means(),
        Some((8.0 / 3.0, 19.0 / 3.0))
    );
}

#[test]
fn available_rows_leave_a_null_out_of_its_own_covariate() {
    let balance = BalanceTable::new()
        .treatment("treated")
        .terms(["gap", "age"])
        .available(true)
        .apply(&data())
        .unwrap();
    assert_eq!(balance.rows_dropped(), 0);
    assert_eq!(
        balance.get("gap").unwrap().means(),
        Some((8.0 / 3.0, 19.0 / 3.0))
    );
    assert_eq!(balance.get("age").unwrap().means(), Some((54.5, 49.5)));
    let (treated, others) = balance.get("gap").unwrap().units();
    assert_eq!((treated.known(), others.known()), (3, 3));
}

/// A reference of six rows for the first four of [`data`]'s covariates.
fn reference() -> Table<'static> {
    Table::builder()
        .col("treated", [true, true, true, false, false, false])
        .col("age", [40.0, 50.0, 60.0, 45.0, 50.0, 55.0])
        .col("sex", ["F", "M", "F", "F", "F", "F"].map(String::from))
        .build()
        .unwrap()
}

#[test]
fn a_reference_gives_the_scale_and_the_levels() {
    let against = BalanceTable::new()
        .treatment("treated")
        .terms(["age", "sex"])
        .weights(Weights::sampling("ipw"))
        .apply_against(&data(), &reference())
        .unwrap();
    let age = against.get("age").unwrap();
    let (treated, untreated) = age.means().unwrap();
    // var(c(40, 50, 60)) is 100 and var(c(45, 50, 55)) is 25.
    let smd = (treated - untreated) / 62.5_f64.sqrt();
    assert!((age.smd().unwrap() - smd).abs() <= 1e-15);
    // cov.wt(cbind(x), w / sum(w), method = "unbiased") of the treated ages.
    let variance = age.variance_treated().unwrap();
    assert!((variance / 47.607_142_857_142_85 - 1.0).abs() < 1e-14);
    // var(c(1, 0, 1)) is 1/3 and var(c(1, 1, 1)) is 0.
    let sex = against.get("sex[F]").unwrap();
    assert_eq!((sex.column(), sex.level()), ("sex", Some("F")));
    let (treated, untreated) = sex.means().unwrap();
    let smd = (treated - untreated) / (1.0_f64 / 6.0).sqrt();
    assert!((sex.smd().unwrap() - smd).abs() <= 1e-15);
}

#[test]
fn the_scale_of_one_group_serves_when_the_other_has_one_value() {
    let one = reference().select(&[0, 1, 2, 3]).unwrap();
    let spec = BalanceTable::new().treatment("treated").terms("age");
    let against = spec.apply_against(&data(), &one).unwrap();
    assert!((against.get("age").unwrap().smd().unwrap() - 0.5).abs() < 1e-15);
}

#[test]
fn a_level_the_reference_lacks_counts_among_the_known_values() {
    let reference = reference().with_replaced("sex", ["F"; 6].map(String::from));
    let against = BalanceTable::new()
        .treatment("treated")
        .terms("sex")
        .apply_against(&data(), &reference.unwrap())
        .unwrap();
    let names: Vec<&str> = against.rows().iter().map(CovariateRow::name).collect();
    assert_eq!(names, ["sex[F]", "sex"]);
    let row = against.get("sex[F]").unwrap();
    assert_eq!(row.means(), Some((0.75, 0.25)));
    assert_eq!(row.smd(), None);
}

#[test]
fn a_factor_of_many_levels_has_only_the_row_of_the_whole() {
    let balance = BalanceTable::new()
        .treatment("treated")
        .terms(Terms::new().factor("parity").factor("sex"))
        .max_levels(3)
        .apply(&data())
        .unwrap();
    let names: Vec<&str> = balance.rows().iter().map(CovariateRow::name).collect();
    assert_eq!(names, ["parity", "sex[F]", "sex[M]", "sex"]);
    let parity = balance.get("parity").unwrap();
    assert_eq!(parity.n_levels(), Some(4));
    assert_eq!((parity.units().0.known(), parity.units().1.known()), (4, 4));
}

/// The units of `x` over (value, treated, unit) rows.
fn units(rows: &[(Option<f64>, bool, &str)]) -> [[Option<usize>; 4]; 2] {
    let table = Table::builder()
        .col(
            "x",
            Col::from_options(&rows.iter().map(|row| row.0).collect::<Vec<_>>()),
        )
        .col("arm", rows.iter().map(|row| row.1).collect::<Vec<_>>())
        .col(
            "unit",
            rows.iter().map(|row| row.2.to_owned()).collect::<Vec<_>>(),
        )
        .build()
        .unwrap();
    let balance = BalanceTable::new()
        .treatment("arm")
        .terms("x")
        .id("unit")
        .available(true)
        .apply(&table)
        .unwrap();
    let (treated, others) = balance.rows()[0].units();
    [treated, others].map(|units| {
        [
            Some(units.known()),
            units.inside(),
            units.outside(),
            units.fewest(),
        ]
    })
}

#[test]
fn the_distances_can_be_left_out() {
    let spec = BalanceTable::new().treatment("treated").terms("age");
    let with = spec.clone().apply(&data()).unwrap();
    let without = spec.distances(false).apply(&data()).unwrap();
    let (with, without) = (with.get("age").unwrap(), without.get("age").unwrap());
    assert!(with.ecdf_max().is_some() && with.eqq_max().is_some());
    assert_eq!((without.ecdf_max(), without.eqq_max()), (None, None));
    assert_eq!(with.smd(), without.smd());
}

#[test]
fn units_are_counted_once_and_a_flag_on_both_sides() {
    let flag = units(&[
        (Some(1.0), true, "a"),
        (Some(0.0), true, "a"),
        (Some(0.0), true, "b"),
        (None, true, "c"),
        (Some(1.0), false, "d"),
        (Some(0.0), false, "e"),
    ]);
    assert_eq!(flag[0], [Some(2), Some(1), Some(2), None]);
    assert_eq!(flag[1], [Some(2), Some(1), Some(1), None]);
}

#[test]
fn the_fewest_units_at_a_value_are_those_of_a_code_of_two_or_three() {
    let code = units(&[
        (Some(1.0), true, "a"),
        (Some(2.0), true, "b"),
        (Some(2.0), true, "c"),
        (Some(2.0), false, "d"),
        (Some(2.0), false, "e"),
    ]);
    assert_eq!(code[0], [Some(3), None, None, Some(1)]);
    assert_eq!(code[1], [Some(2), None, None, Some(2)]);
    let four = units(&[
        (Some(1.0), true, "a"),
        (Some(2.0), true, "b"),
        (Some(3.0), true, "c"),
        (Some(4.0), false, "d"),
    ]);
    assert_eq!(four[0], [Some(3), None, None, None]);
    let constant = units(&[(Some(2.0), true, "a"), (Some(2.0), false, "b")]);
    assert_eq!(constant[0], [Some(1), None, None, None]);
}

#[test]
fn the_balance_table_refuses_what_it_cannot_read() {
    let code = |spec: BalanceTable| spec.apply(&data()).unwrap_err().code();
    assert_eq!(code(BalanceTable::new().terms("age")), Concept::Role);
    assert_eq!(
        code(BalanceTable::new().treatment("treated")),
        Concept::Role
    );
    assert_eq!(
        code(BalanceTable::new().treatment("treated").terms("none")),
        Concept::NoColumn
    );
    assert_eq!(
        code(BalanceTable::new().treatment("age").terms("sex")),
        Concept::Domain
    );
    assert_eq!(
        code(
            BalanceTable::new()
                .treatment("treated")
                .terms(Terms::new().spline(Spline::natural("age", Knots::harrell(3))))
        ),
        Concept::UnsupportedOption
    );
    assert_eq!(
        code(BalanceTable::new().treatment("all_treated").terms("age")),
        Concept::Undefined
    );
}

#[test]
fn the_ks_spec_is_the_engine_test_on_the_two_samples() {
    let got = KolmogorovSmirnov::new()
        .outcome("age")
        .treatment("treated")
        .test(&data())
        .unwrap();
    let (treated, untreated) = split(&AGE);
    let want = ks_test(&treated, &untreated).unwrap();
    assert_eq!(got, want);
    assert!(got.is_exact());
}

#[test]
fn the_ks_spec_drops_rows_or_refuses() {
    let spec = KolmogorovSmirnov::new().outcome("gap").treatment("treated");
    assert_eq!(spec.test(&data()).unwrap_err().code(), Concept::Missing);
    let got = spec.missing(Missing::DropRows).test(&data()).unwrap();
    let want = ks_test(&[1.0, 3.0, 4.0], &[5.0, 6.0, 8.0]).unwrap();
    assert_eq!(got, want);
    let code = |spec: KolmogorovSmirnov| spec.test(&data()).unwrap_err().code();
    assert_eq!(
        code(KolmogorovSmirnov::new().treatment("treated")),
        Concept::Role
    );
    assert_eq!(code(KolmogorovSmirnov::new().outcome("age")), Concept::Role);
    assert_eq!(
        code(
            KolmogorovSmirnov::new()
                .outcome("age")
                .treatment("all_treated")
        ),
        Concept::Undefined
    );
}
