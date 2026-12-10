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
