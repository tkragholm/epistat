//! Design matrices built from typed terms, against R's `model.matrix` on
//! the same data frame (R 4.5, splines 4.5):
//!
//! ```r
//! d <- data.frame(age = c(30, 41, 52, 63, 47, 38, 55, 29),
//!   sex = c("F", "M", "M", "F", "M", "F", "F", "M"),
//!   grp = c("b", "a", "c", "a", "b", "c", "a", "b"),
//!   x = c(0.1, 0.5, 0.9, 1.4, 2.2, 2.9, 3.3, 4.0))
//! model.matrix(~ age * sex, d)
//! model.matrix(~ sex:grp + age, d)
//! model.matrix(~ relevel(factor(sex), ref = "M"), d)
//! model.matrix(~ 0 + grp + sex, d)
//! model.matrix(~ ns(x, df = 3), d)
//! ```

use epistat_core::{Classify, Concept, InputError, Table};
use epistat_linalg::design::{Design, Factor, Intercept, Knots, Spline, Terms};
use epistat_linalg::{Error, MatRef};

const AGE: [f64; 8] = [30.0, 41.0, 52.0, 63.0, 47.0, 38.0, 55.0, 29.0];
const SEX: [&str; 8] = ["F", "M", "M", "F", "M", "F", "F", "M"];
const GRP: [&str; 8] = ["b", "a", "c", "a", "b", "c", "a", "b"];
const X: [f64; 8] = [0.1, 0.5, 0.9, 1.4, 2.2, 2.9, 3.3, 4.0];

fn table() -> Table<'static> {
    Table::builder()
        .col("age", AGE)
        .col("sex", SEX.map(String::from).to_vec())
        .col("grp", GRP.map(String::from).to_vec())
        .col("x", X)
        .build()
        .unwrap()
}

fn column(x: MatRef<'_, f64>, j: usize) -> Vec<f64> {
    (0..x.nrows()).map(|i| x[(i, j)]).collect()
}

fn indicator(values: &[&str], level: &str) -> Vec<f64> {
    values
        .iter()
        .map(|&v| if v == level { 1.0 } else { 0.0 })
        .collect()
}

#[test]
fn main_effects_and_an_interaction_match_model_matrix() {
    let terms = Terms::new()
        .numeric("age")
        .factor("sex")
        .interaction(["age", "sex"]);
    let design = Design::build(&terms, &table(), Intercept::Included).unwrap();
    assert_eq!(
        design.names(),
        ["(Intercept)", "age", "sex[M]", "age:sex[M]"]
    );
    let x = design.x();
    let male = indicator(&SEX, "M");
    assert_eq!(column(x, 0), [1.0; 8]);
    assert_eq!(column(x, 1), AGE);
    assert_eq!(column(x, 2), male);
    let product: Vec<f64> = AGE.iter().zip(&male).map(|(a, m)| a * m).collect();
    assert_eq!(column(x, 3), product);
}

#[test]
fn an_interaction_of_factors_without_main_effects_has_every_cell() {
    // R codes sex:grp by an indicator of every cell when neither factor is
    // a main effect, sex varying fastest, and puts age before it.
    let terms = Terms::new().interaction(["sex", "grp"]).numeric("age");
    let design = Design::build(&terms, &table(), Intercept::Included).unwrap();
    assert_eq!(
        design.names(),
        [
            "(Intercept)",
            "age",
            "sex[F]:grp[a]",
            "sex[M]:grp[a]",
            "sex[F]:grp[b]",
            "sex[M]:grp[b]",
            "sex[F]:grp[c]",
            "sex[M]:grp[c]",
        ]
    );
    let x = design.x();
    let mut j = 2;
    for grp in ["a", "b", "c"] {
        for sex in ["F", "M"] {
            let cell: Vec<f64> = SEX
                .iter()
                .zip(&GRP)
                .map(|(&s, &g)| f64::from(u8::from(s == sex && g == grp)))
                .collect();
            assert_eq!(column(x, j), cell, "sex {sex}, grp {grp}");
            j += 1;
        }
    }
}

#[test]
fn a_reference_level_and_no_intercept_follow_r() {
    let terms = Terms::new().factor(Factor::new("sex").reference("M"));
    let design = Design::build(&terms, &table(), Intercept::Included).unwrap();
    assert_eq!(design.names(), ["(Intercept)", "sex[F]"]);
    assert_eq!(column(design.x(), 1), indicator(&SEX, "F"));

    // ~ 0 + grp + sex: the first factor has every level.
    let terms = Terms::new().factor("grp").factor("sex");
    let design = Design::build(&terms, &table(), Intercept::Excluded).unwrap();
    assert_eq!(design.names(), ["grp[a]", "grp[b]", "grp[c]", "sex[M]"]);
    for (j, level) in ["a", "b", "c"].into_iter().enumerate() {
        assert_eq!(column(design.x(), j), indicator(&GRP, level));
    }
    assert_eq!(column(design.x(), 3), indicator(&SEX, "M"));

    // Absorbed: no column of ones, and factors against their reference, as
    // a Cox model codes them.
    let terms = Terms::new().numeric("age").factor("grp");
    let design = Design::build(&terms, &table(), Intercept::Absorbed).unwrap();
    assert_eq!(design.names(), ["age", "grp[b]", "grp[c]"]);
}

#[test]
fn a_natural_spline_matches_ns() {
    // model.matrix(~ ns(x, df = 3), d)[, -1], printed to 17 digits.
    let expected = [
        [0.0, 0.0, 0.0],
        [
            -0.072_142_358_681_710_47,
            0.252_020_589_636_170_47,
            -0.173_264_155_374_867_2,
        ],
        [
            -0.086_986_399_118_186_54,
            0.447_676_812_015_773_1,
            -0.307_777_808_260_844,
        ],
        [
            0.049_087_463_379_820_236,
            0.537_434_457_011_414_9,
            -0.367_636_639_005_953_84,
        ],
        [
            0.432_713_853_960_676_74,
            0.418_589_997_162_664_65,
            -0.215_085_902_405_392_5,
        ],
        [
            0.505_805_502_527_275_2,
            0.321_957_247_681_950_4,
            0.084_977_634_406_159_27,
        ],
        [
            0.343_516_260_772_538_16,
            0.338_015_775_842_562_9,
            0.295_981_075_273_010_7,
        ],
        [
            -0.136_815_920_398_01,
            0.437_810_945_273_631_85,
            0.699_004_975_124_378_1,
        ],
    ];
    let terms = Terms::new().spline(Spline::natural("x", Knots::df(3)));
    let design = Design::build(&terms, &table(), Intercept::Included).unwrap();
    assert_eq!(
        design.names(),
        ["(Intercept)", "ns(x)[1]", "ns(x)[2]", "ns(x)[3]"]
    );
    for (i, row) in expected.iter().enumerate() {
        for (j, &want) in row.iter().enumerate() {
            let got = design.x()[(i, j + 1)];
            assert!(
                (got - want).abs() <= 1e-14,
                "row {i}, column {j}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn a_coding_rebuilds_its_columns_on_new_data() {
    let terms = Terms::new()
        .numeric("age")
        .factor("grp")
        .spline(Spline::natural("x", Knots::df(3)));
    let data = table();
    let design = Design::build(&terms, &data, Intercept::Included).unwrap();
    let again = design.coding().apply(&data).unwrap();
    assert_eq!(again.as_ref(), design.x());

    // The knots are those of the fit, not placed again on the new rows.
    let rows = [0, 2, 5];
    let subset = data.select(&rows).unwrap();
    let applied = design.coding().apply(&subset).unwrap();
    for (k, &i) in rows.iter().enumerate() {
        for j in 0..design.ncols() {
            assert_eq!(applied[(k, j)], design.x()[(i, j)], "row {i}, column {j}");
        }
    }

    // A level the fit did not see has no column.
    let unseen = Table::builder()
        .col("age", [40.0])
        .col("grp", vec![String::from("d")])
        .col("x", [1.0])
        .build()
        .unwrap();
    let error = design.coding().apply(&unseen).unwrap_err();
    assert_eq!(error.code(), Concept::Domain);
    assert!(
        matches!(&error, Error::InVariable { variable, error }
            if variable == "grp" && matches!(**error, Error::UnseenLevel { .. })),
        "{error:?}"
    );
}

#[test]
fn designs_refuse_what_r_would_not_code() {
    let data = table();
    // A constant column has no coefficient when the intercept is absorbed.
    let constant = data.with_column("one", vec![1.0; 8]).unwrap();
    let error = Design::build(
        &Terms::new().numeric("age").numeric("one"),
        &constant,
        Intercept::Absorbed,
    )
    .unwrap_err();
    assert_eq!(error, Error::Constant { name: "one".into() });
    assert_eq!(error.code(), Concept::Singular);

    // An integer column must be declared numeric or a factor.
    let counts = data
        .with_column("visits", vec![1_i64, 2, 0, 3, 1, 2, 0, 4])
        .unwrap();
    let error =
        Design::build(&Terms::new().add("visits"), &counts, Intercept::Included).unwrap_err();
    assert!(matches!(error, Error::Ambiguous { .. }), "{error:?}");
    let declared = Design::build(
        &Terms::new().numeric("visits"),
        &counts,
        Intercept::Included,
    )
    .unwrap();
    assert_eq!(
        column(declared.x(), 1),
        [1.0, 2.0, 0.0, 3.0, 1.0, 2.0, 0.0, 4.0]
    );

    // A NaN is refused inside the variable it is in.
    let mut age = AGE;
    age[3] = f64::NAN;
    let spoiled = data.with_replaced("age", age.to_vec()).unwrap();
    let error =
        Design::build(&Terms::new().numeric("age"), &spoiled, Intercept::Included).unwrap_err();
    assert_eq!(error.code(), Concept::NotFinite);

    // No rows, a term twice, and an interaction of one variable.
    let empty = data.select(&[]).unwrap();
    let error =
        Design::build(&Terms::new().numeric("age"), &empty, Intercept::Included).unwrap_err();
    assert!(
        matches!(error, Error::Input(InputError::Empty { .. })),
        "{error:?}"
    );
    let twice = Terms::new().numeric("age").numeric("age");
    assert!(matches!(
        Design::build(&twice, &data, Intercept::Included),
        Err(Error::Duplicate { .. })
    ));
    let alone = Terms::new().interaction(["age", "age"]);
    assert!(matches!(
        Design::build(&alone, &data, Intercept::Included),
        Err(Error::Interaction { .. })
    ));
}

#[test]
fn a_factor_of_one_level_leaves_the_terms_with_its_interactions() {
    let data = Table::builder()
        .col("parity", ["1", "1", "1"])
        .col("sex", ["f", "m", "m"])
        .col("age", [30.0, 30.0, 30.0])
        .build()
        .unwrap();
    let terms = Terms::new()
        .factor("parity")
        .numeric("age")
        .factor("sex")
        .interaction(["age", "parity"]);
    let kept = terms.with_contrasts(&data).unwrap();
    assert_eq!(kept, Terms::new().numeric("age").factor("sex"));
    assert!(Terms::from("bmi").with_contrasts(&data).is_err());
}
