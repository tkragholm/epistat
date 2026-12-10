//! Input checks, the counted repairs, passive and sampled columns, the
//! stationarity of the chains and the hand-off to pooling.

#![allow(
    clippy::float_cmp,
    reason = "exact comparisons of imputed values with their sources are intended"
)]

use crate::engine::{ImputeOptions, columns, impute};
use epistat_core::{Classify, Covariance, InputError};
use epistat_core::{Concept, Table};
use epistat_impute::engine::{Column, ImputeModels, Incomplete};
use epistat_impute::{Analysis, Dfcom, Error, PassiveFn, Seed, VectorAnalysis, nelson_aalen};
use epistat_impute::{ImputeMethod, NelsonAalenTies};
use epistat_inference::pooling::rubin_values;
use epistat_kernels::math;
use epistat_testkit::{
    BadInput, SplitMix64, assert_rejects_bad_input_with_codes, assert_within_standard_errors,
};

fn normal(rng: &mut SplitMix64) -> f64 {
    let (u, v) = (1.0 - rng.unit(), rng.unit());
    (-2.0 * math::ln(u)).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

const OPTIONS: ImputeOptions = ImputeOptions {
    m: 4,
    max_iterations: 3,
};
const SEED: Seed = Seed(5);

fn small(n: usize) -> (Incomplete, ImputeModels) {
    let mut rng = SplitMix64::new(77);
    let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let y: Vec<f64> = x.iter().map(|v| 0.5 * v + normal(&mut rng)).collect();
    let miss: Vec<bool> = (0..n).map(|_| rng.unit() < 0.3).collect();
    let data = Incomplete::new(
        vec![Column::Continuous(x), Column::Continuous(y)],
        &[miss, vec![false; n]],
    )
    .unwrap();
    let spec = ImputeModels::default_for(&data).unwrap();
    (data, spec)
}

fn error_of(data: &Incomplete, spec: &ImputeModels, options: &ImputeOptions) -> Error {
    impute(data, spec, options, SEED).expect_err("an error")
}

#[test]
fn invalid_requests_are_errors() {
    let (data, spec) = small(60);
    let zero_m = ImputeOptions { m: 0, ..OPTIONS };
    assert!(matches!(
        error_of(&data, &spec, &zero_m),
        Error::Input(InputError::Domain { what: "m", .. })
    ));
    let zero_it = ImputeOptions {
        max_iterations: 0,
        ..OPTIONS
    };
    assert!(matches!(
        error_of(&data, &spec, &zero_it),
        Error::Input(InputError::Domain {
            what: "max_iterations",
            ..
        })
    ));

    let mut bad = spec.clone();
    bad.methods[0] = None;
    assert!(matches!(
        error_of(&data, &bad, &OPTIONS),
        Error::NoMethod { column: 0 }
    ));
    let mut bad = spec.clone();
    bad.methods[1] = Some(ImputeMethod::Norm);
    assert!(matches!(
        error_of(&data, &bad, &OPTIONS),
        Error::MethodOnComplete { column: 1 }
    ));
    let mut bad = spec.clone();
    bad.predictors[0] = vec![0];
    assert!(matches!(
        error_of(&data, &bad, &OPTIONS),
        Error::Predictor { .. }
    ));
    let mut bad = spec.clone();
    bad.predictors[0] = vec![1, 1];
    assert!(matches!(
        error_of(&data, &bad, &OPTIONS),
        Error::Predictor { .. }
    ));
    let mut bad = spec.clone();
    bad.predictors[0] = vec![7];
    assert!(matches!(
        error_of(&data, &bad, &OPTIONS),
        Error::Predictor { .. }
    ));
    let mut bad = spec.clone();
    bad.visit_order = vec![];
    assert!(matches!(error_of(&data, &bad, &OPTIONS), Error::VisitOrder));
    let mut bad = spec.clone();
    bad.methods.pop();
    assert!(matches!(
        error_of(&data, &bad, &OPTIONS),
        Error::Input(InputError::Length {
            what: "methods",
            ..
        })
    ));
    // A continuous column cannot be imputed by logistic regression.
    let mut bad = spec.clone();
    bad.methods[0] = Some(ImputeMethod::Logreg);
    assert!(matches!(
        error_of(&data, &bad, &OPTIONS),
        Error::WrongType { column: 0 }
    ));
    let mut bad = spec;
    bad.methods[0] = Some(ImputeMethod::Pmm {
        donors: 0,
        match_type: epistat_impute::MatchType::Mixed,
    });
    assert!(matches!(
        error_of(&data, &bad, &OPTIONS),
        Error::NoDonors { column: 0 }
    ));
}

#[test]
fn invalid_data_are_errors() {
    let col = |v: Vec<f64>| Column::Continuous(v);
    assert!(matches!(
        Incomplete::new(
            vec![col(vec![1.0, 2.0]), col(vec![1.0])],
            &[vec![false; 2], vec![false]]
        ),
        Err(Error::Input(InputError::Length { .. }))
    ));
    assert!(matches!(
        Incomplete::new(vec![col(vec![1.0, f64::NAN])], &[vec![false; 2]]),
        Err(Error::Input(InputError::NotFinite {
            row: 1,
            column: Some(0),
            ..
        }))
    ));
    // A missing cell's value is ignored.
    assert!(Incomplete::new(vec![col(vec![1.0, f64::NAN])], &[vec![false, true]]).is_ok());
    assert!(matches!(
        Incomplete::new(vec![Column::Binary(vec![0, 2])], &[vec![false; 2]]),
        Err(Error::Value { .. })
    ));
    assert!(matches!(
        Incomplete::new(
            vec![Column::Nominal {
                codes: vec![0, 3],
                levels: 3
            }],
            &[vec![false; 2]]
        ),
        Err(Error::Value { .. })
    ));
    assert!(matches!(
        Incomplete::new(
            vec![Column::Nominal {
                codes: vec![0, 0],
                levels: 1
            }],
            &[vec![false; 2]]
        ),
        Err(Error::Levels { .. })
    ));
    // A column with no observed value.
    let data = Incomplete::new(
        vec![col(vec![0.0; 5]), col(vec![1.0, 2.0, 3.0, 4.0, 5.0])],
        &[vec![true; 5], vec![false; 5]],
    )
    .unwrap();
    let spec = ImputeModels::default_for(&data).unwrap();
    assert!(matches!(
        error_of(&data, &spec, &OPTIONS),
        Error::NothingObserved { column: 0 }
    ));
    // Too few observed rows for the model: two observed rows, two parameters.
    let data = Incomplete::new(
        vec![col(vec![1.0, 2.0, 0.0, 0.0]), col(vec![1.0, 2.0, 3.0, 4.0])],
        &[vec![false, false, true, true], vec![false; 4]],
    )
    .unwrap();
    let spec = ImputeModels::default_for(&data).unwrap();
    assert!(matches!(
        error_of(&data, &spec, &OPTIONS),
        Error::TooFewObserved { .. }
    ));
    // A nominal level that never occurs among the observed values.
    let data = Incomplete::new(
        vec![
            Column::Nominal {
                codes: vec![0, 1, 0, 1, 0, 0],
                levels: 3,
            },
            col(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ],
        &[
            vec![false, false, false, false, false, true],
            vec![false; 6],
        ],
    )
    .unwrap();
    let spec = ImputeModels::default_for(&data).unwrap();
    assert!(matches!(
        error_of(&data, &spec, &OPTIONS),
        Error::EmptyLevel {
            column: 0,
            level: 2
        }
    ));
    // An incomplete ordered column cannot be imputed.
    let data = Incomplete::new(
        vec![
            Column::Ordered {
                codes: vec![0, 1, 0, 1, 0, 1],
                levels: 2,
            },
            col(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ],
        &[
            vec![false, false, false, false, false, true],
            vec![false; 6],
        ],
    )
    .unwrap();
    // The default spec refuses it where it is made, and a spec without a
    // method for it is refused by the imputation.
    assert!(matches!(
        ImputeModels::default_for(&data),
        Err(Error::NoMethod { column: 0 })
    ));
    let spec = ImputeModels {
        methods: vec![None, None],
        predictors: vec![vec![1], vec![0]],
        visit_order: vec![0],
    };
    assert!(matches!(
        error_of(&data, &spec, &OPTIONS),
        Error::NoMethod { column: 0 }
    ));
    let sampled = ImputeModels {
        methods: vec![Some(ImputeMethod::Sample), None],
        ..spec
    };
    assert!(impute(&data, &sampled, &OPTIONS, SEED).is_ok());
}

#[test]
fn a_passive_function_of_the_wrong_length_is_an_error() {
    let (data, mut spec) = small(60);
    spec.methods[0] = Some(ImputeMethod::Passive(PassiveFn::new(|_| vec![1.0])));
    assert!(matches!(
        error_of(&data, &spec, &OPTIONS),
        Error::Passive { column: 0 }
    ));
}

#[test]
fn survival_inputs_are_checked() {
    assert!(nelson_aalen(&[1.0, 2.0], &[1], NelsonAalenTies::Efron).is_err());
    assert!(nelson_aalen(&[1.0, -2.0], &[1, 0], NelsonAalenTies::Efron).is_err());
    assert!(nelson_aalen(&[1.0, f64::NAN], &[1, 0], NelsonAalenTies::Breslow).is_err());
    assert!(nelson_aalen(&[1.0, 2.0], &[1, 2], NelsonAalenTies::Breslow).is_err());
    // Three people, events at 1 and 3, censoring at 2.
    let h = nelson_aalen(&[1.0, 2.0, 3.0], &[1, 0, 1], NelsonAalenTies::Breslow).unwrap();
    assert_eq!(h, vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0 + 1.0]);
    assert_eq!(
        nelson_aalen(&[], &[], NelsonAalenTies::Efron)
            .unwrap_err()
            .code(),
        Concept::Empty
    );
}

#[test]
fn imputed_values_are_valid_for_their_column() {
    let n = 400;
    let mut rng = SplitMix64::new(3);
    let a: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let income: Vec<f64> = a
        .iter()
        .map(|v| math::exp(0.4 * v + 0.5 * normal(&mut rng)))
        .collect();
    let flag: Vec<u8> = a
        .iter()
        .map(|v| u8::from(*v + 0.5 * normal(&mut rng) > 0.0))
        .collect();
    let level: Vec<u32> = a
        .iter()
        .map(|v| {
            if *v + 0.7 * normal(&mut rng) > 0.5 {
                2
            } else {
                u32::from(rng.unit() < 0.5)
            }
        })
        .collect();
    let sampled: Vec<f64> = (0..n).map(|i| (i % 7) as f64).collect();
    let miss = |rng: &mut SplitMix64| (0..n).map(|_| rng.unit() < 0.3).collect::<Vec<bool>>();
    let masks = vec![
        vec![false; n],
        miss(&mut rng),
        miss(&mut rng),
        miss(&mut rng),
        miss(&mut rng),
    ];
    let data = Incomplete::new(
        vec![
            Column::Continuous(a),
            Column::Continuous(income.clone()),
            Column::Binary(flag),
            Column::Nominal {
                codes: level,
                levels: 3,
            },
            Column::Continuous(sampled.clone()),
        ],
        &masks,
    )
    .unwrap();
    let mut spec = ImputeModels::default_for(&data).unwrap();
    spec.methods[4] = Some(ImputeMethod::Sample);
    spec.predictors[4] = vec![];
    let imputed = impute(
        &data,
        &spec,
        &ImputeOptions {
            m: 5,
            max_iterations: 4,
        },
        Seed(9),
    )
    .unwrap();

    let observed_income: Vec<f64> = (0..n)
        .filter(|&i| !masks[1][i])
        .map(|i| income[i])
        .collect();
    for set in &imputed.values()[1] {
        assert_eq!(set.len(), masks[1].iter().filter(|&&m| m).count());
        // Predictive mean matching only returns observed values.
        assert!(set.iter().all(|v| observed_income.contains(v)));
    }
    for set in &imputed.values()[2] {
        assert!(set.iter().all(|&v| v == 0.0 || v == 1.0));
    }
    for set in &imputed.values()[3] {
        assert!(set.iter().all(|&v| v == 0.0 || v == 1.0 || v == 2.0));
        assert!(set.contains(&2.0), "the third level is imputed");
    }
    for set in &imputed.values()[4] {
        assert!(set.iter().all(|v| sampled.contains(v)));
    }
    for set in &imputed.values()[0] {
        assert_eq!(set.len(), 0);
    }
    assert!(imputed.n_augmented() > 0);
    // chain statistics: one entry per set and iteration for each incomplete column.
    for j in 1..5 {
        assert_eq!(imputed.chain_mean()[j].len(), 5 * 4);
        assert_eq!(imputed.chain_variance()[j].len(), 5 * 4);
    }
    assert_eq!(imputed.chain_mean()[0].len(), 0);
    // Completed data hold the observed values where they exist.
    assert_eq!(imputed.data(), &data);
    let done = imputed.completed(2).unwrap();
    for i in (0..n).filter(|&i| !masks[1][i]) {
        assert_eq!(done[1][i], income[i]);
    }
    assert!(imputed.completed(5).is_err());
}

#[test]
fn passive_columns_follow_the_columns_they_are_computed_from() {
    let n = 300;
    let mut rng = SplitMix64::new(4);
    let a: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let b: Vec<f64> = a.iter().map(|v| v + normal(&mut rng)).collect();
    let product: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x * y).collect();
    let miss_a: Vec<bool> = (0..n).map(|_| rng.unit() < 0.3).collect();
    let miss_b: Vec<bool> = (0..n).map(|_| rng.unit() < 0.2).collect();
    // The product is missing wherever a or b is.
    let miss_p: Vec<bool> = (0..n).map(|i| miss_a[i] || miss_b[i]).collect();
    let data = Incomplete::new(
        vec![
            Column::Continuous(a),
            Column::Continuous(b),
            Column::Continuous(product),
            Column::Continuous((0..n).map(|_| normal(&mut rng)).collect()),
        ],
        &[miss_a, miss_b, miss_p, vec![false; n]],
    )
    .unwrap();
    let mut spec = ImputeModels::default_for(&data).unwrap();
    spec.methods[2] = Some(ImputeMethod::Passive(PassiveFn::new(|c| {
        c[0].iter().zip(&c[1]).map(|(x, y)| x * y).collect()
    })));
    spec.visit_order = vec![0, 1, 2];
    // The incomplete columns use each other but not the passive column.
    spec.predictors[0] = vec![1, 3];
    spec.predictors[1] = vec![0, 3];
    let imputed = impute(
        &data,
        &spec,
        &ImputeOptions {
            m: 3,
            max_iterations: 3,
        },
        Seed(8),
    )
    .unwrap();
    for s in 0..3 {
        let c = imputed.completed(s).unwrap();
        for (i, ((p, a), b)) in c[2].iter().zip(&c[0]).zip(&c[1]).enumerate() {
            assert_eq!(*p, a * b, "set {s} row {i}");
        }
    }
}

#[test]
fn a_collinear_predictor_is_dropped_and_counted() {
    let n = 200;
    let mut rng = SplitMix64::new(6);
    let a: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let copy: Vec<f64> = a.iter().map(|v| 2.0 * v + 1.0).collect();
    let y: Vec<f64> = a.iter().map(|v| v + normal(&mut rng)).collect();
    let miss: Vec<bool> = (0..n).map(|_| rng.unit() < 0.3).collect();
    let data = Incomplete::new(
        vec![
            Column::Continuous(y),
            Column::Continuous(a),
            Column::Continuous(copy),
        ],
        &[miss, vec![false; n], vec![false; n]],
    )
    .unwrap();
    let spec = ImputeModels::default_for(&data).unwrap();
    let imputed = impute(&data, &spec, &OPTIONS, SEED).unwrap();
    assert_eq!(
        imputed.n_aliased_dropped(),
        OPTIONS.m * OPTIONS.max_iterations
    );
    assert!(imputed.values()[0].iter().flatten().all(|v| v.is_finite()));
}

#[test]
fn perfect_prediction_is_handled_by_augmentation() {
    // The binary outcome equals the sign of x among the observed rows.
    let n = 120;
    let mut rng = SplitMix64::new(10);
    let x: Vec<f64> = (0..n).map(|_| normal(&mut rng)).collect();
    let y: Vec<u8> = x.iter().map(|v| u8::from(*v > 0.0)).collect();
    let miss: Vec<bool> = (0..n).map(|i| i % 4 == 0).collect();
    let data = Incomplete::new(
        vec![Column::Binary(y), Column::Continuous(x.clone())],
        &[miss.clone(), vec![false; n]],
    )
    .unwrap();
    let spec = ImputeModels::default_for(&data).unwrap();
    let imputed = impute(
        &data,
        &spec,
        &ImputeOptions {
            m: 20,
            max_iterations: 3,
        },
        Seed(1),
    )
    .unwrap();
    assert_eq!(imputed.n_augmented(), 20 * 3);
    // The imputed value follows the sign of x for almost every cell.
    let rows = &imputed.missing_rows()[0];
    let agree: usize = imputed.values()[0]
        .iter()
        .map(|set| {
            set.iter()
                .zip(rows)
                .filter(|&(&v, &r)| (v == 1.0) == (x[r] > 0.0))
                .count()
        })
        .sum();
    let total = 20 * rows.len();
    assert!(agree as f64 / total as f64 > 0.85, "{agree} of {total}");
}

#[test]
fn chains_started_at_the_observed_distribution_stay_there() {
    // Three standard normals with correlations 0.5 and two incomplete by
    // design, completely at random. The imputed cells have the distribution of
    // the data, so their mean and variance do not drift over the iterations.
    let n = 1500;
    let mut rng = SplitMix64::new(11);
    let (mut x1, mut x2, mut x3) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    for i in 0..n {
        let common = normal(&mut rng);
        let w = 0.5_f64.sqrt();
        x1[i] = w * common + w * normal(&mut rng);
        x2[i] = w * common + w * normal(&mut rng);
        x3[i] = w * common + w * normal(&mut rng);
    }
    let miss = |rng: &mut SplitMix64| (0..n).map(|_| rng.unit() < 0.4).collect::<Vec<bool>>();
    let masks = vec![miss(&mut rng), miss(&mut rng), vec![false; n]];
    let data = Incomplete::new(
        vec![
            Column::Continuous(x1),
            Column::Continuous(x2),
            Column::Continuous(x3),
        ],
        &masks,
    )
    .unwrap();
    let mut spec = ImputeModels::default_for(&data).unwrap();
    spec.methods[0] = Some(ImputeMethod::Norm);
    spec.methods[1] = Some(ImputeMethod::Norm);
    let (m, maxit) = (200, 8);
    let imputed = impute(
        &data,
        &spec,
        &ImputeOptions {
            m,
            max_iterations: maxit,
        },
        Seed(21),
    )
    .unwrap();
    for j in 0..2 {
        // The mean over data sets of the imputed variance, by iteration.
        let at = |t: usize| -> (f64, f64) {
            let v: Vec<f64> = (0..m)
                .map(|s| imputed.chain_variance()[j][s * maxit + t].unwrap())
                .collect();
            let mean = v.iter().sum::<f64>() / m as f64;
            let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (m as f64 - 1.0);
            (mean, (var / m as f64).sqrt())
        };
        let first = at(0);
        for t in 1..maxit {
            let later = at(t);
            assert_within_standard_errors(later.0, later.1, first.0, first.1, 4.0);
        }
        // And the variance is the population's, 1, up to the sampling error of the
        // variance of the observed values, sqrt(2 / n_observed).
        let observed = (n - imputed.missing_rows()[j].len()) as f64;
        assert_within_standard_errors(first.0, first.1, 1.0, (2.0 / observed).sqrt(), 4.0);
    }
}

#[test]
fn pooling_the_completed_sets_is_rubins_rule() {
    let (data, spec) = small(150);
    let imputed = impute(&data, &spec, &OPTIONS, SEED).unwrap();
    let analysis = |c: &[Vec<f64>]| -> Result<Analysis, std::convert::Infallible> {
        let n = c[0].len() as f64;
        let mean = c[0].iter().sum::<f64>() / n;
        let var = c[0].iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
        Ok(Analysis::with_variance(mean, var / n))
    };
    let pooled = imputed
        .pool(Dfcom::finite(149.0).unwrap(), |t| analysis(&columns(t)))
        .unwrap();
    let (mut q, mut u) = (vec![], vec![]);
    for s in 0..OPTIONS.m {
        let a = analysis(&imputed.completed(s).unwrap()).unwrap();
        q.push(a.estimate());
        u.push(a.variance());
    }
    assert_eq!(
        pooled,
        rubin_values(&q, &u, Dfcom::finite(149.0).unwrap()).unwrap()
    );
    // The same analysis with its standard error pools to the same estimate.
    let by_se = imputed
        .pool(Dfcom::finite(149.0).unwrap(), |t| {
            analysis(&columns(t)).map(|a| Analysis::with_se(a.estimate(), a.se()))
        })
        .unwrap();
    assert_eq!(by_se.estimate(), pooled.estimate());
    assert!((by_se.total() - pooled.total()).abs() <= 1e-12 * pooled.total());
    let failing = |_: &Table<'_>| -> Result<Analysis, std::fmt::Error> { Err(std::fmt::Error) };
    assert!(matches!(
        imputed.pool(Dfcom::INFINITE, failing),
        Err(Error::Analysis { set: 0, .. })
    ));
    let negative = imputed
        .pool(Dfcom::INFINITE, |t| {
            analysis(&columns(t)).map(|a| Analysis::with_se(a.estimate(), -1.0))
        })
        .unwrap_err();
    assert_eq!(negative.code(), Concept::Domain);
    let vector = imputed
        .pool_vector(|t| {
            let a = analysis(&columns(t))?;
            Ok::<_, std::convert::Infallible>(VectorAnalysis {
                estimates: vec![a.estimate()],
                covariance: Covariance::from_values(1, &[a.variance()]).unwrap(),
            })
        })
        .unwrap();
    assert!((vector.estimate[0] - pooled.estimate()).abs() < 1e-15);
    let undefined = imputed
        .pool_vector(|t| {
            let a = analysis(&columns(t))?;
            Ok::<_, std::convert::Infallible>(VectorAnalysis {
                estimates: vec![a.estimate()],
                covariance: Covariance::new(1, vec![None]).unwrap(),
            })
        })
        .unwrap_err();
    assert!(matches!(undefined, Error::UndefinedCovariance { set: 0 }));
}

/// The data and the survival predictor refuse an empty, non-finite or short
/// column with the shared input codes. Neither needs sorted rows, so an
/// unsorted column is not a fault. An empty column beside a column with rows
/// is a length error.
#[test]
fn the_entry_points_refuse_bad_columns_with_the_shared_codes() {
    let (data, spec) = small(40);
    let columns: Vec<Vec<f64>> = (0..2)
        .map(|j| match &data.columns()[j] {
            Column::Continuous(v) => v.clone(),
            _ => unreachable!("the columns are continuous"),
        })
        .collect();
    let masks: Vec<Vec<bool>> = (0..2)
        .map(|j| (0..data.rows()).map(|r| data.missing(j).get(r)).collect())
        .collect();
    let with_empty_as_length = |bad: BadInput| match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    };
    // Column 1 is complete, so a NaN in it is an observed value.
    assert_rejects_bad_input_with_codes(
        "Incomplete::new and impute",
        with_empty_as_length,
        |bad| {
            if bad == BadInput::Unsorted {
                return None;
            }
            let spoiled = bad.column(&columns[1]);
            let mask = vec![false; spoiled.len()];
            Some(
                Incomplete::new(
                    vec![
                        Column::Continuous(columns[0].clone()),
                        Column::Continuous(spoiled),
                    ],
                    &[masks[0].clone(), mask],
                )
                .and_then(|data| impute(&data, &spec, &OPTIONS, SEED)),
            )
        },
    );
    let time: Vec<f64> = (0..20).map(|i| f64::from(i) / 4.0 + 0.5).collect();
    let status: Vec<i32> = (0..20).map(|i| i % 3 / 2).collect();
    assert_rejects_bad_input_with_codes("nelson_aalen", BadInput::code, |bad| {
        (bad != BadInput::Unsorted)
            .then(|| nelson_aalen(&bad.column(&time), &status, NelsonAalenTies::Efron))
    });
    assert_eq!(
        Incomplete::new(vec![], &[]).unwrap_err().code(),
        Concept::Empty
    );
}

#[test]
fn the_options_default_to_those_of_mice() {
    let options = ImputeOptions::default();
    assert_eq!((options.m, options.max_iterations), (5, 5));
}

/// Names are checked when given, and a name no column has is an error that
/// carries the name.
#[test]
fn columns_are_found_by_name() {
    let (data, _) = small(20);
    assert!(matches!(
        data.clone().with_names(&["x", "x"]),
        Err(Error::DuplicateName { .. })
    ));
    assert_eq!(
        data.clone().with_names(&["x"]).map_err(|e| e.code()).err(),
        Some(Concept::Length)
    );
    let named = data.with_names(&["x", "y"]).unwrap();
    assert_eq!(named.column("y").unwrap(), 1);
    let mut spec = ImputeModels::default_for(&named).unwrap();
    let unknown = spec.set_predictors(&named, "x", &["z"]).unwrap_err();
    assert_eq!(unknown.code(), Concept::NoColumn);
    assert!(matches!(unknown, Error::UnknownColumn { name } if name == "z"));
    let error = error_of(
        &named,
        &ImputeModels {
            methods: vec![None, None],
            ..spec.clone()
        },
        &OPTIONS,
    );
    assert_eq!(error.column().and_then(|j| named.name(j)), Some("x"));
    spec.set_method(&named, "x", ImputeMethod::Norm).unwrap();
    assert!(impute(&named, &spec, &OPTIONS, SEED).is_ok());
}
