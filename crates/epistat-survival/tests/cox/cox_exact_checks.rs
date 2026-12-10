//! Exact ties checked against enumeration of the subsets of the risk sets, the
//! cases `coxph` refuses, and `clogit`'s input rules.

use crate::common::fit;
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_survival::CoxTies;
use epistat_survival::clogit::ClogitMethod;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::clogit::MatchedSets;
use epistat_survival::engine::cox::score_residuals;

/// The log partial likelihood at `beta` by listing every subset of the risk
/// set at each event time, which shares no code with the recursion.
fn enumerated_loglik(
    start: &[f64],
    stop: &[f64],
    event: &[bool],
    stratum: &[u32],
    x: &Mat<f64>,
    beta: &[f64],
) -> f64 {
    let eta = |i: usize| (0..beta.len()).map(|j| x[(i, j)] * beta[j]).sum::<f64>();
    let mut total = 0.0;
    let mut strata: Vec<u32> = stratum.to_vec();
    strata.sort_unstable();
    strata.dedup();
    for s in strata {
        let rows: Vec<usize> = (0..stop.len()).filter(|&i| stratum[i] == s).collect();
        let mut times: Vec<f64> = rows
            .iter()
            .filter(|&&i| event[i])
            .map(|&i| stop[i])
            .collect();
        times.sort_by(f64::total_cmp);
        times.dedup();
        for t in times {
            let dying: Vec<usize> = rows
                .iter()
                .copied()
                .filter(|&i| event[i] && stop[i].total_cmp(&t).is_eq())
                .collect();
            let risk: Vec<usize> = rows
                .iter()
                .copied()
                .filter(|&i| start[i] < t && stop[i] >= t)
                .collect();
            let d = dying.len();
            let mut d0 = 0.0;
            for mask in 0u32..(1 << risk.len()) {
                if mask.count_ones() as usize == d {
                    d0 += math::exp(
                        (0..risk.len())
                            .filter(|k| mask >> k & 1 == 1)
                            .map(|k| eta(risk[k]))
                            .sum::<f64>(),
                    );
                }
            }
            total += dying.iter().map(|&i| eta(i)).sum::<f64>() - math::ln(d0);
        }
    }
    total
}

#[test]
fn loglik_equals_the_enumeration() {
    // Tied times in three strata, with entry times, a time with three events
    // and times with two.
    let stop = [
        2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0, 5.0, 2.0, 2.0, 3.0, 4.0, 4.0, 6.0, 2.0, 3.0, 3.0, 5.0,
        5.0, 6.0,
    ];
    let start = [
        0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        0.0, 4.0,
    ];
    let event = [
        true, true, true, true, true, false, true, true, true, true, false, true, true, false,
        true, true, false, true, true, true,
    ];
    let stratum = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2];
    let x = Mat::from_fn(20, 2, |i, j| {
        let v = math::sin(i as f64 * 0.7 + j as f64 * 1.3);
        if j == 0 { v } else { v * 0.5 + (i % 3) as f64 }
    });
    let status: Vec<i32> = event.iter().map(|&e| i32::from(e)).collect();
    let data = SurvData::builder(&stop, &status)
        .entry(&start)
        .strata(&stratum)
        .build()
        .unwrap();
    for beta in [[0.0, 0.0], [0.4, -0.3], [-1.2, 0.8]] {
        let options = crate::common::cox()
            .ties(CoxTies::Exact)
            .start(beta.to_vec())
            .max_iterations(0);
        let model = fit(&data, x.as_ref(), &options).unwrap();
        let expected = enumerated_loglik(&start, &stop, &event, &stratum, &x, &beta);
        let got = model.log_likelihood().unwrap();
        // About 2^10 subsets are added at the largest risk set.
        assert!(
            (got - expected).abs() <= 1024.0 * f64::EPSILON * expected.abs().max(1.0),
            "{beta:?}: {got} {expected}"
        );
    }
}

#[test]
fn one_event_per_time_is_the_breslow_fit() {
    let stop: Vec<f64> = (1..=12).map(f64::from).collect();
    let status = [1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1];
    let x = Mat::from_fn(12, 1, |i, _| ((i * 7 % 5) as f64) - 1.5);
    let data = SurvData::builder(&stop, &status).build().unwrap();
    let run = |ties| fit(&data, x.as_ref(), &crate::common::cox().ties(ties)).unwrap();
    let exact = run(CoxTies::Exact);
    let breslow = run(CoxTies::Breslow);
    assert_eq!(exact.estimates(), breslow.estimates());
    assert_eq!(exact.log_likelihood(), breslow.log_likelihood());
}

#[test]
fn what_coxph_refuses_is_an_error() {
    let stop = [1.0, 1.0, 2.0, 3.0];
    let status = [1, 1, 1, 0];
    let weight = [1.0, 2.0, 1.0, 1.0];
    let cluster = [0, 0, 1, 1];
    let x = Mat::from_fn(4, 1, |i, _| i as f64);
    let exact = crate::common::cox().ties(CoxTies::Exact);
    let weighted = SurvData::builder(&stop, &status)
        .weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .build()
        .unwrap();
    assert!(fit(&weighted, x.as_ref(), &exact).is_err());
    let clustered = SurvData::builder(&stop, &status)
        .cluster(&cluster)
        .build()
        .unwrap();
    assert!(fit(&clustered, x.as_ref(), &exact).is_err());
    let plain = SurvData::builder(&stop, &status).build().unwrap();
    assert!(score_residuals(&plain, x.as_ref(), &[Some(0.1)], &exact).is_err());
    // A weight of 0 drops the row; weights of 1 are fine.
    let zero = [1.0, 1.0, 1.0, 0.0];
    let dropped = SurvData::builder(&stop, &status)
        .weights(epistat_survival::CaseWeights::new(&zero).unwrap())
        .build()
        .unwrap();
    let model = fit(&dropped, x.as_ref(), &exact).unwrap();
    assert_eq!((model.n_rows(), model.n_used()), (4, 3));
}

#[test]
fn clogit_rules() {
    let case = [true, false, false, true, false];
    let set = [1, 1, 1, 2, 2];
    let x = Mat::from_fn(5, 1, |i, _| [0.5, -0.2, 1.1, 0.9, 0.1][i]);
    let model = crate::common::clogit_fit(
        &MatchedSets::new(&case, &set),
        x.as_ref(),
        &crate::common::clogit(),
    )
    .unwrap();
    assert_eq!((model.n_rows(), model.n_events()), (5, 2.0));
    assert!(
        crate::common::clogit_fit(
            &MatchedSets::new(&case[..4], &set),
            x.as_ref(),
            &crate::common::clogit()
        )
        .is_err()
    );
    let weight = [1.0, 1.0, 1.0, 2.0, 1.0];
    let weighted = MatchedSets::new(&case, &set).weight(&weight);
    assert!(crate::common::clogit_fit(&weighted, x.as_ref(), &crate::common::clogit()).is_err());
    let approximate = crate::common::clogit().method(ClogitMethod::Approximate);
    assert!(crate::common::clogit_fit(&weighted, x.as_ref(), &approximate).is_ok());
    let cluster = [0, 0, 0, 1, 1];
    let clustered = MatchedSets::new(&case, &set).cluster(&cluster);
    assert!(crate::common::clogit_fit(&clustered, x.as_ref(), &crate::common::clogit()).is_err());
    // No case at all gives no estimate, as in the Cox fit.
    let none = crate::common::clogit_fit(
        &MatchedSets::new(&[false; 5], &set),
        x.as_ref(),
        &crate::common::clogit(),
    )
    .unwrap();
    assert!(none.estimates()[0].is_none());
}

/// Eighty children in one matched set: no event among the 44 unexposed, so
/// the likelihood rises without limit in `exposed`, and `young` has a finite
/// estimate. `clogit(event ~ exposed + young + strata(set))` of R survival
/// 3.8.13 warns that the coefficient of `exposed` may be infinite and gives
/// `young` 0.552881022883913 with standard error 0.906010249359345.
#[test]
fn clogit_keeps_the_column_that_does_not_diverge() {
    use epistat_core::{FitError, FitPolicy, Fitted, Table, VarianceKind};
    use epistat_linalg::design::Terms;
    use epistat_survival::clogit::Clogit;

    let (n, y) = ([26, 18, 14, 22], [0, 0, 2, 5]);
    let (mut exposed, mut young, mut event) = (vec![], vec![], vec![]);
    for cell in 0..4 {
        for i in 0..n[cell] {
            exposed.push(f64::from(u8::from(cell >= 2)));
            young.push(f64::from(u8::from(cell % 2 == 1)));
            event.push(i32::from(i < y[cell]));
        }
    }
    let set = vec![1; event.len()];
    let data = Table::builder()
        .col("event", &event)
        .col("set", &set)
        .col("exposed", &exposed)
        .col("young", &young)
        .build()
        .unwrap();
    let spec = Clogit::new()
        .outcome("event")
        .strata("set")
        .terms(Terms::new().numeric("exposed").numeric("young"));
    assert!(matches!(spec.fit(&data), Err(FitError::Refused(_))));

    let fit = spec
        .policy(FitPolicy::strict().accept_separation())
        .fit(&data)
        .unwrap();
    assert_eq!(fit.monotone_columns(), [0]);
    assert!(!fit.converged());
    let convergence = fit.diagnostics().convergence().unwrap();
    assert!(convergence.converged);
    assert_eq!(fit.estimates()[0], None);
    let young = fit.estimates()[1].unwrap();
    let se = fit.se(VarianceKind::ModelBased).unwrap()[1].unwrap();
    assert!((young - 0.552_881_022_883_913).abs() < 1e-6, "{young}");
    assert!((se - 0.906_010_249_359_345).abs() < 1e-6, "{se}");
}
