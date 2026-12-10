//! The `CloneCensorWeight` specification on the person-period table of
//! `data/clone_censor_weight.R`: the deviation weights, the outcome model with
//! the follow-up time by strategy, R's `arm:period`, and the cumulative
//! incidence against the base-R reference, and the terms of the deviation
//! model given per strategy.
//!
//! The tolerances are those of `r_clone_censor_weight.rs`, which checks the
//! same reference through the engine: weights within `1e-9`, the outcome
//! coefficients, covariance and cumulative incidence within `1e-8`.

#![expect(clippy::cast_precision_loss, reason = "periods are small integers")]

use crate::ccw_run;
use epistat_core::Table;
use epistat_linalg::design::Terms;
use epistat_survival::weighting::CloneCensorWeight;
use epistat_survival::weighting::trials::TimeTrend;

fn worst(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// The person-period table with the period, and its square, as numeric
/// columns for the deviation models.
fn table(r: &ccw_run::Reference) -> Table<'static> {
    let t: Vec<f64> = r.input.period.iter().map(|&p| p as f64).collect();
    let t2: Vec<f64> = t.iter().map(|&p| p * p).collect();
    Table::builder()
        .col("id", r.input.id.clone())
        .col("period", r.input.period.clone())
        .col("treatment", r.input.treatment.clone())
        .col("outcome", r.input.outcome.clone())
        .col("l", r.input.l.clone())
        .col("l0", r.input.l0.clone())
        .col("t", t)
        .col("t2", t2)
        .build()
        .unwrap()
}

/// The analysis of the reference: start within the grace period and stay
/// on treatment against never starting, with stabilised weights.
fn spec(r: &ccw_run::Reference) -> CloneCensorWeight {
    CloneCensorWeight::new(
        "id",
        "period",
        "treatment",
        "outcome",
        ccw_run::strategies(r.grace),
    )
    .denominator_terms(["l", "l0", "t", "t2"])
    .numerator_terms("t")
}

/// `outcome ~ arm + period + I(period^2) + arm:period` with the weights of
/// `dev ~ l + l0 + period + I(period^2)` over `dev ~ period`, fitted per
/// strategy on its rows at risk.
#[test]
fn the_specification_agrees_with_the_reference() {
    let r = ccw_run::load();
    let data = table(&r);
    let fit = spec(&r).interaction(TimeTrend::Linear).fit(&data).unwrap();
    assert_eq!(
        fit.names(),
        [
            "(Intercept)",
            "strategy1",
            "followup_time",
            "I(followup_time^2)",
            "strategy1:followup_time"
        ]
    );
    let k = &r.clones;
    let c = fit.clones();
    assert_eq!(
        c.row(),
        k.row
            .iter()
            .map(|&v| u32::try_from(v).unwrap())
            .collect::<Vec<_>>()
    );
    assert_eq!(c.arm(), k.arm);
    assert!(worst(fit.deviation_weights().probability(), &k.pd) < 1e-10);
    assert!(worst(fit.deviation_weights().weight(), &k.weight) < 1e-9);
    assert!(worst(fit.msm().estimates(), &r.msm_coef) < 1e-8);
    let covariance: Vec<f64> = fit
        .msm()
        .covariance()
        .as_slice()
        .iter()
        .map(|v| v.unwrap())
        .collect();
    assert!(worst(&covariance, &r.msm_vcov) < 1e-8);
    let curve = fit.cumulative_incidence(r.times.len()).unwrap();
    let m = r.times.len();
    assert_eq!(curve.estimate().len(), 2 * m);
    assert!(worst(&curve.estimate()[..m], &r.cum_inc_0) < 1e-8);
    assert!(worst(&curve.estimate()[m..], &r.cum_inc_1) < 1e-8);
}

/// Each strategy's deviation model is fitted on its own rows, so terms
/// given per strategy give each strategy the model the same terms give it
/// for every strategy, to the bit.
#[test]
fn terms_per_strategy_give_each_strategy_its_own_model() {
    let r = ccw_run::load();
    let data = table(&r);
    let grace = Terms::from(["l", "l0", "t", "t2"]);
    let never = Terms::from(["l", "t"]);
    let both = spec(&r)
        .strategy_terms([grace.clone(), never.clone()])
        .fit(&data)
        .unwrap();
    let all_grace = spec(&r).denominator_terms(grace).fit(&data).unwrap();
    let all_never = spec(&r).denominator_terms(never).fit(&data).unwrap();
    let estimates = both.deviation_weights().estimates();
    assert_eq!(estimates[0], all_grace.deviation_weights().estimates()[0]);
    assert_eq!(estimates[1], all_never.deviation_weights().estimates()[1]);
    assert_eq!(estimates[0].len(), 5);
    assert_eq!(estimates[1].len(), 3);
    let arm = both.clones().arm();
    for (i, &a) in arm.iter().enumerate() {
        let alone = if a == 0 { &all_grace } else { &all_never };
        assert_eq!(
            both.deviation_weights().weight()[i].to_bits(),
            alone.deviation_weights().weight()[i].to_bits(),
            "clone row {i}"
        );
    }
}

/// One list of terms per strategy, no more and no fewer.
#[test]
fn terms_for_another_number_of_strategies_are_refused() {
    let r = ccw_run::load();
    let data = table(&r);
    let error = spec(&r)
        .strategy_terms([Terms::from("l")])
        .fit(&data)
        .unwrap_err()
        .into_error();
    assert!(
        matches!(error, epistat_survival::Error::Options(_)),
        "{error:?}"
    );
}
