//! Properties and refusals of `rmst::rmst2` that no R run is needed for.

#![expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the weights are whole numbers"
)]

use epistat_survival::SurvData;
use epistat_survival::rmst::{RmstOptions, Tau};

fn two_arms() -> (Vec<f64>, Vec<i32>, Vec<u32>) {
    let stop = vec![1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 1.0, 2.0, 3.0, 3.0, 6.0, 7.0];
    let status = vec![1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1];
    let arm = vec![4, 4, 4, 4, 4, 4, 9, 9, 9, 9, 9, 9];
    (stop, status, arm)
}

#[test]
fn a_horizon_of_zero_leaves_every_ratio_undefined() {
    let (stop, status, arm) = two_arms();
    let data = SurvData::builder(&stop, &status).build().unwrap();
    let r =
        epistat_survival::rmst::estimate(&data, &arm, &RmstOptions::new(Tau::Fixed(0.0))).unwrap();
    assert_eq!(r.group0.rmst.to_bits(), 0.0f64.to_bits());
    assert_eq!(r.difference.estimate, Some(0.0));
    // 0 / 0: no statistic and so no p-value.
    assert_eq!(r.difference.p_value, None);
    for c in [r.ratio, r.loss_ratio] {
        assert_eq!(c.estimate, None);
        assert_eq!(c.lower, None);
        assert_eq!(c.p_value, None);
    }
}

#[test]
fn whole_number_weights_act_as_counts() {
    let (stop, status, arm) = two_arms();
    let weight: Vec<f64> = (0..stop.len()).map(|i| 1.0 + (i % 3) as f64).collect();
    let weighted = SurvData::builder(&stop, &status)
        .case_weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .build()
        .unwrap();
    let (mut s2, mut st2, mut a2) = (vec![], vec![], vec![]);
    for i in 0..stop.len() {
        for _ in 0..weight[i] as usize {
            s2.push(stop[i]);
            st2.push(status[i]);
            a2.push(arm[i]);
        }
    }
    let repeated = SurvData::builder(&s2, &st2).build().unwrap();
    let opts = RmstOptions::new(Tau::Fixed(3.5));
    let (a, b) = (
        epistat_survival::rmst::estimate(&weighted, &arm, &opts).unwrap(),
        epistat_survival::rmst::estimate(&repeated, &a2, &opts).unwrap(),
    );
    for (x, y) in [
        (a.group0.rmst, b.group0.rmst),
        (a.group1.rmst, b.group1.rmst),
        (a.group0.se.unwrap(), b.group0.se.unwrap()),
        (a.group1.se.unwrap(), b.group1.se.unwrap()),
        (
            a.difference.estimate.unwrap(),
            b.difference.estimate.unwrap(),
        ),
    ] {
        assert!((x - y).abs() <= 1e-13 * y.abs().max(1.0), "{x} against {y}");
    }
}

#[test]
fn the_rows_of_weight_zero_are_not_used() {
    let (stop, status, arm) = two_arms();
    let mut weight = vec![1.0; stop.len()];
    weight[5] = 0.0;
    let data = SurvData::builder(&stop, &status)
        .case_weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .build()
        .unwrap();
    let r =
        epistat_survival::rmst::estimate(&data, &arm, &RmstOptions::new(Tau::Fixed(3.0))).unwrap();
    assert_eq!((r.n_rows, r.n_used), (12, 11));
    assert_eq!(r.group0.n, 5);
}

#[test]
fn refusals() {
    let (stop, status, arm) = two_arms();
    let ok = SurvData::builder(&stop, &status).build().unwrap();
    // Both arms end in an event, at 5 and at 7, so both curves are determined
    // beyond their last time and the horizon is limited by the later of them.
    let r = epistat_survival::rmst::estimate(&ok, &arm, &RmstOptions::new(Tau::Largest)).unwrap();
    assert_eq!(r.tau.to_bits(), 7.0f64.to_bits());
    assert!(r.group0.ends_in_event && r.group1.ends_in_event);
    assert!(
        epistat_survival::rmst::estimate(&ok, &arm, &RmstOptions::new(Tau::Fixed(7.5))).is_err()
    );
    assert!(
        epistat_survival::rmst::estimate(&ok, &arm, &RmstOptions::new(Tau::Fixed(f64::NAN)))
            .is_err()
    );
    assert!(
        epistat_survival::rmst::estimate(&ok, &arm, &RmstOptions::new(Tau::Fixed(-1.0))).is_err()
    );
    // One group, three groups, a group with only rows of weight 0, and two
    // event codes.
    let one = SurvData::builder(&stop, &status).build().unwrap();
    assert!(
        epistat_survival::rmst::estimate(&one, &[0u32; 12], &RmstOptions::new(Tau::Largest))
            .is_err()
    );
    let three: Vec<u32> = (0..12).map(|i| i % 3).collect();
    let many = SurvData::builder(&stop, &status).build().unwrap();
    assert!(
        epistat_survival::rmst::estimate(&many, &three, &RmstOptions::new(Tau::Largest)).is_err()
    );
    let weight: Vec<f64> = arm
        .iter()
        .map(|&a| if a == 9 { 0.0 } else { 1.0 })
        .collect();
    let empty = SurvData::builder(&stop, &status)
        .case_weights(epistat_survival::CaseWeights::new(&weight).unwrap())
        .build()
        .unwrap();
    assert!(
        epistat_survival::rmst::estimate(&empty, &arm, &RmstOptions::new(Tau::Largest)).is_err()
    );
    let causes = vec![1, 2, 0, 1, 2, 1, 1, 0, 2, 1, 0, 1];
    let competing = SurvData::builder(&stop, &causes)
        .n_codes(2)
        .build()
        .unwrap();
    assert!(
        epistat_survival::rmst::estimate(&competing, &arm, &RmstOptions::new(Tau::Largest))
            .is_err()
    );
}

/// A curve that ends in a censoring is determined only to its last time.
#[test]
fn a_curve_ending_in_censoring_limits_the_horizon() {
    let stop = vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 5.0, 6.0];
    let status = vec![1, 1, 1, 0, 1, 0, 1, 1];
    let arm = vec![0, 0, 0, 0, 1, 1, 1, 1];
    let data = SurvData::builder(&stop, &status).build().unwrap();
    let r = epistat_survival::rmst::estimate(&data, &arm, &RmstOptions::new(Tau::Largest)).unwrap();
    // Arm 0 is censored at 4, arm 1 ends in an event at 6.
    assert_eq!(r.tau.to_bits(), 4.0f64.to_bits());
    assert!(!r.group0.ends_in_event && r.group1.ends_in_event);
    assert!(
        epistat_survival::rmst::estimate(&data, &arm, &RmstOptions::new(Tau::Fixed(4.5))).is_err()
    );
}

/// With negative times the curves start at the smallest time, and the time
/// lost is the area above the curve from there, as `rmst2` gives it:
///
/// ```r
/// time <- c(-3, -1, 2, 3, 4, 5, 6, 7, 8, 9, -2, 1, 2.5, 3.5, 5, 6.5, 7.5, 8.5, 9.5, 10)
/// status <- c(1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1)
/// arm <- rep(0:1, each = 10)
/// survRM2::rmst2(time, status, arm, tau = 7)  # survRM2 1.0.5
/// ```
#[test]
fn the_time_lost_is_counted_from_the_origin_of_negative_times() {
    use epistat_core::Table;
    use epistat_survival::{Rmst, Surv};

    let time = [
        -3.0, -1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, -2.0, 1.0, 2.5, 3.5, 5.0, 6.5, 7.5,
        8.5, 9.5, 10.0,
    ];
    let status = [1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1];
    let arm: Vec<&str> = (0..20).map(|i| if i < 10 { "0" } else { "1" }).collect();
    let data = Table::builder()
        .col("time", time)
        .col("status", status)
        .col("arm", arm)
        .build()
        .unwrap();
    let fit = Rmst::new(Surv::right("time", "status"))
        .treatment("arm")
        .horizon(7.0)
        .fit(&data)
        .unwrap();
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-6, "{a} against {b}");
    // RMST.arm0$rmtl and RMST.arm1$rmtl of rmst2.
    close(fit.group0().rmtl(), 2.218_75);
    close(fit.group0().rmtl_lower().unwrap(), 0.242_019_1);
    close(fit.group0().rmtl_upper().unwrap(), 4.195_480_9);
    close(fit.group1().rmtl(), 1.867_5);
    close(fit.group1().rmtl_lower().unwrap(), 0.045_707_32);
    close(fit.group1().rmtl_upper().unwrap(), 3.689_292_68);
    // RMTL (arm=1)/(arm=0) of unadjusted.result.
    let ratio = fit.loss_ratio().unwrap();
    close(ratio.estimate, 0.841_690_1);
    let interval = ratio.interval.unwrap();
    close(interval.lower.unwrap(), 0.224_590_8);
    close(interval.upper.unwrap(), 3.154_368_6);
    // The restricted means are areas from the origin, -3, which rmst2 does
    // not use, as survfit's rmean does for the two arms.
    close(fit.group0().rmst(), 7.781_25);
    close(fit.group1().rmst(), 8.132_5);
}
