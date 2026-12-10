//! `rmst2` gives identical bits in rayon pools of 1, 2, 3, 4 and 8 threads, on
//! tied times with delayed entry, case weights, some of weight 0, and subjects
//! with several rows.

#![expect(
    clippy::cast_possible_truncation,
    reason = "the grid values and counts are far below the limits of the casts"
)]

use epistat_rng::Stream;
use epistat_survival::Seed;
use epistat_survival::engine::SurvData;
use epistat_survival::rmst::{Rmst2, RmstHorizon};
use epistat_testkit::{POOLS, absent, assert_same_on_pools};

fn flatten(r: &Rmst2, out: &mut Vec<f64>) {
    out.extend([
        r.tau(),
        r.tau_largest(),
        r.n_rows() as f64,
        r.n_used() as f64,
    ]);
    for g in [&r.group0(), &r.group1()] {
        out.extend([
            g.group().parse::<f64>().unwrap(),
            g.n() as f64,
            g.rmst(),
            g.se().unwrap(),
            g.rmst_lower().unwrap(),
            g.rmst_upper().unwrap(),
            g.rmtl(),
            g.rmtl_lower().unwrap(),
            g.rmtl_upper().unwrap(),
            g.last_time(),
            f64::from(u8::from(g.ends_in_event())),
        ]);
    }
    for c in [
        &crate::common::parts(Some(&r.contrast().difference)),
        &crate::common::parts(r.contrast().ratio.as_ref()),
        &crate::common::parts(r.loss_ratio()),
    ] {
        let crate::common::ContrastParts {
            estimate,
            se,
            lower,
            upper,
            p_value,
            ..
        } = *c;
        out.extend([
            absent(estimate),
            absent(se),
            absent(lower),
            absent(upper),
            absent(p_value),
        ]);
    }
}

#[test]
fn rmst2_does_not_depend_on_the_number_of_threads() {
    let n = 4001;
    let mut rng = Stream::seeded(Seed(41));
    let (mut start, mut stop, mut status, mut weight, mut arm, mut id) =
        (vec![], vec![], vec![], vec![], vec![], vec![]);
    for row in 0..n {
        let s = (rng.uniform() * 30.0).floor() / 10.0;
        start.push(s);
        stop.push(s + 0.1 + (rng.exp1() * 40.0).floor() / 10.0);
        status.push(i32::from(rng.below(10) < 4));
        weight.push(if rng.below(25) == 0 {
            0.0
        } else {
            0.5 + rng.uniform() * 2.0
        });
        arm.push(5 * rng.below(2) as u32 + 2);
        id.push((row / 2) as u32);
    }
    // A subject belongs to one arm.
    for row in (1..n).step_by(2) {
        arm[row] = arm[row - 1];
    }
    for with_start in [false, true] {
        let mut builder = SurvData::builder(&stop, &status)
            .weights(epistat_survival::CaseWeights::new(&weight).unwrap())
            .id(&id);
        if with_start {
            builder = builder.entry(&start);
        }
        let data = builder.build().unwrap();
        for tau in [RmstHorizon::from(2.0), RmstHorizon::from(5.0)] {
            assert_same_on_pools(&POOLS, || {
                let mut out = Vec::new();
                match crate::common::rmst().horizon(tau).fit_data(&data, &arm) {
                    Ok(r) => flatten(&r, &mut out),
                    Err(_) => out.push(absent(None)),
                }
                out
            });
        }
        let r = crate::common::rmst()
            .horizon(RmstHorizon::from(2.0))
            .fit_data(&data, &arm)
            .unwrap();
        assert_eq!((r.group0().group(), r.group1().group()), ("2", "7"));
    }
}
