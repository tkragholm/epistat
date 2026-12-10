//! Wall time and peak memory of the multi-state variances, the Markov test
//! and the Aalen-Johansen bootstrap on `N` people. The program makes its data
//! in memory. The driver and the environment are described in
//! `bench/tier1/common.rs`; there is no R counterpart.
//!
//! The data are an illness-death model on a daily grid over ten years:
//! everyone starts healthy at day 0, falls ill after an exponential time with
//! mean 3000 days or dies after one with mean 6000, and an ill person dies
//! after a further exponential time with mean 2000 days. Follow-up is censored
//! at a uniform time up to 3652 days. Two consecutive people form a family,
//! the cluster of every variance and of the bootstrap.
//!
//! Methods:
//!
//! * `ms_variance`: the occupation probabilities of the three states and
//!   their infinitesimal jackknife standard errors at every distinct time,
//!   with the restricted time in each state to five years.
//! * `aj_variance`: the first leg as competing risks (illness and death), the
//!   cumulative incidences and their standard errors.
//! * `markov_test`: the Titman-Putter test of death after illness, the
//!   qualifying states ill and healthy, 20 landmarks and `BOOT` replicates
//!   (default 200).
//! * `aj_bootstrap` and `aj_bootstrap_shared`: the cluster bootstrap of the
//!   incidence of illness by arm (odd and even people) in four cells (people
//!   by remainder modulo four, and everyone twice), `BOOT` replicates (default
//!   40), with the weights drawn per cell or shared.
//!
//! The numbers written are the estimates and standard errors at yearly times,
//! the test's statistics and p-values, and the draws' means with a checksum of
//! the bits of every draw, so two builds can be compared for equality.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "a benchmark program: people, rows and days are far below 2^32"
)]

#[path = "../../../bench/tier1/common.rs"]
mod common;

use common::{Lines, Rng};
use epistat_core::{Bootstrap, Seed};
use epistat_kernels::math;
use epistat_survival::aalen_johansen::Draw;
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aalen_johansen::{
    AalenJohansenOptions, AalenJohansenVarianceOptions, BootstrapOptions, RowWindows,
};
use epistat_survival::engine::markov::MarkovOptions;
use epistat_survival::engine::multistate::{MultistateOptions, OccupationVarianceOptions};

const SEED: u64 = 20_261_205;
const HORIZON: f64 = 3652.0;
const YEARS: [f64; 10] = [
    365.0, 730.0, 1095.0, 1461.0, 1826.0, 2191.0, 2556.0, 2922.0, 3287.0, 3652.0,
];

/// One row per leg: the first from healthy (state 1) and, for the people who
/// fall ill, a second from ill (state 2). `status` is the state entered, 0
/// when censored.
struct Legs {
    id: Vec<u32>,
    family: Vec<u32>,
    start: Vec<f64>,
    stop: Vec<f64>,
    status: Vec<i32>,
    istate: Vec<u32>,
}

fn day(rng: &mut Rng, mean: f64) -> f64 {
    (-math::ln(rng.uniform()) * mean).ceil().max(1.0)
}

fn legs(n: usize) -> Legs {
    let mut rng = Rng(SEED);
    let mut out = Legs {
        id: Vec::with_capacity(n + n / 2),
        family: Vec::with_capacity(n + n / 2),
        start: Vec::with_capacity(n + n / 2),
        stop: Vec::with_capacity(n + n / 2),
        status: Vec::with_capacity(n + n / 2),
        istate: Vec::with_capacity(n + n / 2),
    };
    let push = |out: &mut Legs, i: usize, start: f64, stop: f64, status: i32, from: u32| {
        out.id.push(i as u32);
        out.family.push((i / 2) as u32);
        out.start.push(start);
        out.stop.push(stop);
        out.status.push(status);
        out.istate.push(from);
    };
    for i in 0..n {
        let ill = day(&mut rng, 3000.0);
        let death = day(&mut rng, 6000.0);
        let censor = (rng.uniform() * HORIZON).ceil().max(1.0);
        let first = ill.min(death);
        if first > censor {
            push(&mut out, i, 0.0, censor, 0, 1);
            continue;
        }
        if death <= ill {
            push(&mut out, i, 0.0, death, 3, 1);
            continue;
        }
        push(&mut out, i, 0.0, ill, 2, 1);
        if ill < censor {
            let after = ill + day(&mut rng, 2000.0);
            let (stop, status) = if after <= censor {
                (after, 3)
            } else {
                (censor, 0)
            };
            push(&mut out, i, ill, stop, status, 2);
        }
    }
    out
}

/// The first leg of everyone, as competing risks: 1 illness, 2 death.
struct FirstLeg {
    stop: Vec<f64>,
    status: Vec<i32>,
    family: Vec<u32>,
    person: Vec<u32>,
}

fn first_leg(l: &Legs) -> FirstLeg {
    let rows: Vec<usize> = (0..l.id.len()).filter(|&r| l.istate[r] == 1).collect();
    FirstLeg {
        stop: rows.iter().map(|&r| l.stop[r]).collect(),
        status: rows.iter().map(|&r| (l.status[r] - 1).max(0)).collect(),
        family: rows.iter().map(|&r| l.family[r]).collect(),
        person: rows.iter().map(|&r| l.id[r]).collect(),
    }
}

fn replicates(default: usize) -> usize {
    std::env::var("BOOT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// FNV-1a over the bits of `values`, below 2^53 so that it prints exactly.
fn checksum(values: &[f64]) -> f64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in values {
        h ^= v.to_bits();
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    (h >> 11) as f64
}

fn ms_variance(l: &Legs, lines: &mut Lines) -> Vec<f64> {
    let data = SurvData::builder(&l.stop, &l.status)
        .entry(&l.start)
        .id(&l.id)
        .istate(&l.istate)
        .cluster(&l.family)
        .n_codes(3)
        .build()
        .expect("data");
    let mut times = l.stop.clone();
    times.sort_by(f64::total_cmp);
    times.dedup();
    let mut v = OccupationVarianceOptions::new(0.0);
    v.horizons = vec![epistat_core::Horizon::from(1826.0)];
    let (times_s, out) = common::timed(common::reps(), || {
        epistat_survival::engine::multistate::variance(
            &data,
            &times,
            &MultistateOptions::default(),
            &v,
        )
        .expect("variance")
    });
    let s = out.n_states();
    for at in YEARS {
        let k = times.partition_point(|&t| t <= at) - 1;
        for j in 0..s {
            lines.push(&format!("p{}_t{at}", j + 1), out.probabilities()[k * s + j]);
            lines.push(&format!("se{}_t{at}", j + 1), out.se()[k * s + j]);
            lines.push(&format!("se_time{}_t{at}", j + 1), out.se_time()[k * s + j]);
        }
    }
    lines.push("checksum_se", checksum(out.se()));
    lines.push("checksum_se_cumhaz", checksum(out.se_cumhaz()));
    lines.push("checksum_se_time", checksum(out.se_time()));
    lines.push_all("se_rmean", out.se_rmean());
    times_s
}

fn aj_variance(l: &Legs, lines: &mut Lines) -> Vec<f64> {
    let f = first_leg(l);
    let data = SurvData::builder(&f.stop, &f.status)
        .cluster(&f.family)
        .n_codes(2)
        .build()
        .expect("data");
    let v = AalenJohansenVarianceOptions {
        horizons: vec![epistat_core::Horizon::from(1826.0)],
        ..AalenJohansenVarianceOptions::default()
    };
    let (times_s, out) = common::timed(common::reps(), || {
        epistat_survival::engine::aalen_johansen::variance(
            &data,
            None,
            &AalenJohansenOptions::default(),
            &v,
        )
        .expect("variance")
    });
    for (k, cause) in out.causes().iter().enumerate() {
        lines.push(&format!("checksum_cif{cause}"), checksum(&out.cif()[k]));
        lines.push(
            &format!("checksum_se_cif{cause}"),
            checksum(&out.se_cif()[k]),
        );
        lines.push(
            &format!("checksum_se_cumhaz{cause}"),
            checksum(&out.se_cumhaz()[k]),
        );
        lines.push(
            &format!("checksum_se_time{cause}"),
            checksum(&out.se_time()[k]),
        );
        let last = out.se_cif()[k].len() - 1;
        lines.push(&format!("se_cif{cause}_last"), out.se_cif()[k][last]);
    }
    for g in out.groups() {
        lines.push_all("se_rmean", g.se_rmean());
    }
    times_s
}

fn markov_test(l: &Legs, lines: &mut Lines) -> Vec<f64> {
    let data = SurvData::builder(&l.stop, &l.status)
        .entry(&l.start)
        .id(&l.id)
        .istate(&l.istate)
        .n_codes(3)
        .build()
        .expect("data");
    let grid: Vec<f64> = (1..=20).map(|k| f64::from(k) * 150.0).collect();
    let boot = Bootstrap::new(replicates(200), Seed(SEED));
    let (times_s, out) = common::timed(common::reps(), || {
        epistat_survival::engine::markov::test(
            &data,
            &[2, 1],
            3,
            &grid,
            boot,
            &MarkovOptions::default(),
        )
        .expect("test")
    });
    for (j, (statistic, p)) in out.statistic().iter().zip(out.p_value()).enumerate() {
        lines.push_opt(&format!("statistic_{j}"), *statistic);
        lines.push_opt(&format!("p_value_{j}"), *p);
    }
    times_s
}

fn aj_bootstrap(l: &Legs, draw: Draw, lines: &mut Lines) -> Vec<f64> {
    let f = first_leg(l);
    let n = f.stop.len();
    let data = SurvData::builder(&f.stop, &f.status)
        .cluster(&f.family)
        .n_codes(2)
        .build()
        .expect("data");
    let exposed: Vec<bool> = f.person.iter().map(|&p| p % 2 == 1).collect();
    // Four cells: the people by remainder modulo four, two at a time, and
    // everyone twice over.
    let mut rows = Vec::new();
    let mut offsets = vec![0u32];
    for cell in 0..2u32 {
        rows.extend((0..n as u32).filter(|&r| (f.person[r as usize] / 2) % 2 == cell));
        offsets.push(rows.len() as u32);
    }
    for _ in 0..2 {
        rows.extend(0..n as u32);
        offsets.push(rows.len() as u32);
    }
    let cells = RowWindows::new(rows, offsets, n, "cell").expect("cells");
    let boot = replicates(40);
    let ages = YEARS.to_vec();
    let (times_s, (yes, no, ok)) = common::timed(common::reps(), || {
        epistat_survival::engine::aalen_johansen::bootstrap(
            &data,
            &exposed,
            &cells,
            Bootstrap::new(boot, Seed(SEED)),
            &ages,
            1,
            &BootstrapOptions::new(draw),
        )
        .expect("bootstrap")
    });
    assert!(ok.iter().all(|&e| e));
    for (name, arm) in [("arm1", &yes), ("arm0", &no)] {
        lines.push(&format!("checksum_{name}"), checksum(arm));
        for (a, at) in ages.iter().enumerate() {
            let v = &arm[a * boot..(a + 1) * boot];
            lines.push(
                &format!("mean_{name}_t{at}"),
                v.iter().sum::<f64>() / boot as f64,
            );
        }
    }
    times_s
}

fn main() {
    let (method, n) = (common::method(), common::size());
    let l = legs(n);
    let mut lines = Lines::default();
    let times = match method.as_str() {
        "ms_variance" => ms_variance(&l, &mut lines),
        "aj_variance" => aj_variance(&l, &mut lines),
        "markov_test" => markov_test(&l, &mut lines),
        "aj_bootstrap" => aj_bootstrap(&l, Draw::PerCell, &mut lines),
        "aj_bootstrap_shared" => aj_bootstrap(&l, Draw::Shared, &mut lines),
        _ => panic!("unknown method {method}"),
    };
    common::finish(&method, n, &times, &lines);
}
