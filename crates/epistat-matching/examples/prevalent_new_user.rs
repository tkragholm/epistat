//! The prevalent new-user design of Suissa, Moodie and Dell'Aniello on a
//! small simulated cohort, with risk-set matching on the time since the
//! start of the prior drug.
//!
//! ```text
//! cargo run -p epistat-matching --example prevalent_new_user
//! ```
//!
//! # The design
//!
//! Everyone in the cohort starts a prior drug A. Some later add or switch to
//! a drug B. The new-user design of Ray keeps only those who start B without
//! ever having taken A, and so loses the patients for whom B is most often
//! prescribed. The prevalent new-user design keeps them: each patient who
//! moves to B after `d` days on A is compared with a patient who has also
//! taken A for `d` days and is still on A alone. The comparator is drawn from
//! the exposure set of the switcher, the patients on A alone at the same
//! time since their own start of A, and is matched on a time-conditional
//! propensity score, the probability of moving to B at that time given the
//! covariates.
//!
//! # How it maps onto risk-set matching
//!
//! An exposure set is a risk set on the time since the start of A, so the
//! design is risk-set matching with the dates measured from each patient's
//! own start of A rather than from 1970-01-01:
//!
//! ```text
//! birth            0, the start of A
//! index date       the day B starts, minus the start of A; none if never
//! comparator until the day A stops, minus the start of A
//! death            the day of death, minus the start of A
//! residence        the day of emigration, minus the start of A
//! ```
//!
//! On that scale a control drawn on a switcher's index date has taken A for
//! as long as the switcher, is alive, resident, still on A and has not yet
//! moved to B. A patient who moves to B later can be a comparator before
//! that, as the design allows. Calendar time, which the shift removes, comes
//! back as a caliper on the calendar date of the start of A.
//!
//! The time-conditional propensity score is the linear predictor of a Cox
//! model of the time from the start of A to the start of B, censored where
//! A stops, at death and at emigration, on the baseline covariates. Its
//! partial likelihood is the conditional logistic likelihood of the move
//! to B within the full exposure sets, the model Suissa and colleagues fit.
//! The match takes a comparator at random among those within a caliper of
//! 0.2 standard deviations of the score, where the paper takes the
//! nearest; with a narrow caliper the two differ little.
//!
//! With covariates measured at the start of A, the score is one number per
//! patient. Covariates that change over time make it depend on the exposure
//! set as well, and the score is then fitted to the exposure sets in
//! person-period form, outside this example.
//!
//! # References
//!
//! 1. Suissa S, Moodie EEM, Dell'Aniello S. Prevalent new-user cohort
//!    designs for comparative drug effect studies by time-conditional
//!    propensity scores. Pharmacoepidemiol Drug Saf. 2017;26(4):459-68.
//! 2. Ray WA. Evaluating medication effects outside of clinical trials:
//!    new-user designs. Am J Epidemiol. 2003;158(9):915-20.

use epistat_core::Table;
use epistat_kernels::math;
use epistat_matching::engine::{DateCol, Residence, RiskSetCohort};
use epistat_matching::prelude::*;
use epistat_matching::risk_set::{Pass, Ratio};
use epistat_matching::treatment::Covariates;
use epistat_rng::Stream;
use epistat_survival::{Cox, Surv};

/// Days from 1970-01-01 to 2010-01-01.
const FIRST_START: i64 = 14_610;
/// The end of follow-up, 2020-01-01, in days since 1970-01-01.
const END: i64 = 18_262;

fn days(value: f64) -> i64 {
    // Durations here are below 10^5 days.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a small whole number of days"
    )]
    let whole = value.floor() as i64;
    whole
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = 4_000_usize;
    let mut draws = Stream::seeded(Seed(20_261_204));
    let mut start = Vec::with_capacity(n);
    let mut age = Vec::with_capacity(n);
    let mut female = Vec::with_capacity(n);
    let mut severity = Vec::with_capacity(n);
    let mut index = Vec::with_capacity(n);
    let mut stop = Vec::with_capacity(n);
    let mut death = Vec::with_capacity(n);
    let mut emigration = Vec::with_capacity(n);
    for _ in 0..n {
        let s = FIRST_START + i64::try_from(draws.below(6 * 365)).expect("a small day");
        let a = 45.0 + 12.0 * draws.normal();
        let f = draws.uniform() < 0.45;
        let v = draws.normal();
        // Older and more severe patients move to B sooner.
        let rate =
            1.0 / 1_500.0 * math::exp(0.03 * (a - 45.0) + 0.6 * v - 0.2 * f64::from(u8::from(f)));
        let to_b = days(-math::ln(draws.uniform()) / rate);
        let to_stop = days(-math::ln(draws.uniform()) * 2_500.0);
        let to_death =
            days(-math::ln(draws.uniform()) / (1.0 / 9_000.0 * math::exp(0.06 * (a - 45.0))));
        let to_emigration = days(-math::ln(draws.uniform()) * 20_000.0);
        let horizon = END - s;
        // The day B starts is seen only while on A, alive, resident and
        // before the end of follow-up.
        let seen = to_b < to_stop.min(to_death).min(to_emigration).min(horizon);
        start.push(s);
        age.push(a);
        female.push(if f { "F" } else { "M" });
        severity.push(v);
        index.push(seen.then_some(to_b));
        stop.push((to_stop < horizon).then_some(to_stop));
        death.push((to_death < horizon).then_some(to_death));
        emigration.push((to_emigration < horizon).then_some(to_emigration));
    }
    let ids: Vec<String> = (1..=n).map(|i| format!("p{i:04}")).collect();

    // The time-conditional propensity score: a Cox model of the time from
    // the start of A to the start of B.
    let mut time = Vec::with_capacity(n);
    let mut moved = Vec::with_capacity(n);
    for i in 0..n {
        let censor = [stop[i], death[i], emigration[i], Some(END - start[i])]
            .into_iter()
            .flatten()
            .min()
            .expect("the end of follow-up");
        let t = index[i].unwrap_or(censor);
        // The day itself, plus a half so that a move on day 0 has positive time.
        #[expect(clippy::cast_precision_loss, reason = "a small whole number of days")]
        time.push(t as f64 + 0.5);
        moved.push(i32::from(index[i].is_some()));
    }
    let is_female: Vec<f64> = female
        .iter()
        .map(|&f| f64::from(u8::from(f == "F")))
        .collect();
    let covariates = Table::builder()
        .col("time", &time[..])
        .col("moved", &moved[..])
        .col("age", &age[..])
        .col("female", &is_female[..])
        .col("severity", &severity[..])
        .build()?;
    let model = Cox::new(Surv::right("time", "moved"))
        .terms(["age", "female", "severity"])
        .fit(&covariates)?;
    let beta: Vec<f64> = model
        .estimates()
        .iter()
        .map(|b| b.expect("no aliased covariate"))
        .collect();
    let score: Vec<f64> = (0..n)
        .map(|i| beta[0] * age[i] + beta[1] * is_female[i] + beta[2] * severity[i])
        .collect();
    #[expect(clippy::cast_precision_loss, reason = "a small count")]
    let count = n as f64;
    let mean = score.iter().sum::<f64>() / count;
    let sd = (score.iter().map(|s| (s - mean) * (s - mean)).sum::<f64>() / (count - 1.0)).sqrt();
    #[expect(clippy::cast_precision_loss, reason = "a small whole number of days")]
    let calendar: Vec<f64> = start.iter().map(|&s| s as f64).collect();

    // Every date on the scale of days since the start of A.
    let zero = vec![0_i64; n];
    let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&zero))
        .index_date(DateCol::unix_days(&index))
        .comparator_until(DateCol::unix_days(&stop))
        .death_date(DateCol::unix_days(&death))
        .residence(Residence::until_emigration(DateCol::unix_days(&emigration)))
        .categorical("sex", &female)
        .numeric("age", &age[..])
        .numeric("severity", &severity[..])
        .numeric("score", &score[..])
        .numeric("start_of_a", &calendar[..])
        .build()?;

    // One comparator of the same sex, within 0.2 standard deviations of the
    // score and with a start of A within a year of the switcher's.
    let options = risk_set::Options {
        passes: vec![Pass::new("exposure set", ["sex"])],
        constraints: vec![
            Constraint::within("score", 0.2 * sd),
            Constraint::within("start_of_a", 365.0),
        ],
        ..risk_set::Options::new(Seed(20_261_204), Ratio::up_to(1)?)
    };
    let matched = risk_set::match_cases(&cohort, &options)?;
    println!("{matched}");

    // Each pair has the same time on A at the switcher's start of B.
    for set in matched.sets() {
        let at = index[set.focal() as usize].expect("a switcher");
        for &control in set.controls() {
            let c = control as usize;
            assert!(index[c].is_none_or(|own| own > at));
            assert!(stop[c].is_none_or(|own| own > at));
        }
    }

    let balance = matched.balance_data(
        &cohort,
        &BalanceOptions {
            covariates: Covariates::Named(vec![
                "sex".into(),
                "age".into(),
                "severity".into(),
                "start_of_a".into(),
            ]),
            ..BalanceOptions::default()
        },
    )?;
    println!("{balance}");
    Ok(())
}
