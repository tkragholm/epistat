//! Risk-set matching in two passes on a small simulated register cohort.
//!
//! ```text
//! cargo run -p epistat-matching --example risk_set_passes
//! ```
//!
//! 3,000 children born over two years in 150 municipalities of 5 regions,
//! about 2 per cent of whom are diagnosed before the age of 6. Each case is
//! matched to up to 4 controls of the same sex born within 30 days, alive,
//! resident and not yet diagnosed on the case's diagnosis date: first in the
//! case's municipality, then in its region for the cases the first pass
//! left. A control is drawn once in the whole run. The program prints the
//! match, per pass, and the balance of the matched sets.

use epistat_matching::Error;
use epistat_matching::engine::{DateCol, Residence, RiskSetCohort};
use epistat_matching::prelude::*;
use epistat_matching::risk_set::{AgeLimit, Pass, Ratio};
use epistat_matching::treatment::Covariates;
use epistat_rng::Stream;

fn main() -> Result<(), Error> {
    let n = 3_000_usize;
    // 2010-01-01 in days since 1970-01-01.
    let first_birth = 14_610_i64;
    let mut draws = Stream::seeded(Seed(20_261_128));
    let mut birth = Vec::with_capacity(n);
    let mut diagnosis = Vec::with_capacity(n);
    let mut emigration = Vec::with_capacity(n);
    let mut sex = Vec::with_capacity(n);
    let mut municipality = Vec::with_capacity(n);
    let mut region = Vec::with_capacity(n);
    let mut birth_weight = Vec::with_capacity(n);
    for _ in 0..n {
        let born = first_birth + i64::try_from(draws.below(730)).expect("a small day");
        birth.push(born);
        let diagnosed = draws.uniform() < 0.02;
        let at = i64::try_from(draws.below(6 * 365)).expect("a small day");
        diagnosis.push(diagnosed.then_some(born + at));
        let emigrates = draws.uniform() < 0.05;
        let after = i64::try_from(draws.below(8 * 365)).expect("a small day");
        emigration.push(emigrates.then_some(born + after));
        sex.push(if draws.uniform() < 0.5 { "F" } else { "M" });
        let m = draws.below(150);
        municipality.push(format!("m{m:03}"));
        region.push(format!("r{}", m / 30));
        birth_weight.push(3_500.0 + 500.0 * draws.normal());
    }
    let ids: Vec<String> = (1..=n).map(|i| format!("p{i:04}")).collect();

    let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth))
        .index_date(DateCol::unix_days(&diagnosis))
        .residence(Residence::until_emigration(DateCol::unix_days(&emigration)))
        .categorical("sex", &sex)
        .categorical("municipality", &municipality)
        .categorical("region", &region)
        .numeric("birth_weight", &birth_weight[..])
        .build()?;

    let options = risk_set::Options {
        passes: vec![
            Pass::new("municipality", ["sex", "municipality"]),
            Pass::new("region", ["sex", "region"]),
        ],
        constraints: vec![Constraint::birth_window(30)],
        age_limit: Some(AgeLimit::civil_years(6)),
        ..risk_set::Options::new(Seed(20_261_128), Ratio::up_to(4)?)
    };
    let matched = risk_set::match_cases(&cohort, &options)?;
    println!("{matched}");

    // Balance on sex, region and birth weight. The controls before matching
    // are everyone, as in a risk set.
    let balance = matched.balance_data(
        &cohort,
        &BalanceOptions {
            covariates: Covariates::Named(vec![
                "sex".into(),
                "region".into(),
                "birth_weight".into(),
            ]),
            ..BalanceOptions::default()
        },
    )?;
    println!("{balance}");
    Ok(())
}
