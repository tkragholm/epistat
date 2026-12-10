//! Treatment-group matching as `matchit()` does it, on a small simulated
//! cohort.
//!
//! ```text
//! cargo run -p epistat-matching --example matchit_style
//! ```
//!
//! 400 people with an age, a sex and an income, of whom the older and the
//! better off are more often treated. The program matches them 1:1 on a
//! logistic propensity score with `matchit()`'s defaults, then 1:2 with
//! replacement inside a caliper and exactly on sex, and prints each match
//! and its balance, as `print(m)` and `summary(m)` would.

use epistat_core::Estimand;
use epistat_kernels::math;
use epistat_matching::Error;
use epistat_matching::engine::TreatmentData;
use epistat_matching::prelude::*;
use epistat_matching::treatment::{Method, Nearest};
use epistat_rng::Stream;

fn main() -> Result<(), Error> {
    let n = 400;
    let mut draws = Stream::seeded(Seed(20_261_128));
    let mut age = Vec::with_capacity(n);
    let mut income = Vec::with_capacity(n);
    let mut sex = Vec::with_capacity(n);
    let mut treated = Vec::with_capacity(n);
    for _ in 0..n {
        let a = 20.0 + 45.0 * draws.uniform();
        let female = draws.uniform() < 0.5;
        let y = (10.0 + 0.2 * a + 3.0 * draws.normal()).max(0.0);
        let logit = -6.0 + 0.06 * a + 0.1 * y - 0.3 * f64::from(u8::from(female));
        treated.push(draws.uniform() < math::expit(logit));
        age.push(a);
        income.push(y);
        sex.push(if female { "f" } else { "m" });
    }
    let ids: Vec<String> = (1..=n).map(|i| format!("id{i:03}")).collect();
    let data = TreatmentData::builder(&ids, &treated)
        .numeric("age", &age[..])
        .numeric("income", &income[..])
        .categorical("sex", &sex[..])
        .build()?;

    // m <- matchit(treated ~ age + income + sex, data)
    let m = treatment::match_groups(&data, &treatment::Options::new(Estimand::Att))?;
    println!("{m}");
    // summary(m)
    println!("{}", m.balance_data(&data, &BalanceOptions::default())?);

    // matchit(..., ratio = 2, replace = TRUE, caliper = 0.2, exact = ~sex)
    let options = treatment::Options {
        method: Method::Nearest(
            Nearest::new()
                .ratio(2)
                .replace(true)
                .caliper(Caliper::Sd(0.2)),
        ),
        constraints: vec![Constraint::exact("sex")],
        ..treatment::Options::new(Estimand::Att)
    };
    let m2 = treatment::match_groups(&data, &options)?;
    println!("{m2}");
    // bal.tab(m2, thresholds = c(m = 0.1), binary = "raw")
    let balance = m2.balance_data(
        &data,
        &BalanceOptions {
            binary: BinaryDifference::Raw,
            thresholds: Thresholds {
                mean_diff: Some(0.1),
                ..Thresholds::default()
            },
            ..BalanceOptions::default()
        },
    )?;
    println!("{balance}");

    // The first rows of match.data(m2), with the caller's ids.
    let mut csv = Vec::new();
    m2.unit_table().write_csv(&mut csv, &ids)?;
    for line in String::from_utf8_lossy(&csv).lines().take(6) {
        println!("{line}");
    }
    Ok(())
}
