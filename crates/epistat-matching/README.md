# epistat-matching

Matching for cohort studies, as R's MatchIt and `Epi::ccwc()` do it. The
methods are those of `matchit()`: nearest-neighbour, optimal, full, quick,
genetic, subclass, exact, coarsened exact and cardinality matching, on
propensity scores, Mahalanobis or Euclidean distances, with calipers, exact
keys, common support and sampling weights. Longitudinal cohorts are matched
in risk sets at the date a person becomes a case, with the rules of a
register study, or across sequential trials. Balance is computed as
`summary.matchit()` and `cobalt::bal.tab()` compute it, and effect
estimates and sensitivity analyses work on the matched sets.

Seeds come from the caller, and results do not depend on the number of
threads. Invalid input is an `Error` with a stable code, and every focal
unit left unmatched is listed with the reason.

## Two doors

`MatchGroups` reads a core `Table` with one row per unit and a treatment
fixed at baseline, takes the estimand, which has no default, and does what
`matchit()` does. `RiskSet` reads a person table, one row per person with
the date the person becomes a case, and a table of residence spells, and
draws each case's controls among the people at risk on that date; the seed
and the ratio have no default. Both return a `Matched`, which prints like
`print(m)`, gives `match.data()` and `get_matches()` as columns, and keeps
its specification, so its balance and effects read the same table by name.

Dates are `Date` columns of the table, made by `unix_days` for days since
1970-01-01 as Arrow's `Date32` and polars hold them, or `sas_days` for days
since 1960-01-01.

Treatment-group matching, as `matchit()`:

```rust
use epistat_core::Table;
use epistat_linalg::design::Terms;
use epistat_matching::Outcome;
use epistat_matching::prelude::*;
use epistat_matching::treatment::{Method, Nearest};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Twelve units, four of them treated.
    let treat: Vec<bool> = (0..12).map(|i| i < 4).collect();
    let age = [30.0, 42.0, 25.0, 51.0, 28.0, 33.0, 45.0, 22.0, 39.0, 60.0, 31.0, 48.0];
    let sex = ["f", "m", "f", "m", "f", "m", "m", "f", "f", "m", "f", "m"];
    let y = [3.0, 4.5, 2.0, 5.0, 2.5, 3.5, 4.0, 1.5, 3.0, 6.0, 2.5, 4.5];
    let table = Table::builder()
        .bool("treat", &treat[..])
        .f64("age", &age[..])
        .text("sex", &sex[..])
        .f64("y", &y[..])
        .build()?;

    // matchit(treat ~ age + sex, data): 1:1 nearest neighbour on a logistic
    // propensity score, for the ATT, without replacement.
    let spec = MatchGroups::new(Estimand::Att)
        .treatment("treat")
        .covariates(Terms::new().numeric("age").factor("sex"));
    let m = spec.apply(&table)?;
    println!("{m}");

    // summary(m)
    let balance = m.balance(&table, &BalanceOptions::default())?;
    println!("{balance}");

    // avg_comparisons(lm(y ~ treat, match.data(m), weights), vcov = ~subclass)
    let effect = m.effect(Outcome::linear("y")).fit(&table)?;
    println!("{effect}");

    // matchit(..., ratio = 2, replace = TRUE, caliper = 0.5, exact = ~sex)
    let m2 = spec
        .method(Method::Nearest(Nearest {
            ratio: 2,
            replace: true,
            caliper: Some(Caliper::Sd(0.5)),
            ..Nearest::default()
        }))
        .constraints(vec![Constraint::exact("sex")])
        .apply(&table)?;
    println!("{m2}");
    Ok(())
}
```

Risk-set matching, as `ccwc()`, with a second pass for the cases the first
leaves unmatched:

```rust
use epistat_core::Table;
use epistat_matching::prelude::*;
use epistat_matching::risk_set::{Pass, Ratio, SpellColumns, SpellEnd};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Two cases, c1 and c2, and twelve others; days since 1970-01-01.
    let ids: Vec<String> = (0..14)
        .map(|i| if i < 2 { format!("c{}", i + 1) } else { format!("p{i:02}") })
        .collect();
    let birth: Vec<i64> = (0..14).map(|i| 14_610 + i % 5).collect();
    let diagnosis: Vec<Option<i64>> = (0..14).map(|i| (i < 2).then_some(15_500)).collect();
    let sex = vec!["F"; 14];
    // c2's municipality has no one else, so c2 is matched in its region.
    let municipality: Vec<&str> = (0..14)
        .map(|i| match i { 0 | 2..=4 => "101", 1 => "102", _ => "103" })
        .collect();
    let region = vec!["R1"; 14];
    let persons = Table::builder()
        .text("id", &ids)
        .unix_days("birth", &birth[..])
        .unix_days("diagnosis", &diagnosis[..])
        .text("sex", &sex)
        .text("municipality", &municipality)
        .text("region", &region)
        .build()?;
    // p13 lived in the country from day 14_700, the first day of the spell.
    let spells = Table::builder()
        .text("id", &["p13"])
        .unix_days("from", &[Some(14_700_i64)][..])
        .unix_days("to", &[None::<i64>][..])
        .build()?;

    // Up to 4 controls of the same sex born within 30 days, in the case's
    // municipality and then in its region; no control drawn twice.
    let spec = RiskSet::new(Seed(20_261_128), Ratio::up_to(4)?)
        .id("id")
        .birth("birth")
        .index_date("diagnosis")
        .spells(SpellColumns::new("id", "from", "to", SpellEnd::Exclusive))
        .passes(vec![
            Pass::new("municipality", ["sex", "municipality"]),
            Pass::new("region", ["sex", "region"]),
        ])
        .constraints(vec![Constraint::birth_window(30)]);
    let matched = spec.apply(&persons, &spells)?;
    println!("{matched}");
    let sizes: Vec<usize> = matched.sets().map(|set| set.controls.len()).collect();
    assert_eq!(sizes, [3, 4]);

    let balance = matched.balance(&persons, &BalanceOptions::default())?;
    println!("{balance}");
    Ok(())
}
```

The examples are those of the crate page; both run as doctests.
The `prevalent_new_user` program in `examples/` builds the prevalent
new-user design of Suissa and colleagues with risk-set matching on the time
since the start of a prior drug and a time-conditional propensity score.
Under the `serde` feature the specifications of both doors have serde, so
a binding to R or Python reads them from a configuration and an unknown
key is an error.
The crate page has the defaults of each door and a table from MatchIt's
and `ccwc()`'s arguments to the options.

## The engine

`MatchJob`, the record traits and the functions of each method remain for
record types of the caller's own and for custom constraints. A `Cohort`
holds the units as columns, about 120 bytes per unit with five strata and
five numeric covariates, so ten million units fit in memory. The engine's
items are in the `engine` module; `risk_set::match_cases` runs a
`RiskSetCohort` built column by column with the options of
`RiskSet::options`.

The `test-utils` feature adds
small fixtures for tests and benchmarks. The `bench-internals` feature
exposes the balance statistics that the benchmarks time.

No computation uses fused multiply-add. Propensity scores go through each
platform's `exp` and `ln`, so they can differ between platforms in the last
bits. When several matchings are equally optimal, those bits can decide
which one is returned.
