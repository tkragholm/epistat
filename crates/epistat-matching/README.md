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

`treatment::match_groups` takes a `TreatmentData`, one row per unit with a
treatment fixed at baseline, and does what `matchit()` does with its
defaults. `risk_set::match_cases` takes a `RiskSetCohort`, one row per
person with the date the person becomes a case, and draws each case's
controls among the people at risk on that date. Both return a `Matched`,
which prints like `print(m)`, gives `match.data()` and `get_matches()` as
columns, and computes balance on the data it was matched on.

Columns are borrowed from slices or Arrow arrays. Dates enter as a
`DateCol` whose epoch is named at the call: `DateCol::unix_days` for days
since 1970-01-01 as Arrow's `Date32` and polars hold them,
`DateCol::sas_days` for days since 1960-01-01, or `DateCol::dates` for
`chrono` dates.

Treatment-group matching, as `matchit()`:

```rust
use epistat_matching::prelude::*;
use epistat_matching::treatment::{Method, Nearest};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Twelve units, four of them treated.
    let ids: Vec<String> = (1..=12).map(|i| format!("u{i:02}")).collect();
    let treat: Vec<bool> = (0..12).map(|i| i < 4).collect();
    let age = [30.0, 42.0, 25.0, 51.0, 28.0, 33.0, 45.0, 22.0, 39.0, 60.0, 31.0, 48.0];
    let sex = ["f", "m", "f", "m", "f", "m", "m", "f", "f", "m", "f", "m"];
    let data = TreatmentData::builder(&ids, &treat)
        .numeric("age", &age[..])
        .categorical("sex", &sex[..])
        .build()?;

    // matchit(treat ~ age + sex, data): 1:1 nearest neighbour on a logistic
    // propensity score, for the ATT, without replacement.
    let m = treatment::match_groups(&data, &treatment::Options::default())?;
    println!("{m}");

    // summary(m)
    let balance = m.balance(&data, &BalanceOptions::default())?;
    println!("{balance}");

    // matchit(..., ratio = 2, replace = TRUE, caliper = 0.5, exact = ~sex)
    let m2 = treatment::match_groups(
        &data,
        &treatment::Options {
            method: Method::Nearest(Nearest {
                ratio: 2,
                replace: true,
                caliper: Some(Caliper::Sd(0.5)),
                ..Nearest::default()
            }),
            constraints: vec![Constraint::exact("sex")],
            ..treatment::Options::default()
        },
    )?;

    // match_data(m2) and get_matches(m2), written with the caller's ids.
    let mut csv = Vec::new();
    m2.unit_table().write_csv(&mut csv, &ids)?;
    m2.long_table().write_csv(&mut csv, &ids)?;
    Ok(())
}
```

Risk-set matching, as `ccwc()`, with a second pass for the cases the first
leaves unmatched:

```rust
use epistat_matching::prelude::*;
use epistat_matching::risk_set::{Pass, Ratio};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Two cases, c1 and c2, and twelve others; days since 1970-01-01.
    let ids: Vec<String> = (0..14)
        .map(|i| if i < 2 { format!("c{}", i + 1) } else { format!("p{i:02}") })
        .collect();
    let birth: Vec<i64> = (0..14).map(|i| 14_610 + i % 5).collect();
    let diagnosis: Vec<Option<i64>> = (0..14).map(|i| (i < 2).then_some(15_500)).collect();
    let emigration: Vec<Option<i64>> = vec![None; 14];
    let sex = vec!["F"; 14];
    // c2's municipality has no one else, so c2 is matched in its region.
    let municipality: Vec<&str> = (0..14)
        .map(|i| match i { 0 | 2..=4 => "101", 1 => "102", _ => "103" })
        .collect();
    let region = vec!["R1"; 14];

    let cohort = RiskSetCohort::builder(&ids, DateCol::unix_days(&birth))
        .index_date(DateCol::unix_days(&diagnosis))
        .residence(Residence::until_emigration(DateCol::unix_days(&emigration)))
        .categorical("sex", &sex)
        .categorical("municipality", &municipality)
        .categorical("region", &region)
        .build()?;

    // Up to 4 controls of the same sex born within 30 days, in the case's
    // municipality and then in its region; no control drawn twice.
    let options = risk_set::Options {
        passes: vec![
            Pass::new("municipality", ["sex", "municipality"]),
            Pass::new("region", ["sex", "region"]),
        ],
        constraints: vec![Constraint::birth_window(30)],
        ..risk_set::Options::new(Seed(20_261_128), Ratio::up_to(4)?)
    };
    let matched = risk_set::match_cases(&cohort, &options)?;
    println!("{matched}");
    let sizes: Vec<usize> = matched.sets().map(|set| set.controls.len()).collect();
    assert_eq!(sizes, [3, 4]);

    let balance = matched.balance(&cohort, &BalanceOptions::default())?;
    println!("{balance}");
    Ok(())
}
```

The examples are those of the crate page; both run as doctests.
The `prevalent_new_user` program in `examples/` builds the prevalent
new-user design of Suissa and colleagues with risk-set matching on the time
since the start of a prior drug and a time-conditional propensity score.
The options of both doors are plain structs with serde, so a binding to R
or Python reads them from a configuration and an unknown key is an error.
The crate page has the defaults of each door and a table from MatchIt's
and `ccwc()`'s arguments to the options.

## The engine

`MatchJob`, the record traits and the functions of each method remain for
record types of the caller's own and for custom constraints. A `Cohort`
holds the units as columns, about 120 bytes per unit with five strata and
five numeric covariates, so ten million units fit in memory. `MatchSpec`
and `run_spec`, the balance functions on records and the output functions
that the door's tables replace are deprecated in 0.3.0 and are removed at
the next release that breaks the API.

The `arrow` feature lets columns borrow Arrow arrays and builds the
engine's records or a `Cohort` from them. The `test-utils` feature adds
small fixtures for tests and benchmarks. The `bench-internals` feature
exposes the balance statistics that the benchmarks time.

No computation uses fused multiply-add. Propensity scores go through each
platform's `exp` and `ln`, so they can differ between platforms in the last
bits. When several matchings are equally optimal, those bits can decide
which one is returned.
