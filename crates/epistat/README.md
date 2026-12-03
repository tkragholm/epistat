# epistat

```rust
use epistat::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Events and person-years in two groups, as epitools::rateratio.
    let table = PersonTime2 {
        exposed_events: 30.0,
        exposed_time: 1_200.0,
        unexposed_events: 12.0,
        unexposed_time: 1_500.0,
    };
    let rr = rates::rate_ratio(&table, Level::P95)?.expect("events in both groups");
    println!("rate ratio {}", rr.estimate);

    // coxph(Surv(time, event) ~ arm)
    let time = [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0];
    let event = [1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0];
    let arm = [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
    let x = from_columns(&[&arm], false)?;
    let data = SurvData::builder(&time, &event).build()?;
    let fit = cox::fit(&data, x.as_ref(), &CoxOptions::default())?;
    println!("{:?}", fit.tidy()?.exp().expect("log hazard ratios").get("x0"));
    Ok(())
}
```

Statistics for register-based epidemiology in one dependency. Each crate of
the epistat workspace is a feature of this crate and a module of the same
name: `epistat::survival` is `epistat-survival`, `epistat::glm` is
`epistat-glm`. The shared types of `epistat-core` are always on, as
`epistat::core`, and `epistat::prelude` gathers the preludes of the crates
that are on.

The default features are `survival`, `glm` and `epi`. The others are
`causal`, `did`, `honestdid`, `impute`, `inference`, `linalg`, `matching`,
`mixed`, `optim`, `register`, `rng`, `semicontinuous`, `sequences` and
`stats`, and `all` turns on every crate:

```toml
[dependencies]
epistat = { version = "0.1", features = ["matching", "did"] }
```

The features `arrow`, `serde`, `denmark` and `rand` pass on the features of
the same name to the crates that are on. The default feature `parallel` turns
on faer's threads in the numerical crates that are on. With
`default-features = false` faer runs on one thread and the crates build for
WebAssembly.

A name that two crates' preludes give to different items, such as `Method`,
is left out of `epistat::prelude` and reached through its module, so that
turning on a feature never changes what a name means. Each crate's error
type is named through its module, `epistat::survival::Error`.

The minimum supported Rust version is 1.100. Licensed under either of MIT or
Apache-2.0, at your option.
