# epistat

```rust
use epistat::prelude::*;

fn main() -> Result<(), epistat::Error> {
    let data = Table::builder()
        .col("time", [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0])
        .col("status", [1, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0])
        .col("arm", ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b", "b", "a"])
        .build()?;

    // coxph(Surv(time, status) ~ arm)
    let cox = Cox::new(Surv::right("time", "status"))
        .terms(Terms::new().factor("arm"))
        .fit(&data)?;
    println!("{cox}");
    println!("hazard ratio {}", cox.ratio("arm[b]")?);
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
`stats`, and `all` turns on every crate but `epistat-frame`:

```toml
[dependencies]
epistat = { version = "0.5", features = ["matching", "did"] }
```

The feature `arrow` turns on `epistat-arrow`, which reads Arrow record
batches as tables. The feature `frame`, which `all` leaves off, turns on
`epistat-frame`: joins, groups, sorts and expressions on tables, and Parquet
and CSV files. The features `serde`, `denmark` and `rand` pass on the
features of the same name to the crates that are on. The default feature `parallel` turns
on faer's threads in the numerical crates that are on. With
`default-features = false` faer runs on one thread and the crates build for
WebAssembly.

No two crates' preludes give one name to different items, so turning on a
feature never changes what a name means. Each crate's error type is named
through its module, `epistat::survival::Error`, and converts into
`epistat::Error`, which keeps the crate and the code of the failure.

The minimum supported Rust version is 1.100. Licensed under either of MIT or
Apache-2.0, at your option.
