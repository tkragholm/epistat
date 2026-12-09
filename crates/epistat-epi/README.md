# epistat-epi

Epidemiological measures and sensitivity analyses: rates, rate ratios and
standardised rates with intervals, crude risk differences and risk ratios from
one record per person, Mantel-Haenszel estimators, Fisher's exact
test with the conditional odds ratio and its exact interval, exact
conditional logistic regression, standardised incidence ratios, the
Kitagawa decomposition, E-values, quantitative bias analysis, Rosenbaum
bounds, bounds on the effect of a binary treatment that is not point
identified, with or without an instrument or a sensitivity parameter, with
sharp bounds on the risk ratio and the intersection-bounds inference of
Chernozhukov, Lee and Rosen, covariate balance statistics and prescription
sequence symmetry analysis. Results are checked against R and packages including `popEpi`,
`metafor`, `EValue`, `episensr`, `rbounds` and `bpbounds`, and exact logistic
regression against enumeration in R and the examples of Stata's
`exlogistic`.

```rust
use epistat_epi::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = Table::builder()
        .col("treated", &[true, true, false, false, true, false])
        .col("events", &[3.0, 1.0, 0.0, 2.0, 4.0, 1.0])
        .col("person_years", &[310.0, 290.0, 400.0, 350.0, 280.0, 380.0])
        .build()?;
    let arms = PersonTime2::from_table(&data, "treated", "events", "person_years")?;
    let rr = rates::rate_ratio(&arms, Level::P95)?;
    println!("rate ratio {rr}");
    Ok(())
}
```

The distribution functions, quantiles and sums these rest on are in
`epistat-stats`. Nothing uses fused multiply-add, so results are the same on
every platform.
