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
    let table = PersonTime2 {
        exposed_events: 30.0,
        exposed_time: 1_200.0,
        unexposed_events: 12.0,
        unexposed_time: 1_500.0,
    };
    let rr = rates::rate_ratio(&table, Level::P95)?.expect("events in both groups");
    println!("rate ratio {:.2}", rr.estimate);
    Ok(())
}
```

The distribution functions, quantiles and sums these rest on are in
`epistat-stats`. Nothing uses fused multiply-add, so results are the same on
every platform.
