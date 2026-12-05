# epistat-inference

Variances and intervals for estimators. The crate turns an influence function
into a cluster-robust variance and an interval, corrects a plug-in estimate by
the mean of its influence function (the one-step estimator), and also covers sandwich
covariances, multiplier and cluster bootstraps, percentile intervals, the joint
Wald test, simultaneous bands, Rubin's rules for multiply imputed data, p-value
adjustment, contrast curves of spline terms, and the performance measures of a
simulation study with their Monte Carlo standard errors (`rsimsum::simsum`).

```rust
use epistat_inference::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = [2.0, 4.0, 3.0, 7.0, 5.0, 3.0];
    let mean = x.iter().sum::<f64>() / 6.0;
    let psi: Vec<f64> = x.iter().map(|v| v - mean).collect();
    let influence = Influence::from_values(
        psi,
        Keys::Rows((0..6).collect()),
        1,
        InfluenceScale::PerUnit,
        ClusterRule::SmallSample,
    )?;
    let clusters = Clusters::per_row(&[0, 0, 1, 1, 2, 2])?;
    let se = influence.variance(Some(&clusters))?.standard_errors()[0].expect("three clusters");
    let interval = interval::try_normal(mean, se, Level::P95)?;
    println!("{interval}");
    Ok(())
}
```

Clusters are numbered in sorted code order for `Clusters::from_codes`,
`Clusters::per_unit` and `Clusters::per_row`, in sorted label order for
`Clusters::from_sorted_labels`, and in order of first appearance for
`Clusters::from_labels_first_seen`. Every sum runs in a fixed order, so results
do not depend on hashing or on the number of threads. Use `Clusters::per_unit`
for person-period data and `Clusters::per_row` for one row per unit.
