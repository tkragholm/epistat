# epistat-impute

```rust
use epistat_impute::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x: Vec<f64> = (0..40).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|v| 2.0 * v + (v * 0.7).sin()).collect();
    let missing_y: Vec<bool> = (0..40).map(|i| i % 5 == 0).collect();
    let data = Incomplete::new(
        vec![Column::Continuous(x), Column::Continuous(y)],
        &[vec![false; 40], missing_y],
    )?;
    let spec = ImputeSpec::default_for(&data)?;
    let imputed = impute(&data, &spec, &ImputeOptions::default(), Seed(2026))?;
    let pooled = imputed.pool(Dfcom::Infinite, |columns| {
        let n = columns[1].len() as f64;
        let mean = columns[1].iter().sum::<f64>() / n;
        let ss = columns[1].iter().map(|v| (v - mean).powi(2)).sum::<f64>();
        Ok::<_, std::convert::Infallible>(Analysis::with_variance(mean, ss / (n - 1.0) / n))
    })?;
    println!("{} data sets, pooled mean {}", pooled.m, pooled.estimate);
    Ok(())
}
```

Multiple imputation by chained equations, as R's `mice` does it, for data with
continuous, binary and nominal variables.

- Methods: linear regression with a parameter draw (`norm`), predictive mean
  matching with a sorted donor search (`pmm`), logistic regression with
  `mice`'s augmentation rows (`logreg`), multinomial regression with the
  coefficients drawn from their sampling distribution (`polyreg`, which in
  `mice` ignores the uncertainty in them), random draws of observed values
  (`sample`) and passive columns computed from the others.
- A predictor list per column, a visit order, and counts of the repairs made:
  predictors dropped for collinearity and fits that needed augmentation.
- Survival outcomes: the Nelson-Aalen cumulative hazard at each person's own
  time, with `mice`'s tie rule or the textbook one, for use together with the
  event indicator as predictors of an incomplete covariate (White and Royston).
- Trace of the mean and variance of the imputed cells by iteration.
- Hand-off to Rubin's rules: the completed data sets are analysed by a closure
  and pooled with `epistat-inference::pooling`, for a scalar or a vector.

Every draw comes from an `epistat-rng` stream seeded by the chain, iteration,
column and row, so the imputed values are the same on any number of threads.
The methods are checked against `mice` and `nnet`: the deterministic steps with
the random draws injected, the distributions of the imputed values and of the
pooled estimates within Monte Carlo error, and the coverage of the pooled
intervals over simulated studies.

Not included: ordered logistic imputation, post-processing, multivariate
blocks and substantive-model-compatible imputation.
