# epistat-stats

Distribution functions (normal, t, chi-square, F, beta, gamma, Poisson,
binomial and hypergeometric, with Fisher's noncentral hypergeometric
distribution, with R's names and NaN outside the domain), sample quantiles (R's
types 1 and 7, type 7 with whole-number counts, and a weighted type 1), the plotting positions, points and
line of a normal quantile plot (R's `ppoints`, `qqnorm` and `qqline`),
floating-point sums in the order
Python and polars compute them and over eight fixed lanes, weighted means and
variances with reliability weights, Kish's effective sample size and weight
limits, plain moments, the trimmed mean with its winsorised standard error
and influence values (R's `mean(x, trim =)` and `WRS2::trimse`), kernel
density estimates with a normal kernel and the `bw.nrd0` and Sheather-Jones
bandwidths with the influence function of a quantile from them, one-sample, paired and two-sample t-tests (pooled
or Welch, as R's `t.test`), the logistic function, Wald estimates, log-sum-exp,
softmax and information criteria, MCMC diagnostics (autocorrelation,
effective sample size, split R-hat) and k-means clustering from given
centres. The approximations that published analyses reproduce are in
`compat`.

The epidemiological measures that were here until 0.2 (`balance`,
`decomposition`, `evalue`, `rosenbaum`, `signed_rank` and `standardisation`)
are in `epistat-epi`, under the same module names. The 0.2 paths of the
distribution functions stay for 0.3 as deprecated forwarders and are removed
in 0.4.

The quantiles and the normal distribution function give the same doubles as
R; the normal quantile is within two units in the last place of R's `qnorm`.
Nothing uses fused multiply-add, so results are the same on every platform.

A 95% interval for a mean, by hand:

```rust
use epistat_stats::dist::StudentT;
use epistat_stats::moments::{self, Divisor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = [4.1, 5.0, 5.6, 4.8, 5.3, 6.0, 4.4, 5.1];
    let n = x.len() as f64;
    let (mean, sd) = moments::mean_sd(&x, Divisor::NMinusOne).ok_or("no finite sample")?;
    let half = StudentT::new(n - 1.0)?.quantile(0.975) * sd / n.sqrt();
    println!("{mean:.2} ({:.2} to {:.2})", mean - half, mean + half);
    Ok(())
}
```

The same interval from the one-sample t-test, with its test of the mean 5:

```rust
use epistat_stats::ttest::{TTestOptions, one_sample};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = [4.1, 5.0, 5.6, 4.8, 5.3, 6.0, 4.4, 5.1];
    let result = one_sample(&x, TTestOptions { null: 5.0, ..TTestOptions::default() })?;
    println!("{}, {}", result.estimate, result.test);
    Ok(())
}
```
