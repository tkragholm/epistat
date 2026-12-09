# epistat-optim

Optimisers for the small problems of statistical estimation. The only
dependency is `rayon`, and it is optional. The crate holds:

- BFGS with the line search of Moré and Thuente,
- Brent's one-dimensional minimiser, with the tolerance of R's `optimize`,
- roots in a bracket by bisection and by the ITP method,
- the Nelder-Mead simplex method,
- a dense primal simplex method for linear programs with warm starts,
- a bounded-variable dual simplex method for programs with few rows and up to a
  million bounded columns,
- branch and bound for programs with binary columns, on the bounded simplex,
- the Frank-Wolfe method with an exact line search for ridge-penalised least
  squares on the probability simplex, as `synthdid` computes its weights,
- minimum-cost flow by the network simplex method, and
- independent restarts of a fit, run in parallel under the `rayon` feature.

```rust
use epistat_optim::bfgs::Bfgs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // (x - 3)^2 + 2 (y + 1)^2, with its gradient.
    let f = |p: &[f64]| {
        let value = (p[0] - 3.0).powi(2) + 2.0 * (p[1] + 1.0).powi(2);
        (value, vec![2.0 * (p[0] - 3.0), 4.0 * (p[1] + 1.0)])
    };
    // A search that does not converge is an error that carries its result.
    let minimum = Bfgs::new().minimise(&[0.0, 0.0], f, None)?;
    println!("minimum {:.4} at {:?}", minimum.value, minimum.x);
    Ok(())
}
```
