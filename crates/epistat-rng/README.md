# epistat-rng

`SplitMix64` streams and the bootstrap draws built on them: uniform and
bounded integers, shuffles, resample counts, Bayesian bootstrap weights,
Rademacher multiplier sums, the folds of cross-validation and cross-fitting
(stratified, with whole clusters), and normal, gamma, chi-square, Beta, Wishart and
inverse Wishart draws.

The stream, the uniforms and the bounded integers use only integer arithmetic
and scaling by powers of two, so they are the same on every platform and can be
reproduced exactly in another language. Draws that take a logarithm, a sine
or a cosine use those of `epistat_kernels::math`, which are the same on every
platform but can differ in the last bit from another language's maths library.
Replicate seeds come from `replicate_seed(base, r)`, with the base a `Seed`,
so a replicate draws the same values whichever thread runs it.

The streams are not those of R: nothing here reproduces what `set.seed()`
gives, since R's default generator is Mersenne Twister.

```rust
use epistat_rng::{Seed, Stream, replicate_seed, resample_counts};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let base = Seed(20_381);
    for replicate in 0..3 {
        let seed = replicate_seed(base, replicate);
        let counts = resample_counts(10, seed);
        let u = Stream::seeded(seed).uniform();
        println!("replicate {replicate}: {counts:?}, first uniform {u:.4}");
    }
    Ok(())
}
```
