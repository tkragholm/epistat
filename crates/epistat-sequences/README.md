# epistat-sequences

```rust
use epistat_sequences::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Four people over three years in two states: always 0, always 1.
    let encoded = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
    let set = SequenceSet::builder(&encoded).length(3).alphabet(2).build()?;
    let settings = FitOptions::new(Distance::dynamic_hamming(), 2_usize);
    let typology = fit_typology(&set, &[1.0; 4], &settings, Seed(1))?;
    println!("types {:?}, silhouette {:?}", typology.attempt.labels, typology.silhouette);
    Ok(())
}
```

Distances between state sequences, weighted k-medoids over them, the
silhouette of the result and validation of a typology against null models.

- Optimal-matching distance, held as a condensed triangle, with k-medoids and
  cluster distance sums over it.
- Hamming and dynamic Hamming distance, with k-medoids and silhouette that need
  no distance matrix.
- Weighted average silhouette width, `None` where it is undefined.
- `fit_typology`: costs, restarts, k-medoids and silhouette in one call. The
  costs belong to the `Distance`, derived from the data or given
  (`OmCosts::trate`, `OmCosts::constant`), and identical sequences are merged
  before the optimal-matching triangle.
- Four null models for a parametric bootstrap, partition agreement (adjusted
  Rand index and greedy share), transition and substitution costs, and replicate
  loops for null silhouettes and refit agreement.

Sequences are rank-encoded `u8` slices with a weight each, held in a
`SequenceSet`; an `Alphabet` makes the ranks from state labels. Every draw comes from
the `epistat-rng` stream, restarts and replicates run in parallel, and the
results are the same on any number of threads. No computation uses fused
multiply-add, so each product is rounded before it is added.
