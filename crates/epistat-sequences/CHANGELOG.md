# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- `KMedoids` is a specification with a fit policy; sequence sets and options are built by name.

## [0.3.0] - unreleased

This release gives the crate one typed `Error`, returns `None` where a measure is undefined, adds `fit_typology`, and refuses weights that are negative or not finite.

### Breaking changes

- `FitSettings` has a hidden field and `FitSettings::new(distance, k)`, with 10 restarts of at most 100 iterations, so a literal ends in `..FitSettings::new(distance, k)`; a new setting is then not a breaking change.
- `Error` replaces `SequenceError`, and is not `Eq`. The string variant `Invalid` is gone and the refusals have their own variants: `Ragged`, `NoRestarts`, `Types`, `NoPositiveWeight` and `UnknownDistance`. A panel without length or alphabet, and a panel of more than 2^32 sequences, are `Error::Input(InputError)` with the shared codes. Match on `Error` variants instead of the message.
- Weights that are negative or not finite are refused with `Error::Input`. `null_sequences`, `transition_costs`, `substitution_costs` and the position-wise and optimal-matching fits checked only the number of weights before.
- An undefined silhouette is `None`. `silhouette` returns `Result<Option<f64>, Error>` where it returned `f64`, which was `0.0` for fewer than two clusters or nothing to score. `Typology::silhouette` is an `Option<f64>`.
- `Agreement::adjusted_rand` and `Agreement::share_agreeing` are `Option<f64>`. Both are `None` for empty input or zero total weight, and `adjusted_rand` is `None` when the index is undefined, for example when both partitions are a single type. `partition_agreement` refuses a negative or NaN weight.
- `refit_agreements` returns `Vec<AgreementPair>`, with `AgreementPair = Option<(Option<f64>, Option<f64>)>`. The outer `None` means the replicate had too few sequences of positive weight to be refitted.
- Cluster labels are `u32` in `silhouette`, `partition_agreement`, `refit_agreements` and `Agreement::correspondence`. Convert `i64` labels with `u32::try_from`.
- `FitSettings` holds `restarts: usize` instead of a closure of the seed, so it has no lifetime and is `Copy`. Each fit draws its restarts with `Restarts::from_seed(seed, restarts)`. Explicit seed lists remain available on the k-medoids functions through `Restarts::from_seeds`. The `RestartSeeds` type is removed.
- `null_silhouettes` takes `bootstrap: Bootstrap` in place of a seed and a replicate count. Write `Bootstrap::new(replicates, Seed(seed))`. Replicate `r` draws from `replicate_seed(seed, r)`, as before.
- `transition_costs`, `substitution_costs` and `indel_for` return `Result<_, Error>` and check the number of weights, the symbol range and the table size, where they indexed out of range or truncated.
- The fields of `Panel` are read through `count()`, `length()` and `alphabet()`.
- `Attempt` and `Agreement` are `#[non_exhaustive]`.
- `best_attempt`, `rank_labels` and `weighted_average` are no longer public.
- The minimum supported Rust version is 1.100.
- Every seed is an `epistat_core::Seed`, so it cannot be passed where a count is meant: `Restarts::from_seed(Seed(seed), count)`, `Restarts::from_seeds(Vec<Seed>)`, `Restarts::seeds() -> &[Seed]`, and the `seed` arguments of `null_sequences`, `fit_typology` and `refit_agreements`. Wrap an integer as `Seed(20_381)`; the draws are unchanged.
- `Distance` carries its costs: `Distance::DynamicHamming { costs }` and `Distance::OptimalMatching { costs }`, each `Costs::Derived` (from the weights of each fit, as before) or `Costs::Given`. `Distance::dynamic_hamming()`, `Distance::optimal_matching()` and `Distance::named` give the derived forms. `Distance` is `#[non_exhaustive]` and no longer `Copy` or `Eq`, `FitSettings` is no longer `Copy`, and `fit_typology`, `null_silhouettes` and `refit_agreements` take it by reference.
- `fit_typology`, `null_silhouettes` and `refit_agreements` refuse a set that carries a cost table (`Error::CostsOnSet`, `sequences.costs_on_set`). They read costs from the distance only, and before they dropped the set's table without a word.
- `Panel` is renamed `SequenceSet`, so that a prelude can hold it beside `epistat_core::Panel`, the person-period key. `Panel` remains as a deprecated alias for one release.

### Added

- `null_summary`, the mean, standard deviation, largest value and Monte Carlo p-value of the silhouettes `null_silhouettes` returns, as `NullSummary`, with `None` where a measure is undefined.
- `epistat_sequences::prelude`, a compiled example and a "From R" table in the crate documentation, and a README example that is compiled as a doctest.
- `OmCosts { substitution, indel }` in `f64`, built by `OmCosts::new`, `OmCosts::trate` (TraMineR's `TRATE`, the costs the fits derive) and `OmCosts::constant` (`CONSTANT`); `CondensedMatrix::optimal_matching(&set, &costs)` narrows them to the triangle's `f32` once.
- `SequenceSet::costs()` returns the set's cost table.
- `Alphabet` names the states: `Alphabet::new(labels)` refuses an empty, oversized or repeated alphabet (`sequences.duplicate_state`), `encode` turns labelled states into the ranks a `SequenceSet` holds (`sequences.unknown_state` for a label it does not know), and `decode`, `label` and `rank` turn ranks back into labels, as TraMineR's `seqdef(alphabet =, labels =)`.
- Every error variant names its code in its first doc line.
- `fit_typology(panel, weights, settings, seed)` derives the costs, fits and scores in one call and returns a `Typology` with the `Attempt` and the silhouette.
- `Error` implements `Classify`, with kinds and stable `sequences.*` codes.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, so a caller needs no second dependency to use them.
- `typology::typology_report`, which collapses people's sequences to distinct sequences with fixed-point summed weights, fits a typology with `fit_typology`, and reports the share of each type in two arms with the pairs cluster bootstrap of the differences, from correctly rounded per-cluster sums of the weights, and the stability of the typology under Bayesian bootstrap cluster weights, in one call.
- `Error::Sum`, a fixed-point sum of weights that met a term or reached a total it cannot hold.

### Changed

- Under optimal matching, `fit_typology` merges identical sequences with summed weights before it builds the triangle, so the triangle is quadratic in the distinct sequences rather than in the rows (800 MB became 1.3 MB for 20,000 people with 800 distinct sequences). Labels are given for every row, and a medoid is the first row of its sequence. A set without repeated sequences fits to the same bits; with repeats the fit is that of the merged sequences, and `k` above the number of distinct sequences is `Error::Types`.
- K-medoids is fitted once over a distance trait, and eight-sequence blocks of equal length are aligned together, with the same results on any number of threads.

### Deprecated

- `Panel` (use `SequenceSet`).
- `SequenceError` (use `Error`). Deprecated items are removed in 0.4.0.
- Deprecated items are hidden from the documentation, and each deprecation note names the release that removes the item, 0.4.0.

### Fixed

- `positionwise::kmedoids` did not terminate when a weight was NaN. Weights are now checked first.

### Results

No released result changes. Where a measure was defined, its value is the same as in 0.2.0. The silhouette of fewer than two clusters is now `None` rather than `0.0`.

## [0.2.0] - 2026-11-19

- Restarts are given by the caller as seeds (`Restarts::from_seed`, `Restarts::from_seeds`), and degenerate fits return `None` rather than panicking.
- Multi-start helpers from `epistat-optim` are used for the k-medoids restarts.

## [0.1.0] - 2026-11-19

- First release: optimal-matching and Hamming distances, weighted k-medoids, silhouette width, four null models, partition agreement and replicate loops for null silhouettes and refit agreement.
