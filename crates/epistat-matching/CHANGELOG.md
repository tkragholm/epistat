# Changelog

## [0.3.0] - unreleased

This release gives the crate one `Error`, a smaller public surface, case and control naming throughout, and the shared `Estimand`, `Bootstrap` and `Level` types. Nothing that 0.2.0 computed changes in value, apart from the last bits of the effect bootstrap.

### Breaking changes

- One `Error` replaces the crate's 27 error types and `TrialsError<E>`. Input refusals are `Error::Input(InputError)`, and the errors of `epistat-glm`, `epistat-optim`, `epistat-inference`, `epistat-stats` and `epistat-epi` are wrapped. `Classify` gives a kind and a `matching.*` code. Match on `Error` variants where you matched on the old types.
- `MatchJob::run` returns `Result<MatchOutcome, Error>`. A duplicate id, an event before birth, invalid criteria or common support that cannot be set were an outcome with no pairs and one exclusion reason, and are now errors. Write `job.run()?`. A case that finds no control is still counted, not an error.
- `Estimand` is `epistat_core::Estimand`, which is `#[non_exhaustive]`, has no `Default` and has an `Ato` variant. Matchers refuse an estimand they do not target with `Error::UnsupportedEstimand`, so a function that took the crate's own enum now takes the core one. The ATO is refused everywhere, and `AbadieImbens` refuses the ATM, which 0.2.0 estimated as the ATT. `MatchWeightMethod::for_estimand`, `BalanceWeights::from_outcome` and `balance_report` return `Result`, and the subclass weight accessors return `None` outside the ATT, ATC and ATE.
- The serde form of `Estimand` is snake_case, so `"att"` is read and `"Att"` is no longer read.
- Seeds have no default. `GeneticSearch` has no `Default`: write `GeneticSearch::new(seed)`. `MatchSpec::seed` is an `Option<u64>`, and a spec without a seed is refused with `Error::Option { option: "seed" }` for every method. `ElasticNetCvConfig::new(seed)` replaces a default seed.
- The effect bootstrap takes `Bootstrap` and `Level`. `BootstrapSpec { bootstrap: Bootstrap, level: Level }` replaces the replicate count, seed and `alpha`, `BootstrapSpec::new(Bootstrap::new(replicates, Seed(seed)))` gives intervals at `Level::alpha(0.05)`, and `cluster_resamples(n, Bootstrap)` takes the same type. The summary intervals are `epistat_core::Interval`, so `summary.normal.lower` is an `Option<f64>` where it was NaN when undefined.
- The names say case and control. Items called anchor, candidate, comparator or treated are renamed, for example `MatchedPair::case_id` and `control_id`, `UnitRole::Case` and `Control`, and `anchor_ids` is `case_ids`. The neutral accessors of `MatchedPair` and `MatchOutcome` are removed. `UnitWeightSet` has private ordered maps read through `cases()`, `controls()`, `case_weight()` and `control_weight()`.
- Duplicated entry points are merged. `balance_report` takes its options (`balance_report_on_weights` is `balance_summary(..).report`, and `run_with_balance`, `balance_report_with_options` and `match_exposure_density` are removed). `match_trials` takes the `TrialMatching` of `match_trials_with`. `prepare_propensity_distance_config` takes the discard policy. The request structs, `match_standard` and `match_transition` are crate-private: use the `MatchJob` builder or `run_spec`. The crate root no longer re-exports every item, and the prelude holds fourteen names.
- `MatchingRecord::stratum` is required, and `strata` defaults to an empty map. Use `delegate_matching_record!` in a wrapper type to forward every method.
- Options are plain structs with public fields and `Default`. The `bon` builders of the estimation configs, `MatchingCriteria` and `BalanceReportOptions` are removed: use struct update syntax, `BalanceReportOptions { .. Default::default() }`.
- Sequential trials take a `TrialPanel` keyed by `epistat_core::Panel`. `expand_trial_columns`, `matched_trial_columns` and `match_trials` take it, and `ExpandedRow`, `expand_trials`, `PanelColumns`, `TrialPerson` and `TrialPeriod` are removed.
- `SpecInput` is `#[non_exhaustive]`, so a `match` on it outside the crate needs a wildcard arm. Its variants are still built as before. `MatchSpec` stays exhaustive.
- Subclassification refuses the ATM with `Error::UnsupportedEstimand`, as `AbadieImbens` does, where it gave the ATM the subclass weights of the ATE.
- 72 result and reason types are `#[non_exhaustive]`, among them `MatchDiagnostics`, the outcome, balance, subclass, weight, genetic, cardinality, propensity and trial types. Build a `MatchOutcome` from pairs made elsewhere with `MatchOutcome::from_pairs(pairs, estimand)`.
- The unused `reporting` module and feature, `KsTest` and the two-sample Kolmogorov-Smirnov test (it is in `epistat-epi`), and the projected balance rows are removed.
- The minimum supported Rust version is 1.89. The `nightly` feature is removed.
- Risk-set matching has no age limit unless one is set. `RoleTransitionOptions::transition_age_limit_years` is an `Option<AgeLimitYears>` and `None` by default, where it was 6 years, which made every person who became a case at 6 or later no case at all, without a count or an error. `MatchSpec::age_limit_years` left at `None` now means no limit too. `RiskSetPolicy::is_case_eligible` takes the limit as an `Option<u8>`. A study that needs a limit sets it with `with_age_limit`.
- `MatchJob::with_gender_match` refuses a job in which no case or no control has a value under the strata key `"sex"`, with `Error::MissingStratum`. Such a job refused every control before, so no case matched and nothing said why. `run_spec` refuses `MatchSpec::match_sex` the same way when no case or no control carries `sex_key`.
- The constraint rules are in one `constraints` module. `ExactMatchConstraint` is no longer a unit struct: write `ExactMatchConstraint::REQUIRED_STRATA` for the rule on the criteria's required strata, and `ExactMatchConstraint::on_key(key)` for one key. `MatchJob::with_gender_match` adds `ExactMatchConstraint::on_key("sex")`, so its type parameter names that type instead of `GenderMatch`.

### Added

- The input views of the new front door: `TreatmentData` (ids, a treatment flag and named columns, as `matchit()` reads a data frame) and `RiskSetCohort` (ids, birth, an index date, `can_be_case`, `comparator_until`, entry, death and `Residence`), each built column by column and checked when built. Columns are `Col`, borrowed or owned, with nulls as `Option`s or a validity mask. Ids and categories are any `Label` (strings and integers) and are coded once with `epistat_core::Codes`, so integer ids are ordered numerically. Dates enter only through `Col::unix_days`, `Col::sas_days` or `Col::dates`, so the epoch is named at the call. `column_kind` refuses a name the view does not have with `Error::UnknownColumn`, listing the names it has, and `check_exact_key` refuses a null on an exact key unless `ExactMissing::OwnLevel` makes it a level. `Residence::spells` takes spells with a `SpellEnd` that says whether `to` is a day of residence. `Day` is re-exported from `epistat-core`.
- `risk_set::match_cases(&RiskSetCohort, &Options)`, risk-set matching as `Epi::ccwc()` does it with the rules of a register study, over the role-transition engine. `Options::new(seed, ratio)` has no default for either; `Ratio::up_to`, `Ratio::exactly` and `Ratio::tiers` refuse a 0 and tiers that are not strictly descending. `Pass` gives the exact keys of each pass of a cascade, and the cases a pass leaves go to the next. There is no birth window and no age limit unless the options give one (`Constraint::birth_window`, `AgeLimit::civil_years`); controls are alive and resident on the index date, and drawn once across the passes unless `ControlReuse::Replace`. Pass `k` draws from `epistat_rng::replicate_seed(seed, k)`; `PassSeeds::Legacy` draws from `seed + k`, as Studies I and II did, and gives their matched sets to the bit. `Plan` checks the options once for several cohorts, and `Options::check` without a cohort.
- `Matched`, the result of the new door: matched sets with their pass (`sets`, `set_size`, `pair_table`), and every case in no set listed in `unmatched()` with an `Unmatched` reason, so no case goes without a trace. The reason says where the case's pool emptied in the last pass that tried it: no one else in its stratum, none born within the birth window, none at risk, all refused by a constraint (the one that refused most), beyond the distance caliper, every candidate already drawn, fewer eligible than the lowest tier, or the case was over the age limit or outside common support. The engine reads it off the counts it keeps of each case's pool, so no draw changes. `Display` prints the design, one line per pass and the unmatched cases by reason, and starts with "0 of N cases attempted" when no case was tried. A result that does not account for every case is `Error::Unaccounted`.
- `Matched` gives its sets as columns: `unit_table()` one row per matched unit and role as `match_data()`, with `weight` raw (a focal unit 1, a control the sum of 1/m over its sets, as Studies I and II use it) and `weight_normalized` (a mean of 1 in each role, as `match_data()`), `long_table()` one row per unit and set as `get_matches()`, with the set's index date and a control's own later index date, and `pair_table()` one row per pair with the index date. `sets_of(row, role)` gives the sets a unit is in, `effective_sample_size(role)` and `total_effective_sample_size()` Kish's sizes summed in the order of the ids, `sample_sizes()` the counts of `summary.matchit()` by role, and `diagnostics(pass)` and `to_outcome(pass, ids)` the engine's diagnostics and outcome of each pass, so a door run with `PassSeeds::Legacy` reproduces the recorded outcomes of Studies I and II's jobs. `Display` prints the design, one line per pass with the sets by size, the sample sizes by role and the unmatched cases by reason.
- `UnitTable`, `LongTable` and `PairTable` are written with `write_csv(out, &ids)` and, with the `arrow` feature, made into a `RecordBatch` with `to_record_batch(&ids)`, the rows replaced by the caller's labels (text, integers or a dictionary of them, kept in their type) and the dates as ISO dates or `Date32`. Labels too few for the rows are `Error::TooFewLabels`, a failing writer `Error::Write`.
- Bridges between the engine and `Matched`: `Matched::from_outcome(&outcome, &ids)` and `from_outcomes(&[(name, &outcome)], &ids)` read the outcomes of `MatchJob` runs, a cascade's passes in order, and `to_unit_weight_table(&ids)` and `to_pair_weight_table(&ids)` give the engine's weight tables, with the rows and bits of `match_weights_from_pairs` and `pair_weights_from_pairs` on the sets' pairs, so code on the engine can move to the door one call at a time. An outcome does not name the cases it left unmatched, so these are counted and not listed.
- `treatment::match_groups(&TreatmentData, &Options)`, treatment-group matching as `matchit()` does it, with `matchit()`'s defaults: 1:1 nearest neighbour without replacement on a logistic propensity score, for the ATT. `Method` holds each method's options in its own variant, so an option of one method cannot be given to another: `Nearest` (ratio, replacement, a `Caliper`, `m_order`), `Optimal`, `Full`, `Quick`, `Subclass`, `Exact`, `Cem`, and `RandomEligible`, a random control among the eligible, which is not a `matchit()` method. `Distance` is a propensity score, the Mahalanobis or Euclidean distance of the covariates, a score column, or none. The estimand sets the focal group, the untreated under the ATC, and a method refuses an estimand it does not target. A seed is required when the method draws (`Order::Random`, `RandomEligible`) and refused when it draws nothing. Every focal unit without a match is in `unmatched()` with its reason. The options run as a `MatchSpec` through `run_spec`, so both give the same pairs and weights. `Options::check` and `Plan` check the options without data.
- `Matched` holds either group as focal: `focal_role()` and `other_role()` are the treated and the untreated, or the reverse under the ATC, and `SampleSizes` gives the `focal` and `other` groups with their roles. It holds subclasses and strata as well as pairs (`MatchKind::Subclasses` and `MatchKind::Strata`), with `subclasses()`, `subclass_of(row)` and the method's weights in `unit_table()`. `match_matrix()` gives `match.matrix`, `estimand()` the estimand asked for and the one realised (`EstimandReport`), `distance()` the score of each row, which `UnitTable` also carries, and `propensity()` the fitted model. `Unmatched::EmptyStratum` and `Unmatched::NotSelected` are the reasons of subclass and full matching. `Caliper` is a caliper with its unit, `Sd` or `Units`, never a bare number.
- `Constraint`, the named constraints of the new door: `exact` on a categorical column, `within` on a numeric one, `within_days` on a date column and `birth_window`. The missing-value policy is kept apart from the rule (`on_missing` for a caliper, `missing_as_level` for an exact key), so `Constraint::check` refuses a policy given to a rule it does not fit. A column the cohort lacks is refused with the names it has. `CaliperMissing` is at the crate root and has serde.
- `MatchSpec.discard` and `reestimate` apply to subclass, full, optimal, quick and genetic matching as they do to nearest matching. Exact, CEM and cardinality matching still refuse `discard`.
- Diagnostics and the subclass, full and quick outcomes list the ids of the units that common-support trimming leaves out (`TrimmedUnits`).
- `match_trials_with` takes `TrialMatching` with `PeriodDates::PerPerson` for each person's own period dates and `PeriodStrata` for strata that change between trials.
- One-call sensitivity values for matched sets: the signed rank test, the m-statistic and its interval, the Mantel-Haenszel test for binary outcomes, Gehan's test for censored times, and the gamma at which the Hodges-Lehmann bound reaches a value.
- `ExactMatchConstraint::on_key`, `allowing_unknown` and `with_reason`, the rule `GenderMatch` was, for any strata key.
- An `Option` of a constraint is a constraint group; `None` allows every pair.
- `ResidenceSpell::from_register` turns `epistat_register`'s residence spells into the periods `MustBeResidentInSpells` reads, with `None` for a person without spells.
- `CompleteDataDf` lets the caller choose the complete-data degrees of freedom in `pool_effects`.
- `Classify` and stable `matching.*` error codes. `MatchJob`'s constraints have a `check()` that refuses a negative or non-finite caliper or date window before matching.
- A field caliper in standard deviations works with `reestimate`.
- An undefined average number of controls per case is reported as `None`.

### Changed

- `ScoreTable::from_map` orders its scores by id, so a table built from a hash map no longer depends on the map's hasher, whose seed changes from run to run. No matcher read the order of such a table, so no result changes.
- Quick matching drops a stratum with too few units instead of failing the run.
- The balance statistics, the type 7 quantile of CEM and subclassification, and the Brent minimiser of CBPS are the shared ones from `epistat-stats` and `epistat-optim`. Results are unchanged.

### Deprecated

All of these are removed in the next release that breaks the API.

- `Estimand` at the crate root (use `epistat_core::Estimand`).
- `UnitRole::Anchor` and `UnitRole::Candidate` (use `UnitRole::Case` and `UnitRole::Control`).
- `MatchWeightMethod::AnchorUnitCandidateFractional` and `CandidateUnitAnchorFractional` (use `CaseUnitControlFractional` and `ControlUnitCaseFractional`).
- `effective_sample_size` (use `epistat_stats::weighted::effective_sample_size` on a slice).
- `constraints::GenderMatch` (use `ExactMatchConstraint::on_key(key)`, with `.allowing_unknown()` for `allow_unknown` and `.with_reason("gender_mismatch")` to keep the reason it is counted under).
- `constraints::MissingPolicy` (use `CaliperMissing`, the same enum).
- `effects::cluster_resamples` (use `epistat_rng::resample_counts(n, epistat_rng::replicate_seed(seed, r))`, the same draws as counts).
- The spec keys `min_anchors` and `min_candidates` are still read, as aliases of the case and control names.

### Removed

- The crate's own `Estimand` enum, `CbpsEstimand` and `effects::Target`, in favour of `epistat_core::Estimand`.
- `AnchorRecord`, `CandidateRecord`, `StrataExactConstraint`, `UsedControlsVec`, and the aliases of the exact, quick and full outcome types.
- The `bon` dependency.

### Fixed

- A subclass or optimal run with `reestimate` keeps the first-fit scores of the trimmed units, as `matchit()` reports them.
- Weights and balance of pair matching under the ATC. The pair matchers take the focal group as their cases, the untreated units under the ATC, and form `matchit()`'s matched sets. `MatchWeightMethod::for_estimand(Estimand::Atc)` gave the treated units weight 1 and `balance_report` standardised by the treated units' standard deviation, both reading the cases as the treated units. Now `for_estimand` gives `CaseUnitControlFractional` for the ATT and the ATC, and `BalanceWeights::from_outcome` standardises by the cases' standard deviation, so the weights and the standardised differences are `matchit(estimand = "ATC")`'s. The differences are the cases' minus the controls', which under the ATC is `summary.matchit()`'s with the sign changed. On `lalonde` with 1:2 nearest matching with replacement the old weights were off by up to 79 raw and 22 normalised, and the standardised differences by up to 0.20 before and 0.43 after matching. A pair outcome built by hand with `MatchOutcome::from_pairs` under the ATC takes the untreated unit as the case of each pair. `ControlUnitCaseFractional` remains for pairs written the other way round. `balance_summary` on weights given from outside keeps reading the cases as the treated units.

### Results

The effect bootstrap draws its replicates as counts with `epistat_rng::resample_counts`. The pairs drawn are those of 0.2.0, but a replicate's rows are grouped by pair rather than in the order of the draws, so the refitted model sums them in another order and the last bits of the replicates, their standard error and the intervals can change. No other released result changes.

## [0.2.0] - 2026-11-22

- Optimal and full matching by minimum-cost flow, fine, near-fine and refined balance, coarsened exact matching, generalised full matching and subclassification as in MatchIt.
- Genetic matching, cardinality and profile matching on the crate's own solver, the Abadie-Imbens estimator, vector matching for more than two groups, and matching after multiple imputation.
- Effect estimates with cluster-robust variances, the bootstrap of matched sets, sensitivity analysis for matched samples, and sequential trial emulation.
- The covariate balancing propensity score, and a propensity fit through `epistat-glm` with links, weights and refit.
- k-d tree search, sweeps for risk-set matching, and a columnar cohort that can be built from Arrow arrays.

## [0.1.0] - 2026-11-20

- First release as `epistat-matching`. It continues `cohort_matching`, which was published separately on crates.io up to 0.8. Replace `cohort_matching` with `epistat-matching` in `Cargo.toml`.
- Nearest-neighbour, exact and risk-set matching with propensity scores, balance reports and effect estimates.
