//! A typology of people's sequences with the share of each type in two arms,
//! the pairs cluster bootstrap of the differences in share, and the stability
//! of the typology under refits with random cluster weights, in one call.
//!
//! # Algorithm
//!
//! Person $i$ has a sequence, a weight $w_i \ge 0$, a cluster $g(i)$, such as a
//! family, and an arm, exposed or comparator. [`typology_report`] does five
//! things.
//!
//! 1. Distinct sequences. The people are collapsed to their distinct
//!    sequences, each with the fixed-point sum ([`FixedPoint`]) of the weights
//!    of the people carrying it, and sorted heaviest first, ties by the
//!    sequence's ranks in order. The sort fixes the order the fit's seeding
//!    walks, so the typology does not depend on the order of the people.
//! 2. Fit. [`fit_typology`] fits the distinct sequences with their weights
//!    and the costs of the distance derived from them. The weight of a type is
//!    the sum of its sequences' weights, added in the sorted order.
//! 3. Shares. With $W_A(t)$ the fixed-point sum of the weights of the people
//!    of arm $A$ in type $t$, and $W_A$ the fixed-point sum of those sums over
//!    the types, the share of type $t$ in arm $A$ is, in percent,
//!
//!    $$
//!    p_A(t) = 100 \thinspace \frac{W_A(t)}{W_A},
//!    $$
//!
//!    undefined when $W_A = 0$. The estimate for type $t$ is the difference
//!    in share, exposed minus comparator.
//! 4. Share bootstrap. Replicate $r$ of the pairs cluster bootstrap \[1\] draws
//!    $G$ of the $G$ clusters with replacement,
//!    `epistat_rng::resample_counts(G, replicate_seed(seed, r))`, and each
//!    $W_A(t)$ of the replicate is
//!
//!    $$
//!    W_A^{(r)}(t) = \sum_{g} k_g \thinspace T_g(A, t),
//!    $$
//!
//!    with $k_g$ the times cluster $g$ is drawn and $T_g(A, t)$ the correctly
//!    rounded sum of the weights of its people in the cell
//!    ([`epistat_stats::sum::exact_by_group`]). The sum over clusters is that
//!    of [`epistat_stats::sum::lanes::sum_map2`]. The arm total is the
//!    pairwise sum of its cells in type order, the first half of the types and
//!    then the second, recursively. The typology stays fixed. The difference
//!    in share of each replicate is returned, undefined when either arm has no
//!    weight in it, and the caller forms the standard error or a percentile
//!    interval from these draws.
//! 5. Stability. Replicate $r$ gives each cluster $g$ the weight $u_g$ from
//!    `epistat_rng::dirichlet_weights(G, seeds[r])`, exponential variates
//!    scaled to mean 1 (the fractional random weight, or Bayesian, bootstrap
//!    \[2\]\[3\]), and each distinct sequence the fixed-point sum of
//!    $w_i \thinspace u_{g(i)}$ over its people. For each number of
//!    types asked for, the distinct sequences are fitted with the full
//!    weights, and [`refit_agreements`] refits them under each replicate's
//!    weights and compares each refit with that fit under the full weights.
//!    Reweighting rather than resampling keeps every sequence in every
//!    replicate, so the partitions can be compared sequence by sequence.
//!
//! The mean of the adjusted Rand indices, and of the shares agreeing, is the
//! compensated sum ([`epistat_stats::sum::compensated`]) in replicate order
//! divided by their number, over the replicates whose refit has at least $k$
//! sequences of positive weight and a defined index.
//!
//! # Edge cases
//!
//! - A number of types above the number of distinct sequences is skipped in
//!   the stability check; one above it for the fit is [`Error::Types`].
//! - People without weight still enter the distinct sequences, with weight 0.
//!
//! # References
//!
//! 1. Davison AC, Hinkley DV. Bootstrap methods and their application.
//!    Cambridge: Cambridge University Press; 1997. Section 3.8.
//! 2. Rubin DB. The Bayesian bootstrap. Ann Stat. 1981;9(1):130-4.
//! 3. Studer M. Validating sequence analysis typologies using parametric
//!    bootstrap. Sociol Methodol. 2021;51(2):290-318.
//!    doi:10.1177/00811750211014232

#![expect(
    clippy::cast_possible_truncation,
    reason = "people and distinct sequences are numbered within the u32 limit of a sequence set, and types within u32 by the fit"
)]

use std::cmp::Ordering;
use std::collections::HashMap;

use epistat_core::{Bootstrap, InputError, Seed};
use epistat_rng::{dirichlet_weights, replicate_seed, resample_counts};
use epistat_stats::sum::decimal::FixedPoint;
use epistat_stats::sum::{compensated, exact_by_group, lanes};
use rayon::prelude::*;

use crate::Error;
use crate::error::{length, weights as check_weights};
use crate::positionwise::SequenceSet;
use crate::validation::{KMedoids, RefitWeights, Typology, fit_typology, refit_agreements};

/// The people of a typology: one sequence each, with a weight, a cluster and
/// an arm.
pub struct People<'a> {
    sequences: &'a SequenceSet<'a>,
    weight: &'a [f64],
    cluster: &'a [u32],
    exposed: &'a [bool],
    clusters: usize,
}

impl<'a> People<'a> {
    /// The people from their sequences, weights, cluster codes and arms,
    /// `true` for the exposed. The clusters are numbered $0$ to $G - 1$, with
    /// $G$ one more than the largest code; a code no person carries still
    /// takes part in the draws.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when the columns differ in length from the sequences
    /// or a weight is negative or not finite; [`Error::CostsOnSet`] when the
    /// set carries a cost table.
    pub fn new(
        sequences: &'a SequenceSet<'a>,
        weight: &'a [f64],
        cluster: &'a [u32],
        exposed: &'a [bool],
    ) -> Result<Self, Error> {
        if sequences.costs().is_some() {
            return Err(Error::CostsOnSet);
        }
        length("weight", sequences.count, weight.len())?;
        length("cluster", sequences.count, cluster.len())?;
        length("exposed", sequences.count, exposed.len())?;
        check_weights("weight", weight)?;
        let clusters = cluster.iter().copied().max().map_or(0, |m| m as usize + 1);
        Ok(Self {
            sequences,
            weight,
            cluster,
            exposed,
            clusters,
        })
    }
}

epistat_core::spec! {
    /// What [`typology_report`] computes besides the fit: the precision of
    /// its sums of weights, the share bootstrap and the stability check. By
    /// default neither the bootstrap nor the stability check runs.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ValidationOptions {
        required {
            /// The decimals of the fixed-point sums of weights, as
            /// [`FixedPoint::new`] takes them.
            sum_decimals / get_sum_decimals: u32, r _;
        }
        optional {
            /// The replicates and root seed of the share bootstrap; no
            /// replicates leave the draws empty.
            bootstrap / get_bootstrap: Bootstrap = Bootstrap::new(0, Seed(0)), r _;
            /// The seed of each stability replicate's cluster weights.
            stability / get_stability: Vec<Seed> = Vec::new(), r _;
            /// The numbers of types whose stability is checked.
            stability_types / get_stability_types: Vec<usize> = Vec::new(), r _;
        }
    }
}

/// The share of one type in each arm.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct TypeShare {
    /// The summed weight of the exposed and of the comparators in the type.
    pub weight: [f64; 2],
    /// The share of each arm in the type, in percent, `None` for an arm
    /// without weight.
    pub share: [Option<f64>; 2],
    /// The exposed share minus the comparator share.
    pub difference: Option<f64>,
    /// The difference in each replicate of the share bootstrap.
    pub draws: Vec<Option<f64>>,
}

/// The agreement of refits under random cluster weights with the fit under
/// the full weights, for one number of types.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct Stability {
    /// The number of types.
    pub k: usize,
    /// Replicates with a defined adjusted Rand index.
    pub replicates: usize,
    /// Replicates with fewer than $k$ sequences of positive weight, or an
    /// undefined index.
    pub degenerate: usize,
    /// The mean adjusted Rand index over the replicates counted.
    pub mean_adjusted_rand: Option<f64>,
    /// The smallest of those indices.
    pub min_adjusted_rand: Option<f64>,
    /// The mean share agreeing over the same replicates, `None` when one of
    /// them has none.
    pub mean_share_agreeing: Option<f64>,
}

/// The result of [`typology_report`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct TypologyReport {
    /// The first person carrying each distinct sequence, in the order fitted:
    /// heaviest first, ties by the sequence.
    pub distinct: Vec<u32>,
    /// The summed weight of each distinct sequence.
    pub weights: Vec<f64>,
    /// The fit; its medoids and labels refer to the distinct sequences.
    pub typology: Typology,
    /// The summed weight of each type.
    pub weight_by_type: Vec<f64>,
    /// The type of each person.
    pub types: Vec<u32>,
    /// One per type.
    pub shares: Vec<TypeShare>,
    /// One per number of types checked that does not exceed the distinct
    /// sequences, in the order asked.
    pub stability: Vec<Stability>,
}

/// Fit a typology of the people's sequences and report the share of each
/// type in each arm, its pairs cluster bootstrap and the stability of the
/// typology. See the [module documentation](self).
///
/// # Errors
///
/// As [`fit_typology`] and [`refit_agreements`]; [`Error::Sum`] for decimals
/// [`FixedPoint::new`] refuses or a fixed-point total out of range; [`Error::Input`] for no people.
pub fn typology_report(
    people: &People<'_>,
    settings: &KMedoids,
    seed: Seed,
    validation: &ValidationOptions,
) -> Result<TypologyReport, Error> {
    let set = people.sequences;
    if set.count == 0 {
        return Err(InputError::Empty { what: "people" }.into());
    }
    let sums = FixedPoint::new(validation.sum_decimals).map_err(Error::Sum)?;
    let (distinct, of_person, weights) = distinct_sequences(people, sums)?;
    let encoded: Vec<u8> = distinct
        .iter()
        .flat_map(|&person| set.at(person as usize).iter().copied())
        .collect();
    let fitted = SequenceSet::checked(&encoded, set.length, set.alphabet, None)?;
    let typology = fit_typology(&fitted, &weights, settings, seed)?;
    let labels = &typology.attempt.labels;
    let k = *settings.get_k();
    let mut weight_by_type = vec![0.0; k];
    for (&weight, &label) in weights.iter().zip(labels) {
        weight_by_type[label as usize] += weight;
    }
    let types: Vec<u32> = of_person.iter().map(|&s| labels[s as usize]).collect();

    let mut shares = point_shares(people, &types, k, sums)?;
    if validation.bootstrap.replicates > 0 {
        let draws = share_draws(people, &types, k, validation.bootstrap)?;
        for (t, share) in shares.iter_mut().enumerate() {
            share.draws = draws.iter().map(|replicate| replicate[t]).collect();
        }
    }

    let stability = stability(
        people, &of_person, &fitted, &weights, settings, seed, validation, sums,
    )?;
    Ok(TypologyReport {
        distinct,
        weights,
        typology,
        weight_by_type,
        types,
        shares,
        stability,
    })
}

/// The first person of each distinct sequence, sorted heaviest first and
/// then by the sequence, the distinct sequence of each person, and the
/// fixed-point summed weights.
type Distinct = (Vec<u32>, Vec<u32>, Vec<f64>);

/// The [`Distinct`] sequences of the people.
fn distinct_sequences(people: &People<'_>, sums: FixedPoint) -> Result<Distinct, Error> {
    let set = people.sequences;
    let mut index: HashMap<&[u8], usize> = HashMap::new();
    let mut first: Vec<u32> = Vec::new();
    let mut totals: Vec<i128> = Vec::new();
    let mut seen: Vec<usize> = Vec::with_capacity(set.count);
    for (person, &weight) in people.weight.iter().enumerate() {
        let next = first.len();
        let at = *index.entry(set.at(person)).or_insert(next);
        if at == next {
            first.push(person as u32);
            totals.push(0);
        }
        sums.add(&mut totals[at], weight).map_err(Error::Sum)?;
        seen.push(at);
    }
    let summed: Vec<f64> = totals
        .iter()
        .map(|&total| sums.value(total))
        .collect::<Result<_, _>>()
        .map_err(Error::Sum)?;
    let mut order: Vec<usize> = (0..first.len()).collect();
    order.sort_by(|&a, &b| {
        summed[b]
            .partial_cmp(&summed[a])
            .unwrap_or(Ordering::Equal)
            .then_with(|| set.at(first[a] as usize).cmp(set.at(first[b] as usize)))
    });
    let mut position = vec![0_u32; first.len()];
    for (rank, &s) in order.iter().enumerate() {
        position[s] = rank as u32;
    }
    Ok((
        order.iter().map(|&s| first[s]).collect(),
        seen.iter().map(|&s| position[s]).collect(),
        order.iter().map(|&s| summed[s]).collect(),
    ))
}

/// The arm of a person as a column: 0 exposed, 1 comparator.
fn arm(exposed: bool) -> usize {
    usize::from(!exposed)
}

/// The point shares, without draws.
fn point_shares(
    people: &People<'_>,
    types: &[u32],
    k: usize,
    sums: FixedPoint,
) -> Result<Vec<TypeShare>, Error> {
    let mut cells = vec![[0_i128; 2]; k];
    for ((&weight, &t), &exposed) in people.weight.iter().zip(types).zip(people.exposed) {
        sums.add(&mut cells[t as usize][arm(exposed)], weight)
            .map_err(Error::Sum)?;
    }
    let weight: Vec<[f64; 2]> = cells
        .iter()
        .map(|&[e, c]| -> Result<[f64; 2], epistat_stats::Error> {
            Ok([sums.value(e)?, sums.value(c)?])
        })
        .collect::<Result<_, epistat_stats::Error>>()
        .map_err(Error::Sum)?;
    let mut totals = [0_i128; 2];
    for cell in &weight {
        for a in 0..2 {
            sums.add(&mut totals[a], cell[a]).map_err(Error::Sum)?;
        }
    }
    let totals = [
        sums.value(totals[0]).map_err(Error::Sum)?,
        sums.value(totals[1]).map_err(Error::Sum)?,
    ];
    Ok(weight
        .into_iter()
        .map(|weight| {
            let share = [0, 1].map(|a| share(weight[a], totals[a]));
            TypeShare {
                weight,
                share,
                difference: share[0].zip(share[1]).map(|(e, c)| e - c),
                draws: Vec::new(),
            }
        })
        .collect())
}

/// `part` as a percentage of `total`, `None` when the total is 0.
fn share(part: f64, total: f64) -> Option<f64> {
    (total != 0.0).then(|| 100.0 * part / total)
}

/// The difference in share of each type in each replicate of the pairs
/// cluster bootstrap.
fn share_draws(
    people: &People<'_>,
    types: &[u32],
    k: usize,
    bootstrap: Bootstrap,
) -> Result<Vec<Vec<Option<f64>>>, Error> {
    let g = people.clusters;
    // Column `2 t + a` holds the sums of cell (t, a) per cluster.
    let columns = exact_by_group(people.cluster, g, 2 * k, |i, out| {
        let own = 2 * types[i] as usize + arm(people.exposed[i]);
        for (column, slot) in out.iter_mut().enumerate() {
            *slot = if column == own { people.weight[i] } else { 0.0 };
        }
    })
    .map_err(Error::Sum)?;
    Ok((0..bootstrap.replicates)
        .into_par_iter()
        .map(|r| {
            let counts = resample_counts(g, replicate_seed(bootstrap.seed, r as u64));
            let cells: Vec<f64> = columns
                .iter()
                .map(|column| lanes::sum_map2(&counts, column, |c, v| f64::from(c) * v))
                .collect();
            let arm_cells = |a: usize| -> Vec<f64> { (0..k).map(|t| cells[2 * t + a]).collect() };
            let totals = [pairwise(&arm_cells(0)), pairwise(&arm_cells(1))];
            (0..k)
                .map(|t| {
                    let exposed = share(cells[2 * t], totals[0])?;
                    let comparator = share(cells[2 * t + 1], totals[1])?;
                    Some(exposed - comparator)
                })
                .collect()
        })
        .collect())
}

/// The pairwise sum of $n$ terms: the first $\lfloor n / 2 \rfloor$ plus the
/// rest, recursively, as polars 1.41 sums columns across a row.
fn pairwise(values: &[f64]) -> f64 {
    match values.len() {
        0 => 0.0,
        1 => values[0],
        n => pairwise(&values[..n / 2]) + pairwise(&values[n / 2..]),
    }
}

/// The stability of the typology at each number of types asked for.
fn stability(
    people: &People<'_>,
    of_person: &[u32],
    fitted: &SequenceSet<'_>,
    weights: &[f64],
    settings: &KMedoids,
    seed: Seed,
    validation: &ValidationOptions,
    sums: FixedPoint,
) -> Result<Vec<Stability>, Error> {
    if validation.stability.is_empty() || validation.stability_types.is_empty() {
        return Ok(Vec::new());
    }
    let n = weights.len();
    let replicate_weights: Vec<Vec<f64>> = validation
        .stability
        .par_iter()
        .map_init(Vec::new, |u, seed| {
            dirichlet_weights(people.clusters, *seed, u);
            let mut totals = vec![0_i128; n];
            for (i, &w) in people.weight.iter().enumerate() {
                let term = w * u[people.cluster[i] as usize];
                sums.add(&mut totals[of_person[i] as usize], term)
                    .map_err(Error::Sum)?;
            }
            totals
                .iter()
                .map(|&total| sums.value(total))
                .collect::<Result<Vec<f64>, _>>()
                .map_err(Error::Sum)
        })
        .collect::<Result<_, _>>()?;
    let flat: Vec<f64> = replicate_weights.concat();
    validation
        .stability_types
        .iter()
        .filter(|&&k| k <= n)
        .map(|&k| {
            let at_k = settings.clone().k(k);
            let reference = fit_typology(fitted, weights, &at_k, seed)?.attempt.labels;
            let refit = RefitWeights {
                full: weights,
                replicates: &flat,
            };
            let agreements = refit_agreements(fitted, refit, &reference, &at_k, seed)?;
            let mut rands = Vec::new();
            let mut shares = Vec::new();
            let mut degenerate = 0;
            for agreement in agreements {
                match agreement {
                    Some((Some(rand), share)) => {
                        rands.push(rand);
                        shares.push(share);
                    }
                    _ => degenerate += 1,
                }
            }
            let count = rands.len() as f64;
            let defined = !rands.is_empty();
            Ok(Stability {
                k,
                replicates: rands.len(),
                degenerate,
                mean_adjusted_rand: defined.then(|| compensated(rands.iter().copied()) / count),
                min_adjusted_rand: rands.iter().copied().reduce(f64::min),
                mean_share_agreeing: if defined {
                    shares
                        .iter()
                        .copied()
                        .collect::<Option<Vec<f64>>>()
                        .map(|shares| compensated(shares) / count)
                } else {
                    None
                },
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use epistat_core::{Bootstrap, Seed};
    use epistat_stats::sum::decimal::FixedPoint;

    use super::{People, Validation, pairwise, typology_report};
    use crate::positionwise::SequenceSet;
    use crate::validation::{Distance, FitSettings};

    fn sixteen() -> (Vec<u8>, Vec<f64>, Vec<u32>, Vec<bool>) {
        // Two courses, each with a variant, carried by 16 people in 8 families.
        let courses: [[u8; 4]; 4] = [[0, 0, 0, 0], [0, 0, 0, 1], [1, 1, 1, 1], [1, 1, 1, 0]];
        let mut encoded = Vec::new();
        let mut weight = Vec::new();
        let mut cluster = Vec::new();
        let mut exposed = Vec::new();
        for person in 0..16_u32 {
            encoded.extend(courses[(person % 4) as usize]);
            weight.push(if person % 3 == 0 { 0.5 } else { 1.25 });
            cluster.push(person / 2);
            exposed.push(person % 4 < 2 || person == 15);
        }
        (encoded, weight, cluster, exposed)
    }

    #[test]
    fn shares_sum_to_one_hundred_in_each_arm() {
        let (encoded, weight, cluster, exposed) = sixteen();
        let set = SequenceSet::new(&encoded, 4, 2, None).unwrap();
        let people = People::new(&set, &weight, &cluster, &exposed).unwrap();
        let validation = Validation {
            bootstrap: Bootstrap::new(20, Seed(4)),
            stability: (0..5).map(Seed).collect(),
            stability_types: vec![2, 3, 9],
            ..Validation::new(FixedPoint::new(15).unwrap())
        };
        let settings = FitSettings::new(Distance::Hamming, 2);
        let report = typology_report(&people, &settings, Seed(1), &validation).unwrap();
        assert_eq!(report.distinct.len(), 4);
        let exposed_total: f64 = report.shares.iter().map(|s| s.share[0].unwrap()).sum();
        assert!((exposed_total - 100.0).abs() < 1e-12);
        assert!(report.shares.iter().all(|s| s.draws.len() == 20));
        // Nine types exceed the four distinct sequences and are skipped.
        assert_eq!(report.stability.len(), 2);
        assert_eq!(
            report.stability[0].replicates + report.stability[0].degenerate,
            5
        );
        // The heaviest sequence is fitted first.
        let w = &report.weights;
        assert!(w.windows(2).all(|pair| pair[0] >= pair[1]));
    }

    #[test]
    fn the_report_does_not_depend_on_threads() {
        let (encoded, weight, cluster, exposed) = sixteen();
        let set = SequenceSet::new(&encoded, 4, 2, None).unwrap();
        let people = People::new(&set, &weight, &cluster, &exposed).unwrap();
        let validation = Validation {
            bootstrap: Bootstrap::new(30, Seed(9)),
            stability: (10..20).map(Seed).collect(),
            stability_types: vec![2],
            ..Validation::new(FixedPoint::new(15).unwrap())
        };
        let settings = FitSettings::new(Distance::dynamic_hamming(), 2);
        let run = || typology_report(&people, &settings, Seed(2), &validation).unwrap();
        let one = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(run);
        assert_eq!(one, run());
    }

    #[test]
    fn the_pairwise_sum_splits_at_half() {
        let values = [1e16, 1.0, -1e16, 1.0, 3.0];
        let expected: f64 = (1e16 + 1.0) + (-1e16 + (1.0 + 3.0));
        assert_eq!(pairwise(&values).to_bits(), expected.to_bits());
        assert_eq!(pairwise(&[] as &[f64]).to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn no_people_is_refused() {
        let set = SequenceSet::new(&[], 3, 2, None);
        if let Ok(set) = set {
            let people = People::new(&set, &[], &[], &[]).unwrap();
            let settings = FitSettings::new(Distance::Hamming, 1);
            let validation = Validation::new(FixedPoint::new(6).unwrap());
            assert!(typology_report(&people, &settings, Seed(1), &validation).is_err());
        }
    }
}
