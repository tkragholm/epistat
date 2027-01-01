//! The agreement of a classification with a reference: sensitivity,
//! specificity, predictive values and Cohen's kappa of a 2 x 2 table.
//!
//! # Formulas
//!
//! With $\mathit{tp}$ true positives, $\mathit{fn}$ false negatives,
//! $\mathit{fp}$ false positives and $\mathit{tn}$ true negatives against the
//! reference, and $n$ their sum,
//!
//! $$
//! \begin{aligned}
//! \text{sensitivity} &= \mathit{tp} / (\mathit{tp} + \mathit{fn}) \cr
//! \text{specificity} &= \mathit{tn} / (\mathit{tn} + \mathit{fp}) \cr
//! \text{positive predictive value} &= \mathit{tp} / (\mathit{tp} + \mathit{fp}) \cr
//! \text{negative predictive value} &= \mathit{tn} / (\mathit{tn} + \mathit{fn}) \cr
//! \kappa &= \frac{p_o - p_e}{1 - p_e}, \cr
//! p_o &= \frac{\mathit{tp} + \mathit{tn}}{n}, \qquad
//! p_e = \frac{(\mathit{tp} + \mathit{fn})(\mathit{tp} + \mathit{fp}) + (\mathit{fn} + \mathit{tn})(\mathit{fp} + \mathit{tn})}{n^2}
//! \end{aligned}
//! $$
//!
//! Kappa is Cohen's \[1\]: the agreement beyond what the two margins give by
//! chance, as a share of the most there could be.
//!
//! # Edge cases
//!
//! A proportion is `None` when its denominator is zero. Kappa is `None` for an
//! empty table and for a table in which the reference has one class only;
//! with both classes present $p_e$ is below 1. With one reference class the formula gives exactly 0
//! whatever the classification does, which is the absence of a measurement
//! rather than poor agreement, as in a stratum in which everyone is a
//! reference case. Kappa depends on the prevalence of the reference class, so
//! high agreement can go with a low kappa \[2\].
//!
//! The cells are `f64`, so a table may be weighted or the sum of resampled
//! clusters. For counts below $2^{26}$ the sums and products are exact, and
//! every result is the correctly rounded quotient of exact integers.
//!
//! # Bootstrap
//!
//! [`cluster_bootstrap`] resamples clusters with replacement, as
//! `epistat_inference::bootstrap::cluster_totals` does, and gives the table
//! of each classification in every replicate. All classifications share the
//! draws, so measures of different classifications are dependent as their
//! point estimates are. A replicate's table is the per-cluster cells weighted
//! by how often each cluster is drawn, so no rows are copied. The module
//! gives no analytic variance: the spread of a measure over the replicates
//! is its bootstrap variance.
//!
//! # References
//!
//! 1. Cohen J. A coefficient of agreement for nominal scales. Educational and
//!    Psychological Measurement 1960;20:37-46.
//! 2. Feinstein AR, Cicchetti DV. High agreement but low kappa: I. The
//!    problems of two paradoxes. J Clin Epidemiol 1990;43:543-549.

use epistat_core::codes::position_of;
use epistat_core::role::Role;
use epistat_core::{Bootstrap, InputError, Matrix, Table};
use epistat_inference::bootstrap::cluster_totals;

use crate::Error;
use crate::error::columns;
use crate::standardisation::clusters;

/// A 2 x 2 table of a classification against a reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Classification {
    /// Positive in the classification and the reference.
    pub true_positives: f64,
    /// Negative in the classification, positive in the reference.
    pub false_negatives: f64,
    /// Positive in the classification, negative in the reference.
    pub false_positives: f64,
    /// Negative in the classification and the reference.
    pub true_negatives: f64,
}

/// The quotient of `numerator` and `denominator`, `None` when the denominator is zero.
fn proportion(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator != 0.0).then(|| numerator / denominator)
}

impl Classification {
    /// The table of `true_positives`, `false_negatives`, `false_positives`
    /// and `true_negatives`, in that order.
    #[must_use]
    pub const fn new(
        true_positives: f64,
        false_negatives: f64,
        false_positives: f64,
        true_negatives: f64,
    ) -> Self {
        Self {
            true_positives,
            false_negatives,
            false_positives,
            true_negatives,
        }
    }

    /// $\mathit{tp} / (\mathit{tp} + \mathit{fn})$, `None` without a reference positive.
    #[must_use]
    pub fn sensitivity(&self) -> Option<f64> {
        proportion(
            self.true_positives,
            self.true_positives + self.false_negatives,
        )
    }

    /// $\mathit{tn} / (\mathit{tn} + \mathit{fp})$, `None` without a reference negative.
    #[must_use]
    pub fn specificity(&self) -> Option<f64> {
        proportion(
            self.true_negatives,
            self.true_negatives + self.false_positives,
        )
    }

    /// $\mathit{tp} / (\mathit{tp} + \mathit{fp})$, `None` without a positive classification.
    #[must_use]
    pub fn positive_predictive_value(&self) -> Option<f64> {
        proportion(
            self.true_positives,
            self.true_positives + self.false_positives,
        )
    }

    /// $\mathit{tn} / (\mathit{tn} + \mathit{fn})$, `None` without a negative classification.
    #[must_use]
    pub fn negative_predictive_value(&self) -> Option<f64> {
        proportion(
            self.true_negatives,
            self.true_negatives + self.false_negatives,
        )
    }

    /// Cohen's kappa, `None` for an empty table or a reference with one
    /// class.
    #[must_use]
    pub fn cohens_kappa(&self) -> Option<f64> {
        let (tp, fn_, fp, tn) = (
            self.true_positives,
            self.false_negatives,
            self.false_positives,
            self.true_negatives,
        );
        let n = tp + fn_ + fp + tn;
        if n == 0.0 || tp + fn_ == 0.0 || fp + tn == 0.0 {
            return None;
        }
        let observed = (tp + tn) / n;
        let expected = ((tp + fn_) * (tp + fp) + (fn_ + tn) * (fp + tn)) / (n * n);
        Some((observed - expected) / (1.0 - expected))
    }
}

impl Classification {
    /// The table of one record per person: whether the classification is
    /// positive and whether the reference is.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for slices of different length and for no records.
    pub fn from_records(classified: &[bool], reference: &[bool]) -> Result<Self, Error> {
        columns(&[
            ("classification", classified.len()),
            ("reference", reference.len()),
        ])?;
        if classified.is_empty() {
            return Err(InputError::Empty {
                what: "classification",
            }
            .into());
        }
        let mut cells = [0.0_f64; 4];
        for (&c, &r) in classified.iter().zip(reference) {
            let cell = match (r, c) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            };
            cells[cell] += 1.0;
        }
        Ok(Self::new(cells[0], cells[1], cells[2], cells[3]))
    }

    /// [`from_records`](Self::from_records) of the binary columns
    /// `classification` and `reference` of `table`, each a bool column or 0
    /// and 1.
    ///
    /// # Errors
    ///
    /// As [`from_records`](Self::from_records), and [`Error::Input`] for a
    /// column that is missing, not binary or null.
    pub fn from_table(
        table: &Table<'_>,
        classification: &str,
        reference: &str,
    ) -> Result<Self, Error> {
        let classified = Role::new("classification", classification).binary(table)?;
        let reference = Role::new("reference", reference).binary(table)?;
        Self::from_records(classified.values(), reference.values())
    }
}

/// A table at the point estimate and in each replicate of a bootstrap.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplicatedTable {
    point: Classification,
    replicates: Vec<Classification>,
}

impl ReplicatedTable {
    /// The table of all rows.
    #[must_use]
    pub const fn point(&self) -> &Classification {
        &self.point
    }

    /// The table of each replicate, in replicate order.
    #[must_use]
    pub fn replicates(&self) -> &[Classification] {
        &self.replicates
    }
}

impl ReplicatedTable {
    /// `measure` of each replicate in which it is defined, in replicate order,
    /// such as `table.draws(Classification::sensitivity)`.
    pub fn draws(&self, measure: impl Fn(&Classification) -> Option<f64>) -> Vec<f64> {
        self.replicates.iter().filter_map(measure).collect()
    }
}

/// The table of each of `classifications` against `reference`, at the point
/// and in each replicate of a pairs cluster bootstrap that they share.
///
/// `cluster[i]` labels the cluster of row `i`. The clusters are numbered in
/// the order of their labels, and replicate `r` draws as many clusters as
/// there are, with replacement, from `replicate_seed(bootstrap.seed, r)`.
/// See the [module](self).
///
/// # Errors
///
/// [`Error::Input`] when a column has another length than `reference`.
pub fn cluster_bootstrap(
    cluster: &[u32],
    reference: &[bool],
    classifications: &[&[bool]],
    bootstrap: Bootstrap,
) -> Result<Vec<ReplicatedTable>, Error> {
    let mut lengths = vec![("reference", reference.len()), ("cluster", cluster.len())];
    lengths.extend(classifications.iter().map(|c| ("classification", c.len())));
    columns(&lengths)?;
    let mut labels = cluster.to_vec();
    labels.sort_unstable();
    labels.dedup();
    let code = |label: &u32| position_of(&labels, label);
    // Per-cluster cells: tp, fn, fp and tn of each classification in turn.
    let mut cells = vec![vec![0.0_f64; labels.len()]; 4 * classifications.len()];
    for (row, (label, &truth)) in cluster.iter().zip(reference).enumerate() {
        let local = code(label);
        for (k, classification) in classifications.iter().enumerate() {
            let cell = match (truth, classification[row]) {
                (true, true) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (false, false) => 3,
            };
            cells[4 * k + cell][local] += 1.0;
        }
    }
    let totals = if cells.is_empty() || labels.is_empty() {
        None
    } else {
        let views: Vec<&[f64]> = cells.iter().map(Vec::as_slice).collect();
        Some(
            cluster_totals(&views, bootstrap).map_err(|error| match error {
                epistat_inference::Error::Input(input) => Error::Input(input),
                _ => Error::Input(InputError::Empty {
                    what: "the per-cluster cells",
                }),
            })?,
        )
    };
    Ok((0..classifications.len())
        .map(|k| {
            let sum = |cell: usize| cells[4 * k + cell].iter().sum::<f64>();
            ReplicatedTable {
                point: Classification::new(sum(0), sum(1), sum(2), sum(3)),
                replicates: totals
                    .iter()
                    .flat_map(Matrix::rows)
                    .map(|t| {
                        Classification::new(t[4 * k], t[4 * k + 1], t[4 * k + 2], t[4 * k + 3])
                    })
                    .collect(),
            }
        })
        .collect())
}

/// [`cluster_bootstrap`] of the columns of `table`: `cluster`, whose labels
/// are numbered in their natural order, the binary column `reference` and the
/// binary columns `classifications`, each a bool column or 0 and 1.
///
/// # Errors
///
/// As [`cluster_bootstrap`], and [`Error::Input`] for a column that is
/// missing, of the wrong kind or null.
pub fn cluster_bootstrap_from_table(
    table: &Table<'_>,
    cluster: &str,
    reference: &str,
    classifications: &[impl AsRef<str>],
    bootstrap: Bootstrap,
) -> Result<Vec<ReplicatedTable>, Error> {
    let cluster = clusters(Some(cluster), table)?;
    let reference = Role::new("reference", reference).binary(table)?;
    let held = classifications
        .iter()
        .map(|name| Role::new("classification", name.as_ref()).binary(table))
        .collect::<Result<Vec<_>, _>>()?;
    let views: Vec<&[bool]> = held.iter().map(epistat_core::Col::values).collect();
    cluster_bootstrap(&cluster, reference.values(), &views, bootstrap)
}

#[cfg(test)]
mod tests {
    use super::{
        Bootstrap, Classification, Table, cluster_bootstrap, cluster_bootstrap_from_table,
    };

    /// Cohen's example of two raters, written as a classification and a
    /// reference: 45 and 15 agreements, 25 and 15 disagreements, so
    /// $p_o = 0.6$, $p_e = 0.54$ and $\kappa = 0.06 / 0.46$.
    #[test]
    fn kappa_of_a_worked_table() {
        let table = Classification::new(45.0, 15.0, 25.0, 15.0);
        assert_eq!(table.cohens_kappa(), Some((0.6 - 0.54) / (1.0 - 0.54)));
        assert_eq!(table.sensitivity(), Some(0.75));
        assert_eq!(table.specificity(), Some(15.0 / 40.0));
        assert_eq!(table.positive_predictive_value(), Some(45.0 / 70.0));
        assert_eq!(table.negative_predictive_value(), Some(0.5));
    }

    #[test]
    fn perfect_agreement_is_one() {
        let table = Classification::new(10.0, 0.0, 0.0, 30.0);
        assert_eq!(table.cohens_kappa(), Some(1.0));
    }

    /// One reference class leaves kappa undefined where the formula would
    /// give 0 whatever the classification does.
    #[test]
    fn one_reference_class_or_an_empty_table_is_undefined() {
        assert_eq!(Classification::new(8.0, 2.0, 0.0, 0.0).cohens_kappa(), None);
        assert_eq!(Classification::new(0.0, 0.0, 3.0, 7.0).cohens_kappa(), None);
        assert_eq!(Classification::new(0.0, 0.0, 0.0, 0.0).cohens_kappa(), None);
        let empty = Classification::new(0.0, 0.0, 0.0, 0.0);
        assert_eq!(empty.sensitivity(), None);
        assert_eq!(empty.specificity(), None);
        assert_eq!(empty.positive_predictive_value(), None);
        assert_eq!(empty.negative_predictive_value(), None);
    }

    fn bootstrap(replicates: usize) -> Bootstrap {
        Bootstrap::new(replicates, epistat_core::Seed(7))
    }

    #[test]
    fn the_point_table_counts_the_rows() {
        let reference = [true, true, false, false, true];
        let found = [true, false, true, false, true];
        let [tables] = cluster_bootstrap(&[0, 0, 1, 2, 2], &reference, &[&found], bootstrap(5))
            .unwrap()
            .try_into()
            .unwrap();
        assert_eq!(tables.point, Classification::new(2.0, 1.0, 1.0, 1.0));
        assert_eq!(tables.replicates.len(), 5);
    }

    #[test]
    fn with_one_row_per_cluster_every_replicate_has_all_rows() {
        let n = 40;
        let reference: Vec<bool> = (0..n).map(|i| i % 3 == 0).collect();
        let found: Vec<bool> = (0..n).map(|i| i % 4 == 0).collect();
        let cluster: Vec<u32> = (0..n).map(|i| 1000 - i).collect();
        let tables = cluster_bootstrap(&cluster, &reference, &[&found], bootstrap(30)).unwrap();
        for t in &tables[0].replicates {
            let total = t.true_positives + t.false_negatives + t.false_positives + t.true_negatives;
            assert!((total - f64::from(n)).abs() < 1e-12);
        }
    }

    #[test]
    fn classifications_share_the_draws_and_labels_only_order_clusters() {
        let reference = [true, false, true, true, false, true, false, false];
        let found = [true, false, false, true, true, true, false, false];
        let other = [false, false, true, true, false, false, true, false];
        let cluster = [5, 5, 9, 2, 2, 9, 7, 7];
        let both =
            cluster_bootstrap(&cluster, &reference, &[&found, &other], bootstrap(50)).unwrap();
        let alone = cluster_bootstrap(&cluster, &reference, &[&found], bootstrap(50)).unwrap();
        assert_eq!(both[0], alone[0]);
        let shifted: Vec<u32> = cluster.iter().map(|c| c * 10 + 3).collect();
        let relabelled = cluster_bootstrap(&shifted, &reference, &[&found], bootstrap(50)).unwrap();
        assert_eq!(relabelled[0], alone[0]);
        let defined = both[0].draws(Classification::sensitivity);
        assert!(defined.len() <= 50 && !defined.is_empty());
    }

    #[test]
    fn a_table_may_name_its_clusters() {
        let found = [true, false, false, true];
        let truth = [true, true, false, true];
        let table = Table::builder()
            .col("family", ["b", "a", "b", "c"].map(str::to_owned).to_vec())
            .col("found", found.to_vec())
            .col("true", truth.to_vec())
            .build()
            .unwrap();
        let by_name =
            cluster_bootstrap_from_table(&table, "family", "true", &["found"], bootstrap(9));
        let by_code = cluster_bootstrap(&[1, 0, 1, 2], &truth, &[&found], bootstrap(9));
        assert_eq!(by_name.unwrap(), by_code.unwrap());
    }

    #[test]
    fn columns_of_another_length_are_refused() {
        assert!(cluster_bootstrap(&[0, 1], &[true, false], &[&[true]], bootstrap(3)).is_err());
    }
}
