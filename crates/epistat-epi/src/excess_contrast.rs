//! The excess of the exposed over the unexposed in one group against that in
//! another: the difference between the two excesses and their ratio, also
//! standardised to the strata of the reference group.
//!
//! The excess of a group is the weighted mean outcome of its exposed rows less
//! that of its unexposed rows. [`ExcessContrast`] compares the rows of a group
//! with the others, the reference, for any number of outcomes at once.
//!
//! # Algorithm
//!
//! With $W$ the sum of the weights $w_i$ of the rows of one group and arm and
//! $M$ their weighted mean, row $i$ has the influence
//! $$ \psi_i(M) = \frac{w_i (y_i - M)}{W} $$
//! on the mean, on the scale whose squares sum to the variance \[1\], with the
//! opposite sign for an unexposed row in an excess. A ratio $R = A / B$ has
//! $\psi(R) = (\psi(A) - R \psi(B)) / B$.
//!
//! The standardised excess of group $k$ is $S_k = \sum_s p_s d_{ks}$, with
//! $d_{ks}$ its excess in stratum $s$ and $p_s$ the share of the stratum in
//! the weight of the exposed rows of the reference. Its influence has two
//! parts,
//! $$ \psi_i(S_k) = \pm p_s \frac{w_i (y_i - M_{ksa})}{W_{ksa}} $$
//! for a row of group $k$, stratum $s$ and arm $a$, and
//! $$ \psi_i(S_k) = \frac{w_i (d_{ks} - S_k)}{W_{r1}} $$
//! for an exposed row of the reference in stratum $s$, because the shares are
//! estimated. A row of the reference has both in $S_r$.
//!
//! The variance is the sum over clusters of the squared sum of the influence,
//! without a small-sample factor. With a second clustering it is the sum of
//! the two one-way variances less that of their intersection \[2\].
//!
//! # Edge cases
//!
//! - A group without exposed or without unexposed rows of positive weight has
//!   no contrast.
//! - A ratio is `None` when the excess of the reference is 0.
//! - The standardised ratio is `None` when a group lacks an arm in a stratum
//!   where the reference has exposed rows.
//! - A two-way variance that is not positive has no standard error, and
//!   neither has a variance of a single cluster.
//!
//! # References
//!
//! 1. Hampel FR. The influence curve and its role in robust estimation. J Am
//!    Stat Assoc. 1974;69(346):383-93. doi:10.1080/01621459.1974.10482962
//! 2. Cameron AC, Gelbach JB, Miller DL. Robust inference with multiway
//!    clustering. J Bus Econ Stat. 2011;29(2):238-49.
//!    doi:10.1198/jbes.2010.07136

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{
    CodeOrder, Col, Diagnostics, Estimator, FitError, Fitted, Glance, InputError, Missing, Table,
    Weights,
};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use rayon::prelude::*;

use crate::Error;
use crate::standardisation::{Kept, shown};

epistat_core::spec! {
    /// The excess of one group against that of the others; see the
    /// [module](self).
    ///
    /// ```
    /// use epistat_core::{Estimator, Table};
    /// use epistat_epi::excess_contrast::ExcessContrast;
    ///
    /// let data = Table::builder()
    ///     .col("exposed", &[true, true, false, false, true, true, false, false])
    ///     .col("urban", &[true, true, true, true, false, false, false, false])
    ///     .col("cost", &[10.0, 14.0, 3.0, 5.0, 7.0, 9.0, 1.0, 2.0])
    ///     .build()?;
    /// let contrasts = ExcessContrast::new()
    ///     .treated("exposed")
    ///     .group("urban")
    ///     .outcomes(["cost"])
    ///     .fit(&data)?;
    /// // 12 - 4 among the urban rows and 8 - 1.5 among the others.
    /// assert_eq!(contrasts.get("cost").unwrap().difference(), Some(1.5));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct ExcessContrast {
        optional {
            /// The numeric columns whose excesses are compared.
            outcomes / get_outcomes: Vec<String> as list = Vec::new(), r _;
            /// What a null in a column a role reads does. Under
            /// [`Missing::DropRows`] a null in one outcome leaves its row out
            /// of every outcome.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The binary column of the exposed.
            treated / get_treated: String as into, r _;
            /// The binary column that is true for the rows of the group and
            /// false for those of the reference.
            group / get_group: String as into, r _;
            /// The column of the strata of the standardised ratio. Without it
            /// no ratio is standardised.
            strata / get_strata: String as into, r _;
            /// The column of the weights.
            weights / get_weights: Weights as into, r _;
            /// The column of the clusters whose rows may be dependent.
            /// Without it each row is a cluster.
            cluster / get_cluster: String as into, r _;
            /// The column of a second clustering, crossed with the first.
            second_cluster / get_second_cluster: String as into, r _;
        }
    }
}

/// The standard errors of an estimate under one clustering and under two.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClusteredSe {
    one_way: Option<f64>,
    two_way: Option<f64>,
}

impl ClusteredSe {
    /// With dependence within the clusters of [`ExcessContrast::cluster`].
    #[must_use]
    pub const fn one_way(self) -> Option<f64> {
        self.one_way
    }

    /// With dependence within these and within the clusters of
    /// [`ExcessContrast::second_cluster`]. `None` without that column.
    #[must_use]
    pub const fn two_way(self) -> Option<f64> {
        self.two_way
    }
}

/// The contrast of the two excesses for one outcome.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExcessRow {
    outcome: String,
    difference: Option<f64>,
    difference_se: ClusteredSe,
    ratio: Option<f64>,
    ratio_se: ClusteredSe,
    standardised_ratio: Option<f64>,
    standardised_ratio_se: ClusteredSe,
}

impl ExcessRow {
    /// The column of the outcome.
    #[must_use]
    pub fn outcome(&self) -> &str {
        &self.outcome
    }

    /// The excess of the group less that of the reference.
    #[must_use]
    pub const fn difference(&self) -> Option<f64> {
        self.difference
    }

    /// The standard errors of the difference.
    #[must_use]
    pub const fn difference_se(&self) -> ClusteredSe {
        self.difference_se
    }

    /// The excess of the group over that of the reference.
    #[must_use]
    pub const fn ratio(&self) -> Option<f64> {
        self.ratio
    }

    /// The standard errors of the ratio.
    #[must_use]
    pub const fn ratio_se(&self) -> ClusteredSe {
        self.ratio_se
    }

    /// The ratio of the excesses standardised to the strata of the exposed
    /// rows of the reference. `None` without [`ExcessContrast::strata`].
    #[must_use]
    pub const fn standardised_ratio(&self) -> Option<f64> {
        self.standardised_ratio
    }

    /// The standard errors of the standardised ratio.
    #[must_use]
    pub const fn standardised_ratio_se(&self) -> ClusteredSe {
        self.standardised_ratio_se
    }
}

/// The contrasts of an [`ExcessContrast`], one per outcome.
#[derive(Clone, Debug, PartialEq)]
pub struct ExcessContrastFit {
    rows: Vec<ExcessRow>,
    n_rows: usize,
    n_used: usize,
    diagnostics: Diagnostics,
}

impl ExcessContrastFit {
    /// The contrasts in the order of the outcomes.
    #[must_use]
    pub fn rows(&self) -> &[ExcessRow] {
        &self.rows
    }

    /// The contrast of the column `outcome`.
    #[must_use]
    pub fn get(&self, outcome: &str) -> Option<&ExcessRow> {
        self.rows.iter().find(|row| row.outcome == outcome)
    }
}

impl Fitted for ExcessContrastFit {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.n_rows, self.n_used)
    }

    /// A row per outcome: `outcome`, then the estimates `difference`, `ratio`
    /// and `standardised_ratio`, each followed by its standard errors with
    /// the suffixes `_se` and `_se_two_way`.
    fn to_table(&self) -> Table<'static> {
        type Estimate = fn(&ExcessRow) -> Option<f64>;
        let columns: [(&str, Estimate); 9] = [
            ("difference", |row| row.difference),
            ("difference_se", |row| row.difference_se.one_way),
            ("difference_se_two_way", |row| row.difference_se.two_way),
            ("ratio", |row| row.ratio),
            ("ratio_se", |row| row.ratio_se.one_way),
            ("ratio_se_two_way", |row| row.ratio_se.two_way),
            ("standardised_ratio", |row| row.standardised_ratio),
            ("standardised_ratio_se", |row| {
                row.standardised_ratio_se.one_way
            }),
            ("standardised_ratio_se_two_way", |row| {
                row.standardised_ratio_se.two_way
            }),
        ];
        let outcomes: Vec<String> = self.rows.iter().map(|row| row.outcome.clone()).collect();
        let mut table = Table::builder().col("outcome", outcomes);
        for (name, estimate) in columns {
            let values: Vec<Option<f64>> = self.rows.iter().map(estimate).collect();
            table = table.col(name, Col::from_options(&values));
        }
        table.build().expect("columns of one length")
    }
}

impl fmt::Display for ExcessContrastFit {
    /// The difference and the ratio of each outcome with the standard errors
    /// under one clustering.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Contrast of two excesses, clustered standard errors")?;
        for row in &self.rows {
            write!(
                f,
                "\n  {}: difference {} (SE {}), ratio {} (SE {})",
                row.outcome,
                shown(row.difference),
                shown(row.difference_se.one_way),
                shown(row.ratio),
                shown(row.ratio_se.one_way),
            )?;
        }
        if !self.diagnostics.is_clean() {
            write!(f, "\n{}", self.diagnostics)?;
        }
        Ok(())
    }
}

impl Estimator for ExcessContrast {
    type Fit = ExcessContrastFit;
    type Error = Error;

    /// The contrast of the group and its reference for each outcome.
    ///
    /// # Errors
    ///
    /// Inside [`FitError::Failed`]: [`InputError::RoleNotSet`] without
    /// `treated`, `group` or `outcomes`, and the errors of the role readers
    /// for a missing column, a null, a column of another kind or a value that
    /// is not finite.
    fn fit(
        &self,
        data: &Table<'_>,
    ) -> Result<ExcessContrastFit, FitError<ExcessContrastFit, Error>> {
        Ok(self.fit_table(data)?)
    }

    /// Refused: the contrast does not read resample counts.
    fn fit_resampled(
        &self,
        _data: &Table<'_>,
        _counts: &[u32],
    ) -> Result<ExcessContrastFit, FitError<ExcessContrastFit, Error>> {
        Err(Error::Unsupported {
            what: "fit_resampled of a contrast of two excesses",
        }
        .into())
    }
}

impl ExcessContrast {
    /// The columns the roles read.
    fn columns(&self) -> Vec<&str> {
        let weights = self.weights.as_ref().map(Weights::column);
        [
            &self.treated,
            &self.group,
            &self.strata,
            &self.cluster,
            &self.second_cluster,
        ]
        .into_iter()
        .flatten()
        .chain(&self.outcomes)
        .map(String::as_str)
        .chain(weights)
        .collect()
    }

    fn fit_table(&self, whole: &Table<'_>) -> Result<ExcessContrastFit, Error> {
        let kept = Kept::rows(whole, &self.columns(), self.missing)?;
        let data = kept.table(whole);
        let binary = |role: &'static str, column: &Option<String>| -> Result<Vec<bool>, Error> {
            let column = column.as_deref().ok_or(InputError::RoleNotSet { role })?;
            Ok(Role::new(role, column).binary(data)?.values().to_vec())
        };
        let codes = |role: &'static str, column: &Option<String>| {
            column
                .as_deref()
                .map(|column| Role::new(role, column).code(data, CodeOrder::Natural))
                .transpose()
        };
        if self.outcomes.is_empty() {
            return Err(InputError::RoleNotSet { role: "outcomes" }.into());
        }
        let outcomes = self
            .outcomes
            .iter()
            .map(|column| Role::new("outcomes", column).numeric(data))
            .collect::<Result<Vec<_>, _>>()?;
        let weight = match &self.weights {
            Some(weights) => weights.read(data)?.values().to_vec(),
            None => vec![1.0; data.n_rows()],
        };
        let strata = codes("strata", &self.strata)?;
        let second = codes("second_cluster", &self.second_cluster)?;
        let rows = Rows {
            exposed: binary("treated", &self.treated)?,
            own: binary("group", &self.group)?,
            weight,
            strata: strata.map(|strata| (strata.codes().values().to_vec(), strata.n_codes())),
            clusters: match codes("cluster", &self.cluster)? {
                Some(cluster) => Clusters::from_codes(cluster.codes().values()),
                None => Clusters::singletons(data.n_rows()).map_err(inference_error)?,
            },
            second: second.map(|second| Clusters::from_codes(second.codes().values())),
        };
        let rows = self
            .outcomes
            .par_iter()
            .zip(&outcomes)
            .map(|(name, outcome)| {
                Ok(ExcessRow {
                    outcome: name.clone(),
                    ..rows.contrast(outcome.values())?
                })
            })
            .collect::<Result<_, Error>>()?;
        Ok(ExcessContrastFit {
            rows,
            n_rows: whole.n_rows(),
            n_used: data.n_rows(),
            diagnostics: kept.diagnostics().clone(),
        })
    }
}

/// The rows of the two groups, one entry per row in each column.
struct Rows {
    exposed: Vec<bool>,
    /// Whether the row is of the group, not of the reference.
    own: Vec<bool>,
    weight: Vec<f64>,
    /// The stratum of each row, and their number.
    strata: Option<(Vec<u32>, usize)>,
    clusters: Clusters,
    second: Option<Clusters>,
}

/// The weight and the weighted mean of one group, stratum and arm.
#[derive(Clone, Copy, Debug, Default)]
struct Cell {
    weight: f64,
    mean: f64,
}

impl Cell {
    fn influence(self, weight: f64, outcome: f64, exposed: bool) -> f64 {
        let residual = weight * (outcome - self.mean) / self.weight;
        if exposed { residual } else { -residual }
    }
}

/// An estimate and the influence of each row on it.
struct Estimate {
    value: f64,
    psi: Vec<f64>,
}

/// The excess of a pair of cells, unexposed first, where both have weight.
fn excess(pair: &[Cell]) -> Option<f64> {
    pair.iter()
        .all(|cell| cell.weight > 0.0)
        .then(|| pair[1].mean - pair[0].mean)
}

/// The ratio of `own` to `reference`.
fn ratio(own: &Estimate, reference: &Estimate) -> Option<Estimate> {
    let value = own.value / reference.value;
    (reference.value != 0.0).then(|| Estimate {
        value,
        psi: own
            .psi
            .iter()
            .zip(&reference.psi)
            .map(|(a, b)| (a - value * b) / reference.value)
            .collect(),
    })
}

/// A value that is finite.
fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

impl Rows {
    /// The cells of `cell(i)` in `0..n`, each with its weighted mean.
    fn cells(&self, outcome: &[f64], n: usize, cell: impl Fn(usize) -> usize) -> Vec<Cell> {
        let mut out = vec![Cell::default(); n];
        for (i, (&w, &y)) in self.weight.iter().zip(outcome).enumerate() {
            let at = &mut out[cell(i)];
            at.weight += w;
            at.mean += w * y;
        }
        for at in &mut out {
            at.mean /= at.weight;
        }
        out
    }

    fn contrast(&self, outcome: &[f64]) -> Result<ExcessRow, Error> {
        let cells = self.cells(outcome, 4, |i| {
            2 * usize::from(self.own[i]) + usize::from(self.exposed[i])
        });
        let mut row = ExcessRow::default();
        let (Some(reference), Some(own)) = (excess(&cells[..2]), excess(&cells[2..])) else {
            return Ok(row);
        };
        let of_group = |value: f64, group: bool| Estimate {
            value,
            psi: (0..outcome.len())
                .map(|i| {
                    if self.own[i] != group {
                        return 0.0;
                    }
                    let at = 2 * usize::from(group) + usize::from(self.exposed[i]);
                    cells[at].influence(self.weight[i], outcome[i], self.exposed[i])
                })
                .collect(),
        };
        let (own, reference) = (of_group(own, true), of_group(reference, false));
        row.difference = finite(own.value - reference.value);
        let difference = own.psi.iter().zip(&reference.psi).map(|(a, b)| a - b);
        row.difference_se = self.standard_errors(difference.collect())?;
        if let Some(found) = ratio(&own, &reference) {
            row.ratio = finite(found.value);
            row.ratio_se = self.standard_errors(found.psi)?;
        }
        if let Some((strata, n_strata)) = &self.strata
            && let Some(found) = self.standardised(outcome, strata, *n_strata)
        {
            row.standardised_ratio = finite(found.value);
            row.standardised_ratio_se = self.standard_errors(found.psi)?;
        }
        Ok(row)
    }

    /// The ratio of the excesses standardised to the strata of the exposed
    /// rows of the reference.
    fn standardised(&self, outcome: &[f64], strata: &[u32], n_strata: usize) -> Option<Estimate> {
        let at = |own: bool, stratum: usize| 2 * (2 * stratum + usize::from(own));
        let cells = self.cells(outcome, 4 * n_strata, |i| {
            at(self.own[i], strata[i] as usize) + usize::from(self.exposed[i])
        });
        let mass = |s: usize| cells[at(false, s) + 1].weight;
        let total: f64 = (0..n_strata).map(mass).sum();
        if total <= 0.0 {
            return None;
        }
        let of_group = |own: bool| -> Option<Estimate> {
            let mut gaps = vec![0.0; n_strata];
            let mut value = 0.0;
            for (s, gap) in gaps.iter_mut().enumerate().filter(|(s, _)| mass(*s) > 0.0) {
                *gap = excess(&cells[at(own, s)..at(own, s) + 2])?;
                value += mass(s) / total * *gap;
            }
            let psi = (0..outcome.len())
                .map(|i| {
                    let (s, w) = (strata[i] as usize, self.weight[i]);
                    let mut psi = 0.0;
                    if mass(s) > 0.0 {
                        if self.own[i] == own {
                            let cell = cells[at(own, s) + usize::from(self.exposed[i])];
                            psi += mass(s) / total * cell.influence(w, outcome[i], self.exposed[i]);
                        }
                        if !self.own[i] && self.exposed[i] {
                            psi += w * (gaps[s] - value) / total;
                        }
                    }
                    psi
                })
                .collect();
            Some(Estimate { value, psi })
        };
        ratio(&of_group(true)?, &of_group(false)?)
    }

    fn standard_errors(&self, psi: Vec<f64>) -> Result<ClusteredSe, Error> {
        if psi.iter().any(|value| !value.is_finite()) {
            return Ok(ClusteredSe::default());
        }
        let keys = Keys::Rows((0_u32..).take(psi.len()).collect());
        let influence = Influence::from_values(
            psi,
            keys,
            1,
            InfluenceScale::Dfbeta,
            ClusterRule::NoSmallSample,
        )
        .map_err(inference_error)?;
        let one_way = influence
            .variance(Some(&self.clusters))
            .map_err(inference_error)?;
        Ok(ClusteredSe {
            one_way: one_way.get(0, 0).map(f64::sqrt),
            two_way: match &self.second {
                Some(second) => influence
                    .variance_multiway(&[&self.clusters, second])
                    .map_err(inference_error)?
                    .get(0, 0)
                    .filter(|variance| *variance > 0.0)
                    .map(f64::sqrt),
                None => None,
            },
        })
    }
}

/// An error of the variance as the crate's.
fn inference_error(error: epistat_inference::Error) -> Error {
    match error {
        epistat_inference::Error::Input(input) => Error::Input(input),
        _ => Error::Invalid {
            what: "cluster",
            rule: "the clusters must give a variance of the influence",
        },
    }
}
