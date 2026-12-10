//! The between-within split of columns into cluster means and deviations.

use core::fmt;

use epistat_core::role::Role;
use epistat_core::{CodeOrder, InputError, Missing, Table, check};
use epistat_inference::Clusters;
use epistat_linalg::{Mat, MatRef, ROW_BLOCK};
use rayon::prelude::*;

use crate::Error;
use crate::bind::Kept;

epistat_core::spec! {
    /// The split of numeric columns into their cluster means and the
    /// deviations from them, for a between-within model; see
    /// [`engine::between_within`](crate::engine::between_within).
    ///
    /// Entering both as covariates in a model separates the within-cluster
    /// effect, the coefficient of the deviation, from the between-cluster
    /// contextual effect, that of the mean (Neuhaus JM, Kalbfleisch JD.
    /// Between- and within-cluster covariate effects in the analysis of
    /// clustered data. Biometrics. 1998;54(2):638-45).
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_glm::BetweenWithin;
    ///
    /// let data = Table::builder()
    ///     .col("family", &[1_i64, 1, 2, 2, 2])
    ///     .col("bmi", &[20.0, 24.0, 30.0, 27.0, 33.0])
    ///     .build()?;
    /// let split = BetweenWithin::new().columns(["bmi"]).cluster("family").apply(&data)?;
    /// assert_eq!(split.means()[(1, 0)], 30.0);
    /// assert_eq!(split.deviations()[(0, 0)], -2.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct BetweenWithin {
        optional {
            /// The order of the clusters, which is the order of the rows of
            /// the means.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
            /// What a null in a column the split reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
        }
        maybe {
            /// The numeric columns to split.
            columns / get_columns: Vec<String> as list, r _;
            /// The column of the clusters.
            cluster / get_cluster: String as into, r _;
        }
    }
}

impl Default for BetweenWithin {
    fn default() -> Self {
        Self::new()
    }
}

/// The result of [`BetweenWithin::apply`]: the cluster means and the
/// deviations of each column.
#[derive(Clone, Debug)]
pub struct BetweenWithinSplit {
    names: Vec<String>,
    of: Vec<u32>,
    means: Mat<f64>,
    deviations: Mat<f64>,
}

impl BetweenWithinSplit {
    /// The names of the columns split, in the order of the columns of
    /// [`means`](Self::means) and [`deviations`](Self::deviations).
    #[must_use]
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The cluster of each row, numbered in the order of the rows of
    /// [`means`](Self::means).
    #[must_use]
    pub fn clusters(&self) -> &[u32] {
        &self.of
    }

    /// The cluster means, one row per cluster and one column per column
    /// split.
    #[must_use]
    pub fn means(&self) -> MatRef<'_, f64> {
        self.means.as_ref()
    }

    /// The deviations from the cluster means, one row per row of the data
    /// kept.
    #[must_use]
    pub fn deviations(&self) -> MatRef<'_, f64> {
        self.deviations.as_ref()
    }

    /// One row per row of the data kept, with the columns `<name>_between`,
    /// the mean of the row's cluster, and `<name>_within`, the deviation
    /// from it, for each column split.
    ///
    /// # Panics
    ///
    /// Never: the names are distinct and every column has the rows kept.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let mut builder = Table::builder();
        for (j, name) in self.names.iter().enumerate() {
            let between: Vec<f64> = self
                .of
                .iter()
                .map(|&c| self.means[(c as usize, j)])
                .collect();
            let within: Vec<f64> = self.deviations.col_as_slice(j).to_vec();
            builder = builder
                .col(format!("{name}_between"), between)
                .col(format!("{name}_within"), within);
        }
        builder
            .build()
            .expect("distinct names and columns of equal length")
    }
}

impl fmt::Display for BetweenWithinSplit {
    /// `between-within split of 2 columns over 40 clusters, 312 rows`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "between-within split of {} columns over {} clusters, {} rows",
            self.names.len(),
            self.means.nrows(),
            self.deviations.nrows()
        )
    }
}

impl BetweenWithin {
    /// The split of the columns [`columns`](Self::columns) of `data` by the
    /// clusters of [`cluster`](Self::cluster).
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a role that is not set, no column to split, or a
    /// column that is missing, of the wrong kind or null.
    pub fn apply(&self, data: &Table<'_>) -> Result<BetweenWithinSplit, Error> {
        let columns = self
            .columns
            .as_deref()
            .ok_or(InputError::RoleNotSet { role: "columns" })?;
        if columns.is_empty() {
            return Err(InputError::Empty { what: "columns" }.into());
        }
        let cluster = self
            .cluster
            .as_deref()
            .ok_or(InputError::RoleNotSet { role: "cluster" })?;
        let mut read: Vec<&str> = columns.iter().map(String::as_str).collect();
        read.push(cluster);
        let kept = Kept::rows(data, &read, self.missing, None)?;
        let data = kept.table(data);
        let values = columns
            .iter()
            .map(|name| Role::new("columns", name).numeric(data))
            .collect::<Result<Vec<_>, _>>()?;
        let clusters = Clusters::of_column(data, cluster, self.cluster_order)?;
        let x = Mat::from_fn(data.n_rows(), columns.len(), |i, j| values[j].values()[i]);
        let (means, deviations) = between_within(x.as_ref(), &clusters)?;
        Ok(BetweenWithinSplit {
            names: columns.to_vec(),
            of: clusters.of().to_vec(),
            means,
            deviations,
        })
    }
}

/// The clusters handled by one task.
const CLUSTERS_PER_TASK: usize = 4096;

/// The family means of the columns of `x` (one row per family, in the order of
/// the clusters) and the deviations from them (one row per row of `x`), for a
/// between-within model; see [`BetweenWithin`].
///
/// Each family is summed by one task over its rows in row order, so the result
/// does not depend on the number of threads. A family whose values of a
/// column are all equal, as doubles, has that value as its mean and deviation
/// exactly 0 in it, not a deviation of the order of rounding.
///
/// # Errors
///
/// [`InputError::Length`](epistat_core::InputError::Length) when `clusters`
/// covers another number of rows.
pub fn between_within(
    x: MatRef<'_, f64>,
    clusters: &Clusters,
) -> Result<(Mat<f64>, Mat<f64>), Error> {
    check::same_length("clusters", x.nrows(), clusters.len())?;
    let (n, g, columns) = (x.nrows(), clusters.count(), x.ncols());
    let of = clusters.of();
    // The rows of each cluster: the ranges `bounds[c]..bounds[c + 1]` of
    // `order`, or of the rows themselves when the cluster numbers do not
    // decrease along the rows. Rows keep their order within a cluster.
    let mut bounds = vec![0usize; g + 1];
    for &c in of {
        bounds[c as usize + 1] += 1;
    }
    for c in 0..g {
        bounds[c + 1] += bounds[c];
    }
    let sorted = of.windows(2).all(|pair| pair[0] <= pair[1]);
    let order = (!sorted).then(|| {
        let mut next = bounds.clone();
        let mut order = vec![0usize; n];
        for (i, &c) in of.iter().enumerate() {
            let c = c as usize;
            order[next[c]] = i;
            next[c] += 1;
        }
        order
    });
    let row = |k: usize| order.as_ref().map_or(k, |order| order[k]);
    let mut means = vec![0.0; g * columns];
    let mut constant = vec![true; g * columns];
    let width = (CLUSTERS_PER_TASK * columns).max(1);
    means
        .par_chunks_mut(width)
        .zip(constant.par_chunks_mut(width))
        .enumerate()
        .for_each(|(block, (means, constant))| {
            let first_cluster = block * CLUSTERS_PER_TASK;
            let mut first = vec![0.0; columns];
            let mut sums = vec![0.0; columns];
            for c in 0..means.len() / columns.max(1) {
                let (lo, hi) = (bounds[first_cluster + c], bounds[first_cluster + c + 1]);
                let flags = &mut constant[c * columns..(c + 1) * columns];
                sums.fill(0.0);
                let (mut count, mut total) = (0usize, 0.0);
                for k in lo..hi {
                    let i = row(k);
                    for j in 0..columns {
                        let v = x[(i, j)];
                        if count == 0 {
                            first[j] = v;
                        } else if v.to_bits() != first[j].to_bits() {
                            flags[j] = false;
                        }
                        sums[j] += v;
                    }
                    total += 1.0;
                    count += 1;
                }
                for j in 0..columns {
                    means[c * columns + j] = if count == 0 {
                        0.0
                    } else if flags[j] {
                        first[j]
                    } else {
                        sums[j] / total
                    };
                }
            }
        });
    let mut deviations = Mat::<f64>::zeros(n, columns);
    for j in 0..columns {
        deviations
            .col_as_slice_mut(j)
            .par_chunks_mut(ROW_BLOCK)
            .enumerate()
            .for_each(|(block, chunk)| {
                for (k, out) in chunk.iter_mut().enumerate() {
                    let i = block * ROW_BLOCK + k;
                    let c = of[i] as usize;
                    if !constant[c * columns + j] {
                        *out = x[(i, j)] - means[c * columns + j];
                    }
                }
            });
    }
    let means = Mat::from_fn(g, columns, |c, j| means[c * columns + j]);
    Ok((means, deviations))
}
