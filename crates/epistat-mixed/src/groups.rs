//! The rows of each cluster, with the clusters in increasing order of their
//! labels, which is the order of R's factor levels for integer labels.

use epistat_core::codes::position_of;
use rayon::prelude::*;

/// The rows of each cluster.
#[derive(Clone, Debug)]
pub(crate) struct Groups {
    /// The distinct labels, increasing.
    pub labels: Vec<u32>,
    /// `rows[starts[g]..starts[g + 1]]` are the rows of cluster `g`.
    pub starts: Vec<usize>,
    /// Row numbers, cluster by cluster, increasing within a cluster.
    pub rows: Vec<usize>,
    /// Whether `rows` is `0..n`, so that data in row order are already in
    /// cluster order.
    pub sorted: bool,
}

impl Groups {
    /// Groups the rows by `cluster`.
    pub fn new(cluster: &[u32]) -> Self {
        // Rows held cluster by cluster in increasing order of the labels, as
        // data sorted by cluster are, need neither a sort nor a search.
        if cluster.windows(2).all(|pair| pair[0] <= pair[1]) {
            let mut labels = Vec::new();
            let mut starts = Vec::new();
            for (row, &label) in cluster.iter().enumerate() {
                if labels.last() != Some(&label) {
                    starts.push(row);
                    labels.push(label);
                }
            }
            starts.push(cluster.len());
            return Self {
                labels,
                starts,
                rows: (0..cluster.len()).collect(),
                sorted: true,
            };
        }
        let mut labels = cluster.to_vec();
        labels.par_sort_unstable();
        labels.dedup();
        let index: Vec<usize> = cluster
            .par_iter()
            .map(|c| position_of(&labels, c))
            .collect();
        let g = labels.len();
        let mut starts = vec![0_usize; g + 1];
        for &i in &index {
            starts[i + 1] += 1;
        }
        for i in 0..g {
            starts[i + 1] += starts[i];
        }
        let mut next = starts.clone();
        let mut rows = vec![0_usize; cluster.len()];
        for (row, &i) in index.iter().enumerate() {
            rows[next[i]] = row;
            next[i] += 1;
        }
        let sorted = rows.iter().enumerate().all(|(k, &r)| k == r);
        Self {
            labels,
            starts,
            rows,
            sorted,
        }
    }

    /// The number of clusters.
    pub fn count(&self) -> usize {
        self.labels.len()
    }

    /// `values` in cluster order.
    pub fn gather(&self, values: &[f64]) -> Vec<f64> {
        if self.sorted {
            return values.to_vec();
        }
        self.rows.iter().map(|&r| values[r]).collect()
    }

    /// `out[rows[k]] = values[k]`, the inverse of [`Groups::gather`].
    pub fn scatter(&self, values: &[f64], out: &mut [f64]) {
        if self.sorted {
            out.copy_from_slice(values);
            return;
        }
        for (&r, &v) in self.rows.iter().zip(values) {
            out[r] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_are_grouped_by_increasing_label() {
        let groups = Groups::new(&[7, 3, 7, 5, 3]);
        assert_eq!(groups.labels, [3, 5, 7]);
        assert_eq!(groups.starts, [0, 2, 3, 5]);
        assert_eq!(groups.rows, [1, 4, 3, 0, 2]);
        assert!(!groups.sorted);
        let values = [0.0, 1.0, 2.0, 3.0, 4.0];
        let gathered = groups.gather(&values);
        assert_eq!(gathered, [1.0, 4.0, 3.0, 0.0, 2.0]);
        let mut back = [0.0; 5];
        groups.scatter(&gathered, &mut back);
        assert!(
            back.iter()
                .zip(&values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(Groups::new(&[1, 1, 2, 4]).sorted);
    }

    /// The grouping as a sort and a search per row form it.
    fn by_search(cluster: &[u32]) -> (Vec<u32>, Vec<usize>, Vec<usize>, bool) {
        let mut labels = cluster.to_vec();
        labels.sort_unstable();
        labels.dedup();
        let mut starts = vec![0_usize; labels.len() + 1];
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); labels.len()];
        for (row, c) in cluster.iter().enumerate() {
            let g = labels.binary_search(c).unwrap();
            members[g].push(row);
            starts[g + 1] += 1;
        }
        for g in 0..labels.len() {
            starts[g + 1] += starts[g];
        }
        let rows: Vec<usize> = members.concat();
        let sorted = rows.iter().enumerate().all(|(k, &r)| k == r);
        (labels, starts, rows, sorted)
    }

    #[test]
    fn sorted_and_unsorted_labels_give_the_grouping_of_a_search() {
        let mut state = 17_u64;
        let mut next = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) as u32
        };
        for n in [0, 1, 2, 9, 1000, 20_000] {
            for distinct in [1, 3, 500] {
                let mut cluster: Vec<u32> = (0..n).map(|_| next() % distinct * 7).collect();
                for _ in 0..2 {
                    let groups = Groups::new(&cluster);
                    let (labels, starts, rows, sorted) = by_search(&cluster);
                    assert_eq!(groups.labels, labels);
                    assert_eq!(groups.starts, starts);
                    assert_eq!(groups.rows, rows);
                    assert_eq!(groups.sorted, sorted);
                    cluster.sort_unstable();
                }
            }
        }
    }
}
