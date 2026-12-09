//! The summary of a set of weights.

/// The summary of the weights of one group, as `summary.weightit` reports it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct WeightSummary {
    pub(crate) n: usize,
    pub(crate) sum: f64,
    pub(crate) min: f64,
    pub(crate) max: f64,
    pub(crate) mean: f64,
    pub(crate) coefficient_of_variation: Option<f64>,
    pub(crate) effective_sample_size: f64,
}

impl WeightSummary {
    /// The number of weights.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }

    /// The sum of the weights.
    #[must_use]
    pub const fn sum(&self) -> f64 {
        self.sum
    }

    /// The smallest weight.
    #[must_use]
    pub const fn min(&self) -> f64 {
        self.min
    }

    /// The largest weight.
    #[must_use]
    pub const fn max(&self) -> f64 {
        self.max
    }

    /// The mean weight.
    #[must_use]
    pub const fn mean(&self) -> f64 {
        self.mean
    }

    /// The standard deviation, with divisor $n - 1$, over the mean. `None`
    /// for fewer than two weights.
    #[must_use]
    pub const fn coefficient_of_variation(&self) -> Option<f64> {
        self.coefficient_of_variation
    }

    /// Kish's effective sample size $(\sum_i w_i)^2 / \sum_i w_i^2$, the size of an
    /// unweighted sample with the same variance of its mean.
    #[must_use]
    pub const fn effective_sample_size(&self) -> f64 {
        self.effective_sample_size
    }
}

impl WeightSummary {
    /// The summary of the weights, or `None` when there are none.
    #[must_use]
    pub fn new(weights: impl IntoIterator<Item = f64>) -> Option<Self> {
        let weights: Vec<f64> = weights.into_iter().collect();
        let n = weights.len();
        if n == 0 {
            return None;
        }
        let sum = epistat_stats::sum::compensated(weights.iter().copied());
        let sum_sq = epistat_stats::sum::compensated(weights.iter().map(|w| w * w));
        let mean = sum / n as f64;
        let coefficient_of_variation = (n > 1).then(|| {
            let ss =
                epistat_stats::sum::compensated(weights.iter().map(|w| (w - mean) * (w - mean)));
            (ss / (n - 1) as f64).sqrt() / mean
        });
        Some(Self {
            n,
            sum,
            min: weights.iter().copied().fold(f64::INFINITY, f64::min),
            max: weights.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            mean,
            coefficient_of_variation,
            effective_sample_size: sum * sum / sum_sq,
        })
    }
}
