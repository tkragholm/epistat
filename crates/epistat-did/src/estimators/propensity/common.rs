use epistat_kernels::math;
use epistat_linalg::MatRef;
use epistat_stats::logistic::expit;
use epistat_stats::sum::{compensated, lanes};

#[must_use]
pub fn logistic_scores(covariates: MatRef<'_, f64>, beta: MatRef<'_, f64>) -> Vec<f64> {
    let n = covariates.nrows();
    let k = covariates.ncols();
    let mut scores = Vec::with_capacity(n);

    for i in 0..n {
        let mut linear_pred = 0.0;
        for j in 0..k {
            linear_pred += covariates.get(i, j) * beta.get(j, 0);
        }
        let ps = expit(linear_pred).clamp(1e-6, 0.995);
        scores.push(ps);
    }

    scores
}

#[must_use]
pub fn softmax_scores(
    covariates: MatRef<'_, f64>,
    beta: MatRef<'_, f64>,
    class_count: usize,
    clip: f64,
) -> Vec<Vec<f64>> {
    let row_count = covariates.nrows();
    let feature_count = covariates.ncols();
    (0..row_count)
        .map(|row_index| {
            let mut logits = vec![0.0; class_count];
            for (class_index, logit) in logits.iter_mut().enumerate().take(class_count) {
                *logit = compensated((0..feature_count).map(|feature_index| {
                    covariates.get(row_index, feature_index) * beta.get(feature_index, class_index)
                }));
            }
            let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut probabilities = logits
                .into_iter()
                .map(|value| math::exp(value - max_logit))
                .collect::<Vec<_>>();
            let total = lanes::sum(&probabilities).max(1e-12);
            for probability in &mut probabilities {
                *probability = (*probability / total).clamp(clip, 1.0);
            }
            let normalized_total = lanes::sum(&probabilities).max(1e-12);
            for probability in &mut probabilities {
                *probability /= normalized_total;
            }
            probabilities
        })
        .collect()
}

#[must_use]
pub fn softmax_scores_fixed4(
    covariates: MatRef<'_, f64>,
    beta: MatRef<'_, f64>,
    clip: f64,
) -> Vec<[f64; 4]> {
    debug_assert_eq!(beta.ncols(), 4);
    let row_count = covariates.nrows();
    let feature_count = covariates.ncols();
    let mut scores = Vec::with_capacity(row_count);

    for row_index in 0..row_count {
        let mut logits = [0.0; 4];
        for (class_index, logit) in logits.iter_mut().enumerate() {
            *logit = compensated((0..feature_count).map(|feature_index| {
                covariates.get(row_index, feature_index) * beta.get(feature_index, class_index)
            }));
        }
        let max_logit = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut probabilities = logits.map(|value| math::exp(value - max_logit));
        let total = lanes::sum(&probabilities).max(1e-12);
        for probability in &mut probabilities {
            *probability = (*probability / total).clamp(clip, 1.0);
        }
        let normalized_total = lanes::sum(&probabilities).max(1e-12);
        for probability in &mut probabilities {
            *probability /= normalized_total;
        }
        scores.push(probabilities);
    }

    scores
}
