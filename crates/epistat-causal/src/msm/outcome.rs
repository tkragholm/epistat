//! The marginal structural model fitted with the weights, and the stacked
//! estimating equations of its variance.

use epistat_core::check;
use epistat_glm::Family;
use epistat_linalg::{Mat, MatRef};

use super::PeriodWeights;
use crate::aipw::canonical;
use crate::balancing::{WeightVariance, WeightedRegression};
use crate::error::{Error, Model, Result};
use crate::shared::{check_finite, check_len, clusters, finite_design, fit_glm, glm_data};
use crate::stack::{
    Correction, NuisanceRows, Phi, corrected_influence, root_glm, row_influence, scores_and_bread,
};

/// The data of [`PeriodWeights::weighted_glm`].
#[derive(Debug, Clone, Copy)]
pub struct MsmInput<'a> {
    /// The rows of the table the model is fitted on, increasing; every row
    /// when `None`. [`PeriodWeights::last_rows`] gives the last row of each
    /// unit.
    pub rows: Option<&'a [usize]>,
    /// The outcome, one per row of the model.
    pub outcome: &'a [f64],
    /// The design of the model, one row per row of the model: the treatment
    /// history, such as its cumulative sum, and the baseline covariates.
    pub design: MatRef<'a, f64>,
    /// The cluster of each unit, in the order of the key's units; every unit
    /// its own cluster when `None`.
    pub cluster: Option<&'a [u32]>,
}

/// The stacked treatment models as the nuisance of the outcome model: the
/// terms of unit `u` are the scores of its rows in their fits, and `G` the
/// block diagonal of the models' inverse information.
struct Stack<'a> {
    w: &'a PeriodWeights,
}

impl NuisanceRows for Stack<'_> {
    fn n_params(&self) -> usize {
        self.w.n_params()
    }

    fn dlog(&self, i: usize, out: &mut [f64]) {
        self.w.log_gradient(i, out);
    }

    fn n_terms(&self) -> usize {
        self.w.n_params()
    }

    fn terms(&self, u: usize, out: &mut [f64]) {
        out.fill(0.0);
        let w = self.w;
        let s = w.sample_weight[u];
        let start = w.denominator.n_params();
        for r in w.unit_rows(u).filter(|&r| w.in_fit[r]) {
            let a = f64::from(u8::from(w.treatment[r]));
            w.denominator.add_score(r, s, a, 0, out);
            if let Some(num) = &w.numerator {
                num.add_score(r, s, a, start, out);
            }
        }
    }

    fn premultiply(&self, b: &[f64], k: usize) -> Vec<f64> {
        let d = self.n_params();
        let mut out = vec![0.0; k * d];
        let mut start = 0;
        let sets = core::iter::once(&self.w.denominator).chain(self.w.numerator.as_ref());
        for models in sets {
            for (bread, &offset) in models.breads.iter().zip(&models.offsets) {
                let (at, q) = (start + offset, bread.nrows());
                for a in 0..k {
                    let row = &b[a * d + at..a * d + at + q];
                    for c in 0..q {
                        out[a * d + at + c] = (0..q).map(|e| row[e] * bread[(e, c)]).sum();
                    }
                }
            }
            start += models.n_params();
        }
        out
    }
}

impl PeriodWeights {
    /// A generalised linear model of `input.outcome` on `input.design`, the
    /// marginal structural model, `family` Gaussian, binomial or Poisson
    /// with its canonical link, fitted on the rows `input.rows` with the
    /// weights [`PeriodWeights::weights`] times the sample weights, with the
    /// variance of the stacked estimating equations of the treatment models
    /// and the outcome model or, for [`WeightVariance::Fixed`], with the
    /// weights taken as known. The influence functions are per unit, the
    /// units coded by their position in the key.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for rows that are not increasing or not rows of the
    /// table, an outcome or design of another length than the rows, a design
    /// without columns, a value that is not finite and clusters of another
    /// length than the units; [`Error::Invalid`] for another family; and the
    /// errors of the fit.
    pub fn weighted_glm(
        &self,
        input: &MsmInput<'_>,
        family: Family,
        variance: WeightVariance,
    ) -> Result<WeightedRegression> {
        let level = self.level;
        let n_rows = self.len();
        let all: Vec<usize>;
        let rows = if let Some(rows) = input.rows {
            if let Some(i) =
                (0..rows.len()).find(|&i| rows[i] >= n_rows || (i > 0 && rows[i] <= rows[i - 1]))
            {
                return Err(epistat_core::InputError::Unsorted {
                    what: "rows (increasing rows of the table)",
                    row: i,
                }
                .into());
            }
            rows
        } else {
            all = (0..n_rows).collect();
            &all
        };
        let m = rows.len();
        check::non_empty("rows", m)?;
        check_len("outcome", input.outcome.len(), m)?;
        check_len("design", input.design.nrows(), m)?;
        check_finite("outcome", input.outcome)?;
        let k = input.design.ncols();
        check::non_empty("design", k)?;
        finite_design("design", input.design)?;
        let n_units = self.n_units();
        let clusters = clusters(input.cluster, n_units)?;
        let (link, _) = canonical(family)?;
        let total: Vec<f64> = rows
            .iter()
            .map(|&r| self.sample_weight[self.unit_of_row[r]] * self.weights[r])
            .collect();
        let model = Model::Regression;
        let data = glm_data(input.design, input.outcome, Some(&total), None, model)?;
        let (fit, theta) = fit_glm(&root_glm(family, link), &data, model)?;
        let (scores, bread) = scores_and_bread(&fit, &data, model)?;
        let scores = MatRef::from_row_major_slice(scores.as_slice(), m, k);
        let mut by_unit = Mat::<f64>::zeros(n_units, k);
        for (i, &r) in rows.iter().enumerate() {
            let u = self.unit_of_row[r];
            for a in 0..k {
                by_unit[(u, a)] += scores[(i, a)];
            }
        }
        let stack = Stack { w: self };
        let columns = match variance {
            WeightVariance::Fixed => corrected_influence(bread.as_ref(), by_unit.as_ref(), &[]),
            WeightVariance::Estimated => {
                let b = self.score_derivative(rows, scores);
                let bg = stack.premultiply(&b, k);
                let d = self.n_params();
                let correction = Correction {
                    b: MatRef::from_row_major_slice(&bg, k, d),
                    phi: Phi::Rows(&stack),
                    rows: None,
                };
                corrected_influence(bread.as_ref(), by_unit.as_ref(), &[correction])
            }
        };
        let influence = row_influence(columns.values, n_units, input.cluster.is_some())?;
        let covariance = influence.variance(clusters.as_ref()).map_err(Error::from)?;
        Ok(WeightedRegression {
            coefficients: theta,
            covariance,
            influence,
            variance,
            level,
            coding: None,
        })
    }

    /// $B = \sum_r U_r \thinspace (\partial \log w_r / \partial \gamma)^\top$,
    /// $k \times d$ row by row, from the scores `U` of the model's rows
    /// `rows`. Each unit's rows are visited in order with
    /// the running derivative of the log weight; a truncated row takes the
    /// derivative of its limit.
    fn score_derivative(&self, rows: &[usize], scores: MatRef<'_, f64>) -> Vec<f64> {
        let (k, d) = (scores.ncols(), self.n_params());
        let mut b = vec![0.0; k * d];
        let mut g = vec![0.0; d];
        // The scores summed over the rows set to the lower and the upper limit.
        let mut at_limit = [vec![0.0; k], vec![0.0; k]];
        let mut next = 0;
        for u in 0..self.n_units() {
            g.fill(0.0);
            for r in self.unit_rows(u) {
                if self.in_fit[r] {
                    self.add_factor_gradient(r, &mut g);
                }
                if rows.get(next) != Some(&r) {
                    continue;
                }
                let i = next;
                next += 1;
                if let Some(t) = &self.truncation
                    && t.clamped[r]
                {
                    let lower = self
                        .untruncated
                        .as_ref()
                        .is_some_and(|w| w[r] < t.limits[0].value);
                    for (s, a) in at_limit[usize::from(!lower)].iter_mut().zip(0..k) {
                        *s += scores[(i, a)];
                    }
                    continue;
                }
                for a in 0..k {
                    let ua = scores[(i, a)];
                    if ua != 0.0 {
                        for (bv, &gv) in b[a * d..(a + 1) * d].iter_mut().zip(&g) {
                            *bv += ua * gv;
                        }
                    }
                }
            }
        }
        if let (Some(t), Some(w)) = (&self.truncation, &self.untruncated) {
            let mut slope = vec![0.0; d];
            for (limit, sums) in t.limits.iter().zip(&at_limit) {
                if sums.iter().all(|&s| s == 0.0) {
                    continue;
                }
                // d log L = ((1 - h) w_j dlog_j + h w_k dlog_k) / L.
                let mut total = vec![0.0; d];
                for (row, share) in [(limit.rows.0, 1.0 - limit.h), (limit.rows.1, limit.h)] {
                    if share == 0.0 {
                        continue;
                    }
                    self.log_gradient(row, &mut slope);
                    for (t, &s) in total.iter_mut().zip(&slope) {
                        *t += share * w[row] * s / limit.value;
                    }
                }
                for (a, &sa) in sums.iter().enumerate() {
                    for (bv, &tv) in b[a * d..(a + 1) * d].iter_mut().zip(&total) {
                        *bv += sa * tv;
                    }
                }
            }
        }
        b
    }
}
