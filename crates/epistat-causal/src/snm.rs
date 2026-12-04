//! Structural nested mean models by g-estimation (Robins 1994): the effect of
//! a binary treatment, at one time or at several, modified by the history
//! before it, without a model for how the confounders affect the outcome.
//!
//! # Model
//!
//! At stage `k = 1, ..., K` a person has the history `L_k` and the treatment
//! `A_k` in `{0, 1}`. The blip function is the effect on the mean outcome of
//! treatment at stage `k` against none, with no treatment at the later stages:
//!
//! ```text
//! E[Y(a_1..a_k, 0..) - Y(a_1..a_{k-1}, 0, 0..) | L_k, A_k = a_k] = a_k h_k' psi_k
//! ```
//!
//! with `h_k` a design of effect modifiers from the history (a constant column
//! for the main effect). With `K = 1` it is the conditional effect of a point
//! treatment.
//!
//! # Algorithm
//!
//! From the last stage back, with the effects of the later stages blipped down
//! to no treatment,
//!
//! ```text
//! Y~_k = Y - sum_{j > k} A_j h_j' psi_j
//! ```
//!
//! the stage's treatment model is a logistic regression of `A_k` on its design
//! `z_k`, with `A^_k` the fitted probability, and `theta_k = (beta_k, psi_k)`
//! solves the linear estimating equations
//!
//! ```text
//! sum_i s_i w_ki (Y~_ki - x_ki' beta_k - A_ki h_ki' psi_k) = 0,
//! w_k = (x_k, (A_k - A^_k) h_k),
//! ```
//!
//! with `x_k` the design of the treatment-free model, `E[Y~_k | L_k, A_k = 0] =
//! x_k' beta_k`, and `s` the sample weights. They are solved exactly:
//! `theta_k = (W' S D)^-1 W' S Y~` with `D = (x_k, A_k h_k)`. The estimate of
//! `psi_k` is consistent if either the treatment model or the treatment-free
//! model is right (Robins 1994; Vansteelandt and Joffe 2014). These are the
//! estimates of `DTRreg` with `method = "gest"`, `weight = "none"` and `dtr =
//! FALSE`, its blip-to-zero ("effect estimation") form.
//!
//! # Variance
//!
//! With `U_i` the scores of stage `k` and `M = W' S D`, the influence function
//! of `theta_k` is, on the dfbeta scale,
//!
//! ```text
//! IF_i = M^-1 ( U_i + B_alpha alpha_i + sum_{j > k} B_j psi_ji )
//! B_alpha = -sum_i s_i r_i (0, h_i) A^_i (1 - A^_i) z_i'
//! B_j     = -sum_i s_i w_i A_ji h_ji'
//! ```
//!
//! with `r` the residuals, `alpha_i` the influence functions of the treatment
//! model and `psi_ji` those of the later stages' effects: the stacked
//! estimating equations of every stage and treatment model
//! ([`WeightVariance::Estimated`]). [`WeightVariance::Fixed`] keeps `U_i` only,
//! each stage alone with the treatment models and the later stages taken as
//! given, which is `DTRreg`'s `var.estim = "sandwich"` up to its factor `n /
//! (n - 1)`. The rule is that of the crate: the `n` divisor without clusters,
//! `G / (G - 1)` with them.
//!
//! # Edge cases
//!
//! A treatment that is not 0 and 1, a treatment model without an intercept or
//! with a fitted probability numerically 0 or 1, and a singular system of a
//! stage are errors. Every person is in every stage.
//!
//! # References
//!
//! 1. Robins JM. Correcting for non-compliance in randomized trials using
//!    structural nested mean models. Commun Stat Theory Methods.
//!    1994;23(8):2379-412.
//! 2. Vansteelandt S, Joffe M. Structural nested models and G-estimation: the
//!    partially realized promise. Stat Sci. 2014;29(4):707-31.
//! 3. Wallace MP, Moodie EEM, Stephens DA. Dynamic treatment regimen
//!    estimation via regression-based techniques: introducing R package
//!    DTRreg. J Stat Softw. 2017;80(2):1-20.
//! 4. Newey WK, McFadden D. Large sample estimation and hypothesis testing. In:
//!    Handbook of Econometrics, vol. 4. 1994. p. 2111-245.

use epistat_core::{
    CaseWeights, Coefficients, Covariance, EffectScale, Glance, Level, Tidy, VarianceKind,
};
use epistat_glm::{Family, Link};
use epistat_linalg::{Attempt, Mat, MatRef, Method, inverse};
use epistat_stats::sum::Compensated;

use crate::balance::WeightVariance;
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_design, check_finite, check_intercept, check_len, check_separation,
    clusters, coefficient_table, compensated, fit_glm, glm_data, is_binary,
};
use crate::stack::{
    Columns, Correction, corrected_influence, fit_influence, root_glm, row_influence,
};

/// One stage of [`g_estimation`], each design with one row per person.
#[derive(Debug, Clone, Copy)]
pub struct GestStage<'a> {
    /// The treatment, 0 or 1.
    pub treatment: &'a [f64],
    /// The design of the treatment model, with an intercept column.
    pub propensity: MatRef<'a, f64>,
    /// The effect modifiers of the blip function, a constant column for the
    /// main effect.
    pub blip: MatRef<'a, f64>,
    /// The design of the treatment-free model of the outcome.
    pub treatment_free: MatRef<'a, f64>,
}

/// The data of [`g_estimation`].
#[derive(Debug, Clone, Copy)]
pub struct GestInput<'a> {
    /// The outcome, after the last stage.
    pub outcome: &'a [f64],
    /// The stages in time order.
    pub stages: &'a [GestStage<'a>],
    /// Sample weights, 1 for each person when `None`.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person.
    pub cluster: Option<&'a [u32]>,
}

/// What [`g_estimation`] does besides the data.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GestOptions {
    /// What the variance takes into account, by default the estimation of
    /// the treatment models and of the later stages.
    pub variance: WeightVariance,
    #[doc(hidden)]
    pub _extensible: epistat_core::Extensible,
}

/// The estimates of one stage.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GestStageFit {
    /// The blip parameters `psi`, one per column of the blip design.
    pub blip: Vec<f64>,
    /// The coefficients of the treatment-free model.
    pub treatment_free: Vec<f64>,
    /// The coefficients of the treatment model.
    pub propensity: Vec<f64>,
}

/// The result of [`g_estimation`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Gest {
    /// The estimates of each stage, in time order.
    pub stages: Vec<GestStageFit>,
    /// The covariance of the blip parameters of every stage, stage by stage.
    pub covariance: Covariance,
    /// The influence functions of the blip parameters on the per-unit scale,
    /// the units the row numbers, with the rule of the covariance.
    pub influence: epistat_inference::Influence,
    /// What the variance takes into account.
    pub variance: WeightVariance,
}

impl Gest {
    /// The blip parameters of every stage, stage by stage.
    #[must_use]
    pub fn blip(&self) -> Vec<f64> {
        self.stages
            .iter()
            .flat_map(|s| s.blip.iter().copied())
            .collect()
    }
}

/// The table of the blip parameters of every stage, named `stage{k}.psi{j}`
/// from 1, with the sandwich covariance of the estimating equations
/// ([`VarianceKind::Robust`]), the only one it has.
impl Tidy for Gest {
    type Error = Error;

    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        if variance != VarianceKind::Robust {
            return Err(Error::invalid(
                "variance",
                "g-estimation has the sandwich (robust) covariance only",
            ));
        }
        let names = self
            .stages
            .iter()
            .enumerate()
            .flat_map(|(k, s)| {
                (0..s.blip.len()).map(move |j| format!("stage{}.psi{}", k + 1, j + 1))
            })
            .collect();
        coefficient_table(
            names,
            &self.blip(),
            self.covariance.clone(),
            level,
            variance,
            EffectScale::Identity,
            None,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn glance(&self) -> Glance {
        let n = self.influence.n_units();
        Glance::new(n, n, true)
    }
}

/// G-estimation of a linear structural nested mean model for a binary
/// treatment at one or more stages, as the module documentation describes.
///
/// ```
/// use epistat_causal::snm::{GestInput, GestOptions, GestStage, g_estimation};
/// use epistat_linalg::Mat;
///
/// let n = 400;
/// let l: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
/// let a: Vec<f64> = (0..n).map(|i| f64::from(u8::from((i * 7) % 10 < 4 + usize::from(l[i] > 0.0) * 2))).collect();
/// let y: Vec<f64> = (0..n).map(|i| 1.0 + l[i] + a[i] * (0.5 + 0.3 * l[i]) + ((i * 13) % 7) as f64 / 7.0).collect();
/// let x = Mat::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { l[i] });
/// let stage = GestStage { treatment: &a, propensity: x.as_ref(), blip: x.as_ref(), treatment_free: x.as_ref() };
/// let fit = g_estimation(&GestInput { outcome: &y, stages: &[stage], weight: None, cluster: None }, &GestOptions::default())?;
/// assert!((fit.stages[0].blip[0] - 0.5).abs() < 0.2);
/// # Ok::<(), epistat_causal::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons or stages and
/// a value that is not finite; [`Error::Invalid`] for a treatment that is not
/// 0 and 1 and a treatment model without an intercept; [`Error::Separation`]
/// for a fitted probability numerically 0 or 1; [`Error::Singular`] for a
/// stage whose estimating equations are singular; [`Error::Aliased`],
/// [`Error::NotConverged`] and [`Error::Fit`] for a treatment model that has
/// an aliased column, does not converge or does not fit.
pub fn g_estimation(input: &GestInput<'_>, opts: &GestOptions) -> Result<Gest> {
    let n = input.outcome.len();
    if n == 0 {
        return Err(empty("outcome"));
    }
    if input.stages.is_empty() {
        return Err(empty("stages"));
    }
    check_finite("outcome", input.outcome)?;
    for stage in input.stages {
        check_len("treatment", stage.treatment.len(), n)?;
        check_finite("treatment", stage.treatment)?;
        if !is_binary(stage.treatment) {
            return Err(Error::invalid("treatment", "is 0 or 1"));
        }
        check_design("propensity", stage.propensity, n)?;
        check_intercept("propensity", stage.propensity)?;
        check_design("blip", stage.blip, n)?;
        check_design("treatment_free", stage.treatment_free, n)?;
    }
    let s = case_weights("weight", input.weight, n)?;
    let clusters = clusters(input.cluster, n)?;
    let estimated = opts.variance == WeightVariance::Estimated;
    let k_stages = input.stages.len();
    let mut stages: Vec<GestStageFit> = Vec::with_capacity(k_stages);
    let mut blips: Vec<Vec<f64>> = vec![Vec::new(); k_stages];
    let mut blip_influence: Vec<Columns> = vec![
        Columns {
            values: Vec::new(),
            n
        };
        k_stages
    ];
    for k in (0..k_stages).rev() {
        let stage = &input.stages[k];
        // The outcome with the later stages' effects blipped down.
        let y: Vec<f64> = (0..n)
            .map(|i| {
                let mut v = input.outcome[i];
                for j in k + 1..k_stages {
                    let h = input.stages[j].blip;
                    let psi = &blips[j];
                    let effect: f64 = (0..h.ncols()).map(|c| h[(i, c)] * psi[c]).sum();
                    v -= input.stages[j].treatment[i] * effect;
                }
                v
            })
            .collect();
        let z = stage.propensity;
        let model = Model::Propensity;
        let propensity_data = glm_data(z, stage.treatment, Some(&s), None, model)?;
        let (pfit, alpha) = fit_glm(
            &root_glm(Family::Binomial, Link::Logit),
            &propensity_data,
            model,
        )?;
        let ahat = &pfit.fitted;
        check_separation(ahat)?;
        let (x, h, a) = (stage.treatment_free, stage.blip, stage.treatment);
        let (pt, ph) = (x.ncols(), h.ncols());
        let m = pt + ph;
        // Row i of `D = (x, A h)` and of `W = (x, (A - A^) h)`.
        let rows = |i: usize, d: &mut [f64], w: &mut [f64]| {
            for c in 0..pt {
                d[c] = x[(i, c)];
                w[c] = x[(i, c)];
            }
            for c in 0..ph {
                d[pt + c] = a[i] * h[(i, c)];
                w[pt + c] = (a[i] - ahat[i]) * h[(i, c)];
            }
        };
        let (mut d, mut w) = (vec![0.0; m], vec![0.0; m]);
        // One pass over the rows in order for `M = W' S D`, `W' S Y~` and,
        // with the estimated variance, every later stage's `B_j`, each entry
        // a streaming compensated sum over the same terms in the same order
        // as a sum over the rows for that entry alone.
        let later: Vec<(&[f64], MatRef<'_, f64>)> = if estimated {
            (k + 1..k_stages)
                .map(|j| (input.stages[j].treatment, input.stages[j].blip))
                .collect()
        } else {
            Vec::new()
        };
        let mut big_m = vec![Compensated::new(); m * m];
        let mut rhs = vec![Compensated::new(); m];
        let mut later_b: Vec<Vec<Compensated>> = later
            .iter()
            .map(|(_, hj)| vec![Compensated::new(); m * hj.ncols()])
            .collect();
        for i in 0..n {
            rows(i, &mut d, &mut w);
            for r in 0..m {
                let sw = s[i] * w[r];
                for (entry, dc) in big_m[r * m..(r + 1) * m].iter_mut().zip(&d) {
                    entry.add(sw * dc);
                }
                rhs[r].add(sw * y[i]);
                for ((aj, hj), b) in later.iter().zip(&mut later_b) {
                    let q = hj.ncols();
                    let swa = sw * aj[i];
                    for (e, entry) in b[r * q..(r + 1) * q].iter_mut().enumerate() {
                        entry.add(swa * hj[(i, e)]);
                    }
                }
            }
        }
        let big_m = Mat::from_fn(m, m, |r, c| big_m[r * m + c].value());
        let rhs: Vec<f64> = rhs.iter().map(Compensated::value).collect();
        let model = Model::Outcome;
        let solution = inverse(big_m.as_ref(), &[Attempt::plain(Method::PartialPivLu)])
            .map_err(|_| Error::Singular { model })?;
        if solution.rcond < f64::EPSILON {
            return Err(Error::Singular { model });
        }
        let minv = solution.x;
        let theta: Vec<f64> = (0..m)
            .map(|r| compensated((0..m).map(|c| minv[(r, c)] * rhs[c])))
            .collect();
        // A second pass for the residuals, the scores, row by row, and the
        // propensity model's `B_alpha`.
        let q = z.ncols();
        let mut scores = vec![0.0; n * m];
        let mut b_alpha = vec![Compensated::new(); if estimated { ph * q } else { 0 }];
        for (i, row) in scores.chunks_exact_mut(m.max(1)).take(n).enumerate() {
            rows(i, &mut d, &mut w);
            let resid = y[i] - (0..m).map(|c| d[c] * theta[c]).sum::<f64>();
            for (score, wr) in row.iter_mut().zip(&w) {
                *score = s[i] * wr * resid;
            }
            if estimated {
                let shared = s[i] * resid;
                for (r, b) in b_alpha.chunks_exact_mut(q.max(1)).take(ph).enumerate() {
                    let t = shared * h[(i, r)] * ahat[i] * (1.0 - ahat[i]);
                    for (e, entry) in b.iter_mut().enumerate() {
                        entry.add(t * z[(i, e)]);
                    }
                }
            }
        }
        let scores = MatRef::from_row_major_slice(&scores, n, m);
        let alpha_if;
        let mut corrections: Vec<(Mat<f64>, MatRef<'_, f64>)> = Vec::new();
        if estimated {
            alpha_if = fit_influence(&pfit, &propensity_data, Model::Propensity)?;
            let b = Mat::from_fn(m, q, |r, e| {
                if r < pt {
                    0.0
                } else {
                    -b_alpha[(r - pt) * q + e].value()
                }
            });
            corrections.push((b, alpha_if.as_ref()));
            for (j, b) in (k + 1..k_stages).zip(&later_b) {
                let q = input.stages[j].blip.ncols();
                let b = Mat::from_fn(m, q, |r, e| -b[r * q + e].value());
                corrections.push((b, blip_influence[j].as_ref()));
            }
        }
        let refs: Vec<Correction<'_>> = corrections
            .iter()
            .map(|(b, phi)| Correction::new(b.as_ref(), *phi))
            .collect();
        let mut influence = corrected_influence(minv.as_ref(), scores, &refs);
        drop(corrections);
        influence.values.drain(..pt * n);
        blip_influence[k] = influence;
        blips[k] = theta[pt..].to_vec();
        stages.push(GestStageFit {
            blip: theta[pt..].to_vec(),
            treatment_free: theta[..pt].to_vec(),
            propensity: alpha,
        });
    }
    stages.reverse();
    let values: Vec<f64> = blip_influence.into_iter().flat_map(|b| b.values).collect();
    let influence = row_influence(values, n, input.cluster.is_some())?;
    let covariance = influence.variance(clusters.as_ref()).map_err(Error::from)?;
    Ok(Gest {
        stages,
        covariance,
        influence,
        variance: opts.variance,
    })
}
