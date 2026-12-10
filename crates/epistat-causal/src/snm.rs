//! Structural nested mean models by g-estimation (Robins 1994): the effect of
//! a binary treatment, at one time or at several, modified by the history
//! before it, without a model for how the confounders affect the outcome.
//!
//! # Model
//!
//! At stage $k = 1, \dots, K$ a person has the history $L_k$ and the treatment
//! $A_k \in \lbrace 0, 1 \rbrace$. The blip function is the effect on the mean
//! outcome of treatment at stage $k$ against none, with no treatment at the
//! later stages:
//!
//! $$
//! \mathbb{E}[Y(a_1, \dots, a_k, 0, \dots) - Y(a_1, \dots, a_{k-1}, 0, 0, \dots) \mid L_k, A_k = a_k] = a_k h_k^\top \psi_k
//! $$
//!
//! with $h_k$ a design of effect modifiers from the history (a constant column
//! for the main effect). With $K = 1$ it is the conditional effect of a point
//! treatment. That is the linear blip ([`BlipScale::Linear`]). The log blip
//! ([`BlipScale::Log`]) is the same on the log scale of the mean, for an
//! outcome that is 0 or more,
//!
//! $$
//! \log \mathbb{E}[Y(a_1, \dots, a_k, 0, \dots) \mid L_k, A_k = a_k] - \log \mathbb{E}[Y(a_1, \dots, a_{k-1}, 0, 0, \dots) \mid L_k, A_k = a_k] = a_k h_k^\top \psi_k,
//! $$
//!
//! a log risk ratio for a binary outcome, and the logit blip
//! ([`BlipScale::Logit`]) the log odds ratio of a binary outcome at one
//! stage.
//!
//! # Algorithm
//!
//! From the last stage back, with the effects of the later stages blipped down
//! to no treatment,
//!
//! $$
//! \tilde Y_k = Y - \sum_{j > k} A_j h_j^\top \psi_j,
//! $$
//!
//! the stage's treatment model is a logistic regression of $A_k$ on its design
//! $z_k$, with $\hat A_k$ the fitted probability, and
//! $\theta_k = (\beta_k, \psi_k)$ solves the linear estimating equations
//!
//! $$
//! \sum_i s_i w_{ki} (\tilde Y_{ki} - x_{ki}^\top \beta_k - A_{ki} h_{ki}^\top \psi_k) = 0,
//! \qquad w_k = (x_k, (A_k - \hat A_k) h_k),
//! $$
//!
//! with $x_k$ the design of the treatment-free model,
//! $\mathbb{E}[\tilde Y_k \mid L_k, A_k = 0] = x_k^\top \beta_k$, and $s$ the
//! sample weights. They are solved exactly:
//! $\hat\theta_k = (W^\top S D)^{-1} W^\top S \tilde Y$ with
//! $D = (x_k, A_k h_k)$. The estimate of $\psi_k$ is consistent if either the
//! treatment model or the treatment-free model is right (Robins 1994;
//! Vansteelandt and Joffe 2014). These are the estimates of `DTRreg` with
//! `method = "gest"`, `weight = "none"` and `dtr = FALSE`, its blip-to-zero
//! ("effect estimation") form.
//!
//! # The log blip
//!
//! The later stages' effects are divided out,
//! $\tilde Y_k = Y \exp(-\sum_{j > k} A_j h_j^\top \psi_j)$, the
//! treatment-free model is
//! $\mathbb{E}[\tilde Y_k \mid L_k, A_k = 0] = \exp(x_k^\top \beta_k)$, and
//! $\theta_k$ solves
//!
//! $$
//! \sum_i s_i w_{ki} \bigl(\tilde Y_{ki} \exp(-x_{ki}^\top \beta_k - A_{ki} h_{ki}^\top \psi_k) - 1\bigr) = 0
//! $$
//!
//! by Newton's method, with the same $w_k$. At the true $\psi_k$,
//! $\tilde Y_k \exp(-A_k h_k^\top \psi_k)$ has the mean of the outcome without
//! treatment, which does not depend on $A_k$ given $L_k$, so the estimate of
//! $\psi_k$ is consistent if either the treatment model or the treatment-free
//! model is right (Dukes and Vansteelandt 2018). With $\hat A_k h_k$ among the
//! columns of $x_k$ the equations are those of a Gamma GEE with log link and
//! the independence working correlation of $\tilde Y_k$ on $x_k$ and
//! $A_k h_k$, which is how `gesttools::gestSingle` (Tompsett et al. 2022) fits
//! a binary outcome; with its treatment model one per stage they agree.
//!
//! # The logit blip
//!
//! The logit blip follows Vansteelandt and Goetghebeur (2003). An association
//! model, a logistic regression
//! $\operatorname{logit} \Pr(Y = 1 \mid L, A) = m(L, A)$ with its own design
//! that holds the treatment, is fitted first, and with
//! $H(\psi) = \operatorname{expit}(m - A h^\top \psi)$, which has the mean of the
//! outcome without treatment given $L$ and $A$ at the true $\psi$,
//! $\theta = (\beta, \psi)$ solves
//!
//! $$
//! \sum_i s_i w_i \bigl(H_i(\psi) - \operatorname{expit}(x_i^\top \beta)\bigr) = 0
//! $$
//!
//! by Newton's method. The estimate of $\psi$ is consistent if the association
//! model is right and either the treatment model or the treatment-free model
//! $\operatorname{logit} \mathbb{E}[H(\psi) \mid L] = x^\top \beta$ is right. A
//! wrong association model is not protected against. The association model is
//! needed because the logistic structural nested mean model has no estimator
//! that is consistent when either the treatment model or a model of the
//! outcome is right (Robins and Rotnitzky 2001). An association model
//! $(x, A h)$ makes the estimate its own coefficients, whatever the treatment
//! model, so it should be richer than the treatment-free model to gain
//! anything from the treatment model.
//!
//! The logit blip is refused at more than one stage. Odds ratios do not
//! collapse, so the effect of a later stage cannot be taken out of the
//! outcome person by person as the linear and log blips take it out. At two
//! stages the mean of the outcome without the second treatment is
//!
//! $$
//! \mathbb{E}[Y(a_1, 0) \mid L_1, A_1 = a_1]
//! = \mathbb{E}\bigl[ \operatorname{expit}(\operatorname{logit} \mathbb{E}[Y \mid L_2, A_2] - A_2 h_2^\top \psi_2) \bigm| L_1, A_1 = a_1 \bigr],
//! $$
//!
//! with $L_2$ the history up to the second treatment, $A_1$ included. The
//! first stage needs a model of the outcome given the whole history and of
//! its average over the second stage's covariates and treatment (Vansteelandt
//! and Joffe 2014, section 5.1), and since an average of logistic curves is
//! not logistic, logistic models at the two stages cannot in general both be
//! right unless they are saturated. G-estimation is not available for the
//! logistic model over several stages (Robins 2000; Wang et al. 2023), even
//! at one stage of a randomised trial an association model is needed (Robins
//! and Rotnitzky 2004), and the estimators that exist are for one stage. For
//! a binary outcome over several stages the log blip gives log risk ratios,
//! and the parametric g-formula ([`crate::gformula`]) and a marginal
//! structural model ([`crate::msm`]) give the risks of treatment strategies,
//! and odds ratios from them. The hypothesis of no effect at any stage is the
//! same on every scale and can be tested with the log or linear blip.
//!
//! The Newton iterations start at zero but for a constant column of $x$,
//! whose coefficient starts at the log or logit of the mean of $\tilde Y$ or of
//! $H(0)$, halve a step while it does not lower the sum of squares of the
//! scores, which the Newton step always can, and stop when no parameter moves
//! by more than $10^{-10}$ relative to $\max(\lvert \theta \rvert, 1)$, after
//! taking that last step.
//!
//! # Variance
//!
//! With $U_i$ the scores of stage $k$ and $M = W^\top S D$, the influence
//! function of $\hat\theta_k$ is, on the dfbeta scale,
//!
//! $$
//! \begin{aligned}
//! \mathrm{IF}_ i &= M^{-1} \Bigl( U_i + B_\alpha \alpha_i + \textstyle\sum_{j > k} B_j \psi_{ji} \Bigr) \cr
//! B_\alpha &= -\textstyle\sum_i s_i r_i (0, h_i) \hat A_i (1 - \hat A_i) z_i^\top \cr
//! B_j &= -\textstyle\sum_i s_i w_i A_{ji} h_{ji}^\top
//! \end{aligned}
//! $$
//!
//! with $r$ the residuals, $\alpha_i$ the influence functions of the treatment
//! model and $\psi_{ji}$ those of the later stages' effects: the stacked
//! estimating equations of every stage and treatment model
//! ([`WeightVariance::Estimated`]). With the log blip
//! $r_i = \tilde Y_i \exp(-D_i^\top \theta) - 1$,
//! $M = \sum_i s_i w_i e_i D_i^\top$ with
//! $e_i = \tilde Y_i \exp(-D_i^\top \theta)$, and
//! $B_j = -\sum_i s_i w_i e_i A_{ji} h_{ji}^\top$. With the logit blip
//! $r_i = H_i - \mu_i$ with $\mu_i = \operatorname{expit}(x_i^\top \beta)$,
//! $M = \sum_i s_i w_i (\mu_i (1 - \mu_i) x_i, H_i (1 - H_i) A_i h_i)^\top$, and
//! the association model's coefficients add $B_\gamma \gamma_i$ with
//! $B_\gamma = \sum_i s_i w_i H_i (1 - H_i) m_i^\top$, $m_i$ the row of its
//! design. [`WeightVariance::Fixed`] keeps $U_i$ only,
//! each stage alone with the treatment models and the later stages taken as
//! given, which is `DTRreg`'s `var.estim = "sandwich"` up to its factor
//! $n / (n - 1)$. The rule is that of the crate: the $n$ divisor without
//! clusters, $G / (G - 1)$ with them.
//!
//! # Edge cases
//!
//! A treatment that is not 0 and 1, a treatment model without an intercept or
//! with a fitted probability numerically 0 or 1, and a singular system of a
//! stage are errors. Every person is in every stage. The log blip refuses a
//! negative outcome and an outcome with no positive value; the logit blip an
//! outcome that is not 0 or 1, more than one stage, no association model and
//! an association model with a fitted probability numerically 0 or 1; the
//! other scales refuse an association model. A Newton iteration that does
//! not converge in 100 steps is an error.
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
//! 5. Vansteelandt S, Goetghebeur E. Causal inference with generalized
//!    structural mean models. J R Stat Soc Series B. 2003;65(4):817-35.
//! 6. Dukes O, Vansteelandt S. A note on G-estimation of causal risk ratios.
//!    Am J Epidemiol. 2018;187(5):1079-84.
//! 7. Robins JM, Rotnitzky A. Comment on "Inference for semiparametric models:
//!    some questions and an answer" by Bickel and Kwon. Stat Sin.
//!    2001;11(4):920-36.
//! 8. Tompsett D, Vansteelandt S, Dukes O, De Stavola B. gesttools: general
//!    purpose G-estimation in R. Obs Stud. 2022;8(1):1-28.
//! 9. Robins JM. Robust estimation in sequentially ignorable missing data and
//!    causal inference models. In: Proceedings of the American Statistical
//!    Association Section on Bayesian Statistical Science 1999. 2000. p. 6-10.
//! 10. Robins JM, Rotnitzky A. Estimation of treatment effects in randomised
//!     trials with non-compliance and a dichotomous outcome using structural
//!     mean models. Biometrika. 2004;91(4):763-83.
//! 11. Wang L, Meng X, Richardson TS, Robins JM. Coherent modeling of
//!     longitudinal causal effects on binary outcomes. Biometrics.
//!     2023;79(2):775-87.

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Coefficients, Covariance, Diagnostics, EffectScale,
    Estimator, FitError, FitPolicy, Glance, Level, Missing, Table, Tidy, VarianceKind, Weights,
};
use epistat_glm::{Family, Link};
use epistat_kernels::math::{exp, expit, ln};
use epistat_linalg::design::{Design, Intercept, Terms};
use epistat_linalg::{Attempt, Mat, MatRef, Method, inverse};
use epistat_stats::sum::Compensated;

use crate::balancing::WeightVariance;
use crate::bind::{Kept, WeightRole, columns, design, outcome_column, required};
use crate::error::{Error, Model, Result, empty};
use crate::shared::{
    case_weights, check_design, check_finite, check_intercept, check_len, check_separation,
    check_separation_in, clusters, coefficient_table, compensated, constant_column, fit_glm,
    glm_data, is_binary,
};
use crate::stack::{
    Columns, Correction, corrected_influence, fit_influence, root_glm, row_influence,
};

/// The scale of the blip function of [`GEstimation`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum BlipScale {
    /// The difference of means,
    /// $\mathbb{E}[Y(a) - Y(0) \mid L, A = a] = a h^\top \psi$.
    #[default]
    Linear,
    /// The log ratio of means,
    /// $\log \mathbb{E}[Y(a) \mid L, A = a] - \log \mathbb{E}[Y(0) \mid L, A = a] = a h^\top \psi$,
    /// for an outcome that is 0 or more; for an outcome that
    /// is 0 or 1 a log risk ratio.
    Log,
    /// The log odds ratio,
    /// $\operatorname{logit} \Pr(Y(a) = 1 \mid L, A = a) - \operatorname{logit} \Pr(Y(0) = 1 \mid L, A = a) = a h^\top \psi$,
    /// for an outcome that is 0 or 1, at one stage,
    /// with the association model of [`GestInput::association`]. Over
    /// several stages odds ratios do not collapse and there is no standard
    /// g-estimator; the module documentation says what to use instead.
    Logit,
}

/// One stage of [`GEstimation::fit_data`], each design with one row per
/// person.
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

/// The data of [`GEstimation::fit_data`].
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
    /// The design of the association model, a logistic regression of the
    /// outcome on the treatment and the history, for example `(x, A h, A x)`:
    /// required with [`BlipScale::Logit`] and refused otherwise.
    pub association: Option<MatRef<'a, f64>>,
}

/// What g-estimation does besides the data, as the specification gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GestOptions {
    /// What the variance takes into account, by default the estimation of
    /// the treatment models and of the later stages.
    pub variance: WeightVariance,
    /// The scale of the blip function, by default linear.
    pub scale: BlipScale,
    /// The level of the intervals of the table, by default 95%.
    pub level: Level,
    /// What the treatment and association models accept of a fit they flag.
    pub policy: FitPolicy,
}

/// The estimates of one stage.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GestStageFit {
    blip: Vec<f64>,
    treatment_free: Vec<f64>,
    propensity: Vec<f64>,
    association: Vec<f64>,
}

impl GestStageFit {
    /// The blip parameters $\psi$, one per column of the blip design.
    #[must_use]
    pub fn blip(&self) -> &[f64] {
        &self.blip
    }

    /// The coefficients of the treatment-free model.
    #[must_use]
    pub fn treatment_free(&self) -> &[f64] {
        &self.treatment_free
    }

    /// The coefficients of the treatment model.
    #[must_use]
    pub fn propensity(&self) -> &[f64] {
        &self.propensity
    }

    /// The coefficients of the association model, empty but with
    /// [`BlipScale::Logit`].
    #[must_use]
    pub fn association(&self) -> &[f64] {
        &self.association
    }
}

/// The result of [`GEstimation`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct Gest {
    stages: Vec<GestStageFit>,
    covariance: Covariance,
    influence: epistat_inference::Influence,
    variance: WeightVariance,
    scale: BlipScale,
    level: Level,
    names: Option<Vec<String>>,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<GEstimation>,
}

impl Gest {
    /// The estimates of each stage, in time order.
    #[must_use]
    pub fn stages(&self) -> &[GestStageFit] {
        &self.stages
    }

    /// The covariance of the blip parameters of every stage, stage by stage.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The influence functions of the blip parameters on the per-unit scale,
    /// the units the row numbers, with the rule of the covariance.
    #[must_use]
    pub const fn influence(&self) -> &epistat_inference::Influence {
        &self.influence
    }

    /// What the variance takes into account.
    #[must_use]
    pub const fn variance(&self) -> &WeightVariance {
        &self.variance
    }

    /// The scale of the blip function.
    #[must_use]
    pub const fn scale(&self) -> &BlipScale {
        &self.scale
    }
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

/// The table of the blip parameters of every stage, named `stage{k}.{term}`
/// by the terms of the blip from a table, and `stage{k}.psi{j}` from 1
/// through the engine, with the sandwich covariance of the estimating equations
/// ([`VarianceKind::Robust`]), the only one it has.
impl Tidy for Gest {
    fn coefficients(&self, level: Level, variance: VarianceKind) -> Result<Coefficients> {
        if variance != VarianceKind::Robust {
            return Err(Error::invalid(
                "variance",
                "g-estimation has the sandwich (robust) covariance only",
            ));
        }
        let names = self.names.clone().unwrap_or_else(|| {
            self.stages
                .iter()
                .enumerate()
                .flat_map(|(k, s)| {
                    (0..s.blip.len()).map(move |j| format!("stage{}.psi{}", k + 1, j + 1))
                })
                .collect()
        });
        coefficient_table(
            names,
            &self.blip(),
            self.covariance.clone(),
            level,
            variance,
            match self.scale {
                BlipScale::Linear => EffectScale::Identity,
                BlipScale::Log => EffectScale::LogMeanRatio,
                BlipScale::Logit => EffectScale::LogOddsRatio,
            },
            None,
        )
    }

    fn default_variance(&self) -> VarianceKind {
        VarianceKind::Robust
    }

    fn level(&self) -> Level {
        self.level
    }
}

crate::fitted::fitted!(Gest, "G-estimation of a structural nested mean model", |s| diagnostics &s.diagnostics, glance { let n = s.influence.n_units(); Glance::new(n, n) });

/// G-estimation of a structural nested mean model for a binary treatment at
/// one or more stages, with a linear, log or logit blip, as the module
/// documentation describes.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons or stages and
/// a value that is not finite; [`Error::Invalid`] for a treatment that is not
/// 0 and 1 and a treatment model without an intercept; [`Error::Separation`]
/// for a fitted probability numerically 0 or 1; [`Error::Singular`] for a
/// stage whose estimating equations are singular; [`Error::Aliased`],
/// [`Error::SearchFailed`] and [`Error::Fit`] for a treatment model that has
/// an aliased column, does not converge or does not fit, and the same for
/// the association model of the logit blip; [`Error::Invalid`] for an outcome
/// or a number of stages the scale does not take and an association model
/// missing with the logit blip or given with another; [`Error::SearchFailed`]
/// for a stage of a log or logit blip whose Newton iteration does not
/// converge.
pub(crate) fn g_estimation(input: &GestInput<'_>, opts: &GestOptions) -> Result<Gest> {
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
    let scale = opts.scale;
    match scale {
        BlipScale::Linear => {}
        BlipScale::Log => {
            if input.outcome.iter().any(|&y| y < 0.0) {
                return Err(Error::invalid("outcome", "is 0 or more with the log blip"));
            }
            if !input.outcome.iter().any(|&y| y > 0.0) {
                return Err(Error::invalid(
                    "outcome",
                    "has a positive value with the log blip",
                ));
            }
        }
        BlipScale::Logit => {
            if !is_binary(input.outcome) {
                return Err(Error::invalid("outcome", "is 0 or 1 with the logit blip"));
            }
            if input.stages.len() != 1 {
                return Err(Error::invalid(
                    "stages",
                    "is one stage with the logit blip, since odds ratios do not collapse; over \
                     several stages use the log blip, the g-formula or a marginal structural model",
                ));
            }
        }
    }
    let association = match (scale, input.association) {
        (BlipScale::Logit, Some(design)) => {
            check_design("association", design, n)?;
            Some(design)
        }
        (BlipScale::Logit, None) => {
            return Err(Error::invalid(
                "association",
                "is given with the logit blip",
            ));
        }
        (_, Some(_)) => {
            return Err(Error::invalid(
                "association",
                "is given with the logit blip only",
            ));
        }
        (_, None) => None,
    };
    let s = case_weights("weight", input.weight, n)?;
    let clusters = clusters(input.cluster, n)?;
    let estimated = opts.variance == WeightVariance::Estimated;
    // The association model of the logit blip, with its data for the
    // influence functions.
    let association = match association {
        Some(design) => {
            let model = Model::Outcome;
            let data = glm_data(design, input.outcome, Some(&s), None, model)?;
            let (fit, gamma) = fit_glm(
                &root_glm(Family::Binomial, Link::Logit).policy(opts.policy),
                &data,
                model,
            )?;
            check_separation_in(model, fit.fitted())?;
            Some((design, data, fit, gamma))
        }
        None => None,
    };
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
        // The outcome with the later stages' effects blipped down; with the
        // logit blip, the linear predictor of the association model.
        let y: Vec<f64> = match (&association, scale) {
            (Some((_, _, fit, _)), _) => fit.linear_predictor().to_vec(),
            (None, BlipScale::Log) => (0..n)
                .map(|i| {
                    let mut effect = 0.0;
                    for j in k + 1..k_stages {
                        let h = input.stages[j].blip;
                        let psi = &blips[j];
                        let e: f64 = (0..h.ncols()).map(|c| h[(i, c)] * psi[c]).sum();
                        effect += input.stages[j].treatment[i] * e;
                    }
                    input.outcome[i] * exp(-effect)
                })
                .collect(),
            (None, _) => (0..n)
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
                .collect(),
        };
        let z = stage.propensity;
        let model = Model::Propensity;
        let propensity_data = glm_data(z, stage.treatment, Some(&s), None, model)?;
        let (pfit, alpha) = fit_glm(
            &root_glm(Family::Binomial, Link::Logit).policy(opts.policy),
            &propensity_data,
            model,
        )?;
        check_separation(pfit.fitted())?;
        // The treatments and blip designs of the later stages, for their
        // `B_j`.
        let later: Vec<(&[f64], MatRef<'_, f64>)> = if estimated {
            (k + 1..k_stages)
                .map(|j| (input.stages[j].treatment, input.stages[j].blip))
                .collect()
        } else {
            Vec::new()
        };
        let parts = Parts {
            scale,
            s: &s,
            y: &y,
            x: stage.treatment_free,
            h: stage.blip,
            a: stage.treatment,
            ahat: pfit.fitted(),
            z,
            later: &later,
            association: association.as_ref().map(|(design, ..)| *design),
            estimated,
        };
        let Solved {
            theta,
            minv,
            scores,
            b_alpha,
            later_b,
            b_association,
        } = if scale == BlipScale::Linear {
            parts.linear()?
        } else {
            parts.newton()?
        };
        let (pt, m, q) = (parts.x.ncols(), theta.len(), z.ncols());
        let scores = MatRef::from_row_major_slice(&scores, n, m);
        let alpha_if;
        let association_if;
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
            if let Some((design, data, fit, _)) = &association {
                association_if = fit_influence(fit, data, Model::Outcome)?;
                let q = design.ncols();
                let b = Mat::from_fn(m, q, |r, e| b_association[r * q + e].value());
                corrections.push((b, association_if.as_ref()));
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
            association: association
                .as_ref()
                .map_or_else(Vec::new, |(.., gamma)| gamma.clone()),
        });
    }
    stages.reverse();
    let values: Vec<f64> = blip_influence.into_iter().flat_map(|b| b.values).collect();
    let influence = row_influence(values, n, input.cluster.is_some())?;
    let covariance = influence.variance(clusters.as_ref()).map_err(Error::from)?;
    Ok(Gest {
        level: opts.level,
        stages,
        covariance,
        influence,
        variance: opts.variance,
        scale,
        names: None,
        diagnostics: Diagnostics::new(Acceptances::none()),
        rows: None,
        spec: None,
    })
}

/// The data of one stage of g-estimation.
struct Parts<'a> {
    scale: BlipScale,
    /// The sample weights.
    s: &'a [f64],
    /// The outcome blipped down to no later treatment; with the logit blip,
    /// the linear predictor of the association model.
    y: &'a [f64],
    x: MatRef<'a, f64>,
    h: MatRef<'a, f64>,
    a: &'a [f64],
    /// The fitted probabilities of the treatment model.
    ahat: &'a [f64],
    z: MatRef<'a, f64>,
    /// The treatments and blip designs of the later stages, with the
    /// estimated variance.
    later: &'a [(&'a [f64], MatRef<'a, f64>)],
    association: Option<MatRef<'a, f64>>,
    estimated: bool,
}

/// The solution of one stage: $\theta = (\beta, \psi)$, the inverse of $M$,
/// the scores row by row, and the sums whose negatives are $B_\alpha$, the
/// $\psi$ rows only, and each later stage's $B_j$, and the sum that is
/// $B_\gamma$.
struct Solved {
    theta: Vec<f64>,
    minv: Mat<f64>,
    scores: Vec<f64>,
    b_alpha: Vec<Compensated>,
    later_b: Vec<Vec<Compensated>>,
    b_association: Vec<Compensated>,
}

/// The largest number of Newton steps of a stage with a log or logit blip.
const NEWTON_ITERATIONS: usize = 100;

/// The Newton iteration of a log or logit blip stops when no parameter moves
/// by more than this, relative to $\max(\lvert \theta \rvert, 1)$; the step it takes then
/// leaves an error of the order of its square.
const NEWTON_TOLERANCE: f64 = 1e-10;

/// The shortest fraction of a Newton step tried before the iteration is
/// given up, 30 halvings.
const SHORTEST_STEP: f64 = 1.0 / 1_073_741_824.0;

impl Parts<'_> {
    fn n(&self) -> usize {
        self.y.len()
    }

    fn m(&self) -> usize {
        self.x.ncols() + self.h.ncols()
    }

    /// Row $i$ of $D = (x, A h)$ and of $W = (x, (A - \hat A) h)$.
    fn rows(&self, i: usize, d: &mut [f64], w: &mut [f64]) {
        let (x, h, a, ahat) = (self.x, self.h, self.a, self.ahat);
        let (pt, ph) = (x.ncols(), h.ncols());
        for c in 0..pt {
            d[c] = x[(i, c)];
            w[c] = x[(i, c)];
        }
        for c in 0..ph {
            d[pt + c] = a[i] * h[(i, c)];
            w[pt + c] = (a[i] - ahat[i]) * h[(i, c)];
        }
    }

    /// The linear blip: the estimating equations solved exactly.
    fn linear(&self) -> Result<Solved> {
        let (n, m) = (self.n(), self.m());
        let (s, y, h, ahat, z) = (self.s, self.y, self.h, self.ahat, self.z);
        let ph = h.ncols();
        let (mut d, mut w) = (vec![0.0; m], vec![0.0; m]);
        // One pass over the rows in order for `M = W' S D`, `W' S Y~` and,
        // with the estimated variance, every later stage's `B_j`, each entry
        // a streaming compensated sum over the same terms in the same order
        // as a sum over the rows for that entry alone.
        let mut big_m = vec![Compensated::new(); m * m];
        let mut rhs = vec![Compensated::new(); m];
        let mut later_b: Vec<Vec<Compensated>> = self
            .later
            .iter()
            .map(|(_, hj)| vec![Compensated::new(); m * hj.ncols()])
            .collect();
        for i in 0..n {
            self.rows(i, &mut d, &mut w);
            for r in 0..m {
                let sw = s[i] * w[r];
                for (entry, dc) in big_m[r * m..(r + 1) * m].iter_mut().zip(&d) {
                    entry.add(sw * dc);
                }
                rhs[r].add(sw * y[i]);
                for ((aj, hj), b) in self.later.iter().zip(&mut later_b) {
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
        let minv = invert(big_m.as_ref())?;
        let theta: Vec<f64> = (0..m)
            .map(|r| compensated((0..m).map(|c| minv[(r, c)] * rhs[c])))
            .collect();
        // A second pass for the residuals, the scores, row by row, and the
        // propensity model's `B_alpha`.
        let q = z.ncols();
        let mut scores = vec![0.0; n * m];
        let mut b_alpha = vec![Compensated::new(); if self.estimated { ph * q } else { 0 }];
        for (i, row) in scores.chunks_exact_mut(m.max(1)).take(n).enumerate() {
            self.rows(i, &mut d, &mut w);
            let resid = y[i] - (0..m).map(|c| d[c] * theta[c]).sum::<f64>();
            for (score, wr) in row.iter_mut().zip(&w) {
                *score = s[i] * wr * resid;
            }
            if self.estimated {
                let shared = s[i] * resid;
                for (r, b) in b_alpha.chunks_exact_mut(q.max(1)).take(ph).enumerate() {
                    let t = shared * h[(i, r)] * ahat[i] * (1.0 - ahat[i]);
                    for (e, entry) in b.iter_mut().enumerate() {
                        entry.add(t * z[(i, e)]);
                    }
                }
            }
        }
        Ok(Solved {
            theta,
            minv,
            scores,
            b_alpha,
            later_b,
            b_association: Vec::new(),
        })
    }

    /// The residual $r$ of row $i$ at $\theta$, with the rows of $D$ and $W$
    /// in `d` and `w` and $-\partial r / \partial \theta$ in `g`, and the
    /// factor `q` of the derivatives in the other parameters:
    /// $\tilde Y \exp(-D^\top \theta)$ with the log blip and $H (1 - H)$ with
    /// the logit blip.
    fn residual(
        &self,
        i: usize,
        theta: &[f64],
        d: &mut [f64],
        w: &mut [f64],
        g: &mut [f64],
    ) -> (f64, f64) {
        self.rows(i, d, w);
        let pt = self.x.ncols();
        let xb: f64 = (0..pt).map(|c| d[c] * theta[c]).sum();
        let ah: f64 = (pt..d.len()).map(|c| d[c] * theta[c]).sum();
        if self.scale == BlipScale::Log {
            let e = self.y[i] * exp(-(xb + ah));
            for (gc, dc) in g.iter_mut().zip(d.iter()) {
                *gc = e * dc;
            }
            (e - 1.0, e)
        } else {
            let mu = expit(xb);
            let big_h = expit(self.y[i] - ah);
            let (dmu, dh) = (mu * (1.0 - mu), big_h * (1.0 - big_h));
            for (c, (gc, dc)) in g.iter_mut().zip(d.iter()).enumerate() {
                *gc = if c < pt { dmu * dc } else { dh * dc };
            }
            (big_h - mu, dh)
        }
    }

    /// The sums of the scores and $M = -\partial U / \partial \theta$ at $\theta$.
    fn equations(&self, theta: &[f64]) -> (Vec<f64>, Mat<f64>) {
        let m = theta.len();
        let (mut d, mut w, mut g) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        let mut u = vec![Compensated::new(); m];
        let mut big_m = vec![Compensated::new(); m * m];
        for i in 0..self.n() {
            let (r, _) = self.residual(i, theta, &mut d, &mut w, &mut g);
            for row in 0..m {
                let sw = self.s[i] * w[row];
                u[row].add(sw * r);
                for (entry, gc) in big_m[row * m..(row + 1) * m].iter_mut().zip(&g) {
                    entry.add(sw * gc);
                }
            }
        }
        (
            u.iter().map(Compensated::value).collect(),
            Mat::from_fn(m, m, |r, c| big_m[r * m + c].value()),
        )
    }

    /// The starting values: zero but for a constant column of `x`, whose
    /// coefficient makes the treatment-free model's mean that of the outcome
    /// with $\psi = 0$.
    fn start(&self) -> Vec<f64> {
        let (n, x) = (self.n(), self.x);
        let mut theta = vec![0.0; self.m()];
        if let Some(c) = constant_column(x) {
            let total = compensated(self.s.iter().copied());
            let mean = if self.scale == BlipScale::Log {
                compensated((0..n).map(|i| self.s[i] * self.y[i])) / total
            } else {
                compensated((0..n).map(|i| self.s[i] * expit(self.y[i]))) / total
            };
            let link = if self.scale == BlipScale::Log {
                ln(mean)
            } else {
                ln(mean / (1.0 - mean))
            };
            if link.is_finite() {
                theta[c] = link / x[(0, c)];
            }
        }
        theta
    }

    /// The log or logit blip: the estimating equations solved by Newton's
    /// method, each step halved until the sum of squares of the scores does
    /// not grow. The Newton step is a direction of descent of that sum,
    /// `W` and `D` differing or not.
    fn newton(&self) -> Result<Solved> {
        let (n, m) = (self.n(), self.m());
        let model = Model::Outcome;
        let mut theta = self.start();
        let (mut u, mut big_m) = self.equations(&theta);
        let mut size = sum_of_squares(&u);
        let mut converged = false;
        for iteration in 0..NEWTON_ITERATIONS {
            let minv = invert(big_m.as_ref())?;
            let step: Vec<f64> = (0..m)
                .map(|r| compensated((0..m).map(|c| minv[(r, c)] * u[c])))
                .collect();
            if step
                .iter()
                .zip(&theta)
                .all(|(d, t)| d.abs() <= NEWTON_TOLERANCE * t.abs().max(1.0))
            {
                for (t, d) in theta.iter_mut().zip(&step) {
                    *t += d;
                }
                converged = true;
                break;
            }
            let mut fraction = 1.0;
            loop {
                let next: Vec<f64> = theta
                    .iter()
                    .zip(&step)
                    .map(|(t, d)| t + fraction * d)
                    .collect();
                let (u_next, m_next) = self.equations(&next);
                let size_next = sum_of_squares(&u_next);
                if size_next.is_finite() && size_next <= size {
                    (theta, u, big_m, size) = (next, u_next, m_next, size_next);
                    break;
                }
                fraction *= 0.5;
                if fraction < SHORTEST_STEP {
                    return Err(Error::SearchFailed {
                        model,
                        iterations: Some(iteration + 1),
                    });
                }
            }
        }
        if !converged {
            return Err(Error::SearchFailed {
                model,
                iterations: Some(NEWTON_ITERATIONS),
            });
        }
        let minv = invert(self.equations(&theta).1.as_ref())?;
        // A pass at the solution for the scores, row by row, and the sums of
        // `B_alpha`, the later stages' `B_j` and the association model's
        // `B_gamma`.
        let (h, z, ahat) = (self.h, self.z, self.ahat);
        let (ph, q) = (h.ncols(), z.ncols());
        let qa = self.association.map_or(0, |a| a.ncols());
        let (mut d, mut w, mut g) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        let mut scores = vec![0.0; n * m];
        let mut b_alpha = vec![Compensated::new(); if self.estimated { ph * q } else { 0 }];
        let mut later_b: Vec<Vec<Compensated>> = self
            .later
            .iter()
            .map(|(_, hj)| vec![Compensated::new(); m * hj.ncols()])
            .collect();
        let mut b_association = vec![Compensated::new(); if self.estimated { m * qa } else { 0 }];
        for (i, row) in scores.chunks_exact_mut(m.max(1)).take(n).enumerate() {
            let (resid, factor) = self.residual(i, &theta, &mut d, &mut w, &mut g);
            let s = self.s[i];
            for (score, wr) in row.iter_mut().zip(&w) {
                *score = s * wr * resid;
            }
            if !self.estimated {
                continue;
            }
            let shared = s * resid;
            for (r, b) in b_alpha.chunks_exact_mut(q.max(1)).take(ph).enumerate() {
                let t = shared * h[(i, r)] * ahat[i] * (1.0 - ahat[i]);
                for (e, entry) in b.iter_mut().enumerate() {
                    entry.add(t * z[(i, e)]);
                }
            }
            for r in 0..m {
                let swq = s * w[r] * factor;
                for ((aj, hj), b) in self.later.iter().zip(&mut later_b) {
                    let qj = hj.ncols();
                    let t = swq * aj[i];
                    for (e, entry) in b[r * qj..(r + 1) * qj].iter_mut().enumerate() {
                        entry.add(t * hj[(i, e)]);
                    }
                }
                if let Some(design) = self.association {
                    for (e, entry) in b_association[r * qa..(r + 1) * qa].iter_mut().enumerate() {
                        entry.add(swq * design[(i, e)]);
                    }
                }
            }
        }
        Ok(Solved {
            theta,
            minv,
            scores,
            b_alpha,
            later_b,
            b_association,
        })
    }
}

/// The inverse of a stage's `M`, refused when it is singular to working
/// precision.
fn invert(big_m: MatRef<'_, f64>) -> Result<Mat<f64>> {
    let model = Model::Outcome;
    let solution = inverse(big_m, &[Attempt::plain(Method::PartialPivLu)])
        .map_err(|_| Error::Singular { model })?;
    if solution.rcond < f64::EPSILON {
        return Err(Error::Singular { model });
    }
    Ok(solution.x)
}

fn sum_of_squares(u: &[f64]) -> f64 {
    compensated(u.iter().map(|v| v * v))
}

/// The terms of one stage of [`GEstimation`]: the treatment by name and the
/// three models' terms, each design with an intercept.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageTerms {
    /// The column of the treatment, a bool or 0 and 1.
    pub treatment: String,
    /// The terms of the treatment model, `DTRreg`'s `treat.mod`.
    pub propensity: Terms,
    /// The effect modifiers of the blip function, `DTRreg`'s `blip.mod`;
    /// the intercept is the main effect.
    pub blip: Terms,
    /// The terms of the treatment-free model of the outcome, `DTRreg`'s
    /// `tf.mod`.
    pub treatment_free: Terms,
}

impl StageTerms {
    /// A stage with the treatment in the column `treatment` and the three
    /// models' terms.
    #[must_use]
    pub fn new(
        treatment: impl Into<String>,
        propensity: Terms,
        blip: Terms,
        treatment_free: Terms,
    ) -> Self {
        Self {
            treatment: treatment.into(),
            propensity,
            blip,
            treatment_free,
        }
    }
}

epistat_core::spec! {
    /// G-estimation of a structural nested mean model for a binary treatment
    /// at one or more stages, as `DTRreg::DTRreg(method = "gest", dtr =
    /// FALSE)`: the outcome, case weights and clusters by name and the terms
    /// of each stage in time order, with a linear, log or logit blip, as the
    /// module documentation describes.
    ///
    /// ```
    /// use epistat_causal::snm::{GEstimation, StageTerms};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 400;
    /// let l: Vec<f64> = (0..n).map(|i| ((i * 37) % 100) as f64 / 50.0 - 1.0).collect();
    /// let a: Vec<f64> = (0..n).map(|i| f64::from(u8::from((i * 7) % 10 < 4 + usize::from(l[i] > 0.0) * 2))).collect();
    /// let y: Vec<f64> = (0..n).map(|i| 1.0 + l[i] + a[i] * (0.5 + 0.3 * l[i]) + ((i * 13) % 7) as f64 / 7.0).collect();
    /// let data = Table::builder().col("y", &y).col("a", &a).col("l", &l).build()?;
    /// let x = Terms::new().numeric("l");
    /// let stage = StageTerms::new("a", x.clone(), x.clone(), x);
    /// let fit = GEstimation::new(vec![stage]).outcome("y").fit(&data)?;
    /// assert!((fit.stages()[0].blip()[0] - 0.5).abs() < 0.2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct GEstimation {
        required {
            /// The stages in time order.
            stages / get_stages: Vec<StageTerms> as list, r "blip.mod";
        }
        optional {
            /// The scale of the blip function, linear by default.
            scale / get_scale: BlipScale = BlipScale::Linear, r _;
            /// What the variance takes into account: the estimation of the
            /// treatment models and of the later stages by default, or the
            /// treatment models taken as known, as `DTRreg`.
            variance / get_variance: WeightVariance = WeightVariance::Estimated, r "var.estim";
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r _;
            /// What the treatment and association models accept of a fit
            /// they flag: non-convergence and separation are refused unless
            /// accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r "missing";
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome after the last stage: a number, or
            /// a bool or 0 and 1.
            outcome / get_outcome: String as into, r "outcome";
            /// The terms of the association model of [`BlipScale::Logit`],
            /// a logistic regression of the outcome on the treatment and the
            /// history with an intercept; refused with another scale.
            association / get_association: Terms as into, r _;
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters.
            cluster / get_cluster: String as into, r _;
        }
    }
}

/// The designs of one stage read from a table.
struct BoundStage<'t> {
    treatment: epistat_core::Col<'t, f64>,
    propensity: Design,
    blip: Design,
    treatment_free: Design,
}

impl GEstimation {
    /// The estimate from `data`, the roles read from the columns the
    /// specification names and the designs built from its terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read and a null unless
    /// [`Missing::DropRows`] is set; [`Error::Linalg`] for a design that
    /// cannot be built; [`Error::Unsupported`] for frequency weights; and
    /// the errors of [`fit_data`](Self::fit_data).
    pub fn fit(&self, data: &Table<'_>) -> core::result::Result<Gest, FitError<Gest, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<Gest, FitError<Gest, Error>> {
        let outcome = required("outcome", self.outcome.as_deref())?;
        let mut roles = vec![Some(outcome), self.cluster.as_deref()];
        roles.extend(self.stages.iter().map(|s| Some(s.treatment.as_str())));
        let mut terms: Vec<&Terms> = self
            .stages
            .iter()
            .flat_map(|s| [&s.propensity, &s.blip, &s.treatment_free])
            .collect();
        terms.extend(self.association.as_ref());
        let read = columns(&roles, self.weights.as_ref(), &terms);
        let kept = Kept::of(data, &read, self.missing, counts)?;
        let table = kept.table(data);
        let y = outcome_column(table, outcome)?;
        let bound = self
            .stages
            .iter()
            .map(|s| -> Result<BoundStage<'_>> {
                Ok(BoundStage {
                    treatment: outcome_column(table, &s.treatment)?,
                    propensity: design(
                        table,
                        &s.propensity,
                        Intercept::Included,
                        Model::Propensity,
                    )?,
                    blip: design(table, &s.blip, Intercept::Included, Model::Outcome)?,
                    treatment_free: design(
                        table,
                        &s.treatment_free,
                        Intercept::Included,
                        Model::Outcome,
                    )?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let association = self
            .association
            .as_ref()
            .map(|t| design(table, t, Intercept::Included, Model::Outcome))
            .transpose()?;
        let weights = WeightRole::read(table, self.weights.as_ref(), kept.counts(counts))?;
        let clusters = crate::bind::clusters(table, self.cluster.as_deref(), self.cluster_order)?;
        let stages: Vec<GestStage<'_>> = bound
            .iter()
            .map(|s| GestStage {
                treatment: s.treatment.values(),
                propensity: s.propensity.x(),
                blip: s.blip.x(),
                treatment_free: s.treatment_free.x(),
            })
            .collect();
        let input = GestInput {
            outcome: y.values(),
            stages: &stages,
            weight: weights.case_weights()?,
            cluster: clusters.as_ref().map(|c| c.codes().values()),
            association: association.as_ref().map(Design::x),
        };
        let mut fit = self.fit_data(&input)?;
        fit.names = Some(
            bound
                .iter()
                .enumerate()
                .flat_map(|(k, s)| {
                    s.blip
                        .names()
                        .iter()
                        .map(move |n| format!("stage{}.{n}", k + 1))
                })
                .collect(),
        );
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The estimate on the designs of `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles and terms are not
    /// read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons or stages and a value that is not finite;
    /// [`Error::Invalid`] for a treatment that is not 0 and 1 and a
    /// treatment model without an intercept; [`Error::Separation`] for a
    /// fitted probability numerically 0 or 1; [`Error::Singular`] for a
    /// stage whose estimating equations are singular; [`Error::Aliased`],
    /// [`Error::SearchFailed`] and [`Error::Fit`] for a treatment model that
    /// has an aliased column, does not converge or does not fit, and the
    /// same for the association model of the logit blip; [`Error::Invalid`]
    /// for an outcome or a number of stages the scale does not take and an
    /// association model missing with the logit blip or given with another;
    /// [`Error::SearchFailed`] for a stage of a log or logit blip whose
    /// Newton iteration does not converge.
    pub fn fit_data(
        &self,
        input: &GestInput<'_>,
    ) -> core::result::Result<Gest, FitError<Gest, Error>> {
        let opts = GestOptions {
            variance: self.variance,
            scale: self.scale,
            level: self.level,
            policy: self.nuisance_policy,
        };
        let mut fit = g_estimation(input, &opts)?;
        fit.diagnostics = Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy));
        fit.spec = Some(self.clone());
        Ok(fit)
    }
}

impl Estimator for GEstimation {
    type Fit = Gest;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> core::result::Result<Gest, FitError<Gest, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<Gest, FitError<Gest, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl Gest {
    /// The specification of the fit, `None` for a fit through the engine
    /// alone.
    #[must_use]
    pub fn spec(&self) -> Option<&GEstimation> {
        self.spec.as_ref()
    }

    /// The rows of the table the fit used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}
