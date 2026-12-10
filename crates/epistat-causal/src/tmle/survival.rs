//! Targeted maximum likelihood estimation of the risk by a time with right
//! censoring, in discrete time.
//!
//! # Algorithm
//!
//! Follow-up is in intervals $1, 2, \dots$. A person is observed through
//! interval $T$ and has the event in it or is censored after it. With
//! treatment $a$, covariates $x$, the event hazard $\lambda_k(a, x)$ (the
//! probability of the event in interval $k$ given no event before it and no
//! censoring before it), the censoring hazard $c_k(a, x)$ (the probability of
//! censoring after interval $k$ given no event up to and in it), the
//! propensity $g(x)$ with $g_1 = g$ and $g_0 = 1 - g$, and the horizon $t$:
//!
//! $$
//! \begin{aligned}
//! S(k \mid a, x) &= \textstyle\prod_{j \le k} (1 - \lambda_j(a, x)) \cr
//! G(k \mid a, x) &= \textstyle\prod_{j \le k} (1 - c_j(a, x)), \qquad G(0) = 1 \cr
//! H_k(a, x) &= -\frac{S(t \mid a, x)}{S(k \mid a, x) \max\bigl(g_a(x) G(k - 1 \mid a, x), b\bigr)}
//! \end{aligned}
//! $$
//!
//! for $k \le t$, with $b$ the bound of [`TmleSurvival::propensity_rule`]. The
//! efficient influence function of the survival
//! $S_a(t) = \mathbb{E}[S(t \mid a, X)]$ is
//!
//! $$
//! D_a = \mathbf{1}(A = a) \sum_{k \le \min(T, t)} H_k(a, X) \bigl(dN_k - \lambda_k(a, X)\bigr) + S(t \mid a, X) - S_a(t)
//! $$
//!
//! with $dN_k$ the event indicator of interval $k$ (Moore and van der Laan
//! 2009). For each arm, the hazards up to $t$ are moved by
//!
//! $$
//! \operatorname{logit} \lambda^\ast_k(a, x) = \operatorname{logit} \lambda_k(a, x) + \epsilon H_k(a, x)
//! $$
//!
//! with $\epsilon$ the coefficient of a logistic regression of $dN_k$ on $H_k$
//! with offset $\operatorname{logit} \lambda_k$, without intercept and with the
//! case weights, over the person-intervals at risk ($A = a$,
//! $k \le \min(T, t)$). Since $H$ depends on the hazards after $k$, this is
//! repeated, each time with $H$ from the moved hazards, until the mean of the
//! first term of $D_a$ is at most $\mathrm{se}_ a / (\sqrt{n} \log n)$, with
//! $\mathrm{se}_ a$ its standard error below. The risk is the plug-in
//! $F_a(t) = 1 - \sum w S^\ast(t \mid a, x) / \sum w$, which lies in
//! $[0, 1]$, with the influence $-n w D_a / \sum w$ per person on the per-unit
//! scale.
//!
//! Each round's logistic fit is checked to solve its score equation: the
//! mean score $\sum w H_k (dN_k - \lambda^\ast_k) / \sum w$ over the
//! person-intervals at risk is at most the stopping rule's
//! $\mathrm{se}_ a / (\sqrt{n} \log n)$, or the rounding bound
//! $m \epsilon_{\text{mach}} \sum \lvert w H_k (dN_k - \lambda^\ast_k) \rvert / \sum w$
//! of its sum of $m$ terms where that is larger. Where the fit does not
//! converge or its score is above that, the round's coefficient is the
//! bracketed root of the equation, as for the effect in the population in
//! [`crate::tmle`], counted in [`SurvivalTmle::fluctuation_roots`].
//!
//! The arms are targeted separately, each with its own $\epsilon$. Without
//! censoring and with $t = 1$ the estimator is the targeted estimator of the
//! effect in the population of [`crate::tmle`] on a binary outcome, when no
//! prediction is at its outcome bound.
//!
//! # Variance
//!
//! From [`SurvivalTmle::influence`]: the influences of a cluster summed first
//! and centred, every person its own cluster when there are none. The rule is
//! `survtmle`'s without clusters, `ClusterRule::NoSmallSample`, whose variance
//! is $\mathrm{IC}^\top \mathrm{IC} / n^2$ with the $n$ divisor (survtmle 1.1.1,
//! the last version on CRAN, has no clusters), and `ClusterRule::SmallSample`,
//! the factor $G / (G - 1)$ for $G$ clusters, with them, as in
//! [`crate::aipw`]. The difference and the ratio
//! $r = F_1(t) / F_0(t)$ of the risks have the influences
//! $\mathrm{IF}_ 1 - \mathrm{IF}_ 0$ and
//! $(\mathrm{IF}_ 1 - r \thinspace \mathrm{IF}_ 0) / F_0(t)$. The
//! $\mathrm{se}_ a$ of the stopping rule is the same standard error of the
//! arm's risk at the current hazards. With fewer than two clusters, where the
//! clustered standard errors are undefined and reported as `None`, as in the
//! other estimators of the crate, the stopping rule takes each person as a
//! cluster, as survtmle does.
//!
//! [`SurvivalTmle::initial`] is the plug-in risk of each arm from the given
//! hazards, before targeting.
//!
//! # Edge cases
//!
//! An event hazard of 0 or 1 or outside the open interval up to the horizon, a
//! censoring hazard outside `[0, 1)` before it, a propensity outside `(0, 1)`, a
//! follow-up of 0 intervals, an arm without persons of positive weight, a
//! round whose score equation has no finite root, a targeted hazard that is 1
//! in floating point, and targeting that has not met its rule after
//! [`TmleSurvival::max_iterations`] rounds are errors. A targeted hazard of
//! 1 has a survival of 0 after it, where the clever covariate is 0 / 0; it
//! comes from clever covariates in the thousands, under poor overlap without a
//! [`TmleSurvival::propensity_rule`]. The ratio is `None` when the risk of
//! the controls is 0.
//!
//! # Fitting the models
//!
//! [`TmleSurvival::fit_data`] fits the three models and passes their predictions to
//! [`TmleSurvival::fit_predictions`]. With $T_i$ the last interval of person
//! $i$ and $K$ the largest $T_i$, the event model
//!
//! $$
//! \operatorname{logit} \lambda_k = x_e(i, k, A_i)^\top b
//! $$
//!
//! is fitted on the intervals $k \le T_i$, with the response 1 in $k = T_i$
//! when the person has the event; the censoring model
//!
//! $$
//! \operatorname{logit} c_k = x_c(i, k, A_i)^\top d
//! $$
//!
//! on the intervals $k \le T_i$ without the event and $k \lt K$, with the
//! response 1 in $k = T_i$; and the treatment model
//! $\operatorname{logit} g = z_i^\top a$ on the persons,
//! all with the case weights rescaled to mean 1, as `glm` fits them. Censoring
//! after the last interval $K$ is the end of follow-up and is not modelled.
//! The predictions are $\lambda_k(a, x)$ and $c_k(a, x)$ from the designs with
//! the treatment set to $a$, for $k$ up to the horizon. The variance treats the fitted models as
//! the predictions of [`TmleSurvival::fit_predictions`] do, through the efficient influence
//! function, which is valid when the models are fitted on the same data and
//! the hazard model is correct or the propensity and censoring models are.
//!
//! # References
//!
//! 1. Moore KL, van der Laan MJ. Application of time-to-event methods in the
//!    assessment of safety in clinical trials. In: Peace KE, editor. Design and
//!    analysis of clinical trials with time-to-event endpoints. Boca Raton:
//!    Chapman and Hall/CRC; 2009. p. 455-82.
//! 2. Stitelman OM, De Gruttola V, van der Laan MJ. A general implementation of
//!    TMLE for longitudinal data applied to causal inference in survival analysis.
//!    Int J Biostat. 2012;8(1):Article 1.
//! 3. Benkeser D, Carone M, Gilbert PB. Improved estimation of the cumulative
//!    incidence of rare outcomes. Stat Med. 2018;37(2):280-93.

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Contrast, Diagnostics, Estimator, FitError, FitPolicy,
    Fitted, Glance, Level, Matrix, Missing, Role, Table, Weights,
};
use epistat_glm::{Family, Glm, Link};
use epistat_inference::{ClusterRule, Clusters, Influence, InfluenceScale, Keys};
use epistat_linalg::design::{Intercept, Terms};
use epistat_linalg::{Mat, MatRef};

use super::fluctuation::{self, Logistic};
use super::{PlugIn, expits, fluctuation_coefficient, logits};
use epistat_core::PropensityRule;
use epistat_core::{InputError, check};

use crate::error::{Error, Model, Result, domain, domain_at, empty};
use crate::shared::{
    case_weights, check_arms, check_design, check_finite, check_len, clusters, compensated,
    contrast, fit_glm, glm_data, influence, row_keys, rule, step_policy,
};
use epistat_kernels::math;

/// The data and the predictions of [`TmleSurvival::fit_predictions`]. Column $k - 1$ of a
/// matrix of predictions is interval $k$; columns after those used are ignored.
#[derive(Debug, Clone, Copy)]
pub struct SurvivalInput<'a> {
    /// The last interval in which each person was observed, at least 1.
    pub time: &'a [usize],
    /// Whether the person had the event in that interval; otherwise the person
    /// was censored after it.
    pub event: &'a [bool],
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The event hazard of each person and interval had the person been treated,
    /// with at least `horizon` columns.
    pub hazard1: MatRef<'a, f64>,
    /// The event hazard had the person not been treated.
    pub hazard0: MatRef<'a, f64>,
    /// The censoring hazard of each person and interval had the person been
    /// treated, with at least `horizon - 1` columns.
    pub censoring1: MatRef<'a, f64>,
    /// The censoring hazard had the person not been treated.
    pub censoring0: MatRef<'a, f64>,
    /// `P(A = 1 | X)` of each person.
    pub propensity: &'a [f64],
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, each person a cluster when `None`.
    pub cluster: Option<&'a [u32]>,
}

/// What the survival estimator does besides the data, as the specification
/// gives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct SurvivalOptions {
    /// The interval `t` by whose end the risk is estimated, at least 1.
    pub horizon_index: usize,
    /// The level of the confidence limits, by default 95%.
    pub level: Level,
    /// The lower bound $b$ of $g_a G(k - 1)$. The default is none.
    pub propensity_rule: PropensityRule,
    /// The largest number of targeting rounds of each arm. The default is 50.
    pub max_iterations: usize,
    /// What the hazard and propensity models accept of a fit they flag.
    pub policy: FitPolicy,
}

/// The result of [`TmleSurvival::fit_predictions`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SurvivalTmle {
    contrast: Contrast,
    initial: PlugIn,
    influence: Influence,
    iterations: [usize; 2],
    epsilon: [Vec<f64>; 2],
    fluctuation_roots: [usize; 2],
    score: [f64; 2],
    propensity_bound: Option<f64>,
    n_trimmed: usize,
}

impl SurvivalTmle {
    /// The plug-in risks from the given hazards, before targeting.
    #[must_use]
    pub const fn initial(&self) -> &PlugIn {
        &self.initial
    }

    /// The influence functions of the risk of the treated (column 0) and of
    /// the controls (column 1) per person on the per-unit scale, keyed by
    /// row, with the rule of the standard errors: `NoSmallSample` without
    /// clusters, `SmallSample` with them. Their `variance` with the clusters
    /// `Clusters::per_row(cluster)` (or none) reproduces the standard errors.
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }

    /// The targeting rounds of the treated and of the control arm.
    #[must_use]
    pub const fn iterations(&self) -> &[usize; 2] {
        &self.iterations
    }

    /// The fluctuation coefficients of the rounds of the two arms.
    #[must_use]
    pub const fn epsilon(&self) -> &[Vec<f64>; 2] {
        &self.epsilon
    }

    /// The rounds of each arm whose coefficient is the bracketed root of the
    /// round's score equation, taken where the logistic fit did not converge
    /// or left a score above the tolerance of the module documentation.
    #[must_use]
    pub const fn fluctuation_roots(&self) -> &[usize; 2] {
        &self.fluctuation_roots
    }

    /// The mean of the first term of the influence function of each risk at the
    /// end, which targeting brings below $\mathrm{se} / (\sqrt{n} \log n)$.
    #[must_use]
    pub const fn score(&self) -> &[f64; 2] {
        &self.score
    }

    /// The bound `b`, `None` when there is none.
    #[must_use]
    pub const fn propensity_bound(&self) -> Option<f64> {
        self.propensity_bound
    }

    /// The number of persons whose $g_a G(k - 1)$ was below the bound for an arm
    /// and an interval up to the horizon.
    #[must_use]
    pub const fn n_trimmed(&self) -> usize {
        self.n_trimmed
    }
}

struct Arm {
    risk: f64,
    initial: f64,
    influence: Vec<f64>,
    iterations: usize,
    epsilon: Vec<f64>,
    roots: usize,
    score: f64,
}

struct Common<'a> {
    input: &'a SurvivalInput<'a>,
    w: Vec<f64>,
    total: f64,
    horizon: usize,
    bound: f64,
    max_iterations: usize,
    rows: Vec<u32>,
    clusters: Option<Clusters>,
    rule: ClusterRule,
}

fn target_arm(c: &Common<'_>, treated: bool) -> Result<Arm> {
    let input = c.input;
    let n = c.w.len();
    let t = c.horizon;
    let (hazard, censoring) = if treated {
        (input.hazard1, input.censoring1)
    } else {
        (input.hazard0, input.censoring0)
    };
    let mut lam: Vec<f64> = (0..n * t).map(|ik| hazard[(ik / t, ik % t)]).collect();
    let mut den = vec![0.0; n * t];
    for i in 0..n {
        let ga = if treated {
            input.propensity[i]
        } else {
            1.0 - input.propensity[i]
        };
        let mut g = 1.0;
        for k in 0..t {
            if k > 0 {
                g *= 1.0 - censoring[(i, k - 1)];
            }
            den[i * t + k] = (ga * g).max(c.bound);
        }
    }
    // The person-intervals at risk in this arm, and their event indicators.
    let mut rows = Vec::new();
    let mut dn = Vec::new();
    for i in 0..n {
        if input.treatment[i] == treated && c.w[i] > 0.0 {
            for k in 0..t.min(input.time[i]) {
                rows.push(i * t + k);
                dn.push(f64::from(u8::from(
                    input.event[i] && input.time[i] == k + 1,
                )));
            }
        }
    }
    let rule = (n as f64).sqrt() * math::ln(n as f64);
    let mut epsilon = Vec::new();
    let mut roots = 0;
    let mut initial = None;
    loop {
        let mut s = vec![0.0; n * t];
        for i in 0..n {
            let mut acc = 1.0;
            for k in 0..t {
                acc *= 1.0 - lam[i * t + k];
                s[i * t + k] = acc;
            }
        }
        let h: Vec<f64> = (0..n * t)
            .map(|ik| -s[(ik / t) * t + t - 1] / (s[ik] * den[ik]))
            .collect();
        let mut first = vec![0.0; n];
        for (r, &ik) in rows.iter().enumerate() {
            first[ik / t] += h[ik] * (dn[r] - lam[ik]);
        }
        let psi = compensated((0..n).map(|i| c.w[i] * s[i * t + t - 1])) / c.total;
        let risk = 1.0 - psi;
        let initial = *initial.get_or_insert(risk);
        let influence: Vec<f64> = (0..n)
            .map(|i| c.w[i] * (first[i] + s[i * t + t - 1] - psi) / c.total)
            .collect();
        let variance = |rule, clusters: Option<&Clusters>| {
            Influence::from_values(
                influence.clone(),
                Keys::Rows(c.rows.clone()),
                1,
                InfluenceScale::Dfbeta,
                rule,
            )
            .and_then(|f| f.variance(clusters))
            .map(|v| v.get(0, 0))
            .map_err(Error::from)
        };
        // With fewer than two clusters the clustered variance is undefined and
        // the stopping rule takes each person as a cluster, as survtmle does.
        let variance = match variance(c.rule, c.clusters.as_ref())? {
            Some(v) => v,
            None => variance(ClusterRule::NoSmallSample, None)?.unwrap_or(0.0),
        };
        let se = variance.max(0.0).sqrt();
        let score = compensated((0..n).map(|i| c.w[i] * first[i])) / c.total;
        if score.abs() <= se / rule {
            return Ok(Arm {
                risk,
                initial,
                influence: influence.iter().map(|x| -x).collect(),
                iterations: epsilon.len(),
                epsilon,
                roots,
                score: -score,
            });
        }
        if epsilon.len() == c.max_iterations {
            return Err(Error::SearchFailed {
                model: Model::Fluctuation,
                iterations: Some(c.max_iterations),
            });
        }
        let design = Mat::from_fn(rows.len(), 1, |r, _| h[rows[r]]);
        let offset = logits(rows.iter().map(|&ik| lam[ik]));
        let weights: Vec<f64> = rows.iter().map(|&ik| c.w[ik / t]).collect();
        let what = Model::Fluctuation;
        let fit = Glm::new(Family::Binomial, Link::Logit)
            .policy(step_policy())
            .fit_data(&glm_data(
                design.as_ref(),
                &dn,
                Some(&weights),
                Some(&offset),
                what,
            )?)
            .ok()
            .filter(epistat_glm::GlmFit::converged);
        let fitted = fit.as_ref().and_then(|fit| {
            fluctuation_coefficient(
                fit,
                0,
                rows.iter().map(|&ik| h[ik]),
                weights.iter().copied(),
                what,
            )
            .ok()
        });
        let covariate: Vec<f64> = rows.iter().map(|&ik| h[ik]).collect();
        let round = Logistic {
            weight: &weights,
            covariate: &covariate,
            offset: &offset,
            response: &dn,
        };
        // The round's equation is solved when its mean score is within the
        // stopping rule's tolerance, or within the rounding of its sum.
        let mut buffer = Vec::with_capacity(rows.len());
        let mut solves = |e: f64| {
            let (value, rounding) = round.score(e, &mut buffer);
            value.is_finite() && value.abs() <= (se / rule * c.total).max(rounding)
        };
        let e = match fitted {
            Some(e) if solves(e) => e,
            _ => {
                let (e, _) = fluctuation::root(&round, what)?;
                if !solves(e) {
                    return Err(Error::SearchFailed {
                        model: what,
                        iterations: None,
                    });
                }
                roots += 1;
                e
            }
        };
        let moved = logits(lam.iter().copied())
            .iter()
            .zip(&h)
            .map(|(l, &hk)| l + e * hk)
            .collect();
        lam.copy_from_slice(&expits(moved));
        if lam.iter().any(|&l| l.is_nan() || l >= 1.0) {
            return Err(Error::Infeasible {
                model: what,
                why: "a targeted hazard is 1 in floating point, as under poor overlap; bound the propensity",
            });
        }
        epsilon.push(e);
    }
}

fn check_matrix(
    name: &'static str,
    m: MatRef<'_, f64>,
    n: usize,
    columns: usize,
    valid: impl Fn(f64) -> bool,
) -> Result<()> {
    check::same_length(name, n, m.nrows())?;
    if m.ncols() < columns {
        return Err(Error::invalid(
            name,
            "has fewer columns than the intervals of the horizon",
        ));
    }
    for i in 0..n {
        for k in 0..columns {
            let value = m[(i, k)];
            if !value.is_finite() {
                return Err(InputError::NotFinite {
                    what: name,
                    row: i,
                    column: Some(k),
                }
                .into());
            }
            if !valid(value) {
                return Err(domain_at(name, value, "the range of the prediction", i));
            }
        }
    }
    Ok(())
}

/// The targeted estimator of the risk by the end of interval
/// `horizon` in each arm, on given predictions of the event
/// and censoring hazards and of the propensity, with the variance of the
/// efficient influence function.
///
/// # Errors
///
/// [`Error::Input`] for inputs of different lengths, no persons, a horizon of 0,
/// a follow-up of 0 intervals, predictions outside their ranges (see the module
/// documentation), a negative or non-finite weight and options outside their
/// ranges; [`Error::Invalid`] for an arm without persons of positive weight
/// and predictions with fewer columns than the horizon;
/// [`Error::Infeasible`] for a round whose score equation has no finite root
/// and a targeted hazard of 1; [`Error::SearchFailed`] for targeting that does
/// not meet its rule.
pub(crate) fn tmle_survival(
    input: &SurvivalInput<'_>,
    opts: &SurvivalOptions,
) -> Result<SurvivalTmle> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    let t = opts.horizon_index;
    if t == 0 {
        return Err(domain("horizon_index", 0.0, "at least 1"));
    }
    check_len("time", input.time.len(), n)?;
    check_len("event", input.event.len(), n)?;
    check_len("propensity", input.propensity.len(), n)?;
    let raw = case_weights("weight", input.weight, n)?;
    if let Some(c) = input.cluster {
        check_len("cluster", c.len(), n)?;
    }
    if let Some(i) = input.time.iter().position(|&k| k == 0) {
        return Err(domain_at("time", 0.0, "at least 1 interval", i));
    }
    let open = |x: f64| x > 0.0 && x < 1.0;
    check_matrix("hazard1", input.hazard1, n, t, open)?;
    check_matrix("hazard0", input.hazard0, n, t, open)?;
    let censoring = |x: f64| (0.0..1.0).contains(&x);
    check_matrix("censoring1", input.censoring1, n, t - 1, censoring)?;
    check_matrix("censoring0", input.censoring0, n, t - 1, censoring)?;
    check_finite("propensity", input.propensity)?;
    if let Some(i) = input.propensity.iter().position(|&p| !open(p)) {
        return Err(domain_at("propensity", input.propensity[i], "(0, 1)", i));
    }
    check_arms(&raw, input.treatment)?;
    let bound = match opts.propensity_rule {
        PropensityRule::None => 0.0,
        PropensityRule::Truncate { lower, upper } => {
            let bounds = crate::tmle::at_bounds(lower, upper)?;
            let (lower, upper) = (bounds.lower(), bounds.upper());
            if (1.0 - lower).to_bits() != upper.to_bits() {
                return Err(Error::invalid(
                    "propensity_rule",
                    "the survival estimator bounds g G and (1 - g) G by one value; give bounds symmetric about 1/2",
                ));
            }
            lower
        }
        PropensityRule::Trim { .. } => {
            return Err(Error::Unsupported {
                what: "trimming the propensity; truncate it instead",
            });
        }
    };
    if !(0.0..0.5).contains(&bound) {
        return Err(domain("propensity_rule", bound, "[0, 0.5)"));
    }
    let sum = compensated(raw.iter().copied());
    let w: Vec<f64> = raw.iter().map(|&x| x / sum * n as f64).collect();
    let common = Common {
        input,
        total: compensated(w.iter().copied()),
        w,
        horizon: t,
        bound,
        max_iterations: opts.max_iterations,
        rows: row_keys(0..n)?,
        clusters: clusters(input.cluster, n)?,
        rule: rule(input.cluster.is_some()),
    };
    let n_trimmed = (0..n)
        .filter(|&i| {
            [
                (input.propensity[i], input.censoring1),
                (1.0 - input.propensity[i], input.censoring0),
            ]
            .iter()
            .any(|&(ga, cens)| {
                let mut g = ga;
                (0..t).any(|k| {
                    if k > 0 {
                        g *= 1.0 - cens[(i, k - 1)];
                    }
                    g < bound
                })
            })
        })
        .count();
    let one = target_arm(&common, true)?;
    let zero = target_arm(&common, false)?;
    let influence = influence([&one.influence, &zero.influence], common.rows, common.rule)?;
    let contrast = contrast(
        [one.risk, zero.risk],
        &influence,
        common.clusters.as_ref(),
        opts.level,
    )?;
    Ok(SurvivalTmle {
        contrast,
        initial: PlugIn::new(one.initial, zero.initial),
        influence,
        iterations: [one.iterations, zero.iterations],
        epsilon: [one.epsilon, zero.epsilon],
        fluctuation_roots: [one.roots, zero.roots],
        score: [one.score, zero.score],
        propensity_bound: (bound > 0.0).then_some(bound),
        n_trimmed,
    })
}

/// The design of a model of a hazard in discrete time, formed for a person and
/// an interval when it is needed.
#[derive(Clone, Copy)]
pub struct IntervalDesign<'a> {
    /// The number of columns, with the intercept.
    pub columns: usize,
    /// Writes into `out` the design of person `i` in interval `k` (from 1)
    /// had the person been treated (`treated`) or not.
    pub fill: &'a IntervalFill<'a>,
}

/// The function of an [`IntervalDesign`]: person, interval, treated, output.
pub type IntervalFill<'a> = dyn Fn(usize, usize, bool, &mut [f64]) + Sync + 'a;

impl std::fmt::Debug for IntervalDesign<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntervalDesign")
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

/// The data and the models of [`TmleSurvival::fit_data`].
#[derive(Debug, Clone, Copy)]
pub struct SurvivalGlmInput<'a> {
    /// The last interval in which each person was observed, at least 1.
    pub time: &'a [usize],
    /// Whether the person had the event in that interval; otherwise the person
    /// was censored after it.
    pub event: &'a [bool],
    /// Whether each person is treated.
    pub treatment: &'a [bool],
    /// The design of the logistic model of the event hazard.
    pub hazard: IntervalDesign<'a>,
    /// The design of the logistic model of the censoring hazard, `None` when
    /// no one is censored before the last interval, which makes every
    /// censoring hazard 0.
    pub censoring: Option<IntervalDesign<'a>>,
    /// The design of the logistic model of the treatment, one row per person,
    /// with an intercept.
    pub propensity: MatRef<'a, f64>,
    /// Case weights, 1 for each person when `None`; a person of weight 0
    /// leaves the estimate.
    pub weight: Option<CaseWeights<'a>>,
    /// The cluster of each person, each person a cluster when `None`.
    pub cluster: Option<&'a [u32]>,
}

/// The result of [`TmleSurvival`]: the estimator and the fitted models with
/// their predictions.
///
/// It has no [`Tidy`](epistat_core::Tidy) table: the hazard and propensity
/// models are nuisance fits whose covariances the estimator does not keep,
/// and the risks and their contrast are in [`SurvivalTmleGlm::tmle`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct SurvivalTmleGlm {
    tmle: SurvivalTmle,
    hazard_coefficients: Vec<f64>,
    censoring_coefficients: Vec<f64>,
    propensity_coefficients: Vec<f64>,
    hazard1: Matrix,
    hazard0: Matrix,
    censoring1: Matrix,
    censoring0: Matrix,
    propensity: Vec<f64>,
    diagnostics: Diagnostics,
    rows: Option<Vec<usize>>,
    spec: Option<TmleSurvival>,
}

impl SurvivalTmleGlm {
    /// The targeted estimator on the predictions.
    #[must_use]
    pub const fn tmle(&self) -> &SurvivalTmle {
        &self.tmle
    }

    /// The coefficients of the event hazard model.
    #[must_use]
    pub fn hazard_coefficients(&self) -> &[f64] {
        &self.hazard_coefficients
    }

    /// The coefficients of the censoring hazard model, empty without one.
    #[must_use]
    pub fn censoring_coefficients(&self) -> &[f64] {
        &self.censoring_coefficients
    }

    /// The coefficients of the propensity model.
    #[must_use]
    pub fn propensity_coefficients(&self) -> &[f64] {
        &self.propensity_coefficients
    }

    /// The event hazard of each person (rows) and interval up to the horizon
    /// (columns) had the person been treated.
    #[must_use]
    pub const fn hazard1(&self) -> &Matrix {
        &self.hazard1
    }

    /// The same had the person not been treated.
    #[must_use]
    pub const fn hazard0(&self) -> &Matrix {
        &self.hazard0
    }

    /// The censoring hazard of each person and interval before the horizon had
    /// the person been treated, at least one column.
    #[must_use]
    pub const fn censoring1(&self) -> &Matrix {
        &self.censoring1
    }

    /// The same had the person not been treated.
    #[must_use]
    pub const fn censoring0(&self) -> &Matrix {
        &self.censoring0
    }

    /// The fitted propensity of each person.
    #[must_use]
    pub fn propensity(&self) -> &[f64] {
        &self.propensity
    }
}

fn fit_logistic(
    x: MatRef<'_, f64>,
    y: &[f64],
    w: &[f64],
    model: Model,
    policy: FitPolicy,
) -> Result<Vec<f64>> {
    let glm = Glm::new(Family::Binomial, Link::Logit).policy(policy);
    Ok(fit_glm(&glm, &glm_data(x, y, Some(w), None, model)?, model)?.1)
}

/// The person-intervals of a hazard model as a design, a response and weights.
fn intervals(
    design: IntervalDesign<'_>,
    rows: &[(usize, usize, bool)],
    treatment: &[bool],
    w: &[f64],
    what: &'static str,
) -> Result<(Mat<f64>, Vec<f64>, Vec<f64>)> {
    if design.columns == 0 {
        return Err(empty(what));
    }
    let mut x = Mat::<f64>::zeros(rows.len(), design.columns);
    let mut values = vec![0.0; design.columns];
    for (r, &(i, k, _)) in rows.iter().enumerate() {
        (design.fill)(i, k, treatment[i], &mut values);
        for (j, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(InputError::NotFinite {
                    what,
                    row: i,
                    column: Some(j),
                }
                .into());
            }
            x[(r, j)] = v;
        }
    }
    let y = rows
        .iter()
        .map(|&(_, _, y)| f64::from(u8::from(y)))
        .collect();
    let weight = rows.iter().map(|&(i, _, _)| w[i]).collect();
    Ok((x, y, weight))
}

/// The predictions of a hazard model with coefficients `b` for every person
/// and the intervals `1..=columns` under treatment `treated`.
fn predictions(
    design: IntervalDesign<'_>,
    b: &[f64],
    n: usize,
    columns: usize,
    treated: bool,
) -> Mat<f64> {
    let mut values = vec![0.0; design.columns];
    let mut eta = vec![0.0; n * columns];
    for i in 0..n {
        for k in 0..columns {
            (design.fill)(i, k + 1, treated, &mut values);
            eta[k * n + i] = values.iter().zip(b).map(|(x, c)| x * c).sum();
        }
    }
    let p = expits(eta);
    Mat::from_fn(n, columns, |i, k| p[k * n + i])
}

/// [`TmleSurvival::fit_predictions`] with the event and censoring hazards and the propensity
/// from logistic models fitted to the data (see the module documentation), as
/// [`crate::tmle::Tmle::fit`] does for a binary outcome.
///
/// # Errors
///
/// The errors of [`TmleSurvival::fit_predictions`]; [`Error::Input`] for inputs of different
/// lengths and a design without columns or with a value that is not finite;
/// [`Error::Invalid`] for a person censored before the last interval without
/// a censoring model; [`Error::Aliased`] for a model that has an aliased
/// column and [`Error::SearchFailed`] for a model that does not converge.
pub(crate) fn tmle_survival_glm(
    input: &SurvivalGlmInput<'_>,
    opts: &SurvivalOptions,
) -> Result<SurvivalTmleGlm> {
    let n = input.treatment.len();
    if n == 0 {
        return Err(empty("treatment"));
    }
    check_len("time", input.time.len(), n)?;
    check_len("event", input.event.len(), n)?;
    let raw = case_weights("weight", input.weight, n)?;
    check_design("propensity design", input.propensity, n)?;
    if let Some(i) = input.time.iter().position(|&k| k == 0) {
        return Err(domain_at("time", 0.0, "at least 1 interval", i));
    }
    // The fits take the weights rescaled to mean 1, as the estimator does:
    // the coefficients do not depend on the scale, but the stopping rule of
    // IRLS, a relative change of the deviance with 0.1 added, does.
    let sum = compensated(raw.iter().copied());
    let w: Vec<f64> = raw.iter().map(|&x| x / sum * n as f64).collect();
    let last = input.time.iter().copied().max().unwrap_or(0);
    let t = opts.horizon_index;
    let mut event_rows = Vec::new();
    let mut censoring_rows = Vec::new();
    for i in 0..n {
        let end = input.time[i];
        for k in 1..=end {
            let at_end = k == end;
            event_rows.push((i, k, at_end && input.event[i]));
            if !(at_end && input.event[i]) && k < last {
                censoring_rows.push((i, k, at_end));
            }
        }
    }
    let (x, y, wr) = intervals(
        input.hazard,
        &event_rows,
        input.treatment,
        &w,
        "hazard design",
    )?;
    let hazard_coefficients = fit_logistic(x.as_ref(), &y, &wr, Model::Hazard, opts.policy)?;
    drop(x);
    let cens_columns = t.saturating_sub(1).max(1);
    let (censoring_coefficients, censoring1, censoring0) = if let Some(design) = input.censoring {
        let (x, y, wr) = intervals(
            design,
            &censoring_rows,
            input.treatment,
            &w,
            "censoring design",
        )?;
        let d = fit_logistic(x.as_ref(), &y, &wr, Model::Censoring, opts.policy)?;
        let c1 = predictions(design, &d, n, cens_columns, true);
        let c0 = predictions(design, &d, n, cens_columns, false);
        (d, c1, c0)
    } else {
        if let Some(&(i, _, _)) = censoring_rows.iter().find(|r| r.2) {
            return Err(Error::invalid_at(
                "person",
                i,
                "is censored before the last interval; give a censoring model",
            ));
        }
        let zero = Mat::<f64>::zeros(n, cens_columns);
        (Vec::new(), zero.clone(), zero)
    };
    let a: Vec<f64> = input
        .treatment
        .iter()
        .map(|&b| f64::from(u8::from(b)))
        .collect();
    let propensity_coefficients =
        fit_logistic(input.propensity, &a, &w, Model::Propensity, opts.policy)?;
    let z = input.propensity;
    let propensity = expits(
        (0..n)
            .map(|i| {
                (0..z.ncols())
                    .map(|j| z[(i, j)] * propensity_coefficients[j])
                    .sum()
            })
            .collect(),
    );
    let columns = t.max(1);
    let hazard1 = predictions(input.hazard, &hazard_coefficients, n, columns, true);
    let hazard0 = predictions(input.hazard, &hazard_coefficients, n, columns, false);
    let tmle = tmle_survival(
        &SurvivalInput {
            time: input.time,
            event: input.event,
            treatment: input.treatment,
            hazard1: hazard1.as_ref(),
            hazard0: hazard0.as_ref(),
            censoring1: censoring1.as_ref(),
            censoring0: censoring0.as_ref(),
            propensity: &propensity,
            weight: input.weight,
            cluster: input.cluster,
        },
        opts,
    )?;
    Ok(SurvivalTmleGlm {
        tmle,
        hazard_coefficients,
        censoring_coefficients,
        propensity_coefficients,
        hazard1: result_matrix(&hazard1)?,
        hazard0: result_matrix(&hazard0)?,
        censoring1: result_matrix(&censoring1)?,
        censoring0: result_matrix(&censoring0)?,
        propensity,
        diagnostics: Diagnostics::new(Acceptances::none().with_policy(opts.policy)),
        rows: None,
        spec: None,
    })
}

/// A matrix of fitted hazards as a result, its entries finite.
fn result_matrix(m: &Mat<f64>) -> Result<Matrix> {
    epistat_linalg::convert::to_matrix(m.as_ref()).map_err(|e| Error::linalg(Model::Hazard, e))
}

/// How the hazard and censoring models of [`TmleSurvival`] depend on the
/// interval.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum IntervalForm {
    /// An indicator for each interval after the first, `factor(t)`: a
    /// baseline hazard of its own in each interval, as `survtmle` writes
    /// `glm.ftime = "factor(t)"`.
    Factor,
    /// The interval number `k` as one column, `t`: a baseline log odds
    /// linear in the interval, for intervals with few events.
    Linear,
}

/// The design of a hazard model for a person and an interval: the
/// intercept, the interval columns for the intervals `1..=last`, the
/// treatment and the covariates.
struct HazardColumns<'a> {
    form: IntervalForm,
    last: usize,
    covariates: MatRef<'a, f64>,
}

impl HazardColumns<'_> {
    fn interval_columns(&self) -> usize {
        match self.form {
            IntervalForm::Factor => self.last.saturating_sub(1),
            IntervalForm::Linear => 1,
        }
    }

    fn columns(&self) -> usize {
        2 + self.interval_columns() + self.covariates.ncols()
    }

    fn fill(&self, i: usize, k: usize, treated: bool, out: &mut [f64]) {
        out.fill(0.0);
        out[0] = 1.0;
        let m = self.interval_columns();
        match self.form {
            IntervalForm::Factor => {
                if (2..=self.last).contains(&k) {
                    out[k - 1] = 1.0;
                }
            }
            IntervalForm::Linear => {
                #[expect(clippy::cast_precision_loss, reason = "an interval number")]
                let k = k as f64;
                out[1] = k;
            }
        }
        out[1 + m] = f64::from(u8::from(treated));
        for j in 0..self.covariates.ncols() {
            out[2 + m + j] = self.covariates[(i, j)];
        }
    }
}

epistat_core::spec! {
    /// The targeted estimator of the risk by the end of interval `horizon`
    /// in each arm, in discrete time with censoring, as
    /// `survtmle::survtmle(method = "hazard")` with `glm` models: the time,
    /// event, treatment, case weights and clusters by name and the baseline
    /// covariates of the three models, as the module documentation
    /// describes.
    ///
    /// The event and censoring hazard models are logistic regressions on
    /// the person-intervals with an intercept, the interval in the form of
    /// [`IntervalForm`], the treatment and the covariates; the propensity
    /// model, a logistic regression of the treatment on the covariates with
    /// an intercept. The censoring model is fitted when a person is
    /// censored before the last interval.
    ///
    /// ```
    /// use epistat_causal::tmle::survival::{IntervalForm, TmleSurvival};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let n = 400;
    /// let x: Vec<f64> = (0..n).map(|i| ((i * 7) % 10) as f64 / 10.0).collect();
    /// let a: Vec<bool> = (0..n).map(|i| (i * 13) % 10 < 4 + (i % 3)).collect();
    /// let time: Vec<i64> = (0..n).map(|i| 1 + ((i * 17) % 4) as i64).collect();
    /// let event: Vec<bool> = (0..n).map(|i| (i * 11) % 5 < 2 + usize::from(!a[i])).collect();
    /// let data = Table::builder()
    ///     .col("t", &time).col("d", &event).col("a", &a).col("x", &x)
    ///     .build()?;
    /// let fit = TmleSurvival::new(3)
    ///     .interval(IntervalForm::Linear)
    ///     .time("t")
    ///     .event("d")
    ///     .treatment("a")
    ///     .terms(Terms::new().numeric("x"))
    ///     .fit(&data)?;
    /// assert!(fit.difference().se.is_some());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct TmleSurvival {
        required {
            /// The interval by whose end the risk is estimated, at least 1
            /// and at most the last interval observed.
            horizon_index / get_horizon_index: usize, r "t0";
        }
        optional {
            /// The baseline covariates of the three models.
            terms / get_terms: Terms as into = Terms::new(), r "adjustVars";
            /// The lower bound $b$ of $g_a G(k - 1)$, a truncation
            /// symmetric about 1/2; none by default. Trimming is refused.
            propensity_rule / get_propensity_rule: PropensityRule = PropensityRule::None, r "gtol";
            /// The largest number of targeting rounds of each arm.
            max_iterations / get_max_iterations: usize = 50, r "maxIter";
            /// What the hazard and propensity models accept of a fit they
            /// flag: non-convergence and separation are refused unless
            /// accepted here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the cluster role numbers its labels.
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// How the hazard models of [`fit`](Self::fit) depend on the
            /// interval: an indicator per interval, or the interval number
            /// as one column. It has no default, so the table door refuses
            /// a specification without it; the engine forms take their
            /// designs whole and do not read it.
            interval / get_interval: IntervalForm, r "glm.ftime";
            /// The column of the last interval in which each person was
            /// observed: an integer column, or whole numbers, at least 1.
            time / get_time: String as into, r "ftime";
            /// The column of whether the person had the event in that
            /// interval: a bool, or 0 and 1.
            event / get_event: String as into, r "ftype";
            /// The column of the treatment: a bool, or 0 and 1.
            treatment / get_treatment: String as into, r "trt";
            /// The column of the case weights and what they mean; frequency
            /// weights are refused.
            weights / get_weights: Weights as into, r _;
            /// The column of the clusters.
            cluster / get_cluster: String as into, r _;
        }
    }
}

impl TmleSurvival {
    fn options(&self) -> SurvivalOptions {
        SurvivalOptions {
            horizon_index: self.horizon_index,
            level: self.level,
            propensity_rule: self.propensity_rule,
            max_iterations: self.max_iterations,
            policy: self.nuisance_policy,
        }
    }

    /// The estimate from `data`, the roles read from the columns the
    /// specification names and the covariates' design built from its terms
    /// with each factor and bool coded against its reference level and no
    /// column of ones, since the models add their own intercept.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read, a null unless
    /// [`Missing::DropRows`] is set and a time that is not a whole number of
    /// at least 1; [`Error::Linalg`] for a design that cannot be built;
    /// [`Error::Unsupported`] for frequency weights; [`Error::Invalid`] for
    /// an interval form not set and a horizon after the last interval
    /// observed; and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<SurvivalTmleGlm, FitError<SurvivalTmleGlm, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<SurvivalTmleGlm, FitError<SurvivalTmleGlm, Error>> {
        use crate::bind::{Kept, WeightRole, binary, columns, design, required};
        let time = required("time", self.time.as_deref())?;
        let event = required("event", self.event.as_deref())?;
        let treatment = required("treatment", self.treatment.as_deref())?;
        let form = self.interval.ok_or_else(|| {
            Error::invalid(
                "interval",
                "not set, choose IntervalForm::Factor (survtmle's factor(t)) or IntervalForm::Linear",
            )
        })?;
        let read = columns(
            &[
                Some(time),
                Some(event),
                Some(treatment),
                self.cluster.as_deref(),
            ],
            self.weights.as_ref(),
            &[&self.terms],
        );
        let kept = Kept::of(data, &read, self.missing, counts)?;
        let table = kept.table(data);
        let time = Role::new("time", time)
            .numeric(table)
            .map_err(Error::from)?
            .values()
            .iter()
            .enumerate()
            .map(|(row, &v)| {
                if v.fract() == 0.0 && (1.0..=4_294_967_295.0).contains(&v) {
                    #[expect(
                        clippy::cast_possible_truncation,
                        clippy::cast_sign_loss,
                        reason = "a whole number from 1 to 2^32 - 1"
                    )]
                    Ok(v as usize)
                } else {
                    Err(domain_at("time", v, "whole numbers of at least 1", row))
                }
            })
            .collect::<Result<Vec<usize>>>()?;
        let event = binary(table, "event", event)?;
        let treatment = binary(table, "treatment", treatment)?;
        let covariates = design(table, &self.terms, Intercept::Absorbed, Model::Outcome)?;
        let weights = WeightRole::read(table, self.weights.as_ref(), kept.counts(counts))?;
        let clusters = crate::bind::clusters(table, self.cluster.as_deref(), self.cluster_order)?;
        let last = time.iter().copied().max().unwrap_or(0);
        if self.horizon_index > last {
            return Err(
                Error::invalid("horizon_index", "at most the last interval observed").into(),
            );
        }
        let event = event.values();
        let censored = (0..time.len()).any(|i| time[i] < last && !event[i]);
        let hazard = HazardColumns {
            form,
            last,
            covariates: covariates.x(),
        };
        let censoring = HazardColumns {
            form,
            last: last.saturating_sub(1),
            covariates: covariates.x(),
        };
        let hazard_fill = |i: usize, k: usize, a: bool, out: &mut [f64]| hazard.fill(i, k, a, out);
        let censoring_fill =
            |i: usize, k: usize, a: bool, out: &mut [f64]| censoring.fill(i, k, a, out);
        let z = Mat::from_fn(time.len(), 1 + covariates.x().ncols(), |i, j| {
            if j == 0 {
                1.0
            } else {
                covariates.x()[(i, j - 1)]
            }
        });
        let input = SurvivalGlmInput {
            time: &time,
            event,
            treatment: treatment.values(),
            hazard: IntervalDesign {
                columns: hazard.columns(),
                fill: &hazard_fill,
            },
            censoring: censored.then_some(IntervalDesign {
                columns: censoring.columns(),
                fill: &censoring_fill,
            }),
            propensity: z.as_ref(),
            weight: weights.case_weights()?,
            cluster: clusters.as_ref().map(|c| c.codes().values()),
        };
        let mut fit = self.fit_data(&input)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The estimate with the three models fitted on the designs of `input`,
    /// the engine of [`fit`](Self::fit). The specification's roles, terms
    /// and interval form are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`fit_predictions`](Self::fit_predictions); [`Error::Input`] for
    /// inputs of different lengths and a design without columns or with a
    /// value that is not finite; [`Error::Invalid`] for a person censored
    /// before the last interval without a censoring model;
    /// [`Error::Aliased`] for a model that has an aliased column and
    /// [`Error::SearchFailed`] for a model that does not converge.
    pub fn fit_data(
        &self,
        input: &SurvivalGlmInput<'_>,
    ) -> core::result::Result<SurvivalTmleGlm, FitError<SurvivalTmleGlm, Error>> {
        let mut fit = tmle_survival_glm(input, &self.options())?;
        fit.spec = Some(self.clone());
        Ok(fit)
    }

    /// The targeted estimator on the given predictions of the event and
    /// censoring hazards and of the propensity of `input`, as the module
    /// documentation describes. The specification's roles and terms are not
    /// read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for inputs of different
    /// lengths, no persons, a horizon of 0, a follow-up of 0 intervals,
    /// predictions outside their ranges, a negative or non-finite weight and
    /// options outside their ranges; [`Error::Invalid`] for an arm without
    /// persons of positive weight and predictions with fewer columns than
    /// the horizon; [`Error::Infeasible`] for a round whose score equation
    /// has no finite root and a targeted hazard of 1;
    /// [`Error::SearchFailed`] for targeting that does not meet its rule.
    pub fn fit_predictions(
        &self,
        input: &SurvivalInput<'_>,
    ) -> core::result::Result<SurvivalTmle, FitError<SurvivalTmle, Error>> {
        Ok(tmle_survival(input, &self.options())?)
    }
}

impl Estimator for TmleSurvival {
    type Fit = SurvivalTmleGlm;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<SurvivalTmleGlm, FitError<SurvivalTmleGlm, Error>> {
        Self::fit(self, data)
    }

    /// The fit with the resample counts multiplying the case weights.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<SurvivalTmleGlm, FitError<SurvivalTmleGlm, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl SurvivalTmle {
    /// The risk by the horizon had everyone been treated (`mean1`), had no
    /// one been treated (`mean0`), their difference and their ratio, the
    /// ratio with its interval on its own scale and the p-value of a ratio
    /// of 1; `None` when the risk of the controls is 0.
    #[must_use]
    pub const fn contrast(&self) -> &Contrast {
        &self.contrast
    }

    /// The risk of the treated minus the risk of the controls.
    #[must_use]
    pub const fn difference(&self) -> &epistat_core::Estimate {
        &self.contrast.difference
    }
}

impl SurvivalTmleGlm {
    /// The contrast of the risks by the horizon, as
    /// [`SurvivalTmle::contrast`].
    #[must_use]
    pub const fn contrast(&self) -> &Contrast {
        &self.tmle.contrast
    }

    /// The risk of the treated minus the risk of the controls.
    #[must_use]
    pub const fn difference(&self) -> &epistat_core::Estimate {
        &self.tmle.contrast.difference
    }

    /// The specification of the fit, `None` for a fit through the engine
    /// alone.
    #[must_use]
    pub fn spec(&self) -> Option<&TmleSurvival> {
        self.spec.as_ref()
    }

    /// The rows of the table the fit used, when rows with a null were left
    /// out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }

    fn named(&self) -> [(&'static str, Option<&epistat_core::Estimate>); 4] {
        let c = &self.tmle.contrast;
        [
            ("risk1", Some(&c.mean1)),
            ("risk0", Some(&c.mean0)),
            ("difference", Some(&c.difference)),
            ("ratio", c.ratio.as_ref()),
        ]
    }
}

impl Fitted for SurvivalTmleGlm {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        let n = self.propensity.len();
        Glance::new(n, n)
    }

    /// One row per estimate: `risk1`, `risk0`, `difference` and `ratio`.
    fn to_table(&self) -> Table<'static> {
        crate::fitted::estimates_table(&self.named())
    }
}

impl core::fmt::Display for SurvivalTmleGlm {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        crate::fitted::display_estimates(
            f,
            "Targeted estimate of the risk in discrete time",
            &self.named(),
            &self.diagnostics,
        )
    }
}
