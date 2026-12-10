//! Nested case-control data analysed with inverse probability weights, as
//! `multipleNCC` (Stoer and Samuelsen), and the absolute risk from the weighted
//! fit.
//!
//! A nested case-control study samples, at the failure time of each case, $m$
//! controls from the other people at risk. The conditional logistic analysis
//! ([`clogit`](crate::clogit)) uses the matched sets only. Samuelsen's
//! pseudolikelihood \[1\] gives every sampled person an inclusion probability
//! $p_i$ and fits a Cox model on the cases and the sampled controls over their
//! whole follow-up with weights $1 / p_i$. It uses more of the information in
//! the controls, which can be reused for other outcomes, and it gives a baseline
//! hazard and so an absolute risk.
//!
//! # Inclusion probabilities
//!
//! The risk set of the case $j$ at its time $t_j$ is
//! $R_j = \lbrace i : \text{entry}_ i < t_j \le \text{exit}_ i \rbrace$, of the case's
//! matching stratum when
//! there is one, with $n_j$ people. A person $i$ who is not the case $j$ is
//! sampled for it with probability $q_j = m / (n_j - 1)$. The probability that
//! $i$ is sampled for at least one case is
//!
//! $$
//! p_i = 1 - \prod_{j \thinspace : \thinspace i \in R_j, \thinspace j \ne i} (1 - q_j), \qquad w_i = 1 / p_i
//! $$
//!
//! for a control, and a case has $p_i = 1$ and $w_i = 1$. The weighted Cox model
//! of the sampled controls and the cases, with a cluster per person, is
//! [`Ncc::fit`], and its robust variance is that of `multipleNCC`'s
//! `variance = "robust"`. It does not account for $p_i$ being known from the
//! design with sampling that is not independent between cases, and the
//! variance of Samuelsen's paper with that correction (`"Modelbased"`) is not
//! provided.
//!
//! The risk-set sizes are computed here, since the matching engine reports the
//! controls and not the size of the set they were drawn from. With the case
//! times of a stratum sorted, $n_j$ is the number of exits at or after $t_j$
//! less the number of entries at or after $t_j$, each from a binary search in a
//! sorted array. The product over cases is the sum of $\log(1 - q_j)$ over the
//! cases whose time lies in $(\text{entry}_ i, \text{exit}_ i]$, a contiguous range of the sorted
//! case times, so a prefix sum gives it in $O(\log K)$ per person for $K$ cases. The whole
//! computation is $O(N \log N)$ in time and $O(N)$ in memory for $N$ people, with no loop of
//! people over cases.
//!
//! # Numerical choices
//!
//! The prefix sums are held in double-double (a sum and its rounding error, by
//! two-sum), so that the difference of two prefix sums for a short range is
//! accurate to its own size and not to the size of the whole prefix. $p_i$ is
//! $-\operatorname{expm1}(\text{sum})$, which is accurate for small $p_i$. A case with $n_j - 1 = m$ is
//! sampled with probability 1 and gives $p_i = 1$ to everyone in its risk set,
//! which is counted separately because $\log 0$ is not a number. A case whose
//! risk set holds fewer than $m + 1$ people cannot have had $m$ controls, and
//! is an error.
//!
//! # Absolute risk
//!
//! The Breslow hazard of the weighted fit at the time of a case alone at its time is
//!
//! $$
//! d\Lambda_0(t_j) = \frac{1}{\sum_{i \in R_j \text{ sampled}} w_i \exp(x_i^\top \hat\beta)},
//! $$
//!
//! and the absolute risk of covariates $x$ by $t$ is
//! $1 - \exp\bigl(-\Lambda_0(t) \exp(x^\top \hat\beta)\bigr)$, with $\Lambda_0$ at $x = 0$.
//! [`baseline`] reads the cumulative hazard from [`cox::basehaz`](crate::cox::basehaz)
//! of the weighted fit, so it follows the ties of the fit, and [`absolute_risk`]
//! evaluates the risk of covariate profiles. The estimate of Langholz and Borgan
//! \[2\], which scales the sampled risk set by $n_j / (m + 1)$ instead of
//! weighting, and a variance of the absolute risk are not provided.
//!
//! # Not covered
//!
//! The kernel and model-based estimates of the inclusion probabilities of
//! `multipleNCC` (`weight.method` `"gam"`, `"glm"`, `"Chen"`), a number of controls
//! that differs between cases, and matching on a continuous variable within an
//! interval. Matching on a categorical variable is the `stratum`.
//!
//! # Agreement with R
//!
//! `tests/designs/r_ncc.rs` compares the risk-set sizes and inclusion probabilities
//! with the explicit loop of the formula and with `multipleNCC::KMprob`, the
//! weighted fit with `multipleNCC::wpl`, and the baseline hazard and absolute
//! risk with `survival::basehaz` of the same weighted fit, on four simulated
//! cohorts: without entry times, with delayed entry, with matching strata, and
//! with tied times. `tests/designs/ncc_checks.rs` repeats 200 simulated studies and
//! compares the weighted estimates with the full-cohort Cox fit.
//!
//! # References
//!
//! 1. Samuelsen SO. A pseudolikelihood approach to analysis of nested
//!    case-control studies. Biometrika 1997;84(2):379-94.
//! 2. Langholz B, Borgan O. Estimation of absolute risk from nested
//!    case-control data. Biometrics 1997;53(2):767-74.
//! 3. Stoer NC, Samuelsen SO. Inverse probability weighting in nested
//!    case-control studies with additional matching: a simulation study. Stat
//!    Med 2013;32(30):5328-39.
//! 4. Stoer NC, Samuelsen SO. multipleNCC: inverse probability weighting of
//!    nested case-control data. R J 2016;8(2):5-18.

// Rows are indexed in `u32`; `inclusion_probabilities` refuses more rows than
// that, and `SurvData` does the same for the fit.
#![expect(
    clippy::cast_possible_truncation,
    reason = "the row counts are checked to fit in u32"
)]

use epistat_core::role::Role;
use epistat_core::{CodeOrder, FitError, InputError, Table};
use epistat_linalg::MatRef;

use crate::bind::{self, Kept, Roles};
use crate::check::{check_lengths, refuse_non_finite, refuse_non_finite_matrix};
use crate::cox::{BaselineOptions, Centring, Cox, CoxModelFit, FittedModel, basehaz};
use crate::error::{Error, Result};
use crate::surv::SurvData;

pub(crate) mod engine;
pub(crate) use engine::*;
use epistat_kernels::math;

epistat_core::spec! {
    /// The weighted Cox model of a nested case-control sample with
    /// Samuelsen's inclusion probabilities, R's `multipleNCC::wpl`: the Cox
    /// model of the outcome, the column that marks the sampled controls,
    /// the number of controls per case and the matching strata.
    ///
    /// The table holds the whole cohort, one row per person with the
    /// follow-up `(entry, exit]` and the status of the model's outcome. The
    /// model's terms are read on the cases and the sampled controls only,
    /// so they may be null for the rest of the cohort. The model's weights
    /// and clusters must be unset: the weights are Samuelsen's and each
    /// person is a cluster of the robust variance. See the
    /// [module documentation](self).
    #[derive(Clone, Debug, PartialEq)]
    pub struct Ncc {
        required {
            /// The Cox model of the outcome, by column name.
            model / get_model: Cox, r "formula";
            /// The column that marks the persons sampled as controls, bool
            /// or 0 and 1; a case need not be marked.
            sampled / get_sampled: String as into, r "samplestat";
            /// The number of controls sampled at each case time.
            controls_per_case / get_controls_per_case: usize, r "m";
        }
        optional {
            /// The order in which the matching strata are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the matching strata: controls are sampled from
            /// the case's stratum, and the risk sets of the probabilities
            /// are the stratum's.
            matching / get_matching: String as into, r "match.var";
        }
    }
}

impl Ncc {
    /// The weighted Cox fit of the cases and sampled controls of the cohort
    /// in `data`, with a robust variance for each person.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the fit when the model's policy refuses
    /// it. [`FitError::Failed`] for a role that is not set, a column that
    /// is missing, of the wrong kind or null where it is read, a model with
    /// weights or clusters, a sampled control whose inclusion probability
    /// is 0, and the errors of [`inclusion_probabilities`] and of the Cox
    /// fit.
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<CoxModelFit, FitError<CoxModelFit, Error>> {
        let model = self.get_model();
        let cohort_roles = Roles {
            terms: None,
            ..model.roles()
        };
        let mut columns = cohort_roles.columns();
        columns.push(self.get_sampled());
        columns.extend(self.get_matching().map(String::as_str));
        let kept = Kept::rows(data, &columns, *model.get_missing(), None)?;
        let cohort = kept.table(data);
        let bound = bind::bind(&cohort_roles, cohort, None)?;
        let surv = bound.data()?;
        let followup = surv.followup();
        let case: Vec<bool> = followup.status().iter().map(|&s| s != 0).collect();
        let sampled = Role::new("sampled", self.get_sampled())
            .binary(cohort)
            .map_err(Error::from)?;
        let matching = self
            .get_matching()
            .map(|name| Role::new("matching", name).code(cohort, *self.get_code_order()))
            .transpose()
            .map_err(Error::from)?;
        let design = NccDesign {
            entry: followup.start(),
            exit: followup.stop(),
            case: &case,
            controls_per_case: *self.get_controls_per_case(),
            stratum: matching.as_ref().map(|m| m.codes().values()),
        };
        let probabilities = inclusion_probabilities(&design)?;
        let weights = weights(&probabilities, sampled.values(), &case)?;
        let rows: Vec<usize> = (0..weights.len()).filter(|&i| weights[i] > 0.0).collect();
        let sample = cohort.select(&rows).map_err(Error::from)?;
        let sample_weights: Vec<f64> = rows.iter().map(|&i| weights[i]).collect();
        let roles = model.roles();
        let bound = bind::bind(&roles, &sample, None)?;
        let x = bound
            .design()
            .ok_or_else(|| Error::internal("a Cox specification has terms"))?;
        let result = fit(&bound.data()?, x.x(), &sample_weights, model);
        bind::finish(result, |mut fit| {
            fit.names = Some(x.names().to_vec());
            fit.groups = Some(x.coding().groups());
            fit.coding = Some(x.coding().clone());
            kept.record(&mut fit.diagnostics);
            Ok(fit)
        })
    }
}

/// The risk-set sizes and inclusion probabilities of a design.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct InclusionProbabilities {
    pub(crate) probability: Vec<f64>,
    pub(crate) case_rows: Vec<u32>,
    pub(crate) risk_set_size: Vec<usize>,
    pub(crate) sampling_probability: Vec<f64>,
}

impl InclusionProbabilities {
    /// The probability of each person of the cohort that they were sampled as
    /// a control for at least one case, 1 for a case. A person who is at risk
    /// at no case time has 0.
    #[must_use]
    pub fn probability(&self) -> &[f64] {
        &self.probability
    }

    /// The rows of the cases in ascending order.
    #[must_use]
    pub fn case_rows(&self) -> &[u32] {
        &self.case_rows
    }

    /// The size $n_j$ of the risk set of each case, in the order of
    /// `case_rows`, the case itself included.
    #[must_use]
    pub fn risk_set_size(&self) -> &[usize] {
        &self.risk_set_size
    }

    /// The probability $m / (n_j - 1)$ that a given other member of the risk set
    /// is sampled for each case, in the order of `case_rows`.
    #[must_use]
    pub fn sampling_probability(&self) -> &[f64] {
        &self.sampling_probability
    }
}

/// A sum with its rounding error.
#[derive(Clone, Copy)]
struct Double {
    hi: f64,
    lo: f64,
}

impl Double {
    const ZERO: Self = Self { hi: 0.0, lo: 0.0 };

    fn add(self, x: f64) -> Self {
        let (s, e) = two_sum(self.hi, x);
        let (hi, lo) = quick_two_sum(s, e + self.lo);
        Self { hi, lo }
    }

    /// `self - other` as one number.
    fn difference(self, other: Self) -> f64 {
        let (s, e) = two_sum(self.hi, -other.hi);
        s + (e + (self.lo - other.lo))
    }
}

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

fn quick_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

/// The probabilities of the people of one stratum, and the risk set of each of
/// its cases.
fn stratum_probabilities(
    design: &NccDesign<'_>,
    members: &[u32],
    probability: &mut [f64],
    case_info: &mut Vec<(u32, usize, f64)>,
) -> Result<()> {
    let m = design.controls_per_case;
    let exits: Vec<f64> = {
        let mut v: Vec<f64> = members.iter().map(|&i| design.exit[i as usize]).collect();
        v.sort_by(f64::total_cmp);
        v
    };
    let entries: Vec<f64> = design.entry.map_or_else(Vec::new, |entry| {
        let mut v: Vec<f64> = members.iter().map(|&i| entry[i as usize]).collect();
        v.sort_by(f64::total_cmp);
        v
    });
    let mut cases: Vec<u32> = members
        .iter()
        .copied()
        .filter(|&i| design.case[i as usize])
        .collect();
    cases.sort_by(|&a, &b| design.exit[a as usize].total_cmp(&design.exit[b as usize]));
    let times: Vec<f64> = cases.iter().map(|&i| design.exit[i as usize]).collect();

    // n_j, the sampling probability, and prefix sums over the cases in time
    // order of log(1 - q_j) and of the number of cases with q_j = 1.
    let mut log_survival = vec![Double::ZERO; cases.len() + 1];
    let mut certain = vec![0usize; cases.len() + 1];
    for (k, &row) in cases.iter().enumerate() {
        let t = times[k];
        let at_or_after_exit = exits.len() - exits.partition_point(|&e| e < t);
        let at_or_after_entry = entries.len() - entries.partition_point(|&e| e < t);
        let size = at_or_after_exit - at_or_after_entry;
        if size < m + 1 {
            return Err(Error::no_information(format!(
                "case: the risk set of row {row} has {size} people, fewer than the {} needed for {m} controls",
                m + 1
            )));
        }
        let q = m as f64 / (size - 1) as f64;
        case_info.push((row, size, q));
        if q >= 1.0 {
            log_survival[k + 1] = log_survival[k];
            certain[k + 1] = certain[k] + 1;
        } else {
            log_survival[k + 1] = log_survival[k].add(math::ln_1p(-q));
            certain[k + 1] = certain[k];
        }
    }
    for &row in members {
        let i = row as usize;
        if design.case[i] {
            probability[i] = 1.0;
            continue;
        }
        let lo = design
            .entry
            .map_or(0, |entry| times.partition_point(|&t| t <= entry[i]));
        let hi = times.partition_point(|&t| t <= design.exit[i]);
        probability[i] = if hi <= lo {
            0.0
        } else if certain[hi] > certain[lo] {
            1.0
        } else {
            -math::exp_m1(log_survival[hi].difference(log_survival[lo]))
        };
    }
    Ok(())
}

/// The data with the weights and one cluster per row.
fn weighted_data<'a>(
    data: &'a SurvData<'a>,
    weights: &'a [f64],
    clusters: &'a [u32],
) -> Result<SurvData<'a>> {
    check_lengths(&[("data", data.n_rows()), ("weights", weights.len())])?;
    if data.weight().is_some() || data.cluster().is_some() {
        return Err(Error::not_applicable(
            "data: the weights and the clusters are set by the analysis, so the data may not carry them",
        ));
    }
    refuse_non_finite(weights, "weights")?;
    let surv = data.followup();
    let mut builder = SurvData::builder(surv.stop(), surv.status())
        .n_codes(surv.n_codes())
        .prior_weight(weights)
        .cluster(clusters);
    if let Some(start) = surv.start() {
        builder = builder.entry(start);
    }
    if let Some(stratum) = data.stratum() {
        builder = builder.strata(stratum);
    }
    builder.build()
}

/// The cumulative baseline hazard of a weighted fit, for the subject whose
/// covariates are all 0.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct NccBaseline {
    pub(crate) times: Vec<f64>,
    pub(crate) cumulative_hazard: Vec<f64>,
    pub(crate) last_time: f64,
}

impl NccBaseline {
    /// The distinct event times in ascending order.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The cumulative hazard at each of them.
    #[must_use]
    pub fn cumulative_hazard(&self) -> &[f64] {
        &self.cumulative_hazard
    }

    /// The largest exit time among the rows of the fit. The baseline is not
    /// known after it.
    #[must_use]
    pub const fn last_time(&self) -> f64 {
        self.last_time
    }
}
