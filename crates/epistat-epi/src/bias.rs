//! Quantitative bias analysis: corrections of a 2 x 2 table for exposure or
//! outcome misclassification, selection and an unmeasured binary confounder,
//! and their probabilistic versions.
//!
//! The table is a [`Counts2x2`], written $a, b, c, d$ here as in
//! [`crate::tables`]: $a$ exposed cases, $b$ exposed non-cases, $c$
//! unexposed cases and $d$ unexposed non-cases. The risk ratio is
//! $\bigl(a / (a + b)\bigr) / \bigl(c / (c + d)\bigr)$, the odds ratio
//! $a d / (b c)$ and the risk difference $a / (a + b) - c / (c + d)$. Bias parameters are assumed
//! values, and nothing here estimates them. Each analysis takes them in a
//! type whose fields name their stratum ([`ExposureMisclass`],
//! [`OutcomeMisclass`], [`Selection`] and the others of the `roles` types).
//!
//! # Algorithm
//!
//! Exposure misclassification, with sensitivity $\mathrm{Se}$ and specificity
//! $\mathrm{Sp}$ of the exposure classification among the cases
//! (subscript 1) and among the non-cases (subscript 0). The true numbers of
//! exposed and unexposed cases and non-cases are
//!
//! $$
//! \begin{aligned}
//! A &= \frac{a - (1 - \mathrm{Sp}_ 1) (a + c)}{\mathrm{Se}_ 1 - (1 - \mathrm{Sp}_ 1)}, & C &= (a + c) - A, \cr
//! B &= \frac{b - (1 - \mathrm{Sp}_ 0) (b + d)}{\mathrm{Se}_ 0 - (1 - \mathrm{Sp}_ 0)}, & D &= (b + d) - B,
//! \end{aligned}
//! $$
//!
//! and with predictive values $\mathrm{PPV}$ and $\mathrm{NPV}$ in place of
//! $\mathrm{Se}$ and $\mathrm{Sp}$, $A = a \thinspace \mathrm{PPV}_ 1 + c (1 - \mathrm{NPV}_ 1)$
//! and $B = b \thinspace \mathrm{PPV}_ 0 + d (1 - \mathrm{NPV}_ 0)$. With the
//! positive predictive value and the sensitivity, the truly exposed are the
//! recorded exposed times $\mathrm{PPV} / \mathrm{Se}$. Outcome
//! misclassification is the same with the roles of exposure and outcome
//! exchanged, $\mathrm{Se}$ and $\mathrm{Sp}$ among the exposed (subscript 1)
//! and the unexposed (subscript 0), and
//! $A = \bigl(a - (1 - \mathrm{Sp}_ 1) (a + b)\bigr) / \bigl(\mathrm{Se}_ 1 - (1 - \mathrm{Sp}_ 1)\bigr)$
//! for the true cases among the exposed,
//! $A = a \thinspace \mathrm{PPV}_ 1 + b (1 - \mathrm{NPV}_ 1)$ from predictive
//! values and $A = a \thinspace \mathrm{PPV}_ 1 / \mathrm{Se}_ 1$ from the
//! positive predictive value and the sensitivity. $\mathrm{Se} + \mathrm{Sp} - 1$
//! must be positive, or the classification is no better than chance, and
//! [`SeSp::checked`] refuses a pair that is not.
//!
//! When exposure is recorded with sensitivity $\mathrm{Se}$ and no false
//! positives and the comparators are everyone not recorded as exposed,
//! [`missed_exposure`] corrects a risk difference without the table: with $p$
//! the share recorded as exposed, the true difference is the observed one
//! times $(1 - p) / (1 - p / \mathrm{Se})$, defined while
//! $p / \mathrm{Se} \lt 1$.
//!
//! Selection with the probability $s$ of being in the table by cell: the
//! corrected cells are $a / s_a$, $b / s_b$, $c / s_c$ and $d / s_d$, and the
//! odds ratio is multiplied by $(s_b s_c) / (s_a s_d)$.
//!
//! A binary confounder with prevalence $p_1$ among the exposed and $p_0$
//! among the unexposed and association $R$ with the outcome (risk ratio,
//! odds ratio or risk difference, in the unexposed) divides the crude risk
//! ratio by the bias factor $\bigl(p_1 (R - 1) + 1\bigr) / \bigl(p_0 (R - 1) + 1\bigr)$. [`adjust_confounding`]
//! builds the two confounder strata of the table and gives the standardised
//! morbidity ratio and Mantel-Haenszel estimates, as `episensr::confounders`
//! does.
//!
//! The probabilistic versions draw the bias parameters from [`Dist`]
//! distributions, correct, and take the median and the
//! [`Level::lower_probability`] and [`Level::upper_probability`] percentiles
//! (type 7) of the corrected measures, $\alpha / 2$ and $1 - \alpha / 2$ for a
//! level given as alpha: the systematic error. Each summary is an
//! [`Estimate`] with the median as its estimate and the percentiles as its
//! interval. With `random_error`, the sampling error of the table is
//! added as well. For misclassification this follows Fox, Lash and Greenland
//! \[2\]: the true exposure prevalences among cases and non-cases are drawn
//! from $\mathrm{Beta}(A, C)$ and $\mathrm{Beta}(B, D)$, the predictive values follow from them,
//! the observed cells are reclassified by binomial draws, and the corrected
//! log measure is shifted by a standard normal draw times its standard error.
//! For selection and confounding the shift is a standard normal draw times the
//! standard error of the observed log measure.
//!
//! A draw is discarded when a corrected cell is not positive or a parameter is
//! outside its range, which for a classification includes $\mathrm{Se} + \mathrm{Sp} \le 1$.
//! The number kept and the number discarded are returned, and so is every
//! draw ([`Draws`]): its bias parameters and its corrected measures, so that a
//! draw can be checked against the simple correction, plotted against a
//! parameter, or summarised otherwise. The risk difference is summarised as
//! the ratios are; with random error it is shifted by a standard normal draw
//! times its standard error $\sqrt{a b / (a + b)^3 + c d / (c + d)^3}$.
//!
//! [`false_exposure`] corrects an effect in the exposed for persons recorded
//! as exposed who are not, from the positive predictive value of the record.
//!
//! [`probabilistic_missed_exposure`] draws the sensitivity of
//! [`missed_exposure`] with replacement from a sample of it, such as the
//! bootstrap replicates of a validation study, and draw $r$ gives
//!
//! $$
//! \text{systematic}_ r = D \frac{1 - p}{1 - p / \mathrm{Se}_ r}, \qquad
//! \text{total}_ r = (D - z_r s) \frac{1 - p}{1 - p / \mathrm{Se}_ r}
//! $$
//!
//! for an observed difference $D$ with standard error $s$ and a standard
//! normal draw $z_r$. The sampling error belongs to the observed difference,
//! so it is inflated with it. $p$ is taken as known, and the sensitivity as
//! independent of $D$. A draw with $p / \mathrm{Se}_ r \ge 1$ is discarded, since the
//! factor grows without bound as $\mathrm{Se}_ r$ falls to $p$ and does not exist from
//! there on. The median and the limits are therefore those of the corrected
//! difference given $\mathrm{Se} > p$, the sensitivities that can leave a share $p$
//! recorded. They describe the whole sample only when no draw is discarded.
//!
//! Rates (cases and person-time, a [`crate::PersonTime2`]) are corrected by
//! [`correct_exposure_rates`] and the functions beside it,
//! several biases in one draw by [`probabilistic_multiple`], and an adjusted
//! estimate from any model by the record-level correction of
//! [`record_level_misclass`].
//!
//! # Random numbers
//!
//! Draw `r` uses `Stream::for_replicate(seed, r)`, so the draws do
//! not depend on the thread count, the order of work, the number of other
//! draws or which of them are discarded. Within a draw, a parameter pair is drawn first (sensitivity, then
//! specificity, then the other bias parameters), then the sampling error. A
//! distribution is sampled by its quantile function at a uniform draw, and a
//! sample of values by [`Stream::below`]. Two
//! parameters with a correlation $\rho$ are drawn as correlated standard
//! normals, mapped through the normal distribution function to uniforms, and
//! through the two quantile functions.
//!
//! # Not included
//!
//! Regression calibration and SIMEX are not here. A correction that gives a
//! negative cell is `None`, not a number.
//!
//! # References
//!
//! 1. Lash TL, Fox MP, Fink AK. Applying Quantitative Bias Analysis to
//!    Epidemiologic Data. New York: Springer; 2009.
//! 2. Fox MP, Lash TL, Greenland S. A method to automate probabilistic
//!    sensitivity analyses of misclassified binary variables. Int J
//!    Epidemiol. 2005;34(6):1370-6.
//! 3. Lin DY, Psaty BM, Kronmal RA. Assessing the sensitivity of regression
//!    results to unmeasured confounders in observational studies. Biometrics.
//!    1998;54(3):948-63.
//! 4. Greenland S. Basic methods for sensitivity analysis of biases. Int J
//!    Epidemiol. 1996;25(6):1107-16.
//! 5. Knuth DE. The Art of Computer Programming, vol 2. 3rd ed. Addison-Wesley;
//!    1997. Section 3.4.1, exercise 22 (binomial variates by beta splitting).

use crate::Error;
use epistat_kernels::math;
use epistat_rng::Stream;
use rayon::prelude::*;

mod multiple;
mod rates;
mod record;
mod roles;

pub use multiple::{BiasStep, ConfoundingStep, probabilistic_multiple};
pub use rates::{
    CorrectedRates, correct_exposure_rates, correct_outcome_rates_ppv, probabilistic_misclass_rates,
};
pub use record::record_level_misclass;
pub use roles::{
    ByExposure, ByOutcome, ByRateCell, Cells, ExposureMisclass, OutcomeMisclass, PpvSe, Predictive,
    RateMisclass, SeSp, Strata,
};

use epistat_core::{Bootstrap, Estimate, InputError, Level, Probability, Scale, check};
use epistat_stats::dist::beta;
use epistat_stats::dist::normal;

use crate::limits::interval;
use epistat_stats::quantile::type7;

use crate::tables::Counts2x2;

/// `x`, or `None` for NaN.
fn finite(x: f64) -> Option<f64> {
    (!x.is_nan()).then_some(x)
}

/// What is wrong with the input of a bias analysis.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub(crate) enum BiasError {
    /// A table that is not finite and non-negative, or has a margin of zero.
    #[error("invalid table: {0}")]
    Table(&'static str),
    /// A bias parameter or distribution outside its range.
    #[error("invalid parameter: {0}")]
    Parameter(&'static str),
    /// The assumed parameters give a negative cell in a corrected table.
    #[error("the parameters give a negative cell in the corrected table")]
    NegativeCell,
    /// Every draw was discarded.
    #[error("all {discarded} draws were discarded: the parameters are incompatible with the table")]
    NoValidDraws {
        /// The number of draws discarded.
        discarded: usize,
    },
}

impl Counts2x2 {
    fn check(&self) -> Result<(), Error> {
        self.check_cells()?;
        if self.exposed_cases + self.unexposed_cases <= 0.0
            || self.exposed_noncases + self.unexposed_noncases <= 0.0
            || self.exposed_cases + self.exposed_noncases <= 0.0
            || self.unexposed_cases + self.unexposed_noncases <= 0.0
        {
            return Err(BiasError::Table("every row and column needs a count").into());
        }
        Ok(())
    }

    fn is_integer(&self) -> bool {
        [
            self.exposed_cases,
            self.unexposed_cases,
            self.exposed_noncases,
            self.unexposed_noncases,
        ]
        .iter()
        .all(|x| x.fract() == 0.0)
    }
}

/// A corrected table and its measures. `cells` is `None`, and so are the
/// measures, when a corrected cell is negative: the assumed parameters are then
/// incompatible with the data.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Corrected {
    /// The corrected cells.
    pub cells: Option<Counts2x2>,
    /// The corrected risk ratio.
    pub risk_ratio: Option<f64>,
    /// The corrected odds ratio.
    pub odds_ratio: Option<f64>,
    /// The corrected risk difference.
    pub risk_difference: Option<f64>,
}

impl Corrected {
    fn from_cells(t: Counts2x2) -> Self {
        if [
            t.exposed_cases,
            t.unexposed_cases,
            t.exposed_noncases,
            t.unexposed_noncases,
        ]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        {
            return Self {
                cells: None,
                risk_ratio: None,
                odds_ratio: None,
                risk_difference: None,
            };
        }
        Self {
            cells: Some(t),
            risk_ratio: t.risk_ratio(),
            odds_ratio: t.odds_ratio(),
            risk_difference: t.risk_difference(),
        }
    }
}

/// The corrected cells for exposure misclassification.
fn exposure_cells(t: &Counts2x2, se: [f64; 2], sp: [f64; 2]) -> Counts2x2 {
    let big_a = (t.exposed_cases - (1.0 - sp[0]) * (t.exposed_cases + t.unexposed_cases))
        / (se[0] - (1.0 - sp[0]));
    let big_c = (t.exposed_noncases - (1.0 - sp[1]) * (t.exposed_noncases + t.unexposed_noncases))
        / (se[1] - (1.0 - sp[1]));
    Counts2x2 {
        exposed_cases: big_a,
        unexposed_cases: (t.exposed_cases + t.unexposed_cases) - big_a,
        exposed_noncases: big_c,
        unexposed_noncases: (t.exposed_noncases + t.unexposed_noncases) - big_c,
    }
}

/// The corrected cells for outcome misclassification.
fn outcome_cells(t: &Counts2x2, se: [f64; 2], sp: [f64; 2]) -> Counts2x2 {
    let big_a = (t.exposed_cases - (1.0 - sp[0]) * (t.exposed_cases + t.exposed_noncases))
        / (se[0] - (1.0 - sp[0]));
    let big_b = (t.unexposed_cases - (1.0 - sp[1]) * (t.unexposed_cases + t.unexposed_noncases))
        / (se[1] - (1.0 - sp[1]));
    Counts2x2 {
        exposed_cases: big_a,
        unexposed_cases: big_b,
        exposed_noncases: (t.exposed_cases + t.exposed_noncases) - big_a,
        unexposed_noncases: (t.unexposed_cases + t.unexposed_noncases) - big_b,
    }
}

/// Corrects a table for misclassification of the exposure, with the
/// sensitivity and specificity among cases and among non-cases.
///
/// # Errors
///
/// [`crate::Error`] when the table is invalid or a pair of sensitivity and
/// specificity is no better than chance.
pub fn correct_exposure(t: &Counts2x2, m: &ExposureMisclass) -> Result<Corrected, Error> {
    t.check()?;
    let (se, sp) = roles::arrays(m.cases, m.noncases)?;
    Ok(Corrected::from_cells(exposure_cells(t, se, sp)))
}

/// Corrects a table for misclassification of the outcome, with the
/// sensitivity and specificity among the exposed and among the unexposed.
///
/// # Errors
///
/// [`crate::Error`] when the table is invalid or a pair of sensitivity and
/// specificity is no better than chance.
pub fn correct_outcome(t: &Counts2x2, m: &OutcomeMisclass) -> Result<Corrected, Error> {
    t.check()?;
    let (se, sp) = roles::arrays(m.exposed, m.unexposed)?;
    Ok(Corrected::from_cells(outcome_cells(t, se, sp)))
}

/// Corrects a table for misclassification of the exposure from the
/// predictive values of the classification among cases and among non-cases.
///
/// # Errors
///
/// [`crate::Error`] when the table is invalid.
pub fn correct_exposure_predictive(
    t: &Counts2x2,
    p: &ByOutcome<Predictive>,
) -> Result<Corrected, Error> {
    t.check()?;
    let ppv = [p.cases.ppv.value(), p.noncases.ppv.value()];
    let npv = [p.cases.npv.value(), p.noncases.npv.value()];
    let big_a = t.exposed_cases * ppv[0] + t.unexposed_cases * (1.0 - npv[0]);
    let big_c = t.exposed_noncases * ppv[1] + t.unexposed_noncases * (1.0 - npv[1]);
    Ok(Corrected::from_cells(Counts2x2 {
        exposed_cases: big_a,
        unexposed_cases: (t.exposed_cases + t.unexposed_cases) - big_a,
        exposed_noncases: big_c,
        unexposed_noncases: (t.exposed_noncases + t.unexposed_noncases) - big_c,
    }))
}

/// Corrects a table for misclassification of the outcome from the
/// predictive values of the outcome classification among the exposed and
/// among the unexposed. The true cases among the exposed are
/// $a \thinspace \mathrm{PPV} + b (1 - \mathrm{NPV})$ with the exposed values, and among the unexposed
/// $c \thinspace \mathrm{PPV} + d (1 - \mathrm{NPV})$ with the unexposed ones.
///
/// # Errors
///
/// [`crate::Error`] when the table is invalid.
pub fn correct_outcome_predictive(
    t: &Counts2x2,
    p: &ByExposure<Predictive>,
) -> Result<Corrected, Error> {
    t.check()?;
    let ppv = [p.exposed.ppv.value(), p.unexposed.ppv.value()];
    let npv = [p.exposed.npv.value(), p.unexposed.npv.value()];
    let big_a = t.exposed_cases * ppv[0] + t.exposed_noncases * (1.0 - npv[0]);
    let big_b = t.unexposed_cases * ppv[1] + t.unexposed_noncases * (1.0 - npv[1]);
    Ok(Corrected::from_cells(Counts2x2 {
        exposed_cases: big_a,
        unexposed_cases: big_b,
        exposed_noncases: (t.exposed_cases + t.exposed_noncases) - big_a,
        unexposed_noncases: (t.unexposed_cases + t.unexposed_noncases) - big_b,
    }))
}

/// Corrects a table for misclassification of the outcome from the positive
/// predictive value and the sensitivity of the outcome classification among
/// the exposed and among the unexposed, as when a validation study reports
/// the share of recorded cases that are real.
///
/// The recorded cases of a group that are real are `PPV` times the recorded,
/// and they are the share `Se` of all real cases, so the true cases are the
/// recorded times $\mathrm{PPV} / \mathrm{Se}$. The specificity this implies differs between
/// groups of different risk. With the same `PPV` and `Se` in both groups the
/// risk ratio is unchanged.
///
/// # Errors
///
/// [`crate::Error`] when the table is invalid or a sensitivity is 0.
pub fn correct_outcome_ppv(t: &Counts2x2, p: &ByExposure<PpvSe>) -> Result<Corrected, Error> {
    t.check()?;
    let (ppv, se) = roles::ppv_se_arrays(p.exposed, p.unexposed)?;
    let big_a = t.exposed_cases * ppv[0] / se[0];
    let big_b = t.unexposed_cases * ppv[1] / se[1];
    Ok(Corrected::from_cells(Counts2x2 {
        exposed_cases: big_a,
        unexposed_cases: big_b,
        exposed_noncases: (t.exposed_cases + t.exposed_noncases) - big_a,
        unexposed_noncases: (t.unexposed_cases + t.unexposed_noncases) - big_b,
    }))
}

/// Corrects a table for misclassification of the exposure from the positive
/// predictive value and the sensitivity of the exposure classification among
/// cases and among non-cases: the truly exposed are the recorded exposed
/// times $\mathrm{PPV} / \mathrm{Se}$, as in [`correct_outcome_ppv`].
///
/// # Errors
///
/// As [`correct_outcome_ppv`].
pub fn correct_exposure_ppv(t: &Counts2x2, p: &ByOutcome<PpvSe>) -> Result<Corrected, Error> {
    t.check()?;
    let (ppv, se) = roles::ppv_se_arrays(p.cases, p.noncases)?;
    let big_a = t.exposed_cases * ppv[0] / se[0];
    let big_c = t.exposed_noncases * ppv[1] / se[1];
    Ok(Corrected::from_cells(Counts2x2 {
        exposed_cases: big_a,
        unexposed_cases: (t.exposed_cases + t.unexposed_cases) - big_a,
        exposed_noncases: big_c,
        unexposed_noncases: (t.exposed_noncases + t.unexposed_noncases) - big_c,
    }))
}

/// Selection probabilities by cell of the table, the probability that a
/// person of that cell is in the table. A correction needs each above 0.
pub type Selection = Cells<Probability>;

/// The four values of `cells` in the order of the parameters of a draw:
/// exposed cases, unexposed cases, exposed non-cases, unexposed non-cases.
const fn selection_order<T: Copy>(cells: &Cells<T>) -> [T; 4] {
    [
        cells.exposed_cases,
        cells.unexposed_cases,
        cells.exposed_noncases,
        cells.unexposed_noncases,
    ]
}

/// The four selection probabilities in the order of [`selection_order`],
/// each checked to be above 0.
fn check_selection(s: &Selection) -> Result<[f64; 4], Error> {
    let p = selection_order(s).map(Probability::value);
    if p.iter().any(|x| *x <= 0.0) {
        return Err(BiasError::Parameter("selection probabilities must be in (0, 1]").into());
    }
    Ok(p)
}

/// The factor $(s_c s_b) / (s_a s_d)$ that the observed odds ratio is
/// multiplied by to correct for selection, with $s_a$ to $s_d$ the selection
/// probabilities of the cells `a` to `d` of the module.
///
/// # Errors
///
/// [`crate::Error`] when a probability is 0.
pub fn selection_bias_factor(s: &Selection) -> Result<f64, Error> {
    let [
        exposed_cases,
        unexposed_cases,
        exposed_noncases,
        unexposed_noncases,
    ] = check_selection(s)?;
    Ok((unexposed_cases * exposed_noncases) / (exposed_cases * unexposed_noncases))
}

/// Corrects a table for selection: each cell is divided by its selection
/// probability.
///
/// # Errors
///
/// [`crate::Error`] when the table is invalid or a probability is 0.
pub fn correct_selection(t: &Counts2x2, s: &Selection) -> Result<Corrected, Error> {
    t.check()?;
    check_selection(s)?;
    Ok(Corrected::from_cells(selection_cells(t, s)))
}

fn selection_cells(t: &Counts2x2, s: &Selection) -> Counts2x2 {
    Counts2x2 {
        exposed_cases: t.exposed_cases / s.exposed_cases.value(),
        unexposed_cases: t.unexposed_cases / s.unexposed_cases.value(),
        exposed_noncases: t.exposed_noncases / s.exposed_noncases.value(),
        unexposed_noncases: t.unexposed_noncases / s.unexposed_noncases.value(),
    }
}

/// The bias factor of an unmeasured binary confounder, `(p1 (R - 1) + 1) / (p0
/// (R - 1) + 1)`: the observed risk ratio divided by it is the adjusted one.
/// `p1` and `p0` are the prevalences of `confounder` among the exposed and the
/// unexposed, and `R` its association with the outcome among the unexposed,
/// read as a risk ratio.
///
/// # Errors
///
/// [`crate::Error`] when the association is not positive and finite.
pub fn confounding_bias_factor(confounder: &Confounder) -> Result<f64, Error> {
    let (p1, p0, rr_cd) = (
        confounder.prevalence_exposed.value(),
        confounder.prevalence_unexposed.value(),
        confounder.association,
    );
    if !(rr_cd > 0.0 && rr_cd.is_finite()) {
        return Err(
            BiasError::Parameter("the confounder-outcome risk ratio must be positive").into(),
        );
    }
    Ok((p1 * (rr_cd - 1.0) + 1.0) / (p0 * (rr_cd - 1.0) + 1.0))
}

/// The correction of a risk difference for exposure that is missed, from
/// [`missed_exposure`].
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MissedExposure {
    /// The true share exposed that the recorded share implies, $p / \mathrm{Se}$.
    pub implied_prevalence: f64,
    /// The factor $(1 - p) / (1 - p / \mathrm{Se})$ that the observed risk difference
    /// is multiplied by; `None` where the implied share is 1 or more, which
    /// no correction fits.
    pub inflation: Option<f64>,
}

impl MissedExposure {
    /// The corrected risk difference, `observed` times the inflation; `None`
    /// where there is no inflation.
    #[must_use]
    pub fn correct(&self, observed: f64) -> Option<f64> {
        self.inflation.map(|inflation| observed * inflation)
    }
}

/// An exposure recorded with no false positives: the share of the cohort
/// recorded as exposed and the sensitivity of the record, the share of the
/// truly exposed that it records.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExposureRecord {
    /// The share recorded as exposed, `p`, below 1.
    pub prevalence: Probability,
    /// The sensitivity of the record, `Se`, above 0.
    pub sensitivity: Probability,
}

/// The correction of a risk difference for exposure recorded as `record`
/// says, where the comparators are everyone not recorded as exposed and so
/// hold the exposed that were missed.
///
/// With $p$ the share recorded as exposed and $\mathrm{Se}$ the sensitivity,
/// the true share is $p / \mathrm{Se}$. The comparators' risk is a mixture
/// pulled toward that of the exposed, and the true difference is the
/// observed one times
///
/// $$
/// \frac{1 - p}{1 - p / \mathrm{Se}},
/// $$
///
/// which is 1 at $\mathrm{Se} = 1$. A true share of 1 or more fits no correction, and
/// [`MissedExposure::inflation`] is then `None`. This is the correction of
/// [`correct_exposure`] with perfect specificity, read off the risk
/// difference alone \[1\].
///
/// ```
/// use epistat_core::Probability;
/// use epistat_epi::bias::{ExposureRecord, missed_exposure};
///
/// let record = ExposureRecord {
///     prevalence: Probability::new(0.3)?,
///     sensitivity: Probability::new(0.8)?,
/// };
/// let m = missed_exposure(record)?;
/// assert_eq!(m.correct(-0.10), Some(-0.10 * (0.7 / (1.0 - 0.3 / 0.8))));
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`crate::Error`] when the sensitivity is 0 or the prevalence is 1.
pub fn missed_exposure(record: ExposureRecord) -> Result<MissedExposure, Error> {
    missed_exposure_values(record.prevalence.value(), record.sensitivity.value())
}

/// [`missed_exposure`] of a prevalence and a sensitivity, each checked.
fn missed_exposure_values(
    observed_prevalence: f64,
    sensitivity: f64,
) -> Result<MissedExposure, Error> {
    if !(sensitivity > 0.0 && sensitivity <= 1.0) {
        return Err(BiasError::Parameter("the sensitivity must be in (0, 1]").into());
    }
    if !(0.0..1.0).contains(&observed_prevalence) {
        return Err(BiasError::Parameter("the observed prevalence must be in [0, 1)").into());
    }
    let implied = observed_prevalence / sensitivity;
    Ok(MissedExposure {
        implied_prevalence: implied,
        inflation: (implied < 1.0).then(|| (1.0 - observed_prevalence) / (1.0 - implied)),
    })
}

/// An effect in the exposed, as a mean or risk difference, corrected for
/// persons recorded as exposed who are not.
///
/// With $\pi$ the positive predictive value of the record, the share of the
/// recorded exposed who are exposed, and $\rho$ the effect that being
/// recorded has on the falsely recorded relative to the effect $\tau$ in the
/// truly exposed, the recorded exposed have the average effect
///
/// $$
/// \tau_{\text{obs}} = \pi \tau + (1 - \pi) \rho \tau, \qquad\text{so}\qquad
/// \tau = \frac{\tau_{\text{obs}}}{\pi + (1 - \pi) \rho}.
/// $$
///
/// At $\rho = 0$ the falsely recorded are unaffected and the correction is
/// $1 / \pi$, the largest for a $\rho$ in $[0, 1]$; at $\rho = 1$, or
/// $\pi = 1$, there is none. The estimate, its standard error and its
/// interval are divided by the same number, so the interval is conditional on
/// $\pi$ and $\rho$ and the p-value does not change. The correction assumes
/// that the falsely recorded are comparable with the comparators as the truly
/// exposed are. Exposed persons among the comparators are the subject of
/// [`missed_exposure`].
///
/// ```
/// use epistat_core::{Estimate, Probability};
/// use epistat_epi::bias::false_exposure;
///
/// let observed = Estimate::point(-10.0);
/// let corrected = false_exposure(&observed, Probability::new(0.625)?, 0.0)?;
/// assert_eq!(corrected.estimate, -16.0);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`crate::Error`] when $\pi + (1 - \pi) \rho$ is not positive and finite,
/// and for an estimate on another scale than [`Scale::Identity`].
pub fn false_exposure(
    observed: &Estimate,
    predictive_value: Probability,
    effect_ratio: f64,
) -> Result<Estimate, Error> {
    if observed.scale != Scale::Identity {
        return Err(BiasError::Parameter("the effect must be a difference").into());
    }
    let share = predictive_value.value();
    let share = share + (1.0 - share) * effect_ratio;
    if !(share > 0.0 && share.is_finite()) {
        return Err(BiasError::Parameter(
            "the average effect must be a positive multiple of that in the truly exposed",
        )
        .into());
    }
    let mut corrected = *observed;
    corrected.estimate /= share;
    corrected.se = observed.se.map(|se| se / share);
    if let Some(interval) = &mut corrected.interval {
        interval.lower = interval.lower.map(|lower| lower / share);
        interval.upper = interval.upper.map(|upper| upper / share);
    }
    Ok(corrected)
}

/// The measure of a confounding analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfoundingMeasure {
    /// The risk ratio.
    RiskRatio,
    /// The odds ratio.
    OddsRatio,
    /// The risk difference.
    RiskDifference,
}

/// The assumed confounder: its association with the outcome among the
/// unexposed, as a risk ratio, an odds ratio or a risk difference as the
/// measure says, and its prevalence among the exposed and unexposed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Confounder {
    /// The association with the outcome among the unexposed.
    pub association: f64,
    /// The prevalence among the exposed.
    pub prevalence_exposed: Probability,
    /// The prevalence among the unexposed.
    pub prevalence_unexposed: Probability,
}

/// A table adjusted for an unmeasured binary confounder.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Confounded {
    /// The crude measure of the table.
    pub crude: f64,
    /// The adjusted measure by standardised morbidity ratio, for the ratios.
    pub adjusted_smr: Option<f64>,
    /// The adjusted measure by Mantel-Haenszel weighting.
    pub adjusted_mh: f64,
    /// The cells of persons with the confounder.
    pub present: Counts2x2,
    /// The cells of persons without it.
    pub absent: Counts2x2,
}

/// Splits a table by an unmeasured binary confounder and adjusts the crude
/// measure for it. With the risk ratio the adjusted value is the crude one
/// divided by [`confounding_bias_factor`].
///
/// # Errors
///
/// [`crate::Error`] when the table or a parameter is invalid, or the parameters
/// give a negative cell in a stratum ([`crate::Error`]).
pub fn adjust_confounding(
    t: &Counts2x2,
    measure: ConfoundingMeasure,
    c: &Confounder,
) -> Result<Confounded, Error> {
    t.check()?;
    let (prevalence_exposed, prevalence_unexposed) =
        (c.prevalence_exposed.value(), c.prevalence_unexposed.value());
    if measure != ConfoundingMeasure::RiskDifference
        && !(c.association > 0.0 && c.association.is_finite())
    {
        return Err(
            BiasError::Parameter("the confounder-outcome association must be positive").into(),
        );
    }
    if !c.association.is_finite() {
        return Err(BiasError::Parameter("the association must be finite").into());
    }
    let (a, b, cc, d) = (
        t.exposed_cases,
        t.unexposed_cases,
        t.exposed_noncases,
        t.unexposed_noncases,
    );
    let r = c.association;
    let (present, absent, crude, smr, mh) = match measure {
        ConfoundingMeasure::RiskRatio => {
            let m1 = (a + cc) * prevalence_exposed;
            let n1 = (b + d) * prevalence_unexposed;
            let a1 = (r * m1 * a) / (r * m1 + (a + cc) - m1);
            let b1 = (r * n1 * b) / (r * n1 + (b + d) - n1);
            let (c1, d1) = (m1 - a1, n1 - b1);
            let (m0, n0) = (a + cc - m1, b + d - n1);
            let (a0, b0, c0, d0) = (a - a1, b - b1, cc - c1, d - d1);
            let smr = a / ((m1 * b1 / n1) + (m0 * b0 / n0));
            let mh = (a1 * n1 / (m1 + n1) + a0 * n0 / (m0 + n0))
                / (b1 * m1 / (m1 + n1) + b0 * m0 / (m0 + n0));
            (
                Counts2x2 {
                    exposed_cases: a1,
                    unexposed_cases: b1,
                    exposed_noncases: c1,
                    unexposed_noncases: d1,
                },
                Counts2x2 {
                    exposed_cases: a0,
                    unexposed_cases: b0,
                    exposed_noncases: c0,
                    unexposed_noncases: d0,
                },
                t.risk_ratio(),
                Some(smr),
                mh,
            )
        }
        ConfoundingMeasure::OddsRatio => {
            let c1 = cc * prevalence_exposed;
            let d1 = d * prevalence_unexposed;
            let a1 = (r * c1 * a) / (r * c1 + cc - c1);
            let b1 = (r * d1 * b) / (r * d1 + d - d1);
            let (c0, d0) = (cc - c1, d - d1);
            let (a0, b0) = (a - a1, b - b1);
            let (m1, n1) = (a1 + c1, b1 + d1);
            let (m0, n0) = (a0 + c0, b0 + d0);
            let smr = a / ((c1 * b1 / d1) + (c0 * b0 / d0));
            let mh = (a1 * d1 / (m1 + n1) + a0 * d0 / (m0 + n0))
                / (b1 * c1 / (m1 + n1) + b0 * c0 / (m0 + n0));
            (
                Counts2x2 {
                    exposed_cases: a1,
                    unexposed_cases: b1,
                    exposed_noncases: c1,
                    unexposed_noncases: d1,
                },
                Counts2x2 {
                    exposed_cases: a0,
                    unexposed_cases: b0,
                    exposed_noncases: c0,
                    unexposed_noncases: d0,
                },
                t.odds_ratio(),
                Some(smr),
                mh,
            )
        }
        ConfoundingMeasure::RiskDifference => {
            let m1 = (a + cc) * prevalence_exposed;
            let n1 = (b + d) * prevalence_unexposed;
            let (m0, n0) = (a + cc - m1, b + d - n1);
            let a1 = (r * m1 * m0 + m1 * a) / (a + cc);
            let b1 = (r * n1 * n0 + n1 * b) / (b + d);
            let (c1, d1) = (m1 - a1, n1 - b1);
            let (a0, b0, c0, d0) = (a - a1, b - b1, cc - c1, d - d1);
            let mh = (((a1 * n1 - b1 * m1) / (m1 + n1)) + ((a0 * n0 - b0 * m0) / (m0 + n0)))
                / ((m1 * n1 / (m1 + n1)) + (m0 * n0 / (m0 + n0)));
            (
                Counts2x2 {
                    exposed_cases: a1,
                    unexposed_cases: b1,
                    exposed_noncases: c1,
                    unexposed_noncases: d1,
                },
                Counts2x2 {
                    exposed_cases: a0,
                    unexposed_cases: b0,
                    exposed_noncases: c0,
                    unexposed_noncases: d0,
                },
                t.risk_difference(),
                None,
                mh,
            )
        }
    };
    let cells = [present, absent].map(|s| {
        [
            s.exposed_cases,
            s.unexposed_cases,
            s.exposed_noncases,
            s.unexposed_noncases,
        ]
    });
    if cells.iter().flatten().any(|x| x.is_nan() || *x < 0.0) {
        return Err(BiasError::NegativeCell.into());
    }
    let crude = crude.ok_or(BiasError::Table("the crude measure is undefined"))?;
    Ok(Confounded {
        crude,
        adjusted_smr: smr,
        adjusted_mh: mh,
        present,
        absent,
    })
}

/// A distribution for a bias parameter.
///
/// Each is sampled by its quantile function at a uniform draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Dist {
    /// A fixed value.
    Constant(f64),
    /// Uniform on `[lo, hi]`.
    Uniform {
        /// Lower limit.
        lo: f64,
        /// Upper limit.
        hi: f64,
    },
    /// Triangular with the given mode.
    Triangular {
        /// Lower limit.
        lo: f64,
        /// Mode.
        mode: f64,
        /// Upper limit.
        hi: f64,
    },
    /// Trapezoidal: rising from `a` to `b`, flat to `c`, falling to `d`.
    Trapezoidal {
        /// Lower limit.
        a: f64,
        /// Start of the flat part.
        b: f64,
        /// End of the flat part.
        c: f64,
        /// Upper limit.
        d: f64,
    },
    /// A normal distribution truncated to `[lo, hi]`.
    TruncatedNormal {
        /// Lower limit.
        lo: f64,
        /// Upper limit.
        hi: f64,
        /// Mean of the untruncated normal.
        mean: f64,
        /// Standard deviation of the untruncated normal.
        sd: f64,
    },
    /// The logistic transform of a normal variate, on `(0, 1)`.
    LogitNormal {
        /// Mean on the logit scale.
        mean: f64,
        /// Standard deviation on the logit scale.
        sd: f64,
    },
    /// Beta with shapes `alpha` and `beta`.
    Beta {
        /// First shape.
        alpha: f64,
        /// Second shape.
        beta: f64,
    },
    /// The exponential of a normal variate, on `(0, inf)`.
    LogNormal {
        /// Mean of the log.
        mu: f64,
        /// Standard deviation of the log.
        sigma: f64,
    },
}

impl Dist {
    /// Checks the parameters.
    ///
    /// # Errors
    ///
    /// [`crate::Error`] when they do not define a distribution.
    pub fn validate(&self) -> Result<(), Error> {
        let ok = match *self {
            Self::Constant(x) => x.is_finite(),
            Self::Uniform { lo, hi } => lo.is_finite() && hi.is_finite() && lo < hi,
            Self::Triangular { lo, mode, hi } => {
                [lo, mode, hi].iter().all(|x| x.is_finite()) && lo <= mode && mode <= hi && lo < hi
            }
            Self::Trapezoidal { a, b, c, d } => {
                [a, b, c, d].iter().all(|x| x.is_finite()) && a <= b && b <= c && c <= d && a < d
            }
            Self::TruncatedNormal { lo, hi, mean, sd } => {
                [lo, hi, mean].iter().all(|x| x.is_finite())
                    && lo < hi
                    && sd > 0.0
                    && sd.is_finite()
            }
            Self::LogitNormal { mean, sd }
            | Self::LogNormal {
                mu: mean,
                sigma: sd,
            } => mean.is_finite() && sd >= 0.0 && sd.is_finite(),
            Self::Beta { alpha, beta } => {
                alpha > 0.0 && beta > 0.0 && alpha.is_finite() && beta.is_finite()
            }
        };
        if ok {
            Ok(())
        } else {
            Err(BiasError::Parameter("a distribution has invalid parameters").into())
        }
    }

    /// The quantile at `u`, in `[0, 1]`, or `None` when it cannot be computed.
    #[must_use]
    pub fn quantile(&self, u: f64) -> Option<f64> {
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        match *self {
            Self::Constant(x) => Some(x),
            Self::Uniform { lo, hi } => Some(lo + u * (hi - lo)),
            Self::Triangular { lo, mode, hi } => {
                let split = (mode - lo) / (hi - lo);
                Some(if u < split {
                    lo + (u * (hi - lo) * (mode - lo)).sqrt()
                } else {
                    hi - ((1.0 - u) * (hi - lo) * (hi - mode)).sqrt()
                })
            }
            Self::Trapezoidal { a, b, c, d } => {
                // The density is `h` on [b, c] and rises or falls linearly to
                // zero at `a` and `d`.
                let h = 2.0 / ((d + c) - (a + b));
                let rise = h * (b - a) / 2.0;
                let flat = rise + h * (c - b);
                Some(if u < rise {
                    a + (2.0 * u * (b - a) / h).sqrt()
                } else if u <= flat {
                    b + (u - rise) / h
                } else {
                    d - (2.0 * (1.0 - u) * (d - c) / h).sqrt()
                })
            }
            Self::TruncatedNormal { lo, hi, mean, sd } => {
                let z = finite(normal::truncated_quantile(
                    u,
                    (lo - mean) / sd,
                    (hi - mean) / sd,
                ))?;
                Some((mean + sd * z).clamp(lo, hi))
            }
            Self::LogitNormal { mean, sd } => {
                let x = mean + sd * normal::quantile(u);
                Some(epistat_stats::logistic::expit(x))
            }
            Self::Beta { alpha, beta } => finite(beta::quantile(u, alpha, beta)),
            Self::LogNormal { mu, sigma } => Some(math::exp(mu + sigma * normal::quantile(u))),
        }
    }

    fn draw(&self, stream: &mut Stream) -> Option<f64> {
        self.quantile(stream.uniform())
    }
}

/// How a pair of bias parameters, one for each of the two strata of `S`, is
/// drawn.
///
/// `S` names the strata: [`ByOutcome`] for a misclassified exposure (cases
/// and non-cases), [`ByExposure`] for a misclassified outcome and for a
/// confounder's prevalence (the exposed and the unexposed), and
/// [`ByRateCell`] for the exposure of a rate table (events and person-time),
/// each holding a [`Dist`] per stratum. Parameters written for one analysis
/// therefore do not compile for another.
///
/// ```
/// use epistat_epi::bias::{ByOutcome, Dist, Pair};
///
/// let se: Pair<ByOutcome<Dist>> = Pair::Independent(ByOutcome {
///     cases: Dist::Uniform { lo: 0.75, hi: 0.85 },
///     noncases: Dist::Uniform { lo: 0.7, hi: 0.8 },
/// });
/// let sp = Pair::<ByOutcome<Dist>>::Same(Dist::Uniform { lo: 0.95, hi: 1.0 });
/// # let _ = (se, sp);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pair<S> {
    /// One draw used for both strata: a non-differential parameter.
    Same(Dist),
    /// Independent draws, the first stratum first.
    Independent(S),
    /// Draws with a correlation `rho` on the normal scale, a Gaussian copula.
    Correlated {
        /// The distributions of the two strata.
        dists: S,
        /// The correlation, strictly between 0 and 1.
        rho: f64,
    },
}

impl<S: Strata> Pair<S> {
    fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Same(d) => d.validate(),
            Self::Independent(ds) => ds.dists().iter().try_for_each(Dist::validate),
            Self::Correlated { dists, rho } => {
                let dists = dists.dists();
                if !(*rho > 0.0 && *rho < 1.0) {
                    return Err(BiasError::Parameter("a correlation must be in (0, 1)").into());
                }
                if dists.iter().any(|d| matches!(d, Dist::Constant(_))) {
                    return Err(BiasError::Parameter(
                        "a constant cannot be correlated with another draw",
                    )
                    .into());
                }
                dists.iter().try_for_each(Dist::validate)
            }
        }
    }

    /// The parameters of the two strata, the first stratum first.
    fn draw(&self, stream: &mut Stream) -> Option<[f64; 2]> {
        match self {
            Self::Same(d) => d.draw(stream).map(|x| [x, x]),
            Self::Independent(ds) => {
                let [d0, d1] = ds.dists();
                Some([d0.draw(stream)?, d1.draw(stream)?])
            }
            Self::Correlated { dists, rho } => {
                let dists = dists.dists();
                let z0 = stream.normal();
                let z1 = rho * z0 + (1.0 - rho * rho).sqrt() * stream.normal();
                Some([
                    dists[0].quantile(normal::cdf(z0))?,
                    dists[1].quantile(normal::cdf(z1))?,
                ])
            }
        }
    }
}

epistat_core::spec! {
    /// Options of a probabilistic bias analysis.
    ///
    /// `new` takes the draws and their root seed, since the seed is the
    /// caller's, and the setters set the rest.
    ///
    /// ```
    /// use epistat_core::{Bootstrap, Level, Seed};
    /// use epistat_epi::bias::ProbOptions;
    ///
    /// let opts = ProbOptions::new(Bootstrap::new(10_000, Seed(2026)))
    ///     .random_error(true)
    ///     .level(Level::alpha(0.05)?);
    /// assert!(*opts.get_random_error());
    /// # Ok::<(), epistat_core::InputError>(())
    /// ```
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct ProbOptions {
        required {
            /// The number of draws, `bootstrap.replicates`, and their root
            /// seed: draw `r` uses `Stream::for_replicate(bootstrap.seed, r)`.
            bootstrap / get_bootstrap: Bootstrap, r "reps";
        }
        optional {
            /// Whether to add the sampling error of the table to the
            /// systematic error. Default false.
            random_error / get_random_error: bool = false, r _;
            /// The level of the limits: they are the percentiles at
            /// [`Level::lower_probability`] and [`Level::upper_probability`].
            /// `Level::alpha(0.05)` gives the 2.5 and 97.5 percentiles, as
            /// `episensr`'s `alpha = 0.05`. Default 95%.
            level / get_level: Level = Level::P95, r "alpha";
        }
    }
}

/// The misclassified variable of a probabilistic correction, with the
/// distributions of its sensitivity and specificity in the strata that the
/// variable defines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Misclassification {
    /// The exposure, with its sensitivity and specificity among the cases
    /// and among the non-cases.
    Exposure {
        /// The sensitivities.
        se: Pair<ByOutcome<Dist>>,
        /// The specificities.
        sp: Pair<ByOutcome<Dist>>,
    },
    /// The outcome, with its sensitivity and specificity among the exposed
    /// and among the unexposed.
    Outcome {
        /// The sensitivities.
        se: Pair<ByExposure<Dist>>,
        /// The specificities.
        sp: Pair<ByExposure<Dist>>,
    },
}

impl Misclassification {
    /// Which variable is misclassified.
    #[must_use]
    pub const fn kind(&self) -> Kind {
        match self {
            Self::Exposure { .. } => Kind::Exposure,
            Self::Outcome { .. } => Kind::Outcome,
        }
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        match self {
            Self::Exposure { se, sp } => {
                se.validate()?;
                sp.validate()
            }
            Self::Outcome { se, sp } => {
                se.validate()?;
                sp.validate()
            }
        }
    }

    /// The sensitivities and then the specificities of one draw, each in the
    /// order of the strata.
    pub(crate) fn draw(&self, stream: &mut Stream) -> Option<([f64; 2], [f64; 2])> {
        match self {
            Self::Exposure { se, sp } => Some((se.draw(stream)?, sp.draw(stream)?)),
            Self::Outcome { se, sp } => Some((se.draw(stream)?, sp.draw(stream)?)),
        }
    }

    /// The names of the four parameters of a draw.
    pub(crate) fn names(&self) -> [String; 4] {
        match self {
            Self::Exposure { .. } => parameter_names::<ByOutcome<Dist>>(),
            Self::Outcome { .. } => parameter_names::<ByExposure<Dist>>(),
        }
    }
}

/// `sensitivity` and `specificity` in each stratum of `S`: `sensitivity
/// cases`, `sensitivity non-cases`, `specificity cases` and `specificity
/// non-cases` for [`ByOutcome`].
pub(crate) fn parameter_names<S: Strata>() -> [String; 4] {
    let [first, second] = <S as roles::sealed::Sealed>::NAMES;
    [
        format!("sensitivity {first}"),
        format!("sensitivity {second}"),
        format!("specificity {first}"),
        format!("specificity {second}"),
    ]
}

/// The result of a probabilistic bias analysis, for the risk ratio, the odds
/// ratio and the risk difference, with every draw.
///
/// Each summary is the median of the draws kept with their percentiles as
/// the interval, `None` when a value kept is NaN. The summaries with random
/// error are also `None` when it was not requested.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ProbResult {
    risk_ratio: Option<Estimate>,
    odds_ratio: Option<Estimate>,
    risk_difference: Option<Estimate>,
    risk_ratio_total: Option<Estimate>,
    odds_ratio_total: Option<Estimate>,
    risk_difference_total: Option<Estimate>,
    n_draws_used: usize,
    n_discarded: usize,
    draws: Draws<Measures>,
}

impl ProbResult {
    /// The risk ratio with systematic error only.
    #[must_use]
    pub fn risk_ratio(&self) -> Option<&Estimate> {
        self.risk_ratio.as_ref()
    }

    /// The odds ratio with systematic error only.
    #[must_use]
    pub fn odds_ratio(&self) -> Option<&Estimate> {
        self.odds_ratio.as_ref()
    }

    /// The risk difference with systematic error only.
    #[must_use]
    pub fn risk_difference(&self) -> Option<&Estimate> {
        self.risk_difference.as_ref()
    }

    /// The risk ratio with systematic and random error.
    #[must_use]
    pub fn risk_ratio_total(&self) -> Option<&Estimate> {
        self.risk_ratio_total.as_ref()
    }

    /// The odds ratio with systematic and random error.
    #[must_use]
    pub fn odds_ratio_total(&self) -> Option<&Estimate> {
        self.odds_ratio_total.as_ref()
    }

    /// The risk difference with systematic and random error.
    #[must_use]
    pub fn risk_difference_total(&self) -> Option<&Estimate> {
        self.risk_difference_total.as_ref()
    }

    /// The draws kept.
    #[must_use]
    pub const fn n_draws_used(&self) -> usize {
        self.n_draws_used
    }

    /// The draws discarded because a parameter or a corrected cell was out of
    /// range.
    #[must_use]
    pub const fn n_discarded(&self) -> usize {
        self.n_discarded
    }

    /// Every draw, kept or discarded, in the order drawn.
    #[must_use]
    pub const fn draws(&self) -> &Draws<Measures> {
        &self.draws
    }
}

/// The corrected measures of one draw.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Measures {
    /// The risk ratio.
    pub risk_ratio: f64,
    /// The odds ratio.
    pub odds_ratio: f64,
    /// The risk difference.
    pub risk_difference: f64,
}

/// Every draw of a probabilistic bias analysis, in the order drawn, so that
/// draw `r` is the one made from `replicate_seed(seed, r)`.
///
/// The parameters of draw `r` are `parameters[r * names.len()..(r + 1) *
/// names.len()]`, in the order of `names`; a parameter that could not be
/// drawn is `None`. A discarded draw has `None` among the corrected values.
/// The memory is about `16 names.len() + 48` bytes a draw.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Draws<M> {
    /// The names of the bias parameters.
    pub names: Vec<String>,
    /// The bias parameters of every draw, `names.len()` a draw.
    pub parameters: Vec<Option<f64>>,
    /// The corrected value of every draw with systematic error only.
    pub systematic: Vec<Option<M>>,
    /// The corrected value of every draw with systematic and random error,
    /// empty when random error was not requested.
    pub total: Vec<Option<M>>,
}

impl<M> Draws<M> {
    fn new(names: Vec<String>, draws: usize, random_error: bool) -> Self {
        Self {
            parameters: Vec::with_capacity(names.len() * draws),
            names,
            systematic: Vec::with_capacity(draws),
            total: if random_error {
                Vec::with_capacity(draws)
            } else {
                Vec::new()
            },
        }
    }

    /// Appends the parameters of one draw, NaN marking one not drawn.
    fn push_parameters(&mut self, parameters: &[f64]) {
        self.parameters
            .extend(parameters.iter().map(|&p| (!p.is_nan()).then_some(p)));
    }

    /// The number of draws.
    #[must_use]
    pub fn len(&self) -> usize {
        self.systematic.len()
    }

    /// Whether there are no draws.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.systematic.is_empty()
    }

    /// The parameters of draw `r`, in the order of `names`.
    ///
    /// # Panics
    ///
    /// When `r` is not below [`Draws::len`].
    #[must_use]
    pub fn parameters_of(&self, r: usize) -> &[Option<f64>] {
        let k = self.names.len();
        &self.parameters[r * k..(r + 1) * k]
    }
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| (*s).to_owned()).collect()
}

/// Which variable is misclassified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The exposure: strata are cases and non-cases.
    Exposure,
    /// The outcome: strata are exposed and unexposed.
    Outcome,
}

/// The corrected values of one draw: systematic, and total when random error
/// is added.
struct Draw {
    systematic: Measures,
    total: Option<Measures>,
}

struct Collector {
    draws: Draws<Measures>,
    random_error: bool,
    discarded: usize,
}

impl Collector {
    fn new(names: Vec<String>, opts: &ProbOptions) -> Self {
        Self {
            draws: Draws::new(names, opts.bootstrap.replicates, opts.random_error),
            random_error: opts.random_error,
            discarded: 0,
        }
    }

    fn push(&mut self, parameters: &[f64], d: Option<Draw>) {
        self.draws.push_parameters(parameters);
        match d {
            Some(d)
                if d.systematic.risk_ratio.is_finite() && d.systematic.odds_ratio.is_finite() =>
            {
                self.draws.systematic.push(Some(d.systematic));
                if self.random_error {
                    self.draws.total.push(d.total);
                }
            }
            _ => {
                self.discarded += 1;
                self.draws.systematic.push(None);
                if self.random_error {
                    self.draws.total.push(None);
                }
            }
        }
    }

    fn finish(self, level: Level) -> Result<ProbResult, Error> {
        let kept: Vec<Measures> = self.draws.systematic.iter().flatten().copied().collect();
        if kept.is_empty() {
            return Err(BiasError::NoValidDraws {
                discarded: self.discarded,
            }
            .into());
        }
        let totals: Vec<Measures> = self.draws.total.iter().flatten().copied().collect();
        let total = self.random_error && !totals.is_empty();
        let pick = |values: &[Measures], f: fn(&Measures) -> f64| -> Option<Estimate> {
            let mut v: Vec<f64> = values.iter().map(f).collect();
            summarise(&mut v, level)
        };
        Ok(ProbResult {
            risk_ratio: pick(&kept, |m| m.risk_ratio),
            odds_ratio: pick(&kept, |m| m.odds_ratio),
            risk_difference: pick(&kept, |m| m.risk_difference),
            risk_ratio_total: total.then(|| pick(&totals, |m| m.risk_ratio)).flatten(),
            odds_ratio_total: total.then(|| pick(&totals, |m| m.odds_ratio)).flatten(),
            risk_difference_total: total
                .then(|| pick(&totals, |m| m.risk_difference))
                .flatten(),
            n_draws_used: kept.len(),
            n_discarded: self.discarded,
            draws: self.draws,
        })
    }
}

/// The median of `values` with the percentiles of `level` as its interval,
/// `None` when a value is NaN.
fn summarise(values: &mut [f64], level: Level) -> Option<Estimate> {
    values.sort_unstable_by(f64::total_cmp);
    let median = type7(values, 0.5)?;
    let lower = type7(values, level.lower_probability());
    let upper = type7(values, level.upper_probability());
    Some(Estimate::point(median).with_interval(interval(lower, upper, level)))
}

/// `draw` of every replicate, in replicate order, replicate `r` reading the
/// stream `Stream::for_replicate(bootstrap.seed, r)`. The replicates run in
/// parallel; each reads only its own stream, so the values do not depend on
/// the threads.
pub(crate) fn replicates<T: Send>(
    bootstrap: Bootstrap,
    draw: impl Fn(&mut Stream) -> T + Sync,
) -> Vec<T> {
    (0..bootstrap.replicates)
        .into_par_iter()
        .map(|r| draw(&mut Stream::for_replicate(bootstrap.seed, r as u64)))
        .collect()
}

fn check_options(o: &ProbOptions) -> Result<(), Error> {
    if o.bootstrap.replicates == 0 {
        return Err(BiasError::Parameter("the number of draws must be positive").into());
    }
    Ok(())
}

/// A binomial variate by splitting at a beta variate: with
/// $x \sim \mathrm{Beta}(k, n + 1 - k)$ for $k = 1 + \lfloor n / 2 \rfloor$, the
/// $k$-th smallest of $n$ uniforms, the count of uniforms below $p$ is $k$
/// plus a binomial on the larger half when $x \lt p$, and a binomial on the
/// smaller half otherwise. Exact, and logarithmic in $n$ in beta draws.
fn binomial(stream: &mut Stream, mut n: u64, mut p: f64) -> Option<u64> {
    if !(0.0..=1.0).contains(&p) {
        return None;
    }
    let mut k = 0_u64;
    while n > 10 {
        let half = 1 + n / 2;
        let x = stream.beta(half as f64, (n + 1 - half) as f64).ok()?;
        if x >= p {
            n = half - 1;
            p /= x;
        } else {
            k += half;
            n -= half;
            p = (p - x) / (1.0 - x);
        }
    }
    for _ in 0..n {
        if stream.uniform() < p {
            k += 1;
        }
    }
    Some(k)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "cells are checked to be whole non-negative counts before they are used as counts"
)]
fn count(x: f64) -> u64 {
    x as u64
}

fn measures(t: &Counts2x2) -> Option<Measures> {
    Some(Measures {
        risk_ratio: t.risk_ratio()?,
        odds_ratio: t.odds_ratio()?,
        risk_difference: t.risk_difference()?,
    })
}

/// The standard error of the risk difference of a table.
fn rd_standard_error(t: &Counts2x2) -> f64 {
    (t.exposed_cases * t.exposed_noncases / math::powi(t.exposed_cases + t.exposed_noncases, 3)
        + t.unexposed_cases * t.unexposed_noncases
            / math::powi(t.unexposed_cases + t.unexposed_noncases, 3))
    .sqrt()
}

/// The measures shifted by the sampling error `z` times the standard errors
/// `se` of the log risk ratio, the log odds ratio and the risk difference.
fn shifted(m: &Measures, z: f64, se: [f64; 3]) -> Measures {
    Measures {
        risk_ratio: math::exp(math::ln(m.risk_ratio) - z * se[0]),
        odds_ratio: math::exp(math::ln(m.odds_ratio) - z * se[1]),
        risk_difference: m.risk_difference - z * se[2],
    }
}

fn positive_cells(t: &Counts2x2) -> bool {
    [
        t.exposed_cases,
        t.unexposed_cases,
        t.exposed_noncases,
        t.unexposed_noncases,
    ]
    .iter()
    .all(|x| *x > 0.0)
}

/// The standard errors of the log risk ratio, the log odds ratio and the risk
/// difference of a table.
fn standard_errors(t: &Counts2x2) -> [f64; 3] {
    let rr = (1.0 / t.exposed_cases + 1.0 / t.unexposed_cases
        - 1.0 / (t.exposed_cases + t.exposed_noncases)
        - 1.0 / (t.unexposed_cases + t.unexposed_noncases))
        .sqrt();
    let or = (1.0 / t.exposed_cases
        + 1.0 / t.unexposed_cases
        + 1.0 / t.exposed_noncases
        + 1.0 / t.unexposed_noncases)
        .sqrt();
    [rr, or, rd_standard_error(t)]
}

/// A probabilistic correction for misclassification of the exposure or the
/// outcome.
///
/// `misclassification` holds the distributions of the sensitivity and
/// specificity in the two strata, cases and non-cases for the exposure and
/// the exposed and the unexposed for the outcome, as the fields of
/// [`ExposureMisclass`] and [`OutcomeMisclass`] are. See the module
/// documentation for the draws and the random error. The parameters of each
/// draw are named by stratum: `sensitivity cases`, `sensitivity non-cases`,
/// `specificity cases` and `specificity non-cases` for the exposure, and
/// `exposed` and `unexposed` in place of the strata for the outcome.
///
/// # Errors
///
/// [`crate::Error`] when the table, a distribution or an option is invalid, when
/// random error is requested for a table with fractional cells, and
/// [`crate::Error`] when every draw is discarded.
pub fn probabilistic_misclass(
    t: &Counts2x2,
    misclassification: &Misclassification,
    opts: &ProbOptions,
) -> Result<ProbResult, Error> {
    t.check()?;
    misclassification.validate()?;
    check_options(opts)?;
    if opts.random_error && !t.is_integer() {
        return Err(BiasError::Table("random error needs whole counts").into());
    }
    let mut out = Collector::new(misclassification.names().to_vec(), opts);
    let per_replicate = replicates(opts.bootstrap, |stream| {
        let mut parameters = [f64::NAN; 4];
        let draw = misclass_draw(
            t,
            misclassification,
            opts.random_error,
            stream,
            &mut parameters,
        );
        (parameters, draw)
    });
    for (parameters, draw) in per_replicate {
        out.push(&parameters, draw);
    }
    out.finish(opts.level)
}

fn misclass_draw(
    t: &Counts2x2,
    misclassification: &Misclassification,
    random_error: bool,
    stream: &mut Stream,
    parameters: &mut [f64; 4],
) -> Option<Draw> {
    let kind = misclassification.kind();
    let (se, sp) = misclassification.draw(stream)?;
    parameters[..2].copy_from_slice(&se);
    parameters[2..].copy_from_slice(&sp);
    if se.iter().chain(&sp).any(|x| !(0.0..=1.0).contains(x))
        || se.iter().zip(&sp).any(|(e, p)| e - (1.0 - p) <= 0.0)
    {
        return None;
    }
    let cells = match kind {
        Kind::Exposure => exposure_cells(t, se, sp),
        Kind::Outcome => outcome_cells(t, se, sp),
    };
    if !positive_cells(&cells) {
        return None;
    }
    let systematic = measures(&cells)?;
    if !random_error {
        return Some(Draw {
            systematic,
            total: None,
        });
    }
    // Strata 0 and 1 hold the cells (A, B) and (C, D) for the exposure, and
    // (A, C) and (B, D) for the outcome.
    let (true_0, rest_0, true_1, rest_1) = match kind {
        Kind::Exposure => (
            cells.exposed_cases,
            cells.unexposed_cases,
            cells.exposed_noncases,
            cells.unexposed_noncases,
        ),
        Kind::Outcome => (
            cells.exposed_cases,
            cells.exposed_noncases,
            cells.unexposed_cases,
            cells.unexposed_noncases,
        ),
    };
    let prevalence = [
        stream.beta(true_0, rest_0).ok()?,
        stream.beta(true_1, rest_1).ok()?,
    ];
    let mut reclassified = [0_u64; 2];
    for k in 0..2 {
        let (p, s_e, s_p) = (prevalence[k], se[k], sp[k]);
        let ppv = (s_e * p) / (s_e * p + (1.0 - s_p) * (1.0 - p));
        let npv = (s_p * (1.0 - p)) / ((1.0 - s_e) * p + s_p * (1.0 - p));
        // Observed cells of the stratum: those classified positive and negative.
        let (pos, neg) = match (kind, k) {
            (Kind::Exposure, 0) => (t.exposed_cases, t.unexposed_cases),
            (Kind::Exposure, _) => (t.exposed_noncases, t.unexposed_noncases),
            (Kind::Outcome, 0) => (t.exposed_cases, t.exposed_noncases),
            (Kind::Outcome, _) => (t.unexposed_cases, t.unexposed_noncases),
        };
        reclassified[k] =
            binomial(stream, count(pos), ppv)? + binomial(stream, count(neg), 1.0 - npv)?;
    }
    let totals = match kind {
        Kind::Exposure => [
            t.exposed_cases + t.unexposed_cases,
            t.exposed_noncases + t.unexposed_noncases,
        ],
        Kind::Outcome => [
            t.exposed_cases + t.exposed_noncases,
            t.unexposed_cases + t.unexposed_noncases,
        ],
    };
    let stratum = [
        (reclassified[0] as f64, totals[0] - reclassified[0] as f64),
        (reclassified[1] as f64, totals[1] - reclassified[1] as f64),
    ];
    let again = match kind {
        Kind::Exposure => Counts2x2 {
            exposed_cases: stratum[0].0,
            unexposed_cases: stratum[0].1,
            exposed_noncases: stratum[1].0,
            unexposed_noncases: stratum[1].1,
        },
        Kind::Outcome => Counts2x2 {
            exposed_cases: stratum[0].0,
            unexposed_cases: stratum[1].0,
            exposed_noncases: stratum[0].1,
            unexposed_noncases: stratum[1].1,
        },
    };
    if !positive_cells(&again) {
        return None;
    }
    let reclassified_measures = measures(&again)?;
    let z = stream.normal();
    Some(Draw {
        systematic,
        total: Some(shifted(&reclassified_measures, z, standard_errors(&again))),
    })
}

/// A probabilistic correction for selection: `s` holds the distribution of the
/// selection probability of each cell, drawn independently. The parameters
/// of each draw are named `selection exposed cases`, `selection unexposed
/// cases`, `selection exposed non-cases` and `selection unexposed non-cases`,
/// in that order.
///
/// # Errors
///
/// As [`probabilistic_misclass`], without the restriction on counts.
pub fn probabilistic_selection(
    t: &Counts2x2,
    s: &Cells<Dist>,
    opts: &ProbOptions,
) -> Result<ProbResult, Error> {
    t.check()?;
    selection_order(s).iter().try_for_each(Dist::validate)?;
    check_options(opts)?;
    let observed = (t.risk_ratio(), t.odds_ratio());
    let (Some(_), Some(_)) = observed else {
        return Err(BiasError::Table("the observed measures are undefined").into());
    };
    let se_log = standard_errors(t);
    let mut out = Collector::new(names(&SELECTION_NAMES), opts);
    let per_replicate = replicates(opts.bootstrap, |stream| {
        let mut parameters = [f64::NAN; 4];
        let draw = (|| {
            let p = draw_selection(s, stream, &mut parameters)?;
            let systematic = measures(&selection_cells(t, &p))?;
            let total = opts
                .random_error
                .then(|| shifted(&systematic, stream.normal(), se_log));
            Some(Draw { systematic, total })
        })();
        (parameters, draw)
    });
    for (parameters, draw) in per_replicate {
        out.push(&parameters, draw);
    }
    out.finish(opts.level)
}

/// Draws the four selection probabilities into `parameters`, `None` when one
/// cannot be drawn or is outside `(0, 1]`.
fn draw_selection(
    s: &Cells<Dist>,
    stream: &mut Stream,
    parameters: &mut [f64],
) -> Option<Selection> {
    let mut p = [0.0; 4];
    for (k, dist) in selection_order(s).iter().enumerate() {
        p[k] = dist.draw(stream)?;
        parameters[k] = p[k];
    }
    if p.iter().any(|x| !(*x > 0.0 && *x <= 1.0)) {
        return None;
    }
    let [
        exposed_cases,
        unexposed_cases,
        exposed_noncases,
        unexposed_noncases,
    ] = p.map(|x| Probability::new(x).ok());
    Some(Cells {
        exposed_cases: exposed_cases?,
        unexposed_cases: unexposed_cases?,
        exposed_noncases: exposed_noncases?,
        unexposed_noncases: unexposed_noncases?,
    })
}

/// The names of the selection parameters of a draw, in the order of
/// `selection_order`.
pub(crate) const SELECTION_NAMES: [&str; 4] = [
    "selection exposed cases",
    "selection unexposed cases",
    "selection exposed non-cases",
    "selection unexposed non-cases",
];

/// The result of a probabilistic adjustment for one measure.
///
/// Each summary is the median of the draws kept with their percentiles as
/// the interval, `None` when a value kept is NaN, and for the one with random
/// error also when it was not requested.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct AdjustedResult {
    adjusted: Option<Estimate>,
    adjusted_total: Option<Estimate>,
    n_draws_used: usize,
    n_discarded: usize,
    draws: Draws<f64>,
}

impl AdjustedResult {
    /// The adjusted measure with systematic error only.
    #[must_use]
    pub fn adjusted(&self) -> Option<&Estimate> {
        self.adjusted.as_ref()
    }

    /// The adjusted measure with systematic and random error.
    #[must_use]
    pub fn adjusted_total(&self) -> Option<&Estimate> {
        self.adjusted_total.as_ref()
    }

    /// The draws kept.
    #[must_use]
    pub const fn n_draws_used(&self) -> usize {
        self.n_draws_used
    }

    /// The draws discarded because a parameter was out of range or a stratum
    /// cell negative.
    #[must_use]
    pub const fn n_discarded(&self) -> usize {
        self.n_discarded
    }

    /// Every draw, kept or discarded, in the order drawn.
    #[must_use]
    pub const fn draws(&self) -> &Draws<f64> {
        &self.draws
    }
}

/// The adjusted value of every draw, summarised.
fn finish_single(draws: Draws<f64>, level: Level) -> Result<AdjustedResult, Error> {
    let mut systematic: Vec<f64> = draws.systematic.iter().flatten().copied().collect();
    let discarded = draws.len() - systematic.len();
    if systematic.is_empty() {
        return Err(BiasError::NoValidDraws { discarded }.into());
    }
    let mut total: Vec<f64> = draws.total.iter().flatten().copied().collect();
    let random_error = !draws.total.is_empty();
    Ok(AdjustedResult {
        n_draws_used: systematic.len(),
        n_discarded: discarded,
        adjusted: summarise(&mut systematic, level),
        adjusted_total: random_error.then(|| summarise(&mut total, level)).flatten(),
        draws,
    })
}

/// The shift of a measure of `kind` by the sampling error `z` times its
/// standard error: on the log scale for the ratios.
fn shift_measure(measure: ConfoundingMeasure, value: f64, z: f64, se: [f64; 3]) -> f64 {
    match measure {
        ConfoundingMeasure::RiskRatio => math::exp(math::ln(value) - z * se[0]),
        ConfoundingMeasure::OddsRatio => math::exp(math::ln(value) - z * se[1]),
        ConfoundingMeasure::RiskDifference => value - z * se[2],
    }
}

/// A probabilistic adjustment for an unmeasured binary confounder: the
/// prevalences among the exposed and the unexposed are the [`Pair`], and
/// `association` is the distribution of the confounder-outcome
/// association among the unexposed, on the scale of `measure`. Each draw gives
/// the Mantel-Haenszel adjusted measure of [`adjust_confounding`]. With random
/// error, the adjusted log measure is shifted by a standard normal draw times
/// the standard error of the observed log measure (the standard error of the
/// risk difference, for it). The parameters of each draw are named
/// `prevalence exposed`, `prevalence unexposed` and `association`.
///
/// # Errors
///
/// [`crate::Error`] when the table, a distribution or an option is invalid, and
/// [`crate::Error`] when every draw is discarded.
pub fn probabilistic_confounding(
    t: &Counts2x2,
    measure: ConfoundingMeasure,
    prevalence: &Pair<ByExposure<Dist>>,
    association: &Dist,
    opts: &ProbOptions,
) -> Result<AdjustedResult, Error> {
    t.check()?;
    prevalence.validate()?;
    association.validate()?;
    check_options(opts)?;
    let se = standard_errors(t);
    let mut draws = Draws::new(
        names(&["prevalence exposed", "prevalence unexposed", "association"]),
        opts.bootstrap.replicates,
        opts.random_error,
    );
    let per_replicate = replicates(opts.bootstrap, |stream| {
        let mut parameters = [f64::NAN; 3];
        let adjusted =
            draw_confounding(t, measure, prevalence, association, stream, &mut parameters);
        let total = opts
            .random_error
            .then(|| adjusted.map(|value| shift_measure(measure, value, stream.normal(), se)));
        (parameters, adjusted, total)
    });
    for (parameters, adjusted, total) in per_replicate {
        draws.push_parameters(&parameters);
        draws.systematic.push(adjusted);
        draws.total.extend(total);
    }
    finish_single(draws, opts.level)
}

/// Draws a confounder into `parameters` and gives the Mantel-Haenszel
/// adjusted measure, `None` when a draw fails or a stratum cell is negative.
fn draw_confounding(
    t: &Counts2x2,
    measure: ConfoundingMeasure,
    prevalence: &Pair<ByExposure<Dist>>,
    association: &Dist,
    stream: &mut Stream,
    parameters: &mut [f64],
) -> Option<f64> {
    let p = prevalence.draw(stream);
    if let Some(p) = p {
        parameters[..2].copy_from_slice(&p);
    }
    let assoc = association.draw(stream);
    if let Some(assoc) = assoc {
        parameters[2] = assoc;
    }
    let (p, assoc) = p.zip(assoc)?;
    adjust_confounding(
        t,
        measure,
        &Confounder {
            association: assoc,
            prevalence_exposed: Probability::new(p[0]).ok()?,
            prevalence_unexposed: Probability::new(p[1]).ok()?,
        },
    )
    .ok()
    .map(|c| c.adjusted_mh)
    .filter(|x| x.is_finite())
}

/// The correction of a risk difference for missed exposure over a sample of
/// sensitivities, from [`probabilistic_missed_exposure`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ProbMissedExposure {
    /// The median (type 7) of the sensitivities given.
    pub median_sensitivity: f64,
    /// The correction at that median, [`missed_exposure`].
    pub at_median: MissedExposure,
    /// The corrected difference over the draws kept, with the number
    /// discarded. The parameter of a draw is named `sensitivity`.
    pub simulated: AdjustedResult,
}

/// A probabilistic version of [`missed_exposure`]: the risk difference
/// `observed`, corrected for exposure recorded with no false positives and a
/// sensitivity that is itself estimated.
///
/// Each draw takes one of `sensitivities` with equal probability, so a sample
/// such as the bootstrap replicates of a validation study is used as it is,
/// with no distribution fitted to it. With random error, the observed
/// difference is shifted by a standard normal draw times its standard error
/// before it is corrected, which needs [`Estimate::se`]. A draw whose implied
/// prevalence $p / \mathrm{Se}$ is 1 or more is discarded and
/// counted in [`AdjustedResult::n_discarded`]; the summaries are then
/// conditional on a sensitivity above `observed_prevalence`, as the module
/// documentation sets out.
///
/// ```
/// use epistat_core::{Bootstrap, Estimate, Probability, Seed};
/// use epistat_epi::bias::{ProbOptions, probabilistic_missed_exposure};
///
/// let observed = Estimate::point(-0.10).with_se(Some(0.02));
/// let opts = ProbOptions::new(Bootstrap::new(2000, Seed(1))).random_error(true);
/// let prevalence = Probability::new(0.3)?;
/// let r = probabilistic_missed_exposure(&observed, prevalence, &[0.7, 0.8, 0.9], &opts)?;
/// assert_eq!(r.median_sensitivity, 0.8);
/// assert_eq!(r.at_median.correct(-0.10), Some(-0.10 * (0.7 / (1.0 - 0.3 / 0.8))));
/// assert_eq!(r.simulated.n_discarded(), 0);
/// assert!(r.simulated.adjusted_total().is_some());
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`crate::Error`] when `observed` is not finite or is on [`Scale::Log`],
/// its standard error is missing with random error, negative or not finite,
/// `observed_prevalence` is 1, `sensitivities` is empty or has
/// a value outside `(0, 1]`, or an option is invalid, and
/// [`crate::Error::NoValidDraws`] when every draw is discarded.
pub fn probabilistic_missed_exposure(
    observed: &Estimate,
    observed_prevalence: Probability,
    sensitivities: &[f64],
    opts: &ProbOptions,
) -> Result<ProbMissedExposure, Error> {
    let observed_prevalence = observed_prevalence.value();
    let difference = observed.estimate;
    check::finite("observed", &[difference])?;
    if observed.scale != Scale::Identity {
        return Err(BiasError::Parameter("a risk difference is on the identity scale").into());
    }
    let standard_error = match observed.se {
        Some(se) => {
            check::finite("standard error", &[se])?;
            if se < 0.0 {
                return Err(BiasError::Parameter("a standard error cannot be negative").into());
            }
            se
        }
        None if opts.random_error => {
            return Err(BiasError::Parameter("random error needs a standard error").into());
        }
        None => 0.0,
    };
    check::non_empty("sensitivities", sensitivities.len())?;
    check::finite("sensitivities", sensitivities)?;
    if let Some(row) = sensitivities
        .iter()
        .position(|&se| !(se > 0.0 && se <= 1.0))
    {
        return Err(InputError::Domain {
            what: "sensitivities",
            value: sensitivities[row],
            domain: "(0, 1]",
            row: Some(row),
        }
        .into());
    }
    check_options(opts)?;
    let mut sorted = sensitivities.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let median_sensitivity =
        type7(&sorted, 0.5).ok_or(BiasError::Parameter("the sensitivities have no median"))?;
    let at_median = missed_exposure_values(observed_prevalence, median_sensitivity)?;

    let mut draws = Draws::new(
        names(&["sensitivity"]),
        opts.bootstrap.replicates,
        opts.random_error,
    );
    let per_replicate = replicates(opts.bootstrap, |stream| {
        let sensitivity = sensitivities[stream.below(sensitivities.len())];
        let inflation = missed_exposure_values(observed_prevalence, sensitivity)
            .ok()
            .and_then(|m| m.inflation);
        let total = opts.random_error.then(|| {
            inflation.map(|factor| (difference - stream.normal() * standard_error) * factor)
        });
        (
            sensitivity,
            inflation.map(|factor| difference * factor),
            total,
        )
    });
    for (sensitivity, systematic, total) in per_replicate {
        draws.push_parameters(&[sensitivity]);
        draws.systematic.push(systematic);
        draws.total.extend(total);
    }
    Ok(ProbMissedExposure {
        median_sensitivity,
        at_median,
        simulated: finish_single(draws, opts.level)?,
    })
}

#[cfg(test)]
mod tests {
    use super::roles::Pairs;
    use super::*;
    use epistat_core::{Interval, Seed};
    use epistat_testkit::Tolerance;

    const TRUE: Counts2x2 = Counts2x2 {
        exposed_cases: 300.0,
        unexposed_cases: 200.0,
        exposed_noncases: 2000.0,
        unexposed_noncases: 3500.0,
    };

    fn prob(p: f64) -> Probability {
        Probability::new(p).unwrap()
    }

    /// [`missed_exposure`] of plain numbers, refused where one is not a
    /// probability.
    fn missed(p: f64, se: f64) -> Result<MissedExposure, Error> {
        missed_exposure(ExposureRecord {
            prevalence: Probability::new(p)?,
            sensitivity: Probability::new(se)?,
        })
    }

    /// Selection probabilities from plain numbers.
    fn selection(cells: Cells<f64>) -> Result<Selection, Error> {
        Ok(Cells {
            exposed_cases: Probability::new(cells.exposed_cases)?,
            unexposed_cases: Probability::new(cells.unexposed_cases)?,
            exposed_noncases: Probability::new(cells.exposed_noncases)?,
            unexposed_noncases: Probability::new(cells.unexposed_noncases)?,
        })
    }

    /// [`confounding_bias_factor`] of plain numbers.
    fn bias_factor(p1: f64, p0: f64, association: f64) -> Result<f64, Error> {
        confounding_bias_factor(&Confounder {
            association,
            prevalence_exposed: Probability::new(p1)?,
            prevalence_unexposed: Probability::new(p0)?,
        })
    }

    /// Agreement to `1e-12`, absolute below 1 and relative above.
    const CLOSE: Tolerance = Tolerance::exact().abs(1e-12).rel(1e-12);

    /// Observed exposure counts when each exposed person is classified with
    /// sensitivity `se` and each unexposed with specificity `sp`.
    fn observed_exposure(t: &Counts2x2, m: &Pairs) -> Counts2x2 {
        let seen = |exposed: f64, unexposed: f64, k: usize| {
            (
                m.se[k] * exposed + (1.0 - m.sp[k]) * unexposed,
                (1.0 - m.se[k]) * exposed + m.sp[k] * unexposed,
            )
        };
        let (a, b) = seen(t.exposed_cases, t.unexposed_cases, 0);
        let (c, d) = seen(t.exposed_noncases, t.unexposed_noncases, 1);
        Counts2x2 {
            exposed_cases: a,
            unexposed_cases: b,
            exposed_noncases: c,
            unexposed_noncases: d,
        }
    }

    #[test]
    fn exposure_correction_inverts_the_misclassification() {
        let m = Pairs {
            se: [0.9, 0.8],
            sp: [0.95, 0.97],
        };
        let corrected = correct_exposure(&observed_exposure(&TRUE, &m), &m.exposure()).unwrap();
        let cells = corrected.cells.unwrap();
        for (got, want) in [
            cells.exposed_cases,
            cells.unexposed_cases,
            cells.exposed_noncases,
            cells.unexposed_noncases,
        ]
        .into_iter()
        .zip([
            TRUE.exposed_cases,
            TRUE.unexposed_cases,
            TRUE.exposed_noncases,
            TRUE.unexposed_noncases,
        ]) {
            assert!(CLOSE.accepts(got, want), "{got} {want}");
        }
        assert!(CLOSE.accepts(corrected.odds_ratio.unwrap(), TRUE.odds_ratio().unwrap()));
    }

    #[test]
    fn outcome_correction_inverts_the_misclassification() {
        // Exchange the roles: strata are exposed and unexposed, and the
        // classification is of the outcome.
        let m = Pairs {
            se: [0.85, 0.75],
            sp: [0.99, 0.96],
        };
        let flipped = Counts2x2 {
            exposed_cases: TRUE.exposed_cases,
            unexposed_cases: TRUE.exposed_noncases,
            exposed_noncases: TRUE.unexposed_cases,
            unexposed_noncases: TRUE.unexposed_noncases,
        };
        let seen = observed_exposure(&flipped, &m);
        let observed = Counts2x2 {
            exposed_cases: seen.exposed_cases,
            unexposed_cases: seen.exposed_noncases,
            exposed_noncases: seen.unexposed_cases,
            unexposed_noncases: seen.unexposed_noncases,
        };
        let cells = correct_outcome(&observed, &m.outcome())
            .unwrap()
            .cells
            .unwrap();
        for (got, want) in [
            cells.exposed_cases,
            cells.unexposed_cases,
            cells.exposed_noncases,
            cells.unexposed_noncases,
        ]
        .into_iter()
        .zip([
            TRUE.exposed_cases,
            TRUE.unexposed_cases,
            TRUE.exposed_noncases,
            TRUE.unexposed_noncases,
        ]) {
            assert!(CLOSE.accepts(got, want), "{got} {want}");
        }
    }

    #[test]
    fn perfect_classification_is_the_identity() {
        let m = Pairs {
            se: [1.0; 2],
            sp: [1.0; 2],
        };
        assert_eq!(
            correct_exposure(&TRUE, &m.exposure()).unwrap().cells,
            Some(TRUE)
        );
        assert_eq!(
            correct_outcome(&TRUE, &m.outcome()).unwrap().cells,
            Some(TRUE)
        );
        assert_eq!(
            correct_selection(&TRUE, &Cells::every(prob(1.0)))
                .unwrap()
                .cells,
            Some(TRUE)
        );
    }

    #[test]
    fn a_negative_cell_is_not_a_number() {
        // Observing 50 exposed cases of 500 cannot come from a classification
        // that is 99% specific, which would give at least 5 false positives
        // among 500 and then a negative number of true exposed cases.
        let t = Counts2x2 {
            exposed_cases: 2.0,
            unexposed_cases: 498.0,
            exposed_noncases: 100.0,
            unexposed_noncases: 900.0,
        };
        let m = Pairs {
            se: [0.9, 0.9],
            sp: [0.95, 0.95],
        };
        let corrected = correct_exposure(&t, &m.exposure()).unwrap();
        assert_eq!(corrected.cells, None);
        assert_eq!(corrected.odds_ratio, None);
        assert!(SeSp::new(0.5, 0.5).is_err(), "no better than chance");
        assert!(SeSp::new(1.1, 0.9).is_err());
        assert!(SeSp::new(f64::NAN, 0.9).is_err());
    }

    /// The correction of a risk difference for exposure missed with known
    /// sensitivity and perfect specificity: the true difference is the
    /// observed one times $(1 - p) / (1 - p / \mathrm{Se})$.
    #[test]
    fn the_known_sensitivity_case_is_the_inflation_factor() {
        let (pi, se, r1, r0, n) = (0.2, 0.7, 0.3, 0.1, 1_000_000.0);
        let truth = Counts2x2 {
            exposed_cases: r1 * pi * n,
            unexposed_cases: r0 * (1.0 - pi) * n,
            exposed_noncases: (1.0 - r1) * pi * n,
            unexposed_noncases: (1.0 - r0) * (1.0 - pi) * n,
        };
        // Exposure is classified for everyone with the same sensitivity and no
        // false positives; the strata are cases and non-cases.
        let m = Pairs {
            se: [se; 2],
            sp: [1.0; 2],
        };
        // The table above has exposed in `a`, `c` and unexposed in `b`, `d`
        // within outcome rows; reshape to cases (a, b) and non-cases (c, d)
        // with exposure columns.
        let by_outcome = Counts2x2 {
            exposed_cases: truth.exposed_cases,
            unexposed_cases: r0 * (1.0 - pi) * n,
            exposed_noncases: truth.exposed_noncases,
            unexposed_noncases: truth.unexposed_noncases,
        };
        let observed = observed_exposure(&by_outcome, &m);
        let p = (observed.exposed_cases + observed.exposed_noncases)
            / (observed.exposed_cases
                + observed.unexposed_cases
                + observed.exposed_noncases
                + observed.unexposed_noncases);
        let rd_observed = observed.risk_difference().unwrap();
        let corrected = correct_exposure(&observed, &m.exposure()).unwrap();
        let missed = missed(p, se).unwrap();
        assert!(CLOSE.accepts(missed.implied_prevalence, pi));
        let by_factor = missed.correct(rd_observed).unwrap();
        assert!(CLOSE.accepts(corrected.risk_difference.unwrap(), by_factor));
        assert!(CLOSE.accepts(by_factor, r1 - r0));
    }

    #[test]
    fn false_exposure_divides_the_estimate_and_its_interval() {
        let observed = Estimate::point(-9.0)
            .with_se(Some(3.0))
            .with_interval(Some(Interval::new(Some(-15.0), Some(-3.0), Level::P95)));
        // Three quarters correct, and the others affected half as much:
        // 0.75 + 0.25 / 2 = 0.875 of the effect.
        let corrected = false_exposure(&observed, prob(0.75), 0.5).unwrap();
        assert_eq!(corrected.estimate, -9.0 / 0.875);
        assert_eq!(corrected.se, Some(3.0 / 0.875));
        assert_eq!(corrected.lower(), Some(-15.0 / 0.875));
        assert_eq!(corrected.upper(), Some(-3.0 / 0.875));
        for (value, ratio) in [(1.0, 0.0), (0.5, 1.0)] {
            assert_eq!(
                false_exposure(&observed, prob(value), ratio).unwrap(),
                observed
            );
        }
        assert!(false_exposure(&observed, prob(0.0), 0.0).is_err());
        assert!(false_exposure(&observed, prob(0.5), f64::NAN).is_err());
        let ratio = observed.with_scale(Scale::Log);
        assert!(false_exposure(&ratio, prob(0.5), 0.0).is_err());
    }

    #[test]
    fn missed_exposure_has_no_inflation_where_the_implied_share_reaches_one() {
        let full = missed(0.3, 1.0).unwrap();
        assert_eq!(full.inflation, Some(1.0));
        assert_eq!(full.correct(-0.05), Some(-0.05));
        let none = missed(0.5, 0.5).unwrap();
        assert_eq!(none.implied_prevalence, 1.0);
        assert_eq!(none.inflation, None);
        assert_eq!(none.correct(0.1), None);
        for (p, se) in [
            (0.2, 0.0),
            (0.2, 1.5),
            (0.2, f64::NAN),
            (1.0, 0.9),
            (-0.1, 0.9),
        ] {
            assert!(missed(p, se).is_err(), "{p} {se}");
        }
    }

    /// Draws with sampling error, of seed 11.
    fn with_error(draws: usize) -> ProbOptions {
        ProbOptions {
            random_error: true,
            ..ProbOptions::new(Bootstrap::new(draws, Seed(11)))
        }
    }

    #[test]
    fn one_sensitivity_without_error_is_the_simple_correction() {
        let (p, se, observed) = (0.3, 0.8, -0.1);
        let simple = missed(p, se).unwrap();
        let r = probabilistic_missed_exposure(
            &Estimate::point(observed).with_se(Some(0.0)),
            prob(p),
            &[se],
            &with_error(50),
        )
        .unwrap();
        assert_eq!(r.median_sensitivity, se);
        assert_eq!(r.at_median, simple);
        let expected = simple.correct(observed);
        for summary in [r.simulated.adjusted, r.simulated.adjusted_total] {
            let summary = summary.unwrap();
            assert_eq!(Some(summary.estimate), expected);
            assert_eq!(summary.lower(), expected);
            assert_eq!(summary.upper(), expected);
        }
        assert_eq!((r.simulated.n_draws_used, r.simulated.n_discarded), (50, 0));
        // Without random error the standard error is not needed.
        let opts = ProbOptions::new(Bootstrap::new(50, Seed(11)));
        let bare = probabilistic_missed_exposure(&Estimate::point(observed), prob(p), &[se], &opts)
            .unwrap();
        assert_eq!(bare.simulated.adjusted, r.simulated.adjusted);
        assert_eq!(bare.simulated.adjusted_total, None);
    }

    /// With $m$ equally likely sensitivities and factors $f_j$, the corrected
    /// difference is a mixture of $m$ normals, with distribution function
    /// $\frac{1}{m} \sum_j \Phi\bigl((x / f_j - D) / s\bigr)$. Its quantiles $x$ and densities there
    /// were found in R with `uniroot`, `pnorm` and `dnorm`. The percentile of
    /// $n$ draws at $q$ has standard error $\sqrt{q (1 - q) / n} / \text{density}$;
    /// four of them are allowed.
    #[test]
    fn the_limits_are_the_quantiles_of_the_normal_mixture() {
        let n = 200_000;
        let r = probabilistic_missed_exposure(
            &Estimate::point(-0.1).with_se(Some(0.02)),
            prob(0.3),
            &[0.6, 0.7, 0.8, 0.9, 1.0],
            &with_error(n),
        )
        .unwrap();
        let total = r.simulated.adjusted_total.unwrap();
        for (q, got, x, density) in [
            (
                0.025,
                total.lower().unwrap(),
                -0.174_963_670_870_457_9,
                1.722_514_2,
            ),
            (0.5, total.estimate, -0.113_995_142_669_123_7, 15.054_911),
            (
                0.975,
                total.upper().unwrap(),
                -0.067_135_546_490_210_24,
                2.611_073_3,
            ),
        ] {
            let error = (q * (1.0 - q) / n as f64).sqrt() / density;
            assert!((got - x).abs() < 4.0 * error, "{q}: {got} {x} {error}");
        }
    }

    #[test]
    fn the_median_of_an_even_number_of_sensitivities_is_between_the_middle_two() {
        let r = probabilistic_missed_exposure(
            &Estimate::point(0.1),
            prob(0.2),
            &[1.0, 0.5, 0.75, 0.5],
            &ProbOptions::new(Bootstrap::new(10, Seed(1))),
        )
        .unwrap();
        assert_eq!(r.median_sensitivity, 0.625);
        assert_eq!(r.at_median, missed(0.2, 0.625).unwrap());
    }

    /// Sensitivities of 0.2 and 0.4 leave no correction at a recorded share
    /// of 0.4, the second exactly at the bound. The draws kept are the bits
    /// they are when the two can be corrected, at a share small enough.
    #[test]
    fn draws_without_a_correction_are_discarded_and_leave_the_others_alone() {
        let observed = Estimate::point(-0.1).with_se(Some(0.02));
        let sensitivities = [0.2, 0.4, 0.8, 0.9];
        let opts = with_error(1000);
        let r = probabilistic_missed_exposure(&observed, prob(0.4), &sensitivities, &opts).unwrap();
        let drawn = &r.simulated.draws;
        assert_eq!(drawn.len(), 1000);
        assert_eq!(drawn.names, ["sensitivity"]);
        let mut discarded = 0;
        for k in 0..drawn.len() {
            let se = drawn.parameters_of(k)[0].unwrap();
            let simple = missed(0.4, se).unwrap().correct(-0.1);
            assert_eq!(drawn.systematic[k], simple, "{k}");
            assert_eq!(drawn.total[k].is_some(), se > 0.4, "{k}");
            discarded += usize::from(se <= 0.4);
        }
        assert_eq!(r.simulated.n_discarded, discarded);
        assert_eq!(r.simulated.n_draws_used, 1000 - discarded);
        // A binomial count of 1000 at one half, within four standard errors.
        assert!(discarded.abs_diff(500) < 64, "{discarded}");

        let all =
            probabilistic_missed_exposure(&observed, prob(0.1), &sensitivities, &opts).unwrap();
        assert_eq!(all.simulated.n_discarded, 0);
        for k in 0..drawn.len() {
            assert_eq!(all.simulated.draws.parameters_of(k), drawn.parameters_of(k));
            let se = drawn.parameters_of(k)[0].unwrap();
            let shifted = |total: f64, p: f64| total / missed(p, se).unwrap().inflation.unwrap();
            if let (Some(a), Some(b)) = (drawn.total[k], all.simulated.draws.total[k]) {
                assert!(CLOSE.accepts(shifted(a, 0.4), shifted(b, 0.1)), "{k}");
            }
        }
    }

    #[test]
    fn a_sample_without_a_usable_sensitivity_has_no_valid_draws() {
        let error = probabilistic_missed_exposure(
            &Estimate::point(-0.1).with_se(Some(0.02)),
            prob(0.5),
            &[0.3, 0.5],
            &with_error(20),
        )
        .unwrap_err();
        assert_eq!(error, Error::NoValidDraws { discarded: 20 });
    }

    #[test]
    fn the_probabilistic_correction_refuses_what_it_cannot_read() {
        let observed = Estimate::point(-0.1).with_se(Some(0.02));
        let run = |observed: &Estimate, p: f64, se: &[f64], draws: usize| {
            Probability::new(p)
                .map_err(Error::from)
                .and_then(|p| probabilistic_missed_exposure(observed, p, se, &with_error(draws)))
        };
        assert!(run(&observed, 0.3, &[0.8], 10).is_ok());
        for (observed, p, se, draws) in [
            (observed.with_se(None), 0.3, 0.8, 10),
            (observed.with_se(Some(-0.01)), 0.3, 0.8, 10),
            (observed.with_se(Some(f64::NAN)), 0.3, 0.8, 10),
            (observed.with_scale(Scale::Log), 0.3, 0.8, 10),
            (observed, 1.0, 0.8, 10),
            (observed, -0.1, 0.8, 10),
            (observed, f64::NAN, 0.8, 10),
            (observed, 0.3, 0.0, 10),
            (observed, 0.3, 1.1, 10),
            (observed, 0.3, 0.8, 0),
        ] {
            let error = run(&observed, p, &[0.9, se], draws).unwrap_err();
            assert_eq!(
                epistat_core::Classify::kind(&error),
                epistat_core::ErrorKind::Input,
                "{error}"
            );
        }
        assert_eq!(
            run(&observed, 0.3, &[0.9, 1.1], 10)
                .unwrap_err()
                .to_string(),
            Error::from(InputError::Domain {
                what: "sensitivities",
                value: 1.1,
                domain: "(0, 1]",
                row: Some(1),
            })
            .to_string()
        );
    }

    #[test]
    fn the_corrected_differences_do_not_depend_on_the_threads() {
        epistat_testkit::assert_same_on_threads(|| {
            let r = probabilistic_missed_exposure(
                &Estimate::point(-0.1).with_se(Some(0.02)),
                prob(0.4),
                &[0.3, 0.6, 0.8, 0.9],
                &with_error(500),
            )
            .unwrap();
            let total = r.simulated.adjusted_total.unwrap();
            let draws = r
                .simulated
                .draws
                .total
                .iter()
                .map(|d| d.unwrap_or(f64::NAN));
            [
                total.estimate,
                total.lower().unwrap(),
                total.upper().unwrap(),
            ]
            .into_iter()
            .chain(draws)
            .collect()
        });
    }

    #[test]
    fn selection_multiplies_the_odds_ratio() {
        let s = selection(Cells {
            exposed_cases: 0.9,
            unexposed_cases: 0.7,
            exposed_noncases: 0.8,
            unexposed_noncases: 0.95,
        })
        .unwrap();
        let corrected = correct_selection(&TRUE, &s).unwrap();
        let factor = selection_bias_factor(&s).unwrap();
        assert!(CLOSE.accepts(
            corrected.odds_ratio.unwrap(),
            TRUE.odds_ratio().unwrap() * factor
        ));
        assert!(
            selection(Cells {
                exposed_cases: 0.0,
                unexposed_cases: 1.0,
                exposed_noncases: 1.0,
                unexposed_noncases: 1.0
            })
            .and_then(|s| correct_selection(&TRUE, &s))
            .is_err()
        );
        assert!(
            selection(Cells {
                exposed_cases: 1.5,
                unexposed_cases: 1.0,
                exposed_noncases: 1.0,
                unexposed_noncases: 1.0
            })
            .and_then(|s| correct_selection(&TRUE, &s))
            .is_err()
        );
    }

    #[test]
    fn the_bias_factor_is_the_crude_over_the_adjusted_risk_ratio() {
        let c = Confounder {
            association: 2.0,
            prevalence_exposed: prob(0.4),
            prevalence_unexposed: prob(0.2),
        };
        let adjusted = adjust_confounding(&TRUE, ConfoundingMeasure::RiskRatio, &c).unwrap();
        let factor = bias_factor(0.4, 0.2, 2.0).unwrap();
        assert!(CLOSE.accepts(factor, 1.4 / 1.2));
        assert!(CLOSE.accepts(adjusted.crude / factor, adjusted.adjusted_mh));
        assert!(CLOSE.accepts(adjusted.adjusted_smr.unwrap(), adjusted.adjusted_mh));
        // A confounder with no association or equal prevalence changes nothing.
        assert!(CLOSE.accepts(bias_factor(0.3, 0.3, 5.0).unwrap(), 1.0));
        assert!(CLOSE.accepts(bias_factor(0.4, 0.2, 1.0).unwrap(), 1.0));
        assert!(bias_factor(1.2, 0.2, 2.0).is_err());
        assert!(bias_factor(0.2, 0.2, 0.0).is_err());
    }

    #[test]
    fn a_confounder_stratum_with_a_negative_cell_is_refused() {
        let c = Confounder {
            association: 100.0,
            prevalence_exposed: prob(0.001),
            prevalence_unexposed: prob(0.5),
        };
        let t = Counts2x2 {
            exposed_cases: 40.0,
            unexposed_cases: 100.0,
            exposed_noncases: 2000.0,
            unexposed_noncases: 3500.0,
        };
        assert_eq!(
            adjust_confounding(&t, ConfoundingMeasure::RiskRatio, &c).unwrap_err(),
            Error::NegativeCell
        );
    }

    /// The distribution function of the triangular and trapezoidal laws,
    /// written out, to check the quantile functions by `cdf(quantile(u)) = u`.
    fn trapezoid_cdf(a: f64, b: f64, c: f64, d: f64, x: f64) -> f64 {
        let h = 2.0 / ((d + c) - (a + b));
        if x <= a {
            0.0
        } else if x < b {
            h * ((x - a) * (x - a)) / (2.0 * (b - a))
        } else if x <= c {
            h * (b - a) / 2.0 + h * (x - b)
        } else if x < d {
            1.0 - h * ((d - x) * (d - x)) / (2.0 * (d - c))
        } else {
            1.0
        }
    }

    #[test]
    fn quantile_functions_invert_their_distribution_functions() {
        let trapezoid = Dist::Trapezoidal {
            a: 0.7,
            b: 0.8,
            c: 0.9,
            d: 1.0,
        };
        let triangle = Dist::Triangular {
            lo: 0.2,
            mode: 0.3,
            hi: 0.9,
        };
        for k in 1..100 {
            let u = f64::from(k) / 100.0;
            let x = trapezoid.quantile(u).unwrap();
            assert!(
                (trapezoid_cdf(0.7, 0.8, 0.9, 1.0, x) - u).abs() < 1e-12,
                "{u}"
            );
            // A triangle is a trapezoid with the two modes equal.
            let y = triangle.quantile(u).unwrap();
            assert!(
                (trapezoid_cdf(0.2, 0.3, 0.3, 0.9, y) - u).abs() < 1e-12,
                "{u}"
            );
        }
        assert_eq!(trapezoid.quantile(0.0), Some(0.7));
        assert_eq!(trapezoid.quantile(1.0), Some(1.0));
        let truncated = Dist::TruncatedNormal {
            lo: 0.75,
            hi: 0.95,
            mean: 0.85,
            sd: 0.05,
        };
        assert!((truncated.quantile(0.5).unwrap() - 0.85).abs() < 1e-12);
        assert!(truncated.quantile(0.0).unwrap() >= 0.75);
        assert!(truncated.quantile(1.0).unwrap() <= 0.95);
        let logit = Dist::LogitNormal { mean: 0.0, sd: 1.0 };
        assert!((logit.quantile(0.5).unwrap() - 0.5).abs() < 1e-12);
        assert!(Dist::Uniform { lo: 1.0, hi: 0.0 }.validate().is_err());
        assert!(
            Dist::Trapezoidal {
                a: 0.0,
                b: 0.5,
                c: 0.4,
                d: 1.0
            }
            .validate()
            .is_err()
        );
        assert_eq!(trapezoid.quantile(1.5), None);
    }

    #[test]
    fn binomial_has_the_right_mean_and_variance() {
        let mut stream = Stream::seeded(Seed(7));
        for (n, p) in [(7_u64, 0.4), (30, 0.1), (1000, 0.3), (1_000_000, 0.02)] {
            let reps = 20_000_u32;
            let draws: Vec<f64> = (0..reps)
                .map(|_| binomial(&mut stream, n, p).unwrap() as f64)
                .collect();
            let mean = draws.iter().sum::<f64>() / f64::from(reps);
            let var =
                draws.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / f64::from(reps - 1);
            let (m, v) = (n as f64 * p, n as f64 * p * (1.0 - p));
            assert!(
                (mean - m).abs() < 5.0 * (v / f64::from(reps)).sqrt(),
                "{n} {p} mean {mean}"
            );
            assert!((var / v - 1.0).abs() < 0.06, "{n} {p} var {var} {v}");
            assert!(draws.iter().all(|&x| x <= n as f64));
        }
        assert_eq!(binomial(&mut stream, 5, 0.0), Some(0));
        assert_eq!(binomial(&mut stream, 5, 1.0), Some(5));
        assert_eq!(binomial(&mut stream, 5, 1.5), None);
    }

    fn options(draws: usize, random_error: bool) -> ProbOptions {
        ProbOptions {
            random_error,
            level: Level::alpha(0.05).unwrap(),
            ..ProbOptions::new(Bootstrap::new(draws, Seed(11)))
        }
    }

    fn by_outcome(cases: Dist, noncases: Dist) -> ByOutcome<Dist> {
        ByOutcome { cases, noncases }
    }

    fn by_exposure(exposed: Dist, unexposed: Dist) -> ByExposure<Dist> {
        ByExposure { exposed, unexposed }
    }

    #[test]
    fn constant_parameters_give_the_simple_correction_in_every_draw() {
        let m = Pairs {
            se: [0.9, 0.85],
            sp: [0.95, 0.9],
        };
        let t = observed_exposure(&TRUE, &m);
        let simple = correct_exposure(&t, &m.exposure()).unwrap();
        let r = probabilistic_misclass(
            &t,
            &Misclassification::Exposure {
                se: Pair::Independent(by_outcome(Dist::Constant(0.9), Dist::Constant(0.85))),
                sp: Pair::Independent(by_outcome(Dist::Constant(0.95), Dist::Constant(0.9))),
            },
            &options(50, false),
        )
        .unwrap();
        let rr = r.risk_ratio.unwrap();
        assert!(CLOSE.accepts(rr.estimate, simple.risk_ratio.unwrap()));
        assert_eq!(rr.lower().unwrap().to_bits(), rr.upper().unwrap().to_bits());
        assert_eq!((r.n_draws_used, r.n_discarded), (50, 0));
        assert!(r.risk_ratio_total.is_none());
    }

    #[test]
    fn discards_are_counted_and_the_seed_fixes_the_result() {
        // Se and Sp wide enough that some draws give a negative cell.
        let t = Counts2x2 {
            exposed_cases: 30.0,
            unexposed_cases: 470.0,
            exposed_noncases: 500.0,
            unexposed_noncases: 4500.0,
        };
        let m = Misclassification::Exposure {
            se: Pair::Same(Dist::Uniform { lo: 0.55, hi: 1.0 }),
            sp: Pair::Same(Dist::Uniform { lo: 0.9, hi: 1.0 }),
        };
        let run = |seed| {
            probabilistic_misclass(
                &t,
                &m,
                &ProbOptions {
                    bootstrap: Bootstrap::new(2000, Seed(seed)),
                    ..options(2000, true)
                },
            )
            .unwrap()
        };
        let (x, y) = (run(5), run(5));
        assert_eq!(x, y);
        assert!(x.n_discarded > 0, "{x:?}");
        assert_eq!(x.n_draws_used + x.n_discarded, 2000);
        assert_ne!(x, run(6));
        let (total, rr) = (x.risk_ratio_total.unwrap(), x.risk_ratio.unwrap());
        assert!(total.lower() < rr.lower() && total.upper() > rr.upper());
    }

    /// The replicates run in parallel, each on its own stream, so every draw
    /// is the same on 1 and 4 threads.
    #[test]
    fn the_draws_do_not_depend_on_the_threads() {
        let t = Counts2x2 {
            exposed_cases: 30.0,
            unexposed_cases: 470.0,
            exposed_noncases: 500.0,
            unexposed_noncases: 4500.0,
        };
        let m = Misclassification::Exposure {
            se: Pair::Same(Dist::Uniform { lo: 0.55, hi: 1.0 }),
            sp: Pair::Same(Dist::Uniform { lo: 0.9, hi: 1.0 }),
        };
        let runs = epistat_testkit::on_threads(&[1, 4], || {
            let misclass = probabilistic_misclass(&t, &m, &options(3001, true)).unwrap();
            let confounding = probabilistic_confounding(
                &t,
                ConfoundingMeasure::RiskRatio,
                &Pair::Independent(by_exposure(
                    Dist::Uniform { lo: 0.2, hi: 0.4 },
                    Dist::Uniform { lo: 0.1, hi: 0.3 },
                )),
                &Dist::Uniform { lo: 1.5, hi: 2.5 },
                &options(3001, true),
            )
            .unwrap();
            format!("{misclass:?} {confounding:?}")
        });
        assert_eq!(runs[0], runs[1]);
    }

    #[test]
    fn every_draw_discarded_is_an_error() {
        let t = Counts2x2 {
            exposed_cases: 2.0,
            unexposed_cases: 498.0,
            exposed_noncases: 100.0,
            unexposed_noncases: 900.0,
        };
        let r = probabilistic_misclass(
            &t,
            &Misclassification::Exposure {
                se: Pair::Same(Dist::Constant(0.9)),
                sp: Pair::Same(Dist::Constant(0.95)),
            },
            &options(20, false),
        );
        assert_eq!(r.unwrap_err(), Error::NoValidDraws { discarded: 20 });
    }

    #[test]
    fn refusals() {
        let ok = Pair::Same(Dist::Constant(0.9));
        let both_ok = Misclassification::Exposure { se: ok, sp: ok };
        let bad = Counts2x2 {
            exposed_cases: -1.0,
            ..TRUE
        };
        assert!(probabilistic_misclass(&bad, &both_ok, &options(5, false)).is_err());
        assert!(probabilistic_misclass(&TRUE, &both_ok, &options(0, false)).is_err());
        let fractional = Counts2x2 {
            exposed_cases: 300.5,
            ..TRUE
        };
        assert!(probabilistic_misclass(&fractional, &both_ok, &options(5, true)).is_err());
        let corr = Pair::Correlated {
            dists: by_outcome(Dist::Constant(0.9), Dist::Uniform { lo: 0.0, hi: 1.0 }),
            rho: 0.5,
        };
        let m = Misclassification::Exposure { se: corr, sp: ok };
        assert!(probabilistic_misclass(&TRUE, &m, &options(5, false)).is_err());
        let rho = Pair::Correlated {
            dists: by_outcome(
                Dist::Uniform { lo: 0.0, hi: 1.0 },
                Dist::Uniform { lo: 0.0, hi: 1.0 },
            ),
            rho: 1.0,
        };
        let m = Misclassification::Exposure { se: rho, sp: ok };
        assert!(probabilistic_misclass(&TRUE, &m, &options(5, false)).is_err());
    }

    #[test]
    fn outcome_predictive_values_invert_the_misclassification() {
        // Classify the true outcome with sensitivity and specificity, and
        // take the predictive values of the classification from the truth.
        let m = Pairs {
            se: [0.8, 0.7],
            sp: [0.99, 0.97],
        };
        let recorded = |cases: f64, noncases: f64, k: usize| {
            let tp = m.se[k] * cases;
            let fp = (1.0 - m.sp[k]) * noncases;
            let tn = m.sp[k] * noncases;
            let fneg = (1.0 - m.se[k]) * cases;
            (tp + fp, fneg + tn, tp / (tp + fp), tn / (tn + fneg))
        };
        let (a, c, ppv0, npv0) = recorded(TRUE.exposed_cases, TRUE.exposed_noncases, 0);
        let (b, d, ppv1, npv1) = recorded(TRUE.unexposed_cases, TRUE.unexposed_noncases, 1);
        let observed = Counts2x2 {
            exposed_cases: a,
            unexposed_cases: b,
            exposed_noncases: c,
            unexposed_noncases: d,
        };
        let back = correct_outcome_predictive(
            &observed,
            &ByExposure {
                exposed: Predictive::new(ppv0, npv0).unwrap(),
                unexposed: Predictive::new(ppv1, npv1).unwrap(),
            },
        )
        .unwrap()
        .cells
        .unwrap();
        for (got, want) in [
            back.exposed_cases,
            back.unexposed_cases,
            back.exposed_noncases,
            back.unexposed_noncases,
        ]
        .into_iter()
        .zip([
            TRUE.exposed_cases,
            TRUE.unexposed_cases,
            TRUE.exposed_noncases,
            TRUE.unexposed_noncases,
        ]) {
            assert!(CLOSE.accepts(got, want), "{got} {want}");
        }
        // The positive predictive value and the sensitivity give the true
        // cases as well, and agree with the correction by Se and Sp.
        let by_ppv = correct_outcome_ppv(
            &observed,
            &ByExposure {
                exposed: PpvSe::new(ppv0, m.se[0]).unwrap(),
                unexposed: PpvSe::new(ppv1, m.se[1]).unwrap(),
            },
        )
        .unwrap()
        .cells
        .unwrap();
        assert!(
            CLOSE.accepts(by_ppv.exposed_cases, TRUE.exposed_cases)
                && CLOSE.accepts(by_ppv.unexposed_cases, TRUE.unexposed_cases)
        );
        let by_se_sp = correct_outcome(&observed, &m.outcome())
            .unwrap()
            .cells
            .unwrap();
        assert!(CLOSE.accepts(by_ppv.exposed_cases, by_se_sp.exposed_cases));
        // With the same PPV and Se in both groups the risk ratio is kept.
        let same = correct_outcome_ppv(
            &TRUE,
            &ByExposure {
                exposed: PpvSe::new(0.9, 0.8).unwrap(),
                unexposed: PpvSe::new(0.9, 0.8).unwrap(),
            },
        )
        .unwrap();
        assert!(CLOSE.accepts(same.risk_ratio.unwrap(), TRUE.risk_ratio().unwrap()));
        assert!(PpvSe::new(0.9, 0.0).is_err());
        assert!(PpvSe::new(1.1, 0.8).is_err());
        assert!(Predictive::new(0.9, f64::NAN).is_err());
    }

    #[test]
    fn exposure_ppv_and_sensitivity_give_the_true_exposed() {
        let m = Pairs {
            se: [0.9, 0.8],
            sp: [0.95, 0.97],
        };
        let observed = observed_exposure(&TRUE, &m);
        let ppv = [
            m.se[0] * TRUE.exposed_cases / observed.exposed_cases,
            m.se[1] * TRUE.exposed_noncases / observed.exposed_noncases,
        ];
        let cells = correct_exposure_ppv(
            &observed,
            &ByOutcome {
                cases: PpvSe::new(ppv[0], m.se[0]).unwrap(),
                noncases: PpvSe::new(ppv[1], m.se[1]).unwrap(),
            },
        )
        .unwrap()
        .cells
        .unwrap();
        assert!(
            CLOSE.accepts(cells.exposed_cases, TRUE.exposed_cases)
                && CLOSE.accepts(cells.exposed_noncases, TRUE.exposed_noncases)
        );
        assert!(
            CLOSE.accepts(cells.unexposed_cases, TRUE.unexposed_cases)
                && CLOSE.accepts(cells.unexposed_noncases, TRUE.unexposed_noncases)
        );
    }

    #[test]
    fn each_draw_is_the_simple_correction_of_its_parameters() {
        let t = Counts2x2 {
            exposed_cases: 150.0,
            unexposed_cases: 900.0,
            exposed_noncases: 9_850.0,
            unexposed_noncases: 89_100.0,
        };
        let m = Misclassification::Outcome {
            se: Pair::Independent(by_exposure(
                Dist::Uniform { lo: 0.7, hi: 0.9 },
                Dist::Uniform { lo: 0.6, hi: 0.9 },
            )),
            sp: Pair::Same(Dist::Uniform { lo: 0.985, hi: 1.0 }),
        };
        let r = probabilistic_misclass(&t, &m, &options(500, true)).unwrap();
        assert_eq!(r.draws.len(), 500);
        assert_eq!(r.draws.total.len(), 500);
        let mut discarded = 0;
        for k in 0..r.draws.len() {
            let p: Vec<f64> = r
                .draws
                .parameters_of(k)
                .iter()
                .map(|p| p.unwrap())
                .collect();
            let simple = correct_outcome(
                &t,
                &Pairs {
                    se: [p[0], p[1]],
                    sp: [p[2], p[3]],
                }
                .outcome(),
            )
            .unwrap();
            if let Some(m) = r.draws.systematic[k] {
                assert_eq!(m.risk_ratio.to_bits(), simple.risk_ratio.unwrap().to_bits());
                assert_eq!(
                    m.risk_difference.to_bits(),
                    simple.risk_difference.unwrap().to_bits()
                );
                assert!(r.draws.total[k].is_some());
            } else {
                discarded += 1;
                assert!(simple.cells.is_none() || simple.risk_ratio.is_none());
            }
        }
        assert_eq!(discarded, r.n_discarded);
        assert!(r.n_discarded > 0);
        // The risk difference is summarised from the same draws.
        let mut rd: Vec<f64> = r
            .draws
            .systematic
            .iter()
            .flatten()
            .map(|m| m.risk_difference)
            .collect();
        let s = summarise(&mut rd, Level::alpha(0.05).unwrap());
        assert_eq!(s, r.risk_difference);
        assert!(r.risk_difference_total.is_some());
    }

    #[test]
    fn one_step_of_the_multiple_analysis_is_the_single_analysis() {
        let t = Counts2x2 {
            exposed_cases: 150.0,
            unexposed_cases: 900.0,
            exposed_noncases: 9_850.0,
            unexposed_noncases: 89_100.0,
        };
        let se = Pair::Same(Dist::Trapezoidal {
            a: 0.7,
            b: 0.75,
            c: 0.85,
            d: 0.9,
        });
        let sp = Pair::Same(Dist::Uniform { lo: 0.99, hi: 1.0 });
        let systematic = options(400, false);
        let m = Misclassification::Outcome { se, sp };
        let single = probabilistic_misclass(&t, &m, &systematic).unwrap();
        let step = BiasStep::Misclassification(m);
        let multiple = probabilistic_multiple(
            &t,
            &[step],
            None,
            ConfoundingMeasure::RiskRatio,
            &systematic,
        )
        .unwrap();
        assert_eq!(multiple.adjusted, single.risk_ratio);
        assert_eq!(multiple.draws.names[0], "step 1: sensitivity exposed");

        let s = Cells {
            exposed_cases: Dist::Uniform { lo: 0.7, hi: 0.9 },
            unexposed_cases: Dist::Uniform { lo: 0.85, hi: 0.95 },
            exposed_noncases: Dist::Uniform { lo: 0.93, hi: 0.97 },
            unexposed_noncases: Dist::Uniform { lo: 0.93, hi: 0.97 },
        };
        let random = options(400, true);
        let single = probabilistic_selection(&t, &s, &random).unwrap();
        let multiple = probabilistic_multiple(
            &t,
            &[BiasStep::Selection(s)],
            None,
            ConfoundingMeasure::OddsRatio,
            &random,
        )
        .unwrap();
        assert_eq!(multiple.adjusted, single.odds_ratio);
        assert_eq!(multiple.adjusted_total, single.odds_ratio_total);

        let prevalence = Pair::Independent(by_exposure(
            Dist::Beta {
                alpha: 30.0,
                beta: 70.0,
            },
            Dist::Beta {
                alpha: 20.0,
                beta: 80.0,
            },
        ));
        let association = Dist::LogNormal {
            mu: math::ln(2f64),
            sigma: 0.2,
        };
        let single = probabilistic_confounding(
            &t,
            ConfoundingMeasure::RiskRatio,
            &prevalence,
            &association,
            &random,
        )
        .unwrap();
        let multiple = probabilistic_multiple(
            &t,
            &[],
            Some(&ConfoundingStep {
                prevalence,
                association,
            }),
            ConfoundingMeasure::RiskRatio,
            &random,
        )
        .unwrap();
        assert_eq!(multiple.adjusted, single.adjusted);
        assert_eq!(multiple.adjusted_total, single.adjusted_total);
        assert!(
            probabilistic_multiple(&t, &[], None, ConfoundingMeasure::RiskRatio, &random).is_err()
        );
    }

    #[test]
    fn chained_steps_are_the_chained_simple_corrections() {
        let t = Counts2x2 {
            exposed_cases: 150.0,
            unexposed_cases: 900.0,
            exposed_noncases: 9_850.0,
            unexposed_noncases: 89_100.0,
        };
        let steps = [
            BiasStep::Misclassification(Misclassification::Outcome {
                se: Pair::Same(Dist::Uniform { lo: 0.7, hi: 0.9 }),
                sp: Pair::Same(Dist::Uniform { lo: 0.995, hi: 1.0 }),
            }),
            BiasStep::Selection(Cells::every(Dist::Uniform { lo: 0.8, hi: 0.95 })),
        ];
        let confounder = ConfoundingStep {
            prevalence: Pair::Same(Dist::Uniform { lo: 0.2, hi: 0.3 }),
            association: Dist::Uniform { lo: 1.5, hi: 2.5 },
        };
        let r = probabilistic_multiple(
            &t,
            &steps,
            Some(&confounder),
            ConfoundingMeasure::RiskRatio,
            &options(200, false),
        )
        .unwrap();
        assert_eq!(r.draws.names.len(), 11);
        for k in 0..r.draws.len() {
            let Some(value) = r.draws.systematic[k] else {
                continue;
            };
            let p: Vec<f64> = r
                .draws
                .parameters_of(k)
                .iter()
                .map(|p| p.unwrap())
                .collect();
            let m = Pairs {
                se: [p[0], p[1]],
                sp: [p[2], p[3]],
            };
            let first = correct_outcome(&t, &m.outcome()).unwrap().cells.unwrap();
            let second = correct_selection(
                &first,
                &Cells {
                    exposed_cases: prob(p[4]),
                    unexposed_cases: prob(p[5]),
                    exposed_noncases: prob(p[6]),
                    unexposed_noncases: prob(p[7]),
                },
            )
            .unwrap()
            .cells
            .unwrap();
            let third = adjust_confounding(
                &second,
                ConfoundingMeasure::RiskRatio,
                &Confounder {
                    association: p[10],
                    prevalence_exposed: prob(p[8]),
                    prevalence_unexposed: prob(p[9]),
                },
            )
            .unwrap();
            assert_eq!(value.to_bits(), third.adjusted_mh.to_bits());
        }
    }

    #[test]
    fn correlated_draws_are_correlated() {
        let pair = Pair::Correlated {
            dists: by_exposure(
                Dist::Uniform { lo: 0.0, hi: 1.0 },
                Dist::Uniform { lo: 0.0, hi: 1.0 },
            ),
            rho: 0.8,
        };
        let mut stream = Stream::seeded(Seed(3));
        let n = 20_000_u32;
        let draws: Vec<[f64; 2]> = (0..n).map(|_| pair.draw(&mut stream).unwrap()).collect();
        let mean = |k: usize| draws.iter().map(|d| d[k]).sum::<f64>() / f64::from(n);
        let (m0, m1) = (mean(0), mean(1));
        let cov = draws.iter().map(|d| (d[0] - m0) * (d[1] - m1)).sum::<f64>() / f64::from(n);
        let r = cov / ((1.0 / 12.0) * (1.0 / 12.0_f64)).sqrt();
        // The correlation of the uniforms is 6 / pi * asin(rho / 2), 0.786.
        assert!((r - 0.7859).abs() < 0.02, "{r}");
    }
}
