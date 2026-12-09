//! Bounds on the average effect of a binary treatment on a binary outcome
//! when the effect is not point identified: without assumptions, under
//! monotone treatment response and monotone treatment selection, within
//! strata, and with the standard errors of the ends.
//!
//! # The bounds
//!
//! With $A$ the treatment, $Y$ the outcome and $Y(1)$, $Y(0)$ the potential
//! outcomes, the average effect is $\mathbb{E}[Y(1)] - \mathbb{E}[Y(0)]$. In
//! a table with treated share $p$ and observed risks
//! $r_1 = \mathbb{E}[Y \mid A = 1]$ and $r_0 = \mathbb{E}[Y \mid A = 0]$,
//!
//! $$
//! \begin{aligned}
//! \mathbb{E}[Y(1)] &= p r_1 + (1 - p) m_1, & m_1 &= \mathbb{E}[Y(1) \mid A = 0], \cr
//! \mathbb{E}[Y(0)] &= (1 - p) r_0 + p m_0, & m_0 &= \mathbb{E}[Y(0) \mid A = 1],
//! \end{aligned}
//! $$
//!
//! and the data say nothing of the two unobserved means $m_1$ and $m_0$. Each
//! assumption confines them to an interval:
//!
//! $$
//! \begin{array}{lll}
//! \text{none} & 0 \le m_1 \le 1, & 0 \le m_0 \le 1 \cr
//! \text{response increasing, } Y(1) \ge Y(0) & m_1 \ge r_0, & m_0 \le r_1 \cr
//! \text{response decreasing, } Y(1) \le Y(0) & m_1 \le r_0, & m_0 \ge r_1 \cr
//! \text{selection increasing} & m_1 \le r_1, & m_0 \ge r_0 \cr
//! \text{selection decreasing} & m_1 \ge r_1, & m_0 \le r_0
//! \end{array}
//! $$
//!
//! Monotone treatment response (MTR) holds for every person; with a binary
//! outcome it constrains the unobserved mean of an arm only through its
//! observed mean, so the line above is all it implies. Monotone treatment
//! selection (MTS) with increasing direction says that the treated have the
//! higher mean of each potential outcome,
//! $\mathbb{E}[Y(t) \mid A = 1] \ge \mathbb{E}[Y(t) \mid A = 0]$ for
//! $t = 0, 1$. Under several assumptions each unobserved mean lies in
//! the intersection of its intervals. The two means vary independently, each
//! in its own arm, so the set of effects consistent with the data and the
//! assumptions is the interval between
//!
//! $$
//! \begin{aligned}
//! \text{lower} &= p r_1 + (1 - p) \min m_1 - (1 - p) r_0 - p \max m_0, \cr
//! \text{upper} &= p r_1 + (1 - p) \max m_1 - (1 - p) r_0 - p \min m_0,
//! \end{aligned}
//! $$
//!
//! and these ends are sharp. Without assumptions they are Manski's (1990),
//! an interval of width 1 that always holds 0. Increasing response alone
//! gives $[0, \text{upper}]$. Increasing selection alone moves the upper end
//! to the crude difference $r_1 - r_0$. Both increasing give
//! $[0, r_1 - r_0]$ (Manski and Pepper 2000), and when $r_1 \lt r_0$ the data
//! contradict the two together: the intersection for $m_1$ is empty, and the
//! result is `None`. A decreasing response with an increasing selection gives
//! an upper end of $\min(0, r_1 - r_0)$. The bounds of each risk,
//! $\mathbb{E}[Y(1)]$ and $\mathbb{E}[Y(0)]$, are reported with those of the
//! effect.
//!
//! Each case equals the smallest and largest effect of a linear programme
//! over the shares of persons of each arm and causal type $(Y(0), Y(1))$
//! that reproduce the observed table, with the types that break MTR removed
//! and the MTS inequalities as constraints, as `causaloptim` derives such
//! bounds. The tests solve that programme with
//! `epistat_optim::simplex::DenseSimplex` for every case.
//!
//! # Strata
//!
//! Given strata of covariates, the assumptions hold within each stratum, the
//! bounds are formed in each stratum and averaged with the stratum weights:
//! the shares of the strata in the data ([`StratumShares::Observed`]), or
//! weights given for a target population ([`StratumShares::Given`]). A
//! stratum with persons in one arm only has no observed risk in the other,
//! so the selection assumption, which compares the two arms, restricts
//! nothing there; [`AteBounds::one_arm`] lists those strata.
//!
//! # Standard errors
//!
//! Each end is a function of the shares of the cells of the tables, and away
//! from the points where two of the candidates for a minimum or maximum tie,
//! a smooth one. Its standard error is the delta method's. With $x$ the
//! counts of stratum $s$, $q_s = x / n_s$ its cell shares and $g_s$ the
//! derivative of the stratum's end $f_s$ by those shares, which is
//! homogeneous of degree 1 so that $\sum_c q_{sc} g_{sc} = f_s$, the variance
//! of the end $\sum_s w_s f_s$ is, with given weights $w_s$,
//!
//! $$
//! \operatorname{Var} = \sum_s w_s^2 \Bigl(\sum_c q_{sc} g_{sc}^2 - f_s^2\Bigr) / n_s,
//! $$
//!
//! and with the stratum shares $w_s = n_s / n$ as weights,
//!
//! $$
//! \operatorname{Var} = \Bigl(\sum_s \frac{n_s}{n} \sum_c q_{sc} g_{sc}^2 - \Bigl(\sum_s \frac{n_s}{n} f_s\Bigr)^2\Bigr) \Big/ n,
//! $$
//!
//! the first with the strata sampled separately, the second with one
//! multinomial sample of $n$ persons, whose stratum shares vary as well. The
//! counts must be counts of persons: with a weighted table the standard
//! errors are not those of the design. At a tie between two candidates with
//! different derivatives the end is not differentiable and its standard error
//! is `None`; with counts this happens when $r_1 = r_0$ exactly where both
//! enter one end, and over many small strata such ties are common. Near
//! such a tie the delta method is poor, as for every end that is a minimum
//! or maximum.
//!
//! An interval for the effect from the two ends and their standard errors is
//! [`Ends::imbens_manski`], and [`interval`] says when it does not apply.
//! Bounds that use an instrument are in [`instrument`], and bounds under a
//! limited departure from exchangeability, with its tipping point, in
//! [`sensitivity`].
//!
//! # References
//!
//! 1. Manski CF. Nonparametric bounds on treatment effects. Am Econ Rev.
//!    1990;80(2):319-23.
//! 2. Manski CF. Monotone treatment response. Econometrica.
//!    1997;65(6):1311-34.
//! 3. Manski CF, Pepper JV. Monotone instrumental variables: with an
//!    application to the returns to schooling. Econometrica.
//!    2000;68(4):997-1010.
//! 4. Sachs MC, Jonzon G, Sjölander A, Gabriel EE. A general method for
//!    deriving tight symbolic bounds on causal effects. J Comput Graph Stat.
//!    2023;32(2):567-76.

use epistat_core::{InputError, check};

use crate::{Counts2x2, Error};

pub mod instrument;
pub mod intersection;
pub mod interval;
pub mod ratio;
pub mod sensitivity;
mod stratum;

/// The direction of a monotone assumption.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Monotone {
    /// Treatment response: the treatment never lowers a person's outcome,
    /// $Y(1) \ge Y(0)$. Treatment selection: the treated have the higher mean
    /// of each potential outcome, $\mathbb{E}[Y(t) \mid A = 1] \ge \mathbb{E}[Y(t) \mid A = 0]$.
    Increasing,
    /// Treatment response: the treatment never raises a person's outcome,
    /// $Y(1) \le Y(0)$. Treatment selection: the treated have the lower mean
    /// of each potential outcome.
    Decreasing,
}

/// What is assumed beyond the data; nothing by default, which gives
/// Manski's bounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Assumptions {
    /// Monotone treatment response, in the direction given.
    pub response: Option<Monotone>,
    /// Monotone treatment selection, in the direction given.
    pub selection: Option<Monotone>,
}

/// The shares with which the bounds of the strata are averaged.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum StratumShares<'a> {
    /// Each stratum's share of the persons, which gives the bounds in the
    /// population the tables were sampled from.
    #[default]
    Observed,
    /// One weight per stratum, finite and not negative, scaled to sum to 1:
    /// the stratum mix of a target population, taken as known.
    Given(&'a [f64]),
}

/// The options of [`ate_bounds`] and
/// [`ate_intersection`](intersection::ate_intersection): no assumptions and
/// the strata at their shares by default, set by the setters named after
/// the fields.
///
/// ```
/// use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone, StratumShares};
///
/// let weights = [0.25, 0.75];
/// let options = BoundsOptions::new()
///     .assumptions(Assumptions {
///         response: Some(Monotone::Increasing),
///         selection: None,
///     })
///     .shares(StratumShares::Given(&weights));
/// assert_eq!(options.get_shares(), StratumShares::Given(&weights));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BoundsOptions<'a> {
    assumptions: Assumptions,
    shares: StratumShares<'a>,
}

impl<'a> BoundsOptions<'a> {
    /// No assumptions, which gives Manski's bounds, and the strata weighted
    /// by their shares of the persons.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            assumptions: Assumptions {
                response: None,
                selection: None,
            },
            shares: StratumShares::Observed,
        }
    }

    /// What is assumed beyond the data. Default: nothing.
    #[must_use]
    pub const fn assumptions(mut self, assumptions: Assumptions) -> Self {
        self.assumptions = assumptions;
        self
    }

    /// The share each stratum has in the average. Default: its share of the
    /// persons.
    #[must_use]
    pub const fn shares(mut self, shares: StratumShares<'a>) -> Self {
        self.shares = shares;
        self
    }

    /// The value of [`assumptions`](Self::assumptions).
    #[must_use]
    pub const fn get_assumptions(&self) -> Assumptions {
        self.assumptions
    }

    /// The value of [`shares`](Self::shares).
    #[must_use]
    pub const fn get_shares(&self) -> StratumShares<'a> {
        self.shares
    }
}

/// One end of a bound with its standard error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct End {
    /// The end.
    pub value: f64,
    /// Its delta-method standard error, `None` where the end is not a smooth
    /// function of the cell shares, as at a tie between two candidates.
    pub se: Option<f64>,
}

/// The two ends of a bound.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ends {
    /// The lower end.
    pub lower: End,
    /// The upper end.
    pub upper: End,
}

/// The bounds on the average effect and on the two risks it contrasts.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bounds {
    effect: Ends,
    risk1: Ends,
    risk0: Ends,
    risk_ratio: Option<ratio::RiskRatio>,
}

impl Bounds {
    /// The average effect, $\mathbb{E}[Y(1)] - \mathbb{E}[Y(0)]$.
    #[must_use]
    pub const fn effect(&self) -> &Ends {
        &self.effect
    }

    /// The risk with the treatment, $\mathbb{E}[Y(1)]$.
    #[must_use]
    pub const fn risk1(&self) -> &Ends {
        &self.risk1
    }

    /// The risk without it, $\mathbb{E}[Y(0)]$.
    #[must_use]
    pub const fn risk0(&self) -> &Ends {
        &self.risk0
    }

    /// The sharp bounds on the risk ratio $\mathbb{E}[Y(1)] / \mathbb{E}[Y(0)]$, `None` when
    /// the risk without the treatment is 0 throughout; see [`ratio`].
    #[must_use]
    pub fn risk_ratio(&self) -> Option<&ratio::RiskRatio> {
        self.risk_ratio.as_ref()
    }
}

/// The result of [`ate_bounds`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct AteBounds {
    bounds: Bounds,
    assumptions: Assumptions,
    one_arm: Vec<usize>,
}

impl AteBounds {
    /// The bounds.
    #[must_use]
    pub const fn bounds(&self) -> &Bounds {
        &self.bounds
    }

    /// The assumptions they rest on.
    #[must_use]
    pub const fn assumptions(&self) -> &Assumptions {
        &self.assumptions
    }

    /// The strata, by position, with persons in one arm only and a weight
    /// above 0, where the selection assumption restricts nothing.
    #[must_use]
    pub fn one_arm(&self) -> &[usize] {
        &self.one_arm
    }
}

/// The bounds on the average effect of the treatment of the tables
/// `strata`, one [`Counts2x2`] per stratum with the treated as the exposed,
/// under the assumptions of `options`; see the [module](self).
///
/// `None` when the data contradict the assumptions, as both monotone
/// assumptions increasing do in a stratum whose treated have the lower risk.
///
/// The bounds need only the counts, so a table of persons is read into
/// them first: [`Counts2x2::from_table`] for one stratum and
/// [`tables_from_table`](crate::mantel_haenszel::tables_from_table) for one
/// table per level of a stratum column.
///
/// ```
/// use epistat_epi::Counts2x2;
/// use epistat_epi::bounds::{Assumptions, BoundsOptions, Monotone, ate_bounds};
///
/// let table = Counts2x2 {
///     exposed_cases: 30.0,
///     exposed_noncases: 70.0,
///     unexposed_cases: 40.0,
///     unexposed_noncases: 260.0,
/// };
/// let manski = ate_bounds(&[table], &BoundsOptions::new())?.expect("no assumptions");
/// let (lower, upper) = (manski.bounds().effect().lower.value, manski.bounds().effect().upper.value);
/// assert!((upper - lower - 1.0).abs() < 1e-12);
///
/// let options = BoundsOptions::new().assumptions(Assumptions {
///     response: Some(Monotone::Increasing),
///     selection: Some(Monotone::Increasing),
/// });
/// let both = ate_bounds(&[table], &options)?.expect("the treated have the higher risk");
/// assert_eq!(both.bounds().effect().lower.value, 0.0);
/// assert!((both.bounds().effect().upper.value - (0.3 - 40.0 / 300.0)).abs() < 1e-12);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when there are no strata, a count is negative or not
/// finite, or the given weights are not one per stratum, or one is negative,
/// not finite, or above 0 for a stratum without persons; [`Error::Invalid`]
/// when the strata with weight hold no persons.
pub fn ate_bounds(
    strata: &[Counts2x2],
    options: &BoundsOptions<'_>,
) -> Result<Option<AteBounds>, Error> {
    let rule = stratum::Rule::Assume(options.assumptions);
    Ok(
        stratum::bounds(strata, options.shares, rule)?.map(|(bounds, one_arm)| AteBounds {
            bounds,
            assumptions: options.assumptions,
            one_arm,
        }),
    )
}

/// The weight of each stratum, scaled to sum to 1, with the number of
/// persons of each.
pub(crate) fn stratum_weights(
    strata: &[Counts2x2],
    weights: StratumShares<'_>,
) -> Result<(Vec<f64>, Vec<f64>), Error> {
    check::non_empty("strata", strata.len())?;
    let mut persons = Vec::with_capacity(strata.len());
    for (s, t) in strata.iter().enumerate() {
        for (what, value) in [
            ("exposed_cases", t.exposed_cases),
            ("exposed_noncases", t.exposed_noncases),
            ("unexposed_cases", t.unexposed_cases),
            ("unexposed_noncases", t.unexposed_noncases),
        ] {
            crate::error::count(what, value, Some(s))?;
        }
        persons
            .push(t.exposed_cases + t.exposed_noncases + t.unexposed_cases + t.unexposed_noncases);
    }
    let raw: Vec<f64> = match weights {
        StratumShares::Observed => persons.clone(),
        StratumShares::Given(w) => {
            check::same_length("weights", strata.len(), w.len())?;
            check::weights("weights", w)?;
            if let Some(s) = (0..w.len()).find(|&s| w[s] > 0.0 && persons[s] == 0.0) {
                return Err(Error::Input(InputError::Domain {
                    what: "weights",
                    value: w[s],
                    domain: "0 for a stratum without persons",
                    row: Some(s),
                }));
            }
            w.to_vec()
        }
    };
    let total: f64 = raw.iter().sum();
    if total <= 0.0 {
        return Err(crate::error::invalid(
            "strata",
            "the strata with weight hold no persons",
        ));
    }
    Ok((raw.iter().map(|w| w / total).collect(), persons))
}
