//! Natural direct and indirect effects by the parametric g-formula: the
//! outcome simulated under one strategy with the mediators drawn under
//! another.
//!
//! # Estimand
//!
//! With the exposure strategies $a$ and $a^\ast$ (two of the interventions) and
//! the mediators, variables of given periods, the nested mean $y(e, m)$ is
//! the mean of the outcome simulated under strategy $e$ with every mediator
//! taking the value it takes under strategy $m$. For each simulated person
//! the mediators are simulated under $m$ in a world of their own, every
//! variable drawn as under [`GFormula`](super::GFormula), from the stream of
//! `replicate_seed` of the person's seed and 1; the outcome world is then
//! simulated under $e$ from the person's own stream, as `gformula` simulates
//! strategy $e$, with each mediator set to its value in the mediator world
//! after its draw and in place of the strategy's rule. The mediators under
//! $a$ and under $a^\ast$ share their draws, as the four outcome worlds share
//! theirs, so the differences have small Monte Carlo errors.
//!
//! With a point exposure and mediator and only baseline covariates,
//! $y(e, m)$ is the g-formula of $\mathbb{E}[Y(e, M(m))]$, the mediation formula, and the
//! effects are the natural effects under the assumptions of no unmeasured
//! confounding and cross-world independence (Pearl 2001; Robins and
//! Greenland 1992). When a time-varying variable between the exposure and
//! the outcome affects the mediator, the mediator world draws it
//! independently of the outcome world, so that the mediators are a random
//! draw from their distribution under $m$ given the baseline, and the
//! effects are the interventional analogues of the natural effects
//! (VanderWeele, Vansteelandt and Robins 2014; VanderWeele and Tchetgen
//! Tchetgen 2017; Lin et al. 2017). $y(1, 1) - y(0, 0)$ is then the overall
//! effect, which differs from the total effect of the strategies.
//!
//! A point exposure $A$ and mediator $M$ fit the person-period layout as two
//! periods of one time-varying variable, $A$ at period 0 and $M$ at period
//! 1, with the exposure strategies setting it at period 0 and the mediator
//! the variable at period 1; a confounder $L$ of the mediator that the
//! exposure affects is a variable of period 1 before it. The controlled
//! direct effect is the difference of two ordinary strategies that set the
//! mediators as well, for example by a schedule.
//!
//! # Effects and errors
//!
//! | Effect | Contrast |
//! | --- | --- |
//! | `pure_direct` | $y(1, 0) - y(0, 0)$ |
//! | `total_indirect` | $y(1, 1) - y(1, 0)$ |
//! | `total_direct` | $y(1, 1) - y(0, 1)$ |
//! | `pure_indirect` | $y(0, 1) - y(0, 0)$ |
//! | `total` | $y(1, 1) - y(0, 0)$ |
//! | `proportion` | `total_indirect / total` |
//!
//! at each reported period. Each has the Monte Carlo standard error of the
//! persons' values (of their differences for an effect, and of the ratio as
//! for [`GFormula`](super::GFormula)), and with a bootstrap the standard
//! deviation and interval of the replicates, each replicate refitting the
//! models and simulating all strategies again as `gformula` does.
//!
//! # References
//!
//! 1. Robins JM, Greenland S. Identifiability and exchangeability for direct
//!    and indirect effects. Epidemiology. 1992;3(2):143-55.
//! 2. Pearl J. Direct and indirect effects. In: Proceedings of the Seventeenth
//!    Conference on Uncertainty in Artificial Intelligence. San Francisco:
//!    Morgan Kaufmann; 2001. p. 411-20.
//! 3. VanderWeele TJ, Vansteelandt S, Robins JM. Effect decomposition in the
//!    presence of an exposure-induced mediator-outcome confounder.
//!    Epidemiology. 2014;25(2):300-6.
//! 4. VanderWeele TJ, Tchetgen Tchetgen EJ. Mediation analysis with time
//!    varying exposures and mediators. J R Stat Soc Series B Stat Methodol.
//!    2017;79(3):917-38.
//! 5. Lin SH, Young J, Logan R, Tchetgen Tchetgen EJ, VanderWeele TJ.
//!    Parametric mediational g-formula approach to mediation analysis with
//!    time-varying exposures, mediators, and confounders. Epidemiology.
//!    2017;28(2):266-74.
//! 6. Wang A, Arah OA. G-computation demonstration in causal mediation
//!    analysis. Eur J Epidemiol. 2015;30(10):1119-27.

use epistat_rng::replicate_seed;

use super::closures::{replicate_means, with_limits};
use super::simulate::{self, EFFECTS, NESTED, NestedPlan};
use super::{
    Covariate, GFormulaOptions, Intervention, Models, Outcome, PersonPeriods, SimulatedEstimate,
    fit, prepare,
};
use crate::error::{Error, Result};
use crate::mediation::proportion_defined;

/// A mediator: a time-varying variable at some periods.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mediator {
    /// The time-varying variable.
    pub variable: usize,
    /// The periods at which it is a mediator, from 0, every period when
    /// `None`. Periods after the last one simulated have no effect.
    pub periods: Option<Vec<u32>>,
}

/// The strategies and mediators of [`gformula_mediation`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NaturalEffects {
    exposed: usize,
    reference: usize,
    mediators: Vec<Mediator>,
    controlled: Option<[usize; 2]>,
}

impl NaturalEffects {
    /// The effects of the strategies at positions `exposed` and `reference`
    /// among the interventions, through `mediators`, with the strategies of
    /// the controlled direct effect at `controlled` when given.
    #[must_use]
    pub const fn new(
        exposed: usize,
        reference: usize,
        mediators: Vec<Mediator>,
        controlled: Option<[usize; 2]>,
    ) -> Self {
        Self {
            exposed,
            reference,
            mediators,
            controlled,
        }
    }

    /// The position among the interventions of the strategy with the
    /// exposure at its exposed level $a$.
    #[must_use]
    pub const fn exposed(&self) -> usize {
        self.exposed
    }

    /// The position of the strategy with the exposure at its reference level
    /// $a^\ast$.
    #[must_use]
    pub const fn reference(&self) -> usize {
        self.reference
    }

    /// The mediators, at least one.
    #[must_use]
    pub fn mediators(&self) -> &[Mediator] {
        &self.mediators
    }

    /// The positions of the two strategies of the controlled direct effect,
    /// the exposure at $a$ and at $a^\ast$ with the mediators set by both, or
    /// `None` for no controlled direct effect.
    #[must_use]
    pub fn controlled(&self) -> Option<&[usize; 2]> {
        self.controlled.as_ref()
    }
}

/// The result of [`gformula_mediation`]: the nested means and the effects at
/// each reported period, with the names of
/// [`Mediation`](crate::mediation::Mediation).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GFormulaMediation {
    periods: Vec<i64>,
    nested: [[Vec<SimulatedEstimate>; 2]; 2],
    controlled_direct: Option<Vec<SimulatedEstimate>>,
    pure_direct: Vec<SimulatedEstimate>,
    total_indirect: Vec<SimulatedEstimate>,
    total_direct: Vec<SimulatedEstimate>,
    pure_indirect: Vec<SimulatedEstimate>,
    total: Vec<SimulatedEstimate>,
    proportion_mediated: Vec<SimulatedEstimate>,
    models: Models,
    simulated: usize,
    replicates: usize,
    failed_replicates: usize,
}

impl GFormulaMediation {
    /// The periods the values refer to: $0, \dots, K - 1$ for a survival
    /// outcome, $K - 1$ for an outcome at the end of follow-up.
    #[must_use]
    pub fn periods(&self) -> &[i64] {
        &self.periods
    }

    /// $y(e, m)$ indexed `[e][m]`, the outcome's strategy $e$ and the
    /// mediators' strategy $m$, 1 for the exposed and 0 for the reference
    /// strategy, by period.
    #[must_use]
    pub const fn nested(&self) -> &[[Vec<SimulatedEstimate>; 2]; 2] {
        &self.nested
    }

    /// The controlled direct effect, the difference of the two controlled
    /// strategies, when they are given.
    #[must_use]
    pub fn controlled_direct(&self) -> Option<&[SimulatedEstimate]> {
        self.controlled_direct.as_deref()
    }

    /// The pure natural direct effect, $y(1, 0) - y(0, 0)$.
    #[must_use]
    pub fn pure_direct(&self) -> &[SimulatedEstimate] {
        &self.pure_direct
    }

    /// The total natural indirect effect, $y(1, 1) - y(1, 0)$.
    #[must_use]
    pub fn total_indirect(&self) -> &[SimulatedEstimate] {
        &self.total_indirect
    }

    /// The total natural direct effect, $y(1, 1) - y(0, 1)$.
    #[must_use]
    pub fn total_direct(&self) -> &[SimulatedEstimate] {
        &self.total_direct
    }

    /// The pure natural indirect effect, $y(0, 1) - y(0, 0)$.
    #[must_use]
    pub fn pure_indirect(&self) -> &[SimulatedEstimate] {
        &self.pure_indirect
    }

    /// The total (or overall) effect, $y(1, 1) - y(0, 0)$.
    #[must_use]
    pub fn total(&self) -> &[SimulatedEstimate] {
        &self.total
    }

    /// The proportion mediated, `total_indirect / total`, with no estimate
    /// where the total effect is 0 or the pure direct and total indirect
    /// effects have opposite signs.
    #[must_use]
    pub fn proportion_mediated(&self) -> &[SimulatedEstimate] {
        &self.proportion_mediated
    }

    /// The fitted models.
    #[must_use]
    pub const fn models(&self) -> &Models {
        &self.models
    }

    /// The number of persons simulated for each strategy.
    #[must_use]
    pub const fn simulated(&self) -> usize {
        self.simulated
    }

    /// The bootstrap replicates asked for.
    #[must_use]
    pub const fn replicates(&self) -> usize {
        self.replicates
    }

    /// The replicates left out because a model could not be fitted.
    #[must_use]
    pub const fn failed_replicates(&self) -> usize {
        self.failed_replicates
    }
}

/// Natural (or interventional) direct and indirect effects by the parametric
/// g-formula: fits the models as [`GFormula`](super::GFormula) does,
/// simulates the outcome under each of the two exposure strategies of
/// `effects` with the mediators drawn under each, and gives the nested means
/// and effects with Monte Carlo errors and, with
/// [`GFormulaOptions::bootstrap`], bootstrap limits.
///
/// The options' reference strategy and [`GFormulaOptions::keep_simulated`]
/// are not used.
///
/// # Errors
///
/// As [`GFormula`](super::GFormula), and [`Error::Invalid`] for effects that
/// name an intervention that does not exist, the same strategy for both
/// exposure levels, no mediator, a mediator variable that does not exist, or
/// mediators at no period simulated.
pub fn gformula_mediation(
    data: &PersonPeriods<'_>,
    covariates: &[Covariate],
    outcome: &Outcome<'_>,
    interventions: &[Intervention],
    effects: &NaturalEffects,
    options: &GFormulaOptions,
) -> Result<GFormulaMediation> {
    let count = interventions.len();
    let mut positions = vec![effects.exposed, effects.reference];
    positions.extend(effects.controlled.into_iter().flatten());
    if positions.iter().any(|&p| p >= count) {
        return Err(Error::invalid(
            "effects",
            "names no intervention: its position is beyond the interventions given",
        ));
    }
    if effects.exposed == effects.reference {
        return Err(Error::invalid(
            "effects",
            "the exposed and reference strategies are the same",
        ));
    }
    if effects.mediators.is_empty() {
        return Err(Error::invalid("effects", "there is no mediator"));
    }
    let prepared = prepare::prepare(data, covariates, outcome, interventions, options)?;
    let (width, periods) = (prepared.width, prepared.periods);
    let mut mask = vec![false; periods * width];
    for mediator in &effects.mediators {
        if mediator.variable >= width {
            return Err(Error::invalid(
                "effects",
                "a mediator names a time-varying variable that does not exist",
            ));
        }
        for k in 0..periods {
            let at = match &mediator.periods {
                None => true,
                Some(list) => list.iter().any(|&p| p as usize == k),
            };
            if at {
                mask[k * width + mediator.variable] = true;
            }
        }
    }
    if !mask.contains(&true) {
        return Err(Error::invalid(
            "effects",
            "the mediators are at no period simulated",
        ));
    }
    let plan = NestedPlan {
        exposed: effects.exposed + 1,
        reference: effects.reference + 1,
        mask,
        controlled: effects.controlled.map(|c| c.map(|p| p + 1)),
    };

    let n = prepared.persons();
    let ones = vec![1.0; n];
    let fitted = fit::fit_all(
        &prepared,
        covariates,
        outcome,
        &ones,
        options.nuisance_policy,
    )?;
    let point_seed = replicate_seed(options.seed, 0);
    let sources = simulate::sources(&ones, options.simulated, point_seed);
    let point = simulate::run_nested(
        &prepared, covariates, outcome, &fitted, &sources, point_seed, &plan,
    )?;
    let (replicates, failed) = replicate_means(
        &prepared,
        covariates,
        outcome,
        options,
        |fitted, sources, seed| {
            let run =
                simulate::run_nested(&prepared, covariates, outcome, fitted, sources, seed, &plan)?;
            Ok(run.means())
        },
    )?;

    let reported = prepared.reported_periods();
    let quantity = |q: usize| -> Result<Vec<SimulatedEstimate>> {
        (0..reported.len())
            .map(|t| {
                let m = &point.value[q][t];
                let values = (!replicates.is_empty())
                    .then(|| replicates.iter().map(|rep| rep[q][t]).collect());
                let mut e = with_limits(m.mean, values, options)?;
                e.monte_carlo_se = m.standard_error();
                Ok(e)
            })
            .collect()
    };
    let effect = |j: usize| quantity(NESTED + j);
    let (pnde, tnie, te) = (NESTED, NESTED + 1, NESTED + 4);
    let proportion_mediated = (0..reported.len())
        .map(|t| {
            let value = |q: usize| point.value[q][t].mean;
            if !proportion_defined(value(pnde), value(tnie), value(te)) {
                return Ok(SimulatedEstimate::default());
            }
            let values = (!replicates.is_empty()).then(|| {
                replicates
                    .iter()
                    .map(|rep| (rep[te][t] != 0.0).then(|| rep[tnie][t] / rep[te][t]))
                    .collect::<Option<Vec<f64>>>()
            });
            let mut e = with_limits(value(tnie) / value(te), values.flatten(), options)?;
            // The ratio's error from the moments of its parts; that of
            // tnie - te = -pnde enters through its variance only.
            e.monte_carlo_se = simulate::ratio_standard_error(
                &point.value[tnie][t],
                &point.value[te][t],
                &point.value[pnde][t],
            );
            Ok(e)
        })
        .collect::<Result<Vec<_>>>()?;
    let controlled_direct = effects
        .controlled
        .is_some()
        .then(|| quantity(NESTED + EFFECTS.len()))
        .transpose()?;
    Ok(GFormulaMediation {
        periods: reported
            .iter()
            .map(|&k| i64::try_from(k).unwrap_or(i64::MAX))
            .collect(),
        nested: [[quantity(3)?, quantity(2)?], [quantity(1)?, quantity(0)?]],
        controlled_direct,
        pure_direct: effect(0)?,
        total_indirect: effect(1)?,
        total_direct: effect(2)?,
        pure_indirect: effect(3)?,
        total: effect(4)?,
        proportion_mediated,
        models: fitted.report(),
        simulated: sources.len(),
        replicates: options.bootstrap.map_or(0, |b| b.replicates),
        failed_replicates: failed,
    })
}
