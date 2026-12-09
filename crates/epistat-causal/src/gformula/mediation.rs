//! Natural direct and indirect effects by the parametric g-formula: the
//! outcome simulated under one strategy with the mediators drawn under
//! another.
//!
//! # Estimand
//!
//! With the exposure strategies `a` and `a*` (two of the interventions) and
//! the mediators, variables of given periods, the nested mean `y(e, m)` is
//! the mean of the outcome simulated under strategy `e` with every mediator
//! taking the value it takes under strategy `m`. For each simulated person
//! the mediators are simulated under `m` in a world of their own, every
//! variable drawn as under [`gformula`](super::gformula), from the stream of
//! `replicate_seed` of the person's seed and 1; the outcome world is then
//! simulated under `e` from the person's own stream, as `gformula` simulates
//! strategy `e`, with each mediator set to its value in the mediator world
//! after its draw and in place of the strategy's rule. The mediators under
//! `a` and under `a*` share their draws, as the four outcome worlds share
//! theirs, so the differences have small Monte Carlo errors.
//!
//! With a point exposure and mediator and only baseline covariates, `y(e,
//! m)` is the g-formula of `E[Y(e, M(m))]`, the mediation formula, and the
//! effects are the natural effects under the assumptions of no unmeasured
//! confounding and cross-world independence (Pearl 2001; Robins and
//! Greenland 1992). When a time-varying variable between the exposure and
//! the outcome affects the mediator, the mediator world draws it
//! independently of the outcome world, so that the mediators are a random
//! draw from their distribution under `m` given the baseline, and the
//! effects are the interventional analogues of the natural effects
//! (VanderWeele, Vansteelandt and Robins 2014; VanderWeele and Tchetgen
//! Tchetgen 2017; Lin et al. 2017). `y(1, 1) - y(0, 0)` is then the overall
//! effect, which differs from the total effect of the strategies.
//!
//! A point exposure `A` and mediator `M` fit the person-period layout as two
//! periods of one time-varying variable, `A` at period 0 and `M` at period
//! 1, with the exposure strategies setting it at period 0 and the mediator
//! the variable at period 1; a confounder `L` of the mediator that the
//! exposure affects is a variable of period 1 before it. The controlled
//! direct effect is the difference of two ordinary strategies that set the
//! mediators as well, for example by a schedule.
//!
//! # Effects and errors
//!
//! ```text
//! pure_direct     y(1, 0) - y(0, 0)        total_direct    y(1, 1) - y(0, 1)
//! total_indirect  y(1, 1) - y(1, 0)        pure_indirect   y(0, 1) - y(0, 0)
//! total           y(1, 1) - y(0, 0)        proportion      total_indirect / total
//! ```
//!
//! at each reported period. Each has the Monte Carlo standard error of the
//! persons' values (of their differences for an effect, and of the ratio as
//! for [`gformula`](super::gformula)), and with a bootstrap the standard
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
    /// The position among the interventions of the strategy with the
    /// exposure at its exposed level `a`.
    pub exposed: usize,
    /// The position of the strategy with the exposure at its reference level
    /// `a*`.
    pub reference: usize,
    /// The mediators, at least one.
    pub mediators: Vec<Mediator>,
    /// The positions of the two strategies of the controlled direct effect,
    /// the exposure at `a` and at `a*` with the mediators set by both, or
    /// `None` for no controlled direct effect.
    pub controlled: Option<[usize; 2]>,
}

/// The result of [`gformula_mediation`]: the nested means and the effects at
/// each reported period, with the names of
/// [`Mediation`](crate::mediation::Mediation).
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct GFormulaMediation {
    /// The periods the values refer to: `0..K` for a survival outcome, `K - 1`
    /// for an outcome at the end of follow-up.
    pub periods: Vec<i64>,
    /// `y(e, m)` indexed `[e][m]`, the outcome's strategy `e` and the
    /// mediators' strategy `m`, 1 for the exposed and 0 for the reference
    /// strategy, by period.
    pub nested: [[Vec<SimulatedEstimate>; 2]; 2],
    /// The controlled direct effect, the difference of the two controlled
    /// strategies, when they are given.
    pub controlled_direct: Option<Vec<SimulatedEstimate>>,
    /// The pure natural direct effect, `y(1, 0) - y(0, 0)`.
    pub pure_direct: Vec<SimulatedEstimate>,
    /// The total natural indirect effect, `y(1, 1) - y(1, 0)`.
    pub total_indirect: Vec<SimulatedEstimate>,
    /// The total natural direct effect, `y(1, 1) - y(0, 1)`.
    pub total_direct: Vec<SimulatedEstimate>,
    /// The pure natural indirect effect, `y(0, 1) - y(0, 0)`.
    pub pure_indirect: Vec<SimulatedEstimate>,
    /// The total (or overall) effect, `y(1, 1) - y(0, 0)`.
    pub total: Vec<SimulatedEstimate>,
    /// The proportion mediated, `total_indirect / total`, with no estimate
    /// where the total effect is 0 or the pure direct and total indirect
    /// effects have opposite signs.
    pub proportion_mediated: Vec<SimulatedEstimate>,
    /// The fitted models.
    pub models: Models,
    /// The number of persons simulated for each strategy.
    pub simulated: usize,
    /// The bootstrap replicates asked for.
    pub replicates: usize,
    /// The replicates left out because a model could not be fitted.
    pub failed_replicates: usize,
}

/// Natural (or interventional) direct and indirect effects by the parametric
/// g-formula: fits the models as [`gformula`](super::gformula) does,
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
/// As [`gformula`](super::gformula), and [`Error::Invalid`] for effects that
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
    let fitted = fit::fit_all(&prepared, covariates, outcome, &ones)?;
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
