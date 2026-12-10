//! Matching after multiple imputation, and the pooled effect.
//!
//! The caller imputes the missing values and gives the `m` completed data
//! sets. Nothing here imputes. Each set is matched by the door, and
//! [`pooled_from_matched`] estimates the effect in every matched set with
//! [`estimate_effects`], with the outcome and covariates of that set, and
//! pools the effects over the sets by Rubin's rules with the Barnard-Rubin
//! degrees of freedom ([`epistat_inference::pooling`]). Its documentation
//! says how to match within each set or across the sets on the averaged
//! score, the two approaches of `MatchThem::matchthem()` \[1\] and Leyrat et
//! al. \[2\]. Each set's variance is the squared standard error of its
//! effect, cluster-robust as the [`EffectSpec`] says. The caller chooses the
//! complete-data degrees of freedom with a [`CompleteDataDf`]. The usual
//! rule, [`CompleteDataDf::Residual`], is the smallest, over the sets, of the
//! number of rows of the fit less the number of coefficients, which is what
//! `mice::pool()` takes from the first fit of sets of equal size.
//!
//! A ratio or an odds ratio is pooled on the log scale, so [`PooledEffects`]
//! holds the pooled log ratio and log odds ratio. Rubin's rules assume that
//! the estimate is close to normal.
//!
//! The matching and the effects are checked against `MatchThem` 1.2.1 and
//! `mice` 3.19.0 on data sets imputed once in R. The pooling is checked
//! against `mice::pool()` in `epistat-inference`.
//!
//! # References
//!
//! 1. Pishgar F, Greifer N, Leyrat C, Stuart E. MatchThem: matching and
//!    weighting after multiple imputation. R J. 2021;13(2):292-305.
//! 2. Leyrat C, Seaman SR, White IR, Douglas I, Smeeth L, Kim J, et al.
//!    Propensity score analysis with partially observed covariates: how
//!    should multiple imputation be used? Stat Methods Med Res.
//!    2019;28(1):3-19.
//! 3. Rubin DB. Multiple Imputation for Nonresponse in Surveys. New York:
//!    Wiley; 1987.

use crate::{Error, Matched};

use rayon::prelude::*;

use epistat_core::FitError;
use epistat_inference::pooling::{Dfcom, Pooled, rubin_values};

use crate::effects::{
    Effect, EffectEstimates, EffectSpec, MatchedSample, UnitData, estimate_effects,
};

/// The complete-data degrees of freedom that the Barnard-Rubin correction
/// of the pooled degrees of freedom uses.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CompleteDataDf {
    /// The smallest over the sets of the rows of the fit less the number of
    /// coefficients, at least 1 ([`Dfcom::residual`]).
    Residual,
    /// The smallest over the sets of the rows of the fit less the number of
    /// coefficients, not limited below. A set with no more rows than
    /// coefficients makes the pooling fail with [`Error::Input`].
    RowsLessCoefficients,
    /// A value of the caller's, for a model whose information is not in its
    /// rows (the events of a Cox model, see
    /// [`Dfcom::events`]), or `None` for infinite
    /// degrees of freedom.
    Given(Option<f64>),
}

impl CompleteDataDf {
    fn value(self, estimates: &[EffectEstimates]) -> Option<f64> {
        let smallest = |df: fn(&EffectEstimates) -> f64| {
            estimates.iter().map(df).fold(f64::INFINITY, f64::min)
        };
        match self {
            Self::Residual => Some(smallest(|e| {
                e.rows.saturating_sub(e.coefficients.len()).max(1) as f64
            })),
            Self::RowsLessCoefficients => {
                Some(smallest(|e| e.rows as f64 - e.coefficients.len() as f64))
            }
            Self::Given(df) => df,
        }
    }
}

/// The effects of a treatment pooled over the imputed data sets.
///
/// An effect is `None` when a data set gives no standard error for it, or the
/// effect does not exist for the model, as in [`EffectEstimates`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PooledEffects {
    difference: Option<Pooled>,
    ratio: Option<Pooled>,
    log_ratio: Option<Pooled>,
    odds_ratio: Option<Pooled>,
    log_odds_ratio: Option<Pooled>,
    complete_data_df: Option<f64>,
}

impl PooledEffects {
    /// The difference of the average predictions.
    #[must_use]
    pub fn difference(&self) -> Option<&Pooled> {
        self.difference.as_ref()
    }

    /// The log of the ratio.
    #[must_use]
    pub fn log_ratio(&self) -> Option<&Pooled> {
        self.log_ratio.as_ref()
    }

    /// The odds ratio. Prefer [`Self::log_odds_ratio`].
    #[must_use]
    pub fn odds_ratio(&self) -> Option<&Pooled> {
        self.odds_ratio.as_ref()
    }

    /// The log of the odds ratio.
    #[must_use]
    pub fn log_odds_ratio(&self) -> Option<&Pooled> {
        self.log_odds_ratio.as_ref()
    }

    /// The complete-data degrees of freedom given to the pooling, `None` for
    /// infinite.
    #[must_use]
    pub const fn complete_data_df(&self) -> Option<f64> {
        self.complete_data_df
    }
}

/// The effects of every data set and their pooled value.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ImputedEffects {
    per_set: Vec<EffectEstimates>,
    pooled: PooledEffects,
}

impl ImputedEffects {
    /// The estimates of each data set, in the order given.
    #[must_use]
    pub fn per_set(&self) -> &[EffectEstimates] {
        &self.per_set
    }

    /// The pooled effects.
    #[must_use]
    pub const fn pooled(&self) -> &PooledEffects {
        &self.pooled
    }
}

/// Pools the effects of the data sets by Rubin's rules, with the
/// complete-data degrees of freedom `df`.
///
/// # Errors
///
/// [`Error::TooFewSets`] for fewer than two sets, [`Error::Input`] when
/// `df` is [`CompleteDataDf::RowsLessCoefficients`] and a data set has no more
/// rows than coefficients, and [`Error::Inference`] when the pooling fails.
pub fn pool_effects(
    estimates: &[EffectEstimates],
    df: CompleteDataDf,
) -> Result<PooledEffects, Error> {
    if estimates.len() < 2 {
        return Err(Error::TooFewSets {
            found: estimates.len(),
        });
    }
    let dfcom = df.value(estimates);
    let pool = |pick: fn(&EffectEstimates) -> Option<Effect>| -> Result<Option<Pooled>, Error> {
        let mut q = Vec::with_capacity(estimates.len());
        let mut u = Vec::with_capacity(estimates.len());
        for e in estimates {
            let Some(effect) = pick(e) else {
                return Ok(None);
            };
            let Some(se) = effect.se else {
                return Ok(None);
            };
            q.push(effect.estimate);
            u.push(se * se);
        }
        let dfcom = match dfcom {
            Some(df) => Dfcom::finite(df)?,
            None => Dfcom::INFINITE,
        };
        Ok(Some(rubin_values(&q, &u, dfcom)?))
    };
    Ok(PooledEffects {
        difference: pool(|e| Some(e.difference))?,
        ratio: pool(|e| e.ratio)?,
        log_ratio: pool(|e| e.log_ratio)?,
        odds_ratio: pool(|e| e.odds_ratio)?,
        log_odds_ratio: pool(|e| e.log_odds_ratio)?,
        complete_data_df: dfcom,
    })
}

/// Estimates the effect in every matched data set and pools it, from the
/// matches of the door.
///
/// `matched` holds the match of each completed data set, as
/// [`treatment::match_groups`](crate::treatment::match_groups) gives it for
/// that set, and `data` the treatment, the outcome and the covariates of the
/// same set, in its row order. Each set's sample is
/// [`MatchedSample::from_matched`], its effect [`estimate_effects`] with
/// `spec`, and the effects are pooled as [`pool_effects`] pools them with
/// the complete-data degrees of freedom `df`.
///
/// Matching within each set is one call of the door per set. Matching
/// across the sets is the door with the averaged score: match each set
/// once, average [`Matched::distance`] over the sets, add the average to
/// every set as a numeric column and match each set again with
/// [`treatment::Distance::Score`](crate::treatment::Distance::Score) on it.
///
/// # Errors
///
/// [`Error::TooFewSets`] for fewer than two sets, [`Error::Input`] when
/// `data` has another number of sets than `matched`, and those of
/// [`MatchedSample::from_matched`], [`estimate_effects`] and
/// [`pool_effects`].
pub fn pooled_from_matched(
    matched: &[Matched],
    data: &[UnitData],
    spec: &EffectSpec,
    df: CompleteDataDf,
) -> Result<ImputedEffects, Error> {
    if matched.len() < 2 {
        return Err(Error::TooFewSets {
            found: matched.len(),
        });
    }
    if data.len() != matched.len() {
        return Err(Error::length("data", matched.len(), data.len()));
    }
    let per_set = in_set_order(
        matched
            .par_iter()
            .zip(data)
            .map(|(matched, units)| {
                estimate_effects(&MatchedSample::from_matched(matched, units)?, spec)
                    .map_err(FitError::into_error)
            })
            .collect(),
    )?;
    let pooled = pool_effects(&per_set, df)?;
    Ok(ImputedEffects { per_set, pooled })
}

/// The results of the sets in the order of the sets, or the error of the
/// first set that failed, whichever thread finished first.
fn in_set_order<T>(results: Vec<Result<T, Error>>) -> Result<Vec<T>, Error> {
    results.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::OutcomeModel;
    use epistat_core::Estimand;

    /// The effect of one small sample whose outcome depends on `shift`.
    fn estimates(shift: f64) -> EffectEstimates {
        let treated = vec![true, true, true, false, false, false];
        let outcome = vec![3.0 + shift, 4.5, 5.0, 2.0, 2.5 - shift, 3.5];
        let sample = MatchedSample::new(
            treated,
            vec![1.0; 6],
            outcome,
            Vec::new(),
            vec![Some(0), Some(1), Some(2), Some(0), Some(1), Some(2)],
            (0..6).collect(),
        )
        .expect("a valid sample");
        estimate_effects(
            &sample,
            &EffectSpec::new(OutcomeModel::Linear, Estimand::Att),
        )
        .expect("a fit")
    }

    /// Sets with no more rows than coefficients: the clamped rule pools with
    /// one degree of freedom, the unclamped rule has none to give and refuses
    /// the input.
    #[test]
    fn sets_without_residual_degrees_of_freedom() {
        let mut tiny = vec![estimates(0.0), estimates(0.4), estimates(-0.3)];
        for e in &mut tiny {
            e.rows = e.coefficients.len();
        }
        let pooled = pool_effects(&tiny, CompleteDataDf::Residual).unwrap();
        assert_eq!(pooled.complete_data_df(), Some(1.0));
        assert!(matches!(
            pool_effects(&tiny, CompleteDataDf::RowsLessCoefficients),
            Err(Error::Input(_))
        ));
    }
}
