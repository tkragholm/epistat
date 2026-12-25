//! The bootstrap replicates of a contrast: the compact and closed-form
//! refits where they apply, and the model's own fit for every other.

use epistat_core::{Bootstrap, CaseWeights, Seed};
use epistat_kernels::math;
use epistat_linalg::{Mat, serial};
use epistat_stats::sum::{exact, exact_by_group};
use rayon::prelude::*;

use super::{ContrastDesign, ContrastReplicate, FittedModel, Means, OutcomeModel, mean};
use crate::data::CostData;
use crate::prepared::{
    BATCH, PreparedGammaDesign, PreparedPredictionDesign, PreparedScratch, PreparedTwoPartDesign,
};
use crate::tweedie::LINEAR_PREDICTOR_CLIP;
use crate::two_part::TwoPartWarmStart;
use crate::{Error, Tweedie, TwoPart};

/// The untreated rows from which the replicates use the compact design, and
/// for a two-part model the positive ones.
///
/// Below it a replicate's information matrix is more often nearly singular,
/// where the compact products lose most, and the fits take little time.
const COMPACT_MIN_ROWS: usize = 5_000;

/// The means of a replicate, and the coefficients of a two-part model.
struct Refit {
    means: Means,
    coefficients: Option<TwoPartWarmStart>,
}

/// Working memory of one thread. A refit does not depend on what it held.
#[derive(Default)]
struct Scratch {
    draws: [Vec<f64>; BATCH],
    untreated: [Vec<f64>; BATCH],
    treated: [Vec<f64>; BATCH],
    prepared: PreparedScratch,
}

/// The replicates of `model`, whose starting values are the coefficients of
/// the fit, on the costs of the two arms of `design`.
pub(super) fn run(
    design: &ContrastDesign,
    treated: &[f64],
    untreated: &[f64],
    model: &OutcomeModel,
    bootstrap: Bootstrap,
) -> Vec<ContrastReplicate> {
    let refits = Refits {
        design,
        treated,
        untreated,
        model,
    };
    let seeds: Vec<Seed> = (0_u64..)
        .take(bootstrap.replicates)
        .map(|replicate| epistat_rng::replicate_seed(bootstrap.seed, replicate))
        .collect();
    let fast: Vec<Option<Refit>> = match Fast::new(&refits) {
        Some(fast) => seeds
            .par_chunks(BATCH)
            .map_init(Scratch::default, |scratch, seeds| {
                refits.draw(seeds, scratch);
                serial::run(|| fast.refit(&refits, seeds.len(), scratch))
            })
            .flatten_iter()
            .collect(),
        None => seeds.iter().map(|_| None).collect(),
    };
    seeds
        .into_par_iter()
        .zip(fast)
        .map_init(Scratch::default, |scratch, (seed, refit)| {
            let refit = refit.map_or_else(
                || {
                    refits.draw(&[seed], scratch);
                    serial::run(|| refits.full(scratch))
                },
                Ok,
            );
            match refit {
                Ok(Refit {
                    means,
                    coefficients,
                }) => ContrastReplicate {
                    seed,
                    means: Some(means),
                    coefficients,
                    failure: None,
                    used: means.difference().is_finite(),
                },
                Err(error) => ContrastReplicate {
                    seed,
                    means: None,
                    coefficients: None,
                    failure: Some(error),
                    used: false,
                },
            }
        })
        .collect()
}

/// What every replicate reads.
struct Refits<'a> {
    design: &'a ContrastDesign,
    treated: &'a [f64],
    untreated: &'a [f64],
    model: &'a OutcomeModel,
}

impl Refits<'_> {
    /// Write the draws of `seeds` and the weights they give the rows.
    fn draw(&self, seeds: &[Seed], scratch: &mut Scratch) {
        for (k, &seed) in seeds.iter().enumerate() {
            let draws = &mut scratch.draws[k];
            epistat_rng::dirichlet_weights(self.design.n_clusters, seed, draws);
            let (untreated, treated) = (&mut scratch.untreated[k], &mut scratch.treated[k]);
            self.design.untreated.write_weights(draws, untreated);
            self.design.treated.write_weights(draws, treated);
        }
    }

    /// The means of a replicate that predicts `untreated` for the treated.
    fn means(&self, weights: &[f64], untreated: f64) -> Option<Means> {
        let means = Means {
            treated: mean(self.treated, weights),
            untreated,
        };
        means.difference().is_finite().then_some(means)
    }

    /// The model's own fit under the first column of weights.
    fn full(&self, scratch: &Scratch) -> Result<Refit, Error> {
        let x = Mat::as_ref(&self.design.untreated.x);
        let data = CostData::builder(x, self.untreated)
            .weights(CaseWeights::new(&scratch.untreated[0])?)
            .build()?;
        let fit = self.model.fit_data(&data)?;
        let weights = &scratch.treated[0];
        let untreated = fit.predict_mean(Mat::as_ref(&self.design.treated.x), weights)?;
        Ok(Refit {
            means: Means {
                treated: mean(self.treated, weights),
                untreated,
            },
            coefficients: match fit {
                FittedModel::TwoPart(fit) => Some(TwoPartWarmStart {
                    logit: fit.logit.coefficients,
                    gamma: fit.gamma.coefficients,
                }),
                _ => None,
            },
        })
    }
}

/// A refit that does not run the model's own fit. It returns `None` for a
/// replicate it does not trust, which the model's own fit then decides.
enum Fast<'a> {
    Gamma {
        design: Box<PreparedGammaDesign>,
        prediction: &'a PreparedPredictionDesign,
        model: &'a Tweedie,
        start: &'a [f64],
    },
    TwoPart {
        design: Box<PreparedTwoPartDesign>,
        prediction: &'a PreparedPredictionDesign,
        model: &'a TwoPart,
        start: &'a TwoPartWarmStart,
    },
    Intercept(ClusterSums),
}

impl<'a> Fast<'a> {
    fn new(refits: &Refits<'a>) -> Option<Self> {
        let &Refits {
            design,
            untreated: y,
            model,
            ..
        } = refits;
        let x = &design.untreated.x;
        // 1 and 2 are exact codes of an intercept and of the gamma variance.
        #[expect(clippy::float_cmp, reason = "exact codes")]
        let (intercept_alone, gamma) = (
            x.ncols() == 1 && x.col_as_slice(0).iter().all(|&value| value == 1.0),
            matches!(model, OutcomeModel::Tweedie(model) if *model.get_power() == 2.0),
        );
        if matches!(model, OutcomeModel::LogNormal(_) | OutcomeModel::Tweedie(_) if !gamma) {
            return None;
        }
        if intercept_alone {
            return ClusterSums::new(refits).map(Self::Intercept);
        }
        if y.len() < COMPACT_MIN_ROWS {
            return None;
        }
        match model {
            OutcomeModel::Tweedie(model) => Some(Self::Gamma {
                design: Box::new(design.covariates.gamma(y)?),
                prediction: design.prediction()?,
                model,
                start: model.get_start()?,
            }),
            OutcomeModel::TwoPart(model) => {
                if y.iter().filter(|&&cost| cost > 0.0).count() < COMPACT_MIN_ROWS {
                    return None;
                }
                let prepared = if model.get_regularisation().is_active() {
                    design.covariates.two_part_for_penalised_fits(y)
                } else {
                    design.covariates.two_part(y)
                };
                Some(Self::TwoPart {
                    design: Box::new(prepared?),
                    prediction: design.prediction()?,
                    model,
                    start: model.get_start()?,
                })
            }
            OutcomeModel::LogNormal(_) => None,
        }
    }

    /// The first `n` replicates of `scratch`. A replicate does not depend on
    /// those beside it.
    fn refit(&self, refits: &Refits<'_>, n: usize, scratch: &mut Scratch) -> Vec<Option<Refit>> {
        let Scratch {
            draws,
            untreated,
            treated,
            prepared,
        } = scratch;
        let one = |means: Option<Means>| {
            means.map(|means| Refit {
                means,
                coefficients: None,
            })
        };
        match self {
            Self::Intercept(sums) => (0..n)
                .map(|k| sums.refit(refits, &draws[k], &treated[k]))
                .collect(),
            Self::Gamma {
                design,
                prediction,
                model,
                start,
            } => {
                if let Some(weights) = batch(n, untreated) {
                    let fits = design.fit_batch(weights, start, model, prepared);
                    let columns = treated.each_ref().map(Vec::as_slice);
                    // A refused fit has no coefficients, and its mean is not
                    // read.
                    let coefficients = fits
                        .each_ref()
                        .map(|fit| fit.as_ref().map_or(*start, |fit| &fit.coefficients));
                    let means = prediction.mean_gamma_batch(coefficients, columns);
                    return (0..BATCH)
                        .map(|k| {
                            fits[k].as_ref().ok()?;
                            one(refits.means(columns[k], means[k]))
                        })
                        .collect();
                }
                (0..n)
                    .map(|k| {
                        let weights = CaseWeights::new(&untreated[k]).ok()?;
                        let fit = design.fit(weights, start, model, prepared).ok()?;
                        let mean = prediction.mean_gamma(&fit.coefficients, &treated[k]);
                        one(refits.means(&treated[k], mean))
                    })
                    .collect()
            }
            Self::TwoPart {
                design,
                prediction,
                model,
                start,
            } => {
                let refit = |logit, gamma, weights: &[f64], mean| {
                    Some(Refit {
                        means: refits.means(weights, mean)?,
                        coefficients: Some(TwoPartWarmStart { logit, gamma }),
                    })
                };
                if let Some(weights) = batch(n, untreated) {
                    let fits = design.fit_batch(weights, start, model, prepared);
                    let columns = treated.each_ref().map(Vec::as_slice);
                    let logit = fits.each_ref().map(|fit| {
                        fit.as_ref()
                            .map_or(start.logit.as_slice(), |fit| &fit.logit)
                    });
                    let gamma = fits.each_ref().map(|fit| {
                        fit.as_ref()
                            .map_or(start.gamma.as_slice(), |fit| &fit.gamma)
                    });
                    let means = prediction.mean_two_part_batch(logit, gamma, columns);
                    return fits
                        .into_iter()
                        .zip(columns)
                        .zip(means)
                        .map(|((fit, weights), mean)| {
                            let fit = fit.ok()?;
                            refit(fit.logit, fit.gamma, weights, mean)
                        })
                        .collect();
                }
                (0..n)
                    .map(|k| {
                        let weights = CaseWeights::new(&untreated[k]).ok()?;
                        let fit = design.fit(weights, start, model, prepared).ok()?;
                        let mean = prediction.mean_two_part(&fit.logit, &fit.gamma, &treated[k]);
                        refit(fit.logit, fit.gamma, &treated[k], mean)
                    })
                    .collect()
            }
        }
    }
}

/// The weights of a full batch, `None` for a shorter one or for a column the
/// fits do not take.
fn batch(n: usize, columns: &[Vec<f64>; BATCH]) -> Option<[CaseWeights<'_>; BATCH]> {
    if n != BATCH {
        return None;
    }
    let weights: Vec<CaseWeights<'_>> = columns
        .iter()
        .map(|column| CaseWeights::new(column).ok())
        .collect::<Option<_>>()?;
    weights.try_into().ok()
}

/// The sums over the untreated of each cluster that give a fit without
/// covariates: a gamma model with a log link is then the weighted mean of the
/// costs and a logit the weighted share of positive costs. A ridge does not
/// act on an intercept.
struct ClusterSums {
    /// The weighted cost.
    cost: Vec<f64>,
    /// The weight of the rows with a positive cost, and of those without.
    positive: Vec<f64>,
    zero: Vec<f64>,
}

impl ClusterSums {
    /// `None` where the model's own fit may treat a replicate in another way
    /// than by its means: a cost of 0 in a gamma model, a weight that is not
    /// positive, or fewer than two rows in a class of the costs.
    fn new(refits: &Refits<'_>) -> Option<Self> {
        let (arm, y) = (&refits.design.untreated, refits.untreated);
        let positive = y.iter().filter(|&&cost| cost > 0.0).count();
        let zero = y.len() - positive;
        let enough = match refits.model {
            OutcomeModel::TwoPart(_) => zero > 1,
            _ => zero == 0,
        };
        if !enough || positive < 2 || arm.weights.iter().any(|&weight| weight <= 0.0) {
            return None;
        }
        let mut sums = exact_by_group(&arm.clusters, refits.design.n_clusters, 3, |i, terms| {
            let (cost, weight) = (y[i], arm.weights[i]);
            let is_positive = cost > 0.0;
            terms[0] = weight * cost;
            terms[1] = if is_positive { weight } else { 0.0 };
            terms[2] = if is_positive { 0.0 } else { weight };
        })
        .ok()?
        .into_iter();
        Some(Self {
            cost: sums.next()?,
            positive: sums.next()?,
            zero: sums.next()?,
        })
    }

    /// The replicate with the cluster weights `draws`, or `None` for a draw
    /// that is not positive and for a fit at the bounds of the model.
    fn refit(&self, refits: &Refits<'_>, draws: &[f64], weights: &[f64]) -> Option<Refit> {
        if draws.iter().any(|&draw| !(draw > 0.0 && draw.is_finite())) {
            return None;
        }
        let total = |column: &[f64]| exact(column.iter().zip(draws).map(|(sum, draw)| sum * draw));
        let (cost, positive, zero) = (total(&self.cost), total(&self.positive), total(&self.zero));
        let gamma = math::ln(cost / positive);
        if gamma.is_nan() || gamma.abs() >= LINEAR_PREDICTOR_CLIP {
            return None;
        }
        let (untreated, coefficients) = match refits.model {
            OutcomeModel::TwoPart(model) => {
                let share = positive / (positive + zero);
                let floor = *model.get_min_prevalence();
                if !(floor..=1.0 - floor).contains(&share) {
                    return None;
                }
                let coefficients = TwoPartWarmStart {
                    logit: vec![math::ln(positive / zero)],
                    gamma: vec![gamma],
                };
                (cost / (positive + zero), Some(coefficients))
            }
            _ => (cost / positive, None),
        };
        // Every treated row has the same predicted mean, whatever its weight.
        let observed = exact(
            refits
                .treated
                .iter()
                .zip(weights)
                .map(|(cost, weight)| cost * weight),
        );
        let means = Means {
            treated: observed / exact(weights.iter().copied()),
            untreated,
        };
        means.difference().is_finite().then_some(Refit {
            means,
            coefficients,
        })
    }
}
