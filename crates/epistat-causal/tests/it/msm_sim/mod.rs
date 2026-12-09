//! The simulated person-period data of the thread and golden tests of
//! treatment weights over periods: 1,000 units over four periods with a
//! baseline covariate, a confounder affected by earlier treatment, sample
//! weights, clusters, an outcome in each period and one at the end, for a
//! treatment that switches and one that stays on once started.

use epistat_causal::CaseWeights;
use epistat_causal::balancing::WeightVariance;
use epistat_causal::msm::{
    ModelForm, MsmInput, PeriodInput, PeriodOptions, PeriodWeights, TreatmentHistory, WeightsAt,
    period_weights,
};
use epistat_core::Panel;
use epistat_glm::Family;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_stats::weighted::ProbabilityBounds;

pub const PERIODS: usize = 4;

pub struct Simulated {
    pub unit: Vec<u32>,
    pub period: Vec<i64>,
    /// The switching and the absorbing treatment.
    pub treatment: [Vec<bool>; 2],
    /// `[1, x, l, earlier treatment]` and `[1, earlier treatment]` for the
    /// switching treatment, `[1, x, l]` and `[1]` for the absorbing one,
    /// whose earlier treatment is 0 in every row of the fits.
    pub design: [Mat<f64>; 2],
    pub numerator: [Mat<f64>; 2],
    /// `[1, cumulative treatment]` for each treatment.
    pub msm: [Mat<f64>; 2],
    pub outcome: Vec<f64>,
    pub end: Vec<f64>,
    pub weight: Vec<f64>,
    pub cluster: Vec<u32>,
}

fn expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

pub fn simulate() -> Simulated {
    simulate_n(1000)
}

pub fn simulate_n(units: usize) -> Simulated {
    let mut rng = Stream::seeded(20_261_205);
    let n = units * PERIODS;
    let (mut unit, mut period, mut outcome, mut end) = (vec![], vec![], vec![], vec![]);
    let mut treatment = [Vec::with_capacity(n), Vec::with_capacity(n)];
    let mut rows = [Vec::with_capacity(n), Vec::with_capacity(n)];
    let (mut weight, mut cluster) = (vec![], vec![]);
    for i in 0..units {
        let x = rng.normal();
        weight.push(0.5 + 1.5 * rng.uniform());
        cluster.push(u32::try_from(i % 60).expect("cluster"));
        let mut earlier = [false; 2];
        let mut cum = [0.0; 2];
        let mut l = 0.0;
        for t in 0..PERIODS {
            let flag = |a: bool| f64::from(u8::from(a));
            l = 0.5 * x + 0.4 * l - 0.5 * flag(earlier[0]) + rng.normal();
            let p = expit(-0.6 + 0.6 * l + 0.4 * x + 0.8 * flag(earlier[0]));
            let u = rng.uniform();
            for (h, a) in [u < p, u < p || earlier[1]].into_iter().enumerate() {
                treatment[h].push(a);
                rows[h].push([1.0, x, l, flag(earlier[h]), flag(a) + cum[h]]);
                cum[h] += flag(a);
                earlier[h] = a;
            }
            let y = expit(-1.5 + 0.3 * x + 0.4 * l - 0.3 * cum[0]);
            outcome.push(f64::from(u8::from(rng.uniform() < y)));
            unit.push(u32::try_from(i).expect("unit"));
            period.push(i64::try_from(t).expect("period"));
        }
        let y = expit(-1.0 + 0.3 * x + 0.4 * l - 0.3 * cum[0]);
        end.push(f64::from(u8::from(rng.uniform() < y)));
    }
    let make =
        |h: usize, columns: &[usize]| Mat::from_fn(n, columns.len(), |r, j| rows[h][r][columns[j]]);
    Simulated {
        unit,
        period,
        treatment,
        design: [make(0, &[0, 1, 2, 3]), make(1, &[0, 1, 2])],
        numerator: [make(0, &[0, 3]), make(1, &[0])],
        msm: [make(0, &[0, 4]), make(1, &[0, 4])],
        outcome,
        end,
        weight,
        cluster,
    }
}

fn weights(s: &Simulated, h: usize, options: &PeriodOptions) -> PeriodWeights {
    let input = PeriodInput {
        key: Panel::new(&s.unit, &s.period).expect("key"),
        treatment: &s.treatment[h],
        design: s.design[h].as_ref(),
        numerator: Some(s.numerator[h].as_ref()),
        weight: Some(CaseWeights::new(&s.weight).expect("weights")),
    };
    period_weights(&input, options).expect("weights")
}

/// The weights of each form, history and truncation, their summaries,
/// balance and marginal structural models with both variances.
pub fn run(s: &Simulated) -> Vec<f64> {
    let mut out = Vec::new();
    let truncation = ProbabilityBounds::new(0.02, 0.98).expect("bounds");
    for (h, history) in [TreatmentHistory::Switching, TreatmentHistory::Absorbing]
        .into_iter()
        .enumerate()
    {
        for models in [ModelForm::Pooled, ModelForm::PerPeriod] {
            for truncation in [None, Some(truncation)] {
                let options = PeriodOptions {
                    models,
                    history,
                    truncation,
                    ..PeriodOptions::default()
                };
                let w = weights(s, h, &options);
                out.extend(w.weights());
                out.extend(w.plain());
                for q in w.summary(w.weights()).expect("summary") {
                    out.extend([q.mean, q.min, q.max]);
                    out.extend(q.quartiles);
                    out.extend(q.effective_sample_size);
                }
                for b in w
                    .balance(s.design[h].as_ref(), WeightsAt::Row)
                    .expect("balance")
                {
                    for c in b.covariates {
                        out.extend(c.standardised.before);
                        out.extend(c.standardised.after);
                    }
                }
                let last = w.last_rows();
                let end_design = Mat::from_fn(last.len(), 2, |i, j| s.msm[h][(last[i], j)]);
                let inputs = [
                    MsmInput {
                        rows: None,
                        outcome: &s.outcome,
                        design: s.msm[h].as_ref(),
                        cluster: None,
                    },
                    MsmInput {
                        rows: Some(&last),
                        outcome: &s.end,
                        design: end_design.as_ref(),
                        cluster: Some(&s.cluster),
                    },
                ];
                for input in &inputs {
                    for variance in [WeightVariance::Estimated, WeightVariance::Fixed] {
                        let fit = w
                            .weighted_glm(input, Family::Binomial, variance)
                            .expect("msm");
                        out.extend(&fit.coefficients);
                        out.extend(fit.covariance.as_slice().iter().flatten());
                    }
                }
            }
        }
    }
    out
}
