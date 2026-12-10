//! The point-treatment estimators on the simulated data of `sim`, flattened
//! for the thread and golden tests.

use crate::sim;

use epistat_causal::aipw::Aipw;
use epistat_causal::balancing::WeightVariance;
use epistat_causal::engine::{
    CellInput, GcomputationInput, GlmInput, IpwInput, OverlapInput, OverlapOptions, empty_cells,
    propensity_overlap,
};
use epistat_causal::gcomputation::{Gcomputation, RegressionForm};
use epistat_causal::ipw::Ipw;
use epistat_causal::positivity::ArmOverlap;
use epistat_causal::{CaseWeights, Contrast, Estimand, Influence, PropensityRule};
use epistat_core::OpenProbability;
use epistat_glm::Family;
use epistat_glm::engine::GlmData;
use epistat_linalg::Mat;

/// The designs with the treatment set to 1 and 0: intercept, treatment, the
/// two covariates and the product of the treatment and the first.
pub fn designs(s: &sim::Simulated) -> (Mat<f64>, Mat<f64>) {
    let design = |a: f64| {
        Mat::from_fn(s.y.len(), 5, |i, j| {
            [1.0, a, s.x[(i, 1)], s.x[(i, 2)], a * s.x[(i, 1)]][j]
        })
    };
    (design(1.0), design(0.0))
}

/// The treatment as 0 and 1.
fn treatment_column(s: &sim::Simulated) -> Vec<f64> {
    s.a.iter().map(|&a| f64::from(u8::from(a))).collect()
}

/// The estimates of a contrast and the influences of its means.
pub fn flatten(contrast: &Contrast, influence: &Influence) -> Vec<f64> {
    let mut out = Vec::new();
    for e in [contrast.mean1, contrast.mean0, contrast.difference]
        .into_iter()
        .chain(contrast.ratio)
    {
        sim::push_estimate(&mut out, &e);
    }
    out.extend(influence.column(0));
    out.extend(influence.column(1));
    out
}

/// G-computation for each estimand, with case weights and clusters.
pub fn gcomputation(s: &sim::Simulated) -> Vec<f64> {
    let (x1, x0) = designs(s);
    let input = GcomputationInput {
        outcome: &s.y,
        treatment: &s.a,
        treated_design: x1.as_ref(),
        control_design: x0.as_ref(),
        weight: Some(CaseWeights::new(&s.weight).expect("weights")),
        cluster: Some(&s.cluster),
    };
    let mut out = Vec::new();
    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
        let r = Gcomputation::new(estimand, Family::Binomial)
            .fit_data(&input)
            .unwrap();
        out.extend(r.estimates());
        out.extend(flatten(r.contrast(), r.influence()));
    }
    out
}

/// The Hájek means for each estimand, with both variances.
pub fn ipw(s: &sim::Simulated) -> Vec<f64> {
    let mut out = Vec::new();
    let treatment = treatment_column(s);
    let propensity = GlmData::builder(s.x.as_ref(), &treatment)
        .weights(CaseWeights::new(&s.weight).expect("weights"))
        .build()
        .unwrap();
    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc, Estimand::Ato] {
        for (k, variance) in [WeightVariance::Estimated, WeightVariance::Fixed]
            .into_iter()
            .enumerate()
        {
            let r = Ipw::new(estimand)
                .variance(variance)
                .fit_data(&IpwInput {
                    propensity: &propensity,
                    outcome: &s.y,
                    cluster: Some(&s.cluster),
                })
                .unwrap();
            if k == 0 {
                out.extend(r.weights());
            }
            out.extend(flatten(r.contrast(), r.influence()));
        }
    }
    out
}

/// The two regression forms of the doubly robust estimator for each estimand,
/// with case weights and clusters.
pub fn regression_dr(s: &sim::Simulated) -> Vec<f64> {
    let (x1, x0) = designs(s);
    let input = GcomputationInput {
        outcome: &s.y,
        treatment: &s.a,
        treated_design: x1.as_ref(),
        control_design: x0.as_ref(),
        weight: Some(CaseWeights::new(&s.weight).expect("weights")),
        cluster: Some(&s.cluster),
    };
    let mut out = Vec::new();
    for form in [RegressionForm::Weighted, RegressionForm::CleverCovariates] {
        for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
            let r = Gcomputation::new(estimand, Family::Binomial)
                .doubly_robust(form)
                .fit_doubly_robust_data(&input, s.x.as_ref())
                .unwrap();
            out.extend(r.estimates());
            out.extend(flatten(r.contrast(), r.influence()));
        }
    }
    out
}

/// The augmented estimator of a binary outcome with the cohort trimmed by the
/// propensity, for each estimand, with case weights and clusters.
pub fn aipw_trim(s: &sim::Simulated) -> Vec<f64> {
    let mut out = Vec::new();
    for estimand in [Estimand::Ate, Estimand::Att, Estimand::Atc] {
        let r = Aipw::new(estimand, Family::Binomial)
            .propensity_rule(PropensityRule::Trim {
                lower: OpenProbability::new(0.3).expect("bounds"),
                upper: OpenProbability::new(0.6).expect("bounds"),
            })
            .fit_data(&GlmInput {
                outcome: &s.y,
                treatment: &s.a,
                outcome_design: s.x.as_ref(),
                propensity_design: s.x.as_ref(),
                weight: Some(CaseWeights::new(&s.weight).expect("weights")),
                cluster: Some(&s.cluster),
            })
            .unwrap();
        let t = r.trimmed().unwrap();
        out.push(t.n_removed() as f64);
        out.extend(flatten(r.contrast(), r.influence()));
    }
    out
}

/// The overlap of the propensities of the treated and the controls, and the
/// covariate cells with an empty arm.
pub fn positivity(s: &sim::Simulated) -> Vec<f64> {
    let treatment = treatment_column(s);
    let propensity = GlmData::builder(s.x.as_ref(), &treatment).build().unwrap();
    let p = Ipw::new(Estimand::Ate)
        .fit_data(&IpwInput {
            propensity: &propensity,
            outcome: &s.y,
            cluster: None,
        })
        .unwrap();
    let weight = Some(CaseWeights::new(&s.weight).expect("weights"));
    let o = propensity_overlap(
        &OverlapInput {
            treatment: &s.a,
            propensity: p.propensity(),
            weight,
        },
        &OverlapOptions::default(),
    )
    .unwrap();
    let mut out = Vec::new();
    let arm = |out: &mut Vec<f64>, a: &ArmOverlap| {
        out.extend([a.n() as f64, a.weight(), a.min(), a.max()]);
        out.extend(a.quantiles());
        out.extend([
            a.n_below() as f64,
            a.weight_below(),
            a.n_above() as f64,
            a.weight_above(),
            a.n_outside_support() as f64,
            a.weight_outside_support(),
        ]);
    };
    arm(&mut out, o.treated());
    arm(&mut out, o.controls());
    let (lo, hi) = o.common_support().copied().unwrap_or((f64::NAN, f64::NAN));
    out.extend([lo, hi]);
    let codes: [Vec<u32>; 2] = [1, 2].map(|j| {
        (0..s.a.len())
            .map(|i| {
                let cuts = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0];
                let code = cuts.iter().filter(|&&c| s.x[(i, j)] > c).count();
                u32::try_from(code).expect("at most 7")
            })
            .collect()
    });
    let cells = empty_cells(&CellInput {
        treatment: &s.a,
        covariates: &[&codes[0], &codes[1]],
        weight,
    })
    .unwrap();
    out.extend([
        cells.n_cells() as f64,
        cells.n_persons() as f64,
        cells.weight(),
    ]);
    for c in cells.empty() {
        out.extend(c.codes().iter().map(|&k| f64::from(k)));
        out.extend([
            c.n_treated() as f64,
            c.n_controls() as f64,
            c.weight_treated(),
            c.weight_controls(),
        ]);
    }
    out
}
