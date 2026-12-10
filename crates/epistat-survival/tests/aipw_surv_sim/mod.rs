//! A simulated cohort with confounded treatment and covariate-dependent
//! censoring, for the bit checks of the augmented risk.

use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_rng::Stream;
use epistat_survival::aipw::{AipwCensoring, AipwEstimator, AipwSurv, Nuisance};
use epistat_survival::engine::SurvData;
use epistat_survival::engine::aipw::{AipwSurvOptions, AipwSurvSpec, aipw_cox};
use epistat_survival::standardise::Counterfactual;
use epistat_survival::{Cox, CoxTies as Ties, Surv};

pub struct Simulated {
    pub time: Vec<f64>,
    pub status: Vec<i32>,
    pub treated: Vec<bool>,
    pub outcome_x: Mat<f64>,
    pub propensity_x: Mat<f64>,
    pub group: Vec<u32>,
}

pub fn simulate(n: usize, seed: u64) -> Simulated {
    let mut rng = Stream::seeded(epistat_core::Seed(seed));
    let (mut time, mut status, mut treated) = (Vec::new(), Vec::new(), Vec::new());
    let mut cols: Vec<[f64; 2]> = Vec::new();
    for _ in 0..n {
        let x1 = rng.normal();
        let x2 = f64::from(u8::from(rng.uniform() < 0.4));
        let p = math::expit(0.5 * x1 - 0.4 * x2);
        let a = rng.uniform() < p;
        let a_f = f64::from(u8::from(a));
        let te = -math::ln(rng.uniform()) / (0.12 * math::exp(0.5 * x1 - 0.4 * x2 - 0.6 * a_f));
        let tc = (-math::ln(rng.uniform()) / (0.06 * math::exp(0.3 * x1 + 0.3 * a_f))).min(12.0);
        // Rounded to a quarter, so that there are ties.
        let t = (te.min(tc) * 4.0).ceil() / 4.0;
        time.push(t);
        status.push(i32::from(te <= tc));
        treated.push(a);
        cols.push([x1, x2]);
    }
    let outcome_x = Mat::from_fn(n, 3, |i, j| {
        [f64::from(u8::from(treated[i])), cols[i][0], cols[i][1]][j]
    });
    let propensity_x = Mat::from_fn(n, 3, |i, j| [1.0, cols[i][0], cols[i][1]][j]);
    let group = treated.iter().map(|&a| u32::from(a)).collect();
    Simulated {
        time,
        status,
        treated,
        outcome_x,
        propensity_x,
        group,
    }
}

pub fn run(s: &Simulated, estimator: AipwEstimator, km: bool, times: &[f64]) -> AipwSurv {
    run_with(s, estimator, km, times, Nuisance::Known)
}

pub fn run_with(
    s: &Simulated,
    estimator: AipwEstimator,
    km: bool,
    times: &[f64],
    nuisance: Nuisance,
) -> AipwSurv {
    let data = SurvData::builder(&s.time, &s.status).build().unwrap();
    let set0 = [(0usize, 0.0)];
    let set1 = [(0usize, 1.0)];
    let censoring = if km {
        AipwCensoring::KaplanMeier {
            groups: Some(&s.group),
        }
    } else {
        AipwCensoring::Cox {
            x: s.outcome_x.as_ref(),
        }
    };
    let spec = AipwSurvSpec {
        treatment: &s.treated,
        outcome_x: s.outcome_x.as_ref(),
        levels: [
            Counterfactual::Columns(&set0),
            Counterfactual::Columns(&set1),
        ],
        propensity_x: s.propensity_x.as_ref(),
        censoring,
    };
    aipw_cox(
        &data,
        &spec,
        times,
        &AipwSurvOptions {
            estimator,
            ties: Ties::Breslow,
            nuisance,
            ..AipwSurvOptions::default()
        },
    )
    .unwrap()
}

pub fn flatten(r: &AipwSurv) -> Vec<f64> {
    let mut v = Vec::new();
    for x in [r.risks().risk()].into_iter().chain(r.risks().se()) {
        v.extend(x.iter().map(|o| o.unwrap_or(f64::NAN)));
    }
    for c in r.risks().covariance().into_iter().flatten() {
        v.extend(c.as_slice().iter().map(|o| o.unwrap_or(f64::NAN)));
    }
    for j in 0..r.influence().n_columns() {
        v.extend(r.influence().column(j));
    }
    v
}

/// The restricted means up to `tau` of the standardised curves of the Cox
/// model of the event and of the augmented curves read at `times`, each as
/// `[rmst0, rmst1, se0, se1, difference se, log ratio se]`.
pub fn rmst(s: &Simulated, times: &[f64], tau: f64) -> Vec<f64> {
    use epistat_survival::engine::standardise::{StandardiseOptions, cox_rmst};
    use epistat_survival::standardise::{ExposureLevel, StandardisedRmst};
    let flat = |r: &StandardisedRmst| -> Vec<f64> {
        let se = r.se().unwrap();
        let c = r.contrast(1, 0).unwrap();
        vec![
            r.rmst()[0],
            r.rmst()[1],
            se[0].unwrap(),
            se[1].unwrap(),
            c.difference.se.unwrap(),
            c.ratio.unwrap().se.unwrap(),
        ]
    };
    let data = SurvData::builder(&s.time, &s.status).build().unwrap();
    let options = Cox::new(Surv::engine()).ties(Ties::Breslow);
    let fit = options.fit_data(&data, s.outcome_x.as_ref()).unwrap();
    let (set0, set1) = ([(0usize, 0.0)], [(0usize, 1.0)]);
    let levels = [
        ExposureLevel::single(Counterfactual::Columns(&set0)),
        ExposureLevel::single(Counterfactual::Columns(&set1)),
    ];
    let direct = cox_rmst(
        &data,
        s.outcome_x.as_ref(),
        &fit,
        &options,
        &levels,
        tau,
        &StandardiseOptions {
            se: epistat_core::StandardErrors::Compute,
            ..StandardiseOptions::default()
        },
    )
    .unwrap();
    let aiptw = run(s, AipwEstimator::Aiptw, true, times).rmst(tau).unwrap();
    let mut out = flat(&direct);
    out.extend(flat(&aiptw));
    out
}
