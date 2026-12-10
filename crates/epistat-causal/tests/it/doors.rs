//! The table doors of the estimators give the numbers of the engine doors on
//! the design the terms build, and refuse a column that is not there and a
//! value that is missing.

use epistat_causal::aipw::{Aipw, GlmInput};
use epistat_causal::balancing::{Cbps, EntropyBalance};
use epistat_causal::engine::{
    CbpsInput, CellInput, Covariate, EntropyInput, GFormulaOptions, GestInput, GestStage, GpsInput,
    GpsTreatment, Intervention, InterventionalInput, IpwInput, IvInput, MediationInput, Outcome,
    OverlapInput, OverlapOptions, PeriodInput, PersonPeriods, ResponseInput, ResponseOptions, Term,
    empty_cells, gformula, propensity_overlap, response_weights,
};
use epistat_causal::gcomputation::Gcomputation;
use epistat_causal::gformula::{
    CovariateKind, CovariateModel, GFormula, GFormulaOutcome, ModelTerm, Regime,
};
use epistat_causal::gps::{Gps, GpsEstimand};
use epistat_causal::ipw::Ipw;
use epistat_causal::iv::TwoSls;
use epistat_causal::mediation::{
    ExposureLevels, MarginalMediation, MediateInterventional, MediateRegression, MediateWeighting,
    MediationModels, Regression,
};
use epistat_causal::missing_data::ResponseWeighting;
use epistat_causal::msm::MsmWeights;
use epistat_causal::positivity::{EmptyCells, PropensityOverlap};
use epistat_causal::snm::{GEstimation, StageTerms};
use epistat_causal::tmle::Tmle;
use epistat_causal::{Concept, Estimand, FitError, Seed};
use epistat_core::{Classify, Panel, Table};
use epistat_glm::Family;
use epistat_glm::engine::GlmData;
use epistat_linalg::Mat;
use epistat_linalg::design::Terms;

const N: usize = 300;

struct Data {
    y: Vec<f64>,
    yb: Vec<f64>,
    a: Vec<bool>,
    af: Vec<f64>,
    x1: Vec<f64>,
    x2: Vec<f64>,
    m: Vec<f64>,
    z: Vec<f64>,
    cell: Vec<i64>,
}

fn unit(i: usize, k: usize) -> f64 {
    ((i * k + 3) % 101) as f64 / 101.0
}

fn data() -> Data {
    let x1: Vec<f64> = (0..N).map(|i| unit(i, 7) - 0.5).collect();
    let x2: Vec<f64> = (0..N).map(|i| unit(i, 13) - 0.5).collect();
    let a: Vec<bool> = (0..N)
        .map(|i| unit(i, 29) < 0.35 + 0.3 * x1[i] - 0.2 * x2[i])
        .collect();
    let af: Vec<f64> = a.iter().map(|&t| f64::from(u8::from(t))).collect();
    let m: Vec<f64> = (0..N)
        .map(|i| 0.5 * af[i] + 0.3 * x1[i] + unit(i, 17) - 0.5)
        .collect();
    let y: Vec<f64> = (0..N)
        .map(|i| 1.0 + 0.8 * af[i] + 0.6 * m[i] + x1[i] - 0.5 * x2[i] + unit(i, 31) - 0.5)
        .collect();
    let yb: Vec<f64> = (0..N)
        .map(|i| f64::from(u8::from(unit(i, 37) < 0.3 + 0.2 * af[i] + 0.2 * x1[i])))
        .collect();
    let z: Vec<f64> = (0..N)
        .map(|i| f64::from(u8::from(unit(i, 41) < 0.5)))
        .collect();
    let cell: Vec<i64> = (0..4).cycle().take(N).collect();
    Data {
        y,
        yb,
        a,
        af,
        x1,
        x2,
        m,
        z,
        cell,
    }
}

fn table(d: &Data) -> Table<'_> {
    Table::builder()
        .col("y", &d.y)
        .col("yb", &d.yb)
        .col("a", &d.a)
        .col("m", &d.m)
        .col("z", &d.z)
        .col("x1", &d.x1)
        .col("x2", &d.x2)
        .col("cell", &d.cell)
        .build()
        .expect("table")
}

/// The design of an intercept, `x1` and `x2`.
fn design(d: &Data) -> Mat<f64> {
    Mat::from_fn(N, 3, |i, j| [1.0, d.x1[i], d.x2[i]][j])
}

fn terms() -> Terms {
    Terms::new().numeric("x1").numeric("x2")
}

fn close(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert!(
            (g - w).abs() <= 1e-10 * w.abs().max(1.0),
            "{what}: {g} against {w}"
        );
    }
}

#[test]
fn the_augmented_estimator_reads_its_models_from_a_table() {
    let d = data();
    let x = design(&d);
    let by_table = Aipw::new(Estimand::Ate, Family::Gaussian)
        .outcome("y")
        .treatment("a")
        .terms(terms())
        .fit(&table(&d))
        .expect("table door");
    let by_data = Aipw::new(Estimand::Ate, Family::Gaussian)
        .fit_data(&GlmInput {
            outcome: &d.y,
            treatment: &d.a,
            outcome_design: x.as_ref(),
            propensity_design: x.as_ref(),
            weight: None,
            cluster: None,
        })
        .expect("engine door");
    let (t, e) = (by_table.contrast(), by_data.contrast());
    close(
        &[t.mean1.estimate, t.mean0.estimate, t.difference.estimate],
        &[e.mean1.estimate, e.mean0.estimate, e.difference.estimate],
        "aipw",
    );
    close(
        &[t.difference.se.unwrap()],
        &[e.difference.se.unwrap()],
        "aipw se",
    );
}

#[test]
fn the_targeted_estimator_reads_its_models_from_a_table() {
    let d = data();
    let x = design(&d);
    let by_table = Tmle::new(Estimand::Ate, Family::Binomial)
        .outcome("yb")
        .treatment("a")
        .terms(terms())
        .fit(&table(&d))
        .expect("table door");
    let by_data = Tmle::new(Estimand::Ate, Family::Binomial)
        .fit_data(&GlmInput {
            outcome: &d.yb,
            treatment: &d.a,
            outcome_design: x.as_ref(),
            propensity_design: x.as_ref(),
            weight: None,
            cluster: None,
        })
        .expect("engine door");
    let (t, e) = (by_table.contrast(), by_data.contrast());
    close(
        &[t.mean1.estimate, t.mean0.estimate, t.difference.estimate],
        &[e.mean1.estimate, e.mean0.estimate, e.difference.estimate],
        "tmle",
    );
}

#[test]
fn inverse_probability_weighting_reads_its_model_from_a_table() {
    let d = data();
    let x = design(&d);
    let by_table = Ipw::new(Estimand::Ate)
        .outcome("y")
        .treatment("a")
        .terms(terms())
        .fit(&table(&d))
        .expect("table door");
    let propensity = GlmData::builder(x.as_ref(), &d.af)
        .build()
        .expect("propensity data");
    let by_data = Ipw::new(Estimand::Ate)
        .outcome("y")
        .fit_data(&IpwInput {
            propensity: &propensity,
            outcome: &d.y,
            cluster: None,
        })
        .expect("engine door");
    close(by_table.weights(), by_data.weights(), "ipw weights");
    close(
        &[by_table.difference().estimate],
        &[by_data.difference().estimate],
        "ipw difference",
    );
}

#[test]
fn covariate_balancing_reads_its_model_from_a_table() {
    let d = data();
    let x = design(&d);
    let by_table = Cbps::new(Estimand::Ate)
        .treatment("a")
        .terms(terms())
        .fit(&table(&d))
        .expect("table door");
    let by_data = Cbps::new(Estimand::Ate)
        .fit_data(&CbpsInput {
            treatment: &d.a,
            design: x.as_ref(),
            sample_weight: None,
        })
        .expect("engine door");
    close(by_table.weights(), by_data.weights(), "cbps weights");
}

#[test]
fn g_computation_reads_its_outcome_model_from_a_table() {
    let d = data();
    let treated = Mat::from_fn(N, 4, |i, j| [1.0, 1.0, d.x1[i], d.x2[i]][j]);
    let control = Mat::from_fn(N, 4, |i, j| [1.0, 0.0, d.x1[i], d.x2[i]][j]);
    let by_table = Gcomputation::new(Estimand::Ate, Family::Gaussian)
        .outcome("y")
        .treatment("a")
        .terms(Terms::new().numeric("a").numeric("x1").numeric("x2"))
        .fit(&table(&d))
        .expect("table door");
    let by_data = Gcomputation::new(Estimand::Ate, Family::Gaussian)
        .fit_data(&epistat_causal::engine::GcomputationInput {
            outcome: &d.y,
            treatment: &d.a,
            treated_design: treated.as_ref(),
            control_design: control.as_ref(),
            weight: None,
            cluster: None,
        })
        .expect("engine door");
    let (t, e) = (by_table.contrast(), by_data.contrast());
    close(
        &[t.mean1.estimate, t.mean0.estimate],
        &[e.mean1.estimate, e.mean0.estimate],
        "g-computation",
    );
}

#[test]
fn two_stage_least_squares_reads_its_columns_from_a_table() {
    let d = data();
    let exogenous = Mat::from_fn(N, 2, |i, j| [1.0, d.x1[i]][j]);
    let endogenous = Mat::from_fn(N, 1, |i, _| d.m[i]);
    let instruments = Mat::from_fn(N, 1, |i, _| d.z[i]);
    let by_table = TwoSls::new()
        .outcome("y")
        .endogenous(Terms::new().numeric("m"))
        .terms(Terms::new().numeric("x1"))
        .instruments(Terms::new().numeric("z"))
        .fit(&table(&d))
        .expect("table door");
    let by_data = TwoSls::new()
        .fit_data(&IvInput {
            outcome: &d.y,
            endogenous: endogenous.as_ref(),
            exogenous: exogenous.as_ref(),
            instruments: instruments.as_ref(),
            weight: None,
            cluster: None,
        })
        .expect("engine door");
    close(by_table.estimates(), by_data.estimates(), "two_sls");
}

#[test]
fn regression_mediation_reads_its_models_from_a_table() {
    let d = data();
    let covariates = Mat::from_fn(N, 1, |i, _| d.x1[i]);
    let levels = ExposureLevels {
        exposed: 1.0,
        reference: 0.0,
    };
    let models = MediationModels {
        mediator: Regression::Linear,
        outcome: Regression::Linear,
    };
    let by_table = MediateRegression::new(models, levels)
        .outcome("y")
        .exposure("af")
        .mediator("m")
        .terms(Terms::new().numeric("x1"))
        .fit(
            &Table::builder()
                .col("y", &d.y)
                .col("af", &d.af)
                .col("m", &d.m)
                .col("x1", &d.x1)
                .build()
                .expect("table"),
        )
        .expect("table door");
    let by_data = MediateRegression::new(models, levels)
        .fit_data(&MediationInput {
            outcome: &d.y,
            exposure: &d.af,
            mediator: &d.m,
            covariates: covariates.as_ref(),
            covariates_at: None,
            weight: None,
            cluster: None,
        })
        .expect("engine door");
    close(
        &[
            by_table.total().estimate,
            by_table.pure_direct().estimate,
            by_table.total_indirect().estimate,
        ],
        &[
            by_data.total().estimate,
            by_data.pure_direct().estimate,
            by_data.total_indirect().estimate,
        ],
        "mediation",
    );
}

#[test]
fn the_overlap_and_the_empty_cells_read_their_columns_from_a_table() {
    let d = data();
    let propensity: Vec<f64> = (0..N).map(|i| 0.2 + 0.6 * unit(i, 43)).collect();
    let with = Table::builder()
        .col("a", &d.a)
        .col("ps", &propensity)
        .col("cell", &d.cell)
        .build()
        .expect("table");
    let by_table = PropensityOverlap::new()
        .treatment("a")
        .propensity("ps")
        .fit(&with)
        .expect("overlap door");
    let by_data = propensity_overlap(
        &OverlapInput {
            treatment: &d.a,
            propensity: &propensity,
            weight: None,
        },
        &OverlapOptions::default(),
    )
    .expect("overlap engine");
    assert_eq!(by_table.treated().n(), by_data.treated().n());
    assert_eq!(
        by_table.treated().n_outside_support(),
        by_data.treated().n_outside_support()
    );
    close(
        by_table.controls().quantiles(),
        by_data.controls().quantiles(),
        "quantiles",
    );
    let codes: Vec<u32> = d.cell.iter().map(|&c| u32::try_from(c).unwrap()).collect();
    let cells = EmptyCells::new()
        .treatment("a")
        .terms(Terms::new().factor("cell"))
        .fit(&with)
        .expect("cells door");
    let engine = empty_cells(&CellInput {
        treatment: &d.a,
        covariates: &[&codes],
        weight: None,
    })
    .expect("cells engine");
    assert_eq!(cells.n_cells(), engine.n_cells());
    assert_eq!(cells.empty().len(), engine.empty().len());
}

#[test]
fn a_missing_column_and_a_missing_value_are_refused() {
    let d = data();
    let t = table(&d);
    let spec = Aipw::new(Estimand::Ate, Family::Gaussian)
        .outcome("y")
        .treatment("a")
        .terms(terms());
    let refused = |r: Result<_, FitError<_, _>>| -> Concept {
        r.map(|_: epistat_causal::aipw::AipwFit| ())
            .expect_err("refused")
            .code()
    };
    assert_eq!(
        refused(spec.clone().treatment("no_such_column").fit(&t)),
        Concept::NoColumn
    );
    let mut x1 = d.x1.clone();
    x1[10] = f64::NAN;
    let broken = Table::builder()
        .col("y", &d.y)
        .col("a", &d.a)
        .col("x1", &x1)
        .col("x2", &d.x2)
        .build()
        .expect("table");
    assert_eq!(refused(spec.fit(&broken)), Concept::NotFinite);
}

fn same_bits(got: &[f64], want: &[f64], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.to_bits(), w.to_bits(), "{what}: {g} against {w}");
    }
}

/// The error concept of a fit on a table that does not have the treatment
/// column the specification names.
fn no_column<T: std::fmt::Debug + Send + Sync + 'static>(
    r: Result<T, FitError<T, epistat_causal::Error>>,
) -> Concept {
    r.map(|_| ()).expect_err("refused").code()
}

#[test]
fn entropy_balancing_reads_its_columns_from_a_table() {
    let d = data();
    let x = Mat::from_fn(N, 2, |i, j| [d.x1[i], d.x2[i]][j]);
    let spec = EntropyBalance::new(Estimand::Att);
    let by_table = spec
        .clone()
        .treatment("a")
        .terms(terms())
        .fit(&table(&d))
        .expect("table door");
    let by_data = spec
        .fit_data(&EntropyInput {
            treatment: &d.a,
            covariates: x.as_ref(),
            sample_weight: None,
            base_weight: None,
        })
        .expect("engine door");
    same_bits(by_table.weights(), by_data.weights(), "entropy");
    assert_eq!(
        no_column(
            EntropyBalance::new(Estimand::Att)
                .treatment("nope")
                .terms(terms())
                .fit(&table(&d))
        ),
        Concept::NoColumn
    );
}

#[test]
fn generalised_propensity_weights_read_their_columns_from_a_table() {
    let d = data();
    let levels: Vec<usize> = d
        .cell
        .iter()
        .map(|&c| usize::try_from(c).unwrap())
        .collect();
    let x = design(&d);
    let by_table = Gps::new(GpsEstimand::Ate)
        .treatment("cell")
        .terms(terms())
        .fit(&table(&d))
        .expect("table door");
    let by_data = Gps::new(GpsEstimand::Ate)
        .fit_data(&GpsInput {
            treatment: GpsTreatment::Levels(&levels),
            design: x.as_ref(),
            weight: None,
        })
        .expect("engine door");
    same_bits(by_table.weights(), by_data.weights(), "gps");
    assert_eq!(
        no_column(
            Gps::new(GpsEstimand::Ate)
                .treatment("nope")
                .terms(terms())
                .fit(&table(&d))
        ),
        Concept::NoColumn
    );
}

#[test]
fn response_weights_read_their_columns_from_a_table() {
    let d = data();
    let complete: Vec<bool> = (0..N).map(|i| unit(i, 47) < 0.6 + 0.3 * d.x1[i]).collect();
    let x = design(&d);
    let with = Table::builder()
        .col("c", &complete)
        .col("x1", &d.x1)
        .col("x2", &d.x2)
        .build()
        .expect("table");
    let by_table = ResponseWeighting::new()
        .complete("c")
        .terms(terms())
        .fit(&with)
        .expect("table door");
    let by_data = response_weights(
        &ResponseInput {
            complete: &complete,
            design: x.as_ref(),
            weight: None,
        },
        &ResponseOptions::default(),
    )
    .expect("engine door");
    same_bits(by_table.weights(), by_data.weights(), "response");
    assert_eq!(
        no_column(
            ResponseWeighting::new()
                .complete("nope")
                .terms(terms())
                .fit(&with)
        ),
        Concept::NoColumn
    );
}

/// The estimates and standard errors of the effects.
fn effects(fit: &MarginalMediation) -> Vec<f64> {
    [
        fit.pure_direct(),
        fit.total_indirect(),
        fit.total_direct(),
        fit.pure_indirect(),
        fit.total(),
    ]
    .iter()
    .flat_map(|e| [e.estimate, e.se.unwrap_or(f64::NAN)])
    .collect()
}

fn mediation_table(d: &Data) -> Table<'_> {
    Table::builder()
        .col("y", &d.y)
        .col("af", &d.af)
        .col("m", &d.m)
        .col("l", &d.z)
        .col("x1", &d.x1)
        .build()
        .expect("table")
}

#[test]
fn weighting_mediation_reads_its_columns_from_a_table() {
    let d = data();
    let c = Mat::from_fn(N, 1, |i, _| d.x1[i]);
    let levels = ExposureLevels {
        exposed: 1.0,
        reference: 0.0,
    };
    let by_table = MediateWeighting::new(levels)
        .outcome("y")
        .exposure("af")
        .mediator("m")
        .terms(Terms::new().numeric("x1"))
        .fit(&mediation_table(&d))
        .expect("table door");
    let by_data = MediateWeighting::new(levels)
        .fit_data(&MediationInput {
            outcome: &d.y,
            exposure: &d.af,
            mediator: &d.m,
            covariates: c.as_ref(),
            covariates_at: None,
            weight: None,
            cluster: None,
        })
        .expect("engine door");
    same_bits(&effects(&by_table), &effects(&by_data), "weighting");
    assert_eq!(
        no_column(
            MediateWeighting::new(levels)
                .outcome("nope")
                .exposure("af")
                .mediator("m")
                .fit(&mediation_table(&d))
        ),
        Concept::NoColumn
    );
}

#[test]
fn interventional_mediation_reads_its_columns_from_a_table() {
    let d = data();
    let c = Mat::from_fn(N, 1, |i, _| d.x1[i]);
    let levels = ExposureLevels {
        exposed: 1.0,
        reference: 0.0,
    };
    let spec = MediateInterventional::new(levels).confounder_model(Regression::Logistic);
    let by_table = spec
        .clone()
        .outcome("y")
        .exposure("af")
        .mediator("m")
        .confounder("l")
        .terms(Terms::new().numeric("x1"))
        .fit(&mediation_table(&d))
        .expect("table door");
    let by_data = spec
        .fit_data(&InterventionalInput {
            outcome: &d.y,
            exposure: &d.af,
            mediator: &d.m,
            confounder: &d.z,
            covariates: c.as_ref(),
            weight: None,
            cluster: None,
        })
        .expect("engine door");
    same_bits(&effects(&by_table), &effects(&by_data), "interventional");
    assert_eq!(
        no_column(
            MediateInterventional::new(levels)
                .outcome("y")
                .exposure("af")
                .mediator("m")
                .confounder("nope")
                .fit(&mediation_table(&d))
        ),
        Concept::NoColumn
    );
}

#[test]
fn marginal_structural_weights_read_their_columns_from_a_table() {
    let (units, periods): (usize, usize) = (60, 3);
    let n = units * periods;
    let id: Vec<u32> = (0..n)
        .map(|r| u32::try_from(r / periods).unwrap())
        .collect();
    let period: Vec<i64> = (0..n)
        .map(|r| i64::try_from(r % periods).unwrap())
        .collect();
    let l: Vec<f64> = (0..n).map(|r| unit(r, 11) - 0.5).collect();
    let a: Vec<bool> = (0..n).map(|r| unit(r, 19) < 0.4 + 0.3 * l[r]).collect();
    let with = Table::builder()
        .col("id", &id)
        .col("t", &period)
        .col("a", &a)
        .col("l", &l)
        .build()
        .expect("table");
    let spec = MsmWeights::new();
    let by_table = spec
        .clone()
        .id("id")
        .period("t")
        .treatment("a")
        .denominator(Terms::new().numeric("l"))
        .fit(&with)
        .expect("table door");
    let x = Mat::from_fn(n, 2, |r, j| [1.0, l[r]][j]);
    let by_data = spec
        .fit_data(&PeriodInput {
            key: Panel::new(&id, &period).expect("key"),
            treatment: &a,
            design: x.as_ref(),
            numerator: None,
            weight: None,
        })
        .expect("engine door");
    same_bits(by_table.weights(), by_data.weights(), "msm");
    assert_eq!(
        no_column(
            MsmWeights::new()
                .id("id")
                .period("t")
                .treatment("nope")
                .denominator(Terms::new().numeric("l"))
                .fit(&with)
        ),
        Concept::NoColumn
    );
}

#[test]
fn g_estimation_reads_its_stage_from_a_table() {
    let d = data();
    let x = Mat::from_fn(N, 2, |i, j| [1.0, d.x1[i]][j]);
    let stage = || {
        StageTerms::new(
            "af",
            Terms::new().numeric("x1"),
            Terms::new().numeric("x1"),
            Terms::new().numeric("x1"),
        )
    };
    let with = Table::builder()
        .col("y", &d.y)
        .col("af", &d.af)
        .col("x1", &d.x1)
        .build()
        .expect("table");
    let by_table = GEstimation::new(vec![stage()])
        .outcome("y")
        .fit(&with)
        .expect("table door");
    let by_data = GEstimation::new(Vec::<StageTerms>::new())
        .fit_data(&GestInput {
            outcome: &d.y,
            stages: &[GestStage {
                treatment: &d.af,
                propensity: x.as_ref(),
                blip: x.as_ref(),
                treatment_free: x.as_ref(),
            }],
            weight: None,
            cluster: None,
            association: None,
        })
        .expect("engine door");
    same_bits(
        by_table.stages()[0].blip(),
        by_data.stages()[0].blip(),
        "g-estimation",
    );
    assert_eq!(
        no_column(GEstimation::new(vec![stage()]).outcome("nope").fit(&with)),
        Concept::NoColumn
    );
}

#[test]
fn the_g_formula_reads_its_person_period_table() {
    let (persons, periods): (usize, usize) = (200, 3);
    let n = persons * periods;
    let id: Vec<u32> = (0..n)
        .map(|r| u32::try_from(r / periods).unwrap())
        .collect();
    let t: Vec<i64> = (0..n)
        .map(|r| i64::try_from(r % periods).unwrap())
        .collect();
    let l: Vec<f64> = (0..n).map(|r| ((r * 7) % 11) as f64 / 10.0).collect();
    let a: Vec<f64> = (0..n)
        .map(|r| f64::from(u8::from((r * 13) % 10 < 4)))
        .collect();
    let y: Vec<bool> = (0..n)
        .map(|r| r % periods == periods - 1 && (r * 17) % 5 < 2)
        .collect();
    let with = Table::builder()
        .col("id", &id)
        .col("t", &t)
        .col("l", &l)
        .col("a", &a)
        .col("y", &y)
        .build()
        .expect("table");
    let spec = |outcome: &str| {
        GFormula::new(
            "id",
            "t",
            [
                CovariateModel::new(
                    "l",
                    CovariateKind::Normal,
                    vec![ModelTerm::Intercept, ModelTerm::lag("l", 1)],
                ),
                CovariateModel::new(
                    "a",
                    CovariateKind::Binary,
                    vec![ModelTerm::Intercept, ModelTerm::current("l")],
                ),
            ],
            GFormulaOutcome::survival(
                outcome,
                vec![
                    ModelTerm::Intercept,
                    ModelTerm::current("l"),
                    ModelTerm::current("a"),
                ],
            ),
            Seed(1),
        )
        .regimes([Regime::set("a", 1.0)])
    };
    let by_table = spec("y").fit(&with).expect("table door");
    let period: Vec<i64> = t.clone();
    let event: Vec<bool> = y.clone();
    let by_data = gformula(
        &PersonPeriods {
            key: Panel::new(&id, &period).expect("key"),
            baseline: &[],
            time_varying: &[&l, &a],
        },
        &[
            Covariate {
                kind: CovariateKind::Normal,
                terms: vec![Term::Intercept, Term::Lag(0, 1)],
                restriction: None,
            },
            Covariate {
                kind: CovariateKind::Binary,
                terms: vec![Term::Intercept, Term::Current(0)],
                restriction: None,
            },
        ],
        &Outcome::Survival {
            event: &event,
            terms: vec![Term::Intercept, Term::Current(0), Term::Current(1)],
            competing: None,
            censoring: None,
        },
        &[Intervention::set(1, 1.0)],
        &GFormulaOptions::new(Seed(1)),
    )
    .expect("engine door");
    assert_eq!(by_table.strategies().len(), by_data.strategies().len());
    for (s, e) in by_table.strategies().iter().zip(by_data.strategies()) {
        let got: Vec<f64> = s.value().iter().map(|v| v.estimate().unwrap()).collect();
        let want: Vec<f64> = e.value().iter().map(|v| v.estimate().unwrap()).collect();
        same_bits(&got, &want, "g-formula");
    }
    assert_eq!(no_column(spec("nope").fit(&with)), Concept::NoColumn);
}
