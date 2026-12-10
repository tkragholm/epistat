//! The data views every estimator takes, and the cluster functions that take
//! an influence function directly, meet bad input with an error of kind input
//! and the code of the shared check, never a panic.
//!
//! The estimators take only checked views, so the views are where bad columns
//! are refused. The first column of a view fixes the number of rows: an empty
//! view has the code of an empty argument, and an empty column beside it the
//! code of a length error.
//!
//! Options outside their domain are refused by the estimator with the code of
//! the check, before any fit.

use std::fmt::Debug;

use epistat_core::{
    Bootstrap, CaseWeights, Classify, Concept, FitError, OpenProbability, PropensityRule, Seed,
};
use epistat_did::continuous::BasisSpec;
use epistat_did::engine::{
    ContinuousData, StaggeredPanel, SwitchingPanel, TripleDidData, TwoPeriodData,
    did_standard_error,
};
use epistat_did::two_period::NuisanceOptions;
use epistat_did::{
    Absorb, Bacon, ContDid, CrossFitting, DidCc, Error, Etwfe, EtwfeComparison, EtwfeFamily, Sunab,
    SunabBins, SunabComparison, SynthDid, TripleDid, Twfe, TwfeForm,
};
use epistat_inference::Clusters;
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

const UNIT: [u32; 6] = [0, 0, 1, 1, 2, 2];
const PERIOD: [i64; 6] = [1, 2, 1, 2, 1, 2];
const FIRST: [Option<i64>; 6] = [Some(2), Some(2), None, None, None, None];
const Y: [f64; 6] = [1.0, 2.5, 0.5, 0.75, 1.5, 1.25];
const W: [f64; 6] = [1.0, 1.0, 2.0, 2.0, 0.5, 0.5];

/// The code of each kind of bad column beside a first column of fixed rows.
fn beside(bad: BadInput) -> Concept {
    match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    }
}

/// The kinds a column of numbers can carry; order does not matter to it.
fn column(bad: BadInput, good: &[f64]) -> Option<Vec<f64>> {
    (bad != BadInput::Unsorted).then(|| bad.column(good))
}

#[test]
fn the_staggered_panel_refuses_bad_columns() {
    assert_rejects_bad_input_with_codes("StaggeredPanel key", BadInput::code, |bad| {
        let reversed: Vec<i64> = PERIOD.iter().rev().copied().collect();
        Some(
            match bad {
                BadInput::Empty => {
                    let none: &[Option<i64>] = &[];
                    StaggeredPanel::builder(&[], &[], none, &[]).build()
                }
                BadInput::Unsorted => StaggeredPanel::builder(&UNIT, &reversed, &FIRST, &Y).build(),
                BadInput::Mismatched => {
                    StaggeredPanel::builder(&UNIT, &PERIOD[..5], &FIRST, &Y).build()
                }
                BadInput::Nan | BadInput::Infinite => return None,
            }
            .map(|panel| panel.len()),
        )
    });
    assert_rejects_bad_input_with_codes("StaggeredPanel outcome", beside, |bad| {
        column(bad, &Y).map(|y| {
            StaggeredPanel::builder(&UNIT, &PERIOD, &FIRST, &y)
                .build()
                .map(|panel| panel.len())
        })
    });
    assert_rejects_bad_input_with_codes("StaggeredPanel weights", beside, |bad| {
        column(bad, &W).map(|w| {
            StaggeredPanel::builder(&UNIT, &PERIOD, &FIRST, &Y)
                .weights(match CaseWeights::new(&w) {
                    Ok(weights) => weights,
                    Err(error) => return Err(Error::from(error)),
                })
                .build()
                .map(|panel| panel.len())
        })
    });
}

#[test]
fn the_switching_panel_refuses_bad_columns() {
    let outcome: Vec<Option<f64>> = Y.iter().copied().map(Some).collect();
    let treatment = [
        Some(0.0),
        Some(1.0),
        Some(0.0),
        Some(0.0),
        Some(0.0),
        Some(1.0),
    ];
    assert_rejects_bad_input_with_codes("SwitchingPanel key", BadInput::code, |bad| {
        let reversed: Vec<i64> = PERIOD.iter().rev().copied().collect();
        Some(
            match bad {
                BadInput::Empty => {
                    let none: &[Option<f64>] = &[];
                    SwitchingPanel::builder(&[], &[], none, none).build()
                }
                BadInput::Unsorted => {
                    SwitchingPanel::builder(&UNIT, &reversed, &outcome, &treatment).build()
                }
                BadInput::Mismatched => {
                    SwitchingPanel::builder(&UNIT, &PERIOD[..5], &outcome, &treatment).build()
                }
                BadInput::Nan | BadInput::Infinite => return None,
            }
            .map(|panel| panel.len()),
        )
    });
    assert_rejects_bad_input_with_codes("SwitchingPanel weights", beside, |bad| {
        column(bad, &W).map(|w| {
            SwitchingPanel::builder(&UNIT, &PERIOD, &outcome, &treatment)
                .weights(match CaseWeights::new(&w) {
                    Ok(weights) => weights,
                    Err(error) => return Err(Error::from(error)),
                })
                .build()
                .map(|panel| panel.len())
        })
    });
}

#[test]
fn the_unit_level_views_refuse_bad_columns() {
    let group = [true, true, false, false, true, false];
    let partition = [true, false, true, false, false, true];
    let change = [0.5, -0.25, 1.0, 0.0, 0.75, -1.0];
    let dose = [0.0, 0.5, 1.0, 1.5, 0.0, 2.0];
    assert_rejects_bad_input_with_codes("TripleDidData change", BadInput::code, |bad| {
        column(bad, &change).map(|c| {
            TripleDidData::builder(&group, &partition, &c)
                .build()
                .map(|data| data.len())
        })
    });
    assert_rejects_bad_input_with_codes("TripleDidData weights", beside, |bad| {
        column(bad, &W).map(|w| {
            TripleDidData::builder(&group, &partition, &change)
                .weights(match CaseWeights::new(&w) {
                    Ok(weights) => weights,
                    Err(error) => return Err(Error::from(error)),
                })
                .build()
                .map(|data| data.len())
        })
    });
    assert_rejects_bad_input_with_codes("ContinuousData dose", BadInput::code, |bad| {
        column(bad, &dose).map(|d| {
            ContinuousData::builder(&d, &change)
                .build()
                .map(|data| data.len())
        })
    });
    assert_rejects_bad_input_with_codes("ContinuousData change", beside, |bad| {
        column(bad, &change).map(|c| {
            ContinuousData::builder(&dose, &c)
                .build()
                .map(|data| data.len())
        })
    });
    assert_rejects_bad_input_with_codes("ContinuousData weights", beside, |bad| {
        column(bad, &W).map(|w| {
            ContinuousData::builder(&dose, &change)
                .weights(match CaseWeights::new(&w) {
                    Ok(weights) => weights,
                    Err(error) => return Err(Error::from(error)),
                })
                .build()
                .map(|data| data.len())
        })
    });
}

#[test]
fn the_standard_error_refuses_a_bad_influence_function() {
    let psi = [0.5, -1.25, 2.0, 0.75, -2.0, 0.0];
    let clusters = Clusters::from_codes(&[0, 0, 1, 1, 2, 2]);
    assert_rejects_bad_input_with_codes("did_standard_error", BadInput::code, |bad| {
        column(bad, &psi).map(|psi| did_standard_error(&psi, &clusters))
    });
}

/// The error `result` holds; it must be an error.
fn error<T: Debug>(label: &str, result: Result<T, FitError<T, Error>>) -> Error {
    match result {
        Ok(value) => panic!("{label}: returned Ok({value:?}), expected an error"),
        Err(error) => error.into_error(),
    }
}

/// The code of the error `result` holds; it must be an error.
fn code<T: Debug>(label: &str, result: Result<T, FitError<T, Error>>) -> Concept {
    error(label, result).code()
}

/// Eight units over four periods, four first treated in period 3 and four
/// never treated, with an outcome that rises by 1 after treatment.
struct Staggered {
    unit: Vec<u32>,
    period: Vec<i64>,
    first: Vec<Option<i64>>,
    y: Vec<f64>,
}

impl Staggered {
    fn new() -> Self {
        let (mut unit, mut period, mut first, mut y) = (vec![], vec![], vec![], vec![]);
        for u in 0..8_u32 {
            for t in 1..=4_i64 {
                unit.push(u);
                period.push(t);
                let g = (u < 4).then_some(3);
                first.push(g);
                let effect = if g.is_some_and(|g| t >= g) { 1.0 } else { 0.0 };
                y.push(f64::from(u % 3) + 0.25 * t as f64 + effect + 0.01 * f64::from(u * 7 % 5));
            }
        }
        Self {
            unit,
            period,
            first,
            y,
        }
    }

    fn panel(&self) -> StaggeredPanel<'_> {
        StaggeredPanel::builder(&self.unit, &self.period, &self.first, &self.y)
            .build()
            .expect("panel")
    }
}

#[test]
fn the_fixed_effects_estimators_refuse_bad_options() {
    let data = Staggered::new();
    let panel = data.panel();
    let bins = Twfe::new().form(TwfeForm::EventStudy {
        reference: -1,
        bins: Some((0, 2)),
    });
    assert_eq!(error("twfe bins", bins.fit_data(&panel)), Error::Bins);
    let absorb = |tolerance| Absorb {
        tolerance,
        ..Absorb::new()
    };
    for tolerance in [0.0, -1.0, f64::NAN] {
        let options = Twfe::new().absorb(absorb(tolerance));
        assert_eq!(
            code("twfe absorb", options.fit_data(&panel)),
            Concept::Domain
        );
    }

    let sunab = || Sunab::new(SunabComparison::NeverTreated);
    for bins in [SunabBins::Clamp { lo: 2, hi: -2 }, SunabBins::Width(0)] {
        let options = sunab().bins(bins);
        assert_eq!(error("sunab bins", options.fit_data(&panel)), Error::Bins);
    }
    let options = sunab().absorb(absorb(-1.0));
    assert_eq!(
        code("sunab absorb", options.fit_data(&panel)),
        Concept::Domain
    );

    for tolerance in [0.0, f64::NAN] {
        // The tolerance is read by the Poisson and logit fits only.
        let options = Etwfe::new(EtwfeComparison::NotYetTreated)
            .family(EtwfeFamily::Poisson)
            .tolerance(tolerance);
        assert_eq!(
            code("etwfe tolerance", options.fit_data(&panel)),
            Concept::Domain
        );
    }

    let weights = vec![1.0; data.y.len()];
    let weighted = StaggeredPanel::builder(&data.unit, &data.period, &data.first, &data.y)
        .weights(CaseWeights::new(&weights).expect("weights"))
        .build()
        .expect("panel");
    assert!(matches!(
        error("bacon weights", Bacon::new().fit_data(&weighted)),
        Error::Unsupported { .. }
    ));
}

#[test]
fn synthdid_refuses_bad_options() {
    let data = Staggered::new();
    let panel = data.panel();
    let cases = [
        SynthDid::new().noise_level(-1.0),
        SynthDid::new().eta_lambda(f64::NAN),
        SynthDid::new().zeta_omega(f64::INFINITY),
        SynthDid::new().max_iterations(0),
        SynthDid::new().max_iterations_pre_sparsify(0),
    ];
    for (k, options) in cases.iter().enumerate() {
        assert_eq!(
            code(&format!("synthdid case {k}"), options.fit_data(&panel)),
            Concept::Domain,
            "case {k}"
        );
    }
}

/// Nuisance options with each field outside its domain in turn.
fn bad_nuisance() -> Vec<NuisanceOptions> {
    // A clip outside (0, 0.5) is a truncation whose lower bound lies above
    // its upper one.
    let crossed = OpenProbability::new(0.6).expect("0.6 lies in (0, 1)");
    vec![
        NuisanceOptions::new().propensity_rule(PropensityRule::truncate_symmetric(crossed)),
        NuisanceOptions::new().ridge(-1.0),
        NuisanceOptions::new().tolerance(0.0),
        NuisanceOptions::new().max_iterations(0),
    ]
}

#[test]
fn the_unit_level_estimators_refuse_bad_options() {
    let group = [true, true, false, false, true, false, true, false];
    let partition = [true, false, true, false, false, true, true, false];
    let change = [0.5, -0.25, 1.0, 0.0, 0.75, -1.0, 0.25, 0.5];
    let data = TripleDidData::builder(&group, &partition, &change)
        .build()
        .expect("data");
    let no_draws = TripleDid::new().bootstrap(Bootstrap::new(0, Seed(1)));
    assert_eq!(
        code("triple_did bootstrap", no_draws.fit_data(&data)),
        Concept::Domain
    );
    for (k, nuisance) in bad_nuisance().into_iter().enumerate() {
        let options = TripleDid::new().nuisance(nuisance);
        assert_eq!(
            code(&format!("triple_did nuisance {k}"), options.fit_data(&data)),
            Concept::Domain,
            "nuisance case {k}"
        );
    }

    let dose = [0.0, 0.5, 1.0, 1.5, 0.0, 2.0, 0.0, 1.0];
    let data = ContinuousData::builder(&dose, &change)
        .build()
        .expect("data");
    let knots = ContDid::new().basis(BasisSpec::BSpline {
        degree: 3,
        internal_knots: vec![1.5, 0.5],
        lower: 0.0,
        upper: 2.0,
    });
    assert!(matches!(
        error("continuous knots", knots.fit_data(&data)),
        Error::Unsupported { .. }
    ));
    let narrow = ContDid::new().basis(BasisSpec::BSpline {
        degree: 3,
        internal_knots: vec![],
        lower: 0.0,
        upper: 1.0,
    });
    assert!(matches!(
        error("continuous boundary", narrow.fit_data(&data)),
        Error::Unsupported { .. }
    ));
}

#[test]
fn did_cc_refuses_bad_options() {
    let treated: Vec<bool> = (0..40).map(|i| i % 2 == 0).collect();
    let post: Vec<bool> = (0..40).map(|i| i % 4 < 2).collect();
    let outcome: Vec<f64> = (0..40_u32).map(|i| f64::from(i % 7) * 0.5).collect();
    let data = TwoPeriodData::repeated_cross_section(&treated, &post, &outcome)
        .build()
        .expect("data");
    let cases = [
        DidCc::new().bootstrap(Bootstrap::new(0, Seed(1))),
        DidCc::new().folds(CrossFitting::new(1, Seed(1))),
    ];
    for (k, options) in cases.iter().enumerate() {
        assert_eq!(
            code(&format!("did_cc case {k}"), options.fit_data(&data)),
            Concept::Domain,
            "case {k}"
        );
    }
    for (k, nuisance) in bad_nuisance().into_iter().enumerate() {
        let options = DidCc::new().nuisance(nuisance);
        assert_eq!(
            code(&format!("did_cc nuisance {k}"), options.fit_data(&data)),
            Concept::Domain,
            "nuisance case {k}"
        );
    }
    let change = vec![0.5; 40];
    let panel = TwoPeriodData::panel(&treated, &change)
        .build()
        .expect("panel");
    assert!(matches!(
        error("did_cc panel", DidCc::new().fit_data(&panel)),
        Error::Unsupported { .. }
    ));
    let codes: Vec<u32> = (0..40).map(|i| i / 4).collect();
    let clustered = TwoPeriodData::repeated_cross_section(&treated, &post, &outcome)
        .cluster(&codes)
        .build()
        .expect("data");
    assert!(matches!(
        error("did_cc clusters", DidCc::new().fit_data(&clustered)),
        Error::Unsupported { .. }
    ));
}
