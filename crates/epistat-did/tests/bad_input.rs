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

use epistat_core::{Bootstrap, CaseWeights, Classify, Seed};
use epistat_did::continuous::{self, AcrtOptions, BasisSpec, ContinuousData};
use epistat_did::did_cc::{self, CrossFitting, DidCcOptions};
use epistat_did::triple_did::{self, TripleDidData, TripleDidOptions};
use epistat_did::two_period::NuisanceOptions;
use epistat_did::{
    Absorb, Error, EtwfeFamily, EtwfeOptions, StaggeredPanel, SunabBins, SunabOptions,
    SwitchingPanel, SynthDidOptions, TwfeOptions, TwfeSpec, TwoPeriodData, bacon,
    did_standard_error, etwfe, sunab, synthdid, twfe,
};
use epistat_inference::Clusters;
use epistat_testkit::{BadInput, assert_rejects_bad_input_with_codes};

const UNIT: [u32; 6] = [0, 0, 1, 1, 2, 2];
const PERIOD: [i64; 6] = [1, 2, 1, 2, 1, 2];
const FIRST: [Option<i64>; 6] = [Some(2), Some(2), None, None, None, None];
const Y: [f64; 6] = [1.0, 2.5, 0.5, 0.75, 1.5, 1.25];
const W: [f64; 6] = [1.0, 1.0, 2.0, 2.0, 0.5, 0.5];

/// The code of each kind of bad column beside a first column of fixed rows.
fn beside(bad: BadInput) -> &'static str {
    match bad {
        BadInput::Empty => "input.length",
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

/// The code of the error `result` holds; it must be an error.
fn code<T: Debug>(label: &str, result: Result<T, Error>) -> &'static str {
    match result {
        Ok(value) => panic!("{label}: returned Ok({value:?}), expected an error"),
        Err(error) => error.code(),
    }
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
    let bins = TwfeOptions {
        spec: TwfeSpec::EventStudy {
            reference: -1,
            bins: Some((0, 2)),
        },
        ..TwfeOptions::default()
    };
    assert_eq!(code("twfe bins", twfe::fit(&panel, &bins)), "did.bins");
    let absorb = |tolerance| Absorb {
        tolerance,
        ..Absorb::new()
    };
    for tolerance in [0.0, -1.0, f64::NAN] {
        let options = TwfeOptions {
            absorb: absorb(tolerance),
            ..TwfeOptions::default()
        };
        assert_eq!(
            code("twfe absorb", twfe::fit(&panel, &options)),
            "input.domain"
        );
    }

    for bins in [SunabBins::Clamp { lo: 2, hi: -2 }, SunabBins::Width(0)] {
        let options = SunabOptions {
            bins,
            ..SunabOptions::default()
        };
        assert_eq!(code("sunab bins", sunab::fit(&panel, &options)), "did.bins");
    }
    let options = SunabOptions {
        absorb: absorb(-1.0),
        ..SunabOptions::default()
    };
    assert_eq!(
        code("sunab absorb", sunab::fit(&panel, &options)),
        "input.domain"
    );

    for tolerance in [0.0, f64::NAN] {
        // The tolerance is read by the Poisson and logit fits only.
        let options = EtwfeOptions {
            family: EtwfeFamily::Poisson,
            tolerance,
            ..EtwfeOptions::default()
        };
        assert_eq!(
            code("etwfe tolerance", etwfe::fit(&panel, &options)),
            "input.domain"
        );
    }

    let weights = vec![1.0; data.y.len()];
    let weighted = StaggeredPanel::builder(&data.unit, &data.period, &data.first, &data.y)
        .weights(CaseWeights::new(&weights).expect("weights"))
        .build()
        .expect("panel");
    assert_eq!(
        code("bacon weights", bacon::decompose(&weighted)),
        "did.unsupported"
    );
}

#[test]
fn synthdid_refuses_bad_options() {
    let data = Staggered::new();
    let panel = data.panel();
    let cases = [
        SynthDidOptions {
            noise_level: Some(-1.0),
            ..SynthDidOptions::default()
        },
        SynthDidOptions {
            eta_lambda: f64::NAN,
            ..SynthDidOptions::default()
        },
        SynthDidOptions {
            zeta_omega: Some(f64::INFINITY),
            ..SynthDidOptions::default()
        },
        SynthDidOptions {
            max_iterations: 0,
            ..SynthDidOptions::default()
        },
        SynthDidOptions {
            max_iterations_pre_sparsify: 0,
            ..SynthDidOptions::default()
        },
    ];
    for (k, options) in cases.iter().enumerate() {
        assert_eq!(
            code(
                &format!("synthdid case {k}"),
                synthdid::estimate(&panel, options)
            ),
            "input.domain",
            "case {k}"
        );
    }
}

/// Nuisance options with each field outside its domain in turn.
fn bad_nuisance() -> Vec<NuisanceOptions> {
    vec![
        NuisanceOptions {
            propensity_clip: -0.1,
            ..NuisanceOptions::default()
        },
        NuisanceOptions {
            ridge: -1.0,
            ..NuisanceOptions::default()
        },
        NuisanceOptions {
            tolerance: 0.0,
            ..NuisanceOptions::default()
        },
        NuisanceOptions {
            max_iterations: 0,
            ..NuisanceOptions::default()
        },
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
    let no_draws = TripleDidOptions {
        bootstrap: Some(Bootstrap::new(0, Seed(1))),
        ..TripleDidOptions::default()
    };
    assert_eq!(
        code(
            "triple_did bootstrap",
            triple_did::estimate(&data, &no_draws)
        ),
        "input.domain"
    );
    for (k, nuisance) in bad_nuisance().into_iter().enumerate() {
        let options = TripleDidOptions {
            nuisance,
            ..TripleDidOptions::default()
        };
        assert_eq!(
            code(
                &format!("triple_did nuisance {k}"),
                triple_did::estimate(&data, &options)
            ),
            "input.domain",
            "nuisance case {k}"
        );
    }

    let dose = [0.0, 0.5, 1.0, 1.5, 0.0, 2.0, 0.0, 1.0];
    let data = ContinuousData::builder(&dose, &change)
        .build()
        .expect("data");
    let knots = AcrtOptions {
        basis: BasisSpec::BSpline {
            degree: 3,
            internal_knots: vec![1.5, 0.5],
            lower: 0.0,
            upper: 2.0,
        },
        ..AcrtOptions::default()
    };
    assert_eq!(
        code("continuous knots", continuous::estimate(&data, &knots)),
        "did.unsupported"
    );
    let narrow = AcrtOptions {
        basis: BasisSpec::BSpline {
            degree: 3,
            internal_knots: vec![],
            lower: 0.0,
            upper: 1.0,
        },
        ..AcrtOptions::default()
    };
    assert_eq!(
        code("continuous boundary", continuous::estimate(&data, &narrow)),
        "did.unsupported"
    );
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
        DidCcOptions {
            bootstrap: Some(Bootstrap::new(0, Seed(1))),
            ..DidCcOptions::default()
        },
        DidCcOptions {
            cross_fitting: Some(CrossFitting {
                folds: 1,
                seed: Seed(1),
            }),
            ..DidCcOptions::default()
        },
    ];
    for (k, options) in cases.iter().enumerate() {
        assert_eq!(
            code(
                &format!("did_cc case {k}"),
                did_cc::estimate(&data, options)
            ),
            "input.domain",
            "case {k}"
        );
    }
    for (k, nuisance) in bad_nuisance().into_iter().enumerate() {
        let options = DidCcOptions {
            nuisance,
            ..DidCcOptions::default()
        };
        assert_eq!(
            code(
                &format!("did_cc nuisance {k}"),
                did_cc::estimate(&data, &options)
            ),
            "input.domain",
            "nuisance case {k}"
        );
    }
    let change = vec![0.5; 40];
    let panel = TwoPeriodData::panel(&treated, &change)
        .build()
        .expect("panel");
    assert_eq!(
        code(
            "did_cc panel",
            did_cc::estimate(&panel, &DidCcOptions::default())
        ),
        "did.unsupported"
    );
    let codes: Vec<u32> = (0..40).map(|i| i / 4).collect();
    let clustered = TwoPeriodData::repeated_cross_section(&treated, &post, &outcome)
        .clusters(&codes)
        .build()
        .expect("data");
    assert_eq!(
        code(
            "did_cc clusters",
            did_cc::estimate(&clustered, &DidCcOptions::default())
        ),
        "did.unsupported"
    );
}
