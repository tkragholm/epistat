//! Every entry point that takes columns refuses an empty column, NaN, an
//! infinity and columns of different lengths with an `Input` error and the
//! code of the shared check, and every one that takes numbers refuses NaN and
//! an infinity, through `epistat_testkit::assert_rejects_bad_input_with_codes`.
//! Order does not matter to any of them, so `Unsorted` is not tried. A matched
//! set emptied of its units has fewer than the two units a set needs, which
//! is the crate's own rule and code.

use epistat_core::{
    Bootstrap, Classify, Concept, Estimate, Interval, Level, Per, Probability, Scale, Seed,
    TimeUnit,
};
use epistat_epi::bias::{Dist, Misclassification, Pair, ProbOptions, record_level_misclass};
use epistat_epi::decomposition::{Split, kitagawa_poisson};
use epistat_epi::mantel_haenszel::{BreslowDay, Continuity};
use epistat_epi::rates::{
    Strata, StrataPair, crude_rate, direct_standardised, rate_difference, rate_ratio,
    rate_ratio_exact, standardised_difference, standardised_ratio,
};
use epistat_epi::rosenbaum::{
    MScore, Sides, WilcoxonDistribution, hodges_lehmann_bounds, hodges_lehmann_gamma, m_scores,
    m_statistic_interval, matched_sets_bounds, scores_sensitivity_value, set_bounds,
    wilcoxon_bounds, wilcoxon_sensitivity_value,
};
use epistat_epi::sir::{ObservedExpected, SirStrata};
use epistat_epi::sir::{sir, sir_homogeneity, sir_trend};
use epistat_epi::{Counts2x2, PersonTime, PersonTime2, bias, evalue, mantel_haenszel, signed_rank};
use epistat_testkit::{BadInput, assert_input_error_code, assert_rejects_bad_input_with_codes};

const EVENTS: [f64; 4] = [3.0, 5.0, 2.0, 7.0];
const TIME: [f64; 4] = [100.0, 140.0, 90.0, 210.0];
const EVENTS0: [f64; 4] = [4.0, 2.0, 6.0, 3.0];
const TIME0: [f64; 4] = [120.0, 80.0, 150.0, 95.0];
const WEIGHTS: [f64; 4] = [0.2, 0.3, 0.1, 0.4];
const DIFFERENCES: [f64; 5] = [0.4, -0.1, 1.3, 0.7, 2.2];

/// The code of a bad column among several: an empty column differs in length
/// from the others, so it is a length error.
fn several(bad: BadInput) -> Concept {
    match bad {
        BadInput::Empty => Concept::Length,
        other => other.code(),
    }
}

/// The code of a bad column or number that stands alone.
fn single(bad: BadInput) -> Concept {
    bad.code()
}

/// The kinds that spoil one of several columns.
fn columns(bad: BadInput) -> bool {
    bad != BadInput::Unsorted
}

/// The kinds that spoil the one column an entry point takes.
fn one(bad: BadInput) -> bool {
    matches!(bad, BadInput::Empty | BadInput::Nan | BadInput::Infinite)
}

/// The kinds that spoil a single number, and the number spoilt.
fn number(bad: BadInput, x: f64) -> Option<f64> {
    match bad {
        BadInput::Nan | BadInput::Infinite => Some(bad.column(&[x])[0]),
        _ => None,
    }
}

/// The 2 x 2 tables whose exposed cases are `cases`.
fn tables(cases: &[f64]) -> Vec<Counts2x2> {
    cases
        .iter()
        .map(|&a| Counts2x2 {
            exposed_cases: a,
            exposed_noncases: 20.0,
            unexposed_cases: 4.0,
            unexposed_noncases: 30.0,
        })
        .collect()
}

/// The person-time strata whose exposed events are `events`.
fn strata(events: &[f64]) -> Vec<PersonTime2> {
    events
        .iter()
        .map(|&x| PersonTime2 {
            exposed_events: x,
            exposed_time: 100.0,
            unexposed_events: 4.0,
            unexposed_time: 120.0,
        })
        .collect()
}

#[test]
fn rates_refuse_bad_columns() {
    let level = Level::default();
    assert_rejects_bad_input_with_codes("direct_standardised", several, |bad| {
        columns(bad).then(|| match bad {
            BadInput::Mismatched => direct_standardised(
                Strata {
                    events: &EVENTS,
                    time: &bad.column(&TIME),
                },
                &WEIGHTS,
                level,
                Per::new(1.0, TimeUnit::Years),
                TimeUnit::Years,
            ),
            _ => direct_standardised(
                Strata {
                    events: &bad.column(&EVENTS),
                    time: &TIME,
                },
                &WEIGHTS,
                level,
                Per::new(1.0, TimeUnit::Years),
                TimeUnit::Years,
            ),
        })
    });
    assert_rejects_bad_input_with_codes("direct_standardised weights", several, |bad| {
        columns(bad).then(|| {
            direct_standardised(
                Strata {
                    events: &EVENTS,
                    time: &TIME,
                },
                &bad.column(&WEIGHTS),
                level,
                Per::new(1.0, TimeUnit::Years),
                TimeUnit::Years,
            )
        })
    });
    let reference = Strata {
        events: &EVENTS0,
        time: &TIME0,
    };
    assert_rejects_bad_input_with_codes("standardised_ratio", several, |bad| {
        columns(bad).then(|| {
            let events = bad.column(&EVENTS);
            let group = Strata {
                events: &events,
                time: &TIME,
            };
            standardised_ratio(
                StrataPair { group, reference },
                &WEIGHTS,
                level,
                epistat_epi::rates::RatioInterval::F,
            )
        })
    });
    assert_rejects_bad_input_with_codes("standardised_difference", several, |bad| {
        columns(bad).then(|| {
            let time = bad.column(&TIME0);
            let reference = Strata {
                events: &EVENTS0,
                time: &time,
            };
            let group = Strata {
                events: &EVENTS,
                time: &TIME,
            };
            standardised_difference(
                StrataPair { group, reference },
                &WEIGHTS,
                level,
                Per::new(1.0, TimeUnit::Years),
                TimeUnit::Years,
            )
        })
    });
}

#[test]
fn rates_refuse_bad_numbers() {
    let level = Level::default();
    assert_rejects_bad_input_with_codes("crude_rate", single, |bad| {
        number(bad, 7.0).map(|events| {
            crude_rate(
                PersonTime { events, time: 12.5 },
                level,
                Per::new(1000.0, TimeUnit::Years),
                TimeUnit::Years,
            )
        })
    });
    assert_rejects_bad_input_with_codes(
        "crude_rate per",
        |_| Concept::Domain,
        |bad| {
            number(bad, 1000.0).map(|scale| {
                crude_rate(
                    PersonTime {
                        events: 7.0,
                        time: 12.5,
                    },
                    level,
                    Per::new(scale, TimeUnit::Years),
                    TimeUnit::Years,
                )
            })
        },
    );
    assert_rejects_bad_input_with_codes("rate_ratio", single, |bad| {
        number(bad, 100.0).map(|t1| {
            rate_ratio(
                &PersonTime2 {
                    exposed_events: 5.0,
                    exposed_time: t1,
                    unexposed_events: 9.0,
                    unexposed_time: 120.0,
                },
                level,
            )
        })
    });
    assert_rejects_bad_input_with_codes("rate_difference", single, |bad| {
        number(bad, 9.0).map(|e0| {
            rate_difference(
                &PersonTime2 {
                    exposed_events: 5.0,
                    exposed_time: 100.0,
                    unexposed_events: e0,
                    unexposed_time: 120.0,
                },
                level,
                Per::new(1.0, TimeUnit::Years),
                TimeUnit::Years,
            )
        })
    });
    assert_rejects_bad_input_with_codes("rate_ratio_exact", single, |bad| {
        number(bad, 5.0).map(|e1| {
            rate_ratio_exact(
                &PersonTime2 {
                    exposed_events: e1,
                    exposed_time: 100.0,
                    unexposed_events: 9.0,
                    unexposed_time: 120.0,
                },
                level,
            )
        })
    });
}

#[test]
fn mantel_haenszel_refuses_bad_strata() {
    let level = Level::default();
    let cases = [10.0, 6.0, 3.0, 8.0];
    assert_rejects_bad_input_with_codes("mantel_haenszel::odds_ratio", single, |bad| {
        one(bad).then(|| mantel_haenszel::odds_ratio(&tables(&bad.column(&cases)), level))
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::risk_ratio", single, |bad| {
        one(bad).then(|| mantel_haenszel::risk_ratio(&tables(&bad.column(&cases)), level))
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::risk_difference", single, |bad| {
        one(bad).then(|| mantel_haenszel::risk_difference(&tables(&bad.column(&cases)), level))
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::cmh_test", single, |bad| {
        one(bad).then(|| mantel_haenszel::cmh_test(&tables(&bad.column(&cases)), Continuity::Yates))
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::breslow_day", single, |bad| {
        one(bad)
            .then(|| mantel_haenszel::breslow_day(&tables(&bad.column(&cases)), BreslowDay::Tarone))
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::rate_ratio", single, |bad| {
        one(bad).then(|| mantel_haenszel::rate_ratio(&strata(&bad.column(&EVENTS)), level))
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::rate_difference", single, |bad| {
        one(bad).then(|| mantel_haenszel::rate_difference(&strata(&bad.column(&EVENTS)), level))
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::rate_ratio_test", single, |bad| {
        one(bad).then(|| {
            mantel_haenszel::rate_ratio_test(&strata(&bad.column(&EVENTS)), Continuity::None)
        })
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::rate_ratio_breslow_day", single, |bad| {
        one(bad).then(|| {
            mantel_haenszel::rate_ratio_breslow_day(
                &strata(&bad.column(&EVENTS)),
                BreslowDay::Tarone,
            )
        })
    });
    assert_rejects_bad_input_with_codes("mantel_haenszel::rate_ratio_homogeneity", single, |bad| {
        one(bad).then(|| mantel_haenszel::rate_ratio_homogeneity(&strata(&bad.column(&EVENTS))))
    });
}

#[test]
fn sir_refuses_bad_input() {
    let level = Level::default();
    let exact = epistat_epi::sir::SirInterval::Exact;
    assert_rejects_bad_input_with_codes("sir", single, |bad| {
        number(bad, 12.0).map(|observed| {
            sir(
                ObservedExpected {
                    observed,
                    expected: 9.5,
                },
                level,
                exact,
            )
        })
    });
    assert_rejects_bad_input_with_codes("sir_homogeneity", several, |bad| {
        columns(bad).then(|| match bad {
            BadInput::Mismatched => sir_homogeneity(SirStrata {
                observed: &EVENTS,
                expected: &bad.column(&EVENTS0),
            }),
            _ => sir_homogeneity(SirStrata {
                observed: &bad.column(&EVENTS),
                expected: &EVENTS0,
            }),
        })
    });
    let score = [1.0, 2.0, 3.0, 4.0];
    assert_rejects_bad_input_with_codes("sir_trend", several, |bad| {
        columns(bad).then(|| {
            sir_trend(
                SirStrata {
                    observed: &EVENTS,
                    expected: &EVENTS0,
                },
                &bad.column(&score),
            )
        })
    });
}

#[test]
fn kitagawa_poisson_refuses_bad_columns() {
    let level = Level::default();
    let reference = Strata {
        events: &EVENTS0,
        time: &TIME0,
    };
    assert_rejects_bad_input_with_codes("kitagawa_poisson", several, |bad| {
        columns(bad).then(|| {
            let events = bad.column(&EVENTS);
            let group = Strata {
                events: &events,
                time: &TIME,
            };
            kitagawa_poisson(
                StrataPair { group, reference },
                Split::Reference,
                level,
                Per::new(1000.0, TimeUnit::Years),
                TimeUnit::Years,
            )
        })
    });
    assert_rejects_bad_input_with_codes("kitagawa_poisson person-time", several, |bad| {
        columns(bad).then(|| {
            let time = bad.column(&TIME0);
            let reference = Strata {
                events: &EVENTS0,
                time: &time,
            };
            let group = Strata {
                events: &EVENTS,
                time: &TIME,
            };
            kitagawa_poisson(
                StrataPair { group, reference },
                Split::Symmetric,
                level,
                Per::new(1000.0, TimeUnit::Years),
                TimeUnit::Years,
            )
        })
    });
}

#[test]
fn rosenbaum_and_signed_rank_refuse_bad_columns() {
    assert_rejects_bad_input_with_codes("wilcoxon_bounds", single, |bad| {
        one(bad)
            .then(|| wilcoxon_bounds(&bad.column(&DIFFERENCES), 2.0, WilcoxonDistribution::Exact))
    });
    assert_rejects_bad_input_with_codes("hodges_lehmann_bounds", single, |bad| {
        one(bad).then(|| hodges_lehmann_bounds(&bad.column(&DIFFERENCES), &[1.0, 2.0]))
    });
    assert_rejects_bad_input_with_codes("hodges_lehmann_gamma", single, |bad| {
        one(bad).then(|| hodges_lehmann_gamma(&bad.column(&DIFFERENCES), 0.0))
    });
    assert_rejects_bad_input_with_codes(
        "m_scores",
        |bad| match bad {
            BadInput::Empty => Concept::Domain,
            other => other.code(),
        },
        |bad| {
            one(bad).then(|| {
                let sets = vec![
                    bad.column(&[3.0, 1.0, 2.0]),
                    vec![4.0, 2.5],
                    vec![1.5, 0.5, 1.0],
                ];
                m_scores(&sets, &MScore::default())
            })
        },
    );
    assert_rejects_bad_input_with_codes("signed_rank::average_ranks", single, |bad| {
        matches!(bad, BadInput::Nan | BadInput::Infinite)
            .then(|| signed_rank::average_ranks(&bad.column(&DIFFERENCES)))
    });
}

#[test]
fn evalue_and_bias_refuse_bad_numbers() {
    assert_rejects_bad_input_with_codes("evalue::evalues", single, |bad| {
        number(bad, 1.8).map(|rr| {
            let estimate = Estimate::point(rr)
                .with_interval(Some(Interval::new(Some(1.2), Some(2.7), Level::P95)))
                .with_scale(Scale::Log);
            evalue::evalues(&estimate, evalue::EffectMeasure::RiskRatio, 1.0)
        })
    });
    assert_rejects_bad_input_with_codes("evalue::evalues_rd", single, |bad| {
        number(bad, 150.0).map(|a| {
            let t = Counts2x2 {
                exposed_cases: a,
                exposed_noncases: 9_850.0,
                unexposed_cases: 900.0,
                unexposed_noncases: 89_100.0,
            };
            evalue::evalues_rd(&t, 0.0, Level::default())
        })
    });
    let m = bias::ExposureMisclass {
        cases: bias::SeSp::new(0.9, 0.95).unwrap(),
        noncases: bias::SeSp::new(0.85, 0.9).unwrap(),
    };
    assert_rejects_bad_input_with_codes("bias::correct_exposure", single, |bad| {
        number(bad, 150.0).map(|a| {
            let t = Counts2x2 {
                exposed_cases: a,
                exposed_noncases: 9_850.0,
                unexposed_cases: 900.0,
                unexposed_noncases: 89_100.0,
            };
            bias::correct_exposure(&t, &m)
        })
    });
    let opts = ProbOptions::new(Bootstrap::new(10, Seed(1)));
    assert_rejects_bad_input_with_codes("bias::probabilistic_missed_exposure", single, |bad| {
        one(bad).then(|| {
            let sensitivities = bad.column(&[0.8, 0.7, 0.9]);
            let observed = Estimate::point(-0.1);
            bias::probabilistic_missed_exposure(
                &observed,
                Probability::new(0.2).unwrap(),
                &sensitivities,
                &opts,
            )
        })
    });
}

#[test]
fn the_sensitivity_values_and_set_bounds_refuse_bad_columns() {
    assert_rejects_bad_input_with_codes("wilcoxon_sensitivity_value", single, |bad| {
        one(bad).then(|| {
            wilcoxon_sensitivity_value(
                &bad.column(&DIFFERENCES),
                Level::P95,
                WilcoxonDistribution::Exact,
            )
        })
    });
    let sets = |bad: BadInput| {
        vec![
            bad.column(&[3.0, 1.0, 2.0]),
            vec![4.0, 2.5],
            vec![1.5, 0.5, 1.0],
        ]
    };
    let spoilt = |bad: BadInput| matches!(bad, BadInput::Nan | BadInput::Infinite);
    assert_rejects_bad_input_with_codes("set_bounds", single, |bad| {
        spoilt(bad).then(|| set_bounds(&sets(bad), 2.0))
    });
    assert_rejects_bad_input_with_codes("scores_sensitivity_value", single, |bad| {
        spoilt(bad).then(|| scores_sensitivity_value(&sets(bad), Level::P95))
    });
    assert_rejects_bad_input_with_codes("matched_sets_bounds", single, |bad| {
        spoilt(bad).then(|| matched_sets_bounds(&sets(bad), 2.0, &MScore::default()))
    });
    assert_rejects_bad_input_with_codes("m_statistic_interval", single, |bad| {
        spoilt(bad).then(|| {
            m_statistic_interval(
                &sets(bad),
                1.0,
                &MScore::default(),
                Level::default(),
                Sides::Two,
            )
        })
    });
    // The ranks are refused by one check for a value that is not finite or is
    // negative, which has the crate's code.
    assert_rejects_bad_input_with_codes(
        "signed_rank::exact_upper_tail",
        |_| Concept::Domain,
        |bad| {
            matches!(bad, BadInput::Nan | BadInput::Infinite)
                .then(|| signed_rank::exact_upper_tail(&bad.column(&[1.0, 2.0, 3.0]), 2.0, 0.5))
        },
    );
}

#[test]
fn the_record_tables_refuse_columns_of_another_length() {
    let stratum = [0_u32, 0, 1, 1, 1];
    let exposed = [true, false, true, true, false];
    let case = [true, true, false, true, false];
    assert_rejects_bad_input_with_codes(
        "tables_from_records",
        |_| Concept::Length,
        |bad| {
            matches!(bad, BadInput::Empty | BadInput::Mismatched).then(|| {
                let short = if bad == BadInput::Empty {
                    &case[..0]
                } else {
                    &case[..4]
                };
                mantel_haenszel::tables_from_records(&stratum, &exposed, short)
            })
        },
    );
}

#[test]
fn record_level_misclass_refuses_bad_records_and_parameters() {
    let exposed = [true, false, true, true, false, false];
    let case = [true, true, false, true, false, false];
    let misclassification = |se: f64| Misclassification::Exposure {
        se: Pair::Same(Dist::Constant(se)),
        sp: Pair::Same(Dist::Constant(0.95)),
    };
    let options = |draws: usize| ProbOptions::new(Bootstrap::new(draws, Seed(1)));
    let fit = |_: &[bool]| Some((0.0, 1.0));

    // The records are paired by row, so a column of another length is an
    // error of the method's own table rule. Records with no rows have no
    // table to correct.
    let lengths = |bad: BadInput| match bad {
        BadInput::Empty | BadInput::Mismatched => Some(Concept::Domain),
        _ => None,
    };
    for bad in BadInput::ALL {
        let Some(code) = lengths(bad) else { continue };
        let short: &[bool] = if bad == BadInput::Empty {
            &[]
        } else {
            &case[..case.len() - 1]
        };
        assert_input_error_code(&format!("case on {bad:?}"), code, || {
            record_level_misclass(&exposed, short, &misclassification(0.9), &options(10), fit)
        });
        assert_input_error_code(&format!("exposed on {bad:?}"), code, || {
            record_level_misclass(short, &case, &misclassification(0.9), &options(10), fit)
        });
    }
    assert_input_error_code("both columns empty", Concept::Domain, || {
        record_level_misclass(&[], &[], &misclassification(0.9), &options(10), fit)
    });
    assert_input_error_code("zero draws", Concept::Domain, || {
        record_level_misclass(&exposed, &case, &misclassification(0.9), &options(0), fit)
    });
    for (label, dist) in [
        ("NaN constant", Dist::Constant(f64::NAN)),
        ("infinite constant", Dist::Constant(f64::INFINITY)),
        ("empty uniform", Dist::Uniform { lo: 0.9, hi: 0.9 }),
        ("reversed uniform", Dist::Uniform { lo: 0.95, hi: 0.8 }),
        (
            "NaN limit",
            Dist::Uniform {
                lo: f64::NAN,
                hi: 1.0,
            },
        ),
        (
            "beta shape zero",
            Dist::Beta {
                alpha: 0.0,
                beta: 2.0,
            },
        ),
    ] {
        let invalid = Misclassification::Exposure {
            se: Pair::Same(dist),
            sp: Pair::Same(Dist::Constant(0.95)),
        };
        assert_input_error_code(label, Concept::Domain, || {
            record_level_misclass(&exposed, &case, &invalid, &options(10), fit)
        });
    }
    // A sensitivity of 1.5 is a valid constant that no draw can use, so every
    // draw is discarded, which is a numerical failure and not bad input.
    let error = record_level_misclass(&exposed, &case, &misclassification(1.5), &options(10), fit)
        .expect_err("every draw is discarded");
    assert_eq!(error, epistat_epi::Error::NoValidDraws { discarded: 10 });
    assert_eq!(error.code(), Concept::Undefined);
}
