//! Golden hashes of the probabilistic bias analyses: the risk ratio and odds
//! ratio summaries and the counts of draws, for misclassification of the
//! exposure and the outcome with and without random error, selection and
//! confounding, and the risk difference corrected for missed exposure.
//! Recorded on aarch64 macOS and asserted only there. Elsewhere the tests
//! compute the hashes and, when `EPISTAT_HASH_OUT` is set, append them to that
//! file.
use epistat_core::{Bootstrap, Estimate, Level, Probability, Seed};
use epistat_epi::Counts2x2;
use epistat_epi::bias::{
    ByExposure, ByOutcome, Cells, ConfoundingMeasure, Dist, Misclassification, Pair, ProbOptions,
    probabilistic_confounding, probabilistic_misclass, probabilistic_missed_exposure,
    probabilistic_selection,
};
use epistat_kernels::math;
use epistat_testkit::Fingerprint;

const T: Counts2x2 = Counts2x2 {
    exposed_cases: 150.0,
    unexposed_cases: 900.0,
    exposed_noncases: 9_850.0,
    unexposed_noncases: 89_100.0,
};

fn options(random_error: bool) -> ProbOptions {
    ProbOptions::new(Bootstrap::new(20_000, Seed(2026)))
        .random_error(random_error)
        .level(Level::alpha(0.05).unwrap())
}

fn summary(fp: Fingerprint, s: Option<Estimate>) -> Fingerprint {
    let s = s.expect("a summary");
    fp.f64(s.estimate)
        .f64(s.lower().expect("a lower percentile"))
        .f64(s.upper().expect("an upper percentile"))
}

#[test]
fn probabilistic_results_are_unchanged() {
    let (first, second) = (
        Dist::Trapezoidal {
            a: 0.70,
            b: 0.75,
            c: 0.85,
            d: 0.90,
        },
        Dist::Beta {
            alpha: 80.0,
            beta: 20.0,
        },
    );
    // Wide enough that some draws are discarded.
    let sp = Dist::Uniform { lo: 0.985, hi: 1.0 };
    let exposure = Misclassification::Exposure {
        se: Pair::Correlated {
            dists: ByOutcome {
                cases: first,
                noncases: second,
            },
            rho: 0.8,
        },
        sp: Pair::Same(sp),
    };
    let outcome = Misclassification::Outcome {
        se: Pair::Correlated {
            dists: ByExposure {
                exposed: first,
                unexposed: second,
            },
            rho: 0.8,
        },
        sp: Pair::Same(sp),
    };
    let mut fp = Fingerprint::new();
    for misclassification in [exposure, outcome] {
        for random_error in [false, true] {
            let r = probabilistic_misclass(&T, &misclassification, &options(random_error)).unwrap();
            fp = summary(fp, r.risk_ratio().copied());
            fp = summary(fp, r.odds_ratio().copied());
            if random_error {
                fp = summary(fp, r.risk_ratio_total().copied());
                fp = summary(fp, r.odds_ratio_total().copied());
            }
            fp = fp.u64(r.n_draws_used() as u64).u64(r.n_discarded() as u64);
        }
    }
    let s = Cells {
        exposed_cases: Dist::Uniform { lo: 0.7, hi: 0.9 },
        unexposed_cases: Dist::Uniform { lo: 0.85, hi: 0.95 },
        exposed_noncases: Dist::Uniform { lo: 0.93, hi: 0.97 },
        unexposed_noncases: Dist::Uniform { lo: 0.93, hi: 0.97 },
    };
    let r = probabilistic_selection(&T, &s, &options(true)).unwrap();
    fp = summary(fp, r.risk_ratio().copied());
    fp = summary(fp, r.odds_ratio().copied());
    fp = summary(fp, r.risk_ratio_total().copied());
    let prevalence = Pair::Independent(ByExposure {
        exposed: Dist::Beta {
            alpha: 30.0,
            beta: 70.0,
        },
        unexposed: Dist::Beta {
            alpha: 20.0,
            beta: 80.0,
        },
    });
    let association = Dist::LogNormal {
        mu: math::ln(2f64),
        sigma: 0.2,
    };
    for measure in [
        ConfoundingMeasure::RiskRatio,
        ConfoundingMeasure::OddsRatio,
        ConfoundingMeasure::RiskDifference,
    ] {
        // For the risk difference the association is a difference.
        let association = match measure {
            ConfoundingMeasure::RiskDifference => Dist::Uniform {
                lo: 0.005,
                hi: 0.015,
            },
            _ => association,
        };
        let a = probabilistic_confounding(&T, measure, &prevalence, &association, &options(true))
            .unwrap();
        fp = summary(fp, a.adjusted().copied());
        fp = summary(fp, a.adjusted_total().copied());
        fp = fp.u64(a.n_discarded() as u64);
    }
    let hash = fp.finish();
    epistat_testkit::hash_out("probabilistic_results_are_unchanged", hash);
    if epistat_testkit::RECORDED_PLATFORM {
        assert_eq!(hash, 1_895_717_797_387_365_389, "golden hash");
    }
}

#[test]
fn missed_exposure_results_are_unchanged() {
    // The first sensitivity is below the recorded share, so some draws are
    // discarded.
    let r = probabilistic_missed_exposure(
        &Estimate::point(-0.08).with_se(Some(0.015)),
        Probability::new(0.35).unwrap(),
        &[0.3, 0.55, 0.7, 0.75, 0.9, 0.95],
        &options(true),
    )
    .unwrap();
    let mut fp = Fingerprint::new();
    fp = summary(fp, r.simulated.adjusted().copied());
    fp = summary(fp, r.simulated.adjusted_total().copied());
    let hash = fp.u64(r.simulated.n_discarded() as u64).finish();
    epistat_testkit::hash_out("missed_exposure_results_are_unchanged", hash);
    if epistat_testkit::RECORDED_PLATFORM {
        assert_eq!(hash, 17_073_745_481_934_346_406, "golden hash");
    }
}
