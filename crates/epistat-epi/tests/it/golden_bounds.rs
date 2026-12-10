//! The bits of the bounds on the tables of their R reference, as an FNV-1a
//! digest of the `to_bits` of each output with its length. To record again,
//! run with `GOLDEN_RECORD=1 -- --nocapture` and paste the lines.
//!
//! The standard errors pass through `sqrt` alone, but the asserted values
//! are recorded on aarch64 macOS, as for every golden test of the crate;
//! until they are, `EXPECTED` is empty and nothing is asserted. Everywhere it
//! computes the hashes and, when `EPISTAT_HASH_OUT` is set, appends them to
//! that file.

use epistat_core::{Classify, Concept, Level};
use epistat_epi::bounds::{
    Assumptions, Bounds, BoundsOptions, Monotone, StratumShares, ate_bounds,
};
use epistat_testkit::Fingerprint;

use crate::bounds_checks::reference_tables;

/// `(name, length, digest)` of each recorded output.
const EXPECTED: &[(&str, usize, u64)] = &[
    ("ate_bounds", 678, 0xb82e_f125_8b82_0962),
    ("intersection", 720, 0x0964_b0bf_29e9_a17e),
    ("iv_bounds", 222, 0x975c_0aed_6130_d226),
    ("risk_ratio", 144, 0xaed4_7541_7c35_06f3),
    ("sensitivity", 222, 0xac36_8761_becf_af31),
];

#[track_caller]
fn check(name: &str, values: &[f64]) {
    let got = (values.len(), Fingerprint::new().f64s(values).finish());
    epistat_testkit::hash_out(name, got.1);
    if std::env::var_os("GOLDEN_RECORD").is_some() {
        let hex = format!("{:016x}", got.1);
        let hex: Vec<&str> = (0..4).map(|i| &hex[4 * i..4 * i + 4]).collect();
        println!("    (\"{name}\", {}, 0x{}),", got.0, hex.join("_"));
        return;
    }
    if !epistat_testkit::RECORDED_PLATFORM || EXPECTED.is_empty() {
        return;
    }
    let want = EXPECTED
        .iter()
        .find(|entry| entry.0 == name)
        .unwrap_or_else(|| panic!("{name} has no recorded value"));
    assert_eq!(
        got,
        (want.1, want.2),
        "{name}: the bits of the output changed"
    );
}

/// The ends and standard errors of `b`, NaN for a standard error that is
/// `None`.
fn push(values: &mut Vec<f64>, b: &Bounds) {
    for ends in [b.effect(), b.risk1(), b.risk0()] {
        for end in [ends.lower, ends.upper] {
            values.extend([end.value, end.se.unwrap_or(f64::NAN)]);
        }
    }
}

#[test]
fn bounds_bits_are_recorded() {
    let directions = [None, Some(Monotone::Increasing), Some(Monotone::Decreasing)];
    let mut values = Vec::new();
    for (strata, weights) in reference_tables() {
        for response in directions {
            for selection in directions {
                let options = BoundsOptions::new()
                    .assumptions(Assumptions {
                        response,
                        selection,
                    })
                    .shares(
                        weights
                            .as_deref()
                            .map_or(StratumShares::Observed, StratumShares::Given),
                    );
                match ate_bounds(&strata, &options).unwrap() {
                    Some(got) => {
                        push(&mut values, got.bounds());
                        // An end without a standard error has no interval.
                        let interval = match got.bounds().effect().imbens_manski(Level::P95) {
                            Ok(i) => [i.lower.unwrap(), i.upper.unwrap()],
                            Err(e) if e.code() == Concept::Undefined => [f64::NAN; 2],
                            Err(e) => panic!("{e}"),
                        };
                        values.extend(interval);
                    }
                    None => values.push(f64::INFINITY),
                }
            }
        }
    }
    check("ate_bounds", &values);
}

#[test]
fn iv_bounds_bits_are_recorded() {
    use epistat_epi::bounds::instrument::{Defiers, iv_bounds};
    let mut values = Vec::new();
    for case in crate::r_bounds_iv::cases() {
        for no_defiers in [false, true] {
            let options = if no_defiers {
                Defiers::Excluded
            } else {
                Defiers::Allowed
            };
            let got = iv_bounds(&case.tables(), options).unwrap();
            for bounds in [got.natural(), got.sharp()] {
                match bounds {
                    Some(b) => push(&mut values, b),
                    None => values.push(f64::INFINITY),
                }
            }
        }
    }
    check("iv_bounds", &values);
}

#[test]
fn sensitivity_bits_are_recorded() {
    use epistat_epi::bounds::sensitivity::{sensitivity_bounds, tipping_point};
    let mut values = Vec::new();
    for (strata, weights) in reference_tables() {
        let weights = weights
            .as_deref()
            .map_or(StratumShares::Observed, StratumShares::Given);
        values.push(tipping_point(&strata, weights).unwrap());
        for delta in [0.0, 0.05, 0.2] {
            push(
                &mut values,
                &sensitivity_bounds(&strata, delta, weights).unwrap(),
            );
        }
    }
    check("sensitivity", &values);
}

/// Each ratio's two ends, NaN for an upper end without bound and one
/// infinity for bounds without a ratio or refuted.
fn push_ratio(values: &mut Vec<f64>, b: Option<&Bounds>) {
    match b.and_then(|b| b.risk_ratio()) {
        Some(r) => values.extend([r.lower, r.upper.unwrap_or(f64::NAN)]),
        None => values.push(f64::INFINITY),
    }
}

#[test]
fn risk_ratio_bits_are_recorded() {
    use epistat_epi::bounds::instrument::{Defiers, iv_bounds};
    let directions = [None, Some(Monotone::Increasing), Some(Monotone::Decreasing)];
    let mut values = Vec::new();
    for (strata, weights) in reference_tables() {
        for response in directions {
            for selection in directions {
                let options = BoundsOptions::new()
                    .assumptions(Assumptions {
                        response,
                        selection,
                    })
                    .shares(
                        weights
                            .as_deref()
                            .map_or(StratumShares::Observed, StratumShares::Given),
                    );
                let got = ate_bounds(&strata, &options).unwrap();
                push_ratio(
                    &mut values,
                    got.as_ref().map(epistat_epi::bounds::AteBounds::bounds),
                );
            }
        }
    }
    for case in crate::r_bounds_iv::cases() {
        for no_defiers in [false, true] {
            let options = if no_defiers {
                Defiers::Excluded
            } else {
                Defiers::Allowed
            };
            let got = iv_bounds(&case.tables(), options).unwrap();
            push_ratio(&mut values, got.natural());
            push_ratio(&mut values, got.sharp());
        }
    }
    check("risk_ratio", &values);
}

/// The intersection bounds with seeded draws, for the effect under an
/// increasing selection on the tables of the R reference and for every
/// model of an instrument; one infinity for a refusal.
#[test]
fn intersection_bits_are_recorded() {
    use epistat_core::Seed;
    use epistat_epi::bounds::intersection::{
        ClrOptions, IvModel, Normals, ate_intersection, iv_intersection,
    };
    let options = ClrOptions::new(Seed(0)).normals(Normals::Seeded {
        draws: 2_000,
        seed: Seed(20_261_205),
    });
    let mut values = Vec::new();
    for (strata, weights) in reference_tables() {
        let bounds = BoundsOptions::new()
            .assumptions(Assumptions {
                response: None,
                selection: Some(Monotone::Increasing),
            })
            .shares(
                weights
                    .as_deref()
                    .map_or(StratumShares::Observed, StratumShares::Given),
            );
        match ate_intersection(&strata, &bounds, &options) {
            Ok(got) => values.extend(crate::bounds_intersection_checks::flatten_all(&got)),
            Err(_) => values.push(f64::INFINITY),
        }
    }
    for case in crate::r_bounds_iv::cases() {
        for model in [IvModel::Natural, IvModel::BalkePearl, IvModel::NoDefiers] {
            let got = iv_intersection(&case.tables(), model, &options).unwrap();
            values.extend(crate::bounds_intersection_checks::flatten_all(&got));
        }
    }
    check("intersection", &values);
}
