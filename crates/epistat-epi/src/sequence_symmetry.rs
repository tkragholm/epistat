//! Prescription sequence symmetry analysis: the crude and the adjusted
//! sequence ratio of an index drug and a marker of an adverse event.
//!
//! Among the persons who start both an index drug A and a marker B, a drug
//! taken for the event or the event itself, within `d` days of each other, the
//! order of the two starts is symmetric when A does not cause B. An excess of
//! persons who start A first is a signal that A causes the event \[1\]. The
//! design compares each person with themselves, so confounders that do not
//! change over the window cancel. It needs the day of each person's first
//! use of each drug in a study period, as a prescription register gives it.
//!
//! # The crude sequence ratio
//!
//! With `n_AB` the persons who start A first and `n_BA` those who start B
//! first, both starts in the study period and at most `d` days apart, the
//! crude sequence ratio is
//!
//! ```text
//! CSR = n_AB / n_BA
//! ```
//!
//! Persons who start both on the same day carry no order and are counted
//! apart. Given `n = n_AB + n_BA`, `n_AB` is binomial with probability
//! `p = CSR / (1 + CSR)`, so the exact interval is the Clopper-Pearson interval
//! of `p` mapped by `p / (1 - p)`, and the p-value that of the exact test of
//! `p = 1/2`. This is [`crate::rates::rate_ratio_exact`] with equal
//! person-times.
//!
//! # The null-effect and the adjusted sequence ratio
//!
//! A trend in the incidence of either drug makes the order asymmetric without
//! any effect: when B is prescribed more often each year, B tends to come
//! after A. The null-effect sequence ratio is the ratio expected from the
//! incidence of the two drugs in the whole population of incident users,
//! with no association \[1, 2\]. With `I_m` the persons whose first use of A is
//! on day `m` of the study period `[first, last]`, and `M_n` those whose first
//! use of B is on day `n`,
//!
//! ```text
//! after(m)  = sum of M_n over m + 1 <= n <= min(m + d, last)
//! before(m) = sum of M_n over max(m - d, first) <= n <= m - 1
//!
//!         sum over m of I_m after(m)
//! P_a = -------------------------------------------
//!       sum over m of I_m (before(m) + after(m))
//!
//! NSR = P_a / (1 - P_a)        ASR = CSR / NSR
//! ```
//!
//! `P_a` is the probability that a person who starts A starts B after it,
//! given that they start B within `d` days on another day, if the starts of B
//! followed the population's incidence \[2, 3\]. The window `d` in the sums is
//! that of the restriction on the pairs, which is the form of Tsiropoulos et
//! al. \[2\]; Hallas \[1\] used the whole period. Same-day starts are left out
//! of the sums as they are left out of the counts. The sums are of integers
//! and are exact, so `NSR` is the ratio of two integers, rounded once.
//!
//! The interval of the adjusted ratio is that of the crude ratio divided by
//! `NSR`, which is treated as known, as it is in the literature \[3\]. Its
//! p-value is that of the exact binomial test of `p = P_a`, the test of
//! `ASR = 1` on the same scale as the interval.
//!
//! # Undefined values
//!
//! The crude ratio is `None` without an ordered pair. With no person who
//! starts B first it is infinite and its interval has no upper limit, as
//! `poisson.test` reports it. `NSR` is `None` when no incident A user has an
//! incident B start within the window on another day, or when every such
//! start comes after A, and the adjusted ratio is `None` when `NSR` or the
//! crude ratio is, or `NSR` is 0.
//!
//! # Algorithm
//!
//! The days of the incident B starts are sorted once, and `after(m)` and
//! `before(m)` are counts between two binary searches, so the cost is
//! `O((a + b) log b)` for `a` and `b` incident users, whatever the length of
//! the period.
//!
//! # References
//!
//! 1. Hallas J. Evidence of depression provoked by cardiovascular medication:
//!    a prescription sequence symmetry analysis. Epidemiology.
//!    1996;7(5):478-84.
//! 2. Tsiropoulos I, Andersen M, Hallas J. Adverse events with use of
//!    antiepileptic drugs: a prescription and event symmetry analysis.
//!    Pharmacoepidemiol Drug Saf. 2009;18(6):483-91.
//! 3. Lai EC, Pratt N, Hsieh CY, Lin SJ, Pottegard A, Roughead EE, Yang YH,
//!    Hallas J. Sequence symmetry analysis in pharmacovigilance and
//!    pharmacoepidemiologic studies. Eur J Epidemiol. 2017;32(7):567-82.

use epistat_core::{Estimate, Level};

use crate::error::{Error, columns, invalid};
use crate::exact::binomial_two_sided;
use crate::limits::interval;
use crate::rates::rate_ratio_exact;
use crate::tables::PersonTime2;

/// The study period and the window of a sequence symmetry analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Design {
    /// The first day of the study period, a day count. A first use before it
    /// is not incident.
    pub first_day: i64,
    /// The last day of the study period, included.
    pub last_day: i64,
    /// The largest number of days between the two starts of a pair, at least
    /// 1.
    pub window: i64,
}

/// The counts and ratios of a sequence symmetry analysis.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SequenceSymmetry {
    /// Persons who start the index drug first, within the window.
    pub index_first: u64,
    /// Persons who start the marker first, within the window.
    pub marker_first: u64,
    /// Persons who start both on the same day.
    pub same_day: u64,
    /// Persons who start both in the period, further apart than the window.
    pub outside_window: u64,
    /// The crude sequence ratio with its exact interval and the p-value of
    /// symmetry, or `None` without an ordered pair.
    pub crude: Option<Estimate>,
    /// `P_a`, the probability of the marker after the index drug under no
    /// association, or `None` when no pair is possible.
    pub probability_after: Option<f64>,
    /// The null-effect sequence ratio `P_a / (1 - P_a)`.
    pub null_effect: Option<f64>,
    /// The adjusted sequence ratio `CSR / NSR`, with the crude interval
    /// divided by `NSR` and the p-value of the exact test of `P_a`.
    pub adjusted: Option<Estimate>,
}

/// The sequence symmetry analysis of an index drug and a marker.
///
/// `index[i]` and `marker[i]` are the days of person `i`'s first use of each,
/// `None` for never. Only first uses in the period of `design` count, both in
/// the pairs and in the incidence behind the null-effect ratio. The method is
/// in the [module documentation](self).
///
/// # Errors
///
/// [`Error::Input`] when the columns are empty or differ in length, and
/// [`Error::Invalid`] when the period ends before it starts or the window is
/// below 1.
pub fn sequence_symmetry(
    index: &[Option<i64>],
    marker: &[Option<i64>],
    design: &Design,
    level: Level,
) -> Result<SequenceSymmetry, Error> {
    columns(&[("index", index.len()), ("marker", marker.len())])?;
    if design.last_day < design.first_day {
        return Err(invalid("design", "last_day must not be before first_day"));
    }
    if design.window < 1 {
        return Err(invalid("window", "must be at least 1"));
    }
    let in_period =
        |day: &Option<i64>| day.filter(|&d| design.first_day <= d && d <= design.last_day);

    let (mut index_first, mut marker_first, mut same_day, mut outside_window) = (0, 0, 0, 0);
    for (a, b) in index.iter().zip(marker) {
        if let (Some(a), Some(b)) = (in_period(a), in_period(b)) {
            let gap = i128::from(b) - i128::from(a);
            if gap == 0 {
                same_day += 1;
            } else if gap.abs() > i128::from(design.window) {
                outside_window += 1;
            } else if gap > 0 {
                index_first += 1;
            } else {
                marker_first += 1;
            }
        }
    }

    let mut markers: Vec<i64> = marker.iter().filter_map(in_period).collect();
    markers.sort_unstable();
    let count = |lo: i64, hi: i64| -> u128 {
        if hi < lo {
            return 0;
        }
        let from = markers.partition_point(|&d| d < lo);
        let to = markers.partition_point(|&d| d <= hi);
        (to - from) as u128
    };
    let (mut after_sum, mut both_sum) = (0_u128, 0_u128);
    for m in index.iter().filter_map(in_period) {
        let after = count(m + 1, m.saturating_add(design.window).min(design.last_day));
        let before = count(m.saturating_sub(design.window).max(design.first_day), m - 1);
        after_sum += after;
        both_sum += before + after;
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of persons, far below 2^53"
    )]
    let (probability_after, null_effect) = if both_sum == 0 {
        (None, None)
    } else {
        let p = after_sum as f64 / both_sum as f64;
        let nsr = (after_sum < both_sum).then(|| after_sum as f64 / (both_sum - after_sum) as f64);
        (Some(p), nsr)
    };

    #[expect(
        clippy::cast_precision_loss,
        reason = "counts of persons, far below 2^53"
    )]
    let (x1, x0) = (index_first as f64, marker_first as f64);
    let crude = rate_ratio_exact(
        &PersonTime2 {
            exposed_events: x1,
            exposed_time: 1.0,
            unexposed_events: x0,
            unexposed_time: 1.0,
        },
        level,
    )?;
    let adjusted = match (&crude, null_effect, probability_after) {
        (Some(c), Some(nsr), Some(p)) if nsr > 0.0 => Some(
            Estimate::point(c.estimate / nsr)
                .with_interval(interval(
                    c.lower().map(|l| l / nsr),
                    c.upper().map(|u| u / nsr),
                    level,
                ))
                .with_p_value(Some(binomial_two_sided(x1, x1 + x0, p))),
        ),
        _ => None,
    };
    Ok(SequenceSymmetry {
        index_first,
        marker_first,
        same_day,
        outside_window,
        crude,
        probability_after,
        null_effect,
        adjusted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_core::Classify;

    const D: Design = Design {
        first_day: 0,
        last_day: 99,
        window: 10,
    };

    #[test]
    fn a_hand_worked_population() {
        // Person 0: A on 5, B on 8 (A first). Person 1: B on 20, A on 25 (B
        // first). Person 2: both on 40. Person 3: A on 50, B on 70 (apart).
        // Person 4: A only on 60. Person 5: B only on 3. Person 6: A before
        // the period.
        let index = [
            Some(5),
            Some(25),
            Some(40),
            Some(50),
            Some(60),
            None,
            Some(-1),
        ];
        let marker = [
            Some(8),
            Some(20),
            Some(40),
            Some(70),
            None,
            Some(3),
            Some(9),
        ];
        let s = sequence_symmetry(&index, &marker, &D, Level::P95).unwrap();
        assert_eq!(
            (s.index_first, s.marker_first, s.same_day, s.outside_window),
            (1, 1, 1, 1)
        );
        assert_eq!(s.crude.as_ref().unwrap().estimate, 1.0);
        // B starts on 3, 8, 9, 20, 40 and 70. A starts on 5, 25, 40, 50, 60:
        // after(5) = {8, 9} and before(5) = {3}; after(25) = {}, before(25)
        // = {20}; around 40 nothing but 40 itself; after(50) = {},
        // before(50) = {40}; after(60) = {70}, before(60) = {}.
        assert_eq!(s.probability_after, Some(3.0 / 6.0));
        assert_eq!(s.null_effect, Some(1.0));
        assert_eq!(s.adjusted.unwrap().estimate, 1.0);
    }

    #[test]
    fn undefined_ratios_are_none() {
        let none = sequence_symmetry(&[Some(1)], &[None], &D, Level::P95).unwrap();
        assert_eq!(
            (none.crude, none.null_effect, none.adjusted),
            (None, None, None)
        );
        // Every pair has B after A: the crude ratio is infinite, and so is NSR.
        let all_after = sequence_symmetry(&[Some(1)], &[Some(4)], &D, Level::P95).unwrap();
        let crude = all_after.crude.unwrap();
        assert!(crude.estimate.is_infinite() && crude.upper().is_none());
        assert_eq!(all_after.probability_after, Some(1.0));
        assert_eq!((all_after.null_effect, all_after.adjusted), (None, None));
    }

    #[test]
    fn refusals() {
        let bad = |design: Design| {
            sequence_symmetry(&[Some(1)], &[Some(2)], &design, Level::P95)
                .unwrap_err()
                .code()
        };
        assert_eq!(bad(Design { window: 0, ..D }), "epi.invalid");
        assert_eq!(bad(Design { last_day: -1, ..D }), "epi.invalid");
        assert!(sequence_symmetry(&[Some(1)], &[], &D, Level::P95).is_err());
    }
}
