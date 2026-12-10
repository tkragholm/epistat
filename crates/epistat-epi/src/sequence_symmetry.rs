//! Prescription sequence symmetry analysis: the crude and the adjusted
//! sequence ratio of an index drug and a marker of an adverse event.
//!
//! Among the persons who start both an index drug A and a marker B, a drug
//! taken for the event or the event itself, within $d$ days of each other, the
//! order of the two starts is symmetric when A does not cause B. An excess of
//! persons who start A first is a signal that A causes the event \[1\]. The
//! design compares each person with themselves, so confounders that do not
//! change over the window cancel. It needs the day of each person's first
//! use of each drug in a study period, as a prescription register gives it.
//!
//! # The crude sequence ratio
//!
//! With $n_{AB}$ the persons who start A first and $n_{BA}$ those who start B
//! first, both starts in the study period and at most $d$ days apart, the
//! crude sequence ratio is
//!
//! $$
//! \mathrm{CSR} = n_{AB} / n_{BA}.
//! $$
//!
//! Persons who start both on the same day carry no order and are counted
//! apart. Given $n = n_{AB} + n_{BA}$, $n_{AB}$ is binomial with probability
//! $p = \mathrm{CSR} / (1 + \mathrm{CSR})$, so the exact interval is the
//! Clopper-Pearson interval of $p$ mapped by $p / (1 - p)$, and the p-value
//! that of the exact test of $p = 1/2$. This is
//! [`crate::rates::rate_ratio_exact`] with equal person-times.
//!
//! # The null-effect and the adjusted sequence ratio
//!
//! A trend in the incidence of either drug makes the order asymmetric without
//! any effect: when B is prescribed more often each year, B tends to come
//! after A. The null-effect sequence ratio is the ratio expected from the
//! incidence of the two drugs in the whole population of incident users,
//! with no association \[1, 2\]. With $I_m$ the persons whose first use of A is
//! on day $m$ of the study period $[\text{first}, \text{last}]$, and $M_n$
//! those whose first use of B is on day $n$,
//!
//! $$
//! \begin{aligned}
//! \text{after}(m) &= \sum_{n = m + 1}^{\min(m + d,\thinspace \text{last})} M_n, \qquad
//! \text{before}(m) = \sum_{n = \max(m - d,\thinspace \text{first})}^{m - 1} M_n, \cr
//! P_a &= \frac{\sum_m I_m \thinspace \text{after}(m)}{\sum_m I_m \bigl(\text{before}(m) + \text{after}(m)\bigr)}, \cr
//! \mathrm{NSR} &= P_a / (1 - P_a), \qquad \mathrm{ASR} = \mathrm{CSR} / \mathrm{NSR}.
//! \end{aligned}
//! $$
//!
//! $P_a$ is the probability that a person who starts A starts B after it,
//! given that they start B within $d$ days on another day, if the starts of B
//! followed the population's incidence \[2, 3\]. The window $d$ in the sums is
//! that of the restriction on the pairs, which is the form of Tsiropoulos et
//! al. \[2\]; Hallas \[1\] used the whole period. Same-day starts are left out
//! of the sums as they are left out of the counts. The sums are of integers
//! and are exact, so $\mathrm{NSR}$ is the ratio of two integers, rounded once.
//!
//! The interval of the adjusted ratio is that of the crude ratio divided by
//! $\mathrm{NSR}$, which is treated as known, as it is in the literature \[3\].
//! Its p-value is that of the exact binomial test of $p = P_a$, the test of
//! $\mathrm{ASR} = 1$ on the same scale as the interval.
//!
//! # Undefined values
//!
//! The crude ratio is `None` without an ordered pair. With no person who
//! starts B first it is infinite and its interval has no upper limit, as
//! `poisson.test` reports it. $\mathrm{NSR}$ is `None` when no incident A user has an
//! incident B start within the window on another day, or when every such
//! start comes after A, and the adjusted ratio is `None` when $\mathrm{NSR}$
//! or the crude ratio is, or $\mathrm{NSR}$ is 0.
//!
//! # Algorithm
//!
//! With $D$ days in the period, the incident B starts are counted by day and
//! the counts cumulated, so that $\text{after}(m)$ and $\text{before}(m)$ are
//! each the difference of two of them, and the cost is $O(n + D)$ for $n$
//! persons. The
//! integer sums do not depend on how the counts are found. When the period is
//! longer than four days a person, the days of the B starts are sorted
//! instead and each count is between two binary searches,
//! $O\bigl((a + b) \log b\bigr)$ for $a$ and $b$ incident users, whatever the
//! length of the period.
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

use crate::error::{Error, columns, defined, invalid};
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
    /// $P_a$, the probability of the marker after the index drug under no
    /// association, or `None` when no pair is possible.
    pub probability_after: Option<f64>,
    /// The null-effect sequence ratio $P_a / (1 - P_a)$.
    pub null_effect: Option<f64>,
    /// The adjusted sequence ratio $\mathrm{CSR} / \mathrm{NSR}$, with the
    /// crude interval divided by $\mathrm{NSR}$ and the p-value of the exact
    /// test of $P_a$.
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

    let markers = MarkerDays::new(marker, design, index.len());
    let (mut after_sum, mut both_sum) = (0_u128, 0_u128);
    for m in index.iter().filter_map(in_period) {
        let after = markers.count(m + 1, m.saturating_add(design.window).min(design.last_day));
        let before = markers.count(m.saturating_sub(design.window).max(design.first_day), m - 1);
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
    let crude = defined(rate_ratio_exact(
        &PersonTime2 {
            exposed_events: x1,
            exposed_time: 1.0,
            unexposed_events: x0,
            unexposed_time: 1.0,
        },
        level,
    ))?;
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

/// The days of the incident marker starts, for counts of the starts in a
/// range of days of the period.
enum MarkerDays {
    /// `cumulative[k]` is the number of starts before day `first_day + k`.
    Cumulative {
        first_day: i64,
        cumulative: Vec<u64>,
    },
    /// The days of the starts, sorted.
    Sorted(Vec<i64>),
}

impl MarkerDays {
    /// Cumulative counts by day when the period is at most [`DAYS_PER_PERSON`]
    /// days a person long, the sorted days otherwise.
    fn new(marker: &[Option<i64>], design: &Design, persons: usize) -> Self {
        let in_period =
            |day: &Option<i64>| day.filter(|&d| design.first_day <= d && d <= design.last_day);
        let days = i128::from(design.last_day) - i128::from(design.first_day) + 1;
        let persons = i128::try_from(persons).unwrap_or(i128::MAX);
        if days <= DAYS_PER_PERSON.saturating_mul(persons) {
            #[expect(
                clippy::cast_sign_loss,
                reason = "the number of days is bounded by a multiple of the persons"
            )]
            let mut cumulative = vec![0_u64; days as usize + 1];
            for d in marker.iter().filter_map(in_period) {
                #[expect(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "a day of the period, so an offset below the number of days"
                )]
                let k = (d - design.first_day) as usize;
                cumulative[k + 1] += 1;
            }
            for k in 1..cumulative.len() {
                cumulative[k] += cumulative[k - 1];
            }
            Self::Cumulative {
                first_day: design.first_day,
                cumulative,
            }
        } else {
            let mut sorted: Vec<i64> = marker.iter().filter_map(in_period).collect();
            sorted.sort_unstable();
            Self::Sorted(sorted)
        }
    }

    /// The number of starts on the days `lo` to `hi`, both in the period,
    /// or 0 when `hi < lo`.
    fn count(&self, lo: i64, hi: i64) -> u128 {
        if hi < lo {
            return 0;
        }
        match self {
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "days of the period, so offsets within the counts"
            )]
            Self::Cumulative {
                first_day,
                cumulative,
            } => u128::from(
                cumulative[(hi - first_day) as usize + 1] - cumulative[(lo - first_day) as usize],
            ),
            Self::Sorted(days) => {
                let from = days.partition_point(|&d| d < lo);
                let to = days.partition_point(|&d| d <= hi);
                (to - from) as u128
            }
        }
    }
}

/// The longest period, in days a person, for which the marker starts are
/// counted by day rather than sorted: the counts then take at most this many
/// eight-byte words a person.
const DAYS_PER_PERSON: i128 = 4;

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
    fn counts_by_day_agree_with_the_sorted_days() {
        let mut state = 3_u64;
        let mut below = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % m).cast_signed()
        };
        for _ in 0..200 {
            let n = usize::try_from(below(40)).expect("a small count");
            let marker: Vec<Option<i64>> = (0..n)
                .map(|_| (below(4) != 0).then(|| below(120) - 10))
                .collect();
            let design = Design {
                first_day: below(20),
                last_day: 60 + below(40),
                window: 1 + below(30),
            };
            let by_day = MarkerDays::new(&marker, &design, usize::MAX);
            let sorted = MarkerDays::new(&marker, &design, 0);
            assert!(matches!(by_day, MarkerDays::Cumulative { .. }));
            assert!(matches!(sorted, MarkerDays::Sorted(_)));
            for lo in design.first_day..=design.last_day {
                for hi in lo - 1..=design.last_day {
                    assert_eq!(by_day.count(lo, hi), sorted.count(lo, hi));
                }
            }
        }
    }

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
        assert_eq!(
            bad(Design { window: 0, ..D }),
            epistat_core::Concept::Domain
        );
        assert_eq!(
            bad(Design { last_day: -1, ..D }),
            epistat_core::Concept::Domain
        );
        assert!(sequence_symmetry(&[Some(1)], &[], &D, Level::P95).is_err());
    }
}
