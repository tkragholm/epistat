//! Stays of a multi-state process made into the data [`estimate`],
//! [`bootstrap`] and [`markov::test`] read.
//!
//! A register study often records a multi-state process as one row per person
//! and stay: the state occupied during the stay, the state entered at its end,
//! and the times it starts and stops. Such stays are not yet the checked
//! multi-state data of [`survcheck`](crate::survcheck::check): two patterns
//! that the stays contain are errors there, a return in another state after a
//! gap in follow-up (a jump) and a stay of zero length. [`Stays::data`] is the
//! named step that turns the stays into that data, and it repairs exactly
//! these two patterns.
//!
//! # Algorithm
//!
//! States are ranks into a state space of $S$ states, and a rank at or above
//! $S$ is outside the space. The data's states are the codes `1..=S`, so rank
//! $r$ is code $r + 1$, and a move to a state outside the space is censoring
//! (status 0). A stay that starts outside the space is not at risk and carries
//! no transition, so it is left out.
//!
//! The stays of a person are read in order of stop, then start, then input
//! position. Two repairs are made.
//!
//! * **A stay of zero length** is an instant: the person enters its state and
//!   leaves it at the same time, which happens when the state changes twice
//!   inside one step of a time grid. Its move is joined to the stay of
//!   positive length that ends at that instant in the state the instant
//!   starts in: that stay then ends in the state the instant leads to. An
//!   instant that ends in censoring changes nothing, and one that no stay
//!   leads into is left out, save for a person seen only at the first time of
//!   all, who belongs to the distribution the curve starts from. That instant
//!   becomes a stay that is censored halfway to the next time in the data,
//!   before any transition, so it is in no risk set. With stays $(0, 1]$ from `a` to `b` and $[1, 1]$
//!   from `b` to `c`, the data hold $(0, 1]$ from `a` to `c`.
//! * **A return in another state after a gap** is a delayed entry in the new
//!   state, not a transition. To the checked data it is a jump, so a row of
//!   weight 0 is put in the gap, in the state the person left in and ending
//!   in the state they return in. A row of weight 0 is in no risk set, no count
//!   of transitions and no initial distribution, and the Markov test leaves
//!   it out, so no estimate changes, and the person's rows then read as one
//!   consistent follow-up.
//!
//! A stay that starts when the stay before it ended, in another state, is a
//! teleport, and an overlap of two stays is an overlap. Neither is repaired:
//! the data keep them, and the check of the estimators refuses them.
//!
//! # Order of the rows
//!
//! The stays of positive length come first, in input order, and the rows put
//! in gaps after them, in order of person and time. Every sum the estimators
//! take over the rows therefore runs in the order of the input.
//!
//! # Weights
//!
//! Without weights and without a row in a gap the data have no weight column.
//! A row in a gap gives every other row weight 1, or its given weight.
//!
//! # Edge cases
//!
//! Columns of different lengths, a state space of 0 or of `u32::MAX` states or
//! more, a start or stop that is not finite, a stay that ends before it
//! starts, and a weight that is negative or not finite are refused. No stays
//! give empty data.
//!
//! [`estimate`]: super::estimate
//! [`bootstrap`]: super::bootstrap
//! [`markov::test`]: crate::markov::test

use crate::check::{check_lengths, refuse_non_finite};
use crate::error::{Error, Result};
use crate::surv::SurvBuf;

/// The stays of a multi-state process, one entry per stay.
///
/// `from` is the rank of the state occupied during the stay and `to` that of
/// the state entered at its end; a rank at or above the number of states is
/// outside the space. `weight` is 1 for every stay when absent. `cluster`,
/// when given, is the cluster of each stay for a bootstrap.
#[derive(Debug, Clone, Copy)]
pub struct Stays<'a> {
    /// A code per person.
    pub person: &'a [u32],
    /// The time the stay starts.
    pub start: &'a [f64],
    /// The time the stay stops.
    pub stop: &'a [f64],
    /// The rank of the state occupied during the stay.
    pub from: &'a [u32],
    /// The rank of the state entered at the stop.
    pub to: &'a [u32],
    /// A non-negative weight per stay.
    pub weight: Option<&'a [f64]>,
    /// A cluster code per stay.
    pub cluster: Option<&'a [u32]>,
}

/// The columns of the data as they are collected.
#[derive(Default)]
struct Columns {
    start: Vec<f64>,
    stop: Vec<f64>,
    status: Vec<i32>,
    istate: Vec<u32>,
    id: Vec<u32>,
    weight: Vec<f64>,
    cluster: Vec<u32>,
}

impl Columns {
    #[expect(clippy::too_many_arguments, reason = "one value per column of a row")]
    fn push(
        &mut self,
        start: f64,
        stop: f64,
        status: i32,
        istate: u32,
        id: u32,
        weight: f64,
        cluster: Option<u32>,
    ) {
        self.start.push(start);
        self.stop.push(stop);
        self.status.push(status);
        self.istate.push(istate);
        self.id.push(id);
        self.weight.push(weight);
        if let Some(cluster) = cluster {
            self.cluster.push(cluster);
        }
    }

    fn append(&mut self, other: Self) {
        self.start.extend(other.start);
        self.stop.extend(other.stop);
        self.status.extend(other.status);
        self.istate.extend(other.istate);
        self.id.extend(other.id);
        self.weight.extend(other.weight);
        self.cluster.extend(other.cluster);
    }
}

impl Stays<'_> {
    /// The data of the stays in a space of `states` states, with the
    /// instants joined and the gaps bridged as the module documentation
    /// describes. The data have a start, an id and a starting state for every
    /// row, a weight column when weights are given or a gap is bridged, and a
    /// cluster column when clusters are given.
    ///
    /// # Errors
    ///
    /// An input error when the columns differ in length, a start, stop or
    /// weight is not finite, or a weight is negative; an out-of-range error
    /// when `states` is 0 or at least `u32::MAX`; an order error when a stay
    /// ends before it starts.
    #[expect(
        clippy::float_cmp,
        reason = "a stay has zero length, or two stays meet, when the times are the same number"
    )]
    pub fn data(&self, states: usize) -> Result<SurvBuf> {
        let Self {
            person,
            start,
            stop,
            from,
            to,
            weight,
            cluster,
        } = *self;
        let n = person.len();
        check_lengths(&[
            ("person", n),
            ("start", start.len()),
            ("stop", stop.len()),
            ("from", from.len()),
            ("to", to.len()),
            ("weight", weight.map_or(n, <[f64]>::len)),
            ("cluster", cluster.map_or(n, <[u32]>::len)),
        ])?;
        let codes = u32::try_from(states)
            .ok()
            .filter(|&codes| codes > 0 && codes < u32::MAX)
            .ok_or_else(|| {
                Error::out_of_range(format!("a state space of {states} states is not supported"))
            })?;
        refuse_non_finite(start, "start")?;
        refuse_non_finite(stop, "stop")?;
        if let Some(weight) = weight {
            epistat_core::check::weights("weight", weight)?;
        }
        if let Some(row) = (0..n).find(|&row| stop[row] < start[row]) {
            return Err(Error::order(format!(
                "the stay of row {row} ends at {} before it starts at {}",
                stop[row], start[row]
            )));
        }

        // The status each stay ends with, before the instants are joined to
        // the stays before them.
        let mut ends_in: Vec<i32> = to
            .iter()
            .map(|&rank| {
                if rank < codes {
                    i32::try_from(rank + 1).unwrap_or(0)
                } else {
                    0
                }
            })
            .collect();
        let mut order: Vec<usize> = (0..n).filter(|&row| from[row] < codes).collect();
        order.sort_by(|&a, &b| {
            person[a]
                .cmp(&person[b])
                .then(stop[a].total_cmp(&stop[b]))
                .then(start[a].total_cmp(&start[b]))
                .then(a.cmp(&b))
        });

        let times = || start.iter().chain(stop).copied();
        let opening = times().fold(f64::INFINITY, f64::min);
        let next = times().filter(|&time| time > opening);
        let next = next.fold(f64::INFINITY, f64::min);
        let halfway = opening + (next - opening) / 2.0;
        // The stop of each stay in the data.
        let mut ends = stop.to_vec();

        let mut bridges = Columns::default();
        let mut kept = vec![false; n];
        let mut at = 0;
        while at < order.len() {
            let who = person[order[at]];
            let mut end = at;
            while end < order.len() && person[order[end]] == who {
                end += 1;
            }
            // The state the person's stays have led to, and the last stay of
            // positive length.
            let mut led_to: Option<u32> = None;
            let mut previous: Option<usize> = None;
            // A person seen at the first time of all and then not before a
            // gap, if at all.
            let mut at_opening = order[at..end].iter().filter(|&&row| start[row] == opening);
            if let Some(&row) = at_opening.next_back()
                && stop[row] == opening
                && ends_in[row] == 0
                && halfway.is_finite()
            {
                ends[row] = halfway;
            }
            for &row in &order[at..end] {
                if ends[row] == start[row] {
                    let into =
                        previous.filter(|&p| stop[p] == start[row] && led_to == Some(from[row]));
                    if let Some(p) = into
                        && ends_in[row] != 0
                    {
                        ends_in[p] = ends_in[row];
                        led_to = Some(to[row]);
                    }
                    continue;
                }
                if let (Some(state), Some(p)) = (led_to, previous)
                    && state != from[row]
                    && start[row] > ends[p]
                {
                    bridges.push(
                        ends[p],
                        start[row],
                        i32::try_from(from[row] + 1).unwrap_or(0),
                        state + 1,
                        who,
                        0.0,
                        cluster.map(|c| c[row]),
                    );
                }
                kept[row] = true;
                led_to = Some(if ends_in[row] == 0 {
                    from[row]
                } else {
                    to[row]
                });
                previous = Some(row);
            }
            at = end;
        }

        let mut rows = Columns::default();
        for row in (0..n).filter(|&row| kept[row]) {
            rows.push(
                start[row],
                ends[row],
                ends_in[row],
                from[row] + 1,
                person[row],
                weight.map_or(1.0, |w| w[row]),
                cluster.map(|c| c[row]),
            );
        }
        let any_bridge = !bridges.start.is_empty();
        rows.append(bridges);

        let mut builder = SurvBuf::builder(rows.stop, rows.status)
            .n_codes(codes)
            .entry(rows.start)
            .id(rows.id)
            .istate(rows.istate);
        if weight.is_some() || any_bridge {
            builder = builder.weights(rows.weight);
        }
        if cluster.is_some() {
            builder = builder.cluster(rows.cluster);
        }
        builder.build()
    }
}

#[cfg(test)]
mod tests {
    use super::Stays;
    use crate::markov::{MarkovOptions, test};
    use crate::multistate::{MultistateOptions, estimate};
    use epistat_core::{Bootstrap, Seed};

    fn stays<'a>(
        person: &'a [u32],
        start: &'a [f64],
        stop: &'a [f64],
        from: &'a [u32],
        to: &'a [u32],
    ) -> Stays<'a> {
        Stays {
            person,
            start,
            stop,
            from,
            to,
            weight: None,
            cluster: None,
        }
    }

    fn occupation(stays: &Stays<'_>, states: usize, times: &[f64], initial: &[f64]) -> Vec<f64> {
        let data = stays.data(states).unwrap();
        let fit = estimate(
            &data.as_data(),
            times,
            &MultistateOptions {
                rate_tolerance: Some(1e-9),
                initial: Some(initial.to_vec()),
                ..MultistateOptions::default()
            },
        )
        .unwrap();
        fit.probabilities
    }

    #[test]
    fn a_return_in_another_state_after_a_gap_is_a_delayed_entry() {
        // Person 0 leaves in state 0 at 1 and returns in state 1 at 2. Person 1
        // stays in state 0 throughout.
        let s = stays(
            &[0, 0, 1],
            &[0.0, 2.0, 0.0],
            &[1.0, 3.0, 3.0],
            &[0, 1, 0],
            &[2, 2, 2],
        );
        let data = s.data(2).unwrap();
        let view = data.as_data();
        assert_eq!(view.n_rows(), 4, "one row in the gap");
        assert_eq!(view.n_used(), 3, "of weight 0");
        let p = occupation(&s, 2, &[1.0, 3.0], &[1.0, 0.0]);
        // Nobody moves, so the curve stays at the initial distribution.
        assert_eq!(p, vec![1.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn an_instant_joins_its_move_to_the_stay_before_it() {
        // Person 0 moves 0 -> 1 at 1 and 1 -> 2 at the same instant; person 1
        // stays in 0.
        let s = stays(
            &[0, 0, 0, 1],
            &[0.0, 1.0, 1.0, 0.0],
            &[1.0, 1.0, 2.0, 2.0],
            &[0, 1, 2, 0],
            &[1, 2, 3, 3],
        );
        let data = s.data(3).unwrap();
        assert_eq!(data.as_data().n_rows(), 3, "the instant is joined");
        let p = occupation(&s, 3, &[1.0, 2.0], &[1.0, 0.0, 0.0]);
        // At 1 half the weight in state 0 moves, and it lands in state 2.
        assert_eq!(&p[..3], &[0.5, 0.0, 0.5]);
    }

    #[test]
    fn an_instant_that_ends_in_censoring_or_follows_nothing_is_dropped() {
        // Person 0's instant in state 1 at 1 is censored; person 1's instant at
        // 0 has no stay before it.
        let s = stays(
            &[0, 0, 1, 1],
            &[0.0, 1.0, 0.0, 0.0],
            &[1.0, 1.0, 0.0, 2.0],
            &[0, 1, 0, 0],
            &[1, 2, 1, 2],
        );
        let data = s.data(2).unwrap();
        let view = data.as_data();
        assert_eq!(view.n_rows(), 2);
        assert_eq!(view.followup().status(), &[2, 0]);
    }

    #[test]
    fn a_person_seen_only_at_the_first_time_is_in_the_distribution_there() {
        // Persons 0 and 1 are in state 0 at 0. Person 0 is not seen again
        // until 2, in state 1, and person 1 moves to state 1 at 1. Person 2
        // is in state 1 throughout.
        let s = stays(
            &[0, 0, 1, 1, 2],
            &[0.0, 2.0, 0.0, 1.0, 0.0],
            &[0.0, 3.0, 1.0, 3.0, 3.0],
            &[0, 1, 0, 1, 1],
            &[2, 2, 1, 2, 2],
        );
        let data = s.data(2).unwrap();
        let options = MultistateOptions {
            start_time: Some(0.0),
            ..MultistateOptions::default()
        };
        let fit = estimate(&data.as_data(), &[1.0, 3.0], &options).unwrap();
        assert!((fit.initial()[0] - 2.0 / 3.0).abs() < 1e-15);
        // Everyone at risk in state 0 at 1 moves, and person 0 is not.
        assert_eq!(fit.at_risk_by_state()[0].to_bits(), 1_f64.to_bits());
        assert_eq!(fit.probabilities(), [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn the_markov_test_reads_repaired_stays() {
        // Each person moves 0 -> 1 -> 2 with an instant in 1 for some, and one
        // person returns in state 1 after a gap.
        let mut person = Vec::new();
        let mut start = Vec::new();
        let mut stop = Vec::new();
        let mut from = Vec::new();
        let mut to = Vec::new();
        for p in 0..40_u32 {
            let t = 1.0 + f64::from(p % 7) * 0.5;
            let instant = p % 5 == 0;
            person.extend([p, p]);
            start.extend([0.0, t]);
            stop.extend([
                t,
                if instant {
                    t
                } else {
                    t + 1.0 + f64::from(p % 3)
                },
            ]);
            from.extend([0, 1]);
            to.extend([1, 2]);
            if p == 3 {
                person.push(p);
                start.push(20.0);
                stop.push(21.0);
                from.push(1);
                to.push(3);
            }
        }
        let s = stays(&person, &start, &stop, &from, &to);
        let data = s.data(3).unwrap();
        let out = test(
            &data.as_data(),
            &[1, 2],
            2,
            &[0.5, 1.5, 2.5],
            Bootstrap::new(20, Seed(3)),
            &MarkovOptions::default(),
        );
        assert!(out.is_ok(), "{out:?}");
    }

    #[test]
    fn refusals() {
        assert!(stays(&[0], &[1.0], &[0.5], &[0], &[2]).data(2).is_err());
        assert!(
            stays(&[0], &[0.0], &[f64::NAN], &[0], &[2])
                .data(2)
                .is_err()
        );
        assert!(stays(&[0], &[0.0], &[1.0], &[0], &[2]).data(0).is_err());
        assert!(stays(&[0, 1], &[0.0], &[1.0], &[0], &[2]).data(2).is_err());
        let weight = [-1.0];
        let s = Stays {
            weight: Some(&weight),
            ..stays(&[0], &[0.0], &[1.0], &[0], &[2])
        };
        assert!(s.data(2).is_err());
    }

    #[test]
    fn no_stays_give_empty_data() {
        let data = stays(&[], &[], &[], &[], &[]).data(2).unwrap();
        assert_eq!(data.as_data().n_rows(), 0);
    }
}
