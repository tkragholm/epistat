//! The stays of a table by column name, with the states as labels.

use std::collections::HashMap;

use epistat_core::role::{Role, Weights};
use epistat_core::{CodeOrder, Table};

use super::Stays;
use crate::error::{Error, Result};
use crate::surv::SurvBuf;

epistat_core::spec! {
    /// The columns of a table with one row per person and stay: the state
    /// occupied during the stay and the state entered at its end, as labels.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::multistate::StayColumns;
    ///
    /// let stays = Table::builder()
    ///     .col("id", &["a", "a", "b"][..])
    ///     .col("start", &[0.0, 2.0, 0.0])
    ///     .col("stop", &[2.0, 5.0, 4.0])
    ///     .col("from", &["school", "work", "school"][..])
    ///     .col("to", &["work", "end", "work"][..])
    ///     .build()?;
    /// let records = StayColumns::new("id", "start", "stop", "from", "to")
    ///     .censored("end")
    ///     .read(&stays)?;
    /// assert_eq!(records.states(), ["school", "work"]);
    /// assert_eq!(records.starters(0.0), [2, 0]);
    /// assert_eq!(records.times(), [2.0, 4.0, 5.0]);
    /// // Person a works from time 2 and is last seen at 5, and b is last seen
    /// // entering work at 4.
    /// assert_eq!(records.occupants(&records.times(), None), [1, 1, 0, 2, 0, 1]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct StayColumns {
        required {
            /// The column of the person.
            id / get_id: String as into, r _;
            /// The column of the time the stay starts.
            start / get_start: String as into, r _;
            /// The column of the time the stay stops.
            stop / get_stop: String as into, r _;
            /// The column of the state occupied during the stay.
            from / get_from: String as into, r _;
            /// The column of the state entered at the stop.
            to / get_to: String as into, r _;
        }
        optional {
            /// The states in the order of the results. A state of the data
            /// that is not among them is refused. Without any they are those
            /// of the data in the order of their labels.
            states / get_states: Vec<String> as list = Vec::new(), r _;
        }
        maybe {
            /// The label that stands for no state, as a null does.
            censored / get_censored: String as into, r _;
            /// The weights of the stays.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters of a bootstrap.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

/// The stays of a table, made by [`StayColumns`]: the states as ranks into
/// [`states`](Self::states), and a stay in no state as one rank more.
///
/// The counts are of whole people and unweighted, those of a stay with weight
/// 0 left out. A person occupies the state of a stay from after its start to
/// before its stop, and at its stop the state they enter.
#[derive(Clone, Debug, PartialEq)]
pub struct StayRecords {
    person: Vec<u32>,
    start: Vec<f64>,
    stop: Vec<f64>,
    from: Vec<u32>,
    to: Vec<u32>,
    weight: Option<Vec<f64>>,
    cluster: Option<Vec<u32>>,
    states: Vec<String>,
    /// The row of the first stay of each person, in the order of the persons.
    first: Vec<usize>,
}

impl StayColumns {
    /// The stays of `data`; the persons and the clusters are numbered in the
    /// order of their labels.
    ///
    /// # Errors
    ///
    /// The errors of the role readers for a column that is missing, of
    /// another kind or, the two states excepted, null; and an input error
    /// for a state that is not among [`states`](Self::states).
    pub fn read(&self, data: &Table<'_>) -> Result<StayRecords> {
        let numbers = |role, column: &str| -> Result<Vec<f64>> {
            Ok(Role::new(role, column).numeric(data)?.values().to_vec())
        };
        let codes = |role, column: &str| -> Result<Vec<u32>> {
            let coded = Role::new(role, column).code(data, CodeOrder::Natural)?;
            Ok(coded.codes().values().to_vec())
        };
        let labels = |role, column: &str| -> Result<(Vec<Option<u32>>, Vec<String>)> {
            let role = Role::new(role, column).keep_nulls();
            let state = role.code(data, CodeOrder::Text)?;
            let labels = (0_u32..).map_while(|rank| state.label(rank));
            let labels = labels.map(|label| label.to_string()).collect();
            Ok((state.codes().iter().collect(), labels))
        };
        let (from, from_labels) = labels("from", &self.from)?;
        let (to, to_labels) = labels("to", &self.to)?;
        let is_state = |label: &&String| self.censored.as_ref() != Some(*label);
        let observed = from_labels.iter().chain(&to_labels).filter(is_state);
        let mut states = self.states.clone();
        if states.is_empty() {
            states = observed.cloned().collect();
            states.sort_unstable();
            states.dedup();
        } else if let Some(other) = observed.into_iter().find(|state| !states.contains(state)) {
            return Err(Error::out_of_range(format!(
                "the data have the state {other}, which is not among the states given; leaving \
                 its stays out would rescale every probability"
            )));
        }
        let outside = u32::try_from(states.len()).unwrap_or(u32::MAX);
        let ranks = |codes: Vec<Option<u32>>, labels: &[String]| -> Vec<u32> {
            let rank_of = |label: &String| {
                let at = states.iter().position(|state| state == label);
                at.map_or(outside, |at| u32::try_from(at).unwrap_or(outside))
            };
            let rank: Vec<u32> = labels
                .iter()
                .map(|label| {
                    if is_state(&label) {
                        rank_of(label)
                    } else {
                        outside
                    }
                })
                .collect();
            let rank = |code: Option<u32>| code.map_or(outside, |code| rank[code as usize]);
            codes.into_iter().map(rank).collect()
        };
        let person = codes("id", &self.id)?;
        let start = numbers("start", &self.start)?;
        let mut order: Vec<usize> = (0..person.len()).collect();
        order.sort_by(|&a, &b| {
            let earlier = start[a].total_cmp(&start[b]);
            person[a].cmp(&person[b]).then(earlier)
        });
        order.dedup_by_key(|row| person[*row]);
        let weight = self.weights.as_ref().map(|weights| weights.read(data));
        Ok(StayRecords {
            stop: numbers("stop", &self.stop)?,
            from: ranks(from, &from_labels),
            to: ranks(to, &to_labels),
            weight: weight.transpose()?.map(|weight| weight.values().to_vec()),
            cluster: self
                .cluster
                .as_ref()
                .map(|cluster| codes("cluster", cluster))
                .transpose()?,
            person,
            start,
            states,
            first: order,
        })
    }
}

impl StayRecords {
    /// The states, in the order of the results.
    #[must_use]
    pub fn states(&self) -> &[String] {
        &self.states
    }

    /// The rank of the state `label`, one less than its status code in
    /// [`data`](Self::data).
    #[must_use]
    pub fn rank(&self, label: &str) -> Option<u32> {
        let at = self.states.iter().position(|state| state == label)?;
        u32::try_from(at).ok()
    }

    /// The stays as columns of ranks.
    #[must_use]
    pub fn stays(&self) -> Stays<'_> {
        Stays {
            person: &self.person,
            start: &self.start,
            stop: &self.stop,
            from: &self.from,
            to: &self.to,
            weight: self.weight.as_deref(),
            cluster: self.cluster.as_deref(),
        }
    }

    /// The checked data of the stays; see [`Stays::data`].
    ///
    /// # Errors
    ///
    /// Those of [`Stays::data`].
    pub fn data(&self) -> Result<SurvBuf> {
        self.stays().data(self.states.len())
    }

    /// The distinct times a stay stops at, ascending.
    #[must_use]
    pub fn times(&self) -> Vec<f64> {
        let mut times = self.stop.clone();
        times.sort_by(f64::total_cmp);
        times.dedup_by(|a, b| a.total_cmp(b).is_eq());
        times
    }

    fn weight(&self, row: usize) -> f64 {
        self.weight.as_ref().map_or(1.0, |weight| weight[row])
    }

    /// The rank of the state of `row`, `None` outside the states.
    fn within(&self, rank: u32) -> Option<usize> {
        let rank = rank as usize;
        (rank < self.states.len()).then_some(rank)
    }

    /// The people under observation in each state at `time`, where a curve
    /// that starts then begins. A stay that starts at `time` counts only when
    /// no stay starts before it.
    #[must_use]
    pub fn starters(&self, time: f64) -> Vec<usize> {
        let mut people = vec![0; self.states.len()];
        let earliest = self.start.iter().copied().fold(f64::INFINITY, f64::min);
        for row in 0..self.start.len() {
            if let Some(state) = self.within(self.from[row])
                && self.weight(row) > 0.0
                && super::covers(self.start[row], self.stop[row], time, earliest)
            {
                people[state] += 1;
            }
        }
        people
    }

    /// The people in each state at each of `times`, ascending: `S` counts per
    /// time, those first seen or censored at a time among them. A person who
    /// enters the state `absorbing` at the end of their last stay is counted
    /// there at every later time.
    #[must_use]
    pub fn occupants(&self, times: &[f64], absorbing: Option<&str>) -> Vec<usize> {
        let width = self.states.len();
        // The people who enter and leave each state from one time to the next.
        let mut entered = vec![0_usize; (times.len() + 1) * width];
        let mut left = entered.clone();
        self.each_presence(times, absorbing, |_, state, from, until| {
            entered[from * width + state] += 1;
            left[until * width + state] += 1;
        });
        let mut now = vec![0_usize; width];
        let mut counts = Vec::with_capacity(times.len() * width);
        for time in 0..times.len() {
            for (state, now) in now.iter_mut().enumerate() {
                *now = *now + entered[time * width + state] - left[time * width + state];
                counts.push(*now);
            }
        }
        counts
    }

    /// The people who have been in each state, when first seen or at one of
    /// `times`, ascending, before each of `horizons`: `S` counts per horizon.
    /// `absorbing` is as in [`occupants`](Self::occupants).
    #[must_use]
    pub fn ever(&self, times: &[f64], absorbing: Option<&str>, horizons: &[f64]) -> Vec<usize> {
        // The first place a person is in a state: 0 before the first time, one
        // more than the position of a time.
        let mut earliest: HashMap<(u32, usize), usize> = HashMap::new();
        let mut seen = |person: u32, state: usize, place: usize| {
            let first = earliest.entry((person, state)).or_insert(place);
            *first = (*first).min(place);
        };
        for &row in &self.first {
            if let Some(state) = self.within(self.from[row])
                && self.weight(row) > 0.0
            {
                let place = times.partition_point(|&time| time <= self.start[row]);
                seen(self.person[row], state, place);
            }
        }
        self.each_presence(times, absorbing, |person, state, from, _| {
            seen(person, state, from + 1);
        });
        let width = self.states.len();
        let mut counts = vec![0; horizons.len() * width];
        for (at, &horizon) in horizons.iter().enumerate() {
            let places = times.partition_point(|&time| time < horizon);
            #[expect(clippy::iter_over_hash_type, reason = "the counts are integers")]
            for (&(_, state), &place) in &earliest {
                counts[at * width + state] += usize::from(place <= places);
            }
        }
        counts
    }

    /// Calls `each` with the person, the state and the positions in `times`,
    /// from the first to one past the last, of every presence in a state.
    fn each_presence(
        &self,
        times: &[f64],
        absorbing: Option<&str>,
        mut each: impl FnMut(u32, usize, usize, usize),
    ) {
        let mut last: Vec<Option<usize>> = vec![None; self.first.len()];
        let mut order: Vec<usize> = (0..self.stop.len())
            .filter(|&row| self.weight(row) > 0.0)
            .collect();
        order.sort_by(|&a, &b| {
            let person = self.person[a].cmp(&self.person[b]);
            person
                .then(self.start[a].total_cmp(&self.start[b]))
                .then(self.stop[a].total_cmp(&self.stop[b]))
        });
        for (at, &row) in order.iter().enumerate() {
            let (person, stop) = (self.person[row], self.stop[row]);
            let occupied = self.within(self.from[row]);
            let from = times.partition_point(|&time| time < self.start[row]);
            let until = times.partition_point(|&time| time < stop);
            if let Some(state) = occupied
                && from < until
            {
                each(person, state, from, until);
            }
            // At its stop the person is where the next stay starts, if that
            // is then, else in the state entered, or still in this one when
            // none is.
            let goes_on = order
                .get(at + 1)
                .is_some_and(|&next| self.person[next] == person && self.start[next] <= stop);
            if !goes_on
                && let Some(state) = self.within(self.to[row]).or(occupied)
                && let Ok(at) = times.binary_search_by(|time| time.total_cmp(&stop))
            {
                each(person, state, at, at + 1);
            }
            let newest = last[person as usize].get_or_insert(row);
            if self.stop[*newest] < stop {
                *newest = row;
            }
        }
        let Some(absorbing) = absorbing.and_then(|label| self.rank(label)) else {
            return;
        };
        for row in last.into_iter().flatten() {
            let after = times.partition_point(|&time| time <= self.stop[row]);
            if self.to[row] == absorbing && after < times.len() {
                each(self.person[row], absorbing as usize, after, times.len());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> Table<'static> {
        // Person a: school (0, 2], work (2, 5], dead at 5. Person b: school
        // (1, 3], then lost. Person c, of weight 0, is not counted.
        Table::builder()
            .col("id", ["b", "a", "a", "c"].map(str::to_owned).to_vec())
            .col("start", vec![1.0, 2.0, 0.0, 0.0])
            .col("stop", vec![3.0, 5.0, 2.0, 6.0])
            .col(
                "from",
                ["school", "work", "school", "work"]
                    .map(str::to_owned)
                    .to_vec(),
            )
            .col(
                "to",
                ["lost", "dead", "work", "lost"].map(str::to_owned).to_vec(),
            )
            .col("w", vec![0.5, 1.5, 1.5, 0.0])
            .col("family", ["y", "x", "x", "x"].map(str::to_owned).to_vec())
            .build()
            .unwrap()
    }

    fn columns() -> StayColumns {
        StayColumns::new("id", "start", "stop", "from", "to")
            .censored("lost")
            .states(["school", "work", "dead"])
            .weights(Weights::sampling("w"))
            .cluster("family")
    }

    #[test]
    fn people_are_counted_in_the_state_they_are_in() {
        let records = columns().read(&table()).unwrap();
        // Person b is not there from 0, and person a works at 3.
        assert_eq!(records.starters(0.0), [1, 0, 0]);
        assert_eq!(records.starters(2.0), [2, 0, 0]);
        assert_eq!(records.starters(3.0), [1, 1, 0]);
        let times = records.times();
        assert_eq!(times, [2.0, 3.0, 5.0, 6.0]);
        assert_eq!(
            records.occupants(&times, Some("dead")),
            [1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 1],
            "person b is at school when lost at 3"
        );
        assert_eq!(
            records.occupants(&times, None)[9..],
            [0, 0, 0],
            "without an absorbing state nobody stays"
        );
        // Before 2 only the origin counts, before 5 work too.
        assert_eq!(
            records.ever(&times, Some("dead"), &[2.0, 5.0, 9.0]),
            [2, 0, 0, 2, 1, 0, 2, 1, 1]
        );
    }

    /// Person a is seen at school at 0 and not again until 2, when they work
    /// and are lost. Person b is at school until 2 and then works until 3.
    #[test]
    fn a_person_seen_at_one_time_only_is_counted_then() {
        let stays = Table::builder()
            .col("id", ["a", "a", "b", "b"].map(str::to_owned).to_vec())
            .col("start", vec![0.0, 2.0, 0.0, 2.0])
            .col("stop", vec![0.0, 2.0, 2.0, 3.0])
            .col(
                "from",
                ["school", "work", "school", "work"]
                    .map(str::to_owned)
                    .to_vec(),
            )
            .col(
                "to",
                ["lost", "lost", "work", "lost"].map(str::to_owned).to_vec(),
            )
            .build()
            .unwrap();
        let columns = StayColumns::new("id", "start", "stop", "from", "to")
            .censored("lost")
            .states(["school", "work"]);
        let records = columns.read(&stays).unwrap();
        assert_eq!(records.starters(0.0), [2, 0]);
        assert_eq!(
            records.occupants(&[0.0, 1.0, 2.0, 3.0], None),
            [2, 0, 1, 0, 0, 2, 0, 1]
        );
    }

    #[test]
    fn the_ranks_follow_the_states_and_the_data_their_codes() {
        let records = columns().read(&table()).unwrap();
        assert_eq!(records.stays().person, [1, 0, 0, 2]);
        assert_eq!(records.stays().from, [0, 1, 0, 1]);
        assert_eq!(records.stays().to, [3, 2, 1, 3]);
        assert_eq!(records.stays().cluster, Some(&[1, 0, 0, 0][..]));
        assert_eq!(records.rank("dead"), Some(2));
        assert_eq!(records.data().unwrap().as_data().n_rows(), 4);
    }

    #[test]
    fn no_stays_have_no_people_and_no_times() {
        let records = columns().read(&table().select(&[]).unwrap()).unwrap();
        assert_eq!(records.times(), [] as [f64; 0]);
        assert_eq!(records.starters(0.0), [0, 0, 0]);
        assert_eq!(records.occupants(&[], Some("dead")), [] as [usize; 0]);
    }

    #[test]
    fn a_state_that_was_not_declared_is_refused() {
        let error = columns().states(["school", "work"]).read(&table());
        assert!(error.unwrap_err().to_string().contains("dead"));
        let free = StayColumns::new("id", "start", "stop", "from", "to").read(&table());
        assert_eq!(free.unwrap().states(), ["dead", "lost", "school", "work"]);
    }
}
