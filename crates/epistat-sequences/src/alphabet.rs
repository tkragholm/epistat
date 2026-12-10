//! State labels and the ranks a [`SequenceSet`](crate::SequenceSet) holds.

#![expect(
    clippy::cast_possible_truncation,
    reason = "an alphabet holds at most 256 states, so a rank fits in u8"
)]

use epistat_core::InputError;

use crate::Error;
use crate::error::check_symbols;

/// The states a sequence can be in, by label, in rank order.
///
/// The rank of a state is its position here, the `u8` a
/// [`SequenceSet`](crate::SequenceSet) holds, so the alphabet turns labelled
/// courses into ranks and a fitted medoid back into labels, as the `alphabet`
/// and `labels` of TraMineR's `seqdef` do.
///
/// ```
/// use epistat_sequences::{Alphabet, SequenceSet};
///
/// let states = Alphabet::new(["employed", "unemployed", "education"])?;
/// let encoded = states.encode(&[
///     "education", "education", "employed",
///     "unemployed", "employed", "employed",
/// ])?;
/// assert_eq!(encoded, [2, 2, 0, 1, 0, 0]);
/// let set = SequenceSet::builder(&encoded).length(3).alphabet(states.len()).build()?;
/// assert_eq!(states.decode(set.at(1))?, ["unemployed", "employed", "employed"]);
/// # Ok::<(), epistat_sequences::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Alphabet {
    labels: Vec<String>,
}

impl Alphabet {
    /// The largest number of states, the ranks a `u8` holds.
    pub const MAX_STATES: usize = 256;

    /// The alphabet of `labels`, whose positions are the ranks.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] with `input.empty` for no label and `input.too_large`
    /// for more than [`MAX_STATES`](Self::MAX_STATES);
    /// [`Error::DuplicateState`] when a label occurs twice.
    pub fn new<I, S>(labels: I) -> Result<Self, Error>
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let labels: Vec<String> = labels.into_iter().map(Into::into).collect();
        if labels.is_empty() {
            return Err(InputError::Empty { what: "alphabet" }.into());
        }
        if labels.len() > Self::MAX_STATES {
            return Err(InputError::TooLarge {
                what: "alphabet",
                limit: Self::MAX_STATES as u64,
                found: labels.len() as u64,
            }
            .into());
        }
        for (at, label) in labels.iter().enumerate() {
            if labels[..at].contains(label) {
                return Err(Error::DuplicateState {
                    label: label.clone(),
                });
            }
        }
        Ok(Self { labels })
    }

    /// The number of states, at least one; the `alphabet` of a
    /// [`SequenceSet`](crate::SequenceSet) over these ranks.
    #[must_use]
    #[expect(
        clippy::len_without_is_empty,
        reason = "an alphabet has at least one state"
    )]
    pub fn len(&self) -> usize {
        self.labels.len()
    }

    /// The labels in rank order.
    #[must_use]
    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// The label of `rank`, `None` when the rank is not below
    /// [`len`](Self::len).
    #[must_use]
    pub fn label(&self, rank: u8) -> Option<&str> {
        self.labels.get(usize::from(rank)).map(String::as_str)
    }

    /// The rank of `label`, `None` when it is not a state of the alphabet.
    #[must_use]
    pub fn rank(&self, label: &str) -> Option<u8> {
        self.labels
            .iter()
            .position(|known| known == label)
            .map(|at| at as u8)
    }

    /// The ranks of `states`, one per state in the same order, ready for
    /// [`SequenceSet::builder`](crate::SequenceSet::builder).
    ///
    /// # Errors
    ///
    /// [`Error::UnknownState`] naming the first state that is not in the
    /// alphabet and its position.
    pub fn encode<S: AsRef<str>>(&self, states: &[S]) -> Result<Vec<u8>, Error> {
        states
            .iter()
            .enumerate()
            .map(|(row, state)| {
                let state = state.as_ref();
                self.rank(state).ok_or_else(|| Error::UnknownState {
                    label: state.to_owned(),
                    row,
                })
            })
            .collect()
    }

    /// The labels of the ranks of `sequence`.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] with `input.domain` for a rank not below
    /// [`len`](Self::len).
    pub fn decode(&self, sequence: &[u8]) -> Result<Vec<&str>, Error> {
        check_symbols("sequence", sequence, self.len())?;
        Ok(sequence
            .iter()
            .map(|&rank| self.labels[usize::from(rank)].as_str())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::Alphabet;
    use crate::Error;
    use epistat_core::Classify;
    use epistat_core::Concept;

    #[test]
    fn labels_round_trip_through_ranks() {
        let states = Alphabet::new(["a", "b", "c"]).unwrap();
        assert_eq!(states.len(), 3);
        assert_eq!(states.rank("c"), Some(2));
        assert_eq!(states.label(1), Some("b"));
        assert_eq!(states.label(3), None);
        let encoded = states.encode(&["c", "a", "b"]).unwrap();
        assert_eq!(states.decode(&encoded).unwrap(), ["c", "a", "b"]);
    }

    #[test]
    fn bad_alphabets_and_states_are_refused() {
        let code = |error: Error| error.code();
        assert_eq!(
            code(Alphabet::new(Vec::<String>::new()).unwrap_err()),
            Concept::Empty
        );
        assert_eq!(
            code(Alphabet::new((0..257).map(|i| i.to_string())).unwrap_err()),
            Concept::Domain
        );
        assert!(Alphabet::new((0..256).map(|i| i.to_string())).is_ok());
        assert_eq!(
            Alphabet::new(["a", "b", "a"]).unwrap_err(),
            Error::DuplicateState { label: "a".into() }
        );
        let states = Alphabet::new(["a", "b"]).unwrap();
        assert_eq!(
            states.encode(&["a", "x"]).unwrap_err(),
            Error::UnknownState {
                label: "x".into(),
                row: 1
            }
        );
        assert_eq!(code(states.decode(&[0, 2]).unwrap_err()), Concept::Domain);
    }
}
