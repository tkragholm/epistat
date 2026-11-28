//! Bridges between [`Matched`] and the engine's [`MatchOutcome`], so that
//! code built on `MatchJob` can move to the door one call at a time.

use std::fmt::Display;

use super::Matched;
use crate::Error;
use crate::types::{MatchOutcome, MatchedPair};

/// The label of `row` as text, or the error when `labels` is too short.
fn text<L: Display>(labels: &[L], row: u32) -> Result<String, Error> {
    labels
        .get(row as usize)
        .map(ToString::to_string)
        .ok_or(Error::TooFewLabels {
            row,
            labels: labels.len(),
        })
}

impl Matched {
    /// The engine's outcome of pass `pass`, from 0, as `MatchJob::run`
    /// returns it: its pairs in the order drawn, with the ids from `labels`,
    /// its counts and its diagnostics. `None` for a pass that did not run.
    ///
    /// # Errors
    ///
    /// [`Error::TooFewLabels`] when `labels` has no label for a row.
    pub fn to_outcome<L: Display>(
        &self,
        pass: usize,
        labels: &[L],
    ) -> Result<Option<MatchOutcome>, Error> {
        let Some(Some(outcome)) = self.engine.get(pass) else {
            return Ok(None);
        };
        let mut outcome = outcome.clone();
        for set in self.sets().filter(|set| usize::from(set.pass) == pass) {
            let focal = text(labels, set.focal)?;
            for &control in set.controls {
                outcome
                    .pairs
                    .push(MatchedPair::new(focal.clone(), text(labels, control)?));
            }
        }
        Ok(Some(outcome))
    }
}
