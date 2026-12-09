//! The rows that the models of the per-protocol weights are fitted on, as
//! `TrialEmulation` chooses them.

use epistat_core::Panel;

use crate::check::check_lengths;
use crate::error::Result;

pub(crate) mod engine;
pub(crate) use engine::*;


/// The rows of the models of the switch weights, from [`protocol_rows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProtocolRows {
    pub(crate) fitted: Vec<bool>,
    pub(crate) previous: Vec<bool>,
}

impl ProtocolRows {
    /// Whether each row is one the models are fitted on, for
    /// [`WeightRows::fitted`](super::WeightRows::fitted).
    #[must_use]
    pub fn fitted(&self) -> &[bool] {
        &self.fitted
    }

    /// The treatment of the row before, as `TrialEmulation`'s `am_1`: `false`
    /// in the first row of a person from which the person is followed (the
    /// first eligible row) and in the rows before it, the treatment of the row
    /// before otherwise. It is the `previous` of
    /// [`PersonPeriod`](super::PersonPeriod) that reproduces `TrialEmulation`.
    #[must_use]
    pub fn previous(&self) -> &[bool] {
        &self.previous
    }
}


/// The state machine of `censor_func` over the used rows `first..=last` of one
/// person.
fn follow(panel: &ProtocolPanel<'_>, first: usize, last: usize, fitted: &mut [bool]) {
    let (mut started0, mut started1, mut stop0, mut stop1) = (false, false, false, false);
    for i in first..=last {
        let a = panel.treatment[i];
        let eligible = panel.eligible[i];
        let switch = i > first && panel.treatment[i - 1] != a;
        if stop0 || stop1 {
            (started0, started1, stop0, stop1) = (false, false, false, false);
        }
        if !started0 && !started1 && eligible {
            if a {
                started1 = true;
            } else {
                started0 = true;
            }
        }
        let (mut e0, mut e1) = if started0 && !stop0 {
            (true, false)
        } else if started1 && !stop1 {
            (false, true)
        } else {
            (false, false)
        };
        if switch {
            if eligible {
                if a {
                    (started1, stop1, started0, stop0) = (true, false, false, false);
                    e1 = true;
                } else {
                    (started0, stop0, started1, stop1) = (true, false, false, false);
                    e0 = true;
                }
            } else {
                stop0 = started0;
                stop1 = started1;
            }
        }
        fitted[i] = e0 || e1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(treatment: &[u8], eligible: &[u8], outcome: &[u8]) -> ProtocolRows {
        let n = treatment.len();
        let id = vec![7; n];
        let period: Vec<i64> = (0..i64::try_from(n).expect("small")).collect();
        let t: Vec<bool> = treatment.iter().map(|&v| v == 1).collect();
        let e: Vec<bool> = eligible.iter().map(|&v| v == 1).collect();
        let o: Vec<bool> = outcome.iter().map(|&v| v == 1).collect();
        protocol_rows(&ProtocolPanel {
            panel: Panel::new(&id, &period).expect("sorted"),
            treatment: &t,
            eligible: &e,
            outcome: &o,
        })
        .expect("valid")
    }

    fn mask(r: &ProtocolRows) -> Vec<u8> {
        r.fitted.iter().map(|&f| u8::from(f)).collect()
    }

    #[test]
    fn a_stop_after_starting_ends_the_rows_until_the_next_eligible_row() {
        // Eligible while never treated: start in period 2, stop in period 4.
        let r = rows(
            &[0, 0, 1, 1, 0, 0, 1],
            &[1, 1, 1, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(mask(&r), vec![1, 1, 1, 1, 1, 0, 0]);
        assert_eq!(
            r.previous,
            vec![false, false, false, true, true, false, false]
        );
    }

    #[test]
    fn rows_before_eligibility_and_after_the_outcome_are_left_out() {
        let r = rows(&[1, 0, 0, 0, 0], &[0, 1, 1, 1, 1], &[0, 0, 1, 0, 0]);
        assert_eq!(mask(&r), vec![0, 1, 1, 0, 0]);
        // The first eligible row has no previous treatment, as in TrialEmulation.
        assert_eq!(r.previous, vec![false, false, false, false, false]);
    }

    #[test]
    fn an_eligible_row_starts_a_regime_again() {
        // Always eligible: every switch starts a new regime.
        let r = rows(&[0, 1, 0, 1], &[1, 1, 1, 1], &[0, 0, 0, 0]);
        assert_eq!(mask(&r), vec![1, 1, 1, 1]);
        // Eligible again after a stop: the row after the stop is left out, the
        // eligible row after it starts again.
        let r = rows(&[0, 1, 1, 0], &[1, 0, 0, 1], &[0, 0, 0, 0]);
        assert_eq!(mask(&r), vec![1, 1, 0, 1]);
    }

    #[test]
    fn columns_of_another_length_than_the_panel_are_errors() {
        let id = [1, 1];
        let period = [0, 1];
        let b = [false, false];
        assert!(
            protocol_rows(&ProtocolPanel {
                panel: Panel::new(&id, &period).expect("sorted"),
                treatment: &b[..1],
                eligible: &b,
                outcome: &b,
            })
            .is_err()
        );
    }
}
