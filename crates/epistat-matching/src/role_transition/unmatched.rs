//! Why the case loop left a case without controls, read off the counts it
//! keeps of the case's pool. Nothing here draws or reorders: the counts are
//! those the diagnostics add up.

use crate::matched::Unmatched;
use crate::types::{ConstraintReason, DistanceCaliperReason, ExclusionReason};

/// The records other than the case in its stratum, of those in its birth
/// window, and of those at risk on its index date.
#[derive(Clone, Copy)]
pub(super) struct Stages {
    pub(super) in_stratum: usize,
    pub(super) in_window: usize,
    pub(super) at_risk: usize,
}

/// The records of a case's stratum and window other than the case itself,
/// counted by the first rule that refused each.
#[derive(Default)]
pub(super) struct PoolCounts {
    /// Of another stratum.
    stratum: usize,
    /// Born outside the birth window.
    window: usize,
    /// Not at risk on the index date: outside the policy's risk set, dead,
    /// not resident or outside common support.
    not_at_risk: usize,
    /// Already drawn.
    drawn: usize,
    /// Beyond a distance caliper.
    distance: usize,
    /// Refused by any other constraint, by reason.
    refused: Vec<(ConstraintReason, usize)>,
}

impl PoolCounts {
    /// Counts `count` records excluded for `reason`. Reasons that refuse a
    /// whole job are not counted per record.
    pub(super) fn add(&mut self, reason: &ExclusionReason, count: usize) {
        match reason {
            ExclusionReason::AdditionalFilter => self.not_at_risk += count,
            ExclusionReason::Constraint(reason) => self.add_constraint(reason, count),
            ExclusionReason::DistanceCaliper(DistanceCaliperReason::Date) => self.window += count,
            ExclusionReason::DistanceCaliper(_) => self.distance += count,
            _ => {}
        }
    }

    /// Counts `count` records not at risk.
    pub(super) const fn add_not_at_risk(&mut self, count: usize) {
        self.not_at_risk += count;
    }

    /// Counts `count` records refused by a constraint for `reason`. The case
    /// refused as itself is not one of the others.
    pub(super) fn add_constraint(&mut self, reason: &ConstraintReason, count: usize) {
        match reason {
            ConstraintReason::StrataMismatch | ConstraintReason::GenderMismatch => {
                self.stratum += count;
            }
            ConstraintReason::DateWindowExceeded => self.window += count,
            ConstraintReason::NotAliveAtIndex | ConstraintReason::NotResidentAtIndex => {
                self.not_at_risk += count;
            }
            ConstraintReason::ReplacementDisallowed => self.drawn += count,
            ConstraintReason::NoSelfMatch => {}
            other => match self.refused.iter_mut().find(|(seen, _)| seen == other) {
                Some((_, total)) => *total += count,
                None => self.refused.push((other.clone(), count)),
            },
        }
    }

    /// Takes the case itself out of the records not at risk, where the case
    /// loop counted it.
    pub(super) const fn without_case_itself(&mut self) {
        self.not_at_risk = self.not_at_risk.saturating_sub(1);
    }

    fn total(&self) -> usize {
        self.stratum
            + self.window
            + self.not_at_risk
            + self.drawn
            + self.distance
            + self.refused.iter().map(|&(_, count)| count).sum::<usize>()
    }

    /// The reason a case with `eligible` controls got none. With some
    /// eligible, there were fewer than the lowest tier. With none, the reason
    /// is the first stage that refused every other record: the stratum, the
    /// birth window, the risk set; past those, the rule that refused most of
    /// the records at risk (drawn first, then a distance caliper, then the
    /// constraints in the order met, on a tie). `others_in_stratum` is asked
    /// only when the window held no record but the case.
    pub(super) fn reason(
        self,
        eligible: usize,
        others_in_stratum: impl FnOnce() -> usize,
    ) -> Unmatched {
        if eligible > 0 {
            return Unmatched::BelowRatio {
                available: u32::try_from(eligible).unwrap_or(u32::MAX),
            };
        }
        let others = self.total();
        if others == 0 {
            return if others_in_stratum() == 0 {
                Unmatched::NoCandidateInStratum
            } else {
                Unmatched::NoCandidateInBirthWindow
            };
        }
        if self.stratum == others {
            return Unmatched::NoCandidateInStratum;
        }
        if self.stratum + self.window == others {
            return Unmatched::NoCandidateInBirthWindow;
        }
        if self.stratum + self.window + self.not_at_risk == others {
            return Unmatched::NoneAtRisk;
        }
        self.most()
    }

    /// The reason a case with `eligible` controls got none, where the
    /// records of its stratum, window and risk set were counted apart
    /// (`stages`) and these counts are of the records at risk alone. A
    /// record at risk that is dead or not resident counts as not at risk.
    pub(super) fn reason_by_stages(self, eligible: usize, stages: Stages) -> Unmatched {
        if eligible > 0 {
            return self.reason(eligible, || 0);
        }
        if stages.in_stratum == 0 {
            Unmatched::NoCandidateInStratum
        } else if stages.in_window == 0 {
            Unmatched::NoCandidateInBirthWindow
        } else if stages.at_risk == 0 || self.not_at_risk == self.total() {
            Unmatched::NoneAtRisk
        } else {
            self.most()
        }
    }

    /// The rule that refused most records: drawn first, then a distance
    /// caliper, then the constraints in the order met, on a tie.
    fn most(self) -> Unmatched {
        let mut reason = Unmatched::UsedUp;
        let mut most = self.drawn;
        if self.distance > most {
            reason = Unmatched::BeyondCaliper;
            most = self.distance;
        }
        for (refused, count) in self.refused {
            if count > most {
                reason = Unmatched::Refused(refused);
                most = count;
            }
        }
        reason
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(reasons: &[(ExclusionReason, usize)]) -> PoolCounts {
        let mut counts = PoolCounts::default();
        for (reason, count) in reasons {
            counts.add(reason, *count);
        }
        counts
    }

    fn constraint(reason: ConstraintReason) -> ExclusionReason {
        ExclusionReason::Constraint(reason)
    }

    #[test]
    fn some_eligible_controls_are_below_the_ratio() {
        assert_eq!(
            PoolCounts::default().reason(2, || 0),
            Unmatched::BelowRatio { available: 2 }
        );
    }

    #[test]
    fn an_empty_window_is_told_from_an_empty_stratum() {
        assert_eq!(
            PoolCounts::default().reason(0, || 0),
            Unmatched::NoCandidateInStratum
        );
        assert_eq!(
            PoolCounts::default().reason(0, || 3),
            Unmatched::NoCandidateInBirthWindow
        );
    }

    #[test]
    fn the_first_stage_that_refuses_every_record_is_the_reason() {
        let stratum = counts(&[(constraint(ConstraintReason::StrataMismatch), 4)]);
        assert_eq!(stratum.reason(0, || 0), Unmatched::NoCandidateInStratum);
        let window = counts(&[
            (constraint(ConstraintReason::StrataMismatch), 4),
            (constraint(ConstraintReason::DateWindowExceeded), 2),
        ]);
        assert_eq!(window.reason(0, || 0), Unmatched::NoCandidateInBirthWindow);
        let at_risk = counts(&[
            (ExclusionReason::AdditionalFilter, 3),
            (constraint(ConstraintReason::NotAliveAtIndex), 1),
            (constraint(ConstraintReason::NoSelfMatch), 1),
        ]);
        assert_eq!(at_risk.reason(0, || 0), Unmatched::NoneAtRisk);
    }

    #[test]
    fn past_the_risk_set_the_rule_that_refused_most_is_the_reason() {
        let caliper = counts(&[
            (ExclusionReason::AdditionalFilter, 5),
            (constraint(ConstraintReason::ReplacementDisallowed), 1),
            (constraint(ConstraintReason::CaliperExceeded), 2),
        ]);
        assert_eq!(
            caliper.reason(0, || 0),
            Unmatched::Refused(ConstraintReason::CaliperExceeded)
        );
        let used = counts(&[
            (constraint(ConstraintReason::ReplacementDisallowed), 2),
            (constraint(ConstraintReason::CaliperExceeded), 2),
        ]);
        assert_eq!(used.reason(0, || 0), Unmatched::UsedUp);
        let distance = counts(&[(
            ExclusionReason::DistanceCaliper(DistanceCaliperReason::PropensityScore),
            1,
        )]);
        assert_eq!(distance.reason(0, || 0), Unmatched::BeyondCaliper);
    }

    #[test]
    fn counted_stages_decide_before_the_counts() {
        let stages = |in_stratum, in_window, at_risk| Stages {
            in_stratum,
            in_window,
            at_risk,
        };
        let not_at_risk = || counts(&[(ExclusionReason::AdditionalFilter, 4)]);
        assert_eq!(
            not_at_risk().reason_by_stages(0, stages(0, 0, 0)),
            Unmatched::NoCandidateInStratum
        );
        assert_eq!(
            not_at_risk().reason_by_stages(0, stages(2, 0, 0)),
            Unmatched::NoCandidateInBirthWindow
        );
        assert_eq!(
            not_at_risk().reason_by_stages(0, stages(2, 2, 0)),
            Unmatched::NoneAtRisk
        );
        let drawn = counts(&[(constraint(ConstraintReason::ReplacementDisallowed), 1)]);
        assert_eq!(
            drawn.reason_by_stages(0, stages(2, 2, 1)),
            Unmatched::UsedUp
        );
        assert_eq!(
            PoolCounts::default().reason_by_stages(3, stages(3, 3, 3)),
            Unmatched::BelowRatio { available: 3 }
        );
    }

    #[test]
    fn the_case_itself_is_not_one_of_the_others() {
        let mut alone = counts(&[(ExclusionReason::AdditionalFilter, 1)]);
        alone.without_case_itself();
        assert_eq!(alone.reason(0, || 0), Unmatched::NoCandidateInStratum);
    }
}
