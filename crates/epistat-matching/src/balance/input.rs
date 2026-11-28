#![expect(
    deprecated,
    reason = "BalanceWeights is deprecated and works for one more release"
)]

use crate::Error;
use crate::matching::MatchingRecord;
use crate::matching::UnitWeightSet;
use crate::types::{Estimand, MatchOutcome, MatchedPair};
use std::collections::{HashMap, HashSet};

/// The weights a balance summary is computed on.
///
/// Each unit has a matching weight. A unit without one has weight zero, so it
/// is unmatched, and a unit with a positive one is matched. The statistics
/// after matching use the matching weights multiplied by the sampling weights
/// and the statistics before matching use the sampling weights alone, as
/// `summary()` of MatchIt does. Without sampling weights every unit has
/// sampling weight one.
///
/// The weights may come from any method: pair counts, subclassification, the
/// exact method, full matching, or none at all ([`BalanceWeights::unmatched`]).
#[derive(Debug, Clone)]
#[doc(hidden)]
#[deprecated(
    since = "0.3.0",
    note = "use Matched::balance, which reads the weights of the result; removed in 0.4.0"
)]
pub struct BalanceWeights {
    /// The estimand that chooses the standardiser of the differences: the
    /// cases' standard deviation for the ATT, the controls' for the ATC and
    /// the root mean of the two variances for the ATE and the ATM.
    pub estimand: Estimand,
    /// Matching weight of each unit, by group and identifier.
    pub matching: UnitWeightSet,
    /// Sampling weight of each unit by identifier. A unit without one has
    /// weight one. `None` when there are no sampling weights.
    pub sampling: Option<HashMap<String, f64>>,
    /// Identifiers of units discarded before matching, which the sample size
    /// table counts apart from the unmatched ones.
    pub discarded: HashSet<String>,
    /// Matched pairs, for the pair distances. Empty when the method does not
    /// pair units.
    pub pairs: Vec<MatchedPair>,
}

impl BalanceWeights {
    /// Weights from matching weights alone.
    #[must_use]
    pub fn new(estimand: Estimand, matching: UnitWeightSet) -> Self {
        Self {
            estimand,
            matching,
            sampling: None,
            discarded: HashSet::new(),
            pairs: Vec::new(),
        }
    }

    /// No matching: every unit has weight one, so the statistics after
    /// matching equal those before.
    #[must_use]
    pub fn unmatched<R: MatchingRecord>(cases: &[R], controls: &[R], estimand: Estimand) -> Self {
        let ones = |records: &[R]| {
            records
                .iter()
                .map(|record| (record.id().to_owned(), 1.0))
                .collect()
        };
        Self::new(
            estimand,
            UnitWeightSet {
                case: ones(cases),
                control: ones(controls),
            },
        )
    }

    /// The matching weights of a pair-based outcome for its realised estimand,
    /// with its pairs.
    ///
    /// The cases of a pair are its focal group, as the pair matchers form
    /// them, under the ATT and the ATC alike. The cases then weigh 1 and their
    /// standard deviation standardises the differences, which is the reading
    /// `estimand` gives the ATT, so an ATC outcome's weights carry
    /// [`Estimand::Att`].
    ///
    /// # Errors
    ///
    /// [`Error::UnsupportedEstimand`] when the realised estimand is not one a
    /// matcher targets.
    pub fn from_outcome(outcome: &MatchOutcome) -> Result<Self, Error> {
        let estimand = outcome.diagnostics.realized_estimand;
        let method = crate::MatchWeightMethod::for_estimand(estimand)?;
        let standardiser = match estimand {
            Estimand::Atc => Estimand::Att,
            other => other,
        };
        let mut weights = Self::new(standardiser, outcome.match_weights(method));
        weights.pairs.clone_from(&outcome.pairs);
        Ok(weights)
    }

    /// One weight per unit identifier, as subclassification and the exact method
    /// give them, split into the two groups. Units without a weight are
    /// unmatched.
    #[must_use]
    pub fn from_unit_weights<R: MatchingRecord>(
        cases: &[R],
        controls: &[R],
        weights: &HashMap<String, f64>,
        estimand: Estimand,
    ) -> Self {
        let pick = |records: &[R]| {
            records
                .iter()
                .filter_map(|record| {
                    weights
                        .get(record.id())
                        .map(|weight| (record.id().to_owned(), *weight))
                })
                .collect()
        };
        Self::new(
            estimand,
            UnitWeightSet {
                case: pick(cases),
                control: pick(controls),
            },
        )
    }

    /// Add sampling weights.
    #[must_use]
    pub fn with_sampling_weights(mut self, sampling: HashMap<String, f64>) -> Self {
        self.sampling = Some(sampling);
        self
    }

    /// Record the units discarded before matching.
    #[must_use]
    pub fn with_discarded(mut self, discarded: impl IntoIterator<Item = String>) -> Self {
        self.discarded = discarded.into_iter().collect();
        self
    }

    /// Give the matched pairs, for the pair distances.
    #[must_use]
    pub fn with_pairs(mut self, pairs: Vec<MatchedPair>) -> Self {
        self.pairs = pairs;
        self
    }

    /// Check that every weight is finite and not negative.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidWeight`] for the weight that is not, the one
    /// of the unit whose identifier sorts first when there are several.
    pub fn validate(&self) -> Result<(), Error> {
        crate::types::matched_estimand(self.estimand, "the balance statistics")?;
        let mut checks: Vec<(&String, f64)> = Vec::new();
        for group in [&self.matching.case, &self.matching.control] {
            checks.extend(group.iter().map(|(id, weight)| (id, *weight)));
        }
        if let Some(sampling) = &self.sampling {
            checks.extend(sampling.iter().map(|(id, weight)| (id, *weight)));
        }
        let mut bad: Vec<(&String, f64)> = checks
            .into_iter()
            .filter(|(_, weight)| !weight.is_finite() || *weight < 0.0)
            .collect();
        bad.sort_by(|left, right| left.0.cmp(right.0));
        match bad.first() {
            Some((id, weight)) => Err(Error::InvalidWeight {
                id: (*id).clone(),
                weight: *weight,
            }),
            None => Ok(()),
        }
    }
}
