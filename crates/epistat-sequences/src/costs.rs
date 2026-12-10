//! The costs a distance carries: derived from the data of each fit, or given.

#![expect(
    clippy::cast_possible_truncation,
    reason = "costs are narrowed to the single precision of the optimal-matching triangle"
)]

use epistat_core::InputError;

use crate::Error;
use crate::error::length;
use crate::positionwise::SequenceSet;
use crate::validation::{indel_for, substitution_costs};

/// Where a distance's costs come from.
///
/// A fit that derives its costs derives them from the sequences and weights it
/// fits, so each null replicate and each refit has its own. Given costs are
/// the same in every fit.
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Costs<T> {
    /// From the weights of the sequences each fit uses: the transition costs
    /// of [`transition_costs`](crate::transition_costs) for dynamic Hamming
    /// distance, and [`OmCosts::trate`] for optimal matching.
    #[default]
    Derived,
    /// These costs, in every fit.
    Given(T),
}

/// The two costs of [`OmCosts::constant`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConstantCosts {
    /// The cost of substituting one state for another, TraMineR's `cval`.
    pub substitution: f64,
    /// The cost of inserting or deleting one state, TraMineR's `indel`.
    pub indel: f64,
}

/// The substitution and indel costs of optimal matching.
///
/// `substitution` is the dense `alphabet * alphabet` matrix, row-major, with
/// a zero diagonal; `indel` is the cost of inserting or deleting one state.
/// The costs are held in `f64` and narrowed once, to the nearest `f32`, where
/// the distances are computed, because the triangle of distances is single
/// precision. Distances therefore agree with TraMineR's `seqdist` in double
/// precision to about `1e-6` relative.
///
/// ```
/// use epistat_sequences::{ConstantCosts, OmCosts};
///
/// // TraMineR's sm = "CONSTANT" with indel 1: substitution costs 2.
/// let costs = OmCosts::constant(3, ConstantCosts { substitution: 2.0, indel: 1.0 })?;
/// assert_eq!(costs.substitution()[1], 2.0);
/// assert_eq!(costs.substitution()[4], 0.0);
/// assert_eq!(costs.indel(), 1.0);
/// # Ok::<(), epistat_sequences::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(try_from = "OmCostsForm"))]
pub struct OmCosts {
    substitution: Vec<f64>,
    alphabet: usize,
    indel: f64,
}

/// The fields of [`OmCosts`] as they are deserialised, checked by
/// [`OmCosts::new`].
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct OmCostsForm {
    substitution: Vec<f64>,
    alphabet: usize,
    indel: f64,
}

#[cfg(feature = "serde")]
impl TryFrom<OmCostsForm> for OmCosts {
    type Error = Error;

    fn try_from(form: OmCostsForm) -> Result<Self, Error> {
        Self::new(form.substitution, form.alphabet, form.indel)
    }
}

impl OmCosts {
    /// Costs from a substitution matrix over `alphabet` states and an indel
    /// cost.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] with `input.length` when `substitution` is not
    /// `alphabet * alphabet` values, `input.not_finite` for a cost that is
    /// not finite, and `input.domain` for a negative substitution cost, a
    /// nonzero diagonal, an indel cost that is not above 0, or an empty
    /// alphabet.
    pub fn new(substitution: Vec<f64>, alphabet: usize, indel: f64) -> Result<Self, Error> {
        if alphabet == 0 {
            return Err(crate::error::positive("alphabet").into());
        }
        length("substitution", alphabet * alphabet, substitution.len())?;
        for (row, &cost) in substitution.iter().enumerate() {
            if !cost.is_finite() {
                return Err(InputError::NotFinite {
                    what: "substitution",
                    row,
                    column: None,
                }
                .into());
            }
            let diagonal = row / alphabet == row % alphabet;
            if cost < 0.0 || (diagonal && cost != 0.0) {
                return Err(InputError::Domain {
                    what: "substitution",
                    value: cost,
                    domain: if diagonal {
                        "0 on the diagonal"
                    } else {
                        "[0, inf)"
                    },
                    row: Some(row),
                }
                .into());
            }
        }
        if !indel.is_finite() || indel <= 0.0 {
            return Err(InputError::Domain {
                what: "indel",
                value: indel,
                domain: "(0, inf)",
                row: None,
            }
            .into());
        }
        Ok(Self {
            substitution,
            alphabet,
            indel,
        })
    }

    /// One substitution cost for every pair of different states, TraMineR's
    /// `sm = "CONSTANT"`.
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    pub fn constant(alphabet: usize, costs: ConstantCosts) -> Result<Self, Error> {
        let ConstantCosts {
            substitution,
            indel,
        } = costs;
        let matrix = (0..alphabet * alphabet)
            .map(|at| {
                if at / alphabet == at % alphabet {
                    0.0
                } else {
                    substitution
                }
            })
            .collect();
        Self::new(matrix, alphabet, indel)
    }

    /// Substitution costs from the weighted transition rates pooled over every
    /// step of `set`, TraMineR's `sm = "TRATE"`, and the indel cost half the
    /// largest of them, or 1 without one: [`substitution_costs`] and
    /// [`indel_for`].
    ///
    /// ```
    /// use epistat_sequences::{OmCosts, SequenceSet};
    ///
    /// // State 0 always becomes 1, so that pair costs 2 - 1 = 1.
    /// let encoded = [0, 1, 0, 1, 2, 2];
    /// let set = SequenceSet::builder(&encoded).length(2).alphabet(3).build()?;
    /// let costs = OmCosts::trate(&set, &[1.0, 2.0, 1.0])?;
    /// assert_eq!(costs.substitution()[1], 1.0);
    /// assert_eq!(costs.indel(), 1.0);
    /// # Ok::<(), epistat_sequences::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when there is not one weight per sequence or a weight
    /// is negative or not finite.
    pub fn trate(set: &SequenceSet<'_>, weights: &[f64]) -> Result<Self, Error> {
        let substitution = substitution_costs(
            (0..set.count).map(|index| set.at(index)),
            weights,
            set.alphabet,
        )?;
        let indel = indel_for(&substitution, set.alphabet)?;
        Ok(Self {
            substitution,
            alphabet: set.alphabet,
            indel,
        })
    }

    /// The substitution matrix, `alphabet * alphabet` values, row-major.
    #[must_use]
    pub fn substitution(&self) -> &[f64] {
        &self.substitution
    }

    /// The number of states the matrix covers.
    #[must_use]
    pub const fn alphabet(&self) -> usize {
        self.alphabet
    }

    /// The cost of inserting or deleting one state.
    #[must_use]
    pub const fn indel(&self) -> f64 {
        self.indel
    }

    /// The costs narrowed to the nearest `f32`, as the triangle holds them.
    pub(crate) fn narrowed(&self) -> (Vec<f32>, f32) {
        let substitution = self.substitution.iter().map(|&cost| cost as f32).collect();
        (substitution, self.indel as f32)
    }

    /// The same costs over the states `kept`, in that order, which re-ranks
    /// them as a set reduced to the states it holds.
    pub(crate) fn restricted(&self, kept: &[u8]) -> Self {
        let size = kept.len();
        let mut substitution = Vec::with_capacity(size * size);
        for &first in kept {
            for &second in kept {
                substitution.push(
                    self.substitution[usize::from(first) * self.alphabet + usize::from(second)],
                );
            }
        }
        Self {
            substitution,
            alphabet: size,
            indel: self.indel,
        }
    }
}

/// A dense `length * alphabet * alphabet` table of position-wise costs,
/// finite and not negative, or the error of the first entry that is not.
pub(crate) fn check_position_costs(
    table: &[f64],
    length_of_set: usize,
    alphabet: usize,
) -> Result<(), Error> {
    length("costs", length_of_set * alphabet * alphabet, table.len())?;
    crate::error::weights("costs", table)
}

/// The position-wise table `table` over the states `kept`, in that order, for
/// sequences of `length_of_set` positions over `alphabet` states.
pub(crate) fn restrict_position_costs(
    table: &[f64],
    length_of_set: usize,
    alphabet: usize,
    kept: &[u8],
) -> Vec<f64> {
    let size = kept.len();
    let mut restricted = Vec::with_capacity(length_of_set * size * size);
    for position in 0..length_of_set {
        for &first in kept {
            for &second in kept {
                restricted.push(
                    table[(position * alphabet + usize::from(first)) * alphabet
                        + usize::from(second)],
                );
            }
        }
    }
    restricted
}

#[cfg(test)]
mod tests {
    use super::{OmCosts, restrict_position_costs};
    use crate::SequenceSet;
    use crate::validation::{indel_for, substitution_costs};

    #[test]
    fn trate_is_the_pooled_substitution_costs_and_their_indel() {
        let encoded: Vec<u8> = (0..40u8).map(|i| (i / 3 + i % 2) % 3).collect();
        let set = SequenceSet::builder(&encoded)
            .length(4)
            .alphabet(3)
            .build()
            .unwrap();
        let weights: Vec<f64> = (0..10).map(|i| 1.0 + f64::from(i)).collect();
        let costs = OmCosts::trate(&set, &weights).unwrap();
        let substitution = substitution_costs(encoded.chunks(4), &weights, 3).unwrap();
        assert_eq!(costs.substitution(), substitution.as_slice());
        assert_eq!(
            costs.indel().to_bits(),
            indel_for(&substitution, 3).unwrap().to_bits()
        );
    }

    #[test]
    fn bad_costs_are_refused() {
        assert!(OmCosts::new(vec![0.0, 1.0, 1.0], 2, 1.0).is_err());
        assert!(OmCosts::new(vec![0.0, -1.0, 1.0, 0.0], 2, 1.0).is_err());
        assert!(OmCosts::new(vec![1.0, 1.0, 1.0, 0.0], 2, 1.0).is_err());
        assert!(OmCosts::new(vec![0.0, f64::NAN, 1.0, 0.0], 2, 1.0).is_err());
        assert!(OmCosts::new(vec![0.0, 1.0, 1.0, 0.0], 2, 0.0).is_err());
        assert!(OmCosts::new(Vec::new(), 0, 1.0).is_err());
        assert!(OmCosts::new(vec![0.0, 1.0, 1.0, 0.0], 2, 0.5).is_ok());
    }

    #[test]
    fn restriction_keeps_the_costs_of_the_states_kept() {
        let costs =
            OmCosts::new(vec![0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 2.0, 3.0, 0.0], 3, 1.5).unwrap();
        let kept = costs.restricted(&[0, 2]);
        assert_eq!(kept.substitution(), [0.0, 2.0, 2.0, 0.0]);
        assert_eq!((kept.alphabet(), kept.indel()), (2, 1.5));
        let table: Vec<f64> = (0..18).map(f64::from).collect();
        assert_eq!(
            restrict_position_costs(&table, 2, 3, &[1, 2]),
            [4.0, 5.0, 7.0, 8.0, 13.0, 14.0, 16.0, 17.0]
        );
    }
}
