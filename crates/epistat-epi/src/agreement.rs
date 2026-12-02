//! The agreement of a classification with a reference: sensitivity,
//! specificity, predictive values and Cohen's kappa of a 2 x 2 table.
//!
//! # Formulas
//!
//! With `tp` true positives, `fn` false negatives, `fp` false positives and
//! `tn` true negatives against the reference, and `n` their sum,
//!
//! ```text
//! sensitivity                = tp / (tp + fn)
//! specificity                = tn / (tn + fp)
//! positive predictive value  = tp / (tp + fp)
//! negative predictive value  = tn / (tn + fn)
//! kappa                      = (p_o - p_e) / (1 - p_e),
//! p_o = (tp + tn) / n,   p_e = ((tp + fn)(tp + fp) + (fn + tn)(fp + tn)) / n^2
//! ```
//!
//! Kappa is Cohen's \[1\]: the agreement beyond what the two margins give by
//! chance, as a share of the most there could be.
//!
//! # Edge cases
//!
//! A proportion is `None` when its denominator is zero. Kappa is `None` for an
//! empty table and for a table in which the reference has one class only;
//! with both classes present `p_e` is below 1. With one reference class the formula gives exactly 0
//! whatever the classification does, which is the absence of a measurement
//! rather than poor agreement, as in a stratum in which everyone is a
//! reference case. Kappa depends on the prevalence of the reference class, so
//! high agreement can go with a low kappa \[2\].
//!
//! The cells are `f64`, so a table may be weighted or the sum of resampled
//! clusters. For counts below `2^26` the sums and products are exact, and
//! every result is the correctly rounded quotient of exact integers.
//!
//! # References
//!
//! 1. Cohen J. A coefficient of agreement for nominal scales. Educational and
//!    Psychological Measurement 1960;20:37-46.
//! 2. Feinstein AR, Cicchetti DV. High agreement but low kappa: I. The
//!    problems of two paradoxes. J Clin Epidemiol 1990;43:543-549.

/// A 2 x 2 table of a classification against a reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Classification {
    /// Positive in the classification and the reference.
    pub true_positives: f64,
    /// Negative in the classification, positive in the reference.
    pub false_negatives: f64,
    /// Positive in the classification, negative in the reference.
    pub false_positives: f64,
    /// Negative in the classification and the reference.
    pub true_negatives: f64,
}

/// `numerator / denominator`, `None` when the denominator is zero.
fn proportion(numerator: f64, denominator: f64) -> Option<f64> {
    (denominator != 0.0).then(|| numerator / denominator)
}

impl Classification {
    /// The table of `true_positives`, `false_negatives`, `false_positives`
    /// and `true_negatives`, in that order.
    #[must_use]
    pub const fn new(
        true_positives: f64,
        false_negatives: f64,
        false_positives: f64,
        true_negatives: f64,
    ) -> Self {
        Self {
            true_positives,
            false_negatives,
            false_positives,
            true_negatives,
        }
    }

    /// `tp / (tp + fn)`, `None` without a reference positive.
    #[must_use]
    pub fn sensitivity(&self) -> Option<f64> {
        proportion(
            self.true_positives,
            self.true_positives + self.false_negatives,
        )
    }

    /// `tn / (tn + fp)`, `None` without a reference negative.
    #[must_use]
    pub fn specificity(&self) -> Option<f64> {
        proportion(
            self.true_negatives,
            self.true_negatives + self.false_positives,
        )
    }

    /// `tp / (tp + fp)`, `None` without a positive classification.
    #[must_use]
    pub fn positive_predictive_value(&self) -> Option<f64> {
        proportion(
            self.true_positives,
            self.true_positives + self.false_positives,
        )
    }

    /// `tn / (tn + fn)`, `None` without a negative classification.
    #[must_use]
    pub fn negative_predictive_value(&self) -> Option<f64> {
        proportion(
            self.true_negatives,
            self.true_negatives + self.false_negatives,
        )
    }

    /// Cohen's kappa, `None` for an empty table or a reference with one
    /// class.
    #[must_use]
    pub fn cohens_kappa(&self) -> Option<f64> {
        let (tp, fn_, fp, tn) = (
            self.true_positives,
            self.false_negatives,
            self.false_positives,
            self.true_negatives,
        );
        let n = tp + fn_ + fp + tn;
        if n == 0.0 || tp + fn_ == 0.0 || fp + tn == 0.0 {
            return None;
        }
        let observed = (tp + tn) / n;
        let expected = ((tp + fn_) * (tp + fp) + (fn_ + tn) * (fp + tn)) / (n * n);
        Some((observed - expected) / (1.0 - expected))
    }
}

#[cfg(test)]
mod tests {
    use super::Classification;

    /// Cohen's example of two raters, written as a classification and a
    /// reference: 45 and 15 agreements, 25 and 15 disagreements, so p_o =
    /// 0.6, p_e = 0.54 and kappa = 0.06 / 0.46.
    #[test]
    fn kappa_of_a_worked_table() {
        let table = Classification::new(45.0, 15.0, 25.0, 15.0);
        assert_eq!(table.cohens_kappa(), Some((0.6 - 0.54) / (1.0 - 0.54)));
        assert_eq!(table.sensitivity(), Some(0.75));
        assert_eq!(table.specificity(), Some(15.0 / 40.0));
        assert_eq!(table.positive_predictive_value(), Some(45.0 / 70.0));
        assert_eq!(table.negative_predictive_value(), Some(0.5));
    }

    #[test]
    fn perfect_agreement_is_one() {
        let table = Classification::new(10.0, 0.0, 0.0, 30.0);
        assert_eq!(table.cohens_kappa(), Some(1.0));
    }

    /// One reference class leaves kappa undefined where the formula would
    /// give 0 whatever the classification does.
    #[test]
    fn one_reference_class_or_an_empty_table_is_undefined() {
        assert_eq!(Classification::new(8.0, 2.0, 0.0, 0.0).cohens_kappa(), None);
        assert_eq!(Classification::new(0.0, 0.0, 3.0, 7.0).cohens_kappa(), None);
        assert_eq!(Classification::new(0.0, 0.0, 0.0, 0.0).cohens_kappa(), None);
        let empty = Classification::new(0.0, 0.0, 0.0, 0.0);
        assert_eq!(empty.sensitivity(), None);
        assert_eq!(empty.specificity(), None);
        assert_eq!(empty.positive_predictive_value(), None);
        assert_eq!(empty.negative_predictive_value(), None);
    }
}
