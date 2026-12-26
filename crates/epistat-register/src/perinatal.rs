//! Bands of perinatal measures: gestational age, birth weight, parity,
//! maternal age and the five-minute Apgar score, and whether a birth is
//! multiple.
//!
//! Each band set is data, [`Bands`], so that a pipeline can build the same
//! classification in its own engine, with [`Bands::band`] as the rule to test
//! it against. The cut points are the conventional ones: preterm birth before
//! 37 completed weeks, very preterm before 32 and post-term from 42 \[1\];
//! low birth weight below 2,500 g, very low below 1,500 g and macrosomia from
//! 4,000 g \[1\]; and the Apgar bands 0 to 3, 4 to 6 and 7 to 10 \[2\].
//!
//! # References
//!
//! 1. World Health Organization. International Statistical Classification of
//!    Diseases and Related Health Problems, 10th revision. Volume 2, section
//!    5.7, definitions for perinatal statistics.
//! 2. American Academy of Pediatrics Committee on Fetus and Newborn, American
//!    College of Obstetricians and Gynecologists Committee on Obstetric
//!    Practice. The Apgar score. Pediatrics. 2015;136(4):819-22.
//! 3. Bliddal M, Broe A, Pottegård A, Olsen J, Langhoff-Roos J. The Danish
//!    Medical Birth Register. Eur J Epidemiol. 2018;33(1):27-36.

/// A measure divided into labelled bands by cut points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bands {
    /// The lowest valid value. A lower value has no band.
    pub minimum: i64,
    /// The highest valid value, if there is one. A higher value has no band.
    pub maximum: Option<i64>,
    /// The cut points, increasing. A value below the first cut point has the
    /// first label, a value below the second the second, and so on; a value
    /// from the last cut point on has the last label.
    pub cuts: &'static [i64],
    /// One label per band, one more than there are cut points.
    pub labels: &'static [&'static str],
}

impl Bands {
    /// The band of a value, or `None` for a missing or invalid value.
    #[must_use]
    pub fn band(&self, value: Option<i64>) -> Option<&'static str> {
        let value = value?;
        if value < self.minimum || self.maximum.is_some_and(|max| value > max) {
            return None;
        }
        let band = self.cuts.iter().take_while(|&&cut| value >= cut).count();
        Some(self.labels[band])
    }
}

/// Gestational age in completed days: below 32 weeks, 32 to 36, 37 to 41,
/// and 42 or more. Zero days or fewer is invalid.
pub const GESTATIONAL_AGE_DAYS: Bands = Bands {
    minimum: 1,
    maximum: None,
    cuts: &[224, 259, 294],
    labels: &["lt_32w", "32_36w", "37_41w", "42w_plus"],
};

/// Birth weight in grams: below 1,500, 1,500 to 2,499, 2,500 to 3,999, and
/// 4,000 or more. Zero grams or less is invalid.
pub const BIRTH_WEIGHT_GRAMS: Bands = Bands {
    minimum: 1,
    maximum: None,
    cuts: &[1500, 2500, 4000],
    labels: &["lt_1500g", "1500_2499g", "2500_3999g", "4000_plus_g"],
};

/// Parity, the number of earlier births: 0, 1, 2, 3, and 4 or more.
pub const PARITY: Bands = Bands {
    minimum: 0,
    maximum: None,
    cuts: &[1, 2, 3, 4],
    labels: &["0", "1", "2", "3", "4_plus"],
};

/// What a register counts as the parity of a birth.
///
/// Registers differ by one for the same birth. The Danish Medical Birth
/// Register's `PARITET` counts the mother's deliveries with this one, so a
/// first delivery is 1 \[3\], while a count of earlier births, or the order of
/// [`delivery_order`](crate::pedigree::delivery_order), is 0 for it. A study
/// that joins such sources puts them on one scale first.
///
/// ```
/// use epistat_register::perinatal::ParityCount;
///
/// // One second delivery, from two registers.
/// assert_eq!(ParityCount::WithThisDelivery.with_this_delivery(2), Some(2));
/// assert_eq!(ParityCount::EarlierOnly.with_this_delivery(1), Some(2));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParityCount {
    /// The mother's deliveries up to and including this one.
    WithThisDelivery,
    /// What came before this delivery.
    EarlierOnly,
}

impl ParityCount {
    /// `count` as the number of deliveries including this one, `None` for a
    /// negative count, which is no parity.
    #[must_use]
    pub const fn with_this_delivery(self, count: i64) -> Option<i64> {
        if count < 0 {
            return None;
        }
        Some(match self {
            Self::WithThisDelivery => count,
            Self::EarlierOnly => count + 1,
        })
    }
}

/// Maternal age in completed years: below 25, 25 to 29, 30 to 34, and 35 or
/// more. Zero or less is invalid.
pub const MATERNAL_AGE_YEARS: Bands = Bands {
    minimum: 1,
    maximum: None,
    cuts: &[25, 30, 35],
    labels: &["lt_25", "25_29", "30_34", "35_plus"],
};

/// The five-minute Apgar score, 0 to 10: 0 to 3, 4 to 6, and 7 to 10. A value
/// outside 0 to 10, such as the missing codes -1 and 99, is invalid.
pub const APGAR: Bands = Bands {
    minimum: 0,
    maximum: Some(10),
    cuts: &[4, 7],
    labels: &["0_3", "4_6", "7_10"],
};

/// The smallest number of children of one birth that makes it multiple.
pub const MULTIPLE_BIRTH_MINIMUM: i64 = 2;

/// Whether a birth is multiple, from the number of children born at it and a
/// plurality code, either of which may be missing: multiple when either
/// reaches [`MULTIPLE_BIRTH_MINIMUM`], single when at least one is recorded
/// and neither does, and `None` when both are missing.
#[must_use]
pub fn multiple_birth(sibship_size: Option<i64>, plurality: Option<i64>) -> Option<bool> {
    let signals = [sibship_size, plurality];
    if signals
        .iter()
        .flatten()
        .any(|&n| n >= MULTIPLE_BIRTH_MINIMUM)
    {
        Some(true)
    } else if signals.iter().any(Option::is_some) {
        Some(false)
    } else {
        None
    }
}

/// The first birth year of the electronic era of the Danish Medical Birth
/// Register. From 1997 the register is compiled mainly from the National
/// Patient Register, with forms for home births and stillbirths \[3\]; before
/// it, from paper forms.
#[cfg(feature = "denmark")]
pub const MFR_ELECTRONIC_ERA_YEAR: i32 = 1997;

/// The recording era of a birth in the Danish Medical Birth Register by its
/// year, `paper` or `electronic`, or `None` for a missing year.
#[cfg(feature = "denmark")]
#[must_use]
pub fn mfr_era(year: Option<i32>) -> Option<&'static str> {
    year.map(|year| {
        if year < MFR_ELECTRONIC_ERA_YEAR {
            "paper"
        } else {
            "electronic"
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_negative_count_is_no_parity() {
        for count in [ParityCount::WithThisDelivery, ParityCount::EarlierOnly] {
            assert_eq!(count.with_this_delivery(-1), None);
        }
        assert_eq!(ParityCount::WithThisDelivery.with_this_delivery(0), Some(0));
        assert_eq!(ParityCount::EarlierOnly.with_this_delivery(0), Some(1));
    }

    #[test]
    fn values_fall_in_their_bands() {
        assert_eq!(GESTATIONAL_AGE_DAYS.band(Some(223)), Some("lt_32w"));
        assert_eq!(GESTATIONAL_AGE_DAYS.band(Some(224)), Some("32_36w"));
        assert_eq!(GESTATIONAL_AGE_DAYS.band(Some(294)), Some("42w_plus"));
        assert_eq!(GESTATIONAL_AGE_DAYS.band(Some(0)), None);
        assert_eq!(PARITY.band(Some(0)), Some("0"));
        assert_eq!(PARITY.band(Some(7)), Some("4_plus"));
        assert_eq!(PARITY.band(Some(-1)), None);
        assert_eq!(APGAR.band(Some(10)), Some("7_10"));
        assert_eq!(APGAR.band(Some(99)), None);
        assert_eq!(APGAR.band(None), None);
    }

    #[test]
    fn every_band_set_has_one_label_more_than_cuts() {
        for bands in [
            GESTATIONAL_AGE_DAYS,
            BIRTH_WEIGHT_GRAMS,
            PARITY,
            MATERNAL_AGE_YEARS,
            APGAR,
        ] {
            assert_eq!(bands.labels.len(), bands.cuts.len() + 1);
            assert!(bands.cuts.windows(2).all(|w| w[0] < w[1]));
        }
    }

    #[test]
    fn a_birth_is_multiple_when_either_signal_says_so() {
        assert_eq!(multiple_birth(Some(2), None), Some(true));
        assert_eq!(multiple_birth(Some(1), Some(3)), Some(true));
        assert_eq!(multiple_birth(None, Some(1)), Some(false));
        assert_eq!(multiple_birth(None, None), None);
    }

    #[cfg(feature = "denmark")]
    #[test]
    fn the_birth_register_changed_form_in_1997() {
        assert_eq!(mfr_era(Some(1996)), Some("paper"));
        assert_eq!(mfr_era(Some(1997)), Some("electronic"));
    }
}
