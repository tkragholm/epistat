//! Diagnosis positions, contact classes and admission modes in the Danish
//! National Patient Register.
//!
//! The register (LPR, Landspatientregisteret) has two schemas: LPR2 until the
//! move to LPR3 in early 2019, and LPR3 from then on \[1\] \[2\]. A
//! register-based case definition usually varies two things: which diagnosis
//! positions count, and which kinds of contact count. This module holds those
//! rules as data, so that a pipeline can build its own filters from them, and
//! as one function per rule that applies it to the values of one row, against
//! which such filters can be tested.
//!
//! # Text
//!
//! Register values arrive as text with padding and in either case. Every
//! function trims surrounding whitespace before comparing. Positions,
//! disconfirmation marks and LPR3 priorities are also upper-cased, and an LPR3
//! unit type is lower-cased; LPR2 patient types and admission modes, which are
//! digits, are only trimmed. The supplementary position `+` is compared
//! trimmed only.
//!
//! # Diagnosis position
//!
//! `C_DIAGTYPE` in LPR2 and `diagnosetype` in LPR3 hold the position: A is the
//! action diagnosis, B a secondary diagnosis, H a referral diagnosis and `+` a
//! supplementary code. LPR2 also has C (complication) and M (temporary
//! diagnosis) until the end of 2013 and G (underlying disease) until the end of
//! 2003 \[3\]. [`PositionRule`] names three rules, and [`position_rank`] orders
//! the positions for keeping one row per contact and code.
//!
//! # Contacts
//!
//! In LPR2 `C_PATTYPE` 0 is an admitted stay. Emergency room contacts are
//! `C_PATTYPE` 3 until the end of 2013 and acute outpatient contacts,
//! `C_PATTYPE` 2 with `C_INDM` 1, from 1 January 2014
//! ([`EMERGENCY_RECODING_YEAR`]) \[1\]. LPR3 has no patient type: an emergency
//! presentation is an acute priority (`PRIORITET` starting with `ATA1`) at a
//! first location that is an emergency unit, and a stay is inpatient by its
//! length ([`inpatient_by_stay`]). The contact classes follow the encounter
//! types of the EpiCore common data model \[4\].
//!
//! # Diagnosis classes
//!
//! [`diagnosis_class`] places a diagnosis code, as the register writes it, in
//! one of five broad classes: psychiatric, pregnancy, injury, other Z codes and
//! somatic. An ICD-10 code carries the register's `D` prefix and is classed by
//! the letter after it; an ICD-8 code is digits and is classed by its
//! three-digit category. The code sets are the constants named `*_ICD10_*` and
//! `*_ICD8`.
//!
//! # Stays
//!
//! [`attendance`] builds LPR3 stays from attended contacts and tells which
//! contacts belong to a stay long enough to be an admission.
//!
//! # Record numbers
//!
//! [`record_numbers`] joins the tables of LPR2 by a contact's record number,
//! which is unique within one year's files only.
//!
//! # Hospitals and departments
//!
//! [`shak`] reads the SHAK hospital and department codes of LPR2 and
//! translates LPR3's SOR units to them.
//!
//! # References
//!
//! 1. Schmidt M, Schmidt SAJ, Sandegaard JL, Ehrenstein V, Pedersen L, Sorensen
//!    HT. The Danish National Patient Registry: a review of content, data
//!    quality, and research potential. Clin Epidemiol. 2015;7:449-90.
//! 2. Danish Health Data Authority. Vejledning til indberetning til LPR3.
//! 3. Lynge E, Sandegaard JL, Rebolj M. The Danish National Patient Register.
//!    Scand J Public Health. 2011;39(7 Suppl):30-3.
//! 4. EpiCore common data model, encounter types.

use std::ops::RangeInclusive;

use epistat_core::Day;

use crate::labels::labelled_enum;

pub mod attendance;
pub mod record_numbers;
pub mod shak;

/// The action diagnosis position.
pub const ACTION_POSITIONS: [&str; 1] = ["A"];
/// The secondary diagnosis position.
pub const SECONDARY_POSITIONS: [&str; 1] = ["B"];
/// The referral diagnosis position: the referrer's diagnosis, not one made at
/// the hospital.
pub const REFERRAL_POSITIONS: [&str; 1] = ["H"];
/// The supplementary position. In LPR3 the row is the supplementary code and
/// `diagnosekode_parent` names the diagnosis it qualifies; in LPR2 the row is
/// the qualified diagnosis and the supplementary code is in `C_TILDIAG`.
pub const SUPPLEMENTARY_POSITIONS: [&str; 1] = ["+"];
/// `SENERE_AFKRAEFTET` values, upper-cased, that mark a diagnosis as later
/// disconfirmed.
pub const DISCONFIRMED_VALUES: [&str; 1] = ["JA"];

/// The rank of a recorded position that is neither A, B nor `+`.
pub const UNRANKED_POSITION: u8 = 4;
/// The rank of a row without a recorded position.
pub const MISSING_POSITION: u8 = 5;

/// The first calendar year in which LPR2 registers emergency room contacts as
/// acute outpatient contacts.
pub const EMERGENCY_RECODING_YEAR: i32 = 2014;

/// The first calendar year in which hospital contacts are coded in ICD-10
/// (Schmidt and others, Clin Epidemiol 2015). Earlier contacts in the
/// register are coded in ICD-8.
pub const ICD10_FIRST_YEAR: i32 = 1994;

labelled_enum! {
    /// The schema of the register.
    Schema {
        /// LPR2, until early 2019.
        Lpr2 => "lpr2";
        /// LPR3, from early 2019.
        Lpr3 => "lpr3";
    }
}

impl Schema {
    /// Whether a supplementary (`+`) row's parent column names the diagnosis
    /// the row qualifies. In LPR3 the row holds the supplementary code and
    /// `diagnosekode_parent` the qualified diagnosis. In LPR2 the two are the
    /// other way round: the row's `C_DIAG` is the qualified diagnosis and
    /// `C_TILDIAG` the supplementary code.
    #[must_use]
    pub const fn supplementary_parent_is_qualified(self) -> bool {
        matches!(self, Self::Lpr3)
    }
}

/// The diagnosis a row counts as: for a supplementary row in a schema whose
/// parent column names the qualified diagnosis, the parent, trimmed, when one
/// is recorded; otherwise the row's own code, as given.
#[must_use]
pub fn counted_code<'a>(
    schema: Schema,
    position: Option<&str>,
    code: Option<&'a str>,
    parent: Option<&'a str>,
) -> Option<&'a str> {
    let parent = parent.map(str::trim).filter(|p| !p.is_empty());
    match parent {
        Some(parent)
            if schema.supplementary_parent_is_qualified() && is_supplementary(position) =>
        {
            Some(parent)
        }
        _ => code,
    }
}

labelled_enum! {
    /// Which diagnosis positions count.
    PositionRule {
        /// The action diagnosis only.
        Action => "action";
        /// The action and secondary diagnoses.
        ActionAndSecondary => "action_and_secondary";
        /// Every row, referral and supplementary rows included.
        Any => "any";
    }
}

labelled_enum! {
    /// Which contacts count.
    ContactRule {
        /// Every contact.
        Any => "any";
        /// Inpatient contacts.
        Inpatient => "inpatient";
        /// Every contact that is not an emergency presentation.
        NotEmergency => "not_emergency";
    }
}

labelled_enum! {
    /// The class of a contact.
    ContactClass {
        /// An admitted stay.
        Inpatient => "inpatient";
        /// An emergency room presentation.
        Emergency => "emergency";
        /// Any other contact.
        Outpatient => "outpatient";
    }
}

labelled_enum! {
    /// The admission mode of a contact.
    Admission {
        /// An acute admission.
        Acute => "acute";
        /// Any other recorded admission mode.
        Planned => "planned";
        /// No admission mode recorded.
        Unrecorded => "unrecorded";
    }
}

labelled_enum! {
    /// A broad class of a diagnosis code.
    DiagnosisClass {
        /// Any code of no other class.
        Somatic => "somatic";
        /// Mental and behavioural disorders.
        Psychiatric => "psychiatric";
        /// Injury and poisoning.
        Injury => "injury";
        /// Pregnancy, childbirth and contraception.
        Pregnancy => "pregnancy";
        /// ICD-10 Z codes outside pregnancy and contraception.
        OtherZ => "other_z";
    }
}

/// The ICD-10 chapter letters of [`DiagnosisClass::Psychiatric`].
pub const PSYCHIATRIC_ICD10_LETTERS: [char; 1] = ['F'];
/// The ICD-10 chapter letters of [`DiagnosisClass::Pregnancy`].
pub const PREGNANCY_ICD10_LETTERS: [char; 1] = ['O'];
/// The ICD-10 Z categories of [`DiagnosisClass::Pregnancy`]: contraception,
/// pregnancy and reproduction (Z30 to Z39).
pub const PREGNANCY_ICD10_Z: RangeInclusive<i32> = 30..=39;
/// The ICD-10 chapter letters of [`DiagnosisClass::Injury`].
pub const INJURY_ICD10_LETTERS: [char; 2] = ['S', 'T'];
/// The ICD-10 chapter letter of [`DiagnosisClass::OtherZ`].
pub const OTHER_Z_ICD10_LETTER: char = 'Z';
/// The ICD-8 categories of [`DiagnosisClass::Psychiatric`].
pub const PSYCHIATRIC_ICD8: RangeInclusive<i32> = 290..=315;
/// The ICD-8 categories of [`DiagnosisClass::Pregnancy`].
pub const PREGNANCY_ICD8: RangeInclusive<i32> = 630..=678;
/// The ICD-8 categories of [`DiagnosisClass::Injury`].
pub const INJURY_ICD8: RangeInclusive<i32> = 800..=999;

/// A whole number written in `text`, as an optional sign and ASCII digits.
fn number(text: &str) -> Option<i32> {
    text.parse().ok()
}

/// The class of a diagnosis code as the register writes it, trimmed and
/// upper-cased, or `None` for a code of neither revision.
///
/// A code of two characters or more that starts with `D` is ICD-10, read from
/// its second character, the chapter letter: psychiatric for `F`; pregnancy
/// for `O`, and for `Z` when the two characters after it are a number in
/// [`PREGNANCY_ICD10_Z`]; injury for `S` and `T`; other Z for any other `Z`;
/// and somatic for any other character. Any other code whose first three
/// characters (or fewer) are a whole number is ICD-8, read from that number:
/// psychiatric in [`PSYCHIATRIC_ICD8`], pregnancy in [`PREGNANCY_ICD8`],
/// injury in [`INJURY_ICD8`] and somatic otherwise. Numbers are read with an
/// optional sign, as text-to-integer casts in data-frame libraries read them.
#[must_use]
pub fn diagnosis_class(code: Option<&str>) -> Option<DiagnosisClass> {
    let text = code?.trim().to_uppercase();
    let chars: Vec<char> = text.chars().collect();
    let slice = |from: usize, len: usize| -> String { chars.iter().skip(from).take(len).collect() };
    if chars.len() >= 2 && chars[0] == 'D' {
        let letter = chars[1];
        let pregnancy_z = letter == OTHER_Z_ICD10_LETTER
            && number(&slice(2, 2)).is_some_and(|z| PREGNANCY_ICD10_Z.contains(&z));
        return Some(if PSYCHIATRIC_ICD10_LETTERS.contains(&letter) {
            DiagnosisClass::Psychiatric
        } else if PREGNANCY_ICD10_LETTERS.contains(&letter) || pregnancy_z {
            DiagnosisClass::Pregnancy
        } else if INJURY_ICD10_LETTERS.contains(&letter) {
            DiagnosisClass::Injury
        } else if letter == OTHER_Z_ICD10_LETTER {
            DiagnosisClass::OtherZ
        } else {
            DiagnosisClass::Somatic
        });
    }
    let category = number(&slice(0, 3))?;
    Some(if PSYCHIATRIC_ICD8.contains(&category) {
        DiagnosisClass::Psychiatric
    } else if PREGNANCY_ICD8.contains(&category) {
        DiagnosisClass::Pregnancy
    } else if INJURY_ICD8.contains(&category) {
        DiagnosisClass::Injury
    } else {
        DiagnosisClass::Somatic
    })
}

fn trimmed(value: Option<&str>) -> Option<&str> {
    value.map(str::trim)
}

fn upper(value: Option<&str>) -> Option<String> {
    value.map(|v| v.trim().to_uppercase())
}

impl PositionRule {
    /// The positions the rule keeps, or `None` when it keeps every row.
    #[must_use]
    pub const fn positions(self) -> Option<&'static [&'static str]> {
        match self {
            Self::Action => Some(&ACTION_POSITIONS),
            Self::ActionAndSecondary => Some(&["A", "B"]),
            Self::Any => None,
        }
    }

    /// Whether a row with this position counts. A row without a recorded
    /// position counts under [`PositionRule::Any`], and under the other two
    /// rules only when `null_is_primary` is set.
    #[must_use]
    pub fn keeps(self, position: Option<&str>, null_is_primary: bool) -> bool {
        let Some(positions) = self.positions() else {
            return true;
        };
        upper(position).map_or(null_is_primary, |p| positions.contains(&p.as_str()))
    }
}

/// The rank of a position for keeping one row per contact and code, lower
/// first: A 1, B 2, `+` 3, any other recorded position [`UNRANKED_POSITION`]
/// and none [`MISSING_POSITION`]. An empty position is recorded.
#[must_use]
pub fn position_rank(position: Option<&str>) -> u8 {
    match upper(position).as_deref() {
        None => MISSING_POSITION,
        Some("A") => 1,
        Some("B") => 2,
        Some("+") => 3,
        Some(_) => UNRANKED_POSITION,
    }
}

/// Whether a row is a referral diagnosis.
#[must_use]
pub fn is_referral(position: Option<&str>) -> bool {
    upper(position).is_some_and(|p| REFERRAL_POSITIONS.contains(&p.as_str()))
}

/// Whether a row is a supplementary code. The position is compared trimmed,
/// not upper-cased.
#[must_use]
pub fn is_supplementary(position: Option<&str>) -> bool {
    trimmed(position).is_some_and(|p| SUPPLEMENTARY_POSITIONS.contains(&p))
}

/// Whether a `SENERE_AFKRAEFTET` value marks the diagnosis as later
/// disconfirmed.
#[must_use]
pub fn is_disconfirmed(value: Option<&str>) -> bool {
    upper(value).is_some_and(|v| DISCONFIRMED_VALUES.contains(&v.as_str()))
}

/// Whether a stay is inpatient by its length: an end at least one calendar day
/// after the start, or at least one bed-day (`V_SENGDAGE`, LPR2). A missing
/// start or end does not count, and a missing bed-day count reads as none.
#[must_use]
pub fn inpatient_by_stay(
    start_day: Option<Day>,
    end_day: Option<Day>,
    bed_days: Option<f64>,
) -> bool {
    let by_dates = matches!((start_day, end_day), (Some(s), Some(e)) if e.days_since(s) >= 1);
    by_dates || bed_days.unwrap_or(0.0) >= 1.0
}

/// LPR2 (`C_PATTYPE`, `C_INDM`).
pub mod lpr2 {
    use super::{Admission, ContactClass, EMERGENCY_RECODING_YEAR, trimmed};

    /// `C_PATTYPE` values of an admitted stay.
    pub const INPATIENT_PATIENT_TYPES: [&str; 1] = ["0"];
    /// `C_PATTYPE` values of an outpatient (ambulatory) contact.
    pub const AMBULATORY_PATIENT_TYPES: [&str; 1] = ["2"];
    /// `C_PATTYPE` values of an emergency room contact, used until the end of
    /// 2013.
    pub const EMERGENCY_PATIENT_TYPES: [&str; 1] = ["3"];
    /// `C_INDM` values of an acute admission.
    pub const ACUTE_ADMISSION_MODES: [&str; 1] = ["1"];

    /// Whether a patient type is an admitted stay.
    #[must_use]
    pub fn inpatient(patient_type: Option<&str>) -> bool {
        trimmed(patient_type).is_some_and(|p| INPATIENT_PATIENT_TYPES.contains(&p))
    }

    /// The class of a contact from its patient type, admission mode and the
    /// calendar year it starts in: patient type 0 is inpatient; 3 before
    /// [`EMERGENCY_RECODING_YEAR`], or 2 with an acute admission mode from
    /// that year, is an emergency; anything else, a missing value included,
    /// is outpatient.
    #[must_use]
    pub fn contact_class(
        patient_type: Option<&str>,
        admission_mode: Option<&str>,
        start_year: Option<i32>,
    ) -> ContactClass {
        let patient_type = trimmed(patient_type);
        let is = |types: &[&str]| patient_type.is_some_and(|p| types.contains(&p));
        if is(&INPATIENT_PATIENT_TYPES) {
            return ContactClass::Inpatient;
        }
        let acute = trimmed(admission_mode).is_some_and(|m| ACUTE_ADMISSION_MODES.contains(&m));
        let emergency = match start_year {
            Some(year) if year < EMERGENCY_RECODING_YEAR => is(&EMERGENCY_PATIENT_TYPES),
            Some(_) => is(&AMBULATORY_PATIENT_TYPES) && acute,
            None => false,
        };
        if emergency {
            ContactClass::Emergency
        } else {
            ContactClass::Outpatient
        }
    }

    /// The admission mode from `C_INDM`: 1 is acute, any other recorded value
    /// planned, and a missing or empty one unrecorded. `C_INDM` is recorded for
    /// inpatient contacts only until the end of 2013.
    #[must_use]
    pub fn admission(admission_mode: Option<&str>) -> Admission {
        match trimmed(admission_mode) {
            None | Some("") => Admission::Unrecorded,
            Some(m) if ACUTE_ADMISSION_MODES.contains(&m) => Admission::Acute,
            Some(_) => Admission::Planned,
        }
    }
}

/// LPR3 (`PRIORITET`, `ENHEDSTYPE`, `KONTAKTTYPE`).
pub mod lpr3 {
    use super::{Admission, ContactClass, upper};

    /// The `PRIORITET` prefix of an acute contact: `ATA1` and its subcodes
    /// `ATA11`, `ATA11A`, `ATA11B` and `ATA12`. `ATA3` is planned.
    pub const ACUTE_PRIORITY_PREFIX: &str = "ATA1";
    /// Substrings of a lower-cased `ENHEDSTYPE` that mark an emergency unit:
    /// "skadestue" (emergency room) and "akutmodtage" (acute reception), which
    /// also matches `akutmodtageenhed` and `akutmodtagelse`.
    pub const EMERGENCY_UNIT_TYPES: [&str; 2] = ["skadestue", "akutmodtage"];
    /// `KONTAKTTYPE` values of physical attendance, "fysisk fremmode".
    pub const PHYSICAL_ATTENDANCE_CONTACT_TYPES: [&str; 1] = ["ALCA00"];
    /// The longest gap, in hours, between two attended contacts of a person
    /// that are joined into one stay.
    pub const ATTENDANCE_GAP_HOURS: f64 = 4.0;
    /// The shortest attended stay, in hours, that is inpatient.
    pub const ATTENDANCE_MINIMUM_HOURS: f64 = 12.0;

    /// Whether a priority is acute.
    #[must_use]
    pub fn acute(priority: Option<&str>) -> bool {
        upper(priority).is_some_and(|p| p.starts_with(ACUTE_PRIORITY_PREFIX))
    }

    /// Whether a contact is an emergency presentation: an acute priority at a
    /// first location that is an emergency unit. Both are needed because LPR3
    /// marks a contact acute at any kind of unit.
    #[must_use]
    pub fn emergency(priority: Option<&str>, first_unit_type: Option<&str>) -> bool {
        let at_emergency_unit = first_unit_type.is_some_and(|unit| {
            let unit = unit.to_lowercase();
            EMERGENCY_UNIT_TYPES.iter().any(|kind| unit.contains(kind))
        });
        acute(priority) && at_emergency_unit
    }

    /// The class of a contact: emergency first, so a contact is an emergency
    /// exactly when the not-emergency rule drops it, then inpatient by the
    /// stay, then outpatient.
    #[must_use]
    pub fn contact_class(
        priority: Option<&str>,
        first_unit_type: Option<&str>,
        inpatient: bool,
    ) -> ContactClass {
        if emergency(priority, first_unit_type) {
            ContactClass::Emergency
        } else if inpatient {
            ContactClass::Inpatient
        } else {
            ContactClass::Outpatient
        }
    }

    /// The admission mode from `PRIORITET`: acute for the acute prefix, planned
    /// for any other recorded value and unrecorded for a missing or empty one.
    #[must_use]
    pub fn admission(priority: Option<&str>) -> Admission {
        match upper(priority).as_deref() {
            None | Some("") => Admission::Unrecorded,
            Some(p) if p.starts_with(ACUTE_PRIORITY_PREFIX) => Admission::Acute,
            Some(_) => Admission::Planned,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_days::*;

    #[test]
    fn diagnosis_classes_read_the_revision_from_the_prefix() {
        let class = |code| diagnosis_class(Some(code));
        assert_eq!(class("DF32"), Some(DiagnosisClass::Psychiatric));
        assert_eq!(class(" do800 "), Some(DiagnosisClass::Pregnancy));
        assert_eq!(class("DZ309"), Some(DiagnosisClass::Pregnancy));
        assert_eq!(class("DZ3"), Some(DiagnosisClass::OtherZ));
        assert_eq!(class("DZ00"), Some(DiagnosisClass::OtherZ));
        assert_eq!(class("DT51"), Some(DiagnosisClass::Injury));
        assert_eq!(class("DJ45"), Some(DiagnosisClass::Somatic));
        // A D code read as ICD-10 by its prefix, with a digit as its letter.
        assert_eq!(class("D55"), Some(DiagnosisClass::Somatic));
        assert_eq!(class("29509"), Some(DiagnosisClass::Psychiatric));
        assert_eq!(class("650"), Some(DiagnosisClass::Pregnancy));
        assert_eq!(class("99"), Some(DiagnosisClass::Somatic));
        assert_eq!(class("85"), Some(DiagnosisClass::Somatic));
        assert_eq!(class("800"), Some(DiagnosisClass::Injury));
        assert_eq!(class("+29"), Some(DiagnosisClass::Somatic));
        assert_eq!(class("D"), None);
        assert_eq!(class("J45"), None);
        assert_eq!(class(""), None);
        assert_eq!(diagnosis_class(None), None);
    }

    #[test]
    fn position_rules_keep_their_positions() {
        assert!(PositionRule::Action.keeps(Some(" a "), false));
        assert!(!PositionRule::Action.keeps(Some("B"), false));
        assert!(PositionRule::ActionAndSecondary.keeps(Some("b"), false));
        assert!(!PositionRule::ActionAndSecondary.keeps(None, false));
        assert!(PositionRule::ActionAndSecondary.keeps(None, true));
        assert!(PositionRule::Any.keeps(Some("H"), false));
        assert_eq!(
            "action_and_secondary".parse(),
            Ok(PositionRule::ActionAndSecondary)
        );
    }

    #[test]
    fn positions_rank_for_deduplication() {
        assert_eq!(position_rank(Some("a")), 1);
        assert_eq!(position_rank(Some("+")), 3);
        assert_eq!(position_rank(Some("")), UNRANKED_POSITION);
        assert_eq!(position_rank(Some("H")), UNRANKED_POSITION);
        assert_eq!(position_rank(None), MISSING_POSITION);
    }

    #[test]
    fn supplementary_rows_count_as_their_parent_in_lpr3_only() {
        let lpr3 = counted_code(Schema::Lpr3, Some("+"), Some("DZ03"), Some(" DE10 "));
        assert_eq!(lpr3, Some("DE10"));
        let lpr2 = counted_code(Schema::Lpr2, Some("+"), Some("DE10"), Some("DZ03"));
        assert_eq!(lpr2, Some("DE10"));
        assert_eq!(
            counted_code(Schema::Lpr3, Some("+"), Some("DZ03"), Some(" ")),
            Some("DZ03")
        );
        assert_eq!(
            counted_code(Schema::Lpr3, Some("A"), Some("DE10"), Some("DX")),
            Some("DE10")
        );
    }

    #[test]
    fn row_marks_read_trimmed_text() {
        assert!(is_referral(Some(" h")));
        assert!(is_supplementary(Some(" + ")));
        assert!(is_disconfirmed(Some("Ja")));
        assert!(!is_disconfirmed(None));
    }

    #[test]
    fn lpr2_emergencies_follow_the_2014_recoding() {
        use lpr2::contact_class;
        assert_eq!(
            contact_class(Some("0"), None, None),
            ContactClass::Inpatient
        );
        assert_eq!(
            contact_class(Some("3"), None, Some(2013)),
            ContactClass::Emergency
        );
        assert_eq!(
            contact_class(Some("3"), None, Some(2014)),
            ContactClass::Outpatient
        );
        assert_eq!(
            contact_class(Some("2"), Some(" 1"), Some(2014)),
            ContactClass::Emergency
        );
        assert_eq!(
            contact_class(Some("2"), Some("1"), Some(2013)),
            ContactClass::Outpatient
        );
        assert_eq!(
            contact_class(Some("3"), None, None),
            ContactClass::Outpatient
        );
        assert_eq!(lpr2::admission(Some(" ")), Admission::Unrecorded);
        assert_eq!(lpr2::admission(Some("2")), Admission::Planned);
    }

    #[test]
    fn lpr3_emergency_needs_an_acute_priority_at_an_emergency_unit() {
        assert!(lpr3::emergency(Some("ata11a"), Some("Akutmodtageenhed")));
        assert!(!lpr3::emergency(Some("ATA3"), Some("skadestue")));
        assert!(!lpr3::emergency(Some("ATA1"), Some("sengeafsnit")));
        assert_eq!(
            lpr3::contact_class(Some("ATA1"), Some("skadestue"), true),
            ContactClass::Emergency
        );
        assert_eq!(lpr3::admission(Some("ATA3")), Admission::Planned);
    }

    #[test]
    fn stays_are_inpatient_by_length_or_bed_days() {
        assert!(inpatient_by_stay(Some(uday(10)), Some(uday(11)), None));
        assert!(!inpatient_by_stay(Some(uday(10)), Some(uday(10)), None));
        assert!(inpatient_by_stay(None, None, Some(1.0)));
        assert!(!inpatient_by_stay(Some(uday(10)), None, None));
    }
}
