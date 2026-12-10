//! Participation in education and work in a year or a week, and NEET.
//!
//! A person-year is in one of five states, [`Participation`]: in education,
//! employed, or not in education, employment or training (NEET) because of
//! sickness benefit or leave, disability pension, or anything else. Sickness
//! and disability are kept apart from the residual because both meet the
//! definition of NEET and, in a cohort defined by chronic disease, a single
//! NEET flag would partly restate the exposure.
//!
//! [`from_socio13`] reads the state of a calendar year from enrolment and the
//! year's `SOCIO13` code, the main source of income in the year. Education
//! comes first, then employment (codes [`EMPLOYED_SOCIO13`]), then the two
//! health-related codes, then the residual. [`dream`] reads the state of a week
//! from the benefit code of the DREAM register by SEPLINE Table 6 \[1\].
//!
//! # References
//!
//! 1. Hjorth CF, Kjaerulff TM, Thomsen MK, Cronin-Fenton D, Dalton SO, Olsen MH;
//!    SEPLINE Group. SEPLINE: socioeconomic position in epidemiological
//!    research, a national guideline on Danish registry data. Clin Epidemiol.
//!    2025;17:593-624.

use std::ops::RangeInclusive;

use crate::labels::labelled_enum;

labelled_enum! {
    /// A state of participation in education and work.
    Participation {
        /// Enrolled in education.
        InEducation => "in_education";
        /// Employed.
        Employed => "employed";
        /// On sickness benefit or other leave.
        InactiveSickness => "inactive_sickness";
        /// On disability pension.
        InactiveDisability => "inactive_disability";
        /// Any other state outside education and work.
        InactiveOther => "inactive_other";
    }
}

impl Participation {
    /// Whether the state is NEET: every state but education and employment.
    #[must_use]
    pub const fn is_neet(self) -> bool {
        !matches!(self, Self::InEducation | Self::Employed)
    }

    /// Whether the state is one of the two health-related NEET states.
    #[must_use]
    pub const fn is_health_related(self) -> bool {
        matches!(self, Self::InactiveSickness | Self::InactiveDisability)
    }
}

/// `SOCIO13` codes of employment, as a range so that a new employment code in
/// a later version of the classification stays employment.
pub const EMPLOYED_SOCIO13: RangeInclusive<i32> = 110..=139;

/// `SOCIO13` code of sickness benefit and other leave, SEPLINE group C2.
pub const SICKNESS_LEAVE_SOCIO13: i32 = 220;

/// `SOCIO13` code of disability pension, SEPLINE group C3.
pub const DISABILITY_PENSION_SOCIO13: i32 = 321;

/// `SOCIO13` code of a student, whose main income in the year is a student
/// grant.
pub const STUDENT_SOCIO13: i32 = 310;

/// `SOCIO13` codes that record being outside education and work, as against
/// the absence of another status: unemployed for at least half the year
/// (210), cash benefit (330) and the register's other category (410).
pub const RESIDUAL_SOCIO13: [i32; 3] = [210, 330, 410];

/// The two choices of reading a year from `SOCIO13`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Socio13Rule {
    /// A year coded [`STUDENT_SOCIO13`] is in education even without
    /// enrolment.
    pub student_code_as_education: bool,
    /// Only the codes [`RESIDUAL_SOCIO13`] give
    /// [`Participation::InactiveOther`]; another code that decides nothing
    /// leaves the year without a state.
    pub require_positive_residual: bool,
}

/// The state of a calendar year from enrolment and its `SOCIO13` code.
///
/// `enrolled` is whether the person was enrolled in education in the year and
/// the year is in follow-up. An enrolled year is in education whatever the
/// code. Otherwise a year without a code has no state, and with one the first
/// of these applies: in education by the student code if the rule says so,
/// employed, on sickness benefit, on disability pension, and the residual.
#[must_use]
pub fn from_socio13(enrolled: bool, code: Option<i32>, rule: Socio13Rule) -> Option<Participation> {
    if enrolled {
        return Some(Participation::InEducation);
    }
    let code = code?;
    Some(match code {
        STUDENT_SOCIO13 if rule.student_code_as_education => Participation::InEducation,
        _ if EMPLOYED_SOCIO13.contains(&code) => Participation::Employed,
        SICKNESS_LEAVE_SOCIO13 => Participation::InactiveSickness,
        DISABILITY_PENSION_SOCIO13 => Participation::InactiveDisability,
        _ if !rule.require_positive_residual || RESIDUAL_SOCIO13.contains(&code) => {
            Participation::InactiveOther
        }
        _ => return None,
    })
}

/// The DREAM register of public transfers: one benefit code per person and
/// week.
pub mod dream {
    use super::Participation;

    /// The register's first week as (year, ISO week): column `Y_9132`.
    pub const FIRST_WEEK: (i32, u8) = (1991, 32);

    /// Two-digit years from this one are 19YY, earlier ones 20YY, since the
    /// register starts in 1991.
    pub const CENTURY_PIVOT: i32 = 91;

    /// The (year, ISO week) of a weekly column `Y_YYWW`, or `None` for another
    /// name or a week outside 1 to 53. Only ASCII digits are read.
    #[must_use]
    pub fn parse_week(column: &str) -> Option<(i32, u8)> {
        let digits = column.strip_prefix("Y_")?.as_bytes();
        if digits.len() != 4 || !digits.iter().all(u8::is_ascii_digit) {
            return None;
        }
        let pair = |i: usize| i32::from(digits[i] - b'0') * 10 + i32::from(digits[i + 1] - b'0');
        let (yy, week) = (pair(0), pair(2));
        let week = u8::try_from(week).ok().filter(|w| (1..=53).contains(w))?;
        let year = if yy >= CENTURY_PIVOT {
            1900 + yy
        } else {
            2000 + yy
        };
        Some((year, week))
    }

    /// Benefit codes as inclusive ranges.
    pub type Codes = &'static [(u16, u16)];

    /// SEPLINE group A2, student.
    pub const IN_EDUCATION: Codes = &[(521, 521), (651, 652), (661, 662), (794, 794)];

    /// SEPLINE group A1, working. An empty week also counts as working in
    /// SEPLINE, but has no code.
    pub const EMPLOYED: Codes = &[(121, 123), (996, 996)];

    /// SEPLINE groups C2, sick leave, and C2.1, other leave, which together
    /// match `SOCIO13` 220.
    pub const INACTIVE_SICKNESS: Codes = &[(412, 413), (795, 795), (881, 881), (890, 899)];

    /// SEPLINE group C3, disability pension. SEPLINE lists 784 under both C1
    /// and C3; it is placed here only.
    pub const INACTIVE_DISABILITY: Codes = &[(781, 781), (783, 784), (793, 793), (797, 797)];

    /// SEPLINE groups B1, unemployed; C1, social security; C1.1, flex job,
    /// kept outside employment as in `SOCIO13`; and D, retired. Code 785
    /// changed meaning in 2015 and in 2022, and both meanings belong here.
    pub const INACTIVE_OTHER: Codes = &[
        (111, 115),
        (124, 126),
        (130, 149),
        (151, 153),
        (160, 160),
        (163, 169),
        (211, 219),
        (221, 222),
        (224, 225),
        (231, 232),
        (297, 299),
        (414, 414),
        (511, 511),
        (522, 522),
        (541, 541),
        (611, 611),
        (621, 622),
        (700, 700),
        (703, 739),
        (741, 742),
        (750, 769),
        (771, 774),
        (779, 779),
        (782, 782),
        (785, 786),
        (791, 792),
        (796, 796),
        (810, 810),
        (813, 818),
        (870, 870),
        (873, 879),
        (998, 998),
    ];

    /// Codes of absence from the population, which give no state: 997, not
    /// resident in Denmark, and 999, dead.
    pub const NOT_IN_POPULATION: Codes = &[(997, 997), (999, 999)];

    /// The code sets of the five states, in the order of [`Participation::ALL`].
    pub const STATES: [(Participation, Codes); 5] = [
        (Participation::InEducation, IN_EDUCATION),
        (Participation::Employed, EMPLOYED),
        (Participation::InactiveSickness, INACTIVE_SICKNESS),
        (Participation::InactiveDisability, INACTIVE_DISABILITY),
        (Participation::InactiveOther, INACTIVE_OTHER),
    ];

    /// Whether `code` lies in one of the ranges.
    #[must_use]
    pub fn contains(codes: Codes, code: i64) -> bool {
        codes
            .iter()
            .any(|&(first, last)| (i64::from(first)..=i64::from(last)).contains(&code))
    }

    /// The state of a week from its benefit code. A code of absence from the
    /// population, and a code the mapping does not list, give none: the code
    /// list changes between deliveries, and a new code must not grow the
    /// residual unnoticed.
    #[must_use]
    pub fn participation(code: i64) -> Option<Participation> {
        if contains(NOT_IN_POPULATION, code) {
            return None;
        }
        STATES
            .iter()
            .find(|(_, codes)| contains(codes, code))
            .map(|&(state, _)| state)
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::test_days::*;
    use super::*;

    #[test]
    fn a_year_is_read_by_precedence() {
        let plain = Socio13Rule::default();
        assert_eq!(
            from_socio13(true, None, plain),
            Some(Participation::InEducation)
        );
        assert_eq!(from_socio13(false, None, plain), None);
        assert_eq!(
            from_socio13(false, Some(139), plain),
            Some(Participation::Employed)
        );
        assert_eq!(
            from_socio13(false, Some(220), plain),
            Some(Participation::InactiveSickness)
        );
        assert_eq!(
            from_socio13(false, Some(321), plain),
            Some(Participation::InactiveDisability)
        );
        assert_eq!(
            from_socio13(false, Some(310), plain),
            Some(Participation::InactiveOther)
        );
        let student = Socio13Rule {
            student_code_as_education: true,
            ..plain
        };
        assert_eq!(
            from_socio13(false, Some(310), student),
            Some(Participation::InEducation)
        );
        let positive = Socio13Rule {
            require_positive_residual: true,
            ..plain
        };
        assert_eq!(from_socio13(false, Some(322), positive), None);
        assert_eq!(
            from_socio13(false, Some(330), positive),
            Some(Participation::InactiveOther)
        );
        assert!(Participation::InactiveOther.is_neet() && !Participation::Employed.is_neet());
    }

    #[test]
    fn dream_weeks_and_codes() {
        assert_eq!(dream::parse_week("Y_9132"), Some((1991, 32)));
        assert_eq!(dream::parse_week("Y_0453"), Some((2004, 53)));
        assert_eq!(dream::parse_week("Y_0400"), None);
        assert_eq!(dream::parse_week("Y_0454"), None);
        assert_eq!(dream::parse_week("Y_04530"), None);
        assert_eq!(
            dream::participation(890),
            Some(Participation::InactiveSickness)
        );
        assert_eq!(
            dream::participation(784),
            Some(Participation::InactiveDisability)
        );
        assert_eq!(dream::participation(997), None);
        assert_eq!(dream::participation(100), None);
    }

    #[test]
    fn no_dream_code_has_two_states() {
        for code in 0..1000 {
            let sets = dream::STATES
                .iter()
                .filter(|(_, codes)| dream::contains(codes, code));
            assert!(sets.count() <= 1, "{code}");
        }
    }
}
