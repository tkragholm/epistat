//! States of education from the enrolment and attainment registers, and the
//! route a programme code belongs to.
//!
//! Codes of programmes (`AUDD`, `UDD`) and qualifications (`HFAUDD`) map to a
//! DISCED-15 main group by [`crate::sep::hfaudd_main_group`]. The ladder
//! [`EducationState`] orders what enrolment in a group and completion of a
//! group imply, so that the highest state reached is a maximum. Groups 29
//! (vocational basic courses) and 39 (labour-market courses, AMU) place an
//! enrolled person on the vocational track, but completing them is not an
//! upper-secondary qualification; SEPLINE Table 3 places them among the
//! values not otherwise classified \[1\].
//!
//! [`route`] places a code among the programmes a young person may take after
//! compulsory school: the 10th grade, the general programmes STX, HF, HHX and
//! HTX, vocational education (EUD) and its combination with an upper-secondary
//! exam (EUX), from the code where the code names the programme and otherwise
//! from the main group. EUX is recorded as EUD without further detail, code
//! 3325, which means EUX only from [`EUX_FIRST_YEAR`] ([`spell_route`]).
//!
//! # References
//!
//! 1. Hjorth CF, Kjaerulff TM, Thomsen MK, Cronin-Fenton D, Dalton SO, Olsen MH;
//!    SEPLINE Group. SEPLINE: socioeconomic position in epidemiological
//!    research, a national guideline on Danish registry data. Clin Epidemiol.
//!    2025;17:593-624.

use crate::labels::labelled_enum;
use crate::sep::hfaudd_main_group;

/// Main groups of compulsory schooling (10) and preparatory basic education
/// (15).
pub const COMPULSORY_GROUPS: [u8; 2] = [10, 15];

/// Main group of the preparatory programmes (special-needs youth education,
/// preparatory basic education and the earlier basic vocational education),
/// which Statistics Denmark counts as education.
pub const PREPARATORY_GROUPS: [u8; 1] = [15];

/// Main groups of completed general upper-secondary education: 20, and 35,
/// courses that qualify for admission to higher education.
pub const UPPER_SECONDARY_GENERAL_GROUPS: [u8; 2] = [20, 35];

/// Main group of completed vocational upper-secondary education.
pub const UPPER_SECONDARY_VOCATIONAL_GROUPS: [u8; 1] = [30];

/// Main groups whose enrolment places a person on the vocational track: 30,
/// and the courses of 29 and 39.
pub const ENROLMENT_VOCATIONAL_GROUPS: [u8; 3] = [29, 30, 39];

/// Main groups of tertiary education, short-cycle to doctoral.
pub const TERTIARY_GROUPS: [u8; 5] = [40, 50, 60, 70, 80];

/// `AFG_ART` codes of the enrolment register (KOTRE) meaning that the person
/// left the programme, as against pausing, moving up a grade or being still
/// enrolled. Leaving is not completing.
pub const AFG_ART_LEFT: [u8; 3] = [1, 10, 11];

/// `AFG_ART` codes meaning that the person is still enrolled at the end of the
/// record.
pub const AFG_ART_ONGOING: [u8; 3] = [4, 40, 44];

labelled_enum! {
    /// A rung of the education ladder, in increasing order.
    EducationState {
        /// In compulsory school.
        InCompulsorySchool => "in_compulsory_school";
        /// Compulsory school completed, not enrolled.
        CompulsoryCompletedNotEnrolled => "compulsory_completed_not_enrolled";
        /// Enrolled in general upper-secondary education.
        EnrolledUpperSecondaryGeneral => "enrolled_upper_secondary_general";
        /// Enrolled in vocational upper-secondary education.
        EnrolledUpperSecondaryVocational => "enrolled_upper_secondary_vocational";
        /// Upper-secondary education completed.
        UpperSecondaryCompleted => "upper_secondary_completed";
        /// Enrolled in tertiary education.
        EnrolledTertiary => "enrolled_tertiary";
        /// Tertiary education completed.
        TertiaryCompleted => "tertiary_completed";
    }
}

impl EducationState {
    /// The rung, 0 to 6.
    #[must_use]
    #[expect(clippy::cast_possible_truncation, reason = "seven variants")]
    pub fn level(self) -> u8 {
        Self::ALL
            .iter()
            .position(|&state| state == self)
            .unwrap_or(0) as u8
    }
}

/// The state that enrolment in a programme of this main group implies, or
/// `None` for another group.
#[must_use]
pub fn enrolment_state(group: u8) -> Option<EducationState> {
    if TERTIARY_GROUPS.contains(&group) {
        Some(EducationState::EnrolledTertiary)
    } else if ENROLMENT_VOCATIONAL_GROUPS.contains(&group) {
        Some(EducationState::EnrolledUpperSecondaryVocational)
    } else if UPPER_SECONDARY_GENERAL_GROUPS.contains(&group) {
        Some(EducationState::EnrolledUpperSecondaryGeneral)
    } else if COMPULSORY_GROUPS.contains(&group) {
        Some(EducationState::InCompulsorySchool)
    } else {
        None
    }
}

/// The state that a completed qualification of this main group implies, or
/// `None` for another group.
#[must_use]
pub fn attainment_state(group: u8) -> Option<EducationState> {
    if TERTIARY_GROUPS.contains(&group) {
        Some(EducationState::TertiaryCompleted)
    } else if attainment_track(group).is_some() {
        Some(EducationState::UpperSecondaryCompleted)
    } else if COMPULSORY_GROUPS.contains(&group) {
        Some(EducationState::CompulsoryCompletedNotEnrolled)
    } else {
        None
    }
}

/// The upper-secondary track of a completed qualification, `general` or
/// `vocational`, or `None` for a qualification that is not upper-secondary.
#[must_use]
pub fn attainment_track(group: u8) -> Option<&'static str> {
    if UPPER_SECONDARY_GENERAL_GROUPS.contains(&group) {
        Some("general")
    } else if UPPER_SECONDARY_VOCATIONAL_GROUPS.contains(&group) {
        Some("vocational")
    } else {
        None
    }
}

labelled_enum! {
    /// The route of a programme code: the 10th grade, one of the six
    /// upper-secondary programmes, another preparatory programme, or a
    /// placement that is not a route.
    Route {
        /// The 10th grade and the courses that lead to it.
        TenthGrade => "tenth_grade";
        /// General upper-secondary (STX).
        Stx => "stx";
        /// Higher preparatory (HF), two-year or three-year.
        Hf => "hf";
        /// Higher commercial (HHX).
        Hhx => "hhx";
        /// Higher technical (HTX).
        Htx => "htx";
        /// Vocational education (EUD).
        Eud => "eud";
        /// Vocational education with an upper-secondary exam (EUX).
        Eux => "eux";
        /// Another preparatory programme.
        PreparatoryOther => "preparatory_other";
        /// Compulsory school, not a route.
        Compulsory => "compulsory";
        /// Tertiary education, not a route.
        Tertiary => "tertiary";
        /// A code with no main group, main group 90 or an unlisted code.
        Unknown => "unknown";
    }
}

/// STX codes, with the codes of each year and the older mathematical and
/// linguistic lines.
pub const STX_CODES: &[u16] = &[
    1040, 1041, 1042, 1049, 1051, 1052, 1061, 1062, 1064, 1069, 1070, 1071, 1072, 1073, 1080, 1081,
    1082, 1083, 1084, 1097, 1140, 1141, 1142, 1143, 1144, 1145, 1146, 1149, 1151, 1152, 1153, 1154,
    1155, 1161, 1162, 1163, 1164, 1165, 1169, 1171, 1172, 1173, 1174, 1175, 1179, 1181, 1182, 1183,
    1184, 1185, 1189, 1196, 1197, 1198, 1199,
];

/// HF as the two-year programme, with its first and second year.
pub const HF_TWO_YEAR_CODES: &[u16] = &[
    1031, 1032, 1511, 1531, 1532, 1539, 1541, 1542, 1543, 1549, 9014,
];

/// HF as the three-year programme and its years.
pub const HF_THREE_YEAR_CODES: &[u16] = &[1533, 1535, 1536, 1537, 1540];

/// HHX, the one-year and the three-year programme.
pub const HHX_CODES: &[u16] = &[3323, 3324, 4008, 5028, 5029, 5090, 5098];

/// HTX.
pub const HTX_CODES: &[u16] = &[5080, 5081, 5088, 5092, 5097];

/// EUD without further detail, which is how EUX is recorded.
pub const EUX_CODES: &[u16] = &[3325];

/// The 10th grade and the courses that lead to it.
pub const TENTH_GRADE_CODES: &[u16] = &[
    1010, 1011, 1023, 1110, 1111, 1123, 1210, 1410, 1423, 1510, 1523, 1723, 2401, 2510, 2511,
];

/// The codes that name their route, which take precedence over the main
/// group.
pub const EXPLICIT_ROUTES: [(Route, &[u16]); 7] = [
    (Route::Stx, STX_CODES),
    (Route::Hf, HF_TWO_YEAR_CODES),
    (Route::Hf, HF_THREE_YEAR_CODES),
    (Route::Hhx, HHX_CODES),
    (Route::Htx, HTX_CODES),
    (Route::Eux, EUX_CODES),
    (Route::TenthGrade, TENTH_GRADE_CODES),
];

/// The route of a main group, for a code that does not name its route.
pub const GROUP_ROUTES: [(u8, Route); 14] = [
    (10, Route::Compulsory),
    (15, Route::PreparatoryOther),
    (20, Route::PreparatoryOther),
    (25, Route::PreparatoryOther),
    (29, Route::Eud),
    (30, Route::Eud),
    (35, Route::PreparatoryOther),
    (39, Route::PreparatoryOther),
    (40, Route::Tertiary),
    (50, Route::Tertiary),
    (60, Route::Tertiary),
    (70, Route::Tertiary),
    (80, Route::Tertiary),
    (90, Route::Unknown),
];

/// The first calendar year in which code 3325 can mean EUX.
pub const EUX_FIRST_YEAR: i32 = 2010;

/// The route of a programme or qualification code, `None` for no code: by the
/// code where it names its route, otherwise by its main group. Code 3325 is
/// EUX whatever the date; [`spell_route`] applies the date rule.
#[must_use]
pub fn route(code: Option<i64>) -> Route {
    let Some(code) = code else {
        return Route::Unknown;
    };
    let explicit = u16::try_from(code).ok().and_then(|code| {
        EXPLICIT_ROUTES
            .iter()
            .find(|(_, codes)| codes.contains(&code))
            .map(|&(route, _)| route)
    });
    explicit
        .or_else(|| {
            let group = hfaudd_main_group(code)?;
            GROUP_ROUTES
                .iter()
                .find(|(g, _)| *g == group)
                .map(|&(_, route)| route)
        })
        .unwrap_or(Route::Unknown)
}

/// The route of an enrolment spell or qualification: by `primary` (`AUDD`),
/// and by `fallback` (`UDD`) when that is [`Route::Unknown`]; EUX in a spell
/// that started before [`EUX_FIRST_YEAR`] is EUD. A spell without a start year
/// keeps EUX.
#[must_use]
pub fn spell_route(primary: Option<i64>, fallback: Option<i64>, start_year: Option<i32>) -> Route {
    let placed = match route(primary) {
        Route::Unknown => route(fallback),
        found => found,
    };
    match (placed, start_year) {
        (Route::Eux, Some(year)) if year < EUX_FIRST_YEAR => Route::Eud,
        _ => placed,
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::test_days::*;
    use super::*;

    #[test]
    fn the_ladder_is_ordered_and_groups_place_on_it() {
        assert_eq!(EducationState::TertiaryCompleted.level(), 6);
        assert_eq!(
            enrolment_state(29),
            Some(EducationState::EnrolledUpperSecondaryVocational)
        );
        assert_eq!(attainment_state(29), None);
        assert_eq!(
            attainment_state(35),
            Some(EducationState::UpperSecondaryCompleted)
        );
        assert_eq!(
            attainment_state(15),
            Some(EducationState::CompulsoryCompletedNotEnrolled)
        );
        assert_eq!(enrolment_state(90), None);
        assert_eq!(attainment_track(30), Some("vocational"));
    }

    #[test]
    fn codes_take_their_route() {
        assert_eq!(route(Some(1040)), Route::Stx);
        assert_eq!(route(Some(3325)), Route::Eux);
        assert_eq!(route(None), Route::Unknown);
        assert_eq!(spell_route(Some(3325), None, Some(2009)), Route::Eud);
        assert_eq!(spell_route(Some(3325), None, None), Route::Eux);
        assert_eq!(spell_route(None, Some(1040), Some(2000)), Route::Stx);
    }

    #[test]
    fn no_code_names_two_routes() {
        for code in 0..10_000_u16 {
            let n = EXPLICIT_ROUTES
                .iter()
                .filter(|(_, codes)| codes.contains(&code))
                .count();
            assert!(n <= 1, "{code}");
        }
    }
}
