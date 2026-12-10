//! How the Danish registers record costs.
//!
//! The DRG-grouped hospital files of the Danish Health Data Authority give the
//! total price of a course or contact ([`DRG_TOTAL_PRICE`]), or its parts, the
//! DRG price and the long-stay supplement ([`DRG_PRICE_PARTS`]), in thousands
//! of kroner in some deliveries \[1\]. [`DRG_PRICE_RULES`] price a record from
//! the total where it is given and from the parts otherwise.
//!
//! The prescription register (LMDB) gives the public subsidies of a dispensing
//! in four fields, [`LMDB_SUBSIDY_COLUMNS`].
//!
//! The health insurance register, of fees to general practitioners and
//! specialists, has two versions: SYSI to 2004, with fees in øre, and SSSY from
//! [`SSSY_FIRST_YEAR`], in kroner \[2\]. 2005 is delivered in both. A fee line
//! is dated by its fee week, `YYWW`, whose week 1 starts on 1 January
//! ([`fee_week_start`]).
//!
//! The sickness benefit register's case type (`SAGSART`) 18 and 23 are benefit
//! for caring for a seriously ill child, not the person's own sickness \[3\].
//!
//! # References
//!
//! 1. Danish Health Data Authority. DRG-grupperet LPR, documentation of the
//!    variables.
//! 2. Andersen JS, Olivarius NdeF, Krasnik A. The Danish National Health
//!    Service Register. Scand J Public Health. 2011;39(7 Suppl):34-7.
//! 3. Statistics Denmark. SAGSART: Sagsart, "Pasning syge børn".

use epistat_core::Day;

use super::RuleMode;
use crate::person_time::days_from_civil;

/// The total price of a DRG-grouped course or contact.
pub const DRG_TOTAL_PRICE: &str = "V_TOTPRIS";

/// The DRG price and the long-stay supplement, which add to the total.
pub const DRG_PRICE_PARTS: [&str; 2] = ["V_PRIS", "V_LANGPRIS"];

/// The DRG price without the long-stay supplement.
pub const DRG_PRICE_WITHOUT_SUPPLEMENT: &str = "V_DRGPRIS";

/// The column of a contact that names the course it belongs to.
pub const DRG_COURSE_LINK: &str = "DRGSGHFORLOB_ID";

/// The price rules of a DRG-grouped record, in priority order, as (label,
/// mode, columns): the total price, and the sum of its parts.
pub const DRG_PRICE_RULES: [(&str, RuleMode, &[&str]); 2] = [
    ("V_TOTPRIS", RuleMode::First, &[DRG_TOTAL_PRICE]),
    ("V_PRIS_PLUS_V_LANGPRIS", RuleMode::Sum, &DRG_PRICE_PARTS),
];

/// The public subsidies of a dispensing in the prescription register: the
/// general, the chronic, the terminal and the individual subsidy.
pub const LMDB_SUBSIDY_COLUMNS: [&str; 4] = ["TSKA", "TSK1", "TSK2", "TSK3"];

/// The first year of the SSSY version of the health insurance register.
pub const SSSY_FIRST_YEAR: i32 = 2005;

/// The factor that turns a SYSI fee in øre into kroner.
pub const SYSI_FEE_TO_KRONER: f64 = 0.01;

/// A version of the health insurance register.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum HealthInsuranceVersion {
    /// SYSI, to 2004, fees in øre.
    Sysi,
    /// SSSY, from 2005, fees in kroner.
    Sssy,
}

impl HealthInsuranceVersion {
    /// The register's name, `SYSI` or `SSSY`.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sysi => "SYSI",
            Self::Sssy => "SSSY",
        }
    }

    /// The version of a fee line: the one its provenance names, `sssy` before
    /// `sysi` and without regard to case, and otherwise the one of its year,
    /// SYSI to 2004. A line with neither has the later version.
    #[must_use]
    pub fn of(provenance: Option<&str>, year: Option<i32>) -> Self {
        if let Some(text) = provenance.map(str::to_lowercase) {
            if text.contains("sssy") {
                return Self::Sssy;
            }
            if text.contains("sysi") {
                return Self::Sysi;
            }
        }
        match year {
            Some(year) if year < SSSY_FIRST_YEAR => Self::Sysi,
            _ => Self::Sssy,
        }
    }

    /// A fee in kroner: a SYSI fee times [`SYSI_FEE_TO_KRONER`], an SSSY fee
    /// as it is.
    #[must_use]
    pub fn kroner(self, fee: f64) -> f64 {
        match self {
            Self::Sysi => fee * SYSI_FEE_TO_KRONER,
            Self::Sssy => fee,
        }
    }
}

/// Two-digit years of a fee week from this one are 19YY, smaller ones 20YY.
pub const FEE_WEEK_PIVOT_YEAR: i32 = 50;

/// The first day of a fee week `YYWW`: 1 January of the year plus seven days
/// for each week after the first, so that week 53 is one or two days long.
/// `None` unless the text, without surrounding whitespace, is four ASCII
/// digits with a week from 1 to 53.
#[must_use]
pub fn fee_week_start(text: &str) -> Option<Day> {
    let digits = text.trim().as_bytes();
    if digits.len() != 4 || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    let pair = |i: usize| i32::from(digits[i] - b'0') * 10 + i32::from(digits[i + 1] - b'0');
    let (yy, week) = (pair(0), pair(2));
    if !(1..=53).contains(&week) {
        return None;
    }
    let year = if yy >= FEE_WEEK_PIVOT_YEAR {
        1900 + yy
    } else {
        2000 + yy
    };
    Day::from_unix_days(days_from_civil(i64::from(year), 1, 1) + 7 * i64::from(week - 1))
}

/// Case types of the sickness benefit register for caring for a seriously ill
/// child.
pub const CHILD_CARE_CASE_TYPES: [&str; 2] = ["18", "23"];

/// A case type as its digits without surrounding whitespace or leading
/// zeros, so that `"018"` is `"18"`.
#[must_use]
pub fn case_type_code(code: &str) -> &str {
    code.trim().trim_start_matches('0')
}

/// Whether a case type is benefit for caring for a seriously ill child.
#[must_use]
pub fn is_child_care_case(code: &str) -> bool {
    CHILD_CARE_CASE_TYPES.contains(&case_type_code(code))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_days::*;

    #[test]
    fn fee_weeks_start_on_1_january_plus_whole_weeks() {
        assert_eq!(
            fee_week_start("0501"),
            Some(uday(days_from_civil(2005, 1, 1)))
        );
        assert_eq!(
            fee_week_start(" 0502 "),
            Some(uday(days_from_civil(2005, 1, 8)))
        );
        assert_eq!(
            fee_week_start("0553"),
            Some(uday(days_from_civil(2005, 12, 31)))
        );
        assert_eq!(
            fee_week_start("9901"),
            Some(uday(days_from_civil(1999, 1, 1)))
        );
        assert_eq!(fee_week_start("0500"), None);
        assert_eq!(fee_week_start("0554"), None);
        assert_eq!(fee_week_start("501"), None);
    }

    #[test]
    fn the_version_follows_the_provenance_then_the_year() {
        use HealthInsuranceVersion::{Sssy, Sysi};
        assert_eq!(
            HealthInsuranceVersion::of(Some("silver/SSSY_2005"), Some(2005)),
            Sssy
        );
        assert_eq!(
            HealthInsuranceVersion::of(Some("sysi2005"), Some(2005)),
            Sysi
        );
        assert_eq!(HealthInsuranceVersion::of(Some("other"), Some(2004)), Sysi);
        assert_eq!(HealthInsuranceVersion::of(None, None), Sssy);
        assert_eq!(Sysi.kroner(250.0), 2.5);
    }

    #[test]
    fn child_care_cases_are_read_without_leading_zeros() {
        assert!(is_child_care_case("018"));
        assert!(is_child_care_case(" 23"));
        assert!(!is_child_care_case("1"));
    }
}
