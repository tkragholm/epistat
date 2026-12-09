//! Danish register codes classified by socioeconomic position and background.
//!
//! The classifications follow SEPLINE, the national guideline on
//! socioeconomic position in Danish registry data \[1\], where it gives
//! categories, and say where they depart from it. Each takes the codes as the
//! registers write them, read as text, and gives one category.
//!
//! # Education
//!
//! [`education_level`] places the highest completed education (`HFAUDD`, from
//! the education register \[2\]) in one of six levels or [`EducationLevel::Missing`],
//! by its main group in the Statistics Denmark format `AUDD_HOVED_E_L1L5_K`
//! ([`hfaudd_main_group`]). [`EducationLevel::category`] collapses the levels to
//! the four categories of SEPLINE Table 3, so the two schemes always agree.
//!
//! | Main group or code        | Level                 | Category                  |
//! |---------------------------|-----------------------|---------------------------|
//! | 10, 15                    | `primary`             | `short`                   |
//! | 20; middle-school codes   | `upper_secondary`     | `medium`                  |
//! | 29, 30, 35, 39            | `vocational`          | `medium`                  |
//! | 40                        | `short_higher`        | `long`                    |
//! | 50, 60                    | `medium_higher`       | `long`                    |
//! | 70, 80                    | `long_higher`         | `long`                    |
//! | 05, 25, 90, not stated    | `missing_vulnerable`  | `no_completed_or_missing` |
//!
//! The middle-school codes are the twelve that SEPLINE Table 3 lists under
//! medium education ([`MIDDLE_SCHOOL_CODES`]); the format places them in main
//! group 10. Main groups 29 and 39 are not in SEPLINE Table 3 and are placed
//! with vocational education, and 05 and 25 with the missing category. As in
//! SEPLINE, a record whose source (`HF_KILDE`) is 9, 10 or 18, which marks a
//! value imputed by Statistics Denmark, is missing. SEPLINE also counts persons
//! born in 1920 or earlier as missing; these functions do not see the birth
//! year. When no main group places the code, an ISCED 2011 level \[3\] does if
//! one is given, although SEPLINE advises against classifying by it.
//!
//! # Labour market
//!
//! [`LabourMarket::from_socio13`] gives the four categories of SEPLINE Table 6
//! from `SOCIO13`, and [`Occupation::from_socio13`] a finer grouping of eight.
//! Code 410 is temporarily unemployed in the first and outside the labour
//! market in the second. [`LabourMarketRule`] names the code sets of the
//! categories: SEPLINE's, and a variant that counts sickness benefit and leave
//! (220) as temporarily out and 410 as missing or other
//! ([`LabourMarket::from_socio13_by`]). [`Socio13Group`] keeps the codes apart
//! in thirteen groups of the classification's own and a missing category.
//!
//! # Cohabitation and ethnic background
//!
//! [`Cohabitation::from_codes`] follows SEPLINE Table 12 from the family type
//! and, where that does not decide, the civil status. [`Ethnicity::from_codes`]
//! follows the categories of SEPLINE Table 14 from the country of origin, the
//! ancestry type and the parents' countries of origin. [`CohabitationRule`] and
//! [`EthnicityRule`] name these and one variant of each: any recorded family
//! type decides cohabitation, and ethnic background is read from the person's
//! own country of origin alone.
//!
//! # Income
//!
//! SEPLINE's income indicator is equivalised disposable family income
//! (`FAMAEKVIVADISP_13`), averaged over the [`INCOME_YEARS`] calendar years
//! before the index year, over the years that are not missing
//! ([`in_income_window`]). Income groups such as quintiles are formed by rank
//! ([`income_group`]).
//!
//! # Parents
//!
//! A family value is the higher-ranked parent's value, the mother's on a tie
//! ([`higher_ranked`]), and for the labour market the first category in a
//! fixed precedence that either parent has ([`LabourMarket::combine`]).
//!
//! # References
//!
//! 1. Hjorth CF, Kjaerulff TM, Thomsen MK, Cronin-Fenton D, Dalton SO, Olsen MH;
//!    SEPLINE Group. SEPLINE: socioeconomic position in epidemiological
//!    research, a national guideline on Danish registry data. Clin Epidemiol.
//!    2025;17:593-624.
//! 2. Jensen VM, Rasmussen AW. Danish education registers. Scand J Public
//!    Health. 2011;39(7 Suppl):91-4.
//! 3. UNESCO Institute for Statistics. International Standard Classification of
//!    Education: ISCED 2011. Montreal: UNESCO Institute for Statistics; 2012.
//! 4. Petersson F, Baadsgaard M, Thygesen LC. Danish registers on personal
//!    labour market affiliation. Scand J Public Health. 2011;39(7 Suppl):95-8.

mod main_groups;

use std::fmt;
use std::str::FromStr;

/// A label that names no category of the classification it was parsed as.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownLabel(pub String);

impl fmt::Display for UnknownLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown label {:?}", self.0)
    }
}

impl std::error::Error for UnknownLabel {}

/// A classification whose categories are ranked, higher for a higher position.
pub trait Ranked: Copy {
    /// The rank, 0 for the missing category.
    fn rank(self) -> u8;
}

/// The higher-ranked of two parents' categories, the mother's on a tie.
#[must_use]
pub fn higher_ranked<T: Ranked>(mother: T, father: T) -> T {
    if mother.rank() >= father.rank() {
        mother
    } else {
        father
    }
}

macro_rules! labelled {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident => $label:literal, $rank:literal;)+ }) => {
        labelled!(@enum $(#[$meta])* $name { $($(#[$vmeta])* $variant => $label;)+ });

        impl Ranked for $name {
            fn rank(self) -> u8 {
                match self {
                    $(Self::$variant => $rank,)+
                }
            }
        }
    };
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident => $label:literal;)+ }) => {
        labelled!(@enum $(#[$meta])* $name { $($(#[$vmeta])* $variant => $label;)+ });
    };
    (@enum $(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident => $label:literal;)+ }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum $name {
            $($(#[$vmeta])* $variant,)+
        }

        impl $name {
            /// Every category, in the order of the type's documentation.
            pub const ALL: &'static [Self] = &[$(Self::$variant,)+];

            /// The stable label, as it is written in a table.
            #[must_use]
            pub const fn label(self) -> &'static str {
                match self {
                    $(Self::$variant => $label,)+
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.label())
            }
        }

        impl FromStr for $name {
            type Err = UnknownLabel;

            fn from_str(label: &str) -> Result<Self, Self::Err> {
                match label {
                    $($label => Ok(Self::$variant),)+
                    other => Err(UnknownLabel(other.to_owned())),
                }
            }
        }
    };
}

labelled! {
    /// Highest completed education in six levels and a missing category.
    EducationLevel {
        /// Main groups 70 and 80.
        LongHigher => "long_higher", 6;
        /// Main groups 50 and 60.
        MediumHigher => "medium_higher", 5;
        /// Main group 40.
        ShortHigher => "short_higher", 4;
        /// Main groups 29, 30, 35 and 39.
        Vocational => "vocational", 3;
        /// Main group 20 and the middle-school codes.
        UpperSecondary => "upper_secondary", 2;
        /// Main groups 10 and 15.
        Primary => "primary", 1;
        /// Not stated, imputed, or in main group 05, 25 or 90.
        Missing => "missing_vulnerable", 0;
    }
}

labelled! {
    /// Highest completed education in the categories of SEPLINE Table 3.
    EducationCategory {
        /// Higher education.
        Long => "long", 3;
        /// Upper secondary and vocational education.
        Medium => "medium", 2;
        /// Primary and lower secondary school.
        Short => "short", 1;
        /// No completed education, or none recorded.
        NoneOrMissing => "no_completed_or_missing", 0;
    }
}

labelled! {
    /// Affiliation to the labour market in the categories of SEPLINE Table 6.
    /// The ranks order [`LabourMarket::combine`]'s precedence, highest first,
    /// and are not a ranking by socioeconomic standing.
    LabourMarket {
        /// Retired (322, 323).
        Retired => "retired", 4;
        /// Outside the workforce (220, 321 and 330 under SEPLINE).
        OutsideWorkforce => "outside_workforce", 3;
        /// Temporarily unemployed (210 and 410 under SEPLINE).
        TemporarilyOut => "temporarily_out", 2;
        /// Working or studying (110 to 114, 120, 131 to 135, 139, 310).
        WorkingStudying => "working_studying", 1;
        /// Any other code, including 420 (children under 15).
        MissingOther => "missing_other", 0;
    }
}

labelled! {
    /// A set of `SOCIO13` codes for each [`LabourMarket`] category.
    LabourMarketRule {
        /// SEPLINE Table 6: 210 and 410 temporarily out, 220, 321 and 330
        /// outside the workforce.
        Sepline => "sepline";
        /// Sickness benefit and leave (220) with unemployment (210) as
        /// temporarily out, since a person on leave keeps an employment
        /// relationship; disability pension and cash benefit (321, 330)
        /// outside the workforce; 410 (other) missing or other.
        LeaveAsTemporary => "leave_as_temporary";
    }
}

labelled! {
    /// `SOCIO13` in thirteen groups that keep the codes of the classification's
    /// own groups apart, and a missing category.
    Socio13Group {
        /// Self-employed and assisting spouses (110 to 114, 120).
        SelfEmployed => "self_employed";
        /// Top management (131).
        TopManagement => "top_management";
        /// Employees at the highest level (132).
        HighLevel => "high_level";
        /// Employees at the medium level (133).
        MediumLevel => "medium_level";
        /// Employees at the basic level (134).
        BasicLevel => "basic_level";
        /// Other employees and employees not further stated (135, 139).
        OtherEmployee => "other_employee";
        /// Unemployed for at least half the year (210).
        Unemployed => "unemployed";
        /// Sickness benefit, education benefit and leave (220).
        SicknessOrLeave => "sickness_or_leave";
        /// Students (310).
        Student => "student";
        /// Disability pension (321).
        DisabilityPension => "disability_pension";
        /// Old-age pension and early retirement (322, 323).
        Retired => "retired";
        /// Cash benefit (330).
        SocialAssistance => "social_assistance";
        /// Others (410).
        Other => "other";
        /// Any other code, including 420 (children under 15), or none.
        Missing => "missing";
    }
}

labelled! {
    /// A rule for reading [`Cohabitation`] from the family type and the civil
    /// status.
    CohabitationRule {
        /// SEPLINE Table 12, as [`Cohabitation::from_codes`] gives it.
        Sepline => "sepline";
        /// Any recorded family type decides, and the civil status is read only
        /// without one; never [`Cohabitation::Unknown`].
        FamilyTypeFirst => "family_type_first";
    }
}

labelled! {
    /// A rule for reading [`Ethnicity`] from the countries of origin and the
    /// ancestry type.
    EthnicityRule {
        /// SEPLINE Table 14, as [`Ethnicity::from_codes`] gives it.
        Sepline => "sepline";
        /// The person's own country of origin alone, with the ancestry type
        /// confirming a foreign origin; never
        /// [`Ethnicity::CombinationBackground`].
        OwnOrigin => "own_origin";
    }
}

labelled! {
    /// Occupation in eight groups that split those of SEPLINE Table 6, ranked
    /// by socioeconomic standing.
    Occupation {
        /// Managers and high-level employees (131, 132).
        HighLevelEmployee => "high_level_employee", 7;
        /// Self-employed (110 to 114, 120).
        SelfEmployed => "self_employed", 6;
        /// Medium-level employees (133).
        MediumLevelEmployee => "medium_level_employee", 5;
        /// Basic-level employees (134, 135, 139).
        BasicLevelEmployee => "basic_level_employee", 4;
        /// Students (310).
        Student => "student", 3;
        /// Unemployed (210).
        Unemployed => "unemployed", 2;
        /// Outside the labour market (220, 321 to 323, 330, 410).
        OutsideLabourMarket => "outside_labour_market", 1;
        /// Any other code.
        MissingOther => "missing_other", 0;
    }
}

labelled! {
    /// Cohabitation in the categories of SEPLINE Table 12.
    Cohabitation {
        /// Living with a partner.
        Cohabiting => "cohabiting";
        /// Living without a partner.
        Single => "single_or_noncohabiting";
        /// Neither code decides.
        Unknown => "unknown";
    }
}

labelled! {
    /// Ethnic background in the categories of SEPLINE Table 14.
    Ethnicity {
        /// Danish origin.
        Danish => "danish";
        /// Danish origin with a parent of non-Danish origin.
        CombinationBackground => "combination_background";
        /// Western origin.
        Western => "western";
        /// Non-western origin.
        NonWestern => "non_western";
        /// Not known.
        Unknown => "unknown";
    }
}

/// The number of calendar years before the index year that SEPLINE's income
/// indicator averages.
pub const INCOME_YEARS: i32 = 3;

/// Whether a calendar year is one of the [`INCOME_YEARS`] years before an
/// index year, the index year itself excluded.
#[must_use]
pub const fn in_income_window(year: i32, index_year: i32) -> bool {
    year < index_year && year >= index_year - INCOME_YEARS
}

/// The number of income groups in SEPLINE's income quintiles.
pub const INCOME_GROUPS: u8 = 5;

/// The income group, from 1 for the lowest, of a value that $b$ of $n$
/// values lie strictly below: $1 + \lfloor g b / n \rfloor$ for $g$ groups.
/// Tied values share $b$ and so a group, the one of the lowest-ranked of
/// them, and with $n$ not a multiple of $g$ the group sizes differ by at most
/// one when there are no ties. `None` when $n$ is 0, $g$ is 0 or $b$ is not
/// below $n$. The arguments are $b$ = `below`, $n$ = `n` and $g$ = `groups`.
#[must_use]
pub fn income_group(below: u64, n: u64, groups: u8) -> Option<u8> {
    if groups == 0 || below >= n {
        return None;
    }
    let group = u128::from(below) * u128::from(groups) / u128::from(n);
    u8::try_from(group + 1).ok()
}

/// The HFAUDD codes of the selective middle school (realskole), which the
/// format places in main group 10 and SEPLINE Table 3 lists under medium
/// education.
pub const MIDDLE_SCHOOL_CODES: [&str; 12] = [
    "1021", "1022", "1023", "1121", "1122", "1123", "1423", "1522", "1523", "1721", "1722", "1723",
];

/// The education sources (`HF_KILDE`) that mark a value imputed by Statistics
/// Denmark.
pub const IMPUTED_SOURCES: [&str; 3] = ["9", "10", "18"];

/// The `SOCIO13` codes of working or studying, the same under every
/// [`LabourMarketRule`].
pub const WORKING_STUDYING_SOCIO13: [&str; 13] = [
    "110", "111", "112", "113", "114", "120", "131", "132", "133", "134", "135", "139", "310",
];

/// The `SOCIO13` codes of the retired, the same under every
/// [`LabourMarketRule`].
pub const RETIRED_SOCIO13: [&str; 2] = ["322", "323"];

/// The family types (`FAMILIE_TYPE`) of a couple sharing a household, married,
/// in a registered partnership or cohabiting, across both of the register's
/// codings.
pub const COHABITING_FAMILY_TYPES: [&str; 6] = ["1", "2", "3", "4", "7", "8"];

/// The family types of a person living without a partner, under
/// [`CohabitationRule::Sepline`].
pub const SINGLE_FAMILY_TYPES: [&str; 3] = ["5", "9", "10"];

/// The civil statuses (`CIVST`) read as cohabiting under
/// [`CohabitationRule::Sepline`].
pub const COHABITING_CIVIL_STATUSES: [&str; 3] = ["G", "M", "P"];

/// The civil statuses read as single under [`CohabitationRule::Sepline`].
pub const SINGLE_CIVIL_STATUSES: [&str; 6] = ["U", "S", "F", "E", "O", "L"];

/// The civil statuses read as cohabiting under
/// [`CohabitationRule::FamilyTypeFirst`]: married (`G`) and registered
/// partnership (`P`).
pub const MARRIED_CIVIL_STATUSES: [&str; 2] = ["G", "P"];

/// The ancestry types (`IE_TYPE`) of an immigrant (2) and a descendant (3).
pub const FOREIGN_ANCESTRY_TYPES: [i64; 2] = [2, 3];

/// The Statistics Denmark country codes read as Danish origin, meant to cover
/// Denmark, Greenland and the Faroe Islands as in SEPLINE Table 14. The
/// assignment of each code to a country has not been checked against the
/// Statistics Denmark country classification.
pub const DANISH_COUNTRY_CODES: [&str; 5] = ["5100", "5101", "5115", "5901", "5902"];

/// The Statistics Denmark country codes read as western origin, meant to
/// follow Statistics Denmark's classification of western countries (the format
/// `OPR_LAND_VESTLIG_SB` named in SEPLINE Table 13). It has not been checked
/// code by code against that classification. A known origin country in neither
/// list is non-western.
pub const WESTERN_COUNTRY_CODES: [&str; 46] = [
    "5104", "5105", "5106", "5107", "5108", "5109", "5110", "5111", "5116", "5120", "5124", "5126",
    "5128", "5129", "5130", "5134", "5140", "5142", "5150", "5153", "5154", "5156", "5158", "5159",
    "5160", "5164", "5170", "5174", "5176", "5180", "5182", "5184", "5314", "5390", "5397", "5399",
    "5422", "5502", "5514", "5607", "5609", "5611", "5750", "5752", "5776", "5778",
];

/// The main group of an HFAUDD code in `AUDD_HOVED_E_L1L5_K`, or `None` for a
/// code the format does not list. Code 0 is in main group 90.
#[must_use]
pub fn hfaudd_main_group(code: i64) -> Option<u8> {
    let code = u16::try_from(code).ok()?;
    main_groups::MAIN_GROUPS
        .binary_search_by_key(&code, |&(c, _)| c)
        .ok()
        .map(|i| main_groups::MAIN_GROUPS[i].1)
}

/// Every HFAUDD code that `AUDD_HOVED_E_L1L5_K` lists, with its main group,
/// sorted by code.
#[must_use]
pub fn hfaudd_main_group_table() -> &'static [(u16, u8)] {
    &main_groups::MAIN_GROUPS
}

/// One person's education record, as [`education_level`] reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct EducationRecord<'a> {
    /// `HFAUDD`, its digits as text: `"1021"` and `"01021"` are different codes
    /// to the middle-school list, and the same to the main group.
    pub hfaudd: Option<&'a str>,
    /// `HF_KILDE` as text without a float fraction, such as `"9"`.
    pub source: Option<&'a str>,
    /// The main group, where the caller has it; otherwise it is looked up.
    pub main_group: Option<i64>,
    /// An ISCED 2011 level, used only when no main group places the code.
    pub isced: Option<i64>,
}

impl<'a> EducationRecord<'a> {
    /// A record of the code alone.
    #[must_use]
    pub const fn new(hfaudd: Option<&'a str>) -> Self {
        Self {
            hfaudd,
            source: None,
            main_group: None,
            isced: None,
        }
    }

    /// The record with its education source.
    #[must_use]
    pub const fn with_source(mut self, source: Option<&'a str>) -> Self {
        self.source = source;
        self
    }

    /// The record with a main group given by the caller.
    #[must_use]
    pub const fn with_main_group(mut self, main_group: Option<i64>) -> Self {
        self.main_group = main_group;
        self
    }

    /// The record with an ISCED level.
    #[must_use]
    pub const fn with_isced(mut self, isced: Option<i64>) -> Self {
        self.isced = isced;
        self
    }
}

/// The education level of a record. The first rule that matches decides:
///
/// 1. [`EducationLevel::Missing`] when the source is imputed
///    ([`IMPUTED_SOURCES`]) or the code is absent or one of `90`, `9000` and
///    `9999`;
/// 2. [`EducationLevel::UpperSecondary`] for the middle-school codes;
/// 3. the level whose main groups contain the record's main group, or contain
///    the code itself read as a number, as when the register holds a main
///    group number in place of a code;
/// 4. the level of the ISCED code: 0 to 2 primary, 3 upper secondary, 4
///    vocational, 5 short higher, 6 medium higher, 7 and above long higher;
/// 5. [`EducationLevel::Missing`].
///
/// The main group is the record's own where it has one, otherwise that of
/// [`hfaudd_main_group`].
#[must_use]
pub fn education_level(record: &EducationRecord<'_>) -> EducationLevel {
    let code = record.hfaudd;
    if record.source.is_some_and(|s| IMPUTED_SOURCES.contains(&s))
        || code.is_none_or(|c| matches!(c, "90" | "9000" | "9999"))
    {
        return EducationLevel::Missing;
    }
    if code.is_some_and(|c| MIDDLE_SCHOOL_CODES.contains(&c)) {
        return EducationLevel::UpperSecondary;
    }
    let number = code.and_then(|c| c.parse::<i64>().ok());
    let main_group = record
        .main_group
        .or_else(|| number.and_then(hfaudd_main_group).map(i64::from));
    let in_groups = |groups: &[i64]| {
        main_group.is_some_and(|g| groups.contains(&g))
            || number.is_some_and(|n| groups.contains(&n))
    };
    let by_group = [
        (&[10, 15][..], EducationLevel::Primary),
        (&[20], EducationLevel::UpperSecondary),
        (&[29, 30, 35, 39], EducationLevel::Vocational),
        (&[40], EducationLevel::ShortHigher),
        (&[50, 60], EducationLevel::MediumHigher),
        (&[70, 80], EducationLevel::LongHigher),
    ];
    if let Some(&(_, level)) = by_group.iter().find(|(groups, _)| in_groups(groups)) {
        return level;
    }
    match record.isced {
        Some(7..) => EducationLevel::LongHigher,
        Some(6) => EducationLevel::MediumHigher,
        Some(5) => EducationLevel::ShortHigher,
        Some(4) => EducationLevel::Vocational,
        Some(3) => EducationLevel::UpperSecondary,
        Some(0..=2) => EducationLevel::Primary,
        _ => EducationLevel::Missing,
    }
}

impl EducationLevel {
    /// The category of SEPLINE Table 3 that holds the level.
    #[must_use]
    pub const fn category(self) -> EducationCategory {
        match self {
            Self::Primary => EducationCategory::Short,
            Self::UpperSecondary | Self::Vocational => EducationCategory::Medium,
            Self::ShortHigher | Self::MediumHigher | Self::LongHigher => EducationCategory::Long,
            Self::Missing => EducationCategory::NoneOrMissing,
        }
    }
}

impl LabourMarketRule {
    /// The `SOCIO13` codes of a category under the rule, its digits as text.
    /// [`LabourMarket::MissingOther`] has none: it takes every code the others
    /// do not.
    #[must_use]
    pub const fn codes(self, category: LabourMarket) -> &'static [&'static str] {
        match (self, category) {
            (_, LabourMarket::WorkingStudying) => &WORKING_STUDYING_SOCIO13,
            (_, LabourMarket::Retired) => &RETIRED_SOCIO13,
            (Self::Sepline, LabourMarket::TemporarilyOut) => &["210", "410"],
            (Self::Sepline, LabourMarket::OutsideWorkforce) => &["220", "321", "330"],
            (Self::LeaveAsTemporary, LabourMarket::TemporarilyOut) => &["210", "220"],
            (Self::LeaveAsTemporary, LabourMarket::OutsideWorkforce) => &["321", "330"],
            (_, LabourMarket::MissingOther) => &[],
        }
    }
}

impl LabourMarket {
    /// The category of a `SOCIO13` code, its digits as text, under
    /// [`LabourMarketRule::Sepline`].
    #[must_use]
    pub fn from_socio13(code: Option<&str>) -> Self {
        Self::from_socio13_by(code, LabourMarketRule::Sepline)
    }

    /// The category of a `SOCIO13` code, its digits as text, under a rule: the
    /// category whose [`LabourMarketRule::codes`] hold the code, and
    /// [`LabourMarket::MissingOther`] for any other code or none.
    #[must_use]
    pub fn from_socio13_by(code: Option<&str>, rule: LabourMarketRule) -> Self {
        code.and_then(|code| {
            Self::ALL
                .iter()
                .copied()
                .find(|&category| rule.codes(category).contains(&code))
        })
        .unwrap_or(Self::MissingOther)
    }

    /// The family's category: the first of retired, outside the workforce,
    /// temporarily out and working or studying that either parent has. This is
    /// a precedence, so one retired parent makes the family retired whatever
    /// the other parent's category.
    #[must_use]
    pub fn combine(mother: Self, father: Self) -> Self {
        higher_ranked(mother, father)
    }
}

impl Occupation {
    /// The group of a `SOCIO13` code, its digits as text.
    #[must_use]
    pub fn from_socio13(code: Option<&str>) -> Self {
        match code {
            Some("110" | "111" | "112" | "113" | "114" | "120") => Self::SelfEmployed,
            Some("131" | "132") => Self::HighLevelEmployee,
            Some("133") => Self::MediumLevelEmployee,
            Some("134" | "135" | "139") => Self::BasicLevelEmployee,
            Some("310") => Self::Student,
            Some("210") => Self::Unemployed,
            Some("220" | "321" | "322" | "323" | "330" | "410") => Self::OutsideLabourMarket,
            _ => Self::MissingOther,
        }
    }
}

impl Socio13Group {
    /// The `SOCIO13` codes of the group, its digits as text.
    /// [`Socio13Group::Missing`] has none: it takes every code the others do
    /// not.
    #[must_use]
    pub const fn codes(self) -> &'static [&'static str] {
        match self {
            Self::SelfEmployed => &["110", "111", "112", "113", "114", "120"],
            Self::TopManagement => &["131"],
            Self::HighLevel => &["132"],
            Self::MediumLevel => &["133"],
            Self::BasicLevel => &["134"],
            Self::OtherEmployee => &["135", "139"],
            Self::Unemployed => &["210"],
            Self::SicknessOrLeave => &["220"],
            Self::Student => &["310"],
            Self::DisabilityPension => &["321"],
            Self::Retired => &RETIRED_SOCIO13,
            Self::SocialAssistance => &["330"],
            Self::Other => &["410"],
            Self::Missing => &[],
        }
    }

    /// The group of a `SOCIO13` code, its digits as text:
    /// [`Socio13Group::Missing`] for any code no group holds, or none.
    #[must_use]
    pub fn from_socio13(code: Option<&str>) -> Self {
        code.and_then(|code| {
            Self::ALL
                .iter()
                .copied()
                .find(|group| group.codes().contains(&code))
        })
        .unwrap_or(Self::Missing)
    }

    /// Whether the group is one of employees (131 to 135, 139).
    #[must_use]
    pub const fn is_employee(self) -> bool {
        matches!(
            self,
            Self::TopManagement
                | Self::HighLevel
                | Self::MediumLevel
                | Self::BasicLevel
                | Self::OtherEmployee
        )
    }
}

impl Cohabitation {
    /// Cohabitation from the family type (`FAMILIE_TYPE`, its digits as text)
    /// and the civil status (`CIVST`, compared trimmed and upper-cased), under
    /// [`CohabitationRule::Sepline`].
    ///
    /// The family type decides when it is one of [`COHABITING_FAMILY_TYPES`]
    /// (cohabiting) or [`SINGLE_FAMILY_TYPES`] (single). Otherwise a civil
    /// status in [`COHABITING_CIVIL_STATUSES`] is cohabiting and one in
    /// [`SINGLE_CIVIL_STATUSES`] single. `M` and `S` are not among the civil
    /// status codes of SEPLINE Table 12. Status `G` includes separated
    /// persons. Anything else, including `D` (deceased) and `9` (not stated),
    /// is unknown.
    #[must_use]
    pub fn from_codes(family_type: Option<&str>, civil_status: Option<&str>) -> Self {
        if let Some(family) = family_type {
            if COHABITING_FAMILY_TYPES.contains(&family) {
                return Self::Cohabiting;
            }
            if SINGLE_FAMILY_TYPES.contains(&family) {
                return Self::Single;
            }
        }
        match civil_status.map(|s| s.trim().to_uppercase()).as_deref() {
            Some(s) if COHABITING_CIVIL_STATUSES.contains(&s) => Self::Cohabiting,
            Some(s) if SINGLE_CIVIL_STATUSES.contains(&s) => Self::Single,
            _ => Self::Unknown,
        }
    }

    /// Cohabitation from the family type and the civil status under a rule.
    ///
    /// Under [`CohabitationRule::FamilyTypeFirst`] any recorded family type
    /// decides: one of [`COHABITING_FAMILY_TYPES`] is cohabiting and any other
    /// single. Without a family type, a civil status in
    /// [`MARRIED_CIVIL_STATUSES`], compared upper-cased and not trimmed, is
    /// cohabiting, and anything else, no status included, single. Civil status
    /// `G` includes separated persons, who therefore count as cohabiting.
    #[must_use]
    pub fn from_codes_by(
        family_type: Option<&str>,
        civil_status: Option<&str>,
        rule: CohabitationRule,
    ) -> Self {
        match rule {
            CohabitationRule::Sepline => Self::from_codes(family_type, civil_status),
            CohabitationRule::FamilyTypeFirst => {
                let cohabiting = match family_type {
                    Some(family) => COHABITING_FAMILY_TYPES.contains(&family),
                    None => civil_status.is_some_and(|s| {
                        MARRIED_CIVIL_STATUSES.contains(&s.to_uppercase().as_str())
                    }),
                };
                if cohabiting {
                    Self::Cohabiting
                } else {
                    Self::Single
                }
            }
        }
    }
}

/// A country of origin that is recorded, an empty code counting as none.
fn known(country: Option<&str>) -> Option<&str> {
    country.filter(|c| !c.is_empty())
}

fn danish(country: &str) -> bool {
    DANISH_COUNTRY_CODES.contains(&country)
}

impl Ethnicity {
    /// Ethnic background from the person's country of origin (`OPR_LAND`, as
    /// text without a float fraction), ancestry type (`IE_TYPE`: 1 Danish
    /// origin, 2 immigrant, 3 descendant) and the parents' countries of
    /// origin. The first rule that matches decides:
    ///
    /// - western: a known origin country that is not Danish and is in
    ///   [`WESTERN_COUNTRY_CODES`];
    /// - non-western: any other known origin country that is not Danish;
    /// - combination background: Danish origin, by country or by ancestry type
    ///   1, and at least one parent with a known origin country that is not
    ///   Danish;
    /// - Danish: Danish origin otherwise;
    /// - unknown: everything else, including an immigrant or descendant with no
    ///   origin country.
    ///
    /// SEPLINE's combination category needs one Danish parent and one
    /// non-Danish parent; here one non-Danish parent is enough. The ancestry
    /// type is read only for a person without a known origin country.
    #[must_use]
    pub fn from_codes(
        origin: Option<&str>,
        ancestry: Option<i64>,
        mother_origin: Option<&str>,
        father_origin: Option<&str>,
    ) -> Self {
        let origin = known(origin);
        if let Some(country) = origin.filter(|&c| !danish(c)) {
            return if WESTERN_COUNTRY_CODES.contains(&country) {
                Self::Western
            } else {
                Self::NonWestern
            };
        }
        let child_danish = origin.is_some() || ancestry == Some(1);
        let parent_non_danish = [mother_origin, father_origin]
            .into_iter()
            .any(|c| known(c).is_some_and(|c| !danish(c)));
        match (child_danish, parent_non_danish) {
            (true, true) => Self::CombinationBackground,
            (true, false) => Self::Danish,
            (false, _) => Self::Unknown,
        }
    }

    /// Ethnic background under a rule, from the same codes as
    /// [`Ethnicity::from_codes`].
    ///
    /// Under [`EthnicityRule::OwnOrigin`] the parents' countries are not read.
    /// The first rule that matches decides:
    ///
    /// - Danish: an origin country in [`DANISH_COUNTRY_CODES`], whatever the
    ///   ancestry type;
    /// - western or non-western: a known origin country for an immigrant or a
    ///   descendant ([`FOREIGN_ANCESTRY_TYPES`]), by [`WESTERN_COUNTRY_CODES`];
    /// - unknown: everything else, including a foreign origin country with any
    ///   other ancestry type, and no origin country.
    ///
    /// A person of Danish origin with a parent of foreign origin is Danish.
    #[must_use]
    pub fn from_codes_by(
        origin: Option<&str>,
        ancestry: Option<i64>,
        mother_origin: Option<&str>,
        father_origin: Option<&str>,
        rule: EthnicityRule,
    ) -> Self {
        match rule {
            EthnicityRule::Sepline => {
                Self::from_codes(origin, ancestry, mother_origin, father_origin)
            }
            EthnicityRule::OwnOrigin => match known(origin) {
                Some(country) if danish(country) => Self::Danish,
                Some(country) if ancestry.is_some_and(|a| FOREIGN_ANCESTRY_TYPES.contains(&a)) => {
                    if WESTERN_COUNTRY_CODES.contains(&country) {
                        Self::Western
                    } else {
                        Self::NonWestern
                    }
                }
                _ => Self::Unknown,
            },
        }
    }
}

#[cfg(test)]
mod tests;
