//! SHAK codes, the hospital and department codes of the patient register, and
//! the translation of LPR3's SOR units to them.
//!
//! A SHAK code (Sundhedsvæsenets Afdelingsklassifikation) starts with four
//! characters for the hospital, and its first seven characters name the
//! department. LPR2 records the hospital and the department in two columns,
//! `C_SGH` and `C_AFD`, and the department column holds either the whole
//! seven-character code or only the three characters after the hospital;
//! [`read_department`] tells which. LPR3 records the organisational unit as a
//! SOR code (Sundhedsvæsenets Organisationsregister), which [`SorTranslator`]
//! translates to a SHAK code through the SOR extract, walking up to a parent
//! unit when a unit below department level has no SHAK code of its own, and
//! through the organisation register for units the extract does not translate.
//!
//! Text is compared trimmed, and a blank value is missing.
//!
//! # Choosing a version
//!
//! The SOR extract and the organisation register hold several versions of a
//! unit, each with a validity period. The version used for a contact is the
//! one valid on the contact date, a missing bound being open. When no version
//! is valid the latest one is used, so a contact dated after a unit closed
//! keeps the unit's last code. The order among versions is given for each
//! lookup below; a missing value sorts after every recorded one, whether the
//! order is ascending or descending.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::str::FromStr;

use epistat_core::Day;

use crate::sep::UnknownLabel;

/// Characters of a SHAK hospital code.
pub const HOSPITAL_LENGTH: usize = 4;
/// Characters of a SHAK department code, hospital included.
pub const DEPARTMENT_LENGTH: usize = 7;
/// The most steps taken from a SOR unit towards its root to find a SHAK code.
pub const MAX_PARENT_DEPTH: usize = 8;

/// A register text value trimmed, with a blank value read as missing.
#[must_use]
pub fn clean(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

fn prefix(code: &str, length: usize) -> Option<&str> {
    code.char_indices()
        .nth(length)
        .map(|(end, _)| &code[..end])
        .or_else(|| (code.chars().count() == length).then_some(code))
}

/// The hospital of a SHAK code: its first [`HOSPITAL_LENGTH`] characters, or
/// `None` for a shorter code.
#[must_use]
pub fn hospital(shak: &str) -> Option<&str> {
    prefix(shak, HOSPITAL_LENGTH)
}

/// The department of a SHAK code: its first [`DEPARTMENT_LENGTH`] characters,
/// or `None` for a shorter code.
#[must_use]
pub fn department(shak: &str) -> Option<&str> {
    prefix(shak, DEPARTMENT_LENGTH)
}

/// How an LPR2 department code is read next to its hospital code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DepartmentRead {
    /// The department column holds the seven-character code, starting with
    /// the hospital.
    SevenCharacter,
    /// The department column holds the characters after the hospital, and
    /// the two together are seven characters.
    Concatenated,
    /// The department fits neither reading.
    Malformed,
    /// No department is recorded.
    NoDepartment,
    /// A department is recorded but no hospital, and the department is not
    /// read on its own.
    NoHospital,
}

impl DepartmentRead {
    /// Every value, in the order of the type's documentation.
    pub const ALL: &'static [Self] = &[
        Self::SevenCharacter,
        Self::Concatenated,
        Self::Malformed,
        Self::NoDepartment,
        Self::NoHospital,
    ];

    /// The stable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::SevenCharacter => "seven_character",
            Self::Concatenated => "concatenated",
            Self::Malformed => "malformed",
            Self::NoDepartment => "no_department",
            Self::NoHospital => "no_hospital",
        }
    }
}

impl fmt::Display for DepartmentRead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

impl FromStr for DepartmentRead {
    type Err = UnknownLabel;

    fn from_str(label: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|read| read.label() == label)
            .ok_or_else(|| UnknownLabel(label.to_owned()))
    }
}

/// How the department code is read next to the hospital code, both cleaned
/// with [`clean`]. The readings are tried in the order: no department, the
/// seven-character code (which needs a hospital it starts with), no hospital,
/// the concatenation, malformed.
#[must_use]
pub fn read_department(hospital: Option<&str>, department: Option<&str>) -> DepartmentRead {
    let Some(department) = department else {
        return DepartmentRead::NoDepartment;
    };
    let length = department.chars().count();
    let Some(hospital) = hospital else {
        return DepartmentRead::NoHospital;
    };
    if length == DEPARTMENT_LENGTH && department.starts_with(hospital) {
        DepartmentRead::SevenCharacter
    } else if hospital.chars().count() + length == DEPARTMENT_LENGTH {
        DepartmentRead::Concatenated
    } else {
        DepartmentRead::Malformed
    }
}

/// The seven-character department code from the hospital and department
/// columns, both cleaned with [`clean`], or `None` when
/// [`read_department`] finds neither reading.
#[must_use]
pub fn department_code(hospital: Option<&str>, department: Option<&str>) -> Option<String> {
    match read_department(hospital, department) {
        DepartmentRead::SevenCharacter => department.map(str::to_owned),
        DepartmentRead::Concatenated => Some(format!("{}{}", hospital?, department?)),
        _ => None,
    }
}

/// One version of a unit in the SOR extract.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SorVersion {
    /// The SOR code of the unit.
    pub code: String,
    /// The unit's SHAK code, if it has one.
    pub shak: Option<String>,
    /// The SOR code of the unit's parent.
    pub parent: Option<String>,
    /// The first day of the version.
    pub valid_from: Option<Day>,
    /// The last day of the version.
    pub valid_to: Option<Day>,
    /// The day the version was last changed.
    pub last_changed: Option<Day>,
}

/// One row of the organisation register (`organisationer`), with the SHAK
/// columns as delivered.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OrganisationRow {
    /// The SOR code of the unit.
    pub code: String,
    /// The hospital SHAK column.
    pub hospital_shak: Option<String>,
    /// The department SHAK column, read against the hospital as LPR2's is.
    pub department_shak: Option<String>,
    /// The section SHAK column. A row without one describes a department.
    pub section_shak: Option<String>,
    /// The main specialty (`hovedspeciale`).
    pub main_specialty: Option<String>,
    /// The first day of the row.
    pub valid_from: Option<Day>,
    /// The last day of the row.
    pub valid_to: Option<Day>,
    /// The day the unit closed, used as the last day when `valid_to` is
    /// missing.
    pub closed_date: Option<Day>,
}

/// Which source translated a SOR unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SorRoute {
    /// The unit's own version in the SOR extract.
    Direct,
    /// An ancestor's version in the SOR extract.
    Parent,
    /// The organisation register.
    Organisations,
}

impl SorRoute {
    /// The stable label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Parent => "parent",
            Self::Organisations => "organisationer",
        }
    }
}

impl fmt::Display for SorRoute {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// A SOR unit's SHAK code and the source that gave it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translation {
    /// The SHAK code, cleaned.
    pub shak: String,
    /// Where it came from.
    pub route: SorRoute,
}

fn valid(day: Day, from: Option<Day>, to: Option<Day>) -> bool {
    from.is_none_or(|from| from <= day) && to.is_none_or(|to| day <= to)
}

fn descending<T: Ord>(a: Option<T>, b: Option<T>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => b.cmp(&a),
        (a, b) => b.is_none().cmp(&a.is_none()).reverse(),
    }
}

fn ascending<T: Ord>(a: Option<T>, b: Option<T>) -> Ordering {
    match (a, b) {
        (Some(a), Some(b)) => a.cmp(&b),
        (a, b) => b.is_none().cmp(&a.is_none()).reverse(),
    }
}

/// The version that applies on `day`: valid ones first, then `rank`.
fn choose<T>(
    versions: &[T],
    day: Day,
    bounds: impl Fn(&T) -> (Option<Day>, Option<Day>),
    rank: impl Fn(&T, &T) -> Ordering,
) -> Option<&T> {
    versions.iter().min_by(|a, b| {
        let (af, at) = bounds(a);
        let (bf, bt) = bounds(b);
        valid(day, bf, bt)
            .cmp(&valid(day, af, at))
            .then_with(|| rank(a, b))
    })
}

struct CleanSor {
    shak: Option<String>,
    parent: Option<String>,
    valid_from: Option<Day>,
    valid_to: Option<Day>,
    last_changed: Option<Day>,
}

struct CleanOrganisation {
    hospital: Option<String>,
    department: Option<String>,
    is_department_row: bool,
    specialty: Option<String>,
    valid_from: Option<Day>,
    valid_to: Option<Day>,
}

fn owned(value: Option<&str>) -> Option<String> {
    clean(value).map(str::to_owned)
}

/// Translates SOR units to SHAK codes on a date.
///
/// Built once from the SOR extract and the organisation register, either of
/// which may be absent, it answers [`SorTranslator::translate`] for each
/// unit and date and [`SorTranslator::department_specialty`] for each
/// department and date.
pub struct SorTranslator {
    sor: HashMap<String, Vec<CleanSor>>,
    by_unit: HashMap<String, Vec<CleanOrganisation>>,
    by_department: HashMap<String, Vec<CleanOrganisation>>,
}

impl SorTranslator {
    /// A translator over the SOR extract's versions and the organisation
    /// register's rows. Rows without a SOR code are left out.
    #[must_use]
    pub fn new(sor: &[SorVersion], organisations: &[OrganisationRow]) -> Self {
        let mut by_code: HashMap<String, Vec<CleanSor>> = HashMap::new();
        for version in sor {
            let Some(code) = clean(Some(&version.code)) else {
                continue;
            };
            by_code.entry(code.to_owned()).or_default().push(CleanSor {
                shak: owned(version.shak.as_deref()),
                parent: owned(version.parent.as_deref()),
                valid_from: version.valid_from,
                valid_to: version.valid_to,
                last_changed: version.last_changed,
            });
        }
        let mut by_unit: HashMap<String, Vec<CleanOrganisation>> = HashMap::new();
        let mut by_department: HashMap<String, Vec<CleanOrganisation>> = HashMap::new();
        for row in organisations {
            let hospital_shak = clean(row.hospital_shak.as_deref());
            let department_shak = clean(row.department_shak.as_deref());
            let make = || CleanOrganisation {
                hospital: hospital_shak.and_then(hospital).map(str::to_owned),
                department: department_code(hospital_shak, department_shak),
                is_department_row: clean(row.section_shak.as_deref()).is_none(),
                specialty: owned(row.main_specialty.as_deref()),
                valid_from: row.valid_from,
                valid_to: row.valid_to.or(row.closed_date),
            };
            let entry = make();
            if let Some(department) = entry.department.clone() {
                by_department.entry(department).or_default().push(make());
            }
            if let Some(code) = clean(Some(&row.code))
                && entry.hospital.is_some()
            {
                by_unit.entry(code.to_owned()).or_default().push(entry);
            }
        }
        Self {
            sor: by_code,
            by_unit,
            by_department,
        }
    }

    /// The SHAK code of a SOR unit on a day, or `None` when neither source
    /// translates it.
    ///
    /// In the SOR extract the unit's version is chosen by validity, then the
    /// latest `valid_from`, the latest `last_changed`, the lowest SHAK code
    /// and the lowest parent. A version without a SHAK code passes the lookup
    /// to its parent, chosen on the same day in the same way, up to
    /// [`MAX_PARENT_DEPTH`] steps and not to the unit itself. A unit the
    /// extract does not translate is looked up in the organisation register
    /// among rows with a hospital: department rows first, then by validity,
    /// the latest `valid_from` and the lowest SHAK code. The code there is the
    /// row's department code, or its hospital code when the row has no
    /// department.
    #[must_use]
    pub fn translate(&self, unit: &str, day: Day) -> Option<Translation> {
        let mut code = clean(Some(unit))?;
        for level in 0..=MAX_PARENT_DEPTH {
            let Some(versions) = self.sor.get(code) else {
                break;
            };
            let chosen = choose(
                versions,
                day,
                |v| (v.valid_from, v.valid_to),
                |a, b| {
                    descending(a.valid_from, b.valid_from)
                        .then_with(|| descending(a.last_changed, b.last_changed))
                        .then_with(|| ascending(a.shak.as_deref(), b.shak.as_deref()))
                        .then_with(|| ascending(a.parent.as_deref(), b.parent.as_deref()))
                },
            )?;
            if let Some(shak) = &chosen.shak {
                let route = if level == 0 {
                    SorRoute::Direct
                } else {
                    SorRoute::Parent
                };
                return Some(Translation {
                    shak: shak.clone(),
                    route,
                });
            }
            match chosen.parent.as_deref() {
                Some(parent) if parent != code => code = parent,
                _ => break,
            }
        }
        let rows = self.by_unit.get(clean(Some(unit))?)?;
        let shak =
            |row: &CleanOrganisation| row.department.clone().or_else(|| row.hospital.clone());
        let chosen = choose(
            rows,
            day,
            |r| (r.valid_from, r.valid_to),
            |a, b| {
                b.is_department_row
                    .cmp(&a.is_department_row)
                    .then_with(|| descending(a.valid_from, b.valid_from))
                    .then_with(|| ascending(shak(a), shak(b)))
            },
        )?;
        Some(Translation {
            shak: shak(chosen)?,
            route: SorRoute::Organisations,
        })
    }

    /// The main specialty of a seven-character department on a day, from the
    /// organisation register, or `None` when the register has no row for the
    /// department. The inner value is `None` when the chosen row has no
    /// specialty.
    ///
    /// Department rows come first, then rows with a specialty, then by
    /// validity, the latest `valid_from` and the lowest specialty.
    #[must_use]
    pub fn department_specialty(&self, department: &str, day: Day) -> Option<Option<&str>> {
        let rows = self.by_department.get(department)?;
        let chosen = choose(
            rows,
            day,
            |r| (r.valid_from, r.valid_to),
            |a, b| {
                b.is_department_row
                    .cmp(&a.is_department_row)
                    .then_with(|| b.specialty.is_some().cmp(&a.specialty.is_some()))
                    .then_with(|| descending(a.valid_from, b.valid_from))
                    .then_with(|| ascending(a.specialty.as_deref(), b.specialty.as_deref()))
            },
        )?;
        Some(chosen.specialty.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_days::*;

    #[test]
    fn departments_are_read_next_to_their_hospital() {
        assert_eq!(
            read_department(Some("1301"), Some("1301011")),
            DepartmentRead::SevenCharacter
        );
        assert_eq!(
            read_department(Some("1301"), Some("011")),
            DepartmentRead::Concatenated
        );
        assert_eq!(
            department_code(Some("1301"), Some("011")).as_deref(),
            Some("1301011")
        );
        assert_eq!(
            read_department(Some("1301"), Some("1401011")),
            DepartmentRead::Malformed
        );
        assert_eq!(
            read_department(None, Some("011")),
            DepartmentRead::NoHospital
        );
        assert_eq!(read_department(None, None), DepartmentRead::NoDepartment);
        assert_eq!(hospital("130"), None);
        assert_eq!(department("1301011X"), Some("1301011"));
        assert_eq!(clean(Some("  ")), None);
    }

    fn sor(
        code: &str,
        shak: Option<&str>,
        parent: Option<&str>,
        from: i64,
        to: Option<i64>,
    ) -> SorVersion {
        SorVersion {
            code: code.into(),
            shak: shak.map(Into::into),
            parent: parent.map(Into::into),
            valid_from: Some(uday(from)),
            valid_to: to.map(uday),
            last_changed: None,
        }
    }

    #[test]
    fn units_are_translated_directly_through_parents_and_by_date() {
        let translator = SorTranslator::new(
            &[
                sor("1", Some("1301011"), None, 0, Some(99)),
                sor("1", Some("1301022"), None, 100, None),
                sor("2", None, Some("1"), 0, None),
                sor("3", None, Some("3"), 0, None),
            ],
            &[],
        );
        let direct = translator.translate("1", uday(50)).expect("translated");
        assert_eq!(
            (direct.shak.as_str(), direct.route),
            ("1301011", SorRoute::Direct)
        );
        assert_eq!(
            translator
                .translate("2", uday(150))
                .expect("translated")
                .shak,
            "1301022"
        );
        assert_eq!(
            translator
                .translate("2", uday(150))
                .expect("translated")
                .route,
            SorRoute::Parent
        );
        assert_eq!(translator.translate("3", uday(0)), None);
        // No version is valid before day 0, and the latest is used.
        assert_eq!(
            translator
                .translate("1", uday(-5))
                .expect("translated")
                .shak,
            "1301022"
        );
    }

    #[test]
    fn the_organisation_register_fills_in_and_gives_specialties() {
        let row = |section: Option<&str>, specialty: Option<&str>| OrganisationRow {
            code: "9".into(),
            hospital_shak: Some("1301".into()),
            department_shak: Some("011".into()),
            section_shak: section.map(Into::into),
            main_specialty: specialty.map(Into::into),
            valid_from: Some(uday(0)),
            valid_to: None,
            closed_date: Some(uday(10)),
        };
        let translator =
            SorTranslator::new(&[], &[row(Some("x"), Some("b")), row(None, Some("a"))]);
        let found = translator.translate("9", uday(5)).expect("translated");
        assert_eq!(
            (found.shak.as_str(), found.route),
            ("1301011", SorRoute::Organisations)
        );
        assert_eq!(
            translator.department_specialty("1301011", uday(5)),
            Some(Some("a"))
        );
        assert_eq!(translator.department_specialty("1301012", uday(5)), None);
    }
}
