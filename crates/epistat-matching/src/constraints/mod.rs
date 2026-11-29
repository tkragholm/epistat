//! Constraints a case and a control must satisfy to be matched.
//!
//! [`Constraint`] is one rule on a pair and [`ConstraintGroup`] a list of
//! them, as a tuple, an array, a `Vec` or [`Chained`] groups. The rules here
//! are built from field names and values: equal strata, a date window, a
//! caliper on a numeric field, being alive or resident on the index date, and
//! the exclusion of pairs that share a value. [`ExactMatchConstraint`] and
//! [`CaliperConstraint`] are the rules a job adds for its exact matches and its
//! distance caliper.

mod rules;

pub use rules::{
    CaliperConstraint, Chained, Constraint, ConstraintContext, ConstraintGroup,
    ExactMatchConstraint,
};
pub(crate) use rules::{
    FieldValueSource, NoSelfMatchConstraint, RefusesFromDate, ReplacementConstraint,
    ResidenceSpellSource, StatusRule, StatusRuleKind, UniqueKeyConstraint, UsedControlsVec,
    build_strata_values, caliper_allows, unique_value,
};

use crate::matching::{CachedSlot, MatchingRecord, RoleIndexedRecord, SlotCache};
use chrono::NaiveDate;
use std::marker::PhantomData;

/// Equal values of one key of the strata map, refused under `gender_mismatch`.
///
/// This is [`ExactMatchConstraint::on_key`] with that reason.
#[doc(hidden)]
#[deprecated(
    note = "use ExactMatchConstraint::on_key(key), with .allowing_unknown() for allow_unknown \
            and .with_reason(\"gender_mismatch\") to keep the reason; removed in 0.4.0"
)]
pub struct GenderMatch {
    /// The strata key whose values must agree.
    pub key: String,
    /// Whether a pair is allowed when either unit has no value.
    pub allow_unknown: bool,
}

#[expect(deprecated, reason = "the released constraint, kept for one release")]
impl GenderMatch {
    /// The "sex" key; a pair is refused when either unit has no value.
    #[must_use]
    pub fn same_as_case() -> Self {
        Self::on_key("sex")
    }

    /// The "sex" key; a pair where either unit has no value is allowed.
    #[must_use]
    pub fn same_as_case_or_unknown() -> Self {
        Self {
            allow_unknown: true,
            ..Self::on_key("sex")
        }
    }

    /// A key of the caller's; a pair is refused when either unit has no value.
    #[must_use]
    pub fn on_key(key: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            allow_unknown: false,
        }
    }
}

#[expect(deprecated, reason = "the released constraint, kept for one release")]
impl<R: MatchingRecord> Constraint<R> for GenderMatch {
    fn reason(&self) -> &'static str {
        "gender_mismatch"
    }

    fn allows(&self, case: &R, control: &R, _ctx: &ConstraintContext<'_>) -> bool {
        rules::key_agrees(case, control, &self.key, self.allow_unknown)
    }
}

/// Constraint that refuses a pair whose units have the same value of a field.
///
/// This is `antiexact` in `matchit()`: two units with the same value of the
/// variable are not paired. The field is a categorical value in the strata map
/// ([`Self::on_key`]) or a named numeric field ([`Self::on_numeric`]). A unit
/// that has no value for the field shares it with nobody, so a pair is refused
/// only when both units have a value and the values are equal. Numeric values
/// are equal when they are the same number.
///
/// Same family is the case `on_key("family_id")`.
pub struct AntiExact {
    field: AntiExactField,
}

enum AntiExactField {
    Key(String),
    Numeric(String),
}

impl AntiExact {
    /// Units must differ on this key of the strata map.
    #[must_use]
    pub fn on_key(key: impl Into<String>) -> Self {
        Self {
            field: AntiExactField::Key(key.into()),
        }
    }

    /// Units must differ on this numeric field.
    #[must_use]
    pub fn on_numeric(field: impl Into<String>) -> Self {
        Self {
            field: AntiExactField::Numeric(field.into()),
        }
    }
}

impl<R: MatchingRecord> Constraint<R> for AntiExact {
    fn reason(&self) -> &'static str {
        "antiexact"
    }

    #[expect(
        clippy::float_cmp,
        reason = "a numeric antiexact field is categorical: equal means the same number"
    )]
    fn allows(&self, case: &R, control: &R, _ctx: &ConstraintContext<'_>) -> bool {
        match &self.field {
            AntiExactField::Key(key) => match (case.stratum(key), control.stratum(key)) {
                (Some(left), Some(right)) => left != right,
                _ => true,
            },
            AntiExactField::Numeric(name) => match (case.numeric(name), control.numeric(name)) {
                (Some(left), Some(right)) => left != right,
                _ => true,
            },
        }
    }
}

/// The sample standard deviation of a numeric field over two groups together.
///
/// This is the scale `matchit()` uses for a caliper in standard deviation
/// units (`std.caliper = TRUE`): the standard deviation of the variable over
/// all units in the data, before matching, with `n - 1` in the denominator.
/// Units without a finite value are left out. `None` when fewer than two units
/// have a value.
///
/// A caliper of `k` standard deviations on the field is
/// `caliper_on_field(field, k * sd)`. Units that common-support trimming
/// removes should be left out of `cases` and `controls` first, as
/// `matchit()` leaves out discarded units.
#[must_use]
pub fn numeric_field_sd<R: MatchingRecord>(
    anchors: &[R],
    candidates: &[R],
    field: &str,
) -> Option<f64> {
    let values: Vec<f64> = anchors
        .iter()
        .chain(candidates)
        .filter_map(|record| record.numeric(field))
        .filter(|value| value.is_finite())
        .collect();
    sample_sd(&values)
}

/// The sample standard deviation, two-pass, or `None` for fewer than two values.
pub(crate) fn sample_sd(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sum_sq: f64 = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum();
    Some((sum_sq / (n - 1.0)).sqrt())
}

/// What a caliper does when a record does not carry the value.
///
/// It is a choice of the caller, with [`Self::Refuse`] as the default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaliperMissing {
    /// Refuse the pair. An unverifiable constraint has not been satisfied.
    ///
    /// The default: a caliper is a claim about how close two records are, and
    /// a value nobody recorded supports no such claim.
    #[default]
    Refuse,
    /// Two records both missing the value satisfy the caliper; one missing and
    /// one present does not.
    ///
    /// Missingness is then a stratum of its own, as when exact matching gives
    /// "unknown" its own level. Two children with no recorded father are alike
    /// in that respect, and pairing one of them with a child whose father is
    /// recorded is the comparison the caliper is there to prevent. A record
    /// missing the value can only match another missing it, so the constraint
    /// still binds, on a smaller pool.
    MatchMissing,
}

/// The released name of [`CaliperMissing`].
#[doc(hidden)]
#[deprecated(note = "use CaliperMissing; removed in 0.4.0")]
pub type MissingPolicy = CaliperMissing;

/// Constraint that ensures a numeric field is within a certain caliper window.
///
/// This is a generic version of [`DateWindow`] that works on any numeric value.
pub struct Caliper<R, F> {
    selector: F,
    window: f64,
    reason: &'static str,
    missing: CaliperMissing,
    _marker: std::marker::PhantomData<R>,
}

impl<R, F> Caliper<R, F>
where
    F: Fn(&R) -> Option<f64> + Send + Sync,
{
    /// Create a caliper constraint on a specific numeric field.
    pub const fn on(selector: F, window: f64) -> Self {
        Self {
            selector,
            window,
            reason: "caliper_mismatch",
            missing: CaliperMissing::Refuse,
            _marker: std::marker::PhantomData,
        }
    }

    /// Choose what happens when a record does not carry the value.
    #[must_use]
    pub const fn on_missing(mut self, policy: CaliperMissing) -> Self {
        self.missing = policy;
        self
    }

    crate::impl_with_reason!();
}

/// A caliper on a named numeric field, for callers configuring N of them.
///
/// [`Caliper::on`] takes a selector, which means a caller wiring calipers from
/// configuration has to write one closure per field at compile time. This is the
/// same constraint addressed by NAME, so a list of `(field, window)` pairs read
/// from a config file becomes a list of constraints.
///
/// The field is read through [`MatchingRecord::numeric`], and a record that does
/// not carry it refuses the pair, since an unverifiable constraint has not been
/// satisfied. [`Caliper::on_missing`] changes that when a study's convention is
/// that unknown matches unknown.
///
/// The returned caliper owns its field name, so `use<R>` states that the opaque
/// type captures only `R`. Without it a caller passing a `&str` would get back
/// a caliper borrowing it, which could not be returned from the function that
/// built it.
#[must_use]
pub fn caliper_on_field<R: MatchingRecord>(
    field: &str,
    window: f64,
) -> Caliper<R, impl Fn(&R) -> Option<f64> + Send + Sync + use<R>> {
    let field = FieldReader::new(field);
    Caliper::on(move |record: &R| field.read(record), window)
}

/// Reads one numeric field of many records, finding its slot once for every
/// table the records are rows of, so that a field is then read by position
/// and not by name. A record that is not a row of a table is read by name.
struct FieldReader {
    name: String,
    slots: SlotCache,
}

impl FieldReader {
    fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            slots: SlotCache::default(),
        }
    }

    fn read<R: MatchingRecord>(&self, record: &R) -> Option<f64> {
        let Some(table) = record.numeric_table() else {
            return record.numeric(&self.name);
        };
        match self.slots.slot(table, || record.numeric_slot(&self.name)) {
            CachedSlot::At(slot) => record.numeric_in_slot(slot),
            CachedSlot::Absent => None,
            CachedSlot::ByName => record.numeric(&self.name),
        }
    }
}

impl<R: MatchingRecord, F> Constraint<R> for Caliper<R, F>
where
    F: Fn(&R) -> Option<f64> + Send + Sync,
{
    fn reason(&self) -> &'static str {
        self.reason
    }

    fn allows(&self, case: &R, control: &R, _ctx: &ConstraintContext<'_>) -> bool {
        // Both missing: alike in the one respect the caliper can see, if the
        // caller has said so. One missing and one present is refused either
        // way, which is the comparison a caliper exists to prevent.
        caliper_allows(
            (self.selector)(case),
            (self.selector)(control),
            self.window,
            self.missing == CaliperMissing::MatchMissing,
        )
    }

    fn check(&self) -> Result<(), crate::Error> {
        if self.window.is_finite() && self.window >= 0.0 {
            Ok(())
        } else {
            Err(crate::Error::Input(epistat_core::InputError::Domain {
                what: "caliper window",
                value: self.window,
                domain: "[0, inf)",
                row: None,
            }))
        }
    }

    fn status_rule(&self) -> Option<StatusRule<'_, R>> {
        Some(StatusRule(StatusRuleKind::ComparesValues {
            reason: self.reason,
            source: self,
            window: self.window,
            match_missing: self.missing == CaliperMissing::MatchMissing,
        }))
    }
}

impl<R: MatchingRecord, F> FieldValueSource<R> for Caliper<R, F>
where
    F: Fn(&R) -> Option<f64> + Send + Sync,
{
    fn value_of(&self, record: &R) -> Option<f64> {
        (self.selector)(record)
    }
}

/// Constraint that ensures a date field is within a certain window.
pub struct DateWindow<R, F> {
    selector: F,
    window_days: i64,
    reason: &'static str,
    _marker: PhantomData<R>,
}

impl<R, F> DateWindow<R, F>
where
    F: Fn(&R) -> Option<NaiveDate> + Send + Sync,
{
    /// Create a date window constraint on a specific field.
    pub const fn on(selector: F, window_days: i64) -> Self {
        Self {
            selector,
            window_days,
            reason: "date_window_mismatch",
            _marker: PhantomData,
        }
    }

    crate::impl_with_reason!();
}

impl<R: MatchingRecord, F> Constraint<R> for DateWindow<R, F>
where
    F: Fn(&R) -> Option<NaiveDate> + Send + Sync,
{
    fn reason(&self) -> &'static str {
        self.reason
    }

    fn check(&self) -> Result<(), crate::Error> {
        if self.window_days >= 0 {
            Ok(())
        } else {
            #[expect(
                clippy::cast_precision_loss,
                reason = "a window of days is far below 2^53"
            )]
            let value = self.window_days as f64;
            Err(crate::Error::Input(epistat_core::InputError::Domain {
                what: "date window",
                value,
                domain: "[0, inf)",
                row: None,
            }))
        }
    }

    fn allows(&self, case: &R, control: &R, _ctx: &ConstraintContext<'_>) -> bool {
        let case_date = (self.selector)(case);
        let control_date = (self.selector)(control);
        match (case_date, control_date) {
            (Some(c), Some(ctrl)) => (c - ctrl).num_days().abs() <= self.window_days,
            _ => false,
        }
    }
}

/// Constraint that ensures the control is alive at the case's index date.
pub enum MustBeAlive<F = fn(&dyn MatchingRecord) -> Option<NaiveDate>> {
    /// Use a custom closure to select the death date.
    Selector(F),
    /// Use the record's own [`MatchingRecord::death_date`] method.
    RecordMethod,
}

impl<F> MustBeAlive<F> {
    /// Create a constraint that checks if the control is alive using a custom selector.
    pub const fn at_index_date(death_date_selector: F) -> Self {
        Self::Selector(death_date_selector)
    }
}

impl<R: MatchingRecord> MustBeAlive<fn(&R) -> Option<NaiveDate>> {
    /// Create a constraint that uses the record's own [`MatchingRecord::death_date`] method.
    #[must_use]
    pub const fn new() -> Self {
        Self::RecordMethod
    }
}

impl<R: MatchingRecord> Default for MustBeAlive<fn(&R) -> Option<NaiveDate>> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: RoleIndexedRecord, F> Constraint<R> for MustBeAlive<F>
where
    F: Fn(&R) -> Option<NaiveDate> + Send + Sync,
{
    fn reason(&self) -> &'static str {
        "control_not_alive_at_index_date"
    }

    fn allows(&self, case: &R, control: &R, _ctx: &ConstraintContext<'_>) -> bool {
        self.allows_at_risk(case, control)
    }

    fn allows_at_risk(&self, case: &R, control: &R) -> bool {
        let Some(index_date) = case.event_date() else {
            return true;
        };
        self.refused_from(control)
            .is_none_or(|death_date| death_date > index_date)
    }

    fn status_rule(&self) -> Option<StatusRule<'_, R>> {
        Some(StatusRule(StatusRuleKind::RefusesFrom {
            reason: Constraint::<R>::reason(self),
            source: self,
        }))
    }
}

/// A control is refused from its death date on.
impl<R: RoleIndexedRecord, F> RefusesFromDate<R> for MustBeAlive<F>
where
    F: Fn(&R) -> Option<NaiveDate> + Send + Sync,
{
    fn refused_from(&self, control: &R) -> Option<NaiveDate> {
        match self {
            Self::Selector(selector) => selector(control),
            Self::RecordMethod => control.death_date(),
        }
    }
}

/// Constraint that ensures the control is resident at the case's index date.
#[deprecated(
    since = "0.3.0",
    note = "use MustBeResidentInSpells: MustBeResidentInSpells::until_emigration() for an \
            emigration date, at_index_date with periods otherwise; removed in 0.4.0"
)]
pub struct MustBeResident<F> {
    check: F,
}

#[expect(deprecated, reason = "the deprecated constraint's own methods")]
impl<F> MustBeResident<F> {
    /// Create a constraint that checks if the control is resident at the case's index date.
    ///
    /// Requires that the record implements [`RoleIndexedRecord`] to provide the index date.
    pub const fn at_index_date(check: F) -> Self {
        Self { check }
    }
}

#[expect(deprecated, reason = "the deprecated constraint's own methods")]
impl<R: RoleIndexedRecord, F> Constraint<R> for MustBeResident<F>
where
    F: Fn(&R, NaiveDate) -> bool + Send + Sync,
{
    fn reason(&self) -> &'static str {
        "control_non_resident_at_index_date"
    }

    fn allows(&self, case: &R, control: &R, _ctx: &ConstraintContext<'_>) -> bool {
        self.allows_at_risk(case, control)
    }

    fn allows_at_risk(&self, case: &R, control: &R) -> bool {
        let Some(index_date) = case.event_date() else {
            return true;
        };
        (self.check)(control, index_date)
    }
}

/// A period of residence: from `from` up to but not including `to`. A missing
/// `from` is a period that began before every date, and a missing `to` one
/// that has not ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidenceSpell {
    /// The first day of residence, or `None` when it began before every date.
    pub from: Option<NaiveDate>,
    /// The day the residence ends, which is not a day of it, or `None` when it
    /// has not ended.
    pub to: Option<NaiveDate>,
}

impl ResidenceSpell {
    /// Whether `date` is a day of the period.
    #[must_use]
    pub fn contains(&self, date: NaiveDate) -> bool {
        self.from.is_none_or(|from| from <= date) && self.to.is_none_or(|to| date < to)
    }

    /// The periods of each person of a register's residence spells, for
    /// [`MustBeResidentInSpells`].
    ///
    /// The register's days count from 1970-01-01 and its last day of a spell
    /// is a day of residence, so a spell from day `a` to day `b` is the period
    /// from `a` up to but not including `b + 1`. A person with no spell is
    /// resident on every date in the register, so their entry is `None`, not
    /// an empty list, which would refuse them on every date.
    ///
    /// # Errors
    ///
    /// [`Error::Input`](crate::Error::Input) when the offsets are not a layout
    /// of the spells or `to` is not as long as `from`, and
    /// [`Error::DateOutOfRange`](crate::Error::DateOutOfRange) for a day that
    /// is not a calendar date, naming the column and the spell.
    pub fn from_register(
        spells: &epistat_register::residence::Spells,
    ) -> Result<Vec<Option<Vec<Self>>>, crate::Error> {
        let rows = spells.from.len();
        epistat_core::check::same_length("to", rows, spells.to.len())?;
        epistat_core::check::csr_offsets("person offsets", &spells.person_offsets, rows)?;
        let date = |column: &str, row: usize, day: i64, shift: i64| {
            day.checked_add(shift)
                .and_then(|day| i32::try_from(day).ok())
                .and_then(|day| day.checked_add(crate::UNIX_EPOCH_DAYS_FROM_CE))
                .and_then(NaiveDate::from_num_days_from_ce_opt)
                .ok_or_else(|| crate::Error::DateOutOfRange {
                    column: column.to_string(),
                    row,
                })
        };
        spells
            .person_offsets
            .windows(2)
            .map(|range| {
                if range[0] == range[1] {
                    return Ok(None);
                }
                (range[0]..range[1])
                    .map(|row| {
                        Ok(Self {
                            from: spells.from[row]
                                .map(|day| date("from", row, day, 0))
                                .transpose()?,
                            to: spells.to[row]
                                .map(|day| date("to", row, day, 1))
                                .transpose()?,
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
                    .map(Some)
            })
            .collect()
    }
}

/// Constraint that ensures the control is resident at the case's index date,
/// with residence given as periods.
///
/// `spells` gives the periods of a control, or `None` for a control that is
/// resident on every date. A control with periods is resident on a date when
/// one of them contains it, so a control with an empty list is never
/// resident. A person who emigrates on the index date is not resident on it,
/// and one who immigrates on it is.
///
/// [`until_emigration`](MustBeResidentInSpells::until_emigration) reads the
/// residence from each control's [`MatchingRecord::emigration_date`] instead:
/// one period that ends on that date, or residence on every date without one.
///
/// Risk-set matching reads the periods of each control once and follows the
/// control's residence as the case dates pass its periods.
pub struct MustBeResidentInSpells<'s, F> {
    source: SpellSource<F>,
    _spells: PhantomData<&'s [ResidenceSpell]>,
}

/// Where [`MustBeResidentInSpells`] reads the residence of a control.
enum SpellSource<F> {
    /// The periods a function gives.
    Periods(F),
    /// One period up to the control's emigration date.
    Emigration,
}

impl<F> MustBeResidentInSpells<'_, F> {
    /// Create a constraint that reads the periods of each control from `spells`.
    pub const fn at_index_date(spells: F) -> Self {
        Self {
            source: SpellSource::Periods(spells),
            _spells: PhantomData,
        }
    }
}

impl<'s, R> MustBeResidentInSpells<'s, fn(&R) -> Option<&'s [ResidenceSpell]>> {
    /// Create a constraint under which a control is resident up to, and not
    /// on, its [`MatchingRecord::emigration_date`], and on every date when it
    /// has none: the period `ResidenceSpell { from: None, to: emigration }`.
    #[must_use]
    pub const fn until_emigration() -> Self {
        Self {
            source: SpellSource::Emigration,
            _spells: PhantomData,
        }
    }
}

impl<'s, R: RoleIndexedRecord, F> Constraint<R> for MustBeResidentInSpells<'s, F>
where
    F: Fn(&R) -> Option<&'s [ResidenceSpell]> + Send + Sync,
{
    fn reason(&self) -> &'static str {
        "control_non_resident_at_index_date"
    }

    fn allows(&self, case: &R, control: &R, _ctx: &ConstraintContext<'_>) -> bool {
        self.allows_at_risk(case, control)
    }

    fn allows_at_risk(&self, case: &R, control: &R) -> bool {
        let Some(index_date) = case.event_date() else {
            return true;
        };
        match &self.source {
            SpellSource::Periods(spells) => {
                spells(control).is_none_or(|spells| spells.iter().any(|s| s.contains(index_date)))
            }
            SpellSource::Emigration => control
                .emigration_date()
                .is_none_or(|emigration| emigration > index_date),
        }
    }

    fn status_rule(&self) -> Option<StatusRule<'_, R>> {
        let reason = Constraint::<R>::reason(self);
        Some(StatusRule(match self.source {
            SpellSource::Periods(_) => StatusRuleKind::OutsideSpells {
                reason,
                source: self,
            },
            SpellSource::Emigration => StatusRuleKind::RefusesFrom {
                reason,
                source: self,
            },
        }))
    }
}

/// The periods of a control under [`SpellSource::Periods`]. The emigration
/// form is read through [`RefusesFromDate`], so it has none here.
impl<'s, R: RoleIndexedRecord, F> ResidenceSpellSource<R> for MustBeResidentInSpells<'s, F>
where
    F: Fn(&R) -> Option<&'s [ResidenceSpell]> + Send + Sync,
{
    fn spells_of(&self, control: &R) -> Option<&[ResidenceSpell]> {
        match &self.source {
            SpellSource::Periods(spells) => spells(control),
            SpellSource::Emigration => None,
        }
    }
}

/// Under [`SpellSource::Emigration`] a control is refused from its emigration
/// date on. The periods form is read through [`ResidenceSpellSource`].
impl<'s, R: RoleIndexedRecord, F> RefusesFromDate<R> for MustBeResidentInSpells<'s, F>
where
    F: Fn(&R) -> Option<&'s [ResidenceSpell]> + Send + Sync,
{
    fn refused_from(&self, control: &R) -> Option<NaiveDate> {
        match &self.source {
            SpellSource::Periods(_) => None,
            SpellSource::Emigration => control.emigration_date(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constraints::{ConstraintContext, UsedControlsVec};
    use crate::types::{BaseRecord, ControlIdx};
    use rapidhash::RapidHashMap;
    use rustc_hash::FxHashSet;

    use crate::{date, record};

    #[test]
    fn register_spells_become_half_open_periods() {
        let mut spells = epistat_register::residence::Spells::default();
        spells.person_offsets = vec![0, 2, 2, 3];
        spells.from = vec![None, Some(10), Some(-1)];
        spells.to = vec![Some(4), None, Some(-1)];
        let periods = ResidenceSpell::from_register(&spells).unwrap();
        let day = |d: i64| {
            NaiveDate::from_ymd_opt(1970, 1, 1)
                .unwrap()
                .checked_add_signed(chrono::TimeDelta::days(d))
                .unwrap()
        };
        assert_eq!(
            periods,
            vec![
                Some(vec![
                    ResidenceSpell {
                        from: None,
                        to: Some(day(5)),
                    },
                    ResidenceSpell {
                        from: Some(day(10)),
                        to: None,
                    },
                ]),
                None,
                Some(vec![ResidenceSpell {
                    from: Some(day(-1)),
                    to: Some(day(0)),
                }]),
            ]
        );
        let first = periods[0].as_deref().unwrap();
        assert!(first.iter().any(|s| s.contains(day(4))));
        assert!(!first.iter().any(|s| s.contains(day(5))));

        let mut bad = epistat_register::residence::Spells::default();
        bad.person_offsets = vec![0, 2];
        bad.from = vec![None];
        bad.to = vec![None];
        assert!(matches!(
            ResidenceSpell::from_register(&bad),
            Err(crate::Error::Input(_))
        ));
        let mut far = epistat_register::residence::Spells::default();
        far.person_offsets = vec![0, 1];
        far.from = vec![Some(i64::MAX)];
        far.to = vec![None];
        assert_eq!(
            ResidenceSpell::from_register(&far),
            Err(crate::Error::DateOutOfRange {
                column: "from".into(),
                row: 0
            })
        );
    }

    #[test]
    fn exact_match_on_a_key_requires_equal_values() {
        let constraint = ExactMatchConstraint::on_key("sex");
        let mut case = record("case", date(2010, 1, 1));
        case.strata.insert("sex".to_string(), "M".to_string());

        let mut control_m = record("control_m", date(2010, 1, 2));
        control_m.strata.insert("sex".to_string(), "M".to_string());

        let mut control_f = record("control_f", date(2010, 1, 3));
        control_f.strata.insert("sex".to_string(), "F".to_string());

        let criteria = crate::types::MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique = FxHashSet::default();
        let unique_interner = RapidHashMap::default();

        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &unique_interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };

        assert!(constraint.allows(&case, &control_m, &ctx));
        assert!(!constraint.allows(&case, &control_f, &ctx));
    }

    #[test]
    fn exact_match_on_a_key_can_allow_unknown() {
        let constraint = ExactMatchConstraint::on_key("sex").allowing_unknown();
        let mut case = record("case", date(2010, 1, 1));
        case.strata.insert("sex".to_string(), "M".to_string());

        let control_no_gender = record("control_none", date(2010, 1, 2));

        let criteria = crate::types::MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique = FxHashSet::default();
        let unique_interner = RapidHashMap::default();

        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &unique_interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };

        assert!(constraint.allows(&case, &control_no_gender, &ctx));
        assert!(!ExactMatchConstraint::on_key("sex").allows(&case, &control_no_gender, &ctx));
    }

    #[test]
    #[expect(
        deprecated,
        reason = "the released wrapper is checked against its successor"
    )]
    fn gender_match_is_exact_match_on_a_key_with_its_reason() {
        let mut case = record("case", date(2010, 1, 1));
        case.strata.insert("sex".to_string(), "M".to_string());
        let mut control_f = record("control_f", date(2010, 1, 3));
        control_f.strata.insert("sex".to_string(), "F".to_string());
        let control_none = record("control_none", date(2010, 1, 2));
        let criteria = crate::types::MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique = FxHashSet::default();
        let unique_interner = RapidHashMap::default();
        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &unique_interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };
        for (old, new) in [
            (
                GenderMatch::same_as_case(),
                ExactMatchConstraint::on_key("sex"),
            ),
            (
                GenderMatch::same_as_case_or_unknown(),
                ExactMatchConstraint::on_key("sex").allowing_unknown(),
            ),
        ] {
            let new = new.with_reason("gender_mismatch");
            assert_eq!(
                Constraint::<BaseRecord>::reason(&old),
                Constraint::<BaseRecord>::reason(&new)
            );
            for control in [&case, &control_f, &control_none] {
                assert_eq!(
                    old.allows(&case, control, &ctx),
                    new.allows(&case, control, &ctx)
                );
            }
        }
    }

    #[test]
    fn date_window_constraint_checks_field_distance() {
        let constraint = DateWindow::on(|r: &BaseRecord| Some(r.birth_date), 5);
        let case = record("case", date(2010, 1, 1));
        let control_near = record("near", date(2010, 1, 5));
        let control_far = record("far", date(2010, 1, 10));

        let criteria = crate::types::MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique = FxHashSet::default();
        let unique_interner = RapidHashMap::default();

        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &unique_interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };

        assert!(constraint.allows(&case, &control_near, &ctx));
        assert!(!constraint.allows(&case, &control_far, &ctx));
    }

    #[test]
    fn must_be_alive_constraint_checks_death_date_relative_to_index() {
        use crate::types::RoleTransitionRecord;
        use std::collections::HashMap;

        let death_dates: HashMap<String, NaiveDate> = [
            ("ctrl_alive".to_string(), date(2025, 1, 1)),
            ("ctrl_dead".to_string(), date(2015, 1, 1)),
        ]
        .into_iter()
        .collect();

        let constraint = MustBeAlive::at_index_date(move |r: &RoleTransitionRecord<BaseRecord>| {
            death_dates.get(r.id()).copied()
        });

        let case = RoleTransitionRecord::from_record(
            record("case", date(2010, 1, 1)),
            Some(date(2020, 1, 1)), // index date
        );

        let ctrl_alive =
            RoleTransitionRecord::from_record(record("ctrl_alive", date(2010, 1, 1)), None);

        let ctrl_dead =
            RoleTransitionRecord::from_record(record("ctrl_dead", date(2010, 1, 1)), None);

        let criteria = crate::types::MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique = FxHashSet::default();
        let unique_interner = RapidHashMap::default();

        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &unique_interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };

        assert!(constraint.allows(&case, &ctrl_alive, &ctx));
        assert!(!constraint.allows(&case, &ctrl_dead, &ctx));
    }

    #[test]
    fn must_be_alive_constraint_uses_record_death_date_by_default() {
        use crate::types::RoleTransitionRecord;

        let constraint =
            MustBeAlive::at_index_date(|r: &RoleTransitionRecord<BaseRecord>| r.death_date);

        let case = RoleTransitionRecord::from_record(
            record("case", date(2010, 1, 1)),
            Some(date(2020, 1, 1)),
        );

        let mut ctrl_dead = BaseRecord::new("dead", date(2010, 1, 1));
        ctrl_dead.death_date = Some(date(2015, 1, 1));
        let ctrl_dead = RoleTransitionRecord::from_record(ctrl_dead, None);

        let mut ctrl_alive = BaseRecord::new("alive", date(2010, 1, 1));
        ctrl_alive.death_date = Some(date(2025, 1, 1));
        let ctrl_alive = RoleTransitionRecord::from_record(ctrl_alive, None);

        let criteria = crate::types::MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique = FxHashSet::default();
        let unique_interner = RapidHashMap::default();

        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &unique_interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };

        assert!(!constraint.allows(&case, &ctrl_dead, &ctx));
        assert!(constraint.allows(&case, &ctrl_alive, &ctx));
    }

    #[test]
    fn until_emigration_refuses_a_control_from_its_emigration_date() {
        use crate::types::RoleTransitionRecord;

        let constraint = MustBeResidentInSpells::until_emigration();

        let case_late = RoleTransitionRecord::from_record(
            record("case", date(2010, 1, 1)),
            Some(date(2020, 1, 1)),
        );
        let control = |emigration: Option<NaiveDate>| {
            let mut base = record("control", date(2010, 1, 1));
            base.emigration_date = emigration;
            RoleTransitionRecord::from_record(base, None)
        };
        let res_ctrl = control(Some(date(2020, 1, 2)));
        let non_res_ctrl = control(Some(date(2020, 1, 1)));
        let never_left = control(None);
        assert!(constraint.allows_at_risk(&case_late, &never_left));
        assert!(Constraint::<RoleTransitionRecord<BaseRecord>>::status_rule(&constraint).is_some());

        let criteria = crate::types::MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique = FxHashSet::default();
        let unique_interner = RapidHashMap::default();

        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &unique_interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };

        assert!(constraint.allows(&case_late, &res_ctrl, &ctx));
        assert!(!constraint.allows(&case_late, &non_res_ctrl, &ctx));
    }
}

#[cfg(test)]
mod named_caliper_tests {
    use super::*;
    use crate::types::BaseRecord;
    use chrono::NaiveDate;

    fn day(y: i32, m: u32, d: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(y, m, d).expect("valid date")
    }

    fn record(id: &str, value: Option<f64>) -> BaseRecord {
        let base = BaseRecord::new(id, day(2000, 1, 1));
        match value {
            Some(v) => base.with_numeric("parent_birth_year", v),
            None => base,
        }
    }

    /// A context the caliper does not read.
    ///
    /// `Caliper::allows` ignores its context, since the constraint compares
    /// two records and nothing else, but the trait's signature requires one.
    fn allows_field<R: MatchingRecord>(field: &str, case: &R, control: &R, window: f64) -> bool {
        use crate::constraints::UsedControlsVec;
        use crate::types::{ControlIdx, MatchingCriteria, UniqueValueId};
        use rapidhash::RapidHashMap;
        use rustc_hash::FxHashSet;

        let criteria = MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique: FxHashSet<UniqueValueId> = FxHashSet::default();
        let interner: RapidHashMap<String, UniqueValueId> = RapidHashMap::default();
        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };
        let constraint = caliper_on_field::<R>(field, window);
        constraint.allows(case, control, &ctx)
    }

    fn allows(case: &BaseRecord, control: &BaseRecord, window: f64) -> bool {
        allows_field("parent_birth_year", case, control, window)
    }

    #[test]
    fn a_pair_inside_the_window_is_allowed() {
        // The rule this exists for: "parental birth years (+/- 1 year)".
        assert!(allows(
            &record("a", Some(1980.0)),
            &record("b", Some(1981.0)),
            1.0
        ));
        assert!(allows(
            &record("a", Some(1980.0)),
            &record("b", Some(1979.0)),
            1.0
        ));
        assert!(allows(
            &record("a", Some(1980.0)),
            &record("b", Some(1980.0)),
            1.0
        ));
    }

    #[test]
    fn a_pair_outside_the_window_is_refused() {
        assert!(!allows(
            &record("a", Some(1980.0)),
            &record("b", Some(1982.0)),
            1.0
        ));
        // The gap the first production run measured at the 95th percentile.
        assert!(!allows(
            &record("a", Some(1980.0)),
            &record("b", Some(1996.0)),
            1.0
        ));
    }

    #[test]
    fn the_window_is_inclusive_at_its_edge() {
        // A caliper of "+/- 1 year" admits exactly one year, which is the
        // difference between the rule as written and the rule as coded.
        assert!(allows(
            &record("a", Some(1980.0)),
            &record("b", Some(1981.0)),
            1.0
        ));
        assert!(!allows(
            &record("a", Some(1980.0)),
            &record("b", Some(1981.5)),
            1.0
        ));
    }

    #[test]
    fn a_record_without_the_field_refuses() {
        // An unverifiable constraint has not been satisfied. A child with no
        // recorded parent is 1.1% of mothers and 3.7% of fathers on the real
        // cohort, and admitting them would be silently dropping the constraint
        // for exactly the records that cannot support it.
        assert!(!allows(&record("a", Some(1980.0)), &record("b", None), 1.0));
        assert!(!allows(&record("a", None), &record("b", Some(1980.0)), 1.0));
        assert!(!allows(&record("a", None), &record("b", None), 1.0));
    }

    #[test]
    fn calipers_on_different_fields_are_independent() {
        // The point of naming them: N constraints from a list, not one baked
        // into the record type.
        let case = BaseRecord::new("a", day(2000, 1, 1))
            .with_numeric("mother_birth_year", 1980.0)
            .with_numeric("father_birth_year", 1975.0);
        let control = BaseRecord::new("b", day(2000, 1, 1))
            .with_numeric("mother_birth_year", 1981.0)
            .with_numeric("father_birth_year", 1990.0);
        assert!(allows_field("mother_birth_year", &case, &control, 1.0));
        assert!(!allows_field("father_birth_year", &case, &control, 1.0));
    }

    #[test]
    fn a_record_carries_no_numerics_unless_given_one() {
        // The field is `#[serde(default)]`, so a cohort serialised without it
        // deserialises with an empty map, and every caliper over it refuses.
        let record = BaseRecord::new("a", day(2000, 1, 1));
        assert!(record.numerics.is_empty());
        assert_eq!(record.numeric("parent_birth_year"), None);
    }

    #[test]
    fn caliper_reads_through_a_role_transition_record() {
        // `numeric()` is defaulted to `None`, so a wrapper that forgets to
        // forward it COMPILES and then refuses every pair on a field the inner
        // record carries. Risk-set matching is the only mode this crate offers
        // for incidence-density designs, and `RoleTransitionRecord` is the
        // record type it takes, so a missing forward here would mean named
        // calipers never match anything at all.
        use crate::types::RoleTransitionRecord;

        let wrap = |id: &str, year: f64| {
            RoleTransitionRecord::from_record(
                BaseRecord::new(id, day(2000, 1, 1)).with_numeric("parent_birth_year", year),
                Some(day(2010, 1, 1)),
            )
        };

        assert!(allows_field(
            "parent_birth_year",
            &wrap("a", 1980.0),
            &wrap("b", 1981.0),
            1.0
        ));
        assert!(!allows_field(
            "parent_birth_year",
            &wrap("a", 1980.0),
            &wrap("b", 1982.0),
            1.0
        ));
    }

    #[test]
    fn caliper_reads_through_a_balance_record() {
        use crate::types::BalanceRecord;

        let wrap = |id: &str, year: f64| {
            let mut record = BalanceRecord::new(id, day(2000, 1, 1));
            record
                .core
                .numerics
                .insert("parent_birth_year".to_string(), year);
            record
        };

        assert!(allows_field(
            "parent_birth_year",
            &wrap("a", 1980.0),
            &wrap("b", 1981.0),
            1.0
        ));
        assert!(!allows_field(
            "parent_birth_year",
            &wrap("a", 1980.0),
            &wrap("b", 1982.0),
            1.0
        ));
    }

    #[test]
    fn a_missing_value_refuses_by_default() {
        // The safe reading: a caliper is a claim about how close two records
        // are, and a value nobody recorded supports no such claim.
        assert!(!allows(&record("a", None), &record("b", Some(1980.0)), 1.0));
        assert!(!allows(&record("a", Some(1980.0)), &record("b", None), 1.0));
        assert!(!allows(&record("a", None), &record("b", None), 1.0));
    }

    /// As `allows_field`, with a missing-value policy.
    fn allows_with_policy<R: MatchingRecord>(
        field: &str,
        case: &R,
        control: &R,
        window: f64,
        policy: CaliperMissing,
    ) -> bool {
        use crate::constraints::UsedControlsVec;
        use crate::types::{ControlIdx, MatchingCriteria, UniqueValueId};
        use rapidhash::RapidHashMap;
        use rustc_hash::FxHashSet;

        let criteria = MatchingCriteria::default();
        let used_controls = UsedControlsVec::with_capacity(0);
        let used_unique: FxHashSet<UniqueValueId> = FxHashSet::default();
        let interner: RapidHashMap<String, UniqueValueId> = RapidHashMap::default();
        let ctx = ConstraintContext {
            criteria: &criteria,
            used_controls: &used_controls,
            used_unique: &used_unique,
            unique_interner: &interner,
            control_idx: ControlIdx::new(0),
            case_strata_values: None,
            control_strata_values: None,
        };
        caliper_on_field::<R>(field, window)
            .on_missing(policy)
            .allows(case, control, &ctx)
    }

    #[test]
    fn two_missing_values_match_when_the_caller_says_so() {
        // Missingness as its own stratum, which is what a study already does
        // when it exact-matches on a categorical covariate with an "unknown"
        // level. Two children with no recorded father are alike in that respect.
        assert!(allows_with_policy(
            "parent_birth_year",
            &record("a", None),
            &record("b", None),
            1.0,
            CaliperMissing::MatchMissing,
        ));
    }

    #[test]
    fn one_missing_and_one_present_is_refused_under_either_policy() {
        // The comparison a caliper exists to prevent, and neither policy allows
        // it: "unknown matches unknown" is not "unknown matches anything".
        for policy in [CaliperMissing::Refuse, CaliperMissing::MatchMissing] {
            assert!(!allows_with_policy(
                "parent_birth_year",
                &record("a", None),
                &record("b", Some(1980.0)),
                1.0,
                policy,
            ));
            assert!(!allows_with_policy(
                "parent_birth_year",
                &record("a", Some(1980.0)),
                &record("b", None),
                1.0,
                policy,
            ));
        }
    }

    #[test]
    fn the_window_still_binds_when_both_values_are_present() {
        // The policy governs missing values and nothing else: a permissive
        // policy must not loosen the caliper for records that have the value.
        assert!(!allows_with_policy(
            "parent_birth_year",
            &record("a", Some(1980.0)),
            &record("b", Some(1996.0)),
            1.0,
            CaliperMissing::MatchMissing,
        ));
        assert!(allows_with_policy(
            "parent_birth_year",
            &record("a", Some(1980.0)),
            &record("b", Some(1981.0)),
            1.0,
            CaliperMissing::MatchMissing,
        ));
    }

    #[test]
    fn a_field_read_by_slot_equals_the_field_read_by_name() {
        use crate::{Cohort, date};
        let birth = vec![date(2010, 1, 1); 3];
        let first = Cohort::builder(["a", "b", "c"], birth.clone())
            .numeric("x", [Some(1.0), None, Some(f64::NAN)])
            .numeric("y", [Some(5.0), Some(6.0), Some(7.0)])
            .build()
            .unwrap();
        // The same fields in the other order, so the slots differ.
        let second = Cohort::builder(["d", "e", "f"], birth.clone())
            .numeric("y", [Some(0.0), Some(1.0), Some(2.0)])
            .numeric("x", [Some(-1.0), Some(f64::INFINITY), None])
            .build()
            .unwrap();
        let third = Cohort::builder(["g", "h", "i"], birth.clone())
            .numeric("z", [Some(0.0), Some(1.0), Some(2.0)])
            .build()
            .unwrap();
        let fourth = Cohort::builder(["j", "k", "l"], birth)
            .numeric("x", [Some(9.0), Some(8.0), None])
            .build()
            .unwrap();
        let reader = FieldReader::new("x");
        let rows: Vec<_> = [&first, &second, &third, &fourth]
            .into_iter()
            .flat_map(Cohort::rows)
            .collect();
        // The same reader over rows of four tables, two of which fit its cells.
        for _ in 0..2 {
            for row in &rows {
                let by_slot = reader.read(row).map(f64::to_bits);
                let by_name = row.numeric("x").map(f64::to_bits);
                assert_eq!(by_slot, by_name, "row {}", row.id());
            }
        }
        let base = BaseRecord::new("p", date(2010, 1, 1));
        assert_eq!(reader.read(&base), None);
    }
}
