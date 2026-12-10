use crate::Error;
use epistat_core::Day;
use std::collections::{HashMap, HashSet};

/// An episode of one person on one index date.
///
/// An exposed episode is a case and an unexposed one a control. Sex,
/// municipality, region, family and birth date are unknown until set.
///
/// ```
/// use epistat_core::Day;
/// use epistat_matching::engine::ReconstructedEpisode;
///
/// let day = Day::civil(2021, 1, 1)?;
/// let episode = ReconstructedEpisode::new("p1", day, true)
///     .with_sex(Some(1))
///     .with_municipality(Some("0101".to_string()));
/// assert_eq!(episode.municipality(), Some("0101"));
/// assert_eq!(episode.region(), None);
/// # Ok::<(), epistat_core::InputError>(())
/// ```
#[derive(Debug, Clone)]
pub struct ReconstructedEpisode {
    person_id: String,
    index_date: Day,
    exposed: bool,
    sex: Option<i32>,
    municipality: Option<String>,
    region: Option<String>,
    family_id: Option<String>,
    birth_date: Option<Day>,
}

impl ReconstructedEpisode {
    /// The episode of `person_id` on `index_date`, exposed or not, with
    /// the other facts unknown.
    #[must_use]
    pub fn new(person_id: impl Into<String>, index_date: Day, exposed: bool) -> Self {
        Self {
            person_id: person_id.into(),
            index_date,
            exposed,
            sex: None,
            municipality: None,
            region: None,
            family_id: None,
            birth_date: None,
        }
    }

    /// Set the sex code.
    #[must_use]
    pub const fn with_sex(mut self, sex: Option<i32>) -> Self {
        self.sex = sex;
        self
    }

    /// Set the municipality.
    #[must_use]
    pub fn with_municipality(mut self, municipality: Option<String>) -> Self {
        self.municipality = municipality;
        self
    }

    /// Set the region.
    #[must_use]
    pub fn with_region(mut self, region: Option<String>) -> Self {
        self.region = region;
        self
    }

    /// Set the family.
    #[must_use]
    pub fn with_family_id(mut self, family_id: Option<String>) -> Self {
        self.family_id = family_id;
        self
    }

    /// Set the birth date.
    #[must_use]
    pub const fn with_birth_date(mut self, birth_date: Option<Day>) -> Self {
        self.birth_date = birth_date;
        self
    }

    /// The person.
    #[must_use]
    pub fn person_id(&self) -> &str {
        &self.person_id
    }

    /// The index date of the episode.
    #[must_use]
    pub const fn index_date(&self) -> Day {
        self.index_date
    }

    /// Whether the person is exposed on the index date.
    #[must_use]
    pub const fn exposed(&self) -> bool {
        self.exposed
    }

    /// The sex code, if known.
    #[must_use]
    pub const fn sex(&self) -> Option<i32> {
        self.sex
    }

    /// The municipality, if known.
    #[must_use]
    pub fn municipality(&self) -> Option<&str> {
        self.municipality.as_deref()
    }

    /// The region, if known.
    #[must_use]
    pub fn region(&self) -> Option<&str> {
        self.region.as_deref()
    }

    /// The family, if known. A case and a control of one family are not matched.
    #[must_use]
    pub fn family_id(&self) -> Option<&str> {
        self.family_id.as_deref()
    }

    /// The birth date, if known.
    #[must_use]
    pub const fn birth_date(&self) -> Option<Day> {
        self.birth_date
    }
}

/// The geographical level at which a pair was matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReconstructedMatchingTier {
    /// The case and the control live in the same municipality.
    Municipality,
    /// The case and the control live in the same region but not in the same municipality.
    RegionFallback,
}

/// One control matched to one case.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ReconstructedMatchedPair {
    case_id: String,
    control_id: String,
    index_date: Day,
    tier: ReconstructedMatchingTier,
    birth_date_distance_days: Option<i64>,
}

impl ReconstructedMatchedPair {
    /// The case.
    #[must_use]
    pub fn case_id(&self) -> &str {
        &self.case_id
    }

    /// The control.
    #[must_use]
    pub fn control_id(&self) -> &str {
        &self.control_id
    }

    /// The index date shared by the two.
    #[must_use]
    pub const fn index_date(&self) -> Day {
        self.index_date
    }

    /// The level at which the pair was matched.
    #[must_use]
    pub const fn tier(&self) -> ReconstructedMatchingTier {
        self.tier
    }

    /// The difference in birth dates in days, when both are known.
    #[must_use]
    pub const fn birth_date_distance_days(&self) -> Option<i64> {
        self.birth_date_distance_days
    }
}

/// Options of [`reconstruct_case_control_pairs`].
#[derive(Debug, Clone, Copy)]
pub struct ReconstructedMatchingOptions {
    /// Most controls one case can take. At least 1.
    pub max_ratio: usize,
    /// Largest birth-date difference in days between a case and a control, or
    /// `None` for no limit. Not negative. A pair with an unknown birth date
    /// has an unknown difference and does not meet a limit.
    pub match_caliper_days: Option<i64>,
}

/// The result of [`reconstruct_case_control_pairs`].
#[derive(Debug, Default)]
#[non_exhaustive]
pub struct ReconstructedMatchingOutput {
    eligible_case_ids: HashSet<String>,
    matched_case_ids: HashSet<String>,
    matched_control_ids: HashSet<String>,
    municipality_case_ids: HashSet<String>,
    municipality_control_ids: HashSet<String>,
    region_case_ids: HashSet<String>,
    region_control_ids: HashSet<String>,
    matched_pairs: Vec<ReconstructedMatchedPair>,
}

impl ReconstructedMatchingOutput {
    /// The cases that could be given controls.
    #[must_use]
    pub const fn eligible_case_ids(&self) -> &HashSet<String> {
        &self.eligible_case_ids
    }

    /// The cases with at least one control.
    #[must_use]
    pub const fn matched_case_ids(&self) -> &HashSet<String> {
        &self.matched_case_ids
    }

    /// The controls matched to a case.
    #[must_use]
    pub const fn matched_control_ids(&self) -> &HashSet<String> {
        &self.matched_control_ids
    }

    /// The cases that have a control matched by municipality.
    #[must_use]
    pub const fn municipality_case_ids(&self) -> &HashSet<String> {
        &self.municipality_case_ids
    }

    /// The controls matched by municipality.
    #[must_use]
    pub const fn municipality_control_ids(&self) -> &HashSet<String> {
        &self.municipality_control_ids
    }

    /// The cases that have a control matched by region.
    #[must_use]
    pub const fn region_case_ids(&self) -> &HashSet<String> {
        &self.region_case_ids
    }

    /// The controls matched by region.
    #[must_use]
    pub const fn region_control_ids(&self) -> &HashSet<String> {
        &self.region_control_ids
    }

    /// Every pair, in the order the controls were read.
    #[must_use]
    pub fn matched_pairs(&self) -> &[ReconstructedMatchedPair] {
        &self.matched_pairs
    }
}

#[derive(Clone, Copy)]
struct CaseState<'a> {
    row: &'a ReconstructedEpisode,
    assigned: usize,
}

type CaseGroupIndex = HashMap<(Day, i32), HashMap<String, Vec<usize>>>;

/// Match each unexposed episode to an exposed one on the same index date and
/// sex, by municipality and then by region.
///
/// # Errors
///
/// [`Error`] for a `max_ratio` of 0 or a negative
/// caliper.
pub fn reconstruct_case_control_pairs(
    rows: &[ReconstructedEpisode],
    options: ReconstructedMatchingOptions,
) -> Result<ReconstructedMatchingOutput, Error> {
    if options.max_ratio == 0 {
        return Err(Error::ZeroMaxRatio);
    }
    if let Some(days) = options.match_caliper_days.filter(|days| *days < 0) {
        return Err(Error::NegativeCaliperDays(days));
    }
    let max_ratio = options.max_ratio;
    let caliper_days = options.match_caliper_days;

    let mut case_states = dedup_case_states(rows);
    if case_states.is_empty() {
        return Ok(ReconstructedMatchingOutput::default());
    }

    let (municipality_case_index, region_case_index) = build_case_indices(&case_states);

    let mut output = ReconstructedMatchingOutput {
        eligible_case_ids: case_states
            .iter()
            .map(|case| case.row.person_id.clone())
            .collect(),
        ..ReconstructedMatchingOutput::default()
    };

    for control_row in rows.iter().filter(|row| !row.exposed) {
        let selected = select_case_for_control(
            control_row,
            &case_states,
            &municipality_case_index,
            &region_case_index,
            caliper_days,
            max_ratio,
        );

        if let Some((case_idx, tier)) = selected {
            case_states[case_idx].assigned = case_states[case_idx].assigned.saturating_add(1);
            let case_row = case_states[case_idx].row;
            record_reconstructed_match(&mut output, case_row, control_row, tier);
        }
    }

    Ok(output)
}

fn dedup_case_states(rows: &[ReconstructedEpisode]) -> Vec<CaseState<'_>> {
    let mut case_states = Vec::<CaseState<'_>>::new();
    let mut seen_case_episodes = HashSet::<(&str, Day)>::new();
    for row in rows.iter().filter(|row| row.exposed) {
        let key = (row.person_id.as_str(), row.index_date);
        if seen_case_episodes.insert(key) {
            case_states.push(CaseState { row, assigned: 0 });
        }
    }
    case_states
}

fn build_case_indices(case_states: &[CaseState<'_>]) -> (CaseGroupIndex, CaseGroupIndex) {
    let mut municipality_case_index = CaseGroupIndex::new();
    let mut region_case_index = CaseGroupIndex::new();
    for (case_idx, case) in case_states.iter().enumerate() {
        let sex_key = case.row.sex.unwrap_or(-1);
        if let Some(municipality) = normalized_group_value(case.row.municipality.as_deref()) {
            municipality_case_index
                .entry((case.row.index_date, sex_key))
                .or_default()
                .entry(municipality.to_string())
                .or_default()
                .push(case_idx);
        }
        if let Some(region) = normalized_group_value(case.row.region.as_deref()) {
            region_case_index
                .entry((case.row.index_date, sex_key))
                .or_default()
                .entry(region.to_string())
                .or_default()
                .push(case_idx);
        }
    }
    (municipality_case_index, region_case_index)
}

fn select_case_for_control(
    control_row: &ReconstructedEpisode,
    case_states: &[CaseState<'_>],
    municipality_case_index: &CaseGroupIndex,
    region_case_index: &CaseGroupIndex,
    caliper_days: Option<i64>,
    max_ratio: usize,
) -> Option<(usize, ReconstructedMatchingTier)> {
    let sex_key = control_row.sex.unwrap_or(-1);
    normalized_group_value(control_row.municipality.as_deref())
        .and_then(|municipality| {
            municipality_case_index
                .get(&(control_row.index_date, sex_key))
                .and_then(|index| index.get(municipality))
                .and_then(|candidate_indices| {
                    select_best_case(
                        case_states,
                        candidate_indices,
                        control_row,
                        caliper_days,
                        max_ratio,
                    )
                })
                .map(|case_idx| (case_idx, ReconstructedMatchingTier::Municipality))
        })
        .or_else(|| {
            normalized_group_value(control_row.region.as_deref()).and_then(|region| {
                region_case_index
                    .get(&(control_row.index_date, sex_key))
                    .and_then(|index| index.get(region))
                    .and_then(|candidate_indices| {
                        select_best_case(
                            case_states,
                            candidate_indices,
                            control_row,
                            caliper_days,
                            max_ratio,
                        )
                    })
                    .map(|case_idx| (case_idx, ReconstructedMatchingTier::RegionFallback))
            })
        })
}

fn record_reconstructed_match(
    output: &mut ReconstructedMatchingOutput,
    case_row: &ReconstructedEpisode,
    control_row: &ReconstructedEpisode,
    tier: ReconstructedMatchingTier,
) {
    output.matched_case_ids.insert(case_row.person_id.clone());
    output
        .matched_control_ids
        .insert(control_row.person_id.clone());

    match tier {
        ReconstructedMatchingTier::Municipality => {
            output
                .municipality_case_ids
                .insert(case_row.person_id.clone());
            output
                .municipality_control_ids
                .insert(control_row.person_id.clone());
        }
        ReconstructedMatchingTier::RegionFallback => {
            output.region_case_ids.insert(case_row.person_id.clone());
            output
                .region_control_ids
                .insert(control_row.person_id.clone());
        }
    }

    output.matched_pairs.push(ReconstructedMatchedPair {
        case_id: case_row.person_id.clone(),
        control_id: control_row.person_id.clone(),
        index_date: case_row.index_date,
        tier,
        birth_date_distance_days: birth_date_distance_days(case_row, control_row),
    });
}

fn select_best_case(
    case_states: &[CaseState<'_>],
    candidate_indices: &[usize],
    control_row: &ReconstructedEpisode,
    caliper_days: Option<i64>,
    max_ratio: usize,
) -> Option<usize> {
    let mut selected: Option<(usize, usize, i64, &str)> = None;
    for case_idx in candidate_indices {
        let Some(case_state) = case_states.get(*case_idx) else {
            continue;
        };
        if case_state.assigned >= max_ratio {
            continue;
        }
        let case_row = case_state.row;
        if !case_control_eligible(case_row, control_row, caliper_days) {
            continue;
        }
        let distance_days = birth_date_distance_days(case_row, control_row).unwrap_or(i64::MAX);
        let candidate = (
            *case_idx,
            case_state.assigned,
            distance_days,
            case_row.person_id.as_str(),
        );
        match selected {
            None => selected = Some(candidate),
            Some(current) => {
                if candidate.1 < current.1
                    || (candidate.1 == current.1 && candidate.2 < current.2)
                    || (candidate.1 == current.1
                        && candidate.2 == current.2
                        && candidate.3 < current.3)
                {
                    selected = Some(candidate);
                }
            }
        }
    }
    selected.map(|choice| choice.0)
}

fn case_control_eligible(
    case_row: &ReconstructedEpisode,
    control_row: &ReconstructedEpisode,
    caliper_days: Option<i64>,
) -> bool {
    if case_row.person_id == control_row.person_id {
        return false;
    }
    let case_family = normalized_group_value(case_row.family_id.as_deref());
    let control_family = normalized_group_value(control_row.family_id.as_deref());
    if case_family.is_some() && case_family == control_family {
        return false;
    }
    caliper_days.is_none_or(|caliper| {
        birth_date_distance_days(case_row, control_row).is_some_and(|days| days <= caliper)
    })
}

fn birth_date_distance_days(
    case_row: &ReconstructedEpisode,
    control_row: &ReconstructedEpisode,
) -> Option<i64> {
    Some(
        case_row
            .birth_date?
            .days_since(control_row.birth_date?)
            .abs(),
    )
}

fn normalized_group_value(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::{
        ReconstructedEpisode, ReconstructedMatchingOptions, ReconstructedMatchingTier,
        reconstruct_case_control_pairs,
    };
    use crate::Error;
    use epistat_core::Day;

    fn d(year: i64, month: i64, day: i64) -> Day {
        Day::civil(year, month, day).expect("hardcoded valid date")
    }

    #[test]
    fn invalid_options_are_errors() {
        let options = |max_ratio, match_caliper_days| ReconstructedMatchingOptions {
            max_ratio,
            match_caliper_days,
        };
        assert_eq!(
            reconstruct_case_control_pairs(&[], options(0, None)).unwrap_err(),
            Error::ZeroMaxRatio
        );
        assert_eq!(
            reconstruct_case_control_pairs(&[], options(1, Some(-1))).unwrap_err(),
            Error::NegativeCaliperDays(-1)
        );
    }

    /// A caliper of 0 allows the same birth date only, and a pair with an
    /// unknown birth date does not meet any caliper.
    #[test]
    fn a_caliper_of_zero_is_not_no_caliper() {
        let row = |id: &str, exposed, birth: Option<Day>| ReconstructedEpisode {
            person_id: id.to_string(),
            index_date: d(2021, 1, 1),
            exposed,
            sex: Some(1),
            municipality: Some("0101".to_string()),
            region: Some("H".to_string()),
            family_id: None,
            birth_date: birth,
        };
        let rows = vec![
            row("case", true, Some(d(2010, 1, 1))),
            row("same", false, Some(d(2010, 1, 1))),
            row("other", false, Some(d(2010, 1, 2))),
            row("unknown", false, None),
        ];
        let run = |caliper| {
            reconstruct_case_control_pairs(
                &rows,
                ReconstructedMatchingOptions {
                    max_ratio: 3,
                    match_caliper_days: caliper,
                },
            )
            .unwrap()
            .matched_control_ids
            .len()
        };
        assert_eq!(run(Some(0)), 1);
        assert_eq!(run(None), 3);
    }

    #[test]
    fn reconstructs_pairs_with_municipality_then_region_fallback() {
        let rows = vec![
            ReconstructedEpisode {
                person_id: "case-a".to_string(),
                index_date: d(2021, 1, 1),
                exposed: true,
                sex: Some(1),
                municipality: Some("0101".to_string()),
                region: Some("H".to_string()),
                family_id: Some("fam-a".to_string()),
                birth_date: Some(d(2010, 1, 1)),
            },
            ReconstructedEpisode {
                person_id: "ctrl-a".to_string(),
                index_date: d(2021, 1, 1),
                exposed: false,
                sex: Some(1),
                municipality: Some("0101".to_string()),
                region: Some("H".to_string()),
                family_id: Some("fam-z".to_string()),
                birth_date: Some(d(2010, 1, 2)),
            },
            ReconstructedEpisode {
                person_id: "ctrl-b".to_string(),
                index_date: d(2021, 1, 1),
                exposed: false,
                sex: Some(1),
                municipality: Some("9999".to_string()),
                region: Some("H".to_string()),
                family_id: Some("fam-y".to_string()),
                birth_date: Some(d(2010, 1, 3)),
            },
        ];
        let output = reconstruct_case_control_pairs(
            &rows,
            ReconstructedMatchingOptions {
                max_ratio: 2,
                match_caliper_days: Some(31),
            },
        )
        .unwrap();
        assert_eq!(output.matched_pairs.len(), 2);
        assert!(
            output
                .matched_pairs
                .iter()
                .any(|pair| pair.tier == ReconstructedMatchingTier::Municipality)
        );
        assert!(
            output
                .matched_pairs
                .iter()
                .any(|pair| pair.tier == ReconstructedMatchingTier::RegionFallback)
        );
    }
}
