//! The run of treatment-group matching: the options checked against the
//! data, the distance, the matcher of the spec, and its output as a
//! [`Matched`] by rows of the data.

use std::collections::{BTreeMap, HashMap};

use super::{Caliper, Covariates, Distance, Method, Options, binning_spec, describe};
use crate::cohort::CohortRow;
use crate::matched::{
    EstimandReport, MatchKind, Matched, MatchedParts, PassSummary, Role, Strata, Unmatched,
    UnmatchedUnit,
};
use crate::matching::{
    DistanceConfig, DistanceMetric, MatchingRecord, PropensityScoreEstimate,
    prepare_propensity_distance_config,
};
use crate::named_constraints::Rule;
use crate::spec::{
    CemVariableSpec, DistanceSpec, EstimatorSpec, SpecInput, SpecOutput, build_distance,
    propensity_config, run_spec,
};
use crate::types::{ConstraintReason, Estimand, MatchOutcome};
use crate::views::{ColumnKind, ExactMissing};
use crate::{Error, SubclassedUnits, SubclassificationOutcome, TreatmentData};

/// The rows of the two groups and the records of the data.
struct Groups<'a> {
    rows: Vec<CohortRow<'a>>,
    /// The rows of the focal group, then of the other, each in row order.
    focal: Vec<u32>,
    other: Vec<u32>,
    /// Whether the first group handed to the matcher is the focal one: the
    /// treated, unless the untreated are focal and the method matches the
    /// focal group to the other.
    focal_first: bool,
}

impl Groups<'_> {
    fn records(&self, rows: &[u32]) -> Vec<CohortRow<'_>> {
        rows.iter().map(|&row| self.rows[row as usize]).collect()
    }

    /// The rows handed to the matcher as its first and second group.
    fn matcher_rows(&self) -> (&[u32], &[u32]) {
        if self.focal_first {
            (&self.focal, &self.other)
        } else {
            (&self.other, &self.focal)
        }
    }
}

/// Matches the groups of `data` with checked `options`.
pub(super) fn run(data: &TreatmentData, options: &Options) -> Result<Matched, Error> {
    let n = data.len();
    let n_treated = data.n_treated();
    if n_treated == 0 || n_treated == n {
        return Err(Error::EmptyGroup);
    }
    let covariates = check_columns(data, options)?;
    let rows: Vec<CohortRow<'_>> = data.cohort().rows().collect();
    let treated = data.treated();
    let focal_treated = options.estimand != Estimand::Atc;
    let (mut focal, mut other) = (Vec::new(), Vec::new());
    for (row, &is_treated) in treated.iter().enumerate() {
        let row = u32::try_from(row).map_err(|_| Error::TooManyUnits)?;
        if is_treated == focal_treated {
            focal.push(row);
        } else {
            other.push(row);
        }
    }
    let groups = Groups {
        rows,
        focal,
        other,
        focal_first: focal_treated || options.method.focal_first(),
    };
    let treated_rows: Vec<u32> = (0..n)
        .filter(|&row| treated[row])
        .map(|row| u32::try_from(row).expect("rows fit u32"))
        .collect();
    let control_rows: Vec<u32> = (0..n)
        .filter(|&row| !treated[row])
        .map(|row| u32::try_from(row).expect("rows fit u32"))
        .collect();

    let (distance, propensity) = scores(data, options, &groups, &treated_rows, &control_rows)?;
    let score_map: BTreeMap<String, f64> = distance.as_ref().map_or_else(BTreeMap::new, |d| {
        groups
            .rows
            .iter()
            .zip(d)
            .map(|(record, &score)| (record.id().to_string(), score))
            .collect()
    });
    let mut spec = options.to_spec(options.spec_distance(score_map));
    match &options.method {
        Method::Exact if options.covariates == Covariates::All => {
            spec.exact.retain(|key| !key.is_empty());
            spec.exact
                .extend(covariates.iter().map(|(name, _)| name.clone()));
        }
        Method::Cem(cem) => {
            spec.cem.variables = covariates
                .iter()
                .map(|(name, kind)| match kind {
                    ColumnKind::Numeric => CemVariableSpec::Numeric {
                        name: name.clone(),
                        binning: cem
                            .cutpoints
                            .iter()
                            .find(|(column, _)| column == name)
                            .map_or_else(Default::default, |(_, bins)| binning_spec(bins)),
                    },
                    _ => CemVariableSpec::Categorical {
                        name: name.clone(),
                        groups: cem
                            .grouping
                            .iter()
                            .find(|(column, _)| column == name)
                            .map_or_else(Vec::new, |(_, groups)| groups.clone()),
                    },
                })
                .collect();
        }
        _ => {}
    }
    // The caliper's width in the units of the distance, as the matcher
    // reads it.
    let caliper = match &options.method {
        Method::Nearest(nearest) => nearest.caliper,
        Method::Full(full) => full.caliper,
        _ => None,
    };
    let width = match (caliper, &distance) {
        (None, _) | (Some(Caliper::Sd(_)), None) => None,
        (Some(Caliper::Units(width)), _) => Some(width),
        (Some(Caliper::Sd(width)), Some(scores)) => {
            let (first, second) = groups.matcher_rows();
            let values: Vec<f64> = first
                .iter()
                .chain(second)
                .map(|&row| scores[row as usize])
                .collect();
            let sd = crate::constraints::sample_sd(&values).ok_or_else(|| {
                Error::option(
                    "caliper",
                    "fewer than two units have a score, so its standard deviation is \
                     undefined; give the caliper in units",
                )
            })?;
            Some(width * sd)
        }
    };
    if let (Method::Full(_), Some(Caliper::Sd(_)), Some(width)) = (&options.method, caliper, width)
    {
        spec.distance = super::with_caliper(spec.distance, Some(width));
    }

    let (first_rows, second_rows) = groups.matcher_rows();
    let first = groups.records(first_rows);
    let second = groups.records(second_rows);
    let output = run_spec(
        &spec,
        SpecInput::Standard {
            cases: &first,
            controls: &second,
        },
    )?;

    let classifier = Classifier {
        groups: &groups,
        exact: options
            .constraints
            .iter()
            .filter_map(|constraint| match constraint.rule() {
                Rule::Exact { column } => Some(column.clone()),
                _ => None,
            })
            .collect(),
        calipers: spec.calipers.iter().map(|(k, v)| (k.clone(), *v)).collect(),
        width,
        scores: distance.as_deref(),
        covariate_distance: options.covariate_distance(),
        estimand: spec.estimand,
    };
    let built = match output {
        SpecOutput::Pairs { outcome, .. } => from_pairs(&groups, &outcome, &classifier)?,
        SpecOutput::Full(units) => from_subclassed(&groups, &units, options, &classifier, true)?,
        SpecOutput::Quick(units) | SpecOutput::Exact(units) => {
            from_subclassed(&groups, &units, options, &classifier, false)?
        }
        SpecOutput::Subclass { outcome, .. } => from_subclassification(&groups, &outcome)?,
        _ => {
            return Err(Error::Invalid(
                "the matcher returned an output the treatment task does not read".to_string(),
            ));
        }
    };

    let order = data.id_order();
    let rank = (0..n).map(|row| order.rank(row)).collect();
    let n_focal = groups.focal.len();
    let matched_focal = n_focal - built.unmatched.len();
    let estimand = built.estimand.unwrap_or_else(|| {
        let dropped = if options.estimand == Estimand::Ate {
            built.unmatched.len() + built.other_dropped
        } else {
            built.unmatched.len()
        };
        EstimandReport::of(options.estimand, dropped)
    });
    let (focal_role, other_role) = if focal_treated {
        (Role::Treated, Role::Control)
    } else {
        (Role::Control, Role::Treated)
    };
    let header = header(options, &estimand);
    let pass = PassSummary {
        name: "all".to_string(),
        ran: true,
        seed: options.seed,
        cases: n_focal,
        matched: matched_focal,
        unmatched: built.unmatched.len(),
        discarded: 0,
        set_sizes: Vec::new(),
    };
    let unmatched = built
        .unmatched
        .into_iter()
        .map(|(row, reason)| UnmatchedUnit {
            row,
            role: focal_role,
            reason,
            pass: Some(0),
        })
        .collect();
    Ok(Matched::from_parts(MatchedParts {
        n_rows: n,
        kind: built.kind,
        focal_role,
        other_role,
        n_focal,
        n_other: groups.other.len(),
        estimand: Some(estimand),
        header,
        sets: built.sets,
        set_index_day: None,
        case_day: None,
        replacement: match &options.method {
            Method::Nearest(nearest) => nearest.replace,
            Method::RandomEligible(random) => random.replace,
            _ => false,
        },
        rank,
        unmatched,
        unlisted: 0,
        passes: vec![pass],
        engine: vec![built.engine],
        distance,
        propensity: propensity.map(Box::new),
        strata: built.strata,
    }))
}

/// Checks the columns the options name against the data, and returns the
/// covariates with their kinds, in the order of the data.
fn check_columns(
    data: &TreatmentData,
    options: &Options,
) -> Result<Vec<(String, ColumnKind)>, Error> {
    let covariates: Vec<(String, ColumnKind)> = match &options.covariates {
        Covariates::All => data
            .columns()
            .filter(|(_, kind)| *kind != ColumnKind::Date)
            .map(|(name, kind)| (name.to_string(), kind))
            .collect(),
        Covariates::Named(names) => names
            .iter()
            .map(|name| {
                let kind = data.column_kind(name)?;
                if kind == ColumnKind::Date {
                    return Err(Error::WrongColumnKind {
                        name: name.clone(),
                        expected: ColumnKind::Numeric,
                        found: kind,
                    });
                }
                Ok((name.clone(), kind))
            })
            .collect::<Result<_, Error>>()?,
    };
    let reads_covariates = match options.method {
        Method::Exact | Method::Cem(_) => true,
        Method::RandomEligible(_) => false,
        _ => !matches!(options.distance, Distance::Score { .. }),
    };
    if reads_covariates && covariates.is_empty() {
        return Err(Error::option(
            "covariates",
            "the data have no numeric or categorical column to match on",
        ));
    }
    if let Distance::Score { column } = &options.distance {
        expect_kind(data, column, ColumnKind::Numeric)?;
    }
    match &options.method {
        Method::Exact => {
            for (name, kind) in &covariates {
                if *kind != ColumnKind::Categorical {
                    return Err(Error::WrongColumnKind {
                        name: name.clone(),
                        expected: ColumnKind::Categorical,
                        found: *kind,
                    });
                }
                data.check_exact_key(name, ExactMissing::Refuse)?;
            }
        }
        Method::Cem(cem) => {
            for (name, kind) in &covariates {
                if *kind == ColumnKind::Categorical {
                    data.check_exact_key(name, ExactMissing::Refuse)?;
                }
            }
            let named = cem
                .cutpoints
                .iter()
                .map(|(name, _)| (name, ColumnKind::Numeric))
                .chain(
                    cem.grouping
                        .iter()
                        .map(|(name, _)| (name, ColumnKind::Categorical)),
                );
            for (name, expected) in named {
                expect_kind(data, name, expected)?;
                if !covariates.iter().any(|(covariate, _)| covariate == name) {
                    return Err(Error::option(
                        "cem",
                        format!("{name} is coarsened but is not a covariate; name it among them"),
                    ));
                }
            }
        }
        _ => {}
    }
    for constraint in &options.constraints {
        match constraint.rule() {
            Rule::Exact { column } => data.check_exact_key(column, ExactMissing::Refuse)?,
            Rule::Within { column, .. } => {
                expect_kind(data, column, ColumnKind::Numeric)?;
                values_in_both_groups(data, column)?;
            }
            Rule::WithinDays { column, .. } => {
                expect_kind(data, column, ColumnKind::Date)?;
                values_in_both_groups(data, column)?;
            }
            Rule::BirthWindow { .. } => {}
        }
    }
    Ok(covariates)
}

fn expect_kind(data: &TreatmentData, name: &str, expected: ColumnKind) -> Result<(), Error> {
    let found = data.column_kind(name)?;
    if found == expected {
        Ok(())
    } else {
        Err(Error::WrongColumnKind {
            name: name.to_string(),
            expected,
            found,
        })
    }
}

/// Refuses a caliper column with no value in one of the groups: every pair
/// would be refused on it.
fn values_in_both_groups(data: &TreatmentData, column: &str) -> Result<(), Error> {
    let treated = data.treated();
    for (group, flag) in [("treated", true), ("untreated", false)] {
        let any = data
            .cohort()
            .rows()
            .zip(treated)
            .any(|(record, &is_treated)| is_treated == flag && record.numeric(column).is_some());
        if !any {
            return Err(Error::option(
                "constraints",
                format!(
                    "{column} has no value in the {group} units, so the caliper on it would \
                     refuse every pair"
                ),
            ));
        }
    }
    Ok(())
}

/// The score of every row and the fitted model, for a score distance.
fn scores(
    data: &TreatmentData,
    options: &Options,
    groups: &Groups<'_>,
    treated: &[u32],
    controls: &[u32],
) -> Result<(Option<Vec<f64>>, Option<PropensityScoreEstimate>), Error> {
    match &options.distance {
        Distance::Propensity(propensity) => {
            let spec = DistanceSpec::Propensity {
                covariates: options.covariates_spec(),
                link: super::link_spec(propensity.link),
                estimator: EstimatorSpec::Glm,
                scale: super::scale_spec(propensity.scale),
                sampling_weights: None,
                caliper: None,
            };
            let config = propensity_config(&spec, options.estimand, 0, None, false)?;
            let prepared = prepare_propensity_distance_config(
                &groups.records(treated),
                &groups.records(controls),
                &config,
                None,
            )?;
            let mut distance = vec![0.0; data.len()];
            for (position, &row) in treated.iter().chain(controls).enumerate() {
                distance[row as usize] = prepared.estimate.distance_scores[position];
            }
            Ok((Some(distance), Some(prepared.estimate)))
        }
        Distance::Score { column } => {
            let distance = groups
                .rows
                .iter()
                .enumerate()
                .map(|(row, record)| {
                    record.numeric(column).ok_or_else(|| {
                        Error::option(
                            "distance",
                            format!(
                                "the score column {column} has no value at row {row} (id `{}`); \
                                 give every unit a score",
                                record.id()
                            ),
                        )
                    })
                })
                .collect::<Result<Vec<f64>, Error>>()?;
            Ok((Some(distance), None))
        }
        Distance::Mahalanobis | Distance::Euclidean { .. } | Distance::None => Ok((None, None)),
    }
}

/// What a matcher's output becomes.
struct Built {
    kind: MatchKind,
    sets: Vec<(u32, u16, Vec<u32>)>,
    strata: Option<Strata>,
    /// The focal rows in no set, in row order, with their reasons.
    unmatched: Vec<(u32, Unmatched)>,
    /// The other group's units left out, which move the ATE.
    other_dropped: usize,
    estimand: Option<EstimandReport>,
    engine: Option<MatchOutcome>,
}

/// The rows of the data by their ids.
fn rows_by_id<'a>(groups: &'a Groups<'_>) -> HashMap<&'a str, u32> {
    groups
        .rows
        .iter()
        .enumerate()
        .map(|(row, record)| (record.id(), u32::try_from(row).expect("rows fit u32")))
        .collect()
}

fn from_pairs(
    groups: &Groups<'_>,
    outcome: &MatchOutcome,
    classifier: &Classifier<'_>,
) -> Result<Built, Error> {
    let row_of = rows_by_id(groups);
    let row = |id: &str| -> Result<u32, Error> {
        row_of
            .get(id)
            .copied()
            .ok_or_else(|| Error::UnknownCase { id: id.to_string() })
    };
    let mut sets: Vec<(u32, u16, Vec<u32>)> = Vec::new();
    let mut set_of: HashMap<u32, usize> = HashMap::new();
    for pair in &outcome.pairs {
        let focal = row(&pair.case_id)?;
        let control = row(&pair.control_id)?;
        let set = *set_of.entry(focal).or_insert_with(|| {
            sets.push((focal, 0, Vec::new()));
            sets.len() - 1
        });
        sets[set].2.push(control);
    }
    let unmatched = groups
        .focal
        .iter()
        .filter(|row| !set_of.contains_key(row))
        .map(|&row| (row, classifier.reason(row, Unmatched::UsedUp)))
        .collect();
    let mut engine = outcome.clone();
    engine.pairs = Vec::new();
    Ok(Built {
        kind: MatchKind::Pairs,
        sets,
        strata: None,
        unmatched,
        other_dropped: 0,
        estimand: Some(EstimandReport::from_diagnostics(&outcome.diagnostics)),
        engine: Some(engine),
    })
}

/// Full, quick, exact and coarsened exact matching: units by position, the
/// matcher's first group and then its second.
fn from_subclassed(
    groups: &Groups<'_>,
    units: &SubclassedUnits,
    options: &Options,
    classifier: &Classifier<'_>,
    full: bool,
) -> Result<Built, Error> {
    let (first, second) = groups.matcher_rows();
    let position_rows: Vec<u32> = first.iter().chain(second).copied().collect();
    // Full matching is given the focal group first, so its weights are those
    // of the effect in its first group; the others are given the treated
    // first and weigh by the estimand.
    let estimand = if full && options.estimand == Estimand::Atc {
        Estimand::Att
    } else {
        options.estimand
    };
    let n = groups.rows.len();
    let mut subclass = vec![None; n];
    let mut weight = vec![0.0; n];
    for (position, &row) in position_rows.iter().enumerate() {
        if let Some(number) = units.subclass[position] {
            subclass[row as usize] = Some(u32::try_from(number).map_err(|_| Error::TooManyUnits)?);
            weight[row as usize] = units.weight(estimand, position).unwrap_or(0.0);
        }
    }
    let kind = if matches!(options.method, Method::Exact | Method::Cem(_)) {
        MatchKind::Strata
    } else {
        MatchKind::Subclasses
    };
    let fallback = if full {
        Unmatched::NotSelected
    } else {
        Unmatched::EmptyStratum
    };
    let unmatched = groups
        .focal
        .iter()
        .filter(|&&row| subclass[row as usize].is_none())
        .map(|&row| {
            let reason = if full {
                classifier.reason(row, fallback.clone())
            } else {
                fallback.clone()
            };
            (row, reason)
        })
        .collect();
    Ok(strata_result(groups, kind, subclass, weight, unmatched))
}

fn from_subclassification(
    groups: &Groups<'_>,
    outcome: &SubclassificationOutcome,
) -> Result<Built, Error> {
    let (first, second) = groups.matcher_rows();
    let n = groups.rows.len();
    let mut subclass = vec![None; n];
    let mut weight = vec![0.0; n];
    for (position, &row) in first.iter().chain(second).enumerate() {
        if let Some(number) = outcome.subclass[position] {
            subclass[row as usize] = Some(u32::try_from(number).map_err(|_| Error::TooManyUnits)?);
            weight[row as usize] = outcome.weight(position).unwrap_or(0.0);
        }
    }
    let unmatched = groups
        .focal
        .iter()
        .filter(|&&row| subclass[row as usize].is_none())
        .map(|&row| (row, Unmatched::EmptyStratum))
        .collect();
    Ok(strata_result(
        groups,
        MatchKind::Subclasses,
        subclass,
        weight,
        unmatched,
    ))
}

fn strata_result(
    groups: &Groups<'_>,
    kind: MatchKind,
    subclass: Vec<Option<u32>>,
    weight: Vec<f64>,
    unmatched: Vec<(u32, Unmatched)>,
) -> Built {
    let n = groups.rows.len();
    let mut focal = vec![false; n];
    for &row in &groups.focal {
        focal[row as usize] = true;
    }
    let other_dropped = groups
        .other
        .iter()
        .filter(|&&row| subclass[row as usize].is_none())
        .count();
    Built {
        kind,
        sets: Vec::new(),
        strata: Some(Strata {
            subclass,
            weight,
            focal,
        }),
        unmatched,
        other_dropped,
        estimand: None,
        engine: None,
    }
}

/// Why a focal unit got no match, read off the data after the match, so
/// the matcher's draws and order are untouched: the first stage that left
/// it no unit of the other group, its exact strata, the calipers on
/// columns, the distance caliper; past those, `fallback`, the reason of a
/// unit whose eligible matches went elsewhere.
struct Classifier<'a> {
    groups: &'a Groups<'a>,
    exact: Vec<String>,
    /// The calipers on columns, in their units.
    calipers: Vec<(String, f64)>,
    /// The distance caliper in the units of the distance.
    width: Option<f64>,
    scores: Option<&'a [f64]>,
    covariate_distance: Option<DistanceSpec>,
    estimand: Estimand,
}

impl Classifier<'_> {
    fn reason(&self, focal: u32, fallback: Unmatched) -> Unmatched {
        let rows = &self.groups.rows;
        let unit = &rows[focal as usize];
        let in_stratum: Vec<u32> = self
            .groups
            .other
            .iter()
            .copied()
            .filter(|&other| {
                self.exact
                    .iter()
                    .all(|key| unit.stratum(key) == rows[other as usize].stratum(key))
            })
            .collect();
        if in_stratum.is_empty() {
            return Unmatched::NoCandidateInStratum;
        }
        let within: Vec<u32> = in_stratum
            .into_iter()
            .filter(|&other| {
                self.calipers.iter().all(|(field, width)| {
                    match (unit.numeric(field), rows[other as usize].numeric(field)) {
                        (Some(a), Some(b)) => (a - b).abs() <= *width,
                        _ => false,
                    }
                })
            })
            .collect();
        if within.is_empty() {
            return Unmatched::Refused(ConstraintReason::CaliperExceeded);
        }
        let Some(width) = self.width else {
            return fallback;
        };
        let near = match (self.scores, &self.covariate_distance) {
            (Some(scores), _) => within
                .iter()
                .any(|&other| (scores[focal as usize] - scores[other as usize]).abs() <= width),
            (None, Some(spec)) => match self.metric(spec) {
                Some(config) => {
                    let metric = config.metric();
                    within.iter().any(|&other| {
                        metric
                            .distance(unit, &rows[other as usize])
                            .is_some_and(|distance| distance <= width)
                    })
                }
                None => true,
            },
            (None, None) => true,
        };
        if near {
            fallback
        } else {
            Unmatched::BeyondCaliper
        }
    }

    /// The covariate distance as the matcher built it.
    fn metric(&self, spec: &DistanceSpec) -> Option<DistanceConfig> {
        let (first, second) = self.groups.matcher_rows();
        build_distance(
            spec,
            &self.groups.records(first),
            &self.groups.records(second),
            self.estimand,
            0,
            false,
        )
        .ok()
        .and_then(|built| built.config)
    }
}

/// The lines `Display` prints above the sample sizes: the method, the
/// distance, the estimand and the constraints.
fn header(options: &Options, estimand: &EstimandReport) -> Vec<String> {
    let mut lines = vec![format!(
        "Treatment-group matching: {}",
        describe(&options.method)
    )];
    let distance = match &options.distance {
        Distance::Propensity(propensity) => format!(
            "propensity score, {} regression, {} scale",
            match propensity.link {
                super::Link::Logit => "logistic",
                super::Link::Probit => "probit",
                super::Link::Cloglog => "complementary log-log",
            },
            match propensity.scale {
                super::Scale::Probability => "probability",
                super::Scale::Linear => "linear predictor",
            }
        ),
        Distance::Mahalanobis => "Mahalanobis distance of the covariates".to_string(),
        Distance::Euclidean { scaled: true } => "scaled Euclidean distance".to_string(),
        Distance::Euclidean { scaled: false } => "Euclidean distance".to_string(),
        Distance::Score { column } => format!("the score column {column}"),
        Distance::None => "none".to_string(),
    };
    lines.push(format!("  distance  {distance}"));
    let caliper = match &options.method {
        Method::Nearest(nearest) => nearest.caliper,
        Method::Full(full) => full.caliper,
        _ => None,
    };
    if let Some(caliper) = caliper {
        lines.push(match caliper {
            Caliper::Sd(width) => format!("  caliper   {width} standard deviations"),
            Caliper::Units(width) => format!("  caliper   {width} in the units of the distance"),
        });
    }
    lines.push(format!(
        "  estimand  {} (realised {})",
        estimand.requested.as_str(),
        estimand.realised.as_str()
    ));
    let constraints: Vec<String> = options
        .constraints
        .iter()
        .map(|constraint| match constraint.rule() {
            Rule::Exact { column } => format!("{column} exact"),
            Rule::Within { column, width } => format!("{column} within {width}"),
            Rule::WithinDays { column, days } => format!("{column} within {days} days"),
            Rule::BirthWindow { days } => format!("birth within {days} days"),
        })
        .collect();
    if !constraints.is_empty() {
        lines.push(format!("  constraints  {}", constraints.join(", ")));
    }
    if let Some(seed) = options.seed {
        lines.push(format!("  seed      {seed}"));
    }
    lines
}
