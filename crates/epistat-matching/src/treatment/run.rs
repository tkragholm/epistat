//! The run of treatment-group matching: the options checked against the
//! data, the distance, the matcher of the spec, and its output as a
//! [`Matched`] by rows of the data.

use epistat_core::Seed;
use std::collections::{BTreeMap, HashMap};

use super::{
    Caliper, Cem, Covariates, Distance, K2k, Method, Options, PairDistances, binning_spec, describe,
};
use crate::cohort::CohortRow;
use crate::matched::{
    DataKey, EstimandReport, MatchKind, Matched, MatchedParts, MethodReport, PassSummary, Role,
    Strata, Unmatched, UnmatchedUnit,
};
use crate::matching::{
    CemVariable, DistanceConfig, DistanceMetric, MatchingRecord, PropensityScoreEstimate,
    cem_strata, prepare_propensity_distance_config,
};
use crate::named_constraints::Rule;
use crate::spec::{
    CardinalityMatch, CemVariableSpec, DistanceSpec, SpecInput, SpecOutput, build_distance,
    propensity_config, run_spec,
};
use crate::types::{ConstraintReason, Estimand, MatchOutcome, TrimmedUnits};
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
    /// Whether each row is treated.
    treated: &'a [bool],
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

    /// The row of each code: a view codes its ids densely, so entry `c` is
    /// the row whose id has code `c`.
    fn rows_by_id(&self) -> Vec<u32> {
        let mut row_of = vec![0_u32; self.rows.len()];
        for (row, record) in self.rows.iter().enumerate() {
            row_of[record.id() as usize] = u32::try_from(row).expect("rows fit u32");
        }
        row_of
    }
}

/// Matches the groups of `data` with checked `options`.
#[expect(
    clippy::too_many_lines,
    reason = "the steps of one run in order: groups, distance, spec, match, result"
)]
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
        treated,
    };
    let treated_rows: Vec<u32> = (0..n)
        .filter(|&row| treated[row])
        .map(|row| u32::try_from(row).expect("rows fit u32"))
        .collect();
    let control_rows: Vec<u32> = (0..n)
        .filter(|&row| !treated[row])
        .map(|row| u32::try_from(row).expect("rows fit u32"))
        .collect();
    let sampling: Option<BTreeMap<u32, f64>> = data.sampling_weights().map(|weights| {
        groups
            .rows
            .iter()
            .zip(weights)
            .map(|(record, &weight)| (record.id(), weight))
            .collect()
    });

    let (mut distance, mut propensity) = scores(
        data,
        options,
        &groups,
        (&treated_rows, &control_rows),
        sampling.as_ref(),
    )?;
    let score_map: BTreeMap<u32, f64> = distance.as_ref().map_or_else(BTreeMap::new, |d| {
        groups
            .rows
            .iter()
            .zip(d)
            .map(|(record, &score)| (record.id(), score))
            .collect()
    });
    let mut spec = options.to_spec(options.spec_distance(score_map, sampling.as_ref()));
    if let Distance::Matrix(matrix) = &options.distance {
        spec.distance = matrix_spec(&groups, matrix);
    }
    match &options.method {
        Method::Exact if options.covariates == Covariates::All => {
            spec.exact.retain(|key| !key.is_empty());
            spec.exact
                .extend(covariates.iter().map(|(name, _)| name.clone()));
        }
        Method::Cem(cem) => {
            spec.cem.variables = cem_variables(cem, &covariates);
            if let (Some(k2k), Some(k2k_spec)) = (&cem.k2k, spec.cem.k2k.as_mut()) {
                k2k_spec.distance = k2k_distance(options, k2k, &groups, sampling.as_ref())?;
            }
        }
        Method::Cardinality(cardinality) => {
            let profile = cardinality.ratio.is_none() || options.estimand == Estimand::Ate;
            if profile {
                spec.cardinality.sampling_weights.clone_from(&sampling);
            }
        }
        _ => {}
    }
    // The caliper's width in the units of the distance, as the matcher
    // reads it.
    let caliper = match &options.method {
        Method::Nearest(nearest) => nearest.caliper,
        Method::Full(full) => full.caliper,
        Method::Genetic(genetic) => genetic.caliper,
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
    if let (Method::Full(_) | Method::Genetic(_), Some(Caliper::Sd(_)), Some(width)) =
        (&options.method, caliper, width)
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
        covariate_distance: options.covariate_distance(&options.distance),
        matrix: match &options.distance {
            Distance::Matrix(matrix) => Some(MatrixLookup::new(matrix, treated)),
            _ => None,
        },
        estimand: spec.estimand,
    };
    let trimmed = trimmed_units(&output);
    let mut report = None;
    let (mut built, refit) = match output {
        SpecOutput::Pairs {
            outcome,
            propensity,
        } => {
            let fallback = match &options.method {
                Method::Cem(Cem { k2k: Some(_), .. }) => None,
                _ => Some(Unmatched::UsedUp),
            };
            let mut built = from_pairs(&groups, &outcome, &classifier, fallback.as_ref())?;
            if fallback.is_none() {
                k2k_reasons(&groups, &spec.cem.variables, &mut built.unmatched)?;
            }
            (built, propensity)
        }
        SpecOutput::Genetic { outcome, search } => {
            report = Some(MethodReport::Genetic(search));
            (
                from_pairs(&groups, &outcome, &classifier, Some(&Unmatched::UsedUp))?,
                None,
            )
        }
        SpecOutput::Full(units) => (
            from_subclassed(&groups, &units, options, &classifier, true)?,
            None,
        ),
        SpecOutput::Quick(units) | SpecOutput::Exact(units) => (
            from_subclassed(&groups, &units, options, &classifier, false)?,
            None,
        ),
        SpecOutput::Subclass {
            outcome,
            propensity,
        } => (from_subclassification(&groups, &outcome)?, propensity),
        SpecOutput::Cardinality(selection) => {
            report = Some(MethodReport::Cardinality(selection.outcome.strata.clone()));
            (from_cardinality(&groups, &selection, &classifier)?, None)
        }
        _ => {
            return Err(Error::Invalid(
                "the matcher returned an output the treatment task does not read".to_string(),
            ));
        }
    };
    if options.discard.is_some_and(|discard| discard.reestimate)
        && let Some(refit) = refit
    {
        // The kept units' scores are those of the second fit and the
        // discarded units' those of the first, as `matchit()` reports them.
        let row_of = groups.rows_by_id();
        let mut column = distance.clone().unwrap_or_else(|| vec![0.0; n]);
        for (position, id) in refit.ids.iter().enumerate() {
            if let Some(&row) = row_of.get(*id as usize) {
                column[row as usize] = refit.distance_scores[position];
            }
        }
        distance = Some(column);
        propensity = Some(*refit);
    }

    // The units common support left out, focal ones listed as discarded.
    let row_of = groups.rows_by_id();
    let mut discarded = vec![false; n];
    for id in trimmed.cases.iter().chain(&trimmed.controls) {
        if let Some(&row) = row_of.get(*id as usize) {
            discarded[row as usize] = true;
        }
    }
    for (row, reason) in &mut built.unmatched {
        if discarded[*row as usize] {
            *reason = Unmatched::Discarded;
        }
    }
    let other_discarded: Vec<u32> = groups
        .other
        .iter()
        .copied()
        .filter(|&row| discarded[row as usize])
        .collect();
    let n_discarded = built
        .unmatched
        .iter()
        .filter(|(_, reason)| *reason == Unmatched::Discarded)
        .count();
    // The weights of the stratifying methods; cardinality matching's are
    // those of its selection.
    if let (Some(strata), Some(weights)) = (built.strata.as_mut(), data.sampling_weights())
        && !matches!(options.method, Method::Cardinality(_))
    {
        sampling_weighted(strata, &groups, weights, options.estimand);
    }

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
    let header = header(options, &estimand, data.sampling_weights().is_some());
    let pass = PassSummary {
        name: "all".to_string(),
        ran: true,
        seed: options.seed,
        cases: n_focal,
        matched: matched_focal,
        unmatched: built.unmatched.len() - n_discarded,
        discarded: n_discarded,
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
            Method::Genetic(genetic) => genetic.replace,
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
        other_discarded,
        sampling_weights: data.sampling_weights().map(<[f64]>::to_vec),
        report,
        data_key: Some(DataKey::of_treatment(data)),
        score_subclasses: matches!(options.method, Method::Subclass(_)),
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
        Method::Exact | Method::Cem(_) | Method::Cardinality(_) | Method::Genetic(_) => true,
        Method::RandomEligible(_) => false,
        _ => !matches!(
            options.distance,
            Distance::Score { .. } | Distance::Matrix(_)
        ),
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
    if let Distance::Matrix(matrix) = &options.distance {
        check_matrix(data, matrix)?;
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
            match cem.k2k.as_ref().map(|k2k| &k2k.distance) {
                Some(Distance::Score { column }) => expect_kind(data, column, ColumnKind::Numeric)?,
                Some(Distance::Matrix(matrix)) => check_matrix(data, matrix)?,
                _ => {}
            }
        }
        Method::Nearest(super::Nearest {
            mahvars: Some(names),
            ..
        })
        | Method::Cardinality(super::Cardinality {
            mahvars: Some(names),
            ..
        }) => {
            for name in names {
                if data.column_kind(name)? == ColumnKind::Date {
                    return Err(Error::WrongColumnKind {
                        name: name.clone(),
                        expected: ColumnKind::Numeric,
                        found: ColumnKind::Date,
                    });
                }
            }
        }
        Method::Optimal(super::Optimal {
            fine_balance: Some(balance),
            ..
        }) => {
            for name in balance.levels.iter().flatten() {
                data.check_exact_key(name, ExactMissing::Refuse)?;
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
    if data.sampling_weights().is_some() {
        check_sampling(options)?;
    }
    Ok(covariates)
}

/// Refuses sampling weights where `matchit()` reads them in a way this
/// crate does not follow: the covariances of a Mahalanobis or scaled
/// Euclidean distance (also of `mahvars` and of k:k pairing), the balance
/// tests of genetic matching, and cardinality matching with a ratio, which
/// `matchit()` refuses too.
fn check_sampling(options: &Options) -> Result<(), Error> {
    let scaled = |distance: &Distance| {
        matches!(
            distance,
            Distance::Mahalanobis(_)
                | Distance::RobustMahalanobis
                | Distance::Euclidean { scaled: true }
        )
    };
    let refused = match &options.method {
        Method::Genetic(_) => {
            Some("genetic matching weights its balance tests by them, which this crate does not do")
        }
        Method::Nearest(super::Nearest {
            mahvars: Some(_), ..
        }) => Some("mahvars scales its Mahalanobis distance by weighted variances"),
        Method::Cardinality(cardinality)
            if cardinality.ratio.is_some() && options.estimand != Estimand::Ate =>
        {
            Some(
                "cardinality matching with a ratio has no fixed target to weight; use profile \
                 matching, a ratio of None or the ATE",
            )
        }
        Method::Cem(Cem { k2k: Some(k2k), .. }) if scaled(&k2k.distance) => {
            Some("k:k pairing on this distance scales it by weighted variances")
        }
        _ if scaled(&options.distance) => {
            Some("a Mahalanobis or scaled Euclidean distance scales by weighted variances")
        }
        _ => None,
    };
    match refused {
        Some(why) => Err(Error::option(
            "sampling_weights",
            format!(
                "{why}, as matchit() does; drop the sampling weights or use another distance \
                 or method"
            ),
        )),
        None => Ok(()),
    }
}

/// Refuses a distance matrix whose shape is not the treated by the
/// untreated, or with a negative or non-finite entry.
fn check_matrix(data: &TreatmentData, matrix: &PairDistances) -> Result<(), Error> {
    let n_treated = data.n_treated();
    let n_untreated = data.len() - n_treated;
    if matrix.rows.len() != n_treated || matrix.rows.iter().any(|row| row.len() != n_untreated) {
        return Err(Error::option(
            "distance",
            format!(
                "the distance matrix must have a row for each of the {n_treated} treated units \
                 and a column for each of the {n_untreated} untreated units"
            ),
        ));
    }
    if let Some(value) = matrix
        .rows
        .iter()
        .flatten()
        .flatten()
        .find(|value| !(value.is_finite() && **value >= 0.0))
    {
        return Err(Error::option(
            "distance",
            format!("a distance of {value} is in the matrix; use None to forbid a pair"),
        ));
    }
    Ok(())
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

/// The score of every row and the fitted model, for a score distance. The
/// model is fitted on the treated, then the untreated, each in row order.
fn scores(
    data: &TreatmentData,
    options: &Options,
    groups: &Groups<'_>,
    (treated, controls): (&[u32], &[u32]),
    sampling: Option<&BTreeMap<u32, f64>>,
) -> Result<(Option<Vec<f64>>, Option<PropensityScoreEstimate>), Error> {
    match &options.distance {
        Distance::Propensity(propensity) => {
            let (distance, estimate) = fit_propensity(
                data,
                options,
                *propensity,
                groups,
                treated,
                controls,
                sampling,
            )?;
            Ok((Some(distance), Some(estimate)))
        }
        Distance::Score { column } => Ok((Some(score_column(groups, column)?), None)),
        Distance::Mahalanobis(_)
        | Distance::RobustMahalanobis
        | Distance::Euclidean { .. }
        | Distance::Matrix(_)
        | Distance::None => Ok((None, None)),
    }
}

/// The propensity model fitted on the treated and the untreated, and the
/// score of every row.
fn fit_propensity(
    data: &TreatmentData,
    options: &Options,
    propensity: super::Propensity,
    groups: &Groups<'_>,
    treated: &[u32],
    controls: &[u32],
    sampling: Option<&BTreeMap<u32, f64>>,
) -> Result<(Vec<f64>, PropensityScoreEstimate), Error> {
    let spec = options.propensity_spec(propensity, sampling);
    let config = propensity_config(
        &spec,
        options.estimand,
        options.seed.unwrap_or(Seed(0)),
        None,
        false,
    )?;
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
    Ok((distance, prepared.estimate))
}

/// The values of a score column, every row; a null is refused.
fn score_column(groups: &Groups<'_>, column: &str) -> Result<Vec<f64>, Error> {
    groups
        .rows
        .iter()
        .enumerate()
        .map(|(row, record)| {
            record.numeric(column).ok_or_else(|| {
                Error::option(
                    "distance",
                    format!(
                        "the score column {column} has no value at row {row} (id `{}`); give \
                         every unit a score",
                        record.cohort().label(record.id()).unwrap_or_default()
                    ),
                )
            })
        })
        .collect()
}

/// The distance matrix as the spec takes it: a row per unit of the
/// matcher's first group and a column per unit of its second.
fn matrix_spec(groups: &Groups<'_>, matrix: &PairDistances) -> DistanceSpec {
    let (first, second) = groups.matcher_rows();
    let id = |row: &u32| groups.rows[*row as usize].id();
    let lookup = MatrixLookup::new(matrix, groups.treated);
    DistanceSpec::Matrix {
        case_ids: first.iter().map(id).collect(),
        control_ids: second.iter().map(id).collect(),
        values: first
            .iter()
            .map(|&a| second.iter().map(|&b| lookup.get(a, b)).collect())
            .collect(),
        caliper: None,
    }
}

/// A distance matrix read by the rows of the data.
struct MatrixLookup<'a> {
    matrix: &'a PairDistances,
    /// The position of each row within its group.
    position: Vec<usize>,
    treated: &'a [bool],
}

impl<'a> MatrixLookup<'a> {
    fn new(matrix: &'a PairDistances, treated: &'a [bool]) -> Self {
        let (mut t, mut c) = (0, 0);
        let position = treated
            .iter()
            .map(|&is_treated| {
                let counter = if is_treated { &mut t } else { &mut c };
                *counter += 1;
                *counter - 1
            })
            .collect();
        Self {
            matrix,
            position,
            treated,
        }
    }

    /// The distance between the rows `a` and `b`, one treated and one not.
    fn get(&self, a: u32, b: u32) -> Option<f64> {
        let (a, b) = (a as usize, b as usize);
        let (t, c) = if self.treated[a] { (a, b) } else { (b, a) };
        self.matrix.rows[self.position[t]][self.position[c]]
    }
}

/// The distance of k:k pairing with the data filled in: a score column's
/// values, a matrix, a propensity model's sampling weights.
fn k2k_distance(
    options: &Options,
    k2k: &K2k,
    groups: &Groups<'_>,
    sampling: Option<&BTreeMap<u32, f64>>,
) -> Result<Option<DistanceSpec>, Error> {
    let by_id = |values: Vec<f64>| -> BTreeMap<u32, f64> {
        groups
            .rows
            .iter()
            .zip(values)
            .map(|(record, value)| (record.id(), value))
            .collect()
    };
    Ok(match &k2k.distance {
        Distance::None => None,
        Distance::Score { column } => Some(DistanceSpec::Scores {
            scores: by_id(score_column(groups, column)?),
            caliper: None,
        }),
        Distance::Matrix(matrix) => Some(matrix_spec(groups, matrix)),
        Distance::Propensity(propensity) => Some(options.propensity_spec(*propensity, sampling)),
        distance => options.covariate_distance(distance),
    })
}

/// The variables of coarsened exact matching: every covariate, cut as the
/// options say.
fn cem_variables(cem: &Cem, covariates: &[(String, ColumnKind)]) -> Vec<CemVariableSpec> {
    covariates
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
        .collect()
}

/// The units the matcher left out for common support, by id, the
/// matcher's first group as cases.
fn trimmed_units(output: &SpecOutput) -> TrimmedUnits {
    let mut trimmed = match output {
        SpecOutput::Pairs { outcome, .. } | SpecOutput::Genetic { outcome, .. } => {
            outcome.diagnostics.common_support_trimmed_ids.clone()
        }
        SpecOutput::Full(units) | SpecOutput::Quick(units) | SpecOutput::Exact(units) => {
            units.trimmed.clone()
        }
        SpecOutput::Subclass { outcome, .. } => outcome.trimmed.clone(),
        _ => TrimmedUnits::default(),
    };
    let estimate = match output {
        SpecOutput::Pairs { propensity, .. } | SpecOutput::Subclass { propensity, .. } => {
            propensity.as_deref()
        }
        _ => None,
    };
    if let Some(estimate) = estimate {
        trimmed
            .cases
            .extend(estimate.discarded_cases.iter().copied());
        trimmed
            .controls
            .extend(estimate.discarded_controls.iter().copied());
    }
    trimmed
}

/// The weights of subclasses and strata with the shares of treated units
/// weighted by the sampling weights, as `matchit()` computes them: with `p`
/// the weighted share of treated units in the subclass, the treated weigh
/// 1, `(1 - p) / p` and `1 / p` and the untreated `p / (1 - p)`, 1 and
/// `1 / (1 - p)` for the ATT, the ATC and the ATE.
fn sampling_weighted(
    strata: &mut Strata,
    groups: &Groups<'_>,
    weights: &[f64],
    estimand: Estimand,
) {
    let mut sums: BTreeMap<u32, (f64, f64)> = BTreeMap::new();
    for (row, subclass) in strata.subclass.iter().enumerate() {
        if let Some(subclass) = subclass {
            let entry = sums.entry(*subclass).or_insert((0.0, 0.0));
            if groups.treated[row] {
                entry.0 += weights[row];
            } else {
                entry.1 += weights[row];
            }
        }
    }
    for (row, subclass) in strata.subclass.iter().enumerate() {
        let Some(subclass) = subclass else {
            continue;
        };
        let (t, c) = sums[subclass];
        let p = t / (t + c);
        strata.weight[row] = match (estimand, groups.treated[row]) {
            (Estimand::Att, true) | (Estimand::Atc, false) => 1.0,
            (Estimand::Att, false) => p / (1.0 - p),
            (Estimand::Atc, true) => (1.0 - p) / p,
            (_, true) => 1.0 / p,
            (_, false) => 1.0 / (1.0 - p),
        };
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

/// Pairs by id. A focal unit without a match gets the reason the
/// classifier reads off the data, `fallback` past its stages; with no
/// fallback, `NotSelected` until the caller sets the reason.
fn from_pairs(
    groups: &Groups<'_>,
    outcome: &MatchOutcome,
    classifier: &Classifier<'_>,
    fallback: Option<&Unmatched>,
) -> Result<Built, Error> {
    let row_of = groups.rows_by_id();
    let row = |id: u32| -> Result<u32, Error> {
        row_of
            .get(id as usize)
            .copied()
            .ok_or(Error::UnknownCase { id })
    };
    let mut sets: Vec<(u32, u16, Vec<u32>)> = Vec::new();
    let mut set_of: HashMap<u32, usize> = HashMap::new();
    for pair in &outcome.pairs {
        let focal = row(pair.case_id)?;
        let control = row(pair.control_id)?;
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
        .map(|&row| {
            let reason = fallback.map_or(Unmatched::NotSelected, |fallback| {
                classifier.reason(row, fallback.clone())
            });
            (row, reason)
        })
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

/// The reasons of the focal units k:k pairing left out: no unit of the
/// other group in their coarsened stratum, or all of them paired with
/// others.
fn k2k_reasons(
    groups: &Groups<'_>,
    variables: &[CemVariableSpec],
    unmatched: &mut [(u32, Unmatched)],
) -> Result<(), Error> {
    let variables: Vec<CemVariable> = variables
        .iter()
        .map(|variable| match variable {
            CemVariableSpec::Numeric { name, binning } => {
                CemVariable::numeric(name.clone(), binning.into())
            }
            CemVariableSpec::Categorical { name, groups } => {
                CemVariable::categorical(name.clone(), groups.clone())
            }
        })
        .collect();
    let (first, second) = groups.matcher_rows();
    let strata = cem_strata(&groups.records(first), &groups.records(second), &variables)?;
    let position: HashMap<u32, usize> = first
        .iter()
        .enumerate()
        .map(|(position, &row)| (row, position))
        .collect();
    for (row, reason) in unmatched {
        *reason = match position.get(row).and_then(|&at| strata.cases[at]) {
            Some(_) => Unmatched::UsedUp,
            None => Unmatched::EmptyStratum,
        };
    }
    Ok(())
}

/// Full, quick, exact and coarsened exact matching: units by id, the
/// matcher's first group and then its second.
fn from_subclassed(
    groups: &Groups<'_>,
    units: &SubclassedUnits,
    options: &Options,
    classifier: &Classifier<'_>,
    full: bool,
) -> Result<Built, Error> {
    // Full matching is given the focal group first, so its weights are those
    // of the effect in its first group; the others are given the treated
    // first and weigh by the estimand.
    let estimand = if full && options.estimand == Estimand::Atc {
        Estimand::Att
    } else {
        options.estimand
    };
    let row_of = groups.rows_by_id();
    let n = groups.rows.len();
    let mut subclass = vec![None; n];
    let mut weight = vec![0.0; n];
    for (position, id) in units.ids.iter().enumerate() {
        let row = *row_of
            .get(*id as usize)
            .ok_or(Error::UnknownCase { id: *id })?;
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
    let row_of = groups.rows_by_id();
    let n = groups.rows.len();
    let mut subclass = vec![None; n];
    let mut weight = vec![0.0; n];
    for (position, id) in outcome.ids.iter().enumerate() {
        let row = *row_of
            .get(*id as usize)
            .ok_or(Error::UnknownCase { id: *id })?;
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

/// Cardinality and profile matching: the selected units with their
/// weights; with `mahvars`, each pair a subclass.
fn from_cardinality(
    groups: &Groups<'_>,
    selection: &CardinalityMatch,
    classifier: &Classifier<'_>,
) -> Result<Built, Error> {
    let row_of = groups.rows_by_id();
    let n = groups.rows.len();
    let outcome = &selection.outcome;
    let mut subclass = vec![None; n];
    let mut weight = vec![0.0; n];
    for (position, id) in selection.ids.iter().enumerate() {
        let row = *row_of
            .get(*id as usize)
            .ok_or(Error::UnknownCase { id: *id })? as usize;
        if !outcome.selected[position] {
            continue;
        }
        let number = match &outcome.pairs {
            Some(pairs) => pairs[position],
            None => Some(0),
        };
        if let Some(number) = number {
            subclass[row] = Some(u32::try_from(number).map_err(|_| Error::TooManyUnits)?);
            weight[row] = outcome.weights[position];
        }
    }
    let kind = if outcome.pairs.is_some() {
        MatchKind::Subclasses
    } else {
        MatchKind::Selection
    };
    let unmatched = groups
        .focal
        .iter()
        .filter(|&&row| subclass[row as usize].is_none())
        .map(|&row| (row, classifier.reason(row, Unmatched::NotSelected)))
        .collect();
    Ok(strata_result(groups, kind, subclass, weight, unmatched))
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
    matrix: Option<MatrixLookup<'a>>,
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
        if let Some(matrix) = &self.matrix {
            // A forbidden pair is beyond any caliper.
            let width = self.width.unwrap_or(f64::INFINITY);
            let near = within.iter().any(|&other| {
                matrix
                    .get(focal, other)
                    .is_some_and(|distance| distance <= width)
            });
            return if near {
                fallback
            } else {
                Unmatched::BeyondCaliper
            };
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
            Seed(0),
            false,
        )
        .ok()
        .and_then(|built| built.config)
    }
}

/// The lines `Display` prints above the sample sizes: the method, the
/// distance, the estimand, the constraints, the common support and the
/// seed.
fn header(options: &Options, estimand: &EstimandReport, sampling: bool) -> Vec<String> {
    let mut lines = vec![format!(
        "Treatment-group matching: {}",
        describe(&options.method)
    )];
    lines.push(format!(
        "  distance  {}",
        describe_distance(&options.distance)
    ));
    if let Method::Nearest(super::Nearest {
        mahvars: Some(names),
        ..
    }) = &options.method
    {
        lines.push(format!(
            "  mahvars   Mahalanobis distance of {}",
            names.join(", ")
        ));
    }
    if let Method::Cem(Cem { k2k: Some(k2k), .. }) = &options.method {
        lines.push(format!(
            "  k:k       pairs by {}",
            describe_distance(&k2k.distance)
        ));
    }
    let caliper = match &options.method {
        Method::Nearest(nearest) => nearest.caliper,
        Method::Full(full) => full.caliper,
        Method::Genetic(genetic) => genetic.caliper,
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
    if let Some(discard) = options.discard {
        lines.push(format!(
            "  discard   {} outside common support{}",
            match discard.group {
                super::DiscardGroup::Treated => "treated",
                super::DiscardGroup::Control => "untreated",
                super::DiscardGroup::Both => "treated and untreated",
            },
            if discard.reestimate {
                ", model fitted again"
            } else {
                ""
            }
        ));
    }
    if sampling {
        lines.push("  sampling weights given".to_string());
    }
    if let Some(seed) = options.seed {
        lines.push(format!("  seed      {seed}"));
    }
    lines
}

fn describe_distance(distance: &Distance) -> String {
    match distance {
        Distance::Propensity(propensity) => format!(
            "propensity score, {}, {} scale",
            match propensity.model {
                super::PsModel::Glm => match propensity.link {
                    super::Link::Logit => "logistic regression".to_string(),
                    super::Link::Probit => "probit regression".to_string(),
                    super::Link::Cloglog => "complementary log-log regression".to_string(),
                },
                super::PsModel::ElasticNet { alpha, lambda, .. } => {
                    format!("elastic net, alpha {alpha}, lambda {lambda}")
                }
                super::PsModel::ElasticNetCv { alpha, folds, .. } => {
                    format!("elastic net, alpha {alpha}, penalty by {folds}-fold cross-validation")
                }
                super::PsModel::Cbps { over: true } => {
                    "covariate balancing, over-identified".to_string()
                }
                super::PsModel::Cbps { over: false } => {
                    "covariate balancing, just identified".to_string()
                }
            },
            match propensity.scale {
                super::Scale::Probability => "probability",
                super::Scale::Linear => "linear predictor",
            }
        ),
        Distance::RobustMahalanobis => {
            "rank-based Mahalanobis distance of the covariates".to_string()
        }
        Distance::Mahalanobis(_) => "Mahalanobis distance of the covariates".to_string(),
        Distance::Euclidean { scaled: true } => "scaled Euclidean distance".to_string(),
        Distance::Euclidean { scaled: false } => "Euclidean distance".to_string(),
        Distance::Score { column } => format!("the score column {column}"),
        Distance::Matrix(_) => "a matrix of pair distances".to_string(),
        Distance::None => "none".to_string(),
    }
}
