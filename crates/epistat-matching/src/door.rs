//! The table door of treatment-group matching: [`MatchGroups`] names the
//! columns of a [`Table`] by role, reads them into the engine's
//! [`TreatmentData`] and runs [`treatment::match_groups`](crate::treatment::match_groups).
//! The result keeps the specification, so its balance and effects read the
//! same table again by name. [`RiskSet`](crate::RiskSet) is the door of
//! risk-set matching and keeps its specification the same way.

use std::collections::BTreeMap;
use std::sync::Arc;

use epistat_core::{
    Acceptances, Bootstrap, CodeOrder, Column, Diagnostics, Estimand, Estimator, FitError,
    FitPolicy, Level, Missing, Refusal, Role, Seed, Table, WeightKind, Weights,
};
use epistat_inference::bootstrap::{Replicates, Resample, bootstrap_with};
use epistat_linalg::design::{Design, Intercept, Terms, Variable};

use crate::effects::{
    Clustering, EffectEstimates, EffectSpec, MatchedSample, OutcomeModel, UnitData,
    estimate_effects,
};
use crate::error::ORIGIN;
use crate::matched::DataKey;
use crate::named_constraints::Rule;
use crate::risk_set::RiskSet;
use crate::treatment::{Covariates, Discard, Distance, Method, Options};
use crate::views::{ColumnKind, DateCol};
use crate::{Balance, BalanceOptions, Constraint, Error, Matched, RiskSetCohort, TreatmentData};

epistat_core::spec! {
    /// Treatment-group matching on the columns of a table, as `matchit()`
    /// takes a formula and a data frame.
    ///
    /// The estimand has no default: it sets the focal group and the weights.
    /// Every other choice takes `matchit()`'s default, and the propensity
    /// model's non-convergence and separation refuse the match unless
    /// [`nuisance_policy`](Self::nuisance_policy) accepts them.
    ///
    /// ```
    /// use epistat_core::{Estimand, Table};
    /// use epistat_linalg::design::Terms;
    /// use epistat_matching::MatchGroups;
    ///
    /// let treat = [true, true, true, false, false, false, false, false];
    /// let age = [30.0, 42.0, 25.0, 28.0, 33.0, 45.0, 22.0, 39.0];
    /// let table = Table::builder().col("treat", &treat[..]).col("age", &age[..]).build()?;
    /// let matched = MatchGroups::new(Estimand::Att)
    ///     .treatment("treat")
    ///     .terms(Terms::new().numeric("age"))
    ///     .fit(&table)?;
    /// assert_eq!(matched.n_sets(), 3);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct MatchGroups {
        required {
            /// The effect the match targets, which sets the focal group: the
            /// treated for the ATT, the untreated for the ATC, every unit
            /// for the ATE where the method allows it.
            estimand / get_estimand: Estimand, r "estimand";
        }
        optional {
            /// The method, with the options only it reads.
            method / get_method: Method as into = Method::default(), r "method";
            /// The distance between units.
            distance / get_distance: Distance = Distance::default(), r "distance";
            /// Rules every matched pair must satisfy: exact keys and
            /// calipers on columns.
            constraints / get_constraints: Vec<Constraint> as list = Vec::new(), r _;
            /// The order of the ids, which sets the order cases are taken in
            /// where the method reads it.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
            /// The concerns of the propensity model the match accepts.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null id, treatment or weight does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves the row out of the match, of
            /// its balance and of its effects, and counts it in the
            /// diagnostics. Nulls in the covariates are the method's to
            /// handle.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the ids. Unset, the ids are the row numbers
            /// from 1.
            id / get_id: String as into, r _;
            /// The column of the treatment: `Bool`, or numbers that are 0
            /// and 1.
            treatment / get_treatment: String as into, r "formula";
            /// The covariates of the distance, main effects only, which the
            /// propensity model fits under the default distance. With a
            /// given score or distance matrix they are not matched on and
            /// are the covariates of the balance tables, as the formula of
            /// `matchit()` is with a numeric `distance`. Unset, every column
            /// but the id, the treatment and the sampling weights; an
            /// integer column must then be named with [`Terms::numeric`] or
            /// [`Terms::factor`].
            terms / get_terms: Terms as into, r "formula";
            /// Leave out the units outside the common support of the score.
            discard / get_discard: Discard, r "discard";
            /// The seed of the draws, required exactly when something draws.
            seed / get_seed: Seed, r _;
            /// The sampling weights, `Weights::sampling(column)`; weights of
            /// another kind are refused.
            weights / get_weights: Weights, r "s.weights";
        }
    }
}

impl MatchGroups {
    /// Matches the groups of `table`.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the match inside for a propensity model
    /// whose non-convergence or separation
    /// [`nuisance_policy`](Self::nuisance_policy) does not accept;
    /// [`FitError::Failed`] with the errors of [`data`](Self::data) and of
    /// [`treatment::match_groups`](crate::treatment::match_groups).
    pub fn fit(&self, table: &Table<'_>) -> Result<Matched, FitError<Matched, Error>> {
        let (kept, dropped) = self.kept(table)?;
        let data = self.data(kept.as_ref().unwrap_or(table))?;
        let note = |matched: Matched| record_dropped(matched, self.missing, dropped);
        self.fit_data(&data)
            .map(note)
            .map_err(|error| error.map_fit(note))
    }

    /// The columns whose nulls [`missing`](Self::missing) decides on.
    fn null_free(&self) -> Vec<&str> {
        let mut columns: Vec<&str> = self.treatment.as_deref().into_iter().collect();
        columns.extend(self.id.as_deref());
        columns.extend(self.weights.as_ref().map(Weights::column));
        columns
    }

    /// The table of the rows the match reads, when
    /// [`Missing::DropRows`] left one out, and the number left out.
    pub(crate) fn kept<'t>(&self, table: &Table<'t>) -> Result<(Option<Table<'t>>, usize), Error> {
        kept_rows(table, &self.null_free(), self.missing)
    }

    /// Matches the groups of a view read before, by [`data`](Self::data)
    /// or by the engine's builder.
    ///
    /// # Errors
    ///
    /// As [`fit`](Self::fit), without the errors of reading the table.
    pub fn fit_data(&self, data: &TreatmentData) -> Result<Matched, FitError<Matched, Error>> {
        let matched = crate::treatment::match_groups(data, &self.options(table_covariates(self)?))?;
        let mut diagnostics =
            Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy));
        if let Some(propensity) = matched.propensity() {
            diagnostics =
                diagnostics.with_convergence(propensity.converged(), propensity.iterations());
            if !propensity.separated().is_empty() {
                diagnostics = diagnostics.with_separation(propensity.separated().to_vec());
            }
        }
        let refusal = Refusal::of(ORIGIN, &diagnostics);
        let matched = matched
            .with_diagnostics(diagnostics)
            .with_door(Arc::new(Door::Groups(self.clone())));
        match refusal {
            Some(refusal) => Err(FitError::refused(matched, refusal)),
            None => Ok(matched),
        }
    }

    /// The effect of the treatment on `outcome` after this match, as one
    /// specification: it matches a table and fits the outcome model to the
    /// table matched. As an [`Estimator`] it can be bootstrapped, the units
    /// resampled and matched again, and pooled over imputed tables.
    #[must_use]
    pub fn effect(&self, outcome: MatchOutcome) -> MatchedEffect {
        MatchedEffect {
            groups: self.clone(),
            outcome,
        }
    }

    /// The table of a resample: each row repeated as often as `counts`
    /// draws it, the id column left out, since a unit drawn twice would
    /// repeat its id, and the units numbered by their row in the resample.
    fn resample<'t>(&self, table: &Table<'t>, counts: &[u32]) -> Result<(Self, Table<'t>), Error> {
        epistat_core::check::same_length("resample counts", table.n_rows(), counts.len())?;
        let rows: Vec<usize> = counts
            .iter()
            .enumerate()
            .flat_map(|(row, &count)| core::iter::repeat_n(row, count as usize))
            .collect();
        let mut resampled = table.select(&rows)?;
        let mut spec = self.clone();
        if let Some(id) = spec.id.take() {
            resampled = resampled.without(&id);
        }
        Ok((spec, resampled))
    }

    /// Whether the method is nearest-neighbour matching with replacement,
    /// for which resampling the units and matching again is not valid.
    fn matches_with_replacement(&self) -> bool {
        match &self.method {
            Method::Nearest(nearest) => nearest.get_replace(),
            Method::Genetic(genetic) => genetic.replace,
            _ => false,
        }
    }

    /// The engine's options of the specification.
    fn options(&self, covariates: Covariates) -> Options {
        Options {
            method: self.method.clone(),
            distance: self.distance.clone(),
            covariates,
            estimand: self.estimand,
            constraints: self.constraints.clone(),
            discard: self.discard,
            seed: self.seed,
        }
    }

    /// The engine's view of `table`: the ids, the treatment, the sampling
    /// weights and every column the covariates and the options name, each
    /// read by its kind.
    ///
    /// # Errors
    ///
    /// [`Error::Option`] for an unnamed treatment, an interaction or spline
    /// among the covariates, or an integer column whose use is not declared;
    /// [`Error::Input`] for a column the table does not have, a null id or
    /// treatment, or a treatment that is not binary;
    /// [`Error::WrongColumnKind`] for a column of a kind its use does not
    /// read; and those of [`TreatmentDataBuilder::build`](crate::TreatmentDataBuilder::build).
    pub fn data(&self, table: &Table<'_>) -> Result<TreatmentData, Error> {
        let treatment = self
            .treatment
            .as_deref()
            .ok_or_else(|| Error::option("treatment", "name the column of the treatment"))?;
        let treated = Role::new("treatment", treatment)
            .binary(table)?
            .into_values();
        let mut roles = vec![treatment];
        roles.extend(self.id.as_deref());
        roles.extend(self.weights.as_ref().map(Weights::column));
        let columns = self.columns(table, &roles)?;

        let builder = match self.id.as_deref() {
            None => {
                let rows = u32::try_from(table_rows(table, treated.len()))
                    .map_err(|_| Error::TooManyUnits)?;
                let ids: Vec<u32> = (1..=rows).collect();
                TreatmentData::builder_owning(&ids, treated)
            }
            Some(name) => match Role::new("id", name).column(table)? {
                Column::Text(text) => {
                    let ids: Vec<&str> = text.iter().map(Option::unwrap_or_default).collect();
                    TreatmentData::builder_owning(&ids, treated)
                }
                Column::Factor(factor) => {
                    let ids: Vec<&str> = (0..factor.len())
                        .map(|row| factor.label(row).unwrap_or_default())
                        .collect();
                    TreatmentData::builder_owning(&ids, treated)
                }
                Column::I32(col) => TreatmentData::builder_owning(col.values(), treated),
                Column::I64(col) => TreatmentData::builder_owning(col.values(), treated),
                Column::U32(col) => TreatmentData::builder_owning(col.values(), treated),
                Column::U64(col) => TreatmentData::builder_owning(col.values(), treated),
                _ => {
                    return Err(Error::option(
                        "id",
                        format!("{name} is not text, a factor or integers"),
                    ));
                }
            },
        };
        let mut builder = builder.code_order(self.code_order);
        for (name, kind) in &columns {
            let column = table.column("covariate", name)?;
            builder = match kind {
                ColumnKind::Numeric => match column {
                    Column::Bool(_) => builder.numeric(
                        name,
                        Role::new("covariate", name)
                            .keep_nulls()
                            .binary_f64(table)?,
                    ),
                    _ => builder.numeric(
                        name,
                        Role::new("covariate", name).keep_nulls().numeric(table)?,
                    ),
                },
                ColumnKind::Categorical => match labels(name, column)? {
                    Labels::Text(labels) => builder.categorical(name, labels),
                    Labels::Integers(labels) => builder.categorical(name, labels),
                },
                ColumnKind::Date => builder.date(
                    name,
                    DateCol::unix_days(Role::new("date", name).keep_nulls().date(table)?),
                ),
            };
        }
        match &self.weights {
            None => builder.build(),
            Some(weights) => {
                if weights.kind() != WeightKind::Sampling {
                    return Err(Error::option(
                        "weights",
                        "the weights are sampling weights; give Weights::sampling(column)",
                    ));
                }
                let weights = weights.read(table)?;
                builder.weights(weights.case_weights()).build()
            }
        }
    }

    /// The columns the view reads, with the kind each is read as, in the
    /// order of the table.
    fn columns(
        &self,
        table: &Table<'_>,
        roles: &[&str],
    ) -> Result<Vec<(String, ColumnKind)>, Error> {
        let mut uses = Uses::default();
        if let Some(terms) = &self.terms {
            uses.terms(terms)?;
        }
        for (name, kind) in option_columns(self) {
            uses.declare(&name, kind)?;
        }
        if self.terms.is_some() {
            uses.read(table)
        } else {
            uses.check(table)?;
            table
                .names()
                .filter(|name| !roles.contains(name))
                .map(|name| {
                    let column = table.column("covariate", name)?;
                    let kind = kind_of(name, column, uses.kind(name))?;
                    Ok((name.to_string(), kind))
                })
                .collect()
        }
    }
}

impl Estimator for MatchGroups {
    type Fit = Matched;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<Matched, FitError<Matched, Error>> {
        Self::fit(self, data)
    }

    /// The match of a resample: each row repeated as often as `counts`
    /// draws it and matched again, the units numbered by their row in the
    /// resample, since a unit drawn twice would repeat its id.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<Matched, FitError<Matched, Error>> {
        let (spec, resampled) = self.resample(data, counts)?;
        spec.fit(&resampled)
    }
}

/// The error of a design built from `terms`: a column the table does not
/// have, or cannot read, is an input error with the table's own concept,
/// and anything else a problem with the terms.
pub(crate) fn design_error(error: epistat_linalg::Error) -> Error {
    match error {
        epistat_linalg::Error::Input(input) => Error::Input(input),
        epistat_linalg::Error::InVariable { error, .. }
            if matches!(*error, epistat_linalg::Error::Input(_)) =>
        {
            design_error(*error)
        }
        other => Error::option("terms", other.to_string()),
    }
}

/// The rows of `table` with a value in every one of `columns` under
/// [`Missing::DropRows`], as a table when a row was left out, and the
/// number left out; nothing is left out under [`Missing::Error`].
pub(crate) fn kept_rows<'t>(
    table: &Table<'t>,
    columns: &[&str],
    missing: Missing,
) -> Result<(Option<Table<'t>>, usize), Error> {
    if missing != Missing::DropRows || columns.is_empty() {
        return Ok((None, 0));
    }
    let rows = table.complete_rows(columns)?;
    let dropped = table.n_rows() - rows.len();
    if dropped == 0 {
        return Ok((None, 0));
    }
    Ok((Some(table.select_when_read(&rows)?), dropped))
}

/// `matched` with, under [`Missing::DropRows`], the rows left out and the
/// acceptance recorded in its diagnostics.
pub(crate) fn record_dropped(matched: Matched, missing: Missing, dropped: usize) -> Matched {
    if missing != Missing::DropRows {
        return matched;
    }
    let diagnostics = epistat_core::Fitted::diagnostics(&matched).clone();
    let accepted = diagnostics.accepted().with_missing(Missing::DropRows);
    matched.with_diagnostics(
        diagnostics
            .with_rows_dropped(dropped)
            .with_accepted(accepted),
    )
}

/// The columns a specification reads, each with the kind its uses ask for;
/// `None` for uses that read either numbers or labels.
#[derive(Default)]
pub(crate) struct Uses(BTreeMap<String, Option<ColumnKind>>);

impl Uses {
    /// Records a use of `name` that reads it as `kind`.
    pub(crate) fn declare(&mut self, name: &str, kind: Option<ColumnKind>) -> Result<(), Error> {
        match self.0.get(name) {
            Some(Some(before)) if kind.is_some_and(|kind| kind != *before) => Err(Error::option(
                "terms",
                format!("{name} is read both as {before:?} and as {kind:?}; use it one way"),
            )),
            Some(Some(_)) => Ok(()),
            _ => {
                self.0.insert(name.to_string(), kind);
                Ok(())
            }
        }
    }

    /// Records the columns of main-effect terms.
    pub(crate) fn terms(&mut self, terms: &Terms) -> Result<(), Error> {
        for term in terms.iter() {
            let [variable] = term else {
                return Err(unsupported_term());
            };
            match variable {
                Variable::Column(name) => self.declare(name, None)?,
                Variable::Numeric(name) => self.declare(name, Some(ColumnKind::Numeric))?,
                Variable::Factor(factor) => {
                    self.declare(factor.column(), Some(ColumnKind::Categorical))?;
                }
                _ => return Err(unsupported_term()),
            }
        }
        Ok(())
    }

    /// The kind the uses of `name` ask for.
    fn kind(&self, name: &str) -> Option<ColumnKind> {
        self.0.get(name).copied().flatten()
    }

    /// Refuses a column the table does not have.
    fn check(&self, table: &Table<'_>) -> Result<(), Error> {
        for name in self.0.keys() {
            if !table.contains(name) {
                return Err(Error::UnknownColumn {
                    name: name.clone(),
                    known: table.names().map(str::to_string).collect(),
                });
            }
        }
        Ok(())
    }

    /// The columns used, in the order of the table, with the kind each is
    /// read as.
    pub(crate) fn read(&self, table: &Table<'_>) -> Result<Vec<(String, ColumnKind)>, Error> {
        self.check(table)?;
        table
            .names()
            .filter(|name| self.0.contains_key(*name))
            .map(|name| {
                let column = table.column("covariate", name)?;
                let kind = kind_of(name, column, self.kind(name))?;
                Ok((name.to_string(), kind))
            })
            .collect()
    }
}

/// The engine's covariates of the specification.
fn table_covariates(spec: &MatchGroups) -> Result<Covariates, Error> {
    let Some(terms) = &spec.terms else {
        return Ok(Covariates::All);
    };
    let mut names = Vec::with_capacity(terms.len());
    for term in terms.iter() {
        match term {
            [Variable::Column(name) | Variable::Numeric(name)] => names.push(name.clone()),
            [Variable::Factor(factor)] => names.push(factor.column().to_string()),
            _ => return Err(unsupported_term()),
        }
    }
    Ok(Covariates::Named(names))
}

pub(crate) fn unsupported_term() -> Error {
    Error::option(
        "terms",
        "matching reads main effects only; name the columns without interactions or splines",
    )
}

/// The number of rows of `table`, which has at least the treatment column.
fn table_rows(table: &Table<'_>, treated: usize) -> usize {
    table
        .iter()
        .next()
        .map_or(treated, |(_, column)| column.len())
}

/// The columns the options name, with the kind each use reads; `None` for
/// a use that reads either numbers or labels.
fn option_columns(spec: &MatchGroups) -> Vec<(String, Option<ColumnKind>)> {
    let mut columns = Vec::new();
    let numeric = |name: &String| (name.clone(), Some(ColumnKind::Numeric));
    let categorical = |name: &String| (name.clone(), Some(ColumnKind::Categorical));
    if let Distance::Score { column } = &spec.distance {
        columns.push(numeric(column));
    }
    match &spec.method {
        Method::Cem(cem) => {
            columns.extend(cem.cutpoints.iter().map(|(name, _)| numeric(name)));
            columns.extend(cem.grouping.iter().map(|(name, _)| categorical(name)));
            if let Some(Distance::Score { column }) = cem.k2k.as_ref().map(|k2k| &k2k.distance) {
                columns.push(numeric(column));
            }
        }
        Method::Nearest(nearest) => {
            if let Some(names) = nearest.get_mahvars() {
                columns.extend(names.iter().map(|name| (name.clone(), None)));
            }
        }
        Method::Cardinality(crate::treatment::Cardinality {
            mahvars: Some(names),
            ..
        }) => columns.extend(names.iter().map(|name| (name.clone(), None))),
        Method::Optimal(crate::treatment::Optimal {
            fine_balance: Some(balance),
            ..
        }) => columns.extend(balance.levels.iter().flatten().map(categorical)),
        _ => {}
    }
    for constraint in &spec.constraints {
        match constraint.rule() {
            Rule::Exact { column } => columns.push(categorical(column)),
            Rule::Within { column, .. } => columns.push(numeric(column)),
            Rule::WithinDays { column, .. } => {
                columns.push((column.clone(), Some(ColumnKind::Date)));
            }
            Rule::BirthWindow { .. } => {}
        }
    }
    columns
}

/// The kind `column` is read as: numbers for `F64`, labels for text, a
/// factor or `Bool`, days for a date, and the declared kind for integers,
/// which may be either.
pub(crate) fn kind_of(
    name: &str,
    column: &Column<'_>,
    declared: Option<ColumnKind>,
) -> Result<ColumnKind, Error> {
    let wrong = |expected: ColumnKind, found: ColumnKind| Error::WrongColumnKind {
        name: name.to_string(),
        expected,
        found,
    };
    match (column, declared) {
        (Column::F64(_), None | Some(ColumnKind::Numeric))
        | (Column::Bool(_), Some(ColumnKind::Numeric)) => Ok(ColumnKind::Numeric),
        (Column::F64(_), Some(kind)) => Err(wrong(kind, ColumnKind::Numeric)),
        (
            Column::Bool(_) | Column::Text(_) | Column::Factor(_),
            None | Some(ColumnKind::Categorical),
        ) => Ok(ColumnKind::Categorical),
        (Column::Bool(_) | Column::Text(_) | Column::Factor(_), Some(kind)) => {
            Err(wrong(kind, ColumnKind::Categorical))
        }
        (Column::Date(_), None | Some(ColumnKind::Date)) => Ok(ColumnKind::Date),
        (Column::Date(_), Some(kind)) => Err(wrong(kind, ColumnKind::Date)),
        (_, Some(ColumnKind::Date)) => Err(wrong(ColumnKind::Date, ColumnKind::Numeric)),
        (_, Some(kind)) => Ok(kind),
        (_, None) => Err(Error::option(
            "covariates",
            format!(
                "{name} holds integers, which may be numbers or labels; name it with \
                 Terms::numeric or Terms::factor"
            ),
        )),
    }
}

/// The labels of a categorical column, nulls as `None`.
pub(crate) enum Labels<'t> {
    Text(Vec<Option<&'t str>>),
    Integers(Vec<Option<i128>>),
}

pub(crate) fn labels<'t>(name: &str, column: &'t Column<'_>) -> Result<Labels<'t>, Error> {
    let integers = |values: Vec<Option<i128>>| Ok(Labels::Integers(values));
    match column {
        Column::Text(text) => Ok(Labels::Text(text.iter().collect())),
        Column::Factor(factor) => Ok(Labels::Text(
            (0..factor.len()).map(|row| factor.label(row)).collect(),
        )),
        Column::Bool(values) => Ok(Labels::Text(
            values
                .iter()
                .map(|value| value.map(|value| if value { "true" } else { "false" }))
                .collect(),
        )),
        Column::I32(col) => integers(col.iter().map(|value| value.map(i128::from)).collect()),
        Column::I64(col) => integers(col.iter().map(|value| value.map(i128::from)).collect()),
        Column::U32(col) => integers(col.iter().map(|value| value.map(i128::from)).collect()),
        Column::U64(col) => integers(col.iter().map(|value| value.map(i128::from)).collect()),
        _ => Err(Error::WrongColumnKind {
            name: name.to_string(),
            expected: ColumnKind::Categorical,
            found: ColumnKind::Numeric,
        }),
    }
}

/// The specification a match was run with on a table, which reads the
/// table again for balance and effects.
#[derive(Debug)]
pub(crate) enum Door {
    /// Treatment-group matching.
    Groups(MatchGroups),
    /// Risk-set matching.
    RiskSet(RiskSet),
}

/// The engine's data of a door, read again from the table matched.
enum DoorData {
    Groups(TreatmentData),
    RiskSet(RiskSetCohort),
}

impl Door {
    /// The column of the ids, when the specification names one.
    pub(crate) fn id(&self) -> Option<&str> {
        match self {
            Self::Groups(spec) => spec.id.as_deref(),
            Self::RiskSet(spec) => spec.get_id().map(String::as_str),
        }
    }

    /// The table of the rows the match read, when its specification's
    /// [`Missing::DropRows`] left one out.
    pub(crate) fn kept<'t>(&self, table: &Table<'t>) -> Result<Option<Table<'t>>, Error> {
        Ok(match self {
            Self::Groups(spec) => spec.kept(table)?.0,
            Self::RiskSet(spec) => spec.kept(table)?.0,
        })
    }

    /// The engine's data of `table`, read as the match read it. A risk-set
    /// match reads its person table without residence, which neither the
    /// balance nor the effect reads.
    fn data(&self, table: &Table<'_>) -> Result<DoorData, Error> {
        match self {
            Self::Groups(spec) => spec.data(table).map(DoorData::Groups),
            Self::RiskSet(spec) => spec.persons(table, None).map(DoorData::RiskSet),
        }
    }
}

impl DoorData {
    fn key(&self) -> DataKey {
        match self {
            Self::Groups(data) => DataKey::of_treatment(data),
            Self::RiskSet(cohort) => DataKey::of_risk_set(cohort),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Groups(data) => data.len(),
            Self::RiskSet(cohort) => cohort.len(),
        }
    }

    /// Whether each row is treated. A risk-set match takes the role of each
    /// row from the match, so the flags only fill the column.
    fn treated(&self) -> Vec<bool> {
        match self {
            Self::Groups(data) => data.treated().to_vec(),
            Self::RiskSet(cohort) => cohort.can_be_case().to_vec(),
        }
    }
}

epistat_core::spec! {
    /// The outcome of an effect estimate after matching: its column and
    /// model, the terms the model adjusts for, and the variance.
    #[derive(Clone, Debug, PartialEq)]
    pub struct MatchOutcome {
        required {
            /// The outcome model: linear, or logistic for an outcome in
            /// `[0, 1]`.
            model / get_model: OutcomeModel, r _;
            /// The column of the outcome.
            outcome / get_outcome: String as into, r _;
        }
        optional {
            /// The covariates the model adjusts for, main effects coded as
            /// in any model (factors against their reference level).
            terms / get_terms: Terms as into = Terms::new(), r "variables";
            /// Whether the model has the products of the treatment and the
            /// covariates.
            interactions / get_interactions: bool = false, r _;
            /// The clusters of the variance.
            clustering / get_clustering: Clustering = Clustering::Pair, r "vcov";
            /// The concerns of the outcome model the estimate accepts.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "conf_level";
            /// A row with no outcome or no value of a term:
            /// [`Missing::Error`], the default, refuses the table, and
            /// [`Missing::DropRows`] leaves the row out of the matched
            /// sample, its set kept with the rows that remain, and counts
            /// it in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
        }
    }
}

impl MatchOutcome {
    /// A linear model of the outcome in `outcome`.
    #[must_use]
    pub fn linear(outcome: impl Into<String>) -> Self {
        Self::new(OutcomeModel::Linear, outcome)
    }

    /// A logistic model of the outcome in `outcome`, whose values lie in
    /// `[0, 1]`.
    #[must_use]
    pub fn logistic(outcome: impl Into<String>) -> Self {
        Self::new(OutcomeModel::Logistic, outcome)
    }

    /// The effect specification of the engine.
    fn effect_spec(&self, target: Estimand) -> EffectSpec {
        let mut spec = EffectSpec::new(self.model, target);
        spec.interactions = self.interactions;
        spec.clustering = self.clustering;
        spec.policy = self.policy;
        spec.level = self.level;
        spec
    }

    /// The matched sample of `matched` in `table`, the table matched, and
    /// the number of its rows left out under [`Missing::DropRows`].
    fn sample(
        &self,
        matched: &Matched,
        table: &Table<'_>,
    ) -> Result<(MatchedSample, usize), Error> {
        let door = matched.door().ok_or_else(|| Error::DataMismatch {
            reason: "the match was run on a view; estimate its effect with \
                     effects::estimate_effects"
                .to_string(),
        })?;
        let kept = door.kept(table)?;
        let table = kept.as_ref().unwrap_or(table);
        let data = door.data(table)?;
        if matched.data_key() != Some(data.key()) {
            return Err(Error::DataMismatch {
                reason: "the table is not the one matched".to_string(),
            });
        }
        let n = u32::try_from(data.len()).map_err(|_| Error::TooManyUnits)?;
        let complete = self.complete_rows(table)?;
        let selected = complete
            .as_ref()
            .map(|rows| table.select(rows))
            .transpose()?;
        let read = selected.as_ref().unwrap_or(table);
        // The values of the rows read, placed at their rows of the table;
        // a row left out holds 0 and is removed from the sample below.
        let spread = |values: Vec<f64>| -> Vec<f64> {
            match &complete {
                None => values,
                Some(rows) => {
                    let mut full = vec![0.0; table.n_rows()];
                    for (&row, value) in rows.iter().zip(values) {
                        full[row] = value;
                    }
                    full
                }
            }
        };
        let outcome = Role::new("outcome", &self.outcome)
            .numeric(read)?
            .into_values();
        let mut units = UnitData::new((0..n).collect(), data.treated(), spread(outcome))?;
        if !self.terms.is_empty() {
            let design =
                Design::build(&self.terms, read, Intercept::Absorbed).map_err(design_error)?;
            let x = design.x();
            for (j, name) in design.coding().names().iter().enumerate() {
                let values: Vec<f64> = (0..x.nrows()).map(|i| x[(i, j)]).collect();
                units = units.with_covariate(name.clone(), spread(values))?;
            }
        }
        let sample = MatchedSample::from_matched(matched, &units)?;
        let Some(rows) = complete else {
            return Ok((sample, 0));
        };
        let mut is_complete = vec![false; table.n_rows()];
        for row in rows {
            is_complete[row] = true;
        }
        let kept: Vec<usize> = (0..sample.len())
            .filter(|&i| is_complete[sample.unit_row(i)])
            .collect();
        let dropped = sample.len() - kept.len();
        Ok((sample.select(&kept), dropped))
    }

    /// The rows of `table` with an outcome and a value of every term under
    /// [`Missing::DropRows`], `None` when no row is left out or under
    /// [`Missing::Error`].
    fn complete_rows(&self, table: &Table<'_>) -> Result<Option<Vec<usize>>, Error> {
        if self.missing != Missing::DropRows {
            return Ok(None);
        }
        let mut columns = vec![self.outcome.as_str()];
        columns.extend(self.terms.columns());
        let rows = table.complete_rows(&columns)?;
        Ok((rows.len() < table.n_rows()).then_some(rows))
    }

    /// The estimates with the rows left out of the sample in their
    /// diagnostics.
    fn record_dropped(&self, estimates: EffectEstimates, dropped: usize) -> EffectEstimates {
        if self.missing != Missing::DropRows {
            return estimates;
        }
        let diagnostics = estimates.diagnostics;
        let accepted = diagnostics.accepted().with_missing(Missing::DropRows);
        EffectEstimates {
            diagnostics: diagnostics
                .with_rows_dropped(dropped)
                .with_accepted(accepted),
            ..estimates
        }
    }

    /// The effect in `table` of the match `matched` run on it.
    fn fit_matched(
        &self,
        matched: &Matched,
        table: &Table<'_>,
    ) -> Result<EffectEstimates, FitError<EffectEstimates, Error>> {
        let (sample, dropped) = self.sample(matched, table).map_err(FitError::Failed)?;
        let note = |estimates| self.record_dropped(estimates, dropped);
        estimate_effects(&sample, &self.effect_spec(matched.estimand().requested()))
            .map(note)
            .map_err(|error| error.map_fit(note))
    }
}

/// An effect estimate of a match, to be fitted to the table matched; see
/// [`Matched::effect`].
#[derive(Clone, Debug)]
pub struct EffectFit<'m> {
    matched: &'m Matched,
    outcome: MatchOutcome,
}

impl EffectFit<'_> {
    /// The effect of the treatment on the outcome in the table matched,
    /// averaged over the rows of the match's estimand.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the estimates inside for an outcome model
    /// that did not converge or whose outcome the covariates separate,
    /// unless the outcome's [`policy`](MatchOutcome::policy) accepts it.
    /// [`FitError::Failed`] with [`Error::DataMismatch`] for a match not run
    /// on a table, or a table other than the one matched; [`Error::Input`]
    /// for an outcome or covariate column the table does not have, of
    /// another kind or with a null; [`Error::Option`] for terms whose
    /// design cannot be built; and the other errors of [`estimate_effects`].
    pub fn fit(
        &self,
        table: &Table<'_>,
    ) -> Result<EffectEstimates, FitError<EffectEstimates, Error>> {
        self.outcome.fit_matched(self.matched, table)
    }

    /// The bootstrap of the effect over the matched sets, without matching
    /// again, as Abadie and Spiess: each replicate of `bootstrap` draws the
    /// sets of the match with replacement and fits the outcome model to the
    /// rows of the sets drawn. It is valid with and without replacement,
    /// and the one to use for nearest-neighbour matching with replacement;
    /// see [`MatchedEffect`]. The point is [`fit`](Self::fit); the seeds,
    /// the order of the replicates and a failed replicate are as in
    /// [`bootstrap_with`].
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of [`fit`](Self::fit), and
    /// [`Error::MissingPair`] for a row of the sample without a set.
    /// [`FitError::Refused`], with the replicates, for a replicate whose
    /// fit fails or is refused.
    pub fn bootstrap_sets(
        &self,
        table: &Table<'_>,
        bootstrap: Bootstrap,
    ) -> Result<Replicates<EffectEstimates>, FitError<Replicates<EffectEstimates>, Error>> {
        let (sample, dropped) = self
            .outcome
            .sample(self.matched, table)
            .map_err(FitError::Failed)?;
        let note = |estimates| self.outcome.record_dropped(estimates, dropped);
        let spec = self
            .outcome
            .effect_spec(self.matched.estimand().requested());
        let members = sample.set_members().map_err(FitError::Failed)?;
        let n_sets =
            u32::try_from(members.len()).map_err(|_| FitError::Failed(Error::TooManyUnits))?;
        let set: Vec<u32> = (0..n_sets).collect();
        let sets = Table::builder()
            .col("set", &set[..])
            .build()
            .map_err(|error| FitError::Failed(error.into()))?;
        bootstrap_with(&sets, Resample::rows(), bootstrap, |_, counts| {
            if counts.iter().all(|&count| count == 1) {
                return estimate_effects(&sample, &spec)
                    .map(note)
                    .map_err(FitError::into_error);
            }
            let rows: Vec<usize> = counts
                .iter()
                .zip(&members)
                .flat_map(|(&count, rows)| core::iter::repeat_n(rows, count as usize).flatten())
                .copied()
                .collect();
            estimate_effects(&sample.select(&rows), &spec).map_err(FitError::into_error)
        })
    }
}

/// Matching followed by the effect on an outcome, as one specification:
/// [`MatchGroups::effect`] makes it. Its [`fit`](Self::fit) matches the
/// table and fits the outcome model to the table matched, so the effect
/// can be pooled over imputed tables and bootstrapped with the units
/// resampled and matched again. The estimand, the estimate and its
/// cluster-robust variance are those of [`estimate_effects`].
///
/// # The bootstrap
///
/// As an [`Estimator`], each replicate draws the units with replacement,
/// matches the draw again and fits the outcome model to it. Abadie and
/// Imbens \[1\] show that this bootstrap is not valid for
/// nearest-neighbour matching with replacement: a control can serve many
/// treated units, so the matching estimator is not smooth in the data and
/// the bootstrap variance does not converge to the estimator's variance.
/// [`fit_resampled`](Estimator::fit_resampled) refuses it for
/// [`Method::Nearest`] and [`Method::Genetic`] with replacement, with
/// [`Error::RematchedWithReplacement`].
///
/// The valid alternative keeps the match and resamples its matched sets,
/// as Abadie and Spiess \[2\]: [`EffectFit::bootstrap_sets`] draws the
/// sets (pairs, sets of one treated unit and its controls, or subclasses)
/// with replacement and fits the outcome model to the rows of the sets
/// drawn. Replicate $b$ estimates
///
/// $$
/// \hat\tau_b^{\ast} = \hat\tau\Bigl(\bigcup_{s=1}^{S} c_{bs} \times
/// \mathcal{M}_ s\Bigr),
/// $$
///
/// with $\mathcal{M}_ s$ the rows of set $s$, $c_{bs}$ the number of times
/// replicate $b$ draws it from the $S$ sets, and $\hat\tau$ the outcome
/// model's effect on those rows. A control in several sets enters with
/// each of them.
///
/// 1. Abadie A, Imbens GW. On the failure of the bootstrap for matching
///    estimators. Econometrica 2008;76(6):1537-57.
/// 2. Abadie A, Spiess J. Robust post-matching inference. J Am Stat Assoc
///    2022;117(538):983-95.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct MatchedEffect {
    groups: MatchGroups,
    outcome: MatchOutcome,
}

impl MatchedEffect {
    /// The matching specification.
    #[must_use]
    pub const fn groups(&self) -> &MatchGroups {
        &self.groups
    }

    /// The outcome specification.
    #[must_use]
    pub const fn outcome(&self) -> &MatchOutcome {
        &self.outcome
    }

    /// Matches `table` and fits the outcome model to it.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of [`MatchGroups::fit`],
    /// including its refusal of the propensity model, and those of
    /// [`EffectFit::fit`]; [`FitError::Refused`] with the estimates for an
    /// outcome model the outcome's policy does not accept.
    pub fn fit(
        &self,
        table: &Table<'_>,
    ) -> Result<EffectEstimates, FitError<EffectEstimates, Error>> {
        let matched = self
            .groups
            .fit(table)
            .map_err(|e| FitError::Failed(e.into_error()))?;
        self.outcome.fit_matched(&matched, table)
    }
}

impl Estimator for MatchedEffect {
    type Fit = EffectEstimates;
    type Error = Error;

    fn fit(&self, data: &Table<'_>) -> Result<EffectEstimates, FitError<EffectEstimates, Error>> {
        Self::fit(self, data)
    }

    /// The effect in a resample: each row repeated as often as `counts`
    /// draws it, matched again with the units numbered by their row in the
    /// resample, and the outcome model fitted to it.
    ///
    /// # Errors
    ///
    /// [`Error::RematchedWithReplacement`] for nearest-neighbour or genetic
    /// matching with replacement, for which this bootstrap is not valid;
    /// [`EffectFit::bootstrap_sets`] resamples the matched sets instead.
    /// Otherwise as [`fit`](Self::fit).
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> Result<EffectEstimates, FitError<EffectEstimates, Error>> {
        if self.groups.matches_with_replacement() {
            return Err(FitError::Failed(Error::RematchedWithReplacement));
        }
        let (groups, resampled) = self.groups.resample(data, counts)?;
        let matched = groups
            .fit(&resampled)
            .map_err(|e| FitError::Failed(e.into_error()))?;
        self.outcome.fit_matched(&matched, &resampled)
    }
}

impl Matched {
    /// The balance of the covariates in `table`, the table this match was
    /// run on by [`MatchGroups::fit`] or the person table of
    /// [`RiskSet::fit_spells`], before and after matching, with the default
    /// options of `summary.matchit()`;
    /// [`balance_with`](Self::balance_with) takes others.
    ///
    /// # Errors
    ///
    /// As [`balance_with`](Self::balance_with).
    pub fn balance(&self, table: &Table<'_>) -> Result<Balance, Error> {
        self.balance_with(table, &BalanceOptions::default())
    }

    /// The balance of the covariates in `table` with `options`.
    ///
    /// # Errors
    ///
    /// [`Error::DataMismatch`] for a match not run on a table, or a table
    /// other than the one matched; those of reading the table as
    /// [`MatchGroups::data`] or [`RiskSet::data`] does; and those of
    /// [`balance_data`](Self::balance_data).
    pub fn balance_with(
        &self,
        table: &Table<'_>,
        options: &BalanceOptions,
    ) -> Result<Balance, Error> {
        let door = self.door().ok_or_else(|| Error::DataMismatch {
            reason: "the match was run on a view; balance it with balance_data".to_string(),
        })?;
        let kept = door.kept(table)?;
        match door.data(kept.as_ref().unwrap_or(table))? {
            DoorData::Groups(data) => self.balance_data(&data, options),
            DoorData::RiskSet(cohort) => self.balance_data(&cohort, options),
        }
    }

    /// The effect of the treatment on `outcome`, fitted to the table matched
    /// by [`EffectFit::fit`].
    #[must_use]
    pub const fn effect(&self, outcome: MatchOutcome) -> EffectFit<'_> {
        EffectFit {
            matched: self,
            outcome,
        }
    }
}
