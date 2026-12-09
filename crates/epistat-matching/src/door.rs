//! The table door of treatment-group matching: [`MatchGroups`] names the
//! columns of a [`Table`] by role, reads them into the engine's
//! [`TreatmentData`] and runs [`treatment::match_groups`](crate::treatment::match_groups).
//! The result keeps the specification, so its balance and effects read the
//! same table again by name. [`RiskSet`](crate::RiskSet) is the door of
//! risk-set matching and keeps its specification the same way.

use std::collections::BTreeMap;
use std::sync::Arc;

use epistat_core::{
    Acceptances, Column, Diagnostics, Estimand, FitError, FitPolicy, Level, Refusal, Role, Seed,
    Table, Weights,
};
use epistat_linalg::design::{Terms, Variable};

use crate::effects::{
    Clustering, EffectEstimates, EffectSpec, MatchedSample, OutcomeModel, UnitData,
    estimate_effects,
};
use crate::error::ORIGIN;
use crate::matched::DataKey;
use crate::named_constraints::Rule;
use crate::risk_set::RiskSet;
use crate::treatment::{Covariates, Discard, Distance, Method, Options};
use crate::views::{ColumnKind, DateCol, IdOrder};
use crate::{Balance, BalanceOptions, Constraint, Error, Matched, RiskSetCohort, TreatmentData};

epistat_core::spec! {
    /// Treatment-group matching on the columns of a table, as `matchit()`
    /// takes a formula and a data frame.
    ///
    /// The estimand has no default: it sets the focal group and the weights.
    /// Every other choice takes `matchit()`'s default, and the propensity
    /// model's non-convergence and separation refuse the match unless
    /// [`propensity_policy`](Self::propensity_policy) accepts them.
    ///
    /// ```
    /// use epistat_core::{Estimand, Table};
    /// use epistat_linalg::design::Terms;
    /// use epistat_matching::MatchGroups;
    ///
    /// let treat = [true, true, true, false, false, false, false, false];
    /// let age = [30.0, 42.0, 25.0, 28.0, 33.0, 45.0, 22.0, 39.0];
    /// let table = Table::builder().bool("treat", &treat[..]).f64("age", &age[..]).build()?;
    /// let matched = MatchGroups::new(Estimand::Att)
    ///     .treatment("treat")
    ///     .covariates(Terms::new().numeric("age"))
    ///     .apply(&table)?;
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
            method / get_method: Method = Method::default(), r "method";
            /// The distance between units.
            distance / get_distance: Distance = Distance::default(), r "distance";
            /// Rules every matched pair must satisfy: exact keys and
            /// calipers on columns.
            constraints / get_constraints: Vec<Constraint> = Vec::new(), r _;
            /// The order of the ids, which sets the order cases are taken in
            /// where the method reads it.
            id_order / get_id_order: IdOrder = IdOrder::Natural, r _;
            /// The concerns of the propensity model the match accepts.
            propensity_policy / get_propensity_policy: FitPolicy = FitPolicy::strict(), r _;
        }
        maybe {
            /// The column of the ids. Unset, the ids are the row numbers
            /// from 1.
            id / get_id: String, r _;
            /// The column of the treatment: `Bool`, or numbers that are 0
            /// and 1.
            treatment / get_treatment: String, r "formula";
            /// The covariates, main effects only. Unset, every column but
            /// the id, the treatment and the sampling weights; an integer
            /// column must then be named with [`Terms::numeric`] or
            /// [`Terms::factor`].
            covariates / get_covariates: Terms, r "formula";
            /// Leave out the units outside the common support of the score.
            discard / get_discard: Discard, r "discard";
            /// The seed of the draws, required exactly when something draws.
            seed / get_seed: Seed, r _;
            /// The column of the sampling weights.
            sampling_weights / get_sampling_weights: String, r "s.weights";
        }
    }
}

impl MatchGroups {
    /// Matches the groups of `table`.
    ///
    /// # Errors
    ///
    /// Those of [`data`](Self::data) and of
    /// [`treatment::match_groups`](crate::treatment::match_groups), and
    /// [`Error::Refused`] for a propensity model whose non-convergence or
    /// separation [`propensity_policy`](Self::propensity_policy) does not
    /// accept.
    pub fn apply(&self, table: &Table<'_>) -> Result<Matched, Error> {
        let data = self.data(table)?;
        self.apply_data(&data)
    }

    /// Matches the groups of a view read before, by [`data`](Self::data)
    /// or by the engine's builder.
    ///
    /// # Errors
    ///
    /// As [`apply`](Self::apply), without the errors of reading the table.
    pub fn apply_data(&self, data: &TreatmentData) -> Result<Matched, Error> {
        let matched = crate::treatment::match_groups(data, &self.options(table_covariates(self)?))?;
        if let Some(propensity) = matched.propensity() {
            let mut diagnostics =
                Diagnostics::new(Acceptances::none().with_policy(self.propensity_policy))
                    .with_convergence(propensity.converged, propensity.iterations);
            if !propensity.separated.is_empty() {
                diagnostics = diagnostics.with_separation(propensity.separated.clone());
            }
            if let Some(refusal) = Refusal::of(ORIGIN, &diagnostics) {
                return Err(Error::Refused(refusal));
            }
        }
        Ok(matched.with_door(Arc::new(Door::Groups(self.clone()))))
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
        roles.extend(self.sampling_weights.as_deref());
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
        let mut builder = builder.id_order(self.id_order);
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
        match self.sampling_weights.as_deref() {
            None => builder.build(),
            Some(name) => {
                let weights = Weights::sampling(name).read(table)?;
                builder.sampling_weights(weights.case_weights()).build()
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
        if let Some(terms) = &self.covariates {
            uses.terms(terms)?;
        }
        for (name, kind) in option_columns(self) {
            uses.declare(&name, kind)?;
        }
        if self.covariates.is_some() {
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

/// The columns a specification reads, each with the kind its uses ask for;
/// `None` for uses that read either numbers or labels.
#[derive(Default)]
pub(crate) struct Uses(BTreeMap<String, Option<ColumnKind>>);

impl Uses {
    /// Records a use of `name` that reads it as `kind`.
    pub(crate) fn declare(&mut self, name: &str, kind: Option<ColumnKind>) -> Result<(), Error> {
        match self.0.get(name) {
            Some(Some(before)) if kind.is_some_and(|kind| kind != *before) => Err(Error::option(
                "covariates",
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
    let Some(terms) = &spec.covariates else {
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
        "covariates",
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
        Method::Nearest(crate::treatment::Nearest {
            mahvars: Some(names),
            ..
        })
        | Method::Cardinality(crate::treatment::Cardinality {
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
        (Column::F64(_), None | Some(ColumnKind::Numeric)) => Ok(ColumnKind::Numeric),
        (Column::F64(_), Some(kind)) => Err(wrong(kind, ColumnKind::Numeric)),
        (Column::Bool(_), Some(ColumnKind::Numeric)) => Ok(ColumnKind::Numeric),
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
    /// model, the covariates of the model, and the variance.
    #[derive(Clone, Debug, PartialEq)]
    pub struct Outcome {
        required {
            /// The outcome model: linear, or logistic for an outcome in
            /// `[0, 1]`.
            model / get_model: OutcomeModel, r _;
            /// The column of the outcome.
            column / get_column: String, r _;
        }
        optional {
            /// The numeric columns the model adjusts for.
            covariates / get_covariates: Vec<String> = Vec::new(), r "variables";
            /// Whether the model has the products of the treatment and the
            /// covariates.
            interactions / get_interactions: bool = false, r _;
            /// The clusters of the variance.
            clustering / get_clustering: Clustering = Clustering::Pair, r "vcov";
            /// The concerns of the outcome model the estimate accepts.
            policy / get_policy: FitPolicy = FitPolicy::strict(), r _;
            /// The level of the intervals.
            level / get_level: Level = Level::P95, r "conf_level";
        }
    }
}

impl Outcome {
    /// A linear model of the outcome in `column`.
    #[must_use]
    pub fn linear(column: impl Into<String>) -> Self {
        Self::new(OutcomeModel::Linear, column.into())
    }

    /// A logistic model of the outcome in `column`, whose values lie in
    /// `[0, 1]`.
    #[must_use]
    pub fn logistic(column: impl Into<String>) -> Self {
        Self::new(OutcomeModel::Logistic, column.into())
    }
}

/// An effect estimate of a match, to be fitted to the table matched; see
/// [`Matched::effect`].
#[derive(Clone, Debug)]
pub struct EffectFit<'m> {
    matched: &'m Matched,
    outcome: Outcome,
}

impl EffectFit<'_> {
    /// The effect of the treatment on the outcome in the table matched,
    /// averaged over the rows of the match's estimand.
    ///
    /// # Errors
    ///
    /// [`FitError::Refused`] with the estimates inside for an outcome model
    /// that did not converge or whose outcome the covariates separate,
    /// unless the outcome's [`policy`](Outcome::policy) accepts it.
    /// [`FitError::Failed`] with [`Error::DataMismatch`] for a match not run
    /// on a table, or a table other than the one matched; [`Error::Input`]
    /// for an outcome or covariate column the table does not have, of
    /// another kind or with a null; and the other errors of
    /// [`estimate_effects`].
    pub fn fit(
        &self,
        table: &Table<'_>,
    ) -> Result<EffectEstimates, FitError<EffectEstimates, Error>> {
        let sample = self.sample(table).map_err(FitError::Failed)?;
        let mut spec = EffectSpec::new(self.outcome.model, self.matched.estimand().requested);
        spec.interactions = self.outcome.interactions;
        spec.clustering = self.outcome.clustering;
        spec.policy = self.outcome.policy;
        spec.level = self.outcome.level;
        estimate_effects(&sample, &spec)
    }

    /// The matched sample of `table`.
    fn sample(&self, table: &Table<'_>) -> Result<MatchedSample, Error> {
        let door = self.matched.door().ok_or_else(|| Error::DataMismatch {
            reason: "the match was run on a view; estimate its effect with \
                     effects::estimate_effects"
                .to_string(),
        })?;
        let data = door.data(table)?;
        if self.matched.data_key() != Some(data.key()) {
            return Err(Error::DataMismatch {
                reason: "the table is not the one matched".to_string(),
            });
        }
        let n = u32::try_from(data.len()).map_err(|_| Error::TooManyUnits)?;
        let outcome = Role::new("outcome", &self.outcome.column)
            .numeric(table)?
            .into_values();
        let mut units = UnitData::new((0..n).collect(), data.treated(), outcome)?;
        for name in &self.outcome.covariates {
            let values = Role::new("covariate", name).numeric(table)?.into_values();
            units = units.with_covariate(name.clone(), values)?;
        }
        MatchedSample::from_matched(self.matched, &units)
    }
}

impl Matched {
    /// The balance of the covariates in `table`, the table this match was
    /// run on by [`MatchGroups::apply`] or the person table of
    /// [`RiskSet::apply`], before and after matching.
    ///
    /// # Errors
    ///
    /// [`Error::DataMismatch`] for a match not run on a table, or a table
    /// other than the one matched; those of reading the table as
    /// [`MatchGroups::data`] or [`RiskSet::data`] does; and those of
    /// [`balance_data`](Self::balance_data).
    pub fn balance(&self, table: &Table<'_>, options: &BalanceOptions) -> Result<Balance, Error> {
        let door = self.door().ok_or_else(|| Error::DataMismatch {
            reason: "the match was run on a view; balance it with balance_data".to_string(),
        })?;
        match door.data(table)? {
            DoorData::Groups(data) => self.balance_data(&data, options),
            DoorData::RiskSet(cohort) => self.balance_data(&cohort, options),
        }
    }

    /// The effect of the treatment on `outcome`, fitted to the table matched
    /// by [`EffectFit::fit`].
    #[must_use]
    pub const fn effect(&self, outcome: Outcome) -> EffectFit<'_> {
        EffectFit {
            matched: self,
            outcome,
        }
    }
}
