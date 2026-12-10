//! [`Impute::apply`] on a table, and the completed data sets as tables.

use std::sync::Arc;

use epistat_core::{CodeOrder, Col, Column, ColumnKind, InputError, Label, Labels, Role, Table};

use crate::data::{Column as Variable, Incomplete};
use crate::error::Result;
use crate::impute::{Imputed, impute};
use crate::spec::{Impute, ImputeModels, VariableKind};

/// How a column read from a table is written back into a completed one.
#[derive(Clone, Debug)]
pub(crate) enum Form {
    /// Numbers, as `f64`.
    Number,
    /// A binary column, in the kind it was read from.
    Binary(ColumnKind),
    /// Codes, written as their labels.
    Coded(Labels),
}

impl Impute {
    /// Imputes the nulls of `data`'s columns, as
    /// [`apply_data`](Self::apply_data) does on the columns read from it.
    ///
    /// ```
    /// use epistat_core::{Seed, Table};
    /// use epistat_impute::Impute;
    /// use epistat_kernels::math;
    ///
    /// let x: Vec<f64> = (0..40).map(f64::from).collect();
    /// let y: Vec<Option<f64>> = x
    ///     .iter()
    ///     .enumerate()
    ///     .map(|(i, v)| (i % 5 != 0).then(|| 2.0 * v + math::sin(v * 0.7)))
    ///     .collect();
    /// let data = Table::builder().col("x", &x).col("y", &y).build()?;
    /// let imputed = Impute::new(Seed(2026)).apply(&data)?;
    /// assert_eq!(imputed.m(), 5);
    /// assert_eq!(imputed.table(0)?.n_rows(), 40);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Input`](crate::Error::Input) for a column that is missing or
    /// of a kind its variable cannot be read from, an integer column without
    /// a declared [`VariableKind`], and a binary column with a value other
    /// than 0 and 1; [`Error::UnknownColumn`](crate::Error::UnknownColumn) for
    /// a method, predictor or visit that names a column that does not take
    /// part; and the errors of
    /// [`apply_data`](Self::apply_data).
    pub fn apply(&self, data: &Table<'_>) -> Result<Imputed> {
        let names: Vec<String> = match self.get_columns() {
            Some(columns) => columns.clone(),
            None => data.names().map(str::to_owned).collect(),
        };
        let mut variables = Vec::with_capacity(names.len());
        let mut missing = Vec::with_capacity(names.len());
        let mut forms = Vec::with_capacity(names.len());
        for name in &names {
            let (variable, flags, form) = self.read(data, name)?;
            variables.push(variable);
            missing.push(flags);
            forms.push(form);
        }
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let incomplete = Incomplete::new(variables, &missing)?.with_names(&name_refs)?;
        let mut models = ImputeModels::default_for(&incomplete)?;
        for (name, method) in self.get_methods() {
            models.set_method(&incomplete, name, method.clone())?;
        }
        for (name, predictors) in self.get_predictors() {
            let predictors: Vec<&str> = predictors.iter().map(String::as_str).collect();
            models.set_predictors(&incomplete, name, &predictors)?;
        }
        if let Some(order) = self.get_visit_order() {
            models.visit_order = order
                .iter()
                .map(|name| incomplete.column(name))
                .collect::<Result<_>>()?;
        }
        let mut imputed = self.apply_data(&incomplete, &models)?;
        imputed.forms = Some(forms.into());
        Ok(imputed)
    }

    /// Imputes the missing cells of the engine's `data` by the `models`,
    /// with the specification's number of data sets, iterations and seed;
    /// its columns, kinds, methods, predictors and visit order are not read.
    ///
    /// # Errors
    ///
    /// [`Error`](crate::Error): no data set or iteration, a method list or
    /// predictor list that does not fit the data, an incomplete column without a method or
    /// a complete one with a method, a column with no observed value, a
    /// method that does not apply to the column's type, a column with too
    /// few observed rows for its model, a categorical level that never
    /// occurs among the observed values, a regression that did not converge,
    /// and a covariance that is not positive definite.
    pub fn apply_data(&self, data: &Incomplete, models: &ImputeModels) -> Result<Imputed> {
        impute(data, models, &self.options(), *self.get_seed())
    }

    /// The kind of column `name`: the one declared, or the one its type
    /// gives.
    fn kind_of(&self, data: &Table<'_>, name: &str) -> Result<VariableKind> {
        if let Some((_, kind)) = self.get_kinds().iter().rev().find(|(n, _)| n == name) {
            return Ok(*kind);
        }
        let found = data.column("imputed column", name)?.kind();
        match found {
            ColumnKind::F64 => Ok(VariableKind::Continuous),
            ColumnKind::Bool => Ok(VariableKind::Binary),
            ColumnKind::Text | ColumnKind::Factor => Ok(VariableKind::Nominal),
            _ => Err(InputError::ColumnKind {
                role: "imputed column",
                name: name.to_owned(),
                found,
                expected: "f64, bool, text or a factor, or a declared kind for an integer column",
            }
            .into()),
        }
    }

    /// Column `name` of `data` as a variable of the engine, the flags of its
    /// nulls, and the form it is written back in.
    fn read(&self, data: &Table<'_>, name: &str) -> Result<(Variable, Vec<bool>, Form)> {
        let role = Role::new("imputed column", name).keep_nulls();
        let found = role.column(data)?.kind();
        Ok(match self.kind_of(data, name)? {
            VariableKind::Continuous => {
                let col = role.numeric(data)?;
                let flags = nulls(col.len(), |row| col.is_valid(row));
                (
                    Variable::Continuous(col.values().to_vec()),
                    flags,
                    Form::Number,
                )
            }
            VariableKind::Binary => {
                let col = role.binary(data)?;
                let flags = nulls(col.len(), |row| col.is_valid(row));
                let values = col.values().iter().map(|&flag| u8::from(flag)).collect();
                (Variable::Binary(values), flags, Form::Binary(found))
            }
            kind @ (VariableKind::Nominal | VariableKind::Ordered) => {
                let coded = role.code(data, CodeOrder::Natural)?;
                let column = coded.codes();
                let flags = nulls(column.len(), |row| column.is_valid(row));
                let levels = coded.n_codes();
                let values = column.values().to_vec();
                let variable = if kind == VariableKind::Nominal {
                    Variable::Nominal {
                        codes: values,
                        levels,
                    }
                } else {
                    Variable::Ordered {
                        codes: values,
                        levels,
                    }
                };
                (variable, flags, Form::Coded(coded.labels().clone()))
            }
        })
    }
}

/// The flags of the rows of `n` that `valid` says are null.
fn nulls(n: usize, valid: impl Fn(usize) -> bool) -> Vec<bool> {
    (0..n).map(|row| !valid(row)).collect()
}

impl Imputed {
    /// Completed data set `set` as a table: the observed values of the data
    /// with its missing cells filled in. A column read from a table is
    /// written in its kind: numbers as `f64`, a binary column as it was
    /// given, a categorical column by its labels. Data given to the engine
    /// are written as `f64`, named by their names or `x0`, `x1`, ...
    ///
    /// # Errors
    ///
    /// [`Error::Input`](crate::Error::Input) when `set` is not below the
    /// number of data sets.
    pub fn table(&self, set: usize) -> Result<Table<'static>> {
        let columns = self.completed(set)?;
        let data = self.data();
        let mut builder = Table::builder();
        for (j, values) in columns.into_iter().enumerate() {
            let name: Arc<str> = data
                .name(j)
                .map_or_else(|| format!("x{j}").into(), Into::into);
            let form = self
                .forms
                .as_deref()
                .map_or(&Form::Number, |forms| &forms[j]);
            builder = builder.col(name, written(values, form));
        }
        Ok(builder.build()?)
    }
}

/// `values` of one completed column, written in `form`.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the values are 0 and 1, or codes below the number of labels"
)]
fn written(values: Vec<f64>, form: &Form) -> Column<'static> {
    match form {
        Form::Binary(ColumnKind::Bool) => Column::Bool(
            values
                .iter()
                .map(|&v| v != 0.0)
                .collect::<Vec<bool>>()
                .into(),
        ),
        Form::Binary(ColumnKind::I32) => {
            Column::I32(Col::from_vec(values.iter().map(|&v| v as i32).collect()))
        }
        Form::Binary(ColumnKind::I64) => {
            Column::I64(Col::from_vec(values.iter().map(|&v| v as i64).collect()))
        }
        Form::Binary(ColumnKind::U32) => {
            Column::U32(Col::from_vec(values.iter().map(|&v| v as u32).collect()))
        }
        Form::Binary(ColumnKind::U64) => {
            Column::U64(Col::from_vec(values.iter().map(|&v| v as u64).collect()))
        }
        Form::Number | Form::Binary(_) => Column::F64(Col::from_vec(values)),
        Form::Coded(labels) => {
            let label = |v: f64| labels.get(v as u32);
            match labels {
                Labels::Text(_) => Column::Text(
                    values
                        .iter()
                        .map(|&v| match label(v) {
                            Some(Label::Text(text)) => text.to_owned(),
                            other => other.map_or_default(|l| l.to_string()),
                        })
                        .collect::<Vec<String>>()
                        .into(),
                ),
                Labels::Unsigned(_) => Column::U64(Col::from_vec(
                    values
                        .iter()
                        .map(|&v| match label(v) {
                            Some(Label::Unsigned(u)) => u,
                            _ => 0,
                        })
                        .collect(),
                )),
                Labels::Bool(_) => Column::Bool(
                    values
                        .iter()
                        .map(|&v| matches!(label(v), Some(Label::Bool(true))))
                        .collect::<Vec<bool>>()
                        .into(),
                ),
                _ => Column::I64(Col::from_vec(
                    values
                        .iter()
                        .map(|&v| match label(v) {
                            Some(Label::Integer(i)) => i,
                            _ => 0,
                        })
                        .collect(),
                )),
            }
        }
    }
}
