use std::fmt;
use std::sync::Arc;

use epistat_core::Seed;

use crate::data::{Column, Incomplete};
use crate::error::{Error, Result, length};

/// A function that gives a passive column from the current completed data.
///
/// It receives every column as numbers (a categorical code as its number), with
/// all missing cells filled in, and returns a column with one value per row.
/// Only the values at the column's missing cells are used.
#[derive(Clone)]
pub struct PassiveFn(Arc<PassiveBody>);

type PassiveBody = dyn Fn(&[Vec<f64>]) -> Vec<f64> + Send + Sync;

impl PassiveFn {
    /// Wraps `f`.
    pub fn new(f: impl Fn(&[Vec<f64>]) -> Vec<f64> + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }

    /// The column for the completed data `columns`.
    #[must_use]
    pub fn call(&self, columns: &[Vec<f64>]) -> Vec<f64> {
        (self.0)(columns)
    }
}

impl fmt::Debug for PassiveFn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PassiveFn")
    }
}

/// Which predicted values are compared in predictive mean matching, as
/// `matchtype` of `mice.impute.pmm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum MatchType {
    /// Both the donors and the recipients are predicted from the fitted
    /// coefficients (`matchtype = 0`).
    Fitted,
    /// The donors are predicted from the fitted coefficients and the
    /// recipients from the drawn ones (`matchtype = 1`, the default of
    /// `mice`).
    Mixed,
    /// Both are predicted from the drawn coefficients (`matchtype = 2`).
    Drawn,
}

/// How one incomplete column is imputed.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum ImputeMethod {
    /// Linear regression with a draw of the parameters, for a continuous
    /// column: `mice.impute.norm`.
    Norm,
    /// Predictive mean matching of a continuous column: `mice.impute.pmm`.
    Pmm {
        /// The number of donors, `donors` of `mice`, whose default is 5. With
        /// fewer observed values every one is a donor, as in `mice`.
        donors: usize,
        /// Which predicted values are compared.
        match_type: MatchType,
    },
    /// Logistic regression with a draw of the parameters, for a binary
    /// column: `mice.impute.logreg`.
    Logreg,
    /// Multinomial logistic regression for a nominal column. With `proper`
    /// the coefficients are drawn from their sampling distribution before
    /// the class is drawn. `mice.impute.polyreg` does not draw them, so it
    /// ignores the uncertainty in the coefficients and is not a proper
    /// imputation in Rubin's sense; `proper: false` reproduces it.
    Polyreg {
        /// Whether to draw the coefficients.
        proper: bool,
    },
    /// A random draw of an observed value, `mice.impute.sample`. Works for
    /// every column type.
    Sample,
    /// A column computed from the others by a function, `mice`'s passive
    /// imputation. The column must be continuous. A function has no
    /// serialised form, so a specification with one is not serialised.
    #[cfg_attr(feature = "serde", serde(skip))]
    Passive(PassiveFn),
}

impl ImputeMethod {
    /// Predictive mean matching with `mice`'s defaults: 5 donors and the mixed
    /// match type.
    #[must_use]
    pub const fn pmm() -> Self {
        Self::Pmm {
            donors: 5,
            match_type: MatchType::Mixed,
        }
    }
}

/// The models of an imputation: a method per column, the predictors of each
/// column and the order of the visits.
#[derive(Clone, Debug)]
pub struct ImputeModels {
    /// The method of each column, `None` for a column without missing cells.
    pub methods: Vec<Option<ImputeMethod>>,
    /// The columns that predict each column, the rows of `mice`'s predictor
    /// matrix. A column is not its own predictor.
    pub predictors: Vec<Vec<usize>>,
    /// The order in which the incomplete columns are visited in an
    /// iteration, each column once.
    pub visit_order: Vec<usize>,
}

impl ImputeModels {
    /// `mice`'s defaults for `data`: predictive mean matching of continuous
    /// columns, logistic regression of binary ones and multinomial regression
    /// of nominal ones, every other column as a predictor, and the incomplete
    /// columns visited from left to right.
    ///
    /// `mice` imputes an ordered column by ordered logistic regression, which
    /// this crate does not have, so an incomplete ordered column has no
    /// default and is refused here, where the spec is made, rather than by
    /// [`Impute::apply`](crate::Impute::apply). Give it [`ImputeMethod::Sample`] by hand, or code
    /// it as nominal, to impute it.
    ///
    /// ```
    /// use epistat_impute::engine::{Column, ImputeModels, Incomplete};
    /// use epistat_impute::Error;
    ///
    /// let data = Incomplete::new(
    ///     vec![
    ///         Column::Continuous(vec![1.0, 2.0, 3.0, 4.0]),
    ///         Column::Ordered { codes: vec![0, 1, 2, 1], levels: 3 },
    ///     ],
    ///     &[vec![true, false, false, false], vec![false, false, true, false]],
    /// )?;
    /// assert!(matches!(ImputeModels::default_for(&data), Err(Error::NoMethod { column: 1 })));
    /// # Ok::<(), Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::NoMethod`] naming the first incomplete ordered column.
    pub fn default_for(data: &Incomplete) -> Result<Self> {
        let n = data.n_columns();
        let methods = (0..n)
            .map(|j| {
                if data.missing(j).count() == 0 {
                    return Ok(None);
                }
                match &data.columns()[j] {
                    Column::Continuous(_) => Ok(Some(ImputeMethod::pmm())),
                    Column::Binary(_) => Ok(Some(ImputeMethod::Logreg)),
                    Column::Nominal { .. } => Ok(Some(ImputeMethod::Polyreg { proper: true })),
                    Column::Ordered { .. } => Err(Error::NoMethod { column: j }),
                }
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            methods,
            predictors: (0..n)
                .map(|j| (0..n).filter(|&k| k != j).collect())
                .collect(),
            visit_order: (0..n).filter(|&j| data.missing(j).count() > 0).collect(),
        })
    }
}

impl ImputeModels {
    /// Sets the method of the column of `data` called `name`.
    ///
    /// ```
    /// use epistat_impute::ImputeMethod;
    /// use epistat_impute::engine::{Column, ImputeModels, Incomplete};
    ///
    /// let data = Incomplete::new(
    ///     vec![Column::Continuous(vec![1.0, 2.0, 3.0]), Column::Continuous(vec![2.0, 4.0, 5.0])],
    ///     &[vec![true, false, false], vec![false, false, false]],
    /// )?
    /// .with_names(&["income", "age"])?;
    /// let mut spec = ImputeModels::default_for(&data)?;
    /// spec.set_method(&data, "income", ImputeMethod::Norm)?;
    /// spec.set_predictors(&data, "income", &["age"])?;
    /// assert!(matches!(spec.methods[0], Some(ImputeMethod::Norm)));
    /// assert_eq!(spec.predictors[0], vec![1]);
    /// # Ok::<(), epistat_impute::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::UnknownColumn`] when `data` has no column called `name`, and
    /// [`Error::Input`] with [`InputError::Length`](epistat_core::InputError::Length)
    /// when the spec does not have one method per column of `data`.
    pub fn set_method(
        &mut self,
        data: &Incomplete,
        name: &str,
        method: ImputeMethod,
    ) -> Result<()> {
        let column = data.column(name)?;
        length("methods", data.n_columns(), self.methods.len())?;
        self.methods[column] = Some(method);
        Ok(())
    }

    /// Sets the predictors of the column of `data` called `name` to the
    /// columns called `predictors`, in that order.
    ///
    /// # Errors
    ///
    /// [`Error::UnknownColumn`] for a name that no column of `data` has, and
    /// [`Error::Input`] with [`InputError::Length`](epistat_core::InputError::Length)
    /// when the spec does not have one predictor list per column of `data`.
    pub fn set_predictors(
        &mut self,
        data: &Incomplete,
        name: &str,
        predictors: &[&str],
    ) -> Result<()> {
        let column = data.column(name)?;
        length("predictors", data.n_columns(), self.predictors.len())?;
        self.predictors[column] = predictors
            .iter()
            .map(|p| data.column(p))
            .collect::<Result<_>>()?;
        Ok(())
    }
}

/// The controls of a run of the engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImputeOptions {
    /// The number of imputed data sets, one chain each.
    pub m: usize,
    /// The number of iterations of each chain.
    pub max_iterations: usize,
}

/// How a column of a table enters an imputation, where its kind alone does
/// not say: an integer column is a number or a code only as the caller
/// declares it.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum VariableKind {
    /// A number: an `f64` or integer column.
    Continuous,
    /// Two values: a bool column, or integers or `f64` that are 0 and 1.
    Binary,
    /// An unordered category: integers, text or a factor, its levels in
    /// their natural order, the first the reference.
    Nominal,
    /// An ordered category: integers, text or a factor, its levels in their
    /// natural order. It predicts by its code; it cannot be imputed.
    Ordered,
}

epistat_core::spec! {
    /// Multiple imputation by chained equations of the columns of a table,
    /// as `mice::mice(data, m, maxit, method, predictorMatrix, seed)`.
    ///
    /// A null in a column is a missing cell. Each column enters by its kind:
    /// `f64` as a number, bool as binary, text and factors as nominal. An
    /// integer column has no default and needs [`kind`](Self::kind). Each
    /// incomplete column gets `mice`'s default method unless
    /// [`method`](Self::method) sets another, and is predicted by every
    /// other column unless [`predictors_of`](Self::predictors_of) names
    /// them. The seed has no default: every draw comes from it.
    #[derive(Clone, Debug)]
    pub struct Impute {
        required {
            /// The seed of every draw.
            seed / get_seed: Seed, r "seed";
        }
        optional {
            /// The number of imputed data sets, one chain each.
            m / get_m: usize = 5, r "m";
            /// The number of iterations of each chain.
            max_iterations / get_max_iterations: usize = 5, r "maxit";
            /// The method of each column named, in place of the default.
            methods / get_methods: Vec<(String, ImputeMethod)> as list = Vec::new(), r "method";
            /// The predictors of each column named, in place of every other
            /// column.
            predictors / get_predictors: Vec<(String, Vec<String>)> as list = Vec::new(), r "predictorMatrix";
            /// The kind of each column named, in place of the kind its type
            /// gives.
            kinds / get_kinds: Vec<(String, VariableKind)> as list = Vec::new(), r _;
        }
        maybe {
            /// The columns of the table that take part, in this order; every
            /// column when unset.
            columns / get_columns: Vec<String> as list, r _;
            /// The order in which the incomplete columns are visited; left to
            /// right when unset.
            visit_order / get_visit_order: Vec<String> as list, r "visitSequence";
        }
    }
}

impl Impute {
    /// The same specification with column `name` imputed by `method`.
    #[must_use]
    pub fn method(mut self, name: impl Into<String>, method: ImputeMethod) -> Self {
        self.methods.push((name.into(), method));
        self
    }

    /// The same specification with column `name` predicted by the columns
    /// `predictors`, in that order.
    #[must_use]
    pub fn predictors_of<S: Into<String>>(
        mut self,
        name: impl Into<String>,
        predictors: impl IntoIterator<Item = S>,
    ) -> Self {
        self.predictors.push((
            name.into(),
            predictors.into_iter().map(Into::into).collect(),
        ));
        self
    }

    /// The same specification with column `name` read as `kind`.
    #[must_use]
    pub fn kind(mut self, name: impl Into<String>, kind: VariableKind) -> Self {
        self.kinds.push((name.into(), kind));
        self
    }

    /// The controls of the engine.
    pub(crate) const fn options(&self) -> ImputeOptions {
        ImputeOptions {
            m: self.m,
            max_iterations: self.max_iterations,
        }
    }
}
