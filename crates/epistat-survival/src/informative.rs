//! Which matched sets and strata carry information about a covariate.
//!
//! A conditional logistic model and a stratified Cox model compare rows within
//! a set or a stratum, so a set that cannot be compared adds nothing to the
//! estimate: one without a case or without a control, and one in which the
//! covariates do not differ between its rows. The sets that remain are the
//! ones the estimate is made from, and a study with matched or sibling sets
//! reports how many they are, since the number of sets in the data can be far
//! above it.
//!
//! # Definition
//!
//! A set is informative when it has rows of both outcome levels (at least one
//! case and at least one control, or in a Cox model at least one row with an
//! event and one without) and at least one covariate takes more than one value
//! among its rows. For [`informative_sets`] this is exact: the contribution of
//! a set to the conditional likelihood is the probability that the cases are
//! the cases, and it depends on the coefficients only when the covariates
//! differ. A set with both outcome levels and constant covariates adds a
//! constant to the log likelihood and nothing to its score and information. For a stratified Cox model ([`informative_strata`]) the conditions
//! are necessary and not sufficient, since the risk sets at the event times
//! within a stratum are subsets of its rows and an event may have no one
//! with another covariate value at risk; a stratum that fails them
//! contributes nothing, and one that meets them may still contribute nothing
//! when the times keep the rows apart.
//!
//! The count by column gives, for each covariate, the number of sets with both
//! outcome levels in which that covariate varies. A binary exposure's count is
//! the number of sets in which both exposure levels occur, which is the number
//! of sets that identify its effect on its own.
//!
//! Two covariate values are the same when they compare equal as numbers.
//! Rows of weight 0 are left out, as the fits do. A value that is not finite
//! is an error.

use core::fmt;
use std::collections::HashMap;

use epistat_core::role::{Role, Weights};
use epistat_core::{CodeOrder, InputError, Missing, Table, check};
use epistat_linalg::MatRef;
use epistat_linalg::design::{Design, Intercept, Terms};

use crate::bind::{self, Kept, Roles};
use crate::check::{check_lengths, check_row_count, refuse_non_finite_matrix};
use crate::error::{Error, Result};
use crate::surv::{Surv, SurvData};

epistat_core::spec! {
    /// The matched sets of a conditional logistic model, or the strata of a
    /// stratified Cox model, that carry information about the covariates:
    /// the sets or strata and the terms by column name, with the outcome as
    /// a binary case column or as a survival outcome.
    ///
    /// [`apply`](Self::apply) gives the [`InformativeSets`]. With
    /// [`outcome`](Self::outcome) the sets are those of [`Clogit`](crate::Clogit),
    /// with [`surv`](Self::surv) the strata of [`Cox`](crate::Cox); exactly
    /// one is set. See the [module documentation](self) for what the count
    /// means in each.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::informative::Informative;
    ///
    /// let data = Table::builder()
    ///     .col("set", [1, 1, 2, 2])
    ///     .col("case", [1, 0, 1, 0])
    ///     .col("exposed", [1.0, 0.0, 1.0, 1.0])
    ///     .build()?;
    /// let sets = Informative::new("set", "exposed").outcome("case").apply(&data)?;
    /// assert_eq!(sets.n_informative_sets(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Informative {
        required {
            /// The column of the matched set or stratum.
            strata / get_strata: String as into, r _;
            /// The covariates, built without an intercept.
            terms / get_terms: Terms as into, r _;
        }
        optional {
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r _;
            /// The order in which the sets are numbered.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The binary column of the cases, for matched sets.
            outcome / get_outcome: String as into, r _;
            /// The survival outcome, for the strata of a Cox model.
            surv / get_surv: Surv, r _;
            /// The column of the case weights; a row of weight 0 is left
            /// out.
            weights / get_weights: Weights as into, r _;
        }
    }
}

impl Informative {
    /// The informative sets or strata of `data`.
    ///
    /// # Errors
    ///
    /// An input error when neither or both of the outcome and the survival
    /// outcome are set, for a column that is missing, of the wrong kind or
    /// null, and the errors of the engine forms
    /// [`informative_sets`] and
    /// [`informative_strata`].
    pub fn apply(&self, data: &Table<'_>) -> Result<InformativeSets> {
        let roles = Roles {
            surv: self.get_surv(),
            strata: Some(self.get_strata()),
            weights: self.get_weights(),
            order: *self.get_code_order(),
            terms: Some(self.get_terms()),
            ..Roles::default()
        };
        let mut columns = roles.columns();
        columns.extend(self.get_outcome().map(String::as_str));
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        match (self.get_outcome(), self.get_surv()) {
            (Some(outcome), None) => {
                let case = Role::new("outcome", outcome).binary(table)?;
                let set =
                    Role::new("strata", self.get_strata()).code(table, *self.get_code_order())?;
                let weights = self.get_weights().map(|w| w.read(table)).transpose()?;
                let design = Design::build(self.get_terms(), table, Intercept::Absorbed)?;
                let case: Vec<bool> = case.values().to_vec();
                informative_sets(
                    &case,
                    set.codes().values(),
                    design.x(),
                    weights.as_ref().map(epistat_core::WeightColumn::values),
                )
            }
            (None, Some(_)) => {
                let bound = bind::bind(&roles, table, None)?;
                let design = bound
                    .design()
                    .ok_or_else(|| Error::internal("the specification has terms"))?;
                informative_strata(&bound.data()?, design.x())
            }
            (None, None) => Err(InputError::RoleNotSet { role: "outcome" }.into()),
            (Some(_), Some(_)) => Err(Error::options(
                "outcome and surv: set one, the cases of matched sets or the outcome of a Cox model",
            )),
        }
    }
}

pub(crate) mod engine;
pub(crate) use engine::*;

/// What one set or stratum holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct SetInformation {
    pub(crate) set: u32,
    pub(crate) rows: usize,
    pub(crate) cases: usize,
    pub(crate) varies: bool,
}

impl SetInformation {
    /// The label of the set, as given.
    #[must_use]
    pub const fn set(&self) -> u32 {
        self.set
    }

    /// The rows used.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The rows with the outcome (cases, or events).
    #[must_use]
    pub const fn cases(&self) -> usize {
        self.cases
    }

    /// Whether some covariate takes more than one value among the rows.
    #[must_use]
    pub const fn varies(&self) -> bool {
        self.varies
    }
}

impl SetInformation {
    /// Whether the set has rows of both outcome levels.
    #[must_use]
    pub const fn has_both_outcomes(&self) -> bool {
        self.cases > 0 && self.cases < self.rows
    }

    /// Whether the set carries information: both outcome levels and a
    /// covariate that varies.
    #[must_use]
    pub const fn is_informative(&self) -> bool {
        self.has_both_outcomes() && self.varies
    }
}

/// The sets of a data set and how many carry information.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
#[expect(
    clippy::struct_field_names,
    reason = "the field is the quantity the struct is named for, as its accessor is"
)]
pub struct InformativeSets {
    pub(crate) sets: Vec<SetInformation>,
    pub(crate) n_sets: usize,
    pub(crate) n_informative_sets: usize,
    pub(crate) n_rows: usize,
    pub(crate) n_informative_rows: usize,
    pub(crate) n_informative_cases: usize,
    pub(crate) informative_by_column: Vec<usize>,
}

impl InformativeSets {
    /// Every set, in the order of its first row.
    #[must_use]
    pub fn sets(&self) -> &[SetInformation] {
        &self.sets
    }

    /// The number of sets.
    #[must_use]
    pub const fn n_sets(&self) -> usize {
        self.n_sets
    }

    /// The number of informative sets.
    #[must_use]
    pub const fn n_informative_sets(&self) -> usize {
        self.n_informative_sets
    }

    /// The number of rows used.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows in informative sets.
    #[must_use]
    pub const fn n_informative_rows(&self) -> usize {
        self.n_informative_rows
    }

    /// The number of cases in informative sets.
    #[must_use]
    pub const fn n_informative_cases(&self) -> usize {
        self.n_informative_cases
    }

    /// For each column of the design, the number of sets with both outcome
    /// levels in which it varies.
    #[must_use]
    pub fn informative_by_column(&self) -> &[usize] {
        &self.informative_by_column
    }
}

impl fmt::Display for InformativeSets {
    /// The informative sets of all, with their rows and cases.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} of {} sets informative, with {} of {} rows and {} cases",
            self.n_informative_sets,
            self.n_sets,
            self.n_informative_rows,
            self.n_rows,
            self.n_informative_cases
        )
    }
}

impl InformativeSets {
    /// One row per set: `set`, its code, `rows`, `cases`, `varies` and
    /// `informative`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        let sets = &self.sets;
        Table::builder()
            .col("set", sets.iter().map(|s| s.set).collect::<Vec<u32>>())
            .col(
                "rows",
                sets.iter().map(|s| s.rows as u64).collect::<Vec<u64>>(),
            )
            .col(
                "cases",
                sets.iter().map(|s| s.cases as u64).collect::<Vec<u64>>(),
            )
            .col(
                "varies",
                sets.iter().map(|s| s.varies).collect::<Vec<bool>>(),
            )
            .col(
                "informative",
                sets.iter()
                    .map(SetInformation::is_informative)
                    .collect::<Vec<bool>>(),
            )
            .build()
            .expect("the columns have one length and distinct names")
    }
}

#[expect(
    clippy::float_cmp,
    reason = "two covariate values are the same when they are equal as numbers"
)]
fn count(
    case: &[bool],
    set: &[u32],
    x: MatRef<'_, f64>,
    weight: Option<&[f64]>,
) -> Result<InformativeSets> {
    let p = x.ncols();
    if p == 0 {
        return Err(Error::missing("x has no column".to_owned()));
    }
    check_row_count(case.len())?;
    refuse_non_finite_matrix(x, "x")?;
    let used = |row: usize| weight.is_none_or(|w| w[row] > 0.0);
    // Group the used rows by set, sets in the order of their first row.
    let mut index: HashMap<u32, usize> = HashMap::new();
    let mut labels = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    let mut slot = vec![usize::MAX; case.len()];
    for (row, &label) in set.iter().enumerate() {
        if !used(row) {
            continue;
        }
        let s = *index.entry(label).or_insert_with(|| {
            labels.push(label);
            sizes.push(0);
            labels.len() - 1
        });
        sizes[s] += 1;
        slot[row] = s;
    }
    let mut start = vec![0usize; labels.len() + 1];
    for (s, &size) in sizes.iter().enumerate() {
        start[s + 1] = start[s] + size;
    }
    let mut cursor = start.clone();
    let mut members = vec![0usize; start[labels.len()]];
    for (row, &s) in slot.iter().enumerate() {
        if s != usize::MAX {
            members[cursor[s]] = row;
            cursor[s] += 1;
        }
    }

    let mut out = InformativeSets {
        sets: Vec::with_capacity(labels.len()),
        n_sets: labels.len(),
        n_informative_sets: 0,
        n_rows: members.len(),
        n_informative_rows: 0,
        n_informative_cases: 0,
        informative_by_column: vec![0; p],
    };
    for (s, &label) in labels.iter().enumerate() {
        let rows = &members[start[s]..start[s + 1]];
        let cases = rows.iter().filter(|&&r| case[r]).count();
        let first = rows[0];
        let mut varies = false;
        let both = cases > 0 && cases < rows.len();
        for j in 0..p {
            let column_varies = rows.iter().any(|&r| x[(r, j)] != x[(first, j)]);
            varies |= column_varies;
            if both && column_varies {
                out.informative_by_column[j] += 1;
            }
        }
        let info = SetInformation {
            set: label,
            rows: rows.len(),
            cases,
            varies,
        };
        if info.is_informative() {
            out.n_informative_sets += 1;
            out.n_informative_rows += rows.len();
            out.n_informative_cases += cases;
        }
        out.sets.push(info);
    }
    Ok(out)
}
