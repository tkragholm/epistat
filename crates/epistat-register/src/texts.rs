//! A column read as text.

use epistat_core::{Column, FactorCol, InputError, Role, Table, TextCol};

/// A column of text or of a factor's labels.
pub(crate) enum Texts<'t, 'a> {
    Text(&'t TextCol<'a>),
    Factor(&'t FactorCol<'a>),
}

impl<'t, 'a> Texts<'t, 'a> {
    /// The column `name` of `table` in the role `role`, with its nulls kept.
    pub(crate) fn read(
        role: &'static str,
        name: &str,
        table: &'t Table<'a>,
    ) -> Result<Self, InputError> {
        match Role::new(role, name).keep_nulls().column(table)? {
            Column::Text(column) => Ok(Self::Text(column)),
            Column::Factor(column) => Ok(Self::Factor(column)),
            other => Err(InputError::ColumnKind {
                role,
                name: name.to_owned(),
                found: other.kind(),
                expected: "text or a factor",
            }),
        }
    }

    pub(crate) fn get(&self, row: usize) -> Option<&'t str> {
        match self {
            Self::Text(column) => column.get(row),
            Self::Factor(column) => column.label(row),
        }
    }
}
