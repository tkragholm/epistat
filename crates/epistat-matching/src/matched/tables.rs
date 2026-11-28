//! The columns of a [`Matched`]: one row per unit, per unit and set, and per
//! pair.

use super::{MatchKind, Matched, Role, normalized};

/// One row per matched unit and role, as `match_data()`: columns of equal
/// length, ordered by the codes of the ids (the sorted labels) and, for a
/// person who is both a control and a case, the focal row first. Units in no
/// set are left out.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct UnitTable {
    /// The unit's row in the caller's columns.
    pub row: Vec<u32>,
    /// Its role.
    pub role: Vec<Role>,
    /// The set it is in; `None` with replacement, where a unit can be in
    /// several, as `match_data()` drops `subclass` then.
    pub set: Vec<Option<u32>>,
    /// The raw weight: 1 for a focal unit, the sum over its sets of 1/m for
    /// a control, m the set's controls, as `matchit(normalize = FALSE)`.
    pub weight: Vec<f64>,
    /// The weight rescaled to a mean of 1 in each role, as `match_data()`
    /// gives it by default.
    pub weight_normalized: Vec<f64>,
}

/// One row per unit and set, as `get_matches()`: each set's focal unit with
/// weight 1, then its controls in the order drawn with weight 1/m. A control
/// drawn for several sets has a row in each.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct LongTable {
    /// The unit's row in the caller's columns.
    pub row: Vec<u32>,
    /// The set, from 0, in the order made.
    pub set: Vec<u32>,
    /// The unit's role in the set.
    pub role: Vec<Role>,
    /// The unit's weight in the set.
    pub weight: Vec<f64>,
    /// The pass that made the set, from 0.
    pub pass: Vec<u16>,
    /// Risk-set matching: the set's index date, in days since 1970-01-01.
    pub index_day: Option<Vec<i64>>,
    /// Risk-set matching: for a control that becomes a case of the cohort
    /// after the set's date, that later index date, as incidence-density
    /// sampling allows; `None` for the focal row and other controls.
    pub later_index_day: Option<Vec<Option<i64>>>,
}

/// One row per pair, in the order drawn: columns of equal length.
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairTable {
    /// The focal unit's row.
    pub focal: Vec<u32>,
    /// The control's row.
    pub control: Vec<u32>,
    /// The set's number.
    pub set: Vec<u32>,
    /// The pass that made the pair, from 0.
    pub pass: Vec<u16>,
    /// Risk-set matching: the date the control was drawn on, which is the
    /// case's index date, in days since 1970-01-01.
    pub index_day: Option<Vec<i64>>,
}

macro_rules! table_len {
    ($table:ty, $first:ident) => {
        impl $table {
            /// The number of rows.
            #[must_use]
            pub const fn len(&self) -> usize {
                self.$first.len()
            }

            /// Whether there are no rows.
            #[must_use]
            pub const fn is_empty(&self) -> bool {
                self.$first.is_empty()
            }
        }
    };
}

table_len!(UnitTable, row);
table_len!(LongTable, row);
table_len!(PairTable, focal);

impl Matched {
    /// One row per matched unit and role, as `match_data()`.
    #[must_use]
    pub fn unit_table(&self) -> UnitTable {
        let units = self.unit_rows();
        let weight_normalized = normalized(&units);
        UnitTable {
            row: units.iter().map(|unit| unit.row).collect(),
            role: units.iter().map(|unit| unit.role).collect(),
            set: units.iter().map(|unit| unit.set).collect(),
            weight: units.iter().map(|unit| unit.weight).collect(),
            weight_normalized,
        }
    }

    /// One row per unit and set, as `get_matches()`.
    #[must_use]
    pub fn long_table(&self) -> LongTable {
        let weights = self.pair_weights();
        let n = self.n_sets() + self.controls.len();
        let mut table = LongTable {
            row: Vec::with_capacity(n),
            set: Vec::with_capacity(n),
            role: Vec::with_capacity(n),
            weight: Vec::with_capacity(n),
            pass: Vec::with_capacity(n),
            index_day: self.set_index_day.as_ref().map(|_| Vec::with_capacity(n)),
            later_index_day: self.later_index_day.as_ref().map(|_| Vec::with_capacity(n)),
        };
        let mut slot = 0;
        for set in self.sets() {
            let day = self
                .set_index_day
                .as_ref()
                .map(|days| days[set.set as usize]);
            for (position, row) in std::iter::once(set.focal)
                .chain(set.controls.iter().copied())
                .enumerate()
            {
                let focal = position == 0;
                table.row.push(row);
                table.set.push(set.set);
                table.role.push(if focal {
                    self.focal_role
                } else {
                    Role::Control
                });
                table.weight.push(if focal { 1.0 } else { weights[slot] });
                table.pass.push(set.pass);
                if let (Some(out), Some(day)) = (&mut table.index_day, day) {
                    out.push(day);
                }
                if let (Some(out), Some(later)) =
                    (&mut table.later_index_day, &self.later_index_day)
                {
                    out.push(if focal { None } else { later[slot] });
                }
                if !focal {
                    slot += 1;
                }
            }
        }
        table
    }

    /// One row per pair, in the order drawn; `None` for a match that makes
    /// no pairs.
    #[must_use]
    pub fn pair_table(&self) -> Option<PairTable> {
        if self.kind != MatchKind::Pairs {
            return None;
        }
        let n = self.controls.len();
        let mut table = PairTable {
            focal: Vec::with_capacity(n),
            control: Vec::with_capacity(n),
            set: Vec::with_capacity(n),
            pass: Vec::with_capacity(n),
            index_day: self.set_index_day.as_ref().map(|_| Vec::with_capacity(n)),
        };
        for set in self.sets() {
            for &control in set.controls {
                table.focal.push(set.focal);
                table.control.push(control);
                table.set.push(set.set);
                table.pass.push(set.pass);
                if let (Some(days), Some(out)) = (&self.set_index_day, &mut table.index_day) {
                    out.push(days[set.set as usize]);
                }
            }
        }
        Some(table)
    }
}
