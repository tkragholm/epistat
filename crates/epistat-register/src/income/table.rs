//! Income read by column name: amounts in the prices of one year, and a
//! person's mean income over the years before an index year.

use std::collections::{BTreeMap, BTreeSet};

use epistat_core::role::{Nulls, joint_codes};
use epistat_core::{Column, InputError, Role, Table};

use crate::Error;
use crate::cpi::CpiTable;
use crate::door::codes;

epistat_core::spec! {
    /// Yearly amounts in the prices of one year, optionally in another
    /// currency and with the extreme amounts of each year clipped.
    ///
    /// # Algorithm
    ///
    /// An amount $x$ of year $y$ becomes
    ///
    /// $$ \tilde{x} = x \cdot \frac{I_r}{I_y} \cdot \frac{1}{u}, $$
    ///
    /// with $I$ the Danish consumer price index ([`CpiTable::denmark`]), $r$
    /// the price year and $u$ the kroner per unit
    /// ([`kroner_per_unit`](Self::kroner_per_unit)). The Danish krone is held
    /// near 7.46 to the euro \[1\], so one rate serves every year. The
    /// reciprocal of $u$ is taken once and multiplied by.
    ///
    /// With [`clip`](Self::clip) at the probabilities $(a, b)$, the amounts of
    /// each year are then winsorised \[2\]: an amount below the $a$ quantile of
    /// the year's amounts becomes that quantile, and one above the $b$
    /// quantile that one. The quantile $q$ of $n$ amounts
    /// $x_0 \le \dots \le x_{n-1}$ is the amount at $q (n - 1)$ rounded to the
    /// nearest place, a half away from zero, so it is an amount somebody has.
    /// Clipping within the year keeps a year of high amounts from losing more
    /// of them than the others. Where income also rises with age, the ages can
    /// be kept apart as well ([`within`](Self::within)).
    ///
    /// A missing amount stays missing.
    ///
    /// # References
    ///
    /// 1. Danmarks Nationalbank. The fixed exchange rate policy.
    /// 2. Dixon WJ. Simplified estimation from censored normal samples. Ann
    ///    Math Stat. 1960;31(2):385-91.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::income::RealIncome;
    ///
    /// let incomes = Table::builder()
    ///     .col("year", [2015_i32, 2015, 2015, 2020])
    ///     .col("wage", [100.0, 200.0, 9000.0, 300.0])
    ///     .build()?;
    /// let real = RealIncome::new(["wage"], "year", 2015).clip((0.0, 0.5)).apply(&incomes)?;
    /// assert_eq!(real.amounts()[0][..3], [Some(100.0), Some(200.0), Some(200.0)]);
    /// assert!(real.amounts()[0][3].unwrap() < 300.0);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct RealIncome {
        required {
            /// The columns of the amounts, in kroner of their year.
            amounts / get_amounts: Vec<String> as list, r _;
            /// The column of the calendar year.
            year / get_year: String as into, r _;
            /// The year whose prices the amounts are put in.
            price_year / get_price_year: i32, r _;
        }
        optional {
            /// The kroner of one unit of the result.
            kroner_per_unit / get_kroner_per_unit: f64 = 1.0, r _;
        }
        maybe {
            /// The two probabilities whose quantiles each year's amounts are
            /// clipped to, the lower first. Nothing is clipped without it.
            clip / get_clip: (f64, f64), r _;
            /// Further columns whose values, with the year, make the cells the
            /// quantiles are taken in. A row with a null in one is in no cell
            /// and is not clipped.
            within / get_within: Vec<String> as list, r _;
            /// The column of whether a row's amounts count in the quantiles,
            /// true or false. Every row is clipped to them, and a cell with no
            /// row that counts is not clipped. Every row counts without it.
            include / get_include: String as into, r _;
        }
    }
}

epistat_core::spec! {
    /// A person's mean yearly income over the calendar years before an index
    /// year, in the prices of one year.
    ///
    /// The mean is over the years of the window with an amount, and the number
    /// of them is returned beside it. The years count back from the year
    /// before the index year, so that an income the index event changed is not
    /// in it. The SEPLINE guideline averages
    /// [`INCOME_YEARS`](crate::sep::INCOME_YEARS) of them.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::income::IncomeBefore;
    ///
    /// let incomes = Table::builder()
    ///     .col("person", [0_u32, 0, 0, 1])
    ///     .col("year", [2012_i32, 2014, 2015, 2015])
    ///     .col("amount", [100.0, 300.0, 900.0, 500.0])
    ///     .build()?;
    /// let people = Table::builder()
    ///     .col("person", [0_u32, 1])
    ///     .col("index_year", [2015_i32, 2015])
    ///     .build()?;
    /// let before = IncomeBefore::new("person", "year", "amount", "index_year", 3, 2014)
    ///     .apply(&incomes, &people)?;
    /// assert_eq!(before.years(), [2, 0]);
    /// assert!(before.mean()[0].unwrap() > 200.0);
    /// assert_eq!(before.mean()[1], None);
    /// # Ok::<(), epistat_register::Error>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct IncomeBefore {
        required {
            /// The column of the person in both tables, as `u32` codes.
            id / get_id: String as into, r _;
            /// The column of the calendar year of an income.
            year / get_year: String as into, r _;
            /// The column of the amount, in kroner of its year.
            amount / get_amount: String as into, r _;
            /// The column of the index year of a person.
            index_year / get_index_year: String as into, r _;
            /// How many years before the index year the window holds.
            years_before / get_years_before: u32, r _;
            /// The year whose prices the amounts are put in.
            price_year / get_price_year: i32, r _;
        }
        optional {
            /// The kroner of one unit of the result.
            kroner_per_unit / get_kroner_per_unit: f64 = 1.0, r _;
        }
    }
}

/// The calendar years of a column, a null kept.
fn years(role: &'static str, name: &str, table: &Table<'_>) -> Result<Vec<Option<i32>>, Error> {
    let role = Role::new(role, name).keep_nulls();
    let wide = |value: Option<i64>, row: usize| match value.map(i32::try_from).transpose() {
        Ok(year) => Ok(year),
        Err(_) => Err(InputError::InColumn {
            name: name.to_owned(),
            error: Box::new(InputError::Domain {
                what: role.role(),
                value: value.map_or(f64::NAN, |value| value as f64),
                domain: "calendar years",
                row: Some(row),
            }),
        }),
    };
    let rows = 0..table.n_rows();
    match role.column(table)? {
        Column::I32(col) => Ok(rows.map(|row| col.get(row)).collect()),
        Column::I64(col) => Ok(rows
            .map(|row| wide(col.get(row), row))
            .collect::<Result<_, _>>()?),
        Column::U32(col) => Ok(rows
            .map(|row| wide(col.get(row).map(i64::from), row))
            .collect::<Result<_, _>>()?),
        other => Err(InputError::ColumnKind {
            role: role.role(),
            name: name.to_owned(),
            found: other.kind(),
            expected: "an integer column",
        }
        .into()),
    }
}

/// The reciprocal of the kroner per unit.
fn unit(kroner: f64) -> Result<f64, Error> {
    if kroner.is_finite() && kroner > 0.0 {
        return Ok(1.0 / kroner);
    }
    Err(InputError::Domain {
        what: "kroner per unit",
        value: kroner,
        domain: "(0, inf)",
        row: None,
    }
    .into())
}

/// The amount at the place $q (n - 1)$ of `amounts` in order, rounded to the
/// nearest place.
fn quantile(amounts: &mut [f64], q: f64) -> f64 {
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a place among the amounts, since q is a probability"
    )]
    let place = (q * (amounts.len() - 1) as f64).round() as usize;
    *amounts.select_nth_unstable_by(place, f64::total_cmp).1
}

/// The limit of its cell that an amount was moved to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClippedTo {
    /// The amount was below the lower quantile.
    Lower,
    /// The amount was above the upper quantile.
    Upper,
}

impl RealIncome {
    /// The amounts of each row of `incomes` in the prices of the price year.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column or one that is not a number, a
    /// null in the year or the `include` column, an amount that is not finite, a unit of zero kroner or
    /// fewer, and probabilities that are not an increasing pair in `[0, 1]`;
    /// [`Error::MissingYears`] with the years outside the price index, and
    /// [`Error::MissingReferenceYear`] when the price year is.
    pub fn apply(&self, incomes: &Table<'_>) -> Result<RealIncomeRows, Error> {
        Role::new("year", self.get_year()).column(incomes)?;
        let years: Vec<i32> = years("year", self.get_year(), incomes)?
            .into_iter()
            .flatten()
            .collect();
        let unit = unit(*self.get_kroner_per_unit())?;
        if let Some(&(low, high)) = self.get_clip() {
            for (value, domain, valid) in [
                (low, "[0, 1]", (0.0..=1.0).contains(&low)),
                (high, "[0, 1]", (0.0..=1.0).contains(&high)),
                (
                    high,
                    "the values from the lower probability on",
                    low <= high,
                ),
            ] {
                if !valid {
                    return Err(InputError::Domain {
                        what: "clip",
                        value,
                        domain,
                        row: None,
                    }
                    .into());
                }
            }
        }
        let index = CpiTable::denmark();
        let missing = index.missing_years(years.iter().copied());
        if !missing.is_empty() {
            return Err(Error::MissingYears(missing));
        }
        let factors: BTreeMap<i32, f64> = years
            .iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|&year| Ok((year, index.adjustment_factor(year, *self.get_price_year())?)))
            .collect::<Result<_, Error>>()?;
        let mut cells: Vec<Vec<usize>> = Vec::new();
        if self.get_clip().is_some() {
            let columns: Vec<&String> = std::iter::once(self.get_year())
                .chain(self.get_within().into_iter().flatten())
                .collect();
            for (row, cell) in joint_codes("within", &columns, incomes, Nulls::Keep)?
                .into_iter()
                .enumerate()
            {
                let Some(cell) = cell.map(|cell| cell as usize) else {
                    continue;
                };
                if cell == cells.len() {
                    cells.push(Vec::new());
                }
                cells[cell].push(row);
            }
        }
        let include = self
            .get_include()
            .map(|name| Role::new("include", name).binary(incomes))
            .transpose()?;
        let counts = |row: usize| {
            include
                .as_ref()
                .is_none_or(|include| include.get(row) == Some(true))
        };
        let mut found = RealIncomeRows {
            names: self.get_amounts().clone(),
            amounts: Vec::new(),
            clipped: Vec::new(),
        };
        for name in self.get_amounts() {
            let nominal = Role::new("amounts", name).keep_nulls().numeric(incomes)?;
            let mut real: Vec<Option<f64>> = nominal
                .iter()
                .zip(&years)
                .map(|(amount, year)| Some(amount? * factors[year] * unit))
                .collect();
            let mut clipped = vec![None; real.len()];
            if let Some(&(low, high)) = self.get_clip() {
                for rows in &cells {
                    let mut known: Vec<f64> = rows
                        .iter()
                        .filter_map(|&row| real[row].filter(|_| counts(row)))
                        .collect();
                    if known.is_empty() {
                        continue;
                    }
                    let (low, high) = (quantile(&mut known, low), quantile(&mut known, high));
                    for &row in rows {
                        let Some(amount) = real[row] else { continue };
                        if amount < low {
                            (real[row], clipped[row]) = (Some(low), Some(ClippedTo::Lower));
                        } else if amount > high {
                            (real[row], clipped[row]) = (Some(high), Some(ClippedTo::Upper));
                        }
                    }
                }
            }
            found.amounts.push(real);
            found.clipped.push(clipped);
        }
        Ok(found)
    }
}

/// The amounts of a [`RealIncome`], one row per row of the incomes.
#[derive(Clone, Debug, PartialEq)]
pub struct RealIncomeRows {
    names: Vec<String>,
    amounts: Vec<Vec<Option<f64>>>,
    clipped: Vec<Vec<Option<ClippedTo>>>,
}

impl RealIncomeRows {
    /// The columns of amounts, in the order they were named.
    #[must_use]
    pub fn amounts(&self) -> &[Vec<Option<f64>>] {
        &self.amounts
    }

    /// For each column of amounts, the limit each amount was moved to, `None`
    /// for one that was not clipped.
    #[must_use]
    pub fn clipped(&self) -> &[Vec<Option<ClippedTo>>] {
        &self.clipped
    }

    /// The columns of amounts under their own names.
    ///
    /// # Errors
    ///
    /// [`InputError`] when a column was named twice.
    pub fn to_table(&self) -> Result<Table<'static>, InputError> {
        self.names
            .iter()
            .zip(&self.amounts)
            .fold(Table::builder(), |table, (name, amounts)| {
                table.col(name.clone(), amounts.clone())
            })
            .build()
    }
}

impl IncomeBefore {
    /// The mean income of each row of `people` before their index year.
    ///
    /// `incomes` has one row per person and year. A year without an amount is
    /// not in the mean, and a person without an index year has none.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column or one of the wrong kind, a null
    /// person, an amount that is not finite, a unit of zero kroner or fewer,
    /// and a person with two rows of one year;
    /// [`Error::MissingYears`] or [`Error::MissingReferenceYear`] when a year
    /// of a window with a row or the price year is outside the price index.
    pub fn apply(
        &self,
        incomes: &Table<'_>,
        people: &Table<'_>,
    ) -> Result<IncomeBeforeRows, Error> {
        let person = codes(incomes, "id", self.get_id())?;
        let year = years("year", self.get_year(), incomes)?;
        let amount = Role::new("amount", self.get_amount())
            .keep_nulls()
            .numeric(incomes)?;
        let unit = unit(*self.get_kroner_per_unit())?;
        let mut order: Vec<usize> = (0..person.len())
            .filter(|&row| year[row].is_some())
            .collect();
        order.sort_unstable_by_key(|&row| (person[row], year[row]));
        if let Some(twice) = order
            .windows(2)
            .find(|rows| (person[rows[0]], year[rows[0]]) == (person[rows[1]], year[rows[1]]))
        {
            return Err(InputError::InColumn {
                name: self.get_year().clone(),
                error: Box::new(InputError::Domain {
                    what: "year",
                    value: year[twice[1]].map_or(f64::NAN, f64::from),
                    domain: "the years of the person not given in another row",
                    row: Some(twice[0].max(twice[1])),
                }),
            }
            .into());
        }
        let asked = codes(people, "id", self.get_id())?;
        let index_year = years("index year", self.get_index_year(), people)?;
        let index = CpiTable::denmark();
        let mut found = IncomeBeforeRows::default();
        for (&asked, index_year) in asked.iter().zip(index_year) {
            let (mut sum, mut count) = (0.0, 0_u32);
            if let Some(index_year) = index_year {
                let first = index_year.saturating_sub_unsigned(*self.get_years_before());
                let start =
                    order.partition_point(|&row| (person[row], year[row]) < (asked, Some(first)));
                for &row in &order[start..] {
                    let Some(year) =
                        year[row].filter(|&year| person[row] == asked && year < index_year)
                    else {
                        break;
                    };
                    let factor = index.adjustment_factor(year, *self.get_price_year())?;
                    if let Some(amount) = amount.get(row) {
                        sum += amount * factor;
                        count += 1;
                    }
                }
            }
            found
                .mean
                .push((count > 0).then(|| sum / f64::from(count) * unit));
            found.years.push(count);
        }
        Ok(found)
    }
}

/// The incomes of an [`IncomeBefore`], one row per row of the people.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IncomeBeforeRows {
    mean: Vec<Option<f64>>,
    years: Vec<u32>,
}

impl IncomeBeforeRows {
    /// The mean income, `None` when no year of the window has an amount.
    #[must_use]
    pub fn mean(&self) -> &[Option<f64>] {
        &self.mean
    }

    /// How many years of the window have an amount.
    #[must_use]
    pub fn years(&self) -> &[u32] {
        &self.years
    }

    /// The columns `mean_income` and `years`, one row per row of the people.
    ///
    /// # Errors
    ///
    /// None in practice: the two names are fixed.
    pub fn to_table(&self) -> Result<Table<'static>, InputError> {
        Table::builder()
            .col("mean_income", self.mean.clone())
            .col("years", self.years.clone())
            .build()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amounts_are_clipped_within_their_year() {
        let incomes = Table::builder()
            .col("year", [2015_i64, 2016, 2015, 2015, 2016, 2015, 2015])
            .col(
                "wage",
                vec![
                    Some(5.0),
                    Some(70.0),
                    Some(1.0),
                    Some(3.0),
                    Some(90.0),
                    None,
                    Some(2.0),
                ],
            )
            .build()
            .unwrap();
        let spec = RealIncome::new(["wage"], "year", 2015).kroner_per_unit(2.0);
        let index = CpiTable::denmark();
        let real = spec.apply(&incomes).unwrap();
        let of_2016 = |amount: f64| amount * index.adjustment_factor(2016, 2015).unwrap() * 0.5;
        assert_eq!(
            real.amounts()[0],
            [
                Some(2.5),
                Some(of_2016(70.0)),
                Some(0.5),
                Some(1.5),
                Some(of_2016(90.0)),
                None,
                Some(1.0)
            ]
        );
        // Of the four amounts of 2015 in order, the places 0.75 and 2.25 round
        // to the second and the third. Of the two of 2016, both ends stay.
        let clipped = spec.clone().clip((0.25, 0.75)).apply(&incomes).unwrap();
        assert_eq!(
            clipped.amounts()[0],
            [
                Some(1.5),
                Some(of_2016(70.0)),
                Some(1.0),
                Some(1.5),
                Some(of_2016(90.0)),
                None,
                Some(1.0)
            ]
        );
        assert_eq!(
            clipped.to_table().unwrap().names().collect::<Vec<_>>(),
            ["wage"]
        );
        assert_eq!(
            clipped.clipped()[0][..3],
            [Some(ClippedTo::Upper), None, Some(ClippedTo::Lower)]
        );
        assert!(spec.clone().clip((0.9, 0.1)).apply(&incomes).is_err());
        assert!(spec.clip((0.0, 1.5)).apply(&incomes).is_err());
    }

    #[test]
    fn the_quantiles_are_those_of_the_rows_that_count_in_the_cell() {
        let incomes = Table::builder()
            .col("year", [2015_i32; 7])
            .col(
                "age",
                [Some(30), Some(30), Some(30), Some(40), Some(40), None, None].to_vec(),
            )
            .col("counts", [true, true, false, false, false, true, true])
            .col("wage", [10.0, 20.0, 90.0, 5.0, 500.0, 1.0, 900.0])
            .build()
            .unwrap();
        let real = RealIncome::new(["wage"], "year", 2015)
            .clip((0.0, 1.0))
            .within(["age"])
            .include("counts")
            .apply(&incomes)
            .unwrap();
        // Nobody of 40 counts, and two rows are in no cell.
        assert_eq!(
            real.amounts()[0],
            [10.0, 20.0, 20.0, 5.0, 500.0, 1.0, 900.0].map(Some)
        );
        assert_eq!(real.clipped()[0].iter().flatten().count(), 1);
    }

    #[test]
    fn a_year_that_cannot_be_deflated_is_refused() {
        let incomes = |year: Vec<Option<i32>>| {
            Table::builder()
                .col("wage", vec![1.0; year.len()])
                .col("year", year)
                .build()
                .unwrap()
        };
        let spec = RealIncome::new(["wage"], "year", 2015);
        assert!(matches!(
            spec.apply(&incomes(vec![Some(1850), Some(2015), Some(1840)])),
            Err(Error::MissingYears(years)) if years == [1840, 1850]
        ));
        assert!(spec.apply(&incomes(vec![Some(2015), None])).is_err());
        assert!(matches!(
            RealIncome::new(["wage"], "year", 1850).apply(&incomes(vec![Some(2015)])),
            Err(Error::MissingReferenceYear(1850))
        ));
        assert!(
            spec.kroner_per_unit(0.0)
                .apply(&incomes(vec![Some(2015)]))
                .is_err()
        );
    }

    #[test]
    fn the_window_holds_the_years_before_the_index_year() {
        let incomes = Table::builder()
            .col("id", [1_u32, 1, 1, 1, 0, 1])
            .col("year", [2014_i32, 2011, 2015, 2012, 2014, 2013])
            .col(
                "amount",
                vec![Some(30.0), Some(1.0), Some(99.0), Some(10.0), None, None],
            )
            .build()
            .unwrap();
        let people = Table::builder()
            .col("id", [0_u32, 1, 1, 7])
            .col("index", vec![Some(2015_i32), Some(2015), None, Some(2015)])
            .build()
            .unwrap();
        let index = CpiTable::denmark();
        let real = |amount, year| index.deflate(amount, year, 2015).unwrap();
        let spec = IncomeBefore::new("id", "year", "amount", "index", 3, 2015);
        let before = spec.apply(&incomes, &people).unwrap();
        assert_eq!(before.years(), [0, 2, 0, 0]);
        assert_eq!(
            before.mean(),
            [
                None,
                Some(f64::midpoint(real(10.0, 2012), real(30.0, 2014))),
                None,
                None
            ]
        );
        let twice = Table::builder()
            .col("id", [1_u32, 1])
            .col("year", [2014_i32, 2014])
            .col("amount", [1.0, 2.0])
            .build()
            .unwrap();
        assert!(spec.apply(&twice, &people).is_err());
    }
}
