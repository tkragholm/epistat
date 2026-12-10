//! Drug use periods from purchases by the PRE2DUP method.
//!
//! PRE2DUP, from Tanskanen et al. \[1\], builds drug use periods from each
//! person's own pattern of purchases. Where [`crate::exposure`] gives every
//! dispensing a duration from a dose the caller assumes, PRE2DUP reads the
//! daily dose from a sliding average over the person's neighbouring
//! purchases, widens it by the regularity of the person's purchases, and
//! falls back on package and drug class parameters only where the person's
//! history says too little. This module implements the core of the method as
//! the paper describes it, with the parameters supplied by the caller:
//! [`Pre2dup`] reads the purchases of a table, and
//! [`engine::drug_use_periods`] takes them in
//! CSR layout.
//!
//! # Method
//!
//! Per person and drug group (the paper's ATC code), purchases on one day are
//! added into one purchase, and the purchases are taken in order of day.
//!
//! **Refill times.** $T_i$ is the number of days from purchase $i$ to purchase
//! $i + 1$, less the hospital days between them. For the last purchase the
//! dose of the one before is assumed,
//!
//! $$
//! T_i = \mathrm{DDD}_ i / (\mathrm{DDD}_ {i-1} / T_{i-1}),
//! $$
//!
//! with $\mathrm{DDD}_ i$ the DDD of purchase $i$.
//!
//! **Temporal average** (equation 1). The history is cut into runs where
//! $T_i$ exceeds the maximum refill time of the averages,
//! `max_refill_for_average_days` (300 days in the paper), and in each run of
//! at least three purchases
//!
//! $$
//! \mathrm{DDDAVG}_ i = \frac{\mathrm{DDD}_ {i-1} + 4 \thinspace \mathrm{DDD}_ i + \mathrm{DDD}_ {i+1}}{T_{i-1} + 4 T_i + T_{i+1}},
//! $$
//!
//! with the weights $(5, 1)$ on $(i, i + 1)$ for the first purchase of the run
//! and $(1, 5)$ on $(i - 1, i)$ for the last. Within a run, the refill time of
//! its last purchase is the assumed one above, also when a long refill time
//! after it cut the run. Runs of one or two purchases have no average.
//! $\mathrm{DDDAVG}_ {\text{cv}}$ is the sample standard deviation of the
//! person's averages in the group over their mean, and 0 when the person has
//! fewer than two averages in the group.
//!
//! **Expected refill length** (equation 2). For a purchase with an average,
//! $d_i = \min(\mathrm{DDDAVG}_ i, u)$, with $u$ the lower of the group's and
//! the global upper limit of the daily dose, and
//!
//! $$
//! \mathrm{ERFL}_ i = \min\left\lbrace \frac{\mathrm{DDD}_ i (1 + \mathrm{DVAR} \cdot \mathrm{DDDAVG}_ {\text{cv}})}{d_i}, \thinspace R \right\rbrace,
//! $$
//!
//! with $R$ the group's `max_refill_days` and $\mathrm{DVAR}$ the setting
//! `dvar`, 0.5 in the paper.
//!
//! **Joining.** The period continues from purchase $i$ to $i + 1$ when
//! $\mathrm{ERFL}_ i \ge T_i$. Otherwise the stockpiling test: when purchase
//! $i - 1$ is in the same period and $\mathrm{DDDAVG}_ i$ is below both
//! $\mathrm{DDDAVG}_ {i-1}$ and $\mathrm{DDDAVG}_ {i+1}$, purchases $i - 1$
//! and $i$ are taken together as if bought at $i - 1$, and the period
//! continues when their expected refill length, $\mathrm{ERFL}_ i$ with
//! $\mathrm{DDD}_ {i-1} + \mathrm{DDD}_ i$ in place of $\mathrm{DDD}_ i$,
//! reaches $T_{i-1} + T_i$. A purchase whose average is below the group's
//! lower limit of daily dose ends the period, with the duration of a single
//! purchase. A purchase with no average joins the next when its
//! single-purchase duration reaches $T_i$.
//!
//! **Single purchase.** The typical refill length of the package times the
//! number of packages when the caller knows it, else
//! $\mathrm{DDD}_ i (1 + a) / c$, with $a$ the setting `adherence` (0.2 in the
//! paper) and $c$ the group's `common_ddd_per_day`, else the group's minimum
//! period length; at most the longest single purchase (150 days in the paper).
//!
//! **End of a period** (equation 3), from its last purchase $i$ and its number
//! of purchases $k$:
//!
//! $$
//! \mathrm{END} = \text{day}_ i + \frac{\mathrm{DDD}_ i (1 + 0.5 \thinspace \mathrm{DDDAVG}_ {\text{cv}})}{d_i} \bigl(1 + e^{-k}\bigr) + \mathrm{HD}_ i,
//! $$
//!
//! where the factor 0.5 is fixed and does not follow `dvar`. The
//! single-purchase duration takes the place of the middle term when the
//! purchase has no average or no DDD, or ended the period by the lower limit.
//! $\mathrm{HD}_ i$ is the hospital days of the stays that start before the
//! supply ends, taken in order, each extending the end by its days from
//! $\text{day}_ i$ on; a stay longer than the longest stay,
//! `max_hospital_stay_days` (30 days in the paper), is not added, and ends the
//! extension. A period lasts at least the group's minimum period length. As in
//! [`crate::exposure`], the end is a real day and a period covers day $t$ when
//! $\text{start} \le t \lt \text{end}$.
//!
//! The daily dose of a period is its DDD over its days less its hospital
//! days, $\sum_j \mathrm{DDD}_ j / (\mathrm{END} - \text{start} - H)$, with $H$
//! the hospital days of the stays inside $[\text{start}, \mathrm{END})$.
//!
//! # Readings of the paper
//!
//! The paper leaves some steps open, and these are the choices made here:
//!
//! - Purchases on one day are one purchase. The paper does not say; two rows
//!   on a day would give $T = 0$ and averages that mean nothing.
//! - $\mathrm{DDDAVG}_ {\text{cv}}$ uses the sample standard deviation, with
//!   $n - 1$.
//! - The lower limit of the daily dose is compared with the average before the
//!   upper limit is applied, and the upper limit (10 DDD a day in the paper,
//!   or a lower one the caller gives for a group) caps $d_i$.
//! - The expected refill length of two purchases in the stockpiling test is
//!   capped by `max_refill_days` as one purchase is.
//! - The iteration of the paper, which reruns the core with refill lengths
//!   per package estimated from the population's periods, is left to the
//!   caller: the column of [`Pre2dup::typical_refill`] is where a package's
//!   typical refill length goes, from the expert parameters or from an
//!   earlier run.
//!   The adoption of the dose of the nearest longer period for an isolated
//!   purchase is not implemented.
//!
//! # Scale
//!
//! One sort per person and one pass over the purchases and stays:
//! $O(n \log m)$ for $n$ purchases with $m$ of them in the largest person.
//! Serial; the output is ordered by person, group and start.
//!
//! # References
//!
//! 1. Tanskanen A, Taipale H, Koponen M, Tolppanen AM, Hartikainen S, Ahonen
//!    R, Tiihonen J. From prescription drug purchases to drug use periods: a
//!    second generation method (PRE2DUP). BMC Med Inform Decis Mak.
//!    2015;15:21.

use std::fmt;

use epistat_core::{Col, DateCol, Day, InputError, Missing, Table, check};

use crate::Error;
use crate::dates;
use crate::door::{order_by_key, pause_rows, runs};
use crate::error::{csr, length, row_count};
use crate::exposure::{PauseDays, Pauses, pause_days};

/// [`engine::Purchases`] with the days read as Unix days.
struct PurchaseDays<'a> {
    person_offsets: &'a [usize],
    group: &'a [Option<u32>],
    day: &'a [i64],
    ddd: Col<'a, f64>,
    packages: &'a [f64],
    typical_refill_days: Col<'a, f64>,
}

/// The parameters of a drug group, the paper's ATC class parameters.
///
/// No value has a default, since each depends on the drug, so a literal
/// names every field.
///
/// ```
/// use epistat_register::pre2dup::GroupParameters;
///
/// let statins = GroupParameters {
///     lower_ddd_per_day: 0.3,
///     common_ddd_per_day: 1.0,
///     upper_ddd_per_day: 10.0,
///     min_period_days: 15.0,
///     max_refill_days: 120.0,
/// };
/// assert!(statins.max_refill_days > 0.0);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(deny_unknown_fields))]
pub struct GroupParameters {
    /// The lower limit of the daily dose in DDD: a lower average ends a
    /// period.
    pub lower_ddd_per_day: f64,
    /// The common daily dose in DDD, for a purchase with no better estimate.
    pub common_ddd_per_day: f64,
    /// The upper limit of the daily dose in DDD for the group, at most the
    /// global one.
    pub upper_ddd_per_day: f64,
    /// The shortest drug use period, in days.
    pub min_period_days: f64,
    /// The longest refill length allowed in continuous use, in days.
    pub max_refill_days: f64,
}

epistat_core::spec! {
    /// Drug use periods from purchases by the PRE2DUP method of Tanskanen et
    /// al.: each row of the table is a purchase. The defaults of the global
    /// settings are the paper's, section 2.5.1 and 2.8: 300 days, 30 days,
    /// 10 DDD a day, 150 days, $\mathrm{DVAR} = 0.5$ and 0.2.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_register::pre2dup::{GroupParameters, Pre2dup};
    ///
    /// let statins = GroupParameters {
    ///     lower_ddd_per_day: 0.3,
    ///     common_ddd_per_day: 1.0,
    ///     upper_ddd_per_day: 10.0,
    ///     min_period_days: 15.0,
    ///     max_refill_days: 120.0,
    /// };
    /// let purchases = Table::builder()
    ///     .col("id", [1_u32, 1, 1, 1, 1])
    ///     .unix_days("day", vec![0_i64, 10, 15, 30, 40])
    ///     .col("ddd", [10.0, 10.0, 10.0, 10.0, 10.0])
    ///     .build()?;
    /// let periods = Pre2dup::new([statins]).apply(&purchases)?;
    /// assert_eq!(periods.len(), 1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Pre2dup {
        required {
            /// The parameters of each drug group, indexed by the group
            /// column: the paper's ATC class parameters.
            group_parameters / get_group_parameters: Vec<GroupParameters> as list, r _;
        }
        optional {
            /// The column of the person, a `u32` code, in the purchases and
            /// in the hospital stays.
            id / get_id: String as into = String::from("id"), r _;
            /// The column of the day of each purchase.
            day / get_day: String as into = String::from("day"), r _;
            /// The column of the amount purchased in DDD, positive and
            /// finite, or null when the register has none.
            ddd / get_ddd: String as into = String::from("ddd"), r _;
            /// The column of the first day of each hospital stay, in the
            /// stays table.
            pause_start / get_pause_start: String as into = String::from("pause_start"), r _;
            /// The column of the first day after each hospital stay, in the
            /// stays table.
            pause_end / get_pause_end: String as into = String::from("pause_end"), r _;
            /// The longest refill time within which temporal averages are
            /// computed, in whole days.
            max_refill_for_average_days / get_max_refill_for_average_days: u32 = 300, r _;
            /// The longest hospital stay added to the end of a period, in
            /// whole days.
            max_hospital_stay_days / get_max_hospital_stay_days: u32 = 30, r _;
            /// The upper limit of the daily dose in DDD a day, for every
            /// group; a group's own limit may be lower.
            upper_ddd_per_day / get_upper_ddd_per_day: f64 = 10.0, r _;
            /// The longest duration of a single purchase, in whole days.
            max_single_purchase_days / get_max_single_purchase_days: u32 = 150, r _;
            /// The weight of the coefficient of variation in the refill
            /// length, $\mathrm{DVAR}$.
            dvar / get_dvar: f64 = 0.5, r _;
            /// The constant for imperfect adherence in a single purchase.
            adherence / get_adherence: f64 = 0.2, r _;
            /// What is done with a purchase whose id, day or number of
            /// packages is null.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the group of each purchase, a `u32` code that
            /// indexes the group parameters; a null row belongs to no group.
            /// All rows are group 0 without it.
            group / get_group: String as into, r _;
            /// The column of the number of packages, positive and finite.
            /// Each purchase is one package without it.
            packages / get_packages: String as into, r _;
            /// The column of the typical refill length of one package of the
            /// purchase, in days, when the caller has one: the expert-defined
            /// value or the most common refill length of the package in an
            /// earlier run; null otherwise.
            typical_refill / get_typical_refill: String as into, r _;
        }
    }
}

impl Pre2dup {
    /// The drug use periods of the purchases of `purchases`, with no
    /// hospital stays.
    ///
    /// # Errors
    ///
    /// As [`apply_with_pauses`](Self::apply_with_pauses).
    pub fn apply(&self, purchases: &Table<'_>) -> Result<DrugUsePeriods, Error> {
        self.run(purchases, None)
    }

    /// The drug use periods of the purchases of `purchases`, with the
    /// hospital stays `[pause_start, pause_end)` of `stays`, disjoint within
    /// a person. Stays of persons without purchases are not read.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] for a missing column, one of the wrong kind, a null
    /// id, day or number of packages under [`Missing::Error`], a null in the
    /// stays, overlapping stays, and the errors of
    /// [`engine::drug_use_periods`].
    pub fn apply_with_pauses(
        &self,
        purchases: &Table<'_>,
        stays: &Table<'_>,
    ) -> Result<DrugUsePeriods, Error> {
        self.run(purchases, Some(stays))
    }

    fn run(&self, table: &Table<'_>, stays: Option<&Table<'_>>) -> Result<DrugUsePeriods, Error> {
        let who = table.u32(self.get_id())?;
        let day = table.date(self.get_day())?;
        let ddd = table.f64(self.get_ddd())?;
        let n = who.len();
        length("day", n, day.len())?;
        length("ddd", n, ddd.len())?;
        let group = match self.get_group() {
            Some(name) => Some(table.u32(name)?),
            None => None,
        };
        let packages = match self.get_packages() {
            Some(name) => Some(table.f64(name)?),
            None => None,
        };
        let refill = match self.get_typical_refill() {
            Some(name) => Some(table.f64(name)?),
            None => None,
        };
        length("group", n, group.map_or(n, |c| c.len()))?;
        length("packages", n, packages.map_or(n, |c| c.len()))?;
        length("typical_refill", n, refill.map_or(n, |c| c.len()))?;
        let mut kept = Vec::with_capacity(n);
        let mut dropped = 0;
        for row in 0..n {
            let null = if who.get(row).is_none() {
                Some(("id", self.get_id()))
            } else if day.day(row).is_none() {
                Some(("day", self.get_day()))
            } else if packages.is_some_and(|c| c.get(row).is_none()) {
                Some(("packages", self.get_packages().unwrap_or(self.get_day())))
            } else {
                None
            };
            match null {
                None => kept.push(row),
                Some(_) if self.missing.accepts() => dropped += 1,
                Some((role, name)) => {
                    return Err(InputError::Missing {
                        role,
                        name: name.clone(),
                        row,
                    }
                    .into());
                }
            }
        }
        let ids = who.values();
        let kept_ids: Vec<u32> = kept.iter().map(|&row| ids[row]).collect();
        let order = order_by_key(&kept_ids);
        let (persons, person_offsets) = runs(&kept_ids, &order);
        let rows: Vec<usize> = order.iter().map(|&at| kept[at]).collect();
        let sorted_group: Vec<Option<u32>> = rows
            .iter()
            .map(|&row| group.map_or(Some(0), |c| c.get(row)))
            .collect();
        let sorted_day = DateCol::of_days(
            rows.iter()
                .filter_map(|&row| day.day(row))
                .collect::<Vec<_>>(),
        );
        let sorted_ddd: Vec<Option<f64>> = rows.iter().map(|&row| ddd.get(row)).collect();
        let sorted_packages: Vec<f64> = rows
            .iter()
            .map(|&row| packages.map_or(Some(1.0), |c| c.get(row)).unwrap_or(1.0))
            .collect();
        let sorted_refill: Vec<Option<f64>> = rows
            .iter()
            .map(|&row| refill.and_then(|c| c.get(row)))
            .collect();
        let pauses = match stays {
            Some(stays) => Some(pause_rows(
                stays,
                self.get_id(),
                self.get_pause_start(),
                self.get_pause_end(),
                &persons,
            )?),
            None => None,
        };
        let pauses = pauses.as_ref().map(|(offsets, start, end)| Pauses {
            person_offsets: offsets,
            start: DateCol::of_days(start.as_slice()),
            end: DateCol::of_days(end.as_slice()),
        });
        let mut out = periods(
            &engine::Purchases {
                person_offsets: &person_offsets,
                group: &sorted_group,
                day: sorted_day,
                ddd: Col::from_options(&sorted_ddd),
                packages: &sorted_packages,
                typical_refill_days: Col::from_options(&sorted_refill),
            },
            self,
            pauses.as_ref(),
        )?;
        for person in &mut out.person {
            *person = persons[*person as usize];
        }
        out.rows_dropped = dropped;
        Ok(out)
    }
}

/// The drug use periods, ordered by person, group and start.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct DrugUsePeriods {
    /// The person of each period: the code of the table door, the position
    /// in the layout of the engine form.
    pub(crate) person: Vec<u32>,
    /// The group of each period.
    pub(crate) group: Vec<u32>,
    /// The day of the first purchase.
    pub(crate) start: Vec<Day>,
    /// The real day on which the period ends.
    pub(crate) end: Vec<f64>,
    /// The number of purchase days in the period.
    pub(crate) n_purchases: Vec<u32>,
    /// The DDD purchased in the period, [`None`] when a purchase has none.
    pub(crate) ddd: Vec<Option<f64>>,
    /// The hospital days inside the period.
    pub(crate) hospital_days: Vec<f64>,
    /// The DDD over the days of the period less its hospital days.
    pub(crate) ddd_per_day: Vec<Option<f64>>,
    /// The number of rows that belong to no group.
    pub(crate) unassigned: u64,
    /// The number of rows left out for a null.
    pub(crate) rows_dropped: usize,
}

impl DrugUsePeriods {
    /// The person of each period: the person's code from
    /// [`Pre2dup::apply`], the person's position in the layout from
    /// [`engine::drug_use_periods`].
    #[must_use]
    pub fn person(&self) -> &[u32] {
        &self.person
    }

    /// The group of each period.
    #[must_use]
    pub fn group(&self) -> &[u32] {
        &self.group
    }

    /// The day of the first purchase.
    #[must_use]
    pub fn start(&self) -> &[Day] {
        &self.start
    }

    /// The real day on which the period ends.
    #[must_use]
    pub fn end(&self) -> &[f64] {
        &self.end
    }

    /// The number of purchase days in the period.
    #[must_use]
    pub fn n_purchases(&self) -> &[u32] {
        &self.n_purchases
    }

    /// The DDD purchased in the period, [`None`] when a purchase has none.
    #[must_use]
    pub fn ddd(&self) -> &[Option<f64>] {
        &self.ddd
    }

    /// The hospital days inside the period.
    #[must_use]
    pub fn hospital_days(&self) -> &[f64] {
        &self.hospital_days
    }

    /// The DDD over the days of the period less its hospital days.
    #[must_use]
    pub fn ddd_per_day(&self) -> &[Option<f64>] {
        &self.ddd_per_day
    }

    /// The number of rows that belong to no group.
    #[must_use]
    pub fn unassigned(&self) -> u64 {
        self.unassigned
    }

    /// The number of rows left out for a null under [`Missing::DropRows`].
    #[must_use]
    pub fn rows_dropped(&self) -> usize {
        self.rows_dropped
    }

    /// The number of periods.
    #[must_use]
    pub fn len(&self) -> usize {
        self.person.len()
    }

    /// Whether there are no periods.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.person.is_empty()
    }

    /// The first whole day of period `i` that it does not cover,
    /// $\lceil \text{end} \rceil$, or [`None`] when there is no period `i` or
    /// its end is not a [`Day`].
    #[must_use]
    pub fn end_day(&self, i: usize) -> Option<Day> {
        crate::exposure::ceil_day(*self.end.get(i)?).and_then(Day::from_unix_days)
    }

    /// One row per period: `person`, `group`, `start`, `end` (the real day
    /// the period ends), `n_purchases`, `ddd`, `hospital_days` and
    /// `ddd_per_day`.
    ///
    /// # Panics
    ///
    /// Never: the columns have one length and distinct names.
    #[must_use]
    pub fn to_table(&self) -> Table<'static> {
        Table::builder()
            .col("person", self.person.clone())
            .col("group", self.group.clone())
            .col("start", self.start.clone())
            .col("end", self.end.clone())
            .col("n_purchases", self.n_purchases.clone())
            .col("ddd", self.ddd.clone())
            .col("hospital_days", self.hospital_days.clone())
            .col("ddd_per_day", self.ddd_per_day.clone())
            .build()
            .expect("the columns of an output have one length and distinct names")
    }
}

impl fmt::Display for DrugUsePeriods {
    /// The periods as their table.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.to_table(), f)
    }
}

/// One purchase day of a person and group.
#[derive(Clone, Copy, Debug)]
struct Purchase {
    day: i64,
    ddd: Option<f64>,
    single: f64,
}

/// Hospital days of the stays inside `[from, to)`.
#[expect(clippy::cast_precision_loss, reason = "days of register data")]
fn hospital_days(stays: &[(i64, i64)], from: f64, to: f64) -> f64 {
    stays
        .iter()
        .map(|&(a, b)| ((b as f64).min(to) - (a as f64).max(from)).max(0.0))
        .sum()
}

/// The refill times $T_i$ of a series.
#[expect(clippy::cast_precision_loss, reason = "days of register data")]
fn refill_times(p: &[Purchase], stays: &[(i64, i64)]) -> Vec<Option<f64>> {
    let m = p.len();
    let mut t: Vec<Option<f64>> = (0..m.saturating_sub(1))
        .map(|i| {
            let (a, b) = (p[i].day as f64, p[i + 1].day as f64);
            Some(b - a - hospital_days(stays, a, b))
        })
        .collect();
    if m >= 2 {
        let last = match (p[m - 1].ddd, p[m - 2].ddd, t[m - 2]) {
            (Some(d), Some(prev), Some(tp)) if prev > 0.0 && tp > 0.0 => Some(d / (prev / tp)),
            _ => None,
        };
        t.push(last);
    } else {
        t.push(None);
    }
    t
}

/// The temporal averages of equation 1 over the runs of a series, and the
/// coefficient of variation of the averages.
pub(crate) fn temporal_averages(
    ddd: &[Option<f64>],
    t: &[Option<f64>],
    max_refill: f64,
) -> (Vec<Option<f64>>, f64) {
    let m = ddd.len();
    let mut avg = vec![None; m];
    let mut run_start = 0;
    while run_start < m {
        let mut run_end = run_start + 1;
        while run_end < m && t[run_end - 1].is_some_and(|x| x <= max_refill) {
            run_end += 1;
        }
        let len = run_end - run_start;
        let ok = (run_start..run_end).all(|i| ddd[i].is_some());
        if len >= 3 && ok {
            // Within a run the last purchase's refill time is the assumed one
            // when it is the series' last, and the run's own otherwise.
            let tt = |i: usize| -> Option<f64> {
                if i + 1 == run_end && run_end < m {
                    match (ddd[i], ddd[i - 1], t[i - 1]) {
                        (Some(d), Some(prev), Some(tp)) if prev > 0.0 && tp > 0.0 => {
                            Some(d / (prev / tp))
                        }
                        _ => None,
                    }
                } else {
                    t[i]
                }
            };
            let dd = |i: usize| ddd[i].unwrap_or(f64::NAN);
            for (i, slot) in avg.iter_mut().enumerate().take(run_end).skip(run_start) {
                let (num, den) = if i == run_start {
                    (
                        tt(i).zip(tt(i + 1)).map(|_| 5.0 * dd(i) + dd(i + 1)),
                        tt(i).zip(tt(i + 1)).map(|(a, b)| 5.0 * a + b),
                    )
                } else if i + 1 == run_end {
                    (
                        tt(i - 1).zip(tt(i)).map(|_| dd(i - 1) + 5.0 * dd(i)),
                        tt(i - 1).zip(tt(i)).map(|(a, b)| a + 5.0 * b),
                    )
                } else {
                    let all = tt(i - 1).zip(tt(i)).zip(tt(i + 1));
                    (
                        all.map(|_| dd(i - 1) + 4.0 * dd(i) + dd(i + 1)),
                        all.map(|((a, b), c)| a + 4.0 * b + c),
                    )
                };
                *slot = match (num, den) {
                    (Some(n), Some(d)) if d > 0.0 => Some(n / d),
                    _ => None,
                };
            }
        }
        run_start = run_end;
    }
    let values: Vec<f64> = avg.iter().flatten().copied().collect();
    #[expect(clippy::cast_precision_loss, reason = "a count of purchases")]
    let cv = if values.len() >= 2 {
        let k = values.len() as f64;
        let mean = values.iter().sum::<f64>() / k;
        let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (k - 1.0);
        var.sqrt() / mean
    } else {
        0.0
    };
    (avg, cv)
}

/// Checks the columns and the parameters.
fn validate(
    p: &PurchaseDays<'_>,
    groups: &[GroupParameters],
    globals: &Pre2dup,
    stays: Option<&PauseDays<'_>>,
) -> Result<usize, Error> {
    // None is built in: the caller states the parameters of every group.
    check::non_empty("group parameters", groups.len())?;
    let positive = |x: f64| x.is_finite() && x > 0.0;
    let at_least_0 = |x: f64| x.is_finite() && x >= 0.0;
    let domain = |what, value: f64, ok: bool, domain, row| {
        if ok {
            Ok(())
        } else {
            Err(InputError::Domain {
                what,
                value,
                domain,
                row,
            })
        }
    };
    let g = globals;
    for (what, value) in [
        ("max_refill_for_average_days", g.max_refill_for_average_days),
        ("max_single_purchase_days", g.max_single_purchase_days),
    ] {
        domain(what, f64::from(value), value > 0, "(0, inf)", None)?;
    }
    domain(
        "upper_ddd_per_day",
        g.upper_ddd_per_day,
        positive(g.upper_ddd_per_day),
        "(0, inf)",
        None,
    )?;
    for (what, value) in [("dvar", g.dvar), ("adherence", g.adherence)] {
        domain(what, value, at_least_0(value), "[0, inf)", None)?;
    }
    for (k, q) in groups.iter().enumerate() {
        for (what, value) in [
            ("lower_ddd_per_day", q.lower_ddd_per_day),
            ("common_ddd_per_day", q.common_ddd_per_day),
            ("min_period_days", q.min_period_days),
            ("max_refill_days", q.max_refill_days),
        ] {
            domain(what, value, positive(value), "(0, inf)", Some(k))?;
        }
        domain(
            "upper_ddd_per_day",
            q.upper_ddd_per_day,
            q.upper_ddd_per_day.is_finite() && q.lower_ddd_per_day <= q.upper_ddd_per_day,
            "[lower_ddd_per_day, inf)",
            Some(k),
        )?;
    }
    let o = p.person_offsets;
    let n = p.day.len();
    csr("person_offsets", o, n)?;
    length("group", n, p.group.len())?;
    length("ddd", n, p.ddd.len())?;
    length("packages", n, p.packages.len())?;
    length("typical_refill_days", n, p.typical_refill_days.len())?;
    row_count("day", n)?;
    for row in 0..n {
        for (what, value) in [
            ("ddd", p.ddd.get(row)),
            ("packages", Some(p.packages[row])),
            ("typical_refill_days", p.typical_refill_days.get(row)),
        ] {
            if let Some(value) = value
                && !positive(value)
            {
                return Err(if value.is_finite() {
                    InputError::Domain {
                        what,
                        value,
                        domain: "(0, inf)",
                        row: Some(row),
                    }
                } else {
                    InputError::NotFinite {
                        what,
                        row,
                        column: None,
                    }
                }
                .into());
            }
        }
        if let Some(g) = p.group[row].filter(|&g| g as usize >= groups.len()) {
            return Err(Error::OutOfRange {
                what: "group",
                row: Some(row),
                value: u64::from(g),
                limit: groups.len() as u64,
            });
        }
    }
    let persons = o.len() - 1;
    if let Some(s) = stays {
        let so = s.person_offsets;
        length("hospital stay offsets", o.len(), so.len())?;
        length("hospital stay end", s.start.len(), s.end.len())?;
        csr("hospital stay offsets", so, s.start.len())?;
        for q in 0..persons {
            let (a, b) = (so[q], so[q + 1]);
            if let Some(row) = (a..b).find(|&i| s.end[i] < s.start[i]) {
                return Err(Error::EndBeforeStart {
                    what: "hospital stay end",
                    row,
                });
            }
            // Sorted, disjoint stays: each starts after the one before ends.
            if let Some(row) = (a + 1..b).find(|&i| s.start[i] < s.end[i - 1]) {
                return Err(InputError::Unsorted {
                    what: "hospital stays",
                    row,
                }
                .into());
            }
        }
    }
    Ok(persons)
}

/// [`engine::drug_use_periods`] on the purchases' layout.
#[expect(
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    reason = "days of register data; the core is one decision procedure"
)]
fn periods(
    purchases: &engine::Purchases<'_>,
    globals: &Pre2dup,
    stays: Option<&Pauses<'_>>,
) -> Result<DrugUsePeriods, Error> {
    let groups = globals.get_group_parameters().as_slice();
    let day = dates::required("day", &purchases.day)?;
    let stay_days = stays.map(pause_days).transpose()?;
    let p = &PurchaseDays {
        person_offsets: purchases.person_offsets,
        group: purchases.group,
        day: day.values(),
        ddd: purchases.ddd.clone(),
        packages: purchases.packages,
        typical_refill_days: purchases.typical_refill_days.clone(),
    };
    let stays = stays
        .zip(stay_days.as_ref())
        .map(|(s, (start, end))| PauseDays {
            person_offsets: s.person_offsets,
            start: start.values(),
            end: end.values(),
        });
    let stays = stays.as_ref();
    let persons = validate(p, groups, globals, stays)?;
    let mut out = DrugUsePeriods::default();
    let mut rows: Vec<(u32, i64, usize)> = Vec::new();
    let mut person_stays: Vec<(i64, i64)> = Vec::new();
    for person in 0..persons {
        rows.clear();
        for row in p.person_offsets[person]..p.person_offsets[person + 1] {
            match p.group[row] {
                Some(g) => rows.push((g, p.day[row], row)),
                None => out.unassigned += 1,
            }
        }
        rows.sort_unstable();
        person_stays.clear();
        if let Some(s) = stays {
            for i in s.person_offsets[person]..s.person_offsets[person + 1] {
                person_stays.push((s.start[i], s.end[i]));
            }
        }
        let mut i = 0;
        while i < rows.len() {
            let group = rows[i].0;
            let q = &groups[group as usize];
            let upper = q.upper_ddd_per_day.min(globals.upper_ddd_per_day);
            // Same-day rows are one purchase.
            let mut series: Vec<Purchase> = Vec::new();
            let mut single_parts: Vec<(Option<f64>, Option<f64>, f64)> = Vec::new();
            while i < rows.len() && rows[i].0 == group {
                let (_, day, row) = rows[i];
                let refill = p.typical_refill_days.get(row).map(|t| t * p.packages[row]);
                match series.last_mut().zip(single_parts.last_mut()) {
                    Some((last, part)) if last.day == day => {
                        last.ddd = last.ddd.zip(p.ddd.get(row)).map(|(a, b)| a + b);
                        part.0 = part.0.zip(refill).map(|(a, b)| a + b);
                        part.1 = last.ddd;
                    }
                    _ => {
                        series.push(Purchase {
                            day,
                            ddd: p.ddd.get(row),
                            single: 0.0,
                        });
                        single_parts.push((refill, p.ddd.get(row), 0.0));
                    }
                }
                i += 1;
            }
            for (s, part) in series.iter_mut().zip(&single_parts) {
                let raw = match (part.0, part.1) {
                    (Some(refill), _) => refill,
                    (None, Some(ddd)) => ddd * (1.0 + globals.adherence) / q.common_ddd_per_day,
                    (None, None) => q.min_period_days,
                };
                s.single = raw.min(f64::from(globals.max_single_purchase_days));
            }
            let t = refill_times(&series, &person_stays);
            let ddd: Vec<Option<f64>> = series.iter().map(|s| s.ddd).collect();
            let (avg, cv) =
                temporal_averages(&ddd, &t, f64::from(globals.max_refill_for_average_days));
            let erfl = |i: usize, amount: f64| -> Option<f64> {
                avg[i].map(|a| {
                    (amount * (1.0 + globals.dvar * cv) / a.min(upper)).min(q.max_refill_days)
                })
            };
            let m = series.len();
            let mut first = 0;
            while first < m {
                // Walk until the period ends at `last`.
                let mut last = first;
                let mut by_single = false;
                loop {
                    if last + 1 == m {
                        break;
                    }
                    if let Some(a) = avg[last] {
                        if a < q.lower_ddd_per_day {
                            by_single = true;
                            break;
                        }
                        let tl = t[last].unwrap_or(f64::INFINITY);
                        let reach = erfl(last, series[last].ddd.unwrap_or(0.0)).unwrap_or(0.0);
                        if reach >= tl {
                            last += 1;
                            continue;
                        }
                        let stockpiled = last > first
                            && avg[last - 1].is_some_and(|b| a < b)
                            && avg[last + 1].is_some_and(|b| a < b);
                        if stockpiled {
                            let both = series[last - 1].ddd.unwrap_or(0.0)
                                + series[last].ddd.unwrap_or(0.0);
                            let two = erfl(last, both).unwrap_or(0.0);
                            let gap = t[last - 1].unwrap_or(f64::INFINITY) + tl;
                            if two >= gap {
                                last += 1;
                                continue;
                            }
                        }
                        break;
                    }
                    if series[last].single >= t[last].unwrap_or(f64::INFINITY) {
                        last += 1;
                        continue;
                    }
                    break;
                }
                let k = last - first + 1;
                let s = series[last];
                let base = match (avg[last], s.ddd, by_single) {
                    (Some(a), Some(amount), false) => {
                        amount * (1.0 + 0.5 * cv) / a.min(upper) * (1.0 + (-(k as f64)).exp())
                    }
                    _ => s.single,
                };
                let day = s.day as f64;
                let mut end = day + base;
                for &(a, b) in &person_stays {
                    let (a, b) = (a as f64, b as f64);
                    if b <= day {
                        continue;
                    }
                    if a >= end {
                        break;
                    }
                    if b - a > f64::from(globals.max_hospital_stay_days) {
                        break;
                    }
                    end += b - a.max(day);
                }
                let start = series[first].day;
                end = end.max(start as f64 + q.min_period_days);
                let total = (first..=last)
                    .map(|j| series[j].ddd)
                    .try_fold(0.0, |acc, d| d.map(|d| acc + d));
                let hd = hospital_days(&person_stays, start as f64, end);
                let days = end - start as f64 - hd;
                out.person.push(u32::try_from(person).unwrap_or(u32::MAX));
                out.group.push(group);
                out.start.push(dates::day("start", out.start.len(), start)?);
                out.end.push(end);
                out.n_purchases.push(u32::try_from(k).unwrap_or(u32::MAX));
                out.ddd.push(total);
                out.hospital_days.push(hd);
                out.ddd_per_day
                    .push(total.and_then(|d| (days > 0.0).then(|| d / days)));
                first = last + 1;
            }
        }
    }
    Ok(out)
}

/// The engine forms, public in [`crate::engine`].
pub(crate) mod engine {
    use epistat_core::{Col, DateCol};

    use super::{DrugUsePeriods, Pre2dup, periods};
    use crate::Error;
    use crate::exposure::Pauses;

    /// Purchases in CSR layout by person, the input of [`drug_use_periods`].
    #[derive(Clone, Debug)]
    pub struct Purchases<'a> {
        /// `person_offsets[p]..person_offsets[p + 1]` are the rows of person `p`.
        /// The rows of a person need not be sorted.
        pub person_offsets: &'a [usize],
        /// The group of each row, an index into the parameters, or [`None`] for a
        /// row that belongs to no group.
        pub group: &'a [Option<u32>],
        /// The day of each row, with no null.
        pub day: DateCol<'a>,
        /// The amount purchased in DDD, positive and finite, or null when the
        /// register has none.
        pub ddd: Col<'a, f64>,
        /// The number of packages, positive and finite.
        pub packages: &'a [f64],
        /// The typical refill length of one package of the row, in days, when the
        /// caller has one: the expert-defined value or the most common refill
        /// length of the package in an earlier run; null otherwise.
        pub typical_refill_days: Col<'a, f64>,
    }

    /// The drug use periods of every person and group under the group
    /// parameters and global settings of `pre2dup`; its columns and `missing`
    /// are not read.
    ///
    /// See the [module](super) for the method. `stays` are hospital stays
    /// `[admission, discharge)` per person, sorted and disjoint.
    ///
    /// # Errors
    ///
    /// [`Error::Input`] when there are no group parameters or a parameter is
    /// outside its domain (with the group's position as the row for a group
    /// parameter), the columns differ in length or the offsets are not a layout, a
    /// value is not positive and finite (with its row), or the stays are not
    /// sorted, disjoint spans over the same persons; [`Error::OutOfRange`] when a
    /// row names a group without parameters, and [`Error::EndBeforeStart`] for a
    /// stay that ends before it starts.
    pub fn drug_use_periods(
        purchases: &Purchases<'_>,
        pre2dup: &Pre2dup,
        stays: Option<&Pauses<'_>>,
    ) -> Result<DrugUsePeriods, Error> {
        periods(purchases, pre2dup, stays)
    }
}

#[cfg(test)]
mod tests {
    #[allow(unused_imports)]
    use crate::test_days::*;
    use super::engine::{Purchases, drug_use_periods};
    use super::*;

    /// Table 2 of Tanskanen et al.: five purchases of 10 DDD, 10, 5, 15 and 10
    /// days apart. The paper prints the averages and the refill lengths
    /// $\mathrm{DDD} / \mathrm{DDDAVG}$ to two decimals.
    #[test]
    fn the_averages_of_table_2() {
        let ddd = [Some(10.0); 5];
        let t = [Some(10.0), Some(5.0), Some(15.0), Some(10.0), Some(10.0)];
        let (avg, _) = temporal_averages(&ddd, &t, 300.0);
        let avg: Vec<f64> = avg.into_iter().map(Option::unwrap).collect();
        let printed = [1.09, 1.33, 0.80, 0.92, 1.00];
        let refill = [9.17, 7.50, 12.50, 10.83, 10.00];
        for i in 0..5 {
            assert!((avg[i] - printed[i]).abs() < 0.005, "{i}: {}", avg[i]);
            assert!((10.0 / avg[i] - refill[i]).abs() < 0.005, "{i}");
        }
        // The third purchase is the stockpiling case: its average is below
        // both neighbours'.
        assert!(avg[2] < avg[1] && avg[2] < avg[3]);
    }

    fn group() -> GroupParameters {
        GroupParameters {
            lower_ddd_per_day: 0.3,
            common_ddd_per_day: 1.0,
            upper_ddd_per_day: 10.0,
            min_period_days: 15.0,
            max_refill_days: 120.0,
        }
    }

    fn run_with(days: &[i64], ddd: &[f64], pre2dup: &Pre2dup) -> DrugUsePeriods {
        let n = days.len();
        let ddd: Vec<Option<f64>> = ddd.iter().map(|&d| Some(d)).collect();
        let none = vec![None; n];
        let p = Purchases {
            person_offsets: &[0, n],
            group: &vec![Some(0); n],
            day: ucol(days),
            ddd: Col::from(&ddd[..]),
            packages: &vec![1.0; n],
            typical_refill_days: Col::from(&none[..]),
        };
        drug_use_periods(&p, pre2dup, None).unwrap()
    }

    fn run(days: &[i64], ddd: &[f64]) -> DrugUsePeriods {
        run_with(days, ddd, &Pre2dup::new([group()]))
    }

    #[test]
    fn the_stockpiling_example_is_one_period() {
        let p = run(&[0, 10, 15, 30, 40], &[10.0; 5]);
        assert_eq!(p.len(), 1);
        assert_eq!(p.n_purchases, [5]);
    }

    /// Equation 3 of the paper prints the weight of the coefficient of
    /// variation as 0.5, while equation 2 names it DVAR, so the end of a
    /// period does not follow `dvar`. Here a larger `dvar` lengthens the
    /// refill lengths, which keeps the period whole, and leaves its end.
    #[test]
    fn the_end_of_a_period_weighs_the_variation_by_one_half_whatever_dvar() {
        let days = [0, 10, 15, 30, 40];
        let paper = run(&days, &[10.0; 5]);
        let wider = run_with(&days, &[10.0; 5], &Pre2dup::new([group()]).dvar(2.0));
        assert_eq!(wider.n_purchases, [5]);
        assert_eq!(wider.end[0].to_bits(), paper.end[0].to_bits());
    }

    #[test]
    fn a_long_gap_ends_a_period_and_a_lone_purchase_lasts_its_single_duration() {
        let p = run(&[0, 30, 60, 90, 400], &[30.0; 5]);
        assert_eq!(p.start, udays(&[0, 400]));
        // The lone purchase: 30 DDD * 1.2 / 1 DDD a day = 36 days.
        assert!((p.end[1] - 436.0).abs() < 1e-12);
        // A single purchase shorter than the minimum period lasts the minimum.
        let q = run(&[0], &[5.0]);
        assert!((q.end[0] - 15.0).abs() < 1e-12);
    }

    #[test]
    fn refusals() {
        let p = Purchases {
            person_offsets: &[0, 1],
            group: &[Some(0)],
            day: ucol([0]),
            ddd: Col::from(&[Some(1.0)][..]),
            packages: &[1.0],
            typical_refill_days: Col::from(&[None][..]),
        };
        let g = |groups: &[GroupParameters]| Pre2dup::new(groups.to_vec());
        assert!(drug_use_periods(&p, &g(&[]), None).is_err());
        let bad = GroupParameters {
            lower_ddd_per_day: 2.0,
            upper_ddd_per_day: 1.0,
            ..group()
        };
        assert!(drug_use_periods(&p, &g(&[bad]), None).is_err());
        let forgotten = GroupParameters {
            lower_ddd_per_day: 0.3,
            common_ddd_per_day: 1.0,
            upper_ddd_per_day: 10.0,
            min_period_days: 15.0,
            max_refill_days: f64::NAN,
        };
        assert!(matches!(
            drug_use_periods(&p, &g(&[forgotten]), None),
            Err(Error::Input(InputError::Domain {
                what: "max_refill_days",
                row: Some(0),
                ..
            }))
        ));
        let zero = Purchases {
            ddd: Col::from(&[Some(0.0)][..]),
            ..p.clone()
        };
        assert!(drug_use_periods(&zero, &g(&[group()]), None).is_err());
        let stranger = Purchases {
            group: &[Some(3)],
            ..p
        };
        assert!(drug_use_periods(&stranger, &g(&[group()]), None).is_err());
    }
}
