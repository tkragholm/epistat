//! The rows of a balance table: each covariate's values split by group,
//! summarised and compared.

use std::collections::HashMap;

use epistat_core::{CaseWeights, Classify, Concept, WeightKind};
use epistat_stats::{moments, weighted};
use rayon::prelude::*;

use super::{BalanceRowKind, CovariateRow, GroupUnits, no_arm};
use crate::Error;
use crate::engine::balance::{self as engine, Moments};
use crate::error::defined;

/// The most rows of a table worked out at once. Each holds a few copies of
/// a column's values while it runs.
const ROWS_AT_ONCE: usize = 8;

/// A covariate with at most this many values is one whose mean and variance
/// give the number of units at each value.
const FEW_VALUES: usize = 3;

/// A numeric covariate, or the codes of a factor, with nulls.
pub(super) type Values<T> = Vec<Option<T>>;

/// A covariate's values in the sample compared and in the reference.
pub(super) enum Covariate {
    Numeric {
        values: Values<f64>,
        reference: Option<Values<f64>>,
    },
    /// The codes number `labels`; a level the labels lack has the code
    /// `u32::MAX`.
    Factor {
        labels: Vec<String>,
        codes: Values<u32>,
        reference: Option<Values<u32>>,
        /// Whether the levels have rows of their own.
        expanded: bool,
    },
}

/// The rows of the sample: the group, the weight and the unit of each.
pub(super) struct Groups<'a> {
    pub(super) treated: &'a [bool],
    pub(super) weights: Option<&'a [f64]>,
    pub(super) kind: WeightKind,
    /// Each row's unit, numbered from 0; every row is one without them.
    pub(super) units: Option<&'a [u32]>,
    pub(super) n_units: usize,
    /// The group of each row of the reference.
    pub(super) reference: Option<&'a [bool]>,
    /// Whether a numeric covariate has its [`Distances`].
    pub(super) distances: bool,
}

/// One row of the table to work out.
enum Task<'a> {
    Numeric(&'a str, &'a [Option<f64>], Option<&'a [Option<f64>]>),
    Level {
        column: &'a str,
        label: &'a str,
        code: u32,
        codes: &'a [Option<u32>],
        reference: Option<&'a [Option<u32>]>,
    },
    Factor(&'a str, usize, &'a [Option<u32>]),
}

/// One group's known values of a covariate with their weights.
struct Sample {
    values: Vec<f64>,
    weights: Option<Vec<f64>>,
}

/// The mean and the variance of one group, each `None` where undefined.
struct GroupMoments {
    mean: Option<f64>,
    variance: Option<f64>,
}

impl Sample {
    fn moments(&self, kind: WeightKind) -> Result<GroupMoments, Error> {
        // The variance of the sample as it is weighted, not of a design, so
        // sampling weights enter as prior ones do.
        let kind = match kind {
            WeightKind::Frequency => WeightKind::Frequency,
            _ => WeightKind::Prior,
        };
        let weights = self
            .weights
            .as_deref()
            .map(|w| CaseWeights::of_kind(w, kind))
            .transpose()?;
        Ok(GroupMoments {
            mean: known(weighted::try_mean(&self.values, weights))?,
            variance: known(weighted::try_variance(&self.values, weights))?,
        })
    }
}

/// `None` for a moment that too few rows or a divisor of 0 leave undefined.
fn known(moment: Result<f64, epistat_stats::Error>) -> Result<Option<f64>, Error> {
    match moment {
        Ok(value) => Ok(Some(value)),
        Err(error) if matches!(error.code(), Concept::Empty | Concept::Undefined) => Ok(None),
        Err(epistat_stats::Error::Input(error)) => Err(error.into()),
        Err(_) => Err(Error::Unsupported {
            what: "these weights in a balance table",
        }),
    }
}

/// The rows of every covariate, in order.
pub(super) fn rows(
    covariates: &[(&str, Covariate)],
    groups: &Groups<'_>,
) -> Result<Vec<CovariateRow>, Error> {
    groups.check()?;
    let mut tasks = Vec::new();
    for (column, covariate) in covariates {
        match covariate {
            Covariate::Numeric { values, reference } => {
                tasks.push(Task::Numeric(column, values, reference.as_deref()));
            }
            Covariate::Factor {
                labels,
                codes,
                reference,
                expanded,
            } => {
                if *expanded {
                    tasks.extend((0_u32..).zip(labels).map(|(code, label)| Task::Level {
                        column,
                        label,
                        code,
                        codes,
                        reference: reference.as_deref(),
                    }));
                }
                tasks.push(Task::Factor(column, labels.len(), codes));
            }
        }
    }
    let mut rows = Vec::with_capacity(tasks.len());
    for wave in tasks.chunks(ROWS_AT_ONCE) {
        let done: Vec<CovariateRow> = wave
            .par_iter()
            .map(|task| groups.row(task))
            .collect::<Result<_, Error>>()?;
        rows.extend(done);
    }
    Ok(rows)
}

/// Whether each code is `code`, as 1 and 0.
fn indicator(codes: &[Option<u32>], code: u32) -> Values<f64> {
    codes
        .iter()
        .map(|value| value.map(|value| f64::from(u8::from(value == code))))
        .collect()
}

impl Groups<'_> {
    fn check(&self) -> Result<(), Error> {
        let positive = |side: bool| {
            (0..self.treated.len()).any(|row| self.treated[row] == side && self.weight(row) > 0.0)
        };
        if positive(true) && positive(false) {
            Ok(())
        } else {
            Err(no_arm())
        }
    }

    fn weight(&self, row: usize) -> f64 {
        self.weights.map_or(1.0, |weights| weights[row])
    }

    fn unit(&self, row: usize) -> usize {
        self.units.map_or(row, |units| units[row] as usize)
    }

    fn row(&self, task: &Task<'_>) -> Result<CovariateRow, Error> {
        match *task {
            Task::Numeric(column, values, reference) => {
                let mut row = self.compare(values, reference, false)?;
                column.clone_into(&mut row.name);
                column.clone_into(&mut row.column);
                Ok(row)
            }
            Task::Level {
                column,
                label,
                code,
                codes,
                reference,
            } => {
                let reference = reference.map(|codes| indicator(codes, code));
                let mut row = self.compare(&indicator(codes, code), reference.as_deref(), true)?;
                column.clone_into(&mut row.column);
                row.name = format!("{column}[{label}]");
                row.level = Some(label.to_owned());
                Ok(row)
            }
            Task::Factor(column, levels, codes) => Ok(CovariateRow {
                units: self.known_units(codes),
                name: column.to_owned(),
                column: column.to_owned(),
                n_levels: Some(levels),
                cramers_v: self.cramers_v(levels, codes)?,
                ..CovariateRow::empty(BalanceRowKind::Factor)
            }),
        }
    }

    /// The known values of one group with their weights, in row order.
    fn sample(&self, values: &[Option<f64>], side: bool) -> Sample {
        let known = |row: &usize| self.treated[*row] == side && values[*row].is_some();
        let rows: Vec<usize> = (0..values.len()).filter(known).collect();
        Sample {
            values: rows.iter().filter_map(|&row| values[row]).collect(),
            weights: self
                .weights
                .map(|weights| rows.iter().map(|&row| weights[row]).collect()),
        }
    }

    /// The row of a numeric covariate, or of a level from its indicator.
    fn compare(
        &self,
        values: &[Option<f64>],
        reference: Option<&[Option<f64>]>,
        level: bool,
    ) -> Result<CovariateRow, Error> {
        let (treated, untreated) = (self.sample(values, true), self.sample(values, false));
        let (first, second) = (treated.moments(self.kind)?, untreated.moments(self.kind)?);
        let means = first.mean.zip(second.mean);
        let variances = first.variance.zip(second.variance);
        let smd = match (means, self.reference.zip(reference)) {
            (None, _) => None,
            (Some((a, b)), Some((groups, reference))) => {
                pooled_sd(groups, reference).map(|sd| (a - b) / sd)
            }
            (Some((a, b)), None) if level => defined(engine::smd_proportion(a, b))?,
            (Some(means), None) => match variances {
                Some(variances) => defined(engine::smd(
                    Moments {
                        mean: means.0,
                        variance: variances.0,
                    },
                    Moments {
                        mean: means.1,
                        variance: variances.1,
                    },
                ))?,
                None => None,
            },
        };
        let variance_ratio = match variances {
            Some((a, b)) => defined(engine::variance_ratio(a, b))?,
            None => None,
        };
        let (ecdf, eqq) = if self.distances && !level {
            distances(&treated, &untreated)?
        } else {
            (None, None)
        };
        Ok(CovariateRow {
            means: Some((first.mean, second.mean)),
            variances: Some((first.variance, second.variance)),
            smd,
            variance_ratio,
            ecdf,
            eqq,
            units: self.units(values, level),
            ..CovariateRow::empty(if level {
                BalanceRowKind::Level
            } else {
                BalanceRowKind::Numeric
            })
        })
    }

    /// The distinct units behind a row, among the treated and the others.
    #[expect(clippy::float_cmp, reason = "a share's values are exactly 0 or 1")]
    fn units(&self, values: &[Option<f64>], level: bool) -> (GroupUnits, GroupUnits) {
        let counted: Vec<(usize, f64)> = (0..values.len())
            .filter(|&row| self.weight(row) > 0.0)
            .filter_map(|row| Some((row, values[row]?)))
            .collect();
        let share = !counted.is_empty()
            && (level || values.iter().flatten().all(|&x| x == 0.0 || x == 1.0));
        let distinct = if share {
            vec![1.0, 0.0]
        } else {
            few_values(&counted).unwrap_or_default()
        };
        let count = |side: bool| {
            // Bit k of a unit's marks is a row at the k-th distinct value,
            // the last bit a row at any.
            const ANY: u8 = 1 << 7;
            let mut marks = vec![0_u8; self.n_units];
            for &(row, value) in counted.iter().filter(|(row, _)| self.treated[*row] == side) {
                let at = distinct.iter().position(|&known| known == value);
                marks[self.unit(row)] |= ANY | at.map_or(0, |k| 1 << k);
            }
            let with = |flag: u8| marks.iter().filter(|&&mark| mark & flag != 0).count();
            let at: Vec<usize> = (0..distinct.len()).map(|k| with(1 << k)).collect();
            GroupUnits {
                known: with(ANY),
                inside: share.then(|| at[0]),
                outside: share.then(|| at[1]),
                fewest: at.into_iter().filter(|&units| units > 0 && !share).min(),
            }
        };
        (count(true), count(false))
    }

    /// The distinct units with a known level of a factor.
    fn known_units(&self, codes: &[Option<u32>]) -> (GroupUnits, GroupUnits) {
        let known: Values<f64> = codes.iter().map(|code| code.map(|_| 1.0)).collect();
        let (treated, untreated) = self.units(&known, true);
        let whole = |units: GroupUnits| GroupUnits {
            known: units.known,
            ..GroupUnits::NONE
        };
        (whole(treated), whole(untreated))
    }

    /// Cramér's V of the factor over its `levels`.
    fn cramers_v(&self, levels: usize, codes: &[Option<u32>]) -> Result<Option<f64>, Error> {
        let mut weight = [vec![0.0_f64; levels], vec![0.0_f64; levels]];
        let mut count = [vec![0_usize; levels], vec![0_usize; levels]];
        for (row, code) in codes.iter().enumerate() {
            let Some(level) = code.map(|code| code as usize).filter(|&at| at < levels) else {
                continue;
            };
            let group = usize::from(!self.treated[row]);
            weight[group][level] += self.weight(row);
            count[group][level] += 1;
        }
        defined(if self.weights.is_some() {
            engine::cramers_v_weighted(&weight[0], &weight[1])
        } else {
            engine::cramers_v(&count[0], &count[1])
        })
    }
}

/// The mean and the largest distance between two distribution functions, and
/// between two quantile functions.
type Distances = (Option<(f64, f64)>, Option<(f64, f64)>);

fn distances(treated: &Sample, untreated: &Sample) -> Result<Distances, Error> {
    let (a, b) = (&treated.values, &untreated.values);
    let (Some(wa), Some(wb)) = (&treated.weights, &untreated.weights) else {
        return Ok((
            defined(engine::ecdf_distance(a, b))?,
            defined(engine::eqq_distance(a, b))?,
        ));
    };
    let points: Vec<(f64, bool, f64)> = (a.iter().zip(wa).map(|(&x, &w)| (x, true, w)))
        .chain(b.iter().zip(wb).map(|(&x, &w)| (x, false, w)))
        .collect();
    Ok((
        defined(engine::ecdf_distance_weighted(&points))?,
        defined(engine::eqq_distance_weighted(a, wa, b, wb))?,
    ))
}

/// The square root of the mean of the two groups' sample variances, or of
/// the one that is defined; `None` when neither is or the mean is 0.
fn pooled_sd(groups: &[bool], values: &[Option<f64>]) -> Option<f64> {
    let variance = |side: bool| {
        let known: Vec<f64> = groups
            .iter()
            .zip(values)
            .filter(|&(&group, _)| group == side)
            .filter_map(|(_, value)| *value)
            .collect();
        moments::exact_variance(&known)
    };
    let pooled = match (variance(true), variance(false)) {
        (Some(a), Some(b)) => f64::midpoint(a, b),
        (one, other) => one.or(other)?,
    };
    (pooled > 0.0).then(|| pooled.sqrt())
}

/// The distinct values, when they are two or [`FEW_VALUES`] at most.
fn few_values(counted: &[(usize, f64)]) -> Option<Vec<f64>> {
    let mut distinct: Vec<f64> = Vec::new();
    for &(_, value) in counted {
        if distinct.contains(&value) {
            continue;
        }
        if distinct.len() == FEW_VALUES {
            return None;
        }
        distinct.push(value);
    }
    (distinct.len() >= 2).then_some(distinct)
}

/// The codes of `labels` for the rows of another column of the same factor,
/// `u32::MAX` for a level it lacks.
pub(super) fn recode(codes: &[Option<u32>], own: &[String], labels: &[String]) -> Values<u32> {
    let position: HashMap<&str, u32> = labels.iter().map(String::as_str).zip(0_u32..).collect();
    let map: Vec<u32> = own
        .iter()
        .map(|label| position.get(label.as_str()).copied().unwrap_or(u32::MAX))
        .collect();
    codes
        .iter()
        .map(|code| code.map(|code| map[code as usize]))
        .collect()
}
