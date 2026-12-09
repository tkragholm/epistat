//! The engine forms of [`survdiff`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[allow(unused_imports)]
use super::*;

/// Settings of [`fn@test`].
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct SurvdiffOptions {
    /// The exponent of the weight `S(t-)^rho`. 0 is the log-rank test and 1
    /// the Peto and Peto test. Any finite value is accepted.
    pub rho: f64,
    /// How times that differ by rounding error are treated before the test.
    /// `survival::aeqSurv` by default.
    pub timefix: TimeFix,
}

/// The k-sample test of equal hazards, as `survival::survdiff` with groups
/// and optionally strata.
///
/// `group` holds one code per row of the data, rows of weight 0 included, and
/// any `u32` codes are accepted. The groups tested are the distinct codes among
/// the rows used, reported in ascending order. A separate column is taken, not
/// a column of [`SurvData`], because a group is the factor under test, not part
/// of the data: one dataset is tested against several groupings, and the
/// codes need no dense numbering from the caller. Strata are the stratum
/// column of the data. See the module documentation for the method and what
/// comes back in [`Survdiff`].
///
/// A group that is constant within every stratum is refused: there is
/// nothing to compare, which happens when the groups were also given as the
/// strata. No event in any stratum leaves the statistic, its degrees of
/// freedom and the p-value `None`, and the counts are still reported.
///
/// The result is the same on any number of threads.
///
/// # Errors
///
/// An input error when `group` is not as long as the data or constant within
/// every stratum of the rows used, when the data have
/// a start column or more than one event code, when a weight is neither 0 nor
/// 1, when no row has weight 1, when `rho` is not finite, or when the tie rule
/// fails.
///
/// # Panics
///
/// Only on a broken internal invariant: a row's group missing from the groups
/// found, or more groups than rows.
pub fn test(data: &SurvData<'_>, group: &[u32], opts: &SurvdiffOptions) -> Result<Survdiff> {
    let data = prepare(data, opts)?;
    if group.is_empty() {
        return Err(Error::from(InputError::Empty { what: "group" }));
    }
    check_lengths(&[("time", data.n_rows()), ("group", group.len())])?;
    let surv = data.followup();
    let time = surv.stop();
    let status = surv.status();
    let rho = opts.rho;

    let mut rows: Vec<u32> = data.used_rows().collect();
    let mut codes: Vec<u32> = rows.iter().map(|&r| group[r as usize]).collect();
    codes.sort_unstable();
    codes.dedup();
    let k = codes.len();
    let dense = |row: u32| -> u32 {
        // The code is among the codes by construction, and there are no more
        // codes than rows, which the data builder holds to `u32`.
        let level = codes
            .binary_search(&group[row as usize])
            .expect("every row's group is among the groups");
        u32::try_from(level).expect("fewer groups than rows")
    };

    let stratum = data.stratum();
    let stratum_of = |row: u32| stratum.map_or(0, |s| s[row as usize]);
    rows.par_sort_unstable_by(|&a, &b| {
        stratum_of(a)
            .cmp(&stratum_of(b))
            .then(time[a as usize].total_cmp(&time[b as usize]))
            .then(a.cmp(&b))
    });
    let grp: Vec<u32> = rows.par_iter().map(|&r| dense(r)).collect();
    let varies = (1..rows.len())
        .any(|i| stratum_of(rows[i]) == stratum_of(rows[i - 1]) && grp[i] != grp[i - 1]);
    if !varies {
        return Err(Error::not_applicable(
            "group: constant within every stratum, so the test compares nothing; the \
             groups under test go in `group`, and the stratum column holds only the strata \
             of a stratified test",
        ));
    }

    let mut n = vec![0_usize; k];
    for &g in &grp {
        n[g as usize] += 1;
    }

    // Strata with rows used, as ranges of the sorted rows.
    let mut ranges: Vec<(u32, usize, usize)> = Vec::new();
    let mut begin = 0;
    for i in 1..=rows.len() {
        if i == rows.len() || stratum_of(rows[i]) != stratum_of(rows[begin]) {
            ranges.push((stratum_of(rows[begin]), begin, i));
            begin = i;
        }
    }
    let n_strata = ranges.len();

    let blocks: Vec<Block> = ranges
        .par_chunks(STRATA_PER_BLOCK)
        .map(|chunk| {
            let mut block = Block {
                variance: vec![0.0; k * k],
                observed: vec![0.0; chunk.len() * k],
                expected: vec![0.0; chunk.len() * k],
                event_times: 0,
            };
            let mut risk = vec![0.0; k];
            for (s, &(_, from, to)) in chunk.iter().enumerate() {
                let o = &mut block.observed[s * k..(s + 1) * k];
                let e = &mut block.expected[s * k..(s + 1) * k];
                block.event_times += one_stratum(
                    &rows[from..to],
                    &grp[from..to],
                    time,
                    status,
                    rho,
                    &mut risk,
                    o,
                    e,
                    &mut block.variance,
                );
            }
            block
        })
        .collect();

    let mut variance = vec![0.0; k * k];
    let mut observed_by_stratum = Vec::with_capacity(n_strata * k);
    let mut expected_by_stratum = Vec::with_capacity(n_strata * k);
    let mut n_event_times = 0;
    for block in &blocks {
        for (v, b) in variance.iter_mut().zip(&block.variance) {
            *v += b;
        }
        observed_by_stratum.extend_from_slice(&block.observed);
        expected_by_stratum.extend_from_slice(&block.expected);
        n_event_times += block.event_times;
    }
    let mut observed = vec![0.0; k];
    let mut expected = vec![0.0; k];
    for s in 0..n_strata {
        for g in 0..k {
            observed[g] += observed_by_stratum[s * k + g];
            expected[g] += expected_by_stratum[s * k + g];
        }
    }

    let strata = data.stratum_levels().map(|levels| {
        ranges
            .iter()
            .map(|&(level, _, _)| levels.code(level as usize).unwrap_or(level))
            .collect()
    });

    let difference: Vec<f64> = observed.iter().zip(&expected).map(|(o, e)| o - e).collect();
    let (statistic, rank) = quadratic_form(&variance, &difference, n_event_times);
    let df = (rank > 0).then_some(rank);
    #[expect(clippy::cast_precision_loss, reason = "a rank is a few groups")]
    let p_value = statistic.map(|x| chi_square_sf(x, rank as f64));

    Ok(Survdiff {
        groups: codes,
        n,
        observed,
        expected,
        covariance: crate::covariance::from_values(k, &variance)?,
        strata,
        n_strata: if data.stratum().is_some() {
            n_strata
        } else {
            1
        },
        observed_by_stratum,
        expected_by_stratum,
        statistic,
        df,
        p_value,
        n_event_times,
        n_rows: data.n_rows(),
        n_used: data.n_used(),
    })
}

/// The one-sample test of the observed events against the survival that a
/// reference population implies, as `survival::survdiff` with an offset.
///
/// `expected_survival` holds, for each row of the data (rows of weight 0
/// included), the probability that a subject of the reference population
/// survives to the row's time, in `(0, 1]`. The expected events are
/// `sum(-ln S)`. For `rho = 0` the variance is the same sum, and for other
/// `rho` it is `sum(1 - S^(2 rho)) / (2 rho)` with the observed-minus-expected
/// `sum(1/rho - (1/rho + status) S^rho)`. The statistic is the square of that
/// over the variance, on one degree of freedom. Strata and groups play no part.
///
/// # Errors
///
/// An input error as for [`fn@test`] where it applies, when the expected
/// survival is not as long as the data, or when a value of it is outside
/// `(0, 1]`, since a subject cannot have died under an expected survival of 0.
pub fn one_sample(
    data: &SurvData<'_>,
    expected_survival: &[f64],
    opts: &SurvdiffOptions,
) -> Result<OneSample> {
    let data = prepare(data, opts)?;
    if expected_survival.is_empty() {
        return Err(Error::from(InputError::Empty {
            what: "expected_survival",
        }));
    }
    check_lengths(&[
        ("time", data.n_rows()),
        ("expected_survival", expected_survival.len()),
    ])?;
    let status = data.followup().status();
    let rho = opts.rho;
    let mut observed = 0.0;
    let mut expected = 0.0;
    let mut num = 0.0;
    let mut variance = 0.0;
    for row in data.used_rows() {
        let s = expected_survival[row as usize];
        if !(s > 0.0 && s <= 1.0) {
            if !s.is_finite() {
                return Err(Error::from(InputError::NotFinite {
                    what: "expected_survival",
                    row: row as usize,
                    column: None,
                }));
            }
            return Err(Error::value(
                "the expected survival must be a probability in (0, 1]",
            ));
        }
        let d = f64::from(status[row as usize]);
        observed += d;
        expected -= s.ln();
        if rho == 0.0 {
            variance -= s.ln();
        } else {
            num += 1.0 / rho - (1.0 / rho + d) * s.powf(rho);
            variance += (1.0 - s.powf(2.0 * rho)) / (2.0 * rho);
        }
    }
    if rho == 0.0 {
        num = observed - variance;
    }
    let statistic = (variance > 0.0).then(|| num * num / variance);
    Ok(OneSample {
        observed,
        expected,
        variance,
        statistic,
        p_value: statistic.map(|x| chi_square_sf(x, 1.0)),
        n_rows: data.n_rows(),
        n_used: data.n_used(),
    })
}
