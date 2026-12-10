//! The engine forms of [`tt`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`fit_tt`] takes besides the data, the design and the transforms.
#[derive(Debug, Clone)]
pub struct TtOptions {
    /// The options of the fit of the expansion. `cox.timefix` is applied to
    /// the data before the expansion, and the expansion is not fixed again.
    pub cox: Cox,
    /// The largest number of rows of the expansion to build. `None` sets no
    /// limit but the `u32` row count and the memory of the machine, which
    /// the function cannot check. There is no principled default.
    pub max_expanded_rows: Option<usize>,
}

/// Fit a Cox model in which some covariates are functions of time, as
/// `coxph` with `tt`.
///
/// `x` has one row per row of `data`, and `transforms` names the columns that
/// are replaced by their transform at each event time. See the module
/// documentation for the expansion, its size and the options. When the data
/// have no event there is no expansion and the fit is that of `x` as given,
/// with `n_expanded` 0.
///
/// # Errors
///
/// An input error when `x` has no column, has a number of rows other than
/// `data`, or holds a value that is not finite, when `transforms` is empty,
/// names a column that does not exist or names one twice, when a transform
/// gives a value that is not finite, when the expansion would have more rows
/// than `max_expanded_rows` or than a `u32` addresses, when `opts.cox.offset`
/// has another length than `data`, and for every reason that [`Cox::fit`](crate::cox::Cox::fit) refuses.
pub fn fit_tt(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    transforms: &[TtColumn<'_>],
    opts: &TtOptions,
) -> Result<CoxTtFit> {
    check_lengths(&[("data", data.n_rows()), ("x", x.nrows())])?;
    if x.ncols() == 0 {
        return Err(Error::missing("x has no columns"));
    }
    if transforms.is_empty() {
        return Err(InputError::Empty { what: "transforms" }.into());
    }
    let mut seen = vec![false; x.ncols()];
    for t in transforms {
        match seen.get_mut(t.column) {
            None => {
                return Err(Error::out_of_range(format!(
                    "transforms: column {} is outside the {} columns of x",
                    t.column,
                    x.ncols()
                )));
            }
            Some(flag) if *flag => {
                return Err(Error::inconsistent(format!(
                    "transforms: column {} is named twice",
                    t.column
                )));
            }
            Some(flag) => *flag = true,
        }
    }
    refuse_non_finite_matrix(x, "x")?;
    let data = data.clone().with_timefix(*opts.cox.get_timefix())?;
    let surv = data.followup();
    let code = match (opts.cox.get_cause().copied(), surv.n_codes()) {
        (None, 1) => 1,
        (Some(code), _) => code,
        (None, _) => {
            return Err(Error::missing(
                "cause: the status has several codes, so the event code is required",
            ));
        }
    };
    let is_event: Vec<bool> = data.cause(code)?.iter().collect();
    let stop = surv.stop();
    let start = surv.start();
    let stratum = data.stratum();

    // The weighted rows by stratum, then by exit time. The row number settles
    // equal keys, so the order does not depend on the sort.
    let mut order: Vec<u32> = data.used_rows().collect();
    order.sort_unstable_by(|&a, &b| {
        let (a, b) = (a as usize, b as usize);
        let by_stratum = stratum.map_or(Ordering::Equal, |s| s[a].cmp(&s[b]));
        by_stratum.then(stop[a].total_cmp(&stop[b])).then(a.cmp(&b))
    });

    let mut plans: Vec<Plan> = Vec::new();
    let mut lo = 0;
    while lo < order.len() {
        let key = |i: usize| stratum.map_or(0, |s| s[order[i] as usize]);
        let mut hi = lo + 1;
        while hi < order.len() && key(hi) == key(lo) {
            hi += 1;
        }
        let stops: Vec<f64> = order[lo..hi].iter().map(|&r| stop[r as usize]).collect();
        let starts: Option<Vec<f64>> = start.map(|a| {
            let mut v: Vec<f64> = order[lo..hi].iter().map(|&r| a[r as usize]).collect();
            v.sort_unstable_by(f64::total_cmp);
            v
        });
        let mut previous: Option<f64> = None;
        for (k, &row) in order[lo..hi].iter().enumerate() {
            let t = stop[row as usize];
            if !is_event[row as usize] || previous.is_some_and(|p| p.total_cmp(&t).is_eq()) {
                continue;
            }
            previous = Some(t);
            let first = stops.partition_point(|&s| s.total_cmp(&t).is_lt());
            debug_assert!(first <= k);
            let mut size = stops.len() - first;
            if let Some(starts) = &starts {
                size -= starts.len() - starts.partition_point(|&a| a.total_cmp(&t).is_lt());
            }
            plans.push(Plan {
                first: lo + first,
                end: hi,
                time: t,
                size,
            });
        }
        lo = hi;
    }

    let total: usize = plans.iter().map(|p| p.size).sum();
    if let Some(limit) = opts.max_expanded_rows.filter(|&limit| total > limit) {
        return Err(Error::options(format!(
            "the expansion has {total} rows, more than max_expanded_rows = {limit}"
        )));
    }
    check_row_count(total)?;
    if total == 0 {
        let fit = fit(&data, x, &opts.cox)?;
        return Ok(CoxTtFit {
            fit,
            n_expanded: 0,
            n_risk_sets: 0,
        });
    }

    // The source row of every row of the expansion.
    let mut source: Vec<u32> = Vec::with_capacity(total);
    let mut time: Vec<f64> = Vec::with_capacity(total);
    let mut stratum_e: Vec<u32> = Vec::with_capacity(total);
    for (id, plan) in plans.iter().enumerate() {
        for &row in &order[plan.first..plan.end] {
            if start.is_some_and(|a| a[row as usize].total_cmp(&plan.time).is_ge()) {
                continue;
            }
            source.push(row);
            time.push(plan.time);
            stratum_e.push(id as u32);
        }
    }
    drop(order);
    debug_assert_eq!(source.len(), total);

    let status: Vec<i32> = source
        .iter()
        .zip(&time)
        .map(|(&row, t)| {
            i32::from(is_event[row as usize] && stop[row as usize].total_cmp(t).is_eq())
        })
        .collect();

    let mut design = Mat::<f64>::zeros(total, x.ncols());
    for j in 0..x.ncols() {
        match transforms.iter().find(|t| t.column == j) {
            None => {
                for (k, &row) in source.iter().enumerate() {
                    design[(k, j)] = x[(row as usize, j)];
                }
            }
            Some(t) => {
                transform_column(
                    &mut design,
                    j,
                    t.transform,
                    x,
                    &source,
                    &time,
                    &plans,
                    data.weight(),
                );
                if let Some(k) = (0..total).find(|&k| !design[(k, j)].is_finite()) {
                    return Err(Error::value(format!(
                        "transforms: column {j} is not finite at time {}",
                        time[k]
                    )));
                }
            }
        }
    }

    let mut builder = SurvBuf::builder(time, status).strata(stratum_e);
    if let Some(w) = data.weight() {
        builder = builder.weights(source.iter().map(|&r| w[r as usize]).collect());
    }
    if let Some(c) = data.cluster() {
        builder = builder.cluster(source.iter().map(|&r| c[r as usize]).collect());
    }
    if let Some(o) = data.offset() {
        builder = builder.offset(source.iter().map(|&r| o[r as usize]).collect());
    }
    let expanded = builder.build()?;
    drop(source);
    let options = (opts.cox.clone()).timefix(TimeFix::Exact).with_cause(None);
    let mut result = fit(&expanded.as_data(), design.as_ref(), &options)?;
    result.n_rows = data.n_rows();
    result.n_used = data.n_used();
    Ok(CoxTtFit {
        fit: result,
        n_expanded: total,
        n_risk_sets: plans.len(),
    })
}
