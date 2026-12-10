//! The engine forms of [`zph`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`zph`] takes besides the data, the design and the fit.
#[derive(Debug, Clone, PartialEq)]
pub struct ZphOptions {
    /// The options of the fit, which must be those it was made with.
    pub cox: Cox,
    /// The transform of time. `Km`, as in `cox.zph`.
    pub transform: ZphTransform,
    /// The terms, each a set of columns of the design. `None` makes one term of
    /// each column. A column may be in one term only.
    pub groups: Option<Vec<Vec<usize>>>,
    /// Test a term of several columns as its one linear predictor, `singledf`
    /// of `cox.zph`.
    pub singledf: bool,
}

/// The test of proportional hazards of a Cox fit, as `cox.zph`.
///
/// `data`, `x` and `opts.cox` are those the fit was made with, and `fit` is its
/// result, which is checked against the record the fit keeps of them. See the
/// module documentation for the test, the transforms and the scaled residuals.
///
/// # Errors
///
/// An input error when `data`, `x` or the ties, tie rule or cause of
/// `opts.cox` are not those of the fit, for a Fine-Gray fit, for the invalid
/// input of [`Cox::fit`](crate::cox::Cox::fit), for a fit
/// without a coefficient or without an event, for ties other than Breslow and
/// Efron, for `groups` that name a column outside the design, name a column
/// twice or hold an empty term, for the `Log` transform with an event time that
/// is not positive, and for coefficients at which a risk score or the
/// denominator of a term of the partial likelihood is not finite and positive.
pub fn zph(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    fit: &CoxModelFit,
    opts: &ZphOptions,
) -> Result<CoxZph> {
    fit.check_input(data, x, Some(&opts.cox))?;
    let columns = x.ncols();
    check_lengths(&[
        ("x columns", columns),
        ("fit coefficients", fit.coefficients.len()),
    ])?;
    if fit.n_used != data.n_used() {
        return Err(Error::fit(
            "fit: the number of rows used differs from the data's, so it is not a fit of these data",
        ));
    }
    let prep = prepare(data, x, &opts.cox, &fit.coefficients)?;
    if prep.n_events == 0 {
        return Err(Error::no_information("the data have no event"));
    }
    let p = prep.p;
    let (terms, term_columns) = terms_of(opts.groups.as_deref(), &prep.keep, columns)?;
    let nterm = terms.len();
    let coefficient: Vec<f64> = prep
        .keep
        .iter()
        .map(|&j| fit.coefficients[j].unwrap_or(0.0))
        .collect();

    // The transformed times.
    let transformer = Transformer::new(opts.transform, &prep);
    if opts.transform == ZphTransform::Log
        && prep
            .strata
            .iter()
            .any(|s| s.event_times.iter().any(|&t| t <= 0.0))
    {
        return Err(Error::value(
            "transform: the log of a time that is not positive is not defined",
        ));
    }
    let mut event_values = Vec::with_capacity(prep.n_events);
    for s in &prep.strata {
        for (&t, &e) in s.stop.iter().zip(&s.is_event) {
            if e {
                event_values.push(transformer.at(t));
            }
        }
    }
    let centre = compensated(event_values.iter().copied()) / prep.n_events as f64;

    // The score and information of the extended model at the null.
    let mut u = vec![0.0f64; p];
    let mut q = [
        vec![0.0f64; p * p],
        vec![0.0f64; p * p],
        vec![0.0f64; p * p],
    ];
    let mut active = Vec::new();
    let mut sums = Sums::new(p, true);
    let mut mean = vec![0.0f64; p];
    let mut d1 = vec![0.0f64; p];
    let mut quotient = vec![0.0f64; p];
    for stratum in &prep.strata {
        let mut failed = false;
        stratum.sweep(p, &mut active, &mut sums, |position, at| {
            let g = transformer.at(stratum.event_times[position]) - centre;
            if stratum
                .at_time(position, at, prep.efron, &mut mean)
                .is_none()
            {
                failed = true;
                return;
            }
            let range = stratum.dying_offset[position]..stratum.dying_offset[position + 1];
            let deadwt: f64 = stratum.dying[range.clone()]
                .iter()
                .map(|&k| stratum.weight[k as usize])
                .sum();
            for a in 0..p {
                let observed: f64 = stratum.dying[range.clone()]
                    .iter()
                    .map(|&k| stratum.weight[k as usize] * stratum.x[k as usize * p + a])
                    .sum();
                u[a] += g * (observed - deadwt * mean[a]);
            }
            for (weight, fraction) in stratum.terms(position, prep.efron) {
                let d0 = at.risk.m0 - fraction * at.dying.m0;
                for (a, d) in d1.iter_mut().enumerate() {
                    *d = at.risk.m1[a] - fraction * at.dying.m1[a];
                }
                moments::quotients(&d1, d0, &mut quotient);
                for a in 0..p {
                    for b in 0..=a {
                        let d2 = at.risk.m2[a * p + b] - fraction * at.dying.m2[a * p + b];
                        let v = weight * (d2 / d0 - quotient[a] * quotient[b]);
                        q[0][a * p + b] += v;
                        q[1][a * p + b] += g * v;
                        q[2][a * p + b] += g * g * v;
                    }
                }
            }
        });
        if failed {
            return Err(Error::undefined(
                "risk score",
                "the risk score or the denominator of a partial-likelihood term is not finite and positive at the coefficients",
            ));
        }
    }
    for block in &mut q {
        for a in 0..p {
            for b in 0..a {
                block[b * p + a] = block[a * p + b];
            }
        }
    }

    // The information of the extended model over the x columns and the g
    // columns `cols`, and the score, which is zero on the x columns.
    let extended = |cols: &[usize]| -> (Vec<f64>, Vec<f64>) {
        let m = p + cols.len();
        let mut a = vec![0.0f64; m * m];
        for r in 0..m {
            for c in 0..m {
                a[r * m + c] = match (r < p, c < p) {
                    (true, true) => q[0][r * p + c],
                    (true, false) => q[1][r * p + cols[c - p]],
                    (false, true) => q[1][cols[r - p] * p + c],
                    (false, false) => q[2][cols[r - p] * p + cols[c - p]],
                };
            }
        }
        let mut score = vec![0.0f64; m];
        for (k, &j) in cols.iter().enumerate() {
            score[p + k] = u[j];
        }
        (a, score)
    };
    let quadratic = |cols: &[usize]| -> Option<f64> {
        let (a, score) = extended(cols);
        let factor = Factor::new(&a, p + cols.len())?;
        let mut solved = score.clone();
        factor.solve(&mut solved);
        Some(score.iter().zip(&solved).map(|(s, z)| s * z).sum())
    };
    let tests: Vec<Option<Test>> = terms
        .iter()
        .map(|cols| {
            if opts.singledf && cols.len() > 1 {
                let (a, _) = extended(cols);
                let m = p + cols.len();
                let factor = Factor::new(&a, m)?;
                // The block of the inverse on the added columns.
                let mut block = vec![0.0f64; cols.len() * cols.len()];
                for c in 0..cols.len() {
                    let mut e = vec![0.0f64; m];
                    e[p + c] = 1.0;
                    factor.solve(&mut e);
                    for r in 0..cols.len() {
                        block[r * cols.len() + c] = e[p + r];
                    }
                }
                let t1: f64 = cols.iter().map(|&j| coefficient[j] * u[j]).sum();
                let mut quad = 0.0f64;
                for r in 0..cols.len() {
                    for c in 0..cols.len() {
                        quad +=
                            coefficient[cols[r]] * block[r * cols.len() + c] * coefficient[cols[c]];
                    }
                }
                chi_square_test(t1 * t1 * quad, 1)
            } else {
                chi_square_test(quadratic(cols)?, cols.len())
            }
        })
        .collect();
    let all: Vec<usize> = (0..p).collect();
    let global = quadratic(&all).and_then(|s| chi_square_test(s, p));

    // Scaled residuals.
    let rows = schoenfeld_rows(&prep)?;
    let events = rows.time.len();
    // The events a column was used for, by stratum: the number of events of the
    // stratum when the column varies in it, else 0.
    let mut used: Vec<Vec<usize>> = prep
        .strata
        .iter()
        .map(|s| {
            let n = s.is_event.iter().filter(|&&e| e).count();
            s.varies.iter().map(|&v| if v { n } else { 0 }).collect()
        })
        .collect();
    for cols in &terms {
        if cols.len() > 1 && used.iter().any(|row| cols.iter().any(|&j| row[j] == 0)) {
            for row in &mut used {
                let top = cols.iter().map(|&j| row[j]).max().unwrap_or(0);
                for &j in cols {
                    row[j] = top;
                }
            }
        }
    }
    let mut vmean = vec![0.0f64; p * p];
    for a in 0..p {
        for b in 0..p {
            let weight: usize = used.iter().map(|row| row[a].min(row[b])).sum();
            vmean[a * p + b] = q[0][a * p + b] / if weight == 0 { 1.0 } else { weight as f64 };
        }
    }
    // The residuals and the information collapsed to the terms. A term of one
    // column has the column itself, and a term of several the linear predictor
    // with the coefficients as weights.
    let weights: Vec<Vec<(usize, f64)>> = terms
        .iter()
        .map(|cols| {
            cols.iter()
                .map(|&j| (j, if cols.len() == 1 { 1.0 } else { coefficient[j] }))
                .collect()
        })
        .collect();
    let sres: Vec<Vec<f64>> = weights
        .iter()
        .map(|term| {
            (0..events)
                .map(|e| term.iter().map(|&(j, w)| rows.values[j][e] * w).sum())
                .collect()
        })
        .collect();
    let mut vterm = vec![0.0f64; nterm * nterm];
    for (i, ti) in weights.iter().enumerate() {
        for (k, tk) in weights.iter().enumerate() {
            let mut total = 0.0f64;
            for &(a, wa) in ti {
                for &(b, wb) in tk {
                    total += wa * vmean[a * p + b] * wb;
                }
            }
            vterm[i * nterm + k] = total;
        }
    }
    let used_terms: Vec<Vec<usize>> = used
        .iter()
        .map(|row| terms.iter().map(|cols| row[cols[0]]).collect())
        .collect();
    let mut y: Vec<Vec<Option<f64>>> = vec![vec![None; events]; nterm];
    let mut start = 0usize;
    for (s, stratum) in prep.strata.iter().enumerate() {
        let n_stratum = rows.stratum[start..]
            .iter()
            .take_while(|&&c| c == stratum.code)
            .count();
        let k: Vec<usize> = (0..nterm).filter(|&i| used_terms[s][i] > 0).collect();
        if !k.is_empty() && n_stratum > 0 {
            let m = k.len();
            let sub: Vec<f64> = (0..m * m)
                .map(|c| vterm[k[c / m] * nterm + k[c % m]])
                .collect();
            if let Some(factor) = Factor::new(&sub, m) {
                for e in start..start + n_stratum {
                    let mut b: Vec<f64> = k.iter().map(|&i| sres[i][e]).collect();
                    factor.solve(&mut b);
                    for (&i, v) in k.iter().zip(b) {
                        let shift = if terms[i].len() == 1 {
                            coefficient[terms[i][0]]
                        } else {
                            1.0
                        };
                        y[i][e] = Some(v + shift);
                    }
                }
            }
        }
        start += n_stratum;
    }
    let mut variance = vec![None; nterm * nterm];
    if nterm > 0
        && let Some(factor) = Factor::new(&vterm, nterm)
    {
        for c in 0..nterm {
            let mut e = vec![0.0f64; nterm];
            e[c] = 1.0;
            factor.solve(&mut e);
            for r in 0..nterm {
                variance[r * nterm + c] = Some(e[r]);
            }
        }
    }

    let x_values: Vec<f64> = rows.time.iter().map(|&t| transformer.at(t)).collect();
    let stratum = data.stratum_levels().map_or_else(Vec::new, |levels| {
        rows.stratum
            .iter()
            .map(|&s| levels.code(s as usize).unwrap_or(s))
            .collect()
    });
    Ok(CoxZph {
        transform: opts.transform,
        terms: term_columns,
        tests,
        global,
        time: rows.time,
        x: x_values,
        rows: rows.row,
        stratum,
        y,
        covariance: crate::covariance::from_options(nterm, variance)?,
        n_rows: prep.n_rows,
        n_used: prep.n_used,
    })
}
