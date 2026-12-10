//! The engine forms of [`competing`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Fit the outcome model of the event and that of the competing event, with
/// their covariance clustered by person. `input.outcome` is the event and
/// `competing` the competing event of each row.
///
/// # Errors
///
/// An input error for `competing` of another length than the rows, a row
/// with both events, the errors of [`fit_msm`] for either model, and an
/// information matrix that cannot be inverted.
pub fn fit_msm_competing(input: &MsmInput<'_>, competing: &[bool]) -> Result<MsmCompeting> {
    let n = input.outcome.len();
    check_design("design", input.design, n)?;
    check_lengths(&[
        ("outcome", n),
        ("competing", competing.len()),
        ("weight", input.weight.len()),
        ("unit", input.unit.len()),
    ])?;
    if let Some(r) = (0..n).find(|&r| input.outcome[r] && competing[r]) {
        return Err(Error::inconsistent(format!(
            "row {r} has both the event and the competing event; give each row at most one"
        )));
    }
    let p = input.design.ncols();
    let rows: Vec<usize> = (0..n).filter(|&r| !competing[r]).collect();
    let design = Mat::from_fn(rows.len(), p, |i, j| input.design[(rows[i], j)]);
    let outcome: Vec<bool> = rows.iter().map(|&r| input.outcome[r]).collect();
    let weight: Vec<f64> = rows.iter().map(|&r| input.weight[r]).collect();
    let unit: Vec<u32> = rows.iter().map(|&r| input.unit[r]).collect();
    let event = fit_msm(
        MsmInput {
            design: design.as_ref(),
            outcome: &outcome,
            weight: &weight,
            unit: &unit,
        },
        FitPolicy::strict(),
    )?;
    let competing_fit = fit_msm(
        MsmInput {
            design: input.design,
            outcome: competing,
            weight: input.weight,
            unit: input.unit,
        },
        FitPolicy::strict(),
    )?;

    let clusters = Clusters::from_labels_first_seen(input.unit)?;
    let g = clusters.count();
    let of = clusters.of();
    let mut u = vec![0.0; g * p];
    let mut v = vec![0.0; g * p];
    let mut a = Mat::<f64>::zeros(p, p);
    let mut b = Mat::<f64>::zeros(p, p);
    let mut x = vec![0.0; p];
    for r in 0..n {
        for (j, xj) in x.iter_mut().enumerate() {
            *xj = input.design[(r, j)];
        }
        let w = input.weight[r];
        let c = of[r] as usize;
        let q = probability(&x, &competing_fit.coefficients);
        let d = f64::from(u8::from(competing[r]));
        add_score(&mut v[c * p..(c + 1) * p], &x, w * (d - q));
        add_information(&mut b, &x, w * q * (1.0 - q));
        if !competing[r] {
            let pr = probability(&x, &event.coefficients);
            let y = f64::from(u8::from(input.outcome[r]));
            add_score(&mut u[c * p..(c + 1) * p], &x, w * (y - pr));
            add_information(&mut a, &x, w * pr * (1.0 - pr));
        }
    }
    let meat = Mat::from_fn(p, p, |i, j| {
        epistat_stats::sum::compensated((0..g).map(|k| u[k * p + i] * v[k * p + j]))
    });
    let invert = |m: &Mat<f64>| {
        inverse(m.as_ref(), &Attempt::SYMMETRIC)
            .map(|s| s.x)
            .map_err(Error::from)
    };
    let a_inv = invert(&a)?;
    let b_inv = invert(&b)?;
    // The person-clustered factor `G / (G - 1)` of the outcome model's `Cr1`
    // covariance, which the cross-covariance shares.
    let factor = SandwichType::ClusterCount
        .factor(n, p, Some(g))
        .ok_or_else(|| Error::no_information("outcome model: at least two persons are needed"))?;
    let am = product(&a_inv, &meat);
    let cross = product(&am, &b_inv);
    let cross_covariance: Vec<f64> = (0..p * p).map(|k| cross[(k / p, k % p)] * factor).collect();
    let covariance = covariance::from_values(
        2 * p,
        &stacked_covariance(&event, &competing_fit, &cross_covariance)?,
    )?;
    Ok(MsmCompeting {
        event,
        competing: competing_fit,
        covariance,
    })
}

/// The cumulative incidence under one treatment from the two models of
/// [`fit_msm_competing`] for a population, given as for
/// [`cumulative_incidence`](crate::engine::weighting::trials::cumulative_incidence). Both models read the
/// same design.
///
/// The sums over rows are taken in the order of the rows, so the result does
/// not depend on the number of threads.
///
/// # Errors
///
/// An input error for no time, no row, models of different numbers of
/// coefficients, designs with another number of columns than the models or of
/// different numbers of rows, a covariance that is not $2p \times 2p$ or has an undefined
/// entry, and a design value that is not finite.
pub fn cumulative_incidence_competing(
    fit: &MsmCompeting,
    population: &Population<'_>,
) -> Result<CompetingIncidence> {
    let p = fit.event.coefficients.len();
    if fit.competing.coefficients.len() != p || fit.covariance.dim() != 2 * p {
        return Err(Error::mismatch(
            "the two models need the same number of coefficients, and the covariance 2p by 2p",
        ));
    }
    let (rows, times, design) = population.rows(p)?;
    if times == 0 {
        return Err(Error::no_information("designs: no times"));
    }
    if rows == 0 {
        return Err(Error::from(InputError::Empty { what: "designs" }));
    }
    // Sums over rows of F and its gradient (beta then gamma), and of the
    // incidence of D and its gradient, at each time.
    let k = 2 * p;
    let mut f_sum = vec![0.0; times];
    let mut f_grad = vec![0.0; times * k];
    let mut c_sum = vec![0.0; times];
    let mut c_grad = vec![0.0; times * k];
    let mut x = vec![0.0; p];
    // Per row: S, F, C and their gradients.
    let mut ds = vec![0.0; k];
    let mut df = vec![0.0; k];
    let mut dc = vec![0.0; k];
    let mut dp = vec![0.0; k];
    let mut dq = vec![0.0; k];
    for r in 0..rows {
        let (mut s, mut f, mut c) = (1.0, 0.0, 0.0);
        ds.fill(0.0);
        df.fill(0.0);
        dc.fill(0.0);
        for t in 0..times {
            design(r, t, &mut x);
            if x.iter().any(|v| !v.is_finite()) {
                return Err(Error::value(format!(
                    "design: a value of row {r} at time {t} is not finite"
                )));
            }
            let hp = probability(&x, &fit.event.coefficients);
            let hq = probability(&x, &fit.competing.coefficients);
            dp.fill(0.0);
            dq.fill(0.0);
            for j in 0..p {
                dp[j] = hp * (1.0 - hp) * x[j];
                dq[p + j] = hq * (1.0 - hq) * x[j];
            }
            // F += p (1 - q) S, C += q S, S *= (1 - p)(1 - q), with S the value
            // before the period on the right-hand sides.
            for j in 0..k {
                df[j] += dp[j] * (1.0 - hq) * s - hp * dq[j] * s + hp * (1.0 - hq) * ds[j];
                dc[j] += dq[j] * s + hq * ds[j];
            }
            f += hp * (1.0 - hq) * s;
            c += hq * s;
            for j in 0..k {
                ds[j] = ds[j] * (1.0 - hp) * (1.0 - hq)
                    - s * dp[j] * (1.0 - hq)
                    - s * (1.0 - hp) * dq[j];
            }
            s *= (1.0 - hp) * (1.0 - hq);
            f_sum[t] += f;
            c_sum[t] += c;
            for j in 0..k {
                f_grad[t * k + j] += df[j];
                c_grad[t * k + j] += dc[j];
            }
        }
    }
    let covariance = dense(&fit.covariance, "fit")?;
    let nf = rows as f64;
    let mut out = CompetingIncidence {
        risk: Vec::with_capacity(times),
        se: Vec::with_capacity(times),
        competing_risk: Vec::with_capacity(times),
        competing_se: Vec::with_capacity(times),
    };
    for t in 0..times {
        out.risk.push(f_sum[t] / nf);
        out.competing_risk.push(c_sum[t] / nf);
        let g: Vec<f64> = f_grad[t * k..(t + 1) * k].iter().map(|v| v / nf).collect();
        out.se
            .push(super::super::root(quadratic_form(&g, &covariance)));
        let g: Vec<f64> = c_grad[t * k..(t + 1) * k].iter().map(|v| v / nf).collect();
        out.competing_se
            .push(super::super::root(quadratic_form(&g, &covariance)));
    }
    Ok(out)
}
