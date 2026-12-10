//! The engine forms of [`rmst`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;
use epistat_kernels::math;

/// The three regressions of `rmst2` with `covariates`.
///
/// # Errors
///
/// As [`rmst2_regression`].
pub fn rmst2_adjusted(
    data: &SurvData<'_>,
    arm: &[u32],
    covariates: Option<MatRef<'_, f64>>,
    opts: &Rmst,
) -> Result<AdjustedRmst> {
    Ok(AdjustedRmst {
        difference: rmst2_regression(data, arm, covariates, RmstEffect::Difference, opts)?,
        ratio: rmst2_regression(data, arm, covariates, RmstEffect::Ratio, opts)?,
        loss_ratio: rmst2_regression(data, arm, covariates, RmstEffect::LossRatio, opts)?,
    })
}

/// The regression of the restricted mean on the arm and `covariates`, by
/// inverse probability of censoring weighting, as `survRM2::rmst2` with
/// `covariates`.
///
/// `arm` holds one code per row and has two levels, the one with the smaller
/// code being 0. `covariates` has one row per row of the data and is
/// given without an intercept. The horizon, the tie rule and the confidence
/// level are those of [`Rmst`]. The weighted fit uses `glm.control`'s
/// defaults, $10^{-8}$ and 25 iterations, as `rmst2` does. See the [module
/// documentation](crate::rmst) for the equations and the covariance.
///
/// # Errors
///
/// An input error as for [`Rmst::fit_data`], and when the data have case weights or
/// delayed entry, `covariates` has the wrong number of rows or a value that is
/// not finite, the design is rank deficient, or the fit does not converge.
pub fn rmst2_regression(
    data: &SurvData<'_>,
    arm: &[u32],
    covariates: Option<MatRef<'_, f64>>,
    effect: RmstEffect,
    opts: &Rmst,
) -> Result<RmstRegression> {
    let data = &with_arm(data, arm)?;
    if data.weight().is_some() {
        return Err(Error::not_applicable(
            "the regression of the restricted mean takes no case weights",
        ));
    }
    if data.followup().start().is_some() {
        return Err(Error::not_applicable(
            "the regression of the restricted mean takes no delayed entry",
        ));
    }
    let n = data.n_rows();
    let q = covariates.map_or(0, |c| c.ncols());
    if let Some(c) = covariates {
        if c.nrows() != n {
            return Err(InputError::Length {
                what: "covariates",
                expected: n,
                found: c.nrows(),
            }
            .into());
        }
        refuse_non_finite_matrix(c, "covariates")?;
    }
    let (_, _, tau, tau_largest) = horizon(data, opts)?;
    let data = data.clone().with_timefix(*opts.get_timefix())?;
    let surv = data.followup();
    let arm_of = data
        .stratum()
        .ok_or_else(|| Error::missing("rmst2 needs an arm"))?;
    let p = 2 + q;
    let x = Mat::from_fn(n, p, |i, j| match j {
        0 => 1.0,
        1 => f64::from(arm_of[i]),
        _ => covariates.map_or(0.0, |c| c[(i, j - 2)]),
    });
    let y: Vec<f64> = surv.stop().iter().map(|&t| t.min(tau)).collect();
    let d: Vec<bool> = (0..n)
        .map(|i| surv.status()[i] != 0 || y[i] >= tau)
        .collect();

    // The weight of each subject, from the Kaplan-Meier curve of the censoring
    // of its own arm.
    let mut weight = vec![0.0f64; n];
    let mut order: Vec<Vec<usize>> = vec![Vec::new(), Vec::new()];
    for i in 0..n {
        order[arm_of[i] as usize].push(i);
    }
    for rows in &mut order {
        rows.sort_by(|&a, &b| y[a].total_cmp(&y[b]).then(a.cmp(&b)));
        let time: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
        let censored: Vec<bool> = rows.iter().map(|&i| !d[i]).collect();
        let unit = vec![1.0; rows.len()];
        let g = CensoringKm::new(&time, &censored, &unit, false);
        for &i in rows.iter() {
            if d[i] {
                weight[i] = 1.0 / g.at(y[i]);
            }
        }
    }

    let (response, family, link) = match effect {
        RmstEffect::Difference => (y.clone(), Family::Gaussian, Link::Identity),
        RmstEffect::Ratio => (y.clone(), Family::Poisson, Link::Log),
        RmstEffect::LossRatio => (
            y.iter().map(|v| tau - v).collect(),
            Family::Poisson,
            Link::Log,
        ),
    };
    let fit = crate::logistic::accept_all(Glm::new(family, link))
        .fit_data(&crate::logistic::data(
            x.as_ref(),
            &response,
            Some(&weight),
            None,
            None,
        )?)
        .map_err(Error::model("the regression"))?;
    let beta = fit.full_rank().map_err(Error::model("the regression"))?;
    let iterations = epistat_core::Fitted::diagnostics(&fit)
        .convergence()
        .map_or(0, |c| c.iterations);
    let log_link = link == Link::Log;
    let mean: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..p).map(|j| x[(i, j)] * beta[j]).sum();
            if log_link { math::exp(eta) } else { eta }
        })
        .collect();
    let score = Mat::from_fn(n, p, |i, j| weight[i] * x[(i, j)] * (response[i] - mean[i]));

    // The score with the effect of estimating the censoring distribution.
    let mut kappa = Mat::<f64>::zeros(n, p);
    for rows in &order {
        let m = rows.len();
        let mut suffix = Mat::<f64>::zeros(m + 1, p);
        for k in (0..m).rev() {
            for j in 0..p {
                suffix[(k, j)] = suffix[(k + 1, j)] + score[(rows[k], j)];
            }
        }
        let mut start = vec![0usize; m];
        let mut last = vec![0usize; m];
        let mut k = 0;
        while k < m {
            let mut end = k;
            while end < m && y[rows[end]].total_cmp(&y[rows[k]]).is_eq() {
                end += 1;
            }
            for t in k..end {
                start[t] = k;
                last[t] = end - 1;
            }
            k = end;
        }
        let mut cumulative = Mat::<f64>::zeros(m, p);
        for k in 0..m {
            let at_risk = (m - start[k]) as f64;
            for j in 0..p {
                let own = if d[rows[k]] {
                    0.0
                } else {
                    suffix[(start[k], j)] / at_risk / at_risk
                };
                cumulative[(k, j)] = if k == 0 { 0.0 } else { cumulative[(k - 1, j)] } + own;
            }
        }
        for k in 0..m {
            let at_risk = (m - start[k]) as f64;
            for j in 0..p {
                let second = if d[rows[k]] {
                    0.0
                } else {
                    suffix[(start[k], j)] / at_risk
                };
                kappa[(rows[k], j)] = score[(rows[k], j)] + second - cumulative[(last[k], j)];
            }
        }
    }
    let ones = vec![1.0f64; n];
    let gamma = weighted_gram(kappa.as_ref(), &ones)?;
    let a_weight: Vec<f64> = if log_link { mean.clone() } else { ones };
    let a = weighted_gram(x.as_ref(), &a_weight)?;
    let covariance = sandwich(a.as_ref(), gamma.as_ref(), &Attempt::SYMMETRIC)?;
    // A negative variance leaves the standard error and all that follows
    // from it undefined, and so does a standard error of zero for the test.
    let std_err: Vec<Option<f64>> = (0..p)
        .map(|j| {
            Some(covariance[(j, j)])
                .filter(|v| *v >= 0.0)
                .map(f64::sqrt)
        })
        .collect();
    let z_value = epistat_stats::dist::normal::quantile(opts.get_level().upper_probability());
    let z: Vec<Option<f64>> = (0..p)
        .map(|j| std_err[j].map(|se| beta[j] / se).filter(|v| !v.is_nan()))
        .collect();
    let p_value: Vec<Option<f64>> = z
        .iter()
        .map(|v| v.map(epistat_stats::dist::normal::two_sided_p))
        .collect();
    let scale = |v: f64| if log_link { math::exp(v) } else { v };
    Ok(RmstRegression {
        effect,
        tau,
        tau_largest,
        lower: (0..p)
            .map(|j| std_err[j].map(|se| scale(beta[j] - z_value * se)))
            .collect(),
        upper: (0..p)
            .map(|j| std_err[j].map(|se| scale(beta[j] + z_value * se)))
            .collect(),
        ratio: log_link.then(|| beta.iter().map(|b| math::exp(*b)).collect()),
        covariance: covariance::from_values(
            p,
            &(0..p)
                .flat_map(|i| (0..p).map(move |j| (i, j)))
                .map(|(i, j)| covariance[(i, j)])
                .collect::<Vec<_>>(),
        )?,
        coefficients: beta,
        se: std_err,
        z,
        p_value,
        level: *opts.get_level(),
        n_used: data.n_used(),
        n_rows: n,
        diagnostics: epistat_core::Diagnostics::default().with_convergence(true, iterations),
    })
}
