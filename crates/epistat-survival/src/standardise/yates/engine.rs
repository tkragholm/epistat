//! The engine forms of [`yates`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The options of [`yates`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct YatesOptions {
    /// What the predictions are. `Identity`, `predict = "linear"`.
    pub link: InverseLink,
    /// The covariate vector subtracted from every row before the linear
    /// predictor is formed: the means of the covariates of a Cox fit, as
    /// `coxph` centres at, [`cox::reference_means`](crate::engine::cox::reference_means)
    /// with `Centring::Coxph`, or `None` for a model with an intercept.
    pub centre: Option<Vec<f64>>,
    /// The tests. `Global`, as `yates`.
    pub test: YatesTest,
}

/// Population marginal means of a model and the tests between them.
///
/// `coefficients` and `covariance` (row-major, `p` by `p`) are those of the
/// fit, `levels` the population for each level of the term.
///
/// # Errors
///
/// An input error for no levels, a covariance that is not `p` by `p`, finite
/// and symmetric, a coefficient that is not finite (an aliased column included),
/// a level whose design has another number of columns than `p`, a `centre` or
/// weights of the wrong length or not finite, weights that are negative or
/// sum to zero, a design value that is not finite, and a linear predictor at
/// which the inverse link is not finite.
pub fn yates(
    coefficients: &[f64],
    covariance: &[f64],
    levels: &[YatesLevel<'_>],
    opts: &YatesOptions,
) -> Result<Yates> {
    let p = coefficients.len();
    if levels.is_empty() {
        return Err(InputError::Empty { what: "levels" }.into());
    }
    if let Some(row) = coefficients.iter().position(|b| !b.is_finite()) {
        return Err(InputError::NotFinite {
            what: "coefficients",
            row,
            column: None,
        }
        .into());
    }
    if covariance.len() != p * p {
        return Err(InputError::Length {
            what: "covariance",
            expected: p * p,
            found: covariance.len(),
        }
        .into());
    }
    if let Some(at) = covariance.iter().position(|v| !v.is_finite()) {
        return Err(InputError::NotFinite {
            what: "covariance",
            row: at / p,
            column: Some(at % p),
        }
        .into());
    }
    for a in 0..p {
        for b in 0..a {
            let scale = covariance[a * p + a].abs().max(covariance[b * p + b].abs());
            if (covariance[a * p + b] - covariance[b * p + a]).abs()
                > f64::EPSILON.sqrt() * scale.max(f64::MIN_POSITIVE)
            {
                return Err(Error::value("covariance: must be symmetric"));
            }
        }
    }
    if let Some(c) = &opts.centre {
        if c.len() != p {
            return Err(InputError::Length {
                what: "centre",
                expected: p,
                found: c.len(),
            }
            .into());
        }
        if let Some(row) = c.iter().position(|v| !v.is_finite()) {
            return Err(InputError::NotFinite {
                what: "centre",
                row,
                column: None,
            }
            .into());
        }
    }
    let n_levels = levels.len();
    let mut estimate = Vec::with_capacity(n_levels);
    let mut gradient = vec![0.0; n_levels * p];
    for (l, level) in levels.iter().enumerate() {
        let (m, grad) = one_level(l, level, coefficients, opts)?;
        estimate.push(m);
        gradient[l * p..(l + 1) * p].copy_from_slice(&grad);
    }
    // G V G'
    let mut cov = vec![0.0; n_levels * n_levels];
    for a in 0..n_levels {
        for b in 0..n_levels {
            let mut total = 0.0;
            for i in 0..p {
                let mut inner = 0.0;
                for j in 0..p {
                    inner += covariance[i * p + j] * gradient[b * p + j];
                }
                total += gradient[a * p + i] * inner;
            }
            cov[a * n_levels + b] = total;
        }
    }
    let std_err = (0..n_levels)
        .map(|l| {
            Some(cov[l * n_levels + l])
                .filter(|v| *v >= 0.0)
                .map(f64::sqrt)
        })
        .collect();
    let tests = wald_tests(&estimate, &cov, opts.test)?;
    Ok(Yates {
        estimate,
        se: std_err,
        covariance: covariance::from_values(n_levels, &cov)?,
        tests,
    })
}

/// The Wald tests of the equality of estimates with covariance `cov`.
///
/// # Errors
///
/// An input error for fewer than two estimates (a pairwise or mean test needs
/// two), a covariance of the wrong size and a value that is not finite.
pub fn wald_tests(estimate: &[f64], cov: &[f64], kind: YatesTest) -> Result<Vec<WaldTest>> {
    let n = estimate.len();
    check::non_empty("estimate", n)?;
    if n < 2 {
        return Err(Error::no_information(
            "tests: at least two levels are needed",
        ));
    }
    if cov.len() != n * n {
        return Err(InputError::Length {
            what: "cov",
            expected: n * n,
            found: cov.len(),
        }
        .into());
    }
    if let Some(at) = cov.iter().position(|v| !v.is_finite()) {
        return Err(InputError::NotFinite {
            what: "cov",
            row: at / n,
            column: Some(at % n),
        }
        .into());
    }
    if let Some(row) = estimate.iter().position(|v| !v.is_finite()) {
        return Err(InputError::NotFinite {
            what: "estimate",
            row,
            column: None,
        }
        .into());
    }
    let mut contrasts: Vec<(String, Vec<f64>)> = Vec::new();
    match kind {
        YatesTest::Global => {
            let rows: Vec<Vec<f64>> = (0..n - 1)
                .map(|i| {
                    let mut row = vec![0.0; n];
                    row[i] = 1.0;
                    row[n - 1] = -1.0;
                    row
                })
                .collect();
            return Ok(vec![wald("global".to_string(), &rows, estimate, cov)]);
        }
        YatesTest::Pairwise => {
            for i in 0..n - 1 {
                for j in i + 1..n {
                    let mut row = vec![0.0; n];
                    row[i] = 1.0;
                    row[j] = -1.0;
                    contrasts.push((format!("{} vs {}", i + 1, j + 1), row));
                }
            }
            if contrasts.len() == 1 {
                contrasts[0].0 = "global".to_string();
            }
        }
        YatesTest::VersusMean => {
            let k = n as f64;
            for i in 0..n {
                let mut row = vec![-1.0 / k; n];
                row[i] = (k - 1.0) / k;
                contrasts.push((format!("{} vs mean", i + 1), row));
            }
        }
    }
    Ok(contrasts
        .into_iter()
        .map(|(label, row)| wald(label, &[row], estimate, cov))
        .collect())
}
