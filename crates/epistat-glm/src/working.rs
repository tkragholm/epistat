//! The values of IRLS at a block of rows' linear predictors, in one pass.
//!
//! At each set of coefficients a fit needs, for every row, the mean and the
//! slope $\mu^{\prime}(\eta)$, the deviance term, whether the mean is valid,
//! and the working weight $W$ and product $W z$ that the next normal equations
//! use.
//! [`rows_at`] forms all of them in one pass over a block of rows, with the
//! family and the link matched once per block rather than once per row, so
//! [`Glm::fit`](crate::Glm::fit) and [`Glm::fit_rows`](crate::Glm::fit_rows)
//! read each row's inputs once. Each value is computed from its row's inputs
//! alone, by the operations of the family and the link, so it does not depend
//! on how the rows are split into blocks. The exponentials of the link and the
//! logarithms of the deviance are formed a run of rows at a time by the vector
//! forms of `epistat_kernels::math`, which give the bits of the forms of one value
//! that [`Link`] and [`Family`] use.

use epistat_kernels::math;
use rayon::prelude::*;

use crate::columns::rows::CHUNK;
use crate::{Family, Link};

/// The inputs of a block of rows: the linear predictor, the response, the
/// prior weights (1 when `None`) and the offset (0 when `None`).
#[derive(Clone, Copy)]
pub(crate) struct Inputs<'a> {
    pub eta: &'a [f64],
    pub y: &'a [f64],
    pub weight: Option<&'a [f64]>,
    pub offset: Option<&'a [f64]>,
}

/// Where the values of a block of rows go, one entry per row. `terms` is
/// left out when the deviance is not wanted.
pub(crate) struct Outputs<'a> {
    pub mu: &'a mut [f64],
    pub terms: Option<&'a mut [f64]>,
    pub w2: &'a mut [f64],
    pub wz: &'a mut [f64],
}

/// What a block of rows gives beyond its values per row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Summary {
    /// Whether every mean of the block is valid for the family.
    pub valid: bool,
    /// The first row of the block, counted from its start, whose working
    /// weight is negative or not finite.
    pub bad: Option<usize>,
}

impl Summary {
    /// The summary of two consecutive blocks, `later` starting `offset` rows
    /// after the start of `self`.
    pub(crate) fn then(self, later: Self, offset: usize) -> Self {
        Self {
            valid: self.valid && later.valid,
            bad: self.bad.or(later.bad.map(|row| row + offset)),
        }
    }
}

/// The mean, the deviance term, the working weight
/// $W = w \mu^{\prime}(\eta)^2 / V(\mu)$ and the product $W z$ with the working
/// response $z = \eta - o + (y - \mu) / \mu^{\prime}(\eta)$ of every row of a
/// block, with $W = W z = 0$ for a row whose prior weight is not positive or
/// whose slope is 0.
pub(crate) fn rows_at(family: Family, link: Link, inputs: Inputs<'_>, out: Outputs<'_>) -> Summary {
    // The common pairs get a loop of their own, in which the family's and the
    // link's operations are fixed.
    match (family, link) {
        (Family::Binomial, Link::Logit) => pass(Family::Binomial, Link::Logit, inputs, out),
        (Family::QuasiBinomial, Link::Logit) => {
            pass(Family::QuasiBinomial, Link::Logit, inputs, out)
        }
        (Family::Poisson, Link::Log) => pass(Family::Poisson, Link::Log, inputs, out),
        (Family::QuasiPoisson, Link::Log) => pass(Family::QuasiPoisson, Link::Log, inputs, out),
        (Family::Gaussian, Link::Identity) => pass(Family::Gaussian, Link::Identity, inputs, out),
        (Family::Gamma, Link::Log) => pass(Family::Gamma, Link::Log, inputs, out),
        _ => pass(family, link, inputs, out),
    }
}

/// [`rows_at`] over vectors with one value per row, with the deviance terms,
/// in chunks of [`CHUNK`] rows that run in parallel when there are several,
/// one after another inside `epistat_linalg::serial::run`.
pub(crate) fn every_row_at(
    family: Family,
    link: Link,
    inputs: Inputs<'_>,
    mu: &mut [f64],
    terms: &mut [f64],
    w2: &mut [f64],
    wz: &mut [f64],
) -> Summary {
    let n = mu.len();
    let chunk = |at: usize, mu: &mut [f64], terms: &mut [f64], w2: &mut [f64], wz: &mut [f64]| {
        let rows = at..at + mu.len();
        let inputs = Inputs {
            eta: &inputs.eta[rows.clone()],
            y: &inputs.y[rows.clone()],
            weight: inputs.weight.map(|w| &w[rows.clone()]),
            offset: inputs.offset.map(|o| &o[rows]),
        };
        let out = Outputs {
            mu,
            terms: Some(terms),
            w2,
            wz,
        };
        rows_at(family, link, inputs, out)
    };
    if n <= CHUNK {
        return chunk(0, mu, terms, w2, wz);
    }
    let summaries: Vec<Summary> = if crate::columns::rows::serial() {
        mu.chunks_mut(CHUNK)
            .zip(terms.chunks_mut(CHUNK))
            .zip(w2.chunks_mut(CHUNK))
            .zip(wz.chunks_mut(CHUNK))
            .enumerate()
            .map(|(c, (((mu, terms), w2), wz))| chunk(c * CHUNK, mu, terms, w2, wz))
            .collect()
    } else {
        mu.par_chunks_mut(CHUNK)
            .zip(terms.par_chunks_mut(CHUNK))
            .zip(w2.par_chunks_mut(CHUNK))
            .zip(wz.par_chunks_mut(CHUNK))
            .enumerate()
            .map(|(c, (((mu, terms), w2), wz))| chunk(c * CHUNK, mu, terms, w2, wz))
            .collect()
    };
    summaries.into_iter().enumerate().fold(
        Summary {
            valid: true,
            bad: None,
        },
        |all, (c, part)| all.then(part, c * CHUNK),
    )
}

/// The rows of a block whose exponentials and logarithms are formed in one
/// call.
const RUN: usize = 256;

#[expect(
    clippy::inline_always,
    reason = "each pair of `rows_at` is a loop of its own only with the pass inlined into it"
)]
#[inline(always)]
fn pass(family: Family, link: Link, inputs: Inputs<'_>, out: Outputs<'_>) -> Summary {
    let Inputs {
        eta,
        y,
        weight,
        offset,
    } = inputs;
    let n = eta.len();
    assert!(
        y.len() == n
            && weight.is_none_or(|w| w.len() == n)
            && offset.is_none_or(|o| o.len() == n)
            && out.mu.len() == n
            && out.terms.as_ref().is_none_or(|t| t.len() == n)
            && out.w2.len() == n
            && out.wz.len() == n,
        "one value per row"
    );
    let mut valid = true;
    let mut bad = None;
    let Outputs {
        mu,
        mut terms,
        w2,
        wz,
    } = out;
    let logs = if terms.is_some() { family.logs() } else { 0 };
    let mut slopes = [0.0; RUN];
    let mut ln = [[0.0; RUN]; 2];
    for start in (0..n).step_by(RUN) {
        let rows = start..(start + RUN).min(n);
        let len = rows.len();
        let (eta, y) = (&eta[rows.clone()], &y[rows.clone()]);
        let mu = &mut mu[rows];
        link.inverse_and_derivative_into(eta, mu, &mut slopes[..len]);
        for (slot, ln) in ln.iter_mut().enumerate().take(logs) {
            for ((l, &y), &m) in ln.iter_mut().zip(y).zip(mu.iter()) {
                *l = family.log_arguments(y, m)[slot];
            }
            math::ln_in_place(&mut ln[..len]);
        }
        for k in 0..len {
            let row = start + k;
            let (e, y, m, slope) = (eta[k], y[k], mu[k], slopes[k]);
            let prior = weight.map_or(1.0, |w| w[row]);
            if let Some(terms) = terms.as_deref_mut() {
                terms[row] = family.deviance_from(y, m, prior, |slot| ln[slot][k]);
            }
            valid &= family.valid_mean(m);
            let (z, w) = if prior > 0.0 && slope != 0.0 {
                (
                    e - offset.map_or(0.0, |o| o[row]) + (y - m) / slope,
                    prior * slope * slope / family.variance(m),
                )
            } else {
                (0.0, 0.0)
            };
            if bad.is_none() && !(w.is_finite() && w >= 0.0) {
                bad = Some(row);
            }
            w2[row] = w;
            wz[row] = w * z;
        }
    }
    Summary { valid, bad }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::columns::rows;

    /// The values as the fit formed them before they were formed in one pass:
    /// the mean and slope, the deviance terms, the validity of the means and
    /// the working response and weight in passes of their own, and `W z` from
    /// the working response by a product in place.
    struct Separate {
        mu: Vec<f64>,
        terms: Vec<f64>,
        valid: bool,
        w2: Vec<f64>,
        wz: Vec<f64>,
    }

    fn separate(family: Family, link: Link, inputs: Inputs<'_>) -> Separate {
        let Inputs {
            eta,
            y,
            weight,
            offset,
        } = inputs;
        let n = eta.len();
        let weight = |i: usize| weight.map_or(1.0, |w| w[i]);
        let offset_at = |i: usize| offset.map_or(0.0, |o| o[i]);
        let (mut mu, mut derivative) = (vec![0.0; n], vec![0.0; n]);
        rows::each2(&mut mu, &mut derivative, |i, m, d| {
            (*m, *d) = link.inverse_and_derivative(eta[i]);
        });
        let mut terms = vec![0.0; n];
        rows::each(&mut terms, |i, d| {
            *d = family.deviance(y[i], mu[i], weight(i));
        });
        let valid = rows::all(&mu, |m| family.valid_mean(m));
        let (mut z, mut w2) = (vec![0.0; n], vec![0.0; n]);
        rows::each2(&mut z, &mut w2, |i, z, w2| {
            let slope = derivative[i];
            let prior = weight(i);
            (*z, *w2) = if prior > 0.0 && slope != 0.0 {
                (
                    eta[i] - offset_at(i) + (y[i] - mu[i]) / slope,
                    prior * slope * slope / family.variance(mu[i]),
                )
            } else {
                (0.0, 0.0)
            };
        });
        rows::each(&mut z, |i, v| *v *= w2[i]);
        Separate {
            mu,
            terms,
            valid,
            w2,
            wz: z,
        }
    }

    fn same(a: &[f64], b: &[f64]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// A response the family takes, from a uniform `u`.
    fn response(family: Family, u: f64, eta: f64) -> f64 {
        match family {
            Family::Binomial | Family::QuasiBinomial => {
                if u < 0.1 {
                    0.3
                } else {
                    f64::from(u8::from(u < math::expit(eta)))
                }
            }
            Family::Gaussian => eta + u - 0.5,
            Family::Gamma => 0.1 + 3.0 * u,
            _ => (5.0 * u).floor(),
        }
    }

    #[test]
    fn one_pass_has_the_bits_of_the_separate_passes() {
        let pairs = [
            (Family::Binomial, Link::Logit),
            (Family::QuasiBinomial, Link::Logit),
            (Family::Binomial, Link::Probit),
            (Family::Binomial, Link::Cloglog),
            (Family::Poisson, Link::Log),
            (Family::QuasiPoisson, Link::Log),
            (Family::Poisson, Link::Identity),
            (Family::Gaussian, Link::Identity),
            (Family::Gaussian, Link::Log),
            (Family::Gamma, Link::Log),
            (Family::Tweedie { power: 1.5 }, Link::Log),
            (Family::NegativeBinomial { theta: 2.0 }, Link::Log),
        ];
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        for n in [1, 3, 7, 1000, 40_000] {
            // Linear predictors over the range the links meet, with the
            // thresholds of the logit link, signed zeros and a NaN.
            let mut eta: Vec<f64> = (0..n).map(|_| 80.0 * uniform() - 40.0).collect();
            for (k, special) in [0.0, -0.0, 30.0, -30.0, 30.5, -30.5, f64::NAN, 1e-300]
                .into_iter()
                .enumerate()
            {
                if k < n {
                    eta[(k * 7919) % n] = special;
                }
            }
            let u: Vec<f64> = (0..n).map(|_| uniform()).collect();
            let weight: Vec<f64> = (0..n)
                .map(|i| if i % 11 == 3 { 0.0 } else { 0.5 + uniform() })
                .collect();
            let offset: Vec<f64> = (0..n).map(|_| uniform() - 0.5).collect();
            for (family, link) in pairs {
                let y: Vec<f64> = (0..n).map(|i| response(family, u[i], eta[i])).collect();
                for (weight, offset) in [
                    (None, None),
                    (Some(weight.as_slice()), Some(offset.as_slice())),
                ] {
                    let inputs = Inputs {
                        eta: &eta,
                        y: &y,
                        weight,
                        offset,
                    };
                    let expected = separate(family, link, inputs);
                    let runs = epistat_testkit::on_threads(&[1, 4], || {
                        let (mut mu, mut terms, mut w2, mut wz) =
                            (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]);
                        let summary = every_row_at(
                            family, link, inputs, &mut mu, &mut terms, &mut w2, &mut wz,
                        );
                        (summary, mu, terms, w2, wz)
                    });
                    for ((summary, mu, terms, w2, wz), threads) in runs.into_iter().zip([1, 4]) {
                        let what = format!("{family:?} {link:?}, n {n}, {threads} threads");
                        assert!(same(&mu, &expected.mu), "means, {what}");
                        assert!(same(&terms, &expected.terms), "deviance terms, {what}");
                        assert!(same(&w2, &expected.w2), "weights, {what}");
                        assert!(same(&wz, &expected.wz), "products, {what}");
                        assert_eq!(summary.valid, expected.valid, "validity, {what}");
                        let bad = expected
                            .w2
                            .iter()
                            .position(|&w| !(w.is_finite() && w >= 0.0));
                        assert_eq!(summary.bad, bad, "first bad weight, {what}");
                    }
                }
            }
        }
    }
}
