//! The engine forms of [`attributable`](super): the functions on bound data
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

/// $\mathrm{AF}(t) = 1 - F_0(t) / F(t)$ from the standardised risks of the level
/// `unexposed` and the level `observed` at each of `times`, the times of the
/// call that made `s`.
///
/// # Errors
///
/// An input error for a level outside the levels of `s`, the same level
/// twice, `times` of another length than the times of `s`.
pub fn af_from_standardised(
    s: &Standardised,
    times: &[f64],
    unexposed: usize,
    observed: usize,
    level: Level,
    scale: IntervalScale,
) -> Result<AfCurve> {
    if times.len() != s.n_times {
        return Err(InputError::Length {
            what: "times",
            expected: s.n_times,
            found: times.len(),
        }
        .into());
    }
    if unexposed == observed {
        return Err(Error::options(
            "the unexposed and the observed level must be different levels",
        ));
    }
    let contrast = s.contrast(unexposed, observed)?;
    let z = normal::quantile(level.upper_probability());
    let t = s.n_times;
    let mut curve = AfCurve {
        times: times.to_vec(),
        af: Vec::with_capacity(t),
        se: Vec::with_capacity(t),
        lower: Vec::with_capacity(t),
        upper: Vec::with_capacity(t),
        ratio: contrast.ratio.clone(),
    };
    for k in 0..t {
        let r = contrast.ratio[k];
        let af = r.map(|r| 1.0 - r);
        let se = contrast.ratio_inference.as_ref().and_then(|inf| inf.se[k]);
        curve.af.push(af);
        curve.se.push(se);
        let limits = match (af, r, se) {
            (Some(af), Some(r), Some(se)) => match scale {
                IntervalScale::Identity => Some((af - z * se, af + z * se)),
                IntervalScale::LogComplement if r > 0.0 => {
                    let half = z * se / r;
                    Some((1.0 - r * math::exp(half), 1.0 - r * math::exp(-half)))
                }
                _ => None,
            },
            _ => None,
        };
        curve.lower.push(limits.map(|l| l.0));
        curve.upper.push(limits.map(|l| l.1));
    }
    Ok(curve)
}
