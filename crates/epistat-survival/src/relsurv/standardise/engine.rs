//! The engine forms of [`standardise`](super): the functions on bound data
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

/// The net survival of age groups standardised to `weights`, at `times`.
///
/// `curves` holds one curve per age group, such as the strata of
/// [`net_survival`](crate::engine::relsurv::net_survival) by age group, and `weights` one weight per curve,
/// such as a row of [`ICSS`], scaled to sum to 1. The curve of group `k` at
/// `t` is its estimate at its last reported time at or before `t`, 1 with no
/// variance before its first, and undefined after its last, since the group
/// has no follow-up there. With $R_k$ and $V_k$ the net survival and the
/// variance of the cumulative excess hazard of group $k$,
///
/// $$
/// R(t) = \sum_k w_k R_k(t), \qquad
/// \operatorname{Var} R(t) = \sum_k w_k^2 R_k(t)^2 V_k(t),
/// $$
///
/// by the delta method for $R_k = \exp(-\Lambda_k)$ and independent groups, as
/// in the traditional approach of Corazziari et al. and Lambert et al. The
/// limits are normal on the scale of `transform`: $R \mp z \thinspace \mathrm{se}$ for
/// [`NetTransform::Plain`], $R \exp(\mp z \thinspace \mathrm{se} / R)$ for [`NetTransform::Log`], and for
/// [`NetTransform::LogLog`] normal limits of $\log \Lambda$ with $\Lambda = -\log R$
/// and the standard error $\mathrm{se} / (R \Lambda)$, undefined when $\Lambda$ is not
/// positive, as for one curve. A group of weight 0 is left out.
///
/// # Errors
///
/// An input error for no curve, a number of weights other than the number of
/// curves, a weight that is negative or not finite, weights that sum to 0,
/// times that are not finite.
pub fn standardise_net(
    curves: &[NetSurvival],
    weights: &[f64],
    times: &[f64],
    level: Level,
    transform: NetTransform,
) -> Result<StandardisedNet> {
    check::non_empty("curves", curves.len())?;
    check::same_length("weights", curves.len(), weights.len())?;
    check::weights("weights", weights)?;
    let total = epistat_stats::sum::exact(weights.iter().copied());
    if total <= 0.0 {
        return Err(Error::no_information("the weights sum to 0"));
    }
    check::finite("times", times)?;
    let z = normal::quantile(level.upper_probability());
    let mut out = StandardisedNet {
        times: times.to_vec(),
        survival: Vec::with_capacity(times.len()),
        se: Vec::with_capacity(times.len()),
        lower: Vec::with_capacity(times.len()),
        upper: Vec::with_capacity(times.len()),
    };
    for &t in times {
        let mut estimate = Some((0.0_f64, 0.0_f64));
        for (curve, &w) in curves.iter().zip(weights) {
            if w == 0.0 {
                continue;
            }
            let share = w / total;
            let at = match curve.times.iter().rposition(|&x| x <= t) {
                None => Some((1.0, 0.0)),
                Some(k) if k + 1 == curve.times.len() && t > curve.times[k] => None,
                Some(k) => Some((curve.survival[k], curve.variance[k])),
            };
            estimate = estimate
                .zip(at)
                .map(|((r, v), (rk, vk))| (r + share * rk, v + share * share * rk * rk * vk));
        }
        let Some((r, v)) = estimate else {
            out.survival.push(None);
            out.se.push(None);
            out.lower.push(None);
            out.upper.push(None);
            continue;
        };
        let se = v.sqrt();
        let limits = match transform {
            NetTransform::Plain => Some((r - z * se, r + z * se)),
            NetTransform::Log => Some((r * math::exp(-z * se / r), r * math::exp(z * se / r))),
            NetTransform::LogLog => {
                let lambda = -math::ln(r);
                (lambda > 0.0).then(|| {
                    let shift = z * se / (r * lambda);
                    (
                        math::exp(-math::exp(math::ln(lambda) + shift)),
                        math::exp(-math::exp(math::ln(lambda) - shift)),
                    )
                })
            }
        };
        out.survival.push(Some(r));
        out.se.push(Some(se));
        out.lower.push(limits.map(|l| l.0));
        out.upper.push(limits.map(|l| l.1));
    }
    Ok(out)
}
