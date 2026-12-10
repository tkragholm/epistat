//! Confidence limits of an absolute risk on a transformed scale, as
//! `confint.predictCSC`.

use epistat_kernels::math;

/// The scale on which the confidence limits of an absolute risk are formed,
/// `absRisk.transform` of `confint.predictCSC`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[non_exhaustive]
pub enum RiskLimits {
    /// No limits.
    None,
    /// $F \mp z \thinspace \mathrm{se}$, restricted to $[0, 1]$.
    Plain,
    /// $F \exp(\pm z \thinspace \mathrm{se} / F)$, the upper limit at most 1.
    Log,
    /// $F^{\exp(\pm z \thinspace \mathrm{se} / (F \lvert \log F \rvert))}$, the lower limit with
    /// the plus sign, the log-log scale.
    #[default]
    LogLog,
    /// $1 - (1 - F)^{\exp(\mp z \thinspace \mathrm{se} / ((1 - F) \lvert \log(1 - F) \rvert))}$, the
    /// lower limit with the upper sign.
    Cloglog,
}

type Limits = (Vec<Option<f64>>, Vec<Option<f64>>);

/// The limits for every risk with a standard error, `z` the upper normal
/// quantile of the level. A limit that is not finite is `None`.
pub(super) fn limits(risk: &[Option<f64>], se: &[Option<f64>], kind: RiskLimits, z: f64) -> Limits {
    let mut lower = Vec::with_capacity(risk.len());
    let mut upper = Vec::with_capacity(risk.len());
    for (f, s) in risk.iter().zip(se) {
        let pair = match (f, s) {
            (Some(f), Some(s)) => one(*f, *s, kind, z),
            _ => None,
        };
        lower.push(pair.map(|p| p.0));
        upper.push(pair.map(|p| p.1));
    }
    (lower, upper)
}

fn one(f: f64, se: f64, kind: RiskLimits, z: f64) -> Option<(f64, f64)> {
    // A standard error of zero stays zero on every scale.
    let scaled = |divisor: f64| if se == 0.0 { 0.0 } else { se / divisor };
    let (lo, up) = match kind {
        RiskLimits::None => return None,
        RiskLimits::Plain => {
            let q = scaled(1.0);
            ((f - z * q).max(0.0), (f + z * q).min(1.0))
        }
        RiskLimits::Log => {
            let q = scaled(f);
            (f * math::exp(-z * q), (f * math::exp(z * q)).min(1.0))
        }
        RiskLimits::LogLog => {
            let q = scaled(-f * math::ln(f));
            (
                math::pow(f, math::exp(z * q)),
                math::pow(f, math::exp(-z * q)),
            )
        }
        RiskLimits::Cloglog => {
            let q = scaled(-(1.0 - f) * math::ln(1.0 - f));
            (
                1.0 - math::pow(1.0 - f, math::exp(-z * q)),
                1.0 - math::pow(1.0 - f, math::exp(z * q)),
            )
        }
    };
    (lo.is_finite() && up.is_finite()).then_some((lo, up))
}
