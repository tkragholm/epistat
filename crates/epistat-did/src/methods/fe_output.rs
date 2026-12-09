//! The outputs the fixed-effects family shares: the interval and p-value of
//! a coefficient under the reference distribution its R package uses, and
//! the influence functions of the coefficients that were estimated.
//!
//! # Intervals
//!
//! With the estimate $b$, its standard error $s$ and $q$ the
//! [`Level::upper_probability`] quantile of the reference distribution,
//!
//! $$
//! \text{interval} = (b - q s, \thickspace b + q s), \qquad
//! p = 2 \Pr(T > \lvert b / s \rvert),
//! $$
//!
//! where $T$ is standard normal ([`Reference::Normal`]) or Student t with
//! $\nu$ degrees of freedom ([`Reference::StudentT`]). `fixest` uses the t
//! distribution for linear models, with $\nu = G - 1$ for the smallest number
//! of clusters $G$ of a clustered covariance and $\nu = n - K$ otherwise
//! (`ssc(t.df = "min")`, its default), $\nu$ at least 1, and the normal for
//! Poisson and logit models; `marginaleffects` and `didimputation` use the
//! normal.
//!
//! The interval is `None` without a finite, non-negative standard error, and
//! the p-value is `None` unless the standard error is positive, as in
//! [`epistat_stats::wald`], which forms the normal case.

use epistat_core::{
    Coefficients, Covariance, EffectScale, Estimate, EventStudy, Interval, Level, VarianceKind,
};
use epistat_glm::FeolsCovariance;
use epistat_inference::{ClusterRule, Influence, InfluenceScale, Keys};
use epistat_stats::dist::t;

use crate::error::Error;

/// The distribution of $b / s$ under the null hypothesis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Reference {
    /// The standard normal.
    Normal,
    /// Student t with these degrees of freedom.
    StudentT(f64),
}

impl Reference {
    /// The degrees of freedom of a coefficient table, `None` for the
    /// normal.
    pub(crate) const fn df(self) -> Option<f64> {
        match self {
            Self::Normal => None,
            Self::StudentT(nu) => Some(nu),
        }
    }

    /// The reference of `fixest` for a linear model with the covariance
    /// `cov` of $n$ rows: t with $G - 1$ degrees of freedom when the
    /// covariance is clustered, $n - K$ otherwise, and at least one.
    pub(crate) fn fixest_linear(cov: &FeolsCovariance, n: usize) -> Self {
        let nu = cov
            .min_clusters
            .map_or_else(|| n.saturating_sub(cov.df_k), |g| g.saturating_sub(1));
        Self::StudentT(nu.max(1) as f64)
    }
}

/// The estimate `value` with the standard error `se`, its interval at
/// `level` and its p-value under `reference`.
pub(crate) fn estimate(
    value: f64,
    se: Option<f64>,
    level: Level,
    reference: Reference,
) -> Estimate {
    match reference {
        Reference::Normal => epistat_stats::wald(value, se, level),
        Reference::StudentT(nu) => {
            let point = Estimate::point(value).with_se(se);
            let Some(se) = se.filter(|s| s.is_finite() && *s >= 0.0) else {
                return point;
            };
            if !value.is_finite() {
                return point;
            }
            let q = t::quantile(level.upper_probability(), nu);
            let interval = Interval::new(Some(value - q * se), Some(value + q * se), level);
            let p_value = (se > 0.0).then(|| 2.0 * t::sf((value / se).abs(), nu));
            point.with_interval(Some(interval)).with_p_value(p_value)
        }
    }
}

/// The influence function of the defined columns of `columns`, each one
/// value per unit of `units`, under `rule`; `None` when no column is defined.
/// The values are kept column after column in the order given.
pub(crate) fn influence(
    columns: Vec<Option<Vec<f64>>>,
    units: Vec<u32>,
    rule: ClusterRule,
) -> Result<Option<Influence>, Error> {
    let defined: Vec<Vec<f64>> = columns.into_iter().flatten().collect();
    if defined.is_empty() {
        return Ok(None);
    }
    let k = defined.len();
    let values: Vec<f64> = defined.into_iter().flatten().collect();
    Ok(Some(Influence::from_values(
        values,
        Keys::Units(units),
        k,
        InfluenceScale::PerUnit,
        rule,
    )?))
}

/// The column of `influence` that belongs to entry `j` of a list whose
/// entries `defined` marks: the entries with a column come in order, and an
/// entry without one has none.
pub(crate) fn column_of(
    influence: Option<&Influence>,
    mut defined: impl Iterator<Item = bool>,
    j: usize,
) -> Option<&[f64]> {
    let influence = influence?;
    let mut position = 0;
    for _ in 0..j {
        position += usize::from(defined.next()?);
    }
    defined.next()?.then(|| influence.column(position))
}

/// The event study of the coefficients `estimates` at the relative periods
/// `periods`, with their covariance `covariance` and the reference period
/// `reference`: the coefficients that were estimated and the block of the
/// covariance between them.
pub(crate) fn event_study(
    estimates: &[Option<f64>],
    periods: &[i64],
    covariance: &Covariance,
    reference: i64,
) -> Result<EventStudy, Error> {
    let kept: Vec<usize> = (0..estimates.len())
        .filter(|&j| estimates[j].is_some())
        .collect();
    let values = kept
        .iter()
        .flat_map(|&i| kept.iter().map(move |&j| covariance.get(i, j)))
        .collect();
    Ok(EventStudy::new(
        kept.iter().filter_map(|&j| estimates[j]).collect(),
        Covariance::new(kept.len(), values)?,
        kept.iter().map(|&j| periods[j]).collect(),
        reference,
    )?)
}

/// The cluster rule of a covariance with `fixest`'s factor $G / (G - 1)$, $G$
/// the number of clusters, when the argument is true.
pub(crate) const fn fixest_rule(g_adj: bool) -> ClusterRule {
    if g_adj {
        ClusterRule::SmallSample
    } else {
        ClusterRule::NoSmallSample
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t_intervals_widen_the_normal_ones() {
        let level = Level::default();
        let normal = estimate(1.0, Some(0.5), level, Reference::Normal);
        let t5 = estimate(1.0, Some(0.5), level, Reference::StudentT(5.0));
        let q = t::quantile(0.975, 5.0);
        assert_eq!(t5.lower(), Some(1.0 - q * 0.5));
        assert_eq!(t5.upper(), Some(1.0 + q * 0.5));
        assert_eq!(t5.p_value, Some(2.0 * t::sf(2.0, 5.0)));
        assert!(t5.lower() < normal.lower());
        assert!(t5.p_value > normal.p_value);
        assert_eq!(t5.interval.map(|i| i.level), Some(level));
    }

    #[test]
    fn undefined_parts_are_none() {
        let level = Level::default();
        let none = estimate(1.0, None, level, Reference::StudentT(3.0));
        assert_eq!((none.se, none.interval, none.p_value), (None, None, None));
        let zero = estimate(1.0, Some(0.0), level, Reference::StudentT(3.0));
        assert_eq!(zero.lower(), Some(1.0));
        assert_eq!(zero.p_value, None);
    }
}

/// What a fit's coefficient table needs besides its numbers: the reference
/// distribution of its intervals, the kind of its covariance and the scale
/// of its coefficients.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct TableSpec {
    pub reference: Reference,
    pub variance: VarianceKind,
    pub effect: EffectScale,
}

impl TableSpec {
    /// The coefficient table of `names` and `estimates` with `covariance`,
    /// at `level`, for the covariance `variance` asks for.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] when `variance` is not the kind of this fit's
    /// covariance, and the errors of [`epistat_stats::coefficients`].
    pub(crate) fn table(
        self,
        names: Vec<String>,
        estimates: &[Option<f64>],
        covariance: &Covariance,
        level: Level,
        variance: VarianceKind,
    ) -> Result<Coefficients, Error> {
        if variance != self.variance {
            return Err(Error::Unsupported {
                what: "a coefficient table with another covariance than the fit's; the fit \
                       has one covariance, its default_variance",
            });
        }
        Ok(epistat_stats::coefficients(
            names,
            estimates,
            covariance.clone(),
            level,
            variance,
            self.effect,
            self.reference.df(),
        )?)
    }
}

/// The name of a relative-period coefficient, `rel(-2)`, or `treated` for
/// the static coefficient.
pub(crate) fn relative_period_name(period: Option<i64>) -> String {
    period.map_or_else(|| "treated".to_owned(), |r| format!("rel({r})"))
}

/// The names of the panel's covariates: those the panel was given, or
/// `x0`, `x1`, ...
pub(crate) fn covariate_names(
    panel: &crate::methods::staggered::StaggeredPanel<'_>,
) -> Vec<String> {
    let n = panel.covariates().map_or(0, |x| x.ncols());
    panel.names().map_or_else(
        || (0..n).map(|k| format!("x{k}")).collect(),
        <[String]>::to_vec,
    )
}
