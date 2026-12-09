//! The crude probability of death from the disease and from other causes, in
//! the presence of the other.

#![expect(
    clippy::float_cmp,
    clippy::cast_precision_loss,
    reason = "times are compared with the values they were copied from, and counts of rows are far below 2^53"
)]

use super::ExpectedHazard;
use super::cohort::{SWEEP_LIMIT, rows_by_stratum, stratum_code};
use super::expected::Pieces;
use crate::error::{Error, Result};
use crate::surv::SurvData;
use epistat_core::Level;
use epistat_stats::dist::normal;

pub(crate) mod engine;
pub(crate) use engine::*;

/// The crude probabilities of death of one stratum.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CrudeMortality {
    pub(crate) stratum: u32,
    pub(crate) times: Vec<f64>,
    pub(crate) disease: Vec<f64>,
    pub(crate) disease_variance: Vec<f64>,
    pub(crate) other: Vec<f64>,
    pub(crate) other_variance: Vec<f64>,
    pub(crate) disease_limits: Vec<(f64, f64)>,
    pub(crate) other_limits: Vec<(f64, f64)>,
    pub(crate) survival: Vec<f64>,
    pub(crate) n_at_risk: Vec<f64>,
    pub(crate) events: Vec<f64>,
}

impl CrudeMortality {
    /// The caller's code of the stratum, 0 when the data has no strata.
    #[must_use]
    pub const fn stratum(&self) -> u32 {
        self.stratum
    }

    /// The distinct exit times.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        &self.times
    }

    /// The probability of having died of the disease by each time, the
    /// cumulative excess hazard weighted by the observed survival.
    #[must_use]
    pub fn disease(&self) -> &[f64] {
        &self.disease
    }

    /// Its variance. The variance is a weighted sum of squares updated by
    /// recurrence, so rounding can take it below 0; such a value is
    /// reported as 0.
    #[must_use]
    pub fn disease_variance(&self) -> &[f64] {
        &self.disease_variance
    }

    /// The probability of having died of other causes, at the population's
    /// rates, by each time.
    #[must_use]
    pub fn other(&self) -> &[f64] {
        &self.other
    }

    /// Its variance, below 0 only by rounding and then reported as 0.
    #[must_use]
    pub fn other_variance(&self) -> &[f64] {
        &self.other_variance
    }

    /// The normal limits of `disease`, $\text{estimate} \mp z \thinspace \mathrm{se}$.
    #[must_use]
    pub fn disease_limits(&self) -> &[(f64, f64)] {
        &self.disease_limits
    }

    /// The normal limits of `other`.
    #[must_use]
    pub fn other_limits(&self) -> &[(f64, f64)] {
        &self.other_limits
    }

    /// The observed survival of Kaplan and Meier, `1 - disease - other`.
    #[must_use]
    pub fn survival(&self) -> &[f64] {
        &self.survival
    }

    /// The number at risk at each time.
    #[must_use]
    pub fn n_at_risk(&self) -> &[f64] {
        &self.n_at_risk
    }

    /// The number of deaths at each time.
    #[must_use]
    pub fn events(&self) -> &[f64] {
        &self.events
    }
}

fn one(
    stratum: u32,
    rows: &[usize],
    start: Option<&[f64]>,
    stop: &[f64],
    status: &[i32],
    expected: &ExpectedHazard,
    z: f64,
) -> Result<CrudeMortality> {
    let begin = |i: usize| start.map_or(0.0, |s| s[i]);
    let mut points: Vec<f64> = rows.iter().map(|&i| stop[i]).collect();
    points.extend(rows.iter().map(|&i| begin(i)).filter(|&s| s > 0.0));
    points.sort_by(f64::total_cmp);
    points.dedup();
    let work: f64 = rows
        .iter()
        .map(|&i| {
            let lo = points.partition_point(|&p| p <= begin(i));
            let hi = points.partition_point(|&p| p <= stop[i]);
            (hi - lo) as f64
        })
        .sum();
    if work > SWEEP_LIMIT {
        return Err(Error::options(format!(
            "the crude probabilities would visit {work:.3e} pairs of a person and a time point, \
             above the limit of {SWEEP_LIMIT:.0e}"
        )));
    }
    let mut stops: Vec<f64> = rows.iter().map(|&i| stop[i]).collect();
    stops.sort_by(f64::total_cmp);
    stops.dedup();
    let mut by_start: Vec<usize> = rows.to_vec();
    by_start.sort_by(|&a, &b| begin(a).total_cmp(&begin(b)).then(a.cmp(&b)));
    let mut next_entrant = 0;
    let mut active: Vec<(usize, f64, (usize, usize), usize)> = Vec::new();
    let mut reader = expected.reader();
    let mut pieces = Pieces::default();
    let mut out = CrudeMortality {
        stratum,
        times: Vec::new(),
        disease: Vec::new(),
        disease_variance: Vec::new(),
        other: Vec::new(),
        other_variance: Vec::new(),
        disease_limits: Vec::new(),
        other_limits: Vec::new(),
        survival: Vec::new(),
        n_at_risk: Vec::new(),
        events: Vec::new(),
    };
    let (mut s, mut f_e, mut f_p) = (1.0_f64, 0.0_f64, 0.0_f64);
    // The recurrences of the variances: for the disease A = sum sigma D^2,
    // B = sum sigma D with D_k = S_k - (F_E - F_E,k), and for other causes
    // P = sum sigma (F_P - F_P,k)^2, Q = sum sigma (F_P - F_P,k), and
    // C = sum sigma for both.
    let (mut a, mut b_sum, mut c) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut p, mut q) = (0.0_f64, 0.0_f64);
    let mut previous = 0.0_f64;
    for &b in &points {
        while next_entrant < by_start.len() && begin(by_start[next_entrant]) < b {
            let i = by_start[next_entrant];
            let at = reader.append(i, &mut pieces);
            let mut cursor = 0;
            let h = pieces
                .slice(at.clone())
                .cumulative_rising(previous, &mut cursor);
            active.push((i, h, (at.start, at.end), cursor));
            next_entrant += 1;
        }
        if active.is_empty() {
            previous = b;
            continue;
        }
        let n = active.len() as f64;
        let (mut dh, mut deaths) = (0.0_f64, 0.0_f64);
        for (i, h_a, at, cursor) in &mut active {
            let h_b = pieces.slice(at.0..at.1).cumulative_rising(b, cursor);
            dh += h_b - *h_a;
            if stop[*i] == b && status[*i] != 0 {
                deaths += 1.0;
            }
            *h_a = h_b;
        }
        let population = dh / n;
        let observed = deaths / n;
        let delta_e = s * (observed - population);
        let delta_p = s * population;
        f_e += delta_e;
        f_p += delta_p;
        s *= 1.0 - observed;
        // Move the sums to the new F, then add the term of this time.
        a = a - 2.0 * delta_e * b_sum + delta_e * delta_e * c;
        b_sum -= delta_e * c;
        p = p + 2.0 * delta_p * q + delta_p * delta_p * c;
        q += delta_p * c;
        if deaths > 0.0 {
            let sigma = deaths / (n * n);
            a += sigma * s * s;
            b_sum += sigma * s;
            c += sigma;
        }
        if stops.binary_search_by(|x| x.total_cmp(&b)).is_ok() {
            let (ve, vp) = (a.max(0.0), p.max(0.0));
            out.times.push(b);
            out.disease.push(f_e);
            out.disease_variance.push(ve);
            out.other.push(f_p);
            out.other_variance.push(vp);
            out.disease_limits
                .push((f_e - z * ve.sqrt(), f_e + z * ve.sqrt()));
            out.other_limits
                .push((f_p - z * vp.sqrt(), f_p + z * vp.sqrt()));
            out.survival.push(s);
            out.n_at_risk.push(n);
            out.events.push(deaths);
        }
        active.retain(|&(i, _, _, _)| stop[i] > b);
        previous = b;
    }
    Ok(out)
}
