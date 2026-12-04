//! The joint distribution of the sufficient statistics of the terms of
//! interest given those of the nuisance parameters, by multiplying the
//! generating polynomials of the covariate patterns.
//!
//! See the parent module for the method. A state is the vector of partial
//! sums of every component, packed into one `i128` with a fixed bit field
//! for each component, so that adding a row's covariates is one integer
//! addition and the states sort in one fixed order.

use epistat_stats::dist::binomial;

use crate::Error;

/// The rows of one stratum that share their covariates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Group {
    /// The index of the stratum, from 0 in the order of the groups.
    pub(super) stratum: usize,
    /// The rows' trials together.
    pub(super) trials: u64,
    /// The rows' events together.
    pub(super) events: u64,
    /// The covariates: the terms of interest, then the nuisance covariates.
    pub(super) x: Vec<i64>,
}

/// The limits past which the enumeration refuses with [`Error::TooLarge`].
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    /// The most states held at once.
    pub(super) states: usize,
    /// The most state transitions in all.
    pub(super) work: u64,
}

/// The conditional joint distribution of the terms' sufficient statistics,
/// up to a constant factor.
#[derive(Clone, Debug)]
pub(super) struct Joint {
    /// The number of terms of interest, the length of each point.
    pub(super) terms: usize,
    /// The points of the support, `terms` values each, one after another.
    pub(super) points: Vec<i64>,
    /// `ln` of the number of response vectors at each point, less a constant.
    pub(super) ln_weights: Vec<f64>,
    /// The observed statistics.
    pub(super) observed: Vec<i64>,
    /// The largest number of states held at once.
    pub(super) largest: usize,
    /// The state transitions taken.
    pub(super) work: u64,
}

impl Joint {
    /// The point at `index`.
    pub(super) fn point(&self, index: usize) -> &[i64] {
        &self.points[index * self.terms..(index + 1) * self.terms]
    }
}

/// The bit field of one component of the state.
#[derive(Clone, Copy, Debug)]
struct Field {
    /// The smallest partial sum the component can take, stored as digit 0.
    min: i64,
    /// The position of its lowest bit.
    shift: u32,
    /// `2^bits - 1`.
    mask: i128,
}

impl Field {
    /// The partial sum stored in `code`.
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a digit is below 2^126 and its value within the i64 range checked when the \
                  fields were laid out"
    )]
    fn value(self, code: i128) -> i64 {
        ((code >> self.shift) & self.mask) as i64 + self.min
    }
}

/// The range a pruned component's partial sum must be in after a group.
#[derive(Clone, Copy, Debug)]
struct Bound {
    field: Field,
    lo: i64,
    hi: i64,
}

/// `x` as an `i128` multiple of the field's lowest bit.
fn placed(x: i64, field: Field) -> i128 {
    i128::from(x) << field.shift
}

/// The smallest and the largest sum of `n` times `x`, `n` times 0, or any
/// count of `x` in between: `n min(0, x)` and `n max(0, x)`.
fn reach(n: u64, x: i64) -> Option<(i64, i64)> {
    let n = i64::try_from(n).ok()?;
    let total = n.checked_mul(x)?;
    Some((total.min(0), total.max(0)))
}

/// `ln(e^a + e^b)` without overflow.
fn ln_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + (lo - hi).exp().ln_1p()
}

/// The sorted states of `a` and `b` merged into `out`, the weights of a code
/// in both added.
fn merge(a: &[(i128, f64)], b: impl Iterator<Item = (i128, f64)>, out: &mut Vec<(i128, f64)>) {
    out.clear();
    let mut a = a.iter().copied().peekable();
    let mut b = b.peekable();
    loop {
        let next = match (a.peek(), b.peek()) {
            (Some(&(ca, la)), Some(&(cb, lb))) => match ca.cmp(&cb) {
                core::cmp::Ordering::Less => {
                    a.next();
                    (ca, la)
                }
                core::cmp::Ordering::Greater => {
                    b.next();
                    (cb, lb)
                }
                core::cmp::Ordering::Equal => {
                    a.next();
                    b.next();
                    (ca, ln_add(la, lb))
                }
            },
            (Some(_), None) => {
                out.extend(a);
                return;
            }
            (None, Some(_)) => {
                out.extend(b);
                return;
            }
            (None, None) => return,
        };
        out.push(next);
    }
}

/// The joint distribution of the first `terms` components of the groups'
/// covariates given the sums of the others and the events of each stratum.
///
/// `groups` are in stratum order and `stratum_events` holds the events of
/// each stratum.
pub(super) fn joint(
    groups: &[Group],
    stratum_events: &[u64],
    terms: usize,
    limits: Limits,
) -> Result<Joint, Error> {
    let width = groups.first().map_or(0, |g| g.x.len());
    let overflow = || Error::TooLarge;

    // The range of every component's partial sums, and the observed sums.
    let mut min = vec![0_i64; width + 1];
    let mut max = vec![0_i64; width + 1];
    let mut observed = vec![0_i64; width];
    let mut stratum_trials = vec![0_u64; stratum_events.len()];
    for g in groups {
        for (k, &x) in g.x.iter().enumerate() {
            let (lo, hi) = reach(g.trials, x).ok_or_else(overflow)?;
            min[k] = min[k].checked_add(lo).ok_or_else(overflow)?;
            max[k] = max[k].checked_add(hi).ok_or_else(overflow)?;
            let seen = i64::try_from(g.events)
                .ok()
                .and_then(|e| e.checked_mul(x))
                .ok_or_else(overflow)?;
            observed[k] = observed[k].checked_add(seen).ok_or_else(overflow)?;
        }
        stratum_trials[g.stratum] = stratum_trials[g.stratum]
            .checked_add(g.trials)
            .ok_or_else(overflow)?;
    }
    max[width] = stratum_trials
        .iter()
        .copied()
        .max()
        .map_or(Ok(0), i64::try_from)
        .map_err(|_| overflow())?;

    // One bit field per component, the stratum's events last.
    let mut fields = Vec::with_capacity(width + 1);
    let mut shift = 0_u32;
    for k in 0..=width {
        let span = u128::try_from(i128::from(max[k]) - i128::from(min[k])).unwrap_or(0);
        let bits = span.bit_width();
        fields.push(Field {
            min: min[k],
            shift,
            mask: (1_i128 << bits) - 1,
        });
        shift += bits;
        if shift > 126 {
            return Err(Error::TooLarge);
        }
    }
    let count = fields[width];
    let delta: Vec<i128> = groups
        .iter()
        .map(|g| {
            g.x.iter()
                .zip(&fields)
                .map(|(&x, &f)| placed(x, f))
                .sum::<i128>()
                + placed(1, count)
        })
        .collect();

    // After group g, a nuisance sum must still reach its observed value
    // through the groups after g, and the stratum's events likewise through
    // the stratum's groups after g.
    let mut bounds: Vec<Vec<Bound>> = vec![Vec::new(); groups.len()];
    let mut rest_lo = vec![0_i64; width];
    let mut rest_hi = vec![0_i64; width];
    let mut rest_trials = 0_u64;
    for (index, g) in groups.iter().enumerate().rev() {
        let last_of_stratum = groups
            .get(index + 1)
            .is_none_or(|next| next.stratum != g.stratum);
        if last_of_stratum {
            rest_trials = 0;
        }
        let mut checks = Vec::with_capacity(width + 1 - terms);
        for k in terms..width {
            checks.push(Bound {
                field: fields[k],
                lo: observed[k] - rest_hi[k],
                hi: observed[k] - rest_lo[k],
            });
        }
        let events = i64::try_from(stratum_events[g.stratum]).map_err(|_| overflow())?;
        let rest = i64::try_from(rest_trials).map_err(|_| overflow())?;
        checks.push(Bound {
            field: count,
            lo: events - rest,
            hi: events,
        });
        bounds[index] = checks;
        for (k, &x) in g.x.iter().enumerate() {
            let (lo, hi) = reach(g.trials, x).ok_or_else(overflow)?;
            rest_lo[k] += lo;
            rest_hi[k] += hi;
        }
        rest_trials += g.trials;
    }

    let start: i128 = fields.iter().map(|&f| placed(-f.min, f)).sum();
    let mut states: Vec<(i128, f64)> = vec![(start, 0.0)];
    let mut next = Vec::new();
    let mut scratch = Vec::new();
    let mut largest = 1;
    let mut work = 0_u64;
    for (index, g) in groups.iter().enumerate() {
        let checks = &bounds[index];
        let allowed = |code: i128| {
            checks
                .iter()
                .all(|b| (b.lo..=b.hi).contains(&b.field.value(code)))
        };
        // The events this group can add: none that would take the stratum
        // past its events, nor too few to reach them.
        let events_bound = checks[checks.len() - 1];
        let (mut fewest, mut most) = (i64::MAX, i64::MIN);
        for &(code, _) in &states {
            let e = count.value(code);
            fewest = fewest.min(e);
            most = most.max(e);
        }
        let trials = i64::try_from(g.trials).map_err(|_| overflow())?;
        let j_lo = (events_bound.lo - most).max(0);
        let j_hi = (events_bound.hi - fewest).min(trials);
        let steps = u64::try_from((j_hi - j_lo + 1).max(0)).unwrap_or(0);
        let states_held = u64::try_from(states.len()).unwrap_or(u64::MAX);
        work = work.saturating_add(states_held.saturating_mul(steps));
        if work > limits.work {
            return Err(Error::TooLarge);
        }
        next.clear();
        #[expect(
            clippy::cast_precision_loss,
            reason = "counts of trials below 2^53, checked when the groups were formed"
        )]
        let n = g.trials as f64;
        for j in j_lo..=j_hi {
            #[expect(
                clippy::cast_precision_loss,
                reason = "j is at most the group's trials"
            )]
            // ln C(n, j) - n ln 2: the constant is the same for every state.
            let w = binomial::ln_pmf(j as f64, n, 0.5);
            let shift = delta[index] * i128::from(j);
            let moved = states
                .iter()
                .map(|&(code, l)| (code + shift, l + w))
                .filter(|&(code, _)| allowed(code));
            merge(&next, moved, &mut scratch);
            core::mem::swap(&mut next, &mut scratch);
            if next.len() > limits.states {
                return Err(Error::TooLarge);
            }
        }
        core::mem::swap(&mut states, &mut next);
        let last_of_stratum = groups.get(index + 1).is_none_or(|n| n.stratum != g.stratum);
        if last_of_stratum {
            // Every state holds the stratum's events now; the next stratum
            // counts its own from 0.
            let reset = placed(events_bound.hi, count);
            for state in &mut states {
                state.0 -= reset;
            }
        }
        largest = largest.max(states.len());
    }

    let mut points = Vec::with_capacity(states.len() * terms);
    let mut ln_weights = Vec::with_capacity(states.len());
    for &(code, l) in &states {
        points.extend(fields[..terms].iter().map(|f| f.value(code)));
        ln_weights.push(l);
    }
    observed.truncate(terms);
    Ok(Joint {
        terms,
        points,
        ln_weights,
        observed,
        largest,
        work,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits {
        states: 1_000_000,
        work: 1_000_000_000,
    };

    /// One binary covariate given the events: the hypergeometric counts
    /// `C(n1, t) C(n0, m - t)`.
    #[test]
    fn one_binary_covariate_is_hypergeometric() {
        let groups = vec![
            Group {
                stratum: 0,
                trials: 7,
                events: 3,
                x: vec![1],
            },
            Group {
                stratum: 0,
                trials: 5,
                events: 1,
                x: vec![0],
            },
        ];
        let joint = joint(&groups, &[4], 1, LIMITS).unwrap();
        assert_eq!(joint.observed, vec![3]);
        let t: Vec<i64> = (0..joint.ln_weights.len())
            .map(|i| joint.point(i)[0])
            .collect();
        assert_eq!(t, vec![0, 1, 2, 3, 4]);
        let choose = |n: f64, k: u32| -> f64 {
            (0..k).fold(1.0, |acc, i| acc * (n - f64::from(i)) / f64::from(i + 1))
        };
        let counts: Vec<f64> = (0..5)
            .map(|t| choose(7.0, t) * choose(5.0, 4 - t))
            .collect();
        let total: f64 = counts.iter().sum();
        let top = joint.ln_weights.iter().copied().fold(f64::MIN, f64::max);
        let weights: Vec<f64> = joint.ln_weights.iter().map(|l| (l - top).exp()).collect();
        let sum: f64 = weights.iter().sum();
        for (w, c) in weights.iter().zip(&counts) {
            assert!((w / sum - c / total).abs() < 1e-14);
        }
    }

    #[test]
    fn ln_add_adds() {
        assert!((ln_add(0.0, 0.0) - 2f64.ln()).abs() < 1e-15);
        assert_eq!(ln_add(-1e300, 5.0), 5.0);
    }
}
