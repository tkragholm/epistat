//! The joint distribution of the sufficient statistics of the terms of
//! interest given those of the nuisance parameters, by multiplying the
//! generating polynomials of the covariate patterns within each stratum,
//! then those of the strata.
//!
//! See the parent module for the method. A state is the vector of partial
//! sums of every component, packed into one `i128` with a fixed bit field
//! for each component, so that adding a row's covariates is one integer
//! addition and the states sort in one fixed order.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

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

/// The states shifted by each of `shifts`, those that pass `allowed`,
/// merged into `out` in the order of their codes, with the weights of a
/// code reached from several shifts added in the order of the shifts.
///
/// `states` are sorted by code, so each shifted copy is too, and the merge
/// takes one pass over all copies together: a pairwise merge for two shifts
/// and a binary heap of the copies' heads for more.
fn merge_shifted(
    states: &[(i128, f64)],
    shifts: &[(i128, f64)],
    checks: &[Bound],
    out: &mut Vec<(i128, f64)>,
) {
    out.clear();
    if checks.is_empty() && shifts.len() == 2 {
        return merge_two(states, shifts[0], shifts[1], out);
    }
    let allowed = |code: i128| within(checks, code);
    let mut push = |code: i128, l: f64| match out.last_mut() {
        Some(last) if last.0 == code => last.1 = ln_add(last.1, l),
        _ => out.push((code, l)),
    };
    // The next allowed position of copy `i` from `at` on.
    let next = |i: usize, mut at: usize| {
        while at < states.len() && !allowed(states[at].0 + shifts[i].0) {
            at += 1;
        }
        at
    };
    match shifts.len() {
        0 => {}
        1 => {
            let (shift, w) = shifts[0];
            for &(code, l) in states {
                if allowed(code + shift) {
                    push(code + shift, l + w);
                }
            }
        }
        2 => {
            let (mut a, mut b) = (next(0, 0), next(1, 0));
            while a < states.len() || b < states.len() {
                let ca = states.get(a).map(|s| s.0 + shifts[0].0);
                let cb = states.get(b).map(|s| s.0 + shifts[1].0);
                let take_a = match (ca, cb) {
                    (Some(x), Some(y)) => x <= y,
                    (Some(_), None) => true,
                    _ => false,
                };
                if take_a {
                    push(states[a].0 + shifts[0].0, states[a].1 + shifts[0].1);
                    a = next(0, a + 1);
                } else {
                    push(states[b].0 + shifts[1].0, states[b].1 + shifts[1].1);
                    b = next(1, b + 1);
                }
            }
        }
        k => {
            let mut at: Vec<usize> = (0..k).map(|i| next(i, 0)).collect();
            let mut heads: BinaryHeap<Reverse<(i128, usize)>> = (0..k)
                .filter(|&i| at[i] < states.len())
                .map(|i| Reverse((states[at[i]].0 + shifts[i].0, i)))
                .collect();
            while let Some(Reverse((code, i))) = heads.pop() {
                push(code, states[at[i]].1 + shifts[i].1);
                at[i] = next(i, at[i] + 1);
                if at[i] < states.len() {
                    heads.push(Reverse((states[at[i]].0 + shifts[i].0, i)));
                }
            }
        }
    }
}

/// [`merge_shifted`] of two shifts with nothing to check: each code is in
/// both copies at most once, so a code in both adds the two weights at once.
fn merge_two(
    states: &[(i128, f64)],
    (sa, wa): (i128, f64),
    (sb, wb): (i128, f64),
    out: &mut Vec<(i128, f64)>,
) {
    out.reserve(2 * states.len());
    let (mut a, mut b) = (0, 0);
    while a < states.len() && b < states.len() {
        let (ca, cb) = (states[a].0 + sa, states[b].0 + sb);
        match ca.cmp(&cb) {
            core::cmp::Ordering::Less => {
                out.push((ca, states[a].1 + wa));
                a += 1;
            }
            core::cmp::Ordering::Greater => {
                out.push((cb, states[b].1 + wb));
                b += 1;
            }
            core::cmp::Ordering::Equal => {
                out.push((ca, ln_add(states[a].1 + wa, states[b].1 + wb)));
                a += 1;
                b += 1;
            }
        }
    }
    out.extend(states[a..].iter().map(|&(c, l)| (c + sa, l + wa)));
    out.extend(states[b..].iter().map(|&(c, l)| (c + sb, l + wb)));
}

/// The bounds on the fields of a state, all within.
fn within(checks: &[Bound], code: i128) -> bool {
    checks
        .iter()
        .all(|b| (b.lo..=b.hi).contains(&b.field.value(code)))
}

/// The bit fields of the components of a state and of the events of a
/// stratum, with the code of the state at which every partial sum is 0.
struct Layout {
    fields: Vec<Field>,
    count: Field,
    zero: i128,
}

/// What one enumeration has spent, against its limits.
struct Spent {
    limits: Limits,
    largest: usize,
    work: u64,
}

impl Spent {
    /// Count `transitions` more, and refuse past the limit.
    fn work(&mut self, transitions: u64) -> Result<(), Error> {
        self.work = self.work.saturating_add(transitions);
        if self.work > self.limits.work {
            return Err(Error::TooLarge);
        }
        Ok(())
    }

    /// Note a list of `states`, and refuse past the limit.
    fn held(&mut self, states: usize) -> Result<(), Error> {
        self.largest = self.largest.max(states);
        if states > self.limits.states {
            return Err(Error::TooLarge);
        }
        Ok(())
    }
}

/// The generating polynomial of one stratum given its `events`: the
/// displacements of the partial sums it can add with exactly that many
/// events, and the `ln` of their coefficients, sorted by displacement.
/// Displacements whose nuisance sums fall outside `window`, one range per
/// nuisance component, are dropped as soon as the stratum's groups that
/// remain can no longer bring them back.
fn stratum_polynomial(
    layout: &Layout,
    groups: &[Group],
    deltas: &[i128],
    events: i64,
    terms: usize,
    window: &[(i64, i64)],
    spent: &mut Spent,
) -> Result<Vec<(i128, f64)>, Error> {
    let width = layout.fields.len();
    let overflow = || Error::TooLarge;
    // After group g, a nuisance sum must still reach the window and the
    // events their number through the groups after g.
    let mut rest_lo = vec![0_i64; width];
    let mut rest_hi = vec![0_i64; width];
    let mut rest_trials = 0_i64;
    let mut bounds: Vec<Vec<Bound>> = vec![Vec::new(); groups.len()];
    for (index, g) in groups.iter().enumerate().rev() {
        let mut checks = Vec::with_capacity(width + 1 - terms);
        for (k, &(lo, hi)) in window.iter().enumerate() {
            let k = terms + k;
            checks.push(Bound {
                field: layout.fields[k],
                lo: lo.saturating_sub(rest_hi[k]),
                hi: hi.saturating_sub(rest_lo[k]),
            });
        }
        checks.push(Bound {
            field: layout.count,
            lo: events - rest_trials,
            hi: events,
        });
        bounds[index] = checks;
        for (k, &x) in g.x.iter().enumerate() {
            let (lo, hi) = reach(g.trials, x).ok_or_else(overflow)?;
            rest_lo[k] += lo;
            rest_hi[k] += hi;
        }
        rest_trials += i64::try_from(g.trials).map_err(|_| overflow())?;
    }

    let mut states: Vec<(i128, f64)> = vec![(layout.zero, 0.0)];
    let mut next = Vec::new();
    let mut shifts = Vec::new();
    for (index, g) in groups.iter().enumerate() {
        let checks = &bounds[index];
        // The events this group can add: none that would take the stratum
        // past its events, nor too few to reach them.
        let events_bound = checks[checks.len() - 1];
        let (mut fewest, mut most) = (i64::MAX, i64::MIN);
        for &(code, _) in &states {
            let e = layout.count.value(code);
            fewest = fewest.min(e);
            most = most.max(e);
        }
        let trials = i64::try_from(g.trials).map_err(|_| overflow())?;
        let j_lo = (events_bound.lo - most).max(0);
        let j_hi = (events_bound.hi - fewest).min(trials);
        let steps = u64::try_from((j_hi - j_lo + 1).max(0)).unwrap_or(0);
        let states_held = u64::try_from(states.len()).unwrap_or(u64::MAX);
        spent.work(states_held.saturating_mul(steps))?;
        #[expect(
            clippy::cast_precision_loss,
            reason = "counts of trials below 2^53, checked when the groups were formed"
        )]
        let n = g.trials as f64;
        shifts.clear();
        for j in j_lo..=j_hi {
            #[expect(
                clippy::cast_precision_loss,
                reason = "j is at most the group's trials"
            )]
            // ln C(n, j) - n ln 2: the constant is the same for every state.
            let w = binomial::ln_pmf(j as f64, n, 0.5);
            shifts.push((deltas[index] * i128::from(j), w));
        }
        merge_shifted(&states, &shifts, checks, &mut next);
        spent.held(next.len())?;
        core::mem::swap(&mut states, &mut next);
    }
    // Every state holds the stratum's events now.
    let base = layout.zero + placed(events, layout.count);
    for state in &mut states {
        state.0 -= base;
    }
    Ok(states)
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
    fields.truncate(width);
    let layout = Layout {
        zero: fields
            .iter()
            .chain([&count])
            .map(|&f| placed(-f.min, f))
            .sum(),
        fields,
        count,
    };
    let deltas: Vec<i128> = groups
        .iter()
        .map(|g| {
            g.x.iter()
                .zip(&layout.fields)
                .map(|(&x, &f)| placed(x, f))
                .sum::<i128>()
                + placed(1, count)
        })
        .collect();

    // The strata, and the sums fixed by those whose polynomial is one
    // point: no events, every trial an event, or one covariate pattern.
    let mut strata: Vec<(usize, usize)> = Vec::new();
    let mut fixed = vec![0_i64; width];
    let mut from = 0;
    while from < groups.len() {
        let stratum = groups[from].stratum;
        let to = from
            + groups[from..]
                .iter()
                .take_while(|g| g.stratum == stratum)
                .count();
        let (events, trials) = (stratum_events[stratum], stratum_trials[stratum]);
        if events == 0 || events == trials || to - from == 1 {
            for g in &groups[from..to] {
                let j = if events == 0 {
                    0
                } else if events == trials {
                    g.trials
                } else {
                    events
                };
                let j = i64::try_from(j).map_err(|_| overflow())?;
                for (k, &x) in g.x.iter().enumerate() {
                    let add = j.checked_mul(x).ok_or_else(overflow)?;
                    fixed[k] = fixed[k].checked_add(add).ok_or_else(overflow)?;
                }
            }
        } else {
            strata.push((from, to));
        }
        from = to;
    }

    // After stratum s, a nuisance sum must still reach its observed value,
    // less the fixed sums, through the strata after s.
    let target: Vec<i64> = (0..width).map(|k| observed[k] - fixed[k]).collect();
    let mut after: Vec<Vec<(i64, i64)>> = vec![Vec::new(); strata.len()];
    let mut rest_lo = vec![0_i64; width];
    let mut rest_hi = vec![0_i64; width];
    for (s, &(from, to)) in strata.iter().enumerate().rev() {
        after[s] = (terms..width)
            .map(|k| (target[k] - rest_hi[k], target[k] - rest_lo[k]))
            .collect();
        for g in &groups[from..to] {
            for (k, &x) in g.x.iter().enumerate() {
                let (lo, hi) = reach(g.trials, x).ok_or_else(overflow)?;
                rest_lo[k] += lo;
                rest_hi[k] += hi;
            }
        }
    }

    let mut spent = Spent {
        limits,
        largest: 1,
        work: 0,
    };
    let mut states: Vec<(i128, f64)> = vec![(layout.zero, 0.0)];
    let mut next = Vec::new();
    for (s, &(from, to)) in strata.iter().enumerate() {
        // The window of the stratum's own sums: what the states held can
        // add to and stay within the range after it.
        let window: Vec<(i64, i64)> = after[s]
            .iter()
            .enumerate()
            .map(|(k, &(lo, hi))| {
                let field = layout.fields[terms + k];
                let (mut least, mut most) = (i64::MAX, i64::MIN);
                for &(code, _) in &states {
                    let v = field.value(code);
                    least = least.min(v);
                    most = most.max(v);
                }
                (lo.saturating_sub(most), hi.saturating_sub(least))
            })
            .collect();
        let stratum = groups[from].stratum;
        let events = i64::try_from(stratum_events[stratum]).map_err(|_| overflow())?;
        let polynomial = stratum_polynomial(
            &layout,
            &groups[from..to],
            &deltas[from..to],
            events,
            terms,
            &window,
            &mut spent,
        )?;
        let held = u64::try_from(states.len()).unwrap_or(u64::MAX);
        let points = u64::try_from(polynomial.len()).unwrap_or(u64::MAX);
        spent.work(held.saturating_mul(points))?;
        let checks: Vec<Bound> = after[s]
            .iter()
            .enumerate()
            .map(|(k, &(lo, hi))| Bound {
                field: layout.fields[terms + k],
                lo,
                hi,
            })
            .collect();
        merge_shifted(&states, &polynomial, &checks, &mut next);
        spent.held(next.len())?;
        core::mem::swap(&mut states, &mut next);
    }

    let mut points = Vec::with_capacity(states.len() * terms);
    let mut ln_weights = Vec::with_capacity(states.len());
    for &(code, l) in &states {
        points.extend(
            layout.fields[..terms]
                .iter()
                .zip(&fixed)
                .map(|(f, &c)| f.value(code) + c),
        );
        ln_weights.push(l);
    }
    observed.truncate(terms);
    Ok(Joint {
        terms,
        points,
        ln_weights,
        observed,
        largest: spent.largest,
        work: spent.work,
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

    /// Strata of one point shift the support by their fixed sums and leave
    /// the probabilities as they are.
    #[test]
    fn strata_of_one_point_only_shift_the_statistics() {
        let g = |stratum, trials, events, x: [i64; 2]| Group {
            stratum,
            trials,
            events,
            x: x.to_vec(),
        };
        let informative = vec![
            g(0, 3, 1, [0, 1]),
            g(0, 2, 1, [1, 0]),
            g(1, 2, 1, [0, 2]),
            g(1, 2, 0, [2, 1]),
        ];
        let mut with_fixed = informative.clone();
        // No events, every trial an event, one covariate pattern.
        with_fixed.extend([
            g(2, 4, 0, [1, 1]),
            g(2, 1, 0, [3, 0]),
            g(3, 2, 2, [1, 3]),
            g(3, 1, 1, [2, 1]),
            g(4, 5, 2, [2, 2]),
        ]);
        let base = joint(&informative, &[2, 1], 1, LIMITS).unwrap();
        let shifted = joint(&with_fixed, &[2, 1, 0, 3, 2], 1, LIMITS).unwrap();
        // The fixed strata add 2 + 2 + 4 to the term and 3 + 1 + 4 to the
        // nuisance covariate, observed as such.
        assert_eq!(shifted.observed[0], base.observed[0] + 8);
        let probabilities = |j: &Joint| {
            let top = j.ln_weights.iter().copied().fold(f64::MIN, f64::max);
            let w: Vec<f64> = j.ln_weights.iter().map(|l| (l - top).exp()).collect();
            let total: f64 = w.iter().sum();
            w.iter().map(|v| v / total).collect::<Vec<f64>>()
        };
        assert_eq!(shifted.points.len(), base.points.len());
        for (a, b) in shifted.points.iter().zip(&base.points) {
            assert_eq!(*a, b + 8);
        }
        for (a, b) in probabilities(&shifted).iter().zip(probabilities(&base)) {
            assert!((a - b).abs() < 1e-15);
        }
    }

    #[test]
    fn ln_add_adds() {
        assert!((ln_add(0.0, 0.0) - 2f64.ln()).abs() < 1e-15);
        assert_eq!(ln_add(-1e300, 5.0), 5.0);
    }
}
