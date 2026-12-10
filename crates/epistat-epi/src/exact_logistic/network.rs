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
use std::collections::{BTreeMap, BinaryHeap};

use epistat_kernels::math;
use epistat_stats::dist::binomial;

use super::extended::Polynomial;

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
    /// $2^{\text{bits}} - 1$.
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

/// $\log(e^a + e^b)$ without overflow.
fn ln_add(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    hi + math::log1p_exp(lo - hi)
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
    joint_by(groups, stratum_events, terms, limits, true)
}

/// [`joint`], by collapsed strata in extended-range arithmetic when
/// `collapse` is set and the design allows it, and on the log scale
/// otherwise.
fn joint_by(
    groups: &[Group],
    stratum_events: &[u64],
    terms: usize,
    limits: Limits,
    collapse: bool,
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
    if collapse && terms == 1 && width == 1 {
        let stratum_groups: Vec<&[Group]> =
            strata.iter().map(|&(from, to)| &groups[from..to]).collect();
        let stratum_deltas: Vec<&[i128]> =
            strata.iter().map(|&(from, to)| &deltas[from..to]).collect();
        if let Some((points, ln_weights)) = collapsed(
            &layout,
            &stratum_groups,
            &stratum_deltas,
            stratum_events,
            &mut spent,
        )? {
            observed.truncate(terms);
            return Ok(Joint {
                terms,
                points: points.iter().map(|&t| t + fixed[0]).collect(),
                ln_weights,
                observed,
                largest: spent.largest,
                work: spent.work,
            });
        }
    }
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

/// The points of a support and `ln` of their weights.
type Support = (Vec<i64>, Vec<f64>);

/// A stratum's events and the trials at each of its covariate values.
type Composition = (u64, Vec<(i64, u64)>);

/// A polynomial as its smallest sum, the offsets of its points from it with
/// `ln` of their coefficients, and the power it is raised to.
type Factor = (i64, Vec<(i64, f64)>, u64);

/// The distribution of the one statistic of a design without nuisance
/// covariates, by collapsing the informative strata of one composition and
/// multiplying their polynomials in extended-range arithmetic: the support
/// and `ln` of the weights, the sums of the strata given, or `None` when the
/// support's lattice holds more points than the states allowed, for the
/// log-scale path to take.
///
/// Strata of the same composition, the same events and the same trials at
/// each covariate value, have the same polynomial, formed once on the log
/// scale over the stratum's groups. Its `k`th power is a binomial expansion
/// for a polynomial of two points and repeated squaring otherwise, and the
/// powers are multiplied in the order of the compositions. The relative
/// error of every weight is then at most $u$ times the sum, over the
/// products taken, of their numbers of terms, plus
/// $3 k + 2 \lceil \log_2 k \rceil + 2$ for each binomial expansion, plus
/// that of each stratum's polynomial on the log scale, about
/// $(\lvert l \rvert + 2) u$ for a log weight $l$ of one stratum; see
/// [`super::extended`]. The log-scale path instead adds a rounding of about
/// $\lvert l \rvert u$, with $l$ the log weight of the whole product so far, at each
/// stratum.
fn collapsed(
    layout: &Layout,
    strata: &[&[Group]],
    deltas: &[&[i128]],
    stratum_events: &[u64],
    spent: &mut Spent,
) -> Result<Option<Support>, Error> {
    let overflow = || Error::TooLarge;
    // The compositions, in their order, with the first stratum of each and
    // its count.
    let mut compositions: BTreeMap<Composition, (usize, u64)> = BTreeMap::new();
    for (s, groups) in strata.iter().enumerate() {
        let key = (
            stratum_events[groups[0].stratum],
            groups.iter().map(|g| (g.x[0], g.trials)).collect(),
        );
        compositions.entry(key).or_insert((s, 0)).1 += 1;
    }
    // Each composition's polynomial, as offsets from its smallest sum.
    let mut factors: Vec<Factor> = Vec::with_capacity(compositions.len());
    for &(s, count) in compositions.values() {
        let groups = strata[s];
        let events = i64::try_from(stratum_events[groups[0].stratum]).map_err(|_| overflow())?;
        let polynomial = stratum_polynomial(layout, groups, deltas[s], events, 1, &[], spent)?;
        // With one component in the lowest field, a displacement is the sum.
        let points: Vec<(i64, f64)> = polynomial
            .iter()
            .map(|&(d, l)| i64::try_from(d).map(|d| (d, l)).map_err(|_| overflow()))
            .collect::<Result<_, _>>()?;
        let lowest = points[0].0;
        factors.push((
            lowest,
            points.iter().map(|&(d, l)| (d - lowest, l)).collect(),
            count,
        ));
    }
    // The lattice of the sums: steps of the greatest common divisor of the
    // offsets.
    let step = factors
        .iter()
        .flat_map(|(_, points, _)| points.iter().map(|p| p.0))
        .fold(0, super::gcd)
        .max(1);
    let mut size = 1_u64;
    let mut lowest = 0_i64;
    for (low, points, count) in &factors {
        let span = u64::try_from(points[points.len() - 1].0 / step).map_err(|_| overflow())?;
        size = span
            .checked_mul(*count)
            .and_then(|v| v.checked_add(size))
            .ok_or_else(overflow)?;
        let shift = i64::try_from(*count)
            .ok()
            .and_then(|c| c.checked_mul(*low))
            .ok_or_else(overflow)?;
        lowest = lowest.checked_add(shift).ok_or_else(overflow)?;
    }
    if usize::try_from(size).map_or(true, |v| v > spent.limits.states) {
        return Ok(None);
    }

    let mut product = Polynomial::one();
    for (_, points, count) in &factors {
        let span = usize::try_from(points[points.len() - 1].0 / step).map_err(|_| overflow())?;
        let mut ln = vec![f64::NEG_INFINITY; span + 1];
        for &(d, l) in points {
            ln[usize::try_from(d / step).map_err(|_| overflow())?] = l;
        }
        let factor = Polynomial::from_logs(&ln);
        let power = if span == 1 {
            spent.work(*count)?;
            factor.binomial_power(*count)
        } else {
            let (power, terms) = factor.power(*count);
            spent.work(
                u64::try_from(terms)
                    .unwrap_or(u64::MAX)
                    .saturating_mul(power.len() as u64),
            )?;
            power
        };
        let work = (product.len() as u64).saturating_mul(power.len() as u64);
        spent.work(work)?;
        product = product.times(&power).0;
        spent.held(product.len())?;
    }

    let mut points = Vec::new();
    let mut ln_weights = Vec::new();
    for (i, l) in product.ln_coefficients().into_iter().enumerate() {
        if l > f64::NEG_INFINITY {
            let i = i64::try_from(i).map_err(|_| overflow())?;
            points.push(lowest + i * step);
            ln_weights.push(l);
        }
    }
    Ok(Some((points, ln_weights)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits {
        states: 1_000_000,
        work: 1_000_000_000,
    };

    /// One binary covariate given the events: the hypergeometric counts
    /// $\binom{n_1}{t} \binom{n_0}{m - t}$.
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
        let weights: Vec<f64> = joint
            .ln_weights
            .iter()
            .map(|l| math::exp(l - top))
            .collect();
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
            let w: Vec<f64> = j.ln_weights.iter().map(|l| math::exp(l - top)).collect();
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

    /// Matched sets with one case and a binary covariate, and pairs of
    /// cases among a covariate of 0, 1 or 2, from a fixed stream: the groups
    /// of each set and the events of each set.
    fn matched(binary: usize, ternary: usize, size: u64, seed: u64) -> (Vec<Group>, Vec<u64>) {
        let mut state = seed;
        let mut below = |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % m
        };
        let mut groups = Vec::new();
        let mut events = Vec::new();
        for s in 0..binary + ternary {
            let (levels, cases) = if s < binary { (2, 1) } else { (3, 2) };
            let mut trials = vec![0_u64; levels];
            for _ in 0..size {
                trials[usize::try_from(below(levels as u64)).unwrap()] += 1;
            }
            let mut left = cases;
            for (x, &n) in trials.iter().enumerate() {
                if n > 0 {
                    let e = left.min(n);
                    left -= e;
                    groups.push(Group {
                        stratum: s,
                        trials: n,
                        events: e,
                        x: vec![i64::try_from(x).unwrap()],
                    });
                }
            }
            events.push(cases);
        }
        (groups, events)
    }

    /// `ln` of the probabilities of a support from `ln` of its weights.
    fn normalised(ln_weights: &[f64]) -> Vec<f64> {
        let top = ln_weights.iter().copied().fold(f64::MIN, f64::max);
        let total: f64 = ln_weights.iter().map(|l| math::exp(l - top)).sum();
        ln_weights
            .iter()
            .map(|l| l - top - math::ln(total))
            .collect()
    }

    /// The collapsed path in extended-range arithmetic against the exact
    /// counts: within its error bound, and no less accurate than the
    /// log-scale path.
    #[test]
    fn collapsed_strata_are_within_their_bound_of_the_exact_counts() {
        let (groups, events) = matched(30, 25, 4, 11);
        let collapsed = joint_by(&groups, &events, 1, LIMITS, true).unwrap();
        let logs = joint_by(&groups, &events, 1, LIMITS, false).unwrap();
        assert_eq!(collapsed.points, logs.points);
        // The exact counts, with C(n, j) for the weights of a group: the
        // product of the sets' polynomials in whole numbers, below 4^30 6^25.
        let choose =
            |n: u64, k: u64| (0..k).fold(1_u128, |c, i| c * u128::from(n - i) / u128::from(i + 1));
        let mut exact: BTreeMap<i64, u128> = BTreeMap::from([(0, 1)]);
        let mut from = 0;
        while from < groups.len() {
            let stratum = groups[from].stratum;
            let to = from
                + groups[from..]
                    .iter()
                    .take_while(|g| g.stratum == stratum)
                    .count();
            let mut own: BTreeMap<(i64, u64), u128> = BTreeMap::from([((0, 0), 1)]);
            for g in &groups[from..to] {
                let mut next = BTreeMap::new();
                for (&(t, e), &c) in &own {
                    for j in 0..=g.trials.min(events[stratum] - e) {
                        let j_i = i64::try_from(j).unwrap();
                        *next.entry((t + j_i * g.x[0], e + j)).or_insert(0) +=
                            c * choose(g.trials, j);
                    }
                }
                own = next;
            }
            let mut next = BTreeMap::new();
            for (&t, &c) in &exact {
                for (&(u, e), &d) in &own {
                    if e == events[stratum] {
                        *next.entry(t + u).or_insert(0) += c * d;
                    }
                }
            }
            exact = next;
            from = to;
        }
        assert_eq!(
            exact.keys().copied().collect::<Vec<i64>>(),
            collapsed.points
        );
        #[expect(clippy::cast_precision_loss, reason = "the reference, rounded once")]
        let reference = normalised(
            &exact
                .values()
                .map(|&c| math::ln(c as f64))
                .collect::<Vec<f64>>(),
        );
        let (got, log_scale) = (
            normalised(&collapsed.ln_weights),
            normalised(&logs.ln_weights),
        );
        let deviation = |p: &[f64]| {
            p.iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max)
        };
        let largest = reference.iter().fold(0.0_f64, |m, l| m.max(l.abs()));
        let u = f64::EPSILON / 2.0;
        // The bound of `collapsed` on these 55 sets of 7 compositions with a
        // support of at most 81 points and per-set log weights below 10: the
        // products' terms, below 7 x 81 x (1 + 2 x 6), the binomial
        // expansions, the sets' polynomials, and the conversion and
        // normalisation of each log weight, with the reference's rounding.
        let bound =
            u * (7.0 * 81.0 * 13.0 + 3.0 * 55.0 + 7.0 * 14.0 + 12.0 * 55.0 + 6.0 * (largest + 2.0));
        let (ours, theirs) = (deviation(&got), deviation(&log_scale));
        println!("collapsed {ours:e}, log scale {theirs:e}, bound {bound:e}");
        assert!(ours <= bound, "{ours:e} above the bound {bound:e}");
        assert!(
            ours <= theirs + 4.0 * u * (largest + 2.0),
            "{ours:e} against {theirs:e}"
        );
    }

    /// The two paths agree on matched sets of five with one case, the
    /// benchmark's design, over the whole support, far tails included,
    /// within the sum of their bounds.
    #[test]
    fn the_two_paths_agree_over_the_whole_support_of_matched_sets() {
        let (groups, events) = matched(2_000, 0, 5, 5);
        let collapsed = joint_by(&groups, &events, 1, LIMITS, true).unwrap();
        let logs = joint_by(&groups, &events, 1, LIMITS, false).unwrap();
        assert_eq!(collapsed.points, logs.points);
        let (a, b) = (
            normalised(&collapsed.ln_weights),
            normalised(&logs.ln_weights),
        );
        let u = f64::EPSILON / 2.0;
        // The log-scale path rounds each stratum's addition and its sum of
        // logarithms at about |l| + 3 ulps of the largest log weight l; the
        // collapsed path stays far below that.
        let largest = logs.ln_weights.iter().fold(0.0_f64, |m, l| m.max(l.abs()));
        let strata = 2_000.0;
        let bound = 2.0 * strata * u * (largest + 3.0);
        let deviation = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max);
        println!("paths apart by {deviation:e}, bound {bound:e}");
        assert!(deviation <= bound, "{deviation:e} above {bound:e}");
        assert!(
            a[0] < -1_000.0 && a[a.len() - 1] < -1_000.0,
            "tails {} {}",
            a[0],
            a[a.len() - 1]
        );
    }

    #[test]
    fn ln_add_adds() {
        assert!((ln_add(0.0, 0.0) - math::ln(2f64)).abs() < 1e-15);
        assert_eq!(ln_add(-1e300, 5.0), 5.0);
    }
}
