//! The sweep over the event times of a stratum with the risk-set sums, shared
//! by the fit and by the residuals.
//!
//! A stratum's rows are in descending exit order. At each event time, in
//! descending order, rows enter the risk set when their exit is at or after the
//! time and leave it when their entry is at or after the time, and the sums of
//! the weights $c$, of $c x$ and of $c x x^\top$ over the risk set and over the
//! events at the time are handed to a visitor.
//!
//! # Blocks
//!
//! A large stratum is swept in blocks of consecutive event times that run in
//! parallel. A block begins at the first event time, or at the first event
//! time at which at least [`BLOCK_ROWS`] rows have entered the risk set since
//! the block before it began, so the blocks depend on the times alone and not
//! on the number of threads. The risk-set sums at the start of block `b` are
//!
//! ```text
//! S(b) = S(b - 1) + E(b - 1) - L(b - 1),        S(0) = 0,
//! ```
//!
//! where `E(b)` and `L(b)` are the sums over the rows that enter and leave
//! during block `b`, each formed in row order by one task and added in block
//! order on one thread. Within a block the sweep is the sequential one,
//! started from `S(b)`. The sums differ from those of one running sum over
//! the whole stratum only by the grouping of the additions, so a sum carries
//! a rounding error of the order of the machine epsilon times the sum of the
//! absolute values of its terms in either case, and every result is the same
//! on every number of threads.

use std::ops::Range;

use rayon::prelude::*;

use super::moments::{self, Gathered};

/// The rows that enter the risk set during one block of event times, at
/// least, before the next block begins. A stratum with fewer rows is one
/// block and is swept as one running sum.
pub(crate) const BLOCK_ROWS: usize = 1 << 14;

/// The sums $\sum c x^r$ for $r = 0, 1, 2$, with the lower triangle of $r = 2$
/// when the second moment is wanted.
#[derive(Clone)]
pub(crate) struct Moments {
    pub(crate) m0: f64,
    pub(crate) m1: Vec<f64>,
    pub(crate) m2: Vec<f64>,
}

impl Moments {
    fn new(p: usize, second: bool) -> Self {
        Self {
            m0: 0.0,
            m1: vec![0.0; p],
            m2: vec![0.0; if second { p * p } else { 0 }],
        }
    }

    fn clear(&mut self) {
        self.m0 = 0.0;
        self.m1.fill(0.0);
        self.m2.fill(0.0);
    }

    /// Adds the consecutive rows `x`, `p` per row, at the weights `c`.
    fn add_run(&mut self, p: usize, x: &[f64], c: &[f64]) {
        for &w in c {
            self.m0 += w;
        }
        moments::add_rows(p, x, c, &mut self.m1, &mut self.m2);
    }

    /// Adds the rows of `gathered`.
    fn add_gathered(&mut self, p: usize, gathered: &Gathered) {
        for &w in gathered.weights() {
            self.m0 += w;
        }
        gathered.add_to(p, &mut self.m1, &mut self.m2);
    }

    /// Adds `other`, cell by cell.
    fn add_moments(&mut self, other: &Self) {
        self.m0 += other.m0;
        for (a, b) in self.m1.iter_mut().zip(&other.m1) {
            *a += b;
        }
        for (a, b) in self.m2.iter_mut().zip(&other.m2) {
            *a += b;
        }
    }

    fn copy_from(&mut self, other: &Self) {
        self.m0 = other.m0;
        self.m1.copy_from_slice(&other.m1);
        self.m2.copy_from_slice(&other.m2);
    }
}

/// A block of consecutive event times of a stratum, with the number of rows
/// that have entered and that have left the risk set before its first event
/// time.
#[derive(Clone, Debug)]
pub(crate) struct Block {
    pub(crate) events: Range<usize>,
    pub(crate) entered: usize,
    left: usize,
}

/// The sums over the risk set and over the events at one time, and room for
/// the rows the sweep gathers from scattered positions.
pub(crate) struct Sums {
    pub(crate) risk: Moments,
    pub(crate) dying: Moments,
    gathered: Gathered,
}

impl Sums {
    pub(crate) fn new(p: usize, second: bool) -> Self {
        Self {
            risk: Moments::new(p, second),
            dying: Moments::new(p, second),
            gathered: Gathered::default(),
        }
    }
}

/// What the sweep reads of one stratum.
pub(crate) struct RiskSets<'a> {
    /// Covariates, `p` per row, in descending exit order.
    pub(crate) x: &'a [f64],
    /// Exit times in descending order.
    pub(crate) stop: &'a [f64],
    /// Positions in descending entry order, and the entry times in that order.
    /// Both are empty when no row has a delayed entry.
    pub(crate) by_start: &'a [u32],
    pub(crate) start_sorted: &'a [f64],
    /// Distinct event times, descending.
    pub(crate) event_times: &'a [f64],
    /// The positions of the events at each time:
    /// `dying[dying_offset[k]..dying_offset[k + 1]]`.
    pub(crate) dying: &'a [u32],
    pub(crate) dying_offset: &'a [usize],
}

impl RiskSets<'_> {
    /// Visit every event time in descending order with the risk-set sums and
    /// the sums over the events at that time, at the per-row weights `risk`,
    /// which are $w \exp(\beta^\top x)$.
    pub(crate) fn sweep(
        &self,
        p: usize,
        risk: &[f64],
        active: &mut Vec<bool>,
        sums: &mut Sums,
        mut visit: impl FnMut(usize, &Sums),
    ) {
        let size = self.stop.len();
        active.clear();
        active.resize(size, false);
        sums.risk.clear();
        let (mut entering, mut leaving) = (0usize, 0usize);
        for (position, &time) in self.event_times.iter().enumerate() {
            let first = entering;
            while entering < size && self.stop[entering] >= time {
                entering += 1;
            }
            sums.risk
                .add_run(p, &self.x[first * p..entering * p], &risk[first..entering]);
            active[first..entering].fill(true);
            sums.gathered.clear();
            while leaving < self.by_start.len() && self.start_sorted[leaving] >= time {
                let row = self.by_start[leaving] as usize;
                if active[row] {
                    sums.gathered
                        .push(-risk[row], &self.x[row * p..(row + 1) * p]);
                    active[row] = false;
                }
                leaving += 1;
            }
            sums.risk.add_gathered(p, &sums.gathered);
            self.add_dying(p, risk, position, sums);
            visit(position, sums);
        }
    }

    /// The sums over the events at event time `position`.
    fn add_dying(&self, p: usize, risk: &[f64], position: usize, sums: &mut Sums) {
        sums.dying.clear();
        sums.gathered.clear();
        for &row in &self.dying[self.dying_offset[position]..self.dying_offset[position + 1]] {
            let row = row as usize;
            sums.gathered
                .push(risk[row], &self.x[row * p..(row + 1) * p]);
        }
        sums.dying.add_gathered(p, &sums.gathered);
    }
}

impl RiskSets<'_> {
    /// The blocks of the event times, as the module documentation describes,
    /// with `rows` for [`BLOCK_ROWS`]. One block when there are fewer rows.
    pub(crate) fn blocks(&self, rows: usize) -> Vec<Block> {
        let size = self.stop.len();
        let mut blocks = Vec::new();
        let mut current = Block {
            events: 0..0,
            entered: 0,
            left: 0,
        };
        let (mut entering, mut leaving) = (0usize, 0usize);
        for (position, &time) in self.event_times.iter().enumerate() {
            if position > current.events.start && entering - current.entered >= rows {
                current.events.end = position;
                blocks.push(current);
                current = Block {
                    events: position..position,
                    entered: entering,
                    left: leaving,
                };
            }
            while entering < size && self.stop[entering] >= time {
                entering += 1;
            }
            while leaving < self.by_start.len() && self.start_sorted[leaving] >= time {
                leaving += 1;
            }
        }
        current.events.end = self.event_times.len();
        blocks.push(current);
        blocks
    }

    /// The risk-set sums at the start of each block, at the per-row weights
    /// `risk`: the sums of the rows entering and leaving in each block are
    /// formed in parallel and added in block order.
    pub(crate) fn block_starts(&self, p: usize, risk: &[f64], blocks: &[Block]) -> Vec<Moments> {
        let deltas: Vec<Moments> = blocks
            .par_windows(2)
            .map(|pair| {
                let mut delta = Moments::new(p, true);
                let (first, last) = (pair[0].entered, pair[1].entered);
                delta.add_run(p, &self.x[first * p..last * p], &risk[first..last]);
                let mut leaving = Gathered::default();
                for &row in &self.by_start[pair[0].left..pair[1].left] {
                    let row = row as usize;
                    leaving.push(-risk[row], &self.x[row * p..(row + 1) * p]);
                }
                delta.add_gathered(p, &leaving);
                delta
            })
            .collect();
        let mut starts = Vec::with_capacity(blocks.len());
        let mut current = Moments::new(p, true);
        starts.push(current.clone());
        for delta in &deltas {
            current.add_moments(delta);
            starts.push(current.clone());
        }
        starts
    }

    /// The sweep of [`sweep`](Self::sweep) over the event times of `block`,
    /// from the risk-set sums `start` just before its first event time.
    ///
    /// A row leaves the risk set when its entry is at or after the time, and
    /// its exit is after its entry, so it has entered by then; no record of
    /// the rows in the risk set is needed.
    pub(crate) fn sweep_block(
        &self,
        p: usize,
        risk: &[f64],
        block: &Block,
        start: &Moments,
        sums: &mut Sums,
        mut visit: impl FnMut(usize, &Sums),
    ) {
        let size = self.stop.len();
        sums.risk.copy_from(start);
        let (mut entering, mut leaving) = (block.entered, block.left);
        for position in block.events.clone() {
            let time = self.event_times[position];
            let first = entering;
            while entering < size && self.stop[entering] >= time {
                entering += 1;
            }
            sums.risk
                .add_run(p, &self.x[first * p..entering * p], &risk[first..entering]);
            sums.gathered.clear();
            while leaving < self.by_start.len() && self.start_sorted[leaving] >= time {
                let row = self.by_start[leaving] as usize;
                sums.gathered
                    .push(-risk[row], &self.x[row * p..(row + 1) * p]);
                leaving += 1;
            }
            sums.risk.add_gathered(p, &sums.gathered);
            self.add_dying(p, risk, position, sums);
            visit(position, sums);
        }
    }
}

/// The terms of the partial likelihood at one event time as `(weight,
/// fraction)`: the denominator is the risk-set sum less `fraction` of the sum
/// over the events, and the term is multiplied by `weight`. `dying` holds the
/// positions of the events at the time and `weight` the case weight of each
/// position. Breslow's approximation has one term, Efron's one per event.
pub(crate) fn terms(
    weight: &[f64],
    dying: &[u32],
    efron: bool,
) -> impl Iterator<Item = (f64, f64)> + use<> {
    let count = dying.len();
    let total: f64 = dying.iter().map(|&row| weight[row as usize]).sum();
    let (terms, weight, spread) = if efron {
        (count, total / count as f64, 1.0 / count as f64)
    } else {
        (1, total, 0.0)
    };
    (0..terms).map(move |k| (weight, k as f64 * spread))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stratum of `n` rows on a grid of `days` whole days, with ties, a
    /// delayed entry for every third row, and its per-row weights, some zero.
    struct Stratum {
        x: Vec<f64>,
        stop: Vec<f64>,
        by_start: Vec<u32>,
        start_sorted: Vec<f64>,
        event_times: Vec<f64>,
        dying: Vec<u32>,
        dying_offset: Vec<usize>,
        risk: Vec<f64>,
    }

    impl Stratum {
        fn new(n: usize, p: usize, days: u64, seed: u64) -> Self {
            let mut state = seed;
            let mut uniform = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut rows: Vec<(f64, f64, bool)> = (0..n)
                .map(|i| {
                    let stop = (uniform() * days as f64).floor() + 1.0;
                    let start = if i % 3 == 0 {
                        (uniform() * stop).floor()
                    } else {
                        0.0
                    };
                    (stop, start, uniform() < 0.4)
                })
                .collect();
            rows.sort_by(|a, b| b.0.total_cmp(&a.0));
            let x: Vec<f64> = (0..n * p).map(|_| uniform() * 4.0 - 2.0).collect();
            let risk: Vec<f64> = (0..n)
                .map(|i| if i % 11 == 5 { 0.0 } else { uniform() * 3.0 })
                .collect();
            let stop: Vec<f64> = rows.iter().map(|r| r.0).collect();
            let mut by_start: Vec<u32> = (0..n)
                .filter(|&i| rows[i].1 > 0.0)
                .map(|i| u32::try_from(i).unwrap())
                .collect();
            by_start.sort_by(|&a, &b| rows[b as usize].1.total_cmp(&rows[a as usize].1));
            let start_sorted = by_start.iter().map(|&i| rows[i as usize].1).collect();
            let (mut event_times, mut dying, mut dying_offset) = (Vec::new(), Vec::new(), vec![0]);
            for (i, row) in rows.iter().enumerate() {
                if !row.2 {
                    continue;
                }
                if event_times.last() != Some(&row.0) {
                    if !event_times.is_empty() {
                        dying_offset.push(dying.len());
                    }
                    event_times.push(row.0);
                }
                dying.push(u32::try_from(i).unwrap());
            }
            dying_offset.push(dying.len());
            Self {
                x,
                stop,
                by_start,
                start_sorted,
                event_times,
                dying,
                dying_offset,
                risk,
            }
        }

        fn sets(&self) -> RiskSets<'_> {
            RiskSets {
                x: &self.x,
                stop: &self.stop,
                by_start: &self.by_start,
                start_sorted: &self.start_sorted,
                event_times: &self.event_times,
                dying: &self.dying,
                dying_offset: &self.dying_offset,
            }
        }
    }

    fn add_row(m: &mut Moments, c: f64, x: &[f64]) {
        m.m0 += c;
        moments::add(c, x, &mut m.m1, &mut m.m2);
    }

    /// The bits of `m0`, `m1` and the lower triangle of `m2`.
    fn push_bits(out: &mut Vec<u64>, m: &Moments, p: usize) {
        out.push(m.m0.to_bits());
        out.extend(m.m1.iter().map(|v| v.to_bits()));
        if !m.m2.is_empty() {
            for a in 0..p {
                out.extend(m.m2[a * p..=a * p + a].iter().map(|v| v.to_bits()));
            }
        }
    }

    /// The sweep of one block, adding one row at a time, from `start`.
    fn reference_block(
        s: &Stratum,
        p: usize,
        second: bool,
        block: &Block,
        start: &Moments,
        out: &mut Vec<u64>,
    ) {
        let mut risk = start.clone();
        let (mut entering, mut leaving) = (block.entered, block.left);
        for position in block.events.clone() {
            let time = s.event_times[position];
            while entering < s.stop.len() && s.stop[entering] >= time {
                add_row(
                    &mut risk,
                    s.risk[entering],
                    &s.x[entering * p..(entering + 1) * p],
                );
                entering += 1;
            }
            while leaving < s.by_start.len() && s.start_sorted[leaving] >= time {
                let row = s.by_start[leaving] as usize;
                add_row(&mut risk, -s.risk[row], &s.x[row * p..(row + 1) * p]);
                leaving += 1;
            }
            let mut dying = Moments::new(p, second);
            for &row in &s.dying[s.dying_offset[position]..s.dying_offset[position + 1]] {
                let row = row as usize;
                add_row(&mut dying, s.risk[row], &s.x[row * p..(row + 1) * p]);
            }
            push_bits(out, &risk, p);
            push_bits(out, &dying, p);
        }
    }

    #[test]
    fn sweeps_add_the_rows_as_one_row_at_a_time() {
        for p in [1, 3, 5, 10, 11, 20] {
            for (n, days) in [(40, 10), (400, 30), (900, 2000)] {
                let s = Stratum::new(n, p, days, 17 + p as u64);
                let sets = s.sets();
                for second in [true, false] {
                    let mut want = Vec::new();
                    let whole = Block {
                        events: 0..s.event_times.len(),
                        entered: 0,
                        left: 0,
                    };
                    reference_block(&s, p, second, &whole, &Moments::new(p, second), &mut want);
                    let mut got = Vec::new();
                    let (mut active, mut sums) = (Vec::new(), Sums::new(p, second));
                    sets.sweep(p, &s.risk, &mut active, &mut sums, |_, at| {
                        push_bits(&mut got, &at.risk, p);
                        push_bits(&mut got, &at.dying, p);
                    });
                    assert_eq!(got, want, "sweep, p = {p}, n = {n}, second = {second}");
                }

                let blocks = sets.blocks(n / 7);
                let mut want_starts = vec![Moments::new(p, true)];
                for pair in blocks.windows(2) {
                    let mut delta = Moments::new(p, true);
                    for row in pair[0].entered..pair[1].entered {
                        add_row(&mut delta, s.risk[row], &s.x[row * p..(row + 1) * p]);
                    }
                    for &row in &s.by_start[pair[0].left..pair[1].left] {
                        let row = row as usize;
                        add_row(&mut delta, -s.risk[row], &s.x[row * p..(row + 1) * p]);
                    }
                    let mut next = want_starts.last().unwrap().clone();
                    next.add_moments(&delta);
                    want_starts.push(next);
                }
                for threads in
                    epistat_testkit::on_threads(&[1, 4], || sets.block_starts(p, &s.risk, &blocks))
                {
                    let (mut got, mut want) = (Vec::new(), Vec::new());
                    for (g, w) in threads.iter().zip(&want_starts) {
                        push_bits(&mut got, g, p);
                        push_bits(&mut want, w, p);
                    }
                    assert_eq!(got, want, "block starts, p = {p}, n = {n}");
                }
                for (block, start) in blocks.iter().zip(&want_starts) {
                    let mut want = Vec::new();
                    reference_block(&s, p, true, block, start, &mut want);
                    let mut got = Vec::new();
                    let mut sums = Sums::new(p, true);
                    sets.sweep_block(p, &s.risk, block, start, &mut sums, |_, at| {
                        push_bits(&mut got, &at.risk, p);
                        push_bits(&mut got, &at.dying, p);
                    });
                    assert_eq!(got, want, "block, p = {p}, n = {n}");
                }
            }
        }
    }
}
