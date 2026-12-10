//! A bounded-variable dual simplex method for linear programs with few rows
//! and very many columns.
//!
//! Solves
//!
//! $$
//! \max_x \thinspace c^\top x \quad \text{subject to} \quad
//! r^{\text{lo}} \le A x \le r^{\text{hi}}, \quad l \le x \le u
//! $$
//!
//! with $A$ an $m \times n$ dense matrix, $m$ a few dozen at most and $n$ up to
//! about a million. Every bound may be infinite, a row may be an equality
//! ($r^{\text{lo}}_ i = r^{\text{hi}}_ i$), and a column may be fixed
//! ($l_j = u_j$). This is the shape of the relaxation of cardinality matching:
//! one column in $[0, 1]$ per unit and a row per balance constraint.
//!
//! [`DenseSimplex`](crate::simplex::DenseSimplex) is the primal method for
//! equality programs with $x \ge 0$ and a few dozen columns. This module is
//! its counterpart for programs whose columns have upper bounds, whose rows are
//! inequalities, and whose bounds change between solves, which is what branch
//! and bound does ([`crate::branch_and_bound`]).
//!
//! # Algorithm
//!
//! Each row $i$ gets a slack $s_i = a_i^\top x$, with $a_i^\top$ the row $i$
//! of $A$ and the bounds $[r^{\text{lo}}_ i, r^{\text{hi}}_ i]$, so the program
//! is $A x - s = 0$ with bounds on all $n + m$ variables. A basis $B$ is a set
//! of $m$ variables, kept as the explicit inverse $B^{-1}$. A non-basic
//! variable sits at its lower or upper bound (or at 0 when it is free). With
//! the costs written for minimisation, $q = -c$ on the structural columns and
//! 0 on the slacks, the duals are $y = B^{-\top} q_B$. With $a_j$ the column
//! $j$ of $A$, the reduced cost of a non-basic structural column is
//! $d_j = q_j - a_j^\top y$, and that of a slack, whose column is $-e_i$, is
//! $d_{n+i} = q_{n+i} + y_i$. A basis is dual feasible when $d_j \ge 0$ for
//! variables at their lower bound and $d_j \le 0$ at their upper bound, and it
//! is optimal when it is also primal feasible, which means every basic
//! variable is within its bounds.
//!
//! The method is the dual simplex method \[1\] \[2\] with the bound flipping
//! ratio test of Koberstein \[3\]. It starts from the all-slack basis with
//! every structural column at the bound its cost prefers, which is dual
//! feasible by construction, and repairs primal infeasibility one basic
//! variable at a time.
//!
//! 1. Leaving variable. The basic variable with the largest bound violation, as
//!    a multiple of its own tolerance, leaves. Ties go to the lowest variable
//!    index.
//! 2. Pivot row. With $\rho^\top$ the row of $B^{-1}$ of the leaving position,
//!    every non-basic variable has $\alpha_j = \rho^\top a_j$. Moving $x_j$
//!    away from its bound changes the leaving variable by $-\alpha_j$ per unit.
//!    Let $t_j$ be $\alpha_j$ signed so that $t_j > 0$ means moving $x_j$ away
//!    from its bound reduces the violation. Only such columns are candidates.
//!    The dual step at which $d_j$ reaches zero is
//!    $\lvert d_j \rvert / \lvert t_j \rvert$.
//! 3. Ratio test with bound flips. Candidates are taken in order of increasing
//!    ratio. Passing candidate $j$ changes the rate of improvement of the
//!    leaving variable by $\lvert t_j \rvert (u_j - l_j)$. While the violation
//!    would still shrink after passing $j$ by more than the leaving variable's
//!    tolerance, $j$ is flipped to its other bound instead of entering, which
//!    is what keeps the iteration count near $m$ when $n$ is a million. The
//!    first candidate that would take the rate below zero enters. The
//!    candidates are found by a selection that splits the list at its median,
//!    which costs $O(n)$ instead of $O(n \log n)$. Harris's rule \[5\] then
//!    lets any candidate whose ratio is within the step that keeps every other
//!    reduced cost within the dual tolerance of its sign enter, and the one
//!    with the largest $\lvert t_j \rvert$ does, for the sake of the pivot.
//! 4. Update. The flipped columns change the basic values by
//!    $-B^{-1} \sum_j a_j \Delta_j$, with $\Delta_j$ the change of $x_j$. The
//!    entering column then moves until the leaving variable reaches its
//!    violated bound, the basic values and $B^{-1}$ are updated, and the
//!    leaving variable becomes non-basic at that bound.
//!
//! $B^{-1}$ is rebuilt from the basis by Gauss-Jordan elimination with partial
//! pivoting after every 40 pivots, counted over solves, and after a basis is
//! restored, together with the basic values. The duals and reduced costs are
//! recomputed from $B^{-1}$ at every iteration, not updated, so they do not
//! drift. When a pivot in the elimination is below $10^{-12}$, the basic column
//! at that position is replaced by a slack, the first that makes the basis
//! factorise, and only when none does is the solve [`Error::Singular`]. At the
//! start of a solve and after each refactorisation, a non-basic column whose
//! reduced cost has the wrong sign beyond the tolerance below is flipped to its
//! other bound, which restores dual feasibility when both bounds are finite. A
//! slack with one infinite bound cannot flip. Its cost is shifted to make the
//! reduced cost zero, and the bound on the optimum is raised by the shift
//! times the largest activity the row can have, so that it stays an upper
//! bound. A structural column in that state is [`Error::DualInfeasible`].
//! The shifts are of the size of the tolerance.
//!
//! # Degeneracy
//!
//! Cost perturbation (`BoundedSimplex::perturb_costs`) keeps ties rare.
//! A step of length at most the dual tolerance is degenerate. After 20000 in a
//! row, the leaving variable becomes the infeasible basic variable of lowest
//! index and the entering column the candidate of lowest index among the
//! minimum ratios, with no flips, for the rest of that solve, which cannot
//! cycle \[4\]. A solve is limited to $100 (m + n) + 1000$ pivots, after which
//! it fails with [`Error::IterationLimit`].
//!
//! # Warm starts
//!
//! The bounds of a column may be changed between solves
//! ([`BoundedSimplex::set_bounds`]) and the next [`BoundedSimplex::solve`] starts
//! from the last basis. A basis that was optimal stays dual feasible when
//! bounds change, so the dual simplex needs a few pivots. [`BoundedSimplex::snapshot`]
//! and [`BoundedSimplex::restore`] save and reload a basis.
//!
//! # Tolerances
//!
//! All are derived from the scale of the data, not tuned.
//!
//! - A basic slack of row $i$ is within its bounds when it is within
//!   $10^{-9} \max\bigl(1, \lVert a_i \circ w \rVert_2\bigr)$ of them, where
//!   $w_j$ is the width $u_j - l_j$ of column $j$ (1 when the width is
//!   infinite) and $\circ$ the elementwise product. The norm is the size of the
//!   rounding error of a sum of such terms, in units of $10^{-9}$.
//! - A basic structural column $j$ is within its bounds when it is within
//!   $10^{-9} \bigl(1 + \max(\lvert l_j \rvert, \lvert u_j \rvert)\bigr)$ of
//!   them, an infinite bound counting as 0 in the maximum.
//! - The dual tolerance is $10^{-11} \max\bigl(1, \max_j \lvert q_j \rvert\bigr)$.
//!   A pivot keeps every reduced cost within it of the right sign (Harris's
//!   rule), and a reduced cost is taken to have the wrong sign only beyond ten
//!   times it, a margin over the at most one tolerance that Harris's rule
//!   leaves.
//! - A candidate with $\lvert t_j \rvert$ below $10^{-7}$ times the largest
//!   $\lvert t_k \rvert$ of the row, or below $10^{-11}$, is not a pivot.
//!   Dividing by a pivot of relative size $p$ multiplies the rounding error of
//!   a row by $1/p$, so with a unit roundoff of about $1.1 \times 10^{-16}$ a
//!   pivot of at least $10^{-7}$ keeps the error of a row near $10^{-9}$, the
//!   relative tolerance above.
//!
//! # Determinism
//!
//! With the `rayon` feature the scan over the columns runs on the thread pool in
//! fixed chunks of 4096 columns. Every column is handled on its own and the
//! results are joined in column order, and sums over columns are taken per
//! chunk and then added in chunk order, so the pivots, and the result, are the
//! same on any number of threads.
//!
//! # Example
//!
//! ```
//! use epistat_optim::bounded_simplex::BoundedSimplex;
//!
//! // max x0 + x1   s.t.  2 x0 + x1 <= 3,  0 <= x <= 1
//! let columns = vec![2.0, 1.0]; // m = 1 row, n = 2 columns
//! let mut lp = BoundedSimplex::new(
//!     1,
//!     &columns,
//!     &[1.0, 1.0],
//!     &[0.0, 0.0],
//!     &[1.0, 1.0],
//!     &[f64::NEG_INFINITY],
//!     &[3.0],
//! )
//! .unwrap();
//! lp.solve(None).unwrap();
//! assert!((lp.objective() - 2.0).abs() < 1e-9);
//! ```
//!
//! # References
//!
//! 1. Lemke CE. The dual method of solving the linear programming problem. Nav
//!    Res Logist Q. 1954;1(1):36-47.
//! 2. Chvátal V. Linear Programming. New York: W. H. Freeman; 1983.
//! 3. Koberstein A. The dual simplex method, techniques for a fast and stable
//!    implementation. PhD thesis, Universität Paderborn; 2005.
//! 4. Bland RG. New finite pivoting rules for the simplex method. Math Oper Res.
//!    1977;2(2):103-7.
//! 5. Harris PMJ. Pivot selection methods of the Devex LP code. Math Program.
//!    1973;5(1):1-28.

#![expect(
    clippy::float_cmp,
    reason = "bounds and costs are compared as given: a fixed column has equal \
              bounds, an integer cost equals its rounding, and ties are exact"
)]

use epistat_core::check;

use crate::error::{Error, domain};
use std::time::Instant;

const CHUNK: usize = 4096;
/// Below this many chunks of columns the scan runs on the calling thread, since
/// handing a few microseconds of work to the pool costs more than it saves.
#[cfg(feature = "rayon")]
const PARALLEL_FROM_CHUNKS: usize = 8;
const REFACTOR_EVERY: usize = 40;
const BLAND_AFTER_DEGENERATE: usize = 20_000;
/// Relative tolerance on a reduced cost, in units of the largest cost.
const DUAL_REL_TOL: f64 = 1e-11;
/// Relative tolerance of every other comparison, in units of the data scale.
const REL_TOL: f64 = 1e-9;
/// The largest cost perturbation, relative to the largest cost, see
/// [`BoundedSimplex::perturb_costs`].
const PERTURBATION: f64 = 1e-5;
/// A candidate must be at least this fraction of the largest in its row. The
/// unit roundoff $1.1 \times 10^{-16}$ divided by it is about `REL_TOL`.
const REL_PIVOT: f64 = 1e-7;
/// A pivot smaller than this in the elimination makes the basis singular.
const TOL_SINGULAR: f64 = 1e-12;
/// A candidate below this absolute size cannot be a pivot.
const TOL_PIVOT_ABS: f64 = 1e-11;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Status {
    Basic,
    Lower,
    Upper,
    /// Non-basic with both bounds infinite, held at 0.
    Free,
}

/// A bound on the program from the duals of a basis, see
/// [`BoundedSimplex::dual_bound`].
#[derive(Debug, Clone)]
pub(crate) struct DualBound {
    /// An upper bound on $c^\top x$, with the costs as given, over every point
    /// within the current bounds, rounding error included.
    pub value: f64,
    /// $r_j = c_j + a_j^\top y$ for each structural column. For every point $x$
    /// within the bounds,
    ///
    /// $$
    /// c^\top x \le v - \sum_j \lvert r_j \rvert \thinspace \lvert x_j - b_j \rvert,
    /// $$
    ///
    /// with $v$ the `value`, where $b_j$ is the upper bound of column $j$ when
    /// $r_j > 0$ and the lower bound when $r_j < 0$. A column whose
    /// $\lvert r_j \rvert$ exceeds $v - z$ therefore takes the value $b_j$ at
    /// every point with $c^\top x \ge z$ that moves it by its width.
    pub reduced_costs: Vec<f64>,
    /// A bound on the rounding error of each entry of `reduced_costs`.
    pub reduced_cost_error: f64,
}

/// A row of the simplex tableau, see [`BoundedSimplex::tableau_row`].
#[derive(Debug, Clone)]
pub(crate) struct TableauRow {
    /// The basic variable of the row: a structural column below $n$, the slack
    /// of row $i$ as $n + i$.
    pub variable: usize,
    /// Its value.
    pub value: f64,
    /// $\alpha_j$ of each structural column, 0 for a basic one. The basic
    /// variable is $-\sum_j \alpha_j x_j$ over the non-basic columns and slacks.
    pub columns: Vec<f64>,
    /// $\alpha$ of the slack of each row, 0 for a basic one.
    pub slacks: Vec<f64>,
}

/// A saved basis, see [`BoundedSimplex::snapshot`].
#[derive(Clone)]
pub struct Snapshot {
    basis: Vec<usize>,
    /// One bit per variable, set when it is non-basic at its upper bound.
    at_upper: Vec<u64>,
}

#[derive(Clone, Copy)]
struct Candidate {
    j: usize,
    /// The reduced cost, as a magnitude: zero when it has the wrong sign.
    d: f64,
    ratio: f64,
    t: f64,
    weight: f64,
    flip: bool,
}

/// The order of the ratio test: ratio, then column index. Total, so the
/// selection is the same whatever the order of the input.
fn candidate_order(a: &Candidate, b: &Candidate) -> std::cmp::Ordering {
    a.ratio.total_cmp(&b.ratio).then(a.j.cmp(&b.j))
}

/// A bounded-variable dual simplex solver. See the [module](self) documentation.
#[derive(Clone)]
pub struct BoundedSimplex {
    m: usize,
    n: usize,
    /// Column-major $m \times n$.
    a: Vec<f64>,
    /// The first $4 \lfloor n / 4 \rfloor$ columns of `a` in blocks of four
    /// columns, each block stored by row: entry $i$ of the four columns is
    /// contiguous. The
    /// pivot-row scan reads it to keep four sums in four lanes.
    a_blocks: Vec<f64>,
    /// The costs $c$ of the structural columns, as given.
    cost: Vec<f64>,
    /// Minimisation costs $q$ of the $n + m$ variables, $-c$ plus the
    /// perturbation.
    q: Vec<f64>,
    /// The perturbation of the cost of each structural column, see
    /// [`BoundedSimplex::perturb_costs`].
    eps: Vec<f64>,
    /// How far the activity of each row can be from 0 at most,
    /// $\sum_j \lvert a_{ij} \rvert \max(\lvert l_j \rvert, \lvert u_j \rvert)$
    /// over the columns with $a_{ij} \ne 0$, infinite when one of them has an
    /// infinite bound.
    row_extent: Vec<f64>,
    /// Added to `relaxation_bound` for the costs of slacks
    /// that were shifted, see [`BoundedSimplex::solve`].
    bound_margin: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
    /// Tolerance on the bounds of each of the $n + m$ variables.
    tol: Vec<f64>,
    dual_tol: f64,
    status: Vec<Status>,
    basis: Vec<usize>,
    /// Row-major $m \times m$.
    binv: Vec<f64>,
    xb: Vec<f64>,
    since_refactor: usize,
    iterations: u64,
}

/// The first $4 \lfloor n / 4 \rfloor$ columns of the column-major $m \times n$
/// matrix `a` in blocks of four columns, each stored by row.
fn interleave(a: &[f64], m: usize, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n / 4 * 4 * m);
    for block in a[..n / 4 * 4 * m].chunks_exact(4 * m) {
        for i in 0..m {
            out.extend((0..4).map(|lane| block[lane * m + i]));
        }
    }
    out
}

/// $\sum_i x_i a_{ij}$ and $\sum_i y_i a_{ij}$ of the four columns $j$ of a
/// block at once, from one pass over the block; each sum is in the order of
/// $i$, which is the sum of one column on its own.
#[expect(
    clippy::inline_always,
    reason = "compiled for the level of its caller only when inlined into it"
)]
#[inline(always)]
fn block_dots(block: &[f64], x: &[f64], y: &[f64]) -> ([f64; 4], [f64; 4]) {
    let mut sum_x = [0.0_f64; 4];
    let mut sum_y = [0.0_f64; 4];
    for ((&xi, &yi), row) in x.iter().zip(y).zip(block.as_chunks::<4>().0) {
        for lane in 0..4 {
            sum_x[lane] += xi * row[lane];
            sum_y[lane] += yi * row[lane];
        }
    }
    (sum_x, sum_y)
}

fn finite_or(value: f64, otherwise: f64) -> f64 {
    if value.is_finite() { value } else { otherwise }
}

/// Run `f` over the chunks of `0..n` and join the results in chunk order.
fn chunked<T, F>(n: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize, usize) -> Vec<T> + Sync + Send,
{
    let chunks = n.div_ceil(CHUNK);
    #[cfg(feature = "rayon")]
    if chunks >= PARALLEL_FROM_CHUNKS {
        use rayon::prelude::*;
        let parts: Vec<Vec<T>> = (0..chunks)
            .into_par_iter()
            .map(|c| f(c * CHUNK, ((c + 1) * CHUNK).min(n)))
            .collect();
        return parts.into_iter().flatten().collect();
    }
    {
        let mut out = Vec::new();
        for c in 0..chunks {
            out.extend(f(c * CHUNK, ((c + 1) * CHUNK).min(n)));
        }
        out
    }
}

/// A lower bound `lo` and upper bound `hi`: neither NaN, `lo <= hi`, `lo`
/// below $\infty$ and `hi` above $-\infty$.
fn check_bounds(what: &'static str, lo: f64, hi: f64) -> Result<(), Error> {
    if lo.is_nan() || hi.is_nan() || lo > hi || lo == f64::INFINITY || hi == f64::NEG_INFINITY {
        let value = if lo.is_nan() || lo == f64::INFINITY || !hi.is_nan() {
            lo
        } else {
            hi
        };
        return Err(domain(
            what,
            value,
            "a bound pair, neither NaN, lower at most upper",
        ));
    }
    Ok(())
}

impl BoundedSimplex {
    /// Builds a solver for $\max c^\top x$ subject to
    /// $r^{\text{lo}} \le A x \le r^{\text{hi}}$, $l \le x \le u$.
    ///
    /// `columns` holds $A$ column by column, $n m$ values, so column $j$ is
    /// `columns[j * m..(j + 1) * m]`. $n$ is `cost.len()`.
    ///
    /// # Errors
    /// [`Error::Input`] for a length that does not match, a NaN
    /// or infinite matrix entry or cost, a NaN bound, or a lower bound above its
    /// upper bound.
    pub fn new(
        m: usize,
        columns: &[f64],
        cost: &[f64],
        col_lo: &[f64],
        col_hi: &[f64],
        row_lo: &[f64],
        row_hi: &[f64],
    ) -> Result<Self, Error> {
        let n = cost.len();
        check::same_length("columns", n.saturating_mul(m), columns.len())?;
        check::same_length("col_lo", n, col_lo.len())?;
        check::same_length("col_hi", n, col_hi.len())?;
        check::same_length("row_lo", m, row_lo.len())?;
        check::same_length("row_hi", m, row_hi.len())?;
        check::finite("columns", columns)?;
        check::finite("cost", cost)?;
        let mut lo = Vec::with_capacity(n + m);
        let mut hi = Vec::with_capacity(n + m);
        lo.extend_from_slice(col_lo);
        hi.extend_from_slice(col_hi);
        lo.extend_from_slice(row_lo);
        hi.extend_from_slice(row_hi);
        for j in 0..n + m {
            check_bounds(if j < n { "col_lo" } else { "row_lo" }, lo[j], hi[j])?;
        }
        let mut q = Vec::with_capacity(n + m);
        q.extend(cost.iter().map(|c| -c));
        q.resize(n + m, 0.0);
        let q_max = q.iter().fold(1.0_f64, |acc, v| acc.max(v.abs()));

        let mut solver = Self {
            m,
            n,
            a: columns.to_vec(),
            a_blocks: interleave(columns, m, n),
            cost: cost.to_vec(),
            q,
            eps: vec![0.0; n],
            row_extent: vec![0.0; m],
            bound_margin: 0.0,
            lo,
            hi,
            tol: vec![0.0; n + m],
            dual_tol: DUAL_REL_TOL * q_max,
            status: vec![Status::Lower; n + m],
            basis: (n..n + m).collect(),
            binv: vec![0.0; m * m],
            xb: vec![0.0; m],
            since_refactor: 0,
            iterations: 0,
        };
        solver.set_tolerances();
        for j in 0..n {
            solver.status[j] = solver.default_status(j);
        }
        for i in 0..m {
            solver.status[n + i] = Status::Basic;
            solver.binv[i * m + i] = -1.0;
        }
        Ok(solver)
    }

    /// The width used in the tolerance of a row: the bound width, or 1 when it
    /// is infinite.
    fn width(&self, j: usize) -> f64 {
        finite_or(self.hi[j] - self.lo[j], 1.0)
    }

    fn set_tolerances(&mut self) {
        let (m, n) = (self.m, self.n);
        let widths: Vec<f64> = (0..n).map(|j| self.width(j)).collect();
        let mut extent = vec![0.0; m];
        for j in 0..n {
            let reach = self.lo[j].abs().max(self.hi[j].abs());
            for (e, a) in extent.iter_mut().zip(&self.a[j * m..(j + 1) * m]) {
                if *a != 0.0 {
                    *e += a.abs() * reach;
                }
            }
        }
        self.row_extent = extent;
        let mut sq = vec![0.0; m];
        for (j, width) in widths.iter().enumerate() {
            let w2 = width * width;
            let column = &self.a[j * m..(j + 1) * m];
            for (s, c) in sq.iter_mut().zip(column) {
                *s += c * c * w2;
            }
        }
        for j in 0..n {
            self.tol[j] = self.bound_tol(j);
        }
        for (i, s) in sq.iter().enumerate() {
            self.tol[n + i] = REL_TOL * s.sqrt().max(1.0);
        }
    }

    fn bound_tol(&self, j: usize) -> f64 {
        let scale = finite_or(self.lo[j].abs(), 0.0).max(finite_or(self.hi[j].abs(), 0.0));
        REL_TOL * (1.0 + scale)
    }

    /// The non-basic status for a column that has no preference: the lower
    /// bound, or the upper one when the lower is infinite, or free.
    fn default_status(&self, j: usize) -> Status {
        if self.lo[j].is_finite() {
            Status::Lower
        } else if self.hi[j].is_finite() {
            Status::Upper
        } else {
            Status::Free
        }
    }

    /// Number of structural columns.
    #[must_use]
    pub const fn columns(&self) -> usize {
        self.n
    }

    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.m
    }

    /// Total simplex pivots over every solve.
    #[must_use]
    pub const fn iterations(&self) -> u64 {
        self.iterations
    }

    /// The tolerance on the bounds of variable `j` (a `j` of $n$ or more is
    /// the slack of row $j - n$).
    #[must_use]
    pub fn tolerance(&self, j: usize) -> f64 {
        self.tol[j]
    }

    /// The bounds of structural column `j`.
    #[must_use]
    pub fn bounds(&self, j: usize) -> (f64, f64) {
        (self.lo[j], self.hi[j])
    }

    /// Changes the bounds of structural column `j`. The next solve starts from
    /// the current basis.
    ///
    /// # Errors
    /// [`Error::Input`] for a NaN bound or `lo > hi`.
    pub fn set_bounds(&mut self, j: usize, lo: f64, hi: f64) -> Result<(), Error> {
        if j >= self.n {
            return Err(domain("j", j as f64, "a column of the program"));
        }
        check_bounds("lo", lo, hi)?;
        self.lo[j] = lo;
        self.hi[j] = hi;
        self.tol[j] = self.bound_tol(j);
        if self.status[j] != Status::Basic {
            self.status[j] = match self.status[j] {
                Status::Lower if lo.is_finite() => Status::Lower,
                Status::Upper if hi.is_finite() => Status::Upper,
                _ => self.default_status(j),
            };
        }
        Ok(())
    }

    /// Saves the basis and the bound each non-basic variable sits at.
    #[must_use]
    pub fn snapshot(&self) -> Snapshot {
        let total = self.n + self.m;
        let mut at_upper = vec![0_u64; total.div_ceil(64)];
        for (j, status) in self.status.iter().enumerate() {
            if *status == Status::Upper {
                at_upper[j / 64] |= 1 << (j % 64);
            }
        }
        Snapshot {
            basis: self.basis.clone(),
            at_upper,
        }
    }

    /// Reloads a saved basis at the current bounds. The next solve factorises it.
    pub fn restore(&mut self, snapshot: &Snapshot) {
        for j in 0..self.n + self.m {
            self.status[j] = if (snapshot.at_upper[j / 64] >> (j % 64)) & 1 == 1 {
                Status::Upper
            } else {
                Status::Lower
            };
            if self.status[j] == Status::Upper && !self.hi[j].is_finite() {
                self.status[j] = self.default_status(j);
            }
            if self.status[j] == Status::Lower && !self.lo[j].is_finite() {
                self.status[j] = self.default_status(j);
            }
        }
        self.basis.clone_from(&snapshot.basis);
        for &j in &snapshot.basis {
            self.status[j] = Status::Basic;
        }
        self.since_refactor = REFACTOR_EVERY;
    }

    fn nonbasic_value(&self, j: usize) -> f64 {
        match self.status[j] {
            Status::Lower => self.lo[j],
            Status::Upper => self.hi[j],
            Status::Free | Status::Basic => 0.0,
        }
    }

    /// The value of structural column `j`.
    #[must_use]
    pub fn value(&self, j: usize) -> f64 {
        if self.status[j] == Status::Basic {
            for (position, &b) in self.basis.iter().enumerate() {
                if b == j {
                    return self.xb[position];
                }
            }
        }
        self.nonbasic_value(j)
    }

    /// The values of all structural columns.
    #[must_use]
    pub fn values(&self) -> Vec<f64> {
        let mut x: Vec<f64> = (0..self.n).map(|j| self.nonbasic_value(j)).collect();
        for (position, &b) in self.basis.iter().enumerate() {
            if b < self.n {
                x[b] = self.xb[position];
            }
        }
        x
    }

    /// The structural columns that are basic, with their values, in basis
    /// order. At most $m$.
    pub(crate) fn basic_columns(&self) -> impl Iterator<Item = (usize, f64)> + '_ {
        self.basis
            .iter()
            .zip(&self.xb)
            .filter(|(b, _)| **b < self.n)
            .map(|(b, v)| (*b, *v))
    }

    /// $c^\top x$ at the current point, with the costs as given. Meaningful
    /// after a successful solve.
    #[must_use]
    pub fn objective(&self) -> f64 {
        let x = self.values();
        // Summed in column order so the value does not depend on the basis.
        x.iter().zip(&self.cost).map(|(v, c)| v * c).sum::<f64>()
    }

    /// The optimal value of the program that was solved: $c^\top x$ plus the
    /// perturbation of the costs, see [`Self::perturb_costs`]. It is at least
    /// the optimum of the program with the costs as given and exceeds it by at
    /// most [`Self::perturbation_total`], so it is an upper bound on that
    /// optimum.
    #[cfg(test)]
    fn relaxation_bound(&self) -> f64 {
        let x = self.values();
        -x.iter().zip(&self.q).map(|(v, q)| v * q).sum::<f64>() + self.bound_margin
    }

    /// The largest amount the perturbation can add to the objective,
    /// $\sum_j \lvert \varepsilon_j \rvert \max(\lvert l_j \rvert, \lvert u_j \rvert)$
    /// over the perturbed columns, with $\varepsilon_j$ the perturbation of
    /// column $j$ and an infinite bound counting as 0. The perturbation of a
    /// column with $u_j \le 0$ is negative and adds
    /// $\varepsilon_j x_j \ge 0$, so every column's share is positive.
    #[must_use]
    pub(crate) fn perturbation_total(&self) -> f64 {
        (0..self.n)
            .map(|j| {
                self.eps[j].abs()
                    * finite_or(self.lo[j].abs(), 0.0).max(finite_or(self.hi[j].abs(), 0.0))
            })
            .sum()
    }

    /// Adds a small amount to the cost of every column with finite bounds of one
    /// sign, different for each column.
    ///
    /// A program whose columns share costs, as the units of a matching problem
    /// do, has many reduced costs equal to zero at once, and the dual simplex
    /// method then makes long runs of pivots of length zero. Distinct costs
    /// make such ties rare. The amount for column $j$ is
    /// $\varepsilon (1 + h_j) / 2$, with $h_j$ in $[0, 1)$ from a hash of $j$
    /// and $\varepsilon = 10^{-5} \max_j \lvert c_j \rvert$, $10^6$ times the
    /// dual tolerance, so that the differences between the amounts of most
    /// pairs of columns are well above that tolerance. The amount is positive
    /// for a column with $l_j \ge 0$ and $u_j$ finite and negative for one with
    /// $u_j \le 0$ and $l_j$ finite, so that it never lowers $c^\top x$ on a
    /// maximisation, and a column whose bounds have both signs is left alone.
    ///
    /// The solved value is then an upper bound on the optimum for the costs as
    /// given, see [`Self::relaxation_bound`], and the point returned is optimal
    /// for the perturbed costs. [`Self::dual_bound`] gives a bound with the costs
    /// as given that does not depend on the perturbation. Call it before the
    /// first solve.
    pub(crate) fn perturb_costs(&mut self) {
        let n = self.n;
        let c_max = self.cost.iter().fold(0.0_f64, |a, c| a.max(c.abs()));
        let eps_max = PERTURBATION * c_max;
        for j in 0..n {
            let sign = if self.lo[j] >= 0.0 && self.hi[j].is_finite() {
                1.0
            } else if self.hi[j] <= 0.0 && self.lo[j].is_finite() {
                -1.0
            } else {
                continue;
            };
            let z = epistat_rng::splitmix64(j as u64);
            let h = (z >> 11) as f64 / (1u64 << 53) as f64;
            self.eps[j] = eps_max * (0.5 + 0.5 * h) * sign;
            self.q[j] = -(self.cost[j] + self.eps[j]);
        }
    }

    /// Multiplies the perturbation of every cost, see [`Self::perturb_costs`], by
    /// `factor`. The next solve restores optimality from the current basis.
    ///
    /// The full perturbation keeps the dual simplex method away from long runs
    /// of degenerate pivots, and the duals it ends with overstate the
    /// optimum, through [`Self::dual_bound`], by up to the perturbation's
    /// effect. Solving again from that basis with a small fraction of the
    /// perturbation takes few pivots and gives a bound that is that fraction as
    /// far from the optimum.
    pub(crate) fn scale_perturbation(&mut self, factor: f64) {
        for j in 0..self.n {
            if self.eps[j] != 0.0 {
                self.eps[j] *= factor;
                self.q[j] = -(self.cost[j] + self.eps[j]);
            }
        }
    }

    /// The bound of non-basic structural column $j$: its value when it sits at
    /// a finite bound, `None` when it is basic or free.
    #[must_use]
    pub fn at_bound(&self, j: usize) -> Option<f64> {
        match self.status[j] {
            Status::Lower => Some(self.lo[j]),
            Status::Upper => Some(self.hi[j]),
            Status::Basic | Status::Free => None,
        }
    }

    /// Row `position` of the simplex tableau, for cutting planes.
    ///
    /// With $B$ the basis and $N$ the non-basic columns, $A x - s = 0$ gives
    /// $x_B = -B^{-1} N x_N$, so the basic variable at `position` is
    /// $-\sum_{j \notin B} \alpha_j x_j$ with $\alpha_j$ the entry at
    /// `position` of $B^{-1}$ times the column of $j$: $a_j$ for a structural
    /// column and $-e_i$ for the slack of row $i$. See [`TableauRow`].
    #[must_use]
    pub(crate) fn tableau_row(&self, position: usize) -> TableauRow {
        let (m, n) = (self.m, self.n);
        let rho = &self.binv[position * m..(position + 1) * m];
        let columns = chunked(n, |start, end| {
            (start..end)
                .map(|j| {
                    if self.status[j] == Status::Basic {
                        return 0.0;
                    }
                    let column = &self.a[j * m..(j + 1) * m];
                    let mut s = 0.0;
                    for i in 0..m {
                        s += rho[i] * column[i];
                    }
                    s
                })
                .collect()
        });
        let slacks = (0..m)
            .map(|i| {
                if self.status[n + i] == Status::Basic {
                    0.0
                } else {
                    -rho[i]
                }
            })
            .collect();
        TableauRow {
            variable: self.basis[position],
            value: self.xb[position],
            columns,
            slacks,
        }
    }

    /// The bounds of the slack of row $i$, the activity $a_i^\top x$, and the
    /// bound it sits at when it is non-basic.
    #[must_use]
    pub fn slack(&self, i: usize) -> (f64, f64, Option<f64>) {
        let j = self.n + i;
        let at = match self.status[j] {
            Status::Lower => Some(self.lo[j]),
            Status::Upper => Some(self.hi[j]),
            Status::Basic | Status::Free => None,
        };
        (self.lo[j], self.hi[j], at)
    }

    /// An upper bound on $c^\top x$, with the costs as given, over every point
    /// within the current bounds of the rows and columns, from the duals of the
    /// current basis by weak duality. See [`DualBound`].
    ///
    /// For any multipliers $y$ of the rows,
    ///
    /// $$
    /// c^\top x = \sum_j r_j x_j - y^\top (A x), \qquad r_j = c_j + a_j^\top y,
    /// $$
    ///
    /// so
    ///
    /// $$
    /// c^\top x \le \sum_j \max(r_j l_j, \thinspace r_j u_j) +
    ///   \sum_i \max\bigl(-y_i r^{\text{lo}}_ i, \thinspace -y_i r^{\text{hi}}_ i\bigr).
    /// $$
    ///
    /// The multipliers are the duals $y = B^{-\top} q_B$ of the current basis,
    /// with the perturbed costs, and a multiplier that points at an infinite row
    /// bound is set to 0, which is again a valid choice. The bound holds whether
    /// or not the basis is optimal, for any perturbation and any tolerance, and
    /// is within the perturbation's effect of the optimum when the basis is
    /// optimal. It is infinite when a column with a nonzero $r_j$ has an
    /// infinite bound on the side $r_j$ points to.
    ///
    /// The sum is rounded, so [`DualBound::value`] adds the bound on that
    /// rounding error, $k \varepsilon S$, with $\varepsilon$ the machine
    /// epsilon,
    ///
    /// $$
    /// S = \sum_j \Bigl(\lvert c_j \rvert + \sum_i \lvert a_{ij} y_i \rvert\Bigr)
    ///   \max(\lvert l_j \rvert, \lvert u_j \rvert) +
    ///   \sum_i \lvert y_i \rvert \max\bigl(\lvert r^{\text{lo}}_ i \rvert, \lvert r^{\text{hi}}_ i \rvert\bigr)
    /// $$
    ///
    /// with an infinite bound counting as 0, and $k$ the length of the longest
    /// chain of additions: the $m + 2$ terms of one reduced cost, a chunk of
    /// 4096 columns, the chunk sums and the $m$ row terms. Each reduced cost
    /// carries the error bound
    /// $(m + 2) \thinspace \varepsilon \max_j \bigl(\lvert c_j \rvert + \sum_i \lvert a_{ij} y_i \rvert\bigr)$.
    #[must_use]
    pub(crate) fn dual_bound(&self) -> DualBound {
        let (m, n) = (self.m, self.n);
        let mut y = self.duals();
        for (i, yi) in y.iter_mut().enumerate() {
            let (lo, hi) = (self.lo[n + i], self.hi[n + i]);
            // The slack term is min over s in [lo, hi] of y_i s in the
            // minimisation form: y_i > 0 needs a finite lower bound.
            if (*yi > 0.0 && !lo.is_finite()) || (*yi < 0.0 && !hi.is_finite()) {
                *yi = 0.0;
            }
        }
        // Per chunk: the sum of the column terms, the sum of their magnitudes
        // for the error bound, and the largest magnitude of a reduced cost's own
        // terms; then the reduced costs.
        let this = self;
        let y_ref = &y;
        let parts: Vec<(f64, f64, f64, Vec<f64>)> = chunked(n, |start, end| {
            let mut sum = 0.0;
            let mut size = 0.0;
            let mut widest = 0.0_f64;
            let mut r = Vec::with_capacity(end - start);
            for j in start..end {
                let column = &this.a[j * m..(j + 1) * m];
                let mut ay = 0.0;
                let mut ay_abs = 0.0;
                for i in 0..m {
                    ay += column[i] * y_ref[i];
                    ay_abs += (column[i] * y_ref[i]).abs();
                }
                let rj = this.cost[j] + ay;
                let reach = finite_or(this.lo[j].abs(), 0.0).max(finite_or(this.hi[j].abs(), 0.0));
                let term = if rj > 0.0 {
                    rj * this.hi[j]
                } else if rj < 0.0 {
                    rj * this.lo[j]
                } else {
                    0.0
                };
                sum += term;
                size += (this.cost[j].abs() + ay_abs) * reach;
                widest = widest.max(this.cost[j].abs() + ay_abs);
                r.push(rj);
            }
            vec![(sum, size, widest, r)]
        });
        let chunks = parts.len();
        let mut value = 0.0;
        let mut size = 0.0;
        let mut widest = 0.0_f64;
        let mut reduced_costs = Vec::with_capacity(n);
        for (sum, s, w, r) in parts {
            value += sum;
            size += s;
            widest = widest.max(w);
            reduced_costs.extend(r);
        }
        for (i, &yi) in y.iter().enumerate() {
            let (lo, hi) = (self.lo[n + i], self.hi[n + i]);
            // max over s of -y_i s.
            let term = if yi > 0.0 {
                -yi * lo
            } else if yi < 0.0 {
                -yi * hi
            } else {
                0.0
            };
            value += term;
            size += yi.abs() * finite_or(lo.abs(), 0.0).max(finite_or(hi.abs(), 0.0));
        }
        let chain = (m + 2 + CHUNK + chunks + m) as f64;
        let error = chain * f64::EPSILON * size;
        DualBound {
            value: value + error,
            reduced_costs,
            reduced_cost_error: (m + 2) as f64 * f64::EPSILON * widest,
        }
    }

    /// Column $j$ of the matrix, $m$ entries.
    #[must_use]
    pub fn column(&self, j: usize) -> &[f64] {
        &self.a[j * self.m..(j + 1) * self.m]
    }

    /// The scale the $10^{-9}$ tolerance of row $i$ is built on, see the
    /// [module](self) documentation.
    #[must_use]
    pub(crate) fn row_tolerance(&self, i: usize) -> f64 {
        self.tol[self.n + i]
    }

    // ----- linear algebra -----

    /// Column of variable $j$ into `out`: a stored column, or $-e_i$ for the
    /// slack of row $i$.
    fn load_column(&self, j: usize, out: &mut [f64]) {
        if j < self.n {
            out.copy_from_slice(&self.a[j * self.m..(j + 1) * self.m]);
        } else {
            out.fill(0.0);
            out[j - self.n] = -1.0;
        }
    }

    /// Rebuilds $B^{-1}$ from the basis by Gauss-Jordan elimination with
    /// partial pivoting, then the basic values.
    ///
    /// A basis whose column at some position depends on the others, to the
    /// pivot tolerance, is repaired: the slack of the first row not in the basis
    /// that makes it factorise takes that position, and the column leaves at the
    /// bound nearer its value. This happens when rounding over many updates of
    /// $B^{-1}$ let a nearly dependent column in.
    fn refactor(&mut self) -> Result<(), Error> {
        let (m, n) = (self.m, self.n);
        let mut repairs = 0;
        while let Err(position) = self.factorise() {
            if repairs >= m {
                return Err(Error::Singular);
            }
            repairs += 1;
            let out = self.basis[position];
            let value = self.xb[position];
            let mut repaired = false;
            for i in 0..m {
                if self.status[n + i] == Status::Basic {
                    continue;
                }
                self.basis[position] = n + i;
                if self.factorise().is_ok() {
                    self.status[n + i] = Status::Basic;
                    self.status[out] = if self.lo[out].is_finite()
                        && (!self.hi[out].is_finite()
                            || (value - self.lo[out]).abs() <= (self.hi[out] - value).abs())
                    {
                        Status::Lower
                    } else if self.hi[out].is_finite() {
                        Status::Upper
                    } else {
                        Status::Free
                    };
                    repaired = true;
                    break;
                }
            }
            if !repaired {
                self.basis[position] = out;
                return Err(Error::Singular);
            }
        }
        self.since_refactor = 0;
        self.recompute_basic_values();
        Ok(())
    }

    /// Gauss-Jordan elimination of the basis into $B^{-1}$, or the position of a
    /// basic column with no pivot above [`TOL_SINGULAR`].
    fn factorise(&mut self) -> Result<(), usize> {
        let m = self.m;
        if m == 0 {
            return Ok(());
        }
        let w = 2 * m;
        let mut aug = vec![0.0; m * w];
        let mut column = vec![0.0; m];
        for (k, &j) in self.basis.iter().enumerate() {
            self.load_column(j, &mut column);
            for i in 0..m {
                aug[i * w + k] = column[i];
            }
        }
        for i in 0..m {
            aug[i * w + m + i] = 1.0;
        }
        for c in 0..m {
            let mut p = c;
            let mut best = aug[c * w + c].abs();
            for i in c + 1..m {
                let v = aug[i * w + c].abs();
                if v > best {
                    best = v;
                    p = i;
                }
            }
            if best < TOL_SINGULAR {
                return Err(c);
            }
            if p != c {
                for k in 0..w {
                    aug.swap(c * w + k, p * w + k);
                }
            }
            let pivot = aug[c * w + c];
            for k in 0..w {
                aug[c * w + k] /= pivot;
            }
            for i in 0..m {
                if i != c {
                    let f = aug[i * w + c];
                    if f != 0.0 {
                        for k in 0..w {
                            aug[i * w + k] -= f * aug[c * w + k];
                        }
                    }
                }
            }
        }
        for i in 0..m {
            self.binv[i * m..(i + 1) * m].copy_from_slice(&aug[i * w + m..(i + 1) * w]);
        }
        Ok(())
    }

    /// $x_B = -B^{-1} (N x_N)$, with $N x_N$ summed per chunk and the chunk
    /// sums added in order.
    fn recompute_basic_values(&mut self) {
        let m = self.m;
        let n = self.n;
        let parts: Vec<Vec<f64>> = {
            let this = &*self;
            let chunks = n.div_ceil(CHUNK);
            let one = |c: usize| {
                let mut v = vec![0.0; m];
                for j in c * CHUNK..((c + 1) * CHUNK).min(n) {
                    if this.status[j] == Status::Basic {
                        continue;
                    }
                    let x = this.nonbasic_value(j);
                    if x != 0.0 {
                        let column = &this.a[j * m..(j + 1) * m];
                        for i in 0..m {
                            v[i] += column[i] * x;
                        }
                    }
                }
                v
            };
            #[cfg(feature = "rayon")]
            if chunks >= PARALLEL_FROM_CHUNKS {
                use rayon::prelude::*;
                (0..chunks).into_par_iter().map(one).collect()
            } else {
                (0..chunks).map(one).collect()
            }
            #[cfg(not(feature = "rayon"))]
            {
                (0..chunks).map(one).collect()
            }
        };
        let mut v = vec![0.0; m];
        for part in &parts {
            for i in 0..m {
                v[i] += part[i];
            }
        }
        for (i, vi) in v.iter_mut().enumerate() {
            if self.status[n + i] != Status::Basic {
                *vi -= self.nonbasic_value(n + i);
            }
        }
        for r in 0..m {
            let row = &self.binv[r * m..(r + 1) * m];
            let mut s = 0.0;
            for i in 0..m {
                s += row[i] * v[i];
            }
            self.xb[r] = -s;
        }
    }

    /// $y = B^{-\top} q_B$.
    fn duals(&self) -> Vec<f64> {
        let m = self.m;
        let mut y = vec![0.0; m];
        for (r, &b) in self.basis.iter().enumerate() {
            let c = self.q[b];
            if c != 0.0 {
                let row = &self.binv[r * m..(r + 1) * m];
                for k in 0..m {
                    y[k] += c * row[k];
                }
            }
        }
        y
    }

    /// Flip every non-basic variable whose reduced cost has the wrong sign
    /// beyond the dual tolerance to its other bound.
    fn restore_dual_feasibility(&mut self) -> Result<(), Error> {
        let m = self.m;
        let n = self.n;
        let y = self.duals();
        let this = &*self;
        let wrong: Vec<usize> = chunked(n, |start, end| {
            let mut out = Vec::new();
            for j in start..end {
                let st = this.status[j];
                if st == Status::Basic || this.lo[j] == this.hi[j] {
                    continue;
                }
                let column = &this.a[j * m..(j + 1) * m];
                let mut ay = 0.0;
                for i in 0..m {
                    ay += column[i] * y[i];
                }
                if this.wrong_sign(st, this.q[j] - ay) {
                    out.push(j);
                }
            }
            out
        });
        let mut wrong = wrong;
        for (i, &yi) in y.iter().enumerate() {
            let j = n + i;
            let st = self.status[j];
            if st != Status::Basic
                && self.lo[j] != self.hi[j]
                && self.wrong_sign(st, self.q[j] + yi)
            {
                wrong.push(j);
            }
        }
        let mut changed = false;
        for j in wrong {
            let flipped = match self.status[j] {
                Status::Lower if self.hi[j].is_finite() => Status::Upper,
                Status::Upper if self.lo[j].is_finite() => Status::Lower,
                _ => {
                    // A slack with an infinite bound cannot flip. Its cost is
                    // shifted to make its reduced cost zero, and the bound of
                    // the relaxation widened by the most the shift can change
                    // the objective.
                    let reach = if j >= n {
                        self.row_extent[j - n]
                    } else {
                        f64::INFINITY
                    };
                    if !reach.is_finite() {
                        return Err(Error::DualInfeasible);
                    }
                    let d = if j >= n {
                        self.q[j] + y[j - n]
                    } else {
                        return Err(Error::DualInfeasible);
                    };
                    self.q[j] -= d;
                    self.bound_margin += d.abs() * reach;
                    continue;
                }
            };
            self.status[j] = flipped;
            changed = true;
        }
        if changed {
            self.recompute_basic_values();
        }
        Ok(())
    }

    /// Whether a reduced cost is on the wrong side of zero for its bound by
    /// more than Harris's rule allows (the dual tolerance) and rounding (a
    /// further factor of 10).
    fn wrong_sign(&self, status: Status, d: f64) -> bool {
        let tol = 10.0 * self.dual_tol;
        match status {
            Status::Lower => d < -tol,
            Status::Upper => d > tol,
            Status::Free => d.abs() > tol,
            Status::Basic => false,
        }
    }

    /// The scan of the pivot row: candidates for entering, for a leaving
    /// variable that must move up (`increase`) or down.
    fn candidates(&self, rho: &[f64], y: &[f64], increase: bool) -> Vec<Candidate> {
        let m = self.m;
        let n = self.n;
        let sign = if increase { -1.0 } else { 1.0 };
        let consider = |j: usize, alpha: f64, d: f64| -> Option<Candidate> {
            let st = self.status[j];
            if st == Status::Basic || self.lo[j] == self.hi[j] {
                return None;
            }
            let t = sign * alpha;
            let (eligible, signed_d) = match st {
                Status::Lower => (t > TOL_PIVOT_ABS, d.max(0.0)),
                Status::Upper => (t < -TOL_PIVOT_ABS, (-d).max(0.0)),
                Status::Free => (t.abs() > TOL_PIVOT_ABS, 0.0),
                Status::Basic => (false, 0.0),
            };
            if !eligible {
                return None;
            }
            let width = self.hi[j] - self.lo[j];
            let weight = if width.is_finite() {
                t.abs() * width
            } else {
                f64::INFINITY
            };
            Some(Candidate {
                j,
                d: signed_d,
                ratio: signed_d / t.abs(),
                t,
                weight,
                flip: false,
            })
        };
        let blocked = n / 4 * 4;
        let level = epistat_kernels::level();
        let mut out = chunked(n, |start, end| {
            epistat_kernels::run(
                level,
                #[inline(always)]
                || {
                    let mut v = Vec::new();
                    let mut j = start;
                    while j < end {
                        if j % 4 == 0 && j + 4 <= end.min(blocked) {
                            // `start` is a multiple of `CHUNK`, so a block never
                            // straddles two chunks.
                            if self.status[j..j + 4].iter().any(|&s| s != Status::Basic) {
                                let block = &self.a_blocks[j * m..(j + 4) * m];
                                let (alpha, ay) = block_dots(block, rho, y);
                                for lane in 0..4 {
                                    if self.status[j + lane] == Status::Basic {
                                        continue;
                                    }
                                    if let Some(c) =
                                        consider(j + lane, alpha[lane], self.q[j + lane] - ay[lane])
                                    {
                                        v.push(c);
                                    }
                                }
                            }
                            j += 4;
                            continue;
                        }
                        if self.status[j] != Status::Basic {
                            let column = &self.a[j * m..(j + 1) * m];
                            let mut alpha = 0.0;
                            let mut ay = 0.0;
                            for i in 0..m {
                                alpha += rho[i] * column[i];
                                ay += y[i] * column[i];
                            }
                            if let Some(c) = consider(j, alpha, self.q[j] - ay) {
                                v.push(c);
                            }
                        }
                        j += 1;
                    }
                    v
                },
            )
        });
        for i in 0..m {
            let j = n + i;
            if let Some(c) = consider(j, -rho[i], self.q[j] + y[i]) {
                out.push(c);
            }
        }
        out
    }

    /// The bound flipping ratio test. Marks the candidates to flip and returns
    /// the entering candidate, or `None` when the row cannot be repaired.
    fn ratio_test(cands: &mut [Candidate], mut slope: f64, tol: f64) -> Option<Candidate> {
        let mut start = 0;
        let mut end = cands.len();
        loop {
            let len = end - start;
            if len == 0 {
                return None;
            }
            if len <= 32 {
                let slice = &mut cands[start..end];
                slice.sort_by(candidate_order);
                for c in slice.iter_mut() {
                    if slope - c.weight > tol {
                        slope -= c.weight;
                        c.flip = true;
                    } else {
                        return Some(*c);
                    }
                }
                return None;
            }
            let mid = len / 2;
            cands[start..end].select_nth_unstable_by(mid, candidate_order);
            let lower: f64 = cands[start..start + mid].iter().map(|c| c.weight).sum();
            if slope - lower > tol {
                for c in &mut cands[start..start + mid] {
                    c.flip = true;
                }
                slope -= lower;
                start += mid;
            } else {
                end = start + mid;
            }
        }
    }

    /// Solves from the current basis.
    ///
    /// Starts by computing the basic values again, so bound changes made since
    /// the last solve take effect, after a refactorisation when the basis was
    /// restored or has had 40 pivots since the last one. `deadline`, when given,
    /// is checked once per pivot.
    ///
    /// # Errors
    /// See [`Error`]. After `Infeasible` the basis is dual feasible
    /// and can be reused after the bounds change back.
    pub fn solve(&mut self, deadline: Option<Instant>) -> Result<(), Error> {
        let limit = 100 * (self.m + self.n) + 1000;
        self.solve_within(deadline, limit)
    }

    /// [`Self::solve`] with at most `limit` pivots.
    ///
    /// # Errors
    /// As [`Self::solve`], with [`Error::IterationLimit`] after `limit`
    /// pivots. The basis is then dual feasible but not primal feasible, and
    /// [`Self::dual_bound`] is still a valid bound.
    pub(crate) fn solve_within(
        &mut self,
        deadline: Option<Instant>,
        limit: usize,
    ) -> Result<(), Error> {
        let (m, n) = (self.m, self.n);
        if self.since_refactor >= REFACTOR_EVERY {
            self.refactor()?;
        } else {
            self.recompute_basic_values();
        }
        self.restore_dual_feasibility()?;
        let mut pivots = 0_usize;
        let mut degenerate_run = 0_usize;
        let mut bland = false;
        let mut col = vec![0.0; m];
        let mut a_q = vec![0.0; m];
        loop {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return Err(Error::TimeLimit);
            }
            if self.since_refactor >= REFACTOR_EVERY {
                self.refactor()?;
                self.restore_dual_feasibility()?;
            }
            // Leaving position.
            let mut leave: Option<(usize, f64)> = None;
            for r in 0..m {
                let b = self.basis[r];
                let v = self.xb[r];
                let violation = if v < self.lo[b] - self.tol[b] {
                    self.lo[b] - v
                } else if v > self.hi[b] + self.tol[b] {
                    v - self.hi[b]
                } else {
                    continue;
                };
                let score = if bland {
                    -(b as f64)
                } else {
                    violation / self.tol[b]
                };
                let better = match leave {
                    None => true,
                    Some((best_r, best)) => {
                        score > best || (score == best && b < self.basis[best_r])
                    }
                };
                if better {
                    leave = Some((r, score));
                }
            }
            let Some((r, _)) = leave else {
                return Ok(());
            };
            pivots += 1;
            self.iterations += 1;
            if pivots > limit {
                return Err(Error::IterationLimit);
            }
            let p = self.basis[r];
            let increase = self.xb[r] < self.lo[p];
            let target = if increase { self.lo[p] } else { self.hi[p] };
            let slope0 = (target - self.xb[r]).abs();

            let rho: Vec<f64> = self.binv[r * m..(r + 1) * m].to_vec();
            let y = self.duals();
            let mut cands = self.candidates(&rho, &y, increase);
            let t_max = cands.iter().fold(0.0_f64, |acc, c| acc.max(c.t.abs()));
            cands.retain(|c| c.t.abs() >= REL_PIVOT * t_max);
            if cands.is_empty() {
                if self.since_refactor > 0 {
                    self.refactor()?;
                    continue;
                }
                return Err(Error::Infeasible);
            }

            let entering = if bland {
                let min_ratio = cands.iter().fold(f64::INFINITY, |acc, c| acc.min(c.ratio));
                let lowest = cands
                    .iter()
                    .filter(|c| c.ratio <= min_ratio + self.dual_tol * 1e-3)
                    .min_by_key(|c| c.j);
                let Some(&c) = lowest else {
                    return Err(Error::Infeasible);
                };
                c
            } else {
                let Some(e) = Self::ratio_test(&mut cands, slope0, self.tol[p]) else {
                    if self.since_refactor > 0 {
                        self.refactor()?;
                        continue;
                    }
                    return Err(Error::Infeasible);
                };
                // Harris's rule: no candidate that is not flipped may end with a
                // reduced cost more than the dual tolerance on the wrong side, so
                // the step is at most the smallest of `(d + tol) / |t|` over them,
                // and among those within it the largest pivot enters.
                let step_max = cands
                    .iter()
                    .filter(|c| !c.flip)
                    .map(|c| (c.d + self.dual_tol) / c.t.abs())
                    .fold(f64::INFINITY, f64::min);
                let mut best = e;
                for c in cands.iter().filter(|c| !c.flip && c.ratio <= step_max) {
                    if c.t.abs() > best.t.abs() || (c.t.abs() == best.t.abs() && c.j < best.j) {
                        best = *c;
                    }
                }
                best
            };

            // Flips.
            if !bland {
                let mut delta_b = vec![0.0; m];
                let mut any = false;
                for c in cands.iter().filter(|c| c.flip && c.j != entering.j) {
                    let delta = match self.status[c.j] {
                        Status::Lower => {
                            self.status[c.j] = Status::Upper;
                            self.hi[c.j] - self.lo[c.j]
                        }
                        Status::Upper => {
                            self.status[c.j] = Status::Lower;
                            self.lo[c.j] - self.hi[c.j]
                        }
                        _ => continue,
                    };
                    any = true;
                    if c.j < n {
                        let column = &self.a[c.j * m..(c.j + 1) * m];
                        for i in 0..m {
                            delta_b[i] += column[i] * delta;
                        }
                    } else {
                        delta_b[c.j - n] -= delta;
                    }
                }
                if any {
                    for k in 0..m {
                        let row = &self.binv[k * m..(k + 1) * m];
                        let mut s = 0.0;
                        for i in 0..m {
                            s += row[i] * delta_b[i];
                        }
                        self.xb[k] -= s;
                    }
                }
            }

            // Pivot.
            let q = entering.j;
            self.load_column(q, &mut col);
            for (k, aq) in a_q.iter_mut().enumerate() {
                let row = &self.binv[k * m..(k + 1) * m];
                let mut s = 0.0;
                for i in 0..m {
                    s += row[i] * col[i];
                }
                *aq = s;
            }
            let alpha_r = a_q[r];
            let from_row = if q < n {
                let column = &self.a[q * m..(q + 1) * m];
                let mut s = 0.0;
                for i in 0..m {
                    s += rho[i] * column[i];
                }
                s
            } else {
                -rho[q - n]
            };
            // The pivot element is computed from the row and from the column. The
            // two may differ by the rounding error of up to `REFACTOR_EVERY`
            // updates, each at most `1.1e-16 / REL_PIVOT`, which is below `1e-7`
            // in relative terms.
            if alpha_r.abs() < TOL_PIVOT_ABS
                || (alpha_r - from_row).abs() > 1e-7 * (1.0 + alpha_r.abs())
            {
                if self.since_refactor > 0 {
                    self.refactor()?;
                    self.restore_dual_feasibility()?;
                    continue;
                }
                return Err(Error::Singular);
            }
            let x_q0 = self.nonbasic_value(q);
            let delta_q = (self.xb[r] - target) / alpha_r;
            for (xb, aq) in self.xb.iter_mut().zip(&a_q) {
                *xb -= aq * delta_q;
            }
            self.xb[r] = x_q0 + delta_q;
            // B^{-1} update.
            let inv_pivot = 1.0 / alpha_r;
            for k in 0..m {
                self.binv[r * m + k] *= inv_pivot;
            }
            let pivot_row: Vec<f64> = self.binv[r * m..(r + 1) * m].to_vec();
            for (i, &f) in a_q.iter().enumerate() {
                if i != r && f != 0.0 {
                    let row = &mut self.binv[i * m..(i + 1) * m];
                    for (rk, pk) in row.iter_mut().zip(&pivot_row) {
                        *rk -= f * pk;
                    }
                }
            }
            self.basis[r] = q;
            self.status[q] = Status::Basic;
            self.status[p] = if increase || self.lo[p] == self.hi[p] {
                Status::Lower
            } else {
                Status::Upper
            };
            self.since_refactor += 1;

            if entering.ratio <= self.dual_tol {
                degenerate_run += 1;
                if degenerate_run >= BLAND_AFTER_DEGENERATE {
                    bland = true;
                }
            } else {
                degenerate_run = 0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use epistat_testkit::SplitMix64 as Rng;

    const INF: f64 = f64::INFINITY;

    /// The block's two sums from one pass, at every level, have the bits of
    /// one pass per vector, each sum in the order of the rows.
    #[test]
    fn the_paired_block_dots_are_two_single_passes_at_every_level() {
        fn one(block: &[f64], x: &[f64]) -> [f64; 4] {
            let mut sum = [0.0_f64; 4];
            for (&xi, row) in x.iter().zip(block.as_chunks::<4>().0) {
                for lane in 0..4 {
                    sum[lane] += xi * row[lane];
                }
            }
            sum
        }
        for m in [0, 1, 3, 9, 130] {
            let value =
                |i: usize, k: u64| ((i as u64 * 2_654_435_761 + k) % 1_009) as f64 / 7.0 - 70.0;
            let block: Vec<f64> = (0..4 * m).map(|i| value(i, 1)).collect();
            let x: Vec<f64> = (0..m).map(|i| value(i, 2)).collect();
            let y: Vec<f64> = (0..m).map(|i| value(i, 3)).collect();
            let want = (one(&block, &x), one(&block, &y));
            let got = epistat_kernels::same_at_every_level(|level| {
                epistat_kernels::run(level, || block_dots(&block, &x, &y))
            });
            assert_eq!(got.0.map(f64::to_bits), want.0.map(f64::to_bits));
            assert_eq!(got.1.map(f64::to_bits), want.1.map(f64::to_bits));
        }
    }

    /// The pivot-row scan one column at a time.
    fn candidates_by_column(
        lp: &BoundedSimplex,
        rho: &[f64],
        y: &[f64],
        increase: bool,
    ) -> Vec<Candidate> {
        let (m, n) = (lp.m, lp.n);
        let sign = if increase { -1.0 } else { 1.0 };
        let mut out = Vec::new();
        for j in 0..n {
            if lp.status[j] == Status::Basic || lp.lo[j] == lp.hi[j] {
                continue;
            }
            let column = &lp.a[j * m..(j + 1) * m];
            let (mut alpha, mut ay) = (0.0, 0.0);
            for i in 0..m {
                alpha += rho[i] * column[i];
                ay += y[i] * column[i];
            }
            let (t, d) = (sign * alpha, lp.q[j] - ay);
            let (eligible, signed_d) = match lp.status[j] {
                Status::Lower => (t > TOL_PIVOT_ABS, d.max(0.0)),
                Status::Upper => (t < -TOL_PIVOT_ABS, (-d).max(0.0)),
                _ => (t.abs() > TOL_PIVOT_ABS, 0.0),
            };
            if eligible {
                let width = lp.hi[j] - lp.lo[j];
                out.push(Candidate {
                    j,
                    d: signed_d,
                    ratio: signed_d / t.abs(),
                    t,
                    weight: if width.is_finite() {
                        t.abs() * width
                    } else {
                        f64::INFINITY
                    },
                    flip: false,
                });
            }
        }
        out
    }

    #[test]
    fn the_blocked_scan_equals_the_column_scan() {
        let mut rng = Rng::new(23);
        for trial in 0..60 {
            let m = 1 + trial % 9;
            let n = 3 + trial % 14;
            let columns: Vec<f64> = (0..n * m)
                .map(|_| {
                    if rng.uniform(0.0, 1.0) < 0.3 {
                        0.0
                    } else {
                        rng.uniform(-1.0, 2.0)
                    }
                })
                .collect();
            let cost: Vec<f64> = (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let hi: Vec<f64> = (0..n).map(|j| if j % 5 == 0 { 0.0 } else { 3.0 }).collect();
            let mut lp = BoundedSimplex::new(
                m,
                &columns,
                &cost,
                &vec![0.0; n],
                &hi,
                &vec![-INF; m],
                &vec![1.0; m],
            )
            .unwrap();
            for pivots in [0usize, 1, 3] {
                let _ = lp.solve_within(None, pivots);
                let rho: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
                let y = lp.duals();
                for increase in [false, true] {
                    let mut got = lp.candidates(&rho, &y, increase);
                    got.retain(|c| c.j < lp.n);
                    let want = candidates_by_column(&lp, &rho, &y, increase);
                    assert_eq!(got.len(), want.len(), "trial {trial}");
                    for (g, w) in got.iter().zip(&want) {
                        assert_eq!(g.j, w.j);
                        assert_eq!(g.d.to_bits(), w.d.to_bits());
                        assert_eq!(g.ratio.to_bits(), w.ratio.to_bits());
                        assert_eq!(g.t.to_bits(), w.t.to_bits());
                        assert_eq!(g.weight.to_bits(), w.weight.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn small_example_with_a_bound_flip() {
        // max x0 + x1 + x2  s.t.  x0 + 2 x1 + 3 x2 <= 4,  x in [0, 1]^3
        let mut lp = BoundedSimplex::new(
            1,
            &[1.0, 2.0, 3.0],
            &[1.0, 1.0, 1.0],
            &[0.0; 3],
            &[1.0; 3],
            &[-INF],
            &[4.0],
        )
        .unwrap();
        lp.solve(None).unwrap();
        // x0 = x1 = 1, x2 = 1/3.
        assert!((lp.objective() - (2.0 + 1.0 / 3.0)).abs() < 1e-9);
    }

    #[test]
    fn infeasible_rows_are_reported() {
        let mut lp = BoundedSimplex::new(
            1,
            &[1.0, 1.0],
            &[1.0, 1.0],
            &[0.0; 2],
            &[1.0; 2],
            &[3.0],
            &[INF],
        )
        .unwrap();
        assert_eq!(lp.solve(None), Err(Error::Infeasible));
    }

    #[test]
    fn invalid_input_is_an_error() {
        let bad = BoundedSimplex::new(1, &[1.0], &[1.0], &[1.0], &[0.0], &[0.0], &[1.0]);
        assert!(matches!(bad, Err(Error::Input(_))));
        let bad = BoundedSimplex::new(1, &[f64::NAN], &[1.0], &[0.0], &[1.0], &[0.0], &[1.0]);
        assert!(matches!(bad, Err(Error::Input(_))));
        let bad = BoundedSimplex::new(1, &[1.0, 1.0], &[1.0], &[0.0], &[1.0], &[0.0], &[1.0]);
        assert!(matches!(bad, Err(Error::Input(_))));
    }

    /// Compare with the primal simplex of this crate on random equality
    /// programs: $\max c^\top x$ subject to $A x = g$, $x \ge 0$ has the form
    /// of this module's programs with equality rows, lower bound 0 and no upper
    /// bound.
    #[test]
    fn agrees_with_the_primal_simplex() {
        use crate::simplex::DenseSimplex;
        let mut rng = Rng::new(7);
        let mut compared = 0;
        for trial in 0..200 {
            let m = 1 + (trial % 4);
            let n = m + 2 + (trial % 7);
            let columns: Vec<Vec<f64>> = (0..n)
                .map(|_| (0..m).map(|_| rng.uniform(-1.0, 2.0)).collect())
                .collect();
            let x0: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 1.0)).collect();
            let g: Vec<f64> = (0..m)
                .map(|i| (0..n).map(|j| columns[j][i] * x0[j]).sum())
                .collect();
            // A cost that is bounded: below a_j'y for some y.
            let y: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let cost: Vec<f64> = columns
                .iter()
                .map(|c| c.iter().zip(&y).map(|(a, y)| a * y).sum::<f64>() - rng.uniform(0.0, 1.0))
                .collect();
            let mut primal = DenseSimplex::new(&columns, &g).unwrap();
            primal.set_cost(&cost);
            let Ok(()) = primal.solve() else { continue };
            let flat: Vec<f64> = columns.iter().flatten().copied().collect();
            // Large finite upper bounds keep every starting basis dual feasible.
            let mut lp =
                BoundedSimplex::new(m, &flat, &cost, &vec![0.0; n], &vec![1e3; n], &g, &g).unwrap();
            lp.solve(None).unwrap();
            assert!(
                (lp.objective() - primal.objective()).abs() < 1e-7,
                "trial {trial}: {} vs {}",
                lp.objective(),
                primal.objective()
            );
            compared += 1;
        }
        assert!(compared > 100);
    }

    /// The dual bound is at least the optimum at every basis the dual simplex
    /// passes through, with and without the perturbation, and at the optimum it
    /// is at most the solved value, which is within the perturbation's largest
    /// effect of the optimum. The optimum is the primal
    /// simplex's, on random programs with equality rows as in
    /// `agrees_with_the_primal_simplex`.
    #[test]
    fn dual_bound_holds_at_every_basis() {
        use crate::simplex::DenseSimplex;
        let mut rng = Rng::new(19);
        let mut compared = 0;
        for trial in 0..200 {
            let m = 1 + (trial % 4);
            let n = m + 2 + (trial % 7);
            let columns: Vec<Vec<f64>> = (0..n)
                .map(|_| (0..m).map(|_| rng.uniform(-1.0, 2.0)).collect())
                .collect();
            let x0: Vec<f64> = (0..n).map(|_| rng.uniform(0.0, 1.0)).collect();
            let g: Vec<f64> = (0..m)
                .map(|i| (0..n).map(|j| columns[j][i] * x0[j]).sum())
                .collect();
            let y: Vec<f64> = (0..m).map(|_| rng.uniform(-1.0, 1.0)).collect();
            let cost: Vec<f64> = columns
                .iter()
                .map(|c| c.iter().zip(&y).map(|(a, y)| a * y).sum::<f64>() - rng.uniform(0.0, 1.0))
                .collect();
            let mut primal = DenseSimplex::new(&columns, &g).unwrap();
            primal.set_cost(&cost);
            let Ok(()) = primal.solve() else { continue };
            let optimum = primal.objective();
            let flat: Vec<f64> = columns.iter().flatten().copied().collect();
            for perturb in [false, true] {
                for limit in 0..8 {
                    let mut lp =
                        BoundedSimplex::new(m, &flat, &cost, &vec![0.0; n], &vec![1e3; n], &g, &g)
                            .unwrap();
                    if perturb {
                        lp.perturb_costs();
                    }
                    let finished = lp.solve_within(None, limit);
                    let bound = lp.dual_bound().value;
                    assert!(
                        bound >= optimum - 1e-9,
                        "trial {trial}: {bound} < {optimum}"
                    );
                    if finished.is_ok() {
                        // The solved value with the perturbation is at most the
                        // optimum plus the perturbation's largest effect.
                        assert!(bound <= lp.relaxation_bound() + 1e-7, "trial {trial}");
                        assert!(
                            lp.relaxation_bound() <= optimum + lp.perturbation_total() + 1e-7,
                            "trial {trial}"
                        );
                    }
                }
            }
            compared += 1;
        }
        assert!(compared > 100);
    }

    /// A column with $u \le 0$ has a negative perturbation that adds
    /// $\varepsilon x \ge 0$ to the solved value, so it adds to the largest
    /// effect too. Here the optimum, 6, has $x_0 = 0$ and $x_1 = 3$, and the
    /// solved value $6 + 3 \varepsilon_1$ is within the largest effect,
    /// $3 \varepsilon_1 + 2 \lvert \varepsilon_0 \rvert$, of it; with the signed
    /// perturbation that effect would be $3 \varepsilon_1 - 2 \lvert \varepsilon_0 \rvert$.
    #[test]
    fn a_negative_column_adds_to_the_largest_effect_of_the_perturbation() {
        let mut lp = BoundedSimplex::new(
            1,
            &[1.0, 1.0],
            &[1.0, 2.0],
            &[-2.0, 0.0],
            &[0.0, 3.0],
            &[-5.0],
            &[5.0],
        )
        .unwrap();
        lp.perturb_costs();
        assert!(lp.eps[0] < 0.0 && lp.eps[1] > 0.0);
        let total = lp.perturbation_total();
        assert_eq!(total, 2.0 * lp.eps[0].abs() + 3.0 * lp.eps[1]);
        lp.solve(None).unwrap();
        let optimum = 6.0;
        assert!((lp.objective() - optimum).abs() < 1e-12);
        assert!(lp.relaxation_bound() >= optimum);
        assert!(lp.relaxation_bound() <= optimum + total + 1e-12);
    }

    #[test]
    fn warm_start_after_bound_change_matches_a_fresh_solve() {
        let mut rng = Rng::new(11);
        let (m, n) = (3, 40);
        let columns: Vec<f64> = (0..m * n).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let cost: Vec<f64> = (0..n).map(|_| 1.0).collect();
        let row_hi = vec![0.3; m];
        let row_lo = vec![-0.3; m];
        let build = || {
            BoundedSimplex::new(
                m,
                &columns,
                &cost,
                &vec![0.0; n],
                &vec![1.0; n],
                &row_lo,
                &row_hi,
            )
            .unwrap()
        };
        let mut warm = build();
        warm.solve(None).unwrap();
        for step in 0..15 {
            let j = (step * 7) % n;
            let v = if step % 2 == 0 { 0.0 } else { 1.0 };
            warm.set_bounds(j, v, v).unwrap();
            let mut fresh = build();
            for s in 0..=step {
                let jj = (s * 7) % n;
                let vv = if s % 2 == 0 { 0.0 } else { 1.0 };
                fresh.set_bounds(jj, vv, vv).unwrap();
            }
            let a = warm.solve(None);
            let b = fresh.solve(None);
            assert_eq!(a.is_ok(), b.is_ok(), "step {step}");
            if a.is_ok() {
                assert!((warm.objective() - fresh.objective()).abs() < 1e-8);
            } else {
                break;
            }
        }
    }
}
