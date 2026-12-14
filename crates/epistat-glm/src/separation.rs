//! Separation in binomial models: whether the maximum likelihood estimate
//! exists, and which coefficients go to infinity when it does not.
//!
//! [`check`] decides it from the data alone, before any fit, as R's
//! `detectseparation::detect_separation` does. [`Glm::fit`](crate::Glm::fit)
//! runs it first for a binomial model, records the columns whose estimates
//! are infinite in the fit's diagnostics, and refuses the fit unless its
//! policy accepts separation.
//!
//! # Definitions
//!
//! Write $x_i$ for row $i$ of the design and give each row of positive
//! weight the sign $s_i = +1$ when its response is 1 and $-1$ when it is 0.
//! A row with a response strictly between 0 and 1, a proportion of several
//! trials, has both outcomes and enters twice, once with each sign. The
//! signed rows are $\bar x_i = s_i x_i$. Albert and Anderson \[1\] showed that
//! the maximum likelihood estimate of a binomial model with the logit link
//! (and the probit and complementary log-log links) is finite if and only if
//! no direction $d$ other than 0 has
//!
//! $$
//! \bar x_i^\top d \ge 0 \quad \text{for every signed row } i,
//! $$
//!
//! for along such a $d$ the log-likelihood never decreases. The data are
//! then *separated*: *completely* when some $d$ has every $\bar x_i^\top d > 0$, so
//! that every fitted probability goes to 0 or 1, and *quasi-completely*
//! otherwise. Columns that are combinations of earlier ones are aliased and
//! taken out first, as a fit takes them out, so that a direction of the null
//! space of the design does not count.
//!
//! # Algorithm
//!
//! Konis \[2\] finds a separating direction as the solution of the linear
//! programme
//!
//! $$
//! \max_d \sum_i \bar x_i^\top d \quad \text{subject to} \quad \bar x_i^\top d \ge 0 \text{ for every } i, \quad -1 \le d_j \le 1,
//! $$
//!
//! whose optimum is 0, at $d = 0$, exactly when the data are not separated.
//! It is solved here through its dual, which has one row per column of the
//! design and one column per signed row, the shape of
//! [`epistat_optim::simplex::DenseSimplex`]: with $\lambda_i = \mu_i - 1$,
//!
//! $$
//! \min_\mu \sum_j \Big\lvert \Big(\sum_i \mu_i \bar x_i\Big)_ j \Big\rvert \quad \text{subject to} \quad \mu_i \ge 1,
//! $$
//!
//! written with slacks $\sigma^{+}, \sigma^{-} \ge 0$ as
//! $\sum_i \lambda_i \bar x_i - \sigma^{+} + \sigma^{-} = -\sum_i \bar x_i$.
//! The optimal $d$ is the vector of duals of its equality rows. A
//! coefficient whose $d_j$ is positive goes to $+\infty$ and one whose $d_j$ is
//! negative to $-\infty$; the others stay finite. This is the rule of
//! `detect_separation`, on the same programme, so the signs agree with it
//! wherever the programme has one solution. Under complete separation the
//! separating directions form an open cone, and the signs of coefficients
//! that it does not fix, such as the intercept, are those of the solution
//! the simplex method reaches.
//!
//! $d_j$ is read as 0 when $\lvert d_j \rvert s_j \le 10^{-6}$, with $s_j$ the largest
//! $\lvert x_{ij} \rvert$ of column $j$, the most that column $j$ adds to a margin
//! $\bar x_i^\top d$. The simplex method stops when no reduced cost exceeds $10^{-9}$
//! of the largest cost, which is 1, so the duals are optimal to about
//! $10^{-9}$ times the conditioning of the final basis; $10^{-6}$ leaves three
//! orders of magnitude for it. `detect_separation` reads $\lvert d_j \rvert \le 10^{-4}$ as
//! 0 without the scale $s_j$, which misses a separating column measured in
//! large units, whose $d_j$ is about $1 / s_j$. The programme itself is
//! Konis's, with the box on $d$ in the design's own units, so that its
//! solution is the one `detect_separation` finds.
//!
//! The programmes are solved on a design whose columns are centred and
//! scaled, $\tilde x_j = (x_j - c_j) / h_j$ with $c_j$ the midpoint and $h_j$ the
//! half-range of column $j$ over the rows used, when the design has a
//! constant column $v$ to absorb the centres, and $\tilde x_j = x_j / s_j$
//! otherwise; the constant column becomes $\operatorname{sign}(v)$. This is the change of
//! variables $d = M \tilde d$ with
//!
//! $$
//! d_j = \tilde d_j / h_j, \qquad d_0 = \Big(\tilde d_0 - \operatorname{sign}(v) \sum_{j \ne 0} c_j \tilde d_j / h_j\Big) / \lvert v \rvert,
//! $$
//!
//! for the constant column 0, so $\bar x_i^\top d = \tilde x_i^\top \tilde d$ and every programme
//! below has the same solutions in $d$, the box rows becoming
//! $\lvert (M \tilde d)_ j \rvert \le 1$. A column such as a calendar year, about 2000 with a range of 20, is
//! otherwise nearly parallel to the constant column, and the bases of the
//! simplex method nearly singular.
//!
//! Separation is complete exactly when no $\mu \ge 0$ other than 0 has
//! $\sum_i \mu_i \bar x_i = 0$ (Gordan's theorem of the alternative \[3\]). This is
//! decided by phase one of the simplex method on $\sum_i \mu_i \tilde x_i = 0$,
//! $\sum_i \mu_i = 1$, $\mu \ge 0$, which is infeasible exactly when the separation
//! is complete.
//!
//! The same theorem decides whether one coefficient can go to infinity in
//! one direction without lowering the likelihood, which a profile
//! likelihood interval needs: some separating $d$ has $d_j > 0$ exactly when
//! $\sum_i \mu_i \bar x_i = -e_j$ has no solution $\mu \ge 0$ (Farkas's lemma \[3\]),
//! solved as $\sum_i \mu_i \tilde x_i = -M^\top e_j$.
//! [`SeparationCheck::limits`] gives the signs of one solution of Konis's
//! programme; the profile likelihood intervals ask
//! this question for each coefficient and direction. For a Poisson or
//! negative binomial outcome with the log link the same holds with a count
//! of 0 entering with sign $-1$ and a positive count with both signs
//! (Haberman \[5\]), so a coefficient of a group without events has its limit
//! at $-\infty$.
//!
//! With the log link a separated binomial outcome need not have an infinite
//! estimate, since the fitted probabilities are bounded by 1; [`check`]
//! describes the data, and [`Glm::fit`](crate::Glm::fit) does not refuse a
//! log-binomial fit for it.
//!
//! The programme has as many columns as distinct signed rows, a signed row
//! that repeats an earlier one adding nothing, and is solved by the dense
//! simplex method, whose pricing costs $p$ operations per column and pivot.
//! A binary or categorical design has few distinct rows. Leaving the repeats
//! out changes no pivot and so no bit of a result. It does not depend on the
//! number of threads.
//!
//! # A certificate from the fit
//!
//! [`Glm::fit_data`](crate::Glm::fit_data) fits first and runs the
//! programmes only when the fit does not already show that no direction
//! separates the rows. By Stiemke's theorem of the alternative \[3\], no
//! $d \ne 0$ has $\bar x_i^\top d \ge 0$ for every signed row exactly when some
//! $\mu \gt 0$ has $\sum_i \mu_i \bar x_i = 0$, the columns being independent. The
//! score of the fit is such a sum: with $g_i = \mu^{\prime}(\eta_i) / V(\mu_i)$ and
//! prior weight $w_i$, a binomial row has the multipliers
//! $w_i g_i y_i (1 - \mu_i)$ of $x_i$ and $w_i g_i (1 - y_i) \mu_i$ of $-x_i$, and a
//! count $w_i g_i y_i$ and $w_i g_i \mu_i$. They are positive where the signed
//! rows exist, and their sum over the signed rows is the score, 0 at the
//! maximum. One Newton correction with $H = X^\top W X$, the information the
//! fit's covariance inverts, gives multipliers $\mu^{\prime}$ with a residual
//! $r = \sum_i \mu_i^{\prime} \bar x_i$ at the level of rounding. Giving each signed row
//! the share $D_i$ of its row's working weight (half for a row that enters
//! twice), a further correction $D_i \bar x_i^\top H^{-1} r$ makes the sum
//! exactly 0, and since $D_i \bar x_i^\top H^{-1} \bar x_i \le 1$, a leverage, it keeps
//! every multiplier positive when
//!
//! $$
//! \sqrt{r^\top H^{-1} r} \lt \min_i \mu_i^{\prime} / \sqrt{D_i}.
//! $$
//!
//! The left side is bounded above by twice the sum of that norm, from the
//! fit's inverse, and $\sum_j e_j \sqrt{\lparen H^{-1} \rparen_{jj}}$, with
//! $e_j = \gamma_m \sum_i \mu_i^{\prime} \lvert x_{ij} \rvert$ the rounding bound of entry
//! $j$ of $r$, a sum over the $m$ signed rows \[6\]. The inverse is checked
//! along $r$ against $H$ itself. Under separation the multipliers of the
//! separated rows go to 0 with their fitted means at a bound, and no such
//! sum exists, so the bound fails and the programmes decide. The
//! certificate costs a few passes over the design, against the fit's
//! several passes that each form $X^\top W X$. It leaves every result as the
//! programmes give it: where it holds they find no separating direction.
//!
//! # References
//!
//! 1. Albert A, Anderson JA. On the existence of maximum likelihood
//!    estimates in logistic regression models. Biometrika. 1984;71(1):1-10.
//! 2. Konis K. Linear programming algorithms for detecting separated data
//!    in binary logistic regression models. DPhil thesis, University of
//!    Oxford; 2007.
//! 3. Schrijver A. Theory of Linear and Integer Programming. Chichester:
//!    Wiley; 1986. Section 7.3, Farkas's lemma and its variants.
//! 4. Kosmidis I, Schumacher D. detectseparation: detect and check for
//!    separation and infinite maximum likelihood estimates. R package
//!    version 0.3; 2022.
//! 5. Haberman SJ. The Analysis of Frequency Data. Chicago: University of
//!    Chicago Press; 1974. Theorem 2.3, the existence of maximum likelihood
//!    estimates in log-linear models.
//! 6. Higham NJ. Accuracy and Stability of Numerical Algorithms. 2nd ed.
//!    Philadelphia: SIAM; 2002. Chapter 4, the error of a sum.

use core::fmt;
use core::hash::{BuildHasherDefault, Hasher};
use std::collections::HashMap;
use std::collections::hash_map::Entry;

use epistat_core::InputError;
use epistat_optim::simplex::DenseSimplex;

use rayon::prelude::*;

use crate::columns::{column_slices, contiguous_copy, linear_predictor_into};
use crate::fit::exact_independent_columns;
use crate::{Error, GlmData, GlmFit};

/// A component of a separating direction at or below this, times its
/// column's scale, is read as 0, as the module documentation derives.
const ZERO: f64 = 1e-6;

/// The deviance tolerance of a fit at R's default, whose aliasing rule the
/// check applies.
const ALIAS_EPSILON: f64 = 1e-8;

/// Where the maximum likelihood estimate of one coefficient lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Limit {
    /// The estimate is finite.
    Finite,
    /// The estimate goes to $+\infty$.
    PlusInfinity,
    /// The estimate goes to $-\infty$.
    MinusInfinity,
}

impl fmt::Display for Limit {
    /// `finite`, `Inf` or `-Inf`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Finite => "finite",
            Self::PlusInfinity => "Inf",
            Self::MinusInfinity => "-Inf",
        })
    }
}

/// Whether, and how, the classes are separated.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// No direction separates the classes: the maximum likelihood estimate
    /// exists.
    NotSeparated,
    /// Some direction separates the classes, with some rows on its boundary.
    QuasiComplete,
    /// Some direction separates every row strictly.
    Complete,
}

impl fmt::Display for Kind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::NotSeparated => "none",
            Self::QuasiComplete => "quasi-complete",
            Self::Complete => "complete",
        })
    }
}

/// The result of [`check`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct SeparationCheck {
    /// Whether the classes are separated, and how.
    pub kind: Kind,
    /// Where each coefficient's estimate lies, `None` for an aliased column.
    pub limits: Vec<Option<Limit>>,
    /// The separating direction found by Konis's programme, in the units of
    /// the design, `None` for an aliased column. It is 0 when the classes
    /// are not separated.
    pub direction: Vec<Option<f64>>,
    /// The names of the columns, when the data had them.
    names: Option<Vec<String>>,
}

impl SeparationCheck {
    /// Whether the classes are separated, completely or quasi-completely.
    #[must_use]
    pub fn separated(&self) -> bool {
        self.kind != Kind::NotSeparated
    }

    /// The columns whose estimates are infinite, in order.
    #[must_use]
    pub fn infinite(&self) -> Vec<usize> {
        self.limits
            .iter()
            .enumerate()
            .filter(|(_, limit)| matches!(limit, Some(Limit::PlusInfinity | Limit::MinusInfinity)))
            .map(|(j, _)| j)
            .collect()
    }

    /// The name of each column: the data's column names, or `x0`, `x1`, ...
    /// when the data had none.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.names
            .clone()
            .unwrap_or_else(|| epistat_core::Coefficients::positional_names(self.limits.len()))
    }
}

impl fmt::Display for SeparationCheck {
    /// The kind of separation, then one line per column with where its
    /// estimate lies, as `detectseparation` prints it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Separation: {}", self.kind)?;
        let names = self.names();
        let width = names.iter().map(String::len).max().unwrap_or(0);
        for (name, limit) in names.iter().zip(&self.limits) {
            match limit {
                Some(limit) => writeln!(f, "{name:<width$}  {limit}")?,
                None => writeln!(f, "{name:<width$}  aliased")?,
            }
        }
        Ok(())
    }
}

/// How the response gives the signs of the rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rows {
    /// A binomial proportion in $[0, 1]$: 1 with sign $+1$, 0 with $-1$, and
    /// one strictly between with both.
    Binomial,
    /// A count: 0 with sign $-1$, a positive count with both.
    Count,
}

/// The rows of a response as the linear programmes see them, formed once
/// for all the questions a profile asks of them.
pub(crate) struct Signed {
    /// The distinct signed rows $\tilde x_i$ over the kept columns, on the centred
    /// and scaled design of the module documentation, one after another in
    /// the order of their first occurrence: the columns of the programmes,
    /// in column-major order. See [`Collapse`].
    rows: Vec<f64>,
    /// $-\sum_i \tilde x_i$ over every signed row, repeats included, added in row
    /// order: the right-hand side of Konis's programme.
    total: Vec<f64>,
    /// The largest $\lvert x_{ij} \rvert$ of each kept column over the rows used, 1 for a
    /// column of zeros.
    scales: Vec<f64>,
    /// The rows of the change of variables $d = M \tilde d$, over the kept
    /// columns.
    m: Vec<Vec<f64>>,
    /// The columns of the design that are not aliased, in order.
    kept: Vec<usize>,
    /// The number of columns of the design.
    p: usize,
}

/// Signed rows that repeat an earlier one are left out of the programmes'
/// columns. The cone the rows span, the right-hand sides and the programmes'
/// solutions are those of all rows. The simplex method prices the columns
/// in order and takes the first of equal reduced costs, and a repeat of a
/// basic column has a reduced cost of 0, so without the repeats it makes the
/// same pivots and reaches the same basis and duals, to the bit. Rows are
/// compared by their bits. Once [`Collapse::DISTINCT`] distinct rows have
/// been kept, as soon happens with a continuous covariate, the rest are kept
/// without a comparison.
struct Collapse {
    /// The first row with each hash, by position among the rows kept.
    first: HashMap<u64, usize, BuildHasherDefault<Spread>>,
    /// Whether rows are still compared.
    active: bool,
}

impl Collapse {
    /// The distinct rows after which rows are no longer compared.
    const DISTINCT: usize = 1 << 13;

    /// Comparing rows when `active`.
    fn new(active: bool) -> Self {
        Self {
            first: HashMap::default(),
            active,
        }
    }

    /// Appends `row` to `rows`, rows of `row.len()` values, unless it
    /// repeats one of them.
    fn push(&mut self, rows: &mut Vec<f64>, row: &[f64]) {
        let k = row.len();
        if self.active && self.first.len() >= Self::DISTINCT {
            self.active = false;
            self.first = HashMap::default();
        }
        if self.active && k > 0 {
            let hash = row.iter().fold(0_u64, |h, v| {
                (h.rotate_left(5) ^ v.to_bits()).wrapping_mul(SPREAD)
            });
            let at = rows.len() / k;
            match self.first.entry(hash) {
                Entry::Occupied(found) => {
                    let earlier = &rows[*found.get() * k..][..k];
                    if earlier
                        .iter()
                        .zip(row)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
                    {
                        return;
                    }
                }
                Entry::Vacant(slot) => {
                    slot.insert(at);
                }
            }
        }
        rows.extend_from_slice(row);
    }
}

/// The multiplier of the hash of a signed row's bits.
const SPREAD: u64 = 0x517C_C1B7_2722_0A95;

/// The hasher of [`Collapse`], whose keys are hashes already: it mixes the
/// key's bits so that the low and the high ones vary.
#[derive(Default)]
struct Spread(u64);

impl Hasher for Spread {
    fn finish(&self) -> u64 {
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(b)).wrapping_mul(SPREAD);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value;
    }
}

impl Signed {
    /// The signed rows of `data`: the rows of positive weight, with the
    /// signs `rows` gives, repeats left out.
    ///
    /// # Errors
    ///
    /// [`Error::Response`] for a response outside the range of `rows` and
    /// [`Error::Input`] when no row has a positive weight.
    pub(crate) fn of(data: &GlmData<'_>, rows: Rows) -> Result<Self, Error> {
        Self::collapsed(data, rows, true)
    }

    /// [`of`](Self::of), with the repeats left out when `collapse`.
    fn collapsed(data: &GlmData<'_>, rows: Rows, collapse: bool) -> Result<Self, Error> {
        let (x, y, weights) = (data.x(), data.y(), data.weights());
        let (n, p) = (x.nrows(), x.ncols());
        let valid = |v: f64| match rows {
            Rows::Binomial => (0.0..=1.0).contains(&v),
            Rows::Count => v >= 0.0,
        };
        if let Some((row, &value)) = y.iter().enumerate().find(|&(_, &v)| !valid(v)) {
            return Err(Error::Response { row, value });
        }
        let used: Vec<f64> = (0..n)
            .map(|i| f64::from(u8::from(weights.is_none_or(|w| w[i] > 0.0))))
            .collect();
        if !used.iter().any(|&u| u > 0.0) {
            return Err(InputError::Empty {
                what: "rows with positive weight",
            }
            .into());
        }
        let copy = contiguous_copy(x);
        let columns = column_slices(x, &copy);
        let keep = exact_independent_columns(&columns, &used, ALIAS_EPSILON);
        let kept: Vec<usize> = (0..p).filter(|&j| keep[j]).collect();
        let rows_used: Vec<usize> = (0..n).filter(|&i| used[i] > 0.0).collect();
        let range = |j: usize| {
            rows_used
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &i| {
                    (lo.min(columns[j][i]), hi.max(columns[j][i]))
                })
        };
        let scales: Vec<f64> = kept
            .iter()
            .map(|&j| {
                let (lo, hi) = range(j);
                let largest = lo.abs().max(hi.abs());
                if largest > 0.0 { largest } else { 1.0 }
            })
            .collect();
        let k = kept.len();
        #[expect(
            clippy::float_cmp,
            reason = "a column is constant when its entries are exactly equal"
        )]
        let constant = kept.iter().position(|&j| {
            let (lo, hi) = range(j);
            lo == hi && lo != 0.0
        });
        // The centre `c` and scale `h` of each kept column.
        let (centres, halves): (Vec<f64>, Vec<f64>) = (0..k)
            .map(|a| match constant {
                Some(a0) if a0 != a => {
                    let (lo, hi) = range(kept[a]);
                    let half = 0.5 * (hi - lo);
                    (f64::midpoint(lo, hi), if half > 0.0 { half } else { 1.0 })
                }
                _ => (0.0, scales[a]),
            })
            .unzip();
        let mut m = vec![vec![0.0; k]; k];
        for a in 0..k {
            m[a][a] = 1.0 / halves[a];
        }
        if let Some(a0) = constant {
            let v = columns[kept[a0]][rows_used[0]];
            for a in (0..k).filter(|&a| a != a0) {
                m[a0][a] = -v.signum() * centres[a] / (halves[a] * v.abs());
            }
        }
        let mut signed = Vec::new();
        let mut total = vec![0.0; k];
        let mut collapse = Collapse::new(collapse);
        let mut row = vec![0.0; k];
        let mut negated = vec![0.0; k];
        for &i in &rows_used {
            for (a, value) in row.iter_mut().enumerate() {
                *value = (columns[kept[a]][i] - centres[a]) / halves[a];
            }
            let negative = match rows {
                Rows::Binomial => y[i] < 1.0,
                Rows::Count => true,
            };
            if y[i] > 0.0 {
                for (t, v) in total.iter_mut().zip(&row) {
                    *t -= v;
                }
                collapse.push(&mut signed, &row);
            }
            if negative {
                for (minus, v) in negated.iter_mut().zip(&row) {
                    *minus = -v;
                }
                for (t, v) in total.iter_mut().zip(&negated) {
                    *t -= v;
                }
                collapse.push(&mut signed, &negated);
            }
        }
        Ok(Self {
            rows: signed,
            total,
            scales,
            m,
            kept,
            p,
        })
    }

    /// Konis's separating direction over the kept columns, from the duals of
    /// the programme of the module documentation.
    fn direction(&self) -> Result<Vec<f64>, Error> {
        let k = self.kept.len();
        let mut columns = Vec::with_capacity(self.rows.len() + 2 * k * k);
        columns.extend_from_slice(&self.rows);
        let mut cost = vec![0.0; self.rows.len() / k];
        for row in &self.m {
            for sign in [-1.0, 1.0] {
                columns.extend(row.iter().map(|v| sign * v));
                cost.push(-1.0);
            }
        }
        let mut lp = DenseSimplex::from_column_major(columns, &self.total)
            .map_err(|error| Error::Programme(Box::new(error)))?;
        lp.set_cost(&cost);
        lp.solve()
            .map_err(|error| Error::Programme(Box::new(error)))?;
        let shifted = lp.duals();
        Ok(self
            .m
            .iter()
            .map(|row| row.iter().zip(shifted).map(|(m, d)| m * d).sum())
            .collect())
    }

    /// Whether no $\mu \ge 0$ with $\sum_i \mu_i = 1$ has $\sum_i \mu_i \bar x_i = 0$: whether
    /// some direction separates every row strictly.
    fn complete(&self) -> Result<bool, Error> {
        let k = self.kept.len();
        let mut columns = Vec::with_capacity(self.rows.len() / k * (k + 1));
        for row in self.rows.chunks_exact(k) {
            columns.extend_from_slice(row);
            columns.push(1.0);
        }
        let mut g = vec![0.0; k + 1];
        g[k] = 1.0;
        infeasible(columns, &g)
    }
}

/// Whether phase one of the simplex method finds $\sum_i \lambda_i a_i = g$ with
/// $\lambda \ge 0$ infeasible, with the columns $a_i$ one after another in
/// `columns`.
fn infeasible(columns: Vec<f64>, g: &[f64]) -> Result<bool, Error> {
    let mut lp = DenseSimplex::from_column_major(columns, g)
        .map_err(|error| Error::Programme(Box::new(error)))?;
    match lp.prepare() {
        Ok(()) => Ok(false),
        Err(epistat_optim::Error::Infeasible) => Ok(true),
        Err(e) => Err(Error::Programme(Box::new(e))),
    }
}

/// Whether the classes of the binomial response of `data` are separated,
/// and where each coefficient's estimate lies, as the
/// [module documentation](self) describes. The offset, the starting values
/// and the size of the weights do not matter: only the rows of positive
/// weight and their outcomes do.
///
/// ```
/// use epistat_glm::separation::{self, Kind, Limit};
/// use epistat_glm::{Mat};
/// use epistat_glm::engine::GlmData;
///
/// // No event among the unexposed.
/// let exposed = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
/// let y = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0];
/// let columns: [&[f64]; 1] = [&exposed];
/// let x = Mat::from_fn(columns[0].len(), 2, |i, j| if j == 0 { 1.0 } else { columns[j - 1][i] });
/// let data = GlmData::builder(x.as_ref(), &y).build()?;
/// let check = separation::check(&data)?;
/// assert_eq!(check.kind, Kind::QuasiComplete);
/// assert_eq!(check.limits, [Some(Limit::MinusInfinity), Some(Limit::PlusInfinity)]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// [`Error::Response`] for a response outside `[0, 1]`, [`Error::Input`]
/// when no row has a positive weight, and [`Error::Programme`] when the
/// simplex method fails.
pub fn check(data: &GlmData<'_>) -> Result<SeparationCheck, Error> {
    check_rows(data, Rows::Binomial)
}

/// [`check`] with the rows signed by `rows`: a binomial proportion or a
/// count.
pub(crate) fn check_rows(data: &GlmData<'_>, rows: Rows) -> Result<SeparationCheck, Error> {
    let signed = Signed::of(data, rows)?;
    let p = signed.p;
    let mut limits = vec![None; p];
    let mut direction = vec![None; p];
    let names = data
        .names()
        .map(|names| names.iter().map(|&n| n.to_owned()).collect());
    if signed.kept.is_empty() {
        return Ok(SeparationCheck {
            kind: Kind::NotSeparated,
            limits,
            direction,
            names,
        });
    }
    let d = signed.direction()?;
    let mut separated = false;
    for (a, &j) in signed.kept.iter().enumerate() {
        let zero = d[a].abs() * signed.scales[a] <= ZERO;
        separated |= !zero;
        limits[j] = Some(if zero {
            Limit::Finite
        } else if d[a] > 0.0 {
            Limit::PlusInfinity
        } else {
            Limit::MinusInfinity
        });
        direction[j] = Some(if zero { 0.0 } else { d[a] });
    }
    let kind = if !separated {
        Kind::NotSeparated
    } else if signed.complete()? {
        Kind::Complete
    } else {
        Kind::QuasiComplete
    };
    Ok(SeparationCheck {
        kind,
        limits,
        direction,
        names,
    })
}

impl crate::Glm {
    /// Whether the outcome is separated, and where each coefficient's
    /// estimate lies, for the model on `data`: the outcome, weights and
    /// design read from the table as [`fit`](crate::Glm::fit) reads them,
    /// before any fit, as `detectseparation::detect_separation` does. A
    /// binomial outcome is signed as the [module documentation](self)
    /// describes, a count of the Poisson, negative binomial or Tweedie
    /// family as a log-linear model's. The coefficients are named as the
    /// fit names them.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_glm::separation::{Kind, Limit};
    /// use epistat_glm::{Glm, Link};
    ///
    /// // No event among the unexposed.
    /// let exposed = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    /// let event = [false, false, false, false, true, false, true, false];
    /// let data = Table::builder().col("exposed", &exposed).col("event", &event).build()?;
    /// let check = Glm::binomial(Link::Logit)
    ///     .outcome("event")
    ///     .terms("exposed")
    ///     .separation(&data)?;
    /// assert_eq!(check.kind, Kind::QuasiComplete);
    /// assert_eq!(check.limits, [Some(Limit::MinusInfinity), Some(Limit::PlusInfinity)]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// The errors of reading the roles and building the design, as in
    /// [`fit`](crate::Glm::fit), and those of
    /// [`separation_data`](crate::Glm::separation_data).
    pub fn separation(&self, data: &epistat_core::Table<'_>) -> Result<SeparationCheck, Error> {
        self.on_table(data, |view| self.separation_data(view))
    }

    /// [`separation`](crate::Glm::separation) on the outcome and design of
    /// `data`, its engine form. The specification's roles and terms are
    /// not read; its family is.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for the Gaussian and gamma families and a
    /// Tweedie power outside $[1, 2)$, whose outcomes cannot be separated;
    /// [`Error::Response`] for an outcome outside the family's range,
    /// [`Error::Input`] when no row has a positive weight, and
    /// [`Error::Programme`] when the simplex method fails.
    pub fn separation_data(&self, data: &GlmData<'_>) -> Result<SeparationCheck, Error> {
        use crate::Family;
        let rows = match *self.get_family() {
            Family::Binomial | Family::QuasiBinomial => Rows::Binomial,
            Family::Poisson | Family::QuasiPoisson | Family::NegativeBinomial { .. } => Rows::Count,
            Family::Tweedie { power } if (1.0..2.0).contains(&power) => Rows::Count,
            _ => {
                return Err(Error::Unsupported {
                    what: "a separation check of a family whose outcome cannot be separated",
                });
            }
        };
        check_rows(data, rows)
    }
}

/// Whether coefficient `column` can go to $+\infty$ (with `upward`) or $-\infty$
/// without lowering the likelihood, with the signed rows `signed`: whether
/// a direction along which the likelihood never falls moves it that way.
/// `None` for an aliased column.
pub(crate) fn unbounded(
    signed: &Signed,
    column: usize,
    upward: bool,
) -> Result<Option<bool>, Error> {
    let Some(a) = signed.kept.iter().position(|&j| j == column) else {
        return Ok(None);
    };
    let sign = if upward { -1.0 } else { 1.0 };
    let g: Vec<f64> = signed.m[a].iter().map(|v| sign * v).collect();
    infeasible(signed.rows.clone(), &g).map(Some)
}

/// A separating direction and the rows it separates.
pub(crate) struct Recession {
    /// The direction over the columns of the design, 0 for an aliased column
    /// and for a component read as 0.
    pub(crate) direction: Vec<f64>,
    /// Whether each row of the data is separated.
    pub(crate) separated: Vec<bool>,
}

/// The rows of positive weight of `data` that Konis's separating direction,
/// with `signed` its rows signed by `rows`, sends to a fitted mean at the bound of
/// its range, and that direction; `None` when the rows are not separated. A
/// row is separated when its signed margin $\bar x_i^\top d$ is
/// positive by more than [`ZERO`] times $\sum_j \lvert x_{ij} d_j \rvert$, the size the
/// rounding of the direction leaves on a margin that is 0; a row of a
/// proportion strictly between 0 and 1, or of a positive count, enters
/// with both signs, has a margin of 0 and is never separated.
pub(crate) fn separated_rows(
    data: &GlmData<'_>,
    rows: Rows,
    signed: &Signed,
) -> Result<Option<Recession>, Error> {
    if signed.kept.is_empty() {
        return Ok(None);
    }
    let d = signed.direction()?;
    let mut direction = vec![0.0; signed.p];
    for (a, &j) in signed.kept.iter().enumerate() {
        if d[a].abs() * signed.scales[a] > ZERO {
            direction[j] = d[a];
        }
    }
    if direction.iter().all(|&v| v == 0.0) {
        return Ok(None);
    }
    let (x, y, weights) = (data.x(), data.y(), data.weights());
    let copy = contiguous_copy(x);
    let columns = column_slices(x, &copy);
    let separated: Vec<bool> = (0..x.nrows())
        .map(|i| {
            if weights.is_some_and(|w| w[i] <= 0.0) {
                return false;
            }
            let (mut margin, mut size) = (0.0, 0.0);
            for (column, &dj) in columns.iter().zip(&direction) {
                let term = column[i] * dj;
                margin += term;
                size += term.abs();
            }
            let sign = match rows {
                Rows::Binomial if y[i] >= 1.0 => 1.0,
                Rows::Binomial | Rows::Count if y[i] <= 0.0 => -1.0,
                _ => return false,
            };
            sign * margin > ZERO * size
        })
        .collect();
    Ok(separated.contains(&true).then_some(Recession {
        direction,
        separated,
    }))
}

/// Whether every row of positive weight of `data` has the same outcome at a
/// bound of its range, signed by `rows`: every binomial outcome 0 or every
/// one 1, or every count 0. The intercept is then the one coefficient a
/// ridge leaves free to go to infinity.
pub(crate) fn constant_at_bound(data: &GlmData<'_>, rows: Rows) -> bool {
    let (y, weights) = (data.y(), data.weights());
    let mut used = (0..y.len()).filter(|&i| weights.is_none_or(|w| w[i] > 0.0));
    let Some(first) = used.next() else {
        return false;
    };
    let outcome = |i: usize| match rows {
        Rows::Binomial if y[i] >= 1.0 => Some(true),
        Rows::Binomial | Rows::Count if y[i] <= 0.0 => Some(false),
        _ => None,
    };
    let Some(side) = outcome(first) else {
        return false;
    };
    used.all(|i| outcome(i) == Some(side))
}

/// Whether the fit `fit` of `data` shows that no direction separates the
/// rows of its outcome signed by `rows`, so that the linear programmes need
/// not run; see the [module documentation](self#a-certificate-from-the-fit).
/// `false` says only that the fit does not show it.
pub(crate) fn certified(fit: &GlmFit, data: &GlmData<'_>, rows: Rows) -> bool {
    certificate(fit, data, rows).unwrap_or(false)
}

/// [`certified`], `None` where a quantity it needs is undefined.
#[expect(
    clippy::cast_precision_loss,
    reason = "a count of signed rows, far below 2^53"
)]
#[expect(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "a slack that is NaN is not positive"
)]
fn certificate(fit: &GlmFit, data: &GlmData<'_>, rows: Rows) -> Option<bool> {
    let kept: Vec<usize> = fit
        .estimates()
        .iter()
        .enumerate()
        .filter_map(|(j, b)| b.map(|_| j))
        .collect();
    if kept.is_empty() {
        return Some(true);
    }
    let k = kept.len();
    // The inverse of H = X'WX over the kept columns, W the working weights
    // the fit's covariance was formed with.
    let dispersion = fit.dispersion().filter(|d| d.is_finite() && *d > 0.0)?;
    let covariance = fit.information_covariance();
    let mut inverse = vec![0.0; k * k];
    for (a, &i) in kept.iter().enumerate() {
        for (b, &j) in kept.iter().enumerate() {
            inverse[a * k + b] = covariance.get(i, j)? / dispersion;
        }
    }
    let times = |v: &[f64]| -> Vec<f64> {
        (0..k)
            .map(|a| {
                inverse[a * k..][..k]
                    .iter()
                    .zip(v)
                    .map(|(c, x)| c * x)
                    .sum()
            })
            .collect()
    };
    let (x, y, weights) = (data.x(), data.y(), data.weights());
    let copy = contiguous_copy(x);
    let all = column_slices(x, &copy);
    let columns: Vec<&[f64]> = kept.iter().map(|&j| all[j]).collect();
    let (mu, eta, working) = (fit.fitted(), fit.linear_predictor(), fit.working_weights());
    let (family, link) = (fit.family(), fit.link());
    let n = y.len();
    // The multipliers of each row's signed rows, `plus` of $x_i$ and `minus`
    // of $-x_i$, 0 for a signed row that is absent, and the share of the
    // row's working weight each takes in the correction.
    let mut plus = vec![0.0; n];
    let mut minus = vec![0.0; n];
    let mut share_plus = vec![0.0; n];
    let mut share_minus = vec![0.0; n];
    let mut signed = 0_usize;
    for i in 0..n {
        let w = weights.map_or(1.0, |w| w[i]);
        if w <= 0.0 {
            continue;
        }
        let (has_plus, has_minus) = match rows {
            Rows::Binomial => (y[i] > 0.0, y[i] < 1.0),
            Rows::Count => (y[i] > 0.0, true),
        };
        let slope = link.derivative(eta[i]) / family.variance(mu[i]);
        let (a, b) = match rows {
            Rows::Binomial => (
                w * slope * y[i] * (1.0 - mu[i]),
                w * slope * (1.0 - y[i]) * mu[i],
            ),
            Rows::Count => (w * slope * y[i], w * slope * mu[i]),
        };
        if (has_plus && !(a > 0.0 && a.is_finite())) || (has_minus && !(b > 0.0 && b.is_finite())) {
            return Some(false);
        }
        let both = has_plus && has_minus;
        let share = if both { working[i] / 2.0 } else { working[i] };
        if has_plus {
            plus[i] = a;
            share_plus[i] = share;
            signed += 1;
        }
        if has_minus {
            minus[i] = b;
            share_minus[i] = share;
            signed += 1;
        }
    }
    // X' v over the kept columns, each column's sum in row order.
    let serial = crate::columns::rows::serial();
    let transposed = |v: &[f64]| -> Vec<f64> {
        let sum = |column: &&[f64]| column.iter().zip(v).map(|(x, v)| x * v).sum();
        if serial {
            columns.iter().map(sum).collect()
        } else {
            columns.par_iter().map(sum).collect()
        }
    };
    let difference: Vec<f64> = plus.iter().zip(&minus).map(|(a, b)| a - b).collect();
    let step = times(&transposed(&difference));
    let mut along = vec![0.0; n];
    linear_predictor_into(&columns, &step, None, &mut along);
    for i in 0..n {
        if plus[i] > 0.0 {
            plus[i] -= share_plus[i] * along[i];
            if !(plus[i] > 0.0) {
                return Some(false);
            }
        }
        if minus[i] > 0.0 {
            minus[i] += share_minus[i] * along[i];
            if !(minus[i] > 0.0) {
                return Some(false);
            }
        }
    }
    let difference: Vec<f64> = plus.iter().zip(&minus).map(|(a, b)| a - b).collect();
    let residual = transposed(&difference);
    // The rounding of `residual`: each entry is a sum of `signed` terms.
    let unit = f64::EPSILON / 2.0;
    let gamma = signed as f64 * unit / (1.0 - signed as f64 * unit);
    let size = |column: &&[f64]| {
        column
            .iter()
            .zip(plus.iter().zip(&minus))
            .map(|(x, (a, b))| x.abs() * (a + b))
            .sum::<f64>()
    };
    let sizes: Vec<f64> = if serial {
        columns.iter().map(size).collect()
    } else {
        columns.par_iter().map(size).collect()
    };
    let rounding: f64 = sizes
        .iter()
        .enumerate()
        .map(|(a, size)| gamma * size * inverse[a * k + a].max(0.0).sqrt())
        .sum();
    // The H^{-1} norm of the residual, from the fit's inverse and, as a
    // check of that inverse along it, from H itself.
    let z = times(&residual);
    let quadratic: f64 = residual.iter().zip(&z).map(|(r, z)| r * z).sum();
    linear_predictor_into(&columns, &z, None, &mut along);
    let direct: f64 = along.iter().zip(working).map(|(v, w)| w * v * v).sum();
    if !(quadratic >= 0.0 && direct.is_finite()) || (direct - quadratic).abs() > 0.5 * quadratic {
        return Some(false);
    }
    let bound = 2.0 * (quadratic.max(direct).sqrt() + rounding);
    // The smallest multiplier against the square root of its share.
    let room = (0..n)
        .flat_map(|i| [(plus[i], share_plus[i]), (minus[i], share_minus[i])])
        .filter(|&(_, share)| share > 0.0)
        .map(|(m, share)| m / share.sqrt())
        .fold(f64::INFINITY, f64::min);
    Some(bound.is_finite() && bound < room)
}

#[cfg(test)]
mod tests {
    use super::*;
    use epistat_linalg::Mat;

    /// A design of an intercept, a binary exposure, a three-level factor
    /// and a covariate of six values, whose signed rows repeat, with a
    /// response that leaves level 2 of the factor without events when
    /// `separated`.
    fn design(n: usize, seed: u64, separated: bool) -> (Mat<f64>, Vec<f64>, Vec<f64>) {
        let mut state = seed;
        let mut next = move |m: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 33) % m
        };
        let mut x = Mat::zeros(n, 5);
        let mut y = vec![0.0; n];
        let mut w = vec![1.0; n];
        for i in 0..n {
            let level = next(3);
            x[(i, 0)] = 1.0;
            x[(i, 1)] = f64::from(u8::from(next(2) == 1));
            x[(i, 2)] = f64::from(u8::from(level == 1));
            x[(i, 3)] = f64::from(u8::from(level == 2));
            x[(i, 4)] = f64::from(u8::try_from(next(6)).unwrap_or(0));
            y[i] = f64::from(u8::from(next(4) == 0 && !(separated && level == 2)));
            if next(10) == 0 {
                w[i] = 0.0;
            }
        }
        (x, y, w)
    }

    fn bits(v: &[f64]) -> Vec<u64> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    /// The programmes on the distinct signed rows give the bits of those on
    /// every signed row: the direction, completeness and every unbounded
    /// side.
    #[test]
    fn leaving_out_repeated_rows_changes_no_bit() {
        for (seed, separated, rows) in [
            (1, false, Rows::Binomial),
            (2, true, Rows::Binomial),
            (3, true, Rows::Count),
            (4, false, Rows::Count),
        ] {
            let (x, y, w) = design(3000, seed, separated);
            let weights = epistat_core::CaseWeights::new(&w).unwrap();
            let data = GlmData::builder(x.as_ref(), &y)
                .weights(weights)
                .build()
                .unwrap();
            let few = Signed::collapsed(&data, rows, true).unwrap();
            let all = Signed::collapsed(&data, rows, false).unwrap();
            assert!(few.rows.len() * 20 < all.rows.len());
            assert_eq!(bits(&few.total), bits(&all.total));
            assert_eq!(
                bits(&few.direction().unwrap()),
                bits(&all.direction().unwrap())
            );
            assert_eq!(few.complete().unwrap(), all.complete().unwrap());
            for a in 0..few.kept.len() {
                for sign in [-1.0, 1.0] {
                    let g: Vec<f64> = few.m[a].iter().map(|v| sign * v).collect();
                    assert_eq!(
                        infeasible(few.rows.clone(), &g).unwrap(),
                        infeasible(all.rows.clone(), &g).unwrap()
                    );
                }
            }
        }
    }
}
