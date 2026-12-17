//! Repeated gamma and two-part fits of one design under different weights.
//!
//! This is a supported API: the route for a bootstrap that refits one compact
//! design under many weight vectors.
//!
//! A fractional-random-weight bootstrap fits the same rows thousands of times with only
//! the weights changing. The types here read the design once into a compact form: for
//! each row the columns that hold a 1, and the values of the few columns that are not
//! binary. Every product then runs on that form, and the centring the dense fits apply
//! to the design is applied by algebra instead:
//!
//! $$
//! \tilde X^\top W \tilde X = X^\top W X - s \thinspace m m^\top, \qquad \tilde X^\top W z = X^\top W z - m \thinspace (\mathbf{1}^\top W z),
//! $$
//!
//! where $W$ is the diagonal matrix of the weights, $s$ their sum, $m$ the weighted
//! column means with $m_0 = 0$ for the intercept, and $\tilde X = X - \mathbf{1} m^\top$.
//! The first holds among the columns other than the intercept; the intercept's row and
//! column of $\tilde X^\top W \tilde X$ are $s$ on the diagonal and 0 elsewhere, since
//! every centred column has weighted mean 0. Non-binary
//! columns are stored with their unweighted mean subtracted, which removes most of the
//! cancellation from that subtraction and leaves every slope unchanged.
//!
//! # Agreement with the dense fits
//!
//! The fits take the steps of [`Tweedie::fit_data`](crate::Tweedie::fit_data) at power 2
//! and of [`TwoPart::fit_data`](crate::TwoPart::fit_data): the same start, step halving and stopping
//! rules, the gamma fits' coefficient rule
//! ([`tweedie`](crate::tweedie#convergence)) included. The arithmetic is done in another order, so results agree up to rounding and are
//! not bit-identical to the dense fits. A fit here is deterministic in its inputs and does
//! not depend on the thread it runs on or on what its scratch held before.
//!
//! # When to fall back to the dense fits
//!
//! The types are built for a caller that holds a dense fit as well, and uses these while
//! they apply:
//!
//! - A constructor returns `None` for a design the compact form cannot represent: column
//!   0 is not a constant 1, there are more than [`MAX_COLUMNS`] columns, a gamma outcome is
//!   not positive, or a column of a two-part design is constant among the rows with a
//!   positive outcome. The caller uses the dense fit for every replicate.
//! - A fit returns an [`Error`] when it cannot give a reliable answer for these
//!   weights, such as [`Error::IllConditioned`]. It makes one attempt, without the retries of [`Retry::Ridge`], and
//!   refuses an information matrix that is close to singular, where the outcome would
//!   depend on rounding. The caller runs the dense fit for that replicate, which applies
//!   its own stabilisation and retries.
//!
//! A gamma design finds its aliased columns, such as a constant one or the last indicator of
//! a full set, once for all weights. A fit leaves them out and gives them the coefficient 0,
//! as the dense fit does. A fit with a ridge, which keeps such columns, is refused.
//!
//! The rows should be many. On a small sample with rare levels the information matrix of
//! a replicate is often nearly singular, and the two paths are then furthest apart.
//!
//! # Several weight columns at once
//!
//! `fit_batch` and the `_batch` means take [`BATCH`] weight columns and make their fits
//! side by side, each with the bits of the fit on its own, in about a third of the time on
//! 187,000 rows and 45 columns. A bootstrap passes its replicates in groups of [`BATCH`]
//! and makes the fits of a last, shorter group one by one.
//!
//! # Several outcomes on one design
//!
//! A [`PreparedCovariates`] holds a design without an outcome. It reads the design into its
//! compact form and looks for aliased columns once, and the designs it makes for each
//! outcome share that work. They are the designs the constructors give, bit for bit.
//!
//! # Example
//!
//! ```
//! use epistat_core::CaseWeights;
//! use epistat_linalg::Mat;
//! use epistat_semicontinuous::engine::{CostData, PreparedGammaDesign, PreparedScratch};
//! use epistat_semicontinuous::{Tweedie, CostVariance};
//!
//! let n = 2_000;
//! let x = Mat::from_fn(n, 3, |i, j| match j {
//!     0 => 1.0,
//!     1 => f64::from(i % 3 == 0),
//!     _ => (i % 50) as f64,
//! });
//! let y: Vec<f64> = (0..n).map(|i| 100.0 + 40.0 * x[(i, 1)] + (i % 17) as f64).collect();
//! let data = CostData::builder(x.as_ref(), &y).build()?;
//! let model = Tweedie::new(2.0);
//! let point = model.fit_data(&data)?;
//!
//! let design = PreparedGammaDesign::new(x.as_ref(), &y).expect("representable");
//! let mut scratch = PreparedScratch::default();
//! let weights: Vec<f64> = (0..n).map(|i| 0.5 + (i % 7) as f64 / 7.0).collect();
//! let weights = CaseWeights::new(&weights)?;
//! let beta = match design.fit(weights, &point.coefficients, &model, &mut scratch) {
//!     Ok(fit) => fit.coefficients,
//!     Err(_) => {
//!         let replicate = data.with_weights(weights)?;
//!         let replicate_model = model
//!             .clone()
//!             .variance(CostVariance::None)
//!             .start(point.coefficients.clone());
//!         replicate_model.fit_data(&replicate)?.coefficients
//!     }
//! };
//! assert_eq!(beta.len(), 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`Retry::Ridge`]: crate::Retry::Ridge

mod batch;

pub use batch::BATCH;

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use epistat_core::{Acceptances, CaseWeights, Concern, Diagnostics, FitPolicy, Refusal};
use epistat_linalg::{Mat, MatRef};
use epistat_stats::sum::lanes;

use crate::Error;
use crate::error::ORIGIN;
use crate::glm_part::GLM_TOLERANCE;
use crate::glm_part::SUFFICIENT_DECREASE;
use crate::matrix_ops::{center_columns, column_is_constant, weighted_column_means};
use crate::tweedie::LINEAR_PREDICTOR_CLIP;
use crate::two_part::irls::{
    GAMMA_LOG_LINK_ETA_CLAMP, gamma_deviance, prevalence_coefficients, ridge, separation,
};
use crate::two_part::{InterceptOnly, Regularisation, TwoPartOptions, TwoPartWarmStart};
use crate::utils::{add_ridge_to_diagonal, exp_clamped_in_place, inverse_logit_in_place};
use crate::{Tweedie, TwoPart};
use epistat_glm::fit::{coefficient_change, falls_short, kept_columns, promised_decrease};
use epistat_glm::{Family, Link};
use epistat_kernels::math;
use epistat_linalg::{Attempt, Factor, Method};

/// The most columns a compact design holds: a row's list stores column numbers in a byte.
pub const MAX_COLUMNS: usize = 255;

/// Smallest accepted share of a Cholesky pivot in its diagonal element.
///
/// The pivot of column `j` is the part of the column not explained by the columns before
/// it, so the share is $1 - R^2$ of that regression. Exactly collinear columns leave a
/// share near machine epsilon, and the fit is then decided by rounding in the matrix. The
/// spline terms of an age column legitimately reach about 1e-7, well above this bound.
const MIN_PIVOT_SHARE: f64 = 1e-10;

/// Smallest accepted ratio of a centred diagonal element to the raw one.
///
/// A column that is nearly constant under a replicate's weights loses about $-\log_{10}$ of
/// this ratio in digits when the centring is subtracted.
const MIN_CENTRED_SHARE: f64 = 1e-6;

/// The rows of a design: a list of the 1s per row, and the other columns in row order.
#[derive(Debug, Clone)]
struct CompactRows {
    n: usize,
    p: usize,
    binary_cols: Vec<usize>,
    dense_cols: Vec<usize>,
    /// What was subtracted from each design column: 0 for column 0 and for binary columns.
    shifts: Vec<f64>,
    /// Row-major values of the non-binary columns, after the shift.
    dense: Vec<f64>,
    /// Row `i` holds a 1 in the columns `ones[offsets[i]..offsets[i + 1]]`, ascending.
    offsets: Vec<u32>,
    ones: Vec<u8>,
}

/// The cross products of a design under one weight column.
#[derive(Debug, Default)]
struct Products {
    /// The lower triangle of $X^\top W X$ as a $p \times p$ table. Row and column 0 stay unused.
    lower: Vec<f64>,
    /// $X^\top w$, with the sum of the weights in position 0.
    sums: Vec<f64>,
    dense_dense: Vec<f64>,
    binary_dense: Vec<f64>,
    weighted_row: Vec<f64>,
    dense_sums: Vec<f64>,
}

impl CompactRows {
    #[expect(
        clippy::float_cmp,
        reason = "a column is the intercept or binary when its entries are exactly 1 or 0"
    )]
    fn new(x: MatRef<'_, f64>) -> Option<Self> {
        let (n, p) = (x.nrows(), x.ncols());
        if n == 0 || p == 0 || p > MAX_COLUMNS {
            return None;
        }
        #[expect(
            clippy::redundant_closure_for_method_calls,
            reason = "the method's path names faer, which the crate takes through epistat-linalg"
        )]
        let columns: Vec<&[f64]> = (0..p)
            .map(|j| x.col(j).try_as_col_major().map(|column| column.as_slice()))
            .collect::<Option<_>>()?;
        if columns[0].iter().any(|&value| value != 1.0) {
            return None;
        }
        let (binary_cols, dense_cols): (Vec<usize>, Vec<usize>) =
            (1..p).partition(|&j| columns[j].iter().all(|&value| value == 0.0 || value == 1.0));

        let d = dense_cols.len();
        let mut shifts = vec![0.0_f64; p];
        let mut dense = vec![0.0_f64; n * d];
        for (k, &j) in dense_cols.iter().enumerate() {
            let shift = lanes::sum(columns[j]) / n as f64;
            shifts[j] = shift;
            for (i, &value) in columns[j].iter().enumerate() {
                dense[i * d + k] = value - shift;
            }
        }

        // Count the 1s of each row, then fill column by column so each list ascends.
        let mut offsets = vec![0_u32; n + 1];
        for &j in &binary_cols {
            for (i, &value) in columns[j].iter().enumerate() {
                if value != 0.0 {
                    offsets[i + 1] += 1;
                }
            }
        }
        for i in 0..n {
            offsets[i + 1] = offsets[i + 1].checked_add(offsets[i])?;
        }
        let mut next = offsets.clone();
        let mut ones = vec![0_u8; offsets[n] as usize];
        for &j in &binary_cols {
            let column_number = u8::try_from(j).ok()?;
            for (i, &value) in columns[j].iter().enumerate() {
                if value != 0.0 {
                    ones[next[i] as usize] = column_number;
                    next[i] += 1;
                }
            }
        }

        Some(Self {
            n,
            p,
            binary_cols,
            dense_cols,
            shifts,
            dense,
            offsets,
            ones,
        })
    }

    /// The shifted design as a dense matrix. Its columns are the design's
    /// less multiples of column 0, the constant 1, so it separates the same
    /// classes as the design.
    fn shifted_design(&self) -> Mat<f64> {
        let d = self.dense_cols.len();
        let mut x = Mat::zeros(self.n, self.p);
        for i in 0..self.n {
            x[(i, 0)] = 1.0;
            for &j in self.row_ones(i) {
                x[(i, usize::from(j))] = 1.0;
            }
            for (k, &j) in self.dense_cols.iter().enumerate() {
                x[(i, j)] = self.dense[i * d + k];
            }
        }
        x
    }

    #[inline]
    fn row_ones(&self, i: usize) -> &[u8] {
        &self.ones[self.offsets[i] as usize..self.offsets[i + 1] as usize]
    }

    /// The linear predictor of row `i` on the shifted design.
    #[inline]
    fn row_eta(&self, i: usize, intercept: f64, slopes: &[f64], dense_slopes: &[f64]) -> f64 {
        let mut acc = intercept;
        for &column in self.row_ones(i) {
            acc += slopes[column as usize];
        }
        let d = dense_slopes.len();
        if d > 0 {
            for (&value, &slope) in self.dense[i * d..(i + 1) * d].iter().zip(dense_slopes) {
                acc += value * slope;
            }
        }
        acc
    }

    fn select_dense(&self, slopes: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(self.dense_cols.iter().map(|&j| slopes[j]));
    }

    /// The linear predictor $\eta$, `intercept` plus $X$ times `slopes`, on the shifted
    /// design. Position 0 of `slopes` is not read.
    fn linear_predictor(
        &self,
        intercept: f64,
        slopes: &[f64],
        dense_slopes: &mut Vec<f64>,
        eta: &mut [f64],
    ) {
        self.select_dense(slopes, dense_slopes);
        for (i, slot) in eta.iter_mut().enumerate() {
            *slot = self.row_eta(i, intercept, slopes, dense_slopes);
        }
    }

    /// The intercept on the shifted design of coefficients on the raw design.
    fn shifted_from_raw(&self, raw: &[f64]) -> f64 {
        raw[0] + lanes::dot(&raw[1..self.p], &self.shifts[1..])
    }

    /// The raw-design intercept of an intercept on the shifted design.
    fn raw_from_shifted(&self, shifted: f64, slopes: &[f64]) -> f64 {
        shifted - lanes::dot(&slopes[1..self.p], &self.shifts[1..])
    }

    /// $X^\top w$ into `out` on the shifted design, with the sum of `w` in position 0.
    fn weighted_sums(&self, w: &[f64], dense_acc: &mut Vec<f64>, out: &mut [f64]) {
        let d = self.dense_cols.len();
        out.fill(0.0);
        dense_acc.clear();
        dense_acc.resize(d, 0.0);
        let mut total = 0.0;
        for (i, &wi) in w.iter().enumerate() {
            total += wi;
            for &column in self.row_ones(i) {
                out[column as usize] += wi;
            }
            if d > 0 {
                for (acc, &value) in dense_acc.iter_mut().zip(&self.dense[i * d..(i + 1) * d]) {
                    *acc += wi * value;
                }
            }
        }
        out[0] = total;
        for (&j, &value) in self.dense_cols.iter().zip(dense_acc.iter()) {
            out[j] = value;
        }
    }

    /// The lower triangle of $X^\top W X$ and the sums $X^\top w$ on the shifted design,
    /// from one pass over the rows.
    fn weighted_gram(&self, w: &[f64], products: &mut Products) {
        let (p, d) = (self.p, self.dense_cols.len());
        let Products {
            lower,
            sums,
            dense_dense,
            binary_dense,
            weighted_row,
            dense_sums,
        } = products;
        for (buffer, len) in [
            (&mut *lower, p * p),
            (&mut *sums, p),
            (&mut *dense_dense, d * d),
            (&mut *binary_dense, p * d),
            (&mut *weighted_row, d),
            (&mut *dense_sums, d),
        ] {
            buffer.clear();
            buffer.resize(len, 0.0);
        }
        let mut total = 0.0;
        for (i, &wi) in w.iter().enumerate() {
            total += wi;
            let row = self.row_ones(i);
            for (position, &a) in row.iter().enumerate() {
                let a = a as usize;
                sums[a] += wi;
                let line = &mut lower[a * p..a * p + p];
                for &b in &row[..=position] {
                    line[b as usize] += wi;
                }
            }
            if d > 0 {
                let values = &self.dense[i * d..(i + 1) * d];
                for ((slot, &value), acc) in weighted_row
                    .iter_mut()
                    .zip(values)
                    .zip(dense_sums.iter_mut())
                {
                    *slot = wi * value;
                    *acc += *slot;
                }
                for k in 0..d {
                    let line = &mut dense_dense[k * d..k * d + d];
                    let weighted = weighted_row[k];
                    for (cell, &value) in line[..=k].iter_mut().zip(values) {
                        *cell += weighted * value;
                    }
                }
                for &a in row {
                    let a = a as usize;
                    let line = &mut binary_dense[a * d..(a + 1) * d];
                    for (cell, &value) in line.iter_mut().zip(weighted_row.iter()) {
                        *cell += value;
                    }
                }
            }
        }
        sums[0] = total;
        for (k, &j) in self.dense_cols.iter().enumerate() {
            sums[j] = dense_sums[k];
            for (l, &m) in self.dense_cols.iter().enumerate().take(k + 1) {
                lower[j.max(m) * p + j.min(m)] = dense_dense[k * d + l];
            }
            for &a in &self.binary_cols {
                lower[a.max(j) * p + a.min(j)] = binary_dense[a * d + k];
            }
        }
    }
}

/// The information matrix of the centred design and the weighted column means of the
/// shifted design.
fn centred_information(
    products: &Products,
    p: usize,
    means: &mut Vec<f64>,
) -> Result<Mat<f64>, Error> {
    let (lower, sums) = (&products.lower, &products.sums);
    let total = sums[0];
    means.clear();
    means.push(0.0);
    means.extend(sums[1..].iter().map(|&sum| sum / total));
    let information = Mat::from_fn(p, p, |row, col| {
        let (high, low) = (row.max(col), row.min(col));
        if high == 0 {
            total
        } else if low == 0 {
            0.0
        } else {
            lower[high * p + low] - total * means[high] * means[low]
        }
    });
    // Written so that a NaN is refused as well.
    if (1..p).any(|j| {
        let keeps_enough = information[(j, j)] >= MIN_CENTRED_SHARE * lower[j * p + j];
        !keeps_enough
    }) {
        return Err(Error::IllConditioned);
    }
    Ok(information)
}

/// The information matrix on the shifted design with no centring: the logit fit's.
fn uncentred_information(products: &Products, p: usize) -> Mat<f64> {
    let (lower, sums) = (&products.lower, &products.sums);
    Mat::from_fn(p, p, |row, col| {
        let (high, low) = (row.max(col), row.min(col));
        if low == 0 {
            sums[high]
        } else {
            lower[high * p + low]
        }
    })
}

/// The Cholesky factor of `information`, on one thread, when every pivot keeps at least
/// [`MIN_PIVOT_SHARE`] of its diagonal element.
fn factor_checked(information: &Mat<f64>) -> Result<Factor, Error> {
    let factor = Factor::new(information.as_ref(), &[Attempt::plain(Method::Cholesky)])
        .map_err(|_| Error::IllConditioned)?;
    let lower = factor.cholesky_factor().ok_or(Error::IllConditioned)?;
    // Written so that a NaN is refused as well.
    if (0..information.nrows()).any(|j| {
        let pivot = lower[(j, j)];
        let keeps_enough = pivot * pivot >= MIN_PIVOT_SHARE * information[(j, j)];
        !keeps_enough
    }) {
        return Err(Error::IllConditioned);
    }
    Ok(factor)
}

fn solve_checked(factor: &Factor, rhs: &Mat<f64>) -> Result<Mat<f64>, Error> {
    factor.solve(rhs.as_ref()).map_err(|_| Error::NotFinite)
}

fn check_weights(weights: CaseWeights<'_>, n: usize) -> Result<&[f64], Error> {
    crate::data::check_weights(n, &weights)?;
    Ok(weights.as_slice())
}

fn warm_values(warm: &[f64], p: usize, out: &mut Vec<f64>) -> Result<(), Error> {
    epistat_core::check::same_length("warm", p, warm.len())?;
    out.clear();
    out.extend_from_slice(warm);
    Ok(())
}

fn column_vector(values: &[f64]) -> Mat<f64> {
    Mat::from_fn(values.len(), 1, |j, _| values[j])
}

fn column_buffer(buffer: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// Working memory of the compact fits.
///
/// One scratch serves one fit at a time, so a caller that fits in parallel keeps one per
/// worker. It carries nothing from one fit to the next, and a result does not depend on
/// what it held before.
#[derive(Debug, Default)]
pub struct PreparedScratch {
    products: Products,
    means: Vec<f64>,
    dense_slopes: Vec<f64>,
    dense_acc: Vec<f64>,
    cross: Vec<f64>,
    beta: Vec<f64>,
    candidate: Vec<f64>,
    best: Vec<f64>,
    eta: Vec<f64>,
    mu: Vec<f64>,
    search_eta: Vec<f64>,
    weighted_response: Vec<f64>,
    irls_weights: Vec<f64>,
    positive_weights: Vec<f64>,
    scales: Vec<f64>,
    batch: batch::BatchScratch,
}

/// The refusal of a compact two-part refit whose logit is separated, as the
/// dense fit refuses it under `policy`: coded `fit.separation`, with the
/// policy's acceptances in its diagnostics.
fn separation_refusal(policy: FitPolicy) -> Error {
    let diagnostics =
        Diagnostics::new(Acceptances::none().with_policy(policy)).with_separation(Vec::new());
    Refusal::new(Concern::Separation, ORIGIN, diagnostics).into()
}

/// The result of [`PreparedGammaDesign::fit`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct PreparedGammaFit {
    /// Coefficients on the raw design, as the dense fit returns them.
    pub coefficients: Vec<f64>,
    /// Iterations taken.
    pub iterations: usize,
}

/// The result of [`PreparedTwoPartDesign::fit`].
#[non_exhaustive]
#[derive(Debug, Clone)]
pub struct PreparedTwoPartFit {
    /// Logit coefficients on the raw design.
    pub logit: Vec<f64>,
    /// Gamma coefficients on the raw design.
    pub gamma: Vec<f64>,
    /// Iterations of the logit part, 0 when it is an intercept-only prevalence model.
    pub iterations_logit: usize,
    /// Iterations of the gamma part.
    pub iterations_gamma: usize,
    /// Why the logit part is the intercept-only prevalence model, `None` when
    /// it was fitted.
    pub logit_intercept_only: Option<InterceptOnly>,
}

/// A design and a positive outcome, for gamma log-link fits under many weight columns.
#[derive(Debug, Clone)]
pub struct PreparedGammaDesign {
    independent: IndependentColumns,
    y: Vec<f64>,
}

/// The columns of a design that are not aliased, in compact form.
#[derive(Debug, Clone)]
struct IndependentColumns {
    rows: Arc<CompactRows>,
    /// The columns of the design as given.
    columns: usize,
    /// The columns `rows` holds, when the others are aliased.
    kept: Option<Arc<[usize]>>,
}

impl IndependentColumns {
    /// The columns of `x`, with `all` giving the compact form of the whole design.
    fn new(x: MatRef<'_, f64>, all: impl FnOnce() -> Option<Arc<CompactRows>>) -> Option<Self> {
        let columns = x.ncols();
        // The design the dense fit screens for aliased columns, and its screen.
        let centred = center_columns(x, &weighted_column_means(x, None)?);
        let keep = kept_columns(centred.as_ref(), &vec![1.0; x.nrows()], GLM_TOLERANCE);
        let kept: Vec<usize> = (0..columns).filter(|&j| keep[j]).collect();
        let (rows, kept) = if kept.len() == columns {
            (all()?, None)
        } else {
            let independent = Mat::from_fn(x.nrows(), kept.len(), |i, k| x[(i, kept[k])]);
            let rows = CompactRows::new(independent.as_ref())?;
            (Arc::new(rows), Some(kept.into()))
        };
        Some(Self {
            rows,
            columns,
            kept,
        })
    }
}

/// Whether the gamma fit takes `y` as the outcome of `n` rows.
fn is_gamma_outcome(y: &[f64], n: usize) -> bool {
    y.len() == n && !y.iter().any(|&value| value.is_nan() || value <= 0.0)
}

impl PreparedGammaDesign {
    /// Read `x` and `y`, or `None` when the compact fit does not apply: column
    /// 0 is not a constant 1, there are more than [`MAX_COLUMNS`] columns, an
    /// outcome is not positive, or the columns are not contiguous in memory.
    /// The caller then uses the dense fit.
    #[must_use]
    pub fn new(x: MatRef<'_, f64>, y: &[f64]) -> Option<Self> {
        if !is_gamma_outcome(y, x.nrows()) {
            return None;
        }
        Some(Self {
            independent: IndependentColumns::new(x, || CompactRows::new(x).map(Arc::new))?,
            y: y.to_vec(),
        })
    }

    /// `warm` on the columns that are fitted.
    ///
    /// # Errors
    ///
    /// When `warm` does not have one value for each column of the design as given, or for a
    /// ridge with aliased columns, over which a ridge divides the coefficient.
    fn start<'a>(&self, warm: &'a [f64], ridge: f64) -> Result<Cow<'a, [f64]>, Error> {
        epistat_core::check::same_length("warm", self.independent.columns, warm.len())?;
        match &self.independent.kept {
            None => Ok(Cow::Borrowed(warm)),
            Some(_) if ridge > 0.0 => Err(Error::Unsupported {
                what: "a ridge in a compact design with aliased columns",
            }),
            Some(kept) => Ok(kept.iter().map(|&j| warm[j]).collect()),
        }
    }

    /// The fit on the columns of the design as given: an aliased one has the coefficient 0.
    fn finish(&self, (fitted, iterations): (Vec<f64>, usize)) -> PreparedGammaFit {
        let coefficients = match &self.independent.kept {
            None => fitted,
            Some(kept) => {
                let mut all = vec![0.0; self.independent.columns];
                for (&j, b) in kept.iter().zip(fitted) {
                    all[j] = b;
                }
                all
            }
        };
        PreparedGammaFit {
            coefficients,
            iterations,
        }
    }

    /// Rows of the design.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.independent.rows.n
    }

    /// Columns of the design, aliased ones included.
    #[must_use]
    pub const fn ncols(&self) -> usize {
        self.independent.columns
    }

    /// The gamma log-link fit under `weights`, from the raw-scale coefficients `warm`.
    ///
    /// It takes the steps of [`Tweedie::fit_data`](crate::Tweedie::fit_data) at power 2, which are
    /// those of [`epistat_glm::Glm::fit`], reading `max_iterations`, `tolerance` and
    /// `l2_penalty` from `options`. It makes one attempt and computes no standard errors.
    ///
    /// # Errors
    ///
    /// An [`Error`] when these weights give no reliable compact fit. The caller
    /// runs the dense fit for them.
    pub fn fit(
        &self,
        weights: CaseWeights<'_>,
        warm: &[f64],
        model: &Tweedie,
        scratch: &mut PreparedScratch,
    ) -> Result<PreparedGammaFit, Error> {
        let options = model.controls();
        let weights = check_weights(weights, self.independent.rows.n)?;
        let warm = self.start(warm, options.l2_penalty)?;
        fit_compact_gamma(
            &self.independent.rows,
            &self.y,
            weights,
            &warm,
            CompactGammaControl {
                ridge: options.l2_penalty,
                max_iterations: options.max_iterations,
                tolerance: options.tolerance,
                eta_bound: LINEAR_PREDICTOR_CLIP,
            },
            scratch,
        )
        .map(|fit| self.finish(fit))
    }

    /// [`PreparedGammaDesign::fit`] under each of [`BATCH`] weight columns, in their order,
    /// with the bits of that function and in less time than as many calls of it.
    ///
    /// # Errors
    ///
    /// An entry is the [`Error`] of [`PreparedGammaDesign::fit`] under that column.
    pub fn fit_batch(
        &self,
        weights: [CaseWeights<'_>; BATCH],
        warm: &[f64],
        model: &Tweedie,
        scratch: &mut PreparedScratch,
    ) -> [Result<PreparedGammaFit, Error>; BATCH] {
        let options = model.controls();
        let n = self.independent.rows.n;
        let mut fits = [const { None }; BATCH];
        if let Ok(warm) = self.start(warm, options.l2_penalty)
            && weights.iter().all(|w| check_weights(*w, n).is_ok())
        {
            let control = CompactGammaControl {
                ridge: options.l2_penalty,
                max_iterations: options.max_iterations,
                tolerance: options.tolerance,
                eta_bound: LINEAR_PREDICTOR_CLIP,
            };
            let columns = batch::BatchWeights {
                columns: weights.each_ref().map(CaseWeights::as_slice),
                rows: None,
            };
            let batch = &mut scratch.batch;
            fits = batch::fit_gamma(
                &self.independent.rows,
                &self.y,
                columns,
                &warm,
                control,
                batch,
            );
        }
        std::array::from_fn(|k| match fits[k].take() {
            Some(fit) => fit.map(|fit| self.finish(fit)),
            None => self.fit(weights[k], warm, model, scratch),
        })
    }
}

/// A design without an outcome, for the prepared designs of several outcomes.
///
/// The compact form of the design and the search for its aliased columns depend on the
/// design alone. They are made by the first outcome that needs them and kept, and the
/// designs of the other outcomes share them. Each design equals the one its own
/// constructor gives.
///
/// ```
/// use std::sync::Arc;
/// use epistat_linalg::Mat;
/// use epistat_semicontinuous::engine::PreparedCovariates;
///
/// let x = Mat::from_fn(100, 2, |i, j| if j == 0 { 1.0 } else { f64::from(i % 3 == 0) });
/// let covariates = PreparedCovariates::new(Arc::new(x));
/// for scale in [1.0, 10.0] {
///     let cost: Vec<f64> = (0..100).map(|i| scale * (1 + i % 7) as f64).collect();
///     let design = covariates.gamma(&cost).expect("representable");
///     assert_eq!(design.nrows(), 100);
/// }
/// ```
#[derive(Debug, Clone)]
pub struct PreparedCovariates {
    x: Arc<Mat<f64>>,
    all: OnceLock<Option<Arc<CompactRows>>>,
    independent: OnceLock<Option<IndependentColumns>>,
}

impl PreparedCovariates {
    /// The covariates `x`, the constant 1 in column 0.
    #[must_use]
    pub const fn new(x: Arc<Mat<f64>>) -> Self {
        Self {
            x,
            all: OnceLock::new(),
            independent: OnceLock::new(),
        }
    }

    fn all(&self) -> Option<Arc<CompactRows>> {
        self.all
            .get_or_init(|| CompactRows::new(Mat::as_ref(&self.x)).map(Arc::new))
            .clone()
    }

    /// [`PreparedGammaDesign::new`] of these covariates and `y`.
    #[must_use]
    pub fn gamma(&self, y: &[f64]) -> Option<PreparedGammaDesign> {
        if !is_gamma_outcome(y, self.x.nrows()) {
            return None;
        }
        let independent = self
            .independent
            .get_or_init(|| IndependentColumns::new(Mat::as_ref(&self.x), || self.all()))
            .clone()?;
        Some(PreparedGammaDesign {
            independent,
            y: y.to_vec(),
        })
    }

    /// [`PreparedTwoPartDesign::new`] of these covariates and `y`.
    #[must_use]
    pub fn two_part(&self, y: &[f64]) -> Option<PreparedTwoPartDesign> {
        PreparedTwoPartDesign::build(Mat::as_ref(&self.x), y, true, || self.all())
    }

    /// [`PreparedTwoPartDesign::for_penalised_fits`] of these covariates and `y`.
    #[must_use]
    pub fn two_part_for_penalised_fits(&self, y: &[f64]) -> Option<PreparedTwoPartDesign> {
        PreparedTwoPartDesign::build(Mat::as_ref(&self.x), y, false, || self.all())
    }
}

/// A design and an outcome, for two-part fits under many weight columns: a logit on every
/// row and a gamma log-link on the rows with a positive outcome.
#[derive(Debug, Clone)]
pub struct PreparedTwoPartDesign {
    all: Arc<CompactRows>,
    positive: CompactRows,
    positive_rows: Vec<usize>,
    is_positive: Vec<f64>,
    y_positive: Vec<f64>,
    /// Whether the covariates separate the classes when every weight is positive, and
    /// `None` for a design without the search. Separation depends on the weights only
    /// through which rows have weight 0.
    separable: Option<bool>,
}

impl PreparedTwoPartDesign {
    /// Read `x` and `y`, or `None` when the compact fit does not apply: column
    /// 0 is not a constant 1, there are more than [`MAX_COLUMNS`] columns, the
    /// columns are not contiguous in memory, no row has a positive outcome, or
    /// a column is constant among those rows. The caller then uses the dense
    /// fit.
    #[must_use]
    pub fn new(x: MatRef<'_, f64>, y: &[f64]) -> Option<Self> {
        Self::build(x, y, true, || CompactRows::new(x).map(Arc::new))
    }

    /// As [`PreparedTwoPartDesign::new`], without the search for a separating direction,
    /// which a penalised logit does not need. A fit without a penalty is refused.
    #[must_use]
    pub fn for_penalised_fits(x: MatRef<'_, f64>, y: &[f64]) -> Option<Self> {
        Self::build(x, y, false, || CompactRows::new(x).map(Arc::new))
    }

    /// The design of `x` and `y`, with `all` giving the compact form of `x`.
    fn build(
        x: MatRef<'_, f64>,
        y: &[f64],
        search: bool,
        all: impl FnOnce() -> Option<Arc<CompactRows>>,
    ) -> Option<Self> {
        if y.len() != x.nrows() {
            return None;
        }
        let positive_rows: Vec<usize> = (0..y.len()).filter(|&i| y[i] > 0.0).collect();
        if positive_rows.is_empty() {
            return None;
        }
        let gathered = crate::matrix_ops::select_rows_ref(x, &positive_rows);
        if (1..x.ncols()).any(|j| column_is_constant(gathered.as_ref(), j)) {
            return None;
        }
        let is_positive: Vec<f64> = y.iter().map(|&value| f64::from(value > 0.0)).collect();
        let separable = if search {
            let unpenalised = TwoPartOptions::default();
            let reason = separation(x, &is_positive, &vec![1.0; y.len()], &unpenalised).ok()?;
            Some(matches!(reason, Some(InterceptOnly::Separable { .. })))
        } else {
            None
        };
        Some(Self {
            all: all()?,
            positive: CompactRows::new(gathered.as_ref())?,
            is_positive,
            y_positive: positive_rows.iter().map(|&i| y[i]).collect(),
            positive_rows,
            separable,
        })
    }

    /// What [`separation`] finds under weights that are all positive.
    fn full_support(&self, options: &TwoPartOptions) -> Result<Option<InterceptOnly>, Error> {
        let (positive, columns) = (self.positive.n, self.all.p);
        let minority = positive.min(self.all.n - positive);
        // A design without a positive outcome is not prepared.
        if minority == 0 {
            return Ok(Some(InterceptOnly::AllPositive));
        }
        if options.intercept_only_when_sparse && minority <= columns {
            return Ok(Some(InterceptOnly::Sparse { minority, columns }));
        }
        if options.regularisation.is_active() {
            return Ok(None);
        }
        let separable = self.separable.ok_or(Error::Unsupported {
            what: "a fit without a penalty in a design prepared for penalised fits",
        })?;
        Ok(separable.then_some(InterceptOnly::Separable { minority, columns }))
    }

    /// Rows of the design.
    #[must_use]
    pub fn nrows(&self) -> usize {
        self.all.n
    }

    /// Rows with a positive outcome, which the gamma part is fitted on.
    #[must_use]
    pub const fn positive_nrows(&self) -> usize {
        self.positive.n
    }

    /// Columns of the design.
    #[must_use]
    pub fn ncols(&self) -> usize {
        self.all.p
    }

    /// The logit and gamma fits under `weights`, from the raw-scale coefficients `warm`.
    ///
    /// They take the steps of [`TwoPart::fit_data`](crate::TwoPart::fit_data), which are those
    /// of [`epistat_glm::Glm::fit`], reading `max_iterations`, `tolerance`,
    /// `min_prevalence`, `policy` and `regularisation` from `options`. It makes one
    /// attempt and computes no covariance.
    ///
    /// # Errors
    ///
    /// An [`Error`] when these weights give no reliable compact fit, including an elastic
    /// net, which is not available here. The caller runs the dense fit for them.
    pub fn fit(
        &self,
        weights: CaseWeights<'_>,
        warm: &TwoPartWarmStart,
        model: &TwoPart,
        scratch: &mut PreparedScratch,
    ) -> Result<PreparedTwoPartFit, Error> {
        let options = model.controls();
        if let Regularisation::ElasticNet { .. } = options.regularisation {
            return Err(Error::Unsupported {
                what: "an elastic net in a compact design",
            });
        }
        let ridge = ridge(options.regularisation);

        let weights = check_weights(weights, self.all.n)?;
        let (beta_logit, iterations_logit, logit_intercept_only) =
            self.fit_logit(weights, &warm.logit, ridge, options, scratch)?;
        match logit_intercept_only {
            Some(InterceptOnly::AllZero) => return Err(Error::NoPositiveOutcome),
            Some(reason) if reason.is_refused(options.policy) => {
                return Err(separation_refusal(options.policy));
            }
            _ => {}
        }
        let (beta_gamma, iterations_gamma) =
            self.fit_gamma_part(weights, &warm.gamma, ridge, options, scratch)?;
        Ok(PreparedTwoPartFit {
            logit: beta_logit,
            gamma: beta_gamma,
            iterations_logit,
            iterations_gamma,
            logit_intercept_only,
        })
    }

    /// [`PreparedTwoPartDesign::fit`] under each of [`BATCH`] weight columns, in their
    /// order, with the bits of that function. The fits are made side by side when every
    /// weight is positive and the design separates no class, and one by one otherwise.
    ///
    /// # Errors
    ///
    /// An entry is the [`Error`] of [`PreparedTwoPartDesign::fit`] under that column.
    pub fn fit_batch(
        &self,
        weights: [CaseWeights<'_>; BATCH],
        warm: &TwoPartWarmStart,
        model: &TwoPart,
        scratch: &mut PreparedScratch,
    ) -> [Result<PreparedTwoPartFit, Error>; BATCH] {
        let options = &model.controls();
        let (n, p) = (self.all.n, self.all.p);
        let side_by_side = !matches!(options.regularisation, Regularisation::ElasticNet { .. })
            && self.full_support(options) == Ok(None)
            && warm.logit.len() == p
            && warm.gamma.len() == p
            && weights
                .iter()
                .all(|w| check_weights(*w, n).is_ok_and(|w| w.iter().all(|&w| w > 0.0)));
        let (mut logit, mut gamma) = ([const { None }; BATCH], [const { None }; BATCH]);
        if side_by_side {
            let ridge = ridge(options.regularisation);
            let mut columns = batch::BatchWeights {
                columns: weights.each_ref().map(CaseWeights::as_slice),
                rows: None,
            };
            let batch = &mut scratch.batch;
            logit = batch::fit_logit(self, columns, &warm.logit, ridge, *options, batch);
            columns.rows = Some(&self.positive_rows);
            let control = Self::gamma_control(ridge, *options);
            gamma = batch::fit_gamma(
                &self.positive,
                &self.y_positive,
                columns,
                &warm.gamma,
                control,
                batch,
            );
        }
        std::array::from_fn(|k| match (logit[k].take(), gamma[k].take()) {
            (Some(logit), Some(gamma)) => {
                let (logit, iterations_logit) = logit?;
                let (gamma, iterations_gamma) = gamma?;
                Ok(PreparedTwoPartFit {
                    logit,
                    gamma,
                    iterations_logit,
                    iterations_gamma,
                    logit_intercept_only: None,
                })
            }
            _ => self.fit(weights[k], warm, model, scratch),
        })
    }

    const fn gamma_control(ridge: f64, options: TwoPartOptions) -> CompactGammaControl {
        CompactGammaControl {
            ridge,
            max_iterations: options.max_iterations,
            tolerance: options.tolerance,
            eta_bound: GAMMA_LOG_LINK_ETA_CLAMP,
        }
    }

    fn fit_logit(
        &self,
        weights: &[f64],
        warm: &[f64],
        ridge: f64,
        options: TwoPartOptions,
        scratch: &mut PreparedScratch,
    ) -> Result<(Vec<f64>, usize, Option<InterceptOnly>), Error> {
        let design = &self.all;
        let (n, p) = (design.n, design.p);
        let y = &self.is_positive;

        // Without a finite estimate the model is the intercept-only prevalence, as in
        // the dense fit.
        let full_support = self.full_support(&options)?;
        let reason = if weights.iter().all(|&w| w > 0.0) {
            full_support
        } else {
            separation(design.shifted_design().as_ref(), y, weights, &options)?
        };
        if let Some(reason) = reason {
            let beta = prevalence_coefficients(y, weights, p, options.min_prevalence);
            return Ok((beta, 0, Some(reason)));
        }

        let PreparedScratch {
            products,
            dense_slopes,
            dense_acc,
            cross,
            beta,
            candidate,
            best: previous,
            eta,
            mu,
            search_eta: derivative,
            weighted_response,
            irls_weights,
            ..
        } = scratch;
        warm_values(warm, p, beta)?;
        // On the shifted design. An IRLS step does not depend on an affine change of the
        // columns, so the iterates are those of the raw design.
        beta[0] = design.shifted_from_raw(beta);

        let eta = column_buffer(eta, n);
        let prob = column_buffer(mu, n);
        let derivative = column_buffer(derivative, n);
        let wz = column_buffer(weighted_response, n);
        let irls = column_buffer(irls_weights, n);
        let cross = column_buffer(cross, p);
        let candidate = column_buffer(candidate, p);
        let previous = column_buffer(previous, p);

        let mut predict =
            |coefficients: &[f64], eta: &mut [f64], prob: &mut [f64], d: &mut [f64]| {
                design.linear_predictor(coefficients[0], coefficients, dense_slopes, eta);
                Link::Logit.inverse_and_derivative_into(eta, prob, d);
            };
        predict(beta, eta, prob, derivative);
        let mut old_deviance = binomial_deviance(y, prob, weights);
        previous.copy_from_slice(beta);
        let mut old_criterion = old_deviance + penalty(ridge, beta);

        for iteration in 1..=options.max_iterations {
            for i in 0..n {
                let (slope, prior) = (derivative[i], weights[i]);
                if prior > 0.0 && slope != 0.0 {
                    irls[i] = prior * slope * slope / (prob[i] * (1.0 - prob[i]));
                    wz[i] = irls[i] * (eta[i] + (y[i] - prob[i]) / slope);
                } else {
                    irls[i] = 0.0;
                    wz[i] = 0.0;
                }
            }
            design.weighted_gram(irls, products);
            let mut information = uncentred_information(products, p);
            add_ridge_to_diagonal(&mut information, ridge, true);
            let factor = factor_checked(&information)?;
            design.weighted_sums(wz, dense_acc, cross);
            let solved = solve_checked(&factor, &column_vector(cross))?;
            candidate.copy_from_slice(solved.col_as_slice(0));

            predict(candidate, eta, prob, derivative);
            let mut deviance = binomial_deviance(y, prob, weights);
            let mut halvings = 0;
            while !deviance.is_finite()
                || rises(
                    deviance + penalty(ridge, candidate),
                    old_criterion,
                    options.tolerance,
                )
            {
                halvings += 1;
                if halvings > options.max_iterations {
                    return Err(Error::NotFinite);
                }
                for (b, &old) in candidate.iter_mut().zip(previous.iter()) {
                    *b = f64::midpoint(*b, old);
                }
                predict(candidate, eta, prob, derivative);
                deviance = binomial_deviance(y, prob, weights);
            }
            beta.copy_from_slice(candidate);
            if (deviance - old_deviance).abs() / (0.1 + deviance.abs()) < options.tolerance {
                if beta.iter().any(|value| !value.is_finite()) {
                    return Err(Error::NotFinite);
                }
                beta[0] = design.raw_from_shifted(beta[0], beta);
                return Ok((beta.clone(), iteration, None));
            }
            old_deviance = deviance;
            old_criterion = deviance + penalty(ridge, beta);
            previous.copy_from_slice(beta);
        }
        Err(Error::NotConverged {
            iterations: options.max_iterations,
        })
    }

    fn fit_gamma_part(
        &self,
        weights: &[f64],
        warm: &[f64],
        ridge: f64,
        options: TwoPartOptions,
        scratch: &mut PreparedScratch,
    ) -> Result<(Vec<f64>, usize), Error> {
        let mut positive_weights = std::mem::take(&mut scratch.positive_weights);
        positive_weights.clear();
        positive_weights.extend(self.positive_rows.iter().map(|&i| weights[i]));
        let fit = fit_compact_gamma(
            &self.positive,
            &self.y_positive,
            &positive_weights,
            warm,
            Self::gamma_control(ridge, options),
            scratch,
        );
        scratch.positive_weights = positive_weights;
        fit
    }
}

/// The controls of [`fit_compact_gamma`].
#[derive(Clone, Copy)]
struct CompactGammaControl {
    /// The ridge on every coefficient but the intercept.
    ridge: f64,
    max_iterations: usize,
    /// glm's `epsilon`, on the relative change of the deviance and on the
    /// change of the coefficients.
    tolerance: f64,
    /// A converged fit whose largest $\lvert \eta \rvert$ reaches this is refused with
    /// [`Error::Saturated`].
    eta_bound: f64,
}

/// The gamma log-link fit of the compact `design` and positive outcomes `y` under
/// `positive_weights`, from the raw-scale coefficients `warm`, in the steps of
/// [`epistat_glm::Glm::fit`]: the working weights are the prior weights, so the
/// information is factored once; a step is halved while the deviance is not finite or
/// falls by less than [`SUFFICIENT_DECREASE`] of what its slope promises, with the
/// [`penalty`] ([`epistat_glm::Glm::sufficient_decrease`]); and the fit stops when
/// $\lvert D - D_{\text{old}} \rvert / (\lvert D \rvert + 0.1)$ and glm's coefficient change
/// ([`epistat_glm::fit::coefficient_change`]) on the centred design are both below the
/// tolerance. One that does not stop in `max_iterations` goes on with Newton's method
/// ([`compact_newton`]) and then with these steps again, as the dense fit does. The
/// column scales are those of the centred columns, read off the diagonal of the centred
/// information, and 1 for the intercept.
/// Returns the raw-scale coefficients and the iterations.
fn fit_compact_gamma(
    design: &CompactRows,
    y: &[f64],
    positive_weights: &[f64],
    warm: &[f64],
    control: CompactGammaControl,
    scratch: &mut PreparedScratch,
) -> Result<(Vec<f64>, usize), Error> {
    let (n, p) = (design.n, design.p);
    let PreparedScratch {
        products,
        means,
        dense_slopes,
        dense_acc,
        cross,
        beta,
        candidate,
        best: previous,
        eta,
        mu,
        weighted_response,
        scales,
        ..
    } = scratch;
    warm_values(warm, p, beta)?;

    // The working weights of the gamma family with log link are the prior weights,
    // so the information is the same in every iteration.
    design.weighted_gram(positive_weights, products);
    let mut information = centred_information(products, p, means)?;
    let coefficient_tolerance =
        crate::glm_part::coefficient_tolerance(Family::Gamma, control.tolerance);
    let total = information[(0, 0)];
    scales.clear();
    scales.push(1.0);
    scales.extend((1..p).map(|j| (information[(j, j)] / total).sqrt()));
    if control.ridge > 0.0 {
        add_ridge_to_diagonal(&mut information, control.ridge, true);
    }
    let factor = factor_checked(&information)?;

    beta[0] = design.shifted_from_raw(beta) + lanes::dot(&beta[1..p], &means[1..p]);
    let shifted_intercept =
        |centred: f64, slopes: &[f64]| centred - lanes::dot(&slopes[1..p], &means[1..p]);

    let eta = column_buffer(eta, n);
    let mu = column_buffer(mu, n);
    let wz = column_buffer(weighted_response, n);
    let cross = column_buffer(cross, p);
    let candidate = column_buffer(candidate, p);
    let previous = column_buffer(previous, p);

    let mut predict = |coefficients: &[f64], eta: &mut [f64], mu: &mut [f64]| {
        let shifted = shifted_intercept(coefficients[0], coefficients);
        design.linear_predictor(shifted, coefficients, dense_slopes, eta);
        Link::Log.inverse_into(eta, mu);
    };
    let log_y = logs(y);
    let deviance_at =
        |eta: &[f64], mu: &[f64]| log_link_gamma_deviance(y, &log_y, eta, mu, positive_weights);
    predict(beta, eta, mu);
    let mut old_deviance = deviance_at(eta, mu);
    previous.copy_from_slice(beta);

    let mut iterations = 0;
    let mut newton_steps = 0;
    let mut finished_by_newton = false;
    loop {
        if iterations == control.max_iterations && !finished_by_newton {
            finished_by_newton = true;
            beta[0] = shifted_intercept(beta[0], beta);
            newton_steps = compact_newton(
                design,
                y,
                positive_weights,
                beta,
                means,
                scales,
                control,
                products,
            )?;
            beta[0] += lanes::dot(&beta[1..p], &means[1..p]);
            predict(beta, eta, mu);
            old_deviance = deviance_at(eta, mu);
            previous.copy_from_slice(beta);
        } else if iterations == 2 * control.max_iterations {
            return Err(Error::NotConverged { iterations });
        }
        iterations += 1;
        for ((((slot, &e), &m), &yi), &w) in wz
            .iter_mut()
            .zip(eta.iter())
            .zip(mu.iter())
            .zip(y)
            .zip(positive_weights)
        {
            *slot = w * (e + (yi - m) / m);
        }
        design.weighted_sums(wz, dense_acc, cross);
        let total = cross[0];
        let rhs = Mat::from_fn(p, 1, |j, _| {
            if j == 0 {
                total
            } else {
                cross[j] - means[j] * total
            }
        });
        let solved = solve_checked(&factor, &rhs)?;
        candidate.copy_from_slice(solved.col_as_slice(0));

        predict(candidate, eta, mu);
        let mut deviance = deviance_at(eta, mu);
        let mut halvings = 0;
        let old_criterion = old_deviance + penalty(control.ridge, previous);
        let mut required =
            SUFFICIENT_DECREASE * promised_decrease(information.as_ref(), candidate, previous);
        while !deviance.is_finite()
            || mu.iter().any(|m| !m.is_finite())
            || falls_short(
                deviance + penalty(control.ridge, candidate),
                old_criterion,
                required,
                control.tolerance,
            )
        {
            halvings += 1;
            if halvings > control.max_iterations {
                return Err(Error::NotFinite);
            }
            for (b, &old) in candidate.iter_mut().zip(previous.iter()) {
                *b = f64::midpoint(*b, old);
            }
            required /= 2.0;
            predict(candidate, eta, mu);
            deviance = deviance_at(eta, mu);
        }
        beta.copy_from_slice(candidate);
        let deviance_settled =
            (deviance - old_deviance).abs() / (0.1 + deviance.abs()) < control.tolerance;
        let coefficients_settled = coefficient_tolerance
            .is_none_or(|tolerance| coefficient_change(beta, previous, scales) < tolerance);
        if deviance_settled && coefficients_settled {
            let max_eta = eta.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
            if max_eta >= control.eta_bound {
                return Err(Error::Saturated);
            }
            let shifted = shifted_intercept(beta[0], beta);
            beta[0] = design.raw_from_shifted(shifted, beta);
            return Ok((beta.clone(), iterations + newton_steps));
        }
        old_deviance = deviance;
        previous.copy_from_slice(beta);
    }
}

/// Newton's method for the gamma log-link fit of the compact `design`, from and to the
/// coefficients `beta` of the shifted design with no centring.
///
/// The steps are those of [`crate::newton`] at $p = 2$: the observed information has the
/// weights $h_i = w_i y_i / \mu_i$, and the score the weights $h_i - w_i$. Each step is
/// solved on the columns centred at their means under $h$. A step is halved as in
/// [`fit_compact_gamma`], whose `means` and `scales` measure the coefficient change.
/// Returns the steps taken.
#[expect(
    clippy::too_many_arguments,
    reason = "the parts of one fit, each borrowed on its own"
)]
fn compact_newton(
    design: &CompactRows,
    y: &[f64],
    weights: &[f64],
    beta: &mut [f64],
    means: &[f64],
    scales: &[f64],
    control: CompactGammaControl,
    products: &mut Products,
) -> Result<usize, Error> {
    let (n, p) = (design.n, design.p);
    let (mut dense_slopes, mut dense_acc) = (Vec::new(), Vec::new());
    let (mut eta, mut mu) = (vec![0.0; n], vec![0.0; n]);
    let (mut curvature, mut score) = (vec![0.0; n], vec![0.0; n]);
    let mut gradient = vec![0.0; p];
    let mut centres = Vec::new();
    let mut criterion_at = |beta: &[f64], mu: &mut [f64]| {
        design.linear_predictor(beta[0], beta, &mut dense_slopes, &mut eta);
        Link::Log.inverse_into(&eta, mu);
        gamma_deviance(y, mu, weights) + penalty(control.ridge, beta)
    };
    let about = |beta: &[f64], at: &[f64]| {
        let mut out = beta.to_vec();
        out[0] += lanes::dot(&beta[1..], &at[1..]);
        out
    };
    let mut criterion = criterion_at(beta, &mut mu);
    for step in 1..=control.max_iterations {
        for ((((h, u), &yi), &m), &w) in curvature
            .iter_mut()
            .zip(&mut score)
            .zip(y)
            .zip(&mu)
            .zip(weights)
        {
            *h = w * yi / m;
            *u = *h - w;
        }
        design.weighted_gram(&curvature, products);
        let mut information = centred_information(products, p, &mut centres)?;
        if control.ridge > 0.0 {
            add_ridge_to_diagonal(&mut information, control.ridge, true);
        }
        design.weighted_sums(&score, &mut dense_acc, &mut gradient);
        let total = gradient[0];
        let rhs = Mat::from_fn(p, 1, |j, _| {
            if j == 0 {
                total
            } else {
                gradient[j] - centres[j] * total - control.ridge * beta[j]
            }
        });
        let direction = solve_checked(&factor_checked(&information)?, &rhs)?;
        let direction = direction.col_as_slice(0);
        let mut next: Vec<f64> = beta.iter().zip(direction).map(|(b, d)| b + d).collect();
        next[0] -= lanes::dot(&direction[1..], &centres[1..]);
        let mut required = SUFFICIENT_DECREASE
            * promised_decrease(
                information.as_ref(),
                &about(&next, &centres),
                &about(beta, &centres),
            );
        let mut reached = criterion_at(&next, &mut mu);
        let mut halvings = 0;
        while !reached.is_finite() || falls_short(reached, criterion, required, control.tolerance) {
            halvings += 1;
            if halvings > control.max_iterations {
                return Err(Error::NotFinite);
            }
            for (b, &old) in next.iter_mut().zip(beta.iter()) {
                *b = f64::midpoint(*b, old);
            }
            required /= 2.0;
            reached = criterion_at(&next, &mut mu);
        }
        let change = coefficient_change(&about(&next, means), &about(beta, means), scales);
        beta.copy_from_slice(&next);
        criterion = reached;
        if halvings == 0 && change < control.tolerance {
            return Ok(step);
        }
    }
    Err(Error::NotConverged {
        iterations: control.max_iterations,
    })
}

/// $\log y_i$ of positive outcomes.
fn logs(y: &[f64]) -> Vec<f64> {
    let mut logs = y.to_vec();
    math::ln_in_place(&mut logs);
    logs
}

/// $\log(y / \mu)$ under the log link, from `log_y` and the linear predictor
/// `eta`: the link keeps $\mu$ at or above the machine epsilon, whose logarithm
/// is [`LOG_SMALLEST_MEAN`].
#[inline]
fn log_ratio(log_y: f64, eta: f64) -> f64 {
    log_y - eta.max(LOG_SMALLEST_MEAN)
}

/// $\log 2^{-52}$.
const LOG_SMALLEST_MEAN: f64 = -52.0 * std::f64::consts::LN_2;

/// [`gamma_deviance`] with $\log(y_i / \mu_i)$ from [`log_ratio`], which takes
/// one logarithm per outcome for all iterations of a fit.
fn log_link_gamma_deviance(
    y: &[f64],
    log_y: &[f64],
    eta: &[f64],
    mu: &[f64],
    weights: &[f64],
) -> f64 {
    let terms: Vec<f64> = y
        .iter()
        .zip(log_y)
        .zip(eta)
        .zip(mu)
        .zip(weights)
        .map(|((((&yi, &log), &e), &m), &w)| -2.0 * w * (log_ratio(log, e) - (yi - m) / m))
        .collect();
    lanes::sum(&terms)
}

/// $\lambda \sum_{j \ge 1} \beta_j^2$, with $\lambda$ the `ridge`, over the coefficients
/// but the intercept.
fn penalty(ridge: f64, beta: &[f64]) -> f64 {
    ridge * beta.iter().skip(1).map(|b| b * b).sum::<f64>()
}

/// Whether a logit step to `criterion`, the deviance with the [`penalty`], is halved: the
/// rule of [`epistat_glm::Glm::halve_rising_deviance`].
fn rises(criterion: f64, old: f64, tolerance: f64) -> bool {
    falls_short(criterion, old, 0.0, tolerance)
}

/// The binomial deviance of a 0/1 indicator, $-2 \sum_i w_i \log \hat p_{i}$ with
/// $\hat p_{i}$ the fitted probability of the observed class of row $i$, as glm
/// computes it.
fn binomial_deviance(y: &[f64], prob: &[f64], weights: &[f64]) -> f64 {
    let mut terms: Vec<f64> = y
        .iter()
        .zip(prob)
        .map(|(&yi, &pi)| if yi > 0.0 { pi } else { 1.0 - pi })
        .collect();
    math::ln_in_place(&mut terms);
    for (t, &wi) in terms.iter_mut().zip(weights) {
        *t *= -2.0 * wi;
    }
    epistat_stats::sum::lanes::sum(&terms)
}

/// A design for averaging fitted means over its rows, with coefficients from any fit.
///
/// Constant columns are allowed here, since nothing is centred.
#[derive(Debug, Clone)]
pub struct PreparedPredictionDesign {
    rows: CompactRows,
}

impl PreparedPredictionDesign {
    /// Read `x`, or `None` when column 0 is not a constant 1, there are more than
    /// [`MAX_COLUMNS`] columns, there are no rows, or the columns are not contiguous in
    /// memory.
    #[must_use]
    pub fn new(x: MatRef<'_, f64>) -> Option<Self> {
        Some(Self {
            rows: CompactRows::new(x)?,
        })
    }

    /// Rows of the design.
    #[must_use]
    pub const fn nrows(&self) -> usize {
        self.rows.n
    }

    /// The mean of $\exp(x_i^\top \beta)$ over the rows, with the linear predictor clamped as
    /// in [`TweedieFit::predict_mean`](crate::tweedie::TweedieFit::predict_mean):
    /// $\sum_i w_i m_i / \sum_i w_i$ over the rows with $w_i \ne 0$. `beta` is on the raw design.
    ///
    /// # Panics
    ///
    /// Panics if `weights` is not as long as the design has rows, or `beta` is shorter
    /// than the design has columns.
    #[must_use]
    pub fn mean_gamma(&self, coefficients: &[f64], weights: &[f64]) -> f64 {
        self.weighted_mean([coefficients], weights, |[eta]| {
            exp_clamped_in_place(eta, LINEAR_PREDICTOR_CLIP);
        })
    }

    /// The mean of the two-part prediction over the rows, as in
    /// [`TwoPartFit::predict_mean`](crate::two_part::TwoPartFit::predict_mean):
    /// $\sum_i w_i m_i / \sum_i w_i$ over the rows with $w_i \ne 0$. The coefficients are on the raw design.
    ///
    /// # Panics
    ///
    /// Panics if `weights` is not as long as the design has rows, or a coefficient vector
    /// is shorter than the design has columns.
    #[must_use]
    pub fn mean_two_part(&self, logit: &[f64], gamma: &[f64], weights: &[f64]) -> f64 {
        self.weighted_mean([logit, gamma], weights, two_part_means)
    }

    /// [`PreparedPredictionDesign::mean_gamma`] for each of [`BATCH`] coefficient vectors
    /// under its own weights, with the bits of that function.
    ///
    /// # Panics
    ///
    /// As [`PreparedPredictionDesign::mean_gamma`].
    #[must_use]
    pub fn mean_gamma_batch(
        &self,
        coefficients: [&[f64]; BATCH],
        weights: [&[f64]; BATCH],
    ) -> [f64; BATCH] {
        if !self.averages_every_row(weights) {
            return std::array::from_fn(|k| self.mean_gamma(coefficients[k], weights[k]));
        }
        let columns = batch::BatchWeights {
            columns: weights,
            rows: None,
        };
        batch::weighted_means(&self.rows, [coefficients], columns, |[eta]| {
            exp_clamped_in_place(eta, LINEAR_PREDICTOR_CLIP);
        })
    }

    /// [`PreparedPredictionDesign::mean_two_part`] for each of [`BATCH`] pairs of
    /// coefficient vectors under its own weights, with the bits of that function.
    ///
    /// # Panics
    ///
    /// As [`PreparedPredictionDesign::mean_two_part`].
    #[must_use]
    pub fn mean_two_part_batch(
        &self,
        logit: [&[f64]; BATCH],
        gamma: [&[f64]; BATCH],
        weights: [&[f64]; BATCH],
    ) -> [f64; BATCH] {
        if !self.averages_every_row(weights) {
            return std::array::from_fn(|k| self.mean_two_part(logit[k], gamma[k], weights[k]));
        }
        let columns = batch::BatchWeights {
            columns: weights,
            rows: None,
        };
        batch::weighted_means(&self.rows, [logit, gamma], columns, two_part_means)
    }

    /// Whether no row is left out of an average under any of `weights`.
    fn averages_every_row(&self, weights: [&[f64]; BATCH]) -> bool {
        weights
            .iter()
            .all(|w| w.len() == self.rows.n && w.iter().all(|&w| w != 0.0))
    }

    /// $\sum_i w_i m_i / \sum_i w_i$ over the rows with $w_i \ne 0$, added in row order,
    /// where `means` turns the linear predictors of a run of such rows under
    /// `coefficients`, one buffer for each, into the rows' means in the first.
    fn weighted_mean<const K: usize>(
        &self,
        coefficients: [&[f64]; K],
        weights: &[f64],
        means: impl Fn([&mut [f64]; K]),
    ) -> f64 {
        const BLOCK: usize = 4096;
        assert_eq!(weights.len(), self.rows.n, "one weight per row");
        let intercepts = coefficients.map(|c| self.rows.shifted_from_raw(c));
        let dense = coefficients.map(|c| {
            let mut d = Vec::new();
            self.rows.select_dense(c, &mut d);
            d
        });
        let mut buffers = [(); K].map(|()| Vec::with_capacity(BLOCK));
        let mut kept = Vec::with_capacity(BLOCK);
        let (mut sum, mut total) = (0.0_f64, 0.0_f64);
        for start in (0..self.rows.n).step_by(BLOCK) {
            kept.clear();
            for buffer in &mut buffers {
                buffer.clear();
            }
            for (i, &weight) in weights
                .iter()
                .enumerate()
                .take((start + BLOCK).min(self.rows.n))
                .skip(start)
            {
                if weight != 0.0 {
                    kept.push(weight);
                    for (k, buffer) in buffers.iter_mut().enumerate() {
                        buffer.push(self.rows.row_eta(
                            i,
                            intercepts[k],
                            coefficients[k],
                            &dense[k],
                        ));
                    }
                }
            }
            means(buffers.each_mut().map(Vec::as_mut_slice));
            for (&weight, &value) in kept.iter().zip(&buffers[0]) {
                sum += weight * value;
                total += weight;
            }
        }
        sum / total
    }
}

/// The two-part mean $p m$ of each row in the first slice, from the linear predictors of
/// the logit and of the gamma part.
fn two_part_means([prob, mean]: [&mut [f64]; 2]) {
    inverse_logit_in_place(prob);
    exp_clamped_in_place(mean, GAMMA_LOG_LINK_ETA_CLAMP);
    for (p, m) in prob.iter_mut().zip(mean.iter()) {
        *p *= m;
    }
}
