//! Distribution draws on a [`Stream`]: the standard normal, the gamma family,
//! the Beta, the binomial, and the Wishart and inverse Wishart matrices.
//!
//! # Algorithm
//!
//! [`Stream::normal`] is the Box-Muller transform \[1\]. For two successive
//! uniforms $u_1$ and $u_2$ on $[0, 1)$,
//!
//! $$
//! z = \sqrt{-2 \log \max(u_1, m)} \cos(2 \pi u_2),
//! $$
//!
//! where $m$ is `f64::MIN_POSITIVE`, the smallest positive normal `f64`, so
//! that a uniform of exactly 0 does not give an infinite radius. The sine of
//! the same angle is an independent standard normal, which
//! [`Stream::fill_normals`] uses for every second value of a slice. The cosine
//! and sine are those of `epistat_kernels::math::sin_cos_turns` at $u_2$, the
//! angle in turns, so $2 \pi u_2$ is not rounded before them, and
//! [`Stream::fill_normals`] forms the logarithms, sines and cosines of a run
//! of pairs at a time.
//!
//! [`Stream::gamma`] is Marsaglia and Tsang \[2\]. For shape $a \ge 1$ let
//! $d = a - 1/3$ and $c = 1 / \sqrt{9 d}$. Draw a standard normal $z$ and a
//! uniform $u$, and with $v = (1 + c z)^3$ accept $d v$ if $v > 0$ and
//!
//! $$
//! u < 1 - 0.0331 z^4 \quad \text{or} \quad \log u < z^2 / 2 + d (1 - v + \log v).
//! $$
//!
//! Otherwise draw again. For $a < 1$ the draw is $g \thinspace w^{1/a}$ with
//! $g$ a gamma variate of shape $a + 1$ and $w = 1 - u$ for a uniform $u$
//! (floored at $m$), drawn before $g$ \[2\]. The result is multiplied by the
//! scale. A chi-square variate with $k$ degrees of freedom is a gamma variate
//! of shape $k / 2$ and scale 2, and a Beta variate is $x / (x + y)$ for
//! independent gamma variates $x$ and $y$ of scale 1 and the two shapes.
//!
//! [`Stream::binomial`] splits at a Beta variate \[4\]. The $k$-th smallest
//! of $n$ uniforms is $x \sim \operatorname{Beta}(k, n + 1 - k)$. With
//! $k = 1 + \lfloor n / 2 \rfloor$, the number of the $n$ uniforms below $p$
//! is
//!
//! $$
//! \begin{cases}
//! k + \operatorname{Binomial}\bigl(n - k, (p - x) / (1 - x)\bigr) & \text{when } x < p, \cr
//! \operatorname{Binomial}(k - 1, p / x) & \text{otherwise,}
//! \end{cases}
//! $$
//!
//! so each Beta draw halves $n$. Once $n$ is at most 10 the remaining trials
//! are counted directly, one uniform each, a success when the uniform is
//! below $p$. The draw is exact, and takes about $\log_2 n$ Beta variates.
//!
//! [`Stream::wishart`] is the Bartlett decomposition \[3\]. For a scale matrix
//! $S = L L^\top$ with $L$ lower triangular and $p$ rows, let $A$ be lower
//! triangular with $A_{ii} = \sqrt{c_i}$ for a chi-square variate $c_i$ with
//! $\nu - i$ degrees of freedom ($i$ from 0), and $A_{ij}$ a standard normal
//! for $j < i$, drawn row by row, the diagonal first. Then
//! $W = (L A)(L A)^\top$ has the Wishart distribution with $\nu$ degrees of
//! freedom and scale $S$, and mean $\nu S$. [`Stream::inverse_wishart`] draws
//! the same $A$ and returns $(L A^{-\top})(L A^{-\top})^\top$, which is the
//! inverse of a Wishart matrix with scale $S^{-1}$ and so has mean
//! $S / (\nu - p - 1)$ for $\nu > p + 1$. It is not the inverse of the matrix
//! [`Stream::wishart`] returns from the same stream, and it needs only the
//! triangular inverse of $A$, not a general matrix inverse.
//!
//! # Edge cases
//!
//! A non-positive or non-finite shape, scale or degrees of freedom, a binomial
//! probability outside $[0, 1]$, a Wishart with $\nu \le p - 1$, a scale
//! factor with a non-positive or non-finite diagonal, or a scale
//! [`Covariance`] with an undefined entry is an [`Error`], whose
//! [`InputError`] names the parameter. No draw is taken before the check.
//!
//! # Reproducibility
//!
//! The uniforms are exact (see the crate documentation). The logarithms,
//! sines and cosines are those of `epistat_kernels::math`, which give the same
//! bits on every platform and at every instruction set, and `sqrt` is
//! correctly rounded, so the normal draws are the same everywhere. The gamma
//! draws of a shape below 1, and the chi-square, Beta and Wishart draws that
//! take one, also call `powf` from the platform's maths library, and agree
//! between platforms as far as it does. No fused multiply-add is used.
//!
//! # References
//!
//! 1. Box GEP, Muller ME. A note on the generation of random normal deviates.
//!    Ann Math Stat. 1958;29(2):610-1.
//! 2. Marsaglia G, Tsang WW. A simple method for generating gamma variables.
//!    ACM Trans Math Softw. 2000;26(3):363-72. doi:10.1145/358407.358414
//! 3. Smith WB, Hocking RR. Algorithm AS 53: Wishart variate generator.
//!    J R Stat Soc Ser C. 1972;21(3):341-5. doi:10.2307/2346290
//! 4. Knuth DE. The Art of Computer Programming, vol 2. 3rd ed. Addison-Wesley;
//!    1997. Section 3.4.1, exercise 22 (binomial variates by Beta splitting).

use epistat_core::{Covariance, InputError, check};
use epistat_kernels::math;

use crate::{Error, Stream};

fn positive(value: f64, what: &'static str) -> Result<(), Error> {
    Ok(check::positive(what, value)?)
}

impl Stream {
    /// A standard normal variate by Box-Muller from two uniforms: the first
    /// is floored at `f64::MIN_POSITIVE`, and the result is
    /// $\sqrt{-2 \log u_1} \cos(2 \pi u_2)$.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0_f64 * math::ln(u1)).sqrt() * math::sin_cos_turns(u2).1
    }

    /// Fills `out` with standard normal variates, two per pair of uniforms:
    /// the cosine and the sine of the same Box-Muller angle. A last odd
    /// position takes one [`Stream::normal`]. The values are those of the
    /// formulas of [`Stream::normal`], with the logarithms, sines and cosines
    /// of a run of pairs formed eight at a time.
    pub fn fill_normals(&mut self, out: &mut [f64]) {
        const RUN: usize = 128;
        let (mut logs, mut turns) = ([0.0; RUN], [0.0; RUN]);
        let (mut sines, mut cosines) = ([0.0; RUN], [0.0; RUN]);
        let (pairs, rest) = out.as_chunks_mut::<2>();
        for run in pairs.chunks_mut(RUN) {
            let len = run.len();
            for (l, t) in logs[..len].iter_mut().zip(&mut turns[..len]) {
                *l = self.uniform().max(f64::MIN_POSITIVE);
                *t = self.uniform();
            }
            math::ln_in_place(&mut logs[..len]);
            math::sin_cos_turns_into(&turns[..len], &mut sines[..len], &mut cosines[..len]);
            for (k, pair) in run.iter_mut().enumerate() {
                let radius = (-2.0_f64 * logs[k]).sqrt();
                *pair = [radius * cosines[k], radius * sines[k]];
            }
        }
        if let [last] = rest {
            *last = self.normal();
        }
    }

    /// Fills `out` with independent signs, `+1.0` for a set bit and `-1.0`
    /// for a clear one, taking 64 signs from each output of the stream from
    /// the lowest bit up, as [`crate::rademacher_sum`] does.
    pub fn fill_signs(&mut self, out: &mut [f64]) {
        for chunk in out.chunks_mut(64) {
            let mut bits = self.next_u64();
            for sign in chunk {
                *sign = if bits & 1 == 1 { 1.0 } else { -1.0 };
                bits >>= 1;
            }
        }
    }

    /// A gamma variate with the given shape and scale, mean the product of the
    /// two,
    /// by the method of Marsaglia and Tsang.
    ///
    /// # Errors
    ///
    /// [`Error`] when the shape or the scale is not positive and finite.
    pub fn gamma(&mut self, shape: f64, scale: f64) -> Result<f64, Error> {
        positive(shape, "shape")?;
        positive(scale, "scale")?;
        Ok(self.gamma_unchecked(shape, scale))
    }

    fn gamma_unchecked(&mut self, shape: f64, scale: f64) -> f64 {
        if shape < 1.0 {
            let u = (1.0_f64 - self.uniform()).max(f64::MIN_POSITIVE);
            return self.gamma_unchecked(shape + 1.0, scale) * math::pow(u, 1.0 / shape);
        }
        let shape_minus_third = shape - (1.0 / 3.0);
        let coefficient = (1.0 / (9.0 * shape_minus_third)).sqrt();
        loop {
            let z = self.normal();
            let base = 1.0 + coefficient * z;
            if base <= 0.0 {
                continue;
            }
            let cube = base * base * base;
            let u = self.uniform();
            if u < 1.0 + (0.0331 * z * z * z) * (-z) {
                return scale * shape_minus_third * cube;
            }
            if math::ln(u) < shape_minus_third * (1.0 - cube + math::ln(cube)) + (0.5 * z) * z {
                return scale * shape_minus_third * cube;
            }
        }
    }

    /// A chi-square variate with `df` degrees of freedom, a gamma variate of
    /// shape $\nu / 2$ and scale 2 for $\nu$ = `df`.
    ///
    /// # Errors
    ///
    /// [`Error`] when `df` is not positive and finite.
    pub fn chi_square(&mut self, df: f64) -> Result<f64, Error> {
        positive(df, "df")?;
        Ok(self.gamma_unchecked(0.5 * df, 2.0))
    }

    /// A Beta(`alpha`, `beta`) variate, $x / (x + y)$ for independent gamma
    /// variates $x$ of shape `alpha` and $y$ of shape `beta`, both of scale 1.
    ///
    /// The values are not those of `rand_distr::Beta` driven by the same
    /// stream, which uses another algorithm.
    ///
    /// # Errors
    ///
    /// [`Error`] when a shape is not positive and finite.
    pub fn beta(&mut self, alpha: f64, beta: f64) -> Result<f64, Error> {
        positive(alpha, "alpha")?;
        positive(beta, "beta")?;
        let x = self.gamma_unchecked(alpha, 1.0);
        let y = self.gamma_unchecked(beta, 1.0);
        let total = x + y;
        // Both gamma variates can underflow to 0 for very small shapes.
        Ok(if total > 0.0 { x / total } else { 0.5 })
    }

    /// A binomial variate, the number of successes in `n` trials of
    /// probability `p`, by splitting at Beta variates as described in the
    /// module documentation. Exact, and logarithmic in `n` in Beta draws.
    ///
    /// # Errors
    ///
    /// [`Error`] when `p` is not in `[0, 1]`.
    pub fn binomial(&mut self, n: u64, p: f64) -> Result<u64, Error> {
        check::probability("p", p)?;
        let (mut n, mut p) = (n, p);
        let mut k = 0_u64;
        while n > 10 {
            let half = 1 + n / 2;
            let x = self.beta(half as f64, (n + 1 - half) as f64)?;
            if x >= p {
                n = half - 1;
                p /= x;
            } else {
                k += half;
                n -= half;
                p = (p - x) / (1.0 - x);
            }
        }
        for _ in 0..n {
            if self.uniform() < p {
                k += 1;
            }
        }
        Ok(k)
    }

    /// The Bartlett factor $A$ of a Wishart draw: row-major, lower triangular,
    /// $A_{ii}$ the square root of a chi-square variate with $\nu - i$ degrees
    /// of freedom and standard normals below it, drawn row by row with the
    /// diagonal first.
    fn bartlett(&mut self, df: f64, dim: usize) -> Vec<f64> {
        let mut factor = vec![0.0; dim * dim];
        for row in 0..dim {
            factor[row * dim + row] = self.gamma_unchecked(0.5 * (df - row as f64), 2.0).sqrt();
            for col in 0..row {
                factor[row * dim + col] = self.normal();
            }
        }
        factor
    }

    /// A Wishart matrix with $\nu$ = `df` degrees of freedom and scale $S$,
    /// given as a [`Covariance`], by the Bartlett decomposition: the draws of
    /// [`Stream::wishart`] with $L$ the Cholesky factor of $S$, computed here,
    /// and the dimension that of `scale`. The result is row-major, and its
    /// mean is $\nu S$.
    ///
    /// ```
    /// use epistat_rng::{Covariance, Seed, Stream};
    ///
    /// let scale = Covariance::from_values(2, &[2.0, 0.5, 0.5, 1.0])?;
    /// let w = Stream::seeded(Seed(7)).wishart_from_scale(5.0, &scale)?;
    /// assert_eq!(w.len(), 4);
    /// assert_eq!(w[1], w[2]);
    /// // A factor given where the scale belongs is not symmetric.
    /// let factor = Covariance::from_values(2, &[1.4, 0.0, 0.3, 0.9])?;
    /// assert!(Stream::seeded(Seed(7)).wishart_from_scale(5.0, &factor).is_err());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error`] when `scale` has no rows, an entry is undefined, it is not
    /// symmetric to `1e-12` relative, it is not positive definite, or `df` is
    /// not above the dimension minus 1.
    pub fn wishart_from_scale(&mut self, df: f64, scale: &Covariance) -> Result<Vec<f64>, Error> {
        let (factor, dim) = scale_factor(scale)?;
        self.wishart(df, &factor, dim)
    }

    /// [`Stream::inverse_wishart`] with the scale `S` given itself, as
    /// [`Stream::wishart_from_scale`] takes it. The mean is $S / (\nu - p - 1)$
    /// for $\nu$ = `df` above $p + 1$, $p$ = `dim`.
    ///
    /// # Errors
    ///
    /// As [`Stream::wishart_from_scale`].
    pub fn inverse_wishart_from_scale(
        &mut self,
        df: f64,
        scale: &Covariance,
    ) -> Result<Vec<f64>, Error> {
        let (factor, dim) = scale_factor(scale)?;
        self.inverse_wishart(df, &factor, dim)
    }

    /// A Wishart matrix with $\nu$ = `df` degrees of freedom and scale
    /// $L L^\top$, as a row-major `dim` by `dim` matrix, by the Bartlett
    /// decomposition.
    ///
    /// `scale_cholesky` is $L$, row-major and lower triangular, not the
    /// scale $S$ itself: a scale passed here gives draws of another
    /// distribution without an error, since only the triangle below and on
    /// the diagonal is read and checked. [`Stream::wishart_from_scale`]
    /// takes $S$ and factorises it. The mean of the result is $\nu L L^\top$.
    ///
    /// # Errors
    ///
    /// [`Error`] when `dim` is 0, `scale_cholesky` does not hold `dim`
    /// squared values, an entry below its diagonal is not finite, its
    /// diagonal is not positive and finite, or `df` is not above `dim - 1`.
    pub fn wishart(
        &mut self,
        df: f64,
        scale_cholesky: &[f64],
        dim: usize,
    ) -> Result<Vec<f64>, Error> {
        check_wishart(df, scale_cholesky, dim)?;
        let bartlett = self.bartlett(df, dim);
        let mut product = vec![0.0; dim * dim];
        for row in 0..dim {
            for col in 0..=row {
                let mut sum = 0.0;
                for k in col..=row {
                    sum += scale_cholesky[row * dim + k] * bartlett[k * dim + col];
                }
                product[row * dim + col] = sum;
            }
        }
        Ok(gram_of_lower(&product, dim))
    }

    /// An inverse Wishart matrix with $\nu$ = `df` degrees of freedom and
    /// scale matrix $L L^\top$, row-major, so that its inverse is Wishart with
    /// scale $(L L^\top)^{-1}$. The mean is $L L^\top / (\nu - p - 1)$ for
    /// $\nu > p + 1$, $p$ = `dim`.
    ///
    /// `scale_cholesky` is $L$, row-major and lower triangular, read and
    /// checked as by [`Stream::wishart`]. The stream draws the same Bartlett
    /// factor $A$ as [`Stream::wishart`] does from the same state, and the
    /// result is $(L A^{-\top})(L A^{-\top})^\top$. It is therefore not the
    /// inverse of the matrix [`Stream::wishart`] returns for the same stream
    /// and arguments, which would be an inverse Wishart with scale
    /// $(L L^\top)^{-1}$.
    ///
    /// # Errors
    ///
    /// As [`Stream::wishart`].
    pub fn inverse_wishart(
        &mut self,
        df: f64,
        scale_cholesky: &[f64],
        dim: usize,
    ) -> Result<Vec<f64>, Error> {
        check_wishart(df, scale_cholesky, dim)?;
        let bartlett = self.bartlett(df, dim);
        // `inverse` is A^-1, lower triangular, by forward substitution.
        let mut inverse = vec![0.0; dim * dim];
        for col in 0..dim {
            inverse[col * dim + col] = 1.0 / bartlett[col * dim + col];
            for row in col + 1..dim {
                let mut sum = 0.0;
                for k in col..row {
                    sum += bartlett[row * dim + k] * inverse[k * dim + col];
                }
                inverse[row * dim + col] = -sum / bartlett[row * dim + row];
            }
        }
        // P = L A^-T, where A^-T[k][col] = inverse[col][k] is nonzero for
        // k <= col, so k runs to the smaller of the row and the column.
        let mut product = vec![0.0; dim * dim];
        for row in 0..dim {
            for col in 0..dim {
                let mut sum = 0.0;
                for k in 0..=row.min(col) {
                    sum += scale_cholesky[row * dim + k] * inverse[col * dim + k];
                }
                product[row * dim + col] = sum;
            }
        }
        let mut out = vec![0.0; dim * dim];
        for row in 0..dim {
            for col in 0..=row {
                let mut sum = 0.0;
                for k in 0..dim {
                    sum += product[row * dim + k] * product[col * dim + k];
                }
                out[row * dim + col] = sum;
                out[col * dim + row] = sum;
            }
        }
        Ok(out)
    }
}

/// The largest relative difference between `S[i][j]` and `S[j][i]` that
/// [`scale_factor`] takes for rounding.
const SYMMETRY_TOLERANCE: f64 = 1e-12;

/// The lower Cholesky factor of the symmetric `scale`, row-major, and its
/// dimension, by the column-by-column algorithm in a fixed order, reading
/// the lower triangle.
fn scale_factor(covariance: &Covariance) -> Result<(Vec<f64>, usize), Error> {
    let dim = covariance.dim();
    if dim == 0 {
        return Err(Error::Input(InputError::Empty { what: "scale" }));
    }
    let mut scale = Vec::with_capacity(dim * dim);
    for row in 0..dim {
        for col in 0..dim {
            let Some(value) = covariance.get(row, col) else {
                return Err(Error::Input(InputError::NotFinite {
                    what: "scale",
                    row,
                    column: Some(col),
                }));
            };
            scale.push(value);
        }
    }
    for row in 0..dim {
        for col in 0..row {
            let (below, above) = (scale[row * dim + col], scale[col * dim + row]);
            if (below - above).abs() > SYMMETRY_TOLERANCE * below.abs().max(above.abs()) {
                return Err(Error::Input(InputError::Domain {
                    what: "scale",
                    value: above,
                    domain: "a symmetric matrix",
                    row: Some(col),
                }));
            }
        }
    }
    let mut factor = vec![0.0; dim * dim];
    for col in 0..dim {
        let mut pivot = scale[col * dim + col];
        for k in 0..col {
            pivot -= factor[col * dim + k] * factor[col * dim + k];
        }
        if pivot.is_nan() || pivot <= 0.0 {
            return Err(Error::Input(InputError::Domain {
                what: "scale",
                value: pivot,
                domain: "a positive definite matrix",
                row: Some(col),
            }));
        }
        let diagonal = pivot.sqrt();
        factor[col * dim + col] = diagonal;
        for row in col + 1..dim {
            let mut value = scale[row * dim + col];
            for k in 0..col {
                value -= factor[row * dim + k] * factor[col * dim + k];
            }
            factor[row * dim + col] = value / diagonal;
        }
    }
    Ok((factor, dim))
}

fn check_wishart(df: f64, scale_cholesky: &[f64], dim: usize) -> Result<(), Error> {
    if dim == 0 {
        return Err(Error::Input(InputError::Empty {
            what: "scale_cholesky",
        }));
    }
    let entries = dim.checked_mul(dim);
    if entries != Some(scale_cholesky.len()) {
        return Err(Error::Input(InputError::Length {
            what: "scale_cholesky",
            expected: entries.unwrap_or(usize::MAX),
            found: scale_cholesky.len(),
        }));
    }
    if !(df.is_finite() && df > dim as f64 - 1.0) {
        return Err(Error::Input(InputError::Domain {
            what: "df",
            value: df,
            domain: "(dim - 1, inf)",
            row: None,
        }));
    }
    for row in 0..dim {
        for col in 0..row {
            let at = row * dim + col;
            if !scale_cholesky[at].is_finite() {
                return Err(Error::Input(InputError::NotFinite {
                    what: "scale_cholesky",
                    row: at,
                    column: None,
                }));
            }
        }
    }
    for i in 0..dim {
        positive(scale_cholesky[i * dim + i], "diagonal of scale_cholesky")?;
    }
    Ok(())
}

/// `P P'` for lower triangular `P`, symmetric by construction.
fn gram_of_lower(lower: &[f64], dim: usize) -> Vec<f64> {
    let mut out = vec![0.0; dim * dim];
    for row in 0..dim {
        for col in 0..=row {
            let mut sum = 0.0;
            for k in 0..=col {
                sum += lower[row * dim + k] * lower[col * dim + k];
            }
            out[row * dim + col] = sum;
            out[col * dim + row] = sum;
        }
    }
    out
}
