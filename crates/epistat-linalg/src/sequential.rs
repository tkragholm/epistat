//! faer's factorisations on the calling thread.
//!
//! faer's own types, such as `faer::linalg::solvers::PartialPivLu`, take the
//! number of threads from the rayon pool they are called on. The routines
//! below them take it as an argument, and the types here call those with
//! `Par::Seq`. The operations and the bits are those of faer's types on a
//! pool of one thread, which the tests hold.
//!
//! Handing the work to a pool of one thread instead would make a caller that
//! is itself a rayon task wait, and a waiting worker takes up other tasks of
//! its pool in the meantime, with the memory of each.

use dyn_stack::{MemBuffer, MemStack};
use faer::diag::Diag;
use faer::linalg::cholesky::{lblt, llt};
use faer::linalg::lu::{full_pivoting, partial_pivoting};
use faer::linalg::qr::{col_pivoting, no_pivoting};
use faer::perm::Perm;
use faer::{Conj, Mat, MatRef, Par, Spec};

const SEQ: Par = Par::Seq;

/// The permutation with the forward and inverse arrays a factorisation wrote.
fn permutation(forward: Vec<usize>, inverse: Vec<usize>) -> Perm<usize> {
    let n = forward.len();
    Perm::new_checked(forward.into(), inverse.into(), n)
}

/// The square upper triangle of `packed`, and `packed` with zeros there and a
/// unit diagonal, for `packed` with at least as many rows as columns.
fn split(mut packed: Mat<f64>) -> (Mat<f64>, Mat<f64>) {
    let n = packed.ncols();
    let mut upper = Mat::zeros(n, n);
    for j in 0..n {
        for i in 0..j {
            upper[(i, j)] = packed[(i, j)];
            packed[(i, j)] = 0.0;
        }
        upper[(j, j)] = packed[(j, j)];
        packed[(j, j)] = 1.0;
    }
    (packed, upper)
}

/// $x$ with $A x = b$ by $A = L L^\top$ of the matrix whose lower triangle `a`
/// holds, `None` when a pivot is not positive.
pub(crate) fn llt_solve(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Option<Mat<f64>> {
    let n = a.nrows();
    let mut lower = Mat::from_fn(n, n, |i, j| if i >= j { a[(i, j)] } else { 0.0 });
    let mut memory = MemBuffer::new(
        llt::factor::cholesky_in_place_scratch::<f64>(n, SEQ, Spec::default())
            .or(llt::solve::solve_in_place_scratch::<f64>(n, b.ncols(), SEQ)),
    );
    llt::factor::cholesky_in_place(
        lower.as_mut(),
        llt::factor::LltRegularization::default(),
        SEQ,
        MemStack::new(&mut memory),
        Spec::default(),
    )
    .ok()?;
    let mut x = b.to_owned();
    llt::solve::solve_in_place_with_conj(
        lower.as_ref(),
        Conj::No,
        x.as_mut(),
        SEQ,
        MemStack::new(&mut memory),
    );
    Some(x)
}

/// $P A P^\top = L B L^\top$ of a symmetric matrix, by Bunch-Kaufman.
pub(crate) struct Lblt {
    lower: Mat<f64>,
    diagonal: Diag<f64>,
    subdiagonal: Diag<f64>,
    rows: Perm<usize>,
}

impl Lblt {
    /// The factorisation of the matrix whose lower triangle `a` holds.
    pub(crate) fn new(a: MatRef<'_, f64>) -> Self {
        let n = a.nrows();
        let mut lower = Mat::from_fn(n, n, |i, j| if i >= j { a[(i, j)] } else { 0.0 });
        let mut subdiagonal = Diag::zeros(n);
        let (mut forward, mut inverse) = (vec![0; n], vec![0; n]);
        let mut memory = MemBuffer::new(lblt::factor::cholesky_in_place_scratch::<usize, f64>(
            n,
            SEQ,
            Spec::default(),
        ));
        lblt::factor::cholesky_in_place(
            lower.as_mut(),
            subdiagonal.as_mut(),
            &mut forward,
            &mut inverse,
            SEQ,
            MemStack::new(&mut memory),
            Spec::default(),
        );
        let mut diagonal = Diag::zeros(n);
        for j in 0..n {
            diagonal[j] = lower[(j, j)];
            lower[(j, j)] = 1.0;
            for i in 0..j {
                lower[(i, j)] = 0.0;
            }
        }
        Self {
            lower,
            diagonal,
            subdiagonal,
            rows: permutation(forward, inverse),
        }
    }

    /// $x$ with $A x = b$.
    pub(crate) fn solve(&self, b: MatRef<'_, f64>) -> Mat<f64> {
        let mut x = b.to_owned();
        let mut memory = MemBuffer::new(lblt::solve::solve_in_place_scratch::<usize, f64>(
            b.nrows(),
            b.ncols(),
            SEQ,
        ));
        lblt::solve::solve_in_place_with_conj(
            self.lower.as_ref(),
            self.diagonal.as_ref(),
            self.subdiagonal.as_ref(),
            Conj::No,
            self.rows.as_ref(),
            x.as_mut(),
            SEQ,
            MemStack::new(&mut memory),
        );
        x
    }
}

/// $P A = L U$ of a square matrix, with partial pivoting.
pub(crate) struct PartialPivLu {
    lower: Mat<f64>,
    upper: Mat<f64>,
    rows: Perm<usize>,
}

impl PartialPivLu {
    pub(crate) fn new(a: MatRef<'_, f64>) -> Self {
        let n = a.nrows();
        let mut packed = a.to_owned();
        let (mut forward, mut inverse) = (vec![0; n], vec![0; n]);
        let mut memory = MemBuffer::new(
            partial_pivoting::factor::lu_in_place_scratch::<usize, f64>(n, n, SEQ, Spec::default()),
        );
        partial_pivoting::factor::lu_in_place(
            packed.as_mut(),
            &mut forward,
            &mut inverse,
            SEQ,
            MemStack::new(&mut memory),
            Spec::default(),
        );
        let (lower, upper) = split(packed);
        Self {
            lower,
            upper,
            rows: permutation(forward, inverse),
        }
    }

    pub(crate) fn upper(&self) -> MatRef<'_, f64> {
        self.upper.as_ref()
    }

    /// $x$ with $A x = b$.
    pub(crate) fn solve(&self, b: MatRef<'_, f64>) -> Mat<f64> {
        let mut x = b.to_owned();
        let mut memory = MemBuffer::new(partial_pivoting::solve::solve_in_place_scratch::<
            usize,
            f64,
        >(b.nrows(), b.ncols(), SEQ));
        partial_pivoting::solve::solve_in_place_with_conj(
            self.lower.as_ref(),
            self.upper.as_ref(),
            self.rows.as_ref(),
            Conj::No,
            x.as_mut(),
            SEQ,
            MemStack::new(&mut memory),
        );
        x
    }

    /// $x$ with $A^\top x = b$.
    pub(crate) fn solve_transpose(&self, b: MatRef<'_, f64>) -> Mat<f64> {
        let mut x = b.to_owned();
        let mut memory =
            MemBuffer::new(partial_pivoting::solve::solve_transpose_in_place_scratch::<
                usize,
                f64,
            >(b.nrows(), b.ncols(), SEQ));
        partial_pivoting::solve::solve_transpose_in_place_with_conj(
            self.lower.as_ref(),
            self.upper.as_ref(),
            self.rows.as_ref(),
            Conj::No,
            x.as_mut(),
            SEQ,
            MemStack::new(&mut memory),
        );
        x
    }
}

/// $P A Q^\top = L U$ of a square matrix, with full pivoting.
pub(crate) struct FullPivLu {
    lower: Mat<f64>,
    upper: Mat<f64>,
    rows: Perm<usize>,
    columns: Perm<usize>,
}

impl FullPivLu {
    pub(crate) fn new(a: MatRef<'_, f64>) -> Self {
        let n = a.nrows();
        let mut packed = a.to_owned();
        let (mut forward, mut inverse) = (vec![0; n], vec![0; n]);
        let (mut column_forward, mut column_inverse) = (vec![0; n], vec![0; n]);
        let mut memory = MemBuffer::new(full_pivoting::factor::lu_in_place_scratch::<usize, f64>(
            n,
            n,
            SEQ,
            Spec::default(),
        ));
        full_pivoting::factor::lu_in_place(
            packed.as_mut(),
            &mut forward,
            &mut inverse,
            &mut column_forward,
            &mut column_inverse,
            SEQ,
            MemStack::new(&mut memory),
            Spec::default(),
        );
        let (lower, upper) = split(packed);
        Self {
            lower,
            upper,
            rows: permutation(forward, inverse),
            columns: permutation(column_forward, column_inverse),
        }
    }

    pub(crate) fn upper(&self) -> MatRef<'_, f64> {
        self.upper.as_ref()
    }

    /// $x$ with $A x = b$.
    pub(crate) fn solve(&self, b: MatRef<'_, f64>) -> Mat<f64> {
        let mut x = b.to_owned();
        let mut memory = MemBuffer::new(
            full_pivoting::solve::solve_in_place_scratch::<usize, f64>(b.nrows(), b.ncols(), SEQ),
        );
        full_pivoting::solve::solve_in_place_with_conj(
            self.lower.as_ref(),
            self.upper.as_ref(),
            self.rows.as_ref(),
            self.columns.as_ref(),
            Conj::No,
            x.as_mut(),
            SEQ,
            MemStack::new(&mut memory),
        );
        x
    }

    /// $x$ with $A^\top x = b$.
    pub(crate) fn solve_transpose(&self, b: MatRef<'_, f64>) -> Mat<f64> {
        let mut x = b.to_owned();
        let mut memory = MemBuffer::new(full_pivoting::solve::solve_transpose_in_place_scratch::<
            usize,
            f64,
        >(b.nrows(), b.ncols(), SEQ));
        full_pivoting::solve::solve_transpose_in_place_with_conj(
            self.lower.as_ref(),
            self.upper.as_ref(),
            self.rows.as_ref(),
            self.columns.as_ref(),
            Conj::No,
            x.as_mut(),
            SEQ,
            MemStack::new(&mut memory),
        );
        x
    }
}

/// $A P^\top = Q R$ of a matrix with at least as many rows as columns, with
/// column pivoting.
pub(crate) struct ColPivQr {
    basis: Mat<f64>,
    coefficients: Mat<f64>,
    upper: Mat<f64>,
    columns: Perm<usize>,
}

impl ColPivQr {
    pub(crate) fn new(a: MatRef<'_, f64>) -> Self {
        let (m, n) = a.shape();
        let mut packed = a.to_owned();
        let (mut forward, mut inverse) = (vec![0; n], vec![0; n]);
        let block = no_pivoting::factor::recommended_block_size::<f64>(m, n);
        let mut coefficients = Mat::zeros(block, n);
        let mut memory = MemBuffer::new(col_pivoting::factor::qr_in_place_scratch::<usize, f64>(
            m,
            n,
            block,
            SEQ,
            Spec::default(),
        ));
        col_pivoting::factor::qr_in_place(
            packed.as_mut(),
            coefficients.as_mut(),
            &mut forward,
            &mut inverse,
            SEQ,
            MemStack::new(&mut memory),
            Spec::default(),
        );
        let (basis, upper) = split(packed);
        Self {
            basis,
            coefficients,
            upper,
            columns: permutation(forward, inverse),
        }
    }

    pub(crate) fn upper(&self) -> MatRef<'_, f64> {
        self.upper.as_ref()
    }

    /// The $x$ that minimises $\lVert A x - b \rVert_2$.
    pub(crate) fn solve_least_squares(&self, b: MatRef<'_, f64>) -> Mat<f64> {
        let (m, n) = self.basis.shape();
        let mut x = b.to_owned();
        let mut memory = MemBuffer::new(col_pivoting::solve::solve_lstsq_in_place_scratch::<
            usize,
            f64,
        >(m, n, self.coefficients.nrows(), b.ncols(), SEQ));
        col_pivoting::solve::solve_lstsq_in_place_with_conj(
            self.basis.as_ref(),
            self.coefficients.as_ref(),
            self.upper.as_ref(),
            self.columns.as_ref(),
            Conj::No,
            x.as_mut(),
            SEQ,
            MemStack::new(&mut memory),
        );
        x.truncate(n, b.ncols());
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faer::Side;
    use faer::prelude::{Solve, SolveLstsq};

    fn same(ours: &Mat<f64>, theirs: &Mat<f64>) {
        assert_eq!(ours.shape(), theirs.shape());
        for j in 0..ours.ncols() {
            for i in 0..ours.nrows() {
                assert_eq!(ours[(i, j)].to_bits(), theirs[(i, j)].to_bits());
            }
        }
    }

    /// Every factorisation and solve has the bits of faer's own on one
    /// thread, over the sizes at which faer changes its method, and for a
    /// singular matrix.
    #[test]
    fn the_factorisations_are_those_of_faer_on_one_thread() {
        for n in [1, 2, 3, 5, 9, 17, 40, 90, 200] {
            let entry = |i: usize, j: usize| ((i * 7919 + j * 104_729) % 1009) as f64 / 500.0 - 1.0;
            let a = Mat::from_fn(n, n, entry);
            let tall = Mat::from_fn(2 * n + 1, n, entry);
            let singular = Mat::from_fn(n, n, |i, j| entry(i, j / 2));
            let b = Mat::from_fn(n, 2, |i, j| (i + 3 * j) as f64 - 2.5);
            let long = Mat::from_fn(2 * n + 1, 2, |i, j| ((i + j) % 5) as f64);
            for a in [&a, &singular] {
                let (ours, theirs) = (
                    PartialPivLu::new(a.as_ref()),
                    crate::factor::on_one_thread(|| {
                        let f = a.partial_piv_lu();
                        (f.solve(&b), f.solve_transpose(&b), f.U().to_owned())
                    }),
                );
                same(&ours.solve(b.as_ref()), &theirs.0);
                same(&ours.solve_transpose(b.as_ref()), &theirs.1);
                same(&ours.upper, &theirs.2);
                let (ours, theirs) = (
                    FullPivLu::new(a.as_ref()),
                    crate::factor::on_one_thread(|| {
                        let f = a.full_piv_lu();
                        (f.solve(&b), f.solve_transpose(&b), f.U().to_owned())
                    }),
                );
                same(&ours.solve(b.as_ref()), &theirs.0);
                same(&ours.solve_transpose(b.as_ref()), &theirs.1);
                same(&ours.upper, &theirs.2);
                let theirs = crate::factor::on_one_thread(|| a.lblt(Side::Lower).solve(&b));
                same(&Lblt::new(a.as_ref()).solve(b.as_ref()), &theirs);
            }
            let ours = ColPivQr::new(tall.as_ref());
            let theirs = crate::factor::on_one_thread(|| {
                let f = tall.col_piv_qr();
                (f.solve_lstsq(&long), f.thin_R().to_owned())
            });
            same(&ours.solve_least_squares(long.as_ref()), &theirs.0);
            same(&ours.upper, &theirs.1);
        }
    }
    /// A matrix of NaN gives a solution of NaN, as faer's own do.
    #[test]
    fn a_matrix_of_nan_gives_nan() {
        let a = Mat::from_fn(20, 20, |_, _| f64::NAN);
        let b = Mat::from_fn(20, 1, |i, _| i as f64);
        for x in [
            PartialPivLu::new(a.as_ref()).solve(b.as_ref()),
            FullPivLu::new(a.as_ref()).solve(b.as_ref()),
            Lblt::new(a.as_ref()).solve(b.as_ref()),
            ColPivQr::new(a.as_ref()).solve_least_squares(b.as_ref()),
        ] {
            assert!((0..20).all(|i| x[(i, 0)].is_nan()));
        }
    }
}
