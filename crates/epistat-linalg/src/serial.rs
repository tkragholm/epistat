//! Loops over rows on the calling thread, for a caller that is itself one
//! task of a parallel loop.
//!
//! The products over the rows of a design ([`weighted_gram`],
//! [`row_scaled_gram`], [`xtv`], [`weighted_xtz`], [`matvec_into`]) and the
//! tiles of [`cholesky_lower_in_place`] run on the rayon pool, in fixed
//! blocks whose terms are added in block order. Inside a parallel bootstrap,
//! a worker that waits for the blocks of its own fit may take up another
//! replicate meanwhile, so that it holds the memory of two fits at once.
//! Inside [`run`] these loops run on the calling thread instead, block after
//! block in the same order, and so do the row loops of the crates that read
//! [`active`], such as epistat-glm's fits. The blocks, their terms and the
//! order in which they are added are the same either way, so every result
//! has the same bits.
//!
//! The setting belongs to the calling thread. A loop of another crate that
//! does not read it still runs on the pool, and a task that this thread
//! takes up while it waits for such a loop runs with the setting of this
//! thread. Neither changes a result.
//!
//! [`weighted_gram`]: crate::weighted_gram
//! [`row_scaled_gram`]: crate::row_scaled_gram
//! [`xtv`]: crate::xtv
//! [`weighted_xtz`]: crate::weighted_xtz
//! [`matvec_into`]: crate::matvec_into
//! [`cholesky_lower_in_place`]: crate::cholesky::cholesky_lower_in_place

use std::cell::Cell;

thread_local! {
    static SERIAL: Cell<bool> = const { Cell::new(false) };
}

/// Restores the setting of the thread when [`run`] returns or unwinds.
struct Restore(bool);

impl Drop for Restore {
    fn drop(&mut self) {
        SERIAL.with(|serial| serial.set(self.0));
    }
}

/// Runs `f` with the row loops of the [module](self) on the calling thread,
/// and returns what it returns. Calls may nest; the setting before the
/// outermost call is restored when it returns.
///
/// ```
/// use epistat_linalg::{Mat, serial, weighted_gram};
///
/// let x = Mat::from_fn(10_000, 3, |i, j| ((i * (j + 1)) % 7) as f64);
/// let w = vec![0.5; 10_000];
/// let pooled = weighted_gram(x.as_ref(), &w)?;
/// let alone = serial::run(|| weighted_gram(x.as_ref(), &w))?;
/// assert_eq!(pooled, alone);
/// assert!(!serial::active());
/// # Ok::<(), epistat_linalg::Error>(())
/// ```
pub fn run<R>(f: impl FnOnce() -> R) -> R {
    let _restore = Restore(SERIAL.with(|serial| serial.replace(true)));
    f()
}

/// Whether the calling thread is inside [`run`], so that a row loop should
/// run on it rather than on the rayon pool.
#[must_use]
pub fn active() -> bool {
    SERIAL.with(Cell::get)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_setting_is_restored_after_a_nested_call_and_a_panic() {
        assert!(!active());
        run(|| {
            assert!(active());
            run(|| assert!(active()));
            assert!(active());
        });
        assert!(!active());
        let unwound = std::panic::catch_unwind(|| run(|| panic!("inside")));
        assert!(unwound.is_err());
        assert!(!active());
    }

    #[test]
    fn the_setting_is_the_calling_threads() {
        run(|| {
            let other = std::thread::spawn(active).join().unwrap();
            assert!(!other);
        });
    }
}
