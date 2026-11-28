//! The seeds of the restarts of a k-medoids fit.

use epistat_core::Seed;
use epistat_rng::replicate_seed;

use crate::Error;

/// One seed per restart of a k-medoids fit.
///
/// Restart `i` seeds its weighted k-means++ draws from
/// `Stream::seeded(seeds[i])`, and the restart with the least objective is
/// kept. The seeds are given explicitly or derived from one with
/// [`from_seed`](Self::from_seed). There is at least one.
///
/// ```
/// use epistat_core::Seed;
/// use epistat_rng::replicate_seed;
/// use epistat_sequences::Restarts;
///
/// let restarts = Restarts::from_seed(Seed(20_381), 10)?;
/// assert_eq!(restarts.len(), 10);
/// assert_eq!(restarts.seeds()[1], Seed(replicate_seed(20_381, 1)));
/// # Ok::<(), epistat_sequences::Error>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Restarts(Vec<Seed>);

impl Restarts {
    /// `count` restarts whose seeds are [`replicate_seed`]`(seed, i)` for
    /// `i` in `0..count`, so that the streams of two restarts do not overlap
    /// and the seeds do not depend on `count`.
    ///
    /// # Errors
    ///
    /// [`Error::NoRestarts`] when `count` is zero.
    pub fn from_seed(seed: Seed, count: usize) -> Result<Self, Error> {
        Self::from_seeds(
            (0..count as u64)
                .map(|i| Seed(replicate_seed(seed.value(), i)))
                .collect(),
        )
    }

    /// Restarts with exactly these seeds, in this order. The earliest of
    /// equally good restarts is kept, so the order can matter.
    ///
    /// # Errors
    ///
    /// [`Error::NoRestarts`] when `seeds` is empty.
    pub fn from_seeds(seeds: Vec<Seed>) -> Result<Self, Error> {
        if seeds.is_empty() {
            return Err(Error::NoRestarts);
        }
        Ok(Self(seeds))
    }

    /// The seeds, one per restart.
    #[must_use]
    pub fn seeds(&self) -> &[Seed] {
        &self.0
    }

    /// The number of restarts, at least one.
    #[must_use]
    #[expect(
        clippy::len_without_is_empty,
        reason = "there is always at least one restart"
    )]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derived_seeds_are_replicate_seeds_and_do_not_depend_on_the_count() {
        let three = Restarts::from_seed(Seed(9), 3).unwrap();
        let five = Restarts::from_seed(Seed(9), 5).unwrap();
        assert_eq!(three.seeds(), &five.seeds()[..3]);
        assert_eq!(three.seeds()[2], Seed(replicate_seed(9, 2)));
        assert_eq!(three.len(), 3);
    }

    #[test]
    fn no_restart_is_an_error() {
        assert!(Restarts::from_seed(Seed(1), 0).is_err());
        assert!(Restarts::from_seeds(Vec::new()).is_err());
        assert_eq!(
            Restarts::from_seeds(vec![Seed(4), Seed(4)])
                .unwrap()
                .seeds(),
            [Seed(4), Seed(4)]
        );
    }
}
