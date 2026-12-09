/// A count as `f64`, exact for every count below $2^{53}$.
#[must_use]
pub const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}
