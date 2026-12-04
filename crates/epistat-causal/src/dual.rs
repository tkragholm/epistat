//! Forward-mode differentiation: a value carried with its gradient, for the
//! exact derivatives a delta-method variance needs.

use core::ops::{Add, Mul, Sub};

use epistat_stats::logistic::expit;

/// A value and its gradient with respect to a vector of parameters, for exact
/// derivatives by forward-mode differentiation.
#[derive(Debug, Clone)]
pub(crate) struct Dual {
    pub value: f64,
    pub gradient: Vec<f64>,
}

impl Dual {
    pub fn constant(value: f64, k: usize) -> Self {
        Self {
            value,
            gradient: vec![0.0; k],
        }
    }

    pub fn variable(value: f64, j: usize, k: usize) -> Self {
        let mut gradient = vec![0.0; k];
        gradient[j] = 1.0;
        Self { value, gradient }
    }

    pub fn map(&self, value: f64, derivative: f64) -> Self {
        Self {
            value,
            gradient: self.gradient.iter().map(|g| derivative * g).collect(),
        }
    }

    pub fn exp(&self) -> Self {
        let e = self.value.exp();
        self.map(e, e)
    }

    pub fn expit(&self) -> Self {
        let p = expit(self.value);
        self.map(p, p * (1.0 - p))
    }

    /// `log(1 + exp(x))`, whose derivative is `expit(x)`.
    pub fn softplus(&self) -> Self {
        let x = self.value;
        let value = if x > 0.0 {
            x + (-x).exp().ln_1p()
        } else {
            x.exp().ln_1p()
        };
        self.map(value, expit(x))
    }
}

impl Add for Dual {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self {
            value: self.value + other.value,
            gradient: self
                .gradient
                .iter()
                .zip(&other.gradient)
                .map(|(a, b)| a + b)
                .collect(),
        }
    }
}

impl Sub for Dual {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self {
            value: self.value - other.value,
            gradient: self
                .gradient
                .iter()
                .zip(&other.gradient)
                .map(|(a, b)| a - b)
                .collect(),
        }
    }
}

impl Mul for Dual {
    type Output = Self;
    #[expect(clippy::suspicious_arithmetic_impl, reason = "the product rule")]
    fn mul(self, other: Self) -> Self {
        Self {
            value: self.value * other.value,
            gradient: self
                .gradient
                .iter()
                .zip(&other.gradient)
                .map(|(a, b)| a * other.value + self.value * b)
                .collect(),
        }
    }
}

impl Mul<f64> for Dual {
    type Output = Self;
    fn mul(self, c: f64) -> Self {
        self.map(self.value * c, c)
    }
}
