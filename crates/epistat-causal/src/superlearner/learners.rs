//! The learners of the library: the weighted mean, generalised linear models
//! with main terms, with pairwise products or with natural splines, and the
//! elastic net.

use epistat_core::Extensible;
use epistat_glm::{ElasticNet, Family, Glm, Link};
use epistat_linalg::basis::{NaturalSpline, basis_matrix, natural_spline_knots};
use epistat_linalg::{Mat, MatRef};

use super::{Learner, LearnerData, Predictor};
use crate::error::{Error, Result, domain};
use crate::shared::{compensated, glm_data};

/// The canonical link of the two families a learner fits.
fn canonical(family: Family) -> Link {
    if family == Family::Binomial {
        Link::Logit
    } else {
        Link::Identity
    }
}

/// `link^-1(x beta)` on the rows of `design`.
fn linear_mean(design: MatRef<'_, f64>, beta: &[f64], link: Link) -> Vec<f64> {
    let eta: Vec<f64> = (0..design.nrows())
        .map(|i| {
            let mut s = 0.0;
            for (j, &b) in beta.iter().enumerate() {
                s += design[(i, j)] * b;
            }
            s
        })
        .collect();
    let mut mu = vec![0.0; eta.len()];
    link.inverse_into(&eta, &mut mu);
    mu
}

/// A fit of `glm` to `design`, which converged, with an aliased coefficient
/// taken as 0, as R's `predict` takes it.
fn glm_coefficients(design: MatRef<'_, f64>, data: &LearnerData<'_>) -> Result<Vec<f64>> {
    let model = data.model;
    let glm = Glm::new(data.family, canonical(data.family));
    let weight = data.weight.map(|w| w.as_slice());
    let fit = glm
        .fit(&glm_data(design, data.y, weight, None, model)?)
        .map_err(|e| Error::fit(model, e))?;
    if !fit.converged {
        return Err(Error::NotConverged {
            model,
            iterations: Some(fit.iterations),
        });
    }
    Ok(fit.coefficients.iter().map(|c| c.unwrap_or(0.0)).collect())
}

/// The weighted mean of the outcome, `SuperLearner`'s `SL.mean`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MeanLearner;

#[derive(Debug)]
struct Constant(f64);

impl Predictor for Constant {
    fn predict(&self, x: MatRef<'_, f64>) -> Result<Vec<f64>> {
        Ok(vec![self.0; x.nrows()])
    }
}

impl Learner for MeanLearner {
    fn name(&self) -> String {
        "mean".to_owned()
    }

    fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>> {
        data.check()?;
        let y = data.y;
        let mean = match data.weight {
            None => compensated(y.iter().copied()) / y.len() as f64,
            Some(w) => {
                let w = w.as_slice();
                compensated((0..y.len()).map(|i| w[i] * y[i])) / compensated(w.iter().copied())
            }
        };
        Ok(Box::new(Constant(mean)))
    }
}

/// A generalised linear model with an intercept and the columns as main
/// terms, logistic for a binary outcome and linear for a continuous one,
/// `SuperLearner`'s `SL.glm`; with `interactions`, the products of every
/// pair of columns as well, `SL.glm.interaction` (`y ~ .^2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GlmLearner {
    /// Whether the products of every pair of columns enter the model.
    pub interactions: bool,
}

/// The design `[1, x, x_j x_k for j < k]`, the products when `interactions`.
fn main_design(x: MatRef<'_, f64>, interactions: bool) -> Mat<f64> {
    let p = x.ncols();
    let pairs: Vec<(usize, usize)> = if interactions {
        (0..p)
            .flat_map(|j| ((j + 1)..p).map(move |k| (j, k)))
            .collect()
    } else {
        Vec::new()
    };
    Mat::from_fn(x.nrows(), 1 + p + pairs.len(), |i, c| {
        if c == 0 {
            1.0
        } else if c <= p {
            x[(i, c - 1)]
        } else {
            let (j, k) = pairs[c - 1 - p];
            x[(i, j)] * x[(i, k)]
        }
    })
}

#[derive(Debug)]
struct Linear {
    beta: Vec<f64>,
    link: Link,
    columns: usize,
    interactions: bool,
}

impl Predictor for Linear {
    fn predict(&self, x: MatRef<'_, f64>) -> Result<Vec<f64>> {
        check_columns(x, self.columns)?;
        let design = main_design(x, self.interactions);
        Ok(linear_mean(design.as_ref(), &self.beta, self.link))
    }
}

fn check_columns(x: MatRef<'_, f64>, columns: usize) -> Result<()> {
    Ok(epistat_core::check::same_length(
        "columns of x",
        columns,
        x.ncols(),
    )?)
}

impl Learner for GlmLearner {
    fn name(&self) -> String {
        if self.interactions {
            "glm with interactions".to_owned()
        } else {
            "glm".to_owned()
        }
    }

    fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>> {
        data.check()?;
        let design = main_design(data.x, self.interactions);
        let beta = glm_coefficients(design.as_ref(), data)?;
        Ok(Box::new(Linear {
            beta,
            link: canonical(data.family),
            columns: data.x.ncols(),
            interactions: self.interactions,
        }))
    }
}

/// A generalised linear model with an intercept in which each column with
/// more than `continuous_above` distinct values enters as a natural cubic
/// spline with `df` degrees of freedom, `splines::ns(x, df = df)`, its knots
/// at the quantiles of the training rows and its boundary their range, and
/// the other columns enter as they are. Beyond the boundary the spline is
/// linear, as `ns` extrapolates it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplineLearner {
    /// The degrees of freedom of each spline, at least 1. The default is 3.
    pub df: usize,
    /// The number of distinct values above which a column is a spline. The
    /// default is 4, `SuperLearner`'s `cts.num` for `SL.gam`.
    pub continuous_above: usize,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

impl Default for SplineLearner {
    fn default() -> Self {
        Self {
            df: 3,
            continuous_above: 4,
            _extensible: Extensible::NEW,
        }
    }
}

#[derive(Debug)]
struct Splines {
    beta: Vec<f64>,
    link: Link,
    bases: Vec<Option<NaturalSpline>>,
}

impl Splines {
    fn design(bases: &[Option<NaturalSpline>], x: MatRef<'_, f64>) -> Mat<f64> {
        let n = x.nrows();
        let blocks: Vec<Mat<f64>> = bases
            .iter()
            .enumerate()
            .map(|(j, basis)| {
                let column: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
                match basis {
                    Some(b) => basis_matrix(b, &column),
                    None => Mat::from_fn(n, 1, |i, _| column[i]),
                }
            })
            .collect();
        let width = 1 + blocks.iter().map(Mat::ncols).sum::<usize>();
        let mut design = Mat::zeros(n, width);
        let mut at = 1;
        for i in 0..n {
            design[(i, 0)] = 1.0;
        }
        for block in &blocks {
            for c in 0..block.ncols() {
                for i in 0..n {
                    design[(i, at + c)] = block[(i, c)];
                }
            }
            at += block.ncols();
        }
        design
    }
}

impl Predictor for Splines {
    fn predict(&self, x: MatRef<'_, f64>) -> Result<Vec<f64>> {
        check_columns(x, self.bases.len())?;
        let design = Self::design(&self.bases, x);
        Ok(linear_mean(design.as_ref(), &self.beta, self.link))
    }
}

impl Learner for SplineLearner {
    fn name(&self) -> String {
        format!("natural splines, df {}", self.df)
    }

    fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>> {
        data.check()?;
        if self.df == 0 {
            return Err(domain("df", 0.0, "1, 2, ..."));
        }
        let x = data.x;
        let n = x.nrows();
        let bases = (0..x.ncols())
            .map(|j| {
                let column: Vec<f64> = (0..n).map(|i| x[(i, j)]).collect();
                let mut distinct = column.clone();
                distinct.sort_unstable_by(f64::total_cmp);
                distinct.dedup();
                if distinct.len() <= self.continuous_above {
                    return Ok(None);
                }
                let boundary = (distinct[0], distinct[distinct.len() - 1]);
                let knots = natural_spline_knots(&column, self.df, false, None)
                    .map_err(|e| Error::linalg(data.model, e))?;
                NaturalSpline::new(&knots, boundary, false)
                    .map(Some)
                    .map_err(|e| Error::linalg(data.model, e))
            })
            .collect::<Result<Vec<_>>>()?;
        let design = Splines::design(&bases, x);
        let beta = glm_coefficients(design.as_ref(), data)?;
        Ok(Box::new(Splines {
            beta,
            link: canonical(data.family),
            bases,
        }))
    }
}

/// The elastic net of [`epistat_glm::ElasticNet`] at one penalty, logistic for
/// a binary outcome and linear for a continuous one, with an unpenalised
/// intercept, as `glmnet(x, y, alpha = alpha, lambda = lambda)`. With
/// `standardize`, glmnet's default, each column is scaled by its weighted
/// standard deviation (with the divisor `sum w`) for the fit and the
/// coefficients are scaled back.
#[derive(Debug, Clone, PartialEq)]
pub struct ElasticNetLearner {
    /// The penalty per observation, `lambda`, at least 0. The default is 0.01.
    pub lambda: f64,
    /// The mixing parameter in `[0, 1]`, 1 for the lasso, the default.
    pub alpha: f64,
    /// Whether the columns are standardised, glmnet's `standardize`. The
    /// default is true.
    pub standardize: bool,
    /// glmnet's `thresh`, by default `1e-7`.
    pub tolerance: f64,
    #[doc(hidden)]
    pub _extensible: Extensible,
}

impl Default for ElasticNetLearner {
    fn default() -> Self {
        Self {
            lambda: 0.01,
            alpha: 1.0,
            standardize: true,
            tolerance: 1e-7,
            _extensible: Extensible::NEW,
        }
    }
}

impl Learner for ElasticNetLearner {
    fn name(&self) -> String {
        format!("elastic net, alpha {}, lambda {}", self.alpha, self.lambda)
    }

    fn fit(&self, data: &LearnerData<'_>) -> Result<Box<dyn Predictor>> {
        data.check()?;
        let x = data.x;
        let (n, p) = (x.nrows(), x.ncols());
        let w: Vec<f64> = data
            .weight
            .map_or_else(|| vec![1.0; n], |w| w.as_slice().to_vec());
        let total = compensated(w.iter().copied());
        let scale: Vec<f64> = (0..p)
            .map(|j| {
                if !self.standardize {
                    return 1.0;
                }
                let mean = compensated((0..n).map(|i| w[i] * x[(i, j)])) / total;
                let variance = compensated((0..n).map(|i| {
                    let d = x[(i, j)] - mean;
                    w[i] * d * d
                })) / total;
                if variance > 0.0 { variance.sqrt() } else { 1.0 }
            })
            .collect();
        let design = Mat::from_fn(n, p + 1, |i, c| {
            if c == 0 {
                1.0
            } else {
                x[(i, c - 1)] / scale[c - 1]
            }
        });
        let mut penalty = vec![1.0; p + 1];
        penalty[0] = 0.0;
        let net = ElasticNet {
            family: data.family,
            lambda: self.lambda,
            alpha: self.alpha,
            tolerance: self.tolerance,
            penalty_factor: Some(penalty),
            ..ElasticNet::default()
        };
        let model = data.model;
        let weight = data.weight.map(|w| w.as_slice());
        let fit = net
            .fit(&glm_data(design.as_ref(), data.y, weight, None, model)?)
            .and_then(epistat_glm::ElasticNetFit::require_converged)
            .map_err(|e| Error::fit(model, e))?;
        let mut beta = fit.coefficients;
        for j in 0..p {
            beta[j + 1] /= scale[j];
        }
        Ok(Box::new(Linear {
            beta,
            link: canonical(data.family),
            columns: p,
            interactions: false,
        }))
    }
}
