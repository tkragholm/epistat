//! The number of cases a self-controlled case series needs, by the formula of
//! Musonda, Farrington and Whitaker \[1\].
//!
//! # Algorithm
//!
//! All cases share one observation period, cut into age bands $j$ of length
//! $e_j$ with relative incidence $\exp(\alpha_j)$ (1 in the first band). Each
//! exposed case has one risk window of length $r$, which falls in age band $j$
//! with probability $p_j$; $1 - \sum_j p_j$ of the cases are unexposed. With
//! the design relative incidence $\rho$,
//!
//! $$
//! \begin{aligned}
//! r_j &= \frac{r \exp(\alpha_j)}{\sum_k \exp(\alpha_k) e_k}, \qquad
//! \pi_j = \frac{r_j \rho}{r_j \rho + 1 - r_j}, \cr
//! v_j &= \frac{p_j (r_j \rho + 1 - r_j)}{1 - \sum_k p_k + \sum_k p_k (r_k \rho + 1 - r_k)}, \cr
//! A &= 2 \sum_j v_j \bigl(\pi_j \log \rho - \log(r_j \rho + 1 - r_j)\bigr), \cr
//! B &= \frac{(\log \rho)^2}{A} \sum_j v_j \pi_j (1 - \pi_j), \cr
//! n &= \frac{\bigl(z_{1 - \alpha/2} + z_{\text{power}} \sqrt{B}\bigr)^2}{A}.
//! \end{aligned}
//! $$
//!
//! $r_j$ is the share of the case's weighted time that the window takes when
//! it lies in band $j$, $\pi_j$ the probability that the case's event falls in
//! it, and $v_j$ the probability that a case is exposed in band $j$. $A$ is
//! twice the expected log likelihood ratio per case, and $n$ is the number of
//! cases, exposed or not, for a two-sided Wald test of level $\alpha$ to reject
//! $\rho = 1$ with the stated power. The study needs $\lceil n \rceil$ cases.
//!
//! # Agreement with R
//!
//! The formula is that of `SCCS::samplesize` (SCCS 1.8), which rounds the two
//! normal quantiles to four decimals before it applies them; this function
//! does not, so $n$ differs from the unrounded R value in the last bits and
//! its ceiling from `samplesize` only when $n$ lies within about $10^{-4} n$ of an
//! integer. Times are half open, so `end` is the last day of observation plus
//! one, which gives the last age band the extra day `samplesize` adds.
//!
//! # References
//!
//! 1. Musonda P, Farrington CP, Whitaker HJ. Sample sizes for self-controlled
//!    case series studies. Stat Med 2006;25(15):2618-31.

use crate::error::{Error, Result};
use epistat_core::Level;

pub(crate) mod engine;
pub(crate) use engine::*;
