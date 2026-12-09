//! The bounds within one stratum and their average over strata, with the
//! derivatives of each end by the cell shares for its standard error.
//!
//! The cells of a stratum are indexed 0 to 3: treated cases, treated
//! non-cases, untreated cases and untreated non-cases. The unobserved mean of
//! $Y(t)$ lies in the arm $u = 1 - t$ and enters the risk of $Y(t)$ times
//! that arm's share. Its candidate ends, as functions of the counts $x$ of
//! the stratum, homogeneous of degree 1 and divided by $n_s$, are
//!
//! $$
//! \begin{array}{lll}
//! \text{0:} & 0, & \cr
//! \text{1:} & n_u / n_s, & \text{the share of the arm,} \cr
//! \text{own:} & x_{u,\text{case}} / n_s, & \text{the observed risk } r_u \text{ of the arm}, \cr
//! \text{cross} + s\text{:} & (n_u / n_s) (x_{t,\text{case}} / n_t + s), & \text{the risk } r_t \text{ of the other arm, moved by } s,
//! \end{array}
//! $$
//!
//! and the derivative of $\text{cross} + s$ is $r_t + s$ by each cell of arm
//! $u$, $(n_u / n_t) (1 - r_t)$ by the cases of arm $t$ and
//! $-(n_u / n_t) r_t$ by its non-cases.

use crate::bounds::{Assumptions, Bounds, End, Ends, Monotone, StratumShares};
use crate::{Counts2x2, Error};

/// The case cell and the non-case cell of arm 0 and of arm 1.
const CELLS: [[usize; 2]; 2] = [[2, 3], [0, 1]];

/// What confines the unobserved means.
#[derive(Clone, Copy, Debug)]
pub(super) enum Rule {
    /// The monotone assumptions.
    Assume(Assumptions),
    /// Each unobserved mean within `delta` of the observed mean of the same
    /// potential outcome.
    Delta(f64),
}

/// A candidate end of an unobserved mean.
#[derive(Clone, Copy, Debug)]
struct Piece {
    /// The unobserved mean.
    mean: f64,
    /// The mean times the share of its arm.
    value: f64,
    /// The derivative of `value` by the cell shares.
    gradient: [f64; 4],
}

/// An end within a stratum: its value and its derivative by the cell
/// shares, `None` at a tie between candidates that differ in derivative.
#[derive(Clone, Copy, Debug)]
struct Term {
    value: f64,
    gradient: Option<[f64; 4]>,
}

impl Term {
    fn plus(self, other: Self, sign: f64) -> Self {
        Self {
            value: self.value + sign * other.value,
            gradient: self
                .gradient
                .zip(other.gradient)
                .map(|(a, b)| std::array::from_fn(|c| a[c] + sign * b[c])),
        }
    }
}

/// One stratum's cell shares, arm shares and observed risks.
struct Stratum {
    q: [f64; 4],
    share: [f64; 2],
    risk: [Option<f64>; 2],
}

impl Stratum {
    fn new(t: &Counts2x2) -> Self {
        let x = [
            t.exposed_cases,
            t.exposed_noncases,
            t.unexposed_cases,
            t.unexposed_noncases,
        ];
        let n = x.iter().sum::<f64>();
        let arm = |a: usize| x[CELLS[a][0]] + x[CELLS[a][1]];
        let risk = |a: usize| (arm(a) > 0.0).then(|| x[CELLS[a][0]] / arm(a));
        Self {
            q: x.map(|v| v / n),
            share: [arm(0) / n, arm(1) / n],
            risk: [risk(0), risk(1)],
        }
    }

    fn zero() -> Piece {
        Piece {
            mean: 0.0,
            value: 0.0,
            gradient: [0.0; 4],
        }
    }

    fn one(&self, u: usize) -> Piece {
        let mut gradient = [0.0; 4];
        gradient[CELLS[u][0]] = 1.0;
        gradient[CELLS[u][1]] = 1.0;
        Piece {
            mean: 1.0,
            value: self.share[u],
            gradient,
        }
    }

    /// The observed risk of arm `u`, where it has persons.
    fn own(&self, u: usize) -> Option<Piece> {
        let r = self.risk[u]?;
        let mut gradient = [0.0; 4];
        gradient[CELLS[u][0]] = 1.0;
        Some(Piece {
            mean: r,
            value: self.q[CELLS[u][0]],
            gradient,
        })
    }

    /// The observed risk of arm $t = 1 - u$ moved by `shift`, where it has
    /// persons.
    fn cross(&self, u: usize, shift: f64) -> Option<Piece> {
        let t = 1 - u;
        let r = self.risk[t]?;
        let ratio = self.share[u] / self.share[t];
        let mut gradient = [0.0; 4];
        gradient[CELLS[t][0]] = ratio * (1.0 - r);
        gradient[CELLS[t][1]] = -ratio * r;
        gradient[CELLS[u][0]] = r + shift;
        gradient[CELLS[u][1]] = r + shift;
        Some(Piece {
            mean: r + shift,
            value: self.share[u] * (r + shift),
            gradient,
        })
    }

    /// The candidates for the lower and the upper end of the unobserved mean
    /// of $Y(t)$, which lies in arm $1 - t$.
    fn candidates(&self, t: usize, rule: Rule) -> ([Option<Piece>; 3], [Option<Piece>; 3]) {
        let u = 1 - t;
        let mut lower = [Some(Self::zero()), None, None];
        let mut upper = [Some(self.one(u)), None, None];
        match rule {
            Rule::Assume(a) => {
                // Y(1) >= Y(0) puts m1 above r0 and m0 below r1.
                let response_lower = (t == 1) == (a.response == Some(Monotone::Increasing));
                if a.response.is_some() {
                    let slot = if response_lower {
                        &mut lower
                    } else {
                        &mut upper
                    };
                    slot[1] = self.own(u);
                }
                // Higher means among the treated put m1 below r1 and m0
                // above r0.
                let selection_upper = (t == 1) == (a.selection == Some(Monotone::Increasing));
                if a.selection.is_some() {
                    let slot = if selection_upper {
                        &mut upper
                    } else {
                        &mut lower
                    };
                    slot[2] = self.cross(u, 0.0);
                }
            }
            Rule::Delta(delta) => {
                lower[1] = self.cross(u, -delta);
                upper[1] = self.cross(u, delta);
            }
        }
        (lower, upper)
    }

    /// The largest (`largest`) or smallest of the candidates, `None` in the
    /// gradient at a tie between candidates that differ on the cells with
    /// persons.
    fn pick(&self, pieces: &[Option<Piece>; 3], largest: bool) -> (f64, Term) {
        let better = |a: f64, b: f64| if largest { a > b } else { a < b };
        let mut best: Option<Piece> = None;
        for piece in pieces.iter().flatten() {
            if best.is_none_or(|b| better(piece.mean, b.mean)) {
                best = Some(*piece);
            }
        }
        let best = best.unwrap_or_else(Self::zero);
        // Candidates tie when their means are equal: each mean is one
        // division or one addition, so equal ratios of counts give equal
        // doubles.
        #[expect(clippy::float_cmp, reason = "a tie is an exact equality")]
        let kink = pieces
            .iter()
            .flatten()
            .filter(|p| p.mean == best.mean)
            .any(|p| !self.same_on_support(&p.gradient, &best.gradient));
        (
            best.mean,
            Term {
                value: best.value,
                gradient: (!kink).then_some(best.gradient),
            },
        )
    }

    /// Whether two derivatives agree on the cells with persons, up to
    /// rounding: each is formed in at most four operations on numbers of
    /// the size of the larger, so $64 \epsilon$ of that size is many times their
    /// error.
    fn same_on_support(&self, a: &[f64; 4], b: &[f64; 4]) -> bool {
        (0..4).filter(|&c| self.q[c] > 0.0).all(|c| {
            let scale = a[c].abs().max(b[c].abs()).max(1.0);
            (a[c] - b[c]).abs() <= 64.0 * f64::EPSILON * scale
        })
    }

    /// The ends of the risk of `Y(t)`, or `None` when the interval of its
    /// unobserved mean is empty.
    fn risk_ends(&self, t: usize, rule: Rule) -> Option<[Term; 2]> {
        let (lower, upper) = self.candidates(t, rule);
        let (low_mean, low) = self.pick(&lower, true);
        let (high_mean, high) = self.pick(&upper, false);
        if low_mean > high_mean {
            return None;
        }
        let mut gradient = [0.0; 4];
        gradient[CELLS[t][0]] = 1.0;
        let observed = Term {
            value: self.q[CELLS[t][0]],
            gradient: Some(gradient),
        };
        Some([observed.plus(low, 1.0), observed.plus(high, 1.0)])
    }

    /// $\sum_c q_c g_c^2 - f^2$ of an end $f$ with derivative $g$, which is at
    /// least 0 but for rounding.
    fn spread(&self, term: Term) -> Option<f64> {
        let g = term.gradient?;
        let second: f64 = (0..4).map(|c| self.q[c] * g[c] * g[c]).sum();
        Some(second - term.value * term.value)
    }
}

/// A function of one stratum's cell shares that bounds an end: its value
/// and its derivative by the cell shares, of the end extended to counts as
/// a function homogeneous of degree 1, so that $\sum_c q_c g_c$ is the value.
#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    pub(super) value: f64,
    pub(super) gradient: [f64; 4],
}

/// The candidates of the six ends of one stratum under the monotone
/// assumptions `assume`, in the order of [`bounds`]: each lower end is the
/// largest of its candidates and each upper end the smallest. The constant
/// ends 0 and 1 of an unobserved mean are left out where an observed risk
/// bounds it on the same side, since an observed risk is never below 0 or
/// above 1 and the constant never binds there.
pub(super) fn candidates(table: &Counts2x2, assume: Assumptions) -> [Vec<Candidate>; ENDS] {
    let stratum = Stratum::new(table);
    let rule = Rule::Assume(assume);
    let risk = |t: usize| {
        let (lower, upper) = stratum.candidates(t, rule);
        let observed = |piece: Piece| {
            let mut gradient = piece.gradient;
            gradient[CELLS[t][0]] += 1.0;
            Candidate {
                value: stratum.q[CELLS[t][0]] + piece.value,
                gradient,
            }
        };
        let side = |pieces: [Option<Piece>; 3]| -> Vec<Candidate> {
            let bound: Vec<Piece> = pieces[1..].iter().flatten().copied().collect();
            let kept = if bound.is_empty() {
                vec![pieces[0].expect("the constant end is always a candidate")]
            } else {
                bound
            };
            kept.into_iter().map(observed).collect()
        };
        (side(lower), side(upper))
    };
    let (risk1, risk0) = (risk(1), risk(0));
    let difference = |a: &[Candidate], b: &[Candidate]| -> Vec<Candidate> {
        a.iter()
            .flat_map(|x| {
                b.iter().map(move |y| Candidate {
                    value: x.value - y.value,
                    gradient: std::array::from_fn(|c| x.gradient[c] - y.gradient[c]),
                })
            })
            .collect()
    };
    [
        difference(&risk1.0, &risk0.1),
        difference(&risk1.1, &risk0.0),
        risk1.0,
        risk1.1,
        risk0.0,
        risk0.1,
    ]
}

/// The cell shares of a table, in the order of [`Candidate::gradient`].
pub(super) fn cell_shares(table: &Counts2x2) -> [f64; 4] {
    Stratum::new(table).q
}

/// The six ends in order: effect, risk with, risk without; lower then upper.
pub(super) const ENDS: usize = 6;

/// The bounds over `strata` averaged with `weights`, and the strata with
/// weight and one arm only; `None` when the data contradict the rule in a
/// stratum with weight.
pub(super) fn bounds(
    strata: &[Counts2x2],
    weights: StratumShares<'_>,
    rule: Rule,
) -> Result<Option<(Bounds, Vec<usize>)>, Error> {
    let (w, persons) = super::stratum_weights(strata, weights)?;
    let total: f64 = persons.iter().sum();
    let shares = matches!(weights, StratumShares::Observed);
    let mut value = [0.0; ENDS];
    // The sum of the variance terms, and whether every end had one.
    let mut spread = [Some(0.0); ENDS];
    let mut one_arm = Vec::new();
    for (s, table) in strata.iter().enumerate() {
        if w[s] == 0.0 {
            continue;
        }
        let stratum = Stratum::new(table);
        if stratum.risk.iter().any(Option::is_none) {
            one_arm.push(s);
        }
        let (Some(risk1), Some(risk0)) = (stratum.risk_ends(1, rule), stratum.risk_ends(0, rule))
        else {
            return Ok(None);
        };
        let ends = [
            risk1[0].plus(risk0[1], -1.0),
            risk1[1].plus(risk0[0], -1.0),
            risk1[0],
            risk1[1],
            risk0[0],
            risk0[1],
        ];
        for (k, term) in ends.into_iter().enumerate() {
            value[k] += w[s] * term.value;
            let Some(v) = stratum.spread(term) else {
                spread[k] = None;
                continue;
            };
            spread[k] = spread[k].map(|sum| {
                if shares {
                    // (n_s / n) sum_c q g^2, with the square of the end
                    // taken off once at the end.
                    sum + w[s] * (v + term.value * term.value)
                } else {
                    sum + w[s] * w[s] * v / persons[s]
                }
            });
        }
    }
    let end = |k: usize| End {
        value: value[k],
        se: spread[k].map(|v| {
            let var = if shares {
                (v - value[k] * value[k]) / total
            } else {
                v
            };
            var.max(0.0).sqrt()
        }),
    };
    let ends = |k: usize| Ends {
        lower: end(k),
        upper: end(k + 1),
    };
    let (risk1, risk0) = (ends(2), ends(4));
    Ok(Some((
        Bounds {
            effect: ends(0),
            risk1,
            risk0,
            risk_ratio: super::ratio::of_ends(&risk1, &risk0),
        },
        one_arm,
    )))
}
