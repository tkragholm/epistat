//! Bounds on the average effect of a binary treatment on a binary outcome
//! with a binary instrument: the natural bounds of Robins and Manski and the
//! sharp bounds of Balke and Pearl, with the instrumental inequalities that
//! test the instrument, as `bpbounds::bpbounds` gives them.
//!
//! # The data
//!
//! With $Z$ the instrument, $X$ the treatment and $Y$ the outcome, the data
//! are the eight shares $q_z(x, y) = \Pr(X = x, Y = y \mid Z = z)$, one 2 x 2
//! table of treatment by outcome for each level of the instrument, with the
//! treated as the exposed. The risks bounded are $\mathbb{E}[Y(1)]$ and
//! $\mathbb{E}[Y(0)]$ and the effect is their difference.
//!
//! # Natural bounds
//!
//! If each potential outcome's mean does not depend on the instrument,
//! $\mathbb{E}[Y(x) \mid Z = z] = \mathbb{E}[Y(x)]$, each level of the
//! instrument bounds the risk as a table without assumptions does, and the
//! risk lies in the intersection (Robins 1989, Manski 1990):
//!
//! $$
//! \begin{aligned}
//! \max_z q_z(1, 1) &\le \mathbb{E}[Y(1)] \le \min_z \bigl(1 - q_z(1, 0)\bigr), \cr
//! \max_z q_z(0, 1) &\le \mathbb{E}[Y(0)] \le \min_z \bigl(1 - q_z(0, 0)\bigr).
//! \end{aligned}
//! $$
//!
//! The effect is bounded by the differences of the opposite ends, and the
//! bounds are sharp under that mean independence. When an intersection is
//! empty the data contradict it, and the natural bounds are `None`.
//!
//! # Sharp bounds
//!
//! If the instrument is independent of the potential outcomes and of the
//! potential treatments and acts on the outcome only through the treatment,
//! the data are a mixture of sixteen response types, a compliance type
//! $(X(0), X(1))$ with a causal type $(Y(0), Y(1))$. The sharp bounds are the
//! smallest and largest effect over the type shares that reproduce the eight
//! observed shares, a linear programme whose optimum Balke and Pearl (1997)
//! write as the extreme of the vertices of its dual. With $q_z(x, y)$ as
//! above, the effect lies between the largest of
//!
//! $$
//! \begin{array}{l}
//! q_0(1,1) + q_1(0,0) - 1, \cr
//! q_0(0,0) + q_1(1,1) - 1, \cr
//! {}-q_1(0,1) - q_1(1,0), \cr
//! {}-q_0(0,1) - q_0(1,0), \cr
//! q_0(0,0) - q_0(0,1) - q_0(1,0) - q_1(0,0) - q_1(1,0), \cr
//! {}-q_0(0,0) - q_0(1,0) + q_1(0,0) - q_1(0,1) - q_1(1,0), \cr
//! q_1(1,1) - q_1(0,1) - q_1(1,0) - q_0(0,1) - q_0(1,1), \cr
//! q_0(1,1) - q_0(0,1) - q_0(1,0) - q_1(0,1) - q_1(1,1)
//! \end{array}
//! $$
//!
//! and the smallest of
//!
//! $$
//! \begin{array}{l}
//! 1 - q_0(0,1) - q_1(1,0), \cr
//! 1 - q_0(1,0) - q_1(0,1), \cr
//! q_0(0,0) + q_0(1,1), \cr
//! q_1(0,0) + q_1(1,1), \cr
//! q_0(0,0) - q_0(1,0) + q_0(1,1) + q_1(0,0) + q_1(1,0), \cr
//! q_0(0,0) + q_0(1,0) + q_1(0,0) - q_1(1,0) + q_1(1,1), \cr
//! q_0(0,1) + q_0(1,1) + q_1(0,0) - q_1(0,1) + q_1(1,1), \cr
//! q_0(0,0) - q_0(0,1) + q_0(1,1) + q_1(0,1) + q_1(1,1)
//! \end{array}
//! $$
//!
//! and each risk between the largest and the smallest of four:
//!
//! $$
//! \begin{aligned}
//! \mathbb{E}[Y(1)] &\ge q_0(1,1), \quad q_1(1,1), \quad
//! q_0(0,0) + q_0(1,1) - q_1(0,0) - q_1(1,0), \quad
//! q_0(0,1) + q_0(1,1) - q_1(0,1) - q_1(1,0), \cr
//! \mathbb{E}[Y(1)] &\le 1 - q_0(1,0), \quad 1 - q_1(1,0), \quad
//! q_0(0,1) + q_0(1,1) + q_1(0,0) + q_1(1,1), \quad
//! q_0(0,0) + q_0(1,1) + q_1(0,1) + q_1(1,1), \cr
//! \mathbb{E}[Y(0)] &\ge q_0(0,1), \quad q_1(0,1), \quad
//! q_0(0,1) + q_0(1,0) - q_1(0,0) - q_1(1,0), \quad
//! q_0(0,1) + q_0(1,1) - q_1(0,0) - q_1(1,1), \cr
//! \mathbb{E}[Y(0)] &\le 1 - q_0(0,0), \quad 1 - q_1(0,0), \quad
//! q_0(0,1) + q_0(1,1) + q_1(0,1) + q_1(1,0), \quad
//! q_0(0,1) + q_0(1,0) + q_1(0,1) + q_1(1,1).
//! \end{aligned}
//! $$
//!
//! These are the vertices of the dual programmes, enumerated in exact
//! arithmetic, and the tests check them against the programme solved by
//! `epistat_optim::simplex::DenseSimplex`. The sixteen types reproduce the
//! data if and only if the instrumental inequalities of Pearl (1995) hold,
//!
//! $$
//! \sum_y \max_z q_z(x, y) \le 1 \quad \text{for } x = 0, 1,
//! $$
//!
//! which with a binary instrument, treatment and outcome are also sufficient
//! (Bonet 2001). When they fail, the sharp bounds are `None`.
//!
//! # Without defiers
//!
//! With [`Defiers::Excluded`] no person takes the treatment at $Z = 0$
//! and not at $Z = 1$: the instrument encourages the treatment (recode it if
//! it discourages). The types are then twelve, and they reproduce the data if
//! and only if the monotonicity inequalities hold,
//!
//! $$
//! q_1(1, y) \ge q_0(1, y) \quad \text{and} \quad q_0(0, y) \ge q_1(0, y) \quad \text{for } y = 0, 1,
//! $$
//!
//! the shares of the compliers with each outcome. The sharp bounds are then
//! those of the risks taken from the level of the instrument where the arm
//! holds the most persons,
//!
//! $$
//! q_1(1,1) \le \mathbb{E}[Y(1)] \le 1 - q_1(1,0), \qquad q_0(0,1) \le \mathbb{E}[Y(0)] \le 1 - q_0(0,0),
//! $$
//!
//! and their differences for the effect.
//!
//! # Standard errors and ties
//!
//! Each end is the largest or smallest of linear functions of the shares.
//! With the persons sampled within each level of the instrument, the
//! delta-method variance of an end with coefficients $g$ on the shares is
//!
//! $$
//! \operatorname{Var} = \sum_z \Bigl(\sum_c q_{zc} g_{zc}^2 - \Bigl(\sum_c q_{zc} g_{zc}\Bigr)^2\Bigr) \Big/ n_z,
//! $$
//!
//! with $n_z$ the persons at level $z$.
//!
//! Where two candidates tie and their coefficients differ by more than a
//! constant on the cells with persons of one level, the end is not
//! differentiable and its standard error is `None`. Candidates within
//! $64 \epsilon$ of each other tie: each is a sum of at most seven shares no larger
//! than 1, with an error of a few $\epsilon$. The instrumental and monotonicity
//! inequalities are tested with the same allowance, so that an inequality
//! that holds with equality is not refuted by rounding.
//!
//! # References
//!
//! 1. Robins JM. The analysis of randomized and non-randomized AIDS treatment
//!    trials using a new approach to causal inference in longitudinal
//!    studies. In: Sechrest L, Freeman H, Mulley A, editors. Health Service
//!    Research Methodology: A Focus on AIDS. Washington: US Public Health
//!    Service; 1989. p. 113-59.
//! 2. Manski CF. Nonparametric bounds on treatment effects. Am Econ Rev.
//!    1990;80(2):319-23.
//! 3. Pearl J. On the testability of causal models with latent and
//!    instrumental variables. In: Proceedings of the Eleventh Conference on
//!    Uncertainty in Artificial Intelligence. 1995. p. 435-43.
//! 4. Balke A, Pearl J. Bounds on treatment effects from studies with
//!    imperfect compliance. J Am Stat Assoc. 1997;92(439):1171-6.
//! 5. Bonet B. Instrumentality tests revisited. In: Proceedings of the
//!    Seventeenth Conference on Uncertainty in Artificial Intelligence.
//!    2001. p. 48-55.
//! 6. Palmer TM, Ramsahai RR, Didelez V, Sheehan NA. Nonparametric bounds
//!    for the causal effect in a binary instrumental-variable model. Stata J.
//!    2011;11(3):345-67.

use crate::bounds::ratio;
use crate::bounds::{Bounds, End, Ends};
use crate::{Counts2x2, Error};

/// Whether the sharp bounds of [`iv_bounds`] allow defiers, persons who take
/// the treatment at $Z = 0$ and not at $Z = 1$. R's `bpbounds` names the
/// choice `monotonicity`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Defiers {
    /// Defiers may exist: the sharp bounds of Balke and Pearl,
    /// `monotonicity = FALSE`.
    Allowed,
    /// No person is a defier: the sharp bounds under monotonicity,
    /// `monotonicity = TRUE`.
    Excluded,
}

/// The result of [`iv_bounds`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IvBounds {
    natural: Option<Bounds>,
    sharp: Option<Bounds>,
    instrumental_inequalities: bool,
    monotonicity_inequalities: bool,
}

impl IvBounds {
    /// The natural bounds, `None` when the data contradict the mean
    /// independence they rest on.
    #[must_use]
    pub fn natural(&self) -> Option<&Bounds> {
        self.natural.as_ref()
    }

    /// The sharp bounds of Balke and Pearl, without defiers when they are
    /// excluded; `None` when the inequalities of that model fail.
    #[must_use]
    pub fn sharp(&self) -> Option<&Bounds> {
        self.sharp.as_ref()
    }

    /// Whether the instrumental inequalities hold.
    #[must_use]
    pub const fn instrumental_inequalities(&self) -> bool {
        self.instrumental_inequalities
    }

    /// Whether the monotonicity inequalities hold, which a model without
    /// defiers needs.
    #[must_use]
    pub const fn monotonicity_inequalities(&self) -> bool {
        self.monotonicity_inequalities
    }
}

/// Two candidates within this distance tie; see the [module](self).
const TIE: f64 = 64.0 * f64::EPSILON;

/// A linear function of the eight shares, cell $4 z + 2 x + y$.
#[derive(Clone, Copy)]
pub(super) struct Linear(pub(super) i8, pub(super) [i8; 8]);

const fn cell(z: usize, x: usize, y: usize) -> usize {
    4 * z + 2 * x + y
}

/// $q_z(x, y)$.
const fn share(z: usize, x: usize, y: usize) -> Linear {
    let mut coef = [0; 8];
    coef[cell(z, x, y)] = 1;
    Linear(0, coef)
}

/// $1 - q_z(x, y)$.
const fn rest(z: usize, x: usize, y: usize) -> Linear {
    let mut coef = [0; 8];
    coef[cell(z, x, y)] = -1;
    Linear(1, coef)
}

const NATURAL_RISK1: [[Linear; 2]; 2] = [
    [share(0, 1, 1), share(1, 1, 1)],
    [rest(0, 1, 0), rest(1, 1, 0)],
];
const NATURAL_RISK0: [[Linear; 2]; 2] = [
    [share(0, 0, 1), share(1, 0, 1)],
    [rest(0, 0, 0), rest(1, 0, 0)],
];

// The vertices of the dual programmes, in the cells' order
// q_0(0,0), q_0(0,1), q_0(1,0), q_0(1,1), q_1(0,0), q_1(0,1), q_1(1,0), q_1(1,1).
const EFFECT_LOWER: [Linear; 8] = [
    Linear(-1, [0, 0, 0, 1, 1, 0, 0, 0]),
    Linear(-1, [1, 0, 0, 0, 0, 0, 0, 1]),
    Linear(0, [0, 0, 0, 0, 0, -1, -1, 0]),
    Linear(0, [0, -1, -1, 0, 0, 0, 0, 0]),
    Linear(0, [1, -1, -1, 0, -1, 0, -1, 0]),
    Linear(0, [-1, 0, -1, 0, 1, -1, -1, 0]),
    Linear(0, [0, -1, 0, -1, 0, -1, -1, 1]),
    Linear(0, [0, -1, -1, 1, 0, -1, 0, -1]),
];
const EFFECT_UPPER: [Linear; 8] = [
    Linear(1, [0, -1, 0, 0, 0, 0, -1, 0]),
    Linear(1, [0, 0, -1, 0, 0, -1, 0, 0]),
    Linear(0, [1, 0, 0, 1, 0, 0, 0, 0]),
    Linear(0, [0, 0, 0, 0, 1, 0, 0, 1]),
    Linear(0, [1, 0, -1, 1, 1, 0, 1, 0]),
    Linear(0, [1, 0, 1, 0, 1, 0, -1, 1]),
    Linear(0, [0, 1, 0, 1, 1, -1, 0, 1]),
    Linear(0, [1, -1, 0, 1, 0, 1, 0, 1]),
];
const RISK1_LOWER: [Linear; 4] = [
    share(0, 1, 1),
    share(1, 1, 1),
    Linear(0, [1, 0, 0, 1, -1, 0, -1, 0]),
    Linear(0, [0, 1, 0, 1, 0, -1, -1, 0]),
];
const RISK1_UPPER: [Linear; 4] = [
    rest(0, 1, 0),
    rest(1, 1, 0),
    Linear(0, [0, 1, 0, 1, 1, 0, 0, 1]),
    Linear(0, [1, 0, 0, 1, 0, 1, 0, 1]),
];
const RISK0_LOWER: [Linear; 4] = [
    share(0, 0, 1),
    share(1, 0, 1),
    Linear(0, [0, 1, 1, 0, -1, 0, -1, 0]),
    Linear(0, [0, 1, 0, 1, -1, 0, 0, -1]),
];
const RISK0_UPPER: [Linear; 4] = [
    rest(0, 0, 0),
    rest(1, 0, 0),
    Linear(0, [0, 1, 0, 1, 0, 1, 1, 0]),
    Linear(0, [0, 1, 1, 0, 0, 1, 0, 1]),
];

/// The candidates of the six ends, effect, risk with and risk without,
/// lower then upper: each lower end is the largest of its candidates and
/// each upper end the smallest. The natural bounds when `natural`, else the
/// sharp bounds, without defiers when `no_defiers`.
pub(super) fn candidates(natural: bool, no_defiers: bool) -> [Vec<Linear>; 6] {
    let difference = |a: &[Linear], b: &[Linear]| -> Vec<Linear> {
        a.iter()
            .flat_map(|x| {
                b.iter()
                    .map(move |y| Linear(x.0 - y.0, std::array::from_fn(|c| x.1[c] - y.1[c])))
            })
            .collect()
    };
    let (r1, r0) = if natural {
        (
            NATURAL_RISK1.map(|p| p.to_vec()),
            NATURAL_RISK0.map(|p| p.to_vec()),
        )
    } else if no_defiers {
        (
            [vec![share(1, 1, 1)], vec![rest(1, 1, 0)]],
            [vec![share(0, 0, 1)], vec![rest(0, 0, 0)]],
        )
    } else {
        return [
            EFFECT_LOWER.to_vec(),
            EFFECT_UPPER.to_vec(),
            RISK1_LOWER.to_vec(),
            RISK1_UPPER.to_vec(),
            RISK0_LOWER.to_vec(),
            RISK0_UPPER.to_vec(),
        ];
    };
    [
        difference(&r1[0], &r0[1]),
        difference(&r1[1], &r0[0]),
        r1[0].clone(),
        r1[1].clone(),
        r0[0].clone(),
        r0[1].clone(),
    ]
}

/// An end: its value and its coefficients on the shares, `None` at a tie
/// between candidates that differ.
#[derive(Clone, Copy)]
struct Term {
    value: f64,
    coef: Option<[f64; 8]>,
}

impl Term {
    fn minus(self, other: Self) -> Self {
        Self {
            value: self.value - other.value,
            coef: self
                .coef
                .zip(other.coef)
                .map(|(a, b)| std::array::from_fn(|c| a[c] - b[c])),
        }
    }
}

/// The shares of the cells within each level of the instrument, and the
/// persons at each level.
pub(super) struct Shares {
    pub(super) q: [f64; 8],
    pub(super) n: [f64; 2],
}

impl Shares {
    /// The shares of `tables`, one per level of the instrument.
    pub(super) fn new(tables: &[Counts2x2; 2]) -> Result<Self, Error> {
        let mut q = [0.0; 8];
        let mut n = [0.0; 2];
        for (z, t) in tables.iter().enumerate() {
            let x = [
                t.unexposed_noncases,
                t.unexposed_cases,
                t.exposed_noncases,
                t.exposed_cases,
            ];
            for (what, &value) in [
                "unexposed_noncases",
                "unexposed_cases",
                "exposed_noncases",
                "exposed_cases",
            ]
            .iter()
            .zip(&x)
            {
                crate::error::count(what, value, Some(z))?;
            }
            n[z] = x.iter().sum();
            if n[z] <= 0.0 {
                return Err(crate::error::invalid(
                    "tables",
                    "each level of the instrument needs persons",
                ));
            }
            for (k, v) in x.iter().enumerate() {
                q[4 * z + k] = v / n[z];
            }
        }
        Ok(Self { q, n })
    }

    pub(super) fn value(&self, f: Linear) -> f64 {
        f64::from(f.0) + (0..8).map(|c| f64::from(f.1[c]) * self.q[c]).sum::<f64>()
    }

    /// Whether `a` and `b` differ by a constant on the cells with persons
    /// of each level, and so have the same derivative along the shares.
    fn same_on_support(&self, a: Linear, b: Linear) -> bool {
        (0..2).all(|z| {
            let mut gap = None;
            (4 * z..4 * z + 4).filter(|&c| self.q[c] > 0.0).all(|c| {
                let d = a.1[c] - b.1[c];
                *gap.get_or_insert(d) == d
            })
        })
    }

    /// The largest (`largest`) or smallest of `pieces`.
    fn pick(&self, pieces: &[Linear], largest: bool) -> Term {
        let values: Vec<f64> = pieces.iter().map(|&f| self.value(f)).collect();
        let mut k = 0;
        for j in 1..pieces.len() {
            if (largest && values[j] > values[k]) || (!largest && values[j] < values[k]) {
                k = j;
            }
        }
        let kink = (0..pieces.len()).any(|j| {
            (values[j] - values[k]).abs() <= TIE && !self.same_on_support(pieces[j], pieces[k])
        });
        Term {
            value: values[k],
            coef: (!kink).then(|| pieces[k].1.map(f64::from)),
        }
    }

    /// The end with its delta-method standard error.
    fn end(&self, term: Term) -> End {
        let se = term.coef.map(|g| {
            let mut var = 0.0;
            for z in 0..2 {
                let (mut first, mut second) = (0.0, 0.0);
                for c in 4 * z..4 * z + 4 {
                    first += self.q[c] * g[c];
                    second += self.q[c] * g[c] * g[c];
                }
                var += (second - first * first) / self.n[z];
            }
            var.max(0.0).sqrt()
        });
        End {
            value: term.value,
            se,
        }
    }

    /// The bounds from the ends of the two risks; the effect's ends are
    /// their differences, unless `effect` gives them.
    fn bounds(&self, risk1: [Term; 2], risk0: [Term; 2], effect: Option<[Term; 2]>) -> Bounds {
        let effect = effect.unwrap_or([risk1[0].minus(risk0[1]), risk1[1].minus(risk0[0])]);
        let ends = |t: [Term; 2]| Ends {
            lower: self.end(t[0]),
            upper: self.end(t[1]),
        };
        let (risk1, risk0) = (ends(risk1), ends(risk0));
        Bounds {
            effect: ends(effect),
            risk1,
            risk0,
            risk_ratio: ratio::of_ends(&risk1, &risk0),
        }
    }
}

/// The natural and sharp bounds on the average effect of the treatment of
/// `tables`, the table of treatment by outcome at each level of the
/// instrument, `tables[0]` at $Z = 0$ and `tables[1]` at $Z = 1$; see the
/// [module](self).
///
/// ```
/// use epistat_epi::Counts2x2;
/// use epistat_epi::bounds::instrument::{Defiers, iv_bounds};
///
/// // A trial whose control arm cannot get the treatment, with deaths as the
/// // cases: the vitamin A trial that Balke and Pearl analyse.
/// let tables = [
///     Counts2x2 {
///         exposed_cases: 0.0,
///         exposed_noncases: 0.0,
///         unexposed_cases: 74.0,
///         unexposed_noncases: 11_514.0,
///     },
///     Counts2x2 {
///         exposed_cases: 12.0,
///         exposed_noncases: 9_663.0,
///         unexposed_cases: 34.0,
///         unexposed_noncases: 2_385.0,
///     },
/// ];
/// let got = iv_bounds(&tables, Defiers::Allowed)?;
/// assert!(got.instrumental_inequalities());
/// let sharp = got.sharp().expect("the inequalities hold");
/// assert!((sharp.effect().lower.value + 0.0054).abs() < 1e-4);
/// assert!((sharp.effect().upper.value - 0.1946).abs() < 1e-4);
/// # Ok::<(), epistat_epi::Error>(())
/// ```
///
/// # Errors
///
/// [`Error::Input`] when a count is negative or not finite;
/// [`Error::Invalid`] when a level of the instrument has no persons.
pub fn iv_bounds(tables: &[Counts2x2; 2], defiers: Defiers) -> Result<IvBounds, Error> {
    let s = Shares::new(tables)?;
    let q = s.q;
    let instrumental = (0..2).all(|x| {
        let sum: f64 = (0..2).map(|y| q[cell(0, x, y)].max(q[cell(1, x, y)])).sum();
        sum <= 1.0 + TIE
    });
    let monotone = (0..2).all(|y| {
        q[cell(1, 1, y)] >= q[cell(0, 1, y)] - TIE && q[cell(0, 0, y)] >= q[cell(1, 0, y)] - TIE
    });
    let natural_risk =
        |pieces: &[[Linear; 2]; 2]| [s.pick(&pieces[0], true), s.pick(&pieces[1], false)];
    let (risk1, risk0) = (natural_risk(&NATURAL_RISK1), natural_risk(&NATURAL_RISK0));
    let natural = (risk1[0].value <= risk1[1].value + TIE
        && risk0[0].value <= risk0[1].value + TIE)
        .then(|| s.bounds(risk1, risk0, None));
    let sharp = if defiers == Defiers::Excluded {
        monotone.then(|| {
            let risk1 = [
                s.pick(&[share(1, 1, 1)], true),
                s.pick(&[rest(1, 1, 0)], false),
            ];
            let risk0 = [
                s.pick(&[share(0, 0, 1)], true),
                s.pick(&[rest(0, 0, 0)], false),
            ];
            s.bounds(risk1, risk0, None)
        })
    } else {
        instrumental.then(|| {
            let risk1 = [s.pick(&RISK1_LOWER, true), s.pick(&RISK1_UPPER, false)];
            let risk0 = [s.pick(&RISK0_LOWER, true), s.pick(&RISK0_UPPER, false)];
            let effect = [s.pick(&EFFECT_LOWER, true), s.pick(&EFFECT_UPPER, false)];
            s.bounds(risk1, risk0, Some(effect))
        })
    };
    Ok(IvBounds {
        natural,
        sharp,
        instrumental_inequalities: instrumental,
        monotonicity_inequalities: monotone,
    })
}
