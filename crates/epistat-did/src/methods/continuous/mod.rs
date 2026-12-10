//! The average causal response to a continuous treatment, after Callaway,
//! Goodman-Bacon and Sant'Anna \[1\], as R's `contdid` estimates it.
//!
//! The specification [`ContDid`], whose [`BasisSpec`] names the sieve,
//! fits a panel of two periods from a table, or a [`ContinuousData`], the
//! dose and outcome change of each unit, and returns a [`ContDidFit`].
//!
//! The Average Causal Response on the Treated (ACRT) is estimated with a
//! sieve approximation to the dose-response function: the control trend is
//! estimated, the treated units' outcome changes are projected onto a basis
//! in the dose, and the derivative of the fitted function is averaged over
//! the treated doses.
//!
//! # Estimand
//!
//! With $m(d) = \mathbb{E}[\Delta Y \mid D = d] - \mathbb{E}[\Delta Y \mid D = 0]$,
//! the estimand is $\mathbb{E}[m^{\prime}(D) \mid D \gt 0]$, the average over
//! the treated doses of the slope of the dose-response function. Under
//! strong parallel trends it is the ACRT of \[1\].
//!
//! # Algorithm
//!
//! With $\Delta Y_i$ the outcome change, $D_i$ the dose, $w_i$ the weight and
//! $\psi(d)$ a $K$-dimensional basis, the units with $D = 0$ are the
//! controls $C$ and those with $D \gt 0$ the treated $T$. The estimator
//! solves
//!
//! $$
//! \begin{aligned}
//! m_0 &= \frac{1}{W_C} \sum_{i \in C} w_i \Delta Y_i, \qquad
//! W_C = \sum_{i \in C} w_i, \cr
//! \theta &= H^{-1} \sum_{i \in T} w_i \psi(D_i) (\Delta Y_i - m_0), \qquad
//! H = \sum_{i \in T} w_i \psi(D_i) \psi(D_i)^\top, \cr
//! \mathrm{ACRT} &= \frac{1}{n_T} \sum_{i \in T} \psi^{\prime}(D_i)^\top \theta,
//! \end{aligned}
//! $$
//!
//! the last an unweighted mean over the $n_T$ treated units.
//!
//! # Influence function
//!
//! The three equations are estimating equations of $(m_0, \theta, \mathrm{ACRT})$
//! averaged over all $n$ units, so the influence function of a unit is the
//! linearisation of the whole procedure, scaled so that
//! $\widehat{\mathrm{ACRT}} - \mathrm{ACRT} \approx n^{-1} \sum_i \mathrm{IF}_ i$,
//! the per-unit scale of [`epistat_inference::Influence`]. With
//! $\alpha = H^{-1} \bar d$, $\bar d = n_T^{-1} \sum_{i \in T} \psi^{\prime}(D_i)$,
//! $r_i = \Delta Y_i - m_0 - \psi(D_i)^\top \theta$ and
//! $s = \sum_{i \in T} w_i \psi(D_i)$,
//!
//! $$
//! \mathrm{IF}_ i = \begin{cases}
//! \dfrac{n}{n_T} \bigl( \psi^{\prime}(D_i)^\top \theta - \mathrm{ACRT} \bigr) +
//! n w_i \alpha^\top \psi(D_i) r_i & i \in T, \cr
//! {-\alpha^\top s} \cdot n w_i (\Delta Y_i - m_0) / W_C & i \in C,
//! \end{cases}
//! $$
//!
//! and 0 for a unit with a negative dose, which is in neither group. The
//! control term is the effect of the estimated trend through $\theta$. It is
//! zero, up to rounding, when the basis spans the constants, as the
//! polynomial basis and the full B-spline basis do: the trend then moves
//! only the constant of the fit, whose derivative is zero.
//!
//! # Variance
//!
//! The standard error is
//! $\sqrt{\sum_{i=1}^{n} (\mathrm{IF}_ i - \overline{\mathrm{IF}})^2} / n$,
//! every unit its own cluster, and the interval is the normal one.
//!
//! # References
//!
//! 1. Callaway B, Goodman-Bacon A, Sant'Anna PHC. Difference-in-differences
//!    with a continuous treatment. NBER Working Paper 32117, 2024; R package
//!    `contdid`.

pub(crate) mod data;
mod sieve;

pub(crate) use data::ContinuousData;

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Diagnostics, Estimate, FitError, InputError, Level,
    Missing, Table, WeightKind, Weights,
};
use epistat_inference::Influence;
use epistat_linalg::basis::{BSpline, Basis, Polynomial};

use crate::error::Error;
use crate::inference::{estimate_from, normal_interval};
use crate::methods::bind::{Arms, BoundTwoPeriods, TwoPeriodRoles, required};
use crate::methods::two_period::row_influence;

/// The basis of the sieve in the dose.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum BasisSpec {
    /// The powers $1, d, \dots, d^p$ with $p$ the `degree`, or without
    /// `constant` the powers from $d$.
    Polynomial {
        /// The highest power.
        degree: usize,
        /// Whether the constant function is in the basis.
        constant: bool,
    },
    /// B-splines of `degree` with sorted `internal_knots` strictly inside
    /// `[lower, upper]`, R's `splines::bs(d, knots, degree, intercept = TRUE,
    /// Boundary.knots = c(lower, upper))`. A dose outside the boundary has no
    /// basis values, and is refused.
    BSpline {
        /// The degree of the pieces.
        degree: usize,
        /// The interior knots.
        internal_knots: Vec<f64>,
        /// The lower boundary knot.
        lower: f64,
        /// The upper boundary knot.
        upper: f64,
    },
}

impl Default for BasisSpec {
    /// The cubic polynomials, which span the functions of `contdid`'s default
    /// cubic B-spline basis without interior knots, so the ACRT is the same
    /// up to the rounding of the normal equations.
    fn default() -> Self {
        Self::Polynomial {
            degree: 3,
            constant: true,
        }
    }
}

/// The powers of a polynomial without its constant.
struct WithoutConstant(Polynomial);

impl epistat_linalg::basis::sealed::Sealed for WithoutConstant {}

impl Basis for WithoutConstant {
    fn len(&self) -> usize {
        self.0.degree
    }

    fn values_into(&self, x: f64, out: &mut [f64]) {
        let all = self.0.values(x);
        out[..self.len()].copy_from_slice(&all[1..]);
    }

    fn derivatives_into(&self, x: f64, out: &mut [f64]) {
        let all = self.0.derivatives(x);
        out[..self.len()].copy_from_slice(&all[1..]);
    }
}

impl BasisSpec {
    fn build(&self) -> Result<Box<dyn Basis>, Error> {
        match self {
            &Self::Polynomial { degree, constant } => {
                if constant {
                    Ok(Box::new(Polynomial { degree }))
                } else if degree == 0 {
                    Err(InputError::Domain {
                        what: "degree of a basis without its constant",
                        value: 0.0,
                        domain: "[1, inf)", row: None,
                    }
                    .into())
                } else {
                    Ok(Box::new(WithoutConstant(Polynomial { degree })))
                }
            }
            Self::BSpline {
                degree,
                internal_knots,
                lower,
                upper,
            } => BSpline::new(*degree, internal_knots, *lower, *upper)
                .map(|spline| Box::new(spline) as Box<dyn Basis>)
                .map_err(|_| Error::Unsupported {
                    what: "B-spline knots that are not sorted and strictly inside a finite, increasing boundary",
                }),
        }
    }

    /// Whether `dose` lies where the basis is defined.
    fn covers(&self, dose: f64) -> bool {
        match self {
            Self::Polynomial { .. } => true,
            Self::BSpline { lower, upper, .. } => *lower <= dose && dose <= *upper,
        }
    }
}

epistat_core::spec! {
    /// The average causal response on the treated of a continuous
    /// treatment, as `contdid` estimates it with two periods.
    ///
    /// [`fit`](Self::fit) reads a table in long form, one row per unit and
    /// period: the unit; the period, with exactly two distinct values, the
    /// later the post-treatment period; the dose, constant within a unit; the
    /// outcome; and optionally prior weights, constant within a unit.
    /// [`fit_data`](Self::fit_data) takes a [`ContinuousData`] and ignores
    /// the roles.
    #[derive(Debug, Clone, PartialEq)]
    pub struct ContDid {
        optional {
            /// The sieve's basis in the dose; by default the cubic
            /// polynomials.
            basis / get_basis: BasisSpec = BasisSpec::default(), r "degree";
            /// The confidence level of the normal interval.
            level / get_level: Level = Level::P95, r "alp";
            /// What a null in a column a role reads does:
            /// [`Missing::Error`], the default, refuses it, and
            /// [`Missing::DropRows`] leaves out the unit of a row with a null
            /// and counts the rows in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the unit.
            id / get_id: String as into, r "idname";
            /// The column of the period, with two distinct values.
            period / get_period: String as into, r "tname";
            /// The column of the dose, 0 for the controls.
            dose / get_dose: String as into, r "dname";
            /// The column of the outcome.
            outcome / get_outcome: String as into, r "yname";
            /// The prior weights, `Weights::prior(column)`, not negative;
            /// weights of another kind are refused.
            weights / get_weights: Weights, r "weightsname";
        }
    }
}

impl ContDid {
    /// The ACRT of the columns of `table` that the roles name.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role that is not
    /// set, a column that is missing, of the wrong kind or null, a period
    /// column without exactly two values, a repeated unit and period, or a
    /// dose or weight that changes within a unit; [`Error::Unbalanced`] for
    /// a unit without both periods; and otherwise as
    /// [`fit_data`](Self::fit_data).
    pub fn fit(&self, table: &Table<'_>) -> Result<ContDidFit, FitError<ContDidFit, Error>> {
        let bound = BoundTwoPeriods::read(&self.roles()?, table)?;
        bound.dropped.record(self.fit_bound(&bound))
    }

    /// The columns the roles name.
    fn roles(&self) -> Result<TwoPeriodRoles<'_>, Error> {
        let dose = required(self.dose.as_ref(), "dose")?;
        required(self.id.as_ref(), "id")?;
        Ok(TwoPeriodRoles {
            method: "ContDid",
            id: self.id.as_ref(),
            period: self.period.as_ref(),
            outcome: self.outcome.as_ref(),
            change: None,
            arms: Arms::Dose(dose),
            covariates: None,
            weights: self.weights.as_ref(),
            weight_kind: WeightKind::Prior,
            cluster: None,
            cluster_order: CodeOrder::Natural,
            missing_pre: false,
            missing: self.missing,
        })
    }

    /// The ACRT of a bound sample.
    fn fit_bound(
        &self,
        bound: &BoundTwoPeriods,
    ) -> Result<ContDidFit, FitError<ContDidFit, Error>> {
        let change = bound.changes();
        let mut builder = ContinuousData::builder(&bound.first, &change);
        if let Some(weights) = &bound.weights {
            builder = builder.weights(CaseWeights::new(weights).map_err(Error::from)?);
        }
        self.fit_data(&builder.build()?)
    }

    /// The ACRT of `data` with the sieve of [`basis`](Self::basis); the
    /// roles are not read.
    ///
    /// ```
    /// use epistat_did::continuous::{BasisSpec, ContDid};
    /// use epistat_did::engine::ContinuousData;
    ///
    /// // A response of slope 5 in the dose above a common trend of 2.
    /// let dose: Vec<f64> = (0..40).map(|i| if i < 20 { 0.0 } else { f64::from(i - 19) }).collect();
    /// let change: Vec<f64> = dose.iter().map(|d| 2.0 + 5.0 * d).collect();
    /// let data = ContinuousData::builder(&dose, &change).build()?;
    /// let fit = ContDid::new()
    ///     .basis(BasisSpec::Polynomial { degree: 1, constant: true })
    ///     .fit_data(&data)?;
    /// assert!((fit.effect().estimate - 5.0).abs() < 1e-9);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a polynomial without
    /// its constant of degree 0; [`Error::Unsupported`] for B-spline knots
    /// that do not define a basis, or a positive dose outside its boundary;
    /// [`Error::NoComparison`] when the units of dose 0 have no weight,
    /// [`Error::NoTreated`] without a positive dose and [`Error::Singular`]
    /// for a sieve whose normal equations are singular.
    pub fn fit_data(
        &self,
        data: &ContinuousData<'_>,
    ) -> Result<ContDidFit, FitError<ContDidFit, Error>> {
        Ok(estimate(data, self)?)
    }
}

/// The ACRT of a continuous treatment.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct ContDidFit {
    estimate: Estimate,
    coefficients: Vec<f64>,
    n_treated: usize,
    n_control: usize,
    influence: Influence,
    pub(crate) level: Level,
    pub(crate) diagnostics: Diagnostics,
}

impl ContDidFit {
    /// The unweighted mean over the treated units of the derivative of the
    /// fitted dose-response function at their dose, with its standard error
    /// from the influence function and the normal interval.
    #[must_use]
    pub const fn effect(&self) -> &Estimate {
        &self.estimate
    }

    /// The sieve coefficients, one per basis function in the basis's order.
    #[must_use]
    pub fn estimates(&self) -> &[f64] {
        &self.coefficients
    }

    /// Units with a positive dose.
    #[must_use]
    pub const fn n_treated(&self) -> usize {
        self.n_treated
    }

    /// Units with dose 0.
    #[must_use]
    pub const fn n_control(&self) -> usize {
        self.n_control
    }

    /// The influence function, one value per unit and 0 for a negative dose,
    /// under [`epistat_inference::ClusterRule::NoSmallSample`].
    #[must_use]
    pub const fn influence(&self) -> &Influence {
        &self.influence
    }
}

/// The ACRT of `data` under `options`.
fn estimate(data: &ContinuousData<'_>, options: &ContDid) -> Result<ContDidFit, Error> {
    let basis = options.basis.build()?;
    if !data
        .dose
        .iter()
        .all(|&d| d <= 0.0 || options.basis.covers(d))
    {
        return Err(Error::Unsupported {
            what: "a dose outside the boundary of the B-spline basis",
        });
    }
    let weight = |i: usize| data.weights.map_or(1.0, |w| w[i]);
    let fit = sieve::estimate(data.dose, data.change, &weight, basis.as_ref())?;
    let ci = normal_interval(fit.acrt, fit.se, options.level.confidence_value());
    Ok(ContDidFit {
        level: options.level,
        diagnostics: Diagnostics::new(Acceptances::none()),
        estimate: estimate_from(fit.acrt, fit.se, ci, options.level),
        coefficients: fit.coefficients,
        n_treated: fit.n_treated,
        n_control: fit.n_control,
        influence: row_influence(fit.influence)?,
    })
}

two_period_estimator!(ContDid, ContDidFit);
