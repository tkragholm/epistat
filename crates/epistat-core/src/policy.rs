//! What a caller accepts when a method flags its own result.
//!
//! When a method knows that a number it is about to return cannot be
//! trusted, the call is an error by default, and the error carries the
//! result (see [`FitError`](crate::FitError)). The caller accepts the result
//! by an option whose value names what is accepted, and the result then
//! records in its [`Diagnostics`](crate::Diagnostics) that it was accepted.
//!
//! | concern | default | acceptance | set by |
//! |---|---|---|---|
//! | a fit that did not converge | [`NonConvergence::Error`] | [`NonConvergence::Accept`] | [`FitPolicy`], on every iterative model |
//! | separation, a monotone likelihood | [`Separation::Error`] | [`Separation::Accept`] | [`FitPolicy`], on every model that can separate |
//! | a cell of an estimate that failed or was refused | [`CellFailure::Error`] | [`CellFailure::Skip`] | the methods that estimate by cells |
//! | an optimisation program that ended almost solved | [`Solver::Error`] | [`Solver::AcceptAlmostSolved`] | the methods that solve programs |
//! | a search stopped at a node or time limit, its solution not proved optimal | [`Solver::Error`] | [`Solver::AcceptLimitReached`] | the methods that search with limits |
//! | a null in a column a role reads | [`Missing::Error`] | [`Missing::DropRows`] | every method that reads a table |
//! | follow-up time off a rate table | [`OffTable::Error`] | [`OffTable::Accept`] | the methods that read rate tables |
//!
//! An estimator that fits models inside takes a [`FitPolicy`] for them by
//! role, such as a nuisance or a propensity policy, so a study that accepts
//! says so in one line a reader can find:
//!
//! ```
//! use epistat_core::{Concern, FitPolicy, NonConvergence, Separation};
//!
//! let policy = FitPolicy::strict().accept_separation();
//! assert_eq!(policy.get_separation(), Separation::Accept);
//! assert_eq!(policy.get_non_convergence(), NonConvergence::Error);
//! assert_eq!(
//!     FitPolicy::strict().separation(Separation::Accept),
//!     FitPolicy::strict().accept_separation(),
//! );
//! assert!(policy.accepts(Concern::Separation));
//! assert_eq!(policy.to_string(), "separation accepted");
//! assert_eq!(FitPolicy::default(), FitPolicy::strict());
//! ```

use core::fmt;

use crate::error::Concept;

/// One concern of the acceptance rule: a reason a method flags its result.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Concern {
    /// An iterative fit stopped before it converged.
    NonConvergence,
    /// Separation in a binary model, or a monotone likelihood in a survival
    /// model: an estimate runs off to infinity.
    Separation,
    /// Cells of an estimate failed or were refused and were left out.
    CellFailure,
    /// An optimisation program ended almost, not fully, solved, or a search
    /// stopped at a node or time limit before its solution was proved
    /// optimal.
    Solver,
    /// Rows with a null in a column a role reads were left out.
    Missing,
    /// Follow-up time lies off a rate table.
    OffTable,
}

impl Concern {
    /// Every concern, in the order [`Diagnostics`](crate::Diagnostics)
    /// prints them.
    pub const ALL: [Self; 6] = [
        Self::NonConvergence,
        Self::Separation,
        Self::CellFailure,
        Self::Solver,
        Self::Missing,
        Self::OffTable,
    ];

    /// The error concept of a refusal for this concern. For
    /// [`Solver`](Self::Solver), which has two cases, the concept of a
    /// program that ended almost solved; a refusal of a search stopped at a
    /// limit is [`Concept::LimitReached`] (see
    /// [`Refusal`](crate::Refusal)).
    #[must_use]
    pub const fn concept(self) -> Concept {
        match self {
            Self::NonConvergence => Concept::NotConverged,
            Self::Separation => Concept::Separation,
            Self::CellFailure => Concept::CellsFailed,
            Self::Solver => Concept::AlmostSolved,
            Self::Missing => Concept::Missing,
            Self::OffTable => Concept::OffTable,
        }
    }

    /// What a caller writes to accept this concern: the [`FitPolicy`]
    /// setter for the two concerns a policy carries, such as
    /// `"FitPolicy::accept_separation()"`, and the option value for the
    /// others, such as `"CellFailure::Skip"`. For [`Solver`](Self::Solver),
    /// which has one value for each of its two cases, both values.
    #[must_use]
    pub const fn acceptance(self) -> &'static str {
        match self {
            Self::NonConvergence => "FitPolicy::accept_non_convergence()",
            Self::Separation => "FitPolicy::accept_separation()",
            Self::CellFailure => "CellFailure::Skip",
            Self::Solver => "Solver::AcceptAlmostSolved or Solver::AcceptLimitReached",
            Self::Missing => "Missing::DropRows",
            Self::OffTable => "OffTable::Accept",
        }
    }

    /// The concern in a few words, such as `"separation"`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NonConvergence => "non-convergence",
            Self::Separation => "separation",
            Self::CellFailure => "failed cells",
            Self::Solver => "unfinished programs",
            Self::Missing => "rows with nulls",
            Self::OffTable => "time off the rate table",
        }
    }
}

impl fmt::Display for Concern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Writes a two-valued acceptance enum: the refusing default and the value
/// that accepts.
macro_rules! acceptance {
    (
        $(#[$meta:meta])*
        $name:ident, $concern:ident,
        $(#[$error_meta:meta])* Error,
        $(#[$accept_meta:meta])* $accept:ident $(,)?
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
        #[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
        pub enum $name {
            $(#[$error_meta])*
            #[default]
            Error,
            $(#[$accept_meta])*
            $accept,
        }

        impl $name {
            /// Whether this value accepts the concern.
            #[must_use]
            pub const fn accepts(self) -> bool {
                matches!(self, Self::$accept)
            }

            /// The concern this option decides.
            #[must_use]
            pub const fn concern(self) -> Concern {
                Concern::$concern
            }
        }

        impl fmt::Display for $name {
            /// `Error` or the accepting value, as a caller writes it.
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self {
                    Self::Error => concat!(stringify!($name), "::Error"),
                    Self::$accept => concat!(stringify!($name), "::", stringify!($accept)),
                })
            }
        }
    };
}

acceptance! {
    /// What an iterative fit does when it stops before it converges.
    NonConvergence, NonConvergence,
    /// Refuse: the fit comes back inside the error.
    Error,
    /// Return the fit, recorded as unconverged and accepted.
    Accept,
}

acceptance! {
    /// What a model does under separation or a monotone likelihood.
    Separation, Separation,
    /// Refuse: the fit comes back inside the error.
    Error,
    /// Return the fit, with the separated columns recorded and the
    /// acceptance with them.
    Accept,
}

acceptance! {
    /// What an estimate by cells does when a cell fails or is refused.
    CellFailure, CellFailure,
    /// Refuse: the estimate comes back inside the error, with each failed
    /// cell's key and reason.
    Error,
    /// Leave the failed cells out of the estimate, recording each key and
    /// reason.
    Skip,
}

/// What a method does when an optimisation program ends unfinished: almost
/// solved, or stopped at a limit.
///
/// Each acceptance names one case and accepts that case alone, so a caller
/// that accepts programs solved at reduced tolerances does not also accept
/// a search that stopped far from its optimum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum Solver {
    /// Refuse: the result comes back inside the error.
    #[default]
    Error,
    /// Use the programs that ended almost solved, counted and marked in the
    /// result.
    AcceptAlmostSolved,
    /// Use the best solution of a search that stopped at its node or time
    /// limit, with its proved bound and gap, counted in the result.
    AcceptLimitReached,
}

impl Solver {
    /// Whether this value accepts either case.
    #[must_use]
    pub const fn accepts(self) -> bool {
        !matches!(self, Self::Error)
    }

    /// Whether this value accepts programs that ended almost solved.
    #[must_use]
    pub const fn accepts_almost_solved(self) -> bool {
        matches!(self, Self::AcceptAlmostSolved)
    }

    /// Whether this value accepts a search stopped at a limit.
    #[must_use]
    pub const fn accepts_limit_reached(self) -> bool {
        matches!(self, Self::AcceptLimitReached)
    }

    /// The concern this option decides.
    #[must_use]
    pub const fn concern(self) -> Concern {
        Concern::Solver
    }
}

impl fmt::Display for Solver {
    /// `Error` or the accepting value, as a caller writes it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Error => "Solver::Error",
            Self::AcceptAlmostSolved => "Solver::AcceptAlmostSolved",
            Self::AcceptLimitReached => "Solver::AcceptLimitReached",
        })
    }
}

acceptance! {
    /// What a method does with a null in a column a role reads, where the
    /// role gives nulls no meaning of its own.
    Missing, Missing,
    /// Refuse the input, naming the column and the first null row.
    Error,
    /// Leave the rows with a null out, counted in the result.
    DropRows,
}

acceptance! {
    /// What a method does with follow-up time that lies off a rate table.
    OffTable, OffTable,
    /// Refuse: the result comes back inside the error, with the time off
    /// the table.
    Error,
    /// Use the result, with the time off the table counted in it.
    Accept,
}

/// What an iterative model accepts of its own flagged results: no
/// convergence and separation. Both refuse by default.
///
/// Every iterative model takes one as `.policy(..)`. An estimator that fits
/// models inside takes one more for them, `.nuisance_policy(..)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct FitPolicy {
    non_convergence: NonConvergence,
    separation: Separation,
}

impl FitPolicy {
    /// Refuse both: the default.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            non_convergence: NonConvergence::Error,
            separation: Separation::Error,
        }
    }

    /// The same policy with `non_convergence` decided.
    #[must_use]
    pub const fn non_convergence(mut self, non_convergence: NonConvergence) -> Self {
        self.non_convergence = non_convergence;
        self
    }

    /// The same policy with `separation` decided.
    #[must_use]
    pub const fn separation(mut self, separation: Separation) -> Self {
        self.separation = separation;
        self
    }

    /// The same policy accepting a fit that did not converge.
    #[must_use]
    pub const fn accept_non_convergence(self) -> Self {
        self.non_convergence(NonConvergence::Accept)
    }

    /// The same policy accepting a fit under separation.
    #[must_use]
    pub const fn accept_separation(self) -> Self {
        self.separation(Separation::Accept)
    }

    /// What the policy does when a fit does not converge.
    #[must_use]
    pub const fn get_non_convergence(self) -> NonConvergence {
        self.non_convergence
    }

    /// What the policy does under separation.
    #[must_use]
    pub const fn get_separation(self) -> Separation {
        self.separation
    }

    /// Whether the policy accepts `concern`; it decides only non-convergence
    /// and separation, and accepts no other concern.
    #[must_use]
    pub const fn accepts(self, concern: Concern) -> bool {
        match concern {
            Concern::NonConvergence => self.non_convergence.accepts(),
            Concern::Separation => self.separation.accepts(),
            _ => false,
        }
    }
}

impl fmt::Display for FitPolicy {
    /// `strict`, or the concerns accepted, such as `separation accepted`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.non_convergence.accepts(), self.separation.accepts()) {
            (false, false) => f.write_str("strict"),
            (true, false) => f.write_str("non-convergence accepted"),
            (false, true) => f.write_str("separation accepted"),
            (true, true) => f.write_str("non-convergence and separation accepted"),
        }
    }
}

/// The acceptances in force for one result, one value per concern.
///
/// A method builds it from its options and stores it in the result's
/// [`Diagnostics`](crate::Diagnostics), so the result says what was accepted
/// even where nothing needed accepting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(default, deny_unknown_fields))]
pub struct Acceptances {
    non_convergence: NonConvergence,
    separation: Separation,
    cells: CellFailure,
    solver: Solver,
    missing: Missing,
    off_table: OffTable,
}

impl Acceptances {
    /// Nothing accepted: every concern refuses.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            non_convergence: NonConvergence::Error,
            separation: Separation::Error,
            cells: CellFailure::Error,
            solver: Solver::Error,
            missing: Missing::Error,
            off_table: OffTable::Error,
        }
    }

    /// The same acceptances with a fit policy's two.
    #[must_use]
    pub const fn with_policy(mut self, policy: FitPolicy) -> Self {
        self.non_convergence = policy.non_convergence;
        self.separation = policy.separation;
        self
    }

    /// The same acceptances with `cells` decided.
    #[must_use]
    pub const fn with_cells(mut self, cells: CellFailure) -> Self {
        self.cells = cells;
        self
    }

    /// The same acceptances with `solver` decided.
    #[must_use]
    pub const fn with_solver(mut self, solver: Solver) -> Self {
        self.solver = solver;
        self
    }

    /// The same acceptances with `missing` decided.
    #[must_use]
    pub const fn with_missing(mut self, missing: Missing) -> Self {
        self.missing = missing;
        self
    }

    /// The same acceptances with `off_table` decided.
    #[must_use]
    pub const fn with_off_table(mut self, off_table: OffTable) -> Self {
        self.off_table = off_table;
        self
    }

    /// What is decided for programs that end unfinished.
    #[must_use]
    pub const fn solver(self) -> Solver {
        self.solver
    }

    /// Whether `concern` is accepted. For [`Concern::Solver`], whether
    /// either of its cases is.
    #[must_use]
    pub const fn accepts(self, concern: Concern) -> bool {
        match concern {
            Concern::NonConvergence => self.non_convergence.accepts(),
            Concern::Separation => self.separation.accepts(),
            Concern::CellFailure => self.cells.accepts(),
            Concern::Solver => self.solver.accepts(),
            Concern::Missing => self.missing.accepts(),
            Concern::OffTable => self.off_table.accepts(),
        }
    }

    /// The accepted concerns, in the order of [`Concern::ALL`].
    pub fn accepted(self) -> impl Iterator<Item = Concern> {
        Concern::ALL
            .into_iter()
            .filter(move |&concern| self.accepts(concern))
    }
}

impl From<FitPolicy> for Acceptances {
    fn from(policy: FitPolicy) -> Self {
        Self::none().with_policy(policy)
    }
}

impl fmt::Display for Acceptances {
    /// `none`, or the accepting values, such as
    /// `Separation::Accept, CellFailure::Skip`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut accepted = self.accepted().peekable();
        if accepted.peek().is_none() {
            return f.write_str("none");
        }
        for (i, concern) in accepted.enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            if concern == Concern::Solver {
                write!(f, "{}", self.solver)?;
            } else {
                f.write_str(concern.acceptance())?;
            }
        }
        Ok(())
    }
}
