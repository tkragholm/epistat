//! The estimators on bound data, for crates and programs that fit survival
//! models inside their own methods.
//!
//! A specification's `fit` reads its roles from a
//! [`Table`](epistat_core::Table). A caller that already holds the checked
//! columns, such as a bootstrap that refits on every replicate or a kernel
//! that sums its own risk sets, binds them once into a [`SurvData`] and calls
//! the specification's `fit_data`, or one of the functions here, which take
//! the view, the design matrix as a [`MatRef`] and an options struct.
//!
//! The modules mirror those of the crate: the engine form of
//! `aalen_johansen` is in [`aalen_johansen`](self::aalen_johansen), of
//! `metrics::brier` in [`metrics::brier`](self::metrics::brier). Each view
//! is checked once when built. The engine has no promise beyond that of the
//! crate's version.

pub mod lowlevel;

pub use crate::surv::{
    AnyOutcome, Cause, FollowupSurv, IntervalDataBuilder, IntervalKind, IntervalSurv, Levels,
    Outcome, SurvBuf, SurvBufBuilder, SurvData, SurvDataBuilder, UsedRows,
};
pub use epistat_linalg::{Mat, MatRef};

/// The engine forms of [`crate::aalen_johansen`].
pub mod aalen_johansen {
    pub use crate::aalen_johansen::case_mix::engine::*;
    pub use crate::aalen_johansen::engine::*;
    pub use crate::aalen_johansen::stratum_weights::engine::*;
}

/// The engine forms of [`crate::absrisk`].
pub mod absrisk {
    pub use crate::absrisk::engine::*;
}

/// The engine forms of [`crate::aipw`].
pub mod aipw {
    pub use crate::aipw::engine::*;
}

/// The engine forms of [`crate::apc`].
pub mod apc {
    pub use crate::apc::engine::*;
}

/// The engine forms of [`crate::clogit`].
pub mod clogit {
    pub use crate::clogit::engine::*;
}

/// The engine forms of [`crate::concordance`].
pub mod concordance {
    pub use crate::concordance::engine::*;
}

/// The engine forms of [`crate::condense`].
pub mod condense {
    pub use crate::condense::engine::*;
}

/// The engine forms of [`crate::cox`]: prediction, residuals, the test of
/// proportional hazards, analysis of deviance and time transforms on a
/// fitted model and its data.
pub mod cox {
    pub use crate::cox::anova::engine::*;
    pub use crate::cox::design::engine::*;
    pub use crate::cox::predict::engine::*;
    pub use crate::cox::predict::paths::engine::*;
    pub use crate::cox::residuals::engine::*;
    pub use crate::cox::tt::engine::*;
    pub use crate::cox::zph::engine::*;
}

/// The engine forms of [`crate::crossover`].
pub mod crossover {
    pub use crate::crossover::controls::engine::*;
    pub use crate::crossover::engine::*;
}

/// The engine forms of [`crate::fine_gray`].
pub mod fine_gray {
    pub use crate::fine_gray::engine::*;
}

/// The engine forms of [`crate::flexpar`].
pub mod flexpar {
    pub use crate::flexpar::predict::engine::*;
}

/// The engine forms of [`crate::informative`].
pub mod informative {
    pub use crate::informative::engine::*;
}

/// The engine forms of [`crate::lexis`].
pub mod lexis {
    pub use crate::lexis::cells::engine::*;
    pub use crate::lexis::engine::*;
    pub use crate::lexis::rates::engine::*;
}

/// The engine forms of [`crate::markov`].
pub mod markov {
    pub use crate::markov::engine::*;
}

/// The engine forms of [`crate::metrics`].
pub mod metrics {
    /// The engine forms of [`crate::metrics::brier`].
    pub mod brier {
        pub use crate::metrics::brier::engine::*;
    }
    /// The engine forms of [`crate::metrics::calibration`].
    pub mod calibration {
        pub use crate::metrics::calibration::engine::*;
    }
    /// The engine forms of [`crate::metrics::contrast`].
    pub mod contrast {
        pub use crate::metrics::contrast::engine::*;
    }
    /// The engine forms of [`crate::metrics::recalibration`].
    pub mod recalibration {
        pub use crate::metrics::recalibration::engine::*;
    }
    /// The engine forms of [`crate::metrics::royston`].
    pub mod royston {
        pub use crate::metrics::royston::engine::*;
    }
    /// The engine forms of [`crate::metrics::rttright`].
    pub mod rttright {
        pub use crate::metrics::rttright::engine::*;
    }
    /// The engine forms of [`crate::metrics::score`].
    pub mod score {
        pub use crate::metrics::score::engine::*;
    }
}

/// The engine forms of [`crate::msreg`].
pub mod msreg {
    pub use crate::msreg::engine::*;
    pub use crate::msreg::hazard::engine::*;
    pub use crate::msreg::probtrans::engine::*;
}

/// The engine forms of [`crate::multistate`].
pub mod multistate {
    pub use crate::multistate::engine::*;
}

/// The engine forms of [`crate::ncc`].
pub mod ncc {
    pub use crate::ncc::engine::*;
}

/// The engine forms of [`crate::pseudo`].
pub mod pseudo {
    pub use crate::pseudo::engine::*;
    pub use crate::pseudo::ipcw::engine::*;
    pub use crate::pseudo::states::engine::*;
}

/// The engine forms of [`crate::pyears`].
pub mod pyears {
    pub use crate::pyears::engine::*;
}

/// The engine forms of [`crate::relsurv`].
pub mod relsurv {
    pub use crate::relsurv::cohort::engine::*;
    pub use crate::relsurv::crude::engine::*;
    pub use crate::relsurv::difference::engine::*;
    pub use crate::relsurv::estimator::engine::*;
    pub use crate::relsurv::excess::engine::*;
    pub use crate::relsurv::standardise::engine::*;
}

/// The engine forms of [`crate::rmst`].
pub mod rmst {
    pub use crate::rmst::engine::*;
}

/// The engine forms of [`crate::sccs`].
pub mod sccs {
    pub use crate::sccs::engine::*;
    pub use crate::sccs::event_dependent::engine::*;
    pub use crate::sccs::sample_size::engine::*;
    pub use crate::sccs::semiparametric::engine::*;
}

/// The engine forms of [`crate::split`].
pub mod split {
    pub use crate::split::engine::*;
}

/// The engine forms of [`crate::standardise`].
pub mod standardise {
    pub use crate::standardise::attributable::engine::*;
    pub use crate::standardise::engine::*;
    pub use crate::standardise::yates::engine::*;
}

/// The engine forms of [`crate::surv2`].
pub mod surv2 {
    pub use crate::surv2::engine::*;
}

/// The engine forms of [`crate::survcheck`].
pub mod survcheck {
    pub use crate::survcheck::engine::*;
}

/// The engine forms of [`crate::survdiff`].
pub mod survdiff {
    pub use crate::survdiff::engine::*;
}

/// The engine forms of [`crate::survfit`].
pub mod survfit {
    pub use crate::survfit::times::engine::*;
}

/// The engine forms of [`crate::survreg`].
pub mod survreg {
    pub use crate::survreg::predict::engine::*;
}

/// The engine forms of [`crate::timefix`].
pub mod timefix {
    pub use crate::timefix::engine::*;
}

/// The engine forms of [`crate::weighting`].
pub mod weighting {
    /// The engine forms of [`crate::weighting::clone`].
    pub mod clone {
        pub use crate::weighting::clone::engine::*;
    }
    /// The engine forms of [`crate::weighting::cox`].
    pub mod cox {
        pub use crate::weighting::cox::engine::*;
    }
    /// The engine forms of [`crate::weighting::ipcw`].
    pub mod ipcw {
        pub use crate::weighting::ipcw::engine::*;
    }
    /// The engine forms of [`crate::weighting::km`].
    pub mod km {
        pub use crate::weighting::km::engine::*;
    }
    /// The engine forms of [`crate::weighting::pooled`].
    pub mod pooled {
        pub use crate::weighting::pooled::engine::*;
    }
    /// The engine forms of [`crate::weighting::response`].
    pub mod response {
        pub use crate::weighting::response::engine::*;
    }
    /// The engine forms of [`crate::weighting::trials`].
    pub mod trials {
        pub use crate::weighting::trials::bootstrap::engine::*;
        pub use crate::weighting::trials::competing::engine::*;
        pub use crate::weighting::trials::engine::*;
        pub use crate::weighting::trials::protocol::engine::*;
    }
}
