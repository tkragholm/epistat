/// Writes the specification of an estimator that fits a staggered panel:
/// the fields given, then the cluster order and the roles of the panel's
/// columns, and `panel_roles`, which hands the roles to
/// [`bind::BoundPanel`]. A `maybe` block adds unset fields of the
/// estimator's own; `weights: none;` leaves out the weights role of an
/// estimator that takes no weights.
macro_rules! panel_spec {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            required { $($required:tt)* }
            optional { $($optional:tt)* }
            $(maybe { $($maybe:tt)* })?
            weights: none;
        }
    ) => {
        panel_spec! {
            @spec $(#[$meta])* $name [$($required)*] [$($optional)*] [$($($maybe)*)?] []
        }
        panel_spec! {
            @roles $name, None, epistat_core::WeightKind::Prior
        }
    };
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            required { $($required:tt)* }
            optional { $($optional:tt)* }
            $(maybe { $($maybe:tt)* })?
            weights: $kind:expr, $weights_doc:literal;
        }
    ) => {
        panel_spec! {
            @spec $(#[$meta])* $name [$($required)*] [$($optional)*] [$($($maybe)*)?] [
                #[doc = $weights_doc]
                weights / get_weights: epistat_core::Weights, r "weights";
            ]
        }
        panel_spec! {
            @roles $name, Some(weights), $kind
        }
    };
    (
        @spec $(#[$meta:meta])* $name:ident [$($required:tt)*] [$($optional:tt)*]
        [$($maybe:tt)*] [$($weights:tt)*]
    ) => {
        epistat_core::spec! {
            $(#[$meta])*
            pub struct $name {
                required { $($required)* }
                optional {
                    $($optional)*
                    /// How the cluster labels are numbered. The codes order
                    /// the clusters in the cluster sums, so the last bits of
                    /// a clustered standard error follow it.
                    cluster_order / get_cluster_order: epistat_core::CodeOrder =
                        epistat_core::CodeOrder::Natural, r _;
                    /// What a null in a column a role reads does:
                    /// [`Missing::Error`](epistat_core::Missing::Error), the
                    /// default, refuses it, and
                    /// [`Missing::DropRows`](epistat_core::Missing::DropRows)
                    /// leaves the row out and counts it in the diagnostics.
                    /// A null first treated period means never treated.
                    missing / get_missing: epistat_core::Missing =
                        epistat_core::Missing::Error, r _;
                }
                maybe {
                    $($maybe)*
                    /// The column of the unit, coded in natural order.
                    id / get_id: String as into, r _;
                    /// The column of the period, integers or dates.
                    period / get_period: String as into, r _;
                    /// The column of the period each unit is first treated,
                    /// null for never treated, constant within a unit.
                    first_treated / get_first_treated: String as into, r _;
                    /// The column of the outcome.
                    outcome / get_outcome: String as into, r _;
                    /// The covariates, without an intercept.
                    terms / get_terms: epistat_linalg::design::Terms as into, r _;
                    $($weights)*
                    /// The column of the clusters, constant within a unit;
                    /// without it each unit is its own cluster.
                    cluster / get_cluster: String as into, r "cluster";
                }
            }
        }
    };
    (@weights $s:ident None) => { None };
    (@weights $s:ident Some(weights)) => { $s.weights.as_ref() };
    (@roles $name:ident, $($weights:ident)?$(($field:ident))?, $kind:expr) => {
        impl $name {
            /// The columns the roles name, for the table door.
            fn panel_roles(&self) -> $crate::methods::bind::PanelRoles<'_> {
                $crate::methods::bind::PanelRoles {
                    method: stringify!($name),
                    id: self.id.as_ref(),
                    period: self.period.as_ref(),
                    first_treated: self.first_treated.as_ref(),
                    outcome: self.outcome.as_ref(),
                    covariates: self.terms.as_ref(),
                    weights: panel_spec!(@weights self $($weights)?$(($field))?),
                    cluster: self.cluster.as_ref(),
                    cluster_order: self.cluster_order,
                    comparison_cohort: None,
                    weight_kind: $kind,
                    missing: self.missing,
                }
            }

            /// The panel the roles name in `table`, sorted by unit and
            /// period; a unit is required.
            fn bind(
                &self,
                table: &epistat_core::Table<'_>,
            ) -> Result<$crate::methods::bind::BoundPanel, $crate::error::Error> {
                let roles = self.panel_roles();
                $crate::methods::bind::required(roles.id, "id")?;
                $crate::methods::bind::BoundPanel::read(&roles, table, $crate::methods::bind::NO_EXTRA)
            }

            /// The panel of [`bind`](Self::bind) with row `i` counted
            /// `counts[i]` times, each copy of a unit a unit of its own.
            fn bind_resampled(
                &self,
                table: &epistat_core::Table<'_>,
                counts: &[u32],
            ) -> Result<$crate::methods::bind::BoundPanel, $crate::error::Error> {
                let roles = self.panel_roles();
                $crate::methods::bind::required(roles.id, "id")?;
                $crate::methods::bind::BoundPanel::read_resampled(
                    &roles,
                    table,
                    $crate::methods::bind::NO_EXTRA,
                    counts,
                )
            }
        }
    };
}

/// Implements [`Estimator`](epistat_core::Estimator) for a specification
/// of [`panel_spec!`] whose `fit` reads the panel and calls `fit_data`:
/// `fit_resampled` reads the panel with row `i` counted `counts[i]` times.
/// The counts must be the same on every row of a unit, as a resample of
/// units or of clusters of units gives them, and each copy of a unit is a
/// unit of its own in the same cluster.
macro_rules! panel_estimator {
    ($spec:ty, $fit:ty) => {
        impl epistat_core::Estimator for $spec {
            type Fit = $fit;
            type Error = $crate::error::Error;

            fn fit(
                &self,
                data: &epistat_core::Table<'_>,
            ) -> Result<$fit, epistat_core::FitError<$fit, $crate::error::Error>> {
                Self::fit(self, data)
            }

            /// The fit with row `i` of `data` counted `counts[i]` times. The
            /// counts must be the same on every row of a unit, and each copy
            /// of a unit is a unit of its own in the same cluster.
            fn fit_resampled(
                &self,
                data: &epistat_core::Table<'_>,
                counts: &[u32],
            ) -> Result<$fit, epistat_core::FitError<$fit, $crate::error::Error>> {
                let bound = self.bind_resampled(data, counts)?;
                bound.dropped.record(self.fit_data(&bound.view()?))
            }
        }
    };
}

/// Implements [`Estimator`](epistat_core::Estimator) for a two-period
/// specification with `roles() -> Result<TwoPeriodRoles, Error>` and
/// `fit_bound(&BoundTwoPeriods)`: `fit_resampled` reads the sample with row
/// `i` counted `counts[i]` times.
macro_rules! two_period_estimator {
    ($spec:ty, $fit:ty) => {
        impl epistat_core::Estimator for $spec {
            type Fit = $fit;
            type Error = $crate::error::Error;

            fn fit(
                &self,
                data: &epistat_core::Table<'_>,
            ) -> Result<$fit, epistat_core::FitError<$fit, $crate::error::Error>> {
                Self::fit(self, data)
            }

            /// The fit with row `i` of `data` counted `counts[i]` times. On
            /// a panel the two rows of a unit must have the same count, and
            /// each copy of a unit is a unit of its own in the same cluster.
            fn fit_resampled(
                &self,
                data: &epistat_core::Table<'_>,
                counts: &[u32],
            ) -> Result<$fit, epistat_core::FitError<$fit, $crate::error::Error>> {
                let bound = $crate::methods::bind::BoundTwoPeriods::read_resampled(
                    &self.roles()?,
                    data,
                    counts,
                )?;
                bound.dropped.record(self.fit_bound(&bound))
            }
        }
    };
}

pub mod att_gt;
pub mod bacon;
pub(crate) mod bind;
pub mod cohort;
pub mod continuous;
pub mod dcdh;
pub mod did_cc;
pub mod drdid;
pub mod etwfe;
pub mod event_curve;
pub(crate) mod fe_output;
pub(crate) mod fitted;
pub mod fixed_baseline;
pub mod imputation;
pub mod missing_did;
pub mod staggered;
pub mod standard;
pub mod sunab;
pub mod synthdid;
pub mod term_screen;
mod tidy;
pub mod triple_did;
pub mod twfe;
pub mod two_period;
pub mod two_stage;

/// The folds of cross-fitting of nuisance models: the number of folds and
/// the seed of the random assignment to them.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CrossFitting {
    /// The number of folds, at least 2.
    pub count: usize,
    /// The seed of the assignment to folds.
    pub seed: epistat_core::Seed,
}

impl CrossFitting {
    /// `count` folds assigned from `seed`.
    #[must_use]
    pub const fn new(count: usize, seed: epistat_core::Seed) -> Self {
        Self { count, seed }
    }
}
