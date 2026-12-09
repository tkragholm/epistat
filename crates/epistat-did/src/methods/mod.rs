/// Writes the specification of an estimator that fits a staggered panel:
/// the fields given, then the cluster order and the roles of the panel's
/// columns, and `panel_roles`, which hands the roles to
/// [`bind::BoundPanel`].
macro_rules! panel_spec {
    (
        $(#[$meta:meta])*
        pub struct $name:ident {
            required { $($required:tt)* }
            optional { $($optional:tt)* }
            weights: $kind:expr, $weights_doc:literal;
        }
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
                }
                maybe {
                    /// The column of the unit, coded in natural order.
                    unit / get_unit: String, r _;
                    /// The column of the period, integers or dates.
                    period / get_period: String, r _;
                    /// The column of the period each unit is first treated,
                    /// null for never treated, constant within a unit.
                    first_treated / get_first_treated: String, r _;
                    /// The column of the outcome.
                    outcome / get_outcome: String, r _;
                    /// The covariates, without an intercept.
                    covariates / get_covariates: epistat_linalg::design::Terms, r _;
                    #[doc = $weights_doc]
                    weights / get_weights: String, r "weights";
                    /// The column of the clusters, constant within a unit;
                    /// without it each unit is its own cluster.
                    cluster / get_cluster: String, r "cluster";
                }
            }
        }

        impl $name {
            /// The columns the roles name, for the table door.
            fn panel_roles(&self) -> $crate::methods::bind::PanelRoles<'_> {
                $crate::methods::bind::PanelRoles {
                    unit: self.unit.as_ref(),
                    period: self.period.as_ref(),
                    first_treated: self.first_treated.as_ref(),
                    outcome: self.outcome.as_ref(),
                    covariates: self.covariates.as_ref(),
                    weights: self.weights.as_ref(),
                    cluster: self.cluster.as_ref(),
                    cluster_order: self.cluster_order,
                    comparison_cohort: None,
                    weight_kind: $kind,
                }
            }

            /// The panel the roles name in `table`, sorted by unit and
            /// period; a unit is required.
            fn bind(
                &self,
                table: &epistat_core::Table<'_>,
            ) -> Result<$crate::methods::bind::BoundPanel, $crate::error::Error> {
                let roles = self.panel_roles();
                $crate::methods::bind::required(roles.unit, "unit")?;
                $crate::methods::bind::BoundPanel::read(&roles, table, &[])
            }
        }
    };
}

pub mod att_gt;
pub(crate) mod bind;
pub mod bacon;
pub mod cohort;
pub mod continuous;
pub mod dcdh;
pub mod did_cc;
pub mod drdid;
pub mod etwfe;
pub(crate) mod fe_output;
pub(crate) mod fitted;
pub mod imputation;
pub mod missing;
pub mod staggered;
pub mod standard;
pub mod sunab;
pub mod synthdid;
mod tidy;
pub mod triple_did;
pub mod twfe;
pub mod two_period;
pub mod two_stage;
