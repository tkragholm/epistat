//! [`stratum_weight_bootstrap`] of the columns of a table.

use epistat_core::role::{Role, Weights};
use epistat_core::{Bootstrap, CodeOrder, Estimator, FitError, Horizon, InputError, Table};
use epistat_inference::bootstrap::Replicated;

use super::{StratumWeightOptions, stratum_weight_bootstrap};
use crate::aalen_johansen::ArmIncidence;
use crate::bind::{self, Roles};
use crate::error::Result;
use crate::surv::Surv;
use crate::timefix::TimeFix;

epistat_core::spec! {
    /// The difference in cumulative incidence between two arms whose
    /// comparison rows are weighted to the strata of the treated, with the
    /// weights held fixed over the replicates and with the weights computed
    /// again in each: whether an interval that takes the weights as known is
    /// too narrow. The method is that of
    /// [`stratum_weight_bootstrap`](crate::engine::aalen_johansen::stratum_weight_bootstrap).
    ///
    /// ```
    /// use epistat_core::{Bootstrap, Seed, Table, Weights};
    /// use epistat_survival::Surv;
    /// use epistat_survival::aalen_johansen::StratumWeightContrast;
    ///
    /// let people = Table::builder()
    ///     .col("ill", &[true, true, false, false, false, false])
    ///     .col("id", &[1, 2, 3, 4, 5, 6])
    ///     .col("sex", &["f", "m", "f", "f", "m", "m"][..])
    ///     .col("age", &[2.0, 5.0, 3.0, 5.0, 5.0, 4.0])
    ///     .col("event", &[1, 0, 1, 0, 0, 1])
    ///     .col("weight", &[1.0, 1.0, 0.5, 0.5, 0.5, 0.5])
    ///     .build()?;
    /// let rows = StratumWeightContrast::new(Surv::right("age", "event"), [4.5], 15)
    ///     .treated("ill")
    ///     .strata("sex")
    ///     .weights(Weights::sampling("weight"))
    ///     .cluster("id")
    ///     .bootstrap(Bootstrap::new(100, Seed(1)))
    ///     .fit(&people)?;
    /// assert_eq!(rows[0].fixed.point(), Some(0.0));
    /// assert_eq!(rows[0].recomputed.draws().len(), 100);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct StratumWeightContrast {
        required {
            /// The outcome: the exit time and the status.
            surv / get_surv: Surv, r "formula";
            /// The horizons, in any order.
            horizons / get_horizons: Vec<Horizon> as list, r "times";
            /// The decimals each term of a stratum's count is rounded to
            /// before the terms are added exactly, at most 22.
            decimals / get_decimals: u32, r _;
        }
        optional {
            /// The event code whose incidence is estimated.
            cause / get_cause: u32 = 1, r _;
            /// The rule that makes times equal when they differ by rounding
            /// error.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
        }
        maybe {
            /// The binary column of the treated arm.
            treated / get_treated: String as into, r _;
            /// The column of the strata the weights are computed within.
            strata / get_strata: String as into, r _;
            /// The column of the weights that are held fixed; without it
            /// every row weighs 1.
            weights / get_weights: Weights as into, r "weights";
            /// The column of the clusters the bootstrap weights.
            cluster / get_cluster: String as into, r "cluster";
            /// The replicates and the seed.
            bootstrap / get_bootstrap: Bootstrap, r _;
        }
    }
}

/// The difference at one horizon, made by [`StratumWeightContrast`].
#[non_exhaustive]
#[derive(Clone, Debug, PartialEq)]
pub struct StratumWeightRow {
    /// The horizon, in the data's unit.
    pub time: f64,
    /// The treated incidence minus the comparison incidence under the given
    /// weights, with the draws that hold them fixed.
    pub fixed: Replicated,
    /// The same estimate, with the draws that compute the weights again.
    pub recomputed: Replicated,
}

impl StratumWeightContrast {
    /// One row per horizon that both arms are followed to, in the order
    /// given, as [`ArmIncidence`] decides it.
    ///
    /// # Errors
    ///
    /// Those of [`ArmIncidence`], with [`InputError::RoleNotSet`] without
    /// `treated`, `strata`, `cluster` or `bootstrap`, and those of the engine.
    pub fn fit(&self, data: &Table<'_>) -> Result<Vec<StratumWeightRow>> {
        let unset = |role| InputError::RoleNotSet { role };
        let treated = self.treated.as_deref().ok_or(unset("treated"))?;
        let strata = self.strata.as_deref().ok_or(unset("strata"))?;
        let cluster = self.cluster.as_deref().ok_or(unset("cluster"))?;
        let bootstrap = self.bootstrap.ok_or(unset("bootstrap"))?;
        let mut incidence = ArmIncidence::new(self.surv.clone(), self.horizons.iter().copied())
            .treated(treated)
            .cause(self.cause)
            .timefix(self.timefix);
        if let Some(weights) = &self.weights {
            incidence = incidence.weights(weights.clone());
        }
        let points = incidence.fit(data).map_err(FitError::into_error)?;
        let points: Vec<(f64, f64)> = points
            .rows()
            .iter()
            .filter_map(|row| Some((row.time, row.difference.point()?)))
            .collect();
        if points.is_empty() {
            return Ok(Vec::new());
        }
        let bound = bind::bind(
            &Roles {
                surv: Some(&self.surv),
                weights: self.weights.as_ref(),
                cluster: Some(cluster),
                ..Roles::default()
            },
            data,
            None,
        )?;
        let arm = Role::new("treated", treated).binary(data)?;
        let strata = Role::new("strata", strata).code(data, CodeOrder::FirstSeen)?;
        let times: Vec<f64> = points.iter().map(|&(time, _)| time).collect();
        let draws = stratum_weight_bootstrap(
            &bound.data()?,
            arm.values(),
            strata.codes().values(),
            &times,
            self.cause,
            bootstrap,
            &StratumWeightOptions {
                places: self.decimals,
                timefix: self.timefix,
            },
        )?;
        let replicated = |at: usize, point: f64, draws: &[Option<f64>]| {
            let of_time = draws.iter().skip(at).step_by(times.len());
            Replicated::new(Some(point), of_time.copied().collect())
        };
        Ok(points
            .iter()
            .enumerate()
            .map(|(at, &(time, point))| StratumWeightRow {
                time,
                fixed: replicated(at, point, draws.fixed()),
                recomputed: replicated(at, point, draws.recomputed()),
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use epistat_core::Seed;

    use super::*;
    use crate::surv::SurvData;

    #[test]
    fn the_columns_give_the_draws_of_the_engine() {
        let time = [1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 5.0, 6.0, 7.0, 7.0, 8.0, 8.0];
        let event = [1, 0, 2, 1, 1, 0, 2, 1, 0, 1, 0, 0];
        let ill = [
            true, true, false, false, true, false, true, false, true, false, true, false,
        ];
        let weight = [1.0, 1.0, 0.5, 0.5, 1.0, 0.25, 1.0, 0.75, 1.0, 0.5, 1.0, 0.3];
        let stratum = [0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1];
        let family = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5];
        let data = Table::builder()
            .col("time", time.to_vec())
            .col("event", event.to_vec())
            .col("ill", ill.to_vec())
            .col("w", weight.to_vec())
            .col("place", stratum.map(|s| format!("p{s}")).to_vec())
            .col("family", family.map(|f| format!("f{f}")).to_vec())
            .build()
            .unwrap();
        let contrast =
            StratumWeightContrast::new(Surv::right("time", "event"), [3.0, 20.0, 6.0], 15)
                .treated("ill")
                .strata("place")
                .weights(Weights::sampling("w"))
                .cluster("family")
                .bootstrap(Bootstrap::new(4, Seed(9)));
        let rows = contrast.fit(&data).unwrap();
        // Nobody is followed to 20.
        assert_eq!(
            rows.iter().map(|row| row.time).collect::<Vec<_>>(),
            [3.0, 6.0]
        );
        let surv = SurvData::builder(&time, &event)
            .n_codes(2)
            .weights(epistat_core::CaseWeights::new(&weight).unwrap())
            .cluster(&family)
            .build()
            .unwrap();
        let draws = stratum_weight_bootstrap(
            &surv,
            &ill,
            &stratum,
            &[3.0, 6.0],
            1,
            Bootstrap::new(4, Seed(9)),
            &StratumWeightOptions::new(15),
        )
        .unwrap();
        for (at, row) in rows.iter().enumerate() {
            for r in 0..4 {
                assert_eq!(row.fixed.draws()[r], draws.fixed()[2 * r + at]);
                assert_eq!(row.recomputed.draws()[r], draws.recomputed()[2 * r + at]);
            }
            assert_eq!(row.fixed.point(), row.recomputed.point());
        }
        let unset = StratumWeightContrast::new(Surv::right("time", "event"), [3.0], 15);
        assert!(unset.fit(&data).is_err());
    }
}
