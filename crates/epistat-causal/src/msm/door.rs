//! The table doors of the weights over periods and of the marginal
//! structural model fitted with them.

use epistat_core::{
    Acceptances, CaseWeights, CodeOrder, Col, Diagnostics, Estimator, FitError, FitPolicy, Fitted,
    Glance, Level, Missing, Panel, Probability, Role, Table, WeightKind, Weights,
};
use epistat_glm::Family;
use epistat_linalg::design::{Intercept, Terms};
use epistat_stats::weighted::ProbabilityBounds;

use super::{
    ModelForm, MsmInput, PeriodInput, PeriodOptions, PeriodWeights, TreatmentHistory,
    WeightQuantiles, period_weights,
};
use crate::balancing::{WeightVariance, WeightedRegression};
use crate::bind::{Kept, WeightRole, binary, columns, design, outcome_column, required};
use crate::error::{Error, Model, Result};

/// The value of each unit, from its first row, refused when a unit's rows
/// differ.
fn per_unit(what: &'static str, values: &[f64], key: &Panel<'_>) -> Result<Vec<f64>> {
    key.units()
        .map(|(_, rows)| {
            let first = values[rows.start];
            if values[rows].iter().any(|&v| v.to_bits() != first.to_bits()) {
                return Err(Error::invalid(
                    what,
                    "the value is the same in every row of a unit",
                ));
            }
            Ok(first)
        })
        .collect()
}

epistat_core::spec! {
    /// Inverse probability of treatment weights over periods from a
    /// person-period table, as `ipw::ipwtm` and `WeightIt::weightitMSM`: the
    /// id, period, treatment and case weights by name, and the terms of
    /// the denominator model and of the numerator model of stabilised
    /// weights, each with an intercept, as the module documentation
    /// describes.
    ///
    /// The table has a row per unit and period, each unit's rows together
    /// and in increasing period. The case weights are per unit, the same in
    /// each of its rows.
    ///
    /// ```
    /// use epistat_causal::msm::{ModelForm, MsmWeights};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// // 60 units over two periods: a confounder `l` and the earlier treatment.
    /// let (units, periods) = (60, 2);
    /// let n = units * periods;
    /// let unit: Vec<u32> = (0..n).map(|r| (r / periods) as u32).collect();
    /// let period: Vec<i64> = (0..n).map(|r| (r % periods) as i64).collect();
    /// let l: Vec<f64> = (0..n).map(|r| ((r * 7) % 11) as f64 / 10.0).collect();
    /// let a: Vec<bool> = (0..n).map(|r| (r * 13) % 10 < 3 + (r % 7) / 2).collect();
    /// let earlier: Vec<f64> = (0..n)
    ///     .map(|r| if r % periods == 0 { 0.0 } else { f64::from(u8::from(a[r - 1])) })
    ///     .collect();
    /// let data = Table::builder()
    ///     .col("id", &unit).col("t", &period).col("a", &a)
    ///     .col("l", &l).col("earlier", &earlier)
    ///     .build()?;
    /// let w = MsmWeights::new()
    ///     .id("id")
    ///     .period("t")
    ///     .treatment("a")
    ///     .denominator(Terms::new().numeric("l").numeric("earlier"))
    ///     .numerator(Terms::new().numeric("earlier"))
    ///     .models(ModelForm::PerPeriod)
    ///     .fit(&data)?;
    /// assert_eq!(w.models().len(), 2);
    /// // The first period's model leaves out the earlier treatment, zero there.
    /// assert_eq!(w.models()[0].columns(), [0, 1]);
    /// assert_eq!(w.weights(), w.stabilised().unwrap());
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct MsmWeights {
        required {}
        optional {
            /// The terms of the denominator model: the confounders up to
            /// the period and the earlier treatment; the intercept is added.
            denominator / get_denominator: Terms as into = Terms::new(), r "denominator";
            /// One pooled model over the periods, the default, or a model per
            /// period.
            models / get_models: ModelForm = ModelForm::Pooled, r _;
            /// The histories of treatment allowed, by default any.
            history / get_history: TreatmentHistory = TreatmentHistory::Switching, r _;
            /// The level of the intervals of an outcome model fitted with the
            /// weights.
            level / get_level: Level = Level::P95, r _;
            /// What the treatment models accept of a fit they flag:
            /// non-convergence and separation are refused unless accepted
            /// here.
            nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
            /// What a null in a column a role or term reads does: refused by
            /// default, or with [`Missing::DropRows`] its row left out and
            /// counted in the diagnostics.
            missing / get_missing: Missing = Missing::Error, r _;
        }
        maybe {
            /// The column of the unit, an id.
            id / get_id: String as into, r "id";
            /// The column of the period: an integer column, or whole numbers.
            period / get_period: String as into, r "timevar";
            /// The column of the treatment of the period: a bool, or 0 and 1.
            treatment / get_treatment: String as into, r "exposure";
            /// The terms of the numerator model of stabilised weights, the
            /// earlier treatment and the baseline covariates; the intercept is
            /// added. Plain weights only when unset.
            numerator / get_numerator: Terms as into, r "numerator";
            /// The column of the case weights and what they mean, the same in
            /// each row of a unit; frequency weights are refused.
            weights / get_weights: Weights as into, r _;
            /// The truncation of the weights at their type 7 quantiles $t$
            /// and $1 - t$ over every row, as `ipwtm(trunc = t)`; $t$ at
            /// most one half. It moves the weights, not the propensities.
            weight_truncation / get_weight_truncation: Probability, r "trunc";
        }
    }
}

impl MsmWeights {
    /// The weights from the person-period table `data`, the roles read from
    /// the columns the specification names and the designs built from its
    /// terms.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read, a null unless
    /// [`Missing::DropRows`] is set, a period that is not a whole number and
    /// rows not together by unit and in increasing period;
    /// [`Error::Linalg`] for a design that cannot be built;
    /// [`Error::Unsupported`] for frequency weights; [`Error::Invalid`] for
    /// case weights or resample counts that differ within a unit and
    /// truncation limits that are not $0 \lt \text{lower} \lt \text{upper} \lt 1$; and the errors of
    /// [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<PeriodWeights, FitError<PeriodWeights, Error>> {
        self.fit_counted(data, None)
    }

    fn fit_counted(
        &self,
        data: &Table<'_>,
        counts: Option<&[u32]>,
    ) -> core::result::Result<PeriodWeights, FitError<PeriodWeights, Error>> {
        let id = required("id", self.id.as_deref())?;
        let period = required("period", self.period.as_deref())?;
        let treatment = required("treatment", self.treatment.as_deref())?;
        let mut terms = vec![&self.denominator];
        terms.extend(self.numerator.as_ref());
        let read = columns(
            &[Some(id), Some(period), Some(treatment)],
            self.weights.as_ref(),
            &terms,
        );
        let kept = Kept::of(data, &read, self.missing, counts)?;
        let table = kept.table(data);
        let unit = Role::new("id", id)
            .code(table, CodeOrder::FirstSeen)
            .map_err(Error::from)?;
        let period = crate::bind::periods(table, period)?;
        let key = Panel::new(unit.codes().values(), &period).map_err(Error::from)?;
        let treatment = binary(table, "treatment", treatment)?;
        let denominator = design(
            table,
            &self.denominator,
            Intercept::Included,
            Model::Propensity,
        )?;
        let numerator = self
            .numerator
            .as_ref()
            .map(|t| design(table, t, Intercept::Included, Model::Propensity))
            .transpose()?;
        let weights = WeightRole::read(table, self.weights.as_ref(), kept.counts(counts))?;
        let unit_weights = weights
            .case_weights()?
            .map(|w| Ok::<_, Error>((per_unit("weights", w.as_slice(), &key)?, w.kind())))
            .transpose()?;
        let weight = unit_weights
            .as_ref()
            .map(|(values, kind)| match kind {
                WeightKind::Sampling => CaseWeights::sampling(values),
                _ => CaseWeights::new(values),
            })
            .transpose()
            .map_err(Error::from)?;
        let input = PeriodInput {
            key,
            treatment: treatment.values(),
            design: denominator.x(),
            numerator: numerator.as_ref().map(epistat_linalg::design::Design::x),
            weight,
        };
        let mut fit = self.fit_data(&input)?;
        fit.diagnostics = kept.record(fit.diagnostics);
        fit.rows = kept.rows().map(<[usize]>::to_vec);
        Ok(fit)
    }

    /// The weights from the person-period table `input`, the engine of
    /// [`fit`](Self::fit). The specification's roles and terms are not read.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a treatment or a design
    /// of another number of rows than the key, a design without columns or
    /// with a value that is not finite, and sample weights of another length
    /// than the number of units; [`Error::Invalid`] for a truncation above
    /// one half, a design without an intercept column in the rows of a
    /// model, a model whose rows lack treated or untreated units of positive
    /// weight (with the period's position among the periods for a model per
    /// period) and, for an absorbing treatment, an untreated row after a
    /// treated one; [`Error::Separation`] for a fitted probability
    /// numerically 0 or 1 in a row of a fit; [`Error::Aliased`] and
    /// [`Error::SearchFailed`] for a model with an aliased column or that
    /// does not converge.
    pub fn fit_data(
        &self,
        input: &PeriodInput<'_>,
    ) -> core::result::Result<PeriodWeights, FitError<PeriodWeights, Error>> {
        let truncation = self
            .weight_truncation
            .map(|t| {
                ProbabilityBounds::new(t, t.complement()).map_err(|_| {
                    Error::invalid("weight_truncation", "a quantile of at most one half")
                })
            })
            .transpose()?;
        let opts = PeriodOptions {
            models: self.models,
            history: self.history,
            truncation,
            policy: self.nuisance_policy,
        };
        let mut fit = period_weights(input, &opts)?;
        fit.diagnostics = Diagnostics::new(Acceptances::none().with_policy(self.nuisance_policy));
        fit.level = self.level;
        fit.spec = Some(self.clone());
        Ok(fit)
    }
}

impl Estimator for MsmWeights {
    type Fit = PeriodWeights;
    type Error = Error;

    fn fit(
        &self,
        data: &Table<'_>,
    ) -> core::result::Result<PeriodWeights, FitError<PeriodWeights, Error>> {
        Self::fit(self, data)
    }

    /// The weights with the resample counts multiplying the case weights;
    /// the counts are the same in each row of a unit, as a resample of the
    /// units gives them.
    fn fit_resampled(
        &self,
        data: &Table<'_>,
        counts: &[u32],
    ) -> core::result::Result<PeriodWeights, FitError<PeriodWeights, Error>> {
        self.fit_counted(data, Some(counts))
    }
}

impl PeriodWeights {
    /// The specification of the weights, `None` for weights through the
    /// engine alone.
    #[must_use]
    pub fn spec(&self) -> Option<&MsmWeights> {
        self.spec.as_ref()
    }

    /// The rows of the table the weights are of, when rows with a null were
    /// left out; `None` when every row was used.
    #[must_use]
    pub fn rows(&self) -> Option<&[usize]> {
        self.rows.as_deref()
    }
}

impl Fitted for PeriodWeights {
    type Error = Error;

    fn diagnostics(&self) -> &Diagnostics {
        &self.diagnostics
    }

    fn glance(&self) -> Glance {
        Glance::new(self.len(), self.len())
    }

    /// One row per row of the table: `period`, `treatment`, `weight`,
    /// `plain` and, with a numerator model, `stabilised`.
    fn to_table(&self) -> Table<'static> {
        let periods: Vec<i64> = self
            .period_of_row
            .iter()
            .map(|&p| self.periods[p])
            .collect();
        let mut table = Table::builder()
            .col("period", Col::from_vec(periods))
            .col("treatment", self.treatment.clone())
            .col("weight", Col::from_vec(self.weights.clone()))
            .col("plain", Col::from_vec(self.plain.clone()));
        if let Some(stabilised) = &self.stabilised {
            table = table.col("stabilised", Col::from_vec(stabilised.clone()));
        }
        table
            .build()
            .expect("the weight columns have one length and distinct names")
    }
}

impl core::fmt::Display for PeriodWeights {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(
            f,
            "Treatment weights over {} periods: {} rows of {} units",
            self.periods.len(),
            self.len(),
            self.n_units()
        )?;
        if let Some(q) = WeightQuantiles::new(&self.weights) {
            write!(
                f,
                "weights {:.4} to {:.4}, mean {:.4}",
                q.min, q.max, q.mean
            )?;
            match q.effective_sample_size {
                Some(ess) => writeln!(f, ", effective sample size {ess:.1}")?,
                None => writeln!(f)?,
            }
        }
        let lines = self.diagnostics.to_string();
        if !lines.is_empty() {
            write!(f, "{lines}")?;
        }
        Ok(())
    }
}

/// The rows of the person-period table a marginal structural model is
/// fitted on.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum OutcomeRows {
    /// Every row, an outcome per period.
    #[default]
    Every,
    /// The last row of each unit, an outcome at the end of follow-up.
    Last,
}

epistat_core::spec! {
    /// The marginal structural model fitted with [`MsmWeights`], as
    /// `glm_weightit` or `svyglm` with the weights: the outcome and clusters
    /// by name, the terms of the model, which hold the treatment history and
    /// the baseline covariates, and the family, with the variance of the
    /// stacked estimating equations of the treatment models and the outcome
    /// model.
    ///
    /// ```
    /// use epistat_causal::Family;
    /// use epistat_causal::msm::{MsmOutcome, MsmWeights, OutcomeRows};
    /// use epistat_core::Table;
    /// use epistat_linalg::design::Terms;
    ///
    /// let (units, periods) = (80, 2);
    /// let n = units * periods;
    /// let unit: Vec<u32> = (0..n).map(|r| (r / periods) as u32).collect();
    /// let period: Vec<i64> = (0..n).map(|r| (r % periods) as i64).collect();
    /// let l: Vec<f64> = (0..n).map(|r| ((r * 7) % 11) as f64 / 10.0).collect();
    /// let a: Vec<bool> = (0..n).map(|r| (r * 13) % 10 < 3 + (r % 7) / 2).collect();
    /// let cumulative: Vec<f64> = (0..n)
    ///     .map(|r| f64::from(u8::from(a[r])) + if r % periods == 0 { 0.0 } else { f64::from(u8::from(a[r - 1])) })
    ///     .collect();
    /// let y: Vec<f64> = (0..n).map(|r| 0.5 * cumulative[r] + l[r] + ((r * 3) % 5) as f64 / 5.0).collect();
    /// let data = Table::builder()
    ///     .col("id", &unit).col("t", &period).col("a", &a)
    ///     .col("l", &l).col("cum_a", &cumulative).col("y", &y)
    ///     .build()?;
    /// let w = MsmWeights::new()
    ///     .id("id")
    ///     .period("t")
    ///     .treatment("a")
    ///     .denominator(Terms::new().numeric("l"))
    ///     .fit(&data)?;
    /// let fit = MsmOutcome::new(Family::Gaussian)
    ///     .outcome("y")
    ///     .terms(Terms::new().numeric("cum_a"))
    ///     .rows(OutcomeRows::Last)
    ///     .fit(&w, &data)?;
    /// assert_eq!(fit.names(), ["(Intercept)", "cum_a"]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct MsmOutcome {
        required {
            /// The family of the model, with its canonical link: Gaussian,
            /// binomial or Poisson.
            family / get_family: Family, r "family";
        }
        optional {
            /// The terms of the model: the treatment history, such as its
            /// cumulative sum, and the baseline covariates; the intercept is
            /// added.
            terms / get_terms: Terms as into = Terms::new(), r "formula";
            /// The rows the model is fitted on: every row by default, or the
            /// last row of each unit.
            rows / get_rows: OutcomeRows = OutcomeRows::Every, r _;
            /// What the variance takes into account: the estimation of the
            /// weights by default, or the weights taken as known.
            variance / get_variance: WeightVariance = WeightVariance::Estimated, r _;
            /// The order in which the cluster role numbers its labels.
            /// What a null in a column a role or term reads does: refused by
            /// default. [`Missing::DropRows`] is refused as well, because
            /// the weights are fitted to fixed rows: the rows to leave out
            /// are chosen when the weights are fitted.
            missing / get_missing: Missing = Missing::Error, r _;
            cluster_order / get_cluster_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the outcome: a number, or a bool or 0 and 1.
            outcome / get_outcome: String as into, r "formula";
            /// The column of the clusters of the units, the same in each row
            /// of a unit; every unit its own cluster when unset.
            cluster / get_cluster: String as into, r "cluster";
        }
    }
}

impl MsmOutcome {
    /// The model fitted with `weights` on `data`, the person-period table
    /// the weights were fitted from; the rows the weights left out are left
    /// out here too.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with [`Error::Input`] for a role not set, a
    /// column missing or of a kind its role cannot read, a null in a row of
    /// the model and a table of another number of rows than the weights';
    /// [`Error::Linalg`] for a design that cannot be built;
    /// [`Error::Invalid`] for clusters that differ within a unit; and the
    /// errors of [`fit_data`](Self::fit_data).
    pub fn fit(
        &self,
        weights: &PeriodWeights,
        data: &Table<'_>,
    ) -> core::result::Result<WeightedRegression, FitError<WeightedRegression, Error>> {
        if self.missing == Missing::DropRows {
            return Err(Error::Unsupported {
                what: "leaving rows out in the outcome model: the weights are fitted to fixed rows",
            }
            .into());
        }
        let selected;
        let table = match weights.rows() {
            Some(rows) => {
                selected = data.select_when_read(rows).map_err(Error::from)?;
                &selected
            }
            None => data,
        };
        epistat_core::check::same_length("table", weights.len(), table.n_rows())
            .map_err(Error::from)?;
        let rows = match self.rows {
            OutcomeRows::Every => None,
            OutcomeRows::Last => Some(weights.last_rows()),
        };
        let model_table;
        let at = match &rows {
            Some(rows) => {
                model_table = table.select_when_read(rows).map_err(Error::from)?;
                &model_table
            }
            None => table,
        };
        let outcome = outcome_column(at, required("outcome", self.outcome.as_deref())?)?;
        let design = design(at, &self.terms, Intercept::Included, Model::Outcome)?;
        let cluster = self
            .cluster
            .as_deref()
            .map(|name| -> Result<Vec<u32>> {
                let column = Role::new("cluster", name).code(table, self.cluster_order)?;
                let codes = column.codes().values();
                weights
                    .unit_start
                    .iter()
                    .enumerate()
                    .map(|(u, &start)| {
                        let end = weights
                            .unit_start
                            .get(u + 1)
                            .copied()
                            .unwrap_or(codes.len());
                        if codes[start..end].iter().any(|&c| c != codes[start]) {
                            return Err(Error::invalid(
                                "cluster",
                                "the cluster is the same in every row of a unit",
                            ));
                        }
                        Ok(codes[start])
                    })
                    .collect()
            })
            .transpose()?;
        let input = MsmInput {
            rows: rows.as_deref(),
            outcome: outcome.values(),
            design: design.x(),
            cluster: cluster.as_deref(),
        };
        let fit = self.fit_data(weights, &input)?;
        Ok(fit.with_coding(design.coding().clone()))
    }

    /// The model fitted with `weights` on the rows and design of `input`,
    /// the engine of [`fit`](Self::fit). The specification's roles and terms
    /// are not read, and the coefficients are named `x0, x1, ..` by
    /// position.
    ///
    /// # Errors
    ///
    /// [`FitError::Failed`] with the errors of
    /// [`PeriodWeights::weighted_glm`].
    pub fn fit_data(
        &self,
        weights: &PeriodWeights,
        input: &MsmInput<'_>,
    ) -> core::result::Result<WeightedRegression, FitError<WeightedRegression, Error>> {
        Ok(weights.weighted_glm(input, self.family, self.variance)?)
    }
}
