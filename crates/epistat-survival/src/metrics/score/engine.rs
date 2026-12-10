//! The engine forms of [`score`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// How the censoring distribution is obtained, with the columns of the data
/// a model of it reads.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
#[expect(
    clippy::large_enum_variant,
    reason = "made once per call and passed by reference"
)]
pub enum ScoreCensoring<'a> {
    /// The Kaplan-Meier estimate of the censoring times, `cens.model = "km"`.
    #[default]
    KaplanMeier,
    /// Probabilities the caller computed from another model of the censoring
    /// times. The standard errors are the conservative ones.
    Supplied(SuppliedCensoring<'a>),
    /// A Cox model for the censoring times, fitted here, `cens.model = "cox"`.
    /// The standard errors include the estimation of the model unless
    /// [`ScoreOptions::conservative`] is set.
    Cox(CoxCensoring<'a>),
}

/// Censoring probabilities from a model of the caller's.
#[derive(Debug, Clone, Copy)]
pub struct SuppliedCensoring<'a> {
    /// $G_i(T_i-)$: the probability of being uncensored just before the row's
    /// own time, one value per row of the data, in the data's order.
    pub before_own_time: &'a [f64],
    /// $G_i(t_j)$: the probability of being uncensored at each evaluation
    /// time, one row per row of the data and one column per time.
    pub at_times: MatRef<'a, f64>,
}

/// The predictions of a Brier score with the scale they are on, so that the
/// scale is stated where the matrix is passed: survival probabilities from
/// `survfit` or `cox::survfit` are [`Predictions::event_free`], and
/// probabilities of the event are [`Predictions::risk`].
#[derive(Debug, Clone, Copy)]
pub struct Predictions<'a> {
    pub(crate) values: MatRef<'a, f64>,
    pub(crate) scale: Predicted,
}

/// What the metrics take besides the data, the predictions and the times.
#[derive(Debug, Clone)]
pub struct ScoreOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the data first. `Exact`: neither `Score` nor `timeROC`
    /// applies one.
    pub timefix: TimeFix,
    /// The event of interest, a code of the status. It may be left `None`
    /// only when the status has one event code; with several the choice is
    /// the caller's, where `Score` takes the first cause.
    pub cause: Option<u32>,
    /// Whether to compute the standard errors, `se.fit` of `Score`.
    pub se: StandardErrors,
    /// Whether the estimation of the censoring distribution enters the
    /// standard errors; [`CensoringUncertainty::Ignored`] is
    /// `conservative = TRUE` of `Score`.
    pub conservative: CensoringUncertainty,
    /// Whether to keep the influence function of every row, which an IPA
    /// standard error needs. Costs 8 bytes per row and time.
    pub influence: RowInfluence,
    /// Which rows are controls of the area, competing risks only.
    pub controls: ControlSet,
    /// How a row at exactly the evaluation time is counted, area only.
    pub horizon: HorizonRule,
}

/// The IPCW Brier score of the predictions at `times`.
///
/// `predicted` has one row per row of the data and one column per time. See
/// the module documentation for the definition, the weights and the standard
/// error.
///
/// # Errors
///
/// An input error when the data is interval-censored, has a start column, has
/// a weight other than 0 and 1, or has no row of positive weight; when `cause`
/// is outside the event codes; when `times` is empty, not strictly increasing,
/// not finite or after the last observed time; when `predicted` has another
/// shape than rows by times or a value outside $[0, 1]$; when
/// [`Predicted::EventFreeProbability`] is used with several event codes; or
/// when supplied censoring probabilities are not in $(0, 1]$.
pub fn brier(
    data: &SurvData<'_>,
    predictions: Predictions<'_>,
    times: &[f64],
    censoring: &ScoreCensoring<'_>,
    opts: &ScoreOptions,
) -> Result<ScoreBrier> {
    let predicted = predictions.values;
    let core = Core::new(data, censoring, opts, times)?;
    check_times(times, core.sorted.max_time)?;
    check_matrix("predicted", predicted, core.sorted.n_rows, times.len())?;
    let complement = match predictions.scale {
        Predicted::AbsoluteRisk => false,
        Predicted::EventFreeProbability => {
            if core.sorted.kind.contains(&Kind::Competing) || data.followup().n_codes() > 1 {
                return Err(Error::not_applicable(
                    "event-free probabilities are for data with one event code; with competing \
                     risks give the absolute risk of the cause",
                ));
            }
            true
        }
    };
    for j in 0..times.len() {
        for i in 0..predicted.nrows() {
            if !(0.0..=1.0).contains(&predicted[(i, j)]) {
                return Err(Error::value(format!(
                    "predicted: row {i}, column {j} is {}, which is not a probability",
                    predicted[(i, j)]
                )));
            }
        }
    }
    let columns: Vec<BrierColumn> = times
        .par_iter()
        .enumerate()
        .map(|(j, &t)| {
            let risk = |pos: usize| {
                let p = predicted[(core.sorted.row[pos] as usize, j)];
                if complement { 1.0 - p } else { p }
            };
            brier_column(&core, opts, j, t, &risk)
        })
        .collect::<Result<_>>()?;
    collect_score(&core, opts, times, &columns)
}

/// The Brier score of the null model, which predicts to everyone the marginal
/// risk of the cause: one minus the Kaplan-Meier estimate, or the
/// Aalen-Johansen cumulative incidence with a competing event. `Score`'s
/// `null.model`.
///
/// # Errors
///
/// As for [`brier`], except those about `predicted`.
pub fn null_brier(
    data: &SurvData<'_>,
    times: &[f64],
    censoring: &ScoreCensoring<'_>,
    opts: &ScoreOptions,
) -> Result<ScoreBrier> {
    let core = Core::new(data, censoring, opts, times)?;
    check_times(times, core.sorted.max_time)?;
    let marginal = marginal_risk(&core.sorted.time, &core.sorted.kind, times);
    let columns: Vec<BrierColumn> = times
        .par_iter()
        .enumerate()
        .map(|(j, &t)| brier_column(&core, opts, j, t, &|_| marginal[j]))
        .collect::<Result<_>>()?;
    collect_score(&core, opts, times, &columns)
}

/// The index of prediction accuracy, $1 - B / B_0$, of a model against the
/// null model, with the standard error of `Score` when both kept their
/// influence functions
/// ([`RowInfluence::Keep`](crate::concordance::RowInfluence::Keep)).
///
/// # Errors
///
/// An input error when the two scores are at different times, from data of
/// different numbers of rows, with a score or influence function that does
/// not have one value or column per time, or with influence functions of
/// other rows.
pub fn ipa(model: &ScoreBrier, null: &ScoreBrier) -> Result<Ipa> {
    if model.times != null.times || model.n_rows != null.n_rows || model.n_used != null.n_used {
        return Err(Error::fit(
            "the model and the null model must be scored on the same data and times",
        ));
    }
    for score in [model, null] {
        if score.brier.len() != score.times.len() {
            return Err(Error::fit("a score must have one value per time"));
        }
        if let Some(influence) = &score.influence
            && influence.n_columns() != score.times.len()
        {
            return Err(Error::fit(
                "the influence function of a score must have one column per time",
            ));
        }
    }
    let mut out = Ipa {
        times: model.times.clone(),
        ipa: Vec::new(),
        se: Vec::new(),
    };
    for j in 0..model.times.len() {
        let (b, b0) = (model.brier[j], null.brier[j]);
        if b0 <= 0.0 {
            out.ipa.push(None);
            out.se.push(None);
            continue;
        }
        out.ipa.push(Some(1.0 - b / b0));
        let se = match (&model.influence, &null.influence) {
            (Some(m), Some(z)) => {
                if m.keys() != z.keys() {
                    return Err(Error::fit(
                        "the model and the null model must have influence functions of the same rows",
                    ));
                }
                let combined: Vec<f64> = m
                    .column(j)
                    .iter()
                    .zip(z.column(j))
                    .map(|(&m, &z)| -m / b0 + b * z / (b0 * b0))
                    .collect();
                se_of(&combined, m.keys())?
            }
            _ => None,
        };
        out.se.push(se);
    }
    Ok(out)
}

/// The time-dependent area under the ROC curve of the markers at `times`.
///
/// `marker` has one row per row of the data and one column per time. A larger
/// value means a higher risk; any finite value is allowed. See the module
/// documentation for the cases, the controls, the weights and the standard
/// error.
///
/// # Errors
///
/// An input error as for [`brier`], except that a marker may be any finite
/// number.
pub fn auc(
    data: &SurvData<'_>,
    marker: MatRef<'_, f64>,
    times: &[f64],
    censoring: &ScoreCensoring<'_>,
    opts: &ScoreOptions,
) -> Result<Auc> {
    let core = Core::new(data, censoring, opts, times)?;
    check_times(times, core.sorted.max_time)?;
    check_matrix("marker", marker, core.sorted.n_rows, times.len())?;
    let columns: Vec<AucColumn> = times
        .par_iter()
        .enumerate()
        .map(|(j, &t)| {
            let m = |pos: usize| marker[(core.sorted.row[pos] as usize, j)];
            auc_column(&core, opts, j, t, &m)
        })
        .collect::<Result<_>>()?;
    let influence = (opts.influence == RowInfluence::Keep && opts.se.computed())
        .then(|| {
            let cols: Vec<Option<Vec<f64>>> = columns.iter().map(|c| c.influence.clone()).collect();
            core.influence(&cols)
        })
        .transpose()?;
    Ok(Auc {
        times: times.to_vec(),
        auc: columns.iter().map(|c| c.auc).collect(),
        se: columns.iter().map(|c| c.se).collect(),
        n_cases: columns.iter().map(|c| c.n_cases).collect(),
        n_survivors: columns.iter().map(|c| c.n_survivors).collect(),
        n_competing: columns.iter().map(|c| c.n_competing).collect(),
        influence,
        n_rows: core.sorted.n_rows,
        n_used: core.n,
    })
}
