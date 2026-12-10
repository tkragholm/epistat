//! The engine forms of [`stratum_weights`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// What [`stratum_weight_bootstrap`] does besides the data and the
/// replicates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StratumWeightOptions {
    /// The decimals each term of the stratum sums $N_E(s)$ and $N_C(s)$ is
    /// rounded to before the terms are added exactly, at most 22.
    pub places: u32,
    /// How near-equal times are treated. The default is `survival`'s rule,
    /// see [`TimeFix`].
    pub timefix: TimeFix,
}

/// Bootstrap the risk difference of `cause` between the arms with the
/// design weights fixed and with the stratum weights recomputed in each
/// replicate.
///
/// The clusters are the cluster column of `data`, which is required, as
/// recoded by [`SurvData`]: $G$ is the number of distinct clusters. The
/// baseline weight of a row is the weight of `data`, 1 without one. The arm
/// of each row is `exposed`, `true` for the exposed arm, and its stratum is
/// `stratum`, any codes. Replicate `r` draws the cluster weights from
/// `replicate_seed(bootstrap.seed, r)`. The event is status `cause` and every
/// other nonzero status is a competing event. `ages` may come in any order.
///
/// # Algorithm
///
/// A row $i$ is a person with a cluster $f$, such as a family, a stratum $s$, an
/// arm and a baseline weight $b_i$. Replicate $r$ draws a weight $u_f$ for
/// every cluster with `epistat_rng::dirichlet_weights(G, seed_r)`, $G$
/// independent $\mathrm{Exp}(1)$ variates scaled to sum to $G$ \[1\], and estimates the
/// cumulative incidence of one cause in each arm twice:
///
/// - with the weights fixed: row $i$ weighs $u_f b_i$;
/// - with the weights recomputed: let $N_E(s)$ and $N_C(s)$ be the sums of
///   $u_f$ over the exposed and over the comparator rows of stratum $s$.
///   An exposed row weighs $u_f$ and a comparator row
///   $u_f N_E(s) / N_C(s)$, or 0 when $N_C(s)$ is 0. These are the stratification weights of the
///   effect in the exposed \[2\], formed again from each replicate's draw, so
///   that the interval reflects that the weights are estimated \[3\].
///
/// The risk difference at an age is the exposed arm's cumulative incidence
/// minus the comparator arm's, $F_E(t) - F_C(t)$, each the Aalen-Johansen
/// estimate under the row weights above. The draws are the bootstrap
/// distribution of that difference, and its variance is estimated by their
/// sample variance.
///
/// $N_E(s)$ and $N_C(s)$ are exact sums: each term is rounded to `places`
/// decimals and the terms are added in fixed point, with
/// `epistat_stats::sum::decimal::FixedPoint`, so they do not depend on the
/// order of the rows.
///
/// The curves are those of [`AalenJohansen::fit_data`](crate::AalenJohansen::fit_data) with one group per
/// arm, in the same operations in the same order: the tie rule is applied to
/// the times of every row first, rows of one time are added in input order,
/// the weight of an event of any cause is the sum of each cause's weight in
/// ascending order of the causes, and the weight at risk is a reverse
/// cumulative sum. A row of weight 0 adds 0 to every sum, which changes no
/// value. The order of the rows by time, the blocks of equal time and the
/// causes do not depend on the weights and are found once.
///
/// The value at an age is that of the last distinct exit time of the arm at
/// or before the age, and 0 before the first.
///
/// # Determinism
///
/// Replicates run in parallel and each depends on its own seed alone, so the
/// result does not depend on the number of threads.
///
/// # References
///
/// 1. Rubin DB. The Bayesian bootstrap. Ann Stat. 1981;9(1):130-4.
/// 2. Desai RJ, Rothman KJ, Bateman BT, Hernandez-Diaz S, Huybrechts KF. A
///    propensity-score-based fine stratification approach for confounding
///    adjustment when exposure is infrequent. Epidemiology.
///    2017;28(2):249-57.
/// 3. Austin PC. Variance estimation when using inverse probability of
///    treatment weighting (IPTW) with survival analysis. Stat Med.
///    2016;35(30):5642-55.
///
/// # Errors
///
/// An input error when `data` has no cluster column or has a start column,
/// `exposed` or `stratum` does not have one value per row, `cause` is outside
/// `1..=n_codes`, an arm has no rows, the tie rule fails, `opts.places` is
/// above 22, or a cluster weight is too large for a sum of `Decimal(38,
/// places)`.
pub fn stratum_weight_bootstrap(
    data: &SurvData<'_>,
    exposed: &[bool],
    stratum: &[u32],
    ages: &[f64],
    cause: u32,
    bootstrap: Bootstrap,
    opts: &StratumWeightOptions,
) -> Result<StratumWeightDraws> {
    let data = data.clone().with_timefix(opts.timefix)?;
    let code = i32::try_from(data.cause(cause)?.code())
        .map_err(|_| Error::out_of_range("the cause must fit an i32 status"))?;
    let surv = data.followup();
    if surv.start().is_some() {
        return Err(Error::not_applicable(
            "the bootstrap takes no start times, everyone is at risk from a common origin",
        ));
    }
    let Some(cluster) = data.cluster() else {
        return Err(Error::missing("the bootstrap needs a cluster column"));
    };
    let n = data.n_rows();
    check_lengths(&[
        ("stop", n),
        ("exposed", exposed.len()),
        ("stratum", stratum.len()),
    ])?;
    let fixed_point = FixedPoint::new(opts.places)?;
    let baseline = data
        .weight()
        .map_or_else(|| Cow::Owned(vec![1.0; n]), Cow::Borrowed);
    let time = surv.stop();
    let status = surv.status();

    #[expect(
        clippy::cast_possible_truncation,
        reason = "SurvData refuses more rows than u32::MAX"
    )]
    let in_arm = |wanted: bool| -> Vec<u32> {
        (0..n as u32)
            .filter(|&i| exposed[i as usize] == wanted)
            .collect()
    };
    let (exposed_arm, comparator_arm) = (
        Arm::build(in_arm(true), time),
        Arm::build(in_arm(false), time),
    );
    if exposed_arm.order.is_empty() || comparator_arm.order.is_empty() {
        return Err(Error::value("both arms need at least one row"));
    }
    let mut causes: Vec<i32> = status.iter().copied().filter(|&e| e != CENSORED).collect();
    causes.sort_unstable();
    causes.dedup();
    let n_replicates = bootstrap.replicates;
    let Ok(target) = causes.binary_search(&code) else {
        let undefined = vec![None; n_replicates * ages.len()];
        return Ok(StratumWeightDraws {
            fixed: undefined.clone(),
            recomputed: undefined,
        });
    };
    let cause_of = status
        .iter()
        .map(|&e| causes.binary_search(&e).unwrap_or(usize::MAX))
        .collect();
    let design = Design {
        rows: Rows {
            status,
            exposed,
            baseline: &baseline,
            stratum,
            cluster,
            n_strata: stratum.iter().copied().max().map_or(0, |m| m as usize + 1),
            n_clusters: data.n_clusters(),
        },
        exposed: exposed_arm,
        comparator: comparator_arm,
        cause_of,
        n_causes: causes.len(),
        target,
        ages,
        fixed_point,
    };

    let seed = bootstrap.seed;
    let per_replicate: Vec<(Vec<f64>, Vec<f64>)> = (0..n_replicates as u64)
        .into_par_iter()
        .map_init(Scratch::default, |scratch, replicate| {
            design.replicate(replicate_seed(seed, replicate), scratch)
        })
        .collect::<Result<_>>()?;
    let mut out = StratumWeightDraws::default();
    for (fixed, recomputed) in per_replicate {
        out.fixed.extend(fixed.into_iter().map(Some));
        out.recomputed.extend(recomputed.into_iter().map(Some));
    }
    Ok(out)
}
