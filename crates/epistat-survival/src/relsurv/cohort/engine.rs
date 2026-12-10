//! The engine forms of [`cohort`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// Which expected survival of a cohort.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ExpectedMethod<'a> {
    /// Ederer I, the exact method of `survival::survexp(method = "ederer")`:
    /// the mean of the expected survival of every row, each followed to the
    /// time asked for whether or not it was followed that long.
    EdererI,
    /// Hakulinen, `survexp(method = "hakulinen")`: a row is in the cohort
    /// until its potential follow-up, the time it would have been followed to
    /// had it not died, such as the end of the study less the date of
    /// diagnosis. One value per row of the data.
    Hakulinen {
        /// The potential follow-up of each row, finite and not negative.
        potential: &'a [f64],
    },
    /// The conditional curve of Ederer II, `survexp(method =
    /// "conditional")`: the expected hazard is the mean over the rows at risk,
    /// with their observed follow-up and entry times.
    Conditional,
}

/// The expected survival of each stratum of a cohort at `times`.
///
/// `data` is the follow-up of the cohort with the status of the rows, in the
/// time scale of `expected`, and its strata give one curve each. The three
/// methods are those of `survival::survexp`, written for hazards that are
/// constant between the cuts of the rate table, so that they need no grid:
///
/// $$
/// \begin{aligned}
/// \text{Ederer I:} \quad & S(t) = \frac{1}{n} \sum_i S_i^{\ast}(t) \cr
/// \text{Hakulinen:} \quad & S(t) = \prod_k \frac{\sum_{c_i \ge u_k} S_i^{\ast}(u_k)}{\sum_{c_i \ge u_k} S_i^{\ast}(u_{k-1})} \cr
/// \text{conditional:} \quad & S(t) = \exp\left(-\sum_k \frac{1}{n_k} \sum_{i \text{ at risk in } (u_{k-1}, u_k]} \bigl(H_i^{\ast}(u_k) - H_i^{\ast}(u_{k-1})\bigr)\right)
/// \end{aligned}
/// $$
///
/// with $S_i^{\ast} = \exp(-H_i^{\ast})$ the expected survival of row $i$ from time 0,
/// $c_i$ its potential follow-up, and $u_0 = 0 < u_1 < \dots$ the distinct
/// potential follow-up times (Hakulinen) or entry and exit times
/// (conditional) together with the times asked for, up to $t$. Between two
/// such points the set of rows is fixed, and Hakulinen's hazard
/// $\sum_i S_i^{\ast} \lambda_i^{\ast} / \sum_i S_i^{\ast}$ integrates to the log of the ratio of the
/// sums, which is formed as
///
/// $$
/// \operatorname{log1p}\left(\frac{\sum_i S_i^{\ast}(a) \operatorname{expm1}\bigl(-(H_i^{\ast}(b) - H_i^{\ast}(a))\bigr)}{\sum_i S_i^{\ast}(a)}\right)
/// $$
///
/// so that a small step keeps its precision; the
/// conditional hazard, the mean of $\lambda_i^{\ast}$ over the rows at risk,
/// integrates to the mean of the increments. `survexp` forms the same
/// quantities on the grid of its `times`, weighting each row by the time it
/// spends in an interval, and gives these values when its times include
/// every point $u_k$, since every row in the set then spends the whole
/// interval in it. A row entering at $t$ is at risk after $t$, and one
/// leaving at $t$ is at risk at it. These are estimates of the expected
/// survival of the cohort given the rates, which are taken as known: no
/// variance is estimated.
///
/// Ederer I and Hakulinen follow rows beyond their observed follow-up, as
/// [`ExpectedHazard::cumulative`] does, so the table must cover that time or
/// have extended ends. They take no delayed entry.
///
/// # Scale
///
/// Ederer I walks each row once, in parallel blocks summed in order, and costs
/// $O(n (p + m))$ for $p$ pieces a row and $m$ times. The other two visit
/// every row in the set at every point $u_k$, serially, and are refused above
/// $3 \times 10^8$ such pairs; rounding the potential follow-up to whole days or months
/// reduces the points.
///
/// # Errors
///
/// An input error for expected hazards of another number of rows than the
/// data, weights other than 0 and 1, times that are not finite, not negative
/// and increasing, an entry before time 0, follow-up beyond what `expected`
/// covers, a potential follow-up of another length than the data or not
/// finite and not negative, delayed entry for Ederer I or Hakulinen, a row
/// whose walk to a time needed leaves the table, and work above the limit.
pub fn expected_survival(
    data: &SurvData<'_>,
    expected: &ExpectedHazard,
    times: &[f64],
    method: ExpectedMethod<'_>,
) -> Result<Vec<ExpectedCurve>> {
    refuse_non_finite(times, "times")?;
    if let Some(row) = times.iter().position(|t| *t < 0.0) {
        return Err(InputError::Domain {
            what: "times",
            value: times[row],
            domain: "[0, inf)",
            row: Some(row),
        }
        .into());
    }
    check_ascending(times, "times", true)?;
    let groups = rows_by_stratum(data, expected)?;
    let surv = data.followup();
    let (start, stop) = (surv.start(), surv.stop());
    if !matches!(method, ExpectedMethod::Conditional)
        && let Some(s) = start
        && let Some(i) = groups.iter().flatten().find(|&&i| s[i] > 0.0)
    {
        return Err(Error::not_applicable(format!(
            "row {i} has delayed entry, which Ederer I and Hakulinen do not take"
        )));
    }
    if let ExpectedMethod::Hakulinen { potential } = method {
        check::same_length("potential", data.n_rows(), potential.len())?;
        if let Some(i) = groups
            .iter()
            .flatten()
            .find(|&&i| !(potential[i].is_finite() && potential[i] >= 0.0))
        {
            return Err(Error::value(format!(
                "the potential follow-up of row {i} is not finite and not negative"
            )));
        }
    }
    groups
        .into_iter()
        .enumerate()
        .map(|(stratum, rows)| {
            let (survival, n) = match method {
                ExpectedMethod::EdererI => ederer_one(&rows, expected, times)?,
                ExpectedMethod::Hakulinen { potential } => {
                    let entry = |_: usize| 0.0;
                    let exit = |i: usize| potential[i];
                    sweep(&rows, expected, times, &entry, &exit, Weighting::Survival)?
                }
                ExpectedMethod::Conditional => {
                    let entry = |i: usize| start.map_or(0.0, |s| s[i]);
                    let exit = |i: usize| stop[i];
                    sweep(&rows, expected, times, &entry, &exit, Weighting::Equal)?
                }
            };
            Ok(ExpectedCurve {
                stratum: stratum_code(data, stratum),
                times: times.to_vec(),
                survival,
                n,
            })
        })
        .collect()
}
