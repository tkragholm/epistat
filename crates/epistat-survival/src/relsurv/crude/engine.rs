//! The engine forms of [`crude`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The crude probability of death from the disease and from other causes of
/// Cronin and Feuer, as `relsurv::cmp.rel`, for each stratum of the data.
///
/// Net survival describes a world in which the disease is the only cause of
/// death. The crude probabilities describe the cohort as it is: with `S` the
/// observed survival of Kaplan and Meier, $\lambda_P$ the mean reference hazard
/// of those at risk and $d\Lambda_E = dN / Y - \lambda_P \thinspace dt$ the excess hazard
/// of Ederer II,
///
/// $$
/// \begin{aligned}
/// F_E(t) &= \int_0^t S(u-) \thinspace d\Lambda_E(u) && \text{(the disease)} \cr
/// F_P(t) &= \int_0^t S(u-) \lambda_P(u) \thinspace du && \text{(other causes)}
/// \end{aligned}
/// $$
///
/// and $F_E + F_P = 1 - S$. Between two consecutive entry or exit times the
/// risk set is fixed and $S$ constant, so each integral over the interval is
/// $S$ times the mean of the increments $H_i^{\ast}(b) - H_i^{\ast}(a)$ over those at
/// risk, exactly; `cmp.rel` forms the same sums on a grid of days, which gives
/// these values whatever its step when entries fall on its grid. The
/// variances are those of `cmp.rel` (relsurv 2.3.3, `cmpfast.c`), with
/// $\sigma_k = d_k / n_k^2$ at the death times $t_k$:
///
/// $$
/// \begin{aligned}
/// \operatorname{Var} F_E(t_j) &= \sum_{k \le j} \sigma_k \bigl(S(t_k) - (F_E(t_j) - F_E(t_k))\bigr)^2 \cr
/// \operatorname{Var} F_P(t_j) &= \sum_{k \le j} \sigma_k \bigl(F_P(t_j) - F_P(t_k)\bigr)^2
/// \end{aligned}
/// $$
///
/// formed by recurrences over $j$ in terms whose signs do not cancel, so the
/// cost is linear in the number of times. The limits are normal, as in
/// `cmp.rel`. A row entering at $t$ is at risk after $t$.
///
/// # Errors
///
/// An input error for expected hazards of another number of rows than the
/// data, a status with more than one event code, weights other than 0 and 1,
/// an entry before time 0, follow-up beyond what
/// `expected` covers, or more than $3 \times 10^8$ pairs of a person at risk and a time
/// point.
pub fn crude_mortality(
    data: &SurvData<'_>,
    expected: &ExpectedHazard,
    level: Level,
) -> Result<Vec<CrudeMortality>> {
    if data.followup().n_codes() != 1 {
        return Err(Error::not_applicable(
            "the crude probabilities need a binary status of death from any cause",
        ));
    }
    let groups = rows_by_stratum(data, expected)?;
    let surv = data.followup();
    let (start, stop, status) = (surv.start(), surv.stop(), surv.status());
    let z = normal::quantile(level.upper_probability());
    groups
        .into_iter()
        .enumerate()
        .map(|(stratum, rows)| {
            one(
                stratum_code(data, stratum),
                &rows,
                start,
                stop,
                status,
                expected,
                z,
            )
        })
        .collect()
}
