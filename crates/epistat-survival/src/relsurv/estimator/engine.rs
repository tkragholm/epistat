//! The engine forms of [`estimator`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;

/// The settings of [`net_survival`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NetOptions {
    /// The estimator.
    pub method: NetMethod,
    /// The time points.
    pub grid: Grid,
    /// The confidence level of the limits.
    pub level: Level,
    /// The scale of the limits.
    pub transform: NetTransform,
}

/// Net survival by Ederer II or Pohar Perme, or relative survival by Ederer I
/// or Hakulinen, for each stratum of the data.
///
/// `data` is the follow-up with entry (`start`) and exit (`stop`) times in the
/// time scale of the reference hazards of `expected`, and status 1 for death
/// from any cause and 0 for censoring. The strata of the data, if any, give
/// one curve each.
///
/// # Errors
///
/// An input error for expected hazards of another number of rows than the
/// data, a status with more than one event code, weights other than 0 and 1,
/// a grid width that is not positive, an entry
/// before time 0, follow-up beyond what `expected` covers, a potential
/// follow-up missing for Hakulinen or given for another method, delayed entry
/// or a walk off the table for Ederer I and Hakulinen (see
/// [`expected_survival`](crate::engine::relsurv::expected_survival)), and, for
/// [`Grid::EventTimes`], data whose
/// exact evaluation would visit more than $3 \times 10^8$ pairs of a person at risk and a
/// time point.
pub fn net_survival(
    data: &SurvData<'_>,
    expected: &ExpectedHazard,
    opts: &NetOptions,
) -> Result<Vec<NetSurvival>> {
    check(data, expected, opts)?;
    let surv = data.followup();
    let (stop, status) = (surv.stop(), surv.status());
    let start = surv.start();
    let n_strata = data.n_strata().max(1);
    let mut groups: Vec<Vec<usize>> = vec![Vec::new(); n_strata];
    for row in data.used_rows() {
        let i = row as usize;
        if start.is_some_and(|s| s[i] < 0.0) {
            return Err(Error::value(format!("row {i} has a negative entry time")));
        }
        if expected.horizon(i) < stop[i] {
            return Err(Error::value(format!(
                "the expected hazard of row {i} ends at {} before its follow-up at {}",
                expected.horizon(i),
                stop[i]
            )));
        }
        let g = data.stratum().map_or(0, |s| s[i] as usize);
        groups[g].push(i);
    }
    let z = normal::quantile(opts.level.upper_probability());
    groups
        .into_iter()
        .enumerate()
        .map(|(stratum, rows)| {
            let raw = match (opts.method, opts.grid) {
                (NetMethod::EdererI | NetMethod::Hakulinen, grid) => {
                    relative(&rows, start, stop, status, expected, opts, grid)?
                }
                (method, Grid::EventTimes) => exact(&rows, start, stop, status, expected, method)?,
                (method, Grid::Width(w)) => {
                    interval(&rows, start, stop, status, expected, method, w)
                }
            };
            Ok(finish(stratum_code(data, stratum), raw, z, opts.transform))
        })
        .collect()
}
