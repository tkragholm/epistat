//! The log-rank test and the G-rho family for two or more groups, and the
//! one-sample test against expected survival, as `survival::survdiff`.
//!
//! # Method
//!
//! Take one stratum. At each distinct event time $t$ let $n$ be the number at
//! risk, $d$ the number of events and $n_j$ the number at risk in group $j$.
//! Under the hypothesis that the groups share one hazard, group $j$ expects
//! $d n_j / n$ of the events, and the counts of the groups, given $n$ and $d$,
//! are multivariate hypergeometric with covariance
//!
//! $$
//! \frac{d (n - d)}{n - 1} \Bigl( \frac{n_j \mathbf{1}(j = l)}{n} - \frac{n_j n_l}{n^2} \Bigr).
//! $$
//!
//! The G-rho weight $w(t) = S(t-)^\rho$ is the left-continuous Kaplan-Meier
//! estimate of the pooled stratum raised to $\rho$. Weighting the observed
//! count of each time by $w$, the expected count $w d n_j / n$ and the
//! covariance by $w^2$ gives, summed over the event times of every stratum,
//! the observed counts $O_j$, the expected counts $E_j$ and the variance
//! matrix $V$. $\rho = 0$ is the log-rank test, $\rho = 1$ is the Peto and Peto
//! modification of the Gehan-Wilcoxon test that Harrington and Fleming
//! describe \[3\]. Any finite $\rho$ is accepted.
//!
//! The statistic is
//!
//! $$
//! (O - E)^\top V^{-} (O - E),
//! $$
//!
//! chi-square distributed with the
//! rank of $V$ degrees of freedom. The groups' counts are tied together, since
//! $O - E$ and every row of $V$ sum to zero, so $V$ has rank at most one less
//! than the number of groups, and a generalised inverse is needed. $V$ is
//! symmetric and small, so it is diagonalised by cyclic Jacobi rotations, an
//! eigenvalue below the rank tolerance is treated as zero, and the statistic is
//! the sum over the other eigenvalues of $(u^\top (O - E))^2 / \lambda$ with $u$ the
//! eigenvector. This is the same number as `survdiff` gets by dropping the
//! first group and solving, because on the subspace where `O - E` lives the
//! generalised inverse is unique. A group that is never at risk when an event
//! occurs has a zero row and column in `V`, which `survdiff` drops by hand
//! and this drops by its zero eigenvalue.
//!
//! # Errors of the computed numbers
//!
//! $O_j$, $E_j$ and $V$ are sums over at most $m$ event times of terms that
//! are bounded by the expected count, so each carries a relative error of the
//! order $m (1 + \lvert\rho\rvert) \varepsilon$, the second factor from the powers of the product
//! of up to $m$ Kaplan-Meier factors. The variance is a sum of non-negative
//! terms with one subtraction per term. The null eigenvalue of $V$ is
//! computed as about $m \varepsilon$ times the largest. Jacobi's eigenvalues have an
//! absolute error of a small multiple of $k \varepsilon \lambda_{\max}$. The rank
//! tolerance is therefore $4 (m + k) \varepsilon \lambda_{\max}$, an eigenvalue below it
//! is zero, and the statistic has a relative error of order
//! $(m + k) \varepsilon \lambda_{\max} / \lambda_{\min}$ over the retained eigenvalues, the
//! condition number of $V$ on its range, with $\varepsilon$ the machine epsilon,
//! $k$ the number of groups and $\lambda$ the eigenvalues of $V$. The p-value follows through the
//! chi-square tail.
//!
//! # What survdiff supports
//!
//! Right-censored data only. A start column (counting-process data) and
//! several event codes (competing risks, multi-state) are refused, as
//! `survdiff` refuses them. `survdiff` has no case weights, so weights other
//! than 0 and 1 are refused here, and a row of weight 0 is left out.
//! Stratification is the stratum column of the data.
//!
//! # References
//!
//! 1. Mantel N. Evaluation of survival data and two new rank order
//!    statistics arising in its consideration. Cancer Chemother Rep
//!    1966;50(3):163-70.
//! 2. Peto R, Peto J. Asymptotically efficient rank invariant test
//!    procedures. J R Stat Soc Ser A 1972;135(2):185-207.
//! 3. Harrington DP, Fleming TR. A class of rank test procedures for
//!    censored survival data. Biometrika 1982;69(3):553-66.
//!    doi:10.1093/biomet/69.3.553
//! 4. Therneau TM, Grambsch PM. Modeling survival data: extending the Cox
//!    model. New York: Springer; 2000.

use core::fmt;

use rayon::prelude::*;

use epistat_core::role::Role;
use epistat_core::{CodeOrder, Covariance, InputError, Missing, NullDistribution, Table, Test};
use epistat_linalg::eigen::pinv_quadratic_form;
use epistat_stats::dist::chi_square::sf as chi_square_sf;

use crate::bind::{self, Kept, Roles};
use crate::check::check_lengths;
use crate::error::{Error, Result};
use crate::surv::{Surv, SurvData};
use crate::timefix::TimeFix;
use epistat_kernels::math;

/// Strata handled by one task. The partial sums of the variance matrix are
/// formed per block of this many strata and added in block order, so the
/// result does not depend on the number of threads.
const STRATA_PER_BLOCK: usize = 1024;

epistat_core::spec! {
    /// The test of equal hazards in two or more groups, R's
    /// `survdiff(Surv(time, status) ~ group + strata(s), rho = )`: the
    /// outcome, the groups under test and the strata by column name.
    ///
    /// [`test`](Self::test) reads the roles from a [`Table`] and gives a
    /// [`SurvdiffTest`] with the observed and expected events of each group
    /// and the chi-square test as a core [`Test`].
    /// [`one_sample`](Self::one_sample) tests the events against the
    /// survival a reference population implies, read from the column
    /// [`expected_survival`](Self::expected_survival). The `_data` forms
    /// take bound data.
    ///
    /// ```
    /// use epistat_core::Table;
    /// use epistat_survival::{Surv, Survdiff};
    ///
    /// let data = Table::builder()
    ///     .col("time", [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    ///     .col("status", [1, 0, 1, 1, 0, 1, 1, 1])
    ///     .col("arm", ["a", "b", "a", "b", "a", "b", "a", "b"])
    ///     .build()?;
    /// let logrank = Survdiff::new(Surv::right("time", "status"))
    ///     .groups("arm")
    ///     .test(&data)?;
    /// assert_eq!(logrank.groups(), ["a", "b"]);
    /// assert_eq!(logrank.test().df(), Some(1.0));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[derive(Clone, Debug, PartialEq)]
    pub struct Survdiff {
        required {
            /// The outcome: the exit time and the event status, right
            /// censored.
            surv / get_surv: Surv, r "formula";
        }
        optional {
            /// The exponent of the weight $S(t-)^\rho$: 0 is the log-rank
            /// test and 1 the Peto and Peto test. Any finite value.
            rho / get_rho: f64 = 0.0, r "rho";
            /// The rule that makes times equal when they differ by rounding
            /// error; `survival::aeqSurv`'s by default.
            timefix / get_timefix: TimeFix = TimeFix::default(), r "timefix";
            /// What a null in a column a role reads does.
            missing / get_missing: Missing = Missing::Error, r "na.action";
            /// The order in which the groups and strata number their labels.
            code_order / get_code_order: CodeOrder = CodeOrder::Natural, r _;
        }
        maybe {
            /// The column of the groups under test. Required by
            /// [`test`](Self::test).
            groups / get_groups: String as into, r "formula";
            /// The column of the strata of a stratified test, R's
            /// `strata()` term.
            strata / get_strata: String as into, r "formula";
            /// The event code to test, the rows with another code censored,
            /// as R's `Surv(time, status == cause)`. Required when the event
            /// column has several codes.
            cause / get_cause: u32, r _;
            /// The column of the survival to each row's time that a reference
            /// population implies, in `(0, 1]`, read by
            /// [`one_sample`](Self::one_sample); R's `offset()` term.
            expected_survival / get_expected_survival: String as into, r "offset";
        }
    }
}

impl Survdiff {
    fn roles(&self) -> Roles<'_> {
        Roles {
            surv: Some(self.get_surv()),
            cause: self.get_cause().copied(),
            strata: self.get_strata().map(String::as_str),
            order: *self.get_code_order(),
            ..Roles::default()
        }
    }

    /// The k-sample test of equal hazards on `data`, as `survival::survdiff`
    /// with groups and optionally strata. See the
    /// [module documentation](self) for the method.
    ///
    /// A grouping that is constant within every stratum is refused: there is
    /// nothing to compare, which happens when the groups were also given as
    /// the strata. No event in any stratum leaves the statistic, its degrees
    /// of freedom and the p-value `None`, and the counts are still reported.
    /// The result is the same on any number of threads.
    ///
    /// # Errors
    ///
    /// An input error for a role that is not set, a column that is missing,
    /// of the wrong kind or null, an entry column, a status with several
    /// codes and no cause, a grouping constant within every stratum, a
    /// `rho` that is not finite, or a tie rule that fails.
    pub fn test(&self, data: &Table<'_>) -> Result<SurvdiffTest> {
        let groups = self
            .get_groups()
            .ok_or(InputError::RoleNotSet { role: "groups" })?;
        let roles = self.roles();
        let mut columns = roles.columns();
        columns.push(groups);
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let coded = Role::new("groups", groups).code(table, *self.get_code_order())?;
        let strata = bound.strata();
        let group_label = |code: u32| {
            coded
                .label(code)
                .map_or_else(|| code.to_string(), |l| l.to_string())
        };
        let stratum_label = |code: u32| {
            strata
                .and_then(|s| s.label(code))
                .map_or_else(|| code.to_string(), |l| l.to_string())
        };
        test_codes(
            &bound.data()?,
            coded.codes().values(),
            self,
            &group_label,
            &stratum_label,
        )
    }

    /// The test on bound data, the engine of [`test`](Self::test). `groups`
    /// holds one code per row of `data`, rows of weight 0 included, any
    /// `u32` codes; the groups tested are the distinct codes among the rows
    /// used, labelled by their codes in ascending order. The strata are the
    /// stratum column of `data`. The specification's column names and cause
    /// are not read.
    ///
    /// # Errors
    ///
    /// An input error when `groups` is not as long as the data or constant
    /// within every stratum of the rows used, when the data have a start
    /// column or more than one event code, when a weight is neither 0 nor
    /// 1, when no row has weight 1, when `rho` is not finite, or when the tie
    /// rule fails.
    pub fn test_data(&self, data: &SurvData<'_>, groups: &[u32]) -> Result<SurvdiffTest> {
        let label = |code: u32| code.to_string();
        test_codes(data, groups, self, &label, &label)
    }

    /// The one-sample test of the observed events against the survival a
    /// reference population implies, as `survival::survdiff` with an
    /// offset, the survival read from
    /// [`expected_survival`](Self::expected_survival).
    ///
    /// The expected events are $\sum -\log S$, summed over the rows. For $\rho = 0$ the variance is
    /// the same sum, and for other $\rho$ it is
    /// $\sum (1 - S^{2\rho}) / (2\rho)$ with the observed-minus-expected
    /// $\sum \bigl(1/\rho - (1/\rho + \text{status}) S^\rho\bigr)$. The statistic is the square of
    /// that over the variance, on one degree of freedom. Groups and strata
    /// play no part.
    ///
    /// # Errors
    ///
    /// An input error as for [`test`](Self::test) where it applies, when
    /// the expected survival is not set or a value of it is outside
    /// `(0, 1]`, since a subject cannot have died under an expected
    /// survival of 0.
    pub fn one_sample(&self, data: &Table<'_>) -> Result<OneSample> {
        let expected = self.get_expected_survival().ok_or(InputError::RoleNotSet {
            role: "expected_survival",
        })?;
        let roles = Roles {
            strata: None,
            ..self.roles()
        };
        let mut columns = roles.columns();
        columns.push(expected);
        let kept = Kept::rows(data, &columns, *self.get_missing(), None)?;
        let table = kept.table(data);
        let bound = bind::bind(&roles, table, None)?;
        let survival = Role::new("expected_survival", expected).numeric(table)?;
        one_sample_values(&bound.data()?, survival.values(), self)
    }

    /// The one-sample test on bound data, the engine of
    /// [`one_sample`](Self::one_sample): `expected_survival` holds the
    /// reference survival of each row of `data`, rows of weight 0 included.
    ///
    /// # Errors
    ///
    /// As [`one_sample`](Self::one_sample), and when `expected_survival` is
    /// not as long as the data.
    pub fn one_sample_data(
        &self,
        data: &SurvData<'_>,
        expected_survival: &[f64],
    ) -> Result<OneSample> {
        one_sample_values(data, expected_survival, self)
    }
}

/// The k-sample test of [`Survdiff::test`]: the observed and expected events
/// of each group, their covariance, and the chi-square test. Matrices are
/// row-major.
///
/// It prints as `print.survdiff` does: per group the rows, the observed and
/// expected events, then the test.
#[derive(Debug, Clone, PartialEq)]
pub struct SurvdiffTest {
    groups: Vec<String>,
    n: Vec<usize>,
    observed: Vec<f64>,
    expected: Vec<f64>,
    covariance: Covariance,
    strata: Option<Vec<String>>,
    n_strata: usize,
    observed_by_stratum: Vec<f64>,
    expected_by_stratum: Vec<f64>,
    test: Test,
    n_event_times: usize,
    n_rows: usize,
    n_used: usize,
}

impl SurvdiffTest {
    /// The label of each group present among the rows used, in the order of
    /// their codes.
    #[must_use]
    pub fn groups(&self) -> &[String] {
        &self.groups
    }

    /// The number of rows used in each group.
    #[must_use]
    pub fn n(&self) -> &[usize] {
        &self.n
    }

    /// The weighted observed events of each group, over all strata.
    #[must_use]
    pub fn observed(&self) -> &[f64] {
        &self.observed
    }

    /// The weighted expected events of each group, over all strata.
    #[must_use]
    pub fn expected(&self) -> &[f64] {
        &self.expected
    }

    /// The variance matrix of the expected counts, groups by groups, summed
    /// over the strata.
    #[must_use]
    pub const fn covariance(&self) -> &Covariance {
        &self.covariance
    }

    /// The label of each stratum with rows used, or `None` without strata.
    #[must_use]
    pub fn strata(&self) -> Option<&[String]> {
        self.strata.as_deref()
    }

    /// The number of strata with rows used, 1 without strata.
    #[must_use]
    pub const fn n_strata(&self) -> usize {
        self.n_strata
    }

    /// Observed events per stratum and group, strata by groups.
    #[must_use]
    pub fn observed_by_stratum(&self) -> &[f64] {
        &self.observed_by_stratum
    }

    /// Expected events per stratum and group, strata by groups.
    #[must_use]
    pub fn expected_by_stratum(&self) -> &[f64] {
        &self.expected_by_stratum
    }

    /// The chi-square test: the statistic, its degrees of freedom (the rank
    /// of the variance matrix) and the p-value, each `None` when no stratum
    /// has an event.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The number of distinct event times summed over, counted within
    /// strata.
    #[must_use]
    pub const fn n_event_times(&self) -> usize {
        self.n_event_times
    }

    /// The number of rows of the data, including rows of weight 0.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows used.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

impl AsRef<Test> for SurvdiffTest {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for SurvdiffTest {
    /// One line per group with its rows, observed and expected events, then
    /// the test.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (g, label) in self.groups.iter().enumerate() {
            writeln!(
                f,
                "{label}: n {}, observed {}, expected {:.3}",
                self.n[g], self.observed[g], self.expected[g]
            )?;
        }
        write!(f, "{}", self.test)
    }
}

/// The one-sample test of [`Survdiff::one_sample`].
#[derive(Debug, Clone, PartialEq)]
pub struct OneSample {
    observed: f64,
    expected: f64,
    variance: f64,
    test: Test,
    n_rows: usize,
    n_used: usize,
}

impl OneSample {
    /// The observed events.
    #[must_use]
    pub const fn observed(&self) -> f64 {
        self.observed
    }

    /// The expected events, the sum of `-ln` of the expected survival.
    #[must_use]
    pub const fn expected(&self) -> f64 {
        self.expected
    }

    /// The variance of the observed minus the expected.
    #[must_use]
    pub const fn variance(&self) -> f64 {
        self.variance
    }

    /// The chi-square test on one degree of freedom; the statistic and
    /// p-value are `None` when the variance is 0.
    #[must_use]
    pub const fn test(&self) -> &Test {
        &self.test
    }

    /// The number of rows of the data, including rows of weight 0.
    #[must_use]
    pub const fn n_rows(&self) -> usize {
        self.n_rows
    }

    /// The number of rows used.
    #[must_use]
    pub const fn n_used(&self) -> usize {
        self.n_used
    }
}

impl AsRef<Test> for OneSample {
    fn as_ref(&self) -> &Test {
        &self.test
    }
}

impl fmt::Display for OneSample {
    /// The observed and expected events, then the test.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "observed {}, expected {:.3}",
            self.observed, self.expected
        )?;
        write!(f, "{}", self.test)
    }
}

fn test_codes(
    data: &SurvData<'_>,
    group: &[u32],
    opts: &Survdiff,
    group_label: &dyn Fn(u32) -> String,
    stratum_label: &dyn Fn(u32) -> String,
) -> Result<SurvdiffTest> {
    let data = prepare(data, opts)?;
    if group.is_empty() {
        return Err(Error::from(InputError::Empty { what: "group" }));
    }
    check_lengths(&[("time", data.n_rows()), ("group", group.len())])?;
    let surv = data.followup();
    let time = surv.stop();
    let status = surv.status();
    let rho = *opts.get_rho();

    let mut rows: Vec<u32> = data.used_rows().collect();
    let mut codes: Vec<u32> = rows.iter().map(|&r| group[r as usize]).collect();
    codes.sort_unstable();
    codes.dedup();
    let k = codes.len();
    let dense = |row: u32| -> u32 {
        // The code is among the codes by construction, and there are no more
        // codes than rows, which the data builder holds to `u32`.
        let level = codes
            .binary_search(&group[row as usize])
            .expect("every row's group is among the groups");
        u32::try_from(level).expect("fewer groups than rows")
    };

    let stratum = data.stratum();
    let stratum_of = |row: u32| stratum.map_or(0, |s| s[row as usize]);
    rows.par_sort_unstable_by(|&a, &b| {
        stratum_of(a)
            .cmp(&stratum_of(b))
            .then(time[a as usize].total_cmp(&time[b as usize]))
            .then(a.cmp(&b))
    });
    let grp: Vec<u32> = rows.par_iter().map(|&r| dense(r)).collect();
    let varies = (1..rows.len())
        .any(|i| stratum_of(rows[i]) == stratum_of(rows[i - 1]) && grp[i] != grp[i - 1]);
    if !varies {
        return Err(Error::not_applicable(
            "group: constant within every stratum, so the test compares nothing; the \
             groups under test go in `group`, and the stratum column holds only the strata \
             of a stratified test",
        ));
    }

    let mut n = vec![0_usize; k];
    for &g in &grp {
        n[g as usize] += 1;
    }

    // Strata with rows used, as ranges of the sorted rows.
    let mut ranges: Vec<(u32, usize, usize)> = Vec::new();
    let mut begin = 0;
    for i in 1..=rows.len() {
        if i == rows.len() || stratum_of(rows[i]) != stratum_of(rows[begin]) {
            ranges.push((stratum_of(rows[begin]), begin, i));
            begin = i;
        }
    }
    let n_strata = ranges.len();

    let blocks: Vec<Block> = ranges
        .par_chunks(STRATA_PER_BLOCK)
        .map(|chunk| {
            let mut block = Block {
                variance: vec![0.0; k * k],
                observed: vec![0.0; chunk.len() * k],
                expected: vec![0.0; chunk.len() * k],
                event_times: 0,
            };
            let mut risk = vec![0.0; k];
            for (s, &(_, from, to)) in chunk.iter().enumerate() {
                let o = &mut block.observed[s * k..(s + 1) * k];
                let e = &mut block.expected[s * k..(s + 1) * k];
                block.event_times += one_stratum(
                    &rows[from..to],
                    &grp[from..to],
                    time,
                    status,
                    rho,
                    &mut risk,
                    o,
                    e,
                    &mut block.variance,
                );
            }
            block
        })
        .collect();

    let mut variance = vec![0.0; k * k];
    let mut observed_by_stratum = Vec::with_capacity(n_strata * k);
    let mut expected_by_stratum = Vec::with_capacity(n_strata * k);
    let mut n_event_times = 0;
    for block in &blocks {
        for (v, b) in variance.iter_mut().zip(&block.variance) {
            *v += b;
        }
        observed_by_stratum.extend_from_slice(&block.observed);
        expected_by_stratum.extend_from_slice(&block.expected);
        n_event_times += block.event_times;
    }
    let mut observed = vec![0.0; k];
    let mut expected = vec![0.0; k];
    for s in 0..n_strata {
        for g in 0..k {
            observed[g] += observed_by_stratum[s * k + g];
            expected[g] += expected_by_stratum[s * k + g];
        }
    }

    let strata = data.stratum_levels().map(|levels| {
        ranges
            .iter()
            .map(|&(level, _, _)| stratum_label(levels.code(level as usize).unwrap_or(level)))
            .collect()
    });

    let difference: Vec<f64> = observed.iter().zip(&expected).map(|(o, e)| o - e).collect();
    let (statistic, rank) = quadratic_form(&variance, &difference, n_event_times);
    #[expect(clippy::cast_precision_loss, reason = "a rank is a few groups")]
    let df = (rank > 0).then_some(rank as f64);
    let p_value = statistic.and_then(|x| df.map(|df| chi_square_sf(x, df)));

    Ok(SurvdiffTest {
        groups: codes.iter().map(|&code| group_label(code)).collect(),
        n,
        observed,
        expected,
        covariance: crate::covariance::from_values(k, &variance)?,
        strata,
        n_strata: if data.stratum().is_some() {
            n_strata
        } else {
            1
        },
        observed_by_stratum,
        expected_by_stratum,
        test: Test::new(statistic, df, p_value, NullDistribution::ChiSquare),
        n_event_times,
        n_rows: data.n_rows(),
        n_used: data.n_used(),
    })
}

fn one_sample_values(
    data: &SurvData<'_>,
    expected_survival: &[f64],
    opts: &Survdiff,
) -> Result<OneSample> {
    let data = prepare(data, opts)?;
    if expected_survival.is_empty() {
        return Err(Error::from(InputError::Empty {
            what: "expected_survival",
        }));
    }
    check_lengths(&[
        ("time", data.n_rows()),
        ("expected_survival", expected_survival.len()),
    ])?;
    let status = data.followup().status();
    let rho = *opts.get_rho();
    let mut observed = 0.0;
    let mut expected = 0.0;
    let mut num = 0.0;
    let mut variance = 0.0;
    for row in data.used_rows() {
        let s = expected_survival[row as usize];
        if !(s > 0.0 && s <= 1.0) {
            if !s.is_finite() {
                return Err(Error::from(InputError::NotFinite {
                    what: "expected_survival",
                    row: row as usize,
                    column: None,
                }));
            }
            return Err(Error::value(
                "the expected survival must be a probability in (0, 1]",
            ));
        }
        let d = f64::from(status[row as usize]);
        observed += d;
        expected -= math::ln(s);
        if rho == 0.0 {
            variance -= math::ln(s);
        } else {
            num += 1.0 / rho - (1.0 / rho + d) * math::pow(s, rho);
            variance += (1.0 - math::pow(s, 2.0 * rho)) / (2.0 * rho);
        }
    }
    if rho == 0.0 {
        num = observed - variance;
    }
    let statistic = (variance > 0.0).then(|| num * num / variance);
    Ok(OneSample {
        observed,
        expected,
        variance,
        test: Test::chi_square(statistic, 1.0, statistic.map(|x| chi_square_sf(x, 1.0))),
        n_rows: data.n_rows(),
        n_used: data.n_used(),
    })
}

/// What the data must be for survdiff, and the rows it uses.
fn prepare<'a>(data: &SurvData<'a>, opts: &Survdiff) -> Result<SurvData<'a>> {
    let data = data.clone().with_timefix(*opts.get_timefix())?;
    let surv = data.followup();
    if surv.start().is_some() {
        return Err(Error::not_applicable(
            "survdiff is defined for right-censored data: leave the start column out",
        ));
    }
    if surv.n_codes() != 1 {
        return Err(Error::not_applicable(
            "survdiff is defined for one event type: n_codes must be 1",
        ));
    }
    if !opts.get_rho().is_finite() {
        return Err(Error::options("rho must be finite"));
    }
    #[expect(clippy::float_cmp, reason = "a weight of 0 or 1 is exact")]
    if data
        .weight()
        .is_some_and(|w| w.iter().any(|&w| w != 0.0 && w != 1.0))
    {
        return Err(Error::value(
            "survdiff has no case weights: a weight is 0, to leave the row out, or 1",
        ));
    }
    if data.n_used() == 0 {
        return Err(Error::no_information(
            "no row has weight 1, so there is nothing to test",
        ));
    }
    Ok(data)
}

/// The partial result of one block of strata.
struct Block {
    variance: Vec<f64>,
    observed: Vec<f64>,
    expected: Vec<f64>,
    event_times: usize,
}

/// One stratum, with its rows ordered by time. Adds to `observed`, `expected`
/// and `variance`, and returns the number of event times.
#[expect(clippy::too_many_arguments, reason = "the pieces of one pass")]
#[expect(clippy::float_cmp, reason = "tied times are equal after the tie rule")]
#[expect(
    clippy::cast_precision_loss,
    reason = "counts of rows are exact below 2^53"
)]
fn one_stratum(
    rows: &[u32],
    grp: &[u32],
    time: &[f64],
    status: &[i32],
    rho: f64,
    risk: &mut [f64],
    observed: &mut [f64],
    expected: &mut [f64],
    variance: &mut [f64],
) -> usize {
    let k = risk.len();
    risk.fill(0.0);
    for &g in grp {
        risk[g as usize] += 1.0;
    }
    let mut at_risk = rows.len() as f64;
    // The Kaplan-Meier estimate just before the current time, pooled over
    // the groups of the stratum.
    let mut km = 1.0_f64;
    let mut event_times = 0;
    let mut i = 0;
    while i < rows.len() {
        let t = time[rows[i] as usize];
        let mut j = i;
        let mut deaths = 0.0;
        while j < rows.len() && time[rows[j] as usize] == t {
            deaths += f64::from(status[rows[j] as usize]);
            j += 1;
        }
        if deaths > 0.0 {
            event_times += 1;
            let w = if rho == 0.0 { 1.0 } else { math::pow(km, rho) };
            for idx in i..j {
                if status[rows[idx] as usize] != 0 {
                    observed[grp[idx] as usize] += w;
                }
            }
            for g in 0..k {
                if risk[g] > 0.0 {
                    expected[g] += w * deaths * risk[g] / at_risk;
                }
            }
            if at_risk > 1.0 {
                let scale = w * w * deaths * (at_risk - deaths) / (at_risk * (at_risk - 1.0));
                for a in 0..k {
                    if risk[a] == 0.0 {
                        continue;
                    }
                    let term = scale * risk[a];
                    variance[a * k + a] += term;
                    for b in 0..k {
                        variance[a * k + b] -= term * risk[b] / at_risk;
                    }
                }
            }
        }
        if rho != 0.0 {
            km *= (at_risk - deaths) / at_risk;
        }
        for &g in &grp[i..j] {
            risk[g as usize] -= 1.0;
        }
        at_risk -= (j - i) as f64;
        i = j;
    }
    event_times
}

/// $d^\top V^{-} d$ for a symmetric non-negative $V$ of order $k$ by its
/// eigendecomposition, with the rank of `V`. The statistic is `None` for rank 0.
#[expect(clippy::cast_precision_loss, reason = "counts are far below 2^53")]
fn quadratic_form(v: &[f64], d: &[f64], event_times: usize) -> (Option<f64>, usize) {
    let k = d.len();
    let rank_tolerance = |largest: f64| 4.0 * (event_times + k) as f64 * f64::EPSILON * largest;
    match pinv_quadratic_form(v, d, rank_tolerance) {
        Some((statistic, rank)) => (Some(statistic), rank),
        None => (None, 0),
    }
}
