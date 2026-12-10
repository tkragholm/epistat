//! Wall time of the matching methods on a simulated register cohort, to be
//! set against MatchIt on the same data (`benches/matchit/matchit_bench.R`).
//!
//! One process times one method on one cohort size, so that
//! `/usr/bin/time -l` gives the peak memory of that run alone.
//! `benches/matchit/run.sh` is the driver. The environment sets the work:
//!
//! * `SCRATCH`: directory for the cohort file and the results. Nothing is
//!   written inside the repository.
//! * `N`: number of units, for example 100000.
//! * `METHOD`: `gen` writes the cohort file and stops. `load` reads the cohort
//!   into the matching's views and stops, which gives the memory of the data
//!   alone. Any other name is one of the methods below.
//! * `REPS`: timed repetitions, default 3. The median is reported.
//! * `OUT`: directory for the results, default `SCRATCH/out`.
//!
//! The cohort is simulated from a fixed seed by `gen` and written to
//! `SCRATCH/cohort_N.csv`. Every later run, in Rust and in R, reads that file,
//! so both sides match identical numbers. Each run writes `SCRATCH/out/rust_METHOD_N.csv`
//! with its pairs or subclasses and appends a line to `SCRATCH/out/rust_times.csv`.
//!
//! Only the matching is timed: for treatment-group matching one call of
//! [`treatment::match_groups`] on a [`TreatmentData`] built beforehand, which
//! fits the propensity score, computes the distances and selects. Reading the
//! file and building the views are not timed. `optimal_cal` matches on the
//! propensity score of `nn_ps`, fitted beforehand, with the caliper as a
//! constraint on that score, since optimal matching takes no caliper of its
//! own; its time leaves out the fit.

#[path = "../tests/common/trial_panel.rs"]
mod trial_panel;
use epistat_core::{Bootstrap, Day, Estimand, Seed};
use epistat_kernels::math;
use epistat_matching::abadie_imbens::{AbadieImbensData, AbadieImbensSpec, abadie_imbens};
use epistat_matching::effects::{
    BootstrapOptions, Clustering, EffectSpec, MatchedSample, OutcomeModel, UnitData, bootstrap,
    estimate_effects,
};
use epistat_matching::engine::{
    AgeLimitYears, BirthDateWindowDays, CbpsConfig, Cohort, CohortRow, CovariateEncodingConfig,
    DateCol, ElasticNetCvConfig, FineBalance, LogisticRegressionConfig, PropensityEstimator,
    PropensityLink, PropensityScoreConfig, RiskSetCohort, TreatmentData, TrialMatching,
    TrialOptions, match_trials, prepare_propensity_distance_config, trial_seed,
};
use epistat_matching::multigroup::{VectorMatchSpec, vector_match};
use epistat_matching::risk_set::{self, AgeLimit, Pass, Ratio};
use epistat_matching::sensitivity::{
    MScore, WilcoxonDistribution, hodges_lehmann_bounds, m_statistic_bounds, matched_sets_from,
    wilcoxon_bounds,
};
use epistat_matching::treatment::{
    self, Bins, Cardinality, Cem, Covariates, Distance, Full, Genetic, Mahalanobis, Method,
    Nearest, Optimal, Options, Quick, Subclass, Tolerance,
};
use epistat_matching::{BalanceOptions, Caliper, Constraint, ControlReuse, Matched};
use std::fmt::Write as _;
use std::fs;
use std::io::{BufRead, Write as _};
use std::path::PathBuf;
use std::time::Instant;
use trial_panel::{PanelPeriod, PanelPerson, PanelRows};

const SEED: u64 = 20_261_121;
const COVARIATES: [&str; 5] = ["x1", "x2", "x3", "x4", "x5"];
/// Units per fine stratum `g`, small enough for optimal matching in R.
const FINE_STRATUM: usize = 400;
const CALIPER_STD: f64 = 0.2;
/// Raw caliper on the probability scale for optimal and full matching, which
/// MatchIt does not apply itself.
const CALIPER_RAW_DEFAULT: f64 = 0.2;
/// Periods of the sequential trial panel and days between their start dates.
const TRIAL_PERIODS: usize = 6;
const TRIAL_SPACING: u64 = 300;
/// Bootstrap replicates of the `effects_boot` method.
const BOOT_REPLICATES: usize = 100;

fn caliper_raw() -> f64 {
    std::env::var("CALIPER_RAW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(CALIPER_RAW_DEFAULT)
}

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform(), self.uniform());
        (-2.0 * math::ln(u)).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn scratch() -> PathBuf {
    PathBuf::from(
        std::env::var("SCRATCH").expect("SCRATCH names a directory outside the repository"),
    )
}

fn out_dir() -> PathBuf {
    std::env::var("OUT").map_or_else(|_| scratch().join("out"), PathBuf::from)
}

/// The cohort: a treated share of about 10 percent that depends on five
/// covariates, twenty coarse strata `s`, fine strata `g` of about 400 units,
/// and for risk-set matching a case time for 5 percent of the units and a
/// death time for 20 percent of the rest. Times are days from a common birth
/// date.
///
/// Four columns follow, drawn from a second stream so that the first eleven do
/// not depend on them: a family key `fam` shared by about four units, a
/// continuous outcome `y` that depends on the treatment and the covariates, a
/// three-level group `grp` that depends on the covariates, and `ctreat`, a
/// treatment that depends strongly on `x1` and `x2` so that balance binds in
/// cardinality matching.
fn generate(n: usize, path: &std::path::Path) {
    let mut rng = Rng(SEED ^ n as u64);
    let mut extra = Rng(SEED.rotate_left(17) ^ n as u64);
    let fine = (n / FINE_STRATUM).max(1) as u64;
    let families = (n / 4).max(1) as u64;
    let mut out = String::with_capacity(n * 100);
    out.push_str("id,treat,x1,x2,x3,x4,x5,s,g,t_case,t_death,fam,y,grp,ctreat\n");
    for i in 1..=n {
        let x1 = round3(rng.normal());
        let x2 = round3(rng.normal());
        let x3 = u8::from(rng.uniform() < 0.4);
        let x4 = round3(math::exp(0.5 * rng.normal()));
        let x5 = (rng.uniform() * 5.0).floor();
        let s = rng.next_u64() % 20;
        let g = rng.next_u64() % fine;
        let lp = -2.4 + 0.3 * x1 - 0.2 * x2 + 0.3 * f64::from(x3) + 0.15 * x4 + 0.08 * x5;
        let treat = u8::from(rng.uniform() < math::expit(lp));
        let case = rng.uniform() < 0.05;
        let t_case = if case {
            (100 + rng.next_u64() % 1900).to_string()
        } else {
            String::new()
        };
        let death = !case && rng.uniform() < 0.2;
        let t_death = if death {
            (100 + rng.next_u64() % 2090).to_string()
        } else {
            String::new()
        };
        let fam = extra.next_u64() % families;
        let y = round3(
            1.0 + 0.5 * f64::from(treat) + 0.3 * x1 - 0.2 * x2
                + 0.1 * f64::from(x3)
                + extra.normal(),
        );
        let a = 0.5 * x1 + 0.3 * x2 + 0.5 * extra.normal();
        let grp = if a < -0.4 {
            0
        } else if a < 0.4 {
            1
        } else {
            2
        };
        let clp = -1.5 + 1.2 * x1 + 0.9 * x2;
        let ctreat = u8::from(extra.uniform() < math::expit(clp));
        writeln!(
            out,
            "{i},{treat},{x1},{x2},{x3},{x4},{x5},s{s},g{g},{t_case},{t_death},f{fam},{y},{grp},{ctreat}"
        )
        .expect("write to string");
    }
    fs::write(path, out).expect("write cohort");
}

struct Row {
    id: u64,
    treat: bool,
    ctreat: bool,
    x: [f64; 5],
    s: u16,
    g: u32,
    fam: u32,
    grp: u8,
    y: f64,
    t_case: Option<u32>,
    t_death: Option<u32>,
}

fn read_cohort(path: &std::path::Path) -> Vec<Row> {
    let file = fs::File::open(path).expect("open cohort");
    let mut lines = std::io::BufReader::with_capacity(1 << 20, file).lines();
    lines.next();
    let mut rows = Vec::new();
    for line in lines {
        let line = line.expect("read line");
        let f: Vec<&str> = line.split(',').collect();
        let num = |k: usize| f[k].parse::<f64>().expect("number");
        rows.push(Row {
            id: f[0].parse().expect("id"),
            treat: f[1] == "1",
            ctreat: f[14] == "1",
            x: [num(2), num(3), num(4), num(5), num(6)],
            s: f[7][1..].parse().expect("s"),
            g: f[8][1..].parse().expect("g"),
            fam: f[11][1..].parse().expect("fam"),
            grp: f[13].parse().expect("grp"),
            y: num(12),
            t_case: f[9].parse().ok(),
            t_death: f[10].parse().ok(),
        });
    }
    rows
}

fn origin() -> Day {
    Day::civil(2000, 1, 1).expect("valid date")
}

/// 2000-01-01, the common birth date, in days since 1970-01-01.
const ORIGIN_UNIX_DAYS: i64 = 10_957;

/// The cohort as the columns the views read: the five covariates as
/// numbers, the strata and the family as categories, and `x3` and `x5` once
/// more as categories for exact and coarsened exact matching.
struct Columns {
    number: Vec<u64>,
    ids: Vec<String>,
    treat: Vec<bool>,
    ctreat: Vec<bool>,
    x: [Vec<f64>; 5],
    s: Vec<String>,
    g: Vec<String>,
    fam: Vec<String>,
    x3: Vec<String>,
    x5: Vec<String>,
    y: Vec<f64>,
}

impl Columns {
    fn of(rows: &[Row]) -> Self {
        let x = std::array::from_fn(|k| rows.iter().map(|row| row.x[k]).collect());
        Self {
            number: rows.iter().map(|row| row.id).collect(),
            ids: rows.iter().map(|row| row.id.to_string()).collect(),
            treat: rows.iter().map(|row| row.treat).collect(),
            ctreat: rows.iter().map(|row| row.ctreat).collect(),
            x,
            s: rows.iter().map(|row| format!("s{}", row.s)).collect(),
            g: rows.iter().map(|row| format!("g{}", row.g)).collect(),
            fam: rows.iter().map(|row| format!("f{}", row.fam)).collect(),
            x3: rows.iter().map(|row| format!("{}", row.x[2])).collect(),
            x5: rows.iter().map(|row| format!("{}", row.x[4])).collect(),
            y: rows.iter().map(|row| row.y).collect(),
        }
    }

    /// The view of treatment-group matching, on the treatment that binds
    /// balance when `hard`, with one more numeric column when given.
    fn treatment_data(&self, hard: bool, extra: Option<(&str, &[f64])>) -> TreatmentData {
        let treated = if hard { &self.ctreat } else { &self.treat };
        let mut builder = TreatmentData::builder(&self.ids, treated);
        for (name, values) in COVARIATES.iter().zip(&self.x) {
            builder = builder.numeric(name, &values[..]);
        }
        builder = builder
            .categorical("s", &self.s)
            .categorical("g", &self.g)
            .categorical("fam", &self.fam)
            .categorical("x3_level", &self.x3)
            .categorical("x5_level", &self.x5);
        if let Some((name, values)) = extra {
            builder = builder.numeric(name, values);
        }
        builder.build().expect("treatment data")
    }
}

const STRATA: [&str; 5] = ["s", "g", "x3", "x5", "fam"];

fn stratum_value(row: &Row, key: &str) -> String {
    match key {
        "s" => format!("s{}", row.s),
        "g" => format!("g{}", row.g),
        "x3" => format!("{}", row.x[2]),
        "x5" => format!("{}", row.x[4]),
        _ => format!("f{}", row.fam),
    }
}

/// The units of `rows` as one columnar cohort of the engine, for the methods
/// that read records: the propensity fits, the sequential trials and vector
/// matching. With `dates`, the death and case dates too.
fn cohort_columns(rows: &[Row], dates: bool) -> Cohort {
    let mut builder = Cohort::builder(
        rows.iter().map(|row| row.id.to_string()),
        vec![origin(); rows.len()],
    );
    for (k, name) in COVARIATES.iter().enumerate() {
        let values: Vec<Option<f64>> = rows.iter().map(|row| Some(row.x[k])).collect();
        builder = builder.numeric_field_and_covariate(*name, values);
    }
    for key in STRATA {
        builder = builder.stratum(key, rows.iter().map(|row| Some(stratum_value(row, key))));
    }
    if dates {
        let day = |d: Option<u32>| {
            d.map(|d| {
                origin()
                    .checked_add_days(i64::from(d))
                    .expect("a day in range")
            })
        };
        builder = builder
            .death_date(rows.iter().map(|row| day(row.t_death)).collect())
            .event_date(rows.iter().map(|row| day(row.t_case)).collect());
    }
    builder.build().expect("valid cohort")
}

/// The two groups of a standard match as rows of `cohort`, which holds the
/// units of `rows` in order.
struct Groups<'a> {
    anchors: Vec<CohortRow<'a>>,
    candidates: Vec<CohortRow<'a>>,
}

fn groups<'a>(rows: &[Row], cohort: &'a Cohort) -> Groups<'a> {
    let (mut anchors, mut candidates) = (Vec::new(), Vec::new());
    for (row, unit) in rows.iter().zip(cohort.rows()) {
        if row.treat {
            anchors.push(unit);
        } else {
            candidates.push(unit);
        }
    }
    Groups {
        anchors,
        candidates,
    }
}

fn covariates() -> Covariates {
    Covariates::Named(COVARIATES.iter().map(|s| (*s).to_string()).collect())
}

fn named(columns: &[&str]) -> Covariates {
    Covariates::Named(columns.iter().map(|s| (*s).to_string()).collect())
}

/// The options of a method of treatment-group matching, or `None` for a
/// name that is not one.
fn options_for(method: &str) -> Option<Options> {
    // A seed is given only to the methods that draw.
    let base = Options {
        covariates: covariates(),
        ..Options::new(Estimand::Att)
    };
    let strata = || vec![Constraint::exact("s")];
    let nearest = Method::Nearest;
    let calipered = || Nearest::new().caliper(Caliper::Sd(CALIPER_STD));
    let mahalanobis = || Distance::Mahalanobis(Mahalanobis::default());
    let euclidean = || Distance::Euclidean { scaled: true };
    Some(match method {
        "nn_ps" => base,
        "nn_ps_cal" => Options {
            method: nearest(calipered()),
            ..base
        },
        "nn_strata" => Options {
            constraints: strata(),
            ..base
        },
        "nn_cal_strata" => Options {
            method: nearest(calipered()),
            constraints: strata(),
            ..base
        },
        "nn_1to3" => Options {
            method: nearest(Nearest::new().ratio(3)),
            ..base
        },
        "nn_ps_r4" => Options {
            method: nearest(Nearest::new().ratio(4)),
            ..base
        },
        "nn_strata_r4" => Options {
            method: nearest(Nearest::new().ratio(4)),
            constraints: strata(),
            ..base
        },
        "nn_replace" => Options {
            method: nearest(Nearest::new().replace(true)),
            ..base
        },
        "nn_mahal" => Options {
            distance: mahalanobis(),
            ..base
        },
        "nn_mahal_strata" => Options {
            distance: mahalanobis(),
            constraints: strata(),
            ..base
        },
        "nn_euclid" => Options {
            distance: euclidean(),
            ..base
        },
        "nn_euclid_strata" => Options {
            distance: euclidean(),
            constraints: strata(),
            ..base
        },
        "subclass" => Options {
            method: Method::Subclass(Subclass {
                n: 6,
                min_n: 1,
                reference: None,
            }),
            ..base
        },
        "exact" => Options {
            method: Method::Exact,
            distance: Distance::None,
            covariates: named(&["s", "x3_level", "x5_level"]),
            ..base
        },
        "cem" => Options {
            method: Method::Cem(Cem {
                cutpoints: vec![
                    ("x1".into(), Bins::Quantiles(5)),
                    ("x2".into(), Bins::Quantiles(5)),
                ],
                ..Cem::default()
            }),
            distance: Distance::None,
            covariates: named(&["x1", "x2", "x3_level", "x5_level"]),
            ..base
        },
        "quick" => Options {
            method: Method::Quick(Quick::default()),
            ..base
        },
        "optimal_cal" => Options {
            method: Method::Optimal(Optimal::default()),
            distance: Distance::Score {
                column: "ps".into(),
            },
            constraints: vec![
                Constraint::exact("g"),
                Constraint::within("ps", caliper_raw()),
            ],
            ..base
        },
        "full_cal" => Options {
            method: Method::Full(Full {
                caliper: Some(Caliper::Units(caliper_raw())),
                ..Full::default()
            }),
            constraints: vec![Constraint::exact("g")],
            ..base
        },
        "fine_balance" => Options {
            method: Method::Optimal(Optimal {
                fine_balance: Some(FineBalance::on_keys(["x5_level"])),
                ..Optimal::default()
            }),
            constraints: vec![Constraint::exact("g")],
            ..base
        },
        // Balance binds in the next two: the treatment depends on x1 and x2
        // so strongly that the controls the tolerance asks for are scarcer
        // than the treated units.
        "cardinality" | "profile" => Options {
            method: Method::Cardinality(Cardinality {
                ratio: (method == "cardinality").then_some(1.0),
                tols: vec![Tolerance::Sd(0.05)],
                ..Cardinality::default()
            }),
            distance: Distance::None,
            ..base
        },
        "genetic_eval" => Options {
            method: Method::Genetic(Genetic {
                population: 0,
                ..Genetic::default()
            }),
            ..base
        },
        "genetic_short" => Options {
            method: Method::Genetic(Genetic {
                population: 10,
                max_generations: 2,
                wait_generations: 1,
                hard_generation_limit: true,
                ..Genetic::default()
            }),
            seed: Some(Seed(7)),
            ..base
        },
        _ => return None,
    })
}

fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// What a method run leaves for the results file.
struct Timed {
    /// Wall seconds of each repetition.
    times: Vec<f64>,
    /// Number of units matched or kept, or the size of the result.
    matched: usize,
    /// Pairs as (anchor, control) ids, or unit and subclass, for comparison
    /// with R. Empty for methods R is not compared on.
    lines: Vec<(u64, u64)>,
    header: &'static str,
}

impl Timed {
    const fn bare(times: Vec<f64>, matched: usize) -> Self {
        Self {
            times,
            matched,
            lines: Vec::new(),
            header: "",
        }
    }
}

fn write_lines(path: &std::path::Path, header: &str, lines: &[(u64, u64)]) {
    let mut out = std::io::BufWriter::new(fs::File::create(path).expect("create output"));
    writeln!(out, "{header}").expect("write");
    for (a, b) in lines {
        writeln!(out, "{a},{b}").expect("write");
    }
}

/// The matched sets as (focal, control) ids, sorted, and their number.
fn pair_lines(matched: &Matched, number: &[u64]) -> (usize, Vec<(u64, u64)>) {
    let id = |row: u32| number[row as usize];
    let mut lines: Vec<(u64, u64)> = matched
        .sets()
        .flat_map(|set| {
            let focal = id(set.focal());
            set.controls().iter().map(move |&c| (focal, id(c)))
        })
        .collect();
    lines.sort_unstable();
    (matched.n_sets(), lines)
}

/// Each unit in a subclass as (id, subclass), sorted, and their number.
fn subclass_lines(matched: &Matched, number: &[u64]) -> (usize, Vec<(u64, u64)>) {
    let units = matched.unit_table();
    let mut lines: Vec<(u64, u64)> = units
        .row()
        .iter()
        .zip(units.set())
        .filter_map(|(&row, set)| set.map(|set| (number[row as usize], u64::from(set))))
        .collect();
    lines.sort_unstable();
    (lines.len(), lines)
}

/// Repetitions stop once the total passes this many seconds.
const REPS_BUDGET_SECS: f64 = 20.0;

fn time_reps<T>(reps: usize, mut f: impl FnMut() -> T) -> (Vec<f64>, T) {
    let mut times: Vec<f64> = Vec::new();
    let mut last = None;
    for _ in 0..reps {
        let start = Instant::now();
        let out = f();
        times.push(start.elapsed().as_secs_f64());
        last = Some(out);
        if times.iter().sum::<f64>() > REPS_BUDGET_SECS {
            break;
        }
    }
    (times, last.expect("one repetition"))
}

fn match_groups(method: &str, options: &Options, data: &TreatmentData) -> Matched {
    treatment::match_groups(data, options).unwrap_or_else(|e| panic!("{method}: {e}"))
}

/// The 1:1 nearest-neighbour match on the propensity score that balance,
/// effects and sensitivity read.
fn nearest_pairs(data: &TreatmentData) -> Matched {
    match_groups("nn_ps", &options_for("nn_ps").expect("options"), data)
}

fn run_standard(method: &str, columns: &Columns, reps: usize) -> Timed {
    let options = options_for(method).unwrap_or_else(|| panic!("unknown method {method}"));
    let hard = matches!(method, "cardinality" | "profile");
    let score: Option<Vec<f64>> = (method == "optimal_cal").then(|| {
        let first = nearest_pairs(&columns.treatment_data(false, None));
        first.distance().expect("a propensity score").to_vec()
    });
    let data = columns.treatment_data(hard, score.as_deref().map(|ps| ("ps", ps)));
    let (times, matched) = time_reps(reps, || match_groups(method, &options, &data));
    let (count, lines, header) = match options.method {
        Method::Nearest(_) | Method::Optimal(_) | Method::Genetic(_) => {
            let (count, lines) = pair_lines(&matched, &columns.number);
            (count, lines, "anchor,control")
        }
        Method::Cardinality(_) => (
            matched
                .unit_table()
                .weight()
                .iter()
                .filter(|&&w| w > 0.0)
                .count(),
            Vec::new(),
            "",
        ),
        _ => {
            let (count, lines) = subclass_lines(&matched, &columns.number);
            (count, lines, "id,subclass")
        }
    };
    Timed {
        times,
        matched: count,
        lines,
        header,
    }
}

fn run_risk_set(rows: &[Row], reps: usize, replace: bool) -> Timed {
    let columns = Columns::of(rows);
    let day = |d: Option<u32>| d.map(|d| ORIGIN_UNIX_DAYS + i64::from(d));
    let birth = vec![ORIGIN_UNIX_DAYS; rows.len()];
    let case: Vec<Option<i64>> = rows.iter().map(|row| day(row.t_case)).collect();
    let death: Vec<Option<i64>> = rows.iter().map(|row| day(row.t_death)).collect();
    let cohort = RiskSetCohort::builder(&columns.ids, DateCol::unix_days(&birth))
        .index_date(DateCol::unix_days(&case))
        .death_date(DateCol::unix_days(&death))
        .categorical("s", &columns.s)
        .build()
        .expect("a risk-set cohort");
    let options = risk_set::Options {
        passes: vec![Pass::new("s", ["s"])],
        // The cohort has no residence spells.
        resident: false,
        age_limit: Some(AgeLimit::civil_years(6)),
        control_reuse: if replace {
            ControlReuse::Replace
        } else {
            ControlReuse::Once
        },
        ..risk_set::Options::new(Seed(7), Ratio::up_to(1).expect("a ratio"))
    };
    let (times, matched) = time_reps(reps, || {
        risk_set::match_cases(&cohort, &options).unwrap_or_else(|e| panic!("risk set: {e}"))
    });
    let (count, lines) = pair_lines(&matched, &columns.number);
    Timed {
        times,
        matched: count,
        lines,
        header: "anchor,control",
    }
}

/// People observed in six periods; a person who starts treatment does so in
/// the period `g mod 6`, is eligible until then, and the outcome falls in the
/// period of the case date.
fn trial_panel<R>(
    rows: &[Row],
    mut record_of: impl FnMut(usize, &Row) -> R,
) -> Vec<PanelPerson<R>> {
    rows.iter()
        .enumerate()
        .map(|(i, row)| {
            let r = record_of(i, row);
            let start = (row.g as usize) % TRIAL_PERIODS;
            let event_period = row
                .t_case
                .map(|d| ((u64::from(d) - 1) / TRIAL_SPACING) as usize);
            let periods = (0..TRIAL_PERIODS)
                .map(|k| PanelPeriod {
                    period: i64::try_from(k).expect("small"),
                    date: origin()
                        .checked_add_days(
                            i64::try_from(TRIAL_SPACING * (k as u64 + 1)).expect("a day count"),
                        )
                        .expect("a day in range"),
                    eligible: !row.treat || k <= start,
                    treatment: Some(row.treat && k >= start),
                    event: event_period == Some(k),
                })
                .collect();
            PanelPerson { record: r, periods }
        })
        .collect()
}

/// The cohort's case dates are not read: the panel's periods set the trials.
fn run_trials(rows: &[Row], reps: usize) -> Timed {
    let columns = cohort_columns(rows, true);
    let people = trial_panel(rows, |i, _| columns.row(i).expect("row"));
    let panel_rows = PanelRows::of(&people);
    let panel = panel_rows.panel();
    let (times, outcome) = time_reps(reps, || {
        match_trials(
            &panel,
            &TrialOptions::default(),
            &TrialMatching::default(),
            |pool| {
                pool.job(trial_seed(Seed(7), pool.period()))
                    .with_birth_window(BirthDateWindowDays::new(36_500).expect("a window"))
                    .with_age_limit(AgeLimitYears::new(6).expect("an age"))
                    .with_exact_matches(["s"])
                    .with_alive_check()
                    .run()
            },
        )
        .unwrap_or_else(|e| panic!("trials: {e}"))
    });
    let pairs = outcome
        .trials()
        .iter()
        .map(|trial| trial.outcome().pairs().len())
        .sum();
    Timed::bare(times, pairs)
}

fn fit_config(link: PropensityLink, estimator: PropensityEstimator) -> PropensityScoreConfig {
    PropensityScoreConfig {
        encoding: CovariateEncodingConfig {
            covariate_keys: COVARIATES.iter().map(|s| (*s).to_string()).collect(),
            include_intercept: true,
            ..CovariateEncodingConfig::default()
        },
        estimator,
        logistic: LogisticRegressionConfig {
            link,
            ..LogisticRegressionConfig::default()
        },
        ..PropensityScoreConfig::default()
    }
}

fn run_fit(input: &Groups<'_>, reps: usize, config: &PropensityScoreConfig) -> Timed {
    let (times, prepared) = time_reps(reps, || {
        prepare_propensity_distance_config(&input.anchors, &input.candidates, config, None)
            .unwrap_or_else(|e| panic!("fit: {e}"))
    });
    Timed::bare(times, prepared.estimate.probabilities().len())
}

fn run_balance(columns: &Columns, reps: usize) -> (Timed, String) {
    let data = columns.treatment_data(false, None);
    let matched = nearest_pairs(&data);
    let (times, balance) = time_reps(reps, || {
        matched
            .balance_data(&data, &BalanceOptions::default())
            .expect("a balance table")
    });
    let mut smd = String::new();
    for row in balance.rows() {
        if !COVARIATES.contains(&row.term()) {
            continue;
        }
        writeln!(
            smd,
            "{},{},{},{},{}",
            row.term(),
            row.before().smd().unwrap_or(f64::NAN),
            row.after().smd().unwrap_or(f64::NAN),
            row.after().var_ratio().unwrap_or(f64::NAN),
            row.after().ecdf_mean().unwrap_or(f64::NAN)
        )
        .expect("write");
    }
    (Timed::bare(times, matched.n_sets()), smd)
}

/// The outcome of every unit, in row order, with x1 and x2 as covariates.
fn unit_data(columns: &Columns) -> UnitData {
    let n = u32::try_from(columns.ids.len()).expect("fewer than 2^32 units");
    let mut data =
        UnitData::new((0..n).collect(), columns.treat.clone(), columns.y.clone()).expect("units");
    for (name, values) in ["x1", "x2"].into_iter().zip(&columns.x) {
        data = data
            .with_covariate(name, values.clone())
            .expect("covariate");
    }
    data
}

fn run_effects(columns: &Columns, reps: usize, boot: bool) -> Timed {
    let data = columns.treatment_data(false, None);
    let matched = nearest_pairs(&data);
    let units = unit_data(columns);
    let mut spec = EffectSpec::new(OutcomeModel::Linear, Estimand::Att);
    spec.clustering = Clustering::Pair;
    let (times, rows) = time_reps(reps, || {
        let sample = MatchedSample::from_matched(&matched, &units).expect("sample");
        if boot {
            bootstrap(
                &sample,
                &spec,
                &BootstrapOptions::new(Bootstrap::new(BOOT_REPLICATES, Seed(11))),
            )
            .expect("bootstrap");
        } else {
            estimate_effects(&sample, &spec).expect("effects");
        }
        sample.len()
    });
    Timed::bare(times, rows)
}

fn run_abadie(columns: &Columns, reps: usize) -> Timed {
    let spec = AbadieImbensSpec {
        bias_adjust: true,
        var_calc: 2,
        ..AbadieImbensSpec::new()
    };
    let (times, estimate) = time_reps(reps, || {
        let units = AbadieImbensData::new(
            columns.treat.clone(),
            columns.y.clone(),
            vec![columns.x[0].clone(), columns.x[1].clone()],
        )
        .expect("data");
        abadie_imbens(&units, &spec).expect("estimate")
    });
    Timed::bare(times, estimate.units())
}

fn run_sensitivity(columns: &Columns, reps: usize, which: &str) -> Timed {
    let data = columns.treatment_data(false, None);
    let matched = nearest_pairs(&data);
    let gammas = [1.0, 1.5, 2.0, 2.5, 3.0];
    let (times, sets) = time_reps(reps, || {
        matched_sets_from(&matched, &columns.y).expect("sets")
    });
    if which == "sens_sets" {
        return Timed::bare(times, sets.len());
    }
    let (times, ()) = time_reps(reps, || match which {
        "sens_wilcoxon" => {
            wilcoxon_bounds(&sets, &gammas, WilcoxonDistribution::Normal).expect("bounds");
        }
        "sens_hl" => {
            hodges_lehmann_bounds(&sets, &gammas).expect("bounds");
        }
        _ => {
            m_statistic_bounds(&sets, &gammas, &MScore::default()).expect("bounds");
        }
    });
    Timed::bare(times, sets.len())
}

fn run_multigroup(rows: &[Row], reps: usize) -> Timed {
    let groups: Vec<usize> = rows.iter().map(|r| usize::from(r.grp)).collect();
    let cohort = cohort_columns(rows, false);
    let records: Vec<CohortRow<'_>> = cohort.rows().collect();
    let spec = VectorMatchSpec::new(0, 5);
    let (times, out) = time_reps(reps, || {
        vector_match(&records, &groups, 3, &spec).unwrap_or_else(|e| panic!("vector: {e}"))
    });
    Timed::bare(times, out.matched_focal().len())
}

fn run_method(m: &str, rows: &[Row], reps: usize) -> (Timed, Option<String>) {
    let fit = |config: PropensityScoreConfig| {
        let cohort = cohort_columns(rows, false);
        let input = groups(rows, &cohort);
        run_fit(&input, reps, &config)
    };
    let timed = match m {
        "riskset" | "riskset_replace" => run_risk_set(rows, reps, m == "riskset_replace"),
        "trials" => run_trials(rows, reps),
        "multigroup" => run_multigroup(rows, reps),
        "fit_logit" => fit(fit_config(
            PropensityLink::Logit,
            PropensityEstimator::GlmLogit,
        )),
        "fit_probit" => fit(fit_config(
            PropensityLink::Probit,
            PropensityEstimator::GlmLogit,
        )),
        "fit_enet_cv" => fit(fit_config(
            PropensityLink::Logit,
            PropensityEstimator::ElasticNetCv(ElasticNetCvConfig {
                mixing: 1.0,
                ..ElasticNetCvConfig::new(Seed(3))
            }),
        )),
        "fit_cbps" => fit(fit_config(
            PropensityLink::Logit,
            PropensityEstimator::Cbps(CbpsConfig::default()),
        )),
        _ => {
            let columns = Columns::of(rows);
            match m {
                "balance" => {
                    let (timed, table) = run_balance(&columns, reps);
                    return (timed, Some(table));
                }
                "effects" => run_effects(&columns, reps, false),
                "effects_boot" => run_effects(&columns, reps, true),
                "abadie" => run_abadie(&columns, reps),
                "sens_sets" | "sens_wilcoxon" | "sens_hl" | "sens_mscore" => {
                    run_sensitivity(&columns, reps, m)
                }
                name => run_standard(name, &columns, reps),
            }
        }
    };
    (timed, None)
}

fn main() {
    let n: usize = std::env::var("N")
        .ok()
        .and_then(|v| v.parse().ok())
        .expect("N");
    let method = std::env::var("METHOD").expect("METHOD");
    let reps: usize = std::env::var("REPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let dir = scratch();
    let out = out_dir();
    fs::create_dir_all(&out).expect("output directory");
    let cohort_path = dir.join(format!("cohort_{n}.csv"));
    if method == "gen" {
        generate(n, &cohort_path);
        return;
    }
    let rows = read_cohort(&cohort_path);
    let m = method.as_str();
    if m == "load" {
        let columns = Columns::of(&rows);
        drop(rows);
        let data = columns.treatment_data(false, None);
        let treated = data.treated().iter().filter(|&&t| t).count();
        println!("loaded {treated} treated, {} others", data.len() - treated);
        return;
    }
    let (result, balance_table) = run_method(m, &rows, reps);
    drop(rows);
    if let Some(table) = balance_table {
        fs::write(
            out.join(format!("rust_balance_{n}.csv")),
            format!("name,smd_pre,smd_post,var_ratio_post,ecdf_mean_post\n{table}"),
        )
        .expect("write");
    }
    if !result.header.is_empty() && n <= 1_000_000 {
        write_lines(
            &out.join(format!("rust_{method}_{n}.csv")),
            result.header,
            &result.lines,
        );
    }
    let mut times = result.times.clone();
    let med = median(&mut times);
    let min = times.first().copied().unwrap_or(f64::NAN);
    let line = format!(
        "{n},{method},{},{med:.4},{min:.4},{}\n",
        result.times.len(),
        result.matched
    );
    println!(
        "n {n} {method}: median {med:.3} s, min {min:.3} s over {} runs, matched {}",
        result.times.len(),
        result.matched
    );
    let mut file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(out.join("rust_times.csv"))
        .expect("times file");
    file.write_all(line.as_bytes()).expect("write times");
}
