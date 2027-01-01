//! The methods, each on a table of the columns it reads.

use std::hash::{DefaultHasher, Hash, Hasher};

use epistat::causal::{Aipw, Ipw, Tmle};
use epistat::core::{Column, ColumnKind, StandardErrors};
use epistat::core::{EventStudy, Solver};
use epistat::did::att_gt::{BasePeriod, CellEstimator, Comparison};
use epistat::did::two_period::{TwoPeriod, TwoPeriodEstimator};
use epistat::did::{Aggregation, AttGt, FixedBaseline, Twfe, TwfeForm};
use epistat::epi::balance::BalanceTable;
use epistat::epi::standardisation::StandardisedExcess;
use epistat::frame::{Agg, Frame, Join, SortKey, col, len};
use epistat::glm::within::{Centre, Within};
use epistat::glm::{Correlation, Family, Gee, Glm, Link, NegBin, RiskRegression, RiskScale};
use epistat::honestdid::honest::{
    Grid, Restriction, RmBound, Sensitivity, SensitivityMethod, Target,
};
use epistat::inference::bootstrap::arms::{ArmContrast, Statistic, Windows};
use epistat::linalg::design::Terms;
use epistat::matching::risk_set::{Pass, Ratio, RiskSet};
use epistat::matching::treatment::Nearest;
use epistat::matching::{Constraint, MatchGroups};
use epistat::prelude::*;
use epistat::semicontinuous::contrast::CostContrast;
use epistat::semicontinuous::{Tweedie, TwoPart};
use epistat::survival::engine::SurvData;
use epistat::survival::engine::multistate::{MultistateOptions, bootstrap};
use epistat::survival::survdiff::Survdiff;
use epistat::survival::survfit::Survfit;
use epistat::survival::{AalenJohansen, ArmIncidence, Clogit, Cox, FineGray, Multistate, Surv};

use crate::data;

pub const NAMES: &[&str] = &[
    "km",
    "km_cluster",
    "logrank",
    "aj",
    "aj_se",
    "aj_cluster",
    "aj_boot",
    "cox",
    "cox_robust",
    "cox_strata",
    "cox_sets",
    "clogit",
    "finegray",
    "multistate",
    "multistate_boot",
    "logit",
    "logit_cluster",
    "poisson_cluster",
    "risk_ratio",
    "negbin",
    "gee",
    "within",
    "within_boot",
    "two_part",
    "cost_boot",
    "did_2x2",
    "did_2x2_or",
    "did_rcs",
    "did_baseline",
    "att_gt",
    "att_gt_rcs",
    "att_gt_cluster",
    "twfe",
    "arms_boot",
    "arms_boot_many",
    "quantile_boot",
    "standardised_boot",
    "balance",
    "risk_set",
    "nearest",
    "aipw",
    "ipw",
    "tmle",
    "join",
    "group_by",
    "sort",
    "filter",
    "logit_drop",
    "logit_drop_wide",
    "honest",
];

/// A method on its data: the bytes of its input, and a run that hashes the
/// result.
pub struct Job {
    pub input: usize,
    pub run: Box<dyn Fn() -> u64>,
}

fn hash(text: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

fn on(table: Table<'static>, run: impl Fn(&Table<'static>) -> u64 + 'static) -> Job {
    Job {
        input: data::bytes(&table),
        run: Box::new(move || run(&table)),
    }
}

/// The table of coefficients or curves of a fit, hashed.
macro_rules! tidy {
    ($fit:expr) => {{
        let fit = $fit.expect("a fit");
        values(&fit.to_table())
    }};
}

/// Every value of a table, hashed by its bits.
fn values(table: &Table<'_>) -> u64 {
    let mut hasher = DefaultHasher::new();
    for (name, column) in table.iter() {
        name.hash(&mut hasher);
        match column {
            Column::F64(v) => v.iter().for_each(|v| v.map(f64::to_bits).hash(&mut hasher)),
            Column::I32(v) => v.iter().for_each(|v| v.hash(&mut hasher)),
            Column::I64(v) => v.iter().for_each(|v| v.hash(&mut hasher)),
            Column::U32(v) => v.iter().for_each(|v| v.hash(&mut hasher)),
            Column::U64(v) => v.iter().for_each(|v| v.hash(&mut hasher)),
            Column::Bool(v) => v.iter().for_each(|v| v.hash(&mut hasher)),
            Column::Text(v) => v.iter().for_each(|v| v.hash(&mut hasher)),
            other => format!("{other:?}").hash(&mut hasher),
        }
    }
    hasher.finish()
}

const BOOT: Bootstrap = Bootstrap {
    replicates: 200,
    seed: Seed(7),
};

pub fn job(method: &str, n: usize) -> Job {
    match method {
        "did_2x2" | "did_2x2_or" | "did_baseline" | "att_gt" | "att_gt_rcs" | "att_gt_cluster"
        | "twfe" => {
            return panel(method, n);
        }
        "did_rcs" => {
            let fit = TwoPeriod::new()
                .estimator(TwoPeriodEstimator::DoublyRobust)
                .period("post")
                .treated("treated")
                .outcome("y")
                .terms(["x1", "x2", "x3"])
                .weights(Weights::prior("w"));
            return on(data::sections(n), move |t| tidy!(fit.fit(t)));
        }
        "multistate" => {
            let fit = Multistate::new(Surv::right("stop", "to").entry("start"), "id")
                .istate("from")
                .cluster("family");
            return on(data::stays(n), move |t| tidy!(fit.fit(t)));
        }
        "multistate_boot" => {
            let all = data::stays(n);
            return on(all, move |t| {
                let (stop, to) = (t.f64("stop").expect("stop"), t.i32("to").expect("to"));
                let codes = |name: &str| t.u32(name).expect("codes").values();
                let data = SurvData::builder(stop.values(), to.values())
                    .entry(t.f64("start").expect("start").values())
                    .id(codes("id"))
                    .istate(codes("from"))
                    .cluster(codes("family"))
                    .n_codes(3)
                    .build()
                    .expect("stays");
                let years: Vec<f64> = (1..=10).map(|y| f64::from(y) * 365.0).collect();
                let draws = bootstrap(&data, &years, &[], 0.0, BOOT, &MultistateOptions::default());
                hash(&format!("{:?}", draws.expect("draws")))
            });
        }
        "honest" => {
            // `n` is the number of periods after treatment.
            let (before, k) = (4, 4 + n);
            let at = |i: usize| i as f64;
            let b = (0..k).map(|i| {
                if i < before {
                    at(i) * 0.02
                } else {
                    0.4 + 0.1 * at(i - before)
                }
            });
            let v: Vec<f64> = (0..k * k)
                .map(|c| (c / k, c % k))
                .map(|(i, j)| {
                    if i == j {
                        0.02
                    } else {
                        0.004 / (1.0 + at(i.abs_diff(j)))
                    }
                })
                .collect();
            let periods = (0..k as i64)
                .map(|i| if i < 4 { i - 5 } else { i - 4 })
                .collect();
            let covariance = Covariance::from_values(k, &v).expect("a covariance");
            let study = EventStudy::new(b.collect(), covariance, periods, -1).expect("a study");
            let fit = Sensitivity::new(Restriction::RelativeMagnitude {
                mbar: Grid::Values(vec![0.5, 1.0]),
                bound: RmBound::ParallelTrends,
            })
            .solver(Solver::AcceptAlmostSolved)
            .method(SensitivityMethod::ConditionalLeastFavourable(Bootstrap {
                replicates: 1000,
                seed: Seed(7),
            }));
            let targets: Vec<Target> = (0..n as i64).map(Target::Period).collect();
            return Job {
                input: 8 * (k + k * k),
                run: Box::new(move || {
                    let fits = fit.fit_many(&study, &targets).expect("summaries");
                    hash(&format!(
                        "{:?}",
                        fits.iter().map(|f| f.rows().to_vec()).collect::<Vec<_>>()
                    ))
                }),
            };
        }
        "risk_set" => {
            let fit = RiskSet::new(Seed(7), Ratio::up_to(4).expect("a ratio"))
                .id("id")
                .birth_date("birth")
                .index_date("index")
                .emigration_date("out")
                .passes([
                    Pass::new("area", ["sex", "area"]),
                    Pass::new("anywhere", ["sex"]),
                ])
                .constraints([
                    Constraint::birth_window(30),
                    Constraint::within("parent", 5.0),
                ]);
            return on(data::cohort(n), move |t| {
                let matched = fit.fit(t).expect("a match");
                values(&matched.members(t).expect("members"))
            });
        }
        _ => {}
    }
    let p = data::people(n);
    macro_rules! table {
        ($($column:ident),*) => {
            Table::builder()$(.col(stringify!($column), p.$column))*.build().expect("a table")
        };
    }
    let surv = || Surv::right("day", "event");
    let terms = || ["exposed", "age", "x1", "x2"];
    match method {
        "km" => on(table!(day, event, exposed), move |t| {
            tidy!(Survfit::new(surv()).cause(1).strata("exposed").fit(t))
        }),
        "km_cluster" => on(table!(day, event, exposed, weight, family), move |t| {
            tidy!(
                Survfit::new(surv())
                    .cause(1)
                    .strata("exposed")
                    .weights(Weights::sampling("weight"))
                    .cluster("family")
                    .fit(t)
            )
        }),
        "logrank" => on(table!(day, event, exposed, stratum), move |t| {
            let test = Survdiff::new(surv())
                .cause(1)
                .groups("exposed")
                .strata("stratum")
                .test(t);
            hash(&format!("{:?}", test.expect("a test")))
        }),
        "aj" => on(table!(day, event, exposed, weight), move |t| {
            tidy!(
                AalenJohansen::new(surv())
                    .strata("exposed")
                    .weights(Weights::sampling("weight"))
                    .se(StandardErrors::None)
                    .fit(t)
            )
        }),
        "aj_se" => on(table!(day, event, exposed), move |t| {
            tidy!(AalenJohansen::new(surv()).strata("exposed").fit(t))
        }),
        "aj_cluster" => on(table!(day, event, exposed, weight, family), move |t| {
            tidy!(
                AalenJohansen::new(surv())
                    .strata("exposed")
                    .weights(Weights::sampling("weight"))
                    .cluster("family")
                    .fit(t)
            )
        }),
        "aj_boot" => on(table!(day, event, exposed, weight, family), move |t| {
            let fit = ArmIncidence::new(surv(), (1..=10).map(|y| f64::from(y) * 365.0))
                .treated("exposed")
                .weights(Weights::sampling("weight"))
                .cluster("family")
                .bootstrap(BOOT)
                .fit(t)
                .expect("a fit");
            hash(&format!("{:?}", fit.rows()))
        }),
        "cox" => on(table!(day, event, exposed, age, x1, x2), move |t| {
            tidy!(Cox::new(surv()).cause(1).terms(terms()).fit(t))
        }),
        "cox_robust" => on(table!(day, event, exposed, weight, family), move |t| {
            tidy!(
                Cox::new(surv())
                    .cause(1)
                    .terms(["exposed"])
                    .weights(Weights::prior("weight"))
                    .cluster("family")
                    .fit(t)
            )
        }),
        "cox_strata" => on(
            table!(day, event, exposed, age, x1, x2, weight, family, stratum),
            move |t| {
                tidy!(
                    Cox::new(surv())
                        .cause(1)
                        .terms(terms())
                        .weights(Weights::prior("weight"))
                        .strata("stratum")
                        .cluster("family")
                        .fit(t)
                )
            },
        ),
        "cox_sets" => on(table!(day, event, exposed, weight, family, set), move |t| {
            tidy!(
                Cox::new(surv())
                    .cause(1)
                    .terms(["exposed"])
                    .weights(Weights::prior("weight"))
                    .strata("set")
                    .cluster("family")
                    .fit(t)
            )
        }),
        "clogit" => on(table!(ill, exposed, x1, set), move |t| {
            tidy!(
                Clogit::new()
                    .outcome("ill")
                    .terms(["exposed", "x1"])
                    .strata("set")
                    .fit(t)
            )
        }),
        "finegray" => on(table!(day, event, exposed, weight, family), move |t| {
            tidy!(
                FineGray::new(surv(), 1)
                    .terms(["exposed"])
                    .weights(Weights::prior("weight"))
                    .cluster("family")
                    .fit(t)
            )
        }),
        "logit" => on(table!(ill, exposed, age, x1, x2, region), move |t| {
            tidy!(logit().fit(t))
        }),
        "logit_cluster" => on(
            table!(ill, exposed, age, x1, x2, region, weight, family),
            move |t| {
                tidy!(
                    logit()
                        .weights(Weights::prior("weight"))
                        .cluster("family")
                        .fit(t)
                )
            },
        ),
        "poisson_cluster" => on(
            table!(count, exposed, age, x1, x2, region, family),
            move |t| {
                tidy!(
                    Glm::new(Family::Poisson, Link::Log)
                        .outcome("count")
                        .terms(wide())
                        .cluster("family")
                        .fit(t)
                )
            },
        ),
        "risk_ratio" => on(
            table!(ill, exposed, age, x1, x2, region, family),
            move |t| {
                tidy!(
                    RiskRegression::new(RiskScale::Ratio)
                        .outcome("ill")
                        .terms(wide())
                        .cluster("family")
                        .fit(t)
                )
            },
        ),
        "negbin" => on(table!(cost, exposed, age, x1, x2), move |t| {
            tidy!(NegBin::new().outcome("cost").terms(terms()).fit(t))
        }),
        "gee" => on(table!(ill, exposed, age, x1, x2, family), move |t| {
            tidy!(
                Gee::new(Family::Binomial, Link::Logit, Correlation::Exchangeable)
                    .outcome("ill")
                    .terms(terms())
                    .cluster("family")
                    .fit(t)
            )
        }),
        "within" | "within_boot" => {
            let mut fit = Within::new(Centre::Groups, 6)
                .outcome("score")
                .terms(terms())
                .weights(Weights::prior("weight"))
                .cluster("family");
            if method == "within_boot" {
                fit = fit.bootstrap(BOOT);
            }
            on(
                table!(score, exposed, age, x1, x2, weight, family),
                move |t| hash(&format!("{:?}", fit.fit(t).expect("a fit").estimates())),
            )
        }
        "two_part" => on(table!(cost, exposed, age, x1, x2, weight), move |t| {
            tidy!(
                TwoPart::new()
                    .outcome("cost")
                    .terms(terms())
                    .weights(Weights::prior("weight"))
                    .fit(t)
            )
        }),
        "cost_boot" => on(
            table!(cost, exposed, sex, region, weight, family),
            move |t| {
                let fit = CostContrast::new(Tweedie::new(2.0))
                    .replicate_model(Tweedie::new(2.0))
                    .outcome("cost")
                    .treated("exposed")
                    .terms(Terms::new().factor("sex").factor("region"))
                    .weights(Weights::prior("weight"))
                    .cluster("family")
                    .bootstrap(BOOT);
                // The gamma model takes positive costs only.
                let t = t.filter_by(&col("cost").gt(0.0)).expect("rows");
                let fit = fit.fit(&t).expect("a fit");
                hash(&format!("{:?}{:?}", fit.difference(), fit.replicates()))
            },
        ),
        "arms_boot" => on(table!(ill, score, exposed, weight, family), move |t| {
            arms(&arm().outcomes(["ill", "score"]), t)
        }),
        "arms_boot_many" => on(
            table!(ill, score, exposed, weight, family, stratum),
            move |t| {
                arms(
                    &arm()
                        .outcomes(["ill", "score"])
                        .windows(Windows::levels("stratum")),
                    t,
                )
            },
        ),
        "quantile_boot" => on(table!(cost, exposed, weight, family), move |t| {
            arms(
                &arm()
                    .outcomes(["cost"])
                    .statistics([0.5, 0.9].map(Statistic::Quantile)),
                t,
            )
        }),
        "standardised_boot" => on(
            table!(ill, exposed, region, stratum, weight, family),
            move |t| {
                let t = t
                    .with_columns(&[col("region").cast(ColumnKind::Text)])
                    .expect("text");
                let fit = StandardisedExcess::new("ill", ["0", "1", "2", "3", "4"])
                    .treated("exposed")
                    .by("region")
                    .strata("stratum")
                    .weights(Weights::sampling("weight"))
                    .cluster("family")
                    .bootstrap(BOOT)
                    .fit(&t)
                    .expect("a fit");
                hash(&format!("{:?}", fit.all()))
            },
        ),
        "balance" => on(
            table!(exposed, age, x1, x2, sex, region, weight),
            move |t| {
                let balances = BalanceTable::new()
                    .treatment("exposed")
                    .terms(
                        Terms::new()
                            .numeric("age")
                            .numeric("x1")
                            .numeric("x2")
                            .factor("sex")
                            .factor("region"),
                    )
                    .weights(Weights::prior("weight"))
                    .apply(t)
                    .expect("balance");
                hash(&format!("{balances:?}"))
            },
        ),
        "nearest" => on(
            table!(exposed, age, x1, x2, sex)
                .with_column("id", (0..n as u32).collect::<Vec<_>>())
                .expect("ids"),
            move |t| {
                let matched = MatchGroups::new(Estimand::Att)
                    .id("id")
                    .treatment("exposed")
                    .terms(terms_of(&["age", "x1", "x2"]))
                    .constraints([Constraint::exact("sex")])
                    .method(Nearest::new().ratio(2))
                    .fit(t)
                    .expect("a match");
                values(&matched.members(t).expect("members"))
            },
        ),
        "aipw" => on(table!(ill, exposed, age, x1, x2, family), move |t| {
            tidy!(
                Aipw::new(Estimand::Ate, Family::Binomial)
                    .outcome("ill")
                    .treatment("exposed")
                    .terms(["age", "x1", "x2"])
                    .cluster("family")
                    .fit(t)
            )
        }),
        "ipw" => on(table!(ill, exposed, age, x1, x2, family), move |t| {
            tidy!(
                Ipw::new(Estimand::Ate)
                    .outcome("ill")
                    .treatment("exposed")
                    .terms(["age", "x1", "x2"])
                    .cluster("family")
                    .fit(t)
            )
        }),
        "tmle" => on(table!(ill, exposed, age, x1, x2, family), move |t| {
            tidy!(
                Tmle::new(Estimand::Ate, Family::Binomial)
                    .outcome("ill")
                    .treatment("exposed")
                    .terms(["age", "x1", "x2"])
                    .cluster("family")
                    .fit(t)
            )
        }),
        "join" => {
            // One row per person, joined to the rows of a shuffled table.
            let mut rng = data::Rng::new(5);
            let keys: Vec<u32> = (0..n).map(|_| rng.below(n as u64) as u32).collect();
            let right = Table::builder()
                .col("id", (0..n as u32).rev().collect::<Vec<_>>())
                .col("age", p.age)
                .col("sex", p.sex)
                .build()
                .expect("right");
            let left = Table::builder()
                .col("id", keys)
                .col("cost", p.cost)
                .build()
                .expect("left");
            Job {
                input: data::bytes(&left) + data::bytes(&right),
                run: Box::new(move || {
                    let out = left.join(&right, &Join::lookup(&["id"])).expect("a join");
                    sample(&out)
                }),
            }
        }
        "group_by" => on(table!(family, cost, weight, ill), move |t| {
            let out = t
                .group_by(
                    &["family"],
                    &[
                        col("cost").agg(Agg::Sum),
                        col("weight").agg(Agg::Max),
                        len().alias("rows"),
                    ],
                )
                .expect("groups");
            sample(&out)
        }),
        "sort" => on(table!(day, stratum, family, cost), move |t| {
            let out = t
                .sort(&["stratum", "day"].map(SortKey::asc))
                .expect("sorted");
            sample(&out)
        }),
        "filter" => on(table!(day, stratum, family, cost, exposed), move |t| {
            let out = t
                .filter_by(&col("exposed").or(col("day").gt(1000.0).and(col("cost").gt(0.0))))
                .expect("rows");
            sample(&out)
        }),
        "logit_drop" | "logit_drop_wide" => {
            // One age in a hundred is missing. The wide table has forty
            // columns that the model does not read.
            let age: Vec<Option<f64>> = p
                .age
                .iter()
                .enumerate()
                .map(|(i, &v)| (i % 100 != 7).then_some(v))
                .collect();
            let mut t = Table::builder()
                .col("ill", p.ill)
                .col("exposed", p.exposed)
                .col("age", age)
                .col("x1", p.x1)
                .col("x2", p.x2)
                .col("region", p.region)
                .build()
                .expect("a table");
            if method == "logit_drop_wide" {
                for j in 0..40 {
                    t = t
                        .with_column(format!("other{j}"), p.score.clone())
                        .expect("a column");
                }
            }
            on(t, move |t| {
                let missing = Missing::DropRows;
                tidy!(logit().missing(missing).fit(t))
            })
        }
        other => panic!("unknown method {other}"),
    }
}

/// A few values of a large table.
fn sample(table: &Table<'_>) -> u64 {
    let rows: Vec<usize> = (0..table.n_rows())
        .step_by(1 + table.n_rows() / 1000)
        .collect();
    values(&table.select(&rows).expect("rows"))
}

fn terms_of(names: &[&str]) -> Terms {
    names
        .iter()
        .fold(Terms::new(), |terms, name| terms.numeric(*name))
}

fn wide() -> Terms {
    terms_of(&["exposed", "age", "x1", "x2"]).factor("region")
}

fn logit() -> Glm {
    Glm::binomial(Link::Logit).outcome("ill").terms(wide())
}

fn arm() -> ArmContrast {
    ArmContrast::new()
        .treated("exposed")
        .weights(Weights::sampling("weight"))
        .cluster("family")
        .bootstrap(BOOT)
}

fn arms(spec: &ArmContrast, t: &Table<'_>) -> u64 {
    let fit = spec.fit(t).expect("a fit");
    hash(&format!("{:?}", fit.rows()))
}

fn panel(method: &str, n: usize) -> Job {
    let covariates = ["x1", "x2", "x3"];
    let all = data::panel(n);
    let of = |names: &[&str]| all.project(names).expect("columns");
    match method {
        "did_2x2" | "did_2x2_or" => {
            let estimator = if method == "did_2x2" {
                TwoPeriodEstimator::DoublyRobust
            } else {
                TwoPeriodEstimator::OutcomeRegression
            };
            let fit = TwoPeriod::new()
                .estimator(estimator)
                .id("unit")
                .period("period")
                .treated("treated")
                .outcome("y")
                .terms(covariates)
                .weights(Weights::prior("w"))
                .cluster("family");
            let rows = col("period").eq(2).or(col("period").eq(5));
            let t = of(&[
                "unit", "period", "treated", "y", "x1", "x2", "x3", "w", "family",
            ])
            .filter_by(&rows)
            .expect("two periods");
            on(t, move |t| tidy!(fit.fit(t)))
        }
        "did_baseline" => {
            let fit = FixedBaseline::new(-1)
                .id("unit")
                .event_time("since")
                .treated("treated")
                .outcome("y")
                .terms(covariates)
                .weights(Weights::prior("w"))
                .cluster("family");
            on(
                of(&[
                    "unit", "since", "treated", "y", "x1", "x2", "x3", "w", "family",
                ]),
                move |t| {
                    let fit = fit.fit(t).expect("a fit");
                    hash(&format!(
                        "{:?}",
                        fit.contrasts()
                            .iter()
                            .map(|c| &c.result)
                            .collect::<Vec<_>>()
                    ))
                },
            )
        }
        "twfe" => {
            let fit = Twfe::new()
                .form(TwfeForm::EventStudy {
                    reference: -1,
                    bins: None,
                })
                .id("unit")
                .period("period")
                .first_treated("first")
                .outcome("y");
            on(of(&["unit", "period", "first", "y"]), move |t| {
                tidy!(fit.fit(t))
            })
        }
        _ => {
            let mut fit = AttGt::new(Comparison::NeverTreated)
                .estimator(CellEstimator::DoublyRobust)
                .base_period(BasePeriod::Universal)
                .period("period")
                .first_treated("first")
                .outcome("y")
                .terms(covariates)
                .weights(Weights::sampling("w"));
            let mut names = vec!["period", "first", "y", "x1", "x2", "x3", "w"];
            if method != "att_gt_rcs" {
                fit = fit.id("unit");
                names.push("unit");
            }
            if method == "att_gt_cluster" {
                fit = fit.cluster("family");
                names.push("family");
            }
            on(of(&names), move |t| {
                let fit = fit.fit(t).expect("a fit");
                let event = fit.aggregate(&Aggregation::dynamic()).expect("aggregated");
                hash(&format!("{:?}", event.points()))
            })
        }
    }
}
