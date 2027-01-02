//! [`CostContrast`] against the same quantities formed by hand from the
//! models' own fits and predictions.

use epistat_core::{
    Bootstrap, CaseWeights, Estimator, FitPolicy, Fitted, InputError, Seed, Table, Weights,
};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_semicontinuous::contrast::{
    ContrastDesign, ContrastReplicate, CostContrast, FittedModel, OutcomeModel,
};
use epistat_semicontinuous::engine::CostData;
use epistat_semicontinuous::two_part::{Regularisation, TwoPartWarmStart};
use epistat_semicontinuous::{CostVariance, Error, LogNormal, Tweedie, TwoPart};

/// Sets of one treated row and three untreated, with an indicator, a count
/// and a cost that is 0 in `zeros` of ten rows.
struct Cohort {
    x: Mat<f64>,
    treated: Vec<bool>,
    weight: Vec<f64>,
    set: Vec<u32>,
    cost: Vec<f64>,
}

fn uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1);
    (*state >> 40) as f64 / f64::from(1_u32 << 24)
}

fn cohort(sets: u32, columns: usize, zeros: f64) -> Cohort {
    let mut state = 11;
    let n = 4 * sets as usize;
    let draws: Vec<[f64; 4]> = (0..n)
        .map(|_| std::array::from_fn(|_| uniform(&mut state)))
        .collect();
    let covariate = |row: usize, j: usize| match j {
        0 => 1.0,
        1 => f64::from(u8::from(draws[row][0] < 0.4)),
        _ => (4.0 * draws[row][1]).floor(),
    };
    let treated: Vec<bool> = (0..n).map(|row| row % 4 == 0).collect();
    let cost = (0..n)
        .map(|row| {
            if draws[row][2] < zeros / 10.0 {
                return 0.0;
            }
            let mean = 100.0 * math::exp(0.4 * covariate(row, 1) + 0.2 * covariate(row, 2));
            let effect = if treated[row] { 1.5 } else { 1.0 };
            mean * effect * (0.2 - math::ln(draws[row][3].max(1e-6)))
        })
        .collect();
    Cohort {
        x: Mat::from_fn(n, columns, covariate),
        weight: (0..n)
            .map(|row| if treated[row] { 1.0 } else { 1.0 / 3.0 })
            .collect(),
        set: (0..sets).flat_map(|set| [set; 4]).collect(),
        treated,
        cost,
    }
}

impl Cohort {
    fn design(&self) -> ContrastDesign {
        let weights = CaseWeights::new(&self.weight).expect("weights");
        ContrastDesign::new(
            self.x.as_ref(),
            &self.treated,
            Some(weights),
            Some(&self.set),
        )
        .expect("a design")
    }

    fn arm(&self, treated: bool) -> (Mat<f64>, Vec<usize>) {
        let rows: Vec<usize> = (0..self.cost.len())
            .filter(|&row| self.treated[row] == treated)
            .collect();
        let x = Mat::from_fn(rows.len(), self.x.ncols(), |i, j| self.x[(rows[i], j)]);
        (x, rows)
    }

    /// The means of the replicate with seed `seed`, from `model`'s own fit
    /// under the weights that seed draws.
    fn by_hand(&self, model: &OutcomeModel, seed: Seed) -> Result<[f64; 2], Error> {
        let mut draws = Vec::new();
        let sets = self.cost.len() / 4;
        epistat_rng::dirichlet_weights(sets, seed, &mut draws);
        let weights = |rows: &[usize]| -> Vec<f64> {
            rows.iter()
                .map(|&row| self.weight[row] * draws[self.set[row] as usize])
                .collect()
        };
        let (x, rows) = self.arm(false);
        let cost: Vec<f64> = rows.iter().map(|&row| self.cost[row]).collect();
        let weight = weights(&rows);
        let data = CostData::builder(x.as_ref(), &cost)
            .weights(CaseWeights::new(&weight).expect("weights"))
            .build()
            .expect("data");
        let (x, rows) = self.arm(true);
        let weight = weights(&rows);
        let predicted = match model {
            OutcomeModel::Tweedie(model) => model
                .fit_data(&data)
                .map_err(epistat_core::FitError::into_error)?
                .predict_mean(x.as_ref(), Some(&weight)),
            OutcomeModel::TwoPart(model) => model
                .fit_data(&data)
                .map_err(epistat_core::FitError::into_error)?
                .predict_mean(x.as_ref(), Some(&weight)),
            OutcomeModel::LogNormal(model) => model
                .fit_data(&data)
                .map_err(epistat_core::FitError::into_error)?
                .predict_mean(x.as_ref(), Some(&weight)),
        };
        let total: f64 = weight.iter().sum();
        let observed: f64 = rows
            .iter()
            .zip(&weight)
            .map(|(&row, w)| w * self.cost[row])
            .sum();
        Ok([observed / total, predicted?])
    }
}

fn ridge() -> TwoPart {
    TwoPart::new().regularisation(Regularisation::Ridge { lambda: 1e-4 })
}

/// Tightly converged, so that fits from other starting values agree.
fn models() -> [OutcomeModel; 4] {
    [
        Tweedie::new(2.0).tolerance(1e-13).into(),
        ridge().tolerance(1e-13).into(),
        TwoPart::new().tolerance(1e-13).into(),
        LogNormal::new().into(),
    ]
}

fn zeros(model: &OutcomeModel) -> f64 {
    if matches!(model, OutcomeModel::TwoPart(_)) {
        3.0
    } else {
        0.0
    }
}

fn close(a: f64, b: f64, tolerance: f64) -> bool {
    ((a - b) / b).abs() < tolerance
}

/// The replicates of a small design, a design large enough for the compact
/// form and one without covariates are those of the model's own fit.
#[test]
fn every_replicate_is_the_fit_under_its_draws() {
    for (sets, columns) in [(150, 3), (200, 3), (1_700, 3), (150, 1), (1_700, 1)] {
        for model in models() {
            let data = cohort(sets, columns, zeros(&model));
            let bootstrap = Bootstrap::new(9, Seed(5));
            let fit = CostContrast::new(model.clone())
                .bootstrap(bootstrap)
                .fit_design(&data.design(), &data.cost)
                .expect("a contrast");
            assert_eq!(fit.replicates().len(), 9);
            for (r, replicate) in (0..).zip(fit.replicates()) {
                assert_eq!(replicate.seed, epistat_rng::replicate_seed(Seed(5), r));
                let means = replicate.means.expect("a fit");
                let hand = data.by_hand(&model, replicate.seed);
                let [treated, untreated] = hand.expect("a fit");
                assert!(
                    close(means.treated, treated, 1e-12),
                    "{sets} {columns} {model:?}"
                );
                assert!(
                    close(means.untreated, untreated, 1e-8),
                    "{sets} {columns} {model:?}"
                );
            }
        }
    }
}

/// Both forms leave out a column that repeats another or is constant among
/// the untreated.
#[test]
fn a_replicate_leaves_out_an_aliased_column() {
    for sets in [150, 200, 1_700] {
        let mut data = cohort(sets, 5, 0.0);
        for row in 0..data.cost.len() {
            data.x[(row, 3)] = data.x[(row, 1)];
            data.x[(row, 4)] = if data.treated[row] { 0.0 } else { 2.0 };
        }
        let model = OutcomeModel::from(Tweedie::new(2.0).tolerance(1e-13));
        let fit = CostContrast::new(model.clone())
            .bootstrap(Bootstrap::new(5, Seed(7)))
            .fit_design(&data.design(), &data.cost)
            .expect("a contrast");
        for replicate in fit.replicates() {
            let means = replicate.means.expect("a fit");
            let [_, untreated] = data.by_hand(&model, replicate.seed).expect("a fit");
            assert!(close(means.untreated, untreated, 1e-8), "{sets}");
        }
    }
}

/// The cost of a row from its position and its cost in the cohort.
type Cost = fn(usize, f64) -> f64;

/// Without covariates the replicates have a closed form, which leaves costs
/// that are all zero, all positive or but for one row to the model.
#[test]
fn a_replicate_of_nearly_one_kind_of_cost_is_the_fit_under_its_draws() {
    let cases: [(&str, Cost); 3] = [
        ("one positive cost", |row, _| f64::from(u8::from(row == 7))),
        ("no cost of zero", |_, cost| cost + 1.0),
        (
            "one cost of zero",
            |row, cost| {
                if row == 7 { 0.0 } else { cost + 1.0 }
            },
        ),
    ];
    let model = OutcomeModel::from(
        TwoPart::stable()
            .policy(FitPolicy::strict().accept_separation())
            .intercept_only_when_sparse(true),
    );
    for (case, cost) in cases {
        let mut data = cohort(60, 1, 2.0);
        for (row, value) in data.cost.iter_mut().enumerate() {
            *value = cost(row, *value);
        }
        let fit = CostContrast::new(model.clone())
            .bootstrap(Bootstrap::new(20, Seed(42)))
            .fit_design(&data.design(), &data.cost)
            .expect(case);
        for replicate in fit.replicates() {
            match (replicate.means, data.by_hand(&model, replicate.seed)) {
                (Some(means), Ok([_, untreated])) => {
                    assert!(close(means.untreated, untreated, 1e-6), "{case}");
                }
                (None, Err(error)) => {
                    let failure = replicate.failure.as_ref().expect("an error");
                    assert_eq!(failure.to_string(), error.to_string(), "{case}");
                }
                (means, hand) => panic!("{case}: {means:?} and {hand:?}"),
            }
        }
    }
}

#[test]
fn the_point_estimate_is_the_mean_of_the_treated_less_their_prediction() {
    let data = cohort(300, 3, 0.0);
    let model = Tweedie::new(2.0);
    let fit = CostContrast::new(model.clone())
        .fit_design(&data.design(), &data.cost)
        .expect("a contrast");
    let (x, rows) = data.arm(false);
    let cost: Vec<f64> = rows.iter().map(|&row| data.cost[row]).collect();
    let weight: Vec<f64> = rows.iter().map(|&row| data.weight[row]).collect();
    let set: Vec<u32> = rows.iter().map(|&row| data.set[row]).collect();
    let untreated = CostData::builder(x.as_ref(), &cost)
        .weights(CaseWeights::new(&weight).expect("weights"))
        .cluster(&set)
        .build()
        .expect("data");
    let own = model.fit_data(&untreated).expect("a fit");
    let (x, rows) = data.arm(true);
    let observed = rows.iter().map(|&row| data.cost[row]).sum::<f64>() / rows.len() as f64;
    let predicted = own.predict_mean(x.as_ref(), None).expect("a mean");
    assert!(close(fit.means().treated, observed, 1e-14));
    assert!(close(fit.means().untreated, predicted, 1e-14));
    assert!(close(fit.ratio().expect("a ratio"), 1.5, 0.15));
    let FittedModel::Tweedie(found) = fit.model() else {
        panic!("a Tweedie model")
    };
    assert_eq!(found.coefficients, own.coefficients);
    assert_eq!(found.se, own.se);
    assert_eq!((fit.n_rows(), fit.n_clusters()), (1_200, 300));
    assert_eq!(fit.replicates(), []);
    assert_eq!(fit.difference_interval(), None);
}

#[test]
fn the_result_depends_on_neither_the_threads_nor_an_earlier_outcome() {
    let data = cohort(1_700, 3, 3.0);
    let spec = CostContrast::new(ridge()).bootstrap(Bootstrap::new(19, Seed(3)));
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        let design = data.design();
        let doubled: Vec<f64> = data.cost.iter().map(|cost| 2.0 * cost).collect();
        pool.expect("a pool").install(|| {
            let other = spec.fit_design(&design, &doubled).expect("a contrast");
            assert_eq!(other.replicates().len(), 19);
            let fit = spec.fit_design(&design, &data.cost).expect("a contrast");
            fit.replicates().to_vec()
        })
    };
    assert_eq!(run(1), run(5));
}

#[test]
fn a_replicate_that_does_not_converge_is_kept_with_its_error() {
    let data = cohort(150, 3, 0.0);
    let fit = CostContrast::new(Tweedie::new(2.0))
        .replicate_model(Tweedie::new(2.0).max_iterations(1).tolerance(1e-15))
        .bootstrap(Bootstrap::new(9, Seed(1)))
        .fit_design(&data.design(), &data.cost)
        .expect("a contrast");
    let failed = |replicate: &ContrastReplicate| {
        !replicate.used && replicate.means.is_none() && replicate.failure.is_some()
    };
    assert!(fit.replicates().iter().all(failed));
    assert_eq!(fit.used().count(), 0);
    assert_eq!(fit.difference_interval(), None);
}

#[test]
fn a_bound_leaves_out_the_replicates_beyond_it() {
    let data = cohort(150, 3, 3.0);
    let fit = CostContrast::new(ridge())
        .bootstrap(Bootstrap::new(40, Seed(1)))
        .min_draws(30)
        .fit_design(&data.design(), &data.cost)
        .expect("a contrast");
    let mut sizes: Vec<f64> = fit.used().map(|means| means.difference().abs()).collect();
    assert_eq!(sizes.len(), 40);
    sizes.sort_by(f64::total_cmp);
    let (logit, gamma) = fit.two_part_draws().expect("draws").expect("two parts");
    assert_eq!((logit.n_rows(), gamma.n_columns()), (40, 3));
    let first: &TwoPartWarmStart = fit.replicates()[0]
        .coefficients
        .as_ref()
        .expect("two parts");
    assert_eq!(logit.row(0), Some(first.logit.as_slice()));
    let fit = fit.bounded(sizes[29]);
    assert_eq!(fit.used().count(), 30);
    assert_eq!(fit.replicates().len(), 40);
    assert!(fit.difference_interval().is_some());
    let (logit, _) = fit.two_part_draws().expect("draws").expect("two parts");
    assert_eq!(logit.n_rows(), 30);
    let fit = fit.bounded(sizes[28]);
    assert_eq!((fit.used().count(), fit.difference_interval()), (29, None));
}

#[test]
fn a_table_gives_the_fit_of_its_design() {
    let data = cohort(150, 3, 0.0);
    let table = Table::builder()
        .col("treated", &data.treated)
        .col("urban", data.x.col_as_slice(1))
        .col("visits", data.x.col_as_slice(2))
        .col("weight", &data.weight)
        .col("set", &data.set)
        .col("cost", &data.cost)
        .build()
        .expect("a table");
    let spec = CostContrast::new(Tweedie::new(2.0).variance(CostVariance::Sandwich))
        .outcome("cost")
        .treated("treated")
        .terms(["urban", "visits"])
        .weights(Weights::prior("weight"))
        .cluster("set")
        .bootstrap(Bootstrap::new(100, Seed(4)));
    let named = spec.fit(&table).expect("a contrast");
    let direct = spec
        .fit_design(&data.design(), &data.cost)
        .expect("a contrast");
    assert_eq!(named.replicates(), direct.replicates());
    assert_eq!(named.means(), direct.means());
    let FittedModel::Tweedie(model) = named.model() else {
        panic!("a Tweedie model")
    };
    assert!(model.coefficient("visits").is_some());
    assert_eq!(named.to_table().n_rows(), 4);
    let interval = named.ratio_interval().expect("an interval");
    assert!(interval.lower < named.ratio() && named.ratio() < interval.upper);
}

#[test]
fn a_bootstrap_needs_clusters_or_rows_said_to_be_independent() {
    let data = cohort(60, 3, 0.0);
    let rows = ContrastDesign::new(data.x.as_ref(), &data.treated, None, None).expect("a design");
    let spec = CostContrast::new(Tweedie::new(2.0)).bootstrap(Bootstrap::new(5, Seed(1)));
    let error = spec.fit_design(&rows, &data.cost).expect_err("no clusters");
    let unset = InputError::RoleNotSet { role: "cluster" };
    assert_eq!(error.to_string(), unset.to_string());
    let spec = spec.independent_rows(true);
    let fit = spec.fit_design(&rows, &data.cost).expect("a contrast");
    assert_eq!((fit.n_clusters(), fit.replicates().len()), (240, 5));
    let fit = spec.fit_design(&data.design(), &data.cost);
    assert!(matches!(fit, Err(Error::Input(InputError::Domain { .. }))));
}

#[test]
fn an_arm_without_rows_and_a_negative_cost_are_refused() {
    let data = cohort(10, 3, 0.0);
    let all = vec![true; 40];
    let design = ContrastDesign::new(data.x.as_ref(), &all, None, None);
    assert!(matches!(design, Err(Error::Invalid { .. })));
    let mut cost = data.cost.clone();
    cost[0] = -1.0;
    let fit = CostContrast::new(Tweedie::new(2.0)).fit_design(&data.design(), &cost);
    assert!(matches!(fit, Err(Error::Input(_))));
}
