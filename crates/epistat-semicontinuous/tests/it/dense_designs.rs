//! The bits of the dense fits on designs that reach each branch of their
//! centring: an intercept with a constant or a duplicated column, a design
//! without an intercept, positive rows of weight zero, penalties, Newton's
//! finish of a fit that has used its iterations, and the row bootstrap.
//!
//! Each case writes its hash with `epistat_testkit::hash_out`, so that
//! `scripts/hashes.sh` compares the cases between two commits.

use epistat_core::{Bootstrap, CaseWeights, Covariance, FitPolicy, Seed};
use epistat_kernels::math;
use epistat_linalg::Mat;
use epistat_semicontinuous::engine::CostData;
use epistat_semicontinuous::lognormal::LogNormalFit;
use epistat_semicontinuous::tweedie::TweedieFit;
use epistat_semicontinuous::two_part::{
    self, PartFit, Regularisation, TwoPartFit, TwoPartWarmStart,
};
use epistat_semicontinuous::{CostVariance, LogNormal, Tweedie, TwoPart};
use epistat_testkit::{Fingerprint, SplitMix64};

/// The columns of a fixture.
pub struct Fixture {
    pub x: Mat<f64>,
    pub y: Vec<f64>,
    pub weights: Vec<f64>,
    pub clusters: Vec<u32>,
}

impl Fixture {
    pub fn data(&self) -> CostData<'_> {
        CostData::builder(self.x.as_ref(), &self.y)
            .weights(CaseWeights::new(&self.weights).expect("weights"))
            .cluster(&self.clusters)
            .build()
            .expect("data")
    }

    pub fn unclustered(&self) -> CostData<'_> {
        CostData::builder(self.x.as_ref(), &self.y)
            .weights(CaseWeights::new(&self.weights).expect("weights"))
            .build()
            .expect("data")
    }

    /// The fixture with the columns `columns` of its design, in that order.
    pub fn columns(&self, columns: &[usize]) -> Self {
        Self {
            x: Mat::from_fn(self.x.nrows(), columns.len(), |i, j| {
                self.x[(i, columns[j])]
            }),
            y: self.y.clone(),
            weights: self.weights.clone(),
            clusters: self.clusters.clone(),
        }
    }
}

/// `n` rows of an intercept, four indicators, a constant column of 5 and two
/// continuous columns; about a third of the outcomes zero, every thirteenth
/// row of weight zero, and clusters of one to four rows.
pub fn fixture(n: usize, seed: u64) -> Fixture {
    let mut stream = SplitMix64::new(seed);
    let mut x = Mat::<f64>::zeros(n, 8);
    let mut y = vec![0.0; n];
    for i in 0..n {
        x[(i, 0)] = 1.0;
        for j in 1..5 {
            x[(i, j)] = f64::from(u8::from(stream.unit() < 0.1 + 0.1 * j as f64));
        }
        x[(i, 5)] = 5.0;
        x[(i, 6)] = 40.0 + 30.0 * stream.unit();
        x[(i, 7)] = 2.0 * stream.unit() - 1.0;
        let eta = 0.3 * x[(i, 1)] - 0.2 * x[(i, 3)] + 0.01 * x[(i, 6)] + 0.4 * x[(i, 7)];
        let zero = stream.unit() < 0.25 + 0.15 * x[(i, 2)];
        if !zero {
            let noise = 0.2 + 1.6 * stream.unit();
            y[i] = 100.0 * math::exp(eta) * noise;
        }
    }
    let weights = (0..n)
        .map(|i| {
            if i % 13 == 0 {
                0.0
            } else {
                0.5 + stream.unit()
            }
        })
        .collect();
    let mut clusters = Vec::with_capacity(n);
    let mut cluster = 0_u32;
    while clusters.len() < n {
        let size = 1 + usize::try_from(stream.next_u64() % 4).expect("small");
        for _ in 0..size.min(n - clusters.len()) {
            clusters.push(cluster);
        }
        cluster += 1;
    }
    Fixture {
        x,
        y,
        weights,
        clusters,
    }
}

struct Hasher(Fingerprint);

impl Hasher {
    fn new() -> Self {
        Self(Fingerprint::new())
    }

    fn word(&mut self, word: u64) {
        self.0 = std::mem::take(&mut self.0).u64(word);
    }

    fn of(&mut self, value: Option<f64>) {
        self.0 = std::mem::take(&mut self.0).option_f64(value);
    }

    fn vec(&mut self, values: &[f64]) {
        self.word(values.len() as u64);
        self.0 = std::mem::take(&mut self.0).f64s(values);
    }

    fn cov(&mut self, covariance: Option<&Covariance>) {
        let Some(c) = covariance else {
            self.word(u64::MAX);
            return;
        };
        self.word(c.dim() as u64);
        for i in 0..c.dim() {
            for j in 0..c.dim() {
                self.of(c.get(i, j));
            }
        }
    }

    fn ses(&mut self, se: &[Option<f64>]) {
        self.word(se.len() as u64);
        for &value in se {
            self.of(value);
        }
    }

    fn part(&mut self, part: &PartFit) {
        self.vec(&part.coefficients);
        self.ses(&part.se);
        self.cov(part.covariance.as_ref());
        self.of(part.dispersion);
        self.word(part.meta.iterations as u64);
        self.word(u64::from(part.meta.converged));
    }

    fn two_part(&mut self, model: &TwoPartFit) {
        self.part(&model.logit);
        self.part(&model.gamma);
        self.word(model.report.meta.fallback_attempts as u64);
    }

    fn tweedie(&mut self, model: &TweedieFit) {
        self.vec(&model.coefficients);
        self.ses(&model.se);
        self.cov(model.covariance.as_ref());
        self.of(model.dispersion);
        self.word(model.report.meta.iterations as u64);
        self.word(u64::from(model.report.meta.converged));
    }

    fn lognormal(&mut self, model: &LogNormalFit) {
        self.vec(&model.coefficients);
        self.0 = std::mem::take(&mut self.0).f64(model.smearing_factor);
        self.ses(&model.se);
        self.cov(model.covariance.as_ref());
        self.of(model.residual_variance);
        self.word(model.report.meta.iterations as u64);
    }

    fn finish(&self) -> u64 {
        self.0.finish()
    }
}

/// The hash of each case, by name.
pub fn cases() -> Vec<(&'static str, u64)> {
    let source = fixture(9_000, 0x5eed);
    let full = source.columns(&[0, 1, 2, 3, 4, 6, 7]);
    let no_intercept = source.columns(&[7, 1, 2, 3, 4, 6]);
    let constant = source.columns(&[0, 1, 2, 3, 4, 5, 6, 7]);
    let aliased = source.columns(&[0, 1, 2, 3, 4, 6, 7, 6]);
    let accept = FitPolicy::strict().accept_non_convergence();
    let mut out = Vec::new();
    let mut push = |name, hash: Hasher| out.push((name, hash.finish()));

    let two_part_case = |spec: TwoPart, data: &CostData<'_>| {
        let mut h = Hasher::new();
        let model = spec.fit_data(data).expect("two-part");
        h.two_part(&model);
        (h, TwoPartWarmStart::from(&model))
    };
    let (h, warm) = two_part_case(
        TwoPart::new().variance(CostVariance::ModelBased),
        &full.data(),
    );
    push("two_part/model", h);
    push(
        "two_part/sandwich",
        two_part_case(TwoPart::new(), &full.data()).0,
    );
    push(
        "two_part/ridge",
        two_part_case(TwoPart::stable(), &full.data()).0,
    );
    push(
        "two_part/warm",
        two_part_case(TwoPart::new().start(warm), &full.data()).0,
    );
    push(
        "two_part/no_intercept",
        two_part_case(TwoPart::new(), &no_intercept.data()).0,
    );
    push(
        "two_part/constant",
        two_part_case(TwoPart::new(), &constant.data()).0,
    );
    push(
        "two_part/aliased",
        two_part_case(TwoPart::new(), &aliased.data()).0,
    );
    push(
        "two_part/newton",
        two_part_case(
            TwoPart::new().max_iterations(4).policy(accept),
            &full.data(),
        )
        .0,
    );
    push(
        "two_part/elastic_net",
        two_part_case(
            TwoPart::new().regularisation(Regularisation::ElasticNet {
                lambda: 0.5,
                alpha: 0.5,
            }),
            &full.data(),
        )
        .0,
    );

    let tweedie_case = |spec: Tweedie, data: &CostData<'_>| {
        let mut h = Hasher::new();
        h.tweedie(&spec.fit_data(data).expect("tweedie"));
        h
    };
    push(
        "tweedie/model",
        tweedie_case(
            Tweedie::new(1.5).variance(CostVariance::ModelBased),
            &full.data(),
        ),
    );
    push(
        "tweedie/sandwich",
        tweedie_case(Tweedie::new(1.5), &full.data()),
    );
    push(
        "tweedie/ridge",
        tweedie_case(Tweedie::new(1.3).ridge(0.5), &full.data()),
    );
    push(
        "tweedie/no_intercept",
        tweedie_case(Tweedie::new(1.5), &no_intercept.data()),
    );
    push(
        "tweedie/constant",
        tweedie_case(Tweedie::new(1.5), &constant.data()),
    );
    push(
        "tweedie/aliased",
        tweedie_case(Tweedie::new(1.5), &aliased.data()),
    );
    push(
        "tweedie/newton",
        tweedie_case(
            Tweedie::new(1.7).max_iterations(3).policy(accept),
            &full.data(),
        ),
    );

    let lognormal_case = |spec: LogNormal, data: &CostData<'_>| {
        let mut h = Hasher::new();
        h.lognormal(&spec.fit_data(data).expect("log-normal"));
        h
    };
    push(
        "lognormal/model",
        lognormal_case(
            LogNormal::new().variance(CostVariance::ModelBased),
            &full.data(),
        ),
    );
    push(
        "lognormal/sandwich",
        lognormal_case(LogNormal::new(), &full.data()),
    );
    push(
        "lognormal/ridge",
        lognormal_case(LogNormal::stable(), &full.data()),
    );
    push(
        "lognormal/no_intercept",
        lognormal_case(LogNormal::new(), &no_intercept.data()),
    );

    let small = fixture(700, 0xb007);
    let draws = two_part::bootstrap(
        &small.unclustered(),
        &TwoPart::new(),
        Bootstrap::new(4, Seed(11)),
        Some(4),
    )
    .expect("bootstrap");
    let mut h = Hasher::new();
    for row in draws.logit.rows().chain(draws.gamma.rows()) {
        h.vec(row);
    }
    h.word(draws.failures as u64);
    push("bootstrap", h);
    out
}

#[test]
fn dense_fits_write_their_hashes() {
    for (name, hash) in cases() {
        epistat_testkit::hash_out(name, hash);
    }
}

/// A fit through a scratch that earlier fits of other shapes and models have
/// used gives the bits of a fit with a fresh one, or the same error.
#[test]
fn a_reused_scratch_gives_the_bits_of_a_fresh_one() {
    use epistat_semicontinuous::engine::DesignScratch;

    fn hashed<T, E: std::fmt::Debug>(
        fit: Result<T, E>,
        hash: impl Fn(&mut Hasher, &T),
    ) -> Result<u64, String> {
        let fit = fit.map_err(|e| format!("{e:?}"))?;
        let mut h = Hasher::new();
        hash(&mut h, &fit);
        Ok(h.finish())
    }

    let source = fixture(6_000, 0x5c4a);
    let small = fixture(1_500, 0x5c4b);
    let designs = [
        source.columns(&[0, 1, 2, 3, 4, 6, 7]),
        small.columns(&[0, 1, 2, 3, 4, 5, 6, 7, 6]),
        source.columns(&[7, 1, 2, 3, 4, 6]),
        small.columns(&[0, 6, 7]),
    ];
    let newton = FitPolicy::strict().accept_non_convergence();
    let mut scratch = DesignScratch::default();
    let mut fitted = 0;
    for _ in 0..2 {
        for input in &designs {
            let data = input.data();
            for spec in [
                TwoPart::new(),
                TwoPart::new().max_iterations(4).policy(newton),
            ] {
                let fresh = hashed(spec.fit_data(&data), Hasher::two_part);
                let reused = hashed(spec.fit_data_with(&data, &mut scratch), Hasher::two_part);
                fitted += usize::from(fresh.is_ok());
                assert_eq!(fresh, reused);
            }
            let spec = Tweedie::new(1.5);
            let fresh = hashed(spec.fit_data(&data), Hasher::tweedie);
            let reused = hashed(spec.fit_data_with(&data, &mut scratch), Hasher::tweedie);
            fitted += usize::from(fresh.is_ok());
            assert_eq!(fresh, reused);
            let spec = LogNormal::new();
            let fresh = hashed(spec.fit_data(&data), Hasher::lognormal);
            let reused = hashed(spec.fit_data_with(&data, &mut scratch), Hasher::lognormal);
            fitted += usize::from(fresh.is_ok());
            assert_eq!(fresh, reused);
        }
    }
    assert!(fitted >= 24, "only {fitted} of 32 fits succeeded");
}
