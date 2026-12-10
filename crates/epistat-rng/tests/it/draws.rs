//! The distribution draws: moments against the known values within the Monte
//! Carlo error, and bit identity with their formulas and with the copies the
//! consumers hold.

use epistat_core::{Classify, Concept, ErrorKind, InputError, Seed};
use epistat_kernels::math;
use epistat_rng::{Covariance, Error, Stream, dirichlet_scale, dirichlet_weights};
use epistat_testkit::assert_within_standard_errors;

const DRAWS: usize = 200_000;
const K: f64 = 5.0;

/// The mean and variance of a sample, each with its standard error from the
/// sample's own second and fourth central moments.
fn moments(sample: &[f64]) -> (f64, f64, f64, f64) {
    let n = sample.len() as f64;
    let mean = sample.iter().sum::<f64>() / n;
    let m2 = sample.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n;
    let m4 = sample.iter().map(|x| math::powi(x - mean, 4)).sum::<f64>() / n;
    let variance = m2 * n / (n - 1.0);
    (mean, (m2 / n).sqrt(), variance, ((m4 - m2 * m2) / n).sqrt())
}

fn check(sample: &[f64], mean: f64, variance: f64) {
    let (m, se_m, v, se_v) = moments(sample);
    assert_within_standard_errors(m, se_m, mean, 0.0, K);
    assert_within_standard_errors(v, se_v, variance, 0.0, K);
}

#[test]
fn normal_has_mean_zero_and_variance_one() {
    let mut stream = Stream::seeded(Seed(1));
    let sample: Vec<f64> = (0..DRAWS).map(|_| stream.normal()).collect();
    check(&sample, 0.0, 1.0);
    let mut sample = vec![0.0; DRAWS + 1];
    Stream::seeded(Seed(3)).fill_normals(&mut sample);
    check(&sample, 0.0, 1.0);
}

#[test]
fn gamma_chi_square_and_beta_have_their_moments() {
    for (shape, scale) in [(0.5, 2.0), (1.0, 1.0), (3.0, 0.5), (12.5, 2.0)] {
        let mut stream = Stream::seeded(Seed(4));
        let sample: Vec<f64> = (0..DRAWS)
            .map(|_| stream.gamma(shape, scale).unwrap())
            .collect();
        check(&sample, shape * scale, shape * scale * scale);
    }
    for df in [1.0, 3.0, 10.0] {
        let mut stream = Stream::seeded(Seed(5));
        let sample: Vec<f64> = (0..DRAWS).map(|_| stream.chi_square(df).unwrap()).collect();
        check(&sample, df, 2.0 * df);
    }
    for (a, b) in [(2.0, 2.0), (0.5, 1.5), (5.0, 1.0)] {
        let mut stream = Stream::seeded(Seed(6));
        let sample: Vec<f64> = (0..DRAWS).map(|_| stream.beta(a, b).unwrap()).collect();
        let s = a + b;
        check(&sample, a / s, a * b / (s * s * (s + 1.0)));
    }
}

/// Lower Cholesky factor of a small positive definite matrix, row-major.
const FACTOR: [f64; 9] = [2.0, 0.0, 0.0, 0.5, 1.5, 0.0, -0.3, 0.4, 1.0];

fn scale_matrix() -> [f64; 9] {
    let mut s = [0.0; 9];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                s[i * 3 + j] += FACTOR[i * 3 + k] * FACTOR[j * 3 + k];
            }
        }
    }
    s
}

fn mean_of_matrices(draw: impl Fn(&mut Stream) -> Vec<f64>, entry: usize) -> Vec<f64> {
    let mut stream = Stream::seeded(Seed(7));
    (0..DRAWS / 4).map(|_| draw(&mut stream)[entry]).collect()
}

#[test]
fn a_scale_given_itself_draws_as_its_cholesky_factor() {
    // S = L L' with L = [[2, 0], [1, 3]].
    let factor = [2.0, 0.0, 1.0, 3.0];
    let scale = Covariance::from_values(2, &[4.0, 2.0, 2.0, 10.0]).unwrap();
    let by_factor = Stream::seeded(Seed(11)).wishart(6.0, &factor, 2).unwrap();
    let by_scale = Stream::seeded(Seed(11))
        .wishart_from_scale(6.0, &scale)
        .unwrap();
    assert_eq!(
        by_factor.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        by_scale.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let inverse = Stream::seeded(Seed(11))
        .inverse_wishart(6.0, &factor, 2)
        .unwrap();
    let inverse_by_scale = Stream::seeded(Seed(11))
        .inverse_wishart_from_scale(6.0, &scale)
        .unwrap();
    assert_eq!(
        inverse.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        inverse_by_scale
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
}

#[test]
fn a_scale_that_is_not_a_covariance_is_refused() {
    let mut stream = Stream::seeded(Seed(3));
    let scale = |values: &[f64]| Covariance::from_values(2, values).unwrap();
    assert!(matches!(
        stream.wishart_from_scale(4.0, &Covariance::from_values(0, &[]).unwrap()),
        Err(Error::Input(InputError::Empty { what: "scale" }))
    ));
    // Not symmetric, as a Cholesky factor passed for the scale is not.
    assert!(
        stream
            .wishart_from_scale(4.0, &scale(&[2.0, 0.0, 1.0, 3.0]))
            .is_err()
    );
    // Symmetric but indefinite.
    assert!(
        stream
            .wishart_from_scale(4.0, &scale(&[1.0, 2.0, 2.0, 1.0]))
            .is_err()
    );
    let undefined = Covariance::new(2, vec![Some(1.0), None, None, Some(1.0)]).unwrap();
    assert!(matches!(
        stream.wishart_from_scale(4.0, &undefined),
        Err(Error::Input(InputError::NotFinite {
            what: "scale",
            row: 0,
            column: Some(1),
        }))
    ));
    // Asymmetric only by rounding is taken.
    assert!(
        stream
            .wishart_from_scale(4.0, &scale(&[1.0, 0.3, 0.3 + 1e-17, 1.0]))
            .is_ok()
    );
    // And df must exceed the dimension minus 1, as for the factor form.
    assert!(
        stream
            .wishart_from_scale(0.5, &scale(&[1.0, 0.0, 0.0, 1.0]))
            .is_err()
    );
}

#[test]
fn wishart_and_inverse_wishart_have_their_means() {
    let scale = scale_matrix();
    let df = 7.0;
    for (entry, &mean) in scale.iter().enumerate() {
        let sample = mean_of_matrices(|s| s.wishart(df, &FACTOR, 3).unwrap(), entry);
        let (m, se, _, _) = moments(&sample);
        assert_within_standard_errors(m, se, df * mean, 0.0, K);
        let sample = mean_of_matrices(|s| s.inverse_wishart(df, &FACTOR, 3).unwrap(), entry);
        let (m, se, _, _) = moments(&sample);
        assert_within_standard_errors(m, se, mean / (df - 3.0 - 1.0), 0.0, K);
    }
}

#[test]
fn wishart_is_exactly_symmetric_and_the_one_by_one_case_is_a_scaled_chi_square() {
    let draw = Stream::seeded(Seed(8)).wishart(5.0, &FACTOR, 3).unwrap();
    for i in 0..3 {
        for j in 0..i {
            assert_eq!(draw[i * 3 + j].to_bits(), draw[j * 3 + i].to_bits());
        }
    }
    let one = Stream::seeded(Seed(9)).wishart(4.0, &[1.5], 1).unwrap()[0];
    let chi = Stream::seeded(Seed(9)).chi_square(4.0).unwrap();
    assert_eq!(
        one.to_bits(),
        (1.5 * chi.sqrt() * (1.5 * chi.sqrt())).to_bits()
    );
}

#[test]
fn inverse_wishart_inverts_a_wishart_draw_of_the_inverse_scale() {
    // For one dimension the inverse Wishart is scale / chi-square.
    let one = Stream::seeded(Seed(10))
        .inverse_wishart(6.0, &[2.0], 1)
        .unwrap()[0];
    let chi = Stream::seeded(Seed(10)).chi_square(6.0).unwrap();
    assert!((one - 4.0 / chi).abs() <= 4.0 / chi * 1e-15);
}

#[test]
fn invalid_parameters_are_errors_and_draw_nothing() {
    let mut stream = Stream::seeded(Seed(11));
    let before = stream.clone();
    let invalid: [Result<f64, Error>; 6] = [
        stream.gamma(0.0, 1.0),
        stream.gamma(1.0, f64::NAN),
        stream.gamma(f64::INFINITY, 1.0),
        stream.chi_square(-1.0),
        stream.beta(0.0, 1.0),
        stream.beta(1.0, f64::NAN),
    ];
    assert!(invalid.iter().all(Result::is_err));
    assert!(stream.wishart(2.0, &FACTOR, 3).is_err());
    assert!(stream.wishart(5.0, &FACTOR[..8], 3).is_err());
    assert!(stream.wishart(5.0, &[], 0).is_err());
    assert!(
        stream
            .inverse_wishart(5.0, &[1.0, 0.0, 0.0, 0.0], 2)
            .is_err()
    );
    assert_eq!(stream, before);
}

#[test]
fn a_refusal_names_the_parameter_and_is_an_input_error() {
    let mut stream = Stream::seeded(Seed(11));
    let error = stream.gamma(-2.0, 1.0).unwrap_err();
    assert_eq!(
        error,
        Error::Input(InputError::Domain {
            what: "shape",
            value: -2.0,
            domain: "(0, inf)",
            row: None
        })
    );
    assert_eq!(
        (error.kind(), error.code()),
        (ErrorKind::Input, Concept::Domain)
    );
    assert_eq!(error.to_string(), "shape is -2, outside (0, inf)");
    assert_eq!(
        stream.wishart(5.0, &FACTOR[..8], 3),
        Err(Error::Input(InputError::Length {
            what: "scale_cholesky",
            expected: 9,
            found: 8
        }))
    );
    assert!(matches!(
        stream.wishart(2.0, &FACTOR, 3),
        Err(Error::Input(InputError::Domain { what: "df", .. }))
    ));
    assert!(matches!(
        stream.inverse_wishart(5.0, &[1.0, 0.0, 0.0, 0.0], 2),
        Err(Error::Input(InputError::Domain {
            what: "diagonal of scale_cholesky",
            ..
        }))
    ));
}

// The copies below are the consumers' functions as they are written there.

/// The Box-Muller draw one value at a time, on the scalar forms of
/// `epistat_kernels::math`.
fn box_muller(rng: &mut Stream) -> (f64, f64) {
    let u1 = rng.uniform().max(f64::MIN_POSITIVE);
    let u2 = rng.uniform();
    let radius = (-2.0_f64 * math::ln(u1)).sqrt();
    let (sin, cos) = math::sin_cos_turns(u2);
    (radius * cos, radius * sin)
}

/// The normals of a slice in pairs, a last odd one the cosine of its own pair.
fn box_muller_pairs(rng: &mut Stream, out: &mut [f64]) {
    let mut index = 0usize;
    while index + 1 < out.len() {
        (out[index], out[index + 1]) = box_muller(rng);
        index += 2;
    }
    if index < out.len() {
        out[index] = box_muller(rng).0;
    }
}

/// did_methods `inference/mod.rs`, `fill_rademacher_signs`.
fn did_methods_signs(stream: &mut Stream, signs: &mut [f64]) {
    for chunk in signs.chunks_mut(64) {
        let mut bits = stream.next_u64();
        for sign in chunk {
            *sign = if bits & 1 == 1 { 1.0 } else { -1.0 };
            bits >>= 1;
        }
    }
}

/// A downstream copy of the cluster weight scale.
fn kernels_cluster_weight_scale(n_clusters: usize, seed: u64) -> f64 {
    let mut stream = Stream::seeded(Seed(seed));
    let mut sum = 0.0f64;
    for _ in 0..n_clusters {
        sum += stream.exp1();
    }
    if sum > 0.0 {
        n_clusters as f64 / sum
    } else {
        1.0
    }
}

#[test]
fn normals_are_the_box_muller_formulas_to_the_bit() {
    for seed in [0, 1, 99, u64::MAX] {
        let mut a = Stream::seeded(Seed(seed));
        let mut b = Stream::seeded(Seed(seed));
        for _ in 0..500 {
            assert_eq!(a.normal().to_bits(), box_muller(&mut b).0.to_bits());
        }
        assert_eq!(a, b);
        for len in [0, 1, 2, 7, 64, 65, 255, 256, 257, 301] {
            let mut x = vec![0.0; len];
            let mut y = vec![0.0; len];
            let mut a = Stream::seeded(Seed(seed));
            let mut b = Stream::seeded(Seed(seed));
            a.fill_normals(&mut x);
            box_muller_pairs(&mut b, &mut y);
            assert_eq!(
                x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(a, b);
        }
    }
}

#[test]
fn signs_are_the_consumers_signs_to_the_bit() {
    for len in [0, 1, 63, 64, 65, 200] {
        let mut x = vec![0.0; len];
        let mut y = vec![0.0; len];
        let mut a = Stream::seeded(Seed(5));
        let mut b = Stream::seeded(Seed(5));
        a.fill_signs(&mut x);
        did_methods_signs(&mut b, &mut y);
        assert_eq!(
            x.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(a, b);
    }
}

#[test]
fn the_dirichlet_scale_is_the_kernels_copy_and_the_weights_scale() {
    for (n, seed) in [(0, 1), (1, 1), (10, 2), (1_000, 3)] {
        assert_eq!(
            dirichlet_scale(n, Seed(seed)).to_bits(),
            kernels_cluster_weight_scale(n, seed).to_bits()
        );
        let mut weights = Vec::new();
        dirichlet_weights(n, Seed(seed), &mut weights);
        let mut stream = Stream::seeded(Seed(seed));
        let scale = dirichlet_scale(n, Seed(seed));
        for &weight in &weights {
            assert_eq!(weight.to_bits(), (stream.exp1() * scale).to_bits());
        }
    }
}

/// epistat-stats `bias.rs`, `binomial`, as written there.
fn stats_bias_binomial(stream: &mut Stream, mut n: u64, mut p: f64) -> Option<u64> {
    if !(0.0..=1.0).contains(&p) {
        return None;
    }
    let mut k = 0_u64;
    while n > 10 {
        let half = 1 + n / 2;
        let x = stream.beta(half as f64, (n + 1 - half) as f64).ok()?;
        if x >= p {
            n = half - 1;
            p /= x;
        } else {
            k += half;
            n -= half;
            p = (p - x) / (1.0 - x);
        }
    }
    for _ in 0..n {
        if stream.uniform() < p {
            k += 1;
        }
    }
    Some(k)
}

#[test]
fn binomial_draws_are_the_bias_analysis_draws() {
    let mut ours = Stream::seeded(Seed(23));
    let mut theirs = Stream::seeded(Seed(23));
    for (n, p) in [
        (0_u64, 0.5),
        (5, 0.0),
        (5, 1.0),
        (7, 0.4),
        (30, 0.1),
        (1_000, 0.3),
        (1_000_000, 0.02),
        (u64::from(u32::MAX), 0.999),
    ] {
        for _ in 0..200 {
            assert_eq!(
                Some(ours.binomial(n, p).unwrap()),
                stats_bias_binomial(&mut theirs, n, p)
            );
        }
        assert_eq!(ours, theirs);
    }
    let before = ours.clone();
    for p in [-0.1, 1.5, f64::NAN] {
        assert!(matches!(
            ours.binomial(5, p),
            Err(Error::Input(InputError::Domain { what: "p", .. }))
        ));
    }
    assert_eq!(ours, before);
}

#[test]
fn binomial_has_its_mean_and_variance() {
    let mut stream = Stream::seeded(Seed(7));
    for (n, p) in [(7_u64, 0.4), (30, 0.1), (1_000, 0.3), (1_000_000, 0.02)] {
        let sample: Vec<f64> = (0..20_000)
            .map(|_| stream.binomial(n, p).unwrap() as f64)
            .collect();
        assert!(sample.iter().all(|&k| k <= n as f64));
        check(&sample, n as f64 * p, n as f64 * p * (1.0 - p));
    }
}
