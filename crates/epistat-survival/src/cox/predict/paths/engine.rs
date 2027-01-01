//! The engine forms of [`paths`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[cfg_attr(
    not(test),
    expect(
        clippy::wildcard_imports,
        reason = "the engine forms are the parent module split off, and read its items as their own"
    )
)]
use super::*;
use epistat_kernels::math;

/// The covariate path of the subjects, one row per interval.
#[derive(Debug, Clone, Copy)]
pub struct PathData<'a> {
    /// The covariates of each interval, in the design of the fit.
    pub x: MatRef<'a, f64>,
    /// The subject of each interval.
    pub id: &'a [u32],
    /// The start of each interval.
    pub start: &'a [f64],
    /// The stop of each interval.
    pub stop: &'a [f64],
    /// The caller's stratum code of each interval, required when the fit has
    /// strata.
    pub stratum: Option<&'a [u32]>,
    /// The offset of each interval, zero by default.
    pub offset: Option<&'a [f64]>,
}

/// One survival curve per subject from its covariate path, as `survfit.coxph`
/// with a counting-process `newdata` and `id`. See the module documentation.
///
/// The options are those of [`survfit`](crate::engine::cox::survfit): the form of the
/// survival, the confidence limits, `start_time` and `censor_times`.
///
/// # Errors
///
/// An input error as for [`survfit`](crate::engine::cox::survfit), and when the lengths of
/// the columns of `paths` differ, a start or stop is not finite, a start is not
/// before its stop, or the intervals of a subject are out of order or overlap.
pub fn survfit_paths(
    model: &FittedModel<'_>,
    paths: &PathData<'_>,
    opts: &CoxSurvfitOptions,
) -> Result<PathCurves> {
    let m = Model::new(model, opts.variance)?;
    let rows = paths.x.nrows();
    check_lengths(&[
        ("paths x", rows),
        ("paths id", paths.id.len()),
        ("paths start", paths.start.len()),
        ("paths stop", paths.stop.len()),
    ])?;
    for (row, (&a, &b)) in paths.start.iter().zip(paths.stop).enumerate() {
        for (what, value) in [("paths start", a), ("paths stop", b)] {
            if !value.is_finite() {
                return Err(InputError::NotFinite {
                    what,
                    row,
                    column: None,
                }
                .into());
            }
        }
        if a >= b {
            return Err(Error::value("paths: a start is not before its stop"));
        }
    }
    let as_new = NewData {
        x: paths.x,
        stratum: paths.stratum,
        start: None,
        stop: None,
        offset: paths.offset,
    };
    m.check_new(&as_new)?;
    let strata = m.new_strata(&as_new)?;
    let mut order: Vec<u32> = Vec::new();
    let mut members: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, &id) in paths.id.iter().enumerate() {
        members
            .entry(id)
            .or_insert_with(|| {
                order.push(id);
                Vec::new()
            })
            .push(i);
    }
    #[expect(
        clippy::iter_over_hash_type,
        reason = "every subject is checked and all failures give the same error"
    )]
    for rows_of in members.values() {
        for pair in rows_of.windows(2) {
            if paths.start[pair[1]] < paths.stop[pair[0]] {
                return Err(Error::order(
                    "paths: the intervals of a subject must be in time order and not overlap",
                ));
            }
        }
    }
    let baseline = curve_baseline(&m, opts)?;
    let product_limit = opts.curve_type == CurveType::KalbfleischPrentice;
    let p = m.p;
    let z_value = normal::quantile(opts.level.upper_probability());
    let mut z = vec![0.0; p];
    let mut d = vec![0.0; p];
    let mut curves = Vec::with_capacity(order.len());
    for &id in &order {
        let mut curve = PathCurve {
            id,
            time: Vec::new(),
            stratum: Vec::new(),
            n_risk: Vec::new(),
            n_event: Vec::new(),
            n_censor: Vec::new(),
            cumulative_hazard: Vec::new(),
            survival: Vec::new(),
            se: None,
            lower: None,
            upper: None,
        };
        let mut se = Vec::new();
        d.fill(0.0);
        let (mut h, mut log_s, mut var1) = (0.0, 0.0, 0.0);
        for &i in &members[&id] {
            centred_row(paths.x, i, &baseline.centre, &mut z);
            let eta = m.dot_beta(&z) + paths.offset.map_or(0.0, |o| o[i]) - baseline.offset_centre;
            let theta = math::exp(eta);
            if !theta.is_finite() {
                return Err(Error::undefined(
                    "risk score",
                    "the risk score of a row is not finite",
                ));
            }
            let s = strata[i];
            let base = &baseline.strata[s];
            let (lo, hi) = (
                base.count_up_to(paths.start[i]),
                base.count_up_to(paths.stop[i]),
            );
            for k in lo..hi {
                h += base.hazard[k] * theta;
                if product_limit {
                    log_s += base.log_km[k] * theta;
                }
                var1 += base.variance_increment[k] * theta * theta;
                for a in 0..p {
                    d[a] += (base.hazard[k] * z[a] - base.xbar_increment[k * p + a]) * theta;
                }
                curve.time.push(base.time[k]);
                curve.stratum.push(base.code);
                curve.n_risk.push(base.n_risk[k]);
                curve.n_event.push(base.n_events[k]);
                curve.n_censor.push(base.n_censor[k]);
                curve.cumulative_hazard.push(h);
                curve.survival.push(if product_limit {
                    math::exp(log_s)
                } else {
                    math::exp(-h)
                });
                if opts.se.computed() {
                    se.push(standard_error(m.variance.quadratic(&d).map(|q| var1 + q)));
                }
            }
        }
        if opts.se.computed() {
            let (lower, upper) = bands(opts.conf_type, &curve.survival, Some(&se), z_value);
            curve.lower = lower;
            curve.upper = upper;
            curve.se = Some(se);
        }
        curves.push(curve);
    }
    Ok(PathCurves {
        strata: baseline.strata.iter().map(|s| s.code).collect(),
        curves,
    })
}
