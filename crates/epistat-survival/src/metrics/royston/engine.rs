//! The engine forms of [`royston`](super): the functions on bound data
//! and their options, public in [`crate::engine`].

#[allow(unused_imports)]
use super::*;

/// What [`estimate`] takes besides the data and the predictor.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoystonOptions {
    /// The rule that makes times equal when they differ by rounding error,
    /// applied to the data first. The default is that of `survival::aeqSurv`.
    pub timefix: TimeFix,
    /// The status code that is the event. Required when the status has more
    /// than one code, as for [`Cox::cause`](crate::cox::Cox::cause). The default is `None`.
    pub cause: Option<u32>,
    /// Give each group of equal predictors the mean of the normal scores of
    /// its ranks, `ties = TRUE` of `royston`. Without it a row takes the score
    /// of the mean rank of its group.
    pub ties: bool,
    /// The correction for overfitting, `adjust` of `royston`. The default is
    /// `None`, no correction, as `adjust = FALSE`.
    pub adjust: Option<RoystonAdjustment>,
    /// Compute `C.GH`, which costs time quadratic in the rows used. The
    /// default is `true`, as `royston` always computes it.
    pub gonen_heller: bool,
}

/// What [`from_fit`] takes besides the data, the design and the fit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FitOptions {
    /// Give a group of equal predictors the mean of its scores, `ties` of
    /// [`RoystonOptions`].
    pub ties: bool,
    /// Correct for overfitting with the events and coefficients of the fit,
    /// `adjust` of `royston`. The default is `false`.
    pub adjust: bool,
    /// Compute `C.GH`, see [`RoystonOptions::gonen_heller`].
    pub gonen_heller: bool,
}

/// D and the measures beside it for the linear predictor `eta`, one value per
/// row of `data`.
///
/// `eta` must be finite. See the module documentation for the method and for
/// what is used of `data`.
///
/// # Errors
///
/// An input error when `eta` has another length than `data` or a value that
/// is not finite, when the status has several codes and `opts.cause` is
/// missing or outside them, when the rule for the times finds an interval of
/// length zero, and when an adjustment has `n_events <= n_coef` or a number
/// of events that is not finite.
pub fn estimate(data: &SurvData<'_>, eta: &[f64], opts: &RoystonOptions) -> Result<Royston> {
    if eta.is_empty() && data.n_rows() > 0 {
        return Err(Error::from(InputError::Empty { what: "eta" }));
    }
    check_lengths(&[("data", data.n_rows()), ("eta", eta.len())])?;
    refuse_non_finite(eta, "eta")?;
    if let Some(a) = opts.adjust
        && !(a.n_events.is_finite() && a.n_events > a.n_coef as f64)
    {
        return Err(Error::options(
            "adjust: the number of events must be finite and exceed the number of coefficients",
        ));
    }
    check_row_count(data.n_rows())?;
    let timefixed = data.clone().with_timefix(opts.timefix)?;
    let surv = timefixed.followup();
    let code = match (opts.cause, surv.n_codes()) {
        (None, 1) => 1,
        (Some(code), _) => code,
        (None, _) => {
            return Err(Error::missing(
                "cause: the status has several codes, so the event code is required",
            ));
        }
    };
    let event: Vec<bool> = timefixed.cause(code)?.iter().collect();

    // The rows used, in the order given.
    let used: Vec<usize> = timefixed.used_rows().map(|r| r as usize).collect();
    let n = used.len();
    let mut out = Royston {
        d: None,
        se_d: None,
        r_d: None,
        r_ko: None,
        r_n: None,
        c_gh: None,
        beta: None,
        n_rows: data.n_rows(),
        n_used: n,
    };
    if n < 2 {
        return Ok(out);
    }
    let e: Vec<f64> = used.iter().map(|&i| eta[i]).collect();

    out.r_ko = Some(kent_oquigley(&e));
    if opts.gonen_heller {
        out.c_gh = Some(gonen_heller(&e));
    }

    let q = normal_scores(&e, opts.ties);
    let stop: Vec<f64> = used.iter().map(|&i| surv.stop()[i]).collect();
    let status: Vec<i32> = used.iter().map(|&i| i32::from(event[i])).collect();
    let mut builder = SurvBuf::builder(stop, status);
    if let Some(start) = surv.start() {
        builder = builder.start(used.iter().map(|&i| start[i]).collect());
    }
    let buf = builder.build()?;
    let x = Mat::from_fn(n, 1, |i, _| q[i]);
    let refit = fit(
        &buf.as_data(),
        x.as_ref(),
        &Cox::engine().ties(CoxTies::Efron).timefix(TimeFix::Exact),
    )?;
    if let (Some(&Some(b)), Some(v)) = (refit.coefficients.first(), refit.covariance.get(0, 0)) {
        out.beta = Some(b);
        let kappa = (8.0 / PI).sqrt();
        let mut d = b * kappa;
        let mut se = (v * 8.0 / PI).sqrt();
        let mut r2 = b * b / (PI * PI / 6.0 + b * b);
        let mut se_defined = true;
        if let Some(a) = opts.adjust {
            let r = a.n_events / (a.n_events - a.n_coef as f64);
            let t = (1.0 + b * b - r) / r;
            d = sign(b) * sign(t) * (t.abs() * 8.0 / PI).sqrt();
            se_defined = t != 0.0;
            se = se * b.abs() / (r * t.abs().sqrt());
            r2 = 1.0 - r * (1.0 - b * b / (1.0 + b * b));
        }
        out.d = Some(d);
        out.se_d = se_defined.then_some(se);
        out.r_d = Some(r2);
    }
    Ok(out)
}

/// D and the measures beside it for a Cox fit, as `royston(fit)`.
///
/// The predictor is the linear predictor of
/// [`predict`] with its defaults, as
/// `predict.coxph`: centred within the stratum, an aliased coefficient read
/// as 0. `cox` holds the options the fit was made with, whose offset, event code
/// and tie rule for the times are used here. With
/// `opts.adjust` the events are those of the rows used and the coefficients
/// are the columns of `x`. `R.N` is computed from the log partial likelihoods
/// of `fit` and the number of rows of `data`.
///
/// # Errors
///
/// As [`estimate`] and [`predict`], and
/// An input error when `x` has a column count other than the fit's
/// coefficients, or the fit has no estimate (every coefficient `None`) while
/// `x` has columns.
pub fn from_fit(
    data: &SurvData<'_>,
    x: MatRef<'_, f64>,
    fitted: &CoxModelFit,
    cox: &Cox,
    opts: &FitOptions,
) -> Result<Royston> {
    check_lengths(&[("data", data.n_rows()), ("x", x.nrows())])?;
    fitted.check_input(data, x, Some(cox))?;
    if x.ncols() != fitted.coefficients.len() {
        return Err(Error::mismatch(format!(
            "x has {} columns but the fit has {} coefficients",
            x.ncols(),
            fitted.coefficients.len()
        )));
    }
    if x.ncols() > 0 && fitted.coefficients.iter().all(Option::is_none) {
        return Err(Error::fit("fit: the fit has no estimate"));
    }
    let eta = predict(
        &FittedModel::trusted(data, x, fitted, cox.clone()),
        CoxPredictType::LinearPredictor,
        None,
        &CoxPredictOptions::default(),
    )?
    .fit;
    let code = cox.get_cause().copied();
    let adjust = if opts.adjust {
        let timefixed = data.clone().with_timefix(*cox.get_timefix())?;
        let ev = timefixed.followup();
        let k = match (code, ev.n_codes()) {
            (None, 1) => 1,
            (Some(k), _) => k,
            (None, _) => {
                return Err(Error::missing(
                    "cause: the status has several codes, so the event code is required",
                ));
            }
        };
        Some(RoystonAdjustment {
            n_events: timefixed.cause(k)?.n_events() as f64,
            n_coef: fitted.coefficients.len(),
        })
    } else {
        None
    };
    let mut out = estimate(
        data,
        &eta,
        &RoystonOptions {
            timefix: *cox.get_timefix(),
            cause: code,
            ties: opts.ties,
            adjust,
            gonen_heller: opts.gonen_heller,
        },
    )?;
    if let (Some(l1), Some(l0)) = (
        fitted.log_partial_likelihood,
        fitted.null_log_partial_likelihood,
    ) {
        let n = data.n_rows() as f64;
        let lr = -2.0 * (l0 - l1);
        out.r_n = Some((-lr / n).exp_m1() / (2.0 * l0 / n).exp_m1());
    }
    Ok(out)
}
