//! The calls on a Cox fit made from a table that take that table again: the
//! test of proportional hazards, the residuals and the curves for new rows.
//! Each binds the table under the fit's specification, so the caller builds
//! no [`SurvData`] or design matrix, and the engine checks by fingerprint
//! that the table is the one the fit was made from.

use epistat_core::Table;
use epistat_linalg::MatRef;

use super::design::{Cox, CoxModelFit};
use super::predict::{CoxSurvfitOptions, FittedModel, NewData, SurvCurves, survfit};
use super::residuals::{CoxResiduals, ResidualOptions, residuals};
use super::zph::{CoxZph, ZphOptions, ZphTransform, zph};
use crate::bind::{self, Bound, Kept};
use crate::error::{Error, Result};
use crate::fitted::StrataLabels;
use crate::surv::SurvData;

impl CoxModelFit {
    /// The test of proportional hazards of each term and of the model, as
    /// `cox.zph(fit, transform)`: `data` is the table the fit was made
    /// from. A term of several columns, such as a factor or a spline, is
    /// tested as one term, as `cox.zph` does by default.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table by
    /// [`Cox::fit`] (use [`zph`](crate::engine::cox::zph()) with its data and design),
    /// an input error when `data` is not the table of the fit, and the
    /// errors of [`zph`](crate::engine::cox::zph()).
    pub fn zph(&self, data: &Table<'_>, transform: ZphTransform) -> Result<CoxZph> {
        let names = self.names();
        let groups = self.groups.as_ref().map(|groups| {
            groups
                .iter()
                .map(|group| {
                    group
                        .names
                        .iter()
                        .filter_map(|name| names.iter().position(|n| n == name))
                        .collect()
                })
                .collect()
        });
        self.with_table(data, |spec, surv, x, _| {
            let options = ZphOptions {
                cox: spec.clone(),
                transform,
                groups,
                singledf: false,
            };
            zph(surv, x, self, &options)
        })
    }

    /// The residuals of the fit, as `residuals(fit, type)`: `data` is the
    /// table the fit was made from. One value per row of the table, or per
    /// event for the Schoenfeld kinds; a collapse by cluster or id sums over
    /// the fit's cluster column or, under [`Collapse::Id`], its id.
    ///
    /// [`Collapse::Id`]: super::Collapse::Id
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table by
    /// [`Cox::fit`] (use [`residuals`](crate::engine::cox::residuals()) with its data and
    /// design), an input error when `data` is not the table of the fit, and
    /// the errors of [`residuals`](crate::engine::cox::residuals()).
    pub fn residuals(&self, data: &Table<'_>, options: &ResidualOptions) -> Result<CoxResiduals> {
        self.with_table(data, |_, surv, x, _| residuals(surv, x, self, options))
    }

    /// The predicted survival curve of each row of `new`, as
    /// `survfit(fit, newdata)`: `data` is the table the fit was made from,
    /// and `new` holds the covariates, the stratum when the model has
    /// strata, and the offset when it has one, by the fit's column names.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for a fit not made from a table by
    /// [`Cox::fit`] (use [`survfit`](crate::engine::cox::survfit()) with a
    /// [`FittedModel`]); an input error when `data` is not the table of the
    /// fit, and for a column of `new` that is missing, of another kind or
    /// null, a level or stratum the fit did not see; and the errors of
    /// [`survfit`](crate::engine::cox::survfit()).
    pub fn survfit(
        &self,
        data: &Table<'_>,
        new: &Table<'_>,
        options: &CoxSurvfitOptions,
    ) -> Result<SurvCurves> {
        let coding = self.coding.as_ref().ok_or_else(not_from_table)?;
        let x_new = coding.apply(new)?;
        let offset = self
            .offset_column
            .as_deref()
            .map(|name| epistat_core::role::Role::new("offset", name).numeric(new))
            .transpose()?;
        self.with_table(data, |spec, surv, x, bound| {
            let stratum = match (spec.get_strata(), bound.strata()) {
                (Some(name), Some(coded)) => {
                    let labels = StrataLabels::of(name, *spec.get_code_order(), coded);
                    let stratum_of_row = labels
                        .codes(new)?
                        .into_iter()
                        .enumerate()
                        .map(|(row, code)| {
                            code.ok_or_else(|| {
                                Error::from(epistat_core::InputError::Missing {
                                    role: "strata",
                                    name: name.clone(),
                                    row,
                                })
                            })
                        })
                        .collect::<Result<Vec<u32>>>()?;
                    Some(stratum_of_row)
                }
                _ => None,
            };
            let model = FittedModel::new(self, surv, x)?;
            let mut rows = NewData::new(x_new.as_ref());
            rows.stratum = stratum.as_deref();
            rows.offset = offset.as_ref().map(epistat_core::Col::values);
            survfit(&model, &rows, options)
        })
    }

    /// `f` of the fit's specification and of `data` bound under it, as the
    /// fit bound it: the rows kept under its missing rule, the outcome and
    /// the design.
    fn with_table<R>(
        &self,
        data: &Table<'_>,
        f: impl FnOnce(&Cox, &SurvData<'_>, MatRef<'_, f64>, &Bound<'_>) -> Result<R>,
    ) -> Result<R> {
        let spec = self.record.table.as_deref().ok_or_else(not_from_table)?;
        let roles = spec.roles();
        let kept = Kept::rows(data, &roles.columns(), *spec.get_missing(), None)?;
        let bound = bind::bind(&roles, kept.table(data), None)?;
        let design = bound
            .design()
            .ok_or_else(|| Error::internal("a Cox specification has terms"))?;
        let surv = bound.data()?;
        f(spec, &surv, design.x(), &bound)
    }
}

/// The refusal of a call that needs the table of a fit made from one.
fn not_from_table() -> Error {
    Error::unsupported(
        "table",
        "the fit was not made from a table by Cox::fit, so the table cannot be bound again; \
         call the engine function with the data and design of the fit",
    )
}
