//! `epistat::Error` keeps the code, the origin and the type of the error it
//! holds, for a failed fit, a refused fit and errors of core and of a crate.

use epistat::Error;
use epistat::core::{Classify, Concept, Refusal};
use epistat::prelude::*;

fn data() -> Table<'static> {
    Table::builder()
        .col("dead", [false, false, true, true])
        .col("dose", [1.0, 2.0, 3.0, 4.0])
        .build()
        .expect("a table")
}

#[test]
fn a_failed_fit_keeps_the_crates_error() {
    let fit = Glm::binomial(Link::Logit)
        .outcome("alive")
        .terms("dose")
        .fit(&data());
    let error = Error::from(fit.expect_err("no column alive"));
    assert_eq!(error.code(), Concept::NoColumn);
    assert!(error.downcast_ref::<epistat::glm::Error>().is_some());
    assert!(error.to_string().contains("alive"), "{error}");
}

#[test]
fn a_refused_fit_keeps_its_refusal_and_origin() {
    // The dose separates the outcomes completely.
    let fit = Glm::binomial(Link::Logit)
        .outcome("dead")
        .terms("dose")
        .fit(&data());
    let Err(FitError::Refused(refused)) = fit else {
        panic!("separation is refused by default");
    };
    let expected = refused.refusal().clone();
    let error = Error::from(FitError::<GlmFit, epistat::glm::Error>::Refused(refused));
    assert_eq!(error.code(), Concept::Separation);
    assert_eq!(error.code(), expected.code());
    assert_eq!(error.origin(), "epistat-glm");
    assert_eq!(error.downcast_ref::<Refusal>(), Some(&expected));
}

#[test]
fn a_core_error_keeps_its_code() {
    let built = Table::builder()
        .col("a", [1.0, 2.0])
        .col("b", [1.0, 2.0, 3.0])
        .build();
    let error = Error::from(built.expect_err("columns of two lengths"));
    assert_eq!(error.code(), Concept::Length);
    assert_eq!(error.origin(), "epistat-core");
}

#[cfg(feature = "frame")]
#[test]
fn a_frame_error_converts() {
    use epistat::frame::{Frame, Join};
    let table = Table::builder().col("id", [1, 1]).build().expect("a table");
    let joined = table.join(&table, &Join::lookup(&["id"]));
    let error = Error::from(joined.expect_err("an id that repeats"));
    assert_eq!(error.code(), Concept::Duplicate);
    assert_eq!(error.origin(), "epistat-frame");
}

#[cfg(feature = "arrow")]
#[test]
fn an_arrow_error_converts() {
    fn read() -> Result<(), Error> {
        Err(epistat::arrow::Error::ColumnType {
            column: "x".to_owned(),
            data_type: "Utf8View".to_owned(),
        })?;
        Ok(())
    }
    let error = read().expect_err("an Arrow type no table holds");
    assert_eq!(error.code(), Concept::ColumnKind);
    assert_eq!(error.origin(), "epistat-arrow");
}
