//! Income from the Danish registers: amounts of different years in the prices
//! of one ([`RealIncome`]), a person's income before an index year
//! ([`IncomeBefore`]), and facts of the registers that a study has to correct
//! for.
//!
//! # Compensation for lost earnings
//!
//! Compensation for lost earnings to a parent caring for a seriously ill or
//! disabled child (Serviceloven §42) is paid as A-income and reported to the
//! e-income register (eIndkomst). From 1 January 2017 it has its own income
//! type, [`CARE_COMPENSATION_INCOME_TYPE`] \[1\]; before, it was reported as
//! ordinary pay. Statistics Denmark's tax-free cash assistance (`KONTSKFRI`),
//! a part of total personal income (`PERINDKIALT_13`), also held it until it
//! was removed from 2018 \[2\], so in [`CARE_COMPENSATION_DOUBLE_COUNT_YEAR`]
//! the compensation is in personal income twice.
//!
//! # References
//!
//! 1. Statistics Denmark. VMO_INDKOMST_ART_KODE: Indkomst art kode.
//! 2. Statistics Denmark. KONTSKFRI: Skattefri kontanthjaelp.

mod table;

pub use table::{ClippedTo, IncomeBefore, IncomeBeforeRows, RealIncome, RealIncomeRows};

/// The e-income income type (`VMO_INDKOMST_ART_KODE`) of compensation for
/// lost earnings under Serviceloven §42, as the register writes it.
pub const CARE_COMPENSATION_INCOME_TYPE: &str = "0105";

/// The first calendar year in which the compensation has its own income type.
pub const CARE_COMPENSATION_FIRST_YEAR: i32 = 2017;

/// The calendar year in which the compensation is counted twice in total
/// personal income.
pub const CARE_COMPENSATION_DOUBLE_COUNT_YEAR: i32 = 2017;

/// An e-income income type as its digits without leading zeros, so that the
/// same code read as `"0105"`, `" 105 "`, `"105.0"` or the number 105 compares
/// equal: surrounding whitespace is trimmed, a decimal point followed only by
/// zeros is dropped, and then leading zeros.
#[must_use]
pub fn income_type_code(code: &str) -> &str {
    let code = code.trim();
    let code = match code.rfind('.') {
        Some(dot) if code[dot + 1..].bytes().all(|b| b == b'0') => &code[..dot],
        _ => code,
    };
    code.trim_start_matches('0')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn income_types_compare_in_any_written_form() {
        for form in ["0105", " 105 ", "105.0", "105.", "105"] {
            assert_eq!(income_type_code(form), "105", "{form:?}");
        }
        assert_eq!(income_type_code(CARE_COMPENSATION_INCOME_TYPE), "105");
        assert_eq!(income_type_code("10.50"), "10.50");
        assert_eq!(income_type_code("000"), "");
    }
}
