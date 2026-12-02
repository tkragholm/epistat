use super::*;

fn level(hfaudd: Option<&str>) -> EducationLevel {
    education_level(&EducationRecord::new(hfaudd))
}

#[test]
fn the_main_group_table_is_sorted_and_reads_the_format() {
    assert!(main_groups::MAIN_GROUPS.windows(2).all(|w| w[0].0 < w[1].0));
    assert_eq!(hfaudd_main_group(0), Some(90));
    assert_eq!(hfaudd_main_group(1021), Some(10));
    assert_eq!(hfaudd_main_group(9999), Some(90));
    assert_eq!(hfaudd_main_group(-1), None);
    assert_eq!(hfaudd_main_group(70_000), None);
}

#[test]
fn education_levels_follow_the_rules_in_order() {
    assert_eq!(level(None), EducationLevel::Missing);
    assert_eq!(level(Some("9000")), EducationLevel::Missing);
    assert_eq!(level(Some("1021")), EducationLevel::UpperSecondary);
    // The same code with a leading zero is not a middle-school code, and its
    // main group, 10, is primary.
    assert_eq!(level(Some("01021")), EducationLevel::Primary);
    assert_eq!(level(Some("1031")), EducationLevel::UpperSecondary);
    // A main group number in place of a code.
    assert_eq!(level(Some("70")), EducationLevel::LongHigher);
    let imputed = EducationRecord::new(Some("1031")).with_source(Some("18"));
    assert_eq!(education_level(&imputed), EducationLevel::Missing);
    let given = EducationRecord::new(Some("123456")).with_main_group(Some(40));
    assert_eq!(education_level(&given), EducationLevel::ShortHigher);
    for (isced, expected) in [
        (Some(9), EducationLevel::LongHigher),
        (Some(6), EducationLevel::MediumHigher),
        (Some(3), EducationLevel::UpperSecondary),
        (Some(0), EducationLevel::Primary),
        (None, EducationLevel::Missing),
    ] {
        let record = EducationRecord::new(Some("123456")).with_isced(isced);
        assert_eq!(education_level(&record), expected, "{isced:?}");
    }
}

#[test]
fn levels_collapse_to_the_sepline_categories() {
    assert_eq!(
        EducationLevel::Vocational.category(),
        EducationCategory::Medium
    );
    assert_eq!(
        EducationLevel::Missing.category(),
        EducationCategory::NoneOrMissing
    );
    assert_eq!(EducationLevel::ALL.len(), 7);
}

#[test]
fn labels_parse_back() {
    for &level in EducationLevel::ALL {
        assert_eq!(level.label().parse::<EducationLevel>(), Ok(level));
    }
    for &group in Occupation::ALL {
        assert_eq!(group.to_string().parse::<Occupation>(), Ok(group));
    }
    assert!("Long".parse::<EducationCategory>().is_err());
}

#[test]
fn labour_market_and_occupation_place_410_differently() {
    assert_eq!(
        LabourMarket::from_socio13(Some("410")),
        LabourMarket::TemporarilyOut
    );
    assert_eq!(
        Occupation::from_socio13(Some("410")),
        Occupation::OutsideLabourMarket
    );
    assert_eq!(
        LabourMarket::from_socio13(Some("0310")),
        LabourMarket::MissingOther
    );
}

#[test]
fn parents_combine_by_rank_and_by_precedence() {
    assert_eq!(
        LabourMarket::combine(LabourMarket::WorkingStudying, LabourMarket::Retired),
        LabourMarket::Retired
    );
    assert_eq!(
        higher_ranked(EducationCategory::Short, EducationCategory::Long),
        EducationCategory::Long
    );
    assert_eq!(
        higher_ranked(Occupation::SelfEmployed, Occupation::HighLevelEmployee),
        Occupation::HighLevelEmployee
    );
}

#[test]
fn cohabitation_reads_the_family_type_first() {
    assert_eq!(
        Cohabitation::from_codes(Some("5"), Some("G")),
        Cohabitation::Single
    );
    assert_eq!(
        Cohabitation::from_codes(None, Some(" g ")),
        Cohabitation::Cohabiting
    );
    assert_eq!(
        Cohabitation::from_codes(Some("6"), Some("D")),
        Cohabitation::Unknown
    );
}

#[test]
fn ethnicity_reads_the_ancestry_type_only_without_a_country() {
    assert_eq!(
        Ethnicity::from_codes(Some("5104"), Some(1), None, None),
        Ethnicity::Western
    );
    assert_eq!(
        Ethnicity::from_codes(Some("5999"), None, None, None),
        Ethnicity::NonWestern
    );
    assert_eq!(
        Ethnicity::from_codes(Some(""), Some(1), Some("5999"), None),
        Ethnicity::CombinationBackground
    );
    assert_eq!(
        Ethnicity::from_codes(Some("5100"), None, Some("5100"), Some("")),
        Ethnicity::Danish
    );
    assert_eq!(
        Ethnicity::from_codes(None, Some(2), None, None),
        Ethnicity::Unknown
    );
}

#[test]
fn income_uses_the_three_years_before_the_index_and_rank_groups() {
    assert!(in_income_window(2009, 2010));
    assert!(in_income_window(2007, 2010));
    assert!(!in_income_window(2006, 2010));
    assert!(!in_income_window(2010, 2010));
    // Six values: the groups of ranks 0 to 5.
    let groups: Vec<_> = (0..6).map(|b| income_group(b, 6, INCOME_GROUPS)).collect();
    assert_eq!(groups, [1, 1, 2, 3, 4, 5].map(Some));
    assert_eq!(income_group(6, 6, 5), None);
    assert_eq!(income_group(0, 0, 5), None);
}
