//! The data operations on slices, views and options.
//!
//! Each operation of the crate has a specification that reads a
//! [`Table`](epistat_core::Table) by column name, such as
//! [`AsOf`](crate::asof::AsOf) and [`MergeSpans`](crate::spans::MergeSpans).
//! The functions here are what those specifications call: they take sorted
//! rows in CSR layout, borrowed day columns and options structs, and return
//! row numbers. They use the same vocabulary as the specifications. A caller
//! that already holds sorted slices, or needs one call per person, uses them
//! directly.

pub use crate::age::{age_at, ages_at, birthday_on_age};
pub use crate::asof::{AsOfRule, Records, as_of, as_of_with};
pub use crate::comorbidity::{IndexTable, flags_at_index};
pub use crate::events::{EventRows, PersonWindows, evaluate};
pub use crate::exposure::{
    Dispensings, DoseMode, Pauses, PointTable, Supply, Windows, cumulative_dose, exposed_on,
    exposure_periods,
};
pub use crate::lexis::{labels, split_at, split_at_into};
pub use crate::person_time::{
    YearOverlapOptions, calendar_year_overlaps, calendar_year_overlaps_with, dominant_year,
    overlap_weighted_mean,
};
pub use crate::pre2dup::engine::{Purchases, drug_use_periods};
pub use crate::spans::{
    InstantUnit, MergedSpans, merge_sorted_day_spans, merge_sorted_instant_spans,
    merge_sorted_spans,
};
pub use crate::wtd::engine::{fit_waiting_times, waiting_times};
