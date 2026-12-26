# Changelog

## [0.5.0] - unreleased

Every specification reads a `Table` through named roles, `fit(&data)`, and keeps its slice and bound-data forms under `engine`. Setters take the names of the workspace's one vocabulary. A fit that did not converge is refused with the fit inside, `FitError::Refused`, unless its `policy` accepts it. Errors carry core's `Concept` codes, results keep their fields private behind accessors, and the prelude holds core's prelude and the crate's own types.

To upgrade, put the data in a `Table` (`Table::builder().col("name", values)`), set the columns and options with the specification's setters, and call `fit(&data)`; code that passes slices calls the same names under `engine`. Where a fit came back with a convergence flag, match `FitError::Refused` to read it, or accept it ahead with `policy(FitPolicy::strict().accept_non_convergence())`. Compare error codes with `Concept` values rather than strings, and read results through their accessors.

- Age, as-of joins, spans, Lexis splits, events, exposure periods, comorbidity, PRE2DUP and WTD have table doors, with dates as date columns.
- `ExposedOn` reads exposure on given days, and `CumulativeDose` the dose in given windows, from tables; `DoseCount` says whether a dose counts packs at dispensing or supply spread over its days. `Pieces::label`, `numbers` and `days` read a cut source's labels by name. `DateCol` is in the prelude.
- The person column is `id` and the birth column `birth_date`. Data operations refuse nulls.

## [Unreleased]

### Added

- `person_time::calendar_year_overlaps_with` and `YearOverlapOptions`: the split of an interval over calendar years with a cap on the last day that counts beside the floor, for a window of fixed length after an index date. `calendar_year_overlaps` calls it with no cap.
- `stays`: hospital stays from contacts sorted by person and start, joined when a contact starts within a transfer gap of the latest discharge of the stay in progress, with each stay's member contacts as consecutive rows, the stay of each contact, and `any`, `min`, `max`, `size` and `length` over the members. A contact with no discharge holds its stay open, and the stay's end is `None`. `merge_sorted_spans` runs the same sweep, with its results unchanged.
- `asof::as_of`: the row of the record in force for each query of a key and a date, by the policy `Before`, `OnOrBefore`, `After`, `OnOrAfter`, `Nearest` or `OnOrBeforeElseAfter`, with a maximum gap, the first or last record of a day, undated records skipped or in force from before every date, and comparison by day or by calendar year. `snapshots::at_index` and `snapshots::in_force` call it with two of its rules, with their results unchanged.
- `lpr::attendance`, behind the feature `denmark`: `attended_inpatient`, whether each LPR3 contact belongs to a stay of attended contacts joined within 4 hours that lasts at least 12 hours.
- `lookback::first_visible_day`: the first day of a person's history that a twin born in an older cohort would see, for emulating a truncated history in a cohort with a complete one; `lpr::ICD10_FIRST_YEAR`, 1994.
- `years_of_life`: follow-up from a birthday split into years of life, with observed days, death and emigration as exits (death wins a tie, a death after emigration is not an event), censoring at a register's coverage end and a flag for a second, earlier coverage end.
- `CodeSet::to_spec`, the set as a specification that `CodeSet::parse` reads back to an equal set, for showing or storing a code list.
- `costs`: the priority coalesce that prices register cost records by the first of an ordered list of price rules present on each record, with sums in the order polars adds in.
- `costs::denmark`, behind the feature `denmark`: the price columns and price rules of the DRG-grouped hospital files, the subsidy fields of the prescription register, the two versions of the health insurance register with their fee unit and the date of a fee week, and the sickness benefit case types for caring for an ill child.
- `education`, behind the feature `denmark`: the ladder of education states that enrolment and completion of a DISCED-15 main group imply, the `AFG_ART` exit codes of the enrolment register, and the route of a programme code (10th grade, STX, HF, HHX, HTX, EUD, EUX) with the date from which code 3325 means EUX.
- `municipality`, behind the feature `denmark`: the municipality of 2007 that a municipality code from before the reforms of 2003, 2006 and 2007 belongs to, every successor of the 13 that were divided, whether a code was in use in a year, and the province and region of a municipality, from Statistics Denmark's classifications and correspondence table.
- `age::completed_years` and `completed_months`: whole years and calendar months from a birth to a day, negative for a day before it.
- `asof::AsOf::tie_break`: columns that order the records of one day, so that the choice does not hang on the order of delivery.
- `pedigree::birth_interval`: the days since the first birth of the mother's previous delivery.
- `income::RealIncome` and `IncomeBefore`, behind the feature `denmark`: amounts in the prices of one year, optionally in another unit and clipped to quantiles within the year and further cells, and a person's mean income over the years before an index year.
- `lpr::record_numbers`: the join of the LPR2 tables by record number, which is unique within a year's files only, and a code for each contact that is its own over the years.
- `perinatal::ParityCount`: parities from registers that count the present delivery and from those that do not, on one scale.
- `phenotype::severe_chronic_disease::ListedDiagnoses`: the diagnoses of a table that are on the list, one row per person, code and day.
- `school::PupilYears` and `ClassMarks`, behind the feature `denmark`: a pupil's school years from the monthly absence rows, and a pupil's marks at one class level.
- `snapshots::Agreed`: the value that repeated rows agree on, gathered row by row or in parts.
- `income`, behind the feature `denmark`: the e-income type of care compensation under Serviceloven §42, the year it is counted twice in personal income, and `income_type_code`, which compares income types in any written form.
- `lpr`, behind the feature `denmark`: the rules of the Danish National Patient Register as data and as one function per rule. Diagnosis position rules and the rank used to keep one row per contact and code; referral, supplementary and disconfirmed rows; the length-of-stay inpatient rule; the diagnosis a supplementary row counts as, which is its parent in LPR3 and its own code in LPR2; LPR2 contact classes with the 2014 recoding of emergency room contacts; LPR3 emergency presentations and contact classes; admission modes in both schemas. A pipeline builds its own filters from the data, so that they can reach its file scans, and tests them against the functions.
- `lpr::shak`: SHAK hospital and department codes. `read_department` reads an LPR2 department column as the whole seven-character code or as the part after the hospital, and `SorTranslator` translates LPR3's SOR units to SHAK codes on a date through the SOR extract, walking up to a parent unit, and the organisation register, which also gives each department's main specialty.
- `school`, behind the feature `denmark`: the school years, months and grades of the Danish school absence register in the spellings the deliveries use, with the Danish month names and August as the first month of a school year, and `main_grade`, the grade with the most days in school, the higher on a tie.
- `sep::INCOME_YEARS`, `in_income_window`, `INCOME_GROUPS` and `income_group`: SEPLINE's income window and rank groups.
- `sep`, behind the feature `denmark`: Danish register codes classified by the SEPLINE guideline. Highest completed education (`HFAUDD`) in six levels and the four categories of SEPLINE Table 3, with the main groups of the Statistics Denmark format `AUDD_HOVED_E_L1L5_K`; `SOCIO13` in the four categories of Table 6 and eight occupational groups; cohabitation by Table 12 and ethnic background by Table 14; and the rank and precedence rules that combine two parents' values.
- `sep::LabourMarketRule`, `CohabitationRule` and `EthnicityRule`: SEPLINE's rules and one named variant of each, as code sets and as `from_socio13_by` and `from_codes_by`. The labour-market variant counts sickness benefit and leave (220) as temporarily out and 410 as missing or other; the cohabitation variant lets any recorded family type decide; the ethnicity variant reads the person's own country of origin and needs an immigrant or descendant ancestry type for a foreign one. `sep::Socio13Group`, `SOCIO13` in the thirteen groups of the classification and a missing category. The code sets of the SEPLINE rules are now named constants.
- `lpr::DiagnosisClass` and `diagnosis_class`: a register diagnosis code, ICD-10 with the `D` prefix or ICD-8, in five broad classes (psychiatric, pregnancy, injury, other Z codes, somatic), with the code sets as constants.
- `snapshots`: `at_index`, the yearly snapshot that describes a person on an index date, `agreed`, a value repeated rows agree on, and `in_force`, the spell of a register delivered as spells that applied in a given year.
- `strip_register_prefix`, a diagnosis code with the register's `D` prefix, dots and whitespace removed and every other character kept. `normalize_diagnosis_code` also drops other punctuation and anything before the first letter.
- `participation`, behind the feature `denmark`: five states of participation in education and work, NEET among them, read from enrolment and `SOCIO13` with two named choices, and from the weekly benefit codes of DREAM by SEPLINE Table 6, with DREAM's week columns.
- `perinatal`: bands of gestational age, birth weight, parity, maternal age and the five-minute Apgar score as data with a rule to test against, whether a birth is multiple, and, behind `denmark`, the recording era of the Danish Medical Birth Register.
- `phenotype::severe_chronic_disease`: the Danish paediatric code list of severe chronic disease (Kristensen 2012, Jensen 2019 and 2022) in twelve categories, with its six documented boundary differences from the published table, and `first_diagnoses`, which gives each person with a qualifying code the earliest qualifying date, its ICD-10 chapter and the categories met.
- `phenotype::code_list`: a case definition declared as ordered categories of code prefixes, where a code takes the first declared category with a prefix it starts with, and `first_events`, which gives each person the first qualifying event by date, with an undated event first, and then by category rank, with the categories of all their events. `CodeMap::first_match`, the first set in bit order that holds a code, and `CodeItemProblem::NotNormalized` for a prefix that the normalisation would change.
- `person_time::dominant_year` and `overlap_weighted_mean`, the two rules for giving an interval such as a year of life the value of the calendar years it overlaps.
- `relations::sibling_groups`, sibling groups from rows of parent links as the clusters of a cluster bootstrap: the smallest non-empty parent per role, groups of persons who share a mother or a father numbered by their smallest member, `sibling_group_label` for the label of a group and the person's own identifier for a person with no sibling. `relations::consistent_clusters` merges clusters that share a unit and labels each by its smallest member.
- `residence::EndReason::ALL`, the reasons in the order ties are resolved, and `EndReason::label`.
- `residence::Spells::new`, spells read from columns and refused unless they are sorted and disjoint within each person, as `resident_on` assumes.

### Changed

- `pedigree::delivery_order` and `multiple_birth_groups` sort contiguous keys, which makes them faster on large inputs. The results are the same.

## [0.2.0] - unreleased

The crate grows from person-time, spans and deflation into the main tools for register data: code sets, event definitions, comorbidity indices, drug exposure, Lexis splitting, pedigrees and residence spells. It also has one error type with stable codes.

### Breaking changes

- `RegisterError` is replaced by `epistat_register::Error`, a non-exhaustive enum. `Error::Input` wraps `epistat_core::InputError` where it held a string, and the other failures have named variants with codes starting `register.`. It is no longer `Eq`. `connected_components`, `merge_sorted_spans`, `MergedSpans::bounds` and the `CpiTable` methods return `Error`. Code that matched the message text reads `code()` through `epistat_core::Classify` instead.
- `MergedSpans`, `NormalizedDiagnosis` and `YearOverlap` are `#[non_exhaustive]`. Read their fields and do not build them with a struct literal.
- `person_time::days_from_civil`, `civil_from_days` and `year_from_days`, and `age::LeapBirthday`, are now re-exports of the functions and the type in `epistat_core::day`. Calls and paths that name them keep working, and the results are the same.
- The crate depends on `epistat-core`, `epistat-optim` and `epistat-stats`, and its minimum supported Rust version is 1.100, up from 1.85.
- `YearOverlap.calendar_year` is an `i64`, as the day counts are, where it was an `i32` that a year beyond its range turned into `i32::MAX`. Read it as `i64` or convert with `i32::try_from`.
- `age::birthday_on_age` takes and returns an `epistat_core::Day`, so the epoch of the date is part of its type: write `birthday_on_age(Day::from_unix_days(birth)?, age, rule)` and read `.unix_days()` for the count.
- `comorbidity::ComorbidityMap::score` refuses a NaN or infinite weight with `InputError::NotFinite`, where it returned a NaN or infinite score. Finite weights give the same score.

### Added

- A `prelude` module, a compiled example and a `From R` table (`Epi`, `popEpi`, `kinship2`, `AdhereR`, `comorbidity`, `heaven`) in the crate root docs, and a README example that is compiled as a doctest.
- `codes`, sets of codes written as prefixes and ranges (`CodeSet`), with classification of the distinct codes of a column, the levels of ATC and ICD-10, ICD-8 beside ICD-10, and crosswalks between them. A trailing `.x` marks a category prefix and an en dash joins a range as a hyphen does.
- `events`, the first event of a definition in a window, whether a person was already a case before it, and whether a second record confirms it.
- `comorbidity`, the Charlson index and the Elixhauser measure from diagnosis codes with look-back windows and hierarchy rules, using the ICD-10 coding of Quan et al. 2005 and the Danish ICD-8 and ICD-10 Charlson coding. The weights are those of Charlson 1987, Quan 2011 and van Walraven 2009.
- `exposure`, dispensings turned into periods of drug exposure and cumulative doses under assumptions the caller declares.
- `intervals`, intersection, difference, complement and clipping of per-key sets of half-open intervals.
- `lexis`, follow-up cut on integer days at calendar years, civil birthdays, periods and times since entry.
- `pedigree`, siblings, cousins, multiple births, family clusters and relatedness from the mother and father of each person.
- `residence`, residence spells and the end of observation from dated emigrations and immigrations.
- `wtd`, the parametric waiting time distribution and the duration of a prescription as a percentile of the time between redemptions, and `pre2dup`, drug use periods from each person's own pattern of purchases by the PRE2DUP method. Its `GroupParameters` and `GlobalParameters` have a hidden field: a literal of group parameters names every field and ends in `..GroupParameters::UNSET`, whose fields are NaN so that one left out is refused naming it, and a literal of global parameters ends in `..GlobalParameters::TANSKANEN_2015`.
- `age::birthday_on_age`, and `person_time::add_months` and `add_years`.
- `MergedSpans::bounds`, the start and end of each merged span.
- `Error`, with `CodeItemProblem`, `CrosswalkProblem` and `PedigreeProblem`, which implements `Classify`.
- `CpiTable::try_new`, which refuses an index that is not finite and positive and a year given twice with `InputError::Domain` at its row, where `CpiTable::new` keeps a zero index and lets the later of two rows win; `CpiTable::years`, the first and last year of the table; and `CpiTable::denmark` with the feature `denmark`.
- `age::age_at`, the age on a `Day` of a person born on a `Day`, beside `age_in_years` on day counts; `person_time::day_from_sas_seconds`, the `Day` and time of day of a SAS datetime; and `Day` re-exported at the crate root. SAS dates enter through `Day::from_sas_days` and `Day::from_sas_column`.
- `wtd::WtdFit` implements `epistat_core::Tidy`: its coefficient table names the parameters on the scale of estimation, without standard errors since the fit computes no information matrix, and its glance reports the log-likelihood, AIC and convergence.
- The types of other epistat crates and of faer that the public signatures name are re-exported from the crate root, wrapped errors under a crate-named alias such as `LinalgError`, so a caller needs no second dependency to use them.
- Each error variant's documentation starts with its code, and a test checks that every code is named.

### Deprecated

- `RegisterError`, an alias of `Error`, use `Error`. Deprecated items are removed in 0.3.0.
- `person_time::sas_days_to_unix`, `unix_days_to_sas`, `days_from_civil_sas`, `civil_from_days_sas` and `civil_from_sas_seconds`, the SAS date functions of 0.1 on bare `i64`, whose results a caller could pass where a Unix day is read: use `epistat_core::Day::from_sas_days`, `Day::sas_days`, `Day::from_civil` and `day_from_sas_seconds`. `sas_seconds_to_unix`, `unix_seconds_to_sas` and the two offsets stay.
- `CpiTable::new`, which keeps a zero index and lets the later of two rows for a year win, use `CpiTable::try_new`, which refuses both.
- Deprecated items are hidden from the documentation, and each deprecation note names the release that removes the item, 0.3.0.

### Results

No released result changes.

## [0.1.2] - 2026-11-19

- Added the SAS date epoch beside the Unix epoch in `person_time`, with conversions from SAS days and seconds.

## [0.1.1] - 2026-11-19

- Added `icd10`, which normalises ICD-10 diagnosis codes, including the Danish register prefix, and classifies them into the 22 chapters.
- Added `age`, age in whole years from a birth date under a named rule for the leap-day birthday.

## [0.1.0] - 2026-11-19

- First release: person-time split across calendar years, merging of overlapping intervals, connected components of rows that share a key, and deflation to constant prices with the `denmark` consumer price index feature.
