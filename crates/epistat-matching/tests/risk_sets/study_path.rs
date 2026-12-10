//! The risk-set matching of two downstream register studies, pinned to its
//! bits.
//!
//! [`run_matching`] is the studies' matching with its record type and
//! risk-set policy: two transition jobs, sex and municipality, then
//! sex and region for the cases the first pass left unmatched with the
//! comparators it used removed, residence spells, comparators censored at
//! their own eligibility end, the fractional anchor-unit weights and their
//! effective sample sizes. The first study matches 1:4 with fallbacks 3, 2
//! and 1 and calipers of 1,826 days on both parents' birth days with unknown
//! matching unknown; the second matches 1:4 with fallbacks 3 and 2 and no
//! caliper, its
//! residence read from emigration dates. Both use a 30-day birth window and an
//! age limit of 6 years. A change that moves a hash moves the matched sets of
//! both studies, so a port of these calls to new names must reproduce every
//! hash.
//!
//! The hashes were recorded on aarch64 macOS and are asserted only there.
//! Elsewhere the test computes them and, when `EPISTAT_HASH_OUT` is set,
//! appends them to that file. Print them with
//! `STUDY_PATH_PRINT=1 cargo test --test risk_sets study_path:: -- --nocapture`.

use epistat_core::Seed;
use epistat_matching::engine::{
    AtRiskSpan, DefaultRiskSetPolicy, MatchWeightMethod, RiskSetPolicy, match_weights_from_pairs,
    pair_weights_from_pairs,
};
use std::collections::{HashMap, HashSet};

use epistat_core::{Codes, Day};
use epistat_matching::Constraint;
use epistat_matching::constraints::{CaliperMissing, ResidenceSpell, caliper_on_field};
use epistat_matching::delegate_matching_record;
use epistat_matching::engine::PassOutcome;
use epistat_matching::engine::{
    AgeLimitYears, BaseRecord, BirthDateWindowDays, MatchJob, MatchRatio, MatchedPair,
    MatchingRecord, RoleTransitionRecord,
};
use epistat_matching::engine::{DateCol, Residence, RiskSetCohort, SpellEnd};
use epistat_matching::engine::{PairWeightTable, UnitRole, UnitWeightTable};
use epistat_matching::risk_set::{self, AgeLimit, Pass, PassSeeds, Ratio};
use epistat_stats::weighted::effective_sample_size;
use epistat_testkit::{Fingerprint, SplitMix64};
use std::num::NonZeroU32;

struct CohortRow {
    person_id: String,
    birth_date: Day,
    sex: String,
    municipality: String,
    region: String,
    first_scd_date: Option<Day>,
    death_date: Option<Day>,
    emigration_date: Option<Day>,
    exposed: bool,
    comparator_eligible_until: Option<Day>,
    numerics: Vec<(String, f64)>,
}

struct MatchConfig {
    seed: u64,
    ratio: usize,
    fallback_ratios: Vec<usize>,
    birth_window_days: i32,
    age_limit_years: u8,
    calipers: Vec<(String, f64)>,
    caliper_missing: CaliperMissing,
}

struct MatchedPairRow {
    exposed_id: String,
    control_id: String,
    match_type: &'static str,
    match_ratio: i32,
}

struct MatchOutput {
    pairs: Vec<MatchedPairRow>,
    passes: [(usize, usize); 2],
    unit_weights: UnitWeightTable,
    pair_weights: PairWeightTable,
    effective_sample_sizes: [Option<f64>; 3],
    unit_weight_total: f64,
    /// The person ids in text order, the label of each code.
    labels: Vec<String>,
}

struct Person {
    base: BaseRecord,
    unexposed: bool,
    eligible_until: Option<Day>,
}

type Member = RoleTransitionRecord<Person>;

impl MatchingRecord for Person {
    delegate_matching_record!(base);
}

struct PassPolicy<'a> {
    matched_case_ids: &'a HashSet<u32>,
    used_control_ids: &'a HashSet<u32>,
}

impl RiskSetPolicy<Member> for PassPolicy<'_> {
    fn is_case_eligible(&self, row: &Member, age_limit_years: Option<u8>) -> bool {
        !row.unexposed
            && !self.matched_case_ids.contains(&row.id())
            && DefaultRiskSetPolicy.is_case_eligible(row, age_limit_years)
    }

    fn is_control_at_risk(&self, case: &Member, control: &Member, case_event_date: Day) -> bool {
        !self.used_control_ids.contains(&control.id())
            && control
                .eligible_until
                .is_none_or(|until| until > case_event_date)
            && DefaultRiskSetPolicy.is_control_at_risk(case, control, case_event_date)
    }

    fn control_at_risk_span(&self, control: &Member) -> Option<AtRiskSpan> {
        Some(if self.used_control_ids.contains(&control.id()) {
            AtRiskSpan::Never
        } else {
            AtRiskSpan::of_default_rule(control).ending_by(control.eligible_until)
        })
    }
}

fn make_member(row: &CohortRow, code: u32) -> Member {
    let mut record = BaseRecord::new(code, row.birth_date);
    record.strata = HashMap::with_capacity(3);
    record.strata.insert("sex".to_string(), row.sex.clone());
    record
        .strata
        .insert("municipality".to_string(), row.municipality.clone());
    record
        .strata
        .insert("region".to_string(), row.region.clone());
    for (name, value) in &row.numerics {
        record = record.with_numeric(name, *value);
    }
    if let Some(d) = row.death_date {
        record = record.with_death_date(d);
    }
    if let Some(d) = row.emigration_date {
        record = record.with_emigration_date(d);
    }
    let person = Person {
        unexposed: !row.exposed,
        eligible_until: row.comparator_eligible_until,
        base: record,
    };
    RoleTransitionRecord::from_record(person, row.first_scd_date)
}

fn matched_rows(
    outcome: &PassOutcome,
    match_type: &'static str,
    labels: &[String],
) -> Vec<MatchedPairRow> {
    let mut ratio_by_case: HashMap<u32, i32> = HashMap::new();
    for pair in outcome.pairs() {
        *ratio_by_case.entry(pair.case_id).or_insert(0) += 1;
    }
    outcome
        .pairs()
        .iter()
        .map(|pair| MatchedPairRow {
            exposed_id: labels[pair.case_id as usize].clone(),
            control_id: labels[pair.control_id as usize].clone(),
            match_type,
            match_ratio: ratio_by_case[&pair.case_id],
        })
        .collect()
}

fn run_matching(
    rows: &[CohortRow],
    spells: Option<&HashMap<String, Vec<ResidenceSpell>>>,
    cfg: &MatchConfig,
) -> MatchOutput {
    let calipers = || {
        cfg.calipers
            .iter()
            .map(|(field, window)| {
                caliper_on_field::<Member>(field, *window).on_missing(cfg.caliper_missing)
            })
            .collect::<Vec<_>>()
    };
    let ratio = MatchRatio::new(cfg.ratio).expect("ratio");
    let fallback: Vec<MatchRatio> = cfg
        .fallback_ratios
        .iter()
        .filter_map(|&r| MatchRatio::new(r))
        .collect();
    let birth_window = BirthDateWindowDays::new(cfg.birth_window_days).expect("window");
    let age_limit = AgeLimitYears::new(cfg.age_limit_years).expect("age limit");
    let no_ids = HashSet::new();
    // The records carry the codes of the person ids, in their text order.
    let ids: Vec<String> = rows.iter().map(|r| r.person_id.clone()).collect();
    let codes = Codes::from_labels(&ids).expect("fewer than 2^32 people");
    let cohort: Vec<Member> = rows
        .iter()
        .zip(codes.codes())
        .map(|(row, &code)| make_member(row, code))
        .collect();
    let periods: HashMap<u32, Vec<ResidenceSpell>> = match spells {
        Some(spells) => spells
            .iter()
            .map(|(person, periods)| (codes.code_of(person).expect("a person"), periods.clone()))
            .collect(),
        None => cohort
            .iter()
            .filter_map(|m| {
                m.emigration_date().map(|e| {
                    (
                        m.id(),
                        vec![ResidenceSpell {
                            from: None,
                            to: Some(e),
                        }],
                    )
                })
            })
            .collect(),
    };
    let resident = |record: &Member| periods.get(&record.id()).map(Vec::as_slice);

    let pass1 = MatchJob::new_transition(&cohort, Seed(cfg.seed))
        .with_ratio(ratio)
        .with_ratio_fallback(fallback.clone())
        .with_birth_window(birth_window)
        .with_age_limit(age_limit)
        .with_exact_matches(["sex", "municipality"])
        .with_alive_check()
        .with_resident_spells(resident)
        .with_constraints(calipers())
        .with_risk_set_policy(PassPolicy {
            matched_case_ids: &no_ids,
            used_control_ids: &no_ids,
        })
        .run()
        .expect("a valid job");
    let labels = codes.labels();
    let matched: HashSet<u32> = pass1.pairs().iter().map(|p| p.case_id).collect();
    let used: HashSet<u32> = pass1.pairs().iter().map(|p| p.control_id).collect();
    let mut pairs = matched_rows(&pass1, "municipality", labels);
    let mut passes = [(pass1.matched_cases(), pass1.unmatched_cases()), (0, 0)];
    if pass1.unmatched_cases() > 0 && !cohort.is_empty() {
        let pass2 = MatchJob::new_transition(&cohort, Seed(cfg.seed.wrapping_add(1)))
            .with_ratio(ratio)
            .with_ratio_fallback(fallback)
            .with_birth_window(birth_window)
            .with_age_limit(age_limit)
            .with_exact_matches(["sex", "region"])
            .with_alive_check()
            .with_resident_spells(resident)
            .with_constraints(calipers())
            .with_risk_set_policy(PassPolicy {
                matched_case_ids: &matched,
                used_control_ids: &used,
            })
            .run()
            .expect("a valid job");
        passes[1] = (pass2.matched_cases(), pass2.unmatched_cases());
        pairs.extend(matched_rows(&pass2, "region", labels));
    }
    finish(pairs, passes, labels.to_vec())
}

/// The weights and diagnostics of the pairs, as the studies compute them.
fn finish(
    pairs: Vec<MatchedPairRow>,
    passes: [(usize, usize); 2],
    labels: Vec<String>,
) -> MatchOutput {
    let code = |label: &str| {
        let at = labels.binary_search_by(|known| known.as_str().cmp(label));
        u32::try_from(at.expect("a person")).expect("fewer than 2^32 people")
    };
    let matched_pairs: Vec<MatchedPair> = pairs
        .iter()
        .map(|row| MatchedPair::new(code(&row.exposed_id), code(&row.control_id)))
        .collect();
    let method = MatchWeightMethod::CaseUnitControlFractional;
    let unit_weights = match_weights_from_pairs(&matched_pairs, method).to_table();
    let pair_weights = pair_weights_from_pairs(&matched_pairs, method).to_table();
    let role = |role: UnitRole| {
        unit_weights
            .rows()
            .iter()
            .filter(move |row| row.role() == role)
            .map(epistat_matching::engine::UnitWeightRow::match_weight)
    };
    let effective_sample_sizes = [
        effective_sample_size(&role(UnitRole::Case).collect::<Vec<_>>()).expect("weights"),
        effective_sample_size(&role(UnitRole::Control).collect::<Vec<_>>()).expect("weights"),
        effective_sample_size(
            &unit_weights
                .rows()
                .iter()
                .map(epistat_matching::engine::UnitWeightRow::analysis_weight)
                .collect::<Vec<_>>(),
        )
        .expect("weights"),
    ];
    let unit_weight_total = unit_weights
        .rows()
        .iter()
        .map(epistat_matching::engine::UnitWeightRow::match_weight)
        .sum();
    MatchOutput {
        pairs,
        passes,
        unit_weights,
        pair_weights,
        effective_sample_sizes,
        unit_weight_total,
        labels,
    }
}

/// [`run_matching`] through the risk-set door: one cohort of columns, two
/// passes, residence from the spells or, without them, from the emigration
/// dates, and the pass seeds of `pass_seeds`.
fn run_door(
    rows: &[CohortRow],
    spells: Option<&HashMap<String, Vec<ResidenceSpell>>>,
    cfg: &MatchConfig,
    pass_seeds: PassSeeds,
) -> MatchOutput {
    let ids: Vec<&str> = rows.iter().map(|r| r.person_id.as_str()).collect();
    let birth: Vec<Day> = rows.iter().map(|r| r.birth_date).collect();
    let dates = |f: fn(&CohortRow) -> Option<Day>| rows.iter().map(f).collect::<Vec<_>>();
    let index = dates(|r| r.first_scd_date);
    let death = dates(|r| r.death_date);
    let emigration = dates(|r| r.emigration_date);
    let until = dates(|r| r.comparator_eligible_until);
    let exposed: Vec<bool> = rows.iter().map(|r| r.exposed).collect();
    let text = |f: fn(&CohortRow) -> &str| rows.iter().map(f).collect::<Vec<_>>();
    let sex = text(|r| &r.sex);
    let municipality = text(|r| &r.municipality);
    let region = text(|r| &r.region);
    let mut builder = RiskSetCohort::builder(&ids, DateCol::days(&birth))
        .index_date(DateCol::days(&index))
        .can_be_case(&exposed)
        .comparator_until(DateCol::days(&until))
        .death_date(DateCol::days(&death))
        .categorical("sex", &sex)
        .categorical("municipality", &municipality)
        .categorical("region", &region);
    let numerics: Vec<(String, Vec<Option<f64>>)> = cfg
        .calipers
        .iter()
        .map(|(field, _)| {
            let values = rows
                .iter()
                .map(|r| {
                    r.numerics
                        .iter()
                        .find(|(name, _)| name == field)
                        .map(|(_, value)| *value)
                })
                .collect();
            (field.clone(), values)
        })
        .collect();
    for (name, values) in &numerics {
        builder = builder.numeric(name, values);
    }
    let unix = Day::unix_days;
    let mut spell_person = Vec::new();
    let mut spell_from = Vec::new();
    let mut spell_to = Vec::new();
    if let Some(spells) = spells {
        let mut people: Vec<_> = spells.iter().collect();
        people.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (person, periods) in people {
            for period in periods {
                spell_person.push(person.as_str());
                spell_from.push(period.from.map(unix));
                spell_to.push(period.to.map(unix));
            }
        }
    }
    builder = builder.residence(match spells {
        Some(_) => Residence::spells(
            &spell_person,
            DateCol::unix_days(&spell_from),
            DateCol::unix_days(&spell_to),
            SpellEnd::Exclusive,
        ),
        None => Residence::until_emigration(DateCol::days(&emigration)),
    });
    let cohort = builder.build().expect("a valid cohort");

    let tiers: Vec<u32> = std::iter::once(cfg.ratio)
        .chain(cfg.fallback_ratios.iter().copied())
        .map(|n| u32::try_from(n).expect("small ratio"))
        .collect();
    let ratio = Ratio::Tiers(
        tiers
            .into_iter()
            .map(|n| NonZeroU32::new(n).expect("ratio is not 0"))
            .collect(),
    );
    let mut constraints = vec![Constraint::birth_window(
        u32::try_from(cfg.birth_window_days).expect("window is not negative"),
    )];
    constraints.extend(
        cfg.calipers.iter().map(|(field, width)| {
            Constraint::within(field, *width).on_missing(cfg.caliper_missing)
        }),
    );
    let options = risk_set::Options {
        passes: vec![
            Pass::new("municipality", ["sex", "municipality"]),
            Pass::new("region", ["sex", "region"]),
        ],
        constraints,
        age_limit: Some(AgeLimit::civil_years(cfg.age_limit_years)),
        pass_seeds,
        ..risk_set::Options::new(Seed(cfg.seed), ratio)
    };
    let matched = risk_set::match_cases(&cohort, &options).expect("a valid match");

    let table = matched.pair_table().expect("risk sets are pairs");
    let pass_name = ["municipality", "region"];
    let pairs = (0..table.len())
        .map(|i| MatchedPairRow {
            exposed_id: ids[table.focal()[i] as usize].to_string(),
            control_id: ids[table.control()[i] as usize].to_string(),
            match_type: pass_name[usize::from(table.pass()[i])],
            match_ratio: i32::try_from(matched.set_size(table.set()[i])).expect("small set"),
        })
        .collect();
    let mut passes = [(0, 0); 2];
    for (summary, slot) in matched.passes().iter().zip(&mut passes) {
        *slot = (summary.matched(), summary.unmatched());
    }
    assert_eq!(
        matched.sets().len() + matched.unmatched().len(),
        matched.n_focal(),
        "a case is unaccounted for"
    );
    let mut labels: Vec<String> = ids.iter().map(|id| (*id).to_string()).collect();
    labels.sort_unstable();
    finish(pairs, passes, labels)
}

/// A birth cohort over 16 years with about 9% cases diagnosed in their first
/// six years, a few other diagnoses, deaths, emigrations and comparator
/// eligibility ends, parents' birth days with some unknown, and residence
/// spells with a gap for some.
fn cohort(n: usize, seed: u64) -> (Vec<CohortRow>, HashMap<String, Vec<ResidenceSpell>>) {
    let mut stream = SplitMix64::new(seed);
    let base = Day::civil(2000, 1, 1).expect("valid");
    let after = |date: Day, days: u64| {
        date.checked_add_days(i64::try_from(days).expect("a day count"))
            .expect("in range")
    };
    let mut spells = HashMap::new();
    let rows = (0..n)
        .map(|i| {
            let person_id = format!(
                "{:010}",
                (i as u64).wrapping_mul(2_654_435_761) % 9_999_999_967
            );
            let birth_date = after(base, stream.below(5_800));
            let municipality = stream.below(14);
            let exposed = stream.below(1_000) < 90;
            let other = stream.below(1_000) < 40;
            let first_scd_date =
                (exposed || other).then(|| after(birth_date, 200 + stream.below(1_900)));
            let death_date =
                (stream.below(1_000) < 15).then(|| after(birth_date, 300 + stream.below(4_000)));
            let emigration_date =
                (stream.below(1_000) < 25).then(|| after(birth_date, 300 + stream.below(4_000)));
            let comparator_eligible_until =
                (stream.below(1_000) < 30).then(|| after(birth_date, 300 + stream.below(4_000)));
            let mother = 9_000.0 + (stream.below(6_000) as f64);
            let father = mother - 800.0 + (stream.below(2_400) as f64);
            let mut numerics = Vec::new();
            if stream.below(100) >= 2 {
                numerics.push(("mother_birth_day".to_string(), mother));
            }
            if stream.below(100) >= 8 {
                numerics.push(("father_birth_day".to_string(), father));
            }
            if stream.below(100) < 6 {
                let leave = after(birth_date, 100 + stream.below(2_000));
                let back = after(leave, 30 + stream.below(700));
                spells.insert(
                    person_id.clone(),
                    vec![
                        ResidenceSpell {
                            from: None,
                            to: Some(leave),
                        },
                        ResidenceSpell {
                            from: Some(back),
                            to: None,
                        },
                    ],
                );
            }
            CohortRow {
                person_id,
                birth_date,
                sex: if stream.below(2) == 0 { "1" } else { "2" }.to_string(),
                municipality: format!("{:03}", 101 + municipality),
                region: format!("R{}", municipality % 5),
                first_scd_date,
                death_date,
                emigration_date,
                exposed,
                comparator_eligible_until,
                numerics,
            }
        })
        .collect();
    (rows, spells)
}

struct Hash(Fingerprint);

impl Hash {
    fn new() -> Self {
        Self(Fingerprint::new())
    }

    fn word(&mut self, value: u64) {
        self.0 = std::mem::take(&mut self.0).u64(value);
    }

    fn text(&mut self, text: &str) {
        self.word(text.len() as u64);
        for byte in text.bytes() {
            self.word(u64::from(byte));
        }
    }

    fn o(&mut self, value: Option<f64>) {
        let value = value.filter(|v| !v.is_nan());
        self.0 = std::mem::take(&mut self.0).option_f64(value);
    }

    fn f(&mut self, value: f64) {
        self.o(Some(value));
    }

    fn finish(&self) -> u64 {
        self.0.finish()
    }
}

fn digest(output: &MatchOutput) -> [u64; 3] {
    let mut pairs = Hash::new();
    for (matched, unmatched) in output.passes {
        pairs.word(matched as u64);
        pairs.word(unmatched as u64);
    }
    for row in &output.pairs {
        pairs.text(&row.exposed_id);
        pairs.text(&row.control_id);
        pairs.text(row.match_type);
        pairs.word(u64::from(row.match_ratio.unsigned_abs()));
    }
    let mut units = Hash::new();
    let label = |code: u32| output.labels[code as usize].as_str();
    for row in output.unit_weights.rows() {
        units.text(label(row.unit_id()));
        units.word(u64::from(row.role() == UnitRole::Case));
        units.f(row.match_weight());
        units.o(row.sampling_weight());
        units.f(row.analysis_weight());
    }
    for row in output.pair_weights.rows() {
        units.text(label(row.case_id()));
        units.text(label(row.control_id()));
        units.f(row.pair_weight());
    }
    let mut diagnostics = Hash::new();
    output
        .effective_sample_sizes
        .iter()
        .for_each(|&ess| diagnostics.o(ess));
    diagnostics.f(output.unit_weight_total);
    diagnostics.word(output.pairs.len() as u64);
    [pairs.finish(), units.finish(), diagnostics.finish()]
}

/// The configurations of the two studies.
fn study_configs() -> (MatchConfig, MatchConfig) {
    let study_one = MatchConfig {
        seed: 20_260_819,
        ratio: 4,
        fallback_ratios: vec![3, 2, 1],
        birth_window_days: 30,
        age_limit_years: 6,
        calipers: vec![
            ("mother_birth_day".to_string(), 1_826.0),
            ("father_birth_day".to_string(), 1_826.0),
        ],
        caliper_missing: CaliperMissing::MatchMissing,
    };
    let study_two = MatchConfig {
        seed: 42,
        ratio: 4,
        fallback_ratios: vec![3, 2],
        birth_window_days: 30,
        age_limit_years: 6,
        calipers: Vec::new(),
        caliper_missing: CaliperMissing::Refuse,
    };
    (study_one, study_two)
}

/// The study cohort, with at least one unknown parent.
fn study_cohort() -> (Vec<CohortRow>, HashMap<String, Vec<ResidenceSpell>>) {
    let (rows, spells) = cohort(8_000, 20_261_126);
    assert!(
        rows.iter().any(|row| !row
            .numerics
            .iter()
            .any(|(name, _)| name == "father_birth_day")),
        "no unknown parent"
    );
    (rows, spells)
}

/// The hashes of both studies, run by `run`.
fn cases_by(
    run: impl Fn(
        &[CohortRow],
        Option<&HashMap<String, Vec<ResidenceSpell>>>,
        &MatchConfig,
    ) -> MatchOutput,
) -> Vec<(&'static str, u64)> {
    let (rows, spells) = study_cohort();
    let (study_one, study_two) = study_configs();
    let mut out = Vec::new();
    let one = run(&rows, Some(&spells), &study_one);
    let two = run(&rows, None, &study_two);
    for (output, names) in [
        (
            &one,
            [
                "study_one/pairs",
                "study_one/weights",
                "study_one/diagnostics",
            ],
        ),
        (
            &two,
            [
                "study_two/pairs",
                "study_two/weights",
                "study_two/diagnostics",
            ],
        ),
    ] {
        assert!(output.passes[1].0 > 0, "the region pass matched no case");
        for (name, hash) in names.into_iter().zip(digest(output)) {
            out.push((name, hash));
        }
    }
    out
}

fn cases() -> Vec<(&'static str, u64)> {
    cases_by(run_matching)
}

const GOLDEN: &[(&str, u64)] = &[
    ("study_one/pairs", 0x1459_5733_1c01_5fe0),
    ("study_one/weights", 0x82de_0844_97ab_1e01),
    ("study_one/diagnostics", 0xc32e_b716_d188_d621),
    ("study_two/pairs", 0x9eb0_036c_8379_99bb),
    ("study_two/weights", 0x1697_4375_9811_e9d8),
    ("study_two/diagnostics", 0x49ca_23ac_d671_a092),
];

#[test]
fn study_paths_are_bit_identical_to_the_recorded_hashes() {
    let current = cases();
    for (name, hash) in &current {
        epistat_testkit::hash_out(name, *hash);
    }
    if std::env::var_os("STUDY_PATH_PRINT").is_some() {
        for (name, hash) in &current {
            println!(
                "    (\"{name}\", 0x{:04x}_{:04x}_{:04x}_{:04x}),",
                hash >> 48,
                (hash >> 32) & 0xffff,
                (hash >> 16) & 0xffff,
                hash & 0xffff
            );
        }
    }
    if epistat_testkit::RECORDED_PLATFORM {
        assert_eq!(current.as_slice(), GOLDEN);
    }
}

/// The risk-set door with legacy pass seeds gives both studies' recorded
/// matched sets, weights and diagnostics: matching drawn with the old seed
/// rule can be reproduced through it.
#[test]
fn the_door_with_legacy_pass_seeds_reproduces_the_recorded_hashes() {
    let door = cases_by(|rows, spells, cfg| run_door(rows, spells, cfg, PassSeeds::Legacy));
    assert_eq!(door, cases(), "the door and the transition jobs differ");
    if epistat_testkit::RECORDED_PLATFORM {
        assert_eq!(door.as_slice(), GOLDEN);
    }
}

/// The door's default pass seeds, `replicate_seed(seed, k)`, give other
/// matched sets, recorded here.
const DOOR_GOLDEN: &[(&str, u64)] = &[
    ("study_one/pairs", 0x0f6f_0b59_ccf6_ce14),
    ("study_one/weights", 0xa305_19f5_afd9_51b2),
    ("study_one/diagnostics", 0xd64b_d17e_a1df_4e95),
    ("study_two/pairs", 0xee74_1776_aeff_25e3),
    ("study_two/weights", 0xb0c8_d835_298f_0605),
    ("study_two/diagnostics", 0xd671_dfb8_2b33_d164),
];

#[test]
fn the_door_with_replicate_pass_seeds_gives_its_recorded_hashes() {
    let door = cases_by(|rows, spells, cfg| run_door(rows, spells, cfg, PassSeeds::Replicate));
    for (name, hash) in &door {
        epistat_testkit::hash_out(&format!("door/{name}"), *hash);
    }
    if std::env::var_os("STUDY_PATH_PRINT").is_some() {
        for (name, hash) in &door {
            println!(
                "    (\"{name}\", 0x{:04x}_{:04x}_{:04x}_{:04x}),",
                hash >> 48,
                (hash >> 32) & 0xffff,
                (hash >> 16) & 0xffff,
                hash & 0xffff
            );
        }
    }
    assert_ne!(
        door.as_slice(),
        GOLDEN,
        "the replicate seeds drew the legacy sets"
    );
    if epistat_testkit::RECORDED_PLATFORM {
        assert_eq!(door.as_slice(), DOOR_GOLDEN);
    }
}
