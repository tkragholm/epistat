use epistat_matching::Day;
use epistat_matching::engine::MatchJob;

fn main() {
    let records = vec![epistat_matching::engine::RoleTransitionRecord::from_record(
        epistat_matching::engine::BaseRecord::new(
            0,
            Day::civil(2010, 1, 1).expect("valid date"),
        ),
        None,
    )];

    let _ = MatchJob::new_transition(&records, epistat_matching::Seed(0)).with_age_limit(6).run();
}
