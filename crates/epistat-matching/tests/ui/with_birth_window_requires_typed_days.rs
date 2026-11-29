use chrono::NaiveDate;
use epistat_matching::MatchJob;

fn main() {
    let anchors = vec![epistat_matching::BaseRecord::new(
        "a",
        NaiveDate::from_ymd_opt(2010, 1, 1).expect("valid date"),
    )];
    let candidates = anchors.clone();

    let _ = MatchJob::new_standard(&anchors, &candidates, epistat_matching::Seed(0))
        .with_birth_window(30)
        .run();
}
