use epistat_matching::Day;
use epistat_matching::MatchJob;

fn main() {
    let anchors = vec![epistat_matching::BaseRecord::new(
        "a",
        Day::from_civil(2010, 1, 1).expect("valid date"),
    )];
    let candidates = anchors.clone();

    let _ = MatchJob::new_standard(&anchors, &candidates, epistat_matching::Seed(0))
        .with_birth_window(30)
        .run();
}
