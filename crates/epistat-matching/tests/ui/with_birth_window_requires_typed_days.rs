use epistat_matching::Day;
use epistat_matching::engine::MatchJob;

fn main() {
    let anchors = vec![epistat_matching::engine::BaseRecord::new(
        0,
        Day::civil(2010, 1, 1).expect("valid date"),
    )];
    let candidates = anchors.clone();

    let _ = MatchJob::new_standard(&anchors, &candidates, epistat_matching::Seed(0))
        .with_birth_window(30)
        .run();
}
