use epistat_matching::treatment::Nearest;

fn main() {
    // A caliper names its unit: Caliper::Sd(0.2) or Caliper::Units(0.2).
    let caliper: Option<f64> = Some(0.2);
    let _ = Nearest {
        caliper,
        ..Nearest::default()
    };
}
