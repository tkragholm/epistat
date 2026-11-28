use epistat_matching::treatment::{Method, Nearest};

fn main() {
    // Each method takes its own options.
    let _ = Method::Optimal(Nearest::default());
}
