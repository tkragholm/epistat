// A specification is built by `new` and its setters, its defaults kept.
mod specs {
    epistat_core::spec! {
        /// A fit with one required and one optional choice.
        #[derive(Clone, Debug, PartialEq)]
        pub struct Fit {
            required {
                /// The column of the outcome.
                outcome / get_outcome: String as into, r "outcome";
            }
            optional {
                /// The iteration limit.
                max_iterations / get_max_iterations: u32 = 25, r "maxit";
                /// The convergence tolerance.
                tolerance / get_tolerance: f64 = 1e-8, r "epsilon";
            }
        }
    }
}

fn main() {
    let fit = specs::Fit::new("y").max_iterations(50);
    assert_eq!(*fit.get_max_iterations(), 50);
    assert_eq!(*fit.get_tolerance(), 1e-8);
}
