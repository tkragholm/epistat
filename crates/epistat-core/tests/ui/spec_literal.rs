// A specification's fields are private, so a struct literal does not
// compile outside its module, and a field added later breaks no caller.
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
            }
        }
    }
}

fn main() {
    let _ = specs::Fit {
        outcome: "y".to_owned(),
        max_iterations: 50,
    };
}
