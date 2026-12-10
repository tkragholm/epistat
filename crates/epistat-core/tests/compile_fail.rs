//! The promises of the API that are about what does not compile.

#[test]
fn specifications_are_built_by_their_setters() {
    let t = trybuild::TestCases::new();
    t.pass("tests/ui/spec_built_by_setters.rs");
    t.compile_fail("tests/ui/spec_literal.rs");
}
