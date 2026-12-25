# Changelog

## [0.5.0] - unreleased

The umbrella's front page has a tour with one example per area, the error model and a table from R functions to specifications.

- The feature `arrow` turns on epistat-arrow, and `all` turns on every crate but epistat-frame, which the feature `frame` turns on.
- No two crates export one name for different types, and the prelude withholds nothing.
- Code written against the crates' earlier releases is upgraded crate by crate; each crate's changelog says what to change.

## [0.1.0] - unreleased

First release. The crate gathers the epistat crates behind one feature each.

### Added

- The feature `parallel`, on by default, which turns on `parallel` in the numerical crates that are on. Without it faer runs on one thread and the crates build for WebAssembly.
- A feature per crate of the workspace, named after it without the `epistat-` prefix, which makes the crate the module of the same name: `epistat::survival`, `epistat::glm` and so on. `epistat-core` is always on as `epistat::core`. The default features are `survival`, `glm` and `epi`, and `all` turns on every crate. `epistat-testkit` has no feature, since it belongs in `dev-dependencies`.
- The features `arrow`, `serde`, `denmark` and `rand`, passed on to the crates that are on.
- `epistat::prelude`, the preludes of core and of every crate that is on. A name that two preludes give to different items is left out and reached through its module.
