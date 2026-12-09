//! The [`spec!`](crate::spec!) macro, which writes a method's specification.
//!
//! A specification holds every choice of one call, as an R call does: the
//! roles of the table's columns, the terms, the options and the
//! acceptances. Its fields are private. `new` takes the choices that have no
//! default, such as an estimand or a comparison group, and a consuming
//! setter named after each field sets the rest:
//!
//! ```
//! use epistat_core::{Estimand, FitPolicy, Level, OpenProbability};
//!
//! epistat_core::spec! {
//!     /// Augmented inverse probability weighting, as an example.
//!     #[derive(Clone, Debug, PartialEq)]
//!     pub struct Aipw {
//!         required {
//!             /// The population the effect is averaged over.
//!             estimand / get_estimand: Estimand, r "estimand";
//!         }
//!         optional {
//!             /// The level of the intervals.
//!             level / get_level: Level = Level::P95, r "conf.level";
//!             /// What the propensity model accepts of its own fit.
//!             propensity_policy / get_propensity_policy: FitPolicy = FitPolicy::strict(), r _;
//!         }
//!             /// The number of folds of cross-fitting.
//!             folds / get_folds: u32 = 5, r "V";
//!         }
//!         maybe {
//!             /// The column of the outcome.
//!             outcome / get_outcome: String as into, r "outcome";
//!             /// The propensity score below which rows are trimmed.
//!             trim / get_trim: OpenProbability, r "trim";
//!             /// The columns the propensity model adjusts for.
//!             confounders / get_confounders: Vec<String> as list, r "W";
//!         }
//!     }
//! }
//!
//! let aipw = Aipw::new(Estimand::Att)
//!     .outcome("mace")
//!     .folds(10)
//!     .trim(OpenProbability::new(0.01)?)
//!     .confounders(["age", "sex"])
//!     .propensity_policy(FitPolicy::strict().accept_separation());
//! assert_eq!(*aipw.get_estimand(), Estimand::Att);
//! assert_eq!(aipw.get_outcome().map(String::as_str), Some("mace"));
//! assert_eq!(*aipw.get_folds(), 10);
//! assert_eq!(*aipw.get_level(), Level::P95);
//! # Ok::<(), epistat_core::InputError>(())
//! ```
//!
//! # What it writes
//!
//! A field is in one of three groups:
//!
//! - `required`: a parameter of `new`, in the order written, with no
//!   default; deserialising without it is an error that names the key;
//! - `optional`: a default, the expression after `=`;
//! - `maybe`: `None` until set, for a role or option that may be left out.
//!
//! Each field is written `name / getter: Type`, followed by its R argument
//! as `r "conf.level"`, or `r _` for an option R does not have. The type
//! may carry a conversion:
//!
//! - none, for numbers, enums and other `Copy` values: the setter takes the
//!   type itself, so an integer literal such as `.folds(10)` is read as the
//!   field's own integer type;
//! - `as into`, for owned values with conversions, such as a `String` from
//!   `&str` or `Terms` from a column name: the setter takes
//!   `impl Into<Type>`;
//! - `as list`, for a `Vec<T>`: the setter takes any iterator of values
//!   convertible to `T`, such as `["age", "sex"]` for a `Vec<String>`.
//!
//! For each field the macro writes:
//!
//! - a consuming `#[must_use]` setter `name(value)`, which for a `maybe`
//!   field sets `Some(value)`. Setters take typed values that were checked
//!   when they were made, so they do not fail;
//! - a getter, `&Type` or `Option<&Type>`. Getters need a name of their own,
//!   since the setter has the field's; epistat names them `get_` and the
//!   field;
//! - the field's documentation on the setter, with a line naming the R
//!   argument it follows.
//!
//! Under the calling crate's `serde` feature, the type derives `Serialize`
//! and implements `Deserialize` with unknown keys refused, no default for a
//! `required` field, the written default for an `optional` one, and `None`
//! for a `maybe` one. The calling crate then depends on serde with its
//! `derive` feature. A Python keyword, an R argument and a Rust setter so
//! have one name.
//!
//! The attributes written before `struct`, such as `#[derive(..)]`, go onto
//! the type. Because the fields are private, a new option is an addition
//! that breaks no caller.

/// A list field of a specification, written `as list` in [`spec!`]: the
/// type of its items.
pub trait List: FromIterator<<Self as List>::Item> {
    /// The type of one item.
    type Item;
}

impl<T> List for Vec<T> {
    type Item = T;
}

/// Writes a specification type: private fields, `new` with the required
/// choices, a consuming setter and a getter for each field, serde, and a
/// doc line naming each field's R argument.
///
/// The module [`spec`](crate::spec) explains the grammar, with an example.
#[macro_export]
macro_rules! spec {
    (@r _) => {
        "No R argument: an epistat option."
    };
    (@r $r:literal) => {
        concat!("Follows R's `", $r, "`.")
    };
    (@arg $ty:ty) => {
        $ty
    };
    (@arg $ty:ty, into) => {
        impl ::core::convert::Into<$ty>
    };
    (@arg $ty:ty, list) => {
        impl ::core::iter::IntoIterator<
            Item = impl ::core::convert::Into<<$ty as $crate::spec::List>::Item>,
        >
    };
    (@value $value:ident) => {
        $value
    };
    (@value $value:ident, into) => {
        ::core::convert::Into::into($value)
    };
    (@value $value:ident, list) => {
        ::core::iter::Iterator::collect(
            ::core::iter::Iterator::map(::core::iter::IntoIterator::into_iter($value), ::core::convert::Into::into),
        )
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident {
            $(required {
                $(
                    $(#[$rdoc:meta])*
                    $rfield:ident / $rget:ident : $rty:ty $(as $rconv:ident)?, r $rr:tt;
                )*
            })?
            $(optional {
                $(
                    $(#[$odoc:meta])*
                    $ofield:ident / $oget:ident : $oty:ty $(as $oconv:ident)? = $odefault:expr, r $or:tt;
                )*
            })?
            $(maybe {
                $(
                    $(#[$mdoc:meta])*
                    $mfield:ident / $mget:ident : $mty:ty $(as $mconv:ident)?, r $mr:tt;
                )*
            })?
        }
    ) => {
        $(#[$meta])*
        #[cfg_attr(feature = "serde", derive(serde::Serialize))]
        $vis struct $name {
            $($( $rfield: $rty, )*)?
            $($( $ofield: $oty, )*)?
            $($(
                #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
                $mfield: ::core::option::Option<$mty>,
            )*)?
        }

        impl $name {
            /// The specification with the choices that have no default; every
            /// other field takes its default or is left unset.
            #[must_use]
            pub fn new($($( $rfield: $crate::spec!(@arg $rty $(, $rconv)?) ),*)?) -> Self {
                Self {
                    $($( $rfield: $crate::spec!(@value $rfield $(, $rconv)?), )*)?
                    $($( $ofield: $odefault, )*)?
                    $($( $mfield: ::core::option::Option::None, )*)?
                }
            }

            $($(
                $(#[$rdoc])*
                ///
                /// Required: a parameter of `new`.
                #[doc = $crate::spec!(@r $rr)]
                #[must_use]
                pub fn $rfield(mut self, value: $crate::spec!(@arg $rty $(, $rconv)?)) -> Self {
                    self.$rfield = $crate::spec!(@value value $(, $rconv)?);
                    self
                }

                #[doc = concat!("The value of [`", stringify!($rfield), "`](Self::", stringify!($rfield), ").")]
                #[must_use]
                pub const fn $rget(&self) -> &$rty {
                    &self.$rfield
                }
            )*)?

            $($(
                $(#[$odoc])*
                ///
                #[doc = concat!("Default: `", stringify!($odefault), "`.")]
                #[doc = $crate::spec!(@r $or)]
                #[must_use]
                pub fn $ofield(mut self, value: $crate::spec!(@arg $oty $(, $oconv)?)) -> Self {
                    self.$ofield = $crate::spec!(@value value $(, $oconv)?);
                    self
                }

                #[doc = concat!("The value of [`", stringify!($ofield), "`](Self::", stringify!($ofield), ").")]
                #[must_use]
                pub const fn $oget(&self) -> &$oty {
                    &self.$ofield
                }
            )*)?

            $($(
                $(#[$mdoc])*
                ///
                /// Unset by default.
                #[doc = $crate::spec!(@r $mr)]
                #[must_use]
                pub fn $mfield(mut self, value: $crate::spec!(@arg $mty $(, $mconv)?)) -> Self {
                    self.$mfield = ::core::option::Option::Some($crate::spec!(@value value $(, $mconv)?));
                    self
                }

                #[doc = concat!("The value of [`", stringify!($mfield), "`](Self::", stringify!($mfield), "), `None` when unset.")]
                #[must_use]
                pub const fn $mget(&self) -> ::core::option::Option<&$mty> {
                    self.$mfield.as_ref()
                }
            )*)?
        }

        #[cfg(feature = "serde")]
        const _: () = {
            #[derive(serde::Deserialize)]
            #[serde(deny_unknown_fields)]
            struct Form {
                $($( $rfield: $rty, )*)?
                $($(
                    #[serde(default)]
                    $ofield: ::core::option::Option<$oty>,
                )*)?
                $($(
                    #[serde(default)]
                    $mfield: ::core::option::Option<$mty>,
                )*)?
            }

            impl<'de> serde::Deserialize<'de> for $name {
                fn deserialize<D>(deserializer: D) -> ::core::result::Result<Self, D::Error>
                where
                    D: serde::Deserializer<'de>,
                {
                    let form = <Form as serde::Deserialize>::deserialize(deserializer)?;
                    ::core::result::Result::Ok(Self {
                        $($( $rfield: form.$rfield, )*)?
                        $($( $ofield: form.$ofield.unwrap_or_else(|| $odefault), )*)?
                        $($( $mfield: form.$mfield, )*)?
                    })
                }
            }
        };
    };
}
