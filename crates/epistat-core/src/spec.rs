//! The [`spec!`](crate::spec!) macro, which writes a method's specification.
//!
//! A specification holds every choice of one call, as an R call does: the
//! roles of the table's columns, the terms, the options and the
//! acceptances. Its fields are private. `new` takes the choices that have no
//! default, such as an estimand or a comparison group, and a consuming
//! setter named after each field sets the rest:
//!
//! ```
//! use epistat_core::{Estimand, FitPolicy, Horizon, Level, OpenProbability, PropensityRule};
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
//!             /// What the outcome and propensity models accept of their
//!             /// own fits.
//!             nuisance_policy / get_nuisance_policy: FitPolicy = FitPolicy::strict(), r _;
//!             /// What is done with propensities near 0 or 1.
//!             propensity_rule / get_propensity_rule: PropensityRule = PropensityRule::None, r "trim";
//!             /// The number of folds of cross-fitting.
//!             folds / get_folds: u32 = 5, r "V";
//!         }
//!         maybe {
//!             /// The column of the outcome.
//!             outcome / get_outcome: String as into, r "outcome";
//!             /// The times at which risks are compared.
//!             horizons / get_horizons: Vec<Horizon> as list, r "times";
//!         }
//!     }
//! }
//!
//! let aipw = Aipw::new(Estimand::Att)
//!     .outcome("mace")
//!     .folds(10)
//!     .propensity_rule(PropensityRule::trim_symmetric(OpenProbability::new(0.01)?))
//!     .horizons([1.0, 5.0])
//!     .nuisance_policy(FitPolicy::strict().accept_separation());
//! assert_eq!(*aipw.get_estimand(), Estimand::Att);
//! assert_eq!(aipw.get_outcome().map(String::as_str), Some("mace"));
//! assert_eq!(*aipw.get_folds(), 10);
//! assert_eq!(*aipw.get_level(), Level::P95);
//! assert_eq!(aipw.get_horizons().map(Vec::len), Some(2));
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
//!
//! The type also implements [`Specification`], whose
//! [`SETTERS`](Specification::SETTERS) lists every field with its type, R
//! argument and group. A binding reads its keyword names from it, and a
//! test checks every specification's names against one vocabulary. A
//! specification written by hand, such as one with a type parameter,
//! implements [`Specification`] itself in the same form.

/// A method's specification: the names of its setters, as data.
///
/// ```
/// use epistat_core::spec::{SetterKind, Specification};
/// use epistat_core::Level;
///
/// epistat_core::spec! {
///     /// A test, as an example.
///     #[derive(Clone, Debug)]
///     pub struct Example {
///         optional {
///             /// The level of the interval.
///             level / get_level: Level = Level::P95, r "conf.level";
///         }
///     }
/// }
///
/// let level = &Example::SETTERS[0];
/// assert_eq!(level.name, "level");
/// assert_eq!(level.ty, "Level");
/// assert_eq!(level.r, Some("conf.level"));
/// assert_eq!(level.kind, SetterKind::Optional);
/// assert_eq!(level.default, Some("Level::P95"));
/// ```
pub trait Specification {
    /// Every setter, in the order the fields are written: required, then
    /// optional, then maybe.
    const SETTERS: &'static [Setter];

    /// The setter named `name`, if the specification has one.
    #[must_use]
    fn setter(name: &str) -> Option<&'static Setter> {
        Self::SETTERS.iter().find(|setter| setter.name == name)
    }
}

/// Which group of [`spec!`](crate::spec!) a field is in.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SetterKind {
    /// A parameter of `new`, with no default.
    Required,
    /// A field with a default.
    Optional,
    /// A field that is `None` until set.
    Maybe,
}

/// One setter of a specification.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Setter {
    /// The setter's name, which is also the field's and the serde key.
    pub name: &'static str,
    /// The field's type as written, such as `"Level"` or `"Vec<String>"`.
    pub ty: &'static str,
    /// The R argument the setter follows, `None` for an epistat option.
    pub r: Option<&'static str>,
    /// The group the field is in.
    pub kind: SetterKind,
    /// The default as written, for an optional field.
    pub default: Option<&'static str>,
}

impl Setter {
    /// A setter with every part given; [`spec!`](crate::spec!) writes these.
    #[must_use]
    pub const fn new(
        name: &'static str,
        ty: &'static str,
        r: Option<&'static str>,
        kind: SetterKind,
        default: Option<&'static str>,
    ) -> Self {
        Self {
            name,
            ty,
            r,
            kind,
            default,
        }
    }

    /// The last path segment of the type without its generic arguments:
    /// `"Terms"` for `"epistat_linalg::design::Terms"`, `"Vec"` for
    /// `"Vec<String>"`.
    #[must_use]
    pub fn type_name(&self) -> &'static str {
        let head = self.ty.split('<').next().unwrap_or(self.ty);
        head.rsplit("::").next().unwrap_or(head).trim()
    }
}

/// A list field of a specification, written `as list` in
/// [`spec!`](crate::spec!): the type of its items.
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
/// The module [`spec`](mod@crate::spec) explains the grammar, with an example.
#[macro_export]
macro_rules! spec {
    (@r _) => {
        "No R argument: an epistat option."
    };
    (@r $r:literal) => {
        concat!("Follows R's `", $r, "`.")
    };
    (@rname _) => {
        ::core::option::Option::None
    };
    (@rname $r:literal) => {
        ::core::option::Option::Some($r)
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

        impl $crate::spec::Specification for $name {
            const SETTERS: &'static [$crate::spec::Setter] = &[
                $($(
                    $crate::spec::Setter::new(
                        stringify!($rfield),
                        stringify!($rty),
                        $crate::spec!(@rname $rr),
                        $crate::spec::SetterKind::Required,
                        ::core::option::Option::None,
                    ),
                )*)?
                $($(
                    $crate::spec::Setter::new(
                        stringify!($ofield),
                        stringify!($oty),
                        $crate::spec!(@rname $or),
                        $crate::spec::SetterKind::Optional,
                        ::core::option::Option::Some(stringify!($odefault)),
                    ),
                )*)?
                $($(
                    $crate::spec::Setter::new(
                        stringify!($mfield),
                        stringify!($mty),
                        $crate::spec!(@rname $mr),
                        $crate::spec::SetterKind::Maybe,
                        ::core::option::Option::None,
                    ),
                )*)?
            ];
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
